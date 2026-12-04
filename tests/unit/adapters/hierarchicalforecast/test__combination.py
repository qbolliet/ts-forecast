"""Unit tests of ``tsforecast.adapters.hierarchicalforecast._combination``.

``resolve_combination`` (every accepted form, a regressor refused inside a mapping,
explicit errors), ``fit_combination`` (regressor cloned and never modified, training
rows with a finite target and finite forecasts, out-of-sample training forecasts of
an ``OnlineAggregator`` in passthrough mode independent of later targets, NaN for any
other regressor) and ``combine`` (mean, column per level, regressor on every row,
output shapes).
"""
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, Ridge

from tsforecast.adapters.hierarchicalforecast._combination import (
    FittedCombination,
    combine,
    fit_combination,
    is_regressor_like,
    resolve_combination,
)
from tsforecast.ensemble import OnlineAggregator

# Niveaux d'une hiérarchie à deux niveaux et colonnes de prévisions de base
LEVELS = ['top', 'bottom']
BASE = ['m1', 'm2']


@pytest.fixture
def two_levels():
    """Base forecasts and target of nodes ``t`` (level 0) and ``u``, ``v`` (level 1), 12 months each."""
    dates = pd.date_range('2024-01-01', periods=12, freq='MS', name='date')
    index = pd.MultiIndex.from_product([['t', 'u', 'v'], dates], names=['node', 'date'])
    rng = np.random.default_rng(0)
    target = rng.normal(10.0, 1.0, len(index))
    X = pd.DataFrame(
        {'m1': target + rng.normal(0.0, 0.2, len(index)), 'm2': target + rng.normal(1.0, 1.0, len(index))},
        index=index,
    )
    row_level = np.repeat(np.array([0, 1, 1], dtype=np.intp), len(dates))
    return X, target, row_level


class TestResolve:
    """Accepted forms and explicit errors of ``model_combination``."""

    def test_forms(self):
        assert resolve_combination(None, LEVELS, ['m1']).kind == 'none'
        assert resolve_combination('mean', LEVELS, BASE).kind == 'mean'
        by_level = resolve_combination({'top': 'm2', 'bottom': 'm1'}, LEVELS, BASE)
        assert by_level.kind == 'levels' and by_level.columns.tolist() == [1, 0]
        regressor = Ridge()
        single = resolve_combination(regressor, LEVELS, BASE)
        assert single.kind == 'regressor' and single.regressor is regressor

    def test_out_of_sample_forms(self):
        assert resolve_combination('mean', LEVELS, BASE).out_of_sample
        assert resolve_combination(OnlineAggregator('passthrough'), LEVELS, BASE).out_of_sample
        assert not resolve_combination(Ridge(), LEVELS, BASE).out_of_sample
        assert not resolve_combination(OnlineAggregator([('r', Ridge())]), LEVELS, BASE).out_of_sample

    def test_regressor_recognised(self):
        assert is_regressor_like(Ridge()) and not is_regressor_like(Ridge)
        assert not is_regressor_like({'top': 'm1'}) and not is_regressor_like('m1')

    @pytest.mark.parametrize(
        ('combination', 'base', 'message'),
        [
            (None, BASE, 'combine them'),
            ('median', BASE, "None, 'mean'"),
            (['m1'], BASE, "None, 'mean'"),
            ({'top': 'm1'}, BASE, 'missing levels'),
            ({'top': 'm1', 'bottom': 'm3'}, BASE, 'no base forecast'),
            ({'top': 'm1', 'bottom': Ridge()}, BASE, 'pass it alone'),
            ('mean', ['m1', 'combined'], 'rename it'),
        ],
    )
    def test_errors(self, combination, base, message):
        with pytest.raises(ValueError, match=message):
            resolve_combination(combination, LEVELS, base)


class TestFit:
    """Fit of the regressor and combined forecasts of the training rows."""

    def test_regressor_cloned_and_untouched(self, two_levels):
        X, target, row_level = two_levels
        regressor = LinearRegression()
        fitted = fit_combination(resolve_combination(regressor, LEVELS, BASE), X, target, row_level)
        assert fitted.regressor is not regressor and not hasattr(regressor, 'coef_')

    def test_rows_with_a_target_and_finite_forecasts(self, two_levels):
        X, target, row_level = two_levels
        target = np.where(np.arange(len(target)) % 5 == 0, np.nan, target)
        X = X.assign(m2=X['m2'].mask(np.arange(len(X)) % 7 == 2))
        kept = np.isfinite(target) & X['m2'].notna().to_numpy()
        fitted = fit_combination(resolve_combination(LinearRegression(), LEVELS, BASE), X, target, row_level)
        expected = LinearRegression().fit(X[kept], target[kept])
        np.testing.assert_allclose(fitted.regressor.coef_, expected.coef_)
        # Aucune prévision hors échantillon d'une régression linéaire
        assert np.isnan(fitted.training_values).all()

    def test_columns_need_no_fit(self, two_levels):
        X, target, row_level = two_levels
        fitted = fit_combination(resolve_combination({'top': 'm2', 'bottom': 'm1'}, LEVELS, BASE), X, target, row_level)
        expected = np.where(row_level == 0, X['m2'].to_numpy(), X['m1'].to_numpy())
        np.testing.assert_array_equal(fitted.training_values, expected)
        assert fitted.regressor is None

    def test_out_of_sample_forecasts_of_an_online_aggregator(self, two_levels):
        X, target, row_level = two_levels
        spec = resolve_combination(OnlineAggregator('passthrough', pooling='per_entity'), LEVELS, BASE)
        fitted = fit_combination(spec, X, target, row_level)
        history = fitted.regressor.weights_history_.reindex(X.index)
        np.testing.assert_allclose(fitted.training_values, (X * history.to_numpy()).sum(axis=1).to_numpy())

    @pytest.mark.parametrize('pooling', ['global', 'per_entity'])
    def test_out_of_sample_forecasts_ignore_later_targets(self, two_levels, pooling):
        X, target, row_level = two_levels
        spec = resolve_combination(OnlineAggregator('passthrough', pooling=pooling), LEVELS, BASE)
        reference = fit_combination(spec, X, target, row_level).training_values
        # Cibles altérées à partir de la date t : prévisions des dates antérieures, et de t, inchangées
        dates = X.index.get_level_values('date')
        cut = dates.unique().sort_values()[8]
        altered = np.where(dates >= cut, target + 1000.0, target)
        values = fit_combination(spec, X, altered, row_level).training_values
        upto = np.asarray(dates <= cut)
        np.testing.assert_allclose(values[upto], reference[upto])
        assert not np.allclose(values[~upto], reference[~upto])

    def test_no_training_row(self, two_levels):
        X, target, row_level = two_levels
        with pytest.raises(ValueError, match='has no training row'):
            fit_combination(resolve_combination(Ridge(), LEVELS, BASE), X, np.full(len(X), np.nan), row_level)


class TestCombine:
    """Combination of the base forecasts of any rows."""

    def test_regressor_predicts_every_row(self, two_levels):
        X, target, row_level = two_levels
        fitted = fit_combination(resolve_combination(LinearRegression(), LEVELS, BASE), X, target, row_level)
        np.testing.assert_allclose(combine(fitted, X, row_level), fitted.regressor.predict(X))

    def test_no_combination_mean_and_columns(self, two_levels):
        X, _, row_level = two_levels
        assert combine(FittedCombination(resolve_combination(None, LEVELS, ['m1'])), X[['m1']], row_level) is None
        mean = combine(FittedCombination(resolve_combination('mean', LEVELS, BASE)), X, row_level)
        np.testing.assert_allclose(mean, X.mean(axis=1).to_numpy())
        by_level = combine(FittedCombination(resolve_combination({'top': 'm2', 'bottom': 'm1'}, LEVELS, BASE)), X, row_level)
        np.testing.assert_array_equal(by_level, np.where(row_level == 0, X['m2'].to_numpy(), X['m1'].to_numpy()))

    def test_column_output_flattened_and_wrong_shape_refused(self, two_levels):
        X, target, row_level = two_levels

        # Régresseur factice rendant une colonne, puis deux colonnes
        class Constant:
            def __init__(self, width):
                self.width = width

            def fit(self, X, y):
                return self

            def predict(self, X):
                return np.ones((len(X), self.width))

        one = fit_combination(resolve_combination(Constant(1), LEVELS, BASE), X, target, row_level)
        np.testing.assert_array_equal(combine(one, X, row_level), np.ones(len(X)))
        two = fit_combination(resolve_combination(Constant(2), LEVELS, BASE), X, target, row_level)
        with pytest.raises(ValueError, match='returned shape'):
            combine(two, X, row_level)
