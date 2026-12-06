"""Unit tests of ``tsforecast.adapters.darts.DartsAdapter``.

Runs the unit rules of the adapter contract on row-wise models
(``LinearRegressionModel``, ``RandomForestModel``) and extrapolating models
(``NaiveSeasonal``, lagged ``LinearRegressionModel``), compares exponential
smoothing and a model on target lags and past and future covariates with darts
used natively (gap rows left out, or kept in training without target), then
targeted scenarios:
wrapped model never modified, mode deduced from the model configuration and
refused objects, row-wise predictions equal to a pooled scikit-learn regression
(panels without cross-entity covariates, integer, mixed-type and two-level entities, training
holes, in-sample rows, unknown entities, gap and batch independence, several
targets, rows without target left out, partly missing targets refused),
``predict_rowwise`` (equal to ``predict`` on distinct labels, rows sharing their
labels, scikit-learn shortcut equal to the darts path, calendar encoders, absent
outside the row mode), extrapolation through the gap (local and global models, covariates missing on
the gap, rows before the end of training, missing targets inside the history
refused), trailing training rows without target (covariates of the gap, steps
counted from the last observed target, rows of the hidden zone refused, holes
named beside trailing rows, entities without observed target), and
the darts parameters exposed to sklearn.
"""
import warnings

import numpy as np
import pandas as pd
import pytest

pytest.importorskip('darts')

from darts.models import (  # noqa: E402
    ARIMA,
    ExponentialSmoothing,
    LinearRegressionModel,
    NaiveDrift,
    NaiveSeasonal,
    RandomForestModel,
    SKLearnClassifierModel,
    SKLearnModel,
)
from sklearn.base import clone, is_regressor  # noqa: E402
from sklearn.exceptions import NotFittedError  # noqa: E402
from sklearn.linear_model import LinearRegression, Ridge  # noqa: E402

from tests.support.adapter_cases import (  # noqa: E402
    darts_forest_case,
    darts_lagged_case,
    darts_linear_case,
    darts_native_cases,
    darts_seasonal_case,
)
from tests.support.adapter_contract import (  # noqa: E402
    GAP_DATES,
    NATIVE_GAPS,
    AdapterContractTests,
    check_native_equivalence,
    split_by_date,
)
from tests.support.datasets import build_adapter_panel  # noqa: E402
from tsforecast.adapters import DartsAdapter  # noqa: E402


class TestDartsLinearContract(AdapterContractTests):
    """Unit contract of a row-wise ``LinearRegressionModel``."""

    case = darts_linear_case()


class TestDartsForestContract(AdapterContractTests):
    """Unit contract of a row-wise ``RandomForestModel``."""

    case = darts_forest_case()


class TestDartsSeasonalContract(AdapterContractTests):
    """Unit contract of the local ``NaiveSeasonal`` model."""

    case = darts_seasonal_case()


class TestDartsLaggedContract(AdapterContractTests):
    """Unit contract of a global ``LinearRegressionModel`` on target lags."""

    case = darts_lagged_case()


class TestNativeEquivalence:
    """Exponential smoothing and a lagged model with covariates predict like darts used natively."""

    @pytest.mark.parametrize('gap', NATIVE_GAPS)
    @pytest.mark.parametrize('kind', ['series', 'panel'])
    @pytest.mark.parametrize('name', ['exponential_smoothing', 'lagged_covariates'])
    def test_same_forecasts_as_darts(self, name, kind, gap):
        """``predict(n=gap + n_test)`` of a darts fit on the training series, test steps extracted."""
        case = darts_native_cases()[name]
        if gap not in case.native_gaps:
            pytest.skip(f'{name} needs the covariates on the gap')
        check_native_equivalence(case, kind, gap)

    @pytest.mark.parametrize('kind', ['series', 'panel'])
    @pytest.mark.parametrize('name', ['exponential_smoothing', 'lagged_covariates'])
    def test_same_forecasts_with_the_gap_rows_targets_hidden(self, name, kind):
        """Gap rows in training without target: darts given their covariates, ``predict(n=gap + n_test)``."""
        check_native_equivalence(darts_native_cases()[name], kind, GAP_DATES, trailing=True)


# ---------------------------------------------------------------------------
# Données et outils
# ---------------------------------------------------------------------------


def row_adapter(**params) -> DartsAdapter:
    """``DartsAdapter`` around a row-wise ``LinearRegressionModel``."""
    return DartsAdapter(LinearRegressionModel(lags_future_covariates=[0], **params))


def sklearn_predictions(X_train: pd.DataFrame, y_train, X_test: pd.DataFrame) -> np.ndarray:
    """Predictions of a scikit-learn linear regression pooled over all the training rows."""
    return LinearRegression().fit(X_train.to_numpy(), np.asarray(y_train)).predict(X_test.to_numpy())


def linear_series(n_dates: int = 12, slope: float = 2.0, intercept: float = 1.0) -> tuple:
    """``(X, y)`` on month starts with ``y = intercept + slope * step``: drift and AR(1) are exact."""
    dates = pd.date_range('2021-01-01', periods=n_dates, freq='MS', name='date')
    X = pd.DataFrame({'x1': np.arange(n_dates, dtype=float), 'x2': np.cos(np.arange(n_dates))}, index=dates)
    return X, pd.Series(intercept + slope * np.arange(n_dates), index=dates, name='target')


def linear_panel(slopes=(('A', 1.0, 0.0), ('B', -3.0, 10.0))) -> tuple:
    """Panel of exact linear trends, one ``(entity, slope, intercept)`` per entity."""
    frames, targets = [], []
    for entity, slope, intercept in slopes:
        X, y = linear_series(slope=slope, intercept=intercept)
        index = pd.MultiIndex.from_arrays([np.repeat(entity, len(X)), X.index], names=['entity', 'date'])
        frames.append(X.set_axis(index))
        targets.append(y.set_axis(index))
    return pd.concat(frames), pd.concat(targets)


def relabel_entities(X: pd.DataFrame, y: pd.Series, mapping: dict) -> tuple:
    """Return ``(X, y)`` whose entity labels are replaced through ``mapping``."""
    X = X.rename(index=mapping, level=0)
    return X, y.set_axis(X.index)


def entity_mask(X: pd.DataFrame, entity) -> np.ndarray:
    """Boolean mask of the rows of an entity."""
    return np.asarray(X.index.get_level_values(0) == entity)


# ---------------------------------------------------------------------------
# Modèle enveloppé, attributs et étiquettes sklearn
# ---------------------------------------------------------------------------


class TestWrappedModel:
    """The darts model of the constructor is never modified nor replaced."""

    def test_model_kept_after_fit(self, adapter_series):
        X, y = adapter_series
        model = LinearRegressionModel(lags=3)
        adapter = DartsAdapter(model)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            adapter.fit(X, y)
        assert adapter.model is model
        assert adapter.get_params()['model__lags'] == 3
        assert adapter.model_ is not model
        assert not any('DartsAdapter' in str(warning.message) for warning in caught)

    def test_nested_sklearn_estimator_never_fitted(self, adapter_series):
        X, y = adapter_series
        inner = Ridge()
        DartsAdapter(SKLearnModel(lags_future_covariates=[0], model=inner)).fit(X, y)
        assert not hasattr(inner, 'coef_')

    def test_is_regressor(self):
        assert is_regressor(row_adapter())

    def test_predict_before_fit(self, adapter_series):
        X, _ = adapter_series
        with pytest.raises(NotFittedError):
            row_adapter().predict(X)

    def test_refit_with_another_mode_drops_previous_state(self, adapter_series):
        X, y = adapter_series
        adapter = DartsAdapter(LinearRegressionModel(lags=3)).fit(X, y)
        assert hasattr(adapter, 'series_')
        adapter.set_params(model=LinearRegressionModel(lags_future_covariates=[0])).fit(X, y)
        assert adapter.mode_ == 'row' and not hasattr(adapter, 'series_')


# ---------------------------------------------------------------------------
# Mode de prévision
# ---------------------------------------------------------------------------


class TestMode:
    """The mode is read from the configuration of the darts model."""

    @pytest.mark.parametrize(
        ('make_model', 'mode'),
        [
            (lambda: LinearRegressionModel(lags_future_covariates=[0]), 'row'),
            (lambda: RandomForestModel(lags_future_covariates=[0], n_estimators=2), 'row'),
            (lambda: LinearRegressionModel(lags=3), 'global'),
            (lambda: LinearRegressionModel(lags_future_covariates=[-1, 0]), 'global'),
            (lambda: LinearRegressionModel(lags_future_covariates=[0], output_chunk_length=2), 'global'),
            (lambda: LinearRegressionModel(lags_future_covariates=[0], output_chunk_shift=1), 'global'),
            (lambda: NaiveDrift(), 'local'),
            (lambda: ExponentialSmoothing(seasonal=None), 'local'),
        ],
    )
    def test_mode(self, make_model, mode):
        X, y = linear_series(n_dates=24)
        assert DartsAdapter(make_model()).fit(X, y).mode_ == mode

    @pytest.mark.parametrize(
        'model',
        [LinearRegression(), SKLearnClassifierModel(lags_future_covariates=[0])],
        ids=['sklearn-estimator', 'darts-classifier'],
    )
    def test_refused_objects(self, model, adapter_series):
        X, y = adapter_series
        with pytest.raises(TypeError):
            DartsAdapter(model).fit(X, y)

    def test_position_encoders_refused_row_wise(self, adapter_series):
        X, y = adapter_series
        adapter = row_adapter(add_encoders={'position': {'future': ['relative']}})
        with pytest.raises(ValueError, match='Position encoders'):
            adapter.fit(X, y)

    def test_irregular_grid(self, adapter_series):
        X, y = adapter_series
        rows = [0, 1, 3, 4, 9, 10, 20]
        irregular = X.iloc[rows].set_axis(X.index[rows] + pd.to_timedelta([0, 0, 3, 0, 0, 5, 0], unit='D'))
        with pytest.raises(ValueError, match='regular grid.*snap_to_grid'):
            row_adapter().fit(irregular, y.iloc[rows].set_axis(irregular.index))


# ---------------------------------------------------------------------------
# Mode ligne à ligne : régression mutualisée sur X
# ---------------------------------------------------------------------------


class TestRowWise:
    """A row-wise model is a scikit-learn regression pooled over the rows of all entities."""

    def test_series_matches_sklearn(self, adapter_series):
        X_train, y_train, X_test, _ = split_by_date(*adapter_series)
        predictions = row_adapter().fit(X_train, y_train).predict(X_test)
        np.testing.assert_allclose(predictions, sklearn_predictions(X_train, y_train, X_test))

    @pytest.mark.parametrize('balanced', [True, False])
    def test_panel_matches_pooled_sklearn(self, balanced):
        X_train, y_train, X_test, _ = split_by_date(*build_adapter_panel(balanced=balanced))
        predictions = row_adapter().fit(X_train, y_train).predict(X_test)
        np.testing.assert_allclose(predictions, sklearn_predictions(X_train, y_train, X_test))

    def test_no_cross_entity_covariates(self, adapter_panel):
        X_train, y_train, X_test, _ = split_by_date(*adapter_panel)
        adapter = row_adapter().fit(X_train, y_train)
        reference = adapter.predict(X_test)
        changed = X_test.copy()
        changed.loc[entity_mask(changed, 'B'), :] += 100.0
        is_a = entity_mask(X_test, 'A')
        np.testing.assert_allclose(adapter.predict(changed)[is_a], reference[is_a])

    def test_integer_entities(self, adapter_panel):
        X, y = relabel_entities(*adapter_panel, {'A': 1, 'B': 2, 'C': 3})
        X_train, y_train, X_test, _ = split_by_date(X, y)
        predictions = row_adapter().fit(X_train, y_train).predict(X_test)
        np.testing.assert_allclose(predictions, sklearn_predictions(X_train, y_train, X_test))

    @pytest.mark.parametrize('make_adapter', [row_adapter, lambda: DartsAdapter(NaiveDrift())], ids=['row', 'local'])
    def test_dates_off_the_training_grid_refused(self, make_adapter):
        # Grille de deux mois ancrée sur janvier ; lignes à prévoir décalées d'un mois
        dates = pd.date_range('2021-01-01', periods=8, freq='2MS', name='date')
        X = pd.DataFrame({'x1': np.arange(8.0)}, index=dates)
        y = pd.Series(1.0 + 2.0 * np.arange(8.0), index=dates)
        adapter = make_adapter().fit(X.iloc[:6], y.iloc[:6])
        shifted = X.iloc[6:].set_axis(pd.DatetimeIndex(dates[6:] + pd.offsets.MonthBegin(1), name='date'))
        with pytest.raises(ValueError, match='not on the'):
            adapter.predict(shifted)

    def test_entity_labels_that_cannot_be_compared(self, adapter_panel):
        X, y = relabel_entities(*adapter_panel, {'A': 1, 'B': 'b', 'C': 3})
        X_train, y_train, X_test, _ = split_by_date(X, y)
        predictions = row_adapter().fit(X_train, y_train).predict(X_test)
        np.testing.assert_allclose(predictions, sklearn_predictions(X_train, y_train, X_test))

    def test_two_entity_levels(self, adapter_panel):
        X, y = adapter_panel
        regions = np.where(X.index.get_level_values('entity') == 'A', 'north', 'south')
        index = pd.MultiIndex.from_arrays(
            [regions, X.index.get_level_values('entity'), X.index.get_level_values('date')],
            names=['region', 'entity', 'date'],
        )
        X_train, y_train, X_test, _ = split_by_date(X.set_axis(index), y.set_axis(index))
        predictions = row_adapter().fit(X_train, y_train).predict(X_test)
        np.testing.assert_allclose(predictions, sklearn_predictions(X_train, y_train, X_test))

    def test_training_holes_use_the_kept_rows(self, adapter_panel):
        X_train, y_train, X_test, _ = split_by_date(*adapter_panel)
        # Trous dont une ligne isolée entre deux trous (suite d'une seule ligne)
        keep = np.ones(len(X_train), dtype=bool)
        keep[[3, 5, 6, 7, 12, 40]] = False
        predictions = row_adapter().fit(X_train[keep], y_train[keep]).predict(X_test)
        np.testing.assert_allclose(predictions, sklearn_predictions(X_train[keep], y_train[keep], X_test))

    def test_rows_without_target_are_holes(self, adapter_panel):
        X_train, y_train, X_test, _ = split_by_date(*adapter_panel)
        # Cibles manquantes à l'intérieur de l'historique : mêmes prévisions que sans ces lignes
        keep = np.ones(len(X_train), dtype=bool)
        keep[[3, 5, 6, 12]] = False
        predictions = row_adapter().fit(X_train, y_train.where(keep)).predict(X_test)
        np.testing.assert_allclose(predictions, sklearn_predictions(X_train[keep], y_train[keep], X_test))

    def test_partly_missing_targets_refused(self, adapter_panel):
        X_train, y_train, _, _ = split_by_date(*adapter_panel)
        # Deux cibles, la seconde manquante sur une ligne où la première est observée
        targets = pd.DataFrame({'a': y_train, 'b': 2.0 * y_train})
        targets.iloc[4, 1] = np.nan
        with pytest.raises(ValueError, match='some targets missing and others observed'):
            row_adapter().fit(X_train, targets)

    def test_in_sample_rows(self, adapter_panel):
        X_train, y_train, _, _ = split_by_date(*adapter_panel)
        adapter = row_adapter().fit(X_train, y_train)
        np.testing.assert_allclose(adapter.predict(X_train), sklearn_predictions(X_train, y_train, X_train))
        assert adapter.score(X_train, y_train) > 0.9

    def test_rows_predicted_alone_or_in_batch(self, adapter_panel):
        X_train, y_train, X_test, _ = split_by_date(*adapter_panel, n_test=6, gap=2)
        adapter = row_adapter().fit(X_train, y_train)
        # Lignes de test non contiguës : une date sur deux
        sparse = X_test.iloc[::2]
        batch = adapter.predict(sparse)
        alone = np.array([adapter.predict(sparse.iloc[[row]])[0] for row in range(len(sparse))])
        np.testing.assert_allclose(batch, alone)
        np.testing.assert_allclose(batch, sklearn_predictions(X_train, y_train, sparse))

    def test_unknown_entity_predicted(self, adapter_panel):
        X_train, y_train, X_test, _ = split_by_date(*adapter_panel)
        known = ~entity_mask(X_train, 'C')
        predictions = row_adapter().fit(X_train[known], y_train[known]).predict(X_test)
        np.testing.assert_allclose(predictions, sklearn_predictions(X_train[known], y_train[known], X_test))

    def test_several_targets(self, adapter_panel):
        X, y = adapter_panel
        targets = pd.DataFrame({'a': y, 'b': -2.0 * y + X['x2']})
        X_train, y_train, X_test, _ = split_by_date(X, targets)
        predictions = row_adapter().fit(X_train, y_train).predict(X_test)
        assert predictions.shape == (len(X_test), 2)
        np.testing.assert_allclose(predictions, sklearn_predictions(X_train, y_train, X_test))

    def test_calendar_encoders(self, adapter_series):
        X_train, y_train, X_test, _ = split_by_date(*adapter_series, n_test=6)
        adapter = row_adapter(add_encoders={'datetime_attribute': {'future': ['month']}}).fit(X_train, y_train)
        batch = adapter.predict(X_test)
        alone = np.array([adapter.predict(X_test.iloc[[row]])[0] for row in range(len(X_test))])
        np.testing.assert_allclose(batch, alone)

    def test_empty_X(self, adapter_series):
        X, y = adapter_series
        assert row_adapter().fit(X, y).predict(X.iloc[:0]).shape == (0,)

    def test_columns_seen_at_fit(self, adapter_series):
        X, y = adapter_series
        with pytest.raises(ValueError):
            row_adapter().fit(X, y).predict(X.rename(columns={'x1': 'other'}))

    def test_date_off_the_grid(self, adapter_series):
        X, y = adapter_series
        adapter = row_adapter().fit(X, y)
        with pytest.raises(ValueError, match='grid'):
            adapter.predict(X.iloc[[3]].set_axis(X.index[[3]] + pd.Timedelta(days=4)))


# ---------------------------------------------------------------------------
# Prévision de lignes indépendantes (predict_rowwise)
# ---------------------------------------------------------------------------


# Fabriques des modèles darts ligne à ligne : linéaire, forêt, encodeur de calendrier, vraisemblance
ROW_MODELS = {
    'linear': lambda: LinearRegressionModel(lags_future_covariates=[0]),
    'forest': lambda: RandomForestModel(lags_future_covariates=[0], n_estimators=5, random_state=0),
    'encoders': lambda: LinearRegressionModel(
        lags_future_covariates=[0], add_encoders={'datetime_attribute': {'future': ['month']}}
    ),
    'quantile': lambda: LinearRegressionModel(
        lags_future_covariates=[0], likelihood='quantile', quantiles=[0.1, 0.5, 0.9], random_state=0
    ),
}


def variants_of(X: pd.DataFrame, row: int, n_variants: int = 4) -> pd.DataFrame:
    """``n_variants`` copies of a row of ``X`` at its labels, each with shifted feature values."""
    copies = X.iloc[[row] * n_variants]
    return copies + np.arange(n_variants, dtype=float)[:, None]


class TestPredictRowwise:
    """``predict_rowwise``: rows predicted independently, labels repeated, row mode only."""

    @pytest.mark.parametrize('name', ROW_MODELS)
    def test_equals_predict_on_distinct_labels(self, name, adapter_panel):
        X_train, y_train, X_test, _ = split_by_date(*adapter_panel, n_test=6, gap=2)
        adapter = DartsAdapter(ROW_MODELS[name]()).fit(X_train, y_train)
        np.testing.assert_allclose(adapter.predict_rowwise(X_test), adapter.predict(X_test))

    @pytest.mark.parametrize('name', ROW_MODELS)
    def test_rows_sharing_their_labels(self, name, adapter_panel):
        X_train, y_train, X_test, _ = split_by_date(*adapter_panel)
        adapter = DartsAdapter(ROW_MODELS[name]()).fit(X_train, y_train)
        variants = variants_of(X_test, row=2)
        # Chaque variante prédite seule à l'étiquette de la ligne
        alone = np.array([adapter.predict(variants.iloc[[k]])[0] for k in range(len(variants))])
        np.testing.assert_allclose(adapter.predict_rowwise(variants), alone)

    def test_sklearn_shortcut_equals_the_darts_path(self, adapter_panel, monkeypatch):
        X_train, y_train, X_test, _ = split_by_date(*adapter_panel)
        adapter = row_adapter().fit(X_train, y_train)
        variants = pd.concat([variants_of(X_test, row=0), variants_of(X_test, row=5)])
        shortcut = adapter.predict_rowwise(variants)
        # Chemin darts forcé : une série factice par ligne
        monkeypatch.setattr(DartsAdapter, '_row_estimator', lambda self: None)
        np.testing.assert_allclose(adapter.predict_rowwise(variants), shortcut)

    @pytest.mark.parametrize('name, shortcut', [('linear', True), ('forest', True), ('encoders', False), ('quantile', False)])
    def test_sklearn_shortcut_only_on_the_columns_of_x(self, name, shortcut, adapter_series):
        adapter = DartsAdapter(ROW_MODELS[name]()).fit(*adapter_series)
        assert (adapter._row_estimator() is not None) is shortcut

    def test_no_sklearn_shortcut_for_several_targets(self, adapter_panel):
        X, y = adapter_panel
        targets = pd.DataFrame({'a': y, 'b': -2.0 * y})
        adapter = row_adapter().fit(X, targets)
        assert adapter._row_estimator() is None
        variants = variants_of(X, row=1)
        predictions = adapter.predict_rowwise(variants)
        assert predictions.shape == (len(variants), 2)
        np.testing.assert_allclose(predictions, sklearn_predictions(X, targets, variants))

    def test_calendar_encoders_read_the_date(self, adapter_series):
        X, y = adapter_series
        adapter = DartsAdapter(ROW_MODELS['encoders']()).fit(X, y)
        # Mêmes variables, placées à deux dates de mois différents
        same = X.iloc[[0, 0]].set_axis(X.index[[0, 1]])
        predictions = adapter.predict_rowwise(same)
        np.testing.assert_allclose(predictions, adapter.predict(same))
        assert predictions[0] != pytest.approx(predictions[1])

    @pytest.mark.parametrize('model', [NaiveDrift(), LinearRegressionModel(lags=2)], ids=['local', 'global'])
    def test_absent_outside_the_row_mode(self, model, adapter_series):
        adapter = DartsAdapter(model).fit(*adapter_series)
        assert adapter.mode_ != 'row'
        assert not hasattr(adapter, 'predict_rowwise')

    def test_absent_before_fit(self):
        assert not hasattr(row_adapter(), 'predict_rowwise')

    def test_x_is_not_modified(self, adapter_panel):
        X, y = adapter_panel
        adapter = row_adapter().fit(X, y)
        variants = variants_of(X, row=3)
        before = variants.copy()
        adapter.predict_rowwise(variants)
        pd.testing.assert_frame_equal(variants, before)

    def test_empty_X(self, adapter_series):
        X, y = adapter_series
        assert row_adapter().fit(X, y).predict_rowwise(X.iloc[:0]).shape == (0,)

    def test_date_off_the_grid(self, adapter_series):
        X, y = adapter_series
        adapter = row_adapter().fit(X, y)
        with pytest.raises(ValueError, match='grid'):
            adapter.predict_rowwise(X.iloc[[3, 3]].set_axis(X.index[[3, 3]] + pd.Timedelta(days=4)))


# ---------------------------------------------------------------------------
# Extrapolation de l'historique de la cible
# ---------------------------------------------------------------------------


class TestExtrapolation:
    """Extrapolating models forecast through the gap from the last training date of each entity."""

    def test_local_drift_through_the_gap(self):
        X, y = linear_series()
        adapter = DartsAdapter(NaiveDrift()).fit(X.iloc[:6], y.iloc[:6])
        np.testing.assert_allclose(adapter.predict(X.iloc[[11, 8]]), y.iloc[[11, 8]].to_numpy())

    def test_local_drift_per_entity(self):
        X, y = linear_panel()
        train = np.asarray(X.index.get_level_values('date') < '2021-07-01')
        test = np.asarray(X.index.get_level_values('date') >= '2021-10-01')
        adapter = DartsAdapter(NaiveDrift()).fit(X[train], y[train])
        assert len(adapter.entity_models_) == 2
        np.testing.assert_allclose(adapter.predict(X[test].iloc[::-1]), y[test].iloc[::-1].to_numpy())

    def test_entity_labels_that_cannot_be_compared(self):
        X, y = relabel_entities(*linear_panel(), {'A': 1, 'B': 'b'})
        train = np.asarray(X.index.get_level_values('date') < '2021-07-01')
        test = np.asarray(X.index.get_level_values('date') >= '2021-10-01')
        adapter = DartsAdapter(NaiveDrift()).fit(X[train], y[train])
        np.testing.assert_allclose(adapter.predict(X[test]), y[test].to_numpy())

    def test_global_lags_through_the_gap(self):
        # Même pente, ordonnées différentes : y(t) = y(t-1) + 2 exact pour toutes les entités
        X, y = linear_panel(slopes=(('A', 2.0, 0.0), ('B', 2.0, 30.0)))
        train = np.asarray(X.index.get_level_values('date') < '2021-08-01')
        test = np.asarray(X.index.get_level_values('date') >= '2021-10-01')
        adapter = DartsAdapter(LinearRegressionModel(lags=1)).fit(X[train], y[train])
        assert adapter.mode_ == 'global'
        np.testing.assert_allclose(adapter.predict(X[test]), y[test].to_numpy(), atol=1e-8)

    def test_global_several_targets(self):
        X, y = linear_series()
        targets = pd.DataFrame({'a': y, 'b': 3.0 * y})
        adapter = DartsAdapter(LinearRegressionModel(lags=1)).fit(X.iloc[:8], targets.iloc[:8])
        np.testing.assert_allclose(adapter.predict(X.iloc[[10, 11]]), targets.iloc[[10, 11]].to_numpy(), atol=1e-8)

    @pytest.mark.parametrize(
        'covariate_lags',
        [{'lags_past_covariates': [-1]}, {'lags_future_covariates': [0]}],
        ids=['past', 'future'],
    )
    def test_covariates_without_gap(self, covariate_lags):
        X, y = linear_series(n_dates=40)
        adapter = DartsAdapter(LinearRegressionModel(lags=1, **covariate_lags)).fit(X.iloc[:30], y.iloc[:30])
        predictions = adapter.predict(X.iloc[30:34])
        np.testing.assert_allclose(predictions, y.iloc[30:34].to_numpy(), atol=1e-6)

    @pytest.mark.parametrize(
        'make_model',
        [
            lambda: LinearRegressionModel(lags=1, lags_past_covariates=[-1]),
            lambda: LinearRegressionModel(lags=1, lags_future_covariates=[0]),
            lambda: ARIMA(p=1, d=0, q=0),
        ],
        ids=['global-past-covariates', 'global-future-covariates', 'local-future-covariates'],
    )
    def test_covariates_missing_on_the_gap(self, make_model):
        X, y = linear_series(n_dates=40)
        adapter = DartsAdapter(make_model()).fit(X.iloc[:30], y.iloc[:30])
        with pytest.raises(ValueError, match=r"no row on '2023-07-01"):
            adapter.predict(X.iloc[[32, 33]])

    def test_local_covariates_without_gap(self):
        X, y = linear_series(n_dates=40)
        adapter = DartsAdapter(ARIMA(p=1, d=0, q=0)).fit(X.iloc[:30], y.iloc[:30])
        assert np.isfinite(adapter.predict(X.iloc[30:33])).all()

    @pytest.mark.parametrize('make_model', [NaiveDrift, lambda: LinearRegressionModel(lags=2)])
    def test_rows_before_the_end_of_training(self, make_model):
        X, y = linear_series()
        adapter = DartsAdapter(make_model()).fit(X.iloc[:8], y.iloc[:8])
        with pytest.raises(ValueError, match='at or before the last training date'):
            adapter.predict(X.iloc[[7, 9]])

    @pytest.mark.parametrize('make_model', [NaiveDrift, lambda: LinearRegressionModel(lags=2)])
    def test_training_holes_refused(self, make_model):
        X, y = linear_panel()
        keep = np.ones(len(X), dtype=bool)
        keep[[14, 15]] = False
        with pytest.raises(ValueError, match=r"entities \('B',\).*contiguous"):
            DartsAdapter(make_model()).fit(X[keep], y[keep])

    @pytest.mark.parametrize(
        'make_model',
        [NaiveDrift, lambda: NaiveSeasonal(K=1), lambda: ARIMA(p=1, d=0, q=0), lambda: LinearRegressionModel(lags=2)],
        ids=['drift', 'seasonal', 'arima', 'global-lags'],
    )
    def test_inner_missing_target_refused(self, make_model):
        X, y = linear_panel()
        # Cible manquante de l'entité B avant sa dernière cible observée
        y = y.copy()
        y.iloc[14] = np.nan
        with pytest.raises(ValueError, match=r"entities \('B',\).*before the last observed target"):
            DartsAdapter(make_model()).fit(X, y)

    def test_unknown_entity(self):
        X, y = linear_panel()
        is_a = entity_mask(X, 'A')
        adapter = DartsAdapter(NaiveDrift()).fit(X[is_a].iloc[:6], y[is_a].iloc[:6])
        with pytest.raises(ValueError, match="Entities unknown at fit: \\('B',\\)"):
            adapter.predict(X[~is_a].iloc[[8]])

    def test_univariate_local_model_refuses_several_targets(self):
        X, y = linear_series(n_dates=24)
        targets = pd.DataFrame({'a': y, 'b': 2.0 * y})
        with pytest.raises(ValueError, match='several targets'):
            DartsAdapter(ExponentialSmoothing(seasonal=None)).fit(X, targets)


class TestTrailingRows:
    """Training rows after the last observed target: covariates of the gap, never holes."""

    @staticmethod
    def hidden(y, start: int, stop: int):
        """Copy of ``y`` whose rows ``start`` to ``stop - 1`` have no target."""
        y = y.copy()
        y.iloc[start:stop] = np.nan
        return y

    @pytest.mark.parametrize(
        'covariate_lags',
        [{'lags_past_covariates': [-1]}, {'lags_future_covariates': [0]}],
        ids=['past', 'future'],
    )
    def test_covariates_of_the_gap(self, covariate_lags):
        X, y = linear_series(n_dates=40)
        # Cibles des deux dernières lignes d'entraînement cachées : leurs X couvrent l'écart
        adapter = DartsAdapter(LinearRegressionModel(lags=1, **covariate_lags))
        adapter.fit(X.iloc[:32], self.hidden(y.iloc[:32], 30, 32))
        np.testing.assert_allclose(adapter.predict(X.iloc[[32, 33]]), y.iloc[[32, 33]].to_numpy(), atol=1e-6)

    def test_steps_counted_from_the_last_observed_target(self):
        X, y = linear_series()
        masked = DartsAdapter(NaiveDrift()).fit(X.iloc[:8], self.hidden(y.iloc[:8], 6, 8))
        reference = DartsAdapter(NaiveDrift()).fit(X.iloc[:6], y.iloc[:6])
        np.testing.assert_allclose(masked.predict(X.iloc[[8, 11]]), reference.predict(X.iloc[[8, 11]]))

    @pytest.mark.parametrize('make_model', [NaiveDrift, lambda: LinearRegressionModel(lags=2)])
    def test_rows_of_the_hidden_zone_refused(self, make_model):
        X, y = linear_series()
        adapter = DartsAdapter(make_model()).fit(X.iloc[:8], self.hidden(y.iloc[:8], 6, 8))
        with pytest.raises(ValueError, match='at or before the last training date'):
            adapter.predict(X.iloc[[7]])

    def test_row_mode_leaves_the_trailing_rows_out(self):
        X, y = linear_series()
        masked = row_adapter().fit(X.iloc[:10], self.hidden(y.iloc[:10], 7, 10))
        np.testing.assert_allclose(masked.predict(X.iloc[[8, 11]]), sklearn_predictions(X.iloc[:7], y.iloc[:7], X.iloc[[8, 11]]))

    def test_row_mode_ignores_an_entity_without_target(self, adapter_panel):
        X, y = adapter_panel
        is_b = entity_mask(X, 'B')
        adapter = row_adapter().fit(X, y.mask(is_b))
        np.testing.assert_allclose(adapter.predict(X[is_b]), sklearn_predictions(X[~is_b], y[~is_b], X[is_b]))

    def test_hole_named_beside_another_entity_with_trailing_rows(self):
        X, y = linear_panel()
        # Lignes finales sans cible chez A, trou d'entraînement chez B
        keep = ~(entity_mask(X, 'B') & np.asarray(X.index.get_level_values('date') == '2021-04-01'))
        y_hidden = y.mask(entity_mask(X, 'A') & np.asarray(X.index.get_level_values('date') >= '2021-10-01'))
        with pytest.raises(ValueError, match=r"entities \('B',\) do not cover"):
            DartsAdapter(NaiveDrift()).fit(X[keep], y_hidden[keep])

    @pytest.mark.parametrize('make_model', [NaiveDrift, lambda: LinearRegressionModel(lags=2)], ids=['local', 'global'])
    def test_entity_without_target_refused(self, make_model):
        X, y = linear_panel()
        with pytest.raises(ValueError, match=r"entities \('B',\) have no observed target"):
            DartsAdapter(make_model()).fit(X, y.mask(entity_mask(X, 'B')))

    @pytest.mark.parametrize('make_model', [row_adapter, lambda: DartsAdapter(NaiveDrift())], ids=['row', 'local'])
    def test_no_observed_target(self, make_model):
        X, y = linear_series()
        with pytest.raises(ValueError, match='y has no observed target'):
            make_model().fit(X, y * np.nan)


# ---------------------------------------------------------------------------
# Paramètres exposés à sklearn
# ---------------------------------------------------------------------------


class TestParams:
    """darts parameters through ``get_params`` / ``set_params``, compatible with ``clone``."""

    def test_deep_params(self):
        adapter = DartsAdapter(SKLearnModel(lags_future_covariates=[0], model=Ridge(alpha=3.0)))
        params = adapter.get_params(deep=True)
        assert params['model__lags_future_covariates'] == [0]
        assert params['model__model__alpha'] == 3.0
        assert set(adapter.get_params(deep=False)) == {'model'}

    def test_set_nested_estimator_param(self):
        inner = Ridge(alpha=1.0)
        model = SKLearnModel(lags_future_covariates=[0], model=inner)
        adapter = DartsAdapter(model).set_params(model__model__alpha=2.0)
        assert adapter.model is not model and adapter.get_params()['model__model__alpha'] == 2.0
        assert inner.alpha == 1.0 and model.model_params['model'].alpha == 1.0

    def test_set_unchanged_values_keeps_the_model(self):
        model = SKLearnModel(lags_future_covariates=[0], model=Ridge())
        adapter = DartsAdapter(model)
        adapter.set_params(**adapter.get_params(deep=True))
        assert adapter.model is model

    def test_set_constructor_keyword(self):
        adapter = row_adapter().set_params(model__fit_intercept=False)
        assert adapter.get_params()['model__fit_intercept'] is False
        assert adapter.set_params(model__lags=2).get_params()['model__lags'] == 2

    @pytest.mark.parametrize(
        ('model', 'params'),
        [
            (RandomForestModel(lags_future_covariates=[0]), {'other': 1}),
            (RandomForestModel(lags_future_covariates=[0]), {'model__model__alpha': 1.0}),
            (NaiveSeasonal(K=1), {'model__unknown': 1}),
        ],
        ids=['adapter-key', 'nested-key-without-estimator', 'model-key'],
    )
    def test_invalid_keys(self, model, params):
        with pytest.raises(ValueError, match='Invalid parameter'):
            DartsAdapter(model).set_params(**params)

    def test_clone_keeps_the_values(self):
        adapter = DartsAdapter(RandomForestModel(lags_future_covariates=[0], n_estimators=7, random_state=3))
        cloned = clone(adapter)
        assert cloned.model is not adapter.model
        assert cloned.get_params()['model__n_estimators'] == 7
        assert cloned.get_params()['model__random_state'] == 3

    def test_clone_predicts_like_the_original(self, adapter_series):
        X_train, y_train, X_test, _ = split_by_date(*adapter_series)
        adapter = DartsAdapter(RandomForestModel(lags_future_covariates=[0], n_estimators=5, random_state=0))
        reference = adapter.fit(X_train, y_train).predict(X_test)
        np.testing.assert_allclose(clone(adapter).fit(X_train, y_train).predict(X_test), reference)
