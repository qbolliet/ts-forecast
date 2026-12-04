"""Unit tests of ``tsforecast.xy.publication``.

Covers ``MaskUnpublishedTarget``: golden masks of series and panels (common
cutoff, entity stopped earlier, unbalanced and unsorted rows, missing grid
dates), the passes (``fit_transform`` hides the targets, ``transform`` gives its
inputs back; Series, DataFrame and array targets, integer targets), the
invariant that no observed target follows a hidden one, production data left
unchanged, refusals (parameter, dates, grid, last date off the detected grid,
every target hidden), the sklearn contract, non-mutation of the inputs, date
resolution, and the equivalence with a splitter ``gap`` for a regression
(``DropNaNTarget`` after the step), masked targets never read.
"""
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV

from tests.support.perturbations import DATETIME_UNITS, shuffle_rows, with_datetime_resolution
from tsforecast.crossvals import PanelOutOfSampleSplit, TSOutOfSampleSplit
from tsforecast.xy import DropNaNTarget, MaskUnpublishedTarget, XYPipeline, is_xy_transformer


# =============================================================================
# Données
# =============================================================================
def month_starts(periods: int, start: str = '2024-01-01') -> pd.DatetimeIndex:
    """Month starts from ``start``, named ``date``."""
    return pd.date_range(start, periods=periods, freq='MS', name='date')


def series_xy(periods: int = 6):
    """Monthly series: feature ``x`` = 0, 1, ...; integer target 10, 20, ..."""
    dates = month_starts(periods)
    X = pd.DataFrame({'x': np.arange(periods, dtype=float)}, index=dates)
    y = pd.Series(10 * np.arange(1, periods + 1), index=dates, name='y')
    return X, y


def panel_xy(lengths=(6, 4), entities=('A', 'B')):
    """Monthly panel from the same start; entity ``e`` holds ``lengths[e]`` dates."""
    index = pd.MultiIndex.from_tuples(
        [(entity, date) for entity, n in zip(entities, lengths) for date in month_starts(n)],
        names=['entity', 'date'],
    )
    X = pd.DataFrame({'x': np.arange(len(index), dtype=float)}, index=index)
    y = pd.Series(np.arange(1.0, len(index) + 1.0), index=index, name='y')
    return X, y


def linear_panel(n_dates: int = 30, entities=('A', 'B', 'C'), seed: int = 0):
    """Balanced monthly panel with a linear target of two features plus noise."""
    rng = np.random.default_rng(seed)
    index = pd.MultiIndex.from_product([list(entities), month_starts(n_dates)], names=['entity', 'date'])
    X = pd.DataFrame(rng.normal(size=(len(index), 2)), index=index, columns=['a', 'b'])
    y = pd.Series(2.0 * X['a'] - X['b'] + rng.normal(scale=0.1, size=len(index)), name='y')
    return X, y


# =============================================================================
# Masques
# =============================================================================
class TestSeriesMask:
    """Golden masks of a series: the last ``gap`` grid dates lose their target."""

    @pytest.mark.parametrize('gap, expected', [
        (0, [10.0, 20.0, 30.0, 40.0, 50.0, 60.0]),
        (1, [10.0, 20.0, 30.0, 40.0, 50.0, np.nan]),
        (3, [10.0, 20.0, 30.0, np.nan, np.nan, np.nan]),
    ])
    def test_last_dates_hidden(self, gap, expected):
        X, y = series_xy()
        X_t, y_t = MaskUnpublishedTarget(gap=gap).fit_transform(X, y)
        np.testing.assert_array_equal(y_t.to_numpy(), expected)
        assert X_t is X

    def test_cutoff_and_frequency(self):
        X, _ = series_xy()
        step = MaskUnpublishedTarget(gap=2).fit(X)
        assert step.cutoff_ == pd.Timestamp('2024-04-01')
        assert step.freq_ == 'MS'

    def test_gap_zero_needs_no_grid(self):
        # Dates irrégulières : aucune grille lisible, rien à masquer
        dates = pd.DatetimeIndex(['2024-01-01', '2024-01-07', '2024-03-02'], name='date')
        X = pd.DataFrame({'x': [1.0, 2.0, 3.0]}, index=dates)
        step = MaskUnpublishedTarget().fit(X)
        assert step.freq_ is None
        assert step.cutoff_ == dates[-1]

    def test_missing_grid_date_counts_as_a_step(self):
        # Mois de mai absent : le masque de deux dates de grille ne cache que juin
        X, y = series_xy()
        X_t, y_t = MaskUnpublishedTarget(gap=2).fit_transform(X.drop(X.index[4]), y.drop(y.index[4]))
        assert y_t.isna().tolist() == [False, False, False, False, True]

    def test_daily_grid(self):
        dates = pd.date_range('2024-01-01', periods=4, freq='D')
        X = pd.DataFrame({'x': np.zeros(4)}, index=dates)
        assert MaskUnpublishedTarget(gap=1).fit(X).cutoff_ == pd.Timestamp('2024-01-03')

    def test_production_data_unchanged(self):
        # Jeu de production : cibles déjà manquantes sur les dates de la fenêtre
        X, y = series_xy()
        published = y.astype(float).where(y.index <= '2024-04-01')
        _, y_t = MaskUnpublishedTarget(gap=2).fit_transform(X, published)
        pd.testing.assert_series_equal(y_t, published)


class TestPanelMask:
    """One cutoff for every entity of a panel, read on all the dates."""

    def test_entity_stopped_earlier_keeps_its_targets(self):
        X, y = panel_xy(lengths=(6, 4))
        step = MaskUnpublishedTarget(gap=2)
        _, y_t = step.fit_transform(X, y)
        assert step.cutoff_ == pd.Timestamp('2024-04-01')
        hidden = y_t.isna()
        assert hidden.loc['A'].tolist() == [False] * 4 + [True] * 2
        assert not hidden.loc['B'].any()

    def test_unsorted_rows(self):
        X, y = panel_xy(lengths=(6, 5))
        X_shuffled, y_shuffled = shuffle_rows(X, seed=3), shuffle_rows(y, seed=3)
        _, y_t = MaskUnpublishedTarget(gap=2).fit_transform(X_shuffled, y_shuffled)
        expected = MaskUnpublishedTarget(gap=2).fit_transform(X, y)[1]
        pd.testing.assert_series_equal(y_t.sort_index(), expected.sort_index())
        assert y_t.index.equals(y_shuffled.index)

    def test_two_entity_levels(self):
        index = pd.MultiIndex.from_product([['EU'], ['FR', 'DE'], month_starts(4)], names=['zone', 'country', 'date'])
        X = pd.DataFrame({'x': np.zeros(8)}, index=index)
        _, y_t = MaskUnpublishedTarget(gap=1).fit_transform(X, np.ones(8))
        assert np.isnan(y_t).tolist() == [False, False, False, True] * 2

    @pytest.mark.parametrize('seed', range(3))
    def test_no_observed_target_after_a_hidden_one(self, seed):
        rng = np.random.default_rng(seed)
        X, y = panel_xy(lengths=tuple(rng.integers(3, 9, size=4)), entities=('A', 'B', 'C', 'D'))
        X, y = shuffle_rows(X, seed=seed), shuffle_rows(y, seed=seed)
        _, y_t = MaskUnpublishedTarget(gap=int(rng.integers(1, 3))).fit_transform(X, y)
        # Parcours des entités : dernière date observée antérieure à la première date cachée
        for _, target in y_t.groupby(level='entity'):
            dates = target.index.get_level_values('date')
            if target.isna().any():
                assert dates[target.notna()].max() < dates[target.isna()].min()

    def test_missing_entity_label_refused(self):
        index = pd.MultiIndex.from_arrays([['A', None], month_starts(2)], names=['entity', 'date'])
        with pytest.raises(ValueError, match='missing'):
            MaskUnpublishedTarget(gap=1).fit(pd.DataFrame({'x': [1.0, 2.0]}, index=index))


# =============================================================================
# Passes et types de cible
# =============================================================================
class TestPasses:
    """Training pass hides the targets; prediction and score passes return the inputs."""

    def test_transform_without_target(self):
        X, y = series_xy()
        step = MaskUnpublishedTarget(gap=2).fit(X, y)
        assert step.transform(X) is X

    def test_transform_with_target_is_unchanged(self):
        X, y = series_xy()
        step = MaskUnpublishedTarget(gap=2).fit(X, y)
        X_t, y_t = step.transform(X, y)
        assert X_t is X and y_t is y

    def test_fit_transform_without_target(self):
        X, _ = series_xy()
        assert MaskUnpublishedTarget(gap=2).fit_transform(X) is X

    def test_transform_before_fit(self):
        X, _ = series_xy()
        with pytest.raises(Exception, match='not fitted'):
            MaskUnpublishedTarget(gap=1).transform(X)

    def test_integer_series_becomes_float(self):
        X, y = series_xy()
        _, y_t = MaskUnpublishedTarget(gap=1).fit_transform(X, y)
        assert y_t.dtype == np.float64
        assert y_t.name == 'y' and y_t.index.equals(y.index)

    def test_float32_series_keeps_its_dtype(self):
        X, y = series_xy()
        _, y_t = MaskUnpublishedTarget(gap=1).fit_transform(X, y.astype(np.float32))
        assert y_t.dtype == np.float32

    def test_dataframe_target(self):
        X, y = series_xy()
        target = pd.DataFrame({'a': y, 'b': y.astype(float) / 10}, index=y.index)
        _, y_t = MaskUnpublishedTarget(gap=2).fit_transform(X, target)
        assert isinstance(y_t, pd.DataFrame)
        assert y_t.dtypes.tolist() == [np.float64, np.float64]
        assert y_t.isna().sum().tolist() == [2, 2]

    def test_array_targets(self):
        X, y = series_xy()
        _, one = MaskUnpublishedTarget(gap=1).fit_transform(X, y.to_numpy())
        _, two = MaskUnpublishedTarget(gap=1).fit_transform(X, np.column_stack([y, y]))
        assert isinstance(one, np.ndarray) and one.dtype == np.float64
        assert np.isnan(one).tolist() == [False] * 5 + [True]
        assert np.isnan(two).all(axis=1).tolist() == [False] * 5 + [True]

    def test_list_target(self):
        X, _ = series_xy(3)
        _, y_t = MaskUnpublishedTarget(gap=1).fit_transform(X, [1, 2, 3])
        assert np.isnan(y_t).tolist() == [False, False, True]

    def test_series_features(self):
        X, y = series_xy()
        X_t, y_t = MaskUnpublishedTarget(gap=1).fit_transform(X['x'], y)
        assert X_t is not None and y_t.isna().sum() == 1

    def test_length_mismatch(self):
        X, y = series_xy()
        with pytest.raises(ValueError, match='same length'):
            MaskUnpublishedTarget(gap=1).fit_transform(X, y.iloc[:-1])


# =============================================================================
# Refus
# =============================================================================
class TestRefusals:
    """Explicit errors on the parameter, the dates and the grid."""

    @pytest.mark.parametrize('gap', [-1, 1.5, True, '2', None])
    def test_invalid_gap(self, gap):
        X, _ = series_xy()
        with pytest.raises(ValueError, match='non-negative integer'):
            MaskUnpublishedTarget(gap=gap).fit(X)

    def test_numpy_integer_gap(self):
        X, _ = series_xy()
        assert MaskUnpublishedTarget(gap=np.int64(2)).fit(X).cutoff_ == pd.Timestamp('2024-04-01')

    def test_every_target_hidden(self):
        X, _ = series_xy(3)
        with pytest.raises(ValueError, match='every row'):
            MaskUnpublishedTarget(gap=3).fit(X)

    def test_undetectable_grid(self):
        dates = pd.DatetimeIndex(['2024-01-01', '2024-01-07', '2024-03-02'])
        X = pd.DataFrame({'x': [1.0, 2.0, 3.0]}, index=dates)
        with pytest.raises(ValueError, match='diagnose_grid'):
            MaskUnpublishedTarget(gap=1).fit(X)

    def test_last_date_off_the_detected_grid(self, monkeypatch):
        # Grille détectée incohérente avec les dates : fins de mois pour des débuts de mois
        monkeypatch.setattr('tsforecast.xy.publication.detect_common_frequency', lambda dates, codes: 'ME')
        X, _ = series_xy()
        with pytest.raises(ValueError, match="not on its 'ME' grid.*diagnose_grid"):
            MaskUnpublishedTarget(gap=1).fit(X)

    def test_entities_on_different_grids(self):
        index = pd.MultiIndex.from_arrays(
            [['A'] * 3 + ['B'] * 3,
             pd.date_range('2024-01-01', periods=3, freq='MS').append(pd.date_range('2024-01-01', periods=3, freq='D'))],
        )
        with pytest.raises(ValueError, match='common time grid'):
            MaskUnpublishedTarget(gap=1).fit(pd.DataFrame({'x': np.zeros(6)}, index=index))

    def test_period_dates(self):
        X, _ = series_xy()
        with pytest.raises(TypeError, match='to_timestamp'):
            MaskUnpublishedTarget(gap=1).fit(X.set_axis(X.index.to_period('M')))

    def test_dates_not_datetime(self):
        with pytest.raises(TypeError, match='datetime64'):
            MaskUnpublishedTarget(gap=1).fit(pd.DataFrame({'x': [1.0, 2.0]}))

    def test_array_features(self):
        with pytest.raises(TypeError, match='pandas object'):
            MaskUnpublishedTarget(gap=1).fit(np.zeros((3, 1)))

    def test_missing_date(self):
        X = pd.DataFrame({'x': [1.0, 2.0]}, index=pd.DatetimeIndex(['2024-01-01', None]))
        with pytest.raises(ValueError, match='NaT'):
            MaskUnpublishedTarget(gap=1).fit(X)

    def test_empty_features(self):
        X, _ = series_xy()
        with pytest.raises(ValueError, match='no row'):
            MaskUnpublishedTarget(gap=1).fit(X.iloc[:0])


# =============================================================================
# Contrat sklearn
# =============================================================================
class TestSklearnContract:
    """Parameters, cloning, output configuration and feature names."""

    def test_params_and_clone(self):
        step = MaskUnpublishedTarget(gap=3)
        assert step.get_params() == {'gap': 3}
        assert clone(step).gap == 3
        assert is_xy_transformer(step)

    def test_set_output_has_no_effect(self):
        X, y = series_xy()
        step = MaskUnpublishedTarget(gap=1)
        assert step.set_output(transform='pandas') is step
        assert step.fit_transform(X, y)[0] is X

    def test_feature_names(self):
        X, y = series_xy()
        step = MaskUnpublishedTarget(gap=1).fit(X, y)
        assert step.get_feature_names_out().tolist() == ['x']
        assert step.n_features_in_ == 1

    def test_inputs_not_modified(self):
        X, y = series_xy()
        X_before, y_before = X.copy(), y.copy()
        MaskUnpublishedTarget(gap=2).fit_transform(X, y)
        pd.testing.assert_frame_equal(X, X_before)
        pd.testing.assert_series_equal(y, y_before)

    def test_read_only_array_target(self):
        X, y = series_xy()
        values = y.to_numpy(dtype=float)
        values.setflags(write=False)
        _, y_t = MaskUnpublishedTarget(gap=1).fit_transform(X, values)
        assert np.isnan(y_t[-1]) and not np.isnan(values[-1])


class TestDatetimeResolution:
    """Same instants in s, ms, us and ns: same mask, cutoff in the input unit."""

    @pytest.mark.parametrize('unit', DATETIME_UNITS)
    def test_unit(self, unit):
        X, y = panel_xy(lengths=(6, 4))
        X_unit, y_unit = with_datetime_resolution(X, unit), with_datetime_resolution(y, unit)
        step = MaskUnpublishedTarget(gap=2)
        _, y_t = step.fit_transform(X_unit, y_unit)
        assert step.cutoff_.unit == unit
        np.testing.assert_array_equal(y_t.to_numpy(), MaskUnpublishedTarget(gap=2).fit_transform(X, y)[1].to_numpy())


# =============================================================================
# Équivalence avec le gap d'un splitter
# =============================================================================
def fold_predictions(estimator, X, y, splitter):
    """Predictions of each test fold, after a fit on its training rows."""
    # Prévisions de chaque pli, dans l'ordre des plis
    return [
        clone(estimator).fit(X.iloc[train], y.iloc[train]).predict(X.iloc[test])
        for train, test in splitter.split(X, y)
    ]


class TestGapEquivalence:
    """Masked targets dropped by ``DropNaNTarget``: the folds of a splitter with ``gap``."""

    GAP = 2

    def masked_pipeline(self):
        return XYPipeline([
            ('mask', MaskUnpublishedTarget(gap=self.GAP)), ('drop', DropNaNTarget()), ('model', Ridge()),
        ])

    def test_series(self):
        X, y = linear_panel(entities=('A',))
        X, y = X.droplevel('entity'), y.droplevel('entity')
        masked = fold_predictions(self.masked_pipeline(), X, y, TSOutOfSampleSplit(n_splits=4, test_size=3))
        gapped = fold_predictions(Ridge(), X, y, TSOutOfSampleSplit(n_splits=4, test_size=3, gap=self.GAP))
        for first, second in zip(masked, gapped):
            np.testing.assert_allclose(first, second)

    def test_panel(self):
        X, y = linear_panel()
        masked = fold_predictions(self.masked_pipeline(), X, y, PanelOutOfSampleSplit(n_splits=3, test_size=2))
        gapped = fold_predictions(Ridge(), X, y, PanelOutOfSampleSplit(n_splits=3, test_size=2, gap=self.GAP))
        for first, second in zip(masked, gapped):
            np.testing.assert_allclose(first, second)

    def test_masked_targets_never_read(self):
        # Cibles des deux dernières dates décalées : mêmes prévisions
        X, y = linear_panel()
        last_dates = X.index.get_level_values('date') > month_starts(30)[-1 - self.GAP]
        shifted = y.where(~last_dates, y + 1000.0)
        X_test = X.iloc[:3]
        first = self.masked_pipeline().fit(X, y).predict(X_test)
        second = self.masked_pipeline().fit(X, shifted).predict(X_test)
        np.testing.assert_allclose(first, second)

    def test_grid_search_over_gap(self):
        X, y = linear_panel()
        search = GridSearchCV(
            self.masked_pipeline(), {'mask__gap': [1, 2]},
            cv=PanelOutOfSampleSplit(n_splits=2, test_size=2), scoring='neg_mean_absolute_error',
        ).fit(X, y)
        assert search.best_params_['mask__gap'] in (1, 2)
        assert np.isfinite(search.cv_results_['mean_test_score']).all()
