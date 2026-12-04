"""Unit tests of ``tsforecast.crossvals.period``: ``PeriodOutOfSampleSplit``.

Folds of complete calendar years on a monthly temporal hierarchy (series,
balanced and unbalanced panels, cross-temporal data), aggregates dated at the
start or at the end of their period, several periods per fold, the gap in fine
steps (an aggregate overlapping the gap never trains), ``temporal_origin`` and
``temporal_level``, incomplete periods (last period left out, partial series
not tested), ``test_indices`` (dates opening folds), ``max_train_size`` (rolling
window of fine steps), shuffled rows, resolution of the dates, the sklearn
contract (``split`` generator, ``get_n_splits``, ``clone``, ``GridSearchCV``
nested in ``cross_validate``) and invalid parameters or data.
"""
# Importation des modules
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.model_selection import GridSearchCV, cross_validate

from tests.support.datasets import TEMPORAL_HIERARCHY, build_cross_temporal_hierarchy, build_temporal_hierarchy
from tests.support.perturbations import DATETIME_UNITS, shuffle_rows, with_datetime_resolution
from tsforecast.crossvals import PeriodOutOfSampleSplit


# Fonction auxiliaire des années des lignes
def _years(X, positions):
    """Calendar years of the rows at ``positions`` (sorted, distinct)."""
    dates = X.index.get_level_values('date')[positions]
    return sorted(set(dates.year))


# Fonction auxiliaire du décompte des lignes par niveau temporel
def _levels(X, positions):
    """Number of rows of each temporal level at ``positions``."""
    return pd.Series(X.index.get_level_values('level')[positions]).value_counts().to_dict()


# Fonction auxiliaire des plis d'un splitter
def _folds(X, **params):
    """Folds of ``PeriodOutOfSampleSplit(TEMPORAL_HIERARCHY, **params)`` on ``X``, as a list."""
    return list(PeriodOutOfSampleSplit(TEMPORAL_HIERARCHY, **params).split(X))


class TestFolds:
    """Test blocks of complete periods, training before them."""

    @pytest.mark.parametrize('kind', ['series', 'panel', 'unbalanced_panel'])
    def test_last_years_tested_completely(self, kind):
        X, _ = build_temporal_hierarchy(kind, n_years=4)
        folds = _folds(X, n_splits=2)
        assert [_years(X, test) for _, test in folds] == [[2022], [2023]]
        assert [_years(X, train) for train, _ in folds] == [[2020, 2021], [2020, 2021, 2022]]
        # Chaque série testée a ses 12 mois, 4 trimestres et 1 année
        n_series = 1 if kind == 'series' else 3
        assert _levels(X, folds[-1][1]) == {'month': 12 * n_series, 'quarter': 4 * n_series, 'year': n_series}

    @pytest.mark.parametrize('freq', ['MS', 'ME'])
    def test_start_and_end_labelled_aggregates(self, freq):
        X, _ = build_temporal_hierarchy('series', n_years=3, freq=freq)
        train, test = _folds(X, n_splits=1)[0]
        assert _levels(X, test) == {'month': 12, 'quarter': 4, 'year': 1}
        assert len(train) + len(test) == len(X)

    def test_several_periods_per_fold(self):
        X, _ = build_temporal_hierarchy('series', n_years=5)
        folds = _folds(X, n_splits=2, test_periods=2)
        assert [_years(X, test) for _, test in folds] == [[2021, 2022], [2023, 2024]]

    def test_cross_temporal_rows(self):
        X, _ = build_cross_temporal_hierarchy('panel', n_years=3)
        _, test = _folds(X, n_splits=1)[0]
        # Tous les nœuds (5) de toutes les copies (3), à tous les niveaux temporels
        assert len(test) == 3 * 5 * 17

    def test_positions_follow_the_rows_of_X(self):
        X, _ = build_temporal_hierarchy('panel', n_years=3)
        shuffled = shuffle_rows(X)
        for (train, test), (train_s, test_s) in zip(_folds(X), _folds(shuffled)):
            assert set(shuffled.index[test_s]) == set(X.index[test])
            assert set(shuffled.index[train_s]) == set(X.index[train])

    def test_series_input_and_origin(self):
        _, y = build_temporal_hierarchy('series', n_years=3)
        months = y[y.index.get_level_values('level') == 'month']
        # Années comptées d'octobre à septembre : octobre à décembre 2022, incomplets, sont écartés ;
        # la dernière période testée va d'octobre 2021 à septembre 2022
        train, test = _folds(months, n_splits=1, temporal_origin='2019-10-01')[0]
        dates = months.index.get_level_values('date')
        assert (dates[test].min(), dates[test].max()) == (pd.Timestamp('2021-10-01'), pd.Timestamp('2022-09-01'))
        assert dates[train].max() == pd.Timestamp('2021-09-01')

    def test_index_input(self):
        X, _ = build_temporal_hierarchy('series', n_years=3)
        for (train, test), (train_i, test_i) in zip(_folds(X), _folds(X.index)):
            assert train.tolist() == train_i.tolist() and test.tolist() == test_i.tolist()

    def test_temporal_level_by_name(self):
        X, _ = build_temporal_hierarchy('panel', n_years=3)
        # Niveau temporel déplacé en tête de l'index, désigné par son nom
        moved = X.reorder_levels(['level', 'entity', 'date'])
        expected = _folds(X, n_splits=1)
        folds = _folds(moved, n_splits=1, temporal_level='level')
        assert set(moved.index[folds[0][1]]) == {(lvl, ent, d) for ent, lvl, d in X.index[expected[0][1]]}


class TestGap:
    """Fine steps left out between training and test."""

    def test_gap_drops_the_last_fine_steps_and_overlapping_aggregates(self):
        X, _ = build_temporal_hierarchy('series', n_years=3)
        train, _ = _folds(X, n_splits=1, gap=2)[0]
        trained = X.index[train]
        levels = trained.get_level_values('level')
        dates = trained.get_level_values('date')
        # Mois jusqu'à octobre 2021 ; le 4e trimestre 2021 et l'année 2021 chevauchent le gap
        assert dates[levels == 'month'].max() == pd.Timestamp('2021-10-01')
        assert dates[levels == 'quarter'].max() == pd.Timestamp('2021-07-01')
        assert dates[levels == 'year'].max() == pd.Timestamp('2020-01-01')

    def test_gap_on_an_end_labelled_grid(self):
        X, _ = build_temporal_hierarchy('series', n_years=3, freq='ME')
        train, _ = _folds(X, n_splits=1, gap=1)[0]
        trained = X.index[train]
        levels = trained.get_level_values('level')
        dates = trained.get_level_values('date')
        # Décembre 2021 dans le gap : le 4e trimestre et l'année 2021 n'entrent pas
        assert dates[levels == 'month'].max() == pd.Timestamp('2021-11-30')
        assert dates[levels == 'quarter'].max() == pd.Timestamp('2021-09-30')
        assert dates[levels == 'year'].max() == pd.Timestamp('2020-12-31')

    def test_no_gap_keeps_every_previous_row(self):
        X, _ = build_temporal_hierarchy('series', n_years=3)
        train, test = _folds(X, n_splits=1, gap=0)[0]
        assert len(train) == 2 * 17 and len(test) == 17


class TestDatetimeResolution:
    """Folds do not depend on how the dates are stored."""

    @pytest.mark.parametrize('unit', DATETIME_UNITS)
    def test_folds(self, unit):
        X, _ = build_temporal_hierarchy('unbalanced_panel', n_years=4, freq='ME')
        expected = [(tr.tolist(), te.tolist()) for tr, te in _folds(with_datetime_resolution(X, 'ns'), gap=2)]
        folds = [(tr.tolist(), te.tolist()) for tr, te in _folds(with_datetime_resolution(X, unit), gap=2)]
        assert folds == expected


class TestSklearnContract:
    """``split`` generator, ``get_n_splits``, cloning and use as ``cv``."""

    def test_split_is_a_generator_of_integer_arrays(self):
        X, _ = build_temporal_hierarchy('series', n_years=3)
        folds = PeriodOutOfSampleSplit(TEMPORAL_HIERARCHY).split(X)
        assert iter(folds) is folds
        for train, test in folds:
            assert train.dtype.kind == 'i' and test.dtype.kind == 'i'
            assert np.intersect1d(train, test).size == 0

    def test_get_n_splits_reads_the_parameters_only(self):
        splitter = PeriodOutOfSampleSplit(TEMPORAL_HIERARCHY, n_splits=3)
        assert splitter.get_n_splits() == 3
        X, _ = build_temporal_hierarchy('series', n_years=4)
        assert len(list(splitter.split(X))) == splitter.get_n_splits(X)
        dated = PeriodOutOfSampleSplit(TEMPORAL_HIERARCHY, test_indices=['2022-05-01', '2023-01-01'])
        assert dated.get_n_splits() == 2 == len(list(dated.split(X)))

    def test_clone_get_params_set_params_and_repr(self):
        splitter = PeriodOutOfSampleSplit(TEMPORAL_HIERARCHY, n_splits=3, gap=2, temporal_origin='2019-10-01')
        copy = clone(splitter)
        assert copy is not splitter and copy.get_params() == splitter.get_params()
        assert sorted(splitter.get_params()) == [
            'gap', 'max_train_size', 'n_splits', 'temporal_hierarchy', 'temporal_level', 'temporal_origin',
            'test_indices', 'test_periods',
        ]
        assert copy.set_params(test_periods=2).test_periods == 2 and splitter.test_periods == 1
        assert repr(splitter).startswith('PeriodOutOfSampleSplit(')
        with pytest.raises(ValueError, match='Invalid parameter'):
            splitter.set_params(test_size=2)

    def test_grid_search_nested_in_cross_validate(self):
        X, y = build_temporal_hierarchy('panel', n_years=6)
        # Validation imbriquée : le splitter interne découpe l'entraînement de chaque pli externe, dont la
        # dernière année, tronquée par le gap, n'est pas testée
        search = GridSearchCV(
            DummyRegressor(), {'strategy': ['mean', 'median']}, cv=PeriodOutOfSampleSplit(TEMPORAL_HIERARCHY, gap=1)
        )
        results = cross_validate(search, X[['m1']], y, cv=PeriodOutOfSampleSplit(TEMPORAL_HIERARCHY, gap=1))
        assert len(results['test_score']) == 2 and np.isfinite(results['test_score']).all()

    def test_groups_are_ignored_with_a_warning(self):
        X, _ = build_temporal_hierarchy('series', n_years=3)
        with pytest.warns(UserWarning, match='groups parameter is ignored'):
            folds = list(PeriodOutOfSampleSplit(TEMPORAL_HIERARCHY).split(X, groups=np.zeros(len(X))))
        assert len(folds) == 2

    def test_misaligned_target(self):
        X, y = build_temporal_hierarchy('series', n_years=3)
        with pytest.raises(ValueError, match='same indexes'):
            PeriodOutOfSampleSplit(TEMPORAL_HIERARCHY).split(X, y.iloc[::-1])


class TestErrors:
    """Invalid parameters and data."""

    @pytest.mark.parametrize(
        'params',
        [{'n_splits': 0}, {'n_splits': 1.5}, {'test_periods': 0}, {'gap': -1}, {'gap': True}],
    )
    def test_invalid_parameters_at_split(self, params):
        X, _ = build_temporal_hierarchy('series', n_years=3)
        with pytest.raises(ValueError, match='must be an integer'):
            PeriodOutOfSampleSplit(TEMPORAL_HIERARCHY, **params).split(X)

    def test_invalid_n_splits_at_get_n_splits(self):
        with pytest.raises(ValueError, match='n_splits must be an integer >= 1'):
            PeriodOutOfSampleSplit(TEMPORAL_HIERARCHY, n_splits=0).get_n_splits()

    def test_malformed_hierarchy(self):
        with pytest.raises(ValueError, match='finest level covering 1 step'):
            PeriodOutOfSampleSplit({'year': 12, 'quarter': 3}).split(pd.DataFrame())

    def test_too_few_periods(self):
        X, _ = build_temporal_hierarchy('series', n_years=2)
        with pytest.raises(ValueError, match='need more than 2 periods'):
            _folds(X, n_splits=2)

    def test_fold_without_training_row(self):
        X, _ = build_temporal_hierarchy('series', n_years=2)
        with pytest.raises(ValueError, match='no training row'):
            _folds(X, n_splits=1, gap=12)

    def test_unknown_temporal_label(self):
        X, _ = build_temporal_hierarchy('series', n_years=2)
        with pytest.raises(ValueError, match='not levels of temporal_hierarchy'):
            list(PeriodOutOfSampleSplit({'year': 12, 'month': 1}).split(X))

    def test_unknown_temporal_level(self):
        X, _ = build_temporal_hierarchy('series', n_years=3)
        with pytest.raises(ValueError, match="'nope' is not a non-date index level"):
            _folds(X, temporal_level='nope')

    def test_period_labels_refused(self):
        X, _ = build_temporal_hierarchy('series', n_years=2)
        index = X.index.set_levels(X.index.levels[-1].to_period('M'), level='date')
        with pytest.raises(TypeError, match='Period labels'):
            _folds(X.set_axis(index))

    def test_numeric_dates_refused(self):
        index = pd.MultiIndex.from_arrays([['month', 'month'], [1, 2]], names=['level', 'date'])
        with pytest.raises(TypeError, match='must be datetime64'):
            _folds(pd.DataFrame({'m': [1.0, 2.0]}, index=index))

    def test_non_pandas_input_refused(self):
        with pytest.raises(TypeError, match='pandas DataFrame, Series or Index'):
            _folds(np.zeros((3, 1)))

    def test_index_without_temporal_level(self):
        dates = pd.date_range('2020-01-01', periods=36, freq='MS')
        with pytest.raises(ValueError, match='before the date level'):
            _folds(pd.Series(1.0, index=dates))

    def test_duplicated_rows(self):
        X, _ = build_temporal_hierarchy('series', n_years=3)
        with pytest.raises(ValueError, match='duplicated rows'):
            _folds(pd.concat([X, X.iloc[:1]]))

    def test_missing_date(self):
        index = pd.MultiIndex.from_arrays(
            [['month', 'month'], pd.DatetimeIndex(['2020-01-01', None])], names=['level', 'date']
        )
        with pytest.raises(ValueError, match='missing dates'):
            _folds(pd.DataFrame({'m': [1.0, 2.0]}, index=index))

    def test_misdated_aggregate(self):
        months = pd.date_range('2020-01-01', periods=36, freq='MS')
        # Année datée de février : ni le premier ni le dernier mois d'une année
        index = pd.MultiIndex.from_arrays(
            [['month'] * 36 + ['year'], months.append(pd.DatetimeIndex(['2021-02-01']))], names=['level', 'date']
        )
        with pytest.raises(ValueError, match='is not the first'):
            _folds(pd.Series(1.0, index=index))


# Fonction auxiliaire de retrait des dernières lignes mensuelles d'une série
def _without_last_months(X, n_months, entity=None):
    """``X`` without the monthly rows of its last ``n_months`` months (of one entity if given)."""
    dates = X.index.get_level_values('date')
    levels = X.index.get_level_values('level')
    dropped = (levels == 'month') & (dates > dates.max() - pd.DateOffset(months=n_months))
    if entity is not None:
        dropped &= X.index.get_level_values('entity') == entity
    return X[~dropped]


class TestIncompletePeriods:
    """Periods a series covers only partly."""

    def test_incomplete_last_period_is_left_out(self):
        X = _without_last_months(build_temporal_hierarchy('series', n_years=4)[0], 3)
        folds = _folds(X, n_splits=2)
        assert [_years(X, test) for _, test in folds] == [[2021], [2022]]
        # Les lignes de 2023 ne sont ni testées ni apprises
        assert all(2023 not in _years(X, train) for train, _ in folds)

    def test_series_of_fine_rows_only_is_complete(self):
        _, y = build_temporal_hierarchy('series', n_years=3)
        months = y[y.index.get_level_values('level') == 'month']
        _, test = _folds(months, n_splits=1)[0]
        assert len(test) == 12

    def test_partial_series_of_a_panel_is_not_tested(self):
        X = _without_last_months(build_temporal_hierarchy('panel', n_years=4)[0], 2, entity='B')
        # A et C couvrent 2023 : l'année reste testée, B (sans novembre ni décembre) n'y est pas testée
        with pytest.warns(UserWarning, match="Series 'B' does not hold every node"):
            _, test = _folds(X, n_splits=1)[0]
        entities = set(X.index[test].get_level_values('entity'))
        assert entities == {'A', 'C'} and len(test) == 2 * 17

    def test_period_without_complete_series(self):
        X, _ = build_temporal_hierarchy('series', n_years=4)
        # Mars 2022 manquant : aucune série complète en 2022, pli sans ligne de test
        dates, levels = X.index.get_level_values('date'), X.index.get_level_values('level')
        X = X[~((levels == 'month') & (dates == pd.Timestamp('2022-03-01')))]
        with pytest.warns(UserWarning, match='The series does not hold'):
            with pytest.raises(ValueError, match='Fold 0 has no test row'):
                _folds(X, n_splits=2)

    def test_too_few_periods_once_the_last_is_left_out(self):
        X = _without_last_months(build_temporal_hierarchy('series', n_years=3)[0], 1)
        with pytest.raises(ValueError, match='its incomplete last period is left out'):
            _folds(X, n_splits=2)


class TestTestIndices:
    """Dates opening folds on the period holding them."""

    def test_dates_open_folds_in_the_requested_order(self):
        X, _ = build_temporal_hierarchy('panel', n_years=4)
        folds = _folds(X, test_indices=['2023-06-15', pd.Timestamp('2021-12-31'), pd.Period('2022-03', 'M')])
        assert [_years(X, test) for _, test in folds] == [[2023], [2021], [2022]]
        assert [_years(X, train) for train, _ in folds] == [[2020, 2021, 2022], [2020], [2020, 2021]]

    def test_single_date_and_several_periods_cut_at_the_end(self):
        X, _ = build_temporal_hierarchy('series', n_years=4)
        (_, test), = _folds(X, test_indices='2022-01-01', test_periods=3)
        assert _years(X, test) == [2022, 2023]

    def test_date_in_the_incomplete_last_period(self):
        X = _without_last_months(build_temporal_hierarchy('series', n_years=4)[0], 3)
        with pytest.raises(ValueError, match='is incomplete'):
            _folds(X, test_indices=['2023-02-01'])

    def test_date_outside_X(self):
        X, _ = build_temporal_hierarchy('series', n_years=3)
        with pytest.raises(ValueError, match='holds no row of X'):
            _folds(X, test_indices=['2030-01-01'])

    def test_date_with_an_origin(self):
        X, _ = build_temporal_hierarchy('series', n_years=4)
        months = X[X.index.get_level_values('level') == 'month']
        (_, test), = _folds(months, test_indices=['2022-02-01'], temporal_origin='2019-10-01')
        dates = months.index.get_level_values('date')[test]
        assert (dates.min(), dates.max()) == (pd.Timestamp('2021-10-01'), pd.Timestamp('2022-09-01'))

    @pytest.mark.parametrize('test_indices', [[12, 30], [('month', '2022-01-01')]], ids=['positions', 'tuples'])
    def test_positions_and_tuples_refused(self, test_indices):
        X, _ = build_temporal_hierarchy('series', n_years=3)
        with pytest.raises(ValueError, match='takes dates as test_indices'):
            PeriodOutOfSampleSplit(TEMPORAL_HIERARCHY, test_indices=test_indices).split(X)

    def test_unreadable_date(self):
        X, _ = build_temporal_hierarchy('series', n_years=3)
        with pytest.raises(ValueError, match='must hold dates'):
            _folds(X, test_indices=['not a date'])

    @pytest.mark.parametrize('unit', DATETIME_UNITS)
    def test_resolution_and_time_zone(self, unit):
        X, _ = build_temporal_hierarchy('series', n_years=3)
        X = with_datetime_resolution(X, unit)
        aware = X.set_axis(X.index.set_levels(X.index.levels[-1].tz_localize('Europe/Paris'), level='date'))
        (_, test), = _folds(aware, test_indices=[pd.Timestamp('2022-07-01').as_unit('ns')])
        assert _years(aware, test) == [2022] and len(test) == 17


class TestMaxTrainSize:
    """Rolling window of fine steps before the gap."""

    def test_window_keeps_the_nodes_inside_it(self):
        X, _ = build_temporal_hierarchy('series', n_years=4)
        train, _ = _folds(X, n_splits=1, gap=2, max_train_size=12)[0]
        trained = X.index[train]
        levels = trained.get_level_values('level')
        dates = trained.get_level_values('date')
        # Douze mois de novembre 2021 à octobre 2022 ; trimestres entiers dedans ; aucune année
        assert (dates[levels == 'month'].min(), dates[levels == 'month'].max()) == (
            pd.Timestamp('2021-11-01'), pd.Timestamp('2022-10-01'))
        assert dates[levels == 'quarter'].tolist() == [pd.Timestamp('2022-01-01'), pd.Timestamp('2022-04-01'),
                                                       pd.Timestamp('2022-07-01')]
        assert 'year' not in set(levels)

    def test_window_of_whole_years(self):
        X, _ = build_temporal_hierarchy('series', n_years=4, freq='ME')
        train, _ = _folds(X, n_splits=1, max_train_size=24)[0]
        assert _years(X, train) == [2021, 2022] and len(train) == 2 * 17

    @pytest.mark.parametrize('max_train_size', [0, 1.5, True])
    def test_invalid(self, max_train_size):
        X, _ = build_temporal_hierarchy('series', n_years=3)
        with pytest.raises(ValueError, match='max_train_size must be an integer >= 1'):
            PeriodOutOfSampleSplit(TEMPORAL_HIERARCHY, max_train_size=max_train_size).split(X)
