"""Unit tests of ``test_size`` given as a period alias (``tsforecast.crossvals._periods``).

Every splitter of ``tsforecast.crossvals`` with ``test_size='YE'`` (or
``'2QE'``, ``'YE-JUN'``, ``'QS-JUL'``): golden folds on month-start, month-end,
quarter-start and quarter-end grids; the incomplete last period left out;
``gap`` and ``max_train_size`` counted in rows; holes inside a period;
``test_indices`` (dates, positions, tuples, incomplete period refused);
unbalanced panels (entity partially present, absent, starting inside the test);
per-entity variants (completeness judged on each entity); in-sample variants;
``PeriodIndex``; invalid parameters and data; resolution of the dates and
shuffled rows.
"""
# Importation des modules
import warnings

import numpy as np
import pandas as pd
import pytest

from tests.support.perturbations import DATETIME_UNITS, shuffle_rows, with_datetime_resolution
from tsforecast.crossvals import (
    PanelInSampleSplit,
    PanelInSampleSplitPerEntity,
    PanelOutOfSampleSplit,
    PanelOutOfSampleSplitPerEntity,
    TSInSampleSplit,
    TSOutOfSampleSplit,
)


# Fonction auxiliaire de construction d'une série
def _series(start, periods, freq='MS'):
    """Series of ``periods`` dates of ``freq`` from ``start``, values 0, 1, 2..."""
    return pd.Series(np.arange(periods, dtype=float), index=pd.date_range(start, periods=periods, freq=freq))


# Fonction auxiliaire de construction d'un panel mensuel
def _panel(spans):
    """Monthly panel ``{entity: (first month, number of months)}``, entities in the given order."""
    # Index de chaque entité, concaténés dans l'ordre donné
    keys = [
        (entity, date)
        for entity, (start, periods) in spans.items()
        for date in pd.date_range(start, periods=periods, freq='MS')
    ]
    index = pd.MultiIndex.from_tuples(keys, names=['entity', 'date'])
    return pd.DataFrame({'v': np.arange(len(index), dtype=float)}, index=index)


# Fonction auxiliaire des plis en listes
def _lists(folds):
    """Folds as lists of positions."""
    return [(train.tolist(), test.tolist()) for train, test in folds]


# Fonction auxiliaire de description d'un ensemble de lignes de panel
def _spans(X, positions):
    """Dictionary entity -> (first month, last month) of the rows at ``positions``."""
    rows = X.index[positions]
    frame = pd.DataFrame({'entity': rows.get_level_values(0), 'date': rows.get_level_values(1)})
    return {
        entity: (group['date'].min().strftime('%Y-%m'), group['date'].max().strftime('%Y-%m'))
        for entity, group in frame.groupby('entity', sort=True)
    }


# Panel déséquilibré : A complet jusqu'en 2024, B s'arrête en mai 2024, C fin 2023
UNBALANCED = {'A': ('2021-01-01', 48), 'B': ('2021-01-01', 41), 'C': ('2021-01-01', 36)}


class TestTimeSeries:
    """Calendar periods of a single time series."""

    @pytest.mark.parametrize('freq', ['MS', 'ME'])
    def test_last_complete_years_on_monthly_grids(self, freq):
        X = _series('2021-01-01', 48, freq)
        folds = _lists(TSOutOfSampleSplit(n_splits=2, test_size='YE').split(X))
        assert folds == [(list(range(24)), list(range(24, 36))), (list(range(36)), list(range(36, 48)))]

    @pytest.mark.parametrize('freq', ['QS', 'QE'])
    def test_last_complete_years_on_quarterly_grids(self, freq):
        X = _series('2021-01-01', 16, freq)
        folds = _lists(TSOutOfSampleSplit(n_splits=2, test_size='YE').split(X))
        assert [test for _, test in folds] == [[8, 9, 10, 11], [12, 13, 14, 15]]

    def test_incomplete_last_year_is_left_out(self):
        # Janvier 2021 à septembre 2024 : 2024 inachevée, ni apprise ni testée
        X = _series('2021-01-01', 45)
        folds = _lists(TSOutOfSampleSplit(n_splits=2, test_size='YE').split(X))
        assert folds == [(list(range(12)), list(range(12, 24))), (list(range(24)), list(range(24, 36)))]

    @pytest.mark.parametrize(('freq', 'periods', 'complete'), [('QE', 15, False), ('QS', 16, True), ('QE', 16, True)])
    def test_completeness_on_start_and_end_labelled_grids(self, freq, periods, complete):
        # QE jusqu'au 30 septembre 2024 : inachevée ; QS jusqu'au 1er octobre 2024 : achevée
        X = _series('2021-01-01', periods, freq)
        last_year = X.index[-1].year if complete else X.index[-1].year - 1
        _, test = list(TSOutOfSampleSplit(n_splits=2, test_size='YE').split(X))[-1]
        assert set(X.index[test].year) == {last_year}

    def test_semesters(self):
        X = _series('2023-01-01', 24)
        folds = _lists(TSOutOfSampleSplit(n_splits=3, test_size='2QE').split(X))
        assert [test for _, test in folds] == [list(range(6, 12)), list(range(12, 18)), list(range(18, 24))]

    def test_fiscal_years_ending_in_june(self):
        X = _series('2021-07-31', 36, 'ME')
        folds = _lists(TSOutOfSampleSplit(n_splits=2, test_size='YE-JUN').split(X))
        assert [test for _, test in folds] == [list(range(12, 24)), list(range(24, 36))]

    def test_quarters_anchored_in_july_are_calendar_quarters(self):
        X = _series('2024-01-01', 12)
        folds = _lists(TSOutOfSampleSplit(n_splits=2, test_size='QS-JUL').split(X))
        assert [test for _, test in folds] == [[6, 7, 8], [9, 10, 11]]

    def test_gap_and_rolling_window_count_rows(self):
        X = _series('2021-01-01', 48)
        gap = _lists(TSOutOfSampleSplit(n_splits=2, test_size='YE', gap=2).split(X))
        assert [train for train, _ in gap] == [list(range(22)), list(range(34))]
        rolling = _lists(TSOutOfSampleSplit(n_splits=2, test_size='YE', max_train_size=6).split(X))
        assert [train for train, _ in rolling] == [list(range(18, 24)), list(range(30, 36))]

    def test_hole_inside_a_tested_period(self):
        X = _series('2021-01-01', 48).drop(pd.Timestamp('2023-05-01'))
        _, test = list(TSOutOfSampleSplit(n_splits=2, test_size='YE').split(X))[0]
        assert test.tolist() == list(range(24, 35))

    def test_period_index(self):
        X = _series('2021-01-01', 48)
        periods = X.set_axis(X.index.to_period('M'))
        assert _lists(TSOutOfSampleSplit(n_splits=2, test_size='YE').split(periods)) == _lists(
            TSOutOfSampleSplit(n_splits=2, test_size='YE').split(X)
        )

    def test_get_n_splits_reads_the_parameters_only(self):
        assert TSOutOfSampleSplit(n_splits=3, test_size='YE').get_n_splits() == 3
        assert TSOutOfSampleSplit(test_size='YE', test_indices=['2023-01-01', '2024-01-01']).get_n_splits() == 2


class TestTestIndices:
    """A test index opens a fold on the period holding its row."""

    def test_date_tests_its_whole_period(self):
        X = _series('2021-01-01', 48)
        folds = _lists(TSOutOfSampleSplit(test_size='YE', test_indices=['2023-05-01']).split(X))
        assert folds == [(list(range(24)), list(range(24, 36)))]

    def test_positions_in_date_order(self):
        X = _series('2021-01-01', 48)
        folds = _lists(TSOutOfSampleSplit(test_size='YE', test_indices=[40, 13]).split(X))
        assert [test for _, test in folds] == [list(range(12, 24)), list(range(36, 48))]

    def test_incomplete_period_refused(self):
        X = _series('2021-01-01', 45)
        with pytest.raises(ValueError, match='incomplete'):
            list(TSOutOfSampleSplit(test_size='YE', test_indices=['2024-02-01']).split(X))

    def test_unknown_date_refused(self):
        X = _series('2021-01-01', 48)
        with pytest.raises(ValueError, match='not found'):
            list(TSOutOfSampleSplit(test_size='YE', test_indices=['2030-01-01']).split(X))

    def test_position_out_of_range(self):
        X = _series('2021-01-01', 48)
        with pytest.raises(ValueError, match='beyond data length'):
            list(TSOutOfSampleSplit(test_size='YE', test_indices=[60]).split(X))


class TestPanel:
    """Common calendar periods of an unbalanced panel."""

    def test_entities_partially_present_or_absent(self):
        X = _panel(UNBALANCED)
        with pytest.warns(UserWarning, match="Entity 'C' has no row in the test period") as record:
            folds = list(PanelOutOfSampleSplit(n_splits=2, test_size='YE').split(X))
        # Un seul avertissement : C, absente de 2024
        assert len(record) == 1
        # 2023 : les trois entités ; 2024 : A en entier, B de janvier à mai
        assert _spans(X, folds[0][1]) == {e: ('2023-01', '2023-12') for e in 'ABC'}
        assert _spans(X, folds[1][1]) == {'A': ('2024-01', '2024-12'), 'B': ('2024-01', '2024-05')}
        # C apprend sur toutes ses dates, antérieures au test de 2024
        assert _spans(X, folds[1][0]) == {e: ('2021-01', '2023-12') for e in 'ABC'}

    def test_completeness_read_on_the_union_of_the_entities(self):
        # B seule s'arrête en mai 2024, mais A achève l'année : 2024 est testée
        X = _panel({'A': ('2021-01-01', 48), 'B': ('2021-01-01', 41)})
        _, test = list(PanelOutOfSampleSplit(n_splits=2, test_size='YE').split(X))[-1]
        assert _spans(X, test) == {'A': ('2024-01', '2024-12'), 'B': ('2024-01', '2024-05')}

    def test_gap_per_entity(self):
        X = _panel(UNBALANCED)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            train, _ = list(PanelOutOfSampleSplit(n_splits=2, test_size='YE', gap=1).split(X))[-1]
        assert _spans(X, train) == {'A': ('2021-01', '2023-11'), 'B': ('2021-01', '2023-11'), 'C': ('2021-01', '2023-11')}

    def test_tested_entity_without_training_refused(self):
        X = _panel({'A': ('2021-01-01', 48), 'D': ('2024-03-01', 10)})
        # D, absente de 2023, est signalée au premier pli ; testée en 2024 sans aucune date antérieure
        with pytest.warns(UserWarning, match="Entity 'D' has no row"):
            with pytest.raises(ValueError, match="No training data for the group 'D'"):
                list(PanelOutOfSampleSplit(n_splits=2, test_size='YE').split(X))

    def test_date_index_holds_every_entity(self):
        X = _panel(UNBALANCED)
        (train, test), = PanelOutOfSampleSplit(test_size='YE', test_indices=['2023-03-01']).split(X)
        assert _spans(X, test) == {e: ('2023-01', '2023-12') for e in 'ABC'}
        assert _spans(X, train) == {e: ('2021-01', '2022-12') for e in 'ABC'}

    def test_tuple_index_holds_its_entity(self):
        X = _panel(UNBALANCED)
        (train, test), = PanelOutOfSampleSplit(test_size='YE', test_indices=[('B', '2023-03-01')]).split(X)
        assert _spans(X, test) == {'B': ('2023-01', '2023-12')}
        assert _spans(X, train) == {'B': ('2021-01', '2022-12')}

    def test_shuffled_rows(self):
        X = _panel(UNBALANCED)
        shuffled = shuffle_rows(X, seed=3)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            expected = list(PanelOutOfSampleSplit(n_splits=2, test_size='YE').split(X))
            folds = list(PanelOutOfSampleSplit(n_splits=2, test_size='YE').split(shuffled))
        for (train, test), (train_s, test_s) in zip(expected, folds):
            assert set(shuffled.index[test_s]) == set(X.index[test])
            assert set(shuffled.index[train_s]) == set(X.index[train])


class TestPerEntity:
    """Complete periods judged on the dates of each entity."""

    def test_each_entity_tests_its_own_complete_years(self):
        X = _panel(UNBALANCED)
        folds = list(PanelOutOfSampleSplitPerEntity(n_splits=2, test_size='YE').split(X))
        assert [_spans(X, test) for _, test in folds] == [
            {'A': ('2023-01', '2023-12')}, {'B': ('2022-01', '2022-12')}, {'C': ('2022-01', '2022-12')},
            {'A': ('2024-01', '2024-12')}, {'B': ('2023-01', '2023-12')}, {'C': ('2023-01', '2023-12')},
        ]

    def test_entity_too_short_is_left_out(self):
        X = _panel({'A': ('2021-01-01', 48), 'B': ('2023-01-01', 20)})
        with pytest.warns(UserWarning, match="Entity 'B' is too short"):
            folds = list(PanelOutOfSampleSplitPerEntity(n_splits=2, test_size='YE').split(X))
        assert [list(_spans(X, test)) for _, test in folds] == [['A'], ['A']]

    def test_in_sample_keeps_the_period_of_each_held_date(self):
        X = _panel({'A': ('2021-01-01', 48), 'C': ('2021-01-01', 24)})
        splitter = PanelInSampleSplitPerEntity(test_size='YE', test_indices=['2022-03-01', '2024-02-01'])
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            folds = list(splitter.split(X))
        # C ne porte que mars 2022 : son pli teste toute l'année 2022, pas une seule ligne
        assert [_spans(X, test) for _, test in folds] == [
            {'A': ('2022-01', '2024-12')}, {'C': ('2022-01', '2022-12')}
        ]
        assert len(folds[0][1]) == 24


class TestInSample:
    """In-sample folds on complete periods."""

    def test_last_complete_period(self):
        X = _series('2021-01-01', 45)
        assert _lists(TSInSampleSplit(test_size='YE').split(X)) == [(list(range(36)), list(range(24, 36)))]

    def test_union_of_the_requested_periods(self):
        X = _series('2021-01-01', 45)
        (train, test), = TSInSampleSplit(test_size='YE', test_indices=['2021-04-01', '2023-02-01']).split(X)
        assert test.tolist() == list(range(12)) + list(range(24, 36))
        assert train.tolist() == list(range(36))

    def test_window_covers_the_test_period(self):
        X = _series('2021-01-01', 45)
        (train, _), = TSInSampleSplit(test_size='YE', max_train_size=5).split(X)
        assert train.tolist() == list(range(24, 36))

    def test_panel(self):
        X = _panel(UNBALANCED)
        with pytest.warns(UserWarning, match="Entity 'C' has no row"):
            (train, test), = PanelInSampleSplit(test_size='YE').split(X)
        assert _spans(X, test) == {'A': ('2024-01', '2024-12'), 'B': ('2024-01', '2024-05')}
        assert _spans(X, train) == {'A': ('2021-01', '2024-12'), 'B': ('2021-01', '2024-05'), 'C': ('2021-01', '2023-12')}

    def test_no_complete_period(self):
        with pytest.raises(ValueError, match='Too many splits=1'):
            list(TSInSampleSplit(test_size='YE').split(_series('2024-01-01', 5)))


class TestErrors:
    """Invalid aliases and data without dates."""

    @pytest.mark.parametrize('test_size', ['XX', True, 0, 1.5])
    def test_invalid_test_size(self, test_size):
        with pytest.raises(ValueError, match='test_size must be a positive integer, a period alias'):
            TSOutOfSampleSplit(test_size=test_size).split(_series('2021-01-01', 48))

    @pytest.mark.parametrize(
        'X',
        [np.arange(48.0).reshape(-1, 1), pd.Series(np.arange(48.0)), pd.Series(1.0, index=[f'd{i:02d}' for i in range(48)])],
        ids=['array', 'integer-index', 'labels'],
    )
    def test_data_without_dates(self, X):
        with pytest.raises(ValueError, match='needs dates'):
            list(TSOutOfSampleSplit(n_splits=2, test_size='YE').split(X))

    def test_undetectable_grid(self):
        with pytest.raises(ValueError, match='no regular grid can be detected'):
            list(TSInSampleSplit(test_size='YE').split(_series('2024-01-01', 1)))

    def test_too_many_splits(self):
        with pytest.raises(ValueError, match='Too many splits=2 for the number of complete test periods=2'):
            list(TSOutOfSampleSplit(n_splits=2, test_size='YE').split(_series('2021-01-01', 24)))


class TestDatetimeResolution:
    """Folds do not depend on how the dates are stored."""

    @pytest.mark.parametrize('unit', DATETIME_UNITS)
    @pytest.mark.parametrize(
        ('splitter', 'data'),
        [
            (TSOutOfSampleSplit(n_splits=2, test_size='YE', gap=1), 'series'),
            (TSInSampleSplit(test_size='YE-JUN'), 'series'),
            (PanelOutOfSampleSplit(n_splits=2, test_size='YE'), 'panel'),
            (PanelOutOfSampleSplitPerEntity(n_splits=2, test_size='YE'), 'panel'),
        ],
        ids=['ts-out', 'ts-in', 'panel-out', 'per-entity'],
    )
    def test_folds(self, splitter, data, unit):
        X = _series('2021-01-01', 45) if data == 'series' else _panel(UNBALANCED)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            expected = _lists(splitter.split(with_datetime_resolution(X, 'ns')))
            folds = _lists(splitter.split(with_datetime_resolution(X, unit)))
        assert folds == expected
