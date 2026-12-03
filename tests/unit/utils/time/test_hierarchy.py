"""Unit tests of ``tsforecast.utils.time.hierarchy``: the calendar of temporal hierarchies.

``parse_temporal_hierarchy`` (ordering, nested and grouped levels, malformed
mappings), ``period_bounds`` (one period per group of dates, any order,
repetitions, anchors and multipliers, ``origin``, resolution of the dates),
``TemporalCalendar`` (calendar periods of start- and end-labelled grids, hourly
and weekly grids, ``origin``, dating of the aggregates, grids that cannot carry
the hierarchy, date resolution), ``temporal_level_codes`` and ``fine_frequency``.
"""
# Importation des modules
import numpy as np
import pandas as pd
import pytest

from tests.support.perturbations import DATETIME_UNITS
from tsforecast.utils.time import (
    TemporalCalendar,
    fine_frequency,
    parse_temporal_hierarchy,
    period_bounds,
    temporal_level_codes,
)

# Hiérarchie temporelle mensuelle de référence
MONTHLY = {'year': 12, 'quarter': 3, 'month': 1}


class TestParseTemporalHierarchy:
    """Reading of the ``{name: number of fine steps}`` mapping."""

    def test_levels_sorted_most_aggregated_first(self):
        spec = parse_temporal_hierarchy({'month': 1, 'year': 12, 'quarter': 3})
        assert spec.levels == ('year', 'quarter', 'month')
        assert spec.steps == (12, 3, 1)
        assert (spec.period_steps, spec.finest) == (12, 'month')
        assert spec.counts().tolist() == [1, 4, 12]
        assert spec.offsets().tolist() == [0, 1, 5]

    def test_grouped_levels_accepted(self):
        spec = parse_temporal_hierarchy({'year': 12, 'four_months': 4, 'quarter': 3, 'month': 1})
        assert spec.levels == ('year', 'four_months', 'quarter', 'month')

    def test_numpy_integers_accepted(self):
        assert parse_temporal_hierarchy({'year': np.int64(4), 'quarter': 1}).steps == (4, 1)

    @pytest.mark.parametrize(
        ('hierarchy', 'message'),
        [
            ({}, 'non-empty'),
            ([('year', 12)], 'non-empty'),
            ({'year': 12, '': 1}, 'non-empty strings'),
            ({'year': 12, 3: 1}, 'non-empty strings'),
            ({'year': 0, 'month': 1}, 'positive integer'),
            ({'year': 1.5, 'month': 1}, 'positive integer'),
            ({'year': True, 'month': 1}, 'positive integer'),
            ({'year': 12, 'quarter': 3}, 'covering 1 step'),
            ({'year': 12, 'annual': 12, 'month': 1}, 'same number of steps'),
            ({'year': 12, 'five': 5, 'month': 1}, 'divide'),
        ],
    )
    def test_malformed_hierarchy(self, hierarchy, message):
        with pytest.raises(ValueError, match=message):
            parse_temporal_hierarchy(hierarchy)


class TestTemporalCalendar:
    """Calendar periods, nodes and dating of the aggregates."""

    @pytest.mark.parametrize(
        ('freq', 'hierarchy', 'period_freq', 'end_labelled'),
        [
            ('MS', MONTHLY, '12MS', False),
            ('ME', MONTHLY, '12ME', True),
            ('QS-JAN', {'year': 4, 'quarter': 1}, '4QS-JAN', False),
            ('QE-DEC', {'year': 4, 'quarter': 1}, '4QE-DEC', True),
            ('h', {'day': 24, 'hour': 1}, '24h', False),
            ('W-SUN', {'four_weeks': 4, 'week': 1}, '4W-SUN', True),
        ],
    )
    def test_period_frequency_and_labelling(self, freq, hierarchy, period_freq, end_labelled):
        calendar = TemporalCalendar.build(parse_temporal_hierarchy(hierarchy), freq)
        assert (calendar.period_freq, calendar.end_labelled) == (period_freq, end_labelled)

    def test_start_labelled_grid(self):
        calendar = TemporalCalendar.build(parse_temporal_hierarchy(MONTHLY), 'MS')
        dates = pd.DatetimeIndex(['2024-01-01', '2024-04-01', '2024-11-01', '2025-01-01'])
        placement = calendar.locate(np.array([0, 1, 2, 1]), dates)
        assert placement.period_start.strftime('%Y-%m-%d').tolist() == ['2024-01-01'] * 3 + ['2025-01-01']
        # Nœuds : année, 2e trimestre, 11e mois, 1er trimestre
        assert placement.node.tolist() == [0, 2, 15, 1]
        assert placement.last.strftime('%Y-%m-%d').tolist() == ['2024-12-01', '2024-06-01', '2024-11-01', '2025-03-01']
        assert placement.first.strftime('%Y-%m-%d').tolist() == ['2024-01-01', '2024-04-01', '2024-11-01', '2025-01-01']

    def test_end_labelled_grid(self):
        calendar = TemporalCalendar.build(parse_temporal_hierarchy(MONTHLY), 'ME')
        dates = pd.DatetimeIndex(['2024-12-31', '2024-06-30', '2024-01-31'])
        placement = calendar.locate(np.array([0, 1, 2]), dates)
        assert placement.period_start.strftime('%Y-%m-%d').tolist() == ['2024-01-01'] * 3
        assert placement.node.tolist() == [0, 2, 5]
        assert placement.last.equals(dates)
        assert placement.first.strftime('%Y-%m-%d').tolist() == ['2024-01-31', '2024-04-30', '2024-01-31']

    def test_hourly_grid_has_daily_periods(self):
        calendar = TemporalCalendar.build(parse_temporal_hierarchy({'day': 24, 'hour': 1}), 'h')
        placement = calendar.locate(np.array([1, 0]), pd.DatetimeIndex(['2024-03-02 05:00', '2024-03-02 00:00']))
        assert placement.period_start.strftime('%Y-%m-%d %H').tolist() == ['2024-03-02 00'] * 2
        assert placement.node.tolist() == [1 + 5, 0]

    def test_origin_shifts_the_periods(self):
        calendar = TemporalCalendar.build(parse_temporal_hierarchy(MONTHLY), 'MS', origin='2023-10-01')
        placement = calendar.locate(np.array([2, 0]), pd.DatetimeIndex(['2024-09-01', '2024-10-01']))
        assert placement.period_start.strftime('%Y-%m-%d').tolist() == ['2023-10-01', '2024-10-01']
        assert placement.node.tolist() == [5 + 11, 0]

    def test_daily_weeks_from_a_monday_origin(self):
        calendar = TemporalCalendar.build(parse_temporal_hierarchy({'week': 7, 'day': 1}), 'D', origin='2024-01-01')
        placement = calendar.locate(np.array([0]), pd.DatetimeIndex(['2024-01-08']))
        assert placement.period_start[0] == pd.Timestamp('2024-01-08')
        assert placement.period_start[0].day_name() == 'Monday'

    def test_invalid_origin(self):
        with pytest.raises(ValueError, match='temporal_origin must be a date'):
            TemporalCalendar.build(parse_temporal_hierarchy(MONTHLY), 'MS', origin='not a date')

    @pytest.mark.parametrize(
        ('freq', 'date', 'message'),
        [
            ('MS', '2024-02-01', 'first'),
            ('ME', '2024-01-31', 'last'),
        ],
    )
    def test_misdated_aggregate(self, freq, date, message):
        calendar = TemporalCalendar.build(parse_temporal_hierarchy(MONTHLY), freq)
        with pytest.raises(ValueError, match=f"level 'quarter' is dated .* not the {message}"):
            calendar.locate(np.array([1]), pd.DatetimeIndex([date]))

    def test_date_off_the_grid(self):
        calendar = TemporalCalendar.build(parse_temporal_hierarchy(MONTHLY), 'MS')
        with pytest.raises(ValueError, match='not on the'):
            calendar.locate(np.array([2]), pd.DatetimeIndex(['2024-01-15']))

    @pytest.mark.parametrize(
        ('freq', 'hierarchy'),
        [('B', {'week': 5, 'day': 1}), ('2MS', {'year': 6, 'bimester': 1})],
    )
    def test_grid_that_does_not_tile_the_periods(self, freq, hierarchy):
        calendar = TemporalCalendar.build(parse_temporal_hierarchy(hierarchy), freq)
        # Jours ouvrés : une semaine de 5 jours ouvrés ne s'aligne pas sur l'époque ;
        # bimestres déphasés (février, avril...) : dates hors de la grille des années
        dates = pd.DatetimeIndex(['2024-05-01']) if freq == 'B' else pd.DatetimeIndex(['2024-02-01'])
        with pytest.raises(ValueError, match='cannot carry|not on the'):
            calendar.locate(np.array([1]), dates)

    @pytest.mark.parametrize('unit', DATETIME_UNITS)
    def test_resolution_does_not_change_the_placement(self, unit):
        calendar = TemporalCalendar.build(parse_temporal_hierarchy(MONTHLY), 'MS')
        dates = pd.DatetimeIndex(['2024-04-01', '2025-12-01']).as_unit(unit)
        placement = calendar.locate(np.array([1, 2]), dates)
        assert placement.node.tolist() == [2, 16]
        assert placement.period_start.equals(pd.DatetimeIndex(['2024-01-01', '2025-01-01']))


class TestPeriodBounds:
    """Calendar period of many dates at once."""

    def test_unsorted_and_repeated_dates(self):
        dates = pd.DatetimeIndex(['2024-08-31', '2023-12-31', '2024-08-31', '2024-03-31'])
        starts, ends = period_bounds(dates, 'YE')
        assert starts.strftime('%Y').tolist() == ['2024', '2023', '2024', '2024']
        assert ends.strftime('%Y-%m-%d').tolist() == ['2025-01-01', '2024-01-01', '2025-01-01', '2025-01-01']

    @pytest.mark.parametrize(
        ('frequency', 'start', 'end'),
        [
            ('YE-JUN', '2023-07-01', '2024-07-01'),
            ('QS-JUL', '2024-01-01', '2024-04-01'),
            ('2QE', '2024-01-01', '2024-07-01'),
            ('W-SUN', '2024-03-11', '2024-03-18'),
        ],
    )
    def test_anchors_and_multipliers(self, frequency, start, end):
        starts, ends = period_bounds(pd.DatetimeIndex(['2024-03-15']), frequency)
        assert (starts[0], ends[0]) == (pd.Timestamp(start), pd.Timestamp(end))

    def test_origin_of_a_multiplied_period(self):
        starts, _ = period_bounds(pd.DatetimeIndex(['2024-09-01', '2024-10-01']), '12MS', origin='2023-10-01')
        assert starts.strftime('%Y-%m').tolist() == ['2023-10', '2024-10']

    def test_one_call_per_period(self, monkeypatch):
        import tsforecast.utils.time.hierarchy as module
        calls = []
        original = module.get_period_boundaries

        def counting(*args, **kwargs):
            calls.append(args[0])
            return original(*args, **kwargs)

        monkeypatch.setattr(module, 'get_period_boundaries', counting)
        dates = pd.date_range('2020-01-01', periods=36, freq='MS')[::-1]
        period_bounds(dates, 'YE')
        assert len(calls) == 3

    @pytest.mark.parametrize('unit', DATETIME_UNITS)
    def test_resolution(self, unit):
        dates = pd.DatetimeIndex(['2024-08-31', '2023-12-31']).as_unit(unit)
        starts, ends = period_bounds(dates, 'YE')
        assert starts.equals(pd.DatetimeIndex(['2024-01-01', '2023-01-01']))
        assert ends.equals(pd.DatetimeIndex(['2025-01-01', '2024-01-01']))

    def test_empty_dates(self):
        starts, ends = period_bounds(pd.DatetimeIndex([]), 'YE')
        assert len(starts) == len(ends) == 0

    def test_missing_date(self):
        with pytest.raises(ValueError, match='missing values'):
            period_bounds(pd.DatetimeIndex(['2024-01-01', None]), 'YE')

    def test_unsupported_frequency(self):
        with pytest.raises(ValueError, match='Unsupported frequency'):
            period_bounds(pd.DatetimeIndex(['2024-01-01']), 'nope')


class TestTemporalLevelCodes:
    """Temporal level of the distinct entities of an index."""

    def test_default_level_is_the_last_before_the_date(self):
        spec = parse_temporal_hierarchy(MONTHLY)
        position, codes = temporal_level_codes(['node', 'level'], [('A', 'month'), ('A', 'year')], spec)
        assert position == 1 and codes.tolist() == [2, 0]

    @pytest.mark.parametrize('temporal_level', ['level', 0, -2])
    def test_level_by_name_or_position(self, temporal_level):
        spec = parse_temporal_hierarchy(MONTHLY)
        position, codes = temporal_level_codes(
            ['level', 'node'], [('quarter', 'A'), ('year', 'B')], spec, temporal_level
        )
        assert position == 0 and codes.tolist() == [1, 0]

    @pytest.mark.parametrize(('temporal_level', 'message'), [(5, 'not a non-date level position'),
                                                            ('nope', 'not a non-date index level')])
    def test_unknown_level(self, temporal_level, message):
        with pytest.raises(ValueError, match=message):
            temporal_level_codes(['level'], [('month',)], parse_temporal_hierarchy(MONTHLY), temporal_level)

    def test_unknown_label(self):
        with pytest.raises(ValueError, match="'week' of the temporal index level 'level'"):
            temporal_level_codes(['level'], [('month',), ('week',)], parse_temporal_hierarchy(MONTHLY))

    def test_no_level_before_the_date(self):
        with pytest.raises(ValueError, match='before the date level'):
            temporal_level_codes([], [()], parse_temporal_hierarchy(MONTHLY))


class TestFineFrequency:
    """Grid of the rows of the finest temporal level."""

    def test_read_on_the_finest_rows_of_each_series(self):
        spec = parse_temporal_hierarchy({'year': 4, 'quarter': 1})
        quarters = pd.date_range('2024-03-31', periods=4, freq='QE')
        dates = quarters.append(quarters).append(pd.DatetimeIndex(['2024-12-31']))
        entities = np.array([0] * 4 + [1] * 4 + [0])
        levels = np.array([1] * 8 + [0])
        assert fine_frequency(dates, entities, levels, spec) == 'QE-DEC'

    def test_series_on_different_grids(self):
        spec = parse_temporal_hierarchy({'year': 12, 'month': 1})
        dates = pd.date_range('2024-01-01', periods=3, freq='MS').append(
            pd.date_range('2024-01-31', periods=3, freq='ME'))
        with pytest.raises(ValueError, match='not on a common time grid'):
            fine_frequency(dates, np.array([0] * 3 + [1] * 3), np.ones(6, dtype=int), spec)

    def test_undetectable(self):
        spec = parse_temporal_hierarchy({'year': 12, 'month': 1})
        with pytest.raises(ValueError, match="grid of the finest temporal level 'month' cannot be detected.*snap_to_grid"):
            fine_frequency(pd.DatetimeIndex(['2024-01-01', '2024-01-01']), np.array([0, 1]), np.array([1, 0]), spec)
