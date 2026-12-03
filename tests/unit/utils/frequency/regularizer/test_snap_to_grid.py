"""Tests for ``snap_to_grid`` and ``IndexRegularizer.snap_to_grid``.

Each date takes the label of its period on a given grid, as pandas labels resampled
periods: last grid date at or before it on a start-positioned or unpositioned grid
(``MS``, ``QS``, ``D``, ``B``, ``h``, ``2MS``), first grid date at or after its day on an
end-positioned or weekly grid (``ME``, ``QE-NOV``, ``SME``, ``W-SUN``). Families: golden
labels per grid, publication dates varying within the month, mixed start / end positions
of a panel, entities of different frequencies, refused duplicates, ``origin`` of a
multiplied grid, ``PeriodIndex`` / ``time_col`` / ``panel_cols``, unsorted rows, input
never modified, time zones, and the unit of the dates.
"""
# Modules de base
import numpy as np
import pandas as pd
import pytest

# Utilitaires de test
from tests.support.perturbations import DATETIME_UNITS, datetime_units, with_datetime_resolution

# Objets testés
from tsforecast.utils.frequency import IndexRegularizer, diagnose_grid, snap_to_grid


# Fonction de construction d'une série sur des dates données
def _series(*dates: str) -> pd.Series:
    """Series of floats ``0.0 .. n - 1`` on the given dates."""
    return pd.Series(np.arange(len(dates), dtype=float), index=pd.DatetimeIndex(dates, name='date'))


# Fonction de lecture des dates d'un résultat
def _labels(result, fmt: str = '%Y-%m-%d') -> list:
    """Dates of the last index level of a result, formatted."""
    index = result.index
    dates = index.get_level_values(-1) if isinstance(index, pd.MultiIndex) else index
    return dates.strftime(fmt).tolist()


# Fonction de construction d'un panel de séries
def _panel(**entities: pd.Series) -> pd.Series:
    """Stack one series per entity into a (country, date) panel."""
    return pd.concat(entities, names=['country', 'date'])


class TestGoldenLabels:
    """Label of each date on each kind of grid (values computed by hand)."""

    @pytest.mark.parametrize('freq, dates, expected', [
        ('MS', ['2024-01-17', '2024-02-01', '2024-03-31'], ['2024-01-01', '2024-02-01', '2024-03-01']),
        ('ME', ['2024-01-17', '2024-02-01', '2024-03-31'], ['2024-01-31', '2024-02-29', '2024-03-31']),
        ('QS', ['2024-02-10', '2024-05-20', '2024-12-31'], ['2024-01-01', '2024-04-01', '2024-10-01']),
        ('QE-NOV', ['2024-01-10', '2024-03-01', '2024-11-30'], ['2024-02-29', '2024-05-31', '2024-11-30']),
        ('YS-JUL', ['2023-08-01', '2024-07-15', '2026-01-01'], ['2023-07-01', '2024-07-01', '2025-07-01']),
        ('SME', ['2024-01-03', '2024-01-20', '2024-02-15'], ['2024-01-15', '2024-01-31', '2024-02-15']),
        ('W-SUN', ['2024-04-29', '2024-05-08', '2024-05-13'], ['2024-05-05', '2024-05-12', '2024-05-19']),
    ], ids=['MS', 'ME', 'QS', 'QE-NOV', 'YS-JUL', 'SME', 'W-SUN'])
    def test_calendar_grids(self, freq, dates, expected):
        """Start grids take the period start, end and weekly grids the period end."""
        assert _labels(snap_to_grid(_series(*dates), freq)) == expected

    def test_weekly_grid_labels_the_week_by_its_sunday(self):
        """Monday 29 April and Wednesday 8 May fall in the weeks ending 5 and 12 May."""
        result = snap_to_grid(_series('2024-04-29', '2024-05-08'), 'W-SUN')
        assert _labels(result, '%Y-%m-%d %a') == ['2024-05-05 Sun', '2024-05-12 Sun']

    def test_hourly_grid_truncates_the_minutes(self):
        """10:37 and 12:01 become 10:00 and 12:00."""
        result = snap_to_grid(_series('2024-05-01 10:37', '2024-05-01 12:01'), 'h')
        assert _labels(result, '%H:%M') == ['10:00', '12:00']

    def test_quarter_hour_grid(self):
        """A multiplied intraday grid is aligned on the clock: 10:00, 10:15, 10:30, 10:45."""
        result = snap_to_grid(_series('2024-05-01 10:07', '2024-05-01 10:22', '2024-05-01 10:59'), '15min')
        assert _labels(result, '%H:%M') == ['10:00', '10:15', '10:45']

    def test_daily_grid_sets_the_time_to_midnight(self):
        """Times of day are dropped on a daily grid."""
        result = snap_to_grid(_series('2024-05-01 10:37', '2024-05-02 23:59'), 'D')
        assert _labels(result, '%Y-%m-%d %H:%M') == ['2024-05-01 00:00', '2024-05-02 00:00']

    def test_business_day_grid_moves_a_weekend_to_the_friday(self):
        """A Saturday observation takes the label of the Friday, a Monday stays."""
        result = snap_to_grid(_series('2024-05-02', '2024-05-04', '2024-05-06 09:00'), 'B')
        assert _labels(result, '%Y-%m-%d %a') == ['2024-05-02 Thu', '2024-05-03 Fri', '2024-05-06 Mon']

    def test_end_grid_reads_the_day_of_the_date(self):
        """31 January at 10:37 stays in January on an end-of-month grid."""
        assert _labels(snap_to_grid(_series('2024-01-31 10:37'), 'ME')) == ['2024-01-31']

    def test_start_grid_with_a_time_of_day(self):
        """1 January at 10:37 is labelled 1 January at midnight."""
        result = snap_to_grid(_series('2024-01-01 10:37'), 'MS')
        assert _labels(result, '%Y-%m-%d %H:%M') == ['2024-01-01 00:00']

    def test_package_code_uses_the_pandas_alias(self):
        """``'M'`` is read as ``'ME'``, its pandas alias."""
        assert _labels(snap_to_grid(_series('2024-01-17'), 'M')) == ['2024-01-31']

    def test_dates_already_on_the_grid_are_unchanged(self):
        """Snapping a regular grid onto itself changes nothing."""
        series = pd.Series(np.arange(6.0), index=pd.date_range('2024-01-31', periods=6, freq='ME'))
        pd.testing.assert_series_equal(snap_to_grid(series, 'ME'), series, check_freq=False)


class TestPublicationDates:
    """Monthly data dated by a publication day that varies from month to month."""

    @staticmethod
    def _published() -> pd.Series:
        """Twelve monthly values published between the 3rd and the 9th of the month."""
        days = [3, 5, 4, 9, 6, 3, 8, 5, 4, 7, 6, 5]
        dates = [f'2023-{month:02d}-{day:02d}' for month, day in enumerate(days, start=1)]
        return _series(*dates)

    def test_detection_gives_no_usable_grid(self):
        """Before snapping, the diagnosis reads no position: every date is off the grid."""
        diagnosis = diagnose_grid(self._published())
        assert not diagnosis.is_regular

    def test_snapped_series_is_regular(self):
        """After snapping on ``'MS'`` the series is a complete month-start grid."""
        snapped = snap_to_grid(self._published(), 'MS')
        assert snapped.index.equals(pd.date_range('2023-01-01', periods=12, freq='MS', name='date'))
        assert diagnose_grid(snapped).is_regular

    def test_values_are_kept_in_their_row(self):
        """Only the dates change: values and their order are those of the input."""
        snapped = snap_to_grid(self._published(), 'MS')
        np.testing.assert_array_equal(snapped.to_numpy(), self._published().to_numpy())


class TestPanels:
    """Mixed positions, different frequencies and several entity levels."""

    def test_mixed_positions_are_harmonized(self):
        """A month-start entity and a month-end entity share the ``'MS'`` grid after snapping."""
        panel = _panel(
            FR=pd.Series(np.arange(3.0), index=pd.date_range('2024-01-01', periods=3, freq='MS')),
            DE=pd.Series(np.arange(3.0), index=pd.date_range('2024-01-31', periods=3, freq='ME')),
        )
        snapped = snap_to_grid(panel, 'MS')
        assert _labels(snapped) == ['2024-01-01', '2024-02-01', '2024-03-01'] * 2
        assert diagnose_grid(snapped).frequency == 'MS'

    def test_two_entities_may_share_a_label(self):
        """Duplicates are only refused within one entity."""
        panel = _panel(FR=_series('2024-01-03'), DE=_series('2024-01-25'))
        assert _labels(snap_to_grid(panel, 'MS')) == ['2024-01-01', '2024-01-01']

    def test_finer_entity_on_a_coarser_grid_is_refused(self):
        """Monthly and quarterly entities on ``'QS'``: the monthly one would be aggregated."""
        panel = _panel(
            FR=pd.Series(np.arange(6.0), index=pd.date_range('2024-01-01', periods=6, freq='MS')),
            DE=pd.Series(np.arange(2.0), index=pd.date_range('2024-01-01', periods=2, freq='QS')),
        )
        with pytest.raises(ValueError, match=r"same period of the 'QS' grid: \('FR'"):
            snap_to_grid(panel, 'QS')

    def test_coarser_entity_on_a_finer_grid_keeps_its_dates(self):
        """A quarterly entity snapped on ``'MS'`` keeps one row per quarter (no densification)."""
        panel = _panel(DE=pd.Series(np.arange(2.0), index=pd.date_range('2024-03-31', periods=2, freq='QE')))
        assert _labels(snap_to_grid(panel, 'MS')) == ['2024-03-01', '2024-06-01']

    def test_three_level_panel(self):
        """Entity levels and names are kept."""
        panel = pd.concat(
            {('FR', 'x'): _series('2024-01-17', '2024-02-15'), ('DE', 'x'): _series('2024-01-31')},
            names=['country', 'sector', 'date'],
        )
        result = snap_to_grid(panel, 'MS')
        assert result.index.names == ['country', 'sector', 'date']
        assert result.index.get_level_values(0).tolist() == ['FR', 'FR', 'DE']

    def test_unsorted_rows_keep_their_order(self):
        """Rows are not sorted: each keeps its place."""
        panel = _panel(FR=_series('2024-02-15', '2024-01-17'), DE=_series('2024-01-31'))
        assert _labels(snap_to_grid(panel, 'MS')) == ['2024-02-01', '2024-01-01', '2024-01-01']


class TestDuplicates:
    """Snapping never aggregates."""

    def test_two_dates_of_one_month_are_refused(self):
        """3 and 25 January both fall in January."""
        with pytest.raises(ValueError, match="same period of the 'MS' grid"):
            snap_to_grid(_series('2024-01-03', '2024-01-25', '2024-03-01'), 'MS')

    def test_message_lists_the_label_and_the_original_dates(self):
        """The message names the shared label and the dates snapped onto it."""
        with pytest.raises(ValueError, match=r"2024-01-01.*<- 2024-01-03 00:00:00, 2024-01-25 00:00:00"):
            snap_to_grid(_series('2024-01-03', '2024-01-25'), 'MS')

    def test_message_points_to_aggregation(self):
        """The message names the tools that aggregate."""
        with pytest.raises(ValueError, match='FrequencyConverter'):
            snap_to_grid(_series('2024-01-03', '2024-01-25'), 'MS')

    def test_message_lists_at_most_five_labels(self):
        """Seven shared labels: five described, the rest counted."""
        dates = [f'2024-{month:02d}-{day:02d}' for month in range(1, 8) for day in (3, 20)]
        with pytest.raises(ValueError, match=r'\(\+2 more\)'):
            snap_to_grid(_series(*dates), 'MS')


class TestMultipliedGrid:
    """Phase of a multiplied grid: the earliest date, or ``origin``."""

    def test_grid_starts_with_the_period_of_the_earliest_date(self):
        """``'2MS'`` from February: blocks February-March, April-May."""
        result = snap_to_grid(_series('2024-02-10', '2024-04-20', '2024-06-02'), '2MS')
        assert _labels(result) == ['2024-02-01', '2024-04-01', '2024-06-01']

    def test_origin_sets_the_phase(self):
        """With ``origin='2023-01-01'`` the blocks are January-February, March-April."""
        result = snap_to_grid(_series('2024-02-10', '2024-03-20', '2024-05-02'), '2MS', origin='2023-01-01')
        assert _labels(result) == ['2024-01-01', '2024-03-01', '2024-05-01']

    def test_origin_after_the_data(self):
        """An origin later than every date still sets the phase."""
        result = snap_to_grid(_series('2024-02-10', '2024-03-20'), '2MS', origin='2030-01-01')
        assert _labels(result) == ['2024-01-01', '2024-03-01']

    def test_origin_off_the_grid_is_refused(self):
        """The origin must be a date of the grid."""
        with pytest.raises(ValueError, match="origin 2023-01-15 00:00:00 is not a date of the '2MS' grid"):
            snap_to_grid(_series('2024-02-10'), '2MS', origin='2023-01-15')

    def test_daily_multiple_is_aligned_on_the_epoch(self):
        """``'3D'`` blocks are counted from 1 January 1970: 2023-12-31 and 2024-01-03 start blocks."""
        result = snap_to_grid(_series('2024-01-02', '2024-01-05'), '3D')
        assert _labels(result) == ['2023-12-31', '2024-01-03']

    def test_end_labelled_multiplied_grid(self):
        """``'2ME'`` from January: blocks ending in January, March..."""
        result = snap_to_grid(_series('2024-01-10', '2024-02-20', '2024-04-02'), '2ME')
        assert _labels(result) == ['2024-01-31', '2024-03-31', '2024-05-31']


class TestInputs:
    """Index kinds, columns, empty data and invalid inputs."""

    def test_period_index_comes_back_as_periods(self):
        """A daily ``PeriodIndex`` snapped on ``'W-SUN'`` stays a daily ``PeriodIndex``."""
        series = pd.Series([1.0, 2.0], index=pd.PeriodIndex(['2024-05-01', '2024-05-08'], freq='D'))
        result = snap_to_grid(series, 'W-SUN')
        assert isinstance(result.index, pd.PeriodIndex)
        assert result.index.astype(str).tolist() == ['2024-05-05', '2024-05-12']

    def test_time_and_panel_columns_are_restored(self):
        """Long frame in, long frame out, with snapped dates."""
        frame = pd.DataFrame({
            'country': ['FR', 'FR', 'DE'],
            'date': pd.to_datetime(['2024-01-17', '2024-02-15', '2024-01-31']),
            'x': [1.0, 2.0, 3.0],
        })
        result = snap_to_grid(frame, 'MS', time_col='date', panel_cols=['country'])
        assert result.columns.tolist() == ['country', 'date', 'x']
        assert result['date'].dt.strftime('%Y-%m-%d').tolist() == ['2024-01-01', '2024-02-01', '2024-01-01']

    def test_dataframe_columns_are_kept(self):
        """Every column of a DataFrame is carried unchanged."""
        frame = pd.DataFrame({'a b': [1.0, 2.0], 'é': ['u', 'v']}, index=pd.to_datetime(['2024-01-17', '2024-02-15']))
        result = snap_to_grid(frame, 'MS')
        pd.testing.assert_frame_equal(result.reset_index(drop=True), frame.reset_index(drop=True))

    def test_input_is_not_modified(self):
        """The caller's object is left untouched."""
        series = _series('2024-01-17', '2024-02-15')
        snapshot = series.copy()
        snap_to_grid(series, 'MS')
        pd.testing.assert_series_equal(series, snapshot)

    def test_empty_series_is_returned_empty(self):
        """No date, nothing to snap."""
        assert len(snap_to_grid(_series(), 'MS')) == 0

    def test_missing_date_is_refused(self):
        """A ``NaT`` has no period."""
        series = pd.Series([1.0, 2.0], index=pd.DatetimeIndex(['2024-01-17', None]))
        with pytest.raises(ValueError, match='missing dates'):
            snap_to_grid(series, 'MS')

    def test_invalid_frequency_is_refused(self):
        """An unknown frequency is refused."""
        with pytest.raises(ValueError):
            snap_to_grid(_series('2024-01-17'), 'not-a-frequency')

    def test_integer_index_is_refused(self):
        """Integer labels are not dates."""
        with pytest.raises(TypeError, match='must be a DatetimeIndex or a PeriodIndex'):
            snap_to_grid(pd.Series([1.0, 2.0]), 'MS')

    def test_time_zone_is_kept(self):
        """Labels of a localized index are midnights of the same time zone."""
        index = pd.DatetimeIndex(['2024-05-01 10:37', '2024-06-03']).tz_localize('Europe/Paris')
        result = snap_to_grid(pd.Series([1.0, 2.0], index=index), 'MS')
        assert str(result.index.tz) == 'Europe/Paris'
        assert _labels(result, '%Y-%m-%d %H:%M') == ['2024-05-01 00:00', '2024-06-01 00:00']

    def test_function_matches_the_method(self):
        """The module function wraps ``IndexRegularizer.snap_to_grid``."""
        series = _series('2024-01-17', '2024-02-15')
        pd.testing.assert_series_equal(
            snap_to_grid(series, 'MS'), IndexRegularizer().snap_to_grid(series, 'MS')
        )


class TestDatetimeResolution:
    """Same instants at every storage unit: same labels, input unit kept."""

    @pytest.mark.parametrize('unit', DATETIME_UNITS)
    @pytest.mark.parametrize('freq', ['MS', 'ME', 'B', 'h', 'W-SUN'])
    def test_series_keeps_its_unit(self, unit, freq):
        """The labels are the same instants as for nanoseconds, at the unit of the input."""
        series = _series('2024-01-17 10:00', '2024-02-15 11:00', '2024-03-18 12:00')
        result = snap_to_grid(with_datetime_resolution(series, unit), freq)
        reference = snap_to_grid(with_datetime_resolution(series, 'ns'), freq)
        assert datetime_units(result) == {('index', 0): unit}
        pd.testing.assert_series_equal(result, reference, check_index_type=False)

    @pytest.mark.parametrize('unit', DATETIME_UNITS)
    def test_panel_keeps_its_unit(self, unit):
        """The date level of a panel keeps its unit."""
        panel = _panel(FR=_series('2024-01-17', '2024-02-15'), DE=_series('2024-01-31'))
        result = snap_to_grid(with_datetime_resolution(panel, unit), 'MS')
        assert datetime_units(result) == {('index', 1): unit}

    def test_sub_second_grid_of_dates_in_seconds_moves_to_milliseconds(self):
        """A ``'100ms'`` grid is not representable in seconds: the labels move to milliseconds."""
        series = with_datetime_resolution(_series('2024-01-01 00:00:00', '2024-01-01 00:00:01'), 's')
        result = snap_to_grid(series, '300ms')
        assert datetime_units(result) == {('index', 0): 'ms'}
        assert _labels(result, '%S.%f') == ['00.000000', '00.900000']
