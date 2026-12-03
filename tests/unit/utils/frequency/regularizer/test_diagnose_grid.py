"""Tests for ``diagnose_grid``, ``IndexRegularizer.diagnose_grid`` and ``GridDiagnosis``.

The diagnosis reports, entity by entity, the frequency, the bounds, the number of dates,
the missing grid dates and the rows off the grid, plus the grid shared by every entity.
Families: golden reports on series and panels (monthly, quarterly, business days with
holidays, publication dates within the month, mixed positions, different frequencies,
single-date and undetectable entities), the rows ``regularize`` would add or drop
(property checked on realistic datasets), an imposed ``freq``, dtypes of the report (empty
input included), inputs (``time_col`` / ``panel_cols``, ``PeriodIndex``, duplicates), and
the unit of the dates.
"""
# Modules de base
import warnings

import numpy as np
import pandas as pd
import pytest

# Utilitaires de test
from tests.support.perturbations import DATETIME_UNITS, datetime_units, with_datetime_resolution

# Objets testés
from tsforecast.utils.frequency import GridDiagnosis, IndexRegularizer, diagnose_grid, regularize

# Dtypes attendus des colonnes du tableau par entité (hors dates)
_COLUMN_DTYPES = {'frequency': 'str', 'n_dates': 'int64', 'n_missing': 'Int64', 'n_off_grid': 'Int64'}


# Fonction de construction d'une série sur des dates données
def _series(*dates: str) -> pd.Series:
    """Series of floats ``0.0 .. n - 1`` on the given dates."""
    return pd.Series(np.arange(len(dates), dtype=float), index=pd.DatetimeIndex(dates, name='date'))


# Fonction de construction d'une grille
def _grid(start: str, periods: int, freq: str) -> pd.Series:
    """Series of floats on a complete ``pd.date_range`` grid."""
    index = pd.date_range(start, periods=periods, freq=freq, name='date')
    return pd.Series(np.arange(periods, dtype=float), index=index)


# Fonction de construction d'un panel de séries
def _panel(**entities: pd.Series) -> pd.Series:
    """Stack one series per entity into a (country, date) panel."""
    return pd.concat(entities, names=['country', 'date'])


# Fonction de lecture des dates d'un index
def _dates(index: pd.Index) -> list:
    """Dates of the last level of an index, as ``YYYY-MM-DD`` strings."""
    dates = index.get_level_values(-1) if isinstance(index, pd.MultiIndex) else index
    return dates.strftime('%Y-%m-%d').tolist()


class TestTimeSeries:
    """Golden reports on single series."""

    def test_complete_grid_is_regular(self):
        """A complete month-start grid: no missing date, nothing off the grid."""
        diagnosis = diagnose_grid(_grid('2024-01-01', 6, 'MS'))
        assert diagnosis.frequency == 'MS' and diagnosis.is_regular
        assert diagnosis.entities.loc[0, ['n_dates', 'n_missing', 'n_off_grid']].tolist() == [6, 0, 0]

    def test_gap_is_reported(self):
        """One missing month: listed in ``missing``, the series is not regular."""
        series = _grid('2024-01-01', 6, 'MS').drop(pd.Timestamp('2024-03-01'))
        diagnosis = diagnose_grid(series)
        assert _dates(diagnosis.missing) == ['2024-03-01']
        assert diagnosis.frequency == 'MS' and not diagnosis.is_regular

    def test_off_grid_date_is_reported(self):
        """A mid-month date among month starts: listed in ``off_grid``, its month in ``missing``."""
        series = _series('2024-01-01', '2024-02-01', '2024-03-15', '2024-04-01', '2024-05-01', '2024-06-01')
        diagnosis = diagnose_grid(series)
        assert _dates(diagnosis.off_grid) == ['2024-03-15'] and _dates(diagnosis.missing) == ['2024-03-01']
        assert diagnosis.entities.loc[0, ['n_missing', 'n_off_grid']].tolist() == [1, 1]

    def test_publication_dates_within_the_month(self):
        """Dates varying within the month: no frequency read; on ``'MS'``, every date is off the grid."""
        days = [3, 5, 4, 9, 6, 3, 8, 5, 4, 7, 6, 5]
        series = _series(*[f'2023-{month:02d}-{day:02d}' for month, day in enumerate(days, start=1)])
        assert diagnose_grid(series).frequency is None and not diagnose_grid(series).is_regular
        assert len(diagnose_grid(series, freq='MS').off_grid) == 12

    def test_quarterly_series(self):
        """A quarter-end grid with one missing quarter."""
        series = _grid('2023-03-31', 6, 'QE').drop(pd.Timestamp('2023-09-30'))
        diagnosis = diagnose_grid(series)
        assert diagnosis.frequency == 'QE-DEC' and _dates(diagnosis.missing) == ['2023-09-30']

    def test_business_days_with_holidays(self):
        """Holidays of a business-day grid are reported as missing dates."""
        days = pd.bdate_range('2024-04-29', '2024-05-17')
        days = days[~days.isin(pd.to_datetime(['2024-05-01', '2024-05-08']))]
        diagnosis = diagnose_grid(pd.Series(1.0, index=days))
        assert diagnosis.frequency == 'B' and _dates(diagnosis.missing) == ['2024-05-01', '2024-05-08']

    def test_undetectable_frequency(self):
        """No dominant spacing: no frequency, nothing counted."""
        diagnosis = diagnose_grid(_series('2020-01-01', '2020-01-03', '2020-02-20'))
        assert diagnosis.frequency is None and not diagnosis.is_regular
        assert diagnosis.entities['n_missing'].isna().all() and pd.isna(diagnosis.entities.loc[0, 'frequency'])

    def test_single_date_is_not_analysed(self):
        """One date has no grid: no frequency, counts missing."""
        diagnosis = diagnose_grid(_series('2024-01-01'))
        assert diagnosis.frequency is None
        assert diagnosis.entities.loc[0, 'n_dates'] == 1 and pd.isna(diagnosis.entities.loc[0, 'n_off_grid'])

    def test_bounds_are_the_first_and_last_dates(self):
        """``first`` and ``last`` are the extreme dates, whatever the row order."""
        diagnosis = diagnose_grid(_grid('2024-01-01', 6, 'MS').iloc[[3, 0, 5, 1]])
        assert [str(diagnosis.entities.loc[0, column].date()) for column in ('first', 'last')] == [
            '2024-01-01', '2024-06-01']


class TestPanels:
    """Golden reports on panels."""

    def test_mixed_positions_have_no_common_grid(self):
        """A month-start and a month-end entity: each regular, no common grid."""
        panel = _panel(FR=_grid('2024-01-01', 3, 'MS'), DE=_grid('2024-01-31', 3, 'ME'))
        diagnosis = diagnose_grid(panel)
        assert diagnosis.entities['frequency'].tolist() == ['MS', 'ME']
        assert diagnosis.frequency is None and not diagnosis.is_regular

    def test_different_frequencies_are_reported_per_entity(self):
        """A monthly and a quarterly entity keep their own frequency."""
        panel = _panel(FR=_grid('2024-01-01', 6, 'MS'), DE=_grid('2024-01-01', 3, 'QS'))
        diagnosis = diagnose_grid(panel)
        assert diagnosis.entities['frequency'].tolist() == ['MS', 'QS-JAN'] and diagnosis.frequency is None

    def test_common_grid_ignores_single_date_entities(self):
        """An entity with one date does not prevent a common grid."""
        panel = _panel(FR=_grid('2024-01-01', 4, 'MS'), IT=_series('2024-03-01'))
        diagnosis = diagnose_grid(panel)
        assert diagnosis.frequency == 'MS' and diagnosis.is_regular

    def test_undetectable_entity_prevents_a_common_grid(self):
        """One entity without frequency: no common grid."""
        panel = _panel(FR=_grid('2024-01-01', 4, 'MS'), DE=_series('2020-01-01', '2020-01-03', '2020-02-20'))
        assert diagnose_grid(panel).frequency is None

    def test_missing_dates_carry_their_entity(self):
        """``missing`` is an ``(entity, date)`` index with the names of the input."""
        panel = _panel(FR=_grid('2024-01-01', 4, 'MS').drop(pd.Timestamp('2024-02-01')), DE=_grid('2024-01-01', 4, 'MS'))
        diagnosis = diagnose_grid(panel)
        assert diagnosis.missing.names == ['country', 'date']
        assert list(diagnosis.missing) == [('FR', pd.Timestamp('2024-02-01'))]

    def test_entities_in_order_of_first_appearance(self):
        """The report lists the entities as they first appear in the rows."""
        panel = _panel(FR=_grid('2024-01-01', 3, 'MS'), DE=_grid('2024-01-01', 3, 'MS'))
        assert diagnose_grid(panel.iloc[[3, 0, 4, 1, 5, 2]]).entities.index.tolist() == ['DE', 'FR']

    def test_three_level_panel(self):
        """Entity levels form a ``MultiIndex`` of the report."""
        panel = pd.concat(
            {('FR', 'x'): _grid('2024-01-01', 3, 'MS'), ('FR', 'y'): _grid('2024-01-01', 3, 'MS')},
            names=['country', 'sector', 'date'],
        )
        diagnosis = diagnose_grid(panel)
        assert diagnosis.entities.index.names == ['country', 'sector']
        assert diagnosis.entities.index.tolist() == [('FR', 'x'), ('FR', 'y')]


class TestImposedFrequency:
    """``freq`` replaces the detection, for every entity."""

    def test_imposed_grid_of_a_sparse_series(self):
        """Read as quarterly without ``freq``; six missing months with ``freq='MS'``."""
        series = _series('2020-01-01', '2020-04-01', '2020-07-01', '2020-10-01')
        assert diagnose_grid(series).is_regular
        diagnosis = diagnose_grid(series, freq='MS')
        assert diagnosis.frequency == 'MS' and len(diagnosis.missing) == 6

    def test_imposed_grid_reveals_the_other_position(self):
        """On ``'MS'``, every date of a month-end entity is off the grid."""
        panel = _panel(FR=_grid('2024-01-01', 3, 'MS'), DE=_grid('2024-01-31', 3, 'ME'))
        diagnosis = diagnose_grid(panel, freq='MS')
        assert diagnosis.entities['n_off_grid'].tolist() == [0, 3]

    def test_invalid_frequency_is_refused(self):
        """An unknown frequency is refused."""
        with pytest.raises(ValueError):
            diagnose_grid(_grid('2024-01-01', 3, 'MS'), freq='not-a-frequency')


class TestMatchesRegularize:
    """``missing`` and ``off_grid`` are the rows ``regularize`` adds and drops."""

    @staticmethod
    def _assert_matches(data, **kwargs) -> None:
        """Compare the diagnosis with the rows added and dropped by ``regularize``."""
        # Paramètres équivalents de regularize : fréquence imposée, sinon détection par entité
        freq = kwargs.get('freq')
        diagnosis = diagnose_grid(data, freq=freq)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', UserWarning)
            result = regularize(data, per_entity=freq is None, freq=freq)
        # Lignes ajoutées et retirées par la régularisation
        added = result.index.difference(data.index)
        dropped = data.index.difference(result.index)
        assert diagnosis.missing.sort_values().equals(added.sort_values())
        assert diagnosis.off_grid.sort_values().equals(dropped.sort_values())

    def test_heterogeneous_coverage_panel(self, heterogeneous_coverage_panel):
        """Realistic panel with annual anchors before a monthly grid."""
        self._assert_matches(heterogeneous_coverage_panel)

    def test_irregular_index_timeseries(self, irregular_index_timeseries):
        """Realistic series with annual anchors before a monthly grid."""
        self._assert_matches(irregular_index_timeseries)

    def test_off_grid_and_gaps_with_imposed_grid(self):
        """Gaps and a mid-month date, on an imposed monthly grid."""
        series = _series('2024-01-01', '2024-02-15', '2024-04-01', '2024-07-01')
        self._assert_matches(series, freq='MS')


class TestReportDtypes:
    """Explicit dtypes, also for an empty input."""

    def test_columns_dtypes(self):
        """Counts, frequency and dates have their documented dtypes."""
        panel = _panel(FR=_grid('2024-01-01', 3, 'MS'), IT=_series('2024-03-01'))
        entities = diagnose_grid(panel).entities
        assert {column: str(entities[column].dtype) for column in _COLUMN_DTYPES} == _COLUMN_DTYPES
        assert entities['frequency'].dtype == 'str'
        assert str(entities['first'].dtype).startswith('datetime64')

    def test_empty_panel_keeps_the_dtypes(self):
        """An empty panel gives an empty report with the same dtypes and index level."""
        panel = _panel(FR=_grid('2024-01-01', 3, 'MS'))
        diagnosis = diagnose_grid(panel.iloc[:0])
        entities = diagnosis.entities
        assert len(entities) == 0 and entities.index.name == 'country' and entities.index.dtype == 'str'
        assert {column: str(entities[column].dtype) for column in _COLUMN_DTYPES} == _COLUMN_DTYPES
        assert diagnosis.missing.names == ['country', 'date'] and diagnosis.frequency is None

    def test_report_is_frozen(self):
        """``GridDiagnosis`` is an immutable record."""
        diagnosis = diagnose_grid(_grid('2024-01-01', 3, 'MS'))
        assert isinstance(diagnosis, GridDiagnosis)
        with pytest.raises(AttributeError):
            diagnosis.frequency = 'ME'


class TestInputs:
    """Columns, periods, duplicates and invalid indexes."""

    def test_time_and_panel_columns(self):
        """A long frame is read through ``time_col`` and ``panel_cols``."""
        frame = pd.DataFrame({
            'country': ['FR'] * 3,
            'date': pd.to_datetime(['2024-01-01', '2024-02-01', '2024-04-01']),
            'x': 1.0,
        })
        diagnosis = diagnose_grid(frame, time_col='date', panel_cols=['country'])
        assert list(diagnosis.missing) == [('FR', pd.Timestamp('2024-03-01'))]

    def test_period_index_is_read_as_its_first_instants(self):
        """A monthly ``PeriodIndex`` with a hole: the hole is the start of its month."""
        periods = pd.period_range('2024-01', periods=4, freq='M').delete(1)
        diagnosis = diagnose_grid(pd.Series(1.0, index=periods))
        assert _dates(diagnosis.missing) == ['2024-02-01']

    def test_duplicates_are_refused(self):
        """A repeated date cannot be diagnosed."""
        with pytest.raises(ValueError, match='Duplicated timestamps'):
            diagnose_grid(_series('2024-01-01', '2024-01-01', '2024-02-01'))

    def test_integer_index_is_refused(self):
        """Integer labels are not dates."""
        with pytest.raises(TypeError, match='must be a DatetimeIndex or a PeriodIndex'):
            diagnose_grid(pd.Series([1.0, 2.0]))

    def test_input_is_not_modified(self):
        """The caller's object is left untouched."""
        series = _series('2024-01-01', '2024-02-15', '2024-04-01')
        snapshot = series.copy()
        diagnose_grid(series)
        pd.testing.assert_series_equal(series, snapshot)

    def test_function_matches_the_method(self):
        """The module function wraps ``IndexRegularizer.diagnose_grid``."""
        series = _series('2024-01-01', '2024-02-01', '2024-04-01')
        function, method = diagnose_grid(series, 'MS'), IndexRegularizer().diagnose_grid(series, 'MS')
        pd.testing.assert_frame_equal(function.entities, method.entities)
        assert function.missing.equals(method.missing) and function.frequency == method.frequency


class TestDatetimeResolution:
    """Same instants at every storage unit: same report, input unit kept."""

    @pytest.mark.parametrize('unit', DATETIME_UNITS)
    def test_panel_report_keeps_its_unit(self, unit):
        """Bounds, missing dates and off-grid rows are at the unit of the input."""
        panel = _panel(
            FR=_series('2024-01-01', '2024-02-01', '2024-04-01', '2024-05-01'),
            DE=_series('2024-01-01', '2024-02-15', '2024-03-01', '2024-04-01', '2024-05-01'),
        )
        diagnosis = diagnose_grid(with_datetime_resolution(panel, unit))
        reference = diagnose_grid(with_datetime_resolution(panel, 'ns'))
        assert datetime_units(diagnosis.entities) == {('column', 'first'): unit, ('column', 'last'): unit}
        assert datetime_units(diagnosis.missing) == {('index', 1): unit}
        assert datetime_units(diagnosis.off_grid) == {('index', 1): unit}
        assert list(diagnosis.missing) == list(reference.missing)
        assert list(diagnosis.off_grid) == list(reference.off_grid)
