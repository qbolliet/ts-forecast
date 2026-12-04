"""Time manipulation utilities for time series processing.

Re-exports the date helpers of ``utils.py`` (``resolve_date``, string
conversions, period bounds ``get_period_start`` / ``get_period_end`` /
``get_period_boundaries``, and ``get_labelled_period`` for the period a date of a
data grid labels), ``as_exact_unit`` (``resolution.py``), which
changes the storage unit of dates without rounding, and the calendar of temporal
hierarchies (``hierarchy.py``: ``TemporalSpec``, ``parse_temporal_hierarchy``,
``TemporalCalendar``, ``TemporalPlacement``, ``period_bounds``,
``temporal_level_codes``, ``fine_frequency``).
"""
# Import des éléments du module
from .utils import (
    resolve_date,
    timeseries_to_string,
    string_to_timeseries,
    get_period_start,
    get_period_end,
    get_period_boundaries,
    get_labelled_period
)
from .resolution import as_exact_unit
from .hierarchy import (
    TemporalCalendar,
    TemporalPlacement,
    TemporalSpec,
    fine_frequency,
    parse_temporal_hierarchy,
    period_bounds,
    temporal_level_codes,
)
# Réexport des éléments d'intérêt
__all__ = [
    'resolve_date',
    'timeseries_to_string',
    'string_to_timeseries',
    'get_period_start',
    'get_period_end',
    'get_period_boundaries',
    'get_labelled_period',
    'as_exact_unit',
    'TemporalSpec',
    'parse_temporal_hierarchy',
    'TemporalCalendar',
    'TemporalPlacement',
    'period_bounds',
    'temporal_level_codes',
    'fine_frequency'
]
