"""Time manipulation utilities for time series processing."""
# Importation des modules
# Modules de base
import numpy as np
import pandas as pd
from typing import NamedTuple, Optional, Union
from datetime import datetime

# Import des utilitaires de fréquence
from ..frequency import normalize_frequency, FrequencyType, UserFrequencyType
from ..parse import parse_frequency, build_frequency_string
from .._constants import (
    MONTH_ABBREVIATIONS, WEEKDAY_ABBREVIATIONS, MONTH_BASED_FREQUENCIES, SUBDAILY_NS, SEMI_MONTH_DAY,
)
# Expression exacte des bornes dans l'unité de la date de référence
from .resolution import as_exact_unit

# Fonction de conversion d'une chaîne de caractères en date
def resolve_date(date: Union[str, datetime], format: str = None) -> datetime:
    """Resolve date from provided parameter.

    A string is parsed by pandas and returned as a ``pd.Timestamp`` (a
    ``datetime`` subclass), so that a sub-microsecond part is kept: a Python
    ``datetime`` stops at the microsecond. A ``datetime`` (a ``Timestamp``
    included) is returned as is.

    Args:
        date: Date ('today', a string, or a datetime)
        format: String format for dates (ignored unless ``date`` is a string
            other than 'today')

    Returns:
        Resolved date: a ``pd.Timestamp`` for a string ('today' gives the
        current instant), the input itself for a datetime

    Raises:
        ValueError: If date is not 'today', a string, or a datetime object, or if
            it cannot be resolved to a valid date (unparseable, empty or ``NaT``)

    Examples:
        >>> from datetime import datetime
        >>> isinstance(resolve_date('today'), pd.Timestamp)
        True

        >>> resolve_date('2023-06-15')
        Timestamp('2023-06-15 00:00:00')

        >>> resolve_date('06/15/2023', format='%m/%d/%Y')
        Timestamp('2023-06-15 00:00:00')

        >>> resolve_date('2023-03-10 00:00:00.000000001').nanosecond
        1

        >>> existing_date = datetime(2023, 6, 15, 14, 30)
        >>> resolve_date(existing_date)
        datetime.datetime(2023, 6, 15, 14, 30)
    """
    # Distinction suivant le type de l'argument
    # Cas où la date est une chaîne de caractères
    if isinstance(date, str):
        # Cas où l'on souhaite obtenir la date d'aujourd'hui
        if date.lower() == 'today':
            return pd.Timestamp.now()
        else:
            # Utilise le format si spécifié
            if format is not None :
                resolved = pd.to_datetime(date, format=format)
            else:
                resolved = pd.to_datetime(date)
            # Une chaîne vide est convertie en NaT : refus explicite plutôt que propagation
            if pd.isna(resolved):
                raise ValueError(f"Could not resolve a date from {date!r}")
            # Timestamp rendu tel quel : un datetime Python perdrait les nanosecondes
            return resolved
    # Cas où la date est un datetime (NaT en est un : refusé)
    elif isinstance(date, datetime):
        if pd.isna(date):
            raise ValueError("'date' must not be NaT")
        return date
    else:
        raise ValueError("'date' must be 'today', a string or datetime")

# Fonctions de conversion entre timeseries et string
def timeseries_to_string(ts: pd.Series, format: str = "%Y-%m-%d") -> pd.Series:
    """Convert a time series index to string format.

    Args:
        ts: Time series with datetime index
        format: String format for dates (default: "%Y-%m-%d" for year-month-day)

    Returns:
        Series with string-formatted dates as index

    Examples:
        >>> import pandas as pd
        >>> dates = pd.date_range('2023-01-01', periods=3, freq='D')
        >>> ts = pd.Series([1, 2, 3], index=dates)
        >>> timeseries_to_string(ts)
        2023-01-01    1
        2023-01-02    2
        2023-01-03    3
        dtype: int64

        >>> timeseries_to_string(ts, format="%m/%d/%Y")
        01/01/2023    1
        01/02/2023    2
        01/03/2023    3
        dtype: int64
    """
    # Conversion de l'index datetime en string selon le format spécifié
    string_index = ts.index.strftime(format)
    return pd.Series(ts.values, index=string_index, name=ts.name)

# Fonction de conversion d'une série avec en index des dates sous forme de chaine de caractères à une série temporelle
def string_to_timeseries(ts: pd.Series, format: str = None) -> pd.Series:
    """Convert a time series with string index to datetime index.

    Args:
        ts: Time series with string index representing dates
        format: String format to parse dates (if None, pandas will infer)

    Returns:
        Series with datetime index

    Examples:
        >>> import pandas as pd
        >>> string_ts = pd.Series([1, 2, 3], index=['2023-01-01', '2023-01-02', '2023-01-03'])
        >>> string_to_timeseries(string_ts)
        2023-01-01    1
        2023-01-02    2
        2023-01-03    3
        dtype: int64

        >>> string_ts_custom = pd.Series([1, 2, 3], index=['01/01/2023', '01/02/2023', '01/03/2023'])
        >>> string_to_timeseries(string_ts_custom, format="%m/%d/%Y")
        2023-01-01    1
        2023-01-02    2
        2023-01-03    3
        dtype: int64
    """
    # Conversion de l'index string en datetime, avec inférence automatique si format non spécifié
    if format is not None:
        datetime_index = pd.to_datetime(ts.index, format=format)
    else:
        datetime_index = pd.to_datetime(ts.index)

    return pd.Series(ts.values, index=datetime_index, name=ts.name)

# Origine par défaut des grilles à multiplicateur : l'époque Unix (jeudi 1er janvier 1970)
_EPOCH = pd.Timestamp('1970-01-01')
_EPOCH_WEEKDAY = _EPOCH.weekday()
_EPOCH_MONTH_INDEX = 1970 * 12

class _PeriodSpec(NamedTuple):
    """Components of a frequency needed to delimit periods.

    Attributes:
        base: Normalized base frequency ('M', 'W', 'h', ...).
        multiplier: Number of base units per period (1 when absent).
        position: 'S' / 'E' / None; only meaningful with an anchor on 'Q' / 'Y'.
        suffix: Anchor after the dash ('DEC', 'WED', ...) or None.
    """

    base: str
    multiplier: int
    position: Optional[str]
    suffix: Optional[str]


# Résolution d'une fréquence utilisateur en composants de période
def _resolve_spec(frequency: Union[FrequencyType, UserFrequencyType]) -> _PeriodSpec:
    """Split a frequency into base, multiplier, position and anchor.

    Args:
        frequency: Pandas code (possibly multiplied / anchored) or user-friendly name.

    Returns:
        The frequency components.

    Raises:
        ValueError: If the frequency is unsupported, or if its anchor is invalid
            for its base frequency.

    Examples:
        >>> _resolve_spec('2MS')
        _PeriodSpec(base='M', multiplier=2, position='S', suffix=None)
        >>> _resolve_spec('W-WED')
        _PeriodSpec(base='W', multiplier=1, position=None, suffix='WED')
    """
    # Validation et base normalisée (lève 'Unsupported frequency' le cas échéant)
    base = normalize_frequency(frequency)

    # Extraction du multiplicateur, de la position et de l'ancre ; les noms littéraux
    # ('minute', 'semi_monthly', ...) ne suivent pas la grammaire pandas : valeurs par défaut
    multiplier, position, suffix = 1, None, None
    try:
        parsed = parse_frequency(frequency)
        if normalize_frequency(parsed.freq) == base:
            multiplier, position, suffix = parsed.multiplier, parsed.position, parsed.suffix
    except ValueError:
        pass

    # Vérification de l'ancre : jour de semaine pour W, mois pour Q / Y, rien ailleurs
    if suffix is not None:
        allowed = {'W': WEEKDAY_ABBREVIATIONS, 'Q': MONTH_ABBREVIATIONS, 'Y': MONTH_ABBREVIATIONS}.get(base)
        if allowed is None:
            raise ValueError(
                f"Unsupported frequency: {frequency}. "
                f"Base frequency '{base}' does not accept an anchor ('-{suffix}')."
            )
        if suffix not in allowed:
            raise ValueError(
                f"Unsupported frequency: {frequency}. "
                f"Invalid anchor '{suffix}' for base frequency '{base}'."
            )
    return _PeriodSpec(base, multiplier, position, suffix)


# Conversion de l'entrée en Timestamp
def _to_timestamp(date: Union[pd.Timestamp, datetime, pd.Period]) -> pd.Timestamp:
    """Convert a date-like input to a ``pd.Timestamp``.

    A ``Period`` is represented by its start.

    Args:
        date: Date-like input (datetime, Timestamp, datetime64 or Period).

    Returns:
        The corresponding timestamp (time zone preserved).

    Raises:
        TypeError: If ``date`` is not a datetime, Timestamp, datetime64 or Period.
        ValueError: If ``date`` is ``NaT``.

    Examples:
        >>> _to_timestamp(pd.Period('2023-06', freq='M'))
        Timestamp('2023-06-01 00:00:00')
        >>> _to_timestamp(datetime(2023, 6, 15, 14, 30))
        Timestamp('2023-06-15 14:30:00')
    """
    if isinstance(date, pd.Period):
        timestamp = date.to_timestamp(how='start')
    elif isinstance(date, (datetime, np.datetime64)):
        timestamp = pd.Timestamp(date)
    else:
        raise TypeError(
            f"'date' must be a datetime, Timestamp or Period, got {type(date).__name__}"
        )
    if pd.isna(timestamp):
        raise ValueError("'date' must not be NaT")
    return timestamp


# Alignement de l'origine sur le fuseau de la date
def _align_origin(
    origin: Union[pd.Timestamp, datetime, None], tz
) -> Optional[pd.Timestamp]:
    """Express ``origin`` in the time zone of the reference date.

    A naive origin is read as wall-clock time in ``tz``; an aware origin is
    converted to ``tz`` (or made naive when ``tz`` is None).

    Args:
        origin: Grid origin, or None when no origin is given.
        tz: Time zone of the reference date (None for a naive date).

    Returns:
        The origin expressed in ``tz``, or None if ``origin`` is None.

    Raises:
        ValueError: If ``origin`` is ``NaT``.

    Examples:
        >>> _align_origin(None, None) is None
        True
        >>> _align_origin(datetime(2023, 1, 1), 'Europe/Paris')
        Timestamp('2023-01-01 00:00:00+0100', tz='Europe/Paris')
        >>> _align_origin(pd.Timestamp('2023-01-01', tz='UTC'), None)
        Timestamp('2023-01-01 00:00:00')
    """
    if origin is None:
        return None
    aligned = pd.Timestamp(origin)
    if pd.isna(aligned):
        raise ValueError("'origin' must not be NaT")
    if tz is None:
        return aligned.tz_localize(None) if aligned.tzinfo is not None else aligned
    if aligned.tzinfo is not None:
        return aligned.tz_convert(tz)
    return aligned.tz_localize(tz, ambiguous=True, nonexistent='shift_forward')


# Retour au fuseau d'origine d'une date « murale » (sans fuseau)
def _localize(wall: pd.Timestamp, tz) -> pd.Timestamp:
    """Attach ``tz`` to a wall-clock timestamp (no-op when ``tz`` is None).

    Ambiguous times (DST fall-back) resolve to the first occurrence and
    non-existent times (DST spring-forward) shift forward.

    Args:
        wall: Naive wall-clock timestamp.
        tz: Target time zone, or None to keep the timestamp naive.

    Returns:
        The timestamp localized in ``tz`` (unchanged when ``tz`` is None).

    Examples:
        >>> _localize(pd.Timestamp('2023-06-15 12:00'), None)
        Timestamp('2023-06-15 12:00:00')
        >>> _localize(pd.Timestamp('2023-06-15 12:00'), 'Europe/Paris')
        Timestamp('2023-06-15 12:00:00+0200', tz='Europe/Paris')
    """
    if tz is None:
        return wall
    return wall.tz_localize(tz, ambiguous=True, nonexistent='shift_forward')


# Bornes d'une période infra-journalière
def _subdaily_bounds(
    date: pd.Timestamp, spec: _PeriodSpec, origin: Optional[pd.Timestamp]
) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Compute the boundaries for ns / us / ms / s / min / h periods.

    Args:
        date: Reference date (may be time zone aware).
        spec: Frequency components (base in ``SUBDAILY_NS``).
        origin: Grid origin already aligned on the time zone of ``date``, or None
            (grid anchored on the Unix epoch).

    Returns:
        Tuple ``(start, end)`` in the time zone of ``date``; ``end`` is exclusive.

    Examples:
        >>> period = _PeriodSpec('h', 2, None, None)
        >>> _subdaily_bounds(pd.Timestamp('2023-06-15 14:35'), period, None)
        (Timestamp('2023-06-15 14:00:00'), Timestamp('2023-06-15 16:00:00'))
    """
    length = spec.multiplier * SUBDAILY_NS[spec.base]
    wall = date.tz_localize(None) if date.tzinfo is not None else date
    origin_wall = 0
    if origin is not None:
        origin_wall = (origin.tz_localize(None) if origin.tzinfo is not None else origin).value

    # Découpage sur l'horloge murale (une heure commence à HH:00 locale, y compris
    # pour les fuseaux à décalage de 30 min), puis retrait de l'écart en temps absolu :
    # l'instant conserve son décalage UTC, y compris dans l'heure ambiguë d'un changement d'heure
    elapsed = (wall.value - origin_wall) % length
    start = date - pd.Timedelta(elapsed, unit='ns')
    return start, start + pd.Timedelta(length, unit='ns')


# Bornes d'une période en jours (D, B, W)
def _day_bounds(
    date: pd.Timestamp, spec: _PeriodSpec, origin: Optional[pd.Timestamp]
) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Compute the wall-clock boundaries (naive) for D / B / W periods.

    Args:
        date: Naive reference date.
        spec: Frequency components (base 'D', 'B' or 'W').
        origin: Naive grid origin (only its date is used), or None (grid anchored
            on the Unix epoch, or on the week anchor for 'W').

    Returns:
        Tuple ``(start, end)`` of naive midnights; ``end`` is exclusive.

    Examples:
        >>> period = _PeriodSpec('W', 1, None, None)
        >>> _day_bounds(pd.Timestamp('2023-06-15'), period, None)
        (Timestamp('2023-06-12 00:00:00'), Timestamp('2023-06-19 00:00:00'))
    """
    days_per_unit = 7 if spec.base == 'W' else 1
    length = spec.multiplier * days_per_unit

    if origin is not None:
        origin_day = (origin.tz_localize(None) if origin.tzinfo is not None else origin).normalize()
    elif spec.base == 'W':
        # La semaine `W-X` se termine le jour X : elle commence le lendemain
        start_weekday = (WEEKDAY_ABBREVIATIONS.index(spec.suffix or 'SUN') + 1) % 7
        origin_day = _EPOCH - pd.Timedelta(days=(_EPOCH_WEEKDAY - start_weekday) % 7)
    else:
        origin_day = _EPOCH

    elapsed_days = (date.normalize() - origin_day).days
    start = origin_day + pd.Timedelta(days=(elapsed_days // length) * length)
    return start, start + pd.Timedelta(days=length)


# Bornes d'une période à base mensuelle (SM, M, Q, Y)
def _month_bounds(
    date: pd.Timestamp, spec: _PeriodSpec, origin: Optional[pd.Timestamp]
) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Compute the wall-clock boundaries (naive) for SM / M / Q / Y periods.

    Args:
        date: Naive reference date.
        spec: Frequency components (base 'SM', 'M', 'Q' or 'Y').
        origin: Naive grid origin (only its month, or fortnight for 'SM', is used),
            or None (grid anchored on the Unix epoch or on the frequency anchor).

    Returns:
        Tuple ``(start, end)`` of naive first days; ``end`` is exclusive.

    Examples:
        >>> period = _PeriodSpec('Q', 1, None, None)
        >>> _month_bounds(pd.Timestamp('2023-06-15'), period, None)
        (Timestamp('2023-04-01 00:00:00'), Timestamp('2023-07-01 00:00:00'))
    """
    month_index = date.year * 12 + date.month - 1

    # Semi-mensuel : grille en quinzaines, dont la seconde s'ouvre le jour qui suit la
    # première étiquette de la grille pandas : le 15 sur 'SMS' (étiquettes du 1er et du 15),
    # le 16 sur 'SME' ou sans position (étiquettes du 15 et de la fin du mois)
    if spec.base == 'SM':
        # Premier jour de la seconde quinzaine
        second_half_day = SEMI_MONTH_DAY if spec.position == 'S' else SEMI_MONTH_DAY + 1

        # Fonction de numérotation d'une date par sa quinzaine depuis l'an 0
        def to_fortnight(day: pd.Timestamp) -> int:
            """Number the fortnight holding a date, two per month since year 0.

            Args:
                day: Naive date.

            Returns:
                ``2 * month index`` for the first half, plus one for the second.
            """
            return (day.year * 12 + day.month - 1) * 2 + (1 if day.day >= second_half_day else 0)

        # Quinzaine de la date, origine de la grille et première quinzaine de la période
        index = to_fortnight(date)
        origin_index = 2 * _EPOCH_MONTH_INDEX if origin is None else to_fortnight(origin)
        start_index = origin_index + ((index - origin_index) // spec.multiplier) * spec.multiplier

        # Fonction de conversion d'un numéro de quinzaine en son premier jour
        def to_date(fortnight_index: int) -> pd.Timestamp:
            """Convert a fortnight index into its first day (1st, or first day of the second half).

            Args:
                fortnight_index: Number of fortnights since year 0.

            Returns:
                Naive timestamp of the first day of the fortnight.
            """
            # Mois et rang de la quinzaine dans le mois
            month, half = divmod(fortnight_index, 2)
            return pd.Timestamp(year=month // 12, month=month % 12 + 1, day=second_half_day if half else 1)

        # Bornes de la période de n quinzaines
        return to_date(start_index), to_date(start_index + spec.multiplier)

    # M / Q / Y : grille en mois ; l'ancre fixe le premier mois de la période
    length = spec.multiplier * MONTH_BASED_FREQUENCIES[spec.base]
    if origin is not None:
        origin_index = origin.year * 12 + origin.month - 1
    elif spec.suffix is None or spec.base == 'M':
        origin_index = _EPOCH_MONTH_INDEX
    else:
        anchor_month = MONTH_ABBREVIATIONS.index(spec.suffix) + 1
        # 'S' : l'ancre est le premier mois ; sinon (E ou absente) le dernier
        first_month = anchor_month if spec.position == 'S' else anchor_month % 12 + 1
        if spec.base == 'Q':
            first_month = (first_month - 1) % 3 + 1
        origin_index = _EPOCH_MONTH_INDEX + first_month - 1
    start_index = origin_index + ((month_index - origin_index) // length) * length

    def to_first_day(index: int) -> pd.Timestamp:
        """Convert a month index into the first day of that month.

        Args:
            index: Number of months since year 0 (``year * 12 + month - 1``).

        Returns:
            Naive timestamp of the first day of the month.
        """
        return pd.Timestamp(year=index // 12, month=index % 12 + 1, day=1)

    return to_first_day(start_index), to_first_day(start_index + length)


# Calcul commun des bornes
def _period_bounds(
    date: Union[pd.Timestamp, datetime, pd.Period],
    frequency: Union[FrequencyType, UserFrequencyType],
    origin: Union[pd.Timestamp, datetime, None],
) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Compute ``(start, end)`` of the period containing ``date``.

    Args:
        date: Reference date.
        frequency: Period frequency (pandas codes or user-friendly names).
        origin: Optional grid origin for multiplied frequencies.

    Returns:
        Tuple ``(start, end)`` in the time zone of ``date``; ``end`` is exclusive.
        The bounds carry the unit of their own computation (microseconds for
        the calendar constructors, nanoseconds for sub-daily offsets): see
        :func:`_at_date_unit`.

    Raises:
        ValueError: If the frequency or its anchor is unsupported, or if ``date``
            or ``origin`` is ``NaT``.
        TypeError: If ``date`` is not a datetime, Timestamp, datetime64 or Period.

    Examples:
        >>> _period_bounds(pd.Timestamp('2023-06-15'), 'monthly', None)
        (Timestamp('2023-06-01 00:00:00'), Timestamp('2023-07-01 00:00:00'))
    """
    # Résolution et décomposition de la fréquence
    spec = _resolve_spec(frequency)
    # Conversion en timestamp
    timestamp = _to_timestamp(date)
    # Extraction de la timezone
    tz = timestamp.tzinfo
    # Alignement de l'origine de la période sur la timezone
    aligned_origin = _align_origin(origin, tz)

    # Cas des fréquences infrajournalières
    if spec.base in SUBDAILY_NS:
        return _subdaily_bounds(timestamp, spec, aligned_origin)

    # Fréquences calendaires : découpage sur l'horloge murale, puis retour au fuseau
    wall = timestamp.tz_localize(None) if tz is not None else timestamp
    if spec.base in ('D', 'B', 'W'):
        start, end = _day_bounds(wall, spec, aligned_origin)
    else:
        start, end = _month_bounds(wall, spec, aligned_origin)
    return _localize(start, tz), _localize(end, tz)


# Expression d'une borne dans l'unité de la date de référence
def _at_date_unit(bound: pd.Timestamp, date: Union[pd.Timestamp, datetime, pd.Period]) -> pd.Timestamp:
    """Express a period bound at the unit of the reference date.

    The unit is that of ``pd.Timestamp(date)`` (microseconds for a
    ``datetime`` or a ``Period``); a bound finer than it (the end of a
    ``'ns'`` period of a date in seconds) moves to the coarsest finer unit
    holding it exactly. Each bound is expressed on its own.

    Args:
        bound: Bound computed by :func:`_period_bounds`.
        date: Reference date of the period, already validated.

    Returns:
        The same instant at the unit of ``date``, or finer.

    Raises:
        pandas.errors.OutOfBoundsDatetime: If ``date`` is in nanoseconds and
            ``bound`` lies outside the nanosecond range.

    Examples:
        >>> _at_date_unit(pd.Timestamp('2023-07-01'), pd.Timestamp('2023-06-15').as_unit('s')).unit
        's'
    """
    return as_exact_unit(bound, _to_timestamp(date).unit)


# Fonction identifiant la date de début d'une période à partir d'une date et d'une fréquence
def get_period_start(
    date: Union[pd.Timestamp, datetime, pd.Period],
    frequency: Union[FrequencyType, UserFrequencyType],
    origin: Union[pd.Timestamp, datetime, None] = None,
) -> pd.Timestamp:
    """Get the start date of the period containing the given date.

    Periods are half-open intervals ``[start, end)``. Anchors and multipliers of
    pandas frequency strings are honoured:

    - ``W-X``: weeks end on day ``X`` (``W`` = ``W-SUN``: Monday to Sunday);
    - ``Q-X`` / ``QE-X``: quarters end in month ``X``; ``QS-X``: they start in
      month ``X`` (default: calendar quarters). Same for ``Y`` / ``YE`` / ``YS``;
    - position (``MS`` / ``ME``) does not change periods, except semi-monthly
      ones, which follow the pandas grids: ``SMS`` halves run from the 1st to
      the 14th and from the 15th to the month end, ``SME`` (and ``SM``) halves
      from the 1st to the 15th and from the 16th to the month end;
    - ``nX`` (``2MS``, ``3D``, ``2h``...): periods of ``n`` base units, aligned on
      ``origin``, or on the Unix epoch (1970-01-01, and its anchor when anchored)
      when ``origin`` is None.

    Calendar frequencies (day and above) are computed on the local wall clock,
    so a day lasts 23 or 25 hours across a DST change. Sub-daily frequencies
    follow the local wall clock (an hour starts at ``HH:00`` local time) and keep
    the UTC offset of ``date``. The time zone of ``date`` is preserved.

    Args:
        date: Reference date. A ``Period`` is represented by its start (the period
            containing a ``Period`` is the one containing its first instant).
        frequency: Period frequency (pandas codes or user-friendly names).
        origin: Optional grid origin for multiplied frequencies. Day and week
            frequencies use its date, month-based ones its month (the anchor of
            the frequency is then ignored), sub-daily ones its instant.

    Returns:
        Start of the period, in the time zone of ``date`` (naive if ``date`` is),
        at the unit of ``pd.Timestamp(date)`` (microseconds for a ``datetime``
        or a ``Period``), or at the coarsest finer unit holding it exactly.

    Raises:
        ValueError: If the frequency or its anchor is unsupported, or if ``date``
            or ``origin`` is ``NaT``.
        TypeError: If ``date`` is not a datetime, Timestamp, datetime64 or Period.
        pandas.errors.OutOfBoundsDatetime: If the start of the period of a
            nanosecond ``date`` lies outside the nanosecond range.

    Examples:
        >>> import pandas as pd
        >>> from datetime import datetime
        >>> get_period_start(pd.Timestamp('2023-06-15'), 'monthly')
        Timestamp('2023-06-01 00:00:00')
        >>> get_period_start(datetime(2023, 6, 15), 'Q-JAN')
        Timestamp('2023-05-01 00:00:00')
        >>> get_period_start(datetime(2023, 6, 15, 14, 35, 22), 'hourly')
        Timestamp('2023-06-15 14:00:00')
        >>> get_period_start(datetime(2023, 6, 15), '2MS')
        Timestamp('2023-05-01 00:00:00')
    """
    return _at_date_unit(_period_bounds(date, frequency, origin)[0], date)


# Fonction identifiant la date de fin (exclue) d'une période à partir d'une date et d'une fréquence
def get_period_end(
    date: Union[pd.Timestamp, datetime, pd.Period],
    frequency: Union[FrequencyType, UserFrequencyType],
    origin: Union[pd.Timestamp, datetime, None] = None,
) -> pd.Timestamp:
    """Get the end date of the period containing the given date.

    See :func:`get_period_start` for the handling of anchors, multipliers,
    ``origin``, time zones and ``Period`` inputs.

    Args:
        date: Reference date.
        frequency: Period frequency (pandas codes or user-friendly names).
        origin: Optional grid origin for multiplied frequencies.

    Returns:
        First date outside the period (exclusive boundary), in the time zone of
        ``date``. It is also the start of the next period. Same unit rule as
        :func:`get_period_start`: the unit of ``pd.Timestamp(date)``, or the
        coarsest finer unit holding the bound exactly (the end of a ``'ns'``
        period of a date in seconds is in nanoseconds).

    Raises:
        ValueError: If the frequency or its anchor is unsupported, or if ``date``
            or ``origin`` is ``NaT``.
        TypeError: If ``date`` is not a datetime, Timestamp, datetime64 or Period.
        pandas.errors.OutOfBoundsDatetime: If the end of the period of a
            nanosecond ``date`` lies outside the nanosecond range.

    Examples:
        >>> import pandas as pd
        >>> from datetime import datetime
        >>> get_period_end(pd.Timestamp('2023-06-15'), 'monthly')
        Timestamp('2023-07-01 00:00:00')
        >>> get_period_end(datetime(2023, 6, 15), 'QE-NOV')
        Timestamp('2023-09-01 00:00:00')
        >>> get_period_end(datetime(2023, 6, 15, 14, 35, 22), 'hourly')
        Timestamp('2023-06-15 15:00:00')
        >>> get_period_end(datetime(2023, 6, 15, 1, 2, 3, 456789), 'ns')
        Timestamp('2023-06-15 01:02:03.456789001')
    """
    return _at_date_unit(_period_bounds(date, frequency, origin)[1], date)


# Fonction retournant les bornes d'une période
def get_period_boundaries(
    date: Union[pd.Timestamp, datetime, pd.Period],
    frequency: Union[FrequencyType, UserFrequencyType],
    origin: Union[pd.Timestamp, datetime, None] = None,
) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Get the start and end boundaries of the period containing the given date.

    See :func:`get_period_start` for the handling of anchors, multipliers,
    ``origin``, time zones and ``Period`` inputs.

    Args:
        date: Reference date
        frequency: Period frequency (pandas codes or user-friendly names)
        origin: Optional grid origin for multiplied frequencies.

    Returns:
        Tuple containing (start_date, end_date) where start_date is included
        in the period [start_date, end_date) and end_date is excluded from it.
        Both are ``pd.Timestamp`` (a ``datetime`` subclass) in the time zone of
        ``date``, each identical, unit included, to the result of
        :func:`get_period_start` / :func:`get_period_end`.

    Raises:
        ValueError: If the frequency or its anchor is unsupported, or if ``date``
            or ``origin`` is ``NaT``.
        TypeError: If ``date`` is not a datetime, Timestamp, datetime64 or Period.
        pandas.errors.OutOfBoundsDatetime: If a bound of a nanosecond ``date``
            lies outside the nanosecond range.

    Examples:
        >>> import pandas as pd
        >>> date = pd.Timestamp('2023-06-15')
        >>> get_period_boundaries(date, 'monthly')
        (Timestamp('2023-06-01 00:00:00'), Timestamp('2023-07-01 00:00:00'))

        >>> get_period_boundaries(date, 'weekly')
        (Timestamp('2023-06-12 00:00:00'), Timestamp('2023-06-19 00:00:00'))

        >>> get_period_boundaries(date, 'W-WED')  # weeks run Thursday to Wednesday
        (Timestamp('2023-06-15 00:00:00'), Timestamp('2023-06-22 00:00:00'))

        >>> get_period_boundaries(date, 'Q')  # Pandas quarterly frequency
        (Timestamp('2023-04-01 00:00:00'), Timestamp('2023-07-01 00:00:00'))
    """
    start, end = _period_bounds(date, frequency, origin)
    return _at_date_unit(start, date), _at_date_unit(end, date)


# Fonction retournant les bornes de la période qu'étiquette une date d'une grille de données
def get_labelled_period(
    date: Union[pd.Timestamp, datetime, pd.Period],
    frequency: Union[FrequencyType, UserFrequencyType],
) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Get the bounds of the period that a date of a data grid labels.

    Without multiplier, the period is the one of ``frequency`` (anchor included)
    containing ``date``, as :func:`get_period_boundaries` returns it. A multiplied
    period is aligned on the data grid, that is on ``date`` itself, following the
    pandas labelling convention: it starts with the period of ``date`` at the
    single frequency for a start-positioned or unpositioned frequency (``'2MS'``,
    ``'3D'``, ``'15min'``), and ends with it for an end-positioned or weekly one
    (``'2ME'``, ``'2QE'``, ``'2W-SUN'``). :func:`get_period_boundaries` aligns a
    multiplied period on the Unix epoch instead (or on an explicit ``origin``).

    Args:
        date: Date of the grid labelling the period.
        frequency: Frequency of the grid (pandas codes or user-friendly names).

    Returns:
        Tuple ``(start, end)``, ``end`` being excluded from the period; same time
        zone and unit rules as :func:`get_period_boundaries`.

    Raises:
        ValueError: If the frequency or its anchor is unsupported, or if ``date``
            is ``NaT``.
        TypeError: If ``date`` is not a datetime, Timestamp, datetime64 or Period.

    Examples:
        >>> import pandas as pd
        >>> get_labelled_period(pd.Timestamp('2023-02-01'), '2MS')  # February and March
        (Timestamp('2023-02-01 00:00:00'), Timestamp('2023-04-01 00:00:00'))
        >>> get_labelled_period(pd.Timestamp('2023-02-28'), '2ME')  # January and February
        (Timestamp('2023-01-01 00:00:00'), Timestamp('2023-03-01 00:00:00'))
        >>> get_labelled_period(pd.Timestamp('2023-11-22'), 'W-WED')  # Thursday to Wednesday
        (Timestamp('2023-11-16 00:00:00'), Timestamp('2023-11-23 00:00:00'))
    """
    # Fréquence non multipliée : période (ancrage compris) contenant la date
    parsed = normalize_frequency(frequency, return_format='components')
    if parsed.multiplier == 1:
        return get_period_boundaries(date, frequency)

    # Fréquence multipliée : grille alignée sur la date, à partir de la période simple qui la contient
    single_frequency = build_frequency_string(parsed.freq, parsed.position, parsed.suffix)
    origin = get_period_start(date, single_frequency)
    if parsed.position == 'E' or parsed.freq == 'W':
        # Étiquette de fin de période : la période simple de la date est la dernière de la période multipliée
        for _ in range(parsed.multiplier - 1):
            origin = get_period_start(origin - pd.Timedelta(1, unit='ns'), single_frequency)
    return get_period_boundaries(date, frequency, origin=origin)
