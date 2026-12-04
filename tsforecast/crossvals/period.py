"""Cross-validator of temporal hierarchies: ``PeriodOutOfSampleSplit``.

A temporal hierarchy in long layout holds one row per node and per period of
each temporal level (twelve monthly rows, four quarterly rows and one yearly
row a year), the temporal level of each row in an index level. A splitter that
only reads the date of each row can test complete calendar periods (``test_size``
given as a period alias), but cannot keep out of training an aggregate dated at
the start of its period that overlaps the gap or the test.
``PeriodOutOfSampleSplit`` knows the fine steps each row covers: it tests
complete periods of the most aggregated temporal level (the last ones, or those
of requested dates) and trains on the rows whose node ends before the gap,
within an optional rolling window of fine steps.
"""
# Importation des modules
# Modules de base
import warnings
from collections.abc import Iterator
from numbers import Integral
from typing import Any, List, Mapping, NamedTuple, Optional, Tuple

# Modules de manipulation de données
import numpy as np
import pandas as pd
from pandas.tseries.frequencies import to_offset

# Sklearn
from sklearn.model_selection import BaseCrossValidator

# Utilitaires de panel et de calendrier
from ..panel.utils import check_entity_labels, get_entity_codes
from ..utils.time import (
    TemporalCalendar,
    fine_frequency,
    get_period_boundaries,
    parse_temporal_hierarchy,
    temporal_level_codes,
)
from .base import _DATES, _SplitterParamsMixin, _check_target, _parse_test_indices


# Fonction auxiliaire de contrôle d'un entier
def _check_integer(value: Any, name: str, minimum: int) -> int:
    """Return ``value`` as an ``int`` if it is an integer at least ``minimum``.

    Args:
        value: Value of the parameter.
        name: Name of the parameter, for the error message.
        minimum: Smallest accepted value.

    Returns:
        ``value`` converted to ``int``.

    Raises:
        ValueError: If ``value`` is a boolean, not an integer, or below ``minimum``.
    """
    # Refus des booléens, des non-entiers et des valeurs trop petites
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")
    return int(value)


# Fonction de lecture de l'index d'une hiérarchie temporelle
def _read_index(X: Any) -> Tuple[pd.Index, pd.DatetimeIndex]:
    """Return the index of ``X`` and the date of each row.

    Args:
        X: DataFrame, Series or index whose last level holds the dates.

    Returns:
        Pair ``(index, dates)``.

    Raises:
        TypeError: If ``X`` carries no pandas index, or if its dates are not
            ``datetime64`` (``Period`` labels included).
        ValueError: If a date or an entity label is missing, or if a row is
            duplicated.
    """
    # Index de X (ou X lui-même s'il s'agit d'un index)
    index = X.index if isinstance(X, (pd.Series, pd.DataFrame)) else X
    if not isinstance(index, pd.Index):
        raise TypeError(f"X must be a pandas DataFrame, Series or Index, got {type(X).__name__}")
    # Dates : dernier niveau d'un MultiIndex, ou l'index lui-même
    dates = index.get_level_values(-1) if isinstance(index, pd.MultiIndex) else index
    # Vérification du type des dates
    if isinstance(dates, pd.PeriodIndex):
        raise TypeError("Period labels are not supported: convert them to dates with to_timestamp()")
    if not isinstance(dates, pd.DatetimeIndex):
        raise TypeError(f"The time labels must be datetime64, got dtype {dates.dtype}")
    if dates.hasnans:
        raise ValueError("The time labels contain missing dates (NaT)")
    # Étiquettes d'entité présentes et lignes uniques
    if isinstance(index, pd.MultiIndex):
        check_entity_labels(index)
    if index.has_duplicates:
        raise ValueError(f"X has duplicated rows: {list(index[index.duplicated()].unique()[:5])}")
    return index, dates


# Classe du découpage d'une hiérarchie temporelle en périodes
class _PeriodLayout(NamedTuple):
    """Periods, series and fine calendar of the rows of a temporal hierarchy.

    Attributes:
        placement: Period, node, first and last fine steps of each row.
        period_codes: Code of the period of each row, codes in chronological
            order (``np.intp`` array).
        periods: Start of each period holding a row, in code order.
        complete: Whether each row belongs to a complete (series, period)
            pair: the series holds, in the period, every node of each
            temporal level it carries in ``X`` (``bool`` array).
        series_codes: Code of the series of each row (``np.intp`` array).
        series: Key of each series (non-temporal, non-date labels), in code
            order.
        n_candidates: Number of periods that can be tested: every period but
            the last one when no series holds all its temporal nodes.
        freq: Pandas alias of the fine grid.
        calendar: Calendar of the periods.
    """

    # Période, nœud et pas fins couverts par chaque ligne
    placement: Any
    # Code de la période de chaque ligne
    period_codes: np.ndarray
    # Début de chaque période
    periods: pd.DatetimeIndex
    # Appartenance de chaque ligne à un couple (série, période) complet
    complete: np.ndarray
    # Code de la série de chaque ligne
    series_codes: np.ndarray
    # Clé de chaque série
    series: List[tuple]
    # Nombre de périodes testables
    n_candidates: int
    # Alias pandas de la grille fine
    freq: str
    # Calendrier des périodes
    calendar: Any


# Fonction de lecture des périodes et des séries d'une hiérarchie temporelle
def _period_layout(X: Any, spec: Any, temporal_level: Any, temporal_origin: Any) -> _PeriodLayout:
    """Place the rows of ``X`` in the periods of the most aggregated level and in their series.

    A series is a combination of the non-date index levels other than the
    temporal level (a copy, or a node of a copy). A (series, period) pair is
    complete when the series holds, in the period, every node of each
    temporal level it carries somewhere in ``X`` (all seventeen nodes of a
    year of months, quarters and years; the twelve months of a series of
    months only); the last period of ``X`` can be tested only if at least one
    series is complete in it.

    Args:
        X: Data indexed by ``(..., temporal level, date)``.
        spec: Parsed temporal hierarchy.
        temporal_level: Name or position of the temporal level, or None.
        temporal_origin: Start of one period, or None.

    Returns:
        The periods, series and completeness of the rows.
    """
    # Lecture de l'index : dates et entités (séries croisées avec le niveau temporel)
    index, dates = _read_index(X)
    entity_codes, entities = get_entity_codes(index)
    level_names = list(index.names[:-1]) if isinstance(index, pd.MultiIndex) else []
    # Niveau temporel de chaque entité, diffusé aux lignes
    position, entity_levels = temporal_level_codes(level_names, entities, spec, temporal_level)
    row_levels = entity_levels[entity_codes]
    # Calendrier des périodes sur la grille fine
    freq = fine_frequency(dates, entity_codes, row_levels, spec)
    calendar = TemporalCalendar.build(spec, freq, temporal_origin)
    # Période et pas fins couverts par chaque ligne
    placement = calendar.locate(row_levels, dates)
    # Code de la période de chaque ligne, périodes triées chronologiquement
    period_codes, periods = pd.factorize(placement.period_start, sort=True)
    period_codes = np.asarray(period_codes, dtype=np.intp)
    # Clé de série de chaque entité : ses étiquettes hors niveau temporel, codées une fois par entité
    entity_series, series = pd.factorize(
        _labels([entity[:position] + entity[position + 1:] for entity in entities]), sort=False
    )
    series_codes = np.asarray(entity_series, dtype=np.intp)[entity_codes]
    # Nombre de nœuds attendus par période pour chaque série : ceux des niveaux temporels qu'elle porte
    required = np.bincount(entity_series, weights=spec.counts()[entity_levels], minlength=len(series))
    # Nombre de nœuds de chaque couple (série, période) ; une ligne par nœud (lignes uniques)
    pair_codes = series_codes * len(periods) + period_codes
    counts = np.bincount(pair_codes, minlength=len(series) * len(periods))
    # Couples complets : tous les nœuds attendus de la série dans la période
    complete_pairs = counts == np.repeat(required, len(periods)).astype(np.intp)
    complete = complete_pairs[pair_codes]
    # Dernière période testable seulement si une série au moins la couvre entièrement
    last_complete = complete_pairs.reshape(len(series), len(periods))[:, -1].any() if len(periods) else False
    n_candidates = len(periods) if last_complete else max(len(periods) - 1, 0)
    return _PeriodLayout(
        placement=placement,
        period_codes=period_codes,
        periods=pd.DatetimeIndex(periods),
        complete=complete,
        series_codes=series_codes,
        series=list(series),
        n_candidates=n_candidates,
        freq=freq,
        calendar=calendar,
    )


# Fonction auxiliaire de conversion d'étiquettes en tableau à une dimension
def _labels(values: List[tuple]) -> np.ndarray:
    """Return the tuples ``values`` as a one-dimensional object array (tuples kept whole)."""
    # Tableau d'objets rempli élément par élément : np.asarray empilerait les tuples
    result = np.empty(len(values), dtype=object)
    result[:] = values
    return result


# Fonction de conversion d'un indice de test en date
def _test_date(item: Any, dates: pd.DatetimeIndex) -> pd.Timestamp:
    """Return a requested test date as a ``Timestamp`` in the time zone of ``dates``.

    Raises:
        ValueError: If ``item`` is not a date.
    """
    # Période : lue par son premier instant
    if isinstance(item, pd.Period):
        item = item.to_timestamp(how='start')
    # Conversion en Timestamp ; une valeur illisible est refusée
    try:
        stamp = pd.Timestamp(item)
    except (TypeError, ValueError):
        raise ValueError(f"test_indices must hold dates, got {item!r}") from None
    if pd.isna(stamp):
        raise ValueError("test_indices must not hold missing dates")
    # Date sans fuseau sur un index avec fuseau : lecture dans le fuseau de l'index
    if dates.tz is not None and stamp.tz is None:
        stamp = stamp.tz_localize(dates.tz)
    return stamp


# Classe de validation croisée hors échantillon des hiérarchies temporelles
class PeriodOutOfSampleSplit(_SplitterParamsMixin, BaseCrossValidator):
    """Out-of-sample cross-validator testing complete periods of a temporal hierarchy.

    The data is indexed like the input of a temporal reconciliation:
    ``(..., temporal level, date)``, one row per node and per period of each
    temporal level of ``temporal_hierarchy`` (``{'year': 12, 'quarter': 3,
    'month': 1}``), every other level identifying a series. The periods are
    those of the most aggregated level, calendar periods of the fine grid
    (calendar years for a monthly grid) or aligned on ``temporal_origin``. An
    aggregate is dated by the first fine step it covers on a grid labelling
    its periods by their start (``'MS'``), by the last one on a grid labelling
    them by their end (``'ME'``).

    Each fold tests ``test_periods`` adjacent periods: by default the
    ``n_splits`` last blocks, the last one ending with the last period of
    ``X``; with ``test_indices``, the block starting with the period holding
    each date. In a tested period, each series holding every temporal node
    of the period is tested on all its rows; a series holding only some of
    them is warned about and not tested (a temporal reconciliation refuses an
    incomplete period). The last period of ``X`` is left out, neither tested
    nor trained, when no series holds all its nodes (the data stops before
    its end).

    A fold trains on the rows whose node ends at least ``gap + 1`` fine steps
    before the first fine step of the test, so that an aggregate overlapping
    the test or the gap never trains, even when it is dated before them; with
    ``max_train_size``, only on the rows whose node lies entirely within the
    ``max_train_size`` fine steps before the gap.

    Args:
        temporal_hierarchy: Temporal hierarchy ``{name: number of fine
            steps}``.
        n_splits: Number of folds when ``test_indices`` is None (at least 1).
        test_indices: Dates (strings, timestamps, datetimes, dates, numpy
            datetimes, periods) each opening a fold on the period of the most
            aggregated level holding it, for every series; None for the
            default folds. A single value is one date.
        max_train_size: Maximum number of fine steps covered by the training
            rows (rolling window), or None for an expanding window.
        test_periods: Number of periods of the most aggregated level tested
            per fold (cut at the last testable period after a test date).
        gap: Number of fine steps left out between training and test (``h + d
            - 1`` for rows indexed by forecast origin).
        temporal_level: Name or position, among the non-date levels, of the
            index level holding the temporal level of each row; None for the
            level before the date.
        temporal_origin: Start of one period of the most aggregated level;
            None for the Unix epoch.

    Examples:
        >>> import pandas as pd
        >>> quarters = pd.date_range('2022-01-01', periods=12, freq='QS')
        >>> years = quarters[::4]
        >>> index = pd.MultiIndex.from_arrays(
        ...     [['quarter'] * 12 + ['year'] * 3, quarters.append(years)], names=['level', 'date'])
        >>> X = pd.DataFrame({'model': 1.0}, index=index)
        >>> splitter = PeriodOutOfSampleSplit({'year': 4, 'quarter': 1}, n_splits=2)
        >>> [(train.tolist(), test.tolist()) for train, test in splitter.split(X)]
        [([0, 1, 2, 3, 12], [4, 5, 6, 7, 13]), ([0, 1, 2, 3, 4, 5, 6, 7, 12, 13], [8, 9, 10, 11, 14])]

        With ``gap=1``, the last quarter and the year it closes stay out of
        training; with ``max_train_size=4``, so does every row before the
        four quarters preceding the gap:

        >>> train, test = next(PeriodOutOfSampleSplit({'year': 4, 'quarter': 1}, n_splits=1, gap=1).split(X))
        >>> train.tolist()
        [0, 1, 2, 3, 4, 5, 6, 12]
        >>> splitter = PeriodOutOfSampleSplit({'year': 4, 'quarter': 1}, test_indices='2023-06-30', max_train_size=4)
        >>> [(train.tolist(), test.tolist()) for train, test in splitter.split(X)]
        [([0, 1, 2, 3, 12], [4, 5, 6, 7, 13])]
    """

    # Initialisation
    def __init__(
        self,
        temporal_hierarchy: Mapping[str, int],
        n_splits: int = 2,
        *,
        test_indices: Any = None,
        max_train_size: Optional[int] = None,
        test_periods: int = 1,
        gap: int = 0,
        temporal_level: Any = None,
        temporal_origin: Any = None,
    ):
        """Initialize the cross-validator; parameters are stored unchanged and checked by ``split``.

        Args:
            temporal_hierarchy: Temporal hierarchy ``{name: number of fine steps}``.
            n_splits: Number of folds when ``test_indices`` is None.
            test_indices: Test dates, or None.
            max_train_size: Maximum number of training fine steps, or None.
            test_periods: Number of periods tested per fold.
            gap: Number of fine steps between training and test.
            temporal_level: Index level holding the temporal level, or None.
            temporal_origin: Start of one period, or None.

        Examples:
            >>> PeriodOutOfSampleSplit({'year': 12, 'month': 1}, n_splits=3, gap=2).gap
            2
        """
        # Stockage des paramètres tels quels (validés à l'appel de split)
        self.temporal_hierarchy = temporal_hierarchy
        self.n_splits = n_splits
        self.test_indices = test_indices
        self.max_train_size = max_train_size
        self.test_periods = test_periods
        self.gap = gap
        self.temporal_level = temporal_level
        self.temporal_origin = temporal_origin

    # Méthode de lecture des dates de test demandées
    def _requested_dates(self) -> Optional[list]:
        """Return the requested test dates as given, or None without ``test_indices``.

        Raises:
            ValueError: If ``test_indices`` holds positions or tuples.
        """
        # Indices demandés : nature et éléments
        parsed = _parse_test_indices(self.test_indices)
        if parsed is None:
            return None
        # Seules des dates ont un sens : un pli porte sur toutes les séries
        kind, items = parsed
        if kind != _DATES:
            raise ValueError(
                f"{type(self).__name__} takes dates as test_indices (a fold tests a period for every series), "
                f"got {kind}"
            )
        return items

    # Méthode de calcul du nombre de plis
    def get_n_splits(self, X: Any = None, y: Any = None, groups: Any = None) -> int:
        """Return the number of folds without reading the data.

        It is the number of test dates when some are given, ``n_splits``
        otherwise.

        Args:
            X: Ignored, present for sklearn compatibility.
            y: Ignored, present for sklearn compatibility.
            groups: Ignored, present for sklearn compatibility.

        Returns:
            Number of folds.

        Raises:
            ValueError: If ``n_splits`` is not an integer of at least 1, or if
                ``test_indices`` holds something else than dates.

        Examples:
            >>> PeriodOutOfSampleSplit({'year': 12, 'month': 1}, n_splits=3).get_n_splits()
            3
            >>> PeriodOutOfSampleSplit({'year': 12, 'month': 1}, test_indices=['2023-01-01']).get_n_splits()
            1
        """
        # Vérification de n_splits, puis un pli par date demandée
        n_splits = _check_integer(self.n_splits, "n_splits", 1)
        dates = self._requested_dates()
        return n_splits if dates is None else len(dates)

    # Méthode de séparation des indices d'entraînement et de test
    def split(self, X: Any, y: Any = None, groups: Any = None) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
        """Generate the ``(train, test)`` positions of each fold.

        Parameters, ``y`` and ``groups`` are checked when ``split`` is called;
        the data is read when the first fold is requested.

        Args:
            X: Data indexed by ``(..., temporal level, date)``: a DataFrame,
                a Series or the index itself, rows in any order.
            y: Target; when both are pandas objects, its index must equal
                that of ``X``.
            groups: Ignored, with a warning: the series are read from the
                index.

        Returns:
            Generator of ``(train_positions, test_positions)`` integer arrays,
            positions of the rows of ``X`` as given; default folds in
            chronological order, requested folds in the order of the dates.

        Raises:
            TypeError: If the dates of ``X`` are not ``datetime64``.
            ValueError: If a parameter is invalid, if ``X`` and ``y`` have
                different indexes, if ``X`` does not carry the temporal
                hierarchy, if it holds fewer testable periods than the folds
                need, if a test date falls in no testable period, or if a fold
                has no test or no training row.

        Warns:
            UserWarning: If ``groups`` is given, or for each series holding
                only some temporal nodes of a tested period.
        """
        # Vérification des paramètres du découpage, dès l'appel
        n_splits = _check_integer(self.n_splits, "n_splits", 1)
        test_periods = _check_integer(self.test_periods, "test_periods", 1)
        gap = _check_integer(self.gap, "gap", 0)
        max_train_size = None if self.max_train_size is None else _check_integer(
            self.max_train_size, "max_train_size", 1
        )
        dates = self._requested_dates()
        spec = parse_temporal_hierarchy(self.temporal_hierarchy)
        # Vérification de l'alignement de la cible
        _check_target(X, y)
        # Groupes fournis : sans effet, les séries se lisent dans l'index
        if groups is not None:
            warnings.warn(
                f"The groups parameter is ignored by {type(self).__name__}: the series are read from the index of X",
                UserWarning,
            )
        return self._split(X, spec, n_splits, test_periods, gap, max_train_size, dates)

    # Méthode auxiliaire des blocs de périodes testées
    def _test_blocks(
        self, X: Any, layout: _PeriodLayout, spec: Any, n_splits: int, test_periods: int, dates: Optional[list]
    ) -> list:
        """Return the ``(first, stop)`` period codes tested by each fold.

        Raises:
            ValueError: If the testable periods are too few for the default
                folds, or if a requested date falls in no testable period.
        """
        # Cas des plis par défaut : blocs adjacents finissant à la dernière période testable
        if dates is None:
            needed = n_splits * test_periods
            if layout.n_candidates <= needed:
                left_out = len(layout.periods) - layout.n_candidates
                raise ValueError(
                    f"{n_splits} fold(s) of {test_periods} period(s) need more than {needed} periods of the most "
                    f"aggregated temporal level {spec.levels[0]!r}, "
                    f"X holds {layout.n_candidates}"
                    f"{' (its incomplete last period is left out)' if left_out else ''}"
                )
            starts = [layout.n_candidates - (n_splits - fold) * test_periods for fold in range(n_splits)]
            return [(first, first + test_periods) for first in starts]
        # Cas des dates demandées : bloc commençant à la période de chaque date
        index = X.index if isinstance(X, (pd.Series, pd.DataFrame)) else X
        row_dates = index.get_level_values(-1) if isinstance(index, pd.MultiIndex) else index
        blocks = []
        # Parcours des dates demandées : période qui les contient, parmi les périodes testables
        for item in dates:
            stamp = _test_date(item, pd.DatetimeIndex(row_dates))
            start = get_period_boundaries(stamp, layout.calendar.period_freq, origin=layout.calendar.origin)[0]
            first = int(layout.periods.get_indexer([start])[0])
            # Période absente de X, ou dernière période incomplète : refus
            if first < 0 or first >= layout.n_candidates:
                reason = "is incomplete" if first >= 0 else "holds no row of X"
                raise ValueError(f"The period starting {start} of the test date {item!r} {reason}")
            blocks.append((first, min(first + test_periods, layout.n_candidates)))
        return blocks

    # Méthode auxiliaire de génération des plis
    def _split(
        self,
        X: Any,
        spec: Any,
        n_splits: int,
        test_periods: int,
        gap: int,
        max_train_size: Optional[int],
        dates: Optional[list],
    ) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
        """Yield the folds of ``X``, positions in the row order of ``X``."""
        # Périodes, séries et complétude des lignes
        layout = _period_layout(X, spec, self.temporal_level, self.temporal_origin)
        placement = layout.placement
        # Pas fin de la grille
        step = to_offset(layout.freq)
        # Parcours des plis : un bloc de périodes testées chacun
        for fold, (first, stop) in enumerate(self._test_blocks(X, layout, spec, n_splits, test_periods, dates)):
            # Lignes des périodes du bloc
            in_block = (layout.period_codes >= first) & (layout.period_codes < stop)
            # Séries incomplètes dans le bloc : signalées, puis écartées du test
            partial = np.unique(layout.series_codes[in_block & ~layout.complete])
            for code in partial:
                key = layout.series[code]
                label = f"Series {key[0] if len(key) == 1 else key!r}" if key else "The series"
                warnings.warn(
                    f"{label} does not hold every node of its temporal levels in a period tested from "
                    f"{layout.periods[first]}; it is not tested on that period"
                )
            # Lignes de test : séries complètes de chaque période du bloc
            test = np.flatnonzero(in_block & layout.complete)
            if len(test) == 0:
                raise ValueError(f"Fold {fold} has no test row: no series holds a complete period tested from "
                                 f"{layout.periods[first]}")
            # Premier pas fin du test : première date de la grille fine dans la première période
            test_start = pd.date_range(layout.periods[first], periods=1, freq=layout.freq)[0]
            # Lignes d'entraînement : nœud terminé au moins gap + 1 pas avant le test
            trainable = np.asarray(placement.last <= test_start - (gap + 1) * step)
            # Fenêtre glissante : nœud commencé dans les max_train_size pas précédant le gap
            if max_train_size is not None:
                trainable &= np.asarray(placement.first >= test_start - (gap + max_train_size) * step)
            train = np.flatnonzero(trainable)
            if len(train) == 0:
                raise ValueError(
                    f"Fold {fold} has no training row: X ends its first periods less than gap + 1 = {gap + 1} fine "
                    "steps before the test"
                )
            yield train, test
