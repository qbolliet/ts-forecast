"""Calendar of temporal hierarchies: levels, calendar periods and placement of dated rows.

``parse_temporal_hierarchy`` reads a ``{name: number of fine steps}`` mapping
(``{'year': 12, 'quarter': 3, 'month': 1}``) into a ``TemporalSpec``;
``TemporalCalendar`` places dated rows in the calendar periods of its most
aggregated level and in their temporal nodes. ``period_bounds`` gives the
calendar period of many dates at once, ``temporal_level_codes`` reads the
temporal level of index entities and ``fine_frequency`` detects the grid of the
finest level. Pure pandas and numpy.
"""
# Importation des modules
# Modules de base
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

# Modules de manipulation de données
import numpy as np
import pandas as pd

# Utilitaires de fréquence, de parsing et de périodes
from ..frequency import detect_common_frequency
from ..parse import build_frequency_string, parse_frequency
from .utils import get_period_boundaries

# Nombre maximal d'étiquettes citées dans un message d'erreur
_MAX_LABELS_IN_MESSAGE = 5


# Fonction auxiliaire de description courte d'étiquettes
def _preview(labels: Sequence[Any]) -> str:
    """Render the first labels of a sequence for an error message.

    Args:
        labels: Labels to render.

    Returns:
        The ``repr`` of the first labels, comma-separated, followed by
        ``", ..."`` when some labels are left out.
    """
    # Étiquettes citées, puis marque des étiquettes omises
    shown = ", ".join(repr(label) for label in list(labels)[:_MAX_LABELS_IN_MESSAGE])
    return shown + (", ..." if len(labels) > _MAX_LABELS_IN_MESSAGE else "")


# Classe de description d'une hiérarchie temporelle
@dataclass(frozen=True, eq=False)
class TemporalSpec:
    """The ``temporal_hierarchy`` parameter, levels sorted most aggregated first.

    Attributes:
        levels: Names of the temporal levels, most aggregated first.
        steps: Number of fine steps covered by a node of each level (same
            order); the last one is 1.

    Examples:
        >>> hierarchy = parse_temporal_hierarchy({'month': 1, 'year': 12, 'quarter': 3})
        >>> hierarchy.levels, hierarchy.steps, hierarchy.period_steps
        (('year', 'quarter', 'month'), (12, 3, 1), 12)
        >>> hierarchy.offsets().tolist()
        [0, 1, 5]
    """

    # Noms des niveaux temporels, du plus agrégé au plus fin
    levels: Tuple[str, ...]
    # Nombre de pas fins couverts par un nœud de chaque niveau
    steps: Tuple[int, ...]

    # Nombre de pas fins d'une période du niveau le plus agrégé
    @property
    def period_steps(self) -> int:
        """Number of fine steps of a period of the most aggregated level."""
        return self.steps[0]

    # Nom du niveau le plus fin
    @property
    def finest(self) -> str:
        """Name of the finest level (one fine step per node)."""
        return self.levels[-1]

    # Nombre de nœuds de chaque niveau dans une période
    def counts(self) -> np.ndarray:
        """Number of nodes of each level in one period.

        Returns:
            ``np.intp`` array of the node count of each level, from the most
            aggregated level to the finest.
        """
        return np.array([self.period_steps // step for step in self.steps], dtype=np.intp)

    # Position du premier nœud de chaque niveau dans la structure temporelle
    def offsets(self) -> np.ndarray:
        """Position of the first node of each level in the temporal structure.

        Returns:
            ``np.intp`` array of the position of the first node of each level,
            from the most aggregated level to the finest.
        """
        # Cumul des effectifs des niveaux précédents
        return np.concatenate([[0], np.cumsum(self.counts())[:-1]]).astype(np.intp)


# Fonction d'analyse du paramètre temporal_hierarchy
def parse_temporal_hierarchy(temporal_hierarchy: Any) -> TemporalSpec:
    """Read a ``{name: number of fine steps}`` temporal hierarchy.

    Each node of a level covers that many consecutive steps of the finest
    level (the one with 1 step); every count divides the largest one, so that
    each node lies inside one period of the most aggregated level. Levels need
    not nest into each other (``{'year': 12, 'four_months': 4, 'quarter': 3,
    'month': 1}`` gives a grouped structure).

    Args:
        temporal_hierarchy: Mapping level name -> number of fine steps.

    Returns:
        The parsed hierarchy, levels sorted most aggregated first.

    Raises:
        ValueError: If the mapping is empty, if a name is not a non-empty
            string, if a count is not a positive integer, if two levels share
            a count, if no level has 1 step, or if a count does not divide the
            largest one.

    Examples:
        >>> parse_temporal_hierarchy({'year': 4, 'semester': 2, 'quarter': 1}).levels
        ('year', 'semester', 'quarter')
    """
    # Vérification de la forme du paramètre
    if not isinstance(temporal_hierarchy, Mapping) or not temporal_hierarchy:
        raise ValueError(
            "temporal_hierarchy must be a non-empty {name: number of fine steps} mapping, "
            f"got {temporal_hierarchy!r}"
        )
    # Parcours des niveaux : contrôle du nom et du nombre de pas
    for name, step in temporal_hierarchy.items():
        if not isinstance(name, str) or not name:
            raise ValueError(f"The temporal level names must be non-empty strings, got {name!r}")
        if isinstance(step, bool) or not isinstance(step, (int, np.integer)) or step < 1:
            raise ValueError(f"The temporal level {name!r} must cover a positive integer number of steps, got {step!r}")
    # Nombres de pas, sans répétition
    steps = [int(step) for step in temporal_hierarchy.values()]
    if len(set(steps)) != len(steps):
        raise ValueError(f"Two temporal levels cover the same number of steps: {dict(temporal_hierarchy)}")
    # Présence du niveau le plus fin
    if 1 not in steps:
        raise ValueError(f"temporal_hierarchy needs a finest level covering 1 step, got {dict(temporal_hierarchy)}")
    # Imbrication de chaque niveau dans une période du niveau le plus agrégé
    largest = max(steps)
    misfits = [name for name, step in temporal_hierarchy.items() if largest % int(step)]
    if misfits:
        raise ValueError(
            f"Each temporal level must divide the most aggregated one ({largest} steps): {misfits} do not"
        )
    # Niveaux triés du plus agrégé au plus fin
    ordered = sorted(temporal_hierarchy.items(), key=lambda item: -int(item[1]))
    return TemporalSpec(levels=tuple(name for name, _ in ordered), steps=tuple(int(step) for _, step in ordered))


# Fonction de calcul des bornes de la période de chaque date
def period_bounds(
    dates: Any,
    frequency: str,
    origin: Any = None,
) -> Tuple[pd.DatetimeIndex, pd.DatetimeIndex]:
    """Return the calendar period ``[start, end)`` holding each date.

    The periods are those of :func:`tsforecast.utils.time.get_period_boundaries`
    (anchors honoured, multiplied periods aligned on the Unix epoch or on
    ``origin``). The bounds are computed once per period, the dates being read
    in chronological order, so that many dates cost as many calls as periods.

    Args:
        dates: Dates, in any order and with repetitions (anything
            ``pd.DatetimeIndex`` accepts).
        frequency: Period frequency (``'YE'``, ``'2QE'``, ``'YE-JUN'``...).
        origin: Start of one period of a multiplied frequency, or None.

    Returns:
        Pair ``(starts, ends)`` of ``DatetimeIndex`` aligned with ``dates``:
        start of the period of each date, and its end (excluded).

    Raises:
        ValueError: If the frequency is unsupported or a date is missing.

    Examples:
        >>> import pandas as pd
        >>> dates = pd.DatetimeIndex(['2024-08-31', '2023-12-31', '2024-03-31'])
        >>> starts, ends = period_bounds(dates, 'YE-JUN')
        >>> starts.strftime('%Y-%m').tolist(), ends.strftime('%Y-%m').tolist()
        (['2024-07', '2023-07', '2023-07'], ['2025-07', '2024-07', '2024-07'])
    """
    # Conversion en dates et refus des dates manquantes
    dates = pd.DatetimeIndex(dates)
    if dates.hasnans:
        raise ValueError("The dates must not contain missing values (NaT)")
    # Code de chaque date et dates distinctes
    codes, distinct = pd.factorize(dates)
    distinct = pd.DatetimeIndex(distinct)
    # Début et fin de la période de chaque date distincte
    starts: List[Any] = [None] * len(distinct)
    ends: List[Any] = [None] * len(distinct)
    # Période en cours de parcours : (début, fin exclue)
    current: Optional[Tuple[pd.Timestamp, pd.Timestamp]] = None
    # Parcours des dates distinctes dans l'ordre chronologique : une période calculée une fois
    for position in np.argsort(distinct.asi8, kind="stable"):
        date = distinct[position]
        # Nouvelle période dès que la date sort de la période courante
        if current is None or not current[0] <= date < current[1]:
            current = get_period_boundaries(date, frequency, origin=origin)
        starts[position], ends[position] = current
    # Diffusion des bornes aux dates
    start_index = pd.DatetimeIndex(starts) if starts else dates[:0]
    end_index = pd.DatetimeIndex(ends) if ends else dates[:0]
    return start_index[codes], end_index[codes]


# Classe du placement de lignes datées dans les périodes
class TemporalPlacement(NamedTuple):
    """Period, temporal node and span of each row.

    Attributes:
        period_start: Start of the period of the most aggregated level
            holding each row.
        node: Position of the temporal node of each row in the temporal
            structure (``np.intp`` array).
        first: Date of the first fine step covered by the node of each row.
        last: Date of the last fine step covered by the node of each row.
    """

    # Début de la période du niveau le plus agrégé de chaque ligne
    period_start: pd.DatetimeIndex
    # Position du nœud temporel de chaque ligne
    node: np.ndarray
    # Date du premier pas fin couvert par le nœud de chaque ligne
    first: pd.DatetimeIndex
    # Date du dernier pas fin couvert par le nœud de chaque ligne
    last: pd.DatetimeIndex


# Classe du calendrier d'une hiérarchie temporelle
@dataclass(frozen=True, eq=False)
class TemporalCalendar:
    """Calendar periods of a temporal hierarchy on a fine grid.

    A period of the most aggregated level is the fine grid frequency
    multiplied by its number of steps (``'12MS'`` for twelve months),
    aligned on the Unix epoch (calendar years for monthly or quarterly grids,
    days for hourly grids) or on ``origin``; it must hold exactly that many
    dates of the fine grid. A node is dated by its first fine step on a grid
    labelling its periods by their start (``'MS'``, ``'QS'``, ``'D'``,
    ``'h'``...), by its last one on a grid labelling them by their end
    (``'ME'``, ``'QE'``, ``'W-SUN'``).

    Attributes:
        spec: Temporal hierarchy.
        freq: Pandas alias of the fine grid.
        period_freq: Pandas alias of the periods of the most aggregated level.
        end_labelled: Whether the fine grid labels its periods by their end.
        origin: Start of one period of the most aggregated level, or None for
            the Unix epoch.

    Examples:
        >>> import pandas as pd
        >>> hierarchy = parse_temporal_hierarchy({'year': 4, 'quarter': 1})
        >>> calendar = TemporalCalendar.build(hierarchy, 'QE-DEC')
        >>> calendar.period_freq, calendar.end_labelled
        ('4QE-DEC', True)
        >>> placement = calendar.locate(np.array([0, 1]), pd.DatetimeIndex(['2024-12-31', '2024-06-30']))
        >>> placement.period_start.strftime('%Y-%m-%d').tolist(), placement.node.tolist()
        (['2024-01-01', '2024-01-01'], [0, 2])
    """

    # Hiérarchie temporelle
    spec: TemporalSpec
    # Alias pandas de la grille fine
    freq: str
    # Alias pandas des périodes du niveau le plus agrégé
    period_freq: str
    # Grille étiquetant ses périodes par leur fin
    end_labelled: bool
    # Début d'une période du niveau le plus agrégé, None pour l'époque Unix
    origin: Optional[pd.Timestamp]

    # Construction depuis la grille fine
    @classmethod
    def build(cls, spec: TemporalSpec, freq: str, origin: Any = None) -> "TemporalCalendar":
        """Build the calendar of ``spec`` on the fine grid ``freq``.

        Args:
            spec: Temporal hierarchy.
            freq: Pandas alias of the fine grid.
            origin: Date at which a period of the most aggregated level
                starts, or None for the Unix epoch.

        Returns:
            The calendar.

        Raises:
            ValueError: If ``origin`` is not a date.
        """
        # Décomposition de la fréquence fine
        parsed = parse_frequency(freq)
        # Période du niveau le plus agrégé : fréquence fine multipliée
        period_freq = build_frequency_string(
            parsed.freq, parsed.position, parsed.suffix, multiplier=parsed.multiplier * spec.period_steps
        )
        # Conversion de l'origine en date
        if origin is not None:
            try:
                origin = pd.Timestamp(origin)
            except (TypeError, ValueError) as error:
                raise ValueError(f"temporal_origin must be a date, got {origin!r}") from error
            if pd.isna(origin):
                raise ValueError("temporal_origin must be a date, got a missing value")
        return cls(
            spec=spec,
            freq=freq,
            period_freq=period_freq,
            # Étiquette de fin : position 'E' et semaines ancrées sur leur dernier jour
            end_labelled=parsed.position == "E" or parsed.freq == "W",
            origin=origin,
        )

    # Grilles fines des périodes contenant des dates
    def _place(self, dates: pd.DatetimeIndex) -> Tuple[List[pd.Timestamp], np.ndarray, Dict[pd.Timestamp, pd.DatetimeIndex]]:
        """Return the period start and the fine position of each date, and the grid of each period.

        Args:
            dates: Distinct dates of the rows.

        Returns:
            Triple ``(starts, positions, grids)``: start of the period of each
            date, position of each date in the fine grid of its period, and the
            dictionary period start -> fine grid of the period.

        Raises:
            ValueError: If the fine grid does not tile a period with the
                expected number of steps, or if a date is off the fine grid.
        """
        # Bornes de la période de chaque date
        starts, ends = period_bounds(dates, self.period_freq, self.origin)
        # Code de la période de chaque date, périodes dans l'ordre chronologique
        period_codes, distinct = pd.factorize(starts, sort=True)
        # Dates de chaque période, regroupées par un tri stable sur (période, date)
        order = np.lexsort((dates.asi8, period_codes))
        bounds = np.cumsum(np.bincount(period_codes, minlength=len(distinct)))[:-1]
        # Dictionnaire début de période -> dates de la grille fine de la période
        grids: Dict[pd.Timestamp, pd.DatetimeIndex] = {}
        # Position de chaque date dans la grille fine de sa période
        positions = np.empty(len(dates), dtype=np.intp)
        # Parcours des périodes : grille fine, contrôle du pavage, position des dates
        for code, rows in enumerate(np.split(order, bounds)):
            start, end = distinct[code], ends[rows[0]]
            grid = pd.date_range(start, end, freq=self.freq, inclusive="left")
            # Vérification du pavage de la période par la grille fine
            if len(grid) != self.spec.period_steps:
                raise ValueError(
                    f"The '{self.freq}' grid holds {len(grid)} dates in the period {start} - {end} of the "
                    f"most aggregated temporal level, not {self.spec.period_steps}: this grid cannot carry "
                    "the temporal hierarchy"
                )
            # Position des dates de la période dans sa grille ; une date hors grille est refusée
            located = grid.get_indexer(dates[rows])
            if (located < 0).any():
                date = dates[rows[int(np.flatnonzero(located < 0)[0])]]
                raise ValueError(f"The date {date} is not on the '{self.freq}' grid of its period {start} - {end}")
            positions[rows] = located
            grids[start] = grid
        return list(starts), positions, grids

    # Placement de lignes datées
    def locate(self, level_codes: np.ndarray, dates: pd.DatetimeIndex) -> TemporalPlacement:
        """Place each row in its period and its temporal node.

        Args:
            level_codes: Position in ``spec.levels`` of the temporal level of
                each row.
            dates: Date of each row.

        Returns:
            The period, node, first and last fine dates of each row.

        Raises:
            ValueError: If a date is not on the fine grid of its period, or if
                an aggregate row is not dated by the first (start-labelled
                grid) or the last (end-labelled grid) fine step of a node.
        """
        # Code de la date de chaque ligne et dates distinctes
        date_codes, distinct = pd.factorize(pd.DatetimeIndex(dates))
        distinct = pd.DatetimeIndex(distinct)
        # Début de période, position fine et grilles des dates distinctes
        starts, fine_positions, grids = self._place(distinct)
        # Diffusion aux lignes
        row_position = fine_positions[date_codes]
        # Nombre de pas fins du nœud de chaque ligne
        steps = np.asarray(self.spec.steps, dtype=np.intp)[level_codes]
        # Rang du nœud : un nœud est daté par son premier ou par son dernier pas fin
        anchor = row_position + 1 if self.end_labelled else row_position
        aligned = anchor % steps == 0
        rank = anchor // steps - (1 if self.end_labelled else 0)
        # Refus d'une ligne d'agrégat datée hors des dates de ses nœuds
        if not aligned.all():
            first = int(np.flatnonzero(~aligned)[0])
            side = "last" if self.end_labelled else "first"
            raise ValueError(
                f"A row of the temporal level {self.spec.levels[level_codes[first]]!r} is dated {dates[first]}, "
                f"which is not the {side} '{self.freq}' step of one of its periods: on this grid, an aggregate "
                f"is dated by the {side} fine step it covers"
            )
        # Position du nœud dans la structure temporelle
        node = self.spec.offsets()[level_codes] + rank
        # Début de période de chaque ligne
        period_start = pd.DatetimeIndex([starts[code] for code in date_codes])
        # Premier et dernier pas fins couverts par chaque nœud
        first_position = rank * steps
        last_position = (rank + 1) * steps - 1
        first = pd.DatetimeIndex(
            [grids[starts[code]][offset] for code, offset in zip(date_codes, first_position)]
        )
        last = pd.DatetimeIndex(
            [grids[starts[code]][offset] for code, offset in zip(date_codes, last_position)]
        )
        return TemporalPlacement(period_start=period_start, node=node.astype(np.intp), first=first, last=last)


# Fonction auxiliaire de position du niveau temporel
def _temporal_level_position(temporal_level: Any, names: Sequence[Hashable]) -> int:
    """Return the position of the temporal level among the non-date levels.

    Args:
        temporal_level: Name of the level, or its position (negative positions
            count from the last non-date level); None for the last one.
        names: Names of the non-date index levels.

    Returns:
        Non-negative position of the level.

    Raises:
        ValueError: If ``temporal_level`` is neither a valid position nor the
            name of a non-date level.
    """
    # Niveau par défaut : le dernier avant la date
    n_levels = len(names)
    if temporal_level is None:
        return n_levels - 1
    # Cas d'une position : entier qui n'est pas le nom d'un niveau
    if isinstance(temporal_level, (int, np.integer)) and not isinstance(temporal_level, bool) and temporal_level not in names:
        # Position négative comptée depuis le dernier niveau précédant la date
        position = int(temporal_level) + (n_levels if temporal_level < 0 else 0)
        if not 0 <= position < n_levels:
            raise ValueError(
                f"temporal_level {temporal_level} is not a non-date level position (0 to {n_levels - 1})"
            )
        return position
    # Cas d'un nom : vérification de son existence
    if temporal_level not in names:
        raise ValueError(f"{temporal_level!r} is not a non-date index level; levels: {list(names)}")
    return list(names).index(temporal_level)


# Fonction de lecture du niveau temporel des entités d'un index
def temporal_level_codes(
    level_names: Sequence[Hashable],
    entities: Sequence[tuple],
    spec: TemporalSpec,
    temporal_level: Any = None,
) -> Tuple[int, np.ndarray]:
    """Read the temporal level of each distinct entity of an index.

    The entities are the distinct combinations of the non-date levels (as
    :func:`tsforecast.panel.utils.get_entity_codes` returns them); one of
    these levels holds the temporal level of each row. The level is read once
    per entity, the caller broadcasting it to the rows by the entity codes.

    Args:
        level_names: Names of the non-date index levels.
        entities: Distinct entity keys (tuples of non-date labels).
        spec: Temporal hierarchy.
        temporal_level: Name or position of the temporal level among the
            non-date levels; None for the level just before the date.

    Returns:
        Pair ``(position, codes)``: position of the temporal level among the
        non-date levels, and the code in ``spec.levels`` of the temporal level
        of each entity (``np.intp`` array).

    Raises:
        ValueError: If the index has no level besides the date, if
            ``temporal_level`` is unknown, or if a label is not a level of
            ``spec``.

    Examples:
        >>> hierarchy = parse_temporal_hierarchy({'year': 4, 'quarter': 1})
        >>> position, codes = temporal_level_codes(['node', 'level'], [('A', 'quarter'), ('A', 'year')], hierarchy)
        >>> position, codes.tolist()
        (1, [1, 0])
    """
    # Noms des niveaux précédant la date
    names = list(level_names)
    if not names:
        raise ValueError(
            "Temporal hierarchies need an index level holding the temporal level of each row "
            "before the date level"
        )
    # Position du niveau temporel
    position = _temporal_level_position(temporal_level, names)
    # Dictionnaire nom de niveau temporel -> code
    lookup = {name: code for code, name in enumerate(spec.levels)}
    # Code du niveau temporel de chaque entité distincte (-1 pour une étiquette inconnue)
    codes = np.array([lookup.get(entity[position], -1) for entity in entities], dtype=np.intp)
    # Refus des étiquettes qui ne sont pas des niveaux temporels
    if (codes < 0).any():
        unknown = list(dict.fromkeys(entities[code][position] for code in np.flatnonzero(codes < 0)))
        raise ValueError(
            f"Labels {_preview(unknown)} of the temporal index level {names[position]!r} are not levels of "
            f"temporal_hierarchy {list(spec.levels)}"
        )
    return position, codes


# Fonction de détection de la grille fine
def fine_frequency(
    dates: pd.DatetimeIndex,
    entity_codes: np.ndarray,
    level_codes: np.ndarray,
    spec: TemporalSpec,
) -> str:
    """Detect the grid of the rows of the finest temporal level.

    Each series of the finest level (one entity code) must lie on the same
    grid; a series with a single date is ignored.

    Args:
        dates: Date of each row.
        entity_codes: Entity code of each row.
        level_codes: Temporal level code of each row (position in
            ``spec.levels``).
        spec: Temporal hierarchy.

    Returns:
        Pandas alias of the fine grid.

    Raises:
        ValueError: If no series of the finest level has a detectable regular
            grid, or if the series are on different grids.

    Examples:
        >>> import numpy as np
        >>> import pandas as pd
        >>> hierarchy = parse_temporal_hierarchy({'year': 4, 'quarter': 1})
        >>> dates = pd.DatetimeIndex(['2024-01-01', '2024-04-01', '2024-07-01', '2024-10-01', '2024-01-01'])
        >>> fine_frequency(dates, np.array([0, 0, 0, 0, 1]), np.array([1, 1, 1, 1, 0]), hierarchy)
        'QS-JAN'
    """
    # Lignes du niveau le plus fin
    fine = np.asarray(level_codes) == len(spec.levels) - 1
    # Détection de la fréquence commune aux séries de ce niveau
    freq = detect_common_frequency(pd.DatetimeIndex(dates)[fine], np.asarray(entity_codes)[fine])
    if freq is None:
        raise ValueError(
            f"The grid of the finest temporal level {spec.finest!r} cannot be detected: the rows of that level "
            "need a regular grid with at least two dates in one series; diagnose the dates with "
            "tsforecast.utils.frequency.diagnose_grid and snap them onto their grid with snap_to_grid"
        )
    return freq
