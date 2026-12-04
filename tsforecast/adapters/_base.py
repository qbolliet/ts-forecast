"""Shared toolkit of the third-party adapters of ``tsforecast.adapters``.

Provides ``import_optional`` (deferred import of an optional package with an
installation hint), ``TemporalLayout`` (analysis of a time series or panel index:
entities, integer entity codes, dates, grid frequency), ``entity_rank`` (order of
the entities by label, whatever the order of the rows), ``find_trailing_rows``
(training rows after the last observed target of their entity, read as known
covariates rather than holes), ``steps_between`` (grid
steps between two dates), ``check_regular_grid`` (refusal of dates off a regular
grid, pointing to the preparation helpers of ``tsforecast.utils.frequency``),
``restore_row_order`` (realignment of a third-party output on the rows of ``X``)
and ``check_adapter_input`` (common validation of the inputs of ``fit`` and
``predict``).
"""
# Importation des modules
# Modules de base
import importlib
from dataclasses import dataclass
from types import ModuleType
from typing import Any, Hashable, Optional, Sequence, Tuple, Union

# Modules de manipulation de données
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.utils.validation import validate_data

# tsforecast
from tsforecast.panel.utils import check_entity_labels, get_entity_codes
from tsforecast.utils.duration import get_duration_nanoseconds
from tsforecast.utils.frequency import detect_common_frequency, to_pandas_freq

# Nombre maximal d'étiquettes citées dans un message d'erreur
_MAX_LABELS_IN_MESSAGE = 5

# Indication des fonctions de préparation d'une grille régulière, ajoutée aux erreurs de grille
GRID_HINT = (
    "diagnose the dates with tsforecast.utils.frequency.diagnose_grid, snap them onto their grid "
    "with snap_to_grid, and harmonize start / end positions with tsforecast.utils.position.convert_position"
)


# Fonction d'import différé d'un paquet optionnel
def import_optional(module: str, extra: Optional[str] = None, *, requirement: Optional[str] = None) -> ModuleType:
    """Import an optional third-party module, with an installation hint if it is missing.

    Only the absence of ``module`` itself (or of one of its parent packages)
    is turned into an installation hint; any other import error (missing
    transitive dependency, broken installation, error raised by the package)
    propagates unchanged. The hint installs ``requirement`` when given (a
    package installed apart from ``ts-forecast``, such as a Git reference),
    else the ``extra`` of ``ts-forecast``, else the package itself.

    Args:
        module: Dotted name of the module to import (``'darts'``,
            ``'sktime.forecasting.base'``).
        extra: Name of the ``ts-forecast`` extra that installs it
            (``'adapters-darts'``), or None.
        requirement: Requirement installing it apart from ``ts-forecast``
            (``'package @ git+https://...'``), or None.

    Returns:
        The imported module.

    Raises:
        ImportError: If ``module`` or one of its parent packages is not
            installed; the message names the package and what to install.

    Examples:
        >>> import_optional('json', 'adapters-example').dumps([1])
        '[1]'
        >>> try:
        ...     import_optional('tsforecast_missing_package.sub', 'adapters-example')
        ... except ImportError as error:
        ...     print(error)
        Module 'tsforecast_missing_package.sub' requires the 'tsforecast_missing_package' package. Install it with: pip install 'ts-forecast[adapters-example]'
        >>> try:
        ...     import_optional('tsforecast_missing_package', requirement='missing @ git+https://example.org/missing.git')
        ... except ImportError as error:
        ...     print(error)
        Module 'tsforecast_missing_package' requires the 'tsforecast_missing_package' package. Install it with: pip install 'missing @ git+https://example.org/missing.git'
    """
    # Tentative d'import
    try:
        return importlib.import_module(module)
    except ModuleNotFoundError as error:
        missing = error.name
        # Absence du module demandé ou d'un paquet parent : message d'installation
        if missing is not None and (module == missing or module.startswith(missing + ".")):
            package = module.split(".")[0]
            # Cible d'installation : exigence propre, sinon extra de ts-forecast, sinon le paquet seul
            if requirement is not None:
                target = requirement
            elif extra is not None:
                target = f"ts-forecast[{extra}]"
            else:
                target = package
            raise ImportError(
                f"Module '{module}' requires the '{package}' package. Install it with: pip install '{target}'"
            ) from error
        # Toute autre absence (dépendance du paquet tiers) remonte telle quelle
        raise


# Fonction auxiliaire de description courte d'étiquettes
def _preview(labels: Any) -> str:
    """Render the first labels of a sequence for an error message.

    Args:
        labels: Labels to render, in any iterable.

    Returns:
        The ``repr`` of the first labels, comma-separated, followed by
        ``", ..."`` when some labels are left out.
    """
    labels = list(labels)
    shown = ", ".join(repr(label) for label in labels[:_MAX_LABELS_IN_MESSAGE])
    return shown + (", ..." if len(labels) > _MAX_LABELS_IN_MESSAGE else "")


# Fonction de rang des entités dans l'ordre de leurs étiquettes
def entity_rank(entities: Sequence[tuple]) -> np.ndarray:
    """Rank each entity in the order of its labels, independently of the order of the rows.

    Labels that cannot be compared with each other (``1`` and ``'a'`` on the
    same level) keep the order of the codes, the order of first appearance.

    Args:
        entities: Entity keys (tuples), in the order of their codes.

    Returns:
        ``np.intp`` rank of each entity; the order of the codes when the
        labels cannot be compared.

    Examples:
        >>> entity_rank([('B',), ('A',), ('C',)]).tolist()
        [1, 0, 2]
        >>> entity_rank([(1,), ('a',)]).tolist()
        [0, 1]
    """
    # Rang par défaut : ordre des codes
    rank = np.arange(len(entities), dtype=np.intp)
    # Série ou entité unique : rien à ordonner
    if len(entities) < 2:
        return rank
    # Tri des étiquettes d'entité
    try:
        order = pd.MultiIndex.from_tuples(list(entities)).argsort()
    except TypeError:
        # Étiquettes non comparables : ordre des codes gardé
        return rank
    # Rang de chaque entité, rangé à son code
    rank[order] = np.arange(len(entities), dtype=np.intp)
    return rank


# Classe de gestion de données temporelles et de panel
@dataclass(frozen=True, eq=False)
class TemporalLayout:
    """Temporal and entity structure of the index of a time series or panel.

    A time series is a single degenerate entity ``()``; a panel has a
    ``MultiIndex`` whose last level holds the dates and whose other levels
    identify the entity. Entities are identified by integer codes, never by a
    tuple per row.

    Attributes:
        entity_names: Names of the entity levels (``()`` for a time series).
        time_name: Name of the time level.
        entities: Distinct entity keys (tuples), in the order of the codes,
            i.e. of first appearance.
        codes: Entity code of each row (read-only ``np.intp`` array).
        dates: Date of each row, in the unit of the input.
        freq: Pandas alias of the grid frequency (``'MS'``, ``'QE-DEC'``,
            ``'2W-SUN'``), or None when it is not known.

    Examples:
        >>> import pandas as pd
        >>> index = pd.MultiIndex.from_product(
        ...     [['FR', 'DE'], pd.date_range('2024-01-01', periods=3, freq='MS')],
        ...     names=['country', 'date'])
        >>> layout = TemporalLayout.from_index(index)
        >>> layout.is_panel, layout.entities, layout.freq
        (True, (('FR',), ('DE',)), 'MS')
        >>> layout.codes.tolist()
        [0, 0, 0, 1, 1, 1]
        >>> TemporalLayout.from_index(pd.date_range('2024-01-01', periods=3, freq='D')).entities
        ((),)
    """

    # Noms des niveaux d'entité, dans l'ordre de l'index (vide pour une série)
    entity_names: Tuple[Hashable, ...]
    # Nom du niveau des dates
    time_name: Hashable
    # Clé tuple de chaque entité, rangée à son code (ordre de première apparition)
    entities: Tuple[tuple, ...]
    # Code entier de l'entité de chaque ligne, en lecture seule
    codes: np.ndarray
    # Date de chaque ligne, dans l'unité de l'entrée
    dates: pd.DatetimeIndex
    # Alias pandas de la fréquence de la grille, ou None si elle est illisible
    freq: Optional[str]

    # Propriété indiquant la présence de niveaux d'entité
    @property
    def is_panel(self) -> bool:
        """Whether the index has entity levels."""
        return len(self.entity_names) > 0

    # Propriété du nombre d'entités distinctes
    @property
    def n_entities(self) -> int:
        """Number of distinct entities (1 for a time series)."""
        return len(self.entities)

    # Propriété de l'unité de stockage des dates
    @property
    def unit(self) -> str:
        """Resolution of the dates (``'s'``, ``'ms'``, ``'us'`` or ``'ns'``)."""
        return self.dates.unit

    # Construction depuis un index
    @classmethod
    def from_index(
        cls,
        index: pd.Index,
        *,
        freq: Optional[str] = None,
        detect_freq: bool = True,
    ) -> "TemporalLayout":
        """Analyse a ``DatetimeIndex`` or an ``(entity..., date)`` ``MultiIndex``.

        Args:
            index: Index of the data. Rows may come in any order and entities
                may cover different dates.
            freq: Grid frequency to record, in any notation accepted by
                :func:`tsforecast.utils.frequency.to_pandas_freq`; when given,
                no detection takes place.
            detect_freq: When ``freq`` is None, whether to detect the
                frequency from the dates. The entities with at least two dates
                must agree; entities with a single date are ignored.

        Returns:
            The layout of the index.

        Raises:
            TypeError: If the dates are not ``datetime64`` (``Period`` labels
                included: convert them with ``to_timestamp()``), or if the
                ``MultiIndex`` has a single level.
            ValueError: If a date or an entity label is missing, if an
                ``(entity, date)`` pair is duplicated, or if the entities are
                on different grids (the message points to the preparation
                helpers).

        Examples:
            >>> import pandas as pd
            >>> dates = pd.DatetimeIndex(['2024-03-31', '2023-12-31', '2024-06-30'])
            >>> TemporalLayout.from_index(dates).freq
            'QE-DEC'
            >>> TemporalLayout.from_index(dates[:1], freq='Q').freq
            'QE'
        """
        # Séparation des niveaux d'entité et du niveau temporel
        if isinstance(index, pd.MultiIndex):
            if index.nlevels < 2:
                raise TypeError("A panel MultiIndex needs entity levels and a last date level")
            time_values = index.get_level_values(-1)
            entity_names = tuple(index.names[:-1])
            time_name = index.names[-1]
        else:
            time_values = index
            entity_names = ()
            time_name = index.name

        # Vérification du type des dates
        if isinstance(time_values, pd.PeriodIndex):
            raise TypeError(
                "Period labels are not supported: convert them to dates with to_timestamp()"
            )
        if not isinstance(time_values, pd.DatetimeIndex):
            raise TypeError(
                f"The time labels must be datetime64, got dtype {time_values.dtype}"
            )
        if time_values.hasnans:
            raise ValueError("The time labels contain missing dates (NaT)")

        # Étiquettes d'entité manquantes refusées, puis codes entiers d'entité
        if entity_names:
            check_entity_labels(index)
        codes, entities = get_entity_codes(index)
        codes = np.array(codes, dtype=np.intp)
        codes.setflags(write=False)

        # Couples (entité, date) uniques : condition du réalignement des sorties
        if index.has_duplicates:
            duplicated = index[index.duplicated()]
            raise ValueError(f"Duplicated (entity, date) rows: {_preview(duplicated.unique())}")

        dates = pd.DatetimeIndex(time_values, name=time_name)
        # Fréquence imposée, détectée, ou inconnue
        if freq is not None:
            frequency = to_pandas_freq(freq)
        elif detect_freq:
            # Entités sur des grilles différentes : renvoi vers les fonctions de préparation
            try:
                frequency = detect_common_frequency(dates, codes)
            except ValueError as error:
                raise ValueError(
                    f"{error}; {GRID_HINT} (FrequencyConverter changes the frequency of an entity)"
                ) from error
        else:
            frequency = None
        return cls(
            entity_names=entity_names,
            time_name=time_name,
            entities=tuple(entities),
            codes=codes,
            dates=dates,
            freq=frequency,
        )

    # Dernière date de chaque entité
    def last_dates(self) -> pd.DatetimeIndex:
        """Return the last date of each entity, in the order of the codes.

        Returns:
            One date per entity, in the unit of the input; ``NaT`` for an
            entity without rows (layout of a subset, see :meth:`select`).

        Examples:
            >>> import pandas as pd
            >>> index = pd.MultiIndex.from_arrays(
            ...     [['A', 'B', 'A'], pd.to_datetime(['2024-01-01', '2024-03-01', '2024-02-01'])])
            >>> TemporalLayout.from_index(index).last_dates().strftime('%Y-%m').tolist()
            ['2024-02', '2024-03']
        """
        # Dernière date par code, NaT pour un code sans ligne
        last = pd.Series(self.dates).groupby(self.codes, sort=True).max().reindex(range(self.n_entities))
        return pd.DatetimeIndex(last, name=self.time_name)

    # Disposition d'un sous-ensemble des lignes
    def select(self, rows: np.ndarray) -> "TemporalLayout":
        """Return the layout of a subset of the rows, entities and codes kept.

        The entities (and therefore the codes) of ``self`` are kept, even an
        entity left without rows, so that per-entity arrays computed on the
        subset stay indexed like those of ``self``.

        Args:
            rows: Boolean mask or integer positions of the rows to keep.

        Returns:
            The layout of the selected rows, with the frequency of ``self``.

        Examples:
            >>> import numpy as np
            >>> import pandas as pd
            >>> index = pd.MultiIndex.from_product([['A', 'B'], pd.date_range('2024-01-01', periods=3, freq='MS')])
            >>> layout = TemporalLayout.from_index(index)
            >>> subset = layout.select(np.array([True, True, False, True, False, False]))
            >>> subset.codes.tolist(), subset.last_dates().strftime('%Y-%m').tolist()
            ([0, 0, 1], ['2024-02', '2024-01'])
        """
        # Codes en lecture seule et dates des lignes gardées
        codes = np.array(self.codes[rows], dtype=np.intp)
        codes.setflags(write=False)
        return TemporalLayout(
            entity_names=self.entity_names,
            time_name=self.time_name,
            entities=self.entities,
            codes=codes,
            dates=pd.DatetimeIndex(self.dates[rows], name=self.time_name),
            freq=self.freq,
        )

    # Correspondance des entités d'un autre layout
    def match_entities(self, other: "TemporalLayout") -> np.ndarray:
        """Locate the entity of each row of another layout among the entities of this one.

        Typical use: ``self`` describes the training data and ``other`` the
        data to predict.

        Args:
            other: Layout of the rows to locate.

        Returns:
            For each row of ``other``, the code of its entity in ``self``, or
            ``-1`` when the entity is unknown (``np.intp`` array).

        Raises:
            ValueError: If the two layouts do not have the same number of
                entity levels.

        Examples:
            >>> import pandas as pd
            >>> dates = pd.date_range('2024-01-01', periods=2, freq='MS')
            >>> train = TemporalLayout.from_index(pd.MultiIndex.from_product([['A', 'B'], dates]))
            >>> test = TemporalLayout.from_index(pd.MultiIndex.from_product([['B', 'C'], dates[-1:]]))
            >>> train.match_entities(test).tolist()
            [1, -1]
        """
        # Vérification de la correspondance des entités
        if len(other.entity_names) != len(self.entity_names):
            raise ValueError(
                f"Expected {len(self.entity_names)} entity level(s), got {len(other.entity_names)}"
            )
        # Correspondance calculée une fois par entité distincte, puis diffusée par les codes
        lookup = {entity: code for code, entity in enumerate(self.entities)}
        per_entity = np.array([lookup.get(entity, -1) for entity in other.entities], dtype=np.intp)
        return per_entity[other.codes]


# Lignes d'entraînement postérieures à la dernière cible observée de leur entité
@dataclass(frozen=True, eq=False)
class TrailingRows:
    """Training rows dated after the last observed target of their entity.

    At a forecast origin, the last rows of the training data carry known
    features but no target yet (a target is published with a delay): these
    trailing rows are not holes of the target history, which ends at the last
    observed target; their features are the known covariates of the first
    forecast steps.

    Attributes:
        trailing: Flag of each row (read-only boolean array): True for a row
            dated after the last row of its entity with an observed target, or
            for any row of an entity without observed target.
        last_target_dates: Date of the last row with an observed target of
            each entity, in the order of the codes, in the unit of the input
            (``NaT`` for an entity without observed target).
        empty: Codes of the entities without any observed target
            (``np.intp`` array).

    Examples:
        >>> import numpy as np
        >>> import pandas as pd
        >>> layout = TemporalLayout.from_index(pd.date_range('2024-01-01', periods=4, freq='MS'))
        >>> rows = find_trailing_rows(layout, np.array([1.0, 2.0, np.nan, np.nan]))
        >>> rows.trailing.tolist(), rows.any
        ([False, False, True, True], True)
    """

    # Indicatrice de ligne finale sans cible, par ligne, en lecture seule
    trailing: np.ndarray
    # Date de la dernière cible observée de chaque entité, rangée à son code (NaT sans cible)
    last_target_dates: pd.DatetimeIndex
    # Codes des entités sans aucune cible observée
    empty: np.ndarray

    # Propriété indiquant la présence d'au moins une ligne finale
    @property
    def any(self) -> bool:
        """Whether at least one row is a trailing row."""
        return bool(self.trailing.any())


# Fonction de repérage des lignes finales sans cible de chaque entité
def find_trailing_rows(layout: TemporalLayout, targets: Any) -> TrailingRows:
    """Flag the rows dated after the last observed target of their entity.

    A row has an observed target when at least one of its targets is not
    missing. A missing target followed, in its entity, by an observed one is
    an inner hole: its row is not flagged.

    Args:
        layout: Temporal and entity structure of the training rows.
        targets: Target values, one row per row of ``layout`` (one or two
            dimensions), ``NaN`` for a missing value.

    Returns:
        The trailing rows, the last observed date and the entities without
        observed target.

    Raises:
        ValueError: If ``targets`` does not have one row per row of ``layout``.

    Examples:
        >>> import numpy as np
        >>> import pandas as pd
        >>> index = pd.MultiIndex.from_product([['A', 'B'], pd.date_range('2024-01-01', periods=3, freq='MS')])
        >>> rows = find_trailing_rows(TemporalLayout.from_index(index),
        ...                           np.array([1.0, np.nan, np.nan, 4.0, 5.0, 6.0]))
        >>> rows.trailing.tolist(), rows.last_target_dates.strftime('%Y-%m').tolist()
        ([False, True, True, False, False, False], ['2024-01', '2024-03'])
    """
    # Cible à deux dimensions, une ligne par ligne de la disposition
    values = np.asarray(targets, dtype=np.float64)
    if len(values) != len(layout.codes):
        raise ValueError(f"targets must have one row per row ({len(layout.codes)}), got {len(values)}")
    values = values[:, None] if values.ndim == 1 else values.reshape(len(values), -1)
    # Ligne dont au moins une cible est observée
    observed = ~np.isnan(values).all(axis=1) if values.shape[1] else np.zeros(len(values), dtype=bool)

    # Dernière date observée de chaque entité (NaT sans cible observée)
    last = pd.Series(layout.dates[observed]).groupby(layout.codes[observed], sort=True).max()
    last_dates = pd.DatetimeIndex(
        last.reindex(range(layout.n_entities)).astype(layout.dates.dtype), name=layout.time_name
    )
    has_target = np.asarray(last_dates.notna())

    # Lignes postérieures à la dernière cible observée, ou d'une entité sans cible
    trailing = ~has_target[layout.codes] | np.asarray(layout.dates > last_dates[layout.codes])
    trailing = np.array(trailing, dtype=bool)
    trailing.setflags(write=False)
    return TrailingRows(
        trailing=trailing,
        last_target_dates=last_dates,
        empty=np.flatnonzero(~has_target).astype(np.intp),
    )


# Fonction de calcul du nombre de pas de grille entre deux dates
def steps_between(
    start: Union[pd.DatetimeIndex, pd.Series, np.ndarray],
    end: Union[pd.DatetimeIndex, pd.Series, np.ndarray],
    freq: str,
) -> np.ndarray:
    """Count the grid steps from each ``start`` date to the matching ``end`` date.

    Both dates must lie on the grid of ``freq`` that contains the earliest of
    all the dates (multipliers, anchors and business days included). The count
    is ``end - start`` in steps: zero or negative when ``end`` does not come
    after ``start``. On a grid of fixed-duration steps (hours, minutes,
    seconds and finer, days without time zone), the positions are computed
    from the elapsed times, without building the grid: the cost depends on
    the number of dates, not on the time they span.

    Args:
        start: Start dates (for example the last training date of the entity
            of each row).
        end: End dates, as many as ``start``.
        freq: Grid frequency, in any notation accepted by
            :func:`tsforecast.utils.frequency.to_pandas_freq`.

    Returns:
        ``np.int64`` array of step counts, one per pair.

    Raises:
        ValueError: If the lengths differ, if a date is missing, or if a date
            is not on the grid (the message points to
            :func:`tsforecast.utils.frequency.snap_to_grid`).

    Examples:
        >>> import pandas as pd
        >>> start = pd.to_datetime(['2024-01-01', '2024-01-01'])
        >>> end = pd.to_datetime(['2024-04-01', '2023-11-01'])
        >>> steps_between(start, end, 'MS').tolist()
        [3, -2]
        >>> steps_between(start[:1], pd.to_datetime(['2024-05-01']), '2MS').tolist()
        [2]
    """
    # Conversion en datetime
    start = pd.DatetimeIndex(start)
    end = pd.DatetimeIndex(end)
    # Vérification que les débuts et les fins sont de même longueur
    if len(start) != len(end):
        raise ValueError(f"start and end must have the same length, got {len(start)} and {len(end)}")
    # Vérification que les débuts et les fins sont non vides
    if len(start) == 0:
        return np.empty(0, dtype=np.int64)
    # Vérification que les débuts et les fins sont spécifiés
    if start.hasnans or end.hasnans:
        raise ValueError("start and end must not contain missing dates (NaT)")

    # Grille ancrée sur la première de toutes les dates
    offset = to_pandas_freq(freq)
    first = min(start.min(), end.min())
    # Pas de durée fixe : positions calculées sans construire la grille
    step = _fixed_step_nanoseconds(offset, start)
    positions = None if step is None else _fixed_step_positions((start, end), first, step)
    # Autres grilles (calendaires, jours ouvrés) ou écart hors des entiers en ns : grille construite
    if positions is None:
        grid = pd.date_range(first, max(start.max(), end.max()), freq=offset)
        positions = tuple(grid.get_indexer(dates) for dates in (start, end))

    # Parcours des dates : refus d'une date absente de la grille
    for dates, located in zip((start, end), positions):
        off_grid = located < 0
        if off_grid.any():
            raise ValueError(
                f"Dates not on the '{offset}' grid starting at {first}: "
                f"{_preview(dates[off_grid].unique())}; {GRID_HINT}"
            )
    return (positions[1] - positions[0]).astype(np.int64)


# Fonction auxiliaire de lecture d'un pas de durée fixe
def _fixed_step_nanoseconds(offset: str, dates: pd.DatetimeIndex) -> Optional[int]:
    """Duration of one grid step in nanoseconds, when every step lasts the same.

    Args:
        offset: Pandas alias of the grid frequency.
        dates: Dates placed on the grid (their time zone matters for days).

    Returns:
        The step in nanoseconds for a fixed-duration offset (hours, minutes,
        seconds and finer, and days without time zone), None otherwise
        (calendar offsets, business days, days of a time zone with daylight
        saving time).
    """
    # Lecture de l'objet de fréquence pandas
    parsed = pd.tseries.frequencies.to_offset(offset)
    # Heures, minutes, secondes et unités plus fines : durée fixe
    if isinstance(parsed, pd.offsets.Tick):
        return int(parsed.nanos)
    # Jours calendaires : durée fixe sans fuseau horaire seulement
    if isinstance(parsed, pd.offsets.Day) and dates.tz is None:
        return int(parsed.n) * get_duration_nanoseconds("D")
    # Grille calendaire ou jours ouvrés : durée variable
    return None


# Fonction auxiliaire de positionnement sur une grille de pas fixe
def _fixed_step_positions(
    groups: Tuple[pd.DatetimeIndex, ...], first: pd.Timestamp, step: int
) -> Optional[Tuple[np.ndarray, ...]]:
    """Positions of dates on the grid ``first + k * step``, ``-1`` for a date off it.

    Args:
        groups: Date arrays to place, none before ``first``.
        first: First date of the grid.
        step: Duration of one step, in nanoseconds.

    Returns:
        One ``np.int64`` position array per group, or None when an elapsed
        time does not fit in a nanosecond count (spans beyond about 292 years).
    """
    # Positions de chaque groupe de dates, dans l'ordre des groupes
    positions = []
    # Parcours des groupes : durée écoulée depuis la première date, en nanosecondes entières
    for dates in groups:
        try:
            elapsed = np.asarray((dates - first).as_unit("ns").asi8, dtype=np.int64)
        except (OverflowError, pd.errors.OutOfBoundsTimedelta):
            # Écart non représentable en nanosecondes : grille construite par l'appelant
            return None
        # Rang du pas de chaque date ; reste non nul : date entre deux pas
        located = elapsed // step
        positions.append(np.where(elapsed % step == 0, located, -1))
    return tuple(positions)


# Fonction de contrôle des dates sur une grille régulière
def check_regular_grid(
    layout: TemporalLayout,
    needs: str,
    *,
    anchor: Optional[pd.Timestamp] = None,
) -> None:
    """Refuse dates that are not on one regular grid.

    The grid is the one of ``layout.freq`` containing the earliest date (or
    ``anchor``): every date of every entity must lie on it.

    Args:
        layout: Layout of the rows to check.
        needs: What the third-party model needs the grid for, quoted in the
            error raised when no frequency is known (``"darts needs a
            frequency to build its time series"``).
        anchor: A date of the grid, typically the first training date when
            checking the rows to predict; None: the earliest date of ``layout``.

    Raises:
        ValueError: If ``layout`` has no frequency, or if a date is off the
            grid; both messages point to the preparation helpers of
            :mod:`tsforecast.utils.frequency`.

    Examples:
        >>> import pandas as pd
        >>> dates = pd.date_range('2024-01-01', periods=6, freq='MS').insert(2, pd.Timestamp('2024-02-15'))
        >>> layout = TemporalLayout.from_index(dates)
        >>> layout.freq
        'MS'
        >>> check_regular_grid(layout, 'the model needs a frequency')
        Traceback (most recent call last):
        ...
        ValueError: Dates not on the 'MS' grid starting at 2024-01-01 00:00:00: Timestamp('2024-02-15 00:00:00'); diagnose the dates with tsforecast.utils.frequency.diagnose_grid, snap them onto their grid with snap_to_grid, and harmonize start / end positions with tsforecast.utils.position.convert_position
    """
    # Fréquence absente : grille illisible
    if layout.freq is None:
        raise ValueError(f"The training dates are not on a regular grid: {needs}; {GRID_HINT}")
    # Jeu vide : aucune date à contrôler
    if len(layout.dates) == 0:
        return
    # Toutes les dates sur la grille ancrée sur la première date (ou sur l'ancre)
    start = layout.dates.min() if anchor is None else pd.Timestamp(anchor)
    steps_between(pd.DatetimeIndex([start] * len(layout.dates)), layout.dates, layout.freq)


# Fonction de réalignement d'une sortie sur l'ordre des lignes cibles
def restore_row_order(
    values: Union[np.ndarray, pd.Series, pd.DataFrame],
    source_index: pd.Index,
    target_index: pd.Index,
) -> np.ndarray:
    """Reorder values indexed by ``source_index`` along the rows of ``target_index``.

    Dates are compared as instants, whatever their unit.

    Args:
        values: Values in the order of ``source_index`` (one row per label),
            of shape ``(n,)`` or ``(n, k)``.
        source_index: Labels of the rows of ``values``, unique.
        target_index: Labels in the wanted order (typically ``X.index``).

    Returns:
        A new array holding the row of ``values`` of each label of
        ``target_index``.

    Raises:
        ValueError: If ``values`` and ``source_index`` have different lengths,
            if ``source_index`` has duplicates, or if a label of
            ``target_index`` is missing from ``source_index``.

    Examples:
        >>> import pandas as pd
        >>> dates = pd.date_range('2024-01-01', periods=3, freq='MS')
        >>> restore_row_order([1.0, 2.0, 3.0], dates, dates[::-1]).tolist()
        [3.0, 2.0, 1.0]
    """
    # Conversion en numpy array
    values = np.asarray(values)
    # Vérification que les valeurs sont de même longueur que l'index
    if len(values) != len(source_index):
        raise ValueError(
            f"values has {len(values)} rows but source_index has {len(source_index)} labels"
        )
    # Vérification de l'unicité de l'index
    if source_index.has_duplicates:
        raise ValueError(
            f"source_index has duplicated labels: {_preview(source_index[source_index.duplicated()])}"
        )
    # Extraction des positions
    positions = source_index.get_indexer(target_index)
    missing = positions < 0
    if missing.any():
        raise ValueError(
            f"{int(missing.sum())} row(s) to restore are missing from the output: "
            f"{_preview(target_index[missing])}"
        )
    # Indexation par tableau d'entiers : copie inscriptible
    return values[positions]


# Fonction de validation commune des entrées d'un adapter
def check_adapter_input(
    estimator: BaseEstimator,
    X: pd.DataFrame,
    y: Any = None,
    *,
    reset: bool,
    freq: Optional[str] = None,
    detect_freq: bool = True,
) -> Tuple[pd.DataFrame, Optional[Union[pd.Series, pd.DataFrame]], TemporalLayout]:
    """Validate the inputs of an adapter's ``fit`` or ``predict`` and analyse their index.

    With ``reset=True`` (``fit``), sets ``n_features_in_`` and
    ``feature_names_in_`` on ``estimator``; with ``reset=False``
    (``predict``), checks that the columns match those seen at fit. ``X`` is
    neither copied nor modified.

    Args:
        estimator: Adapter whose fitted feature attributes are set or checked.
        X: Features, indexed by a ``DatetimeIndex`` or an ``(entity..., date)``
            ``MultiIndex``.
        y: Target: ``Series`` / ``DataFrame`` indexed like ``X``, array-like
            with one row per row of ``X`` (placed on ``X.index``), or None.
        reset: True at fit, False at predict.
        freq: Grid frequency passed to :meth:`TemporalLayout.from_index`
            (typically the frequency recorded at fit, when predicting).
        detect_freq: Whether to detect the frequency when ``freq`` is None.

    Returns:
        ``(X, y, layout)``: ``X`` unchanged, ``y`` as a pandas object indexed
        like ``X`` (or None) and the layout of ``X.index``.

    Raises:
        TypeError: If ``X`` is not a ``DataFrame``, or its dates are not
            ``datetime64``.
        ValueError: If ``y`` is not aligned with ``X``, if the columns differ
            from those seen at fit, or if the index is invalid (see
            :meth:`TemporalLayout.from_index`).

    Examples:
        >>> import pandas as pd
        >>> from sklearn.base import BaseEstimator
        >>> X = pd.DataFrame({'x': [1.0, 2.0]}, index=pd.date_range('2024-01-01', periods=2, freq='MS'))
        >>> estimator = BaseEstimator()
        >>> _, y, layout = check_adapter_input(estimator, X, [3.0, 4.0], reset=True)
        >>> estimator.n_features_in_, estimator.feature_names_in_.tolist(), layout.freq
        (1, ['x'], 'MS')
        >>> y.index.equals(X.index)
        True
    """
    # Vérification que l'entrée est un DataFrame
    if not isinstance(X, pd.DataFrame):
        raise TypeError(f"X must be a pandas DataFrame, got {type(X).__name__}")
    # Attributs de colonnes : posés au fit, contrôlés au predict
    validate_data(estimator, X, reset=reset, skip_check_array=True)

    # Alignement de la cible sur les lignes de X
    if y is not None:
        if isinstance(y, (pd.Series, pd.DataFrame)):
            if not y.index.equals(X.index):
                raise ValueError("y must have the same index as X, in the same order")
        else:
            values = np.asarray(y)
            if values.ndim not in (1, 2) or len(values) != len(X):
                raise ValueError(
                    f"y must have one row per row of X ({len(X)}), got shape {values.shape}"
                )
            y = (
                pd.Series(values, index=X.index)
                if values.ndim == 1
                else pd.DataFrame(values, index=X.index)
            )

    layout = TemporalLayout.from_index(X.index, freq=freq, detect_freq=detect_freq)
    return X, y, layout
