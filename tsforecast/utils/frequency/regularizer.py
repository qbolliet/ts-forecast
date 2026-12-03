"""Index regularization utilities for time series data.

This module provides the IndexRegularizer class and utility functions to prepare
a regular time grid: ``diagnose_grid`` reports the frequency, the missing grid
dates and the dates off the grid of each entity (``GridDiagnosis``),
``snap_to_grid`` moves each date onto the label of its period on a given grid,
and ``regularize`` fills the gaps of a grid with NaN rows. The output grid always
has a constant frequency: when none can be built, an error is raised rather than
returning an irregular index.
"""
# Importation des modules
import warnings
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from pandas.tseries.frequencies import to_offset

# Import des utilitaires internes
from .utils import (
    _get_highest_frequency,
    detect_index_frequency,
    normalize_frequency,
    to_pandas_freq,
)
from ...panel.utils import (
    is_panel_data,
    build_panel_index,
    get_entity_codes,
    iter_entity_blocks,
)

# Nombre maximal de dates hors grille citées dans un avertissement
_MAX_LISTED_DATES = 5

# Bases de durée fixe : leur grille se lit par troncature de la date, sans ancre calendaire
_FIXED_BASES = ('D', 'h', 'min', 's', 'ms', 'us', 'ns')


# Classe du diagnostic de grille d'un jeu de données
@dataclass(frozen=True, eq=False)
class GridDiagnosis:
    """Grid of the dates of a time series or panel, entity by entity.

    Returned by :func:`diagnose_grid`. The grid of an entity runs from its
    first to its last date at its frequency (the given one, or the one detected
    on its dates): ``missing`` holds the grid dates without a row, which
    :func:`regularize` would add as NaN rows, and ``off_grid`` the rows whose
    date is not on that grid, which :func:`regularize` would drop. An entity
    with fewer than two dates is not analysed.

    Attributes:
        entities: One row per entity (index: the entity labels, in order of
            first appearance; a single row ``0`` for a time series). Columns:
            ``frequency`` (``str``, NaN when none is given nor detectable),
            ``first`` and ``last`` (dates, unit of the input), ``n_dates``
            (``int64``), ``n_missing`` and ``n_off_grid`` (``Int64``, missing
            for an entity that is not analysed).
        missing: ``(entity..., date)`` index (``DatetimeIndex`` for a time
            series) of the grid dates without a row.
        off_grid: ``(entity..., date)`` index of the rows off their grid.
        frequency: Grid shared by every entity: the given frequency, or the
            frequency detected identically on every analysed entity; None
            otherwise (frequencies differ or cannot be detected).

    Examples:
        >>> import pandas as pd
        >>> dates = pd.to_datetime(['2024-01-01', '2024-02-01', '2024-04-01'])
        >>> diagnosis = diagnose_grid(pd.Series([1.0, 2.0, 4.0], index=dates))
        >>> diagnosis.frequency, diagnosis.is_regular
        ('MS', False)
        >>> diagnosis.missing.strftime('%Y-%m-%d').tolist()
        ['2024-03-01']
    """

    # Tableau par entité : fréquence, bornes, nombre de dates, de trous et de dates hors grille
    entities: pd.DataFrame
    # Index (entité..., date) des dates de grille sans ligne
    missing: pd.Index
    # Index (entité..., date) des lignes hors de leur grille
    off_grid: pd.Index
    # Grille commune à toutes les entités, ou None
    frequency: Optional[str]

    # Propriété de régularité du jeu entier
    @property
    def is_regular(self) -> bool:
        """Whether every entity is on one common grid, without missing date nor date off the grid."""
        return self.frequency is not None and len(self.missing) == 0 and len(self.off_grid) == 0


# Fonction auxiliaire de calcul de l'étiquette de grille de chaque date
def _grid_labels(times: pd.DatetimeIndex, freq: str, origin: Any = None) -> pd.DatetimeIndex:
    """Map each date to the label of its period on the grid of ``freq``.

    The labels follow the pandas resampling convention: on a start-positioned
    or unpositioned grid a date takes the last grid date at or before it; on an
    end-positioned or weekly grid it takes the first grid date at or after its
    day. One grid serves every date, so that every entity shares it.

    Args:
        times: Dates to map, without missing value.
        freq: Grid frequency, in any notation accepted by
            :func:`tsforecast.utils.frequency.to_pandas_freq`.
        origin: A date of the grid, which sets the phase of a multiplied
            frequency; None: a fixed-duration grid (``'15min'``, ``'3D'``) is
            aligned on the clock (Unix epoch), a calendar grid starts with the
            period of the earliest date.

    Returns:
        Labels aligned with ``times``, in the unit of ``times``.

    Raises:
        ValueError: If ``origin`` is not a date of the grid.
    """
    # Alias pandas, décomposition et offsets (pas multiplié, période simple)
    alias = to_pandas_freq(freq)
    parsed = normalize_frequency(alias, return_format='components')
    offset = to_offset(alias)
    single = offset.base
    # Grille de fin de période ou hebdomadaire : étiquette à droite, lue sur le jour de la date
    end_labelled = parsed.position == 'E' or parsed.freq == 'W'
    # Grille de durée fixe : troncature, sans ancre calendaire
    fixed = parsed.freq in _FIXED_BASES
    # Clés de placement : jour de la date pour une étiquette à droite
    keys = times.normalize() if end_labelled else times

    # Première date de la grille
    if origin is not None:
        # Origine imposée : date de la grille, reculée d'un nombre de pas couvrant la première date
        anchor = pd.Timestamp(origin)
        on_grid = anchor == anchor.floor(single.freqstr) if fixed else (
            single.is_on_offset(anchor) and anchor == anchor.normalize()
        )
        if not on_grid:
            raise ValueError(f"origin {anchor} is not a date of the '{alias}' grid")
        start, steps = anchor, 1
        # Recul par pas doublés jusqu'à précéder la première date
        while start > keys.min():
            start = anchor - steps * offset
            steps *= 2
    elif fixed:
        # Durée fixe : pas de la grille calé sur l'horloge (époque Unix) contenant la première date
        start = keys.min().floor(alias)
    elif end_labelled:
        # Étiquette à droite : étiquette de la période de la première date
        start = single.rollforward(keys.min()).normalize()
    else:
        # Étiquette à gauche : début de la période de la première date
        start = single.rollback(keys.min()).normalize()

    # Grille couvrant toutes les dates (deux pas de plus que la dernière)
    grid = pd.date_range(start, keys.max() + 2 * offset, freq=offset)
    # Position de l'étiquette de chaque date sur la grille
    if end_labelled:
        positions = grid.searchsorted(keys, side='left')
    else:
        positions = grid.searchsorted(keys, side='right') - 1
    # Import différé : tsforecast.utils.time importe tsforecast.utils.frequency
    from ..time.resolution import as_exact_unit
    return as_exact_unit(pd.DatetimeIndex(grid[positions], name=times.name), times.unit)


# Classe de régularisation d'index temporel
class IndexRegularizer:
    """Detect and fix irregular time series indices.

    Provides methods to check whether a DatetimeIndex (or MultiIndex with dates)
    is regular, and to regularize it by filling temporal gaps with NaN rows.

    Examples:
        >>> import pandas as pd
        >>> regularizer = IndexRegularizer()
        >>> dates = pd.to_datetime(['2023-01-01', '2023-03-01', '2023-04-01'])
        >>> series = pd.Series([1, 3, 4], index=dates)
        >>> regularizer.is_regular(series)
        False
        >>> result = regularizer.regularize(series)
        >>> len(result)
        4
    """

    # Initialisation
    def __init__(self):
        """Initialize the IndexRegularizer.
        """

    #  Méthode de détection de la régularité
    def is_regular(
        self,
        data: Union[pd.Series, pd.DataFrame],
        time_col: Optional[str] = None,
        panel_cols: Optional[List[str]] = None,
        per_entity: bool = False,
    ) -> Union[bool, Dict[tuple, bool]]:
        """Check whether the temporal index is regular (no gaps).

        A regular index is one where ``pd.infer_freq`` returns a non-None value
        once the dates are sorted: the row order is not a regularity criterion.
        Fewer than three dates, or a duplicated date, are never regular.

        Args:
            data: Time series or panel data to check.
            time_col: If provided, the column containing timestamps (will be
                set as index for the check).
            panel_cols: Columns identifying panel entities. When provided, the
                data is treated as panel data.
            per_entity: If True and data is panel, return a dict mapping each
                entity key to its regularity boolean. If False, return a single
                bool (True only if every entity is regular **and** all share the
                same frequency).

        Returns:
            bool for time series or panel with ``per_entity=False``.
            Dict[tuple, bool] for panel with ``per_entity=True``.

        Raises:
            TypeError: If the temporal index is neither a ``DatetimeIndex`` nor
                a ``PeriodIndex``.

        Examples:
            >>> import pandas as pd
            >>> dates = pd.date_range('2023-01-01', periods=5, freq='MS')
            >>> series = pd.Series(range(5), index=dates)
            >>> IndexRegularizer().is_regular(series)
            True
        """
        # Préparation des données : copie et mise en index si nécessaire
        data = self._prepare_data(data, time_col, panel_cols)

        # Index de périodes ramené aux dates de début de période, puis vérification du type
        data, _ = self._periods_to_timestamps(data)
        self._check_datetime_index(data.index)

        # Série temporelle simple (DatetimeIndex)
        if not is_panel_data(data):
            return self._infer_freq(data.index) is not None

        # Panel (MultiIndex)
        return self._is_regular_panel(data.index, per_entity)

    #  Méthode de régularisation
    def regularize(
        self,
        data: Union[pd.Series, pd.DataFrame],
        time_col: Optional[str] = None,
        panel_cols: Optional[List[str]] = None,
        per_entity: bool = False,
        freq: Optional[str] = None,
    ) -> Union[pd.Series, pd.DataFrame]:
        """Regularize the temporal index by filling gaps with NaN rows.

        A ``PeriodIndex`` is regularized on its start-of-period dates and
        returned as a ``PeriodIndex`` of the same frequency. The output grid
        always has a constant frequency. For panel data each
        entity keeps its own date range (min/max); only internal gaps are
        filled. An entity (or series) with fewer than two dates is returned
        as is. The rows are sorted by entity and date.

        Observations whose date is not on the grid cannot be kept on a
        constant-frequency grid: they are dropped and a ``UserWarning`` lists
        them (:meth:`snap_to_grid` moves them onto the grid instead). If no
        observation at all falls on the grid, or if no constant frequency can
        be detected, a ``ValueError`` is raised instead. Holidays of a
        business-day grid (``'B'``) are grid dates: they become NaN rows.

        In global mode (``per_entity=False``) an entity of lower frequency is
        **densified**, not aggregated: its observations keep their dates and
        the finer grid dates between them become NaN rows (the input layout of
        ``tsforecast.imputation.HighFrequencyImputer``). To change the
        frequency of values, use ``tsforecast.utils.frequency.FrequencyConverter``
        or ``tsforecast.xy.RollingAggregator``.

        Args:
            data: Time series or panel data to regularize.
            time_col: Column containing timestamps. If provided, it is set as
                index before processing and restored as a column afterwards.
            panel_cols: Columns identifying panel entities. If provided, they
                are set as index levels before processing and restored as
                columns afterwards.
            per_entity: For panel data — if True, the target frequency is
                detected independently per entity; if False, a single global
                frequency (the highest one) is used for every entity, so an
                entity of lower frequency is rewritten on that grid. Ignored
                when ``freq`` is given.
            freq: Grid frequency, in any notation accepted by
                :func:`tsforecast.utils.frequency.to_pandas_freq`, used for
                every entity instead of a detected one (useful when the modal
                spacing of a gappy series misleads the detection).

        Returns:
            Regularized data with the same type as the input.

        Raises:
            TypeError: If the temporal index is neither a ``DatetimeIndex`` nor
                a ``PeriodIndex``.
            ValueError: If duplicated timestamps are found, if ``freq`` is
                invalid, if no constant frequency can be detected, if start and
                end positions are mixed between entities (global mode), or if
                no observation falls on the grid.

        Examples:
            >>> import pandas as pd
            >>> dates = pd.to_datetime(['2023-01-01', '2023-02-01', '2023-04-01'])
            >>> series = pd.Series([1, 2, 4], index=dates)
            >>> result = IndexRegularizer().regularize(series)
            >>> len(result)
            4
            >>> # Deux dates à trois mois d'écart : grille trimestrielle détectée, mensuelle imposée
            >>> sparse = pd.Series([1.0, 4.0], index=pd.to_datetime(['2023-01-01', '2023-04-01']))
            >>> len(IndexRegularizer().regularize(sparse)), len(IndexRegularizer().regularize(sparse, freq='MS'))
            (2, 4)
        """
        # Préparation : copie de travail + mise en index si nécessaire
        data = self._prepare_data(data, time_col, panel_cols)

        # Index de périodes ramené aux dates de début de période, puis vérification du type
        data, period_freq = self._periods_to_timestamps(data)
        self._check_datetime_index(data.index)

        # Vérification des doublons
        if data.index.duplicated().any():
            raise ValueError("Duplicated timestamps found in the index.")
        # Validation de la fréquence imposée, avant tout traitement
        if freq is not None:
            to_pandas_freq(freq)

        # Tri de l'index
        data = data.sort_index()

        # Cas d'une série temporelle
        if not is_panel_data(data):
            # Série temporelle simple : au moins deux dates pour parler de grille
            if len(data) < 2:
                result = data
            else:
                # Fréquence imposée, sinon détectée
                target = freq if freq is not None else self._detect_frequency(data.index, "The series")
                result = self._regularize_ts(data, target, "The series")
        else:
            # Panel
            result = self._regularize_panel(data, per_entity, freq)

        # Retour aux périodes d'origine
        if period_freq is not None:
            result = self._timestamps_to_periods(result, period_freq)

        # Restitution en colonnes des niveaux posés en index par _prepare_data
        return self._restore_columns(result, time_col, panel_cols)

    # Méthode de recalage des dates sur une grille
    def snap_to_grid(
        self,
        data: Union[pd.Series, pd.DataFrame],
        freq: str,
        time_col: Optional[str] = None,
        panel_cols: Optional[List[str]] = None,
        origin: Any = None,
    ) -> Union[pd.Series, pd.DataFrame]:
        """Move each date onto the label of its period on the grid of ``freq``.

        The labels follow the pandas resampling convention:

        - on a start-positioned or unpositioned grid (``'MS'``, ``'QS'``,
          ``'D'``, ``'B'``, ``'h'``, ``'2MS'``), a date takes the last grid date
          at or before it: ``2024-01-17`` becomes ``2024-01-01`` in ``'MS'``,
          ``10:37`` becomes ``10:00`` in ``'h'``, a Saturday becomes the Friday
          in ``'B'``;
        - on an end-positioned or weekly grid (``'ME'``, ``'QE'``, ``'SME'``,
          ``'W-SUN'``), it takes the first grid date at or after its day:
          ``2024-01-17 10:37`` becomes ``2024-01-31`` in ``'ME'``.

        One grid serves every entity. The phase of a multiplied frequency is
        set by ``origin``; by default a fixed-duration grid (``'15min'``,
        ``'3D'``) is aligned on the clock (Unix epoch: ``10:00``, ``10:15``...)
        and a calendar grid (``'2MS'``) starts with the period of the earliest
        date. Values,
        columns and row order are unchanged; the dates keep the unit of the
        input. Snapping also harmonizes the start / end positions of entities
        of the same frequency (``'ME'`` dates snapped on ``'MS'``). It never
        aggregates: two rows of one entity in the same period are refused.

        Args:
            data: Time series (``DatetimeIndex`` or ``PeriodIndex``) or panel
                data (``MultiIndex`` whose last level holds the dates).
            freq: Grid frequency, in any notation accepted by
                :func:`tsforecast.utils.frequency.to_pandas_freq`.
            time_col: Column containing timestamps. If provided, it is set as
                index before processing and restored as a column afterwards.
            panel_cols: Columns identifying panel entities, restored as columns
                afterwards.
            origin: A date of the grid setting the phase of a multiplied
                frequency (``'2MS'`` grid on January, March...); None: clock
                alignment for a fixed duration, period of the earliest date for
                a calendar frequency.

        Returns:
            Data of the same type, each date replaced by its grid label.

        Raises:
            TypeError: If the temporal index is neither a ``DatetimeIndex`` nor
                a ``PeriodIndex``.
            ValueError: If ``freq`` is invalid, if a date is missing, if
                ``origin`` is not a date of the grid, or if two rows of one
                entity fall in the same period (aggregate them first, with
                ``FrequencyConverter`` or ``groupby`` / ``resample``).

        Examples:
            >>> import pandas as pd
            >>> dates = pd.to_datetime(['2024-01-17', '2024-02-15', '2024-03-18'])
            >>> snapped = IndexRegularizer().snap_to_grid(pd.Series([1.0, 2.0, 3.0], index=dates), 'MS')
            >>> snapped.index.strftime('%Y-%m-%d').tolist()
            ['2024-01-01', '2024-02-01', '2024-03-01']
        """
        # Préparation : copie de travail + mise en index si nécessaire
        data = self._prepare_data(data, time_col, panel_cols)
        # Index de périodes ramené aux dates de début de période, puis vérification du type
        data, period_freq = self._periods_to_timestamps(data)
        self._check_datetime_index(data.index)
        # Validation de la fréquence, avant tout traitement
        alias = to_pandas_freq(freq)

        # Dates de chaque ligne ; dates manquantes refusées
        index = data.index
        times = index.get_level_values(-1) if isinstance(index, pd.MultiIndex) else index
        if times.hasnans:
            raise ValueError("The time labels contain missing dates (NaT)")

        # Jeu non vide : étiquette de grille de chaque date
        if len(times):
            snapped = self._replace_time_level(index, _grid_labels(times, alias, origin))
            # Refus de deux lignes d'une même entité dans une même période
            self._check_snapped_duplicates(snapped, times, alias)
            data.index = snapped

        # Retour aux périodes d'origine
        if period_freq is not None:
            data = self._timestamps_to_periods(data, period_freq)
        # Restitution en colonnes des niveaux posés en index par _prepare_data
        return self._restore_columns(data, time_col, panel_cols)

    # Méthode de diagnostic de la grille
    def diagnose_grid(
        self,
        data: Union[pd.Series, pd.DataFrame],
        freq: Optional[str] = None,
        time_col: Optional[str] = None,
        panel_cols: Optional[List[str]] = None,
    ) -> GridDiagnosis:
        """Report the frequency, the missing dates and the dates off the grid of each entity.

        The grid of an entity runs from its first to its last date, at
        ``freq`` or at the frequency detected on its dates: the report holds
        exactly the rows that :meth:`regularize` with the same ``freq`` (or
        with ``per_entity=True`` when ``freq`` is None) would add and drop.
        An entity with fewer than two dates is not analysed. ``Period`` labels
        are read as their first instant.

        Args:
            data: Time series or panel data.
            freq: Grid frequency used for every entity, in any notation
                accepted by :func:`tsforecast.utils.frequency.to_pandas_freq`;
                None: detected entity by entity.
            time_col: Column containing timestamps.
            panel_cols: Columns identifying panel entities.

        Returns:
            The :class:`GridDiagnosis` of the data.

        Raises:
            TypeError: If the temporal index is neither a ``DatetimeIndex`` nor
                a ``PeriodIndex``.
            ValueError: If duplicated timestamps are found or ``freq`` is invalid.

        Examples:
            >>> import pandas as pd
            >>> dates = pd.to_datetime(['2024-01-01', '2024-02-01', '2024-02-15', '2024-04-01',
            ...                         '2024-05-01', '2024-06-01'])
            >>> diagnosis = IndexRegularizer().diagnose_grid(pd.Series(1.0, index=dates))
            >>> diagnosis.entities[['frequency', 'n_missing', 'n_off_grid']]
              frequency  n_missing  n_off_grid
            0        MS          1           1
        """
        # Préparation : copie de travail + mise en index si nécessaire
        data = self._prepare_data(data, time_col, panel_cols)
        # Index de périodes ramené aux dates de début de période, puis vérification du type
        data, _ = self._periods_to_timestamps(data)
        self._check_datetime_index(data.index)
        # Vérification des doublons et de la fréquence imposée
        if data.index.duplicated().any():
            raise ValueError("Duplicated timestamps found in the index.")
        if freq is not None:
            to_pandas_freq(freq)
        return self._diagnose(data.index, freq)

    # Méthode auxiliaire de restitution des colonnes posées en index
    @staticmethod
    def _restore_columns(
        result: Union[pd.Series, pd.DataFrame],
        time_col: Optional[str],
        panel_cols: Optional[List[str]],
    ) -> Union[pd.Series, pd.DataFrame]:
        """Move back to columns the index levels set by :meth:`_prepare_data`.

        Args:
            result: Data indexed by ``(panel_cols..., time_col)``.
            time_col: Time column set as index, or None.
            panel_cols: Panel columns set as index, or None.

        Returns:
            The data with these levels restored as columns, or unchanged.
        """
        # Niveaux à restituer : entités puis temps
        restored = list(panel_cols or []) + ([time_col] if time_col is not None else [])
        if restored:
            result = result.reset_index(level=restored)
        return result

    # Méthode auxiliaire de refus des étiquettes répétées après recalage
    @staticmethod
    def _check_snapped_duplicates(snapped: pd.Index, times: pd.DatetimeIndex, alias: str) -> None:
        """Refuse two rows of one entity snapped onto the same grid label.

        Args:
            snapped: Index after snapping (entities and grid labels).
            times: Original date of each row.
            alias: Pandas alias of the grid.

        Raises:
            ValueError: If a label is shared by several rows of one entity; the
                message lists the first labels and their original dates.
        """
        # Lignes dont l'étiquette est partagée
        shared = snapped.duplicated(keep=False)
        if not shared.any():
            return
        # Code de chaque étiquette partagée (ordre de première apparition) et dates d'origine
        codes, labels = pd.factorize(snapped[shared])
        originals = times[shared]
        # Description des premières étiquettes : étiquette <- dates d'origine
        described = []
        # Parcours des premières étiquettes partagées : liste de leurs dates d'origine
        for code in range(min(len(labels), _MAX_LISTED_DATES)):
            dates = ", ".join(str(date) for date in originals[codes == code])
            described.append(f"{labels[code]!r} <- {dates}")
        more = f" (+{len(labels) - _MAX_LISTED_DATES} more)" if len(labels) > _MAX_LISTED_DATES else ""
        raise ValueError(
            f"Several rows of one entity fall in the same period of the '{alias}' grid: "
            f"{'; '.join(described)}{more}. Snapping never aggregates: aggregate them first "
            "(tsforecast.utils.frequency.FrequencyConverter, or groupby / resample), or choose a finer grid"
        )

    # Méthode auxiliaire de diagnostic d'un index préparé
    def _diagnose(self, index: pd.Index, freq: Optional[str]) -> GridDiagnosis:
        """Build the grid diagnosis of a prepared index.

        Args:
            index: ``DatetimeIndex``, or ``MultiIndex`` whose last level holds
                the dates, without duplicates.
            freq: Grid frequency of every entity, or None to detect it per entity.

        Returns:
            The :class:`GridDiagnosis` of the index.
        """
        # Import différé : tsforecast.utils.time importe tsforecast.utils.frequency
        from ..time.resolution import as_exact_unit

        # Séparation des entités et des dates ; code d'entité de chaque ligne
        is_panel = isinstance(index, pd.MultiIndex) and index.nlevels >= 2
        times = pd.DatetimeIndex(index.get_level_values(-1) if is_panel else index)
        codes, _ = get_entity_codes(index)
        codes = np.asarray(codes, dtype=np.intp)
        # Première ligne de chaque entité, dans l'ordre des codes
        _, first_rows = np.unique(codes, return_index=True)
        n_entities = len(first_rows)
        # Étiquettes d'entité reprises de l'index (dtypes des niveaux conservés), 0 pour une série
        entity_index = index.droplevel(-1)[first_rows] if is_panel else None
        labels = entity_index if is_panel else pd.RangeIndex(n_entities)

        # Accumulateurs par entité : fréquence, bornes, nombre de dates, de trous et de dates hors grille
        frequencies: List[Optional[str]] = []
        firsts: List[pd.Timestamp] = []
        lasts: List[pd.Timestamp] = []
        n_dates: List[int] = []
        n_missing: List[Optional[int]] = []
        n_off_grid: List[Optional[int]] = []
        # Code d'entité et dates de grille absentes de chaque entité analysée
        missing_codes: List[np.ndarray] = []
        missing_dates: List[pd.DatetimeIndex] = []
        # Masque des lignes hors de la grille de leur entité
        off_grid = np.zeros(len(times), dtype=bool)

        # Parcours des entités : grille de l'entité, trous et lignes hors grille
        for code in range(n_entities):
            rows = np.flatnonzero(codes == code)
            dates = times[rows]
            firsts.append(dates.min())
            lasts.append(dates.max())
            n_dates.append(len(dates))
            # Entité à une date : aucune grille à lire
            if len(dates) < 2:
                frequencies.append(freq)
                n_missing.append(None)
                n_off_grid.append(None)
                continue
            # Fréquence imposée, sinon détectée sur les dates de l'entité
            entity_freq = freq if freq is not None else detect_index_frequency(dates, return_format='full')
            frequencies.append(entity_freq)
            # Fréquence indétectable : ni trou ni date hors grille à compter
            if entity_freq is None:
                n_missing.append(None)
                n_off_grid.append(None)
                continue
            # Grille de l'entité, de sa première à sa dernière date (règle de regularize)
            grid = pd.date_range(dates.min(), dates.max(), freq=to_pandas_freq(entity_freq))
            outside = ~dates.isin(grid)
            absent = grid[~grid.isin(dates)]
            off_grid[rows[outside]] = True
            n_off_grid.append(int(outside.sum()))
            n_missing.append(len(absent))
            missing_codes.append(np.full(len(absent), code, dtype=np.intp))
            missing_dates.append(absent)

        # Tableau par entité, dtypes explicites
        table = pd.DataFrame({
            'frequency': pd.Series(frequencies, dtype='str', index=labels),
            'first': pd.Series(pd.DatetimeIndex(firsts, dtype=times.dtype), index=labels),
            'last': pd.Series(pd.DatetimeIndex(lasts, dtype=times.dtype), index=labels),
            'n_dates': pd.Series(n_dates, dtype='int64', index=labels),
            'n_missing': pd.Series(n_missing, dtype='Int64', index=labels),
            'n_off_grid': pd.Series(n_off_grid, dtype='Int64', index=labels),
        }, index=labels)

        # Dates de grille absentes, dans l'unité de l'entrée
        hole_codes = np.concatenate(missing_codes) if missing_codes else np.zeros(0, dtype=np.intp)
        hole_dates = missing_dates[0].append(missing_dates[1:]) if missing_dates else times[:0]
        hole_dates = as_exact_unit(pd.DatetimeIndex(hole_dates, name=times.name), times.unit)
        # Index des trous : entité diffusée par les codes, puis date
        if is_panel:
            arrays = [entity_index.get_level_values(i).take(hole_codes) for i in range(entity_index.nlevels)]
            missing = pd.MultiIndex.from_arrays(arrays + [hole_dates], names=index.names)
        else:
            missing = hole_dates

        # Grille commune : fréquence imposée, sinon fréquence détectée identique sur toutes les entités analysées
        analysed = [frequencies[code] for code in range(n_entities) if n_dates[code] >= 2]
        if freq is not None:
            common = freq
        elif analysed and None not in analysed and len(set(analysed)) == 1:
            common = analysed[0]
        else:
            common = None
        return GridDiagnosis(entities=table, missing=missing, off_grid=index[off_grid], frequency=common)

    # Méthode auxiliaire de préparation des données
    def _prepare_data(
        self,
        data: Union[pd.Series, pd.DataFrame],
        time_col: Optional[str] = None,
        panel_cols: Optional[List[str]] = None,
    ) -> Union[pd.Series, pd.DataFrame]:
        """Prepare a working copy with proper index structure.

        Args:
            data: Original data.
            time_col: Column to set as (last level of) the index.
            panel_cols: Panel columns to include as index levels. Without
                ``time_col`` they are prepended to the existing (temporal)
                index.

        Returns:
            Copy of data with DatetimeIndex or MultiIndex(entities..., date).
        """
        # Copie indépendante du jeu de données
        data = data.copy()

        # Cas des colonnes de panel seules : l'index existant porte le temps et passe en dernier niveau
        if panel_cols and time_col is None:
            n_levels = data.index.nlevels
            data = data.set_index(list(panel_cols), append=True)
            return data.reorder_levels(
                list(range(n_levels, n_levels + len(panel_cols))) + list(range(n_levels))
            )

        # Construction de l'index à partir des colonnes spécifiées (entités puis temps)
        idx_cols = list(panel_cols or []) + ([time_col] if time_col is not None else [])
        if idx_cols:
            data = data.set_index(idx_cols)

        return data

    # Méthode auxiliaire de conversion d'un index de périodes en dates
    @staticmethod
    def _periods_to_timestamps(data):
        """Convert a ``PeriodIndex`` time level to the start-of-period timestamps.

        Args:
            data: Data whose index is a DatetimeIndex, a PeriodIndex or a
                MultiIndex whose last level is the time.

        Returns:
            Tuple ``(data, period_freq)``: the data (unchanged when its time
            level is not a ``PeriodIndex``) and the original period frequency,
            or None when no conversion took place.
        """
        # Extraction de l'index
        index = data.index
        # Extraction de la valeur temporelle (dernier niveau en cas de MultiIndex)
        times = index.get_level_values(-1) if isinstance(index, pd.MultiIndex) else index
        if not isinstance(times, pd.PeriodIndex):
            return data, None

        # Dates de début de période ; les autres niveaux sont conservés
        data = data.copy()
        # Conversion en timestamp
        data.index = IndexRegularizer._replace_time_level(index, times.to_timestamp())
        return data, times.freq

    # Méthode auxiliaire de retour des dates aux périodes
    @staticmethod
    def _timestamps_to_periods(data, period_freq):
        """Convert the time level back to a ``PeriodIndex`` of the given frequency.

        Args:
            data: Regularized data with a DatetimeIndex time level.
            period_freq: Period frequency of the original index.

        Returns:
            Data with a ``PeriodIndex`` time level.
        """
        # Extraction de l'index
        index = data.index
        # Extraction de la valeur temporelle (dernier niveau si MultiIndex)
        times = index.get_level_values(-1) if isinstance(index, pd.MultiIndex) else index
        # Conversion en périodes
        data.index = IndexRegularizer._replace_time_level(index, times.to_period(period_freq))
        return data

    # Méthode auxiliaire de remplacement du niveau temporel d'un index
    @staticmethod
    def _replace_time_level(index: pd.Index, times: pd.Index) -> pd.Index:
        """Replace the time level (last level) of an index, keeping names and entities.

        Args:
            index: DatetimeIndex, PeriodIndex or MultiIndex (time last).
            times: New time labels, same length as ``index``.

        Returns:
            Index of the same structure with the new time level.
        """
        if isinstance(index, pd.MultiIndex):
            arrays = [index.get_level_values(i) for i in range(index.nlevels - 1)] + [times]
            return pd.MultiIndex.from_arrays(arrays, names=index.names)
        return times.rename(index.name)

    # Méthode auxiliaire de vérification du type de l'index temporel
    @staticmethod
    def _check_datetime_index(index: pd.Index) -> None:
        """Check that the temporal level of an index holds datetimes.

        Args:
            index: DatetimeIndex, or MultiIndex whose last level is the time.

        Raises:
            TypeError: If the temporal level is not a ``DatetimeIndex``
                (e.g. an integer index).
        """
        # Extraction de la valeur temporelle (dernier niveau en cas de MultiIndex)
        times = index.get_level_values(-1) if isinstance(index, pd.MultiIndex) else index
        if not isinstance(times, pd.DatetimeIndex):
            raise TypeError(
                f"The temporal index must be a DatetimeIndex or a PeriodIndex, got {type(times).__name__}."
            )

    # Méthode auxiliaire d'inférence de la fréquence pandas d'un index
    @staticmethod
    def _infer_freq(index: pd.DatetimeIndex) -> Optional[str]:
        """Infer the pandas frequency of a DatetimeIndex, whatever its row order.

        Args:
            index: DatetimeIndex to analyze.

        Returns:
            Pandas frequency string, or None when the dates are not on a
            constant-frequency grid (fewer than three dates, gap, duplicate).
        """
        # Pandas exige trois dates pour inférer une fréquence
        if len(index) < 3:
            return None
        # Tri préalable : pd.infer_freq ne trie pas et rejetterait un index complet mais mélangé
        return pd.infer_freq(index.sort_values())

    # Méthode auxiliaire de détection de la fréquence de la grille cible
    @staticmethod
    def _detect_frequency(index: pd.DatetimeIndex, label: str) -> str:
        """Detect the frequency of the grid an index must be regularized onto.

        Args:
            index: DatetimeIndex with at least two dates.
            label: Subject of the error message (``"The series"``, ``"Entity ('FR',)"``).

        Returns:
            Full pandas frequency string.

        Raises:
            ValueError: If no constant frequency can be detected.
        """
        # Détection de la fréquence de l'index
        freq = detect_index_frequency(index, return_format='full')
        # Message d'erreur si la fréquence n'a pu être détectée
        if freq is None:
            raise ValueError(
                f"{label}: no constant frequency can be detected, the index cannot "
                f"be regularized onto a regular grid."
            )
        return freq

    # Méthode auxiliaire de vérification de la régularité d'un panel
    def _is_regular_panel(
        self,
        index: pd.MultiIndex,
        per_entity: bool,
    ) -> Union[bool, Dict[tuple, bool]]:
        """Check regularity for panel data (MultiIndex).

        Args:
            index: MultiIndex of the panel data.
            per_entity: Return per-entity dict or global bool.

        Returns:
            Dict or bool.
        """
        # Initialisation du dictionnaire résultat
        results: Dict[tuple, bool] = {}
        # Initialisation de la collection des fréquences détectées
        detected_freqs = set()

        # Parcours des entités via le primitif de panel partagé avec la régularisation
        # (série factice ne portant que l'index, pour réutiliser iter_entity_blocks)
        dummy = pd.Series(index=index, dtype='float64')
        for entity, _, block in iter_entity_blocks(dummy, is_panel=True):
            # Fréquence des dates de l'entité (None si irrégulière)
            freq = self._infer_freq(block.index)

            # Complétion des résultats (clé TOUJOURS normalisée en tuple par iter_entity_blocks)
            results[entity] = freq is not None
            if freq is not None:
                detected_freqs.add(freq)

        # Cas où l'on attend des résultats par entité
        if per_entity:
            return results

        # Cas où l'on attend un résultat global
        # On vérifie que toutes les entités sont régulières et possèdent la même fréquence
        return all(results.values()) and len(detected_freqs) <= 1

    # Méthode auxiliaire de validation de l'ensemble des positions
    @staticmethod
    def _validate_consistent_positions(freq_map: dict) -> None:
        """Validate that all frequencies share the same period position.

        Args:
            freq_map: Dictionary mapping keys to full frequency strings.

        Raises:
            ValueError: If mixed positions (start/end) are detected.
        """
        # Extraction des positions via normalize_frequency (None pour les fréquences sans position)
        positions = {}
        for key, freq_str in freq_map.items():
            position = normalize_frequency(freq_str, return_format='components').position
            if position is not None:
                positions[key] = position

        # Erreur si les positions ne sont pas uniques
        if len(set(positions.values())) > 1:
            raise ValueError(
                f"Mixed positions detected: {positions}. "
                f"All series must use the same position (start or end)."
            )

    # Méthode de régularisation d'une série temporelle
    def _regularize_ts(
        self,
        data: Union[pd.Series, pd.DataFrame],
        target_frequency: str,
        label: str,
    ) -> Union[pd.Series, pd.DataFrame]:
        """Regularize a single time series (no panel dimension).

        Builds a regular ``date_range`` from min to max of the existing index
        and reindexes the data. Observations that are not on this grid are
        dropped with a warning.

        Args:
            data: Time series data with sorted DatetimeIndex.
            target_frequency: Pandas frequency string (e.g. ``'MS'``, ``'QE-DEC'``).
            label: Subject of the warning / error messages.

        Returns:
            Reindexed data with NaN for filled gaps.

        Raises:
            ValueError: If no observation falls on the grid.
        """
        # Création de l'index à la nouvelle fréquence
        new_index = pd.date_range(
            start=data.index.min(),
            end=data.index.max(),
            freq=to_pandas_freq(target_frequency),
        )
        # Ajout du nom de l'index
        new_index.name = data.index.name

        # Repérage des observations hors grille : le reindex les supprimerait en silence
        off_grid = data.index[~data.index.isin(new_index)]
        if len(off_grid) == len(data):
            raise ValueError(
                f"{label}: none of the {len(data)} timestamps falls on the "
                f"'{target_frequency}' grid, the index cannot be regularized."
            )
        if len(off_grid):
            listed = ", ".join(str(d.date()) if d == d.normalize() else str(d)
                               for d in off_grid[:_MAX_LISTED_DATES])
            more = f" (+{len(off_grid) - _MAX_LISTED_DATES} more)" if len(off_grid) > _MAX_LISTED_DATES else ""
            warnings.warn(
                f"{label}: {len(off_grid)} observation(s) not on the '{target_frequency}' "
                f"grid dropped: {listed}{more}.",
                UserWarning,
                stacklevel=3,
            )

        # Réindexation des données
        return data.reindex(new_index)

    # Méthode auxiliaire de régularisation de données de panel
    def _regularize_panel(
        self,
        data: Union[pd.Series, pd.DataFrame],
        per_entity: bool,
        freq: Optional[str] = None,
    ) -> Union[pd.Series, pd.DataFrame]:
        """Regularize panel data entity by entity.

        Entity blocks are extracted and re-assembled with the shared panel
        primitives (:func:`iter_entity_blocks`, :func:`build_panel_index`), so
        each entity is regularized by the very same code path as a plain time
        series. Entities with fewer than two dates are kept as they are.

        Args:
            data: Sorted panel data with MultiIndex.
            per_entity: If True, detect frequency per entity; if False, use a
                single global frequency for all entities.
            freq: Frequency of every entity, or None to detect it.

        Returns:
            Regularized panel data.

        Raises:
            ValueError: If an entity has no detectable frequency, or if start
                and end positions are mixed in global mode.
        """
        # Blocs correspondant à chaque entité
        blocks = [
            (entity, mask, block)
            for entity, mask, block in iter_entity_blocks(data, is_panel=True)
        ]
        if not blocks:
            return data

        # Fréquences par entité (None pour les entités à moins de deux dates, laissées telles quelles)
        entity_freqs = {
            entity: (self._detect_frequency(block.index, f"Entity {entity}") if len(block) >= 2 else None)
            for entity, _, block in blocks
        } if per_entity and freq is None else None

        # Fréquence globale : la fréquence imposée, sinon la plus haute des fréquences d'entités
        global_freq = freq
        if freq is None and not per_entity:
            # Initialisation du dictionnaire des fréquences détectées
            detected = {}
            # Détection pr bloc
            for entity, _, block in blocks:
                if len(block) >= 2:
                    detected[entity] = self._detect_frequency(block.index, f"Entity {entity}")
            # Validation des positions et détection de la fréquence la plus élevée
            if detected:
                self._validate_consistent_positions(detected)
                global_freq = _get_highest_frequency(detected)

        # Régularisation par entité
        parts = []
        for entity, mask, block in blocks:
            # Fréquence de l'entité
            entity_freq = entity_freqs[entity] if entity_freqs is not None else global_freq
            # Entité à une seule date (ou vide) : gardée telle quelle
            if len(block) < 2:
                parts.append(data[mask])
                continue

            # Régularisation, puis reconstruction du MultiIndex de l'entité
            regularized = self._regularize_ts(block, entity_freq, f"Entity {entity}")
            regularized.index = build_panel_index(
                entity, regularized.index, names=data.index.names
            )
            parts.append(regularized)

        return pd.concat(parts)


# Instance singleton
_regularizer = IndexRegularizer()


# ------------------------------------------------------------------ #
#  Fonctions utilitaires                                              #
# ------------------------------------------------------------------ #

# Fonction indiquant si un index est régulier
def is_regular(
    data: Union[pd.Series, pd.DataFrame],
    time_col: Optional[str] = None,
    panel_cols: Optional[List[str]] = None,
    per_entity: bool = False,
) -> Union[bool, Dict[tuple, bool]]:
    """Check whether the temporal index is regular (no gaps).

    Convenience wrapper around :meth:`IndexRegularizer.is_regular`.

    Args:
        data: Time series or panel data.
        time_col: Column containing timestamps.
        panel_cols: Panel entity columns.
        per_entity: Per-entity result for panel data.

    Returns:
        bool or Dict[tuple, bool].

    Raises:
        TypeError: If the temporal index is neither a ``DatetimeIndex`` nor a
            ``PeriodIndex``.

    Examples:
        >>> import pandas as pd
        >>> dates = pd.date_range('2023-01-01', periods=5, freq='MS')
        >>> is_regular(pd.Series(range(5), index=dates))
        True
    """
    return _regularizer.is_regular(data, time_col, panel_cols, per_entity)

# Fonction de régularisation d'un index
def regularize(
    data: Union[pd.Series, pd.DataFrame],
    time_col: Optional[str] = None,
    panel_cols: Optional[List[str]] = None,
    per_entity: bool = False,
    freq: Optional[str] = None,
) -> Union[pd.Series, pd.DataFrame]:
    """Regularize the temporal index by filling gaps with NaN rows.

    Convenience wrapper around :meth:`IndexRegularizer.regularize`. Each
    entity of a panel keeps its own date range; dates off the grid are dropped
    with a warning (:func:`snap_to_grid` moves them onto it instead). In global
    mode, an entity of lower frequency is densified with NaN rows, never
    aggregated.

    Args:
        data: Time series or panel data.
        time_col: Column containing timestamps.
        panel_cols: Panel entity columns.
        per_entity: Detect frequency per entity (panel only).
        freq: Grid frequency of every entity, instead of a detected one.

    Returns:
        Regularized data.

    Raises:
        TypeError: If the temporal index is neither a ``DatetimeIndex`` nor a
            ``PeriodIndex``.
        ValueError: If no constant frequency can be built (see
            :meth:`IndexRegularizer.regularize`).

    Examples:
        >>> import pandas as pd
        >>> dates = pd.to_datetime(['2023-01-01', '2023-02-01', '2023-04-01'])
        >>> result = regularize(pd.Series([1, 2, 4], index=dates))
        >>> len(result)
        4
    """
    return _regularizer.regularize(data, time_col, panel_cols, per_entity, freq)


# Fonction de recalage des dates sur une grille
def snap_to_grid(
    data: Union[pd.Series, pd.DataFrame],
    freq: str,
    time_col: Optional[str] = None,
    panel_cols: Optional[List[str]] = None,
    origin: Any = None,
) -> Union[pd.Series, pd.DataFrame]:
    """Move each date onto the label of its period on the grid of ``freq``.

    Convenience wrapper around :meth:`IndexRegularizer.snap_to_grid`. A date
    takes the last grid date at or before it on a start-positioned or
    unpositioned grid (``'MS'``, ``'D'``, ``'B'``, ``'h'``), the first grid
    date at or after its day on an end-positioned or weekly grid (``'ME'``,
    ``'QE'``, ``'W-SUN'``), as pandas labels resampled periods. Two rows of one
    entity in the same period are refused: snapping never aggregates.

    Args:
        data: Time series or panel data.
        freq: Grid frequency (``'MS'``, ``'QE-DEC'``, ``'B'``, ``'W-SUN'``...).
        time_col: Column containing timestamps.
        panel_cols: Panel entity columns.
        origin: A date of the grid setting the phase of a multiplied frequency.

    Returns:
        Data of the same type, each date replaced by its grid label.

    Raises:
        TypeError: If the temporal index is neither a ``DatetimeIndex`` nor a
            ``PeriodIndex``.
        ValueError: If ``freq`` or ``origin`` is invalid, if a date is missing,
            or if two rows of one entity fall in the same period.

    Examples:
        >>> import pandas as pd
        >>> index = pd.MultiIndex.from_arrays([
        ...     ['FR', 'FR', 'DE', 'DE'],
        ...     pd.to_datetime(['2024-01-17', '2024-02-15', '2024-01-31', '2024-02-29']),
        ... ], names=['country', 'date'])
        >>> snapped = snap_to_grid(pd.Series([1.0, 2.0, 3.0, 4.0], index=index), 'MS')
        >>> snapped.index.get_level_values('date').strftime('%Y-%m-%d').tolist()
        ['2024-01-01', '2024-02-01', '2024-01-01', '2024-02-01']
    """
    return _regularizer.snap_to_grid(data, freq, time_col, panel_cols, origin)


# Fonction de diagnostic de la grille
def diagnose_grid(
    data: Union[pd.Series, pd.DataFrame],
    freq: Optional[str] = None,
    time_col: Optional[str] = None,
    panel_cols: Optional[List[str]] = None,
) -> GridDiagnosis:
    """Report the frequency, the missing dates and the dates off the grid of each entity.

    Convenience wrapper around :meth:`IndexRegularizer.diagnose_grid`.

    Args:
        data: Time series or panel data.
        freq: Grid frequency of every entity; None: detected per entity.
        time_col: Column containing timestamps.
        panel_cols: Panel entity columns.

    Returns:
        The :class:`GridDiagnosis` of the data.

    Raises:
        TypeError: If the temporal index is neither a ``DatetimeIndex`` nor a
            ``PeriodIndex``.
        ValueError: If duplicated timestamps are found or ``freq`` is invalid.

    Examples:
        >>> import pandas as pd
        >>> index = pd.MultiIndex.from_arrays([
        ...     ['FR', 'FR', 'FR', 'DE', 'DE', 'DE'],
        ...     pd.to_datetime(['2024-01-01', '2024-02-01', '2024-03-01',
        ...                     '2024-01-31', '2024-02-29', '2024-03-31']),
        ... ], names=['country', 'date'])
        >>> diagnosis = diagnose_grid(pd.Series(1.0, index=index))
        >>> diagnosis.entities['frequency'].tolist(), diagnosis.frequency
        (['MS', 'ME'], None)
    """
    return _regularizer.diagnose_grid(data, freq, time_col, panel_cols)
