"""Calendar-period test sets of the time-aware splitters: ``test_size`` given as a period alias.

When ``test_size`` is a period alias (``'YE'``, ``'2QE'``, ``'YE-JUN'``), a
test set is every row dated in one calendar period. ``_check_test_size``
validates the parameter; ``_period_table`` places each row in its period and
flags the last period as incomplete when the data stops before its end;
``_default_period_folds``, ``_requested_period_folds`` and ``_entities_left_out``
build the test positions that ``OutOfSampleSplit`` and ``InSampleSplit`` train
around.
"""
# Importation des modules
# Modules de base
import warnings
from numbers import Integral
from typing import Any, List, NamedTuple, Optional

# Modules de manipulation de données
import numpy as np
import pandas as pd
from pandas.tseries.frequencies import to_offset

# Utilitaires de fréquence et de périodes
from ..utils.frequency import detect_common_frequency
from ..utils.time import get_period_boundaries, period_bounds

# Date de référence du contrôle d'un alias de période
_PROBE_DATE = pd.Timestamp('2000-01-01')


# Fonction de vérification qu'un test_size est un alias de période
def _is_period_alias(test_size: Any) -> bool:
    """Return whether ``test_size`` asks for calendar-period test sets."""
    return isinstance(test_size, str)


# Fonction de vérification du paramètre test_size
def _check_test_size(test_size: Any) -> None:
    """Raise a ValueError unless ``test_size`` is None, a positive integer or a period alias.

    Args:
        test_size: Value of the parameter.

    Raises:
        ValueError: If ``test_size`` is a boolean, an integer below 1, an
            unsupported frequency string, or any other value.

    Examples:
        >>> _check_test_size('YE-JUN')
        >>> _check_test_size(3)
    """
    # Paramètre non renseigné : valeur par défaut calculée par le splitter
    if test_size is None:
        return
    # Alias de période : accepté s'il délimite des périodes calendaires
    if _is_period_alias(test_size):
        try:
            get_period_boundaries(_PROBE_DATE, test_size)
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"test_size must be a positive integer, a period alias ('YE', '2QE', 'YE-JUN'...) or None, "
                f"got {test_size!r}: {error}"
            ) from None
        return
    # Refus des booléens (entiers pour Python), des non-entiers et des valeurs inférieures à 1
    if isinstance(test_size, (bool, np.bool_)) or not isinstance(test_size, Integral) or test_size < 1:
        raise ValueError(
            f"test_size must be a positive integer, a period alias ('YE', '2QE', 'YE-JUN'...) or None, "
            f"got {test_size!r}"
        )


# Classe des périodes calendaires des lignes
class _PeriodTable(NamedTuple):
    """Calendar period of each row of sorted data.

    Attributes:
        codes: Code of the period of each row; codes follow the chronological
            order of the periods (``np.intp`` array).
        starts: Start of each period holding a row, in code order.
        ends: End (excluded) of each period, in code order.
        complete: Whether each period is complete (``bool`` array): every
            period but the last is; the last one is incomplete when the next
            grid date after the last date of the data comes before its end.
    """

    # Code de la période de chaque ligne
    codes: np.ndarray
    # Début de chaque période
    starts: pd.DatetimeIndex
    # Fin (exclue) de chaque période
    ends: pd.DatetimeIndex
    # Complétude de chaque période
    complete: np.ndarray


# Fonction d'extraction des dates des lignes
def _row_dates(X: Any) -> pd.DatetimeIndex:
    """Return the date of each row: the index of a series, the last level of a panel.

    Raises:
        ValueError: If ``X`` has no pandas index, or if its dates are neither
            ``datetime64`` nor periods.
    """
    # Vérification que X porte un index pandas
    if not isinstance(X, (pd.Series, pd.DataFrame)):
        raise ValueError(
            "test_size given as a period alias needs dates: X must be a pandas object indexed by dates "
            "(the last index level for a panel)"
        )
    # Dates : index d'une série, dernier niveau d'un panel
    dates = X.index.get_level_values(-1) if isinstance(X.index, pd.MultiIndex) else X.index
    # Périodes : lues par leur premier instant
    if isinstance(dates, pd.PeriodIndex):
        return dates.to_timestamp(how='start')
    # Dates : utilisées telles quelles
    if isinstance(dates, pd.DatetimeIndex):
        return dates
    # Tout autre index (nombres, libellés) : refus
    raise ValueError(
        f"test_size given as a period alias needs dates, but the time labels of X have dtype {dates.dtype}; "
        "convert them with pd.to_datetime"
    )


# Fonction de placement des lignes dans leurs périodes calendaires
def _period_table(X: Any, alias: str, groups: Optional[np.ndarray] = None) -> _PeriodTable:
    """Place each row of ``X`` in the period of ``alias`` holding its date.

    The completeness of the last period is read on the grid of the data:
    the common grid of the entities of a panel (``groups``), detected by
    :func:`tsforecast.utils.frequency.detect_common_frequency`.

    Args:
        X: Sorted data, indexed by dates (last level of a panel).
        alias: Period frequency of the test sets.
        groups: Entity label of each row, or None for a time series.

    Returns:
        The period of each row and the completeness of each period.

    Raises:
        ValueError: If ``X`` has no dates, if it is empty, or if its grid
            cannot be detected.

    Examples:
        >>> X = pd.Series(range(5), index=pd.date_range('2023-10-31', periods=5, freq='ME'))
        >>> table = _period_table(X, 'YE')
        >>> table.codes.tolist(), table.complete.tolist()
        ([0, 0, 0, 1, 1], [True, False])
    """
    # Dates des lignes
    dates = _row_dates(X)
    # Jeu vide : aucune période à tester
    if len(dates) == 0:
        raise ValueError("Cannot split an empty dataset: number of samples=0")
    # Bornes de la période de chaque ligne
    row_starts, row_ends = period_bounds(dates, alias)
    # Code de la période de chaque ligne, périodes dans l'ordre chronologique
    codes, starts = pd.factorize(row_starts, sort=True)
    starts = pd.DatetimeIndex(starts)
    # Fin de chaque période, lue sur l'une de ses lignes
    first_row = np.zeros(len(starts), dtype=np.intp)
    first_row[codes[::-1]] = np.arange(len(codes))[::-1]
    ends = pd.DatetimeIndex(row_ends[first_row])

    # Code de l'entité de chaque ligne, pour la grille commune des entités
    entity_codes = np.zeros(len(dates), dtype=np.intp) if groups is None else pd.factorize(groups)[0]
    freq = detect_common_frequency(dates, entity_codes)
    # Grille indétectable : complétude de la dernière période impossible à juger
    if freq is None:
        raise ValueError(
            f"test_size={alias!r} needs the time grid of X to tell whether its last period is complete, "
            "but no regular grid can be detected (at least two dates on a regular grid are needed; see "
            "tsforecast.utils.frequency.IndexRegularizer)"
        )
    # Date de grille suivant la dernière date des données
    next_date = dates.max() + to_offset(freq)
    # Toutes les périodes complètes, sauf la dernière si les données s'arrêtent avant sa fin
    complete = np.ones(len(starts), dtype=bool)
    complete[-1] = next_date >= ends[-1]
    return _PeriodTable(codes=np.asarray(codes, dtype=np.intp), starts=starts, ends=ends, complete=complete)


# Fonction des plis par défaut : les dernières périodes complètes
def _default_period_folds(table: _PeriodTable, n_folds: int, n_before: int) -> List[np.ndarray]:
    """Return the rows of the last ``n_folds`` complete periods, one array per period.

    Args:
        table: Periods of the rows.
        n_folds: Number of periods to test.
        n_before: Number of complete periods required before the tested
            ones (1 out of sample, for training; 0 in sample).

    Returns:
        Test positions of each period, in chronological order.

    Raises:
        ValueError: If the data holds too few complete periods.

    Examples:
        >>> table = _PeriodTable(np.array([0, 0, 1, 1, 2]), pd.DatetimeIndex([]), pd.DatetimeIndex([]),
        ...                      np.array([True, True, False]))
        >>> [fold.tolist() for fold in _default_period_folds(table, 1, 1)]
        [[2, 3]]
    """
    # Codes des périodes complètes, dans l'ordre chronologique
    complete = np.flatnonzero(table.complete)
    # Vérification du nombre de périodes complètes
    if len(complete) < n_folds + n_before:
        raise ValueError(
            f"Too many splits={n_folds} for the number of complete test periods={len(complete)}"
            f"{' (one is needed before the tested ones for training)' if n_before else ''}"
        )
    # Lignes de chacune des dernières périodes complètes
    return [np.flatnonzero(table.codes == code) for code in complete[len(complete) - n_folds:]]


# Fonction des plis des indices de test demandés
def _requested_period_folds(
    table: _PeriodTable,
    starts: List[np.ndarray],
    entity_codes: Optional[np.ndarray],
    every_group: bool,
) -> List[np.ndarray]:
    """Return the rows of the period of each requested test index.

    Args:
        table: Periods of the rows.
        starts: Positions resolved from each requested test index (one array
            per index: the rows of every entity at a date, or a single row).
        entity_codes: Integer entity code of each row, or None for a time
            series.
        every_group: Whether a fold holds every entity (dates on a panel, or a
            time series); otherwise only the entity of the requested row.

    Returns:
        Test positions of the period of each requested index, in the order of
        ``starts``.

    Raises:
        ValueError: If a requested index falls in the incomplete last period.
    """
    # Plis, un par indice demandé
    folds = []
    # Parcours des indices demandés : période de leur première ligne
    for rows in starts:
        code = int(table.codes[rows[0]])
        # Période incomplète en fin de données : refus
        if not table.complete[code]:
            raise ValueError(
                f"The test period {table.starts[code]} - {table.ends[code]} of a requested test index is "
                "incomplete: the data stops before its end"
            )
        # Lignes de la période
        in_period = table.codes == code
        # Pli limité à l'entité de la ligne demandée
        if not every_group and entity_codes is not None:
            in_period &= entity_codes == entity_codes[rows[0]]
        folds.append(np.flatnonzero(in_period))
    return folds


# Fonction d'avertissement pour les entités absentes d'une période de test
def _entities_left_out(table: _PeriodTable, fold: np.ndarray, mappings: dict) -> None:
    """Warn about each entity holding no row in the test period of ``fold``.

    Args:
        table: Periods of the rows.
        fold: Test positions of the fold (rows of one or several periods).
        mappings: Dictionary entity -> positions of its rows.
    """
    # Lignes de test du pli
    tested = np.zeros(len(table.codes), dtype=bool)
    tested[fold] = True
    # Période citée : celle de la première ligne de test
    code = int(table.codes[fold[0]])
    # Parcours des entités : signalement de celles sans ligne de test
    for group, rows in mappings.items():
        if not tested[rows].any():
            warnings.warn(
                f"Entity '{group}' has no row in the test period {table.starts[code]} - {table.ends[code]}; "
                "the entity is not tested in this fold"
            )
