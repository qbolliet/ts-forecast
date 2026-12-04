"""Oracles of an expert aggregation and its regret against them.

``oracle_report`` computes, in hindsight on a sequence of expert forecasts and
observations, the best single expert, the best convex combination and the best
linear combination of the experts for a loss, their cumulative losses date by
date and, given the forecasts of an aggregation, its cumulative regrets against
each of them, for a time series or a panel (one sequence for the whole panel or
one per entity). ``OracleReport`` holds the result.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from tsforecast.adapters._base import TemporalLayout
from tsforecast.ensemble._algorithms import POOLINGS, Loss, make_loss
from tsforecast.ensemble._oracles import (
    ORACLE_KINDS,
    cumulative_round_losses,
    oracle_weights,
    round_weights,
)

# Nom de la colonne des pertes de l'agrégation
AGGREGATION_COLUMN = "aggregation"
# Nom du niveau d'index des oracles
ORACLE_LEVEL = "oracle"


# Classe du rapport de comparaison aux oracles
@dataclass(frozen=True)
class OracleReport:
    """Oracle combinations of a sequence of expert forecasts, their losses and the regrets.

    The losses are cumulative: the value at a date is the sum, over the dates
    up to it, of the mean loss of the rows of each date. The oracles keep the
    weights computed on the whole sequence at every date, so the last row of
    ``regrets`` is the regret of the aggregation over the sequence, and the
    earlier rows show how it built up.

    Attributes:
        weights: Weights of each oracle (``'expert'``, ``'convex'``,
            ``'linear'``), one column per expert; indexed by ``oracle``, or by
            ``(entity..., oracle)`` with one sequence per entity.
        losses: Cumulative losses of the aggregation (column
            ``'aggregation'``, when its forecasts were given) and of each
            oracle, indexed by date, or by ``(entity..., date)``.
        regrets: Cumulative loss of the aggregation minus that of each
            oracle, same index as ``losses`` (None without the forecasts of an
            aggregation). A negative regret means the aggregation did better.
        loss: Name of the loss.
    """

    # Poids de chaque oracle, une colonne par expert
    weights: pd.DataFrame
    # Pertes cumulées par date de l'agrégation et des oracles
    losses: pd.DataFrame
    # Regrets cumulés de l'agrégation contre chaque oracle (None sans agrégation)
    regrets: Optional[pd.DataFrame]
    # Libellé de la perte
    loss: str


# Fonction de lecture d'une colonne de valeurs alignée sur un index
def _aligned_values(values: Any, index: pd.Index, name: str) -> np.ndarray:
    """Return ``values`` as a finite float array in the row order of ``index``.

    Args:
        values: ``Series`` (or single-column ``DataFrame``) indexed by the
            labels of ``index``, in any order, or array-like with one value per
            row.
        index: Index of the expert forecasts.
        name: Name of the argument, for the error messages.

    Returns:
        One value per row of ``index``, shape ``(len(index),)``.

    Raises:
        ValueError: If ``values`` has several columns, is not indexed like the
            forecasts, has a wrong length or holds a non-finite value.
    """
    # Cas d'un DataFrame : une seule colonne acceptée
    if isinstance(values, pd.DataFrame):
        if values.shape[1] != 1:
            raise ValueError(f"{name} must have a single column, got {values.shape[1]}")
        values = values.iloc[:, 0]
    # Cas d'une Series : réalignement sur les lignes des prévisions
    if isinstance(values, pd.Series) and not values.index.equals(index):
        same_rows = (
            len(values) == len(index) and not values.index.has_duplicates and bool(index.isin(values.index).all())
        )
        if not same_rows:
            raise ValueError(f"{name} must be indexed like the expert forecasts")
        values = values.reindex(index)
    array = np.asarray(values, dtype=float)
    # Une valeur finie par ligne
    if array.shape != (len(index),):
        raise ValueError(f"{name} must hold one value per row ({len(index)}), got shape {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains non-finite values")
    return array


# Fonction de calcul des oracles et des pertes cumulées d'une séquence
def _sequence(
    experts: np.ndarray,
    y: np.ndarray,
    prediction: Optional[np.ndarray],
    dates: np.ndarray,
    positions: np.ndarray,
    loss: Union[str, Loss],
    quantile: float,
    loss_function: Loss,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Oracles and cumulative losses of the sequence formed by some rows.

    Args:
        experts: Forecasts of the experts on every row, shape ``(n, K)``.
        y: Observations of every row, shape ``(n,)``.
        prediction: Forecasts of the aggregation on every row, or None.
        dates: Date of every row, shape ``(n,)``.
        positions: Rows of the sequence.
        loss: Loss as given by the user (selects the solver).
        quantile: Level of the pinball loss.
        loss_function: The loss built from ``loss``.

    Returns:
        ``(weights, losses, round_rows)``: weights of the oracles, shape
        ``(3, K)`` in the order of ``ORACLE_KINDS``; cumulative losses after
        each date, shape ``(T, C)`` (aggregation first when given, then the
        oracles); position of the first row of each date, shape ``(T,)``.
    """
    # Lignes de la séquence dans l'ordre chronologique (tri stable)
    rows = positions[np.argsort(dates[positions], kind="stable")]
    sorted_dates = dates[rows]
    # Code de tour de chaque ligne : un tour par date
    rounds = np.concatenate(([0], np.cumsum(sorted_dates[1:] != sorted_dates[:-1])))
    sequence_experts, sequence_y = experts[rows], y[rows]
    # Poids des trois oracles, lignes pondérées par l'inverse de l'effectif de leur date
    weights = oracle_weights(sequence_experts, sequence_y, round_weights(rounds), loss, quantile)
    # Colonnes de pertes cumulées : agrégation d'abord, puis chaque oracle
    columns: List[np.ndarray] = []
    if prediction is not None:
        columns.append(cumulative_round_losses(loss_function.value(prediction[rows], sequence_y), rounds))
    for kind in ORACLE_KINDS:
        values = loss_function.value(sequence_experts @ weights[kind], sequence_y)
        columns.append(cumulative_round_losses(values, rounds))
    # Première ligne de chaque date, dans l'ordre chronologique
    round_rows = rows[np.concatenate(([0], np.flatnonzero(np.diff(rounds)) + 1))]
    return np.vstack([weights[kind] for kind in ORACLE_KINDS]), np.column_stack(columns), round_rows


# Fonction de calcul du rapport de comparaison aux oracles
def oracle_report(
    forecasts: pd.DataFrame,
    y: Union[pd.Series, pd.DataFrame, Any],
    prediction: Optional[Union[pd.Series, Any]] = None,
    *,
    loss: Union[str, Loss] = "mse",
    quantile: float = 0.5,
    pooling: str = "global",
) -> OracleReport:
    """Oracle combinations of expert forecasts and the regret of an aggregation against them.

    The oracles are fixed combinations chosen **in hindsight**, knowing the
    whole sequence: the best single expert (``'expert'``), the best convex
    combination (``'convex'``, weights on the simplex) and the best linear
    combination (``'linear'``, any real weights, no intercept). They are
    yardsticks, not forecasts that could have been made in real time. An
    aggregation with ``loss_gradient=True`` targets the best convex
    combination, with ``loss_gradient=False`` the best expert; the linear
    oracle bounds what any fixed combination achieves.

    The rows of a date form one round, whose loss is the mean loss of its rows
    (as in the aggregation); the oracles minimise the sum of the round losses.
    With ``pooling='per_entity'`` on a panel, each entity is a sequence of its
    own, with its own oracles.

    Solvers: exact for ``'mse'`` (least squares, and non-negative least
    squares on the simplex) and for ``'mae'`` / ``'pinball'`` (linear
    programs); a local optimisation for a :class:`~tsforecast.ensemble.Loss`,
    exact for a convex differentiable loss (``ConvergenceWarning`` on a
    failure). When several weights reach the optimum, one of them is returned.

    Args:
        forecasts: Forecasts of the experts, one column per expert, indexed by
            a ``DatetimeIndex`` or an ``(entity..., date)`` ``MultiIndex``;
            rows in any order.
        y: Observations: ``Series`` indexed like ``forecasts`` (in any order)
            or one value per row.
        prediction: Forecasts of the aggregation on the same rows (for
            example ``Σ forecasts × weights_history_`` of an
            ``OnlineAggregator``), or None to compute the oracles only.
        loss: ``'mse'``, ``'mae'``, ``'pinball'`` or a
            :class:`~tsforecast.ensemble.Loss`.
        quantile: Level of the pinball loss, in ``(0, 1)``.
        pooling: ``'global'`` (one sequence for the whole panel) or
            ``'per_entity'`` (one sequence per entity); the same on a time
            series.

    Returns:
        The weights of the oracles, the cumulative losses and the cumulative
        regrets, dates in the unit of the input.

    Raises:
        TypeError: If ``forecasts`` is not a ``DataFrame`` or its dates are not
            ``datetime64``.
        ValueError: If ``forecasts`` is empty, a value is not finite, ``y`` or
            ``prediction`` is not aligned with ``forecasts``, a row is
            duplicated, or ``loss``, ``quantile`` or ``pooling`` is invalid.

    Examples:
        >>> import pandas as pd
        >>> dates = pd.date_range('2024-01-01', periods=3, freq='MS')
        >>> forecasts = pd.DataFrame({'low': [0.0, 0.0, 0.0], 'high': [2.0, 2.0, 2.0]}, index=dates)
        >>> y = pd.Series([1.0, 1.0, 1.0], index=dates)
        >>> report = oracle_report(forecasts, y, prediction=[0.0, 1.0, 1.0])
        >>> report.weights.round(3)
                low  high
        oracle
        expert  1.0   0.0
        convex  0.5   0.5
        linear  0.0   0.5
        >>> report.regrets.iloc[-1].round(3).to_dict()
        {'expert': -2.0, 'convex': 1.0, 'linear': 1.0}
    """
    # Vérification des prévisions des experts
    if not isinstance(forecasts, pd.DataFrame):
        raise TypeError(f"forecasts must be a DataFrame with one column per expert, got {type(forecasts).__name__}")
    if forecasts.shape[0] == 0 or forecasts.shape[1] == 0:
        raise ValueError(f"forecasts must have at least one row and one expert, got shape {forecasts.shape}")
    # Vérification de la perte et de la mutualisation
    loss_function = make_loss(loss, quantile)
    if pooling not in POOLINGS:
        raise ValueError(f"pooling must be one of {POOLINGS}, got {pooling!r}")
    # Analyse de l'index : entités, dates, couples (entité, date) uniques
    layout = TemporalLayout.from_index(forecasts.index, detect_freq=False)
    experts = forecasts.to_numpy(dtype=float)
    if not np.all(np.isfinite(experts)):
        raise ValueError("forecasts contains non-finite values")
    # Cible et prévision de l'agrégation dans l'ordre des lignes des prévisions
    y_values = _aligned_values(y, forecasts.index, "y")
    prediction_values = None if prediction is None else _aligned_values(prediction, forecasts.index, "prediction")

    # Séquences : une par entité en per_entity sur un panel, sinon une seule
    per_entity = pooling == "per_entity" and layout.is_panel
    groups = (
        [np.flatnonzero(layout.codes == code) for code in range(layout.n_entities)]
        if per_entity
        else [np.arange(len(forecasts))]
    )
    dates = layout.dates.to_numpy()
    # Poids, pertes cumulées et premières lignes de chaque date, séquence par séquence
    parts = [
        _sequence(experts, y_values, prediction_values, dates, positions, loss, quantile, loss_function)
        for positions in groups
    ]
    weights = np.vstack([part[0] for part in parts])
    losses = np.vstack([part[1] for part in parts])
    round_rows = np.concatenate([part[2] for part in parts])

    # Index des oracles et des dates
    oracle_labels = pd.Index(np.tile(ORACLE_KINDS, len(groups)), dtype="str", name=ORACLE_LEVEL)
    if per_entity:
        # Cas par entité : niveaux d'entité repris des données (dtype conservé), une ligne de l'entité par oracle
        anchors = np.repeat([positions[0] for positions in groups], len(ORACLE_KINDS))
        entity_levels = [forecasts.index.get_level_values(level)[anchors] for level in range(len(layout.entity_names))]
        weights_index = pd.MultiIndex.from_arrays(
            [*entity_levels, oracle_labels], names=[*layout.entity_names, ORACLE_LEVEL]
        )
        # Lignes (entité, date) : une ligne par date de chaque entité
        losses_index = forecasts.index[round_rows]
    else:
        # Cas d'une séquence unique : oracles seuls, dates distinctes
        weights_index = oracle_labels
        losses_index = pd.DatetimeIndex(layout.dates[round_rows], name=layout.time_name)

    # Colonnes : experts tels que reçus, puis agrégation et oracles (libellés produits en str)
    loss_columns = ([AGGREGATION_COLUMN] if prediction_values is not None else []) + list(ORACLE_KINDS)
    weights_frame = pd.DataFrame(weights, index=weights_index, columns=forecasts.columns.copy(), dtype="float64")
    losses_frame = pd.DataFrame(losses, index=losses_index, columns=pd.Index(loss_columns, dtype="str"), dtype="float64")
    # Regrets : perte de l'agrégation moins perte de chaque oracle
    regrets_frame = None
    if prediction_values is not None:
        oracles = losses_frame[list(ORACLE_KINDS)]
        regrets_frame = oracles.rsub(losses_frame[AGGREGATION_COLUMN], axis=0)
    return OracleReport(weights=weights_frame, losses=losses_frame, regrets=regrets_frame, loss=loss_function.name)
