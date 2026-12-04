"""Oracle combinations of expert forecasts, computed in hindsight on a whole sequence.

``oracle_weights`` returns the weights of the best single expert, of the best
convex combination and of the best linear combination of the experts for a loss:
exact solvers for ``'mse'`` (least squares, and a non-negative least squares
reduction on the simplex) and for ``'mae'`` / ``'pinball'`` (linear programs), a
generic optimisation for a :class:`~tsforecast.ensemble.Loss`. ``round_weights``
and ``cumulative_round_losses`` weigh the rows of a sequence of rounds. The module
depends on numpy and scipy.
"""
from __future__ import annotations

import warnings
from typing import Dict, Tuple, Union

import numpy as np
from scipy import sparse
from scipy.optimize import linprog, minimize, nnls
from sklearn.exceptions import ConvergenceWarning

from tsforecast.ensemble._algorithms import Loss, make_loss

# Noms des oracles : meilleur expert, meilleure combinaison convexe, meilleure combinaison linéaire
ORACLE_KINDS: Tuple[str, ...] = ("expert", "convex", "linear")
# Nombre maximal d'itérations de l'optimisation générique
_MAX_ITERATIONS = 1000
# Tolérance de l'optimisation générique, sur l'objectif ramené à 1 au point de départ
_GENERIC_TOLERANCE = 1e-12


# Fonction de calcul du poids de chaque ligne d'une séquence de tours
def round_weights(rounds: np.ndarray) -> np.ndarray:
    """Weight ``1 / n_t`` of each row, ``n_t`` the number of rows of its round.

    The loss of a round is the mean loss of its rows, as the excess losses of
    the aggregation are; the loss of a sequence is the sum of its round losses.

    Args:
        rounds: Round code of each row, integers from 0, shape ``(n,)``.

    Returns:
        Weight of each row, shape ``(n,)``.

    Examples:
        >>> import numpy as np
        >>> round_weights(np.array([0, 1, 1, 2])).tolist()
        [1.0, 0.5, 0.5, 1.0]
    """
    # Nombre de lignes de chaque tour, diffusé sur ses lignes
    counts = np.bincount(rounds)
    return 1.0 / counts[rounds]


# Fonction de cumul des pertes moyennes par tour
def cumulative_round_losses(values: np.ndarray, rounds: np.ndarray) -> np.ndarray:
    """Cumulative sum over the rounds of the mean loss of their rows.

    Args:
        values: Loss of each row, shape ``(n,)``.
        rounds: Round code of each row, integers from 0 to ``T - 1``, shape
            ``(n,)``.

    Returns:
        Cumulative loss after each round, shape ``(T,)``.

    Examples:
        >>> import numpy as np
        >>> cumulative_round_losses(np.array([1.0, 2.0, 4.0, 3.0]), np.array([0, 1, 1, 2])).tolist()
        [1.0, 4.0, 7.0]
    """
    # Perte moyenne de chaque tour, puis cumul
    means = np.bincount(rounds, weights=values) / np.bincount(rounds)
    return np.cumsum(means)


# Fonction de perte totale pondérée d'une combinaison
def combination_loss(weights: np.ndarray, experts: np.ndarray, y: np.ndarray, row_weights: np.ndarray, loss: Loss) -> float:
    """Weighted total loss ``sum_i c_i * loss(x_i . w, y_i)`` of a combination.

    Args:
        weights: Weights of the experts, shape ``(K,)``.
        experts: Forecasts of the experts, shape ``(n, K)``.
        y: Observations, shape ``(n,)``.
        row_weights: Weight of each row, shape ``(n,)``.
        loss: Loss.

    Returns:
        The total loss.

    Examples:
        >>> import numpy as np
        >>> experts = np.array([[1.0, 3.0], [2.0, 4.0]])
        >>> combination_loss(np.array([0.5, 0.5]), experts, np.array([2.0, 2.0]), np.ones(2), make_loss('mse'))
        1.0
    """
    return float(row_weights @ loss.value(experts @ weights, y))


# Fonction de recherche du meilleur expert
def _best_expert(experts: np.ndarray, y: np.ndarray, row_weights: np.ndarray, loss: Loss) -> np.ndarray:
    """One-hot weights of the expert of smallest total loss (the first one on a tie)."""
    # Perte totale de chaque expert
    totals = row_weights @ loss.value(experts, y[:, None])
    weights = np.zeros(experts.shape[1])
    weights[int(np.argmin(totals))] = 1.0
    return weights


# Fonction des moindres carrés pondérés sans contrainte
def _least_squares(experts: np.ndarray, y: np.ndarray, row_weights: np.ndarray) -> np.ndarray:
    """Weights minimising ``sum_i c_i (x_i . w - y_i)**2`` (minimum-norm solution)."""
    # Lignes multipliées par la racine de leur poids
    root = np.sqrt(row_weights)
    return np.linalg.lstsq(experts * root[:, None], y * root, rcond=None)[0]


# Fonction des moindres carrés pondérés sur le simplexe
def _simplex_least_squares(experts: np.ndarray, y: np.ndarray, row_weights: np.ndarray) -> np.ndarray:
    """Weights on the simplex minimising ``sum_i c_i (x_i . w - y_i)**2``, exactly.

    On the simplex ``x_i . w - y_i = (x_i - y_i) . w``: the problem is the point
    of smallest norm of the convex hull of the columns of
    ``B = diag(sqrt(c)) (X - y 1')``. With ``u`` the non-negative least squares
    solution of ``[B; s 1'] u = [0; s]`` (any ``s > 0``), ``w = u / sum(u)``:
    the optimality conditions of the non-negative problem are those of the
    problem on the simplex, with multiplier ``s**2 (1 - sum(u)) / sum(u)``, and
    ``sum(u) > 0`` always holds.
    """
    # Écarts pondérés de chaque expert à la cible
    deviations = (experts - y[:, None]) * np.sqrt(row_weights)[:, None]
    scale = float(np.abs(deviations).max())
    # Cas de prévisions toutes exactes : chaque combinaison est optimale, premier expert retenu
    if scale == 0.0:
        weights = np.zeros(experts.shape[1])
        weights[0] = 1.0
        return weights
    # Système augmenté de la ligne de somme, à l'échelle des écarts pour le conditionnement
    system = np.vstack([deviations, np.full(experts.shape[1], scale)])
    target = np.concatenate([np.zeros(len(y)), [scale]])
    solution, _ = nnls(system, target, maxiter=_MAX_ITERATIONS * experts.shape[1])
    return solution / solution.sum()


# Fonction du programme linéaire de la perte pinball
def _pinball_program(
    experts: np.ndarray, y: np.ndarray, row_weights: np.ndarray, quantile: float, convex: bool
) -> np.ndarray:
    """Weights minimising the weighted pinball loss, by a linear program.

    Variables ``w`` (``K``), ``u+`` and ``u-`` (``n`` each, non-negative) with
    ``X w + u+ - u- = y``; objective ``sum_i c_i (q u+_i + (1 - q) u-_i)``.
    The convex oracle adds ``w >= 0`` and ``sum(w) = 1``.
    """
    n, n_experts = experts.shape
    # Contraintes d'égalité X w + u+ - u- = y, en matrice creuse
    identity = sparse.identity(n, format="csr")
    equalities = sparse.hstack([sparse.csr_matrix(experts), identity, -identity], format="csr")
    right = y
    # Coût : nul sur les poids, pente q au-dessus de la cible et 1 - q en dessous
    cost = np.concatenate([np.zeros(n_experts), row_weights * quantile, row_weights * (1.0 - quantile)])
    # Bornes : poids libres ou positifs, écarts positifs
    weight_bound = (0.0, None) if convex else (None, None)
    bounds = [weight_bound] * n_experts + [(0.0, None)] * (2 * n)
    # Cas convexe : ligne de somme des poids égale à 1
    if convex:
        total = sparse.csr_matrix(np.concatenate([np.ones(n_experts), np.zeros(2 * n)])[None, :])
        equalities = sparse.vstack([equalities, total], format="csr")
        right = np.concatenate([y, [1.0]])
    result = linprog(cost, A_eq=equalities, b_eq=right, bounds=bounds, method="highs")
    # Programme toujours réalisable et borné (perte positive) : un échec relève du solveur
    if result.status != 0:
        raise RuntimeError(f"The linear program of the pinball oracle failed: {result.message}")
    weights = result.x[:n_experts]
    # Cas convexe : retrait des écarts numériques au simplexe
    if convex:
        weights = np.clip(weights, 0.0, None)
        weights = weights / weights.sum()
    return weights


# Fonction d'optimisation générique d'une perte fournie
def _generic(
    experts: np.ndarray,
    y: np.ndarray,
    row_weights: np.ndarray,
    loss: Loss,
    convex: bool,
    start: np.ndarray,
) -> np.ndarray:
    """Weights minimising the weighted total of a supplied loss, by a local optimiser.

    The gradient is ``X' (c * loss.gradient(X w, y))``. The convex oracle uses
    SLSQP on the simplex, the linear oracle L-BFGS-B; both reach the optimum
    of a convex differentiable loss. A failure of the optimiser emits a
    ``ConvergenceWarning`` and returns its last point.
    """
    # Objectif ramené à 1 au point de départ (tolérances relatives)
    reference = max(combination_loss(start, experts, y, row_weights, loss), np.finfo(float).tiny)

    # Fonction de l'objectif et de son gradient
    def objective(weights: np.ndarray) -> Tuple[float, np.ndarray]:
        """Scaled total loss of ``weights`` and its gradient."""
        prediction = experts @ weights
        value = float(row_weights @ loss.value(prediction, y)) / reference
        gradient = experts.T @ (row_weights * loss.gradient(prediction, y)) / reference
        return value, gradient

    # Cas convexe : simplexe par bornes et contrainte d'égalité
    if convex:
        result = minimize(
            objective,
            start,
            jac=True,
            method="SLSQP",
            bounds=[(0.0, 1.0)] * experts.shape[1],
            constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0, "jac": lambda w: np.ones_like(w)}],
            options={"maxiter": _MAX_ITERATIONS, "ftol": _GENERIC_TOLERANCE},
        )
    else:
        # Cas linéaire : poids libres
        result = minimize(
            objective,
            start,
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": _MAX_ITERATIONS, "ftol": _GENERIC_TOLERANCE, "gtol": _GENERIC_TOLERANCE},
        )
    # Échec signalé : dernier point de l'optimiseur rendu
    if not result.success:
        kind = "convex" if convex else "linear"
        warnings.warn(f"The {kind} oracle optimisation did not converge: {result.message}", ConvergenceWarning)
    weights = np.asarray(result.x, dtype=float)
    # Cas convexe : retrait des écarts numériques au simplexe
    if convex:
        weights = np.clip(weights, 0.0, None)
        weights = weights / weights.sum()
    return weights


# Fonction de calcul des poids des trois oracles
def oracle_weights(
    experts: np.ndarray,
    y: np.ndarray,
    row_weights: np.ndarray,
    loss: Union[str, Loss],
    quantile: float = 0.5,
) -> Dict[str, np.ndarray]:
    """Weights of the best expert, best convex and best linear combinations.

    Each oracle minimises the weighted total loss
    ``sum_i c_i * loss(x_i . w, y_i)`` over fixed weights: one-hot weights
    (best expert), weights on the simplex (best convex combination) or any
    real weights, without intercept (best linear combination). Solvers:

    - ``'mse'``: weighted least squares; on the simplex, an exact reduction to
      non-negative least squares;
    - ``'mae'`` and ``'pinball'``: linear programs (HiGHS);
    - a :class:`~tsforecast.ensemble.Loss`: local optimisation with its
      gradient (SLSQP on the simplex, then L-BFGS-B from the convex weights),
      exact for a convex differentiable loss.

    When several weights reach the optimum (collinear experts, flat linear
    program), one of them is returned; the optimal loss is unique.

    Args:
        experts: Forecasts of the experts, shape ``(n, K)``.
        y: Observations, shape ``(n,)``.
        row_weights: Positive weight of each row, shape ``(n,)``.
        loss: ``'mse'``, ``'mae'``, ``'pinball'`` or a
            :class:`~tsforecast.ensemble.Loss`.
        quantile: Level of the pinball loss, in ``(0, 1)``.

    Returns:
        Oracle name (``'expert'``, ``'convex'``, ``'linear'``) mapped to its
        weights, shape ``(K,)``.

    Raises:
        ValueError: If the loss is unknown or the pinball level invalid.

    Examples:
        >>> import numpy as np
        >>> experts = np.array([[0.0, 2.0], [0.0, 2.0]])
        >>> weights = oracle_weights(experts, np.array([1.0, 1.0]), np.ones(2), 'mse')
        >>> {kind: value.round(6).tolist() for kind, value in weights.items()}
        {'expert': [1.0, 0.0], 'convex': [0.5, 0.5], 'linear': [0.0, 0.5]}
    """
    # Perte construite (et validée) une fois
    loss_function = make_loss(loss, quantile)
    best = _best_expert(experts, y, row_weights, loss_function)
    # Cas de la perte quadratique : solutions exactes
    if isinstance(loss, str) and loss == "mse":
        convex = _simplex_least_squares(experts, y, row_weights)
        linear = _least_squares(experts, y, row_weights)
    elif isinstance(loss, str):
        # Cas des pertes absolue et pinball : programmes linéaires (absolue = pinball médiane, à un facteur 2 près)
        level = 0.5 if loss == "mae" else float(quantile)
        convex = _pinball_program(experts, y, row_weights, level, convex=True)
        linear = _pinball_program(experts, y, row_weights, level, convex=False)
    else:
        # Cas d'une perte fournie : optimisation générique depuis des poids uniformes, puis convexes
        uniform = np.full(experts.shape[1], 1.0 / experts.shape[1])
        convex = _generic(experts, y, row_weights, loss_function, True, uniform)
        linear = _generic(experts, y, row_weights, loss_function, False, convex)
    return {"expert": best, "convex": convex, "linear": linear}
