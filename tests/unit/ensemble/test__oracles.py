"""Unit tests of ``tsforecast.ensemble._oracles``, the oracle combinations of expert forecasts.

Scenarios: weights and losses computed by hand (squared, absolute and pinball
losses, best expert, convex and linear combinations); the exact simplex least
squares against an enumeration of the supports; the ordering of the three
oracles; invariances (permutation of the experts, common scale, common shift,
duplicated expert, row weights against repeated rows); pinball at the median
against the absolute loss; a supplied loss against the exact solvers; failure of
the generic optimisation; round weights and cumulative round losses.
"""
import itertools

import numpy as np
import pytest
from sklearn.exceptions import ConvergenceWarning

from tsforecast.ensemble._algorithms import Loss, make_loss
from tsforecast.ensemble._oracles import (
    ORACLE_KINDS,
    combination_loss,
    cumulative_round_losses,
    oracle_weights,
    round_weights,
)

pytestmark = pytest.mark.internal

# Jeu calculé à la main : trois dates, deux experts
HAND_EXPERTS = np.array([[0.0, 2.0], [1.0, 3.0], [2.0, 3.0]])
HAND_Y = np.array([1.0, 1.0, 3.0])


# Fonction des pertes totales des trois oracles
def _oracle_losses(experts, y, loss, quantile=0.5, row_weights=None):
    """Return the weights and the total loss of each oracle."""
    row_weights = np.ones(len(y)) if row_weights is None else row_weights
    weights = oracle_weights(experts, y, row_weights, loss, quantile)
    function = make_loss(loss, quantile)
    losses = {kind: combination_loss(weights[kind], experts, y, row_weights, function) for kind in ORACLE_KINDS}
    return weights, losses


# Fonction de génération d'un jeu aléatoire d'experts
def _random_case(seed, n=20, n_experts=4):
    """Experts spread around a target, target sometimes outside their convex hull."""
    rng = np.random.default_rng(seed)
    y = rng.normal(size=n)
    experts = y[:, None] + rng.normal(size=(n, n_experts)) * rng.uniform(0.1, 3.0, size=n_experts)
    # Décalage commun : cible hors de l'enveloppe convexe une fois sur deux
    if seed % 2:
        experts = experts + 2.0
    return experts, y


class TestHandComputed:
    """Weights and losses derived by hand on three dates and two experts."""

    def test_squared_loss(self):
        weights, losses = _oracle_losses(HAND_EXPERTS, HAND_Y, 'mse')
        # Meilleur expert : pertes 2 et 5
        np.testing.assert_array_equal(weights['expert'], [1.0, 0.0])
        assert losses['expert'] == pytest.approx(2.0)
        # Convexe : f(w) = (1 - 2w)² + (2 - 2w)² + w², minimum en w = 2/3
        np.testing.assert_allclose(weights['convex'], [2 / 3, 1 / 3], rtol=1e-12)
        assert losses['convex'] == pytest.approx(1.0, rel=1e-12)
        # Linéaire : équations normales [[5, 9], [9, 22]] w = [7, 14]
        np.testing.assert_allclose(weights['linear'], [28 / 29, 7 / 29], rtol=1e-12)
        assert losses['linear'] == pytest.approx(25 / 29, rel=1e-12)

    def test_absolute_loss(self):
        weights, losses = _oracle_losses(HAND_EXPERTS, HAND_Y, 'mae')
        np.testing.assert_array_equal(weights['expert'], [1.0, 0.0])
        assert losses['expert'] == pytest.approx(2.0)
        # Convexe : |1 - 2w| + |2 - 2w| + |w|, pentes -3 puis +1, minimum en w = 1/2
        np.testing.assert_allclose(weights['convex'], [0.5, 0.5], atol=1e-9)
        assert losses['convex'] == pytest.approx(1.5, abs=1e-9)
        # Linéaire : sommet interpolant les dates 1 et 3 (pertes 2,5 ; 1,25 ; 1,67 aux trois sommets)
        np.testing.assert_allclose(weights['linear'], [0.75, 0.5], atol=1e-9)
        assert losses['linear'] == pytest.approx(1.25, abs=1e-9)

    def test_pinball_loss(self):
        weights, losses = _oracle_losses(HAND_EXPERTS, HAND_Y, 'pinball', quantile=0.9)
        # Le second expert, toujours au-dessus de la cible, ne paie que 0,1 par unité
        np.testing.assert_array_equal(weights['expert'], [0.0, 1.0])
        assert losses['expert'] == pytest.approx(0.3)
        # Convexe : pente +0,5 dès w = 0, l'expert seul reste optimal
        np.testing.assert_allclose(weights['convex'], [0.0, 1.0], atol=1e-9)
        assert losses['convex'] == pytest.approx(0.3, abs=1e-9)
        # Linéaire : même sommet que pour la perte absolue, écart de -1,25 à la date 2
        np.testing.assert_allclose(weights['linear'], [0.75, 0.5], atol=1e-9)
        assert losses['linear'] == pytest.approx(0.125, abs=1e-9)

    def test_row_weights_of_a_round(self):
        # Deux lignes à la date 1 (cibles 0 et 2, poids ½), une à la date 2 (cible 2) ; prévision 2(1 - w)
        experts = np.array([[0.0, 2.0], [0.0, 2.0], [0.0, 2.0]])
        y = np.array([0.0, 2.0, 2.0])
        weights = oracle_weights(experts, y, round_weights(np.array([0, 0, 1])), 'mse')
        # Dérivée 4p - 6 : prévision 1,5, soit w = 1/4
        np.testing.assert_allclose(weights['convex'], [0.25, 0.75], rtol=1e-12)


class TestExactSolvers:
    """Exactness of the solvers and ordering of the oracles."""

    @pytest.mark.parametrize('seed', range(12))
    def test_simplex_least_squares_against_every_support(self, seed):
        experts, y = _random_case(seed, n=15, n_experts=4)
        row_weights = np.random.default_rng(seed).uniform(0.2, 1.0, size=len(y))
        weights = oracle_weights(experts, y, row_weights, 'mse')['convex']
        # Perte quadratique pondérée d'un vecteur de poids
        objective = lambda w: float(row_weights @ (experts @ w - y) ** 2)  # noqa: E731
        # Minimum exhaustif : moindres carrés sous la seule contrainte de somme, sur chaque support
        best = np.inf
        root = np.sqrt(row_weights)[:, None]
        for size in range(1, experts.shape[1] + 1):
            for support in itertools.combinations(range(experts.shape[1]), size):
                columns = (experts[:, support] - y[:, None]) * root
                system = np.block([[columns.T @ columns, np.ones((size, 1))], [np.ones((1, size)), np.zeros((1, 1))]])
                solution = np.linalg.lstsq(system, np.r_[np.zeros(size), 1.0], rcond=None)[0][:size]
                # Support admissible : poids positifs de somme 1
                if np.all(solution >= 0) and abs(solution.sum() - 1.0) < 1e-9:
                    candidate = np.zeros(experts.shape[1])
                    candidate[list(support)] = solution
                    best = min(best, objective(candidate))
        assert np.all(weights >= 0) and weights.sum() == pytest.approx(1.0)
        assert objective(weights) == pytest.approx(best, rel=1e-9)

    @pytest.mark.parametrize('loss', ['mse', 'mae', 'pinball'])
    @pytest.mark.parametrize('seed', range(4))
    def test_linear_below_convex_below_best_expert(self, loss, seed):
        experts, y = _random_case(seed)
        weights, losses = _oracle_losses(experts, y, loss, quantile=0.8)
        assert losses['linear'] <= losses['convex'] + 1e-9
        assert losses['convex'] <= losses['expert'] + 1e-9
        # Poids convexes sur le simplexe, meilleur expert en un seul poids
        assert np.all(weights['convex'] >= 0) and weights['convex'].sum() == pytest.approx(1.0)
        assert sorted(weights['expert'].tolist()) == [0.0] * (experts.shape[1] - 1) + [1.0]

    def test_best_expert_is_the_first_on_a_tie(self):
        experts = np.array([[0.0, 2.0], [2.0, 0.0]])
        weights = oracle_weights(experts, np.ones(2), np.ones(2), 'mae')
        np.testing.assert_array_equal(weights['expert'], [1.0, 0.0])

    def test_exact_forecasts(self):
        # Prévisions toutes exactes : pertes nulles, poids convexes sur le simplexe
        experts = np.column_stack([HAND_Y, HAND_Y])
        weights, losses = _oracle_losses(experts, HAND_Y, 'mse')
        assert all(value == pytest.approx(0.0, abs=1e-24) for value in losses.values())
        assert weights['convex'].sum() == pytest.approx(1.0)


class TestInvariances:
    """Transformations that leave the oracles unchanged, or change them predictably."""

    @pytest.mark.parametrize('loss', ['mse', 'mae', 'pinball'])
    def test_permutation_of_the_experts(self, loss):
        experts, y = _random_case(3)
        permutation = np.array([2, 0, 3, 1])
        _, losses = _oracle_losses(experts, y, loss)
        _, permuted_losses = _oracle_losses(experts[:, permutation], y, loss)
        for kind in ORACLE_KINDS:
            assert permuted_losses[kind] == pytest.approx(losses[kind], rel=1e-8, abs=1e-9)
        # Solution unique de la perte quadratique : poids permutés
        weights, _ = _oracle_losses(experts, y, 'mse')
        np.testing.assert_allclose(
            oracle_weights(experts[:, permutation], y, np.ones(len(y)), 'mse')['convex'],
            weights['convex'][permutation], atol=1e-10,
        )

    @pytest.mark.parametrize('loss, power', [('mse', 2), ('mae', 1), ('pinball', 1)])
    def test_common_scale(self, loss, power):
        experts, y = _random_case(5)
        weights, losses = _oracle_losses(experts, y, loss, quantile=0.3)
        scaled_weights, scaled_losses = _oracle_losses(10.0 * experts, 10.0 * y, loss, quantile=0.3)
        for kind in ORACLE_KINDS:
            assert scaled_losses[kind] == pytest.approx(10.0 ** power * losses[kind], rel=1e-7)
        np.testing.assert_allclose(scaled_weights['convex'], weights['convex'], atol=1e-7)

    @pytest.mark.parametrize('loss', ['mse', 'mae'])
    def test_common_shift_of_the_convex_oracle(self, loss):
        experts, y = _random_case(6)
        _, losses = _oracle_losses(experts, y, loss)
        _, shifted = _oracle_losses(experts + 7.0, y + 7.0, loss)
        # Somme des poids égale à 1 : un décalage commun s'annule dans les écarts
        assert shifted['convex'] == pytest.approx(losses['convex'], rel=1e-8)
        assert shifted['expert'] == pytest.approx(losses['expert'], rel=1e-12)

    @pytest.mark.parametrize('loss', ['mse', 'mae', 'pinball'])
    def test_duplicated_expert(self, loss):
        experts, y = _random_case(7, n_experts=3)
        _, losses = _oracle_losses(experts, y, loss)
        _, duplicated = _oracle_losses(np.column_stack([experts, experts[:, 1]]), y, loss)
        for kind in ORACLE_KINDS:
            assert duplicated[kind] == pytest.approx(losses[kind], rel=1e-8, abs=1e-9)

    @pytest.mark.parametrize('loss', ['mse', 'mae', 'pinball'])
    def test_row_weight_equals_repeated_rows(self, loss):
        experts, y = _random_case(8, n=10)
        row_weights = np.ones(len(y))
        row_weights[:3] = 2.0
        _, weighted = _oracle_losses(experts, y, loss, row_weights=row_weights)
        repeated_experts = np.vstack([experts, experts[:3]])
        _, repeated = _oracle_losses(repeated_experts, np.r_[y, y[:3]], loss)
        for kind in ORACLE_KINDS:
            assert weighted[kind] == pytest.approx(repeated[kind], rel=1e-8)

    def test_pinball_at_the_median_is_half_the_absolute_loss(self):
        experts, y = _random_case(9)
        _, absolute = _oracle_losses(experts, y, 'mae')
        _, pinball = _oracle_losses(experts, y, 'pinball', quantile=0.5)
        for kind in ORACLE_KINDS:
            assert pinball[kind] == pytest.approx(absolute[kind] / 2.0, rel=1e-8)


class TestSuppliedLoss:
    """Generic optimisation of a supplied loss."""

    @pytest.mark.parametrize('seed', range(4))
    def test_quadratic_loss_matches_the_exact_solver(self, seed):
        experts, y = _random_case(seed)
        quadratic = Loss(lambda p, t: (p - t) ** 2, lambda p, t: 2.0 * (p - t), name='quadratic')
        _, exact = _oracle_losses(experts, y, 'mse')
        generic_weights, generic = _oracle_losses(experts, y, quadratic)
        for kind in ORACLE_KINDS:
            assert generic[kind] == pytest.approx(exact[kind], rel=1e-6)
        assert np.all(generic_weights['convex'] >= 0) and generic_weights['convex'].sum() == pytest.approx(1.0)

    def test_a_named_loss_is_solved_generically(self):
        # Une Loss nommée 'mse' reste une perte fournie : seul le type de l'argument choisit le solveur
        quartic = Loss(lambda p, t: (p - t) ** 4, lambda p, t: 4.0 * (p - t) ** 3, name='mse')
        weights = oracle_weights(HAND_EXPERTS, HAND_Y, np.ones(3), quartic)
        exact = oracle_weights(HAND_EXPERTS, HAND_Y, np.ones(3), 'mse')
        assert not np.allclose(weights['convex'], exact['convex'], atol=1e-3)

    def test_failed_optimisation_warns(self):
        # Gradient de signe opposé : la recherche linéaire ne peut pas descendre
        wrong = Loss(lambda p, t: (p - t) ** 2, lambda p, t: -2.0 * (p - t), name='wrong')
        with pytest.warns(ConvergenceWarning, match='did not converge'):
            oracle_weights(HAND_EXPERTS, HAND_Y, np.ones(3), wrong)

    def test_invalid_loss(self):
        with pytest.raises(ValueError, match='loss must be one of'):
            oracle_weights(HAND_EXPERTS, HAND_Y, np.ones(3), 'huber')


class TestRounds:
    """Weights of the rows of a round and cumulative round losses."""

    def test_round_weights_sum_to_one_per_round(self):
        rounds = np.array([0, 0, 0, 1, 2, 2])
        weights = round_weights(rounds)
        np.testing.assert_allclose(np.bincount(rounds, weights=weights), [1.0, 1.0, 1.0])

    def test_cumulative_round_losses(self):
        values = np.array([1.0, 3.0, 5.0, 0.5, 0.5])
        np.testing.assert_allclose(cumulative_round_losses(values, np.array([0, 0, 1, 2, 2])), [2.0, 7.0, 7.5])
