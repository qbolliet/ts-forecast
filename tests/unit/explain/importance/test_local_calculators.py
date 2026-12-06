"""Unit tests of ``tsforecast.explain.importance.local_calculators``: SHAP and LIME.

SHAP: exact values of a linear model (coefficient times the gap to the background mean), additivity,
the permutation algorithm on twelve features with a reused explainer and a restored global
generator, a multiclass model with textual labels against a brute-force Shapley value, binary
symmetry, the ``'linear'`` and ``'tree'`` algorithms, given explanations, interaction values. LIME:
weights of a linear surrogate equal to coefficient times background deviation, conditions placed
by feature index (``x`` and ``x_lag``), rows independent of each other, classes, errors raised.
"""
import itertools
from math import factorial

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from tsforecast.explain.importance import LIMELocalCalculator, SHAPLocalCalculator


# Fonction de construction d'un jeu de régression déterministe
def make_data(n_rows: int = 40, n_features: int = 3, seed: int = 0):
    """``(X, y)``: columns ``a``, ``b``, ``c``... and a linear target."""
    rng = np.random.default_rng(seed)
    names = [chr(ord('a') + position) for position in range(n_features)]
    X = pd.DataFrame(rng.normal(size=(n_rows, n_features)), columns=names)
    return X, X.to_numpy() @ np.linspace(3.0, -1.0, n_features)


# Fonction de valeur de Shapley interventionnelle calculée par force brute
def brute_force_shapley(predict, row: np.ndarray, background: np.ndarray) -> np.ndarray:
    """Return the interventional Shapley values ``(f, k)`` of ``row``: coalitions of the row, rest from the background."""
    n_features = len(row)

    # Valeur d'une coalition : prédiction moyenne, colonnes de la coalition prises dans la ligne
    def value(coalition):
        rows = background.copy()
        rows[:, list(coalition)] = row[list(coalition)]
        return predict(rows).mean(axis=0)

    # Contribution marginale pondérée de chaque variable sur toutes les coalitions des autres
    shapley = []
    for feature in range(n_features):
        others = [other for other in range(n_features) if other != feature]
        total = 0.0
        for size in range(n_features):
            weight = factorial(size) * factorial(n_features - size - 1) / factorial(n_features)
            for coalition in itertools.combinations(others, size):
                total = total + weight * (value(coalition + (feature,)) - value(coalition))
        shapley.append(total)
    return np.array(shapley)


# Régresseur qui échoue sur plus d'une ligne : l'appel d'essai passe, LIME échoue
class FailsOnBatches(RegressorMixin, BaseEstimator):
    """Regressor whose ``predict`` raises on more than one row."""

    # Apprentissage du nombre de colonnes
    def fit(self, X, y):
        self.n_features_in_ = np.shape(X)[1]
        return self

    # Refus de plus d'une ligne
    def predict(self, X):
        if len(X) > 1:
            raise RuntimeError('batch refused')
        return np.zeros(len(X))


class TestSHAPLocal:
    """SHAP values of each row and feature."""

    def test_exact_values_of_a_linear_model(self):
        pytest.importorskip('shap')
        X, y = make_data()
        background = X.iloc[:20]
        model = LinearRegression().fit(X, y)
        calculator = SHAPLocalCalculator()
        explanation = calculator.explain(model, X.iloc[20:], background=background)
        expected = model.coef_ * (X.iloc[20:].to_numpy() - background.mean().to_numpy())
        np.testing.assert_allclose(explanation.values, expected, atol=1e-10)
        np.testing.assert_allclose(explanation.base_values, model.predict(background).mean(), atol=1e-10)
        # Additivité : valeur de base plus valeurs = prédiction
        np.testing.assert_allclose(
            explanation.base_values + explanation.values.sum(axis=1), model.predict(X.iloc[20:]), atol=1e-10
        )
        frame = calculator.compute(model, X.iloc[20:], background=background)
        np.testing.assert_allclose(frame.to_numpy(), expected, atol=1e-10)
        assert frame.index.equals(X.iloc[20:].index) and frame.columns.tolist() == ['a', 'b', 'c']

    def test_permutation_algorithm_reuses_its_explainer(self):
        pytest.importorskip('shap')
        X, y = make_data(n_features=12)
        model = LinearRegression().fit(X, y)
        calculator = SHAPLocalCalculator(random_state=0)
        explainer = calculator.build_explainer(model, X.iloc[:10])
        assert type(explainer).__name__ == 'PermutationExplainer'
        np.random.seed(7)
        state = np.random.get_state()[1].copy()
        first = calculator.explain(model, X.iloc[10:14], explainer=explainer)
        second = calculator.explain(model, X.iloc[10:14], explainer=explainer)
        # Générateur global de l'appelant inchangé, valeurs exactes et reproductibles
        np.testing.assert_array_equal(np.random.get_state()[1], state)
        np.testing.assert_array_equal(first.values, second.values)
        expected = model.coef_ * (X.iloc[10:14].to_numpy() - X.iloc[:10].mean().to_numpy())
        np.testing.assert_allclose(first.values, expected, atol=1e-8)

    def test_multiclass_with_textual_labels_against_brute_force(self):
        pytest.importorskip('shap')
        X, y = make_data(n_rows=60)
        labels = np.select([y < -1.0, y > 1.0], ['down', 'up'], 'flat')
        model = LogisticRegression().fit(X, labels)
        background, rows = X.iloc[:5], X.iloc[5:8]
        explanation = SHAPLocalCalculator().explain(model, rows, background=background)
        assert explanation.values.shape == (3, 3, 3) and explanation.output_names == ['down', 'flat', 'up']
        # Égalité avec la valeur de Shapley calculée par force brute, ligne par ligne
        for position in range(len(rows)):
            expected = brute_force_shapley(
                lambda values: model.predict_proba(pd.DataFrame(values, columns=X.columns)),
                rows.to_numpy()[position],
                background.to_numpy(),
            )
            np.testing.assert_allclose(explanation.values[position], expected, atol=1e-10)
        # Classe prédite de chaque ligne retrouvée par sa position dans classes_
        frame = SHAPLocalCalculator().compute(model, rows, background=background)
        positions = pd.Index(model.classes_).get_indexer(model.predict(rows))
        np.testing.assert_allclose(frame.to_numpy(), explanation.values[np.arange(3), :, positions])
        listed = SHAPLocalCalculator().compute(model, rows, background=background, classes=['up', 'down'])
        np.testing.assert_allclose(listed['up'].to_numpy(), explanation.values[:, :, 2])

    def test_binary_values_are_opposite(self):
        pytest.importorskip('shap')
        X, y = make_data()
        model = LogisticRegression().fit(X, np.where(y > 0, 'up', 'down'))
        explanation = SHAPLocalCalculator().explain(model, X.iloc[:5], background=X.iloc[5:15])
        np.testing.assert_allclose(explanation.values[..., 1], -explanation.values[..., 0], atol=1e-12)

    def test_linear_and_tree_algorithms(self):
        pytest.importorskip('shap')
        X, y = make_data()
        linear = LinearRegression().fit(X, y)
        explanation = SHAPLocalCalculator(algorithm='linear').explain(linear, X.iloc[:4], background=X)
        np.testing.assert_allclose(explanation.values, linear.coef_ * (X.iloc[:4] - X.mean()).to_numpy(), atol=1e-8)
        # Régression logistique binaire : une marge, opposée pour la première classe
        logistic = LogisticRegression().fit(X, np.where(y > 0, 'up', 'down'))
        margins = SHAPLocalCalculator(algorithm='linear').explain(logistic, X.iloc[:4], background=X)
        np.testing.assert_allclose(
            margins.base_values[:, 1] + margins.values[:, :, 1].sum(axis=1), logistic.decision_function(X.iloc[:4]), atol=1e-8
        )
        forest = RandomForestClassifier(n_estimators=5, random_state=0).fit(X, np.where(y > 0, 'up', 'down'))
        trees = SHAPLocalCalculator(algorithm='tree').explain(forest, X.iloc[:4], background=X.iloc[:20])
        np.testing.assert_allclose(trees.base_values + trees.values.sum(axis=1), forest.predict_proba(X.iloc[:4]), atol=1e-8)
        with pytest.raises(ValueError, match="algorithm='tree' reads a single fitted estimator"):
            SHAPLocalCalculator(algorithm='tree').build_explainer(make_pipeline(StandardScaler(), forest), X)

    def test_given_explanation_and_refusals(self):
        pytest.importorskip('shap')
        X, y = make_data()
        model = LinearRegression().fit(X, y)
        calculator = SHAPLocalCalculator()
        explanation = calculator.explain(model, X.iloc[:4], background=X)
        # Explication relue sans appel du modèle
        frame = calculator.compute(None, X.iloc[:4], explanation=explanation)
        np.testing.assert_array_equal(frame.to_numpy(), explanation.values)
        with pytest.raises(ValueError, match='describes the features'):
            calculator.compute(None, X.iloc[:4, :2], explanation=explanation)
        with pytest.raises(ValueError, match='has 4 rows, and X has 3'):
            calculator.compute(None, X.iloc[:3], explanation=explanation)
        with pytest.raises(ValueError, match='needs background rows'):
            calculator.explain(model, X.iloc[:4])

    def test_interaction_values_of_a_tree_model(self):
        pytest.importorskip('shap')
        X, y = make_data()
        forest = RandomForestRegressor(n_estimators=5, random_state=0).fit(X, y)
        assert SHAPLocalCalculator().compute_interactions(forest, X.iloc[:3]).shape == (3, 3, 3)
        with pytest.raises(ValueError, match='only available for tree models'):
            SHAPLocalCalculator().compute_interactions(LinearRegression().fit(X, y), X.iloc[:3])


class TestLIME:
    """Weights of a local linear surrogate."""

    # LIME sans discrétisation ni pénalité
    @staticmethod
    def exact_calculator(**params):
        """LIME without discretization nor penalty: exact weights for a linear model."""
        return LIMELocalCalculator(
            discretize_continuous=False, model_regressor=LinearRegression(), auto_detect_categorical=False,
            num_samples=300, random_state=0, **params,
        )

    def test_weights_of_a_linear_model(self):
        pytest.importorskip('lime')
        X, y = make_data()
        model = LinearRegression().fit(X, y)
        frame = self.exact_calculator().compute(model, X.iloc[:3], background=X)
        expected = np.tile(model.coef_ * X.to_numpy().std(axis=0), (3, 1))
        np.testing.assert_allclose(frame.to_numpy(), expected, atol=1e-8)
        assert frame.index.equals(X.iloc[:3].index)

    def test_overlapping_names_are_placed_by_index(self):
        pytest.importorskip('lime')
        rng = np.random.default_rng(1)
        X = pd.DataFrame(rng.normal(size=(40, 2)), columns=['x', 'x_lag'])
        model = LinearRegression().fit(X, 3.0 * X['x_lag'])
        frame = self.exact_calculator().compute(model, X.iloc[:2], background=X)
        np.testing.assert_allclose(frame['x'], 0.0, atol=1e-8)
        np.testing.assert_allclose(frame['x_lag'], 3.0 * X['x_lag'].std(ddof=0), atol=1e-8)

    def test_rows_do_not_depend_on_each_other(self):
        pytest.importorskip('lime')
        X, y = make_data()
        forest = RandomForestRegressor(n_estimators=5, random_state=0).fit(X, y)
        calculator = LIMELocalCalculator(num_samples=200, random_state=0)
        together = calculator.compute(forest, X.iloc[:3], background=X)
        alone = calculator.compute(forest, X.iloc[[1]], background=X)
        np.testing.assert_array_equal(alone.to_numpy()[0], together.to_numpy()[1])

    def test_classes_of_a_classifier(self):
        pytest.importorskip('lime')
        X, y = make_data(n_rows=60)
        labels = np.select([y < -1.0, y > 1.0], ['down', 'up'], 'flat')
        model = LogisticRegression().fit(X, labels)
        calculator = LIMELocalCalculator(num_samples=200, random_state=0)
        predicted = calculator.compute(model, X.iloc[:2], background=X)
        listed = calculator.compute(model, X.iloc[:2], background=X, classes=['up', 'down'])
        assert listed.columns.names == ['class', 'feature'] and listed.columns.get_level_values(0).unique().tolist() == ['up', 'down']
        # Ligne dont la classe prédite est listée : mêmes poids que pour la classe prédite
        label = model.predict(X.iloc[[0]])[0]
        if label in ('up', 'down'):
            np.testing.assert_allclose(listed[label].to_numpy()[0], predicted.to_numpy()[0])

    def test_categorical_features_by_name_and_detection(self):
        pytest.importorskip('lime')
        rng = np.random.default_rng(0)
        X = pd.DataFrame({'a': rng.normal(size=40), 'flag': np.resize([0.0, 1.0], 40)})
        model = LinearRegression().fit(X, X['a'] + 2.0 * X['flag'])
        calculator = LIMELocalCalculator(categorical_features=['flag'], num_samples=100, random_state=0)
        assert calculator._categorical(X.to_numpy(), ['a', 'flag'])[0] == [1]
        assert LIMELocalCalculator()._categorical(X.to_numpy(), ['a', 'flag'])[0] == [1]
        assert LIMELocalCalculator(auto_detect_categorical=False)._categorical(X.to_numpy(), ['a', 'flag'])[0] == []
        assert calculator.compute(model, X.iloc[:1], background=X).shape == (1, 2)

    def test_explanations_and_errors(self):
        pytest.importorskip('lime')
        X, y = make_data()
        explanations = LIMELocalCalculator(num_samples=50, random_state=0).explain(
            LinearRegression().fit(X, y), X.iloc[:2], background=X
        )
        assert explanations.index.equals(X.iloc[:2].index) and explanations.dtype == object
        # Erreur du modèle propagée telle quelle
        with pytest.raises(RuntimeError, match='batch refused'):
            LIMELocalCalculator(num_samples=50).compute(FailsOnBatches().fit(X, y), X.iloc[:1], background=X)
        with pytest.raises(ValueError, match='LIME cannot explain rows with missing values'):
            LIMELocalCalculator().compute(LinearRegression().fit(X, y), X.iloc[:1].assign(a=np.nan), background=X)
        with pytest.raises(ValueError, match='LIME samples new column values'):
            LIMELocalCalculator().compute(LinearRegression().fit(X, y), X.iloc[:1].assign(a='north'), background=X)
