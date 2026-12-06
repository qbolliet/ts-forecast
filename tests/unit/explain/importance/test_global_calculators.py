"""Unit tests of ``tsforecast.explain.importance.global_calculators``: native, permutation and SHAP.

Native importances read as the final estimator gives them (sklearn forests, XGBoost booster scores
and the refusal to sum its averages); permutation importances equal to sklearn's, sign and standard
deviation kept; permutation inside each entity (identical to sklearn on a single entity, zero for a
feature constant within entities); mean absolute SHAP values over rows and classes, read from a
given explanation without calling the model.
"""
import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

from tsforecast.explain.importance import (
    NativeImportanceCalculator,
    PermutationImportanceCalculator,
    SHAPGlobalCalculator,
)


# Fonction de construction d'un jeu de régression déterministe
def make_data(seed: int = 6, n_rows: int = 30):
    """``(X, y)``: columns ``a``, ``b``, ``noise``, ``y = 3·a + b`` plus a noise."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n_rows, 3)), columns=['a', 'b', 'noise'])
    return X, 3.0 * X['a'] + X['b'] + 0.5 * rng.normal(size=n_rows)


# Fonction de construction d'un panel à variable constante dans chaque entité
def make_panel(entities=('A', 'B', 'C'), n_dates: int = 12, seed: int = 0):
    """``(X, y)`` indexed by ``(entity, date)``: ``x`` varies, ``level`` is constant within each entity."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range('2024-01-31', periods=n_dates, freq='ME')
    index = pd.MultiIndex.from_product([list(entities), dates], names=['entity', 'date'])
    level = np.repeat(np.arange(len(entities), dtype='float64'), n_dates)
    X = pd.DataFrame({'x': rng.normal(size=len(index)), 'level': level}, index=index)
    return X, pd.Series(X['x'] + 2.0 * X['level'], index=index, name='y')


# Classe de tests des importances natives
class TestNative:
    """Importances learnt by the final estimator."""

    # Importances natives d'une forêt, lues telles quelles
    def test_feature_importances_of_a_forest(self):
        X, y = make_data()
        forest = RandomForestRegressor(n_estimators=10, random_state=0).fit(X, y)
        result = NativeImportanceCalculator().compute(forest)
        np.testing.assert_allclose(result['native'], forest.feature_importances_)
        assert result.index.tolist() == ['a', 'b', 'noise'] and result.index.name == 'feature'

    # Estimateur final d'un pipeline sur tableau, variables nommées par position
    def test_final_estimator_of_a_pipeline_and_positional_names(self):
        X, y = make_data()
        pipeline = make_pipeline(StandardScaler(), DecisionTreeRegressor(random_state=0)).fit(X.to_numpy(), y)
        assert NativeImportanceCalculator().compute(pipeline).index.tolist() == ['x0', 'x1', 'x2']

    # Refus d'un estimateur sans importances, d'un nombre de noms erroné et d'un type d'importance XGBoost sans booster
    def test_errors(self):
        # Jeu de régression
        X, y = make_data()
        # Refus d'un estimateur sans importances natives
        with pytest.raises(ValueError, match='feature_importances_'):
            NativeImportanceCalculator().compute(Ridge().fit(X, y))
        # Arbre entraîné, qui a des importances
        tree = DecisionTreeRegressor().fit(X, y)
        # Refus d'un nombre de noms différent du nombre d'importances
        with pytest.raises(ValueError, match='2 feature names given for 3 importances'):
            NativeImportanceCalculator().compute(tree, feature_names=['a', 'b'])
        # Refus d'un type d'importance XGBoost sur un estimateur sans booster
        with pytest.raises(ValueError, match='reads an XGBoost booster'):
            NativeImportanceCalculator(importance_type='weight').compute(tree)

    # Scores du booster XGBoost, types additifs acceptés et moyennes refusées à la remontée
    def test_xgboost_scores_and_summable_types(self):
        xgboost = pytest.importorskip('xgboost')
        X, y = make_data()
        model = xgboost.XGBRegressor(n_estimators=5, max_depth=2).fit(X, y)
        result = NativeImportanceCalculator(importance_type='weight').compute(model)
        scores = model.get_booster().get_score(importance_type='weight')
        assert result['native'].tolist() == [scores.get(name, 0.0) for name in ['a', 'b', 'noise']]
        # Moyennes refusées à la somme, totaux et poids acceptés
        for importance_type in (None, 'gain', 'cover'):
            with pytest.raises(ValueError, match='average over splits'):
                NativeImportanceCalculator(importance_type).check_aggregation(model)
        NativeImportanceCalculator('total_gain').check_aggregation(model)
        NativeImportanceCalculator().check_aggregation(RandomForestRegressor())


# Classe de tests des importances par permutation
class TestPermutation:
    """Loss of score when a feature is permuted."""

    # Permutation égale à celle de sklearn, signe et écart type gardés
    def test_equal_to_sklearn_with_sign_and_std(self):
        # Modèle entraîné sur les vingt premières lignes, importances sur les suivantes
        X, y = make_data()
        model = LinearRegression().fit(X.iloc[:20], y.iloc[:20])
        X_test, y_test = X.iloc[20:], y.iloc[20:]
        # Importances du calculateur, puis de sklearn avec la même graine
        result = PermutationImportanceCalculator(n_repeats=5, random_state=0).compute(model, X_test, y=y_test)
        expected = permutation_importance(model, X_test, y_test, n_repeats=5, random_state=0)
        # Moyenne et écart type égaux à ceux de sklearn
        np.testing.assert_array_equal(result['permutation'], expected.importances_mean)
        np.testing.assert_array_equal(result['permutation_std'], expected.importances_std)
        # Variable de bruit dont la permutation améliore le score : valeur négative gardée
        assert result.loc['noise', 'permutation'] < 0

    # Permutation intra-entité égale à celle de sklearn sur une seule entité
    def test_within_entity_equals_sklearn_on_a_single_entity(self):
        X, y = make_panel(entities=('A',), n_dates=30)
        model = LinearRegression().fit(X, y + np.sin(np.arange(len(y))))
        result = PermutationImportanceCalculator(n_repeats=4, random_state=0, within_entity=True).compute(model, X, y=y)
        expected = permutation_importance(model, X, y, n_repeats=4, random_state=0)
        np.testing.assert_array_equal(result['permutation'], expected.importances_mean)
        np.testing.assert_array_equal(result['permutation_std'], expected.importances_std)

    # Permutation intra-entité d'un modèle qui reçoit un tableau
    def test_within_entity_on_an_array_model_input(self):
        X, y = make_panel(entities=('A',), n_dates=30)
        model = LinearRegression().fit(X.to_numpy(), y)
        result = PermutationImportanceCalculator(n_repeats=3, random_state=0, within_entity=True).compute(model, X, y=y)
        expected = permutation_importance(model, X.to_numpy(), y, n_repeats=3, random_state=0)
        np.testing.assert_array_equal(result['permutation'], expected.importances_mean)

    # Variable constante dans chaque entité : importance intra-entité nulle
    def test_feature_constant_within_entities_scores_zero(self):
        X, y = make_panel()
        model = LinearRegression().fit(X, y)
        within = PermutationImportanceCalculator(n_repeats=5, random_state=0, within_entity=True).compute(model, X, y=y)
        overall = PermutationImportanceCalculator(n_repeats=5, random_state=0).compute(model, X, y=y)
        assert within.loc['level'].tolist() == [0.0, 0.0]
        assert overall.loc['level', 'permutation'] > 0 and within.loc['x', 'permutation'] > 0

    # Refus d'une permutation intra-entité sans index de panel et d'un scoring à plusieurs métriques
    @pytest.mark.parametrize('calculator, data, message', [
        (PermutationImportanceCalculator(within_entity=True), 'series', 'indexed by \\(entity..., date\\)'),
        (PermutationImportanceCalculator(scoring=['r2', 'neg_mean_squared_error']), 'series', 'single scoring'),
    ])
    def test_refusals(self, calculator, data, message):
        X, y = make_data()
        with pytest.raises(ValueError, match=message):
            calculator.compute(LinearRegression().fit(X, y), X, y=y)

    # Refus d'un appel sans cible
    def test_target_is_required(self):
        X, y = make_data()
        with pytest.raises(ValueError, match='requires X and y'):
            PermutationImportanceCalculator().compute(LinearRegression().fit(X, y), X)


# Classe de tests de l'importance SHAP globale
class TestSHAPGlobal:
    """Mean absolute SHAP value of each feature."""

    # Moyenne des valeurs absolues de SHAP d'un modèle linéaire
    def test_mean_absolute_value_of_a_linear_model(self):
        pytest.importorskip('shap')
        X, y = make_data()
        model = LinearRegression().fit(X, y)
        result = SHAPGlobalCalculator().compute(model, X, background=X)
        expected = np.abs(model.coef_ * (X - X.mean())).mean()
        np.testing.assert_allclose(result['shap'], expected.to_numpy(), atol=1e-10)

    # Moyenne sur les lignes puis sur les classes d'un classifieur
    def test_mean_over_rows_and_classes(self):
        # Classifieur à trois classes textuelles
        pytest.importorskip('shap')
        X, y = make_data()
        model = LogisticRegression().fit(X, np.resize(['down', 'flat', 'up'], len(X)))
        # Explication calculée, puis importance lue dans cette explication
        calculator = SHAPGlobalCalculator()
        explanation = calculator.explain(model, X, background=X.iloc[:5])
        result = calculator.compute(model, X, explanation=explanation)
        # Moyenne des valeurs absolues sur les lignes et sur les classes
        np.testing.assert_allclose(result['shap'], np.abs(explanation.values).mean(axis=(0, 2)))

    # Explication donnée, lue sans appeler le modèle
    def test_given_explanation_is_read_without_the_model(self):
        shap = pytest.importorskip('shap')
        explanation = shap.Explanation(values=np.array([[1.0, -2.0], [-3.0, 4.0]]), feature_names=['a', 'b'])
        result = SHAPGlobalCalculator().compute(None, None, explanation=explanation)
        assert result['shap'].tolist() == [2.0, 3.0]
