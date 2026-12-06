"""Unit tests of ``tsforecast.explain.functions``: importances of a fitted model, at a level of its pipeline.

``global_importance`` (permutation computed at the output level and equal to sklearn's, native
importances summed over the children of a one-hot column, mean absolute SHAP value of the summed
local values, rows without target left out), ``local_importance`` (closed form of the SHAP value of a
one-hot column, additivity at the original columns, class blocks, panel index kept whatever the
resolution of the dates), ``shap_explanation`` (aggregated explanation, given explainer, refusal of a
textual column), ``lime_explanations``, ``feature_lineage``, the explanation reused without calling
the model, the checks of the methods, levels and target, and the explanations after the XY steps of an
``XYPipeline`` (additive SHAP values, exact LIME weights, index kept, window edges and textual columns refused).
"""
from typing import Tuple

import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from tests.support.datasets import build_adapter_panel, build_adapter_series
from tests.support.estimators import RecordingEstimator
from tests.support.perturbations import DATETIME_UNITS, datetime_units, with_datetime_resolution
from tsforecast.explain import (
    feature_lineage,
    global_importance,
    lime_explanations,
    local_importance,
    shap_explanation,
)
from tsforecast.explain.importance import (
    LIMELocalCalculator,
    NativeImportanceCalculator,
    PermutationImportanceCalculator,
    SHAPGlobalCalculator,
    SHAPLocalCalculator,
)
from tsforecast.xy import DropNaNTarget, RollingAggregator, XYPipeline

# Catégories de la colonne textuelle
CATEGORIES = ['u', 'v', 'w']


# Fonction de construction d'un jeu à colonne catégorielle
def make_mixed(n_rows: int = 60, seed: int = 0) -> Tuple[pd.DataFrame, pd.Series]:
    """``(X, y)``: numeric ``a``, ``b`` and textual ``cat``; ``y = 3·a − b + 2·[cat = u]``."""
    # Générateur du jeu
    rng = np.random.default_rng(seed)
    # Variables numériques a et b, variable textuelle cat
    X = pd.DataFrame({
        'a': rng.normal(size=n_rows),
        'cat': pd.array(rng.choice(CATEGORIES, size=n_rows), dtype='str'),
        'b': rng.normal(size=n_rows),
    })
    # Cible : effets de a, de b et de la catégorie u, avec un bruit
    y = 3.0 * X['a'] - X['b'] + 2.0 * (X['cat'] == 'u') + 0.1 * rng.normal(size=n_rows)
    return X, y.rename('y')


# Fonction de construction d'un panel (entity, date) à colonne catégorielle
def make_panel(n_dates: int = 8, seed: int = 0) -> Tuple[pd.DataFrame, pd.Series]:
    """``(X, y)`` indexed by ``(entity, date)``, entities ``A``, ``B``, ``C``, columns of :func:`make_mixed`."""
    X, y = make_mixed(n_rows=3 * n_dates, seed=seed)
    dates = pd.date_range('2024-01-31', periods=n_dates, freq='ME')
    index = pd.MultiIndex.from_product([['A', 'B', 'C'], dates], names=['entity', 'date'])
    return X.set_axis(index), y.set_axis(index)


# Pipeline d'encodage, puis estimateur final
def encoded(model) -> Pipeline:
    """Unfitted ``Pipeline``: scaled ``a``, ``b`` and one-hot ``cat``, then ``model``."""
    encode = ColumnTransformer([('num', StandardScaler(), ['a', 'b']), ('cat', OneHotEncoder(), ['cat'])])
    return Pipeline([('encode', encode), ('model', model)])


# Noms des colonnes à l'entrée de l'estimateur final
FINAL_NAMES = ['num__a', 'num__b', 'cat__cat_u', 'cat__cat_v', 'cat__cat_w']


# Fonction des valeurs SHAP exactes d'un modèle linéaire encodé, au niveau 'original'
def linear_original_shap(pipeline: Pipeline, X: pd.DataFrame, background: pd.DataFrame) -> pd.DataFrame:
    """Closed form: ``coef · (z − mean of z on the background)`` for ``a`` and ``b``, summed over the indicators of ``cat``."""
    coef = pipeline['model'].coef_
    # Colonnes à l'entrée du modèle, pour les lignes et pour le fond
    encoded_rows = pipeline['encode'].transform(X)
    encoded_background = pipeline['encode'].transform(background)
    contributions = coef * (encoded_rows - encoded_background.mean(axis=0))
    # Somme des indicatrices de cat
    return pd.DataFrame(
        {'a': contributions[:, 0], 'cat': contributions[:, 2:].sum(axis=1), 'b': contributions[:, 1]}, index=X.index
    )


# Classe de tests des importances globales
class TestGlobalImportance:
    """Global importances at the output level."""

    # Permutation aux colonnes d'origine, égale à celle de sklearn
    def test_permutation_at_the_original_columns_equals_sklearn(self):
        # Pipeline encodé entraîné
        X, y = make_mixed()
        pipeline = encoded(LinearRegression()).fit(X, y)
        # Permutation aux colonnes d'origine, puis celle de sklearn sur le pipeline entier
        calculator = PermutationImportanceCalculator(n_repeats=5, random_state=0)
        result = global_importance(pipeline, X, y, methods=calculator, aggregate_to='original')
        expected = permutation_importance(pipeline, X, y, n_repeats=5, random_state=0)
        # Colonnes d'origine en chaînes, moyenne et écart type égaux à ceux de sklearn
        assert result.index.tolist() == ['a', 'cat', 'b'] and result.index.dtype == 'str'
        np.testing.assert_array_equal(result['permutation'], expected.importances_mean)
        np.testing.assert_array_equal(result['permutation_std'], expected.importances_std)

    # Lignes sans cible écartées
    def test_rows_without_target_are_left_out(self):
        # Pipeline encodé entraîné
        X, y = make_mixed()
        pipeline = encoded(LinearRegression()).fit(X, y)
        # Une ligne sur quatre sans cible
        known = np.arange(len(y)) % 4 != 0
        calculator = PermutationImportanceCalculator(n_repeats=3, random_state=0)
        # Résultat avec les lignes sans cible, égal à celui des seules lignes à cible connue
        result = global_importance(pipeline, X, y.where(known), methods=calculator)
        expected = global_importance(pipeline, X[known], y[known], methods=calculator)
        pd.testing.assert_frame_equal(result, expected)

    # Importances natives sommées sur les indicatrices
    def test_native_importances_are_summed_over_the_indicators(self):
        # Forêt dans un pipeline encodé
        X, y = make_mixed()
        pipeline = encoded(RandomForestRegressor(n_estimators=10, random_state=0)).fit(X, y)
        # Importances natives à l'entrée de l'estimateur final, puis aux colonnes d'origine
        final = global_importance(pipeline, methods='native')
        original = global_importance(pipeline, methods='native', aggregate_to='original')
        # La colonne textuelle somme ses indicatrices, les importances totalisent 1
        assert final.index.tolist() == FINAL_NAMES
        assert original.loc['cat', 'native'] == pytest.approx(final.loc[FINAL_NAMES[2:], 'native'].sum())
        assert original.loc['a', 'native'] == final.loc['num__a', 'native']
        assert original['native'].sum() == pytest.approx(1.0)

    # SHAP : moyenne des valeurs absolues des valeurs locales sommées
    def test_shap_is_the_mean_absolute_value_of_the_summed_local_values(self):
        # Pipeline linéaire, fond de vingt lignes
        pytest.importorskip('shap')
        X, y = make_mixed()
        pipeline = encoded(LinearRegression()).fit(X, y)
        background = X.iloc[:20]
        # SHAP global aux colonnes d'origine, égal à la moyenne des valeurs absolues de la forme close
        result = global_importance(pipeline, X, methods='shap', aggregate_to='original', background=background)
        expected = linear_original_shap(pipeline, X, background).abs().mean()
        np.testing.assert_allclose(result.loc[['a', 'cat', 'b'], 'shap'], expected.to_numpy(), atol=1e-10)

    # Plusieurs méthodes, dans l'ordre demandé
    def test_several_methods_in_the_requested_order(self):
        # Forêt dans un pipeline encodé
        pytest.importorskip('shap')
        X, y = make_mixed()
        pipeline = encoded(RandomForestRegressor(n_estimators=5, random_state=0)).fit(X, y)
        # Trois méthodes demandées dans un ordre précis
        result = global_importance(
            pipeline, X, y, methods=['shap', 'native', 'permutation'], background=X.iloc[:10], random_state=0
        )
        # Colonnes dans l'ordre demandé, en flottants, index nommé
        assert result.columns.tolist() == ['shap', 'native', 'permutation', 'permutation_std']
        assert result.dtypes.eq('float64').all() and result.index.name == 'feature'

    # Graine transmise aux méthodes désignées par leur nom
    def test_random_state_reaches_the_methods_named_by_a_string(self):
        X, y = make_mixed()
        pipeline = encoded(LinearRegression()).fit(X, y)
        first = global_importance(pipeline, X, y, random_state=3)
        assert first.equals(global_importance(pipeline, X, y, random_state=3))
        assert not first.equals(global_importance(pipeline, X, y, random_state=4))

    # Refus des appels invalides
    @pytest.mark.parametrize('arguments, message', [
        ({'methods': 'permutation'}, "methods \\['permutation'\\] require X"),
        ({'methods': 'native', 'explanation': object()}, 'none is requested'),
        ({'methods': 'native', 'step': 'original', 'aggregate_to': 'final'}, 'earlier level only'),
        ({'methods': 'native', 'aggregate_to': 'nope'}, "Unknown step 'nope'"),
    ])
    def test_invalid_calls(self, arguments, message):
        X, y = make_mixed()
        pipeline = encoded(RandomForestRegressor(n_estimators=2, random_state=0)).fit(X, y)
        with pytest.raises(ValueError, match=message):
            global_importance(pipeline, **arguments)

    # Cible alignée sur X
    def test_target_aligned_on_X(self):
        X, y = make_mixed()
        pipeline = encoded(LinearRegression()).fit(X, y)
        with pytest.raises(ValueError, match='y must have the index of X'):
            global_importance(pipeline, X, y.set_axis(y.index + 1))
        with pytest.raises(ValueError, match='y has 59 rows, and X has 60'):
            global_importance(pipeline, X, y.to_numpy()[1:])

    # ACP refusée sauf filiation fournie
    def test_pca_is_refused_unless_its_lineage_is_given(self):
        # Jeu numérique : ACP puis forêt
        X, y = make_mixed()
        X = X.drop(columns='cat')
        pipeline = Pipeline([('pca', PCA(n_components=2)), ('model', RandomForestRegressor(n_estimators=5, random_state=0))])
        pipeline.fit(X, y)
        # Refus de la remontée à travers l'ACP
        with pytest.raises(ValueError, match="Step 'pca' \\(PCA\\) mixes its input columns"):
            global_importance(pipeline, methods='native', aggregate_to='original')
        # Filiation fournie : importances de la forêt rendues telles quelles
        result = global_importance(pipeline, methods='native', aggregate_to='original', lineage={'pca': {'pca0': 'a', 'pca1': 'b'}})
        assert result['native'].tolist() == pipeline['model'].feature_importances_.tolist()


# Classe de tests de la validation des méthodes
class TestCheckMethods:
    """Methods named, given as instances, or refused."""

    # Refus des méthodes invalides
    @pytest.mark.parametrize('methods, error, message', [
        ('nope', ValueError, "Unknown global importance method 'nope'"),
        (SHAPLocalCalculator(), TypeError, "SHAPLocalCalculator computes 'local' importances"),
        (3, TypeError, 'method name or a calculator instance'),
        (['native', NativeImportanceCalculator()], ValueError, "'native' is requested twice"),
    ])
    def test_invalid_methods(self, methods, error, message):
        X, y = make_mixed()
        pipeline = encoded(RandomForestRegressor(n_estimators=2, random_state=0)).fit(X, y)
        with pytest.raises(error, match=message):
            global_importance(pipeline, X, y, methods=methods)

    # Refus d'un appel sans méthode locale
    def test_no_local_method(self):
        X, y = make_mixed()
        with pytest.raises(ValueError, match='No local importance method'):
            local_importance(encoded(LinearRegression()).fit(X, y), X, X, methods=[])


# Classe de tests des importances locales
class TestLocalImportance:
    """Local importances at the output level."""

    # Forme close et additivité aux colonnes d'origine
    def test_closed_form_and_additivity_at_the_original_columns(self):
        # Pipeline linéaire, fond de vingt lignes
        pytest.importorskip('shap')
        X, y = make_mixed()
        pipeline = encoded(LinearRegression()).fit(X, y)
        background = X.iloc[:20]
        # Valeurs locales aux colonnes d'origine, égales à la forme close
        local = local_importance(pipeline, X.iloc[20:30], background, aggregate_to='original')['shap']
        expected = linear_original_shap(pipeline, X.iloc[20:30], background)
        pd.testing.assert_frame_equal(local, expected, check_names=False, atol=1e-10)
        # Additivité : prédiction moyenne du fond plus somme des contributions
        np.testing.assert_allclose(
            pipeline.predict(background).mean() + local.sum(axis=1), pipeline.predict(X.iloc[20:30]), atol=1e-10
        )

    # Index de panel gardé, quelle que soit la résolution des dates
    @pytest.mark.parametrize('unit', DATETIME_UNITS)
    def test_panel_index_is_kept_whatever_the_resolution(self, unit):
        # Panel dont les dates sont converties à la résolution testée
        pytest.importorskip('shap')
        X, y = make_panel()
        X, y = with_datetime_resolution(X, unit), with_datetime_resolution(y, unit)
        pipeline = encoded(LinearRegression()).fit(X, y)
        # Index de panel gardé, unité des dates gardée
        local = local_importance(pipeline, X, X.iloc[:10], aggregate_to='original')['shap']
        assert local.index.equals(X.index)
        assert datetime_units(local) == {('index', 1): unit}
        # Valeurs indépendantes de la résolution des dates
        reference = local_importance(pipeline, X.reset_index(drop=True), X.iloc[:10].reset_index(drop=True), aggregate_to='original')
        np.testing.assert_allclose(local.to_numpy(), reference['shap'].to_numpy(), atol=1e-12)

    # Blocs de classes aux colonnes d'origine
    def test_class_blocks_at_the_original_columns(self):
        # Classifieur binaire à étiquettes textuelles
        pytest.importorskip('shap')
        X, y = make_mixed()
        labels = np.where(y > 0, 'up', 'down')
        pipeline = encoded(LogisticRegression()).fit(X, labels)
        # Un bloc de colonnes par classe demandée, valeurs opposées pour les deux classes
        local = local_importance(pipeline, X.iloc[:4], X.iloc[10:30], aggregate_to='original', classes=['up', 'down'])['shap']
        assert local.columns.tolist() == [(label, name) for label in ('up', 'down') for name in ('a', 'cat', 'b')]
        np.testing.assert_allclose(local['up'].to_numpy(), -local['down'].to_numpy(), atol=1e-12)

    # LIME à l'entrée de l'estimateur final, puis remonté
    def test_lime_at_the_final_step_and_aggregated(self):
        # Pipeline linéaire, trois lignes expliquées
        pytest.importorskip('lime')
        X, y = make_mixed()
        pipeline = encoded(LinearRegression()).fit(X, y)
        calculator = LIMELocalCalculator(num_samples=200, random_state=0)
        # Poids à l'entrée de l'estimateur final, puis aux colonnes d'origine
        final = local_importance(pipeline, X.iloc[:3], X, methods=calculator)['lime']
        original = local_importance(pipeline, X.iloc[:3], X, methods=calculator, aggregate_to='original')['lime']
        # La colonne textuelle somme les poids de ses indicatrices
        assert final.columns.tolist() == FINAL_NAMES
        np.testing.assert_allclose(original['cat'], final[FINAL_NAMES[2:]].sum(axis=1))

    # Refus d'un appel sans fond
    def test_background_is_required(self):
        # Pipeline linéaire
        pytest.importorskip('lime')
        X, y = make_mixed()
        pipeline = encoded(LinearRegression()).fit(X, y)
        # Refus de LIME sans fond
        with pytest.raises(ValueError, match="'lime' needs background rows"):
            local_importance(pipeline, X.iloc[:2], None, methods='lime')
        # Refus de SHAP sans fond ni explication
        pytest.importorskip('shap')
        with pytest.raises(ValueError, match='SHAP needs background rows'):
            local_importance(pipeline, X.iloc[:2], None)


# Classe de tests de la réutilisation d'une explication
class TestExplanationReuse:
    """An explanation given to the importances is read without any call of the model."""

    # SHAP global et local lus dans une explication, sans appel du modèle
    def test_global_and_local_shap_without_model_call(self):
        # Pipeline dont l'estimateur final enregistre ses appels
        pytest.importorskip('shap')
        X, y = make_mixed()
        pipeline = encoded(RecordingEstimator(LinearRegression())).fit(X, y)
        # Explication calculée une fois, appels du modèle comptés
        explanation = shap_explanation(pipeline, X.iloc[:10], X.iloc[20:40])
        recorder = pipeline['model']
        calls = len(recorder.predict_X_)
        # Importances globale et locale lues dans l'explication
        global_shap = global_importance(pipeline, X.iloc[:10], methods='shap', explanation=explanation, aggregate_to='original')
        local_shap = local_importance(pipeline, X.iloc[:10], None, explanation=explanation)['shap']
        # Aucun nouvel appel du modèle
        assert len(recorder.predict_X_) == calls
        np.testing.assert_array_equal(local_shap.to_numpy(), explanation.values)
        # Référence calculée sur les mêmes lignes : même importance globale
        expected = local_importance(pipeline, X.iloc[:10], X.iloc[20:40], aggregate_to='original')['shap'].abs().mean()
        np.testing.assert_allclose(global_shap['shap'], expected.to_numpy(), atol=1e-12)

    # Refus d'une explication d'un autre niveau
    def test_explanation_of_another_level_is_refused(self):
        pytest.importorskip('shap')
        X, y = make_mixed()
        pipeline = encoded(LinearRegression()).fit(X, y)
        explanation = shap_explanation(pipeline, X.iloc[:5], X.iloc[20:30], aggregate_to='original')
        with pytest.raises(ValueError, match="step 'model' has|describes the features"):
            local_importance(pipeline, X.iloc[:5], None, explanation=explanation)


# Classe de tests de la shap.Explanation rendue
class TestShapExplanation:
    """``shap.Explanation`` at a level, aggregated or not."""

    # Explication remontée aux colonnes d'origine
    def test_aggregated_explanation(self):
        # Pipeline linéaire, lignes et fond distincts
        pytest.importorskip('shap')
        X, y = make_mixed()
        pipeline = encoded(LinearRegression()).fit(X, y)
        # Explication remontée aux colonnes d'origine
        explanation = shap_explanation(pipeline, X.iloc[:5], X.iloc[20:40], aggregate_to='original')
        # Valeurs de la forme close, valeur de base égale à la prédiction moyenne du fond
        assert explanation.feature_names == ['a', 'cat', 'b']
        np.testing.assert_allclose(
            explanation.values, linear_original_shap(pipeline, X.iloc[:5], X.iloc[20:40]).to_numpy(), atol=1e-10
        )
        np.testing.assert_allclose(explanation.base_values, pipeline.predict(X.iloc[20:40]).mean(), atol=1e-10)
        # Valeurs numériques gardées, colonne textuelle en NaN et lisible dans display_data
        np.testing.assert_array_equal(explanation.data[:, 0], X['a'].iloc[:5])
        assert np.isnan(explanation.data[:, 1]).all()
        assert list(explanation.display_data[:, 1]) == X['cat'].iloc[:5].tolist()

    # Explainer donné, et algorithme choisi
    def test_given_explainer_and_algorithm(self):
        # Fond encodé donné à un explainer construit à la main
        pytest.importorskip('shap')
        X, y = make_mixed()
        pipeline = encoded(LinearRegression()).fit(X, y)
        background = pipeline['encode'].transform(X.iloc[20:40])
        # Explainer de l'estimateur final, sur l'entrée encodée
        explainer = SHAPGlobalCalculator().build_explainer(pipeline['model'], background, feature_names=FINAL_NAMES)
        # Explication avec l'explainer donné, puis avec l'algorithme par permutation
        given = shap_explanation(pipeline, X.iloc[:5], None, explainer=explainer)
        computed = shap_explanation(pipeline, X.iloc[:5], X.iloc[20:40], algorithm='permutation', random_state=0)
        np.testing.assert_allclose(given.values, computed.values, atol=1e-8)

    # Colonne textuelle refusée au niveau d'origine
    def test_textual_column_is_refused_at_the_original_level(self):
        pytest.importorskip('shap')
        X, y = make_mixed()
        pipeline = encoded(LinearRegression()).fit(X, y)
        with pytest.raises(ValueError, match="'cat' is not numeric.*aggregate_to='original'"):
            shap_explanation(pipeline, X.iloc[:5], X.iloc[20:40], step='original')


# Explications LIME indexées comme X
def test_lime_explanations_are_indexed_like_X():
    pytest.importorskip('lime')
    X, y = make_panel()
    pipeline = encoded(LinearRegression()).fit(X, y)
    explanations = lime_explanations(pipeline, X.iloc[:2], X, random_state=0)
    assert explanations.index.equals(X.index[:2]) and explanations.dtype == object
    assert 1 in explanations.iloc[0].as_map()


# Filiation des colonnes rendue en Series
def test_feature_lineage():
    X, y = make_mixed()
    pipeline = encoded(LinearRegression()).fit(X, y)
    lineage = feature_lineage(pipeline)
    assert lineage.to_dict() == {'num__a': 'a', 'num__b': 'b', 'cat__cat_u': 'cat', 'cat__cat_v': 'cat', 'cat__cat_w': 'cat'}
    assert lineage.dtype == 'str' and lineage.name == 'original' and lineage.index.name == 'feature'
    assert feature_lineage(pipeline, aggregate_to='final').tolist() == FINAL_NAMES


# =============================================================================
# Explications après les étapes XY d'un XYPipeline
# =============================================================================
# Jeux testés : une série et un panel indexé par (entité, date)
XY_KINDS = ['series', 'panel']
# Agencements d'étapes XY testés : retrait des lignes sans cible, ou trimestre glissant puis retrait
XY_FLAVOURS = ['drop', 'rolling']


# Fonction de construction d'un XYPipeline entraîné sur une série ou un panel
def fitted_xy_pipeline(kind: str, flavour: str, impute: bool = True) -> Tuple[XYPipeline, pd.DataFrame, pd.Series]:
    """Fitted ``XYPipeline`` ending with a scaling and a ridge, and its ``(X, y)``.

    ``'drop'``: ``DropNaNTarget`` on a target with holes. ``'rolling'``: rolling quarter then ``DropNaNTarget``,
    with an imputation of the window edges (the last two dates of each entity) unless ``impute`` is False.
    """
    # Jeu à index de dates (série) ou à index (entité, date) (panel)
    X, y = build_adapter_series() if kind == 'series' else build_adapter_panel()
    # Cas d'une cible trouée : une ligne sur cinq sans cible, retirée avant l'estimateur
    if flavour == 'drop':
        steps = [('drop', DropNaNTarget())]
        y = y.where(np.arange(len(y)) % 5 != 1)
    # Cas du trimestre glissant : fenêtres incomplètes aux bords, imputées ou laissées en NaN
    else:
        steps = [('roll', RollingAggregator(window='Q')), ('drop', DropNaNTarget())]
        steps += [('fill', SimpleImputer())] if impute else []
    return XYPipeline(steps + [('scale', StandardScaler()), ('model', Ridge())]).fit(X, y), X, y


# Calculateur LIME sans discrétisation ni pénalité : poids exacts d'un modèle linéaire
def exact_lime() -> LIMELocalCalculator:
    """LIME calculator whose weights are exact for a linear model."""
    return LIMELocalCalculator(
        discretize_continuous=False, model_regressor=LinearRegression(), auto_detect_categorical=False,
        num_samples=300, random_state=0,
    )


# Classe de tests des explications après les étapes XY, sur une série et un panel
@pytest.mark.parametrize('flavour', XY_FLAVOURS)
@pytest.mark.parametrize('kind', XY_KINDS)
class TestAfterXYSteps:
    """SHAP and LIME explain the final estimator on the output of the XY steps, indexed like ``X``."""

    # SHAP exact et additif après les étapes XY, index de X gardé
    def test_shap_is_exact_and_additive(self, kind, flavour):
        pytest.importorskip('shap')
        pipeline, X, _ = fitted_xy_pipeline(kind, flavour)
        # Entrée de l'estimateur final, par la tranche qui transforme X seul
        Z = np.asarray(pipeline[:-1].transform(X))
        explanation = shap_explanation(pipeline, X, X, step='final')
        # Forme close d'un modèle linéaire : coefficient fois l'écart à la moyenne du fond
        np.testing.assert_allclose(explanation.values, pipeline[-1].coef_ * (Z - Z.mean(axis=0)), atol=1e-10)
        # Additivité : valeur de base plus somme des contributions, prédiction de l'estimateur final
        np.testing.assert_allclose(
            explanation.base_values + explanation.values.sum(axis=1), pipeline[-1].predict(Z), atol=1e-10
        )
        # Mêmes valeurs rendues par les importances locales, indexées comme X
        local = local_importance(pipeline, X, X, step='final')['shap']
        assert local.index.equals(X.index)
        assert local.columns.tolist() == ['x1', 'x2']
        np.testing.assert_allclose(local.to_numpy(), explanation.values, atol=1e-10)

    # SHAP remonté aux colonnes de X, additif jusqu'à la prédiction du pipeline
    def test_shap_aggregated_to_the_original_columns_adds_up_to_the_pipeline(self, kind, flavour):
        pytest.importorskip('shap')
        pipeline, X, _ = fitted_xy_pipeline(kind, flavour)
        explanation = shap_explanation(pipeline, X, X, step='final', aggregate_to='original')
        # Filiation identité : colonnes et valeurs de l'entrée de l'estimateur final
        assert explanation.feature_names == ['x1', 'x2']
        np.testing.assert_allclose(explanation.values, shap_explanation(pipeline, X, X, step='final').values)
        # Additivité à la prédiction du pipeline entier
        np.testing.assert_allclose(
            explanation.base_values + explanation.values.sum(axis=1), pipeline.predict(X), atol=1e-10
        )

    # Poids LIME exacts après les étapes XY, indexés comme X
    def test_lime_weights_are_exact_and_indexed_like_X(self, kind, flavour):
        pytest.importorskip('lime')
        pipeline, X, _ = fitted_xy_pipeline(kind, flavour)
        rows = X.iloc[:4]
        weights = local_importance(pipeline, rows, X, methods=exact_lime(), step='final')['lime']
        # Poids exacts d'un modèle linéaire : coefficient fois l'écart type du fond
        Z = np.asarray(pipeline[:-1].transform(X))
        np.testing.assert_allclose(weights.to_numpy(), np.tile(pipeline[-1].coef_ * Z.std(axis=0), (len(rows), 1)), atol=1e-8)
        assert weights.index.equals(rows.index)
        assert weights.columns.tolist() == ['x1', 'x2']


# Classe de tests des lignes de bord d'une fenêtre glissante
@pytest.mark.parametrize('kind', XY_KINDS)
class TestWindowEdges:
    """The rows of a rolling window cut by the edge of the data are NaN, and SHAP and LIME refuse them."""

    # Lignes à fenêtre incomplète refusées par SHAP et LIME sans imputation
    def test_rows_with_a_missing_window_are_refused_without_imputation(self, kind):
        pytest.importorskip('shap')
        pytest.importorskip('lime')
        pipeline, X, _ = fitted_xy_pipeline(kind, 'rolling', impute=False)
        # Rendu du trimestre glissant : lignes de bord en NaN, que la ridge finale n'accepte pas
        assert np.isnan(np.asarray(pipeline[:-1].transform(X))).any()
        with pytest.raises(ValueError, match='SHAP cannot explain rows with missing values.*Impute them in the pipeline'):
            shap_explanation(pipeline, X, X, step='final')
        with pytest.raises(ValueError, match='LIME cannot explain rows with missing values'):
            local_importance(pipeline, X, X, methods='lime', step='final')


# Classe de tests d'une colonne textuelle dans un XYPipeline
@pytest.mark.parametrize('kind', XY_KINDS)
class TestTextualColumnsInAnXYPipeline:
    """A textual column is refused at the original level, and explained through the encoded level."""

    # XYPipeline entraîné : retrait des lignes sans cible, encodage de la colonne textuelle, régression
    @staticmethod
    def fitted_pipeline(kind: str) -> Tuple[XYPipeline, pd.DataFrame]:
        X, y = make_mixed() if kind == 'series' else make_panel()
        encode = ColumnTransformer([('num', StandardScaler(), ['a', 'b']), ('cat', OneHotEncoder(), ['cat'])])
        pipeline = XYPipeline([('drop', DropNaNTarget()), ('encode', encode), ('model', LinearRegression())])
        # Cible trouée : une ligne sur cinq sans cible, retirée avant l'estimateur
        return pipeline.fit(X, y.where(np.arange(len(y)) % 5 != 1)), X

    # Colonne textuelle refusée au niveau d'origine par SHAP et LIME
    def test_refused_at_the_original_level(self, kind):
        # Pipeline entraîné, colonne textuelle en entrée
        pytest.importorskip('shap')
        pytest.importorskip('lime')
        pipeline, X = self.fitted_pipeline(kind)
        # SHAP refusé au niveau d'origine, avec le conseil du niveau encodé
        with pytest.raises(ValueError, match="'cat' is not numeric.*aggregate_to='original'"):
            shap_explanation(pipeline, X.iloc[:5], X, step='original')
        # LIME refusé au niveau d'origine
        with pytest.raises(ValueError, match="'cat' is not numeric"):
            local_importance(pipeline, X.iloc[:5], X, methods='lime', step='original')

    # Explication au niveau encodé, remontée aux colonnes d'origine, additive
    def test_explained_at_the_encoded_level_and_aggregated_to_the_original_columns(self, kind):
        pytest.importorskip('shap')
        pipeline, X = self.fitted_pipeline(kind)
        explanation = shap_explanation(pipeline, X, X, step='final', aggregate_to='original')
        assert explanation.feature_names == ['a', 'cat', 'b']
        # Additivité à la prédiction du pipeline entier, textuelle comprise
        np.testing.assert_allclose(
            explanation.base_values + explanation.values.sum(axis=1), pipeline.predict(X), atol=1e-10
        )
        # Index (entité, date) du panel gardé
        local = local_importance(pipeline, X, X, step='final', aggregate_to='original')['shap']
        assert local.index.equals(X.index)
        np.testing.assert_allclose(local.to_numpy(), explanation.values, atol=1e-10)
