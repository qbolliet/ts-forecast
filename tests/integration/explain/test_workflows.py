"""Workflow tests of the feature importance predictors of ``tsforecast.explain``.

The workflow rules of the adapter contract on a wrapped ridge (``cross_val_score`` with
``TSOutOfSampleSplit`` and ``PanelOutOfSampleSplit`` and a gap, ``GridSearchCV`` over a nested
parameter, ``XYPipeline`` with ``DropNaNTarget``, ``sklearn.pipeline.Pipeline``); importances of
each fold of ``cross_validate``; the predictor as last step of a ``Pipeline`` after a step returning
arrays; an ``XYPipeline`` wrapped by the predictor, its SHAP and LIME explanations after the XY steps
(``DropNaNTarget``, rolling window) on a series and a panel; ``GridSearchCV`` routing ``sample_weight`` to
the wrapped estimator.
"""
import numpy as np
import pytest
from sklearn import config_context
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import GridSearchCV, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from tests.support.adapter_cases import explain_ridge_case
from tests.support.adapter_contract import AdapterWorkflowContractTests, default_data, split_by_date
from tests.support.datasets import build_adapter_panel, build_adapter_series
from tsforecast.crossvals import PanelOutOfSampleSplit, TSOutOfSampleSplit
from tsforecast.explain import FeatureImportanceRegressor
from tsforecast.explain.importance import LIMELocalCalculator, PermutationImportanceCalculator
from tsforecast.xy import DropNaNTarget, RollingAggregator, XYPipeline

# Splitter de chaque jeu : trois plis de plusieurs dates de test, après un gap de deux dates
SPLITTERS = {
    'series': TSOutOfSampleSplit(n_splits=3, test_size=6, gap=2),
    'panel': PanelOutOfSampleSplit(n_splits=3, test_size=4, gap=2),
}


# Calculateur par permutation des tests : un seul processus, graine fixe
def permutation() -> PermutationImportanceCalculator:
    """Permutation importance calculator run in the current process."""
    return PermutationImportanceCalculator(n_repeats=5, random_state=0, n_jobs=1)


# Classe des règles de flux du contrat des adapters, prédicteur autour d'une ridge
class TestExplainedRidgeWorkflow(AdapterWorkflowContractTests):
    """Workflow rules of the adapter contract, the predictor wrapping a ridge regression."""

    case = explain_ridge_case()


# Importances de chaque pli de cross_validate, sur les lignes de test
@pytest.mark.parametrize('kind', list(SPLITTERS))
def test_importances_of_each_fold_of_cross_validate(kind):
    """Each fitted fold of ``cross_validate`` explains its own test rows."""
    X, y = default_data(kind)
    explained = FeatureImportanceRegressor(Ridge(), global_importance_methods=permutation())
    result = cross_validate(
        explained, X, y, cv=SPLITTERS[kind], return_estimator=True, return_indices=True, error_score='raise'
    )
    assert len(result['estimator']) == 3
    # Parcours des plis : importances sur les lignes de test de chacun, x1 dominante (y = 2·x1 − x2)
    for fitted, test in zip(result['estimator'], result['indices']['test']):
        importances = fitted.get_global_importance(X.iloc[test], y.iloc[test])['permutation']
        assert importances.index.tolist() == ['x1', 'x2']
        assert importances['x1'] > importances['x2']


# Prédicteur en dernière étape d'un pipeline, après une étape qui rend des tableaux
def test_last_step_of_a_pipeline_after_an_array_step():
    """After a step returning arrays, the predictor fits and names the columns ``x0, x1``."""
    X, y = build_adapter_series()
    X_train, y_train, X_test, y_test = split_by_date(X, y, n_test=12)
    explained = FeatureImportanceRegressor(Ridge(), global_importance_methods=permutation())
    pipeline = Pipeline([('scale', StandardScaler()), ('explained', explained)]).fit(X_train, y_train)
    # Mêmes prédictions que les étapes enchaînées à la main
    scaler = StandardScaler().fit(X_train)
    expected = Ridge().fit(scaler.transform(X_train), y_train).predict(scaler.transform(X_test))
    np.testing.assert_allclose(pipeline.predict(X_test), expected)
    # Méta-estimateur entraîné sur un tableau : noms positionnels
    fitted = pipeline[-1]
    assert fitted.n_features_in_ == 2 and not hasattr(fitted, 'feature_names_in_')
    importances = fitted.get_global_importance(pipeline[:-1].transform(X_test), y_test)['permutation']
    assert importances.index.tolist() == ['x0', 'x1']
    assert importances['x0'] > importances['x1']


# XYPipeline enveloppé, expliqué à toute étape
def test_wrapped_xy_pipeline():
    """A wrapped ``XYPipeline`` fits on the rows with a target and is explained at any step."""
    X, y = build_adapter_panel()
    y_holes = y.where(np.arange(len(y)) % 5 != 1)
    pipeline = XYPipeline([('drop', DropNaNTarget()), ('scale', StandardScaler()), ('model', Ridge())])
    explained = FeatureImportanceRegressor(pipeline, global_importance_methods=permutation()).fit(X, y_holes)
    np.testing.assert_allclose(explained.predict(X), clone(pipeline).fit(X, y_holes).predict(X))
    # Entrée de la ridge (noms donnés par la tranche) puis colonnes d'origine à travers tout le pipeline
    for step in ('final', 'drop', 'original'):
        importances = explained.get_global_importance(X, y, step=step)['permutation']
        assert importances.index.tolist() == ['x1', 'x2']
        assert importances['x1'] > importances['x2']


# GridSearchCV qui route sample_weight vers l'estimateur enveloppé
def test_grid_search_routes_sample_weight():
    """With metadata routing, ``GridSearchCV`` gives the weights to the fit of the wrapped estimator."""
    # Poids croissants des lignes
    X, y = build_adapter_series()
    weights = np.linspace(0.1, 2.0, len(X))
    # Routage actif : la ridge demande les poids au fit et au score
    with config_context(enable_metadata_routing=True):
        ridge = Ridge().set_fit_request(sample_weight=True).set_score_request(sample_weight=True)
        # Recherche sur le paramètre imbriqué de la ridge, poids routés
        search = GridSearchCV(
            FeatureImportanceRegressor(ridge),
            {'estimator__alpha': [0.01, 100.0]},
            cv=TSOutOfSampleSplit(n_splits=3, test_size=4),
            error_score='raise',
        ).fit(X, y, sample_weight=weights)
    # Estimateur réentraîné avec les poids sur toutes les lignes
    best_alpha = search.best_params_['estimator__alpha']
    expected = Ridge(alpha=best_alpha).fit(X, y, sample_weight=weights)
    np.testing.assert_allclose(search.best_estimator_.estimator_.coef_, expected.coef_)


# Jeux testés : une série et un panel indexé par (entité, date)
XY_KINDS = ['series', 'panel']
# Agencements d'étapes XY testés : retrait des lignes sans cible, ou trimestre glissant puis retrait
XY_FLAVOURS = ['drop', 'rolling']


# Fonction de construction d'un XYPipeline non entraîné et de son jeu
def xy_case(kind: str, flavour: str) -> tuple:
    """Unfitted ``XYPipeline`` ending with a scaling and a ridge, and its ``(X, y)``.

    ``'drop'``: ``DropNaNTarget`` on a target with holes. ``'rolling'``: rolling quarter, ``DropNaNTarget`` and
    an imputation of the window edges (the last two dates of each entity).
    """
    # Jeu à index de dates (série) ou à index (entité, date) (panel)
    X, y = build_adapter_series() if kind == 'series' else build_adapter_panel()
    # Cas d'une cible trouée : une ligne sur cinq sans cible, retirée avant l'estimateur
    if flavour == 'drop':
        steps = [('drop', DropNaNTarget())]
        y = y.where(np.arange(len(y)) % 5 != 1)
    # Cas du trimestre glissant : fenêtres incomplètes aux bords, imputées avant l'estimateur
    else:
        steps = [('roll', RollingAggregator(window='Q')), ('drop', DropNaNTarget()), ('fill', SimpleImputer())]
    return XYPipeline(steps + [('scale', StandardScaler()), ('model', Ridge())]), X, y


# XYPipeline enveloppé : SHAP et LIME après les étapes XY, sur une série et un panel
@pytest.mark.parametrize('flavour', XY_FLAVOURS)
@pytest.mark.parametrize('kind', XY_KINDS)
def test_wrapped_xy_pipeline_is_explained_after_the_xy_steps(kind, flavour):
    """SHAP and LIME explain the final estimator of a wrapped ``XYPipeline``, rows and index of ``X`` kept."""
    pytest.importorskip('shap')
    pytest.importorskip('lime')
    pipeline, X, y = xy_case(kind, flavour)
    # LIME sans discrétisation ni pénalité : poids exacts d'un modèle linéaire
    lime = LIMELocalCalculator(
        discretize_continuous=False, model_regressor=LinearRegression(), auto_detect_categorical=False,
        num_samples=300, random_state=0,
    )
    # Fond : toutes les lignes, dans l'ordre de X, pour que les fenêtres glissantes restent complètes
    explained = FeatureImportanceRegressor(
        pipeline, local_importance_methods=['shap', lime], n_background=len(X), random_state=0
    ).fit(X, y)
    assert explained.background_.index.equals(X.index)
    local = explained.get_local_importance(X, step='final')
    # Une table par méthode, indexée comme X (entité, date pour un panel)
    assert list(local) == ['shap', 'lime']
    for frame in local.values():
        assert frame.index.equals(X.index)
        assert frame.columns.tolist() == ['x1', 'x2']
    # SHAP additif : valeur de base plus contributions, prédiction du modèle enveloppé
    explanation = explained.get_shap_explanation(X, step='final')
    np.testing.assert_allclose(
        explanation.base_values + explanation.values.sum(axis=1), explained.predict(X), atol=1e-10
    )
    np.testing.assert_allclose(local['shap'].to_numpy(), explanation.values, atol=1e-10)
    # LIME exact : coefficient de la ridge fois l'écart type de l'entrée de l'estimateur final
    Z = np.asarray(explained.estimator_[:-1].transform(X))
    np.testing.assert_allclose(
        local['lime'].to_numpy(), np.tile(explained.estimator_[-1].coef_ * Z.std(axis=0), (len(X), 1)), atol=1e-8
    )
    # Remontée vers les colonnes de X : filiation identité, mêmes valeurs
    original = explained.get_local_importance(X, step='final', aggregate_to='original')
    np.testing.assert_allclose(original['shap'].to_numpy(), local['shap'].to_numpy(), atol=1e-10)


# Fond tiré : fenêtres glissantes coupées par les lignes absentes
def test_sampled_background_cuts_the_rolling_windows():
    """A background sample leaves holes in the grid, so its rolling windows are incomplete (NaN)."""
    pipeline, X, y = xy_case('series', 'rolling')
    # Part des lignes à fenêtre incomplète après le trimestre glissant, pour un fond tiré et un fond complet
    shares = {}
    for n_background in (12, len(X)):
        explained = FeatureImportanceRegressor(pipeline, n_background=n_background, random_state=0).fit(X, y)
        rolled = explained.estimator_[:1].transform(explained.background_)
        shares[n_background] = float(rolled.isna().any(axis=1).mean())
    # Fond complet : seules les deux dernières dates ; fond tiré : la plupart des lignes
    assert shares[len(X)] == pytest.approx(2 / len(X))
    assert shares[12] > 0.5
