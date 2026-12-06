"""Workflow tests of the feature importance predictors of ``tsforecast.explain``.

The workflow rules of the adapter contract on a wrapped ridge (``cross_val_score`` with
``TSOutOfSampleSplit`` and ``PanelOutOfSampleSplit`` and a gap, ``GridSearchCV`` over a nested
parameter, ``XYPipeline`` with ``DropNaNTarget``, ``sklearn.pipeline.Pipeline``); importances of
each fold of ``cross_validate``; the predictor as last step of a ``Pipeline`` after a step returning
arrays; an ``XYPipeline`` wrapped by the predictor; ``GridSearchCV`` routing ``sample_weight`` to the
wrapped estimator.
"""
import numpy as np
import pytest
from sklearn import config_context
from sklearn.base import clone
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from tests.support.adapter_cases import explain_ridge_case
from tests.support.adapter_contract import AdapterWorkflowContractTests, default_data, split_by_date
from tests.support.datasets import build_adapter_panel, build_adapter_series
from tsforecast.crossvals import PanelOutOfSampleSplit, TSOutOfSampleSplit
from tsforecast.explain import FeatureImportanceRegressor
from tsforecast.explain.importance import PermutationImportanceCalculator
from tsforecast.xy import DropNaNTarget, XYPipeline

# Splitter de chaque jeu : trois plis de plusieurs dates de test, après un gap de deux dates
SPLITTERS = {
    'series': TSOutOfSampleSplit(n_splits=3, test_size=6, gap=2),
    'panel': PanelOutOfSampleSplit(n_splits=3, test_size=4, gap=2),
}


# Calculateur par permutation des tests : un seul processus, graine fixe
def permutation() -> PermutationImportanceCalculator:
    """Permutation importance calculator run in the current process."""
    return PermutationImportanceCalculator(n_repeats=5, random_state=0, n_jobs=1)


class TestExplainedRidgeWorkflow(AdapterWorkflowContractTests):
    """Workflow rules of the adapter contract, the predictor wrapping a ridge regression."""

    case = explain_ridge_case()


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


def test_grid_search_routes_sample_weight():
    """With metadata routing, ``GridSearchCV`` gives the weights to the fit of the wrapped estimator."""
    X, y = build_adapter_series()
    weights = np.linspace(0.1, 2.0, len(X))
    with config_context(enable_metadata_routing=True):
        ridge = Ridge().set_fit_request(sample_weight=True).set_score_request(sample_weight=True)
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
