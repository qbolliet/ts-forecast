"""Feature importance predictors of ``tsforecast.explain`` wrapping forecasting adapters and aggregators.

A row-wise ``DartsAdapter`` (``LinearRegressionModel`` on the covariates of each date) wrapped by
``FeatureImportanceRegressor``: permutation importances on a series and a panel, cross-validation
through the wrapper, SHAP values equal to those of the equivalent scikit-learn regression and LIME
weights, both indexed by ``(entity, date)``. An ``OnlineAggregator`` explained row by row at the
weights of each entity (passthrough: weight times the gap to the background mean; meta mode: the
weighted sum of the coefficients of its linear experts). The refusals before any computation, with a
message pointing to the permutation: an extrapolating darts model, a local reference adapter, and an
aggregator whose expert needs the dates without declaring ``predict_rowwise``.
"""
import numpy as np
import pandas as pd
import pytest

pytest.importorskip('darts')

from darts.models import LinearRegressionModel  # noqa: E402
from sklearn.linear_model import LinearRegression, Ridge  # noqa: E402
from sklearn.model_selection import cross_val_score  # noqa: E402

from tests.support.adapter_contract import default_data, default_splitter  # noqa: E402
from tests.support.estimators import LastValueAdapter  # noqa: E402
from tsforecast.adapters import DartsAdapter  # noqa: E402
from tsforecast.ensemble import OnlineAggregator  # noqa: E402
from tsforecast.explain import FeatureImportanceRegressor, local_importance, shap_explanation  # noqa: E402
from tsforecast.explain.importance import LIMELocalCalculator, PermutationImportanceCalculator  # noqa: E402

# Message de refus d'un modèle qui exige l'index sans déclarer predict_rowwise
_REFUSAL = "calls the prediction of {model} on arrays of synthetic rows, without the index of X.*predict_rowwise.*'permutation'"


# Fabrique de l'adapter darts en mode ligne à ligne, enveloppé par le prédicteur
def explained_adapter(**params) -> FeatureImportanceRegressor:
    """``FeatureImportanceRegressor`` around a row-wise ``DartsAdapter``."""
    adapter = DartsAdapter(LinearRegressionModel(lags_future_covariates=[0]))
    return FeatureImportanceRegressor(adapter, **params)


# Fonction de construction des prévisions de deux experts sur le panel de la batterie
def expert_forecasts():
    """``(forecasts, y)``: ``close`` (target plus 0.1) and ``far`` (twice ``x1``) on the panel."""
    X, y = default_data('panel')
    return pd.DataFrame({'close': y + 0.1, 'far': 2.0 * X['x1']}, index=X.index), y


# Permutation d'un adapter, sur une série et sur un panel
@pytest.mark.parametrize('kind', ['series', 'panel'])
def test_permutation_importance_of_an_adapter(kind):
    """Permuting the columns of the indexed ``DataFrame`` ranks ``x1`` first (``y = 2·x1 − x2``)."""
    # Adapter en mode ligne à ligne, importance par permutation
    X, y = default_data(kind)
    calculator = PermutationImportanceCalculator(n_repeats=5, random_state=0, n_jobs=1)
    explained = explained_adapter(global_importance_methods=calculator).fit(X, y)
    # Variable x1 en tête, toutes deux d'importance positive
    assert explained.estimator_.mode_ == 'row'
    importances = explained.get_global_importance(X, y)
    assert importances.index.tolist() == ['x1', 'x2']
    assert importances.loc['x1', 'permutation'] > importances.loc['x2', 'permutation'] > 0


# Validation croisée à travers l'enveloppe, scores de l'adapter seul
def test_cross_validation_through_the_wrapper():
    """``cross_val_score`` with a panel splitter scores the wrapped adapter like the adapter alone."""
    X, y = default_data('panel')
    splitter = default_splitter('panel')
    scores = cross_val_score(explained_adapter(), X, y, cv=splitter, error_score='raise')
    adapter = DartsAdapter(LinearRegressionModel(lags_future_covariates=[0]))
    np.testing.assert_allclose(scores, cross_val_score(adapter, X, y, cv=splitter, error_score='raise'))


# SHAP d'un adapter ligne à ligne, égal à celui de la régression sklearn
@pytest.mark.parametrize('kind', ['series', 'panel'])
def test_shap_of_a_row_wise_adapter_equals_the_sklearn_regression(kind):
    """SHAP values of the darts adapter equal those of the linear regression it is: ``β · (x − mean)``."""
    # Adapter en mode ligne à ligne, SHAP local
    pytest.importorskip('shap')
    X, y = default_data(kind)
    explained = explained_adapter(
        global_importance_methods='shap', local_importance_methods='shap', n_background=20, random_state=0
    ).fit(X, y)
    # Six dernières lignes, valeurs attendues : coefficient fois écart à la moyenne du fond
    rows = X.iloc[-6:]
    local = explained.get_local_importance(rows)['shap']
    background = explained.background_
    coefficients = LinearRegression().fit(X.to_numpy(), y.to_numpy()).coef_
    expected = coefficients * (rows.to_numpy() - background.to_numpy().mean(axis=0))
    np.testing.assert_allclose(local.to_numpy(), expected, atol=1e-8)
    assert local.index.equals(rows.index)
    # Importance globale : moyenne des valeurs absolues, x1 en tête
    importances = explained.get_global_importance(rows)
    np.testing.assert_allclose(importances['shap'].to_numpy(), np.abs(expected).mean(axis=0), atol=1e-8)


# LIME d'un adapter ligne à ligne, poids exacts
def test_lime_of_a_row_wise_adapter():
    """Exact LIME weights of the darts adapter on a panel: ``β`` times the deviation of the background."""
    pytest.importorskip('lime')
    X, y = default_data('panel')
    # LIME sans discrétisation ni pénalité : poids exacts d'un modèle linéaire
    calculator = LIMELocalCalculator(
        discretize_continuous=False, model_regressor=LinearRegression(), auto_detect_categorical=False,
        num_samples=300, random_state=0,
    )
    explained = explained_adapter(local_importance_methods=calculator, n_background=30, random_state=0).fit(X, y)
    # Poids attendus : coefficient fois écart type du fond
    rows = X.iloc[[0, 40, 80]]
    weights = explained.get_local_importance(rows)['lime']
    assert weights.index.equals(rows.index)
    coefficients = LinearRegression().fit(X.to_numpy(), y.to_numpy()).coef_
    expected = coefficients * explained.background_.to_numpy().std(axis=0)
    np.testing.assert_allclose(weights.to_numpy(), np.tile(expected, (3, 1)), atol=1e-8)


# SHAP d'un agrégateur de prévisions d'experts
@pytest.mark.parametrize('pooling', ['global', 'per_entity'])
def test_shap_of_an_online_aggregator_of_expert_forecasts(pooling):
    """Passthrough: SHAP value of an expert = weight of the entity times the gap to the background mean."""
    # Agrégateur de deux experts en mode passthrough
    pytest.importorskip('shap')
    forecasts, y = expert_forecasts()
    explained = FeatureImportanceRegressor(
        OnlineAggregator('passthrough', pooling=pooling),
        global_importance_methods='shap',
        local_importance_methods='shap',
        n_background=10,
        random_state=0,
    ).fit(forecasts, y)
    # Trois lignes expliquées
    model = explained.estimator_
    rows = forecasts.iloc[[0, 40, 80]]
    explanation = explained.get_shap_explanation(rows)
    # Poids de l'entité de chaque ligne (globaux pour une agrégation commune)
    entities = rows.index.get_level_values('entity')
    weights = model.entity_weights_.loc[entities].to_numpy() if pooling == 'per_entity' else model.weights_.to_numpy()
    background = explained.background_.to_numpy()
    np.testing.assert_allclose(explanation.values, weights * (rows.to_numpy() - background.mean(axis=0)), atol=1e-10)
    np.testing.assert_allclose(explanation.base_values, (weights * background.mean(axis=0)).sum(axis=-1), atol=1e-10)
    np.testing.assert_allclose(explanation.base_values + explanation.values.sum(axis=1), model.predict(rows), atol=1e-10)
    # Explication réutilisée par les importances locales
    local = explained.get_local_importance(rows, explanation=explanation)['shap']
    assert local.index.equals(rows.index)
    if pooling == 'per_entity':
        # Une valeur de base par entité
        assert len(np.unique(explanation.base_values.round(10))) == 3


# SHAP d'un agrégateur d'experts linéaires, en mode méta
def test_shap_of_an_online_aggregator_of_linear_experts():
    """Meta mode: SHAP value of a covariate = Σ_k w_k · β_kj · (x_j − mean), the experts being linear."""
    pytest.importorskip('shap')
    X, y = default_data('panel')
    model = OnlineAggregator([('linear', LinearRegression()), ('ridge', Ridge(alpha=50.0))], cv=2).fit(X, y)
    background, rows = X.iloc[::5], X.iloc[[3, 50, 100]]
    explanation = shap_explanation(model, rows, background)
    # Coefficient de la prévision agrégée : somme pondérée des coefficients des experts
    coefficients = sum(weight * expert.coef_ for weight, expert in zip(model.weights_.to_numpy(), model.experts_))
    expected = coefficients * (rows.to_numpy() - background.to_numpy().mean(axis=0))
    np.testing.assert_allclose(explanation.values, expected, atol=1e-8)
    lime = local_importance(model, rows, background, methods='lime', random_state=0)['lime']
    assert lime.index.equals(rows.index)


# Refus d'un modèle darts qui extrapole un historique
def test_extrapolating_darts_model_is_refused():
    """A darts model on lagged covariates extrapolates the history: SHAP refused, permutation pointed to."""
    # Modèle darts qui lit des covariables décalées : mode global
    pytest.importorskip('shap')
    X, y = default_data('series')
    explained = FeatureImportanceRegressor(
        DartsAdapter(LinearRegressionModel(lags_future_covariates=[-1, 0])),
        global_importance_methods='shap',
        n_background=10,
        random_state=0,
    ).fit(X, y)
    assert explained.estimator_.mode_ == 'global'
    # Refus avant tout calcul, avec le conseil de la permutation
    with pytest.raises(ValueError, match=_REFUSAL.format(model='DartsAdapter')) as error:
        explained.get_global_importance(X.iloc[-3:])
    # Erreur d'origine de l'adapter chaînée au refus
    assert error.value.__cause__ is not None


# Refus d'un adapter local
@pytest.mark.parametrize('method, name', [('shap', 'SHAP'), ('lime', 'LIME')])
def test_local_adapter_is_refused(method, name):
    """The local reference adapter extrapolates the last value of each entity: refused before any computation."""
    # Adapter local, qui extrapole l'historique de chaque entité
    pytest.importorskip(method)
    X, y = default_data('series')
    explained = FeatureImportanceRegressor(
        LastValueAdapter(drift=1.0), local_importance_methods=method, n_background=10, random_state=0
    ).fit(X, y)
    # Refus avant tout calcul, avec le conseil de la permutation
    with pytest.raises(ValueError, match=f"{name} " + _REFUSAL.format(model='LastValueAdapter')):
        explained.get_local_importance(X.iloc[:2])


# Refus d'un agrégateur dont l'expert lit les dates
def test_aggregator_of_an_expert_needing_the_dates_is_refused():
    """An expert reading the dates without ``predict_rowwise`` makes the aggregator fail at the trial call."""
    pytest.importorskip('shap')
    X, y = default_data('series')
    model = OnlineAggregator([('last', LastValueAdapter(drift=1.0)), ('linear', LinearRegression())], cv=2).fit(X, y)
    with pytest.raises(ValueError, match="SHAP calls predict_rowwise of OnlineAggregator.*'permutation'"):
        shap_explanation(model, X.iloc[-2:], X.iloc[::4])
