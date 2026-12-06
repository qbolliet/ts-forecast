"""Feature importance predictors of ``tsforecast.explain`` wrapping a forecasting adapter.

A ``DartsAdapter`` in row mode (``LinearRegressionModel`` on the covariates of each date) wrapped
by ``FeatureImportanceRegressor``: permutation importances on a series and a panel, cross-validation
through the wrapper; the SHAP and LIME importances refused before any computation, with a message
pointing to the permutation, on this adapter and on an ``OnlineAggregator`` combining forecasts.
"""
import numpy as np
import pandas as pd
import pytest

pytest.importorskip('darts')

from darts.models import LinearRegressionModel  # noqa: E402
from sklearn.model_selection import cross_val_score  # noqa: E402

from tests.support.adapter_contract import default_data, default_splitter  # noqa: E402
from tsforecast.adapters import DartsAdapter  # noqa: E402
from tsforecast.ensemble import OnlineAggregator  # noqa: E402
from tsforecast.explain import FeatureImportanceRegressor  # noqa: E402
from tsforecast.explain.importance import PermutationImportanceCalculator  # noqa: E402

# Message de refus de SHAP et LIME : prédiction sans index de dates, permutation proposée
_REFUSAL = "calls the prediction of {model} on arrays of synthetic rows, without the index of X.*'permutation'"


# Fabrique de l'adapter darts en mode ligne à ligne, enveloppé par le prédicteur
def explained_adapter(**params) -> FeatureImportanceRegressor:
    """``FeatureImportanceRegressor`` around a row-wise ``DartsAdapter``."""
    adapter = DartsAdapter(LinearRegressionModel(lags_future_covariates=[0]))
    return FeatureImportanceRegressor(adapter, **params)


@pytest.mark.parametrize('kind', ['series', 'panel'])
def test_permutation_importance_of_an_adapter(kind):
    """Permuting the columns of the indexed ``DataFrame`` ranks ``x1`` first (``y = 2·x1 − x2``)."""
    X, y = default_data(kind)
    calculator = PermutationImportanceCalculator(n_repeats=5, random_state=0, n_jobs=1)
    explained = explained_adapter(global_importance_methods=calculator).fit(X, y)
    assert explained.estimator_.mode_ == 'row'
    importances = explained.get_global_importance(X, y)
    assert importances.index.tolist() == ['x1', 'x2']
    assert importances.loc['x1', 'permutation'] > importances.loc['x2', 'permutation'] > 0


def test_cross_validation_through_the_wrapper():
    """``cross_val_score`` with a panel splitter scores the wrapped adapter like the adapter alone."""
    X, y = default_data('panel')
    splitter = default_splitter('panel')
    scores = cross_val_score(explained_adapter(), X, y, cv=splitter, error_score='raise')
    adapter = DartsAdapter(LinearRegressionModel(lags_future_covariates=[0]))
    np.testing.assert_allclose(scores, cross_val_score(adapter, X, y, cv=splitter, error_score='raise'))


def test_global_shap_is_refused_on_an_adapter():
    pytest.importorskip('shap')
    X, y = default_data('series')
    explained = explained_adapter(global_importance_methods='shap').fit(X, y)
    with pytest.raises(ValueError, match=_REFUSAL.format(model='DartsAdapter')) as error:
        explained.get_global_importance(X, y)
    # Erreur d'origine de l'adapter chaînée au refus
    assert error.value.__cause__ is not None


@pytest.mark.parametrize('method, name', [('shap', 'SHAP'), ('lime', 'LIME')])
def test_local_importance_is_refused_on_an_adapter(method, name):
    pytest.importorskip(method)
    X, y = default_data('series')
    explained = explained_adapter(local_importance_methods=method, n_background=10, random_state=0).fit(X, y)
    with pytest.raises(ValueError, match=f"{name} " + _REFUSAL.format(model='DartsAdapter')):
        explained.get_local_importance(X.iloc[:2])


def test_shap_is_refused_on_an_online_aggregator():
    """Expert forecasts aggregated by date: SHAP refused, permutation computed on the indexed frame."""
    pytest.importorskip('shap')
    X, y = default_data('panel')
    forecasts = pd.DataFrame({'close': y + 0.1, 'far': 2.0 * X['x1']}, index=X.index)
    explained = FeatureImportanceRegressor(
        OnlineAggregator('passthrough'),
        global_importance_methods=PermutationImportanceCalculator(n_repeats=3, random_state=0, n_jobs=1),
        local_importance_methods='shap',
        n_background=5,
        random_state=0,
    ).fit(forecasts, y)
    with pytest.raises(ValueError, match=_REFUSAL.format(model='OnlineAggregator')):
        explained.get_local_importance(forecasts.iloc[:2])
    importances = explained.get_global_importance(forecasts, y)
    assert importances['permutation'].idxmax() == 'close'
