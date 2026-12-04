"""Feature importance predictors of ``tsforecast.explain`` wrapping a forecasting adapter.

A ``DartsAdapter`` in row mode (``LinearRegressionModel`` on the covariates of each date) wrapped
by ``FeatureImportanceRegressor``: permutation importances on a series and a panel, cross-validation
through the wrapper, and the SHAP and LIME importances, expected to be refused with a message
pointing to the permutation (marked as expected failures while nothing refuses them).
"""
import numpy as np
import pytest

pytest.importorskip('darts')

from darts.models import LinearRegressionModel  # noqa: E402
from sklearn.model_selection import cross_val_score  # noqa: E402

from tests.support.adapter_contract import default_data, default_splitter  # noqa: E402
from tsforecast.adapters import DartsAdapter  # noqa: E402
from tsforecast.explain import FeatureImportanceRegressor  # noqa: E402
from tsforecast.explain.importance import PermutationImportanceCalculator  # noqa: E402

# Raison des échecs attendus de SHAP et LIME sur un adapter
_INDEX_REQUIRED = (
    'SHAP does not recognise the adapter as a model it can call. LIME calls it on arrays without '
    'the date index it requires and keeps the refusal as an error entry. Nothing refuses them beforehand.'
)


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
    assert list(importances) == ['x1', 'x2']
    assert importances['x1'] > importances['x2'] > 0


def test_cross_validation_through_the_wrapper():
    """``cross_val_score`` with a panel splitter scores the wrapped adapter like the adapter alone."""
    X, y = default_data('panel')
    splitter = default_splitter('panel')
    scores = cross_val_score(explained_adapter(), X, y, cv=splitter, error_score='raise')
    adapter = DartsAdapter(LinearRegressionModel(lags_future_covariates=[0]))
    np.testing.assert_allclose(scores, cross_val_score(adapter, X, y, cv=splitter, error_score='raise'))


@pytest.mark.xfail(strict=True, reason=_INDEX_REQUIRED)
def test_global_shap_is_refused_on_an_adapter():
    pytest.importorskip('shap')
    X, y = default_data('series')
    explained = explained_adapter(global_importance_methods='shap').fit(X, y)
    with pytest.raises(ValueError, match='permutation'):
        explained.get_global_importance(X, y)


@pytest.mark.xfail(strict=True, reason=_INDEX_REQUIRED)
@pytest.mark.parametrize('method', ['shap', 'lime'])
def test_local_importance_is_refused_on_an_adapter(method):
    pytest.importorskip(method)
    X, y = default_data('series')
    explained = explained_adapter(local_importance_methods=method, n_background=10, random_state=0).fit(X, y)
    with pytest.raises(ValueError, match='permutation'):
        explained.get_local_importance(X.iloc[:2])
