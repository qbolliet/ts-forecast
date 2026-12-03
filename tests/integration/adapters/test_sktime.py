"""Workflow tests of ``SktimeAdapter``: the integration rules of the adapter contract.

``cross_val_score`` with ``tsforecast`` splitters and a gap (series, balanced and
unbalanced panels), ``GridSearchCV`` over a nested forecaster parameter,
``XYPipeline`` with ``DropNaNTarget``, with ``MaskUnpublishedTarget`` and a
splitter without gap, and ``sklearn.pipeline.Pipeline``, for a forecaster
ignoring ``X`` (``NaiveForecaster``) and a row-wise one (``YfromX``). ``SARIMAX``,
which needs ``X`` on every date up to the forecast, is validated through the gap
with the targets of the gap hidden, fold by fold against sktime used natively.
"""
import numpy as np
import pytest

pytest.importorskip('sktime')
pytest.importorskip('statsmodels')

from sklearn.model_selection import cross_val_score  # noqa: E402
from sktime.forecasting.base import ForecastingHorizon  # noqa: E402
from sktime.forecasting.sarimax import SARIMAX  # noqa: E402

from tests.support.adapter_cases import sktime_naive_case, sktime_yfromx_case  # noqa: E402
from tests.support.adapter_contract import AdapterWorkflowContractTests  # noqa: E402
from tests.support.datasets import build_adapter_series  # noqa: E402
from tsforecast.adapters import SktimeAdapter  # noqa: E402
from tsforecast.crossvals import TSOutOfSampleSplit  # noqa: E402
from tsforecast.xy import MaskUnpublishedTarget, XYPipeline  # noqa: E402

# Écart entre l'entraînement et le test : dates de cible non publiées
GAP = 2


class TestSktimeNaiveWorkflow(AdapterWorkflowContractTests):
    """Workflow contract of ``SktimeAdapter(NaiveForecaster())``."""

    case = sktime_naive_case()


class TestSktimeYfromXWorkflow(AdapterWorkflowContractTests):
    """Workflow contract of ``SktimeAdapter(YfromX(LinearRegression()))``."""

    case = sktime_yfromx_case()


class TestSarimaxThroughTheGap:
    """``SARIMAX`` reads ``X`` on the gap once its rows stay in training with their target hidden."""

    @staticmethod
    def masked_sarimax() -> XYPipeline:
        """Mask of the targets of the gap, then ``SARIMAX`` reading ``X``."""
        return XYPipeline([('mask', MaskUnpublishedTarget(gap=GAP)), ('model', SktimeAdapter(SARIMAX(order=(1, 0, 0))))])

    @pytest.mark.filterwarnings('ignore')
    def test_folds_equal_sktime_given_the_covariates_of_the_gap(self):
        X, y = build_adapter_series()
        cv = TSOutOfSampleSplit(n_splits=3, test_size=3)
        # Parcours des plis sans gap : SARIMAX natif ajusté avant le gap, X du gap et du test fournis
        for train, test in cv.split(X):
            predictions = self.masked_sarimax().fit(X.iloc[train], y.iloc[train]).predict(X.iloc[test])
            fit_rows, future = train[:-GAP], np.r_[train[-GAP:], test]
            native = SARIMAX(order=(1, 0, 0)).fit(y.iloc[fit_rows].to_frame().asfreq('MS'), X=X.iloc[fit_rows].asfreq('MS'))
            fh = ForecastingHorizon(list(range(1, len(future) + 1)), is_relative=True, freq='MS')
            expected = native.predict(fh=fh, X=X.iloc[future].asfreq('MS')).to_numpy()[GAP:, 0]
            np.testing.assert_allclose(predictions, expected, rtol=1e-7)

    @pytest.mark.filterwarnings('ignore')
    def test_cross_val_score(self):
        X, y = build_adapter_series()
        scores = cross_val_score(self.masked_sarimax(), X, y, cv=TSOutOfSampleSplit(n_splits=3, test_size=3),
                                 error_score='raise')
        assert np.isfinite(scores).all()
        # Sans masque, avec le gap du splitter : X manque sur le gap
        with pytest.raises(ValueError, match='MaskUnpublishedTarget'):
            cross_val_score(SktimeAdapter(SARIMAX(order=(1, 0, 0))), X, y,
                            cv=TSOutOfSampleSplit(n_splits=3, test_size=3, gap=GAP), error_score='raise')
