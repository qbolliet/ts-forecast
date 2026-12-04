"""Combination of forecasts: online expert aggregation and its oracles.

Re-exports ``OnlineAggregator`` (scikit-learn regressor aggregating expert
forecasts online with BOA or MLpol weights, as a meta-estimator or on
precomputed forecasts, for time series and panels), ``Loss`` (a custom loss
and its gradient for the aggregation), ``oracle_report`` and ``OracleReport``
(best expert, best convex and best linear combinations computed in hindsight,
with the cumulative regrets of an aggregation against them). Depends on numpy,
pandas, scikit-learn and scipy only.
"""
from tsforecast.ensemble._algorithms import Loss
from tsforecast.ensemble.online import OnlineAggregator
from tsforecast.ensemble.oracle import OracleReport, oracle_report

__all__ = [
    "Loss",
    "OnlineAggregator",
    "OracleReport",
    "oracle_report",
]
