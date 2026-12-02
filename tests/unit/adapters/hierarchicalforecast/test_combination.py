"""Unit tests of ``HierarchicalForecastAdapter`` combining its base forecasts with a regressor.

Runs the unit rules of the adapter contract on ``MinTrace`` ``'mint_shrink'`` with
an ``OnlineAggregator`` per node (native reference: the combination fitted by hand,
then ``reconcile`` of hierarchicalforecast). Then targeted scenarios: weights per
node and per copy, the fitted clone ``combiner_``, predictions equal to the
reconciliation of the hand-made combination, training rows of the regressor,
in-sample reconciliations and intervals refused for a regressor without
out-of-sample training forecasts, ``'normality'`` intervals refused, invalid
combinations,
unknown copies, ``GridSearchCV`` over ``model_combination__<parameter>``, and the
temporal and cross-temporal modes (weights per temporal level, native equivalence,
``PeriodOutOfSampleSplit``).
"""
import numpy as np
import pandas as pd
import pytest

pytest.importorskip('hierarchicalforecast')

from hierarchicalforecast.methods import BottomUp, MinTrace  # noqa: E402
from sklearn.base import BaseEstimator, RegressorMixin, clone  # noqa: E402
from sklearn.linear_model import LinearRegression, Ridge  # noqa: E402
from sklearn.model_selection import GridSearchCV  # noqa: E402

from tests.support import native_references as native  # noqa: E402
from tests.support.adapter_cases import hierarchical_online_case  # noqa: E402
from tests.support.adapter_contract import AdapterContractTests, split_by_date  # noqa: E402
from tests.support.datasets import (  # noqa: E402
    HIERARCHY_TREE,
    TEMPORAL_HIERARCHY,
    build_cross_temporal_hierarchy,
    build_hierarchy_nodes,
    build_temporal_hierarchy,
)
from tsforecast.adapters import HierarchicalForecastAdapter  # noqa: E402
from tsforecast.crossvals import PeriodOutOfSampleSplit  # noqa: E402
from tsforecast.crossvals import PanelOutOfSampleSplit  # noqa: E402
from tsforecast.ensemble import OnlineAggregator  # noqa: E402

# Colonnes de prévisions de base des jeux
BASE = ['m1', 'm2']
# Tolérance des comparaisons de prévisions
RTOL, ATOL = 1e-7, 1e-9


def _aggregator(**params):
    """``OnlineAggregator`` of the base columns learning one set of weights per node."""
    return OnlineAggregator('passthrough', pooling='per_entity', **params)


def _last_year(X, y):
    """``(X_train, y_train, X_test)``: the last calendar year for test."""
    train, test = next(PeriodOutOfSampleSplit(TEMPORAL_HIERARCHY, n_splits=1).split(X))
    return X.iloc[train], y.iloc[train], X.iloc[test]


# Régresseur de test rendant deux colonnes par ligne
class _TwoColumns(RegressorMixin, BaseEstimator):
    """Regressor whose ``predict`` returns two columns per row."""

    def fit(self, X, y):
        """Remember nothing but the fit."""
        self.fitted_ = True
        return self

    def predict(self, X):
        """Two columns of zeros."""
        return np.zeros((len(X), 2))


class TestOnlineContract(AdapterContractTests):
    """Unit contract of ``MinTrace(method='mint_shrink')`` on node-wise online weights."""

    case = hierarchical_online_case()


class TestRegressorCombination:
    """A regressor, or one regressor per level, combines the base forecast columns."""

    def test_weights_per_node(self, tree_series):
        X_train, y_train, _, _ = tree_series
        adapter = HierarchicalForecastAdapter(HIERARCHY_TREE, model_combination=_aggregator()).fit(X_train, y_train)
        weights = adapter.combiner_.entity_weights_
        assert weights.index.name == 'node' and sorted(weights.index) == ['a', 'b', 'c', 'd', 'e']
        assert weights.columns.tolist() == BASE

    def test_weights_per_copy_and_node(self, tree_panel):
        X_train, y_train, _, _ = tree_panel
        adapter = HierarchicalForecastAdapter(HIERARCHY_TREE, model_combination=_aggregator()).fit(X_train, y_train)
        weights = adapter.combiner_.entity_weights_
        assert list(weights.index.names) == ['entity', 'node'] and len(weights) == 15

    def test_regressor_is_cloned(self, tree_series):
        X_train, y_train, _, _ = tree_series
        aggregator = _aggregator()
        adapter = HierarchicalForecastAdapter(HIERARCHY_TREE, model_combination=aggregator).fit(X_train, y_train)
        assert adapter.combiner_ is not aggregator and not hasattr(aggregator, 'state_')
        assert adapter.get_params()['model_combination'] is aggregator

    def test_predict_reconciles_the_combination_made_by_hand(self, tree_panel):
        X_train, y_train, X_test, _ = tree_panel
        adapter = HierarchicalForecastAdapter(HIERARCHY_TREE, MinTrace(method='ols'), model_combination=_aggregator())
        adapter.fit(X_train, y_train)
        # Combinaison calculée à la main, passée en colonne unique
        by_hand = clone(_aggregator()).fit(X_train[BASE], y_train)
        reference = HierarchicalForecastAdapter(HIERARCHY_TREE, MinTrace(method='ols'), forecast_columns=['c'])
        reference.fit(X_train.assign(c=by_hand.predict(X_train[BASE])), y_train)
        expected = reference.predict(X_test.assign(c=by_hand.predict(X_test[BASE])))
        np.testing.assert_allclose(adapter.predict(X_test), expected, rtol=RTOL, atol=ATOL)

    def test_reconcile_names_the_combination(self, tree_series):
        X_train, y_train, X_test, _ = tree_series
        adapter = HierarchicalForecastAdapter(HIERARCHY_TREE, model_combination=LinearRegression()).fit(X_train, y_train)
        assert adapter.reconcile(X_test).columns.tolist() == ['m1/BottomUp', 'm2/BottomUp', 'combined/BottomUp']
        np.testing.assert_allclose(adapter.reconcile(X_test)['combined/BottomUp'], adapter.predict(X_test))

    def test_regressor_fitted_on_rows_with_a_target_and_finite_forecasts(self, tree_series):
        X_train, y_train, _, _ = tree_series
        # Cible manquante sur une ligne sur quatre, prévision manquante sur une ligne sur sept
        y_holes = y_train.mask(np.arange(len(y_train)) % 4 == 1)
        X_holes = X_train.assign(m2=X_train['m2'].mask(np.arange(len(X_train)) % 7 == 3))
        kept = np.asarray(y_holes.notna() & X_holes['m2'].notna())
        adapter = HierarchicalForecastAdapter(HIERARCHY_TREE, model_combination=_aggregator()).fit(X_holes, y_holes)
        by_hand = clone(_aggregator()).fit(X_holes[kept], y_holes[kept])
        pd.testing.assert_frame_equal(adapter.combiner_.entity_weights_, by_hand.entity_weights_)

    def test_refit_without_regressor_drops_the_previous_clone(self, tree_series):
        X_train, y_train, _, _ = tree_series
        adapter = HierarchicalForecastAdapter(HIERARCHY_TREE, model_combination=LinearRegression()).fit(X_train, y_train)
        assert hasattr(adapter, 'combiner_')
        adapter.set_params(model_combination='mean').fit(X_train, y_train)
        assert not hasattr(adapter, 'combiner_')

    def test_unknown_copy_of_a_tree_takes_the_global_weights(self, tree_panel):
        X_train, y_train, X_test, _ = tree_panel
        known = np.asarray(X_train.index.get_level_values('entity') != 'C')
        adapter = HierarchicalForecastAdapter(HIERARCHY_TREE, model_combination=_aggregator())
        adapter.fit(X_train[known], y_train[known])
        unknown = X_test.xs('C', level='entity', drop_level=False)
        combined = adapter.reconcile(unknown)['combined/BottomUp']
        # Feuilles d'une copie inconnue : poids globaux
        leaves = np.asarray(unknown.index.get_level_values('node').isin(['b', 'd', 'e']))
        expected = unknown[BASE].to_numpy() @ adapter.combiner_.weights_.to_numpy()
        np.testing.assert_allclose(combined[leaves], expected[leaves], rtol=RTOL)


class TestTrainingRowsOutOfSample:
    """Reconciliations reading the training rows need out-of-sample combined forecasts."""

    @pytest.mark.parametrize('method', ['mint_shrink', 'wls_var'])
    def test_any_regressor_refused_by_an_in_sample_reconciler(self, tree_series, method):
        X_train, y_train, _, _ = tree_series
        adapter = HierarchicalForecastAdapter(HIERARCHY_TREE, MinTrace(method=method), model_combination=Ridge())
        with pytest.raises(ValueError, match='out of sample of the model_combination regressor'):
            adapter.fit(X_train, y_train)

    def test_meta_aggregator_refused_by_an_in_sample_reconciler(self, tree_series):
        X_train, y_train, _, _ = tree_series
        meta = OnlineAggregator([('ridge', Ridge())], cv=2)
        adapter = HierarchicalForecastAdapter(HIERARCHY_TREE, MinTrace(method='mint_shrink'), model_combination=meta)
        with pytest.raises(ValueError, match='passthrough'):
            adapter.fit(X_train, y_train)

    @pytest.mark.parametrize('reconciler', [BottomUp, lambda: MinTrace(method='ols')])
    def test_any_regressor_accepted_without_training_rows(self, tree_series, reconciler):
        X_train, y_train, X_test, _ = tree_series
        adapter = HierarchicalForecastAdapter(HIERARCHY_TREE, reconciler(), model_combination=Ridge())
        assert np.isfinite(adapter.fit(X_train, y_train).predict(X_test)).all()

    @pytest.mark.parametrize('method', ['bootstrap', 'conformal'])
    def test_in_sample_intervals(self, tree_series, method):
        X_train, y_train, X_test, _ = tree_series
        refused = HierarchicalForecastAdapter(HIERARCHY_TREE, model_combination=Ridge()).fit(X_train, y_train)
        with pytest.raises(ValueError, match='reads the training rows'):
            refused.reconcile(X_test, level=[80], intervals_method=method)
        with pytest.raises(ValueError, match='reads the training rows'):
            refused.diagnose(X_test, MinTrace(method='mint_shrink'))
        accepted = HierarchicalForecastAdapter(HIERARCHY_TREE, model_combination=_aggregator()).fit(X_train, y_train)
        intervals = accepted.reconcile(X_test, level=[80], intervals_method=method)
        assert 'combined/BottomUp-lo-80' in intervals.columns

    def test_normality_intervals_refused(self, tree_series):
        X_train, y_train, X_test, _ = tree_series
        # Bornes à 80 % de chaque modèle de base, à une unité de sa prévision
        with_intervals = [
            data.assign(**{
                f'{model}-{side}-80': data[model] + shift for model in BASE for side, shift in (('lo', -1.0), ('hi', 1.0))
            })
            for data in (X_train, X_test)
        ]
        adapter = HierarchicalForecastAdapter(HIERARCHY_TREE, model_combination=_aggregator())
        adapter.fit(with_intervals[0], y_train)
        with pytest.raises(ValueError, match='regressor has none'):
            adapter.reconcile(with_intervals[1], level=[80], intervals_method='normality')


class TestInvalidCombination:
    """Explicit errors on a malformed regressor combination."""

    @pytest.mark.parametrize(
        ('combination', 'message'),
        [
            (LinearRegression, "None, 'mean'"),
            ({'depth_0': 'm1', 'depth_1': LinearRegression(), 'depth_2': 'm2'}, 'pass it alone'),
        ],
    )
    def test_invalid(self, tree_series, combination, message):
        X_train, y_train, _, _ = tree_series
        with pytest.raises(ValueError, match=message):
            HierarchicalForecastAdapter(HIERARCHY_TREE, model_combination=combination).fit(X_train, y_train)

    def test_regressor_without_training_row(self, tree_series):
        X_train, y_train, _, _ = tree_series
        with pytest.raises(ValueError, match='has no training row'):
            HierarchicalForecastAdapter(HIERARCHY_TREE, model_combination=LinearRegression()).fit(
                X_train, y_train * np.nan
            )

    def test_prediction_of_the_wrong_shape(self, tree_series):
        X_train, y_train, X_test, _ = tree_series
        adapter = HierarchicalForecastAdapter(HIERARCHY_TREE, model_combination=_TwoColumns()).fit(X_train, y_train)
        with pytest.raises(ValueError, match='returned shape'):
            adapter.predict(X_test)

    def test_non_finite_prediction(self, tree_series):
        X_train, y_train, X_test, _ = tree_series
        adapter = HierarchicalForecastAdapter(HIERARCHY_TREE, model_combination=LinearRegression()).fit(X_train, y_train)
        X_missing = X_test.assign(m1=X_test['m1'].mask(np.arange(len(X_test)) == 0))
        with pytest.raises(ValueError):
            adapter.predict(X_missing)


class TestGridSearch:
    """``GridSearchCV`` tunes the regressor through ``model_combination__<parameter>``."""

    def test_nested_parameters_of_the_aggregator(self):
        X, y = build_hierarchy_nodes('panel')
        X_train, y_train, X_test, _ = split_by_date(X, y)
        grid = {'model_combination__aggregation': ['BOA', 'MLpol'], 'model_combination__loss_gradient': [True, False]}
        search = GridSearchCV(
            HierarchicalForecastAdapter(HIERARCHY_TREE, MinTrace(method='mint_shrink'), model_combination=_aggregator()),
            grid,
            cv=PanelOutOfSampleSplit(n_splits=3, test_size=2, gap=1),
            scoring='neg_mean_absolute_error',
            error_score='raise',
        ).fit(X_train, y_train)
        assert len(search.cv_results_['params']) == 4
        best = search.best_estimator_.combiner_
        assert best.aggregation == search.best_params_['model_combination__aggregation']
        assert np.isfinite(search.predict(X_test)).all()


class TestTemporalCombination:
    """Temporal and cross-temporal modes: the entities of the regressor carry the temporal levels."""

    @pytest.mark.parametrize('kind', ['series', 'panel'])
    def test_temporal_equals_the_native_reconciliation_of_the_hand_made_combination(self, kind):
        X_train, y_train, X_test = _last_year(*build_temporal_hierarchy(kind, n_years=4))
        adapter = HierarchicalForecastAdapter(
            None, MinTrace(method='ols'), model_combination=_aggregator(), temporal_hierarchy=TEMPORAL_HIERARCHY
        ).fit(X_train, y_train)
        weights = adapter.combiner_.entity_weights_
        assert sorted(weights.index.get_level_values('level').unique()) == ['month', 'quarter', 'year']
        by_hand = clone(_aggregator()).fit(X_train[BASE], y_train)
        expected = native.temporal_reference(
            X_test.assign(model=by_hand.predict(X_test[BASE])), MinTrace(method='ols'), 'model'
        )
        np.testing.assert_allclose(adapter.predict(X_test), expected, rtol=RTOL, atol=ATOL)

    @pytest.mark.parametrize('kind', ['series', 'panel'])
    def test_cross_temporal_equals_two_native_passes_on_the_hand_made_combination(self, kind):
        X_train, y_train, X_test = _last_year(*build_cross_temporal_hierarchy(kind, n_years=4))
        adapter = HierarchicalForecastAdapter(
            HIERARCHY_TREE, MinTrace(method='ols'), model_combination=_aggregator(), temporal_hierarchy=TEMPORAL_HIERARCHY
        ).fit(X_train, y_train)
        # Entités du régresseur : nœud × niveau temporel (et copie sur un panel)
        assert list(adapter.combiner_.entity_weights_.index.names)[-2:] == ['node', 'level']
        by_hand = clone(_aggregator()).fit(X_train[BASE], y_train)
        expected = native.cross_temporal_reference(
            X_test.assign(model=by_hand.predict(X_test[BASE])), MinTrace(method='ols'), 'model', native.TREE
        )
        np.testing.assert_allclose(adapter.predict(X_test), expected, rtol=RTOL, atol=ATOL)

    def test_grid_search_with_period_splitter(self):
        X, y = build_temporal_hierarchy('panel', n_years=4)
        splitter = PeriodOutOfSampleSplit(TEMPORAL_HIERARCHY, n_splits=2)
        search = GridSearchCV(
            HierarchicalForecastAdapter(
                None, MinTrace(method='ols'), model_combination=_aggregator(), temporal_hierarchy=TEMPORAL_HIERARCHY
            ),
            {'model_combination__aggregation': ['BOA', 'MLpol']},
            cv=splitter,
            scoring='neg_mean_absolute_error',
            error_score='raise',
        ).fit(X, y)
        assert np.isfinite(search.cv_results_['mean_test_score']).all()
