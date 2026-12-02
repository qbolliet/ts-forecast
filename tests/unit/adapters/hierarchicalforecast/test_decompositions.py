"""Unit tests of ``HierarchicalForecastAdapter`` on an aggregate built in several ways.

Runs the unit rules of the adapter contract on ``a = b + c = d + e`` (``c = f +
g``) reconciled by ``MinTrace`` ``'mint_shrink'``, then: coherence of every
decomposition; equality to the analytic projection ``ŷ − W C'(C W C')⁻¹ C ŷ`` for
``'ols'``, ``'wls_var'``, ``'mint_cov'`` and ``'mint_shrink'``; forecasts and
intervals independent of the choice of the free leaves (decompositions listed in
another order, training data that do not add up included), ``ERM('closed')``
included; reconcilers and intervals refused at fit and in ``reconcile`` /
``diagnose``; diagnostics of each decomposition; summing matrix; copies; one base
model per level; cross-temporal reconciliation; a discrepancy leaf.
"""
import numpy as np
import pandas as pd
import pytest

pytest.importorskip('hierarchicalforecast')

from hierarchicalforecast.methods import ERM, BottomUp, MinTrace, TopDown  # noqa: E402

from tests.support.adapter_cases import hierarchical_decompositions_case  # noqa: E402
from tests.support.adapter_contract import AdapterContractTests, split_by_date  # noqa: E402
from tests.support.datasets import (  # noqa: E402
    HIERARCHY_DECOMPOSITIONS,
    TEMPORAL_HIERARCHY,
    build_cross_temporal_hierarchy,
    build_hierarchy_decompositions,
)
from tsforecast.adapters import HierarchicalForecastAdapter  # noqa: E402
from tsforecast.crossvals import PeriodOutOfSampleSplit  # noqa: E402

# Nœuds de la hiérarchie, dans l'ordre des contraintes
NODES = ['a', 'b', 'c', 'd', 'e', 'f', 'g']
# Contraintes écrites à la main : a = b + c, a = d + e, c = f + g
CONSTRAINTS = np.array(
    [
        [1.0, -1.0, -1.0, 0.0, 0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, -1.0, -1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0, 0.0, -1.0, -1.0],
    ]
)
# Même hiérarchie, décompositions de a dans l'autre ordre : g devient la feuille dépendante au lieu de e
REORDERED = {'a': [['d', 'e'], ['b', 'c']], 'c': ['f', 'g']}
# Modèle de base par profondeur
MODEL_BY_DEPTH = {'depth_0': 'm1', 'depth_1': 'm2', 'depth_2': 'm1'}
# Réconciliateurs indépendants du choix des feuilles libres
INVARIANT = {
    'ols': lambda: MinTrace(method='ols'),
    'wls_var': lambda: MinTrace(method='wls_var'),
    'mint_shrink': lambda: MinTrace(method='mint_shrink'),
    'mint_cov': lambda: MinTrace(method='mint_cov'),
    'erm_closed': lambda: ERM(method='closed'),
}


@pytest.fixture
def series():
    """``(X_train, y_train, X_test, y_test)`` of the aggregate built in two ways, index ``(node, date)``."""
    return split_by_date(*build_hierarchy_decompositions('series'))


@pytest.fixture
def panel():
    """The same hierarchy copied on entities ``A``, ``B``, ``C``."""
    return split_by_date(*build_hierarchy_decompositions('panel'))


def _wide(values: pd.Series) -> pd.DataFrame:
    """One column per node (in the order of :data:`NODES`), one row per date (and copy)."""
    return values.unstack('node')[NODES]


def _predict(adapter, X) -> pd.Series:
    """Predictions of ``adapter`` indexed like ``X``."""
    return pd.Series(adapter.predict(X), index=X.index)


def _max_gap(values: pd.Series) -> float:
    """Largest residual of the three decompositions, on every date and copy."""
    return float(np.abs(_wide(values).to_numpy() @ CONSTRAINTS.T).max())


def _project(base: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Projection ``ŷ − W C'(C W C')⁻¹ C ŷ`` of each row of ``base`` on the coherent forecasts."""
    middle = np.linalg.inv(CONSTRAINTS @ weights @ CONSTRAINTS.T)
    return base - base @ CONSTRAINTS.T @ middle @ CONSTRAINTS @ weights


def _weights(method: str, residuals: np.ndarray, adapter, base_test: np.ndarray) -> np.ndarray:
    """Error covariance of each ``MinTrace`` method, on the in-sample residuals (dates × nodes)."""
    if method == 'ols':
        return np.eye(len(NODES))
    if method == 'wls_var':
        return np.diag((residuals**2).mean(axis=0) + 2e-8)
    if method == 'mint_cov':
        return np.cov(residuals.T)
    # Covariance rétrécie : estimée par MinTrace sur les nœuds dans l'ordre de la matrice de sommation
    order = adapter.summing_matrix().index.tolist()
    positions = [NODES.index(node) for node in order]
    fitted = MinTrace(method='mint_shrink').fit(
        S=adapter.summing_matrix().to_numpy(),
        y_hat=base_test[:, positions].T,
        y_insample=residuals[:, positions].T,
        y_hat_insample=np.zeros_like(residuals[:, positions].T),
    )
    back = [order.index(node) for node in NODES]
    return fitted.W[np.ix_(back, back)]


class TestDecompositionsContract(AdapterContractTests):
    """Unit rules of the contract on the aggregate built in two ways, ``MinTrace`` ``'mint_shrink'``."""

    case = hierarchical_decompositions_case()


class TestProjection:
    """The reconciled forecasts are the projection on the forecasts coherent with every decomposition."""

    @pytest.mark.parametrize('method', ['ols', 'wls_var', 'mint_cov', 'mint_shrink'])
    def test_equals_the_analytic_projection(self, series, method):
        X_train, y_train, X_test, _ = series
        adapter = HierarchicalForecastAdapter(HIERARCHY_DECOMPOSITIONS, MinTrace(method=method), forecast_columns=['m1'])
        adapter = adapter.fit(X_train, y_train)
        base = _wide(X_test['m1']).to_numpy()
        residuals = _wide(y_train - X_train['m1']).to_numpy()
        expected = _project(base, _weights(method, residuals, adapter, base))
        np.testing.assert_allclose(_wide(_predict(adapter, X_test)).to_numpy(), expected, rtol=1e-8, atol=1e-8)

    def test_every_decomposition_holds(self, series):
        X_train, y_train, X_test, _ = series
        adapter = HierarchicalForecastAdapter(
            HIERARCHY_DECOMPOSITIONS, MinTrace(method='mint_shrink'), model_combination='mean'
        ).fit(X_train, y_train)
        assert _max_gap(X_test.mean(axis=1)) > 0.1
        assert _max_gap(_predict(adapter, X_test)) < 1e-9

    def test_one_base_model_per_depth(self, series):
        X_train, y_train, X_test, _ = series
        adapter = HierarchicalForecastAdapter(
            HIERARCHY_DECOMPOSITIONS, MinTrace(method='ols'), model_combination=MODEL_BY_DEPTH
        ).fit(X_train, y_train)
        assert adapter.hierarchy_levels_ == ('depth_0', 'depth_1', 'depth_2')
        # Colonne retenue pour chaque nœud selon sa profondeur (e, feuille dépendante, est à la profondeur 1)
        depth = {'a': 'depth_0', 'b': 'depth_1', 'c': 'depth_1', 'd': 'depth_1', 'e': 'depth_1'}
        base = np.column_stack(
            [_wide(X_test[MODEL_BY_DEPTH[depth.get(node, 'depth_2')]])[node] for node in NODES]
        )
        expected = _project(base, np.eye(len(NODES)))
        np.testing.assert_allclose(_wide(_predict(adapter, X_test)).to_numpy(), expected, rtol=1e-9, atol=1e-9)


class TestBasisInvariance:
    """The choice of the free leaves changes the summing matrix, never the reconciled forecasts."""

    def test_the_two_orders_choose_other_free_leaves(self, series):
        X_train, y_train, _, _ = series
        matrices = [
            HierarchicalForecastAdapter(tree, MinTrace(method='ols'), forecast_columns=['m1'])
            .fit(X_train, y_train)
            .summing_matrix()
            for tree in (HIERARCHY_DECOMPOSITIONS, REORDERED)
        ]
        assert matrices[0].columns.tolist() == ['b', 'd', 'f', 'g']
        assert matrices[1].columns.tolist() == ['d', 'e', 'b', 'f']

    @pytest.mark.parametrize('coherent', [True, False], ids=['coherent', 'discrepancy'])
    @pytest.mark.parametrize('name', list(INVARIANT))
    def test_same_forecasts(self, series, name, coherent):
        X_train, y_train, X_test, _ = series
        # Données d'entraînement qui ne s'égalisent pas : un écart sur la feuille e seule
        if not coherent:
            noise = np.random.default_rng(1).normal(0, 1.5, len(y_train))
            y_train = y_train + np.where(y_train.index.get_level_values('node') == 'e', noise, 0.0)
        forecasts = [
            HierarchicalForecastAdapter(tree, INVARIANT[name](), forecast_columns=['m1'])
            .fit(X_train, y_train)
            .predict(X_test)
            for tree in (HIERARCHY_DECOMPOSITIONS, REORDERED)
        ]
        np.testing.assert_allclose(forecasts[0], forecasts[1], rtol=1e-9, atol=1e-8)

    @pytest.mark.parametrize('method', ['normality', 'bootstrap', 'conformal'])
    def test_same_intervals(self, series, method):
        X_train, y_train, X_test, _ = series
        # Colonnes d'intervalle du modèle de base, lues par la loi normale
        X_train, X_test = (
            data.assign(**{'m1-lo-80': data['m1'] - 2.0, 'm1-hi-80': data['m1'] + 2.0}) for data in (X_train, X_test)
        )
        frames = [
            HierarchicalForecastAdapter(tree, MinTrace(method='mint_shrink'), forecast_columns=['m1'])
            .fit(X_train, y_train)
            .reconcile(X_test, level=[80], intervals_method=method, seed=0)
            for tree in (HIERARCHY_DECOMPOSITIONS, REORDERED)
        ]
        assert frames[0].columns.tolist() == [
            'm1/MinTrace_method-mint_shrink', 'm1/MinTrace_method-mint_shrink-lo-80',
            'm1/MinTrace_method-mint_shrink-hi-80',
        ]
        np.testing.assert_allclose(frames[0].to_numpy(), frames[1].to_numpy(), rtol=1e-9, atol=1e-8)


class TestRefusals:
    """Reconcilers and intervals that read the free leaves are refused."""

    @pytest.mark.parametrize(
        'reconciler',
        [
            None,
            BottomUp(),
            TopDown(method='forecast_proportions'),
            MinTrace(method='wls_struct'),
            MinTrace(method='emint'),
            MinTrace(method='ols', nonnegative=True),
            ERM(method='reg_bu'),
        ],
        ids=lambda reconciler: 'None' if reconciler is None else type(reconciler).__name__,
    )
    def test_at_fit(self, series, reconciler):
        X_train, y_train, _, _ = series
        with pytest.raises(ValueError, match='several decompositions'):
            HierarchicalForecastAdapter(HIERARCHY_DECOMPOSITIONS, reconciler, forecast_columns=['m1']).fit(
                X_train, y_train
            )

    def test_in_reconcile_and_diagnose(self, series):
        X_train, y_train, X_test, _ = series
        adapter = HierarchicalForecastAdapter(
            HIERARCHY_DECOMPOSITIONS, MinTrace(method='ols'), forecast_columns=['m1']
        ).fit(X_train, y_train)
        with pytest.raises(ValueError, match='sums the free leaves'):
            adapter.reconcile(X_test, [MinTrace(method='ols'), BottomUp()])
        with pytest.raises(ValueError, match='row sum'):
            adapter.diagnose(X_test, MinTrace(method='wls_struct'))
        with pytest.raises(ValueError, match="'permbu'"):
            adapter.reconcile(X_test, level=[80], intervals_method='permbu')


class TestDiagnoseAndSummingMatrix:
    """Diagnostics of each decomposition and summing matrix with a dependent leaf."""

    def test_diagnose_measures_each_decomposition(self, series):
        X_train, y_train, X_test, _ = series
        adapter = HierarchicalForecastAdapter(
            HIERARCHY_DECOMPOSITIONS, MinTrace(method='ols'), forecast_columns=['m1']
        ).fit(X_train, y_train)
        report = adapter.diagnose(X_test)
        assert report['level'].unique().tolist() == [
            'depth_0', 'depth_1', 'depth_2', 'a = b + c', 'a = d + e', 'Overall',
        ]
        assert report['level'].dtype == 'str'
        values = report.set_index(['level', 'metric'])['m1/MinTrace_method-ols']
        base = _wide(X_test['m1'])
        # Résidus avant réconciliation calculés à la main, nuls après
        first, second = base['a'] - base['b'] - base['c'], base['a'] - base['d'] - base['e']
        assert values[('a = b + c', 'coherence_residual_mae_before')] == pytest.approx(first.abs().mean())
        assert values[('a = d + e', 'coherence_residual_rmse_before')] == pytest.approx(np.sqrt((second**2).mean()))
        assert values[('a = b + c', 'coherence_residual_mae_after')] < 1e-9
        assert values[('a = d + e', 'coherence_residual_rmse_after')] < 1e-9
        assert values[('Overall', 'is_coherent')] == 1.0

    def test_diagnose_panel(self, panel):
        X_train, y_train, X_test, _ = panel
        adapter = HierarchicalForecastAdapter(
            HIERARCHY_DECOMPOSITIONS, MinTrace(method='mint_shrink'), model_combination='mean'
        ).fit(X_train, y_train)
        report = adapter.diagnose(X_test)
        assert report.columns[:3].tolist() == ['entity', 'level', 'metric']
        decompositions = report[report['level'] == 'a = d + e']
        assert decompositions['entity'].unique().tolist() == ['A', 'B', 'C']
        assert {'m1/MinTrace_method-mint_shrink', 'm2/MinTrace_method-mint_shrink',
                'combined/MinTrace_method-mint_shrink'} <= set(report.columns)

    def test_summing_matrix_with_a_dependent_leaf(self, series):
        X_train, y_train, _, _ = series
        adapter = HierarchicalForecastAdapter(
            HIERARCHY_DECOMPOSITIONS, MinTrace(method='ols'), forecast_columns=['m1']
        ).fit(X_train, y_train)
        matrix = adapter.summing_matrix()
        assert matrix.index.tolist() == ['a', 'c', 'e', 'b', 'd', 'f', 'g']
        assert matrix.columns.tolist() == ['b', 'd', 'f', 'g']
        # e = a − d = b + f + g − d
        assert matrix.loc['e'].tolist() == [1.0, -1.0, 1.0, 1.0]


class TestCopies:
    """Copies of the hierarchy: each one reconciled on its own."""

    def test_panel(self, panel):
        X_train, y_train, X_test, _ = panel
        adapter = HierarchicalForecastAdapter(
            HIERARCHY_DECOMPOSITIONS, MinTrace(method='mint_shrink'), forecast_columns=['m2']
        ).fit(X_train, y_train)
        assert adapter.copies_ == (('A',), ('B',), ('C',))
        assert _max_gap(_predict(adapter, X_test)) < 1e-9

    def test_unknown_copy(self, panel):
        X_train, y_train, X_test, _ = panel
        X_new = X_test.rename(index={'A': 'Z'}, level='entity')
        ols = HierarchicalForecastAdapter(HIERARCHY_DECOMPOSITIONS, MinTrace(method='ols'), forecast_columns=['m1'])
        assert _max_gap(_predict(ols.fit(X_train, y_train), X_new)) < 1e-9
        shrink = HierarchicalForecastAdapter(
            HIERARCHY_DECOMPOSITIONS, MinTrace(method='mint_shrink'), forecast_columns=['m1']
        ).fit(X_train, y_train)
        with pytest.raises(ValueError, match='unknown at fit'):
            shrink.predict(X_new)


class TestCrossTemporal:
    """The Kronecker product with a temporal hierarchy keeps every decomposition."""

    @staticmethod
    def _data():
        X, y = build_cross_temporal_hierarchy('series', decompositions=True)
        train, test = next(PeriodOutOfSampleSplit(TEMPORAL_HIERARCHY, n_splits=1).split(X))
        return X.iloc[train], y.iloc[train], X.iloc[test]

    @staticmethod
    def _vector(values: pd.Series) -> np.ndarray:
        """Values of one year in the order (node, year, quarters, months)."""
        order = {'year': 0, 'quarter': 1, 'month': 2}
        frame = values.rename('value').reset_index()
        frame = frame.assign(
            node_rank=frame['node'].map(NODES.index), level_rank=frame['level'].map(order)
        ).sort_values(['node_rank', 'level_rank', 'date'])
        return frame['value'].to_numpy()

    def test_coherent_and_equal_to_the_joint_projection(self):
        X_train, y_train, X_test = self._data()
        adapter = HierarchicalForecastAdapter(
            HIERARCHY_DECOMPOSITIONS, MinTrace(method='ols'), forecast_columns=['m1'],
            temporal_hierarchy=TEMPORAL_HIERARCHY,
        ).fit(X_train, y_train)
        reconciled = _predict(adapter, X_test)
        # Contraintes temporelles d'une année : année = Σ trimestres, trimestre = Σ de ses mois
        temporal = np.zeros((5, 17))
        temporal[0, 0], temporal[0, 1:5] = 1.0, -1.0
        for quarter in range(4):
            temporal[1 + quarter, 1 + quarter] = 1.0
            temporal[1 + quarter, 5 + 3 * quarter:8 + 3 * quarter] = -1.0
        # Contraintes jointes : décompositions à chaque nœud temporel, hiérarchie temporelle à chaque nœud
        joint = np.vstack([np.kron(CONSTRAINTS, np.eye(17)), np.kron(np.eye(len(NODES)), temporal)])
        assert np.abs(joint @ self._vector(reconciled)).max() < 1e-8
        base = self._vector(X_test['m1'])
        expected = base - joint.T @ np.linalg.pinv(joint @ joint.T) @ joint @ base
        np.testing.assert_allclose(self._vector(reconciled), expected, rtol=1e-9, atol=1e-8)

    @pytest.mark.parametrize(
        ('reconciler', 'message'),
        [(MinTrace(method='wls_struct'), 'several decompositions'), (MinTrace(method='mint_shrink'), 'in-sample')],
    )
    def test_refusals(self, reconciler, message):
        X_train, y_train, _ = self._data()
        with pytest.raises(ValueError, match=message):
            HierarchicalForecastAdapter(
                HIERARCHY_DECOMPOSITIONS, reconciler, forecast_columns=['m1'], temporal_hierarchy=TEMPORAL_HIERARCHY
            ).fit(X_train, y_train)


class TestDiscrepancyLeaf:
    """A discrepancy leaf keeps the training data coherent when the decompositions do not add up."""

    def test_discrepancy_leaf(self, series):
        X_train, y_train, X_test, _ = series
        # Données publiées dont la seconde décomposition ne s'égalise pas : a ≠ d + e
        y_noisy = y_train + np.where(
            y_train.index.get_level_values('node') == 'e', np.random.default_rng(2).normal(0, 1.0, len(y_train)), 0.0
        )
        wide = _wide(y_noisy)
        # Feuille d'écart s = a − d − e : historique observé, prévision de base nulle
        gap = (wide['a'] - wide['d'] - wide['e']).rename('target')
        y_with = pd.concat([y_noisy, pd.concat({'s': gap}, names=['node'])]).sort_index()
        X_with = pd.concat(
            [X_train, pd.concat({'s': pd.DataFrame({'m1': 0.0, 'm2': 0.0}, index=gap.index)}, names=['node'])]
        ).sort_index()
        X_test_with = pd.concat(
            [X_test, pd.concat({'s': pd.DataFrame({'m1': 0.0, 'm2': 0.0}, index=_wide(X_test['m1']).index)},
                               names=['node'])]
        ).sort_index()
        tree = {'a': [['b', 'c'], ['d', 'e', 's']], 'c': ['f', 'g']}
        adapter = HierarchicalForecastAdapter(tree, MinTrace(method='mint_shrink'), forecast_columns=['m1'])
        adapter = adapter.fit(X_with, y_with.loc[X_with.index])
        # Les données d'entraînement s'égalisent avec la feuille d'écart
        training = y_with.unstack('node')
        assert np.abs(training['a'] - training['d'] - training['e'] - training['s']).max() < 1e-9
        reconciled = _predict(adapter, X_test_with).unstack('node')
        assert np.abs(reconciled['a'] - reconciled['b'] - reconciled['c']).max() < 1e-9
        assert np.abs(reconciled['a'] - reconciled['d'] - reconciled['e'] - reconciled['s']).max() < 1e-9
