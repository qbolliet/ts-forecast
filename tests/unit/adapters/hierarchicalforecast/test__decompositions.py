"""Unit tests of ``tsforecast.adapters.hierarchicalforecast._decompositions``.

``check_decomposition_reconciler`` (projections of ``MinTrace`` and closed-form
``ERM`` accepted, every reconciler depending on the free leaves refused with its
reason), ``check_decomposition_intervals`` (``'permbu'`` refused),
``decomposition_diagnostics`` (residuals of each decomposition before and after,
computed by hand, cross-temporal entries grouped by decomposition) and
``insert_decomposition_rows`` (placement before the overall rows).
"""
import numpy as np
import pandas as pd
import pytest

pytest.importorskip('hierarchicalforecast')

from hierarchicalforecast import methods  # noqa: E402
from hierarchicalforecast.methods import (  # noqa: E402
    ERM,
    BottomUp,
    BottomUpSparse,
    MiddleOut,
    MinTrace,
    MinTraceSparse,
    OptimalCombination,
    TopDown,
)

from tsforecast.adapters.hierarchicalforecast._decompositions import (  # noqa: E402
    check_decomposition_intervals,
    check_decomposition_reconciler,
    decomposition_diagnostics,
    insert_decomposition_rows,
)
from tsforecast.adapters.hierarchicalforecast._structure import tree_structure  # noqa: E402
from tsforecast.adapters.hierarchicalforecast._temporal import (  # noqa: E402
    cross_structure,
    parse_temporal_hierarchy,
    temporal_structure,
)


class TestReconcilers:
    """Only the reconcilers independent of the choice of the free leaves are accepted."""

    @pytest.mark.parametrize(
        'reconciler',
        [
            MinTrace(method='ols'),
            MinTrace(method='wls_var'),
            MinTrace(method='mint_shrink'),
            MinTrace(method='mint_cov'),
            MinTraceSparse(method='ols'),
            MinTraceSparse(method='wls_var'),
            ERM(method='closed'),
        ],
        ids=lambda reconciler: f'{type(reconciler).__name__}-{reconciler.method}',
    )
    def test_accepted(self, reconciler):
        check_decomposition_reconciler(reconciler, methods)

    def test_optimal_combination_ols_is_accepted(self):
        with pytest.warns(Warning):
            reconciler = OptimalCombination(method='ols')
        check_decomposition_reconciler(reconciler, methods)

    @pytest.mark.parametrize(
        ('reconciler', 'message'),
        [
            (BottomUp(), 'sums the free leaves'),
            (BottomUpSparse(), 'sums the free leaves'),
            (TopDown(method='forecast_proportions'), 'strictly hierarchical'),
            (MiddleOut(middle_level='depth_1', top_down_method='forecast_proportions'), 'strictly hierarchical'),
            (MinTrace(method='wls_struct'), 'row sum'),
            (MinTraceSparse(method='wls_struct'), 'row sum'),
            (MinTrace(method='emint'), 'training values of the free leaves'),
            (MinTrace(method='ols', nonnegative=True), 'nonnegative'),
            (MinTrace(method='mint_shrink', nonnegative=True), 'nonnegative'),
            (ERM(method='reg'), 'penalises'),
            (ERM(method='reg_bu'), 'penalises'),
        ],
        ids=lambda value: value if isinstance(value, str) else type(value).__name__,
    )
    def test_refused_with_a_reason(self, reconciler, message):
        with pytest.raises(ValueError, match=message):
            check_decomposition_reconciler(reconciler, methods)

    def test_unknown_reconciler(self):
        class Custom(methods.HReconciler):
            """Reconciler unknown to the check."""

        with pytest.raises(ValueError, match='Custom is not known'):
            check_decomposition_reconciler(Custom(), methods)

    def test_intervals(self):
        for method in ('normality', 'bootstrap', 'conformal'):
            check_decomposition_intervals(method)
        with pytest.raises(ValueError, match="'permbu'"):
            check_decomposition_intervals('permbu')


class TestDiagnostics:
    """Residuals ``parent − Σ children`` of each decomposition."""

    def test_values_computed_by_hand(self):
        structure = tree_structure({'a': [['b', 'c'], ['d', 'e']]})
        # Nœuds dans l'ordre de la structure : a, e, b, c, d ; deux dates
        assert structure.node_keys == ('a', 'e', 'b', 'c', 'd')
        base = {'a': [10.0, 12.0], 'e': [5.0, 6.0], 'b': [4.0, 5.0], 'c': [5.0, 5.0], 'd': [3.0, 4.0]}
        # Résidus avant : a = b + c -> [1, 2] ; a = d + e -> [2, 2]
        reconciled = {'a': [9.0, 10.0], 'e': [6.0, 6.0], 'b': [4.0, 5.0], 'c': [5.0, 5.0], 'd': [3.0, 4.0]}
        # Résidus après : a = b + c -> [0, 0] ; a = d + e -> [0, 0]
        dates = pd.date_range('2024-01-01', periods=2, freq='MS')
        frame = pd.DataFrame({
            'unique_id': np.repeat(structure.ids, 2),
            'ds': np.tile(dates, 5),
            'model_0': np.concatenate([base[node] for node in structure.node_keys]),
            'model_0/MinTrace': np.concatenate([reconciled[node] for node in structure.node_keys]),
        }).sample(frac=1.0, random_state=0)
        result = decomposition_diagnostics(structure, frame, ['model_0/MinTrace'])
        assert result['level'].tolist() == ['a = b + c'] * 4 + ['a = d + e'] * 4
        assert result['metric'].tolist() == [
            'coherence_residual_mae_before', 'coherence_residual_rmse_before',
            'coherence_residual_mae_after', 'coherence_residual_rmse_after',
        ] * 2
        np.testing.assert_allclose(
            result['model_0/MinTrace'], [1.5, np.sqrt(2.5), 0.0, 0.0, 2.0, 2.0, 0.0, 0.0]
        )

    def test_cross_temporal_entries_are_grouped(self):
        temporal = temporal_structure(parse_temporal_hierarchy({'year': 2, 'half': 1}))
        cross = cross_structure(tree_structure({'a': [['b'], ['c']]}), temporal).structure
        # Une entrée par décomposition et nœud temporel, sous le libellé de la décomposition
        assert [decomposition.label for decomposition in cross.decompositions] == ['a = b'] * 3 + ['a = c'] * 3
        values = np.arange(cross.n_nodes, dtype=float)
        frame = pd.DataFrame({
            'unique_id': cross.ids, 'ds': pd.Timestamp('2024-01-01'), 'm': values, 'm/R': values,
        })
        result = decomposition_diagnostics(cross, frame, ['m/R'])
        assert result['level'].unique().tolist() == ['a = b', 'a = c']
        # Résidu de chaque entrée calculé à la main sur les positions des couples
        expected = [
            np.mean([abs(values[d.parent] - values[list(d.children)].sum()) for d in cross.decompositions[:3]]),
            np.mean([abs(values[d.parent] - values[list(d.children)].sum()) for d in cross.decompositions[3:]]),
        ]
        mae_before = result[result['metric'] == 'coherence_residual_mae_before']['m/R'].tolist()
        np.testing.assert_allclose(mae_before, expected)

    def test_rows_inserted_before_overall(self):
        diagnostics = pd.DataFrame({
            'level': ['depth_0', 'depth_1', 'Overall', 'Overall'],
            'metric': ['x', 'x', 'x', 'is_coherent'],
            'm/R': [1.0, 2.0, 3.0, 1.0],
        })
        rows = pd.DataFrame({'metric': ['x'], 'm/R': [0.5], 'level': ['a = b + c']})
        result = insert_decomposition_rows(diagnostics, rows)
        assert result['level'].tolist() == ['depth_0', 'depth_1', 'a = b + c', 'Overall', 'Overall']
        assert result.columns.tolist() == ['level', 'metric', 'm/R']
        assert result.index.tolist() == list(range(5))
