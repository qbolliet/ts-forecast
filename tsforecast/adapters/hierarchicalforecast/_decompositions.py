"""Aggregates with several decompositions in ``HierarchicalForecastAdapter``: reconcilers and diagnostics.

A node equal to the sum of several distinct sets of children (gross domestic
product by income and by expenditure) is a linear constraint between leaves: its
summing matrix spans the coherent forecasts with free leaves and negative
coefficients, a choice of basis. ``check_decomposition_reconciler`` accepts only
the reconcilers whose forecasts do not depend on that choice (projections of
``MinTrace`` and ``ERM(method='closed')``), ``check_decomposition_intervals``
refuses the intervals that do, and ``decomposition_diagnostics`` measures the
residual ``parent − Σ children`` of each decomposition, before and after
reconciliation. Pure numpy and pandas: the reconciler classes are passed in.
"""
# Importation des modules
# Modules de base
from types import ModuleType
from typing import Any, Dict, List, Sequence

# Modules de manipulation de données
import numpy as np
import pandas as pd

# tsforecast
from tsforecast.adapters.hierarchicalforecast._structure import Structure

# Méthodes de MinTrace qui projettent les prévisions de base sur les prévisions cohérentes
PROJECTION_METHODS = ("ols", "wls_var", "mint_shrink", "mint_cov")
# Méthode d'ERM qui projette orthogonalement une régression des réalisations
CLOSED_ERM_METHOD = "closed"
# Méthode d'intervalle qui permute les échantillons des feuilles d'une hiérarchie stricte
PERMBU_METHOD = "permbu"
# Métriques de cohérence de chaque décomposition, mêmes noms que les métriques par niveau
_RESIDUAL_METRICS = (
    "coherence_residual_mae_before",
    "coherence_residual_rmse_before",
    "coherence_residual_mae_after",
    "coherence_residual_rmse_after",
)
# Étiquette des lignes de cohérence globale des diagnostics de hierarchicalforecast
_OVERALL_LEVEL = "Overall"
# Réconciliateurs admis, pour les messages d'erreur
_ACCEPTED = (
    "use MinTrace with method 'ols', 'wls_var', 'mint_shrink' or 'mint_cov', or ERM(method='closed'), "
    "whose forecasts do not depend on that choice"
)


# Fonction de contrôle d'un réconciliateur face à des décompositions multiples
def check_decomposition_reconciler(reconciler: Any, methods: ModuleType) -> None:
    """Refuse a reconciler whose forecasts depend on the choice of the free leaves.

    With several decompositions of a node, the free leaves (the columns of
    the summing matrix) are one choice among others. ``MinTrace`` with
    ``'ols'``, ``'wls_var'``, ``'mint_shrink'`` or ``'mint_cov'`` projects the
    base forecasts on the coherent ones, whatever the free leaves;
    ``ERM(method='closed')`` applies the orthogonal projector on them. Every
    other reconciler reads the free leaves themselves.

    Args:
        reconciler: hierarchicalforecast reconciler.
        methods: The module ``hierarchicalforecast.methods``.

    Raises:
        ValueError: If the reconciler is not one of the accepted ones; the
            message gives the reason.
    """
    # Nom de la classe, pour les messages d'erreur
    name = type(reconciler).__name__
    # Cas de MinTrace et de ses variantes
    if isinstance(reconciler, methods.MinTrace):
        # Méthode d'estimation de la covariance des erreurs
        method = getattr(reconciler, "method", None)
        # Projection sans contrainte de signe : admise
        if method in PROJECTION_METHODS and not getattr(reconciler, "nonnegative", False):
            return
        # Cas d'une projection contrainte au signe
        if method in PROJECTION_METHODS:
            reason = "nonnegative=True only constrains the free leaves, so a dependent leaf may turn negative"
        # Cas de la pondération structurelle
        elif method == "wls_struct":
            reason = (
                "method 'wls_struct' weighs each node by its row sum in the summing matrix, which is zero or "
                "negative for some choices of free leaves"
            )
        # Cas d'une régression sur les feuilles libres d'entraînement ('emint')
        else:
            reason = (
                f"method {method!r} takes the training values of the free leaves as the truth, which depends on "
                "them when the decompositions do not add up in the data"
            )
    # Cas d'ERM
    elif isinstance(reconciler, methods.ERM):
        # Forme fermée : projecteur orthogonal sur les prévisions cohérentes, admise
        if getattr(reconciler, "method", None) == CLOSED_ERM_METHOD:
            return
        reason = (
            f"method {reconciler.method!r} penalises the reconciliation matrix in the coordinates of the free "
            "leaves"
        )
    # Cas de la somme ascendante
    elif isinstance(reconciler, methods.BottomUp):
        reason = "BottomUp (the default reconciler) sums the free leaves, which are one choice among others"
    # Cas des réconciliateurs qui descendent les niveaux
    elif getattr(reconciler, "is_strictly_hierarchical", False):
        reason = f"{name} needs a strictly hierarchical structure, and a node with several decompositions has none"
    # Cas de tout autre réconciliateur
    else:
        reason = f"{name} is not known to give forecasts independent of the choice of the free leaves"
    raise ValueError(f"A node of the hierarchy has several decompositions and {reason}: {_ACCEPTED}")


# Fonction de contrôle d'une méthode d'intervalle face à des décompositions multiples
def check_decomposition_intervals(intervals_method: str) -> None:
    """Refuse the intervals that permute samples of the free leaves.

    Args:
        intervals_method: Method of the prediction intervals.

    Raises:
        ValueError: If ``intervals_method`` is ``'permbu'``.

    Examples:
        >>> check_decomposition_intervals('normality')
    """
    # Cas des permutations ascendantes : hiérarchie stricte exigée
    if intervals_method == PERMBU_METHOD:
        raise ValueError(
            "intervals_method='permbu' permutes samples of the leaves of a strictly hierarchical structure, and a "
            "node with several decompositions has none: use 'normality', 'bootstrap' or 'conformal'"
        )


# Fonction de calcul des résidus des décompositions
def _residuals(
    matrix: np.ndarray, nodes: np.ndarray, columns: np.ndarray, n_nodes: int, values: np.ndarray
) -> np.ndarray:
    """Residuals ``parent − Σ children`` of each decomposition row at each reconciliation column.

    Args:
        matrix: Decomposition matrix ``(n_decompositions, n_nodes)``.
        nodes: Node position of each row.
        columns: Column code of each row (date or period).
        n_nodes: Number of nodes.
        values: Value of each row.

    Returns:
        Array ``(n_decompositions, n_columns)`` of residuals.
    """
    # Grille des valeurs (nœuds × colonnes)
    grid = np.zeros((n_nodes, int(columns.max()) + 1))
    grid[nodes, columns] = values
    return matrix @ grid


# Fonction de diagnostic de la cohérence de chaque décomposition
def decomposition_diagnostics(structure: Structure, frame: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    """Measure the residual ``parent − Σ children`` of each decomposition, before and after reconciliation.

    Args:
        structure: Reconciled structure of a copy, with its decompositions
            (one entry per decomposition and temporal node in a cross-temporal
            structure, sharing the label of the decomposition).
        frame: Output of hierarchicalforecast for the copy: ``unique_id``
            (node positions as strings), ``ds``, the base models and the
            reconciled columns ``'<model>/<reconciler>'``.
        columns: Reconciled columns to measure.

    Returns:
        Frame with columns ``level`` (label of each decomposition, in the
        order of the structure), ``metric`` (mean absolute and root mean
        squared residuals, before and after) and one column per reconciled
        column.

    Examples:
        >>> from tsforecast.adapters.hierarchicalforecast._structure import tree_structure
        >>> structure = tree_structure({'a': [['b', 'c'], ['d']]})
        >>> frame = pd.DataFrame({
        ...     'unique_id': ['0', '1', '2', '3'], 'ds': pd.Timestamp('2024-01-01'),
        ...     'm': [10.0, 9.0, 4.0, 5.0], 'm/MinTrace': [9.5, 9.5, 4.5, 5.0]})
        >>> decomposition_diagnostics(structure, frame, ['m/MinTrace'])['m/MinTrace'].tolist()
        [1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0]
    """
    # Matrice des décompositions (une ligne par décomposition et nœud temporel)
    matrix = structure.decomposition_matrix()
    # Libellé de chaque ligne de la matrice, puis libellés distincts dans leur ordre
    labels = np.array([decomposition.label for decomposition in structure.decompositions], dtype=object)
    distinct = list(dict.fromkeys(labels))
    # Position du nœud et code de la colonne de réconciliation de chaque ligne
    nodes = frame["unique_id"].astype(int).to_numpy()
    codes, _ = pd.factorize(frame["ds"])
    # Dictionnaire colonne réconciliée -> valeurs des métriques, ligne par ligne du résultat
    values: Dict[str, List[float]] = {column: [] for column in columns}
    # Parcours des colonnes réconciliées : résidus de la prévision de base puis de la prévision réconciliée
    for column in columns:
        # Modèle de base de la colonne : préfixe avant le nom du réconciliateur
        base = column.split("/", 1)[0]
        # Résidus (lignes de la matrice × colonnes de réconciliation) avant et après la réconciliation
        before = _residuals(matrix, nodes, codes, structure.n_nodes, frame[base].to_numpy(dtype=np.float64))
        after = _residuals(matrix, nodes, codes, structure.n_nodes, frame[column].to_numpy(dtype=np.float64))
        # Parcours des décompositions : métriques sur toutes leurs lignes et colonnes
        for label in distinct:
            # Lignes de la matrice de la décomposition (une par nœud temporel en cross-temporel)
            rows = labels == label
            # Parcours des résidus avant puis après : écart absolu moyen, puis écart quadratique moyen
            for residuals in (before, after):
                values[column].append(float(np.mean(np.abs(residuals[rows]))))
                values[column].append(float(np.sqrt(np.mean(residuals[rows] ** 2))))
    # Ordre des métriques produit par le parcours : MAE puis RMSE, avant puis après
    order = list(_RESIDUAL_METRICS)
    # Tableau des diagnostics : une ligne par décomposition et métrique
    return pd.DataFrame(
        {
            "level": [label for label in distinct for _ in order],
            "metric": order * len(distinct),
            **values,
        }
    )


# Fonction d'insertion des diagnostics des décompositions
def insert_decomposition_rows(diagnostics: pd.DataFrame, rows: pd.DataFrame) -> pd.DataFrame:
    """Insert the decomposition rows before the overall rows of the diagnostics of hierarchicalforecast.

    Args:
        diagnostics: Diagnostics of hierarchicalforecast (``level``, ``metric``
            and one column per reconciled column), overall rows last.
        rows: Decomposition rows with the same columns.

    Returns:
        The diagnostics with the decomposition rows after the level rows and
        before the ``'Overall'`` rows, index reset.

    Examples:
        >>> levels = pd.DataFrame({'level': ['depth_0', 'Overall'], 'metric': ['m', 'm'], 'x': [1.0, 2.0]})
        >>> extra = pd.DataFrame({'level': ['a = b'], 'metric': ['m'], 'x': [0.0]})
        >>> insert_decomposition_rows(levels, extra)['level'].tolist()
        ['depth_0', 'a = b', 'Overall']
    """
    # Indicatrice des lignes de cohérence globale
    overall = (diagnostics["level"] == _OVERALL_LEVEL).to_numpy()
    # Lignes par niveau, lignes des décompositions, puis lignes globales (morceaux vides écartés)
    pieces = [diagnostics[~overall], rows[list(diagnostics.columns)], diagnostics[overall]]
    return pd.concat([piece for piece in pieces if len(piece)], ignore_index=True)
