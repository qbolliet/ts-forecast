"""Temporal hierarchies of ``HierarchicalForecastAdapter``: summing matrices and index reading.

``temporal_structure`` builds the summing matrix of one period of the most
aggregated level of a temporal hierarchy and ``cross_structure`` the Kronecker
product of a cross-sectional and a temporal structure; ``read_temporal_index``
and ``detect_fine_frequency`` read the temporal level and the fine grid of an
index layout. The calendar itself (``TemporalSpec``, ``parse_temporal_hierarchy``,
``TemporalCalendar``) lives in :mod:`tsforecast.utils.time` and is re-exported
here. Pure numpy and pandas: no third-party package is imported.
"""
# Importation des modules
# Modules de base
from dataclasses import dataclass
from typing import Any, List, NamedTuple

# Modules de manipulation de données
import numpy as np

# tsforecast
from tsforecast.adapters._base import TemporalLayout
from tsforecast.adapters.hierarchicalforecast._structure import Decomposition, Structure, _make_structure
from tsforecast.utils.time import (
    TemporalCalendar,
    TemporalPlacement,
    TemporalSpec,
    fine_frequency,
    parse_temporal_hierarchy,
    temporal_level_codes,
)

# Calendrier des hiérarchies temporelles, réexporté pour l'adapter
__all__ = [
    "CROSS_LEVEL_SEPARATOR",
    "TEMPORAL_NODE_SEPARATOR",
    "CrossStructure",
    "TemporalCalendar",
    "TemporalIndex",
    "TemporalPlacement",
    "TemporalSpec",
    "cross_structure",
    "detect_fine_frequency",
    "parse_temporal_hierarchy",
    "read_temporal_index",
    "temporal_structure",
]

# Séparateur des noms de niveaux croisés (convention de get_cross_temporal_tags) : '<cs>//<te>'
CROSS_LEVEL_SEPARATOR = "//"
# Séparateur du nom d'un nœud temporel : '<niveau>-<rang dans la période>'
TEMPORAL_NODE_SEPARATOR = "-"


# Fonction de construction de la structure d'une période
def temporal_structure(spec: TemporalSpec) -> Structure:
    """Build the summing matrix of one period of the most aggregated level.

    Node ``j`` of a level covering ``n`` steps sums the fine steps ``j * n``
    to ``(j + 1) * n - 1`` of the period; it is named ``'<level>-<j + 1>'``.

    Args:
        spec: Temporal hierarchy.

    Returns:
        The structure: levels most aggregated first, the fine steps last.

    Examples:
        >>> structure = temporal_structure(parse_temporal_hierarchy({'year': 4, 'semester': 2, 'quarter': 1}))
        >>> structure.node_keys[:3]
        ('year-1', 'semester-1', 'semester-2')
        >>> structure.summing[:3].astype(int).tolist()
        [[1, 1, 1, 1], [1, 1, 0, 0], [0, 0, 1, 1]]
    """
    # Nombre de pas fins d'une période
    period = spec.period_steps
    # Clé, niveau et ligne de la matrice de chaque nœud
    keys: List[str] = []
    node_levels: List[int] = []
    rows: List[np.ndarray] = []
    # Parcours des niveaux, du plus agrégé au plus fin, puis de leurs nœuds dans la période
    for position, (name, step) in enumerate(zip(spec.levels, spec.steps)):
        for rank in range(period // step):
            # Pas fins sommés par le nœud
            row = np.zeros(period)
            row[rank * step:(rank + 1) * step] = 1.0
            keys.append(f"{name}{TEMPORAL_NODE_SEPARATOR}{rank + 1}")
            node_levels.append(position)
            rows.append(row)
    # Construction de la structure (le niveau le plus fin forme le bloc identité final)
    return _make_structure(keys, np.vstack(rows), spec.levels, node_levels)


# Classe de la structure croisée d'une copie
@dataclass(frozen=True, eq=False)
class CrossStructure:
    """Kronecker product of a cross-sectional and a temporal structure.

    Attributes:
        structure: Cross-temporal structure: node keys ``(cs_key, te_key)``,
            levels ``'<cs level>//<te level>'``.
        cross_section: Cross-sectional structure of the copy.
        positions: Position in ``structure`` of the node ``(i, j)`` at index
            ``i * n_temporal + j`` (``i``: cross-sectional node, ``j``:
            temporal node; read-only ``np.intp`` array).
    """

    # Structure croisée
    structure: Structure
    # Structure cross-section de la copie
    cross_section: Structure
    # Position du nœud croisé (i, j) à l'indice i * n_temporel + j
    positions: np.ndarray


# Fonction de construction de la structure cross-temporelle
def cross_structure(cross_section: Structure, temporal: Structure) -> CrossStructure:
    """Build the cross-temporal structure ``S_cs ⊗ S_te`` of one period.

    Row ``(i, j)`` sums the bottom cross-sectional nodes of ``i`` over the fine
    steps of ``j``. Rows are reordered so that the aggregates come first
    (grouped by cross level, cross-sectional level first) and the pairs
    (bottom node, fine step) last, in the order of the columns of the
    Kronecker product: the last rows form an identity matrix. With free
    cross-sectional leaves (several decompositions of a node), the product
    spans the forecasts coherent in both dimensions all the same, and each
    decomposition is repeated on every temporal node.

    Args:
        cross_section: Cross-sectional structure.
        temporal: Temporal structure.

    Returns:
        The cross structure and the position of each pair of nodes.

    Examples:
        >>> from tsforecast.adapters.hierarchicalforecast._structure import tree_structure
        >>> te = temporal_structure(parse_temporal_hierarchy({'year': 2, 'half': 1}))
        >>> cross = cross_structure(tree_structure({'t': ['x', 'y']}), te)
        >>> cross.structure.levels
        ('depth_0//year', 'depth_0//half', 'depth_1//year', 'depth_1//half')
        >>> cross.structure.node_keys[:2], cross.structure.summing.shape
        ((('t', 'year-1'), ('t', 'half-1')), (9, 4))
    """
    # Nombre de nœuds et de feuilles de chaque dimension
    n_cs, n_te = cross_section.n_nodes, temporal.n_nodes
    bottom_cs = np.arange(n_cs) >= n_cs - cross_section.n_bottom
    bottom_te = np.arange(n_te) >= n_te - temporal.n_bottom
    # Matrice de Kronecker : ligne i * n_te + j, colonne (feuille cs, pas fin)
    summing = np.kron(cross_section.summing, temporal.summing)
    # Niveau croisé de chaque couple : niveau cs majeur, niveau temporel mineur
    n_te_levels = len(temporal.levels)
    pair_levels = (cross_section.node_levels[:, None] * n_te_levels + temporal.node_levels[None, :]).ravel()
    # Couples formant le bloc identité : feuille cs et pas fin
    pair_bottom = (bottom_cs[:, None] & bottom_te[None, :]).ravel()
    # Ordre des lignes : agrégats triés (stable) par niveau croisé, puis couples du bloc identité
    aggregates = np.flatnonzero(~pair_bottom)
    order = np.concatenate([aggregates[np.argsort(pair_levels[aggregates], kind="stable")], np.flatnonzero(pair_bottom)])
    # Position de chaque couple dans l'ordre retenu
    positions = np.empty(len(order), dtype=np.intp)
    positions[order] = np.arange(len(order))
    positions.setflags(write=False)
    # Clé (nœud cs, nœud temporel) de chaque couple, dans l'ordre de Kronecker
    pair_keys = [(cs_key, te_key) for cs_key in cross_section.node_keys for te_key in temporal.node_keys]
    # Noms des niveaux croisés
    levels = [
        f"{cs_level}{CROSS_LEVEL_SEPARATOR}{te_level}"
        for cs_level in cross_section.levels
        for te_level in temporal.levels
    ]
    # Décompositions cross-section répétées sur chaque nœud temporel, aux positions des couples
    decompositions = [
        Decomposition(
            decomposition.label,
            int(positions[decomposition.parent * n_te + j]),
            tuple(int(positions[child * n_te + j]) for child in decomposition.children),
        )
        for decomposition in cross_section.decompositions
        for j in range(n_te)
    ]
    # Construction de la structure croisée
    structure = _make_structure(
        [pair_keys[pair] for pair in order], summing[order], levels, pair_levels[order], decompositions
    )
    return CrossStructure(structure=structure, cross_section=cross_section, positions=positions)


# Classe de lecture du niveau temporel d'un index
class TemporalIndex(NamedTuple):
    """Temporal level of an index read against a temporal hierarchy.

    Attributes:
        position: Position of the temporal level among the non-date levels.
        entity_levels: Temporal level code of each distinct entity of the
            layout (``np.intp`` array).
        row_levels: Temporal level code of each row (``np.intp`` array).
    """

    # Position du niveau temporel parmi les niveaux non date
    position: int
    # Code du niveau temporel de chaque entité distincte
    entity_levels: np.ndarray
    # Code du niveau temporel de chaque ligne
    row_levels: np.ndarray


# Fonction de lecture du niveau temporel d'un index
def read_temporal_index(layout: TemporalLayout, spec: TemporalSpec, temporal_level: Any = None) -> TemporalIndex:
    """Read the temporal level of each row.

    Args:
        layout: Layout of the index; its entity levels hold the temporal level.
        spec: Temporal hierarchy.
        temporal_level: Name or position of the temporal level among the
            non-date levels; None for the level just before the date.

    Returns:
        The position of the temporal level and the level code of each entity
        and row.

    Raises:
        ValueError: If the index has no level besides the date, if
            ``temporal_level`` is unknown, or if a label is not a level of
            ``spec``.
    """
    # Position du niveau temporel et code du niveau de chaque entité distincte
    position, entity_levels = temporal_level_codes(layout.entity_names, layout.entities, spec, temporal_level)
    # Diffusion aux lignes par les codes d'entité
    return TemporalIndex(position=position, entity_levels=entity_levels, row_levels=entity_levels[layout.codes])


# Fonction de détection de la grille fine
def detect_fine_frequency(layout: TemporalLayout, row_levels: np.ndarray, spec: TemporalSpec) -> str:
    """Detect the grid of the rows of the finest temporal level.

    Args:
        layout: Layout of the index.
        row_levels: Temporal level code of each row.
        spec: Temporal hierarchy.

    Returns:
        Pandas alias of the fine grid.

    Raises:
        ValueError: If no series of the finest level has a detectable regular
            grid, or if the series are on different grids.
    """
    # Détection sur les séries du niveau fin, une série par entité
    return fine_frequency(layout.dates, layout.codes, row_levels, spec)
