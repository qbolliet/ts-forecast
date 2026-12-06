"""Repository-level pytest configuration, loaded by every run, doctests of ``tsforecast`` included.

Keeps out of the collection the modules and the doctests that cannot run because an optional
third-party package they need is not installed (adapters, explanation methods).
"""
from __future__ import annotations

from importlib.util import find_spec
from typing import Any

# Module -> paquets tiers requis par ses doctests ; un tel module n'important aucun
# paquet tiers au chargement, seule l'exécution de ses doctests dépend des paquets
_OPTIONAL_PACKAGES: dict[str, tuple[str, ...]] = {
    "tsforecast/adapters/darts.py": ("darts",),
    "tsforecast/adapters/hierarchicalforecast/adapter.py": ("hierarchicalforecast",),
    "tsforecast/adapters/sktime.py": ("sktime",),
    "tsforecast/explain/importance/global_calculators.py": ("shap",),
    "tsforecast/explain/importance/local_calculators.py": ("shap",),
}

# Doctest (nom qualifié) -> paquets tiers requis, pour les fonctions d'un module dont les autres
# doctests ne demandent aucun paquet tiers
_OPTIONAL_DOCTESTS: dict[str, tuple[str, ...]] = {
    "tsforecast.explain.functions.local_importance": ("shap",),
    "tsforecast.explain.functions.shap_explanation": ("shap",),
    "tsforecast.explain.functions.lime_explanations": ("lime",),
}

# Modules écartés de la collecte : au moins un paquet requis absent
collect_ignore: list[str] = sorted(
    path
    for path, packages in _OPTIONAL_PACKAGES.items()
    if any(find_spec(package) is None for package in packages)
)

# Doctests écartés de la collecte : au moins un paquet requis absent
_ABSENT_DOCTESTS: tuple[str, ...] = tuple(
    name
    for name, packages in _OPTIONAL_DOCTESTS.items()
    if any(find_spec(package) is None for package in packages)
)


# Hook de retrait des doctests dont un paquet tiers requis est absent
def pytest_collection_modifyitems(config: Any, items: list[Any]) -> None:
    """Deselect the doctests of ``_ABSENT_DOCTESTS``, so that they are collected with their extra only."""
    # Cas où aucun doctest n'est à écarter
    if not _ABSENT_DOCTESTS:
        return
    # Doctests gardés et écartés, un doctest se nommant par sa fonction qualifiée
    kept, deselected = [], []
    # Parcours des éléments collectés : seuls les doctests de la liste sont écartés
    for item in items:
        (deselected if getattr(item, "dtest", None) is not None and item.name in _ABSENT_DOCTESTS else kept).append(item)
    # Cas d'éléments écartés : signalés à pytest
    if deselected:
        config.hook.pytest_deselected(items=deselected)
        items[:] = kept
