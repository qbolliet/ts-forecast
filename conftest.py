"""Repository-level pytest configuration, loaded by every run, doctests of ``tsforecast`` included.

Keeps out of the collection the modules whose doctests cannot run because an optional
third-party package they need is not installed (adapters, explanation methods).
"""
from __future__ import annotations

from importlib.util import find_spec

# Module -> paquets tiers requis par ses doctests ; un tel module n'important aucun
# paquet tiers au chargement, seule l'exécution de ses doctests dépend des paquets
_OPTIONAL_PACKAGES: dict[str, tuple[str, ...]] = {
    "tsforecast/adapters/darts.py": ("darts",),
    "tsforecast/adapters/hierarchicalforecast/adapter.py": ("hierarchicalforecast",),
    "tsforecast/adapters/sktime.py": ("sktime",),
    "tsforecast/explain/importance/global_calculators.py": ("shap",),
    "tsforecast/explain/importance/local_calculators.py": ("shap", "lime"),
}

# Modules écartés de la collecte : au moins un paquet requis absent
collect_ignore: list[str] = sorted(
    path
    for path, packages in _OPTIONAL_PACKAGES.items()
    if any(find_spec(package) is None for package in packages)
)
