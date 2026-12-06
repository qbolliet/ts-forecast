"""Explanations of fitted models: feature importance predictors and explanation functions.

Re-exports ``FeatureImportanceRegressor`` and ``FeatureImportanceClassifier`` (sklearn meta-estimators
that predict like a wrapped model and explain it), the functions ``global_importance``,
``local_importance``, ``shap_explanation``, ``lime_explanations`` and ``feature_lineage`` for any
fitted model, and the ``importance`` subpackage of calculators. Importing the package loads neither
shap, lime nor matplotlib.
"""
# Importation des éléments d'intérêt du module
# Méta-estimateurs
from .base import (
    BaseFeatureImportancePredictor,
    FeatureImportanceClassifier,
    FeatureImportanceRegressor,
)

# Fonctions d'explication d'un modèle entraîné
from .functions import (
    feature_lineage,
    global_importance,
    lime_explanations,
    local_importance,
    shap_explanation,
)

# Sous-paquet des calculateurs d'importance
from . import importance

# Export des éléments du module
__all__ = [
    # Méta-estimateurs
    "BaseFeatureImportancePredictor",
    "FeatureImportanceClassifier",
    "FeatureImportanceRegressor",
    # Fonctions
    "feature_lineage",
    "global_importance",
    "lime_explanations",
    "local_importance",
    "shap_explanation",
    # Sous-paquet
    "importance",
]
