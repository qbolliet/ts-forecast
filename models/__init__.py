"""Feature importance predictors package.

This package provides a unified interface for training machine learning models
and computing feature importance at both global and local levels.

Architecture:
    - Classifiers support SHAP and LIME for local explanations
    - Regressors support only SHAP (LIME not available for regression)
    - Model-specific classes (RF, XGBoost) support native importance
    - Generic classes support permutation and SHAP (model-agnostic)
"""
# Importation des éléments d'intérêt du module
# Base classes
from .base import (
    BaseFeatureImportancePredictor,
    FeatureImportanceClassifier,
    FeatureImportanceRegressor
)

# Graphiques
from .graphs import (
    BaseVisualizer,
    SHAPVisualizer,
    LIMEVisualizer,
    FeatureImportanceVisualizer
)

# Sous-module de calcul des features importances
from . import importance

# Export des éléments du module
__all__ = [
    # Base classes
    "BaseFeatureImportancePredictor",
    "FeatureImportanceClassifier",
    "FeatureImportanceRegressor",
    # Graphiques
    "BaseVisualizer",
    "SHAPVisualizer",
    "LIMEVisualizer",
    "FeatureImportanceVisualizer",
    # Sous-module
    "importance",
]