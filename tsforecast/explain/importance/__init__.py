"""Feature importance calculators subpackage.

This subpackage provides calculators for computing global and local
feature importance using various methods (native, permutation, SHAP, LIME).

Exports:
    Protocols:
        - GlobalImportanceCalculator: Protocol for global importance methods
        - LocalImportanceCalculator: Protocol for local importance methods
        - ImportanceCalculatorFactory: Factory for creating calculators
    
    Global Calculators:
        - NativeImportanceCalculator: Model-specific (Gini, Gain)
        - PermutationImportanceCalculator: Model-agnostic permutation
        - SHAPGlobalCalculator: Aggregated SHAP values
    
    Local Calculators:
        - SHAPLocalCalculator: SHAP values for individual predictions
        - LIMELocalCalculator: LIME explanations (classification only)
"""
# Importation des éléments d'intérêt du module
# Protocoles
from .protocols import (
    GlobalImportanceCalculator,
    LocalImportanceCalculator,
    ImportanceCalculatorFactory
)
# Méthodes de calcul des features importances globales
from .global_calculators import (
    NativeImportanceCalculator,
    PermutationImportanceCalculator,
    SHAPGlobalCalculator
)
# Méthode de calcul des features importances locales
from .local_calculators import (
    SHAPLocalCalculator,
    LIMELocalCalculator
)

# Exportation des éléments au niveau du module
__all__ = [
    # Protocols
    "GlobalImportanceCalculator",
    "LocalImportanceCalculator",
    "ImportanceCalculatorFactory",
    # Global calculators
    "NativeImportanceCalculator",
    "PermutationImportanceCalculator",
    "SHAPGlobalCalculator",
    # Local calculators
    "SHAPLocalCalculator",
    "LIMELocalCalculator",
]
