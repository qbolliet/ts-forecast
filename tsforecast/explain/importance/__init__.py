"""Feature importance calculators and their protocols.

Re-exports the protocols ``GlobalImportanceCalculator`` and ``LocalImportanceCalculator``, the
registry ``ImportanceCalculatorFactory``, the global calculators (``NativeImportanceCalculator``,
``PermutationImportanceCalculator``, ``SHAPGlobalCalculator``) and the local ones
(``SHAPLocalCalculator``, ``LIMELocalCalculator``). shap and lime are imported when a calculator
needs them, never at import.
"""
# Importation des éléments d'intérêt du module
# Protocoles et registre
from .protocols import (
    GlobalImportanceCalculator,
    ImportanceCalculatorFactory,
    LocalImportanceCalculator,
)

# Calculateurs d'importance globale
from .global_calculators import (
    NativeImportanceCalculator,
    PermutationImportanceCalculator,
    SHAPGlobalCalculator,
)

# Calculateurs d'importance locale
from .local_calculators import (
    LIMELocalCalculator,
    SHAPLocalCalculator,
)

# Exportation des éléments au niveau du module
__all__ = [
    # Protocoles et registre
    "GlobalImportanceCalculator",
    "LocalImportanceCalculator",
    "ImportanceCalculatorFactory",
    # Calculateurs globaux
    "NativeImportanceCalculator",
    "PermutationImportanceCalculator",
    "SHAPGlobalCalculator",
    # Calculateurs locaux
    "SHAPLocalCalculator",
    "LIMELocalCalculator",
]
