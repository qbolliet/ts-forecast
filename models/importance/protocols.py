"""Protocols for feature importance calculation.

This module defines the interfaces (protocols) for global and local feature
importance calculators using structural subtyping.
"""
# Importation des modules
# Modules de base
from typing import Protocol, Dict, Any, Optional, runtime_checkable
import numpy as np


# Protocole de calcul des features imortances globales
@runtime_checkable
class GlobalImportanceCalculator(Protocol):
    """Protocol for global feature importance calculators.
    
    Global importance provides an overall ranking of feature contributions
    across the entire dataset or model.
    
    Implementations:
        - NativeImportanceCalculator: Uses model-specific methods (Gini, Gain)
        - PermutationImportanceCalculator: Model-agnostic permutation importance
        - SHAPGlobalCalculator: Aggregated SHAP values
    """
    # Méthode de calcul des features importances
    def compute(
        self,
        model: Any,
        X: np.ndarray,
        y: np.ndarray,
        feature_names: list[str],
        **kwargs
    ) -> Dict[str, float]:
        """Compute global feature importance.
        
        Args:
            model: Trained model instance.
            X: Feature matrix (preprocessed).
            y: Target values.
            feature_names: List of feature names after preprocessing.
            **kwargs: Additional calculator-specific parameters.
            
        Returns:
            Dictionary mapping feature names to their importance scores.
            Scores should be normalized to sum to 1.0.
        """
        ...
    
    # Nom de la méthode de calcul des features importances
    @property
    def name(self) -> str:
        """Return the name of the importance calculation method."""
        ...
    

# Protocole de calcul des features importances locales
@runtime_checkable
class LocalImportanceCalculator(Protocol):
    """Protocol for local feature importance calculators.
    
    Local importance explains individual predictions by attributing
    contributions to each feature for specific samples.
    
    Implementations:
        - SHAPLocalCalculator: SHAP values for individual predictions
        - LIMELocalCalculator: LIME explanations (classifiers only)
    """
    # Méthode de calcul des features importances
    def compute(
        self,
        model: Any,
        X_train: np.ndarray,
        sample: np.ndarray,
        feature_names: list[str],
        sample_indices: Optional[list[str]] = None,
        **kwargs
    ) -> Dict[str, Dict[str, float]]:
        """Compute local feature importance for given samples.
        
        Args:
            model: Trained model instance.
            X_train: Training data (preprocessed) for background/reference.
            sample: Samples to explain (preprocessed).
            feature_names: List of feature names after preprocessing.
            sample_indices: Optional identifiers for each sample.
            **kwargs: Additional calculator-specific parameters.
            
        Returns:
            Dictionary mapping sample indices to feature importance dictionaries.
            Each inner dictionary maps feature names to their contribution scores.
        """
        ...
        
    # Nom de la méthode de calcul des features importances
    @property
    def name(self) -> str:
        """Return the name of the explanation method."""
        ...


# Factory de calcul des features importances
class ImportanceCalculatorFactory:
    """Factory for creating importance calculators.
    
    This factory provides a unified interface for instantiating the appropriate
    calculator based on method name and model/task compatibility.
    
    Example:
        ```python
        factory = ImportanceCalculatorFactory()
        
        # Récupération d'un calculateur global
        global_calc = factory.get_global_calculator(
            method="shap"
        )
        
        # Récupération d'un calculateur local
        local_calc = factory.get_local_calculator(
            method="lime"
            task_type="classification"
        )
        ```
    """
    
    # Registre des calculateurs globaux disponibles
    _global_calculators: Dict[str, type] = {}
    # Registre des calculateurs locaux disponibles
    _local_calculators: Dict[str, type] = {}
    
    # Méthode d'ajout d'une méthode au registre des méthodes globales
    @classmethod
    def register_global(cls, name: str, calculator_class: type) -> None:
        """Register a global importance calculator.
        
        Args:
            name: Method name identifier (e.g., 'native', 'shap').
            calculator_class: Class implementing GlobalImportanceCalculator.
        """
        cls._global_calculators[name] = calculator_class
    
    # Méthode d'ajout d'une méthode au registre des méthodes locales
    @classmethod
    def register_local(cls, name: str, calculator_class: type) -> None:
        """Register a local importance calculator.
        
        Args:
            name: Method name identifier (e.g., 'shap', 'lime').
            calculator_class: Class implementing LocalImportanceCalculator.
        """
        cls._local_calculators[name] = calculator_class
    
    # Méthode d'extraction d'un calculateur de features importances globales
    @classmethod
    def get_global_calculator(
        cls,
        method: str,
        **kwargs
    ) -> GlobalImportanceCalculator:
        """Get a global importance calculator instance.
        
        Args:
            method: Method name ('native', 'permutation', 'shap').
            **kwargs: Additional parameters for the calculator.
            
        Returns:
            Configured GlobalImportanceCalculator instance.
            
        Raises:
            ValueError: If method is unknown or incompatible with model type.
        """
        # Vérification que le calculateur demandé est bien enregistré parmi les calculateurs globaux
        if method not in cls._global_calculators:
            available = list(cls._global_calculators.keys())
            raise ValueError(
                f"Unknown global importance method: '{method}'. "
                f"Available methods: {available}"
            )
        # Extraction du calculateur
        calculator = cls._global_calculators[method](**kwargs)
    
        return calculator
    
    # Méthode d'extraction d'un calculateur de features importances locales
    @classmethod
    def get_local_calculator(
        cls,
        method: str,
        task_type: str,
        **kwargs
    ) -> LocalImportanceCalculator:
        """Get a local importance calculator instance.
        
        Args:
            method: Method name ('shap', 'lime').
            task_type: Either 'classification' or 'regression'.
            **kwargs: Additional parameters for the calculator.
            
        Returns:
            Configured LocalImportanceCalculator instance.
            
        Raises:
            ValueError: If method is unknown or incompatible with model/task type.
        """
        # Vérification que le calculateur demandé est bien enregistré parmi les calculateurs locaux
        if method not in cls._local_calculators:
            available = list(cls._local_calculators.keys())
            raise ValueError(
                f"Unknown local importance method: '{method}'. "
                f"Available methods: {available}"
            )

        # Ajout de task_type dans les kwargs pour LIME
        if method == "lime":
            kwargs["task_type"] = task_type
        
        # Extraction du calculateur
        calculator = cls._local_calculators[method](**kwargs)
        
        return calculator
    
    # Méthode d'énumération des méthodes de calcul des features importances globales
    @classmethod
    def list_global_methods(cls) -> list[str]:
        """List all registered global importance methods."""
        return list(cls._global_calculators.keys())
    
    # Méthode d'énumération des méthodes de calcul des features importances locales
    @classmethod
    def list_local_methods(cls) -> list[str]:
        """List all registered local importance methods."""
        return list(cls._local_calculators.keys())
