"""Global feature importance calculators.

This module provides concrete implementations of global feature importance
calculators: native (model-specific), permutation, and SHAP-based methods.
"""
# Importation des modules
# Modules de base
from typing import Dict, Any, Optional, Literal, List
import numpy as np
# Sklearn
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline
# Import différé des dépendances optionnelles
from tsforecast.utils._optional import import_optional
# Import de la factory
from .protocols import ImportanceCalculatorFactory
# Modules du package
from .utils import _normalize_and_map



# Classe de calcul des importances globales
class NativeImportanceCalculator:
    """Global importance calculator using model-native methods.
    
    Uses model-specific importance attributes:
        - Random Forest: Gini impurity / mean decrease in impurity
        - XGBoost: Gain, Weight, or Cover
        - Gradient Boosting: Feature importances from ensemble
    
    Attributes:
        importance_type: Type of native importance for XGBoost ('gain', 'weight', 'cover').
        
    Example:
        ```python
        calculator = NativeImportanceCalculator(importance_type="gain")
        importances = calculator.compute(
            model=trained_rf,
            X=X_test,
            y=y_test,
            feature_names=feature_names
        )
        ```
    """
    # Initialisation
    def __init__(
        self,
        importance_type: Optional[Literal["gain", "weight", "cover", "total_gain", "total_cover"]] = None
    ):
        """Initialize native importance calculator.
        
        Args:
            importance_type: Type of importance for XGBoost models.
                If None, uses default feature_importances_ attribute.
        """
        # Instanciation des attributs
        self.importance_type = importance_type
    
    # Propriété de nom de la méthode de calcul des features importances
    @property
    def name(self) -> str:
        """Return the name of the importance calculation method."""
        return "native"
    
    @staticmethod
    def _extract_final_estimator(
        model: Any,
    ) -> Any:
        """
        Extract the final estimator from a scikit-learn Pipeline.

        Parameters
        ----------
        model : Any
            A fitted estimator or Pipeline.

        Returns
        -------
        Any
            The final estimator if ``model`` is a Pipeline, otherwise
            ``model`` itself.

        Raises
        ------
        ValueError
            If an empty Pipeline is provided.
        """
        if isinstance(model, Pipeline):

            if not model.steps:
                raise ValueError(
                    "Cannot extract an estimator from an empty Pipeline."
                )

            # The last pipeline step is conventionally the predictive model.
            return model.steps[-1][1]

        return model
    
    # Méthode de calcul des features importances
    def compute(
        self,
        model: Any,
        X: np.ndarray,
        y: np.ndarray,
        feature_names: List[str],
        **kwargs
    ) -> Dict[str, float]:
        """Compute native global feature importance.
        
        Args:
            model: Trained model with `feature_importances_` attribute.
            X: Feature matrix (not used for native importance, kept for interface).
            y: Target values (not used for native importance, kept for interface).
            feature_names: List of feature names after preprocessing.
            **kwargs: Additional parameters (ignored).
            
        Returns:
            Dictionary mapping feature names to normalized importance scores.
            
        Raises:
            AttributeError: If model doesn't have feature_importances_ attribute.
        """
        # If the model is a scikit-learn Pipeline, extract its final estimator.
        if isinstance(model, Pipeline):
            model = self._extract_final_estimator(model)

        # Cas particulier de XGBoost qui permet de recalculer des importances de différents types avec "get_score"
        if hasattr(model, "get_booster") and (self.importance_type is not None):
            # Calcul du score assocué au type d'importance
            booster = model.get_booster()
            score_dict = booster.get_score(importance_type=self.importance_type)
            
            # Conversion du dictionnaire en array ordonné
            importances = np.zeros(len(feature_names))
            for i, name in enumerate(feature_names):
                # XGBoost nomme les features f0, f1, etc. par défaut
                key = f"f{i}" if f"f{i}" in score_dict else name
                importances[i] = score_dict.get(key, 0.0)
        # Extraction des importances natives
        elif hasattr(model, "feature_importances_"):
            importances = model.feature_importances_
        else:
            raise AttributeError(
                f"Model of type {type(model).__name__} does not have "
                "feature_importances_ attribute or get_booster() method."
            )
        
        # Normalisation
        return _normalize_and_map(importances=importances, feature_names=feature_names)
    

# Classe de calcul des features importances par permutation
class PermutationImportanceCalculator:
    """Global importance calculator using permutation importance.
    
    Measures feature importance by evaluating the decrease in model performance
    when a feature's values are randomly shuffled. This is model-agnostic and
    generally more robust than native importance methods.
    
    Attributes:
        n_repeats: Number of times to shuffle each feature.
        random_state: Random seed for reproducibility.
        scoring: Scoring metric to use for evaluation.
        
    Example:
        ```python
        calculator = PermutationImportanceCalculator(n_repeats=10)
        importances = calculator.compute(
            model=trained_model,
            X=X_test,
            y=y_test,
            feature_names=feature_names
        )
        ```
    """
    # Initialisation
    def __init__(
        self,
        n_repeats: int = 10,
        random_state: int = 42,
        scoring: Optional[str] = None,
        n_jobs: int = -1
    ):
        """Initialize permutation importance calculator.
        
        Args:
            n_repeats: Number of times to shuffle each feature.
            random_state: Random seed for reproducibility.
            scoring: Scoring metric. If None, uses model's default score method.
            n_jobs: Number of parallel jobs (-1 for all CPUs).
        """
        # Instanciation des attributs
        self.n_repeats = n_repeats
        self.random_state = random_state
        self.scoring = scoring
        self.n_jobs = n_jobs
    
    # Propriété de nom de la méthode de calcul des features importances
    @property
    def name(self) -> str:
        """Return the name of the importance calculation method."""
        return "permutation"
    
    # Méthode de calcul des features importances
    def compute(
        self,
        model: Any,
        X: np.ndarray,
        y: np.ndarray,
        feature_names: list[str],
        **kwargs
    ) -> Dict[str, float]:
        """Compute permutation-based global feature importance.
        
        Args:
            model: Trained model instance.
            X: Feature matrix (preprocessed).
            y: Target values.
            feature_names: List of feature names after preprocessing.
            **kwargs: Additional parameters (ignored).
            
        Returns:
            Dictionary mapping feature names to normalized importance scores.
        """
        # Calcul des importances par permutation
        result = permutation_importance(
            model,
            X,
            y,
            n_repeats=self.n_repeats,
            random_state=self.random_state,
            scoring=self.scoring,
            n_jobs=self.n_jobs
        )
        
        # Utilisation des importances moyennes
        importances = result.importances_mean
        
        # Gestion des valeurs négatives (peuvent survenir si le shuffle améliore)
        importances = np.maximum(importances, 0)
        
        return _normalize_and_map(importances=importances, feature_names=feature_names)


# Classe de calcul des features importances à partir des valeurs de Shapeley
class SHAPGlobalCalculator:
    """Global importance calculator using aggregated SHAP values.
    
    Computes SHAP values for all samples and aggregates them (mean absolute value)
    to get global feature importance. This provides a theoretically grounded
    measure of feature contribution.
    
    Attributes:
        explainer_type: Type of SHAP explainer ('tree', 'kernel', 'linear', 'auto').
        check_additivity: Whether to verify SHAP additivity property.
        approximate: Use approximate (faster) SHAP computation for tree models.
        
    Example:
        ```python
        calculator = SHAPGlobalCalculator(algorithm="tree")
        importances = calculator.compute(
            model=trained_rf,
            X=X_test,
            y=y_test,
            feature_names=feature_names
        )
        ```
    """

    # Initialisation
    def __init__(
        self,
        algorithm: Literal["auto", "permutation", "partition", "tree", "linear"] = "auto",
        max_background_samples: int = 100,
        random_state: Optional[int] = None
    ):
        """Initialize SHAP global importance calculator.
        
        Args:
            algorithm: Algorithm hint for shap.Explainer.
            max_background_samples: Maximum samples for background data.
            random_state: random state for reproductibility
        """
        # Instanciation des attributs
        self.algorithm = algorithm
        self.max_background_samples = max_background_samples
        self.random_state = random_state
    
    # Propriété de nom de la méthode de calcul des features importances
    @property
    def name(self) -> str:
        """Return the name of the importance calculation method."""
        return "shap"
    
    # Méthode calcul des features importances à partir des valeurs de Shapeley
    def compute(
        self,
        model: Any,
        X: np.ndarray,
        y: np.ndarray,
        feature_names: list[str],
        **kwargs
    ) -> Dict[str, float]:
        """Compute SHAP-based global feature importance.
        
        Args:
            model: Trained model instance.
            X: Feature matrix (preprocessed) to compute SHAP values on.
            y: Target values (not used, kept for interface consistency).
            feature_names: List of feature names after preprocessing.
            **kwargs: Additional parameters for shap.Explainer.
            
        Returns:
            Dictionary mapping feature names to normalized importance scores.
        """
        # Préparation des données de background si nécessaire
        masker = kwargs.get("masker", None)
        if masker is None and len(X) > self.max_background_samples:
            # Sous-échantillonnage pour performance
            indices = np.random.choice(
                len(X), self.max_background_samples, replace=False
            )
            masker = X[indices]
        elif masker is None:
            masker = X
        # Suppression des clés redondantes des kwargs
        redundant_keys = np.intersect1d(["masker", "algorithm", "seed"], list(kwargs.keys())).tolist()
        for key in redundant_keys:
            del kwargs[key]
        
        # Import différé de shap, dépendance optionnelle
        shap = import_optional("shap", "explain-shap")
        # Création de l'explainer
        explainer = shap.Explainer(
            model,
            masker,
            algorithm=self.algorithm,
            seed=self.random_state,
            **kwargs
        )

        # Calcul des valeurs SHAP
        shap_values = explainer(X)
        
        # Agrégation des valeurs SHAP
        # shap_values.values peut être 2D (n_samples, n_features) ou 
        # 3D (n_samples, n_features, n_classes) pour multi-class
        if len(shap_values.values.shape) == 3:
            # Multi-classes : moyenne sur les classes puis les observations
            importances = np.abs(shap_values.values).mean(axis=(0, 2))
        else:
            # Binaire ou régression
            importances = np.abs(shap_values.values).mean(axis=0)
        
        # Normalisation
        return _normalize_and_map(importances=importances, feature_names=feature_names)


# Enregistrement des calculateurs dans la factory
ImportanceCalculatorFactory.register_global("native", NativeImportanceCalculator)
ImportanceCalculatorFactory.register_global("permutation", PermutationImportanceCalculator)
ImportanceCalculatorFactory.register_global("shap", SHAPGlobalCalculator)
