"""Local feature importance calculators.

This module provides concrete implementations of local feature importance
calculators: SHAP and LIME methods for explaining individual predictions.
"""
# Importation des modules
# Modules de base
from typing import Dict, Any, Optional, List, Tuple, Literal
import numpy as np
# Import différé des dépendances optionnelles (shap, lime)
from tsforecast.utils._optional import import_optional
# Modules du package
from .protocols import ImportanceCalculatorFactory


# Classe de calcul des features importances locales
class SHAPLocalCalculator:
    """Local importance calculator using SHAP values.
    
    Computes SHAP values for individual predictions, providing a theoretically
    grounded attribution of each feature's contribution to each prediction.
    
    Supports both classification and regression tasks.
    
    Attributes:
        explainer_type: Type of SHAP explainer ('tree', 'kernel', 'linear', 'auto').
        check_additivity: Whether to verify SHAP additivity property.
        
    Example:
        ```python
        calculator = SHAPLocalCalculator(explainer_type="tree")
        local_importances = calculator.compute(
            model=trained_rf,
            X_train=X_train_processed,
            sample=sample_processed,
            feature_names=feature_names,
            sample_indices=["obs_1", "obs_2", "obs_3"]
        )
        # Returns: {"obs_1": {"feature_a": 0.3, ...}, "obs_2": {...}, ...}
        ```
    """
    
    # Initialisation
    def __init__(
        self,
        algorithm: Literal["auto", "permutation", "partition", "tree", "linear"] = "auto",
        max_background_samples: int = 100,
        random_state: Optional[int] = None
    ):
        """Initialize SHAP local importance calculator.
        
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
        """Return the name of the explanation method."""
        return "shap"
    
    # Méthode de calcul
    def compute(
        self,
        model: Any,
        X_train: np.ndarray,
        sample: np.ndarray,
        feature_names: List[str],
        sample_indices: Optional[List[str]] = None,
        **kwargs
    ) -> Dict[str, Dict[str, float]]:
        """Compute SHAP-based local feature importance.
        
        Args:
            model: Trained model instance.
            X_train: Training data (preprocessed) for background reference.
            sample: Samples to explain (preprocessed).
            feature_names: List of feature names after preprocessing.
            sample_indices: Optional identifiers for each sample.
            **kwargs: Additional parameters.
            
        Returns:
            Dictionary mapping sample indices to feature importance dictionaries.
        """
        # Liste d'indices par défaut par défaut
        if sample_indices is None:
            sample_indices = [str(i) for i in range(len(sample))]
        
        # Préparation des données de background si nécessaire
        masker = kwargs.get("masker", None)
        if masker is None and len(X_train) > self.max_background_samples:
            # Sous-échantillonnage pour performance
            indices = np.random.choice(
                len(X_train), self.max_background_samples, replace=False
            )
            masker = X_train[indices]
        elif masker is None:
            masker = X_train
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
        shap_values = explainer(sample)
        
        # Construction du dictionnaire de résultats
        local_importance = {}
        
        # Gestion des différentes formes de sortie
        if len(shap_values.values.shape) == 3:
            # Multi-classes : utilisation de la classe prédite pour chaque observation
            # shap_values.values est de la forme (n_samples, n_features, n_classes)
            predictions = model.predict(sample)
            
            for i, idx in enumerate(sample_indices):
                # Conversion de la prédiction en index de classe
                pred_class = int(predictions[i]) if hasattr(predictions[i], '__int__') else 0
                pred_class = min(pred_class, shap_values.values.shape[2] - 1)
                
                # Extraction des valeurs SHAP pour la classe prédite
                local_importance[idx] = dict(
                    zip(feature_names, shap_values.values[i, :, pred_class])
                )
        else:
            # Binaire ou régression
            # shap_values.values est de la forme (n_samples, n_features)
            for i, idx in enumerate(sample_indices):
                local_importance[idx] = dict(
                    zip(feature_names, shap_values.values[i])
                )
        
        return local_importance
    
    # Méthode de calcul des features importances d'intéractions
    def compute_interactions(
        self,
        model: Any,
        X_train: np.ndarray,
        sample: np.ndarray,
        feature_names: List[str],
        **kwargs
    ) -> np.ndarray:
        """Compute SHAP interaction values (tree models only).
        
        Interaction values show how feature pairs jointly contribute to predictions.
        Only available for tree-based models.
        
        Args:
            model: Trained tree-based model.
            X_train: Training data for background (not used for tree explainer).
            sample: Samples to compute interactions for.
            feature_names: List of feature names.
            **kwargs: Additional parameters.
            
        Returns:
            3D array of shape (n_samples, n_features, n_features) containing
            interaction values between each pair of features.
            
        Raises:
            ValueError: If model is not tree-based.
        """
        # Vérification que le modèle est tree-based
        if not hasattr(model, "get_booster") and not hasattr(model, "estimators_"):
            raise ValueError(
                "SHAP interaction values are only available for tree-based models "
                "(XGBoost, RandomForest, GradientBoosting, etc.)."
            )
        
        # Import différé de shap, dépendance optionnelle
        shap = import_optional("shap", "explain-shap")
        # Utilisation directe de TreeExplainer pour les interactions
        try:
            explainer = shap.TreeExplainer(model)
            return explainer.shap_interaction_values(sample)
        except Exception as e:
            raise ValueError(
                f"Failed to compute SHAP interactions: {str(e)}. "
                "Ensure the model is tree-based and compatible."
            )


# Classe de calcul des features importances locales à partir de la méthode LIME
class LIMELocalCalculator:
    """Local importance calculator using LIME explanations.
    
    LIME (Local Interpretable Model-agnostic Explanations) creates local
    linear approximations around predictions to explain them.
    
    **Supports both classification and regression tasks.**
    
    Features:
        - Automatic prediction function selection (predict_proba vs predict)
        - Automatic categorical feature detection
        - Comprehensive LIME configuration
    
    Attributes:
        task_type: Task type ('classification', 'regression', or 'auto').
        num_features: Number of features to include in each explanation.
        num_samples: Number of perturbation samples to generate.
        categorical_features: Indices of categorical features. If None and auto_detect_categorical is True, detects automatically.
        categorical_names: Dictionary mapping feature indices to their category names.
        auto_detect_categorical: Automatically detect categorical features if not provided.
        categorical_threshold: Max unique values to consider a feature categorical.
        random_state: Random seed for reproducibility.
        
    Example:
        ```python
        # Classification automatique
        calculator = LIMELocalCalculator(task_type="auto", num_features=10)
        local_importances = calculator.compute(
            model=trained_classifier,
            X=X_test,
            y=y_test,
            feature_names=feature_names,
            sample=sample_to_explain,
            class_names=["class_0", "class_1"]
        )
        
        # Régression avec détection automatique des catégorielles
        calculator = LIMELocalCalculator(task_type="regression")
        local_importances = calculator.compute(
            model=trained_regressor,
            X=X_test,
            y=y_test,
            feature_names=feature_names,
            sample=sample_to_explain
        )
        ```
    """
    # Initialisation
    def __init__(
        self,
        task_type: Literal["classification", "regression"],
        num_features: int = 10,
        num_samples: int = 5000,
        categorical_features: Optional[List[int]] = None,
        categorical_names: Optional[Dict[int, List[str]]] = None,
        auto_detect_categorical: bool = True,
        categorical_threshold: int = 10,
        random_state: int = 42
    ):
        """Initialize LIME local importance calculator.
        
        Args:
            task_type: Type of task. 'auto' detects from model.
            num_features: Number of features to include in explanation.
            num_samples: Number of perturbed samples to generate.
            categorical_features: Indices of categorical features. If None and auto_detect_categorical is True, detects automatically.
            categorical_names: Dictionary mapping feature indices to their category names.
            auto_detect_categorical: Automatically detect categorical features if not provided.
            categorical_threshold: Max unique values to consider a feature categorical.
            random_state: Random seed for reproducibility.
        """
        # Instanciation des attributs de configuration
        self.task_type = task_type
        self.num_features = num_features
        self.num_samples = num_samples
        self.categorical_features = categorical_features
        self.categorical_names = categorical_names
        self.auto_detect_categorical = auto_detect_categorical
        self.categorical_threshold = categorical_threshold
        self.random_state = random_state
    
    # Propriété de nom de la méthode de calcul des features importances
    @property
    def name(self) -> str:
        """Return the name of the explanation method."""
        return "lime"
    
    # Méthode auxiliaire de détection automatique des features catégorielles
    def _detect_categorical_features(
        self,
        X: np.ndarray,
        threshold: int
    ) -> Tuple[List[int], Dict[int, List[str]]]:
        """Detect categorical features based on number of unique values.
        
        A feature is considered categorical if it has fewer unique values than the threshold
        and all values are integers or the number of unique values is small.
        
        Args:
            X: Feature matrix.
            threshold: Maximum number of unique values to consider categorical.
            
        Returns:
            Tuple of (categorical_indices, categorical_names_dict).
        """
        # Initialisation de la liste des indices des colonnes catégorielles
        categorical_indices = []
        # Initialisation du dictionnaire de la liste des noms associés aux modalités des colonnes catégorielles
        categorical_names = {}
        
        # Parcours de chaque colonne
        for i in range(X.shape[1]):
            # Extraction des valeurs de la i-ème colonne
            column = X[:, i]
            # Unicisation des valeurs de la colonne
            unique_values = np.unique(column)
            
            # Critères pour considérer une feature comme catégorielle
            is_categorical = False
            
            # Critère 1 : Nombre de valeurs uniques < threshold
            if len(unique_values) <= threshold:
                # Critère 2a : Toutes les valeurs sont des entiers
                if np.all(column == column.astype(int)):
                    is_categorical = True
                # Critère 2b : Très peu de valeurs uniques (binaire ou quasi-binaire)
                elif len(unique_values) <= 5:
                    is_categorical = True
            
            # Ajout à la liste si catégorielle
            if is_categorical:
                categorical_indices.append(i)
                # Création des noms de catégories
                categorical_names[i] = [str(int(v)) if v == int(v) else str(v) 
                                       for v in sorted(unique_values)]
        
        return categorical_indices, categorical_names
    
    # Méthode auxiliaire de création de la fonction de prédiction appropriée
    def _get_predict_fn(self, model: Any, task_type: str):
        """Get the appropriate prediction function for the task type.
        
        Args:
            model: Trained model instance.
            task_type: 'classification' or 'regression'.
            
        Returns:
            Prediction function.
            
        Raises:
            ValueError: If required prediction method is not available.
        """
        # Distinction de la méthode de prédiction suivant le type de tâche
        if task_type == "classification":
            if not hasattr(model, "predict_proba"):
                raise ValueError(
                    "LIME classification requires a model with predict_proba method. "
                    f"Model of type {type(model).__name__} doesn't have this method. "
                    "Use task_type='regression' or provide a classification model."
                )
            return model.predict_proba
        else:  # regression
            if not hasattr(model, "predict"):
                raise ValueError(
                    f"Model of type {type(model).__name__} doesn't have predict method."
                )
            return model.predict
    
    # Méthode auxiliaire de nettoyage du nom de la feature renvoyée par LIME pour correspondre au nom original
    def _clean_lime_feature_name(
        self,
        lime_feature: str,
        feature_names: List[str]
    ) -> str:
        """Clean LIME feature name to match original feature name.
        
        LIME returns feature names with conditions (e.g., "age <= 30").
        This method extracts the base feature name.
        
        Args:
            lime_feature: Feature name from LIME explanation.
            feature_names: Original feature names.
            
        Returns:
            Cleaned feature name matching original names.
        """
        # Parcours des noms de features originaux
        for orig_name in feature_names:
            if orig_name in lime_feature:
                return orig_name
        
        # Fallback : extraction du premier mot
        return lime_feature.split()[0] if lime_feature else lime_feature
    
    # Méthode de calcul de la feature importance
    def compute(
        self,
        model: Any,
        X_train: np.ndarray,
        sample: np.ndarray,
        feature_names: List[str],
        sample_indices: Optional[List[str]] = None,
        class_names: Optional[List[str]] = None,
        **kwargs
    ) -> Dict[str, Dict[str, float]]:
        """Compute LIME-based local feature importance.
        
        Args:
            model: Trained classifier with `predict_proba` method.
            X_train: Training data (preprocessed) for statistical reference.
            sample: Samples to explain (preprocessed).
            feature_names: List of feature names after preprocessing.
            sample_indices: Optional identifiers for each sample.
            class_names: Optional names for target classes.
            **kwargs: Additional parameters.
            
        Returns:
            Dictionary mapping sample indices to feature importance dictionaries.
            
        Raises:
            ValueError: If model doesn't have predict_proba method.
        """
        # Identifiants par défaut
        if sample_indices is None:
            sample_indices = [str(i) for i in range(len(sample))]
        
        # Obtention de la fonction de prédiction appropriée
        predict_fn = self._get_predict_fn(model, self.task_type)
        
        # Détection des features catégorielles si nécessaire
        categorical_features = self.categorical_features
        categorical_names = self.categorical_names
        
        # Détection automatique des variables catéhorelles si elles ne sont pas renseignées
        if categorical_features is None:
            categorical_features, detected_names = self._detect_categorical_features(
                X_train, self.categorical_threshold
            )
            # Utilisation des noms détectés si aucun n'est fourni
            if categorical_names is None:
                categorical_names = detected_names
        
        # Préparation des noms de classes (classification uniquement)
        if self.task_type == "classification":
            # Noms de classes par défaut
            if class_names is None:
                # Déduction à partir du nombre de sorties
                n_classes = predict_fn(sample[:1]).shape[1]
                class_names = [f"class_{i}" for i in range(n_classes)]
        else:
            # Pour la régression, class_names est une liste avec un seul nom
            if class_names is None:
                class_names = ["prediction"]
        
        # Import différé de lime, dépendance optionnelle
        LimeTabularExplainer = import_optional("lime.lime_tabular", "explain-lime").LimeTabularExplainer
        # Création de l'explainer
        explainer = LimeTabularExplainer(
            X_train,
            feature_names=feature_names,
            class_names=class_names,
            mode=self.task_type,
            categorical_features=categorical_features,
            categorical_names=categorical_names,
            random_state=self.random_state,
            **kwargs
        )
        
        # Calcul des explications pour chaque observation
        local_importance = {}
        
        # Parcours des indices des observations à expliquer
        for i, idx in enumerate(sample_indices):
            try:
                # Génération de l'explication LIME
                explanation = explainer.explain_instance(
                    sample[i],
                    predict_fn,
                    num_features=self.num_features,
                    num_samples=self.num_samples
                )
                
                # Extraction et nettoyage des importances
                imp_dict = {}
                for lime_feature, importance in explanation.as_list():
                    feature_name = self._clean_lime_feature_name(
                        lime_feature, feature_names
                    )
                    # Agrégation si plusieurs conditions pour la même feature
                    if feature_name in imp_dict:
                        imp_dict[feature_name] += importance
                    else:
                        imp_dict[feature_name] = importance
                
                local_importance[idx] = imp_dict
                
            except Exception as e:
                # Gestion des erreurs pour observations problématiques
                local_importance[idx] = {"_error": str(e)}
        
        return local_importance


# Enregistrement des calculateurs dans la factory
ImportanceCalculatorFactory.register_local("shap", SHAPLocalCalculator)
ImportanceCalculatorFactory.register_local("lime", LIMELocalCalculator)
