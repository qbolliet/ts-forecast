"""Base classes for feature importance predictors.

This module provides the foundation for all predictor classes with clear
separation between classifiers and regressors, and flexible importance
calculation through composition.

Note on StackingRegressor/StackingClassifier:
    These meta-estimators can be used to compute feature importances for
    ensemble predictions. However, there are limitations:
    
    - Global importance: Only reflects the final estimator's view of base
      predictions, not original features (unless passthrough=True)
    - Per-model importance: Not directly available through the stacking API
    
    Workaround for decomposing importances:
        If you have individual model importances and final estimator importances,
        you can approximate original feature importances by:
        
        1. Compute importance of each base model: I_m(f) for model m, feature f
        2. Compute importance of final estimator: I_final(m) for prediction m
        3. Weighted combination: I_combined(f) = sum_m [I_final(m) * I_m(f)]
        
        This gives an approximate attribution of final predictions to original
        features, though it assumes linear importance composition which may not
        hold for complex meta-models.
"""
# Importation des modules standards
from abc import ABC
from typing import Dict, List, Optional, Any, Tuple, Union

# Modules de data science
import numpy as np
import pandas as pd

# Sklearn
from sklearn.base import BaseEstimator, MetaEstimatorMixin, ClassifierMixin, RegressorMixin, is_classifier
from sklearn.utils.validation import check_is_fitted
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

# Modules du package
# Logger
from ..utils.logger import _init_logger
# Features importances
from .importance.protocols import ImportanceCalculatorFactory


# Classe de base pour tous les prédicteurs avec des features importances
class BaseFeatureImportancePredictor(MetaEstimatorMixin, BaseEstimator, ABC):
    """Abstract base class for all feature importance predictors.
    
    This class provides common functionality for data preprocessing, model
    training, and feature importance computation. It inherits from sklearn's
    BaseEstimator for full compatibility with sklearn utilities (grid search,
    pipelines, etc.).
    
    The predictor supports:
    - Any sklearn-compatible estimator or Pipeline
    - Multiple importance methods computed simultaneously
    - Feature importance at different preprocessing stages
    - Memory-efficient computation (data passed as arguments)
    
    Attributes:
        model: ML model or Pipeline (estimator or full pipeline).
        global_importance_methods: Methods for computing global importance.
        local_importance_methods: Methods for computing local importance.
        preprocessing_step: Name of preprocessing step for importance calculation.
        test_size: Proportion of data for test set.
        random_state: Random seed for reproducibility.
        verbose: Whether to log detailed information.
        
    Example:
        ```python
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.preprocessing import StandardScaler
        from sklearn.pipeline import Pipeline
        
        # Option 1: Modèle simple
        predictor = Classifier(
            model=RandomForestClassifier(n_estimators=100),
            global_importance_methods=["native", "shap"],
            local_importance_methods=["lime"]
        )
        
        # Option 2: Pipeline complète
        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('model', RandomForestClassifier())
        ])
        predictor = Classifier(
            model=pipeline,
            global_importance_methods=["permutation"]
        )
        
        # Entraînement
        predictor.fit(X, y, column_types)
        
        # Importances globales (sur données de test)
        global_imp = predictor.get_global_importance(X_test, y_test)
        # {'native': {'feat_a': 0.35, ...}, 'shap': {'feat_a': 0.28, ...}}
        
        # Importances locales
        local_imp = predictor.get_local_importance(
            sample_df, X_train, preprocessing_step='scaler'
        )
        ```
    """
    
    # Initialisation
    def __init__(
        self,
        model: Union[Any, Pipeline],
        global_importance_methods: Union[str, List[str]] = "permutation",
        local_importance_methods: Optional[Union[str, List[str]]] = None,
        random_state: int = 42,
        verbose: bool = False,
        log_filename: Optional[str] = None
    ):
        """Initialize the base predictor.
        
        Args:
            model: Sklearn-compatible estimator or Pipeline. If Pipeline, assumes
                all steps except the last are transformers and the last is the
                estimator.
            global_importance_methods: Method(s) for global feature importance.
                Can be a string or list of strings from:
                - 'native': Use model's feature_importances_ attribute (if available)
                - 'permutation': Permutation-based importance
                - 'shap': SHAP values
            local_importance_methods: Method(s) for local feature importance.
                Can be a string, list of strings, or None. Available methods
                depend on task type (see subclasses).
            random_state: Random seed for reproducibility.
            verbose: If True, logs detailed information during operations.
            log_filename: Path to log file. If None, logs only to console.
        """        
        # Décomposition du modèle (Pipeline ou estimateur simple)
        self.model = model
        
        # Paramètres de configuration
        self.random_state = random_state
        self.verbose = verbose
        
        # Initialisation du logger
        self._logger = _init_logger(
            f"{self.__class__.__name__}_{id(self)}", 
            log_filename
        )

        # Conversion des méthodes en listes pour uniformité
        self.global_importance_methods = (
            [global_importance_methods] 
            if isinstance(global_importance_methods, str) 
            else global_importance_methods
        )
        self.local_importance_methods = (
            [local_importance_methods] 
            if isinstance(local_importance_methods, str) 
            else (local_importance_methods or [])
        )
        
        # Validation des méthodes demandées
        self._validate_importance_methods(
            self.global_importance_methods, 
            self.local_importance_methods
        )

        # Logging de l'initialisation
        if self.verbose:
            self._logger.info(f"Initialization of {self.__class__.__name__}")
            self._logger.info(f"  - Global methods: {self.global_importance_methods}")
            self._logger.info(f"  - Local methods: {self.local_importance_methods}")
            self._logger.info(f"  - Model type: {type(self.model).__name__}")
            if isinstance(self.model, Pipeline):
                self._logger.info(f"  - Pipeline with {len(self.model.steps)} steps")

        # Attributs créés lors du fit (pour compatibilité avec sklearn)
        self.feature_names_in_: Optional[List[str]] = None
        self.n_features_in_: Optional[int] = None
        self.pipeline_: Optional[Pipeline] = None
        self.column_transformer_: Optional[ColumnTransformer] = None
        
        # Calculateurs d'importance (initialisés lors du fit)
        self._global_calculators: Dict[str, Any] = {}
        self._local_calculators: Dict[str, Any] = {}
    
    # Méthode auxiliaire de validation des méthodes de calcul des features importances données en paramètres
    def _validate_importance_methods(
        self,
        global_methods: List[str],
        local_methods: List[str]
    ) -> None:
        """Validate requested feature importance methods.
        
        Args:
            global_methods: List of global importance methods.
            local_methods: List of local importance methods.
            
        Raises:
            ValueError: If a method is not valid for this predictor type.
        """
        # Logging du début de validation
        if self.verbose:
            self._logger.info("Validation of requested feature importance methods")

        # Validation des méthodes globales
        # Liste des méthodes globales valides
        valid_global_methods = ImportanceCalculatorFactory.list_global_methods()
        # Parcours des méthodes
        for method in global_methods:
            if method not in valid_global_methods:
                # Logging de l'erreur
                if self.verbose:
                    self._logger.error(
                        f"Invalid global importance method: '{method}'. "
                        f"Valid global methods are: {valid_global_methods}"
                    )
                # Erreur
                raise ValueError(
                    f"Invalid global importance method: '{method}'. "
                    f"Valid methods: {valid_global_methods}"
                )
        
        # Validation des méthodes locales
        # Liste des méthodes locales valides
        valid_local_methods = ImportanceCalculatorFactory.list_local_methods()
        # Parcours des méthodes
        for method in local_methods:
            if method not in valid_local_methods:
                # Logging de l'erreur
                if self.verbose:
                    self._logger.error(
                        f"Invalid local importance method: '{method}'. "
                        f"Valid local methods are: {valid_local_methods}"
                    )
                # Erreur
                raise ValueError(
                    f"Invalid local importance method: '{method}'. "
                    f"Valid methods are : {valid_local_methods}"
                )
        
        # Logging de validation réussie
        if self.verbose:
            self._logger.info("Successful validation of feature importance methods")
    
    # Méthode auxiliaire de séparation des étapes de preprocessing et d'estimateur dans une Pipeline
    def _extract_estimator_and_pipeline(
        self, 
        model: Union[Any, Pipeline]
    ) -> Tuple[Any, Optional[Pipeline]]:
        """Extract estimator and preprocessing pipeline from model.
        
        If the model is a Pipeline, extracts the final estimator and the
        preprocessing steps. Otherwise, returns the model as is.
        
        Args:
            model: Sklearn model or Pipeline.
            
        Returns:
            Tuple (estimator, preprocessing pipeline or None).
        """
        # Logging du début d'extraction
        if self.verbose:
            self._logger.info("Extraction of estimator and preprocessing pipeline")

        # Distinction suivant le type du modèle
        if isinstance(model, Pipeline):
            # Logging pour Pipeline
            if self.verbose:
                self._logger.info(f"  - Model type is Pipeline with {len(model.steps)} steps")
                for i, (name, step) in enumerate(model.steps):
                    self._logger.info(f"    * Step {i}: {name} ({type(step).__name__})")
            
            # Extraction de l'estimateur (dernière étape)
            estimator = model.steps[-1][1]
            
            # Création du pipeline de preprocessing (toutes les étapes sauf la dernière)
            if len(model.steps) > 1:
                preprocessing_pipeline = Pipeline(model.steps[:-1])
                # Logging
                if self.verbose:
                    self._logger.info(f"  - Preprocessing pipeline created with {len(preprocessing_pipeline.steps)} steps")
            else:
                preprocessing_pipeline = None
                # Logging
                if self.verbose:
                    self._logger.info("  - No preprocessing detected")
            
            return estimator, preprocessing_pipeline
        else:
            # Logging pour modèle simple
            if self.verbose:
                self._logger.info(f"  - Simple model of type {type(model).__name__}")
                self._logger.info("  - No preprocessing detected")
            
            # Modèle simple sans preprocessing
            return model, None
    
    # Méthode auxiliaire d'extraction des noms des features transformées
    def _get_transformed_feature_names(
        self,
        step_name: Optional[str] = None
    ) -> List[str]:
        """Retrieve feature names after transformation.
        
        Args:
            step_name: Name of preprocessing step. If None, uses the last
                transformation step.
                
        Returns:
            List of transformed feature names.
        """
        # Distinction de l'étape originale
        if step_name == 'original':
            return self.feature_names_in_

        # S'il n'y a pas de pipeline de transformation
        if self._preprocessing_pipeline is None:
            return self.feature_names_in_
        
        # Détermination de l'étape de transformation
        if step_name is None:
            # Dernière étape de transformation
            transformer = None
            for name, step in self._preprocessing_pipeline.steps:
                if name != 'model':
                    transformer = step
        else:
            # Étape spécifique
            transformer = self._preprocessing_pipeline.named_steps[step_name]
        
        # Cas où le transformer n'est pas spécifié
        if transformer is None:
            return self.feature_names_in_
        
        # Extraction des noms de colonnes pour les columns transformers
        if isinstance(transformer, ColumnTransformer):
            # Initialisation de la liste des noms de colonnes
            feature_names = []
            # Parcours des transformers
            for name, trans, columns in transformer.transformers_:
                if name == "remainder" or trans == "drop" or len(columns)==0:
                    continue
                
                if hasattr(trans, "get_feature_names_out"):
                    names = trans.get_feature_names_out(columns)
                else:
                    names = columns
                
                feature_names.extend(names)
            
            return feature_names
        elif hasattr(transformer, "get_feature_names_out"):
            return list(transformer.get_feature_names_out())
        elif hasattr(transformer, "feature_names_in_"):
            return list(transformer.feature_names_in_)
        else:
            return self.feature_names_in_
    
    # Méthode de mapping des importances entre différentes étapes du pipeline
    def compute_feature_importances_at_step(
        self,
        importances: Dict[str, float],
        from_step: Optional[str] = None,
        to_step: Optional[str] = None
    ) -> Dict[str, float]:
        """Compute feature importances at a specific preprocessing step.
        
        Maps feature importances from one preprocessing step to another by 
        propagating them through the transformation pipeline. The method handles
        both aggregation (combining features) and disaggregation (splitting features).
        
        **Mapping logic:**
        
        1. **Disaggregation** (more features after transformation, e.g., one-hot encoding):
           - When mapping backward, sum the importances of transformed features
           - Example: OneHotEncoder creates 'color_red', 'color_blue', 'color_green'
             from 'color' → importance('color') = sum of individual importances
        
        2. **Aggregation** (fewer features after transformation):
           - When mapping backward, distribute importance equally among source features
           - Emits a warning in verbose mode about this approximation
           - Example: PCA reduces 10 features to 3 components → each original feature
             receives importance(component) / 10
        
        3. **Identity** (same features in and out):
           - Importances remain unchanged
        
        **Assumptions:**
        - The model or pipeline was fitted before calling this method
        - Linear importance composition is assumed (may not hold for all transformations)
        - Equal distribution is used for disaggregation, which is an approximation
        
        Args:
            importances: Dictionary of feature importances at current step.
            from_step: Starting preprocessing step name. If None, uses final
                transformed features (after all preprocessing).
            to_step: Target preprocessing step name. If None, maps to original
                features. Use 'original' explicitly for clarity.
                
        Returns:
            Dictionary of feature importances at the target step.
            
        Raises:
            ValueError: If a specified step is not found in the pipeline.
            
        Example:
            ```python
            # Pipeline: scaler -> pca -> model
            predictor.fit(X, y)
            
            # Importances calculées sur PCA components
            pca_imp = predictor.get_global_importance(X_test, y_test, preprocessing_step='pca')
            
            # Mapping vers les features après scaling
            scaled_imp = predictor.compute_feature_importances_at_step(
                pca_imp, from_step='pca', to_step='scaler'
            )
            
            # Mapping vers les features originales
            original_imp = predictor.compute_feature_importances_at_step(
                pca_imp, from_step='pca', to_step='original'
            )
            ```
        """
        # Vérification qu'un pipeline de preprocessing existe
        if self._preprocessing_pipeline is None:
            return importances
        
        # Détermination des étapes de début et de fin
        if from_step is None:
            # Dernière étape
            from_index = len(self._preprocessing_pipeline.steps) - 1
        else:
            # Recherche de l'étape
            step_names = [s[0] for s in self._preprocessing_pipeline.steps]
            if from_step not in step_names:
                raise ValueError(f"Step '{from_step}' not found in pipeline. Available steps: {step_names}")
            from_index = step_names.index(from_step)
        
        if to_step is None or to_step == 'original':
            # Étape originale (avant preprocessing)
            to_index = -1
        else:
            # Recherche de l'étape
            step_names = [s[0] for s in self._preprocessing_pipeline.steps]
            if to_step not in step_names:
                raise ValueError(f"Step '{to_step}' not found in pipeline. Available steps: {step_names}")
            to_index = step_names.index(to_step)
        
        # Vérification du sens du mapping
        if from_index == to_index:
            return importances
        elif from_index < to_index:
            # Mapping forward (agrégation -> désagrégation)
            return self._map_forward(importances, from_index, to_index)
        else:
            # Mapping backward (désagrégation -> agrégation)
            return self._map_backward(importances, from_index, to_index)
    
    # Méthode auxiliaire de mapping backward (désagrégation -> agrégation)
    def _map_backward(
        self,
        output_importances: Dict[str, float],
        from_index: int,
        to_index: int
    ) -> Dict[str, float]:
        """Map importances backward through preprocessing pipeline.
        
        Goes from more transformed features back to less transformed ones by
        aggregating importances (summing for disaggregation steps like one-hot
        encoding, distributing equally for aggregation steps like PCA).
        
        Args:
            output_importances: Importances at current (more transformed) step.
            from_index: Index of current step in pipeline.
            to_index: Index of target step (-1 for original features).
                
        Returns:
            Importances at target step.
        """
        # Initialisation des importances
        input_importances = output_importances.copy()
        
        # Parcours des étapes en ordre inverse
        for step_index in range(from_index, to_index, -1):
            step_name, transformer = self._preprocessing_pipeline.steps[step_index]
            
            # Détermination des noms de features en entrée et sortie
            if step_index == 0:
                input_features = self.feature_names_in_
            else:
                input_features = self._get_transformed_feature_names(
                    self._preprocessing_pipeline.steps[step_index - 1][0]
                )
            output_features = self._get_transformed_feature_names(step_name)
            
            # Application du mapping inversé
            input_importances = self._map_backward_through_transformer(
                input_importances,
                input_features,
                output_features,
                transformer,
                step_name
            )
        
        return input_importances
    
    # Méthode auxiliaire de mapping backward à travers un transformer
    def _map_backward_through_transformer(
        self,
        output_importances: Dict[str, float],
        input_features: List[str],
        output_features: List[str],
        transformer: Any,
        step_name: str
    ) -> Dict[str, float]:
        """Map importances backward through a single transformer.
        
        Args:
            output_importances: Importances at transformer output.
            input_features: Feature names before transformation.
            output_features: Feature names after transformation.
            transformer: The transformer step.
            step_name: Name of the transformation step.
            
        Returns:
            Importances at transformer input.
        """
        # Initialisation du dictionnaire des importances en entrée
        input_importances = {feat: 0.0 for feat in input_features}
        
        # Cas spécifique : ColumnTransformer
        if isinstance(transformer, ColumnTransformer):
            # Parcours des transformers individuels
            for trans_name, trans, columns in transformer.transformers_:
                if trans_name == "remainder" or trans == "drop":
                    continue
                
                # Identification des features de sortie pour ce transformer
                if hasattr(trans, "get_feature_names_out"):
                    trans_output_features = list(trans.get_feature_names_out(columns))
                else:
                    trans_output_features = list(columns)
                
                # Agrégation des importances
                if isinstance(trans, OneHotEncoder):
                    # Cas OneHotEncoder : somme des colonnes encodées
                    for input_col in columns:
                        # Recherche des colonnes encodées correspondantes
                        encoded_cols = [
                            f for f in trans_output_features 
                            if f.startswith(f"{input_col}_")
                        ]
                        # Somme des importances
                        input_importances[input_col] = sum(
                            output_importances.get(col, 0.0) for col in encoded_cols
                        )
                else:
                    # Cas général : mapping 1-1 ou agrégation
                    if len(trans_output_features) == len(columns):
                        # Mapping 1-1
                        for input_col, output_col in zip(columns, trans_output_features):
                            input_importances[input_col] = output_importances.get(output_col, 0.0)
                    else:
                        # Agrégation (approximation par équirépartition)
                        total_importance = sum(
                            output_importances.get(col, 0.0) for col in trans_output_features
                        )
                        n_input = len(columns)
                        for input_col in columns:
                            input_importances[input_col] = total_importance / n_input
                        
                        # Avertissement en mode verbose
                        if self.verbose:
                            self._logger.warning(
                                f"Approximation: importance equally distributed for aggregation "
                                f"in step '{step_name}' (transformer '{trans_name}'). "
                                f"{len(trans_output_features)} features mapped to {n_input} features."
                            )
        else:
            # Transformer simple
            if len(output_features) == len(input_features):
                # Mapping 1-1
                for input_feat, output_feat in zip(input_features, output_features):
                    input_importances[input_feat] = output_importances.get(output_feat, 0.0)
            elif len(output_features) > len(input_features):
                # Désagrégation (ex: OneHotEncoder) -> somme
                # Construction d'un mapping basé sur les préfixes
                for input_feat in input_features:
                    # Recherche des features de sortie correspondantes
                    related_output = [
                        f for f in output_features 
                        if f.startswith(f"{input_feat}_") or f == input_feat
                    ]
                    if related_output:
                        input_importances[input_feat] = sum(
                            output_importances.get(f, 0.0) for f in related_output
                        )
            else:
                # Agrégation (ex: PCA) -> équirépartition
                total_importance = sum(output_importances.values())
                n_input = len(input_features)
                for input_feat in input_features:
                    input_importances[input_feat] = total_importance / n_input
                
                # Avertissement en mode verbose
                if self.verbose:
                    self._logger.warning(
                        f"Approximation: importance equally distributed for aggregation "
                        f"in step '{step_name}'. "
                        f"{len(output_features)} features mapped to {n_input} features."
                    )
        
        return input_importances
    
    # Méthode auxiliaire de mapping forward (agrégation -> désagrégation)
    def _map_forward(
        self,
        input_importances: Dict[str, float],
        from_index: int,
        to_index: int
    ) -> Dict[str, float]:
        """Map importances forward through preprocessing pipeline.
        
        Goes from less transformed features to more transformed ones by
        distributing importances.
        
        Args:
            input_importances: Importances at current (less transformed) step.
            from_index: Index of current step in pipeline.
            to_index: Index of target step.
                
        Returns:
            Importances at target step.
        """
        # Initialisation des importances
        output_importances = input_importances.copy()
        
        # Parcours des étapes en ordre direct
        for step_index in range(from_index + 1, to_index + 1):
            step_name, transformer = self._preprocessing_pipeline.steps[step_index]
            
            # Détermination des noms de features en entrée et sortie
            if step_index == 0:
                input_features = self.feature_names_in_
            else:
                input_features = self._get_transformed_feature_names(
                    self._preprocessing_pipeline.steps[step_index - 1][0]
                )
            output_features = self._get_transformed_feature_names(step_name)
            
            # Application du mapping direct
            output_importances = self._map_forward_through_transformer(
                output_importances,
                input_features,
                output_features,
                transformer,
                step_name
            )
        
        return output_importances
    
    # Méthode auxiliaire de mapping forward à travers un transformer
    def _map_forward_through_transformer(
        self,
        input_importances: Dict[str, float],
        input_features: List[str],
        output_features: List[str],
        transformer: Any,
        step_name: str
    ) -> Dict[str, float]:
        """Map importances forward through a transformer (aggregation to disaggregation).
        
        Args:
            input_importances: Importances at transformer input.
            input_features: Feature names before transformation.
            output_features: Feature names after transformation.
            transformer: The transformer step.
            step_name: Name of the transformation step.
            
        Returns:
            Importances at transformer output.
        """
        # Initialisation du dictionnaire des importances en sortie
        output_importances = {feat: 0.0 for feat in output_features}
        
        # Cas spécifique : ColumnTransformer
        if isinstance(transformer, ColumnTransformer):
            # Parcours des transformers individuels
            for trans_name, trans, columns in transformer.transformers_:
                if trans_name == "remainder" or trans == "drop":
                    continue
                
                # Identification des features de sortie pour ce transformer
                if hasattr(trans, "get_feature_names_out"):
                    trans_output_features = list(trans.get_feature_names_out(columns))
                else:
                    trans_output_features = list(columns)
                
                # Distribution des importances
                if isinstance(trans, OneHotEncoder):
                    # Cas OneHotEncoder : distribution de l'importance sur les colonnes encodées
                    for input_col in columns:
                        # Recherche des colonnes encodées correspondantes
                        encoded_cols = [
                            f for f in trans_output_features 
                            if f.startswith(f"{input_col}_")
                        ]
                        # Distribution équitable (approximation)
                        n_encoded = len(encoded_cols)
                        if n_encoded > 0:
                            importance_per_col = input_importances.get(input_col, 0.0) / n_encoded
                            for col in encoded_cols:
                                output_importances[col] = importance_per_col
                            
                            # Avertissement en mode verbose
                            if self.verbose and n_encoded > 1:
                                self._logger.warning(
                                    f"Approximation: importance equally distributed for disaggregation "
                                    f"in step '{step_name}' (transformer '{trans_name}'). "
                                    f"Feature '{input_col}' mapped to {n_encoded} features."
                                )
                else:
                    # Cas général : mapping 1-1 ou désagrégation
                    if len(trans_output_features) == len(columns):
                        # Mapping 1-1
                        for input_col, output_col in zip(columns, trans_output_features):
                            output_importances[output_col] = input_importances.get(input_col, 0.0)
                    else:
                        # Désagrégation (approximation par équirépartition)
                        total_importance = sum(
                            input_importances.get(col, 0.0) for col in columns
                        )
                        n_output = len(trans_output_features)
                        for output_col in trans_output_features:
                            output_importances[output_col] = total_importance / n_output
                        
                        # Avertissement en mode verbose
                        if self.verbose:
                            self._logger.warning(
                                f"Approximation: importance equally distributed for disaggregation "
                                f"in step '{step_name}' (transformer '{trans_name}'). "
                                f"{len(columns)} features mapped to {n_output} features."
                            )
        else:
            # Transformer simple
            if len(output_features) == len(input_features):
                # Mapping 1-1
                for input_feat, output_feat in zip(input_features, output_features):
                    output_importances[output_feat] = input_importances.get(input_feat, 0.0)
            elif len(output_features) > len(input_features):
                # Désagrégation (ex: OneHotEncoder) -> équirépartition
                # Construction d'un mapping basé sur les préfixes
                for input_feat in input_features:
                    # Recherche des features de sortie correspondantes
                    related_output = [
                        f for f in output_features 
                        if f.startswith(f"{input_feat}_") or f == input_feat
                    ]
                    if related_output:
                        n_related = len(related_output)
                        importance_per_feat = input_importances.get(input_feat, 0.0) / n_related
                        for output_feat in related_output:
                            output_importances[output_feat] = importance_per_feat
                        
                        # Avertissement en mode verbose
                        if self.verbose and n_related > 1:
                            self._logger.warning(
                                f"Approximation: importance equally distributed for disaggregation "
                                f"in step '{step_name}'. "
                                f"Feature '{input_feat}' mapped to {n_related} features."
                            )
            else:
                # Agrégation (ex: PCA) -> équirépartition
                total_importance = sum(input_importances.values())
                n_output = len(output_features)
                for output_feat in output_features:
                    output_importances[output_feat] = total_importance / n_output
                
                # Avertissement en mode verbose
                if self.verbose:
                    self._logger.warning(
                        f"Approximation: importance equally distributed for disaggregation "
                        f"in step '{step_name}'. "
                        f"{len(input_features)} features mapped to {n_output} features."
                    )
        
        return output_importances
    
    # Méthode auxiliaire d'initialisation des calculateurs d'importances
    def _init_importance_calculators(self) -> None:
        """Initialize importance calculators based on configured methods."""
        # Logging du début d'initialisation
        if self.verbose:
            self._logger.info("Initialization of importance calculators")
        
        # Création des calculateurs globaux
        for method in self.global_importance_methods:
            # Logging par méthode
            if self.verbose:
                self._logger.info(f"  - Creating global calculator '{method}'")
            
            # Vérification de la disponibilité de 'native'
            if method == "native":
                if not hasattr(self._estimator, "feature_importances_"):
                    # Logging de l'erreur
                    if self.verbose:
                        self._logger.error(
                            f"Model {type(self._estimator).__name__} does not have "
                            "'feature_importances_' attribute. Use 'permutation' or 'shap'."
                        )
                    raise ValueError(
                        f"Native importance not available for {self._estimator.__class__.__name__}. "
                        f"Model must have 'feature_importances_' attribute. "
                        f"Use 'permutation' or 'shap' instead."
                    )
                # Logging de succès
                elif self.verbose:
                    self._logger.info("    * 'feature_importances_' attribute detected")
            
            self._global_calculators[method] = (
                ImportanceCalculatorFactory.get_global_calculator(
                    method=method,
                )
            )
            
            # Logging de succès
            if self.verbose:
                self._logger.info(f"    * Calculator '{method}' created successfully")
        
        # Création des calculateurs locaux
        for method in self.local_importance_methods:
            # Logging par méthode
            if self.verbose:
                self._logger.info(f"  - Creating local calculator '{method}'")
            
            self._local_calculators[method] = (
                ImportanceCalculatorFactory.get_local_calculator(
                    method=method,
                    task_type="classification" if is_classifier(self) else "regression"
                )
            )
            
            # Logging de succès
            if self.verbose:
                self._logger.info(f"    * Calculator '{method}' created successfully")
        
        # Logging de fin
        if self.verbose:
            self._logger.info("Calculator initialization completed")
    
    # Méthode d'entraînement du prédicteur
    def fit(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        y: Union[pd.Series, np.ndarray],
        **fit_params
    ) -> 'BaseFeatureImportancePredictor':
        """Train the model and prepare for importance computation.
        
        Args:
            X: Array or DataFrame of features.
            y: Array or Series of target values.
            **fit_params: Additional parameters passed to the model's fit method.
                
        Returns:
            Self for method chaining.
        """
        # Logging du début de l'entraînement
        if self.verbose:
            self._logger.info("=" * 60)
            self._logger.info("TRAINING START")
            self._logger.info("=" * 60)
            self._logger.info(f"  - Number of samples: {len(X)}")
            self._logger.info(f"  - Number of features: {len(X.columns)}")
            self._logger.info(f"  - Feature names: {list(X.columns)[:5]}{'...' if len(X.columns) > 5 else ''}")
        
        # Stockage des informations sur les features (pour compatibilité avec l'API sklearn)
        self.feature_names_in_ = list(X.columns)
        self.n_features_in_ = len(X.columns)
        
        # Logging du lancement de l'entraînement
        if self.verbose:
            self._logger.info("\nModel training in progress...")
        
        # Entraînement du modèle
        self.model.fit(X, y, **fit_params)

        # Logging de fin d'entraînement
        if self.verbose:
            self._logger.info("Model training completed successfully")
        
        # Décomposition entre l'étape de preprocessing et d'estimation
        self._estimator, self._preprocessing_pipeline = self._extract_estimator_and_pipeline(self.model)
        
        # Initialisation des calculateurs d'importance
        self._init_importance_calculators()
        
        # Logging de fin complète
        if self.verbose:
            self._logger.info("\n" + "=" * 60)
            self._logger.info("TRAINING END")
            self._logger.info("=" * 60)
        
        return self
    
    # Méthode de prédiction
    def predict(self, X: Union[pd.DataFrame, np.ndarray]) -> Union[pd.DataFrame, np.ndarray]:
        """Generate predictions for input features.
        
        Args:
            X: Array or DataFrame of features.
            
        Returns:
            Array or DataFrame of predictions.
            
        Raises:
            NotFittedError: If model is not fitted.
        """
        # Vérification de l'entraînement du modèle
        check_is_fitted(self, ['model'])

        # Prédiction
        return self.model.predict(X)
    
    # Méthode de calcul de l'importance globale
    def get_global_importance(
        self,
        X: Optional[pd.DataFrame] = None,
        y: Optional[pd.Series] = None,
        preprocessing_step: Optional[str] = None
    ) -> Union[Dict[str, float], Dict[str, Dict[str, float]]]:
        """Compute global feature importance.
        
        Args:
            X: DataFrame of features. Required for 'permutation' and 'shap'
                methods. Not required for 'native' method.
            y: Series of target values. Required for 'permutation' method.
            preprocessing_step: Name of preprocessing step at which to compute
                importance. Overrides the instance's preprocessing_step if provided.
                Use 'original' for original features, None for final transformed
                features, or a step name from the pipeline.
                
        Returns:
            If single method: Dictionary mapping feature names to importance scores.
            If multiple methods: Dictionary mapping method names to importance
                dictionaries.
            
        Raises:
            NotFittedError: If model is not fitted.
            ValueError: If required data is not provided for the method.
            
        Example:
            ```python
            # Une seule méthode
            imp = predictor.get_global_importance(X_test, y_test)
            # {'feature_a': 0.35, 'feature_b': 0.25, ...}
            
            # Plusieurs méthodes
            imp = predictor.get_global_importance(X_test, y_test)
            # {
            #     'native': {'feature_a': 0.35, ...},
            #     'permutation': {'feature_a': 0.28, ...},
            #     'shap': {'feature_a': 0.31, ...}
            # }
            ```
        """
        # Logging du début
        if self.verbose:
            self._logger.info("=" * 60)
            self._logger.info("GLOBAL IMPORTANCE COMPUTATION")
            self._logger.info("=" * 60)
            self._logger.info(f"  - Requested methods: {self.global_importance_methods}")
            self._logger.info(f"  - Preprocessing step: {preprocessing_step or 'final'}")
            if X is not None:
                self._logger.info(f"  - Number of samples: {len(X)}")
        
        # Vérification de l'entraînement du modèle
        check_is_fitted(self, ['model'])
        
        # Calcul des importances pour chaque méthode
        results = {}
        
        # Parcours des méthodes de calcul des features importances
        for method in self.global_importance_methods:
            # Logging par méthode
            if self.verbose:
                self._logger.info(f"\n--- Computing with method '{method}' ---")
            
            # Vérification des données requises
            if method == "permutation" and (X is None or y is None):
                # Logging d'erreur
                if self.verbose:
                    self._logger.error(
                        "Method 'permutation' requires X and y. "
                        "Pass them as arguments to get_global_importance()."
                    )
                raise ValueError(
                    "Permutation importance requires X and y data. "
                    "Pass them as arguments to get_global_importance()."
                )
            elif method == "shap" and X is None:
                # Logging d'erreur
                if self.verbose:
                    self._logger.error(
                        "Method 'shap' requires X for background samples. "
                        "Pass X as argument to get_global_importance()."
                    )
                raise ValueError(
                    "SHAP requires X data for background samples. "
                    "Pass X as argument to get_global_importance()."
                )
            
            # Préparation des données selon l'étape demandée
            if method == "native":
                # Logging
                if self.verbose:
                    self._logger.info("  * Extracting native importances from model")
                # Native n'a pas besoin de données
                X_processed = None
                y_values = None
                # Les features sont celles données en entrée du modèle (c'est à dire après le preprocessing)
                feature_names = self._get_transformed_feature_names(self._preprocessing_pipeline.steps[-1][0]) if self._preprocessing_pipeline is not None else self.feature_names_in_
                # Construction du modèle
                estimator = self.model
            elif preprocessing_step == 'original':
                # Logging
                if self.verbose:
                    self._logger.info("  * Using original features (no preprocessing)")
                # Extraction des données
                X_processed = X.values if isinstance(X, pd.DataFrame) else X
                y_values = y.values if isinstance(y, pd.Series) else y
                # Les noms sont les noms originaux
                feature_names = self.feature_names_in_
                # Construction du modèle
                estimator = self.model
            else:
                # Logging
                if self.verbose:
                    if preprocessing_step is None:
                        self._logger.info("  * Complete data transformation")
                    else:
                        self._logger.info(f"  * Transformation up to step '{preprocessing_step}'")
                
                # Extraction des étapes nécessaires à la transformation de données
                if preprocessing_step is None:
                    # Transformation complète (jusqu'à l'étape avant le modèle)
                    transformer_pipeline = self._preprocessing_pipeline
                    # Construction de la pipeline de modèle
                    estimator = self._estimator
                else:
                    # Transformation jusqu'à l'étape spécifiée
                    step_index = [s[0] for s in self._preprocessing_pipeline.steps].index(preprocessing_step)
                    transformer_pipeline = Pipeline(
                        self._preprocessing_pipeline.steps[:step_index + 1]
                    )
                    # Construction de la pipeline de modèle
                    estimator = Pipeline(self._preprocessing_pipeline.steps[(step_index + 1):] + [('estimator', self._estimator)]) if len(self._preprocessing_pipeline) > step_index + 1 else self._estimator

                # Transformation des données
                X_processed = transformer_pipeline.transform(X) if (X is not None) and (transformer_pipeline is not None) else X
                X_processed = X_processed.values if isinstance(X_processed, pd.DataFrame) else X_processed
                y_values = y.values if isinstance(y, pd.Series) else y
                # Extraction des noms de features associés à l'étape
                feature_names = self._get_transformed_feature_names(preprocessing_step)
                
                # Logging
                if self.verbose:
                    self._logger.info(f"  * Number of transformed features: {len(feature_names)}")

            # Logging avant calcul
            if self.verbose:
                self._logger.info("  * Starting importance computation...")
            
            # Calcul de l'importance
            try:
                calculator = self._global_calculators[method]
                raw_importances = calculator.compute(
                    model=estimator,
                    X=X_processed,
                    y=y_values,
                    feature_names=feature_names
                )
                
                # Logging de succès
                if self.verbose:
                    self._logger.info("  * Computation completed successfully")
                    # Affichage du top 5
                    sorted_imp = sorted(raw_importances.items(), key=lambda x: x[1], reverse=True)[:5]
                    self._logger.info("  * Top 5 features:")
                    for feat, imp in sorted_imp:
                        self._logger.info(f"      - {feat}: {imp:.4f}")
                
                # Ajout au dictionnaire résultat
                results[method] = raw_importances
                
            except Exception as e:
                # Logging d'erreur
                if self.verbose:
                    self._logger.error(f"  * Error during computation: {str(e)}")
                raise
        
        # Logging de fin
        if self.verbose:
            self._logger.info("\n" + "=" * 60)
            self._logger.info("GLOBAL IMPORTANCE COMPUTATION END")
            self._logger.info("=" * 60)
        
        # Retour direct si une seule méthode
        if len(self.global_importance_methods) == 1:
            return results[self.global_importance_methods[0]]
        else:
            return results
    
    # Méthode de calcul des importances locales
    def get_local_importance(
        self,
        sample: pd.DataFrame,
        X_train: Optional[pd.DataFrame] = None,
        sample_indices: Optional[List[str]] = None,
        preprocessing_step: Optional[str] = None
    ) -> Union[
        Dict[str, Dict[str, float]], 
        Dict[str, Dict[str, Dict[str, float]]]
    ]:
        """Compute local feature importance for specific samples.
        
        Args:
            sample: DataFrame of samples to explain.
            X_train: Training data for SHAP background. Required for SHAP method.
            sample_indices: Optional identifiers for each sample. If None, uses
                the DataFrame index.
            preprocessing_step: Name of preprocessing step at which to compute
                importance. Overrides the instance's preprocessing_step if provided.
                
        Returns:
            If single method: Dictionary mapping sample indices to feature
                importance dictionaries.
            If multiple methods: Dictionary mapping method names to sample
                importance dictionaries.
                
        Raises:
            NotFittedError: If model is not fitted.
            ValueError: If no local method configured or required data missing.
            
        Example:
            ```python
            # Une méthode
            imp = predictor.get_local_importance(samples, X_train)
            # {
            #     'sample_0': {'feature_a': 0.12, 'feature_b': -0.05, ...},
            #     'sample_1': {'feature_a': -0.08, 'feature_b': 0.15, ...}
            # }
            
            # Plusieurs méthodes
            imp = predictor.get_local_importance(samples, X_train)
            # {
            #     'shap': {
            #         'sample_0': {'feature_a': 0.12, ...},
            #         'sample_1': {'feature_a': -0.08, ...}
            #     },
            #     'lime': {
            #         'sample_0': {'feature_a': 0.10, ...},
            #         'sample_1': {'feature_a': -0.07, ...}
            #     }
            # }
            ```
        """
        # Logging du début
        if self.verbose:
            self._logger.info("=" * 60)
            self._logger.info("LOCAL IMPORTANCE COMPUTATION")
            self._logger.info("=" * 60)
            self._logger.info(f"  - Requested methods: {self.local_importance_methods}")
            self._logger.info(f"  - Number of samples to explain: {len(sample)}")
            self._logger.info(f"  - Preprocessing step: {preprocessing_step or 'final'}")
        
        # Vérification que le modèle est entraîné
        check_is_fitted(self, ['model'])
        # Vérification que la méthode de calcul des features importances est renseignée
        if not self.local_importance_methods:
            # Logging d'erreur
            if self.verbose:
                self._logger.error("No local importance method configured")
            raise ValueError(
                "No local importance method configured. "
                "Set local_importance_methods in constructor."
            )
        
        # Identifiants par défaut
        if sample_indices is None:
            sample_indices = [str(idx) for idx in sample.index]
        
        # Calcul des importances pour chaque méthode
        results = {}
        
        # Itération sur l'ensemble des méthodes de calcul des features importances
        for method in self.local_importance_methods:
            # Logging par méthode
            if self.verbose:
                self._logger.info(f"\n--- Computing with method '{method}' ---")
            
            # Vérification des données requises
            if method == "shap" and X_train is None:
                # Logging d'erreur
                if self.verbose:
                    self._logger.error(
                        "SHAP local importance requires X_train for background samples. "
                        "Pass X_train as argument to get_local_importance()."
                    )
                raise ValueError(
                    "SHAP local importance requires X_train for background samples. "
                    "Pass X_train as argument to get_local_importance()."
                )
            
            # Préparation des données selon l'étape demandée
            if preprocessing_step == 'original':
                # Logging
                if self.verbose:
                    self._logger.info("  * Using original features (no preprocessing)")
                # Extraction des données
                X_train_processed = X_train.values if isinstance(X_train, pd.DataFrame) else X_train
                sample_processed = sample.values if isinstance(sample, pd.DataFrame) else sample
                # Les noms sont les noms originaux
                feature_names = self.feature_names_in_
                # Construction du modèle
                estimator = self.model
            else:
                # Logging
                if self.verbose:
                    if preprocessing_step is None:
                        self._logger.info("  * Complete data transformation")
                    else:
                        self._logger.info(f"  * Transformation up to step '{preprocessing_step}'")
                
                # Extraction des étapes nécessaires à la transformation de données
                if preprocessing_step is None:
                    # Transformation complète (jusqu'à l'étape avant le modèle)
                    transformer_pipeline = self._preprocessing_pipeline
                    # Construction de la pipeline de modèle
                    estimator = self._estimator
                else:
                    # Transformation jusqu'à l'étape spécifiée
                    step_index = [s[0] for s in self._preprocessing_pipeline.steps].index(preprocessing_step)
                    transformer_pipeline = Pipeline(
                        self._preprocessing_pipeline.steps[:step_index + 1]
                    )
                    # Construction de la pipeline de modèle
                    estimator = Pipeline(self._preprocessing_pipeline.steps[(step_index + 1):] + [('estimator', self._estimator)]) if len(self._preprocessing_pipeline) > step_index + 1 else self._estimator

                # Transformation des données
                X_train_processed = transformer_pipeline.transform(X_train) if (X_train is not None) and (transformer_pipeline is not None) else X_train
                X_train_processed = X_train_processed.values if isinstance(X_train_processed, pd.DataFrame) else X_train_processed
                sample_processed = transformer_pipeline.transform(sample) if (sample is not None) and (transformer_pipeline is not None) else sample
                sample_processed = sample_processed.values if isinstance(sample_processed, pd.DataFrame) else sample_processed
                # Extraction des noms de features associés à l'étape
                feature_names = self._get_transformed_feature_names(preprocessing_step)
                
                # Logging
                if self.verbose:
                    self._logger.info(f"  * Number of transformed features: {len(feature_names)}")
            
            # Logging avant calcul
            if self.verbose:
                self._logger.info("  * Starting importance computation...")
            
            # Calcul de l'importance locale
            try:
                calculator = self._local_calculators[method]
                raw_importances = calculator.compute(
                    model=estimator,
                    X_train=X_train_processed,
                    sample=sample_processed,
                    feature_names=feature_names,
                    sample_indices=sample_indices
                )
                
                # Logging de succès
                if self.verbose:
                    self._logger.info("  * Computation completed successfully")
                    self._logger.info(f"  * Number of explained samples: {len(raw_importances)}")
                
                # Ajout au dictionnaire résultat
                results[method] = raw_importances
                
            except Exception as e:
                # Logging d'erreur
                if self.verbose:
                    self._logger.error(f"  * Error during computation: {str(e)}")
                raise
        
        # Logging de fin
        if self.verbose:
            self._logger.info("\n" + "=" * 60)
            self._logger.info("LOCAL IMPORTANCE COMPUTATION END")
            self._logger.info("=" * 60)
        
        # Retour direct si une seule méthode
        if len(self.local_importance_methods) == 1:
            return results[self.local_importance_methods[0]]
        else:
            return results
    
    # Méthode d'extraction des paramètres
    def get_params(self, deep: bool = True) -> Dict[str, Any]:
        """Get parameters for this estimator.
        
        Includes both predictor parameters and underlying model parameters.
        
        Args:
            deep: If True, return parameters for this estimator and contained
                subobjects that are estimators.
                
        Returns:
            Dictionary of parameter names mapped to their values.
        """
        # Paramètres du predictor
        params = {
            'model': self.model,
            'global_importance_methods': self.global_importance_methods,
            'local_importance_methods': self.local_importance_methods,
            'verbose': self.verbose,
        }
        
        # Paramètres du modèle sous-jacent si deep=True
        if deep and hasattr(self._estimator, 'get_params'):
            model_params = self._estimator.get_params(deep=True)
            # Préfixe pour éviter les conflits
            params.update({f'model__{k}': v for k, v in model_params.items()})
        
        return params
    
    # Méthode de fixation des paramètres
    def set_params(self, **params) -> 'BaseFeatureImportancePredictor':
        """Set parameters for this estimator.
        
        Supports both predictor parameters and underlying model parameters
        (with 'model__' prefix).
        
        Args:
            **params: Estimator parameters.
            
        Returns:
            Self for method chaining.
        """
        # Séparation des paramètres du predictor et du modèle
        predictor_params = {}
        model_params = {}
        
        for key, value in params.items():
            if key.startswith('model__'):
                # Paramètre du modèle
                model_params[key[7:]] = value  # Suppression du préfixe 'model__'
            else:
                # Paramètre du predictor
                predictor_params[key] = value
        
        # Application des paramètres du predictor
        for key, value in predictor_params.items():
            setattr(self, key, value)
        
        # Application des paramètres du modèle
        if model_params and hasattr(self._estimator, 'set_params'):
            self._estimator.set_params(**model_params)
        
        # Réinitialisation si le modèle a changé
        if 'model' in predictor_params:
            self._estimator, self._preprocessing_pipeline = (
                self._extract_estimator_and_pipeline(self.model)
            )
            # Suppression des attributs de fit
            for attr in ['feature_names_in_', 'n_features_in_']:  # '_estimator', '_preprocessing_pipeline',
                if hasattr(self, attr):
                    delattr(self, attr)
        
        return self


# Classe de base pour les classifieurs avec features importances
class FeatureImportanceClassifier(ClassifierMixin, BaseFeatureImportancePredictor):
    """Base class for classification predictors.
    
    Extends BaseFeatureImportancePredictor with classification-specific functionality:
    - predict_proba method
    
    Attributes:
        Inherits all attributes from BaseFeatureImportancePredictor.
        
    Example:
        ```python
        from sklearn.ensemble import RandomForestClassifier
        
        # Classifieur avec multiple méthodes
        predictor = Classifier(
            model=RandomForestClassifier(n_estimators=100, random_state=42),
            global_importance_methods=["native", "permutation", "shap"],
            local_importance_methods=["shap", "lime"]
        )
        
        predictor.fit(X, y, column_types)
        
        # Prédictions
        y_pred = predictor.predict(X_test)
        y_proba = predictor.predict_proba(X_test)
        
        # Importances multiples
        global_imp = predictor.get_global_importance(X_test, y_test)
        local_imp = predictor.get_local_importance(samples, X_train)
        ```
    """
    
    # Méthode de prédiction de la probabilité pour les classifieurs
    def predict_proba(self, X: Union[pd.DataFrame, np.ndarray]) -> Union[pd.DataFrame, np.ndarray]:
        """Predict class probabilities for input features.
        
        Args:
            X: DataFrame of features.
            
        Returns:
            Array of class probabilities with shape (n_samples, n_classes).
            
        Raises:
            NotFittedError: If model is not fitted.
        """
        # Vérification que le modèle est entraîné
        check_is_fitted(self, ['model'])
        # Prédiction de la probabilité
        return self.model.predict_proba(X)


# Classe de base pour les régresseurs avec features importances
class FeatureImportanceRegressor(RegressorMixin, BaseFeatureImportancePredictor):
    """Base class for regression predictors.
    
    Attributes:
        Inherits all attributes from BaseFeatureImportancePredictor.
        
    Example:
        ```python
        from sklearn.ensemble import RandomForestRegressor
        
        # Régresseur avec multiples méthodes
        predictor = Regressor(
            model=RandomForestRegressor(n_estimators=100, random_state=42),
            global_importance_methods=["native", "shap"],
            local_importance_methods=["shap"]
        )
        
        predictor.fit(X, y, column_types)
        
        # Prédictions
        y_pred = predictor.predict(X_test)
        
        # Importances
        global_imp = predictor.get_global_importance(X_test, y_test)
        local_imp = predictor.get_local_importance(samples, X_train)
        ```
    """
