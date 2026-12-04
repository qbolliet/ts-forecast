"""Visualization utilities for feature importance analysis.

This module provides visualization capabilities for SHAP, LIME, and general
feature importance analysis. Adapted for the refactored models architecture.
"""
# Importation des modules
# Modules de base
import os
from typing import Dict, Optional, Tuple, List, Union
# Modules de manipulation de données
import numpy as np
import pandas as pd
# Sklearn
from sklearn.utils.validation import check_is_fitted
# Modules de visualisation
import matplotlib.pyplot as plt
# Explicabilité
import shap

# Import des prédicteurs du package
from .base import FeatureImportanceClassifier, FeatureImportanceRegressor

# Définition du type pour les predictors
PredictorType = Union["FeatureImportanceClassifier", "FeatureImportanceRegressor"]


# Classe de visualisation de base
class BaseVisualizer:
    """Base class for all visualizers with common utilities.
    
    Provides shared functionality for figure setup, styling, and finalization.
    """

    # Initialisation    
    def __init__(
        self,
        default_figsize: Tuple[int, int] = (12, 8),
        style: str = "seaborn-v0_8-whitegrid",
        dpi: int = 100
    ):
        """Initialize the base visualizer.
        
        Args:
            default_figsize: Default figure size (width, height).
            style: Matplotlib style to use.
            dpi: Dots per inch for figure resolution.
        """
        # Instanciation des attributs
        self.default_figsize = default_figsize
        self.style = style
        self.dpi = dpi
    
    # Méthode auxiliaire d'initialisation de la figure
    def _setup_figure(
        self,
        figsize: Optional[Tuple[int, int]] = None
    ) -> Tuple[plt.Figure, plt.Axes]:
        """Set up a matplotlib figure with consistent styling.
        
        Args:
            figsize: Figure size. If None, uses default.
            
        Returns:
            Tuple of (figure, axes).
        """
        # Application du style
        try:
            plt.style.use(self.style)
        except Exception:
            pass  # Style non disponible
        
        # Initialisation de la figure
        figsize = figsize or self.default_figsize
        fig, ax = plt.subplots(figsize=figsize, dpi=self.dpi)
        
        return fig, ax
    
    # Méthode auxiliaire de finalisation du graphique par l'ajout d'un titre et de labels sur les axes
    def _finalize_plot(
        self,
        ax: plt.Axes,
        title: str,
        xlabel: str,
        ylabel: str,
        save_path: Optional[os.PathLike] = None
    ) -> None:
        """Finalize and display or save a plot.
        
        Args:
            ax: Matplotlib axes.
            title: Plot title.
            xlabel: X-axis label.
            ylabel: Y-axis label.
            save_path: Path to save figure. If None, displays plot.
        """
        ax.set_title(title, fontsize=14, fontweight="bold", pad=15)
        ax.set_xlabel(xlabel, fontsize=12)
        ax.set_ylabel(ylabel, fontsize=12)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches="tight")
            plt.close()
        else:
            plt.show()
    
    # Méthode auxiliaire d'extraction des couleurs utilisées pour la construction du graphique
    def _get_colors(self, n: int, categorical: bool = False) -> List[str]:
        """Get a list of colors for plotting.
        
        Args:
            n: Number of colors needed.
            categorical: If True, uses distinct categorical colors.
            
        Returns:
            List of color hex codes.
        """
        # Distinction des cas catégoriels (palette discrète) et continus (palette continue)
        if categorical:
            colors = [
                "#0074D9", "#FF4136", "#2ECC40", "#FF851B",
                "#7FDBFF", "#B10DC9", "#FFDC00", "#001f3f",
                "#39CCCC", "#F012BE", "#01FF70", "#85144b"
            ]
            return (colors * ((n // len(colors)) + 1))[:n]
        else:
            cmap = plt.cm.viridis
            return [cmap(i / max(n - 1, 1)) for i in range(n)]


# Classe de visualisation des valeurs de Shapeley
class SHAPVisualizer(BaseVisualizer):
    """Visualizer for SHAP explanation results.
    
    Provides methods to create SHAP-specific visualizations including
    summary plots, waterfall plots, and dependency plots.
    
    Example:
        ```python
        from models import FeatureImportanceClassifier
        from graphs import SHAPVisualizer
        
        # Entraînement du prédicteur
        predictor = FeatureImportanceClassifier(
            model=RandomForestClassifier(),
            global_importance_methods=["shap"],
            local_importance_methods=["shap"]
        )
        predictor.fit(X, y, column_types)
        
        # Création des visualisations
        visualizer = SHAPVisualizer()
        visualizer.plot_shap_summary(predictor=predictor, sample_data=sample_data)
        visualizer.plot_shap_waterfall(predictor=predictor, sample_data=sample_data, sample_idx=0)
        ```
    """

    # Méthode de visualisation du graphique résumé
    def plot_shap_summary(
        self,
        predictor: Optional[PredictorType] = None,
        sample_data: Optional[pd.DataFrame] = None,
        shap_values: Optional[np.ndarray] = None,
        feature_names: Optional[List[str]] = None,
        preprocessing_step: Optional[str] = None,
        figsize: Optional[Tuple[int, int]] = None,
        save_path: Optional[os.PathLike] = None,
        show_title: bool = True,
        max_display: int = 20
    ) -> None:
        """Plot SHAP summary plot using native SHAP functionality.
        
        Creates a summary plot showing feature importance and SHAP value
        distribution across all samples. Can work either by computing SHAP
        values from a predictor or by using pre-computed SHAP values.
        
        Args:
            predictor: Trained predictor instance (FeatureImportanceClassifier or 
                FeatureImportanceRegressor). Required if shap_values is None.
            sample_data: DataFrame with samples to explain. Required if predictor
                is provided and shap_values is None.
            shap_values: Pre-computed SHAP values as numpy array. If provided,
                predictor and sample_data are ignored for computation.
            feature_names: List of feature names for pre-computed SHAP values.
                Required if shap_values is provided.
            preprocessing_step: Name of preprocessing step for feature names
                when using predictor. If None, uses final transformed features.
            figsize: Figure size tuple.
            save_path: Path to save figure.
            show_title: Whether to show title.
            max_display: Maximum number of features to display.
            
        Raises:
            ValueError: If neither predictor+sample_data nor shap_values+feature_names
                are provided, or if predictor is not fitted.
        """
        # Validation des arguments : soit predictor + sample_data, soit shap_values + feature_names
        if shap_values is None:
            if predictor is None or sample_data is None:
                raise ValueError(
                    "Either provide 'predictor' with 'sample_data', "
                    "or 'shap_values' with 'feature_names'"
                )
            # Validation du prédicteur
            try:
                check_is_fitted(predictor, ['feature_names_in_'])
            except Exception:
                raise ValueError("Predictor must be fitted before creating SHAP plots.")
            
            # Calcul des valeurs SHAP via le predictor
            local_importance = predictor.get_local_importance(
                sample=sample_data,
                X_train=sample_data,  # Utilisation des mêmes données pour X_train
                preprocessing_step=preprocessing_step
            )
            
            # Extraction des valeurs SHAP selon le format retourné
            if isinstance(local_importance, dict) and 'shap' in local_importance:
                shap_results = local_importance['shap']
            else:
                shap_results = local_importance
            
            # Conversion du dictionnaire en array numpy pour compatibilité avec shap.summary_plot
            if isinstance(shap_results, dict):
                # Extraction des noms de features et conversion en matrice
                feature_names = list(next(iter(shap_results.values())).keys())
                shap_values = np.array([
                    [sample_imp[feat] for feat in feature_names]
                    for sample_imp in shap_results.values()
                ])
            else:
                raise ValueError("Unexpected format for SHAP values from predictor")
        else:
            # Utilisation des valeurs pré-calculées
            if feature_names is None:
                raise ValueError("'feature_names' must be provided when using pre-computed 'shap_values'")
            if sample_data is not None:
                # Utilisation des données fournies pour l'affichage
                pass
            else:
                # Création d'un DataFrame vide pour la compatibilité
                sample_data = pd.DataFrame(
                    np.zeros((shap_values.shape[0], len(feature_names))),
                    columns=feature_names
                )
        
        # Configuration de la figure
        if figsize is None:
            figsize = (10, 8)
        
        plt.figure(figsize=figsize, dpi=self.dpi)
        
        # Création du summary plot avec les valeurs SHAP
        shap.summary_plot(
            shap_values,
            sample_data[feature_names] if isinstance(sample_data, pd.DataFrame) else sample_data,
            feature_names=feature_names,
            max_display=max_display,
            show=False
        )
        
        # Ajout du titre si demandé
        if show_title:
            plt.title("SHAP Summary Plot", fontsize=14, fontweight="bold", pad=15)
        
        plt.tight_layout()
        
        # Sauvegarde ou affichage
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches="tight")
            plt.close()
        else:
            plt.show()
    
    # Méthode de visualisation des valeurs de shapeley en cascade
    def plot_shap_waterfall(
        self,
        predictor: Optional[PredictorType] = None,
        sample_data: Optional[pd.DataFrame] = None,
        shap_values: Optional[np.ndarray] = None,
        feature_names: Optional[List[str]] = None,
        base_value: Optional[float] = None,
        sample_idx: int = 0,
        preprocessing_step: Optional[str] = None,
        figsize: Optional[Tuple[int, int]] = None,
        save_path: Optional[os.PathLike] = None,
        max_display: int = 15
    ) -> None:
        """Plot SHAP waterfall plot for a single prediction.
        
        Shows how each feature contributes to pushing the model output from
        the base value (expected value) to the actual prediction.
        
        Args:
            predictor: Trained predictor instance. Required if shap_values is None.
            sample_data: DataFrame with samples to explain. Required if predictor
                is provided.
            shap_values: Pre-computed SHAP values. If provided, predictor is ignored.
            feature_names: List of feature names for pre-computed values.
                Required if shap_values is provided.
            base_value: Base value (expected value) for waterfall plot.
                Required if shap_values is provided.
            sample_idx: Index of the sample to explain.
            preprocessing_step: Name of preprocessing step for feature names.
            figsize: Figure size tuple.
            save_path: Path to save figure.
            max_display: Maximum number of features to display.
            
        Raises:
            ValueError: If neither predictor+sample_data nor shap_values are provided.
            IndexError: If sample_idx is out of range.
        """
        # Validation des arguments
        if shap_values is None:
            if predictor is None or sample_data is None:
                raise ValueError(
                    "Either provide 'predictor' with 'sample_data', "
                    "or 'shap_values' with 'feature_names' and 'base_value'"
                )
            
            # Validation du prédicteur
            try:
                check_is_fitted(predictor, ['feature_names_in_'])
            except Exception:
                raise ValueError("Predictor must be fitted before creating SHAP plots.")
            
            # Vérification de l'index de l'échantillon
            if sample_idx >= len(sample_data):
                raise IndexError(f"sample_idx {sample_idx} out of range for data with {len(sample_data)} samples")
            
            # Calcul des valeurs SHAP via le predictor
            local_importance = predictor.get_local_importance(
                sample=sample_data,
                X_train=sample_data,
                preprocessing_step=preprocessing_step
            )
            
            # Extraction des valeurs SHAP
            if isinstance(local_importance, dict) and 'shap' in local_importance:
                shap_results = local_importance['shap']
            else:
                shap_results = local_importance
            
            # Conversion en array numpy et extraction de l'échantillon spécifique
            if isinstance(shap_results, dict):
                sample_keys = list(shap_results.keys())
                sample_key = sample_keys[sample_idx]
                sample_shap = shap_results[sample_key]
                
                feature_names = list(sample_shap.keys())
                shap_values_sample = np.array([sample_shap[feat] for feat in feature_names])
                
                # Récupération de la base value depuis le calculator SHAP du predictor
                # Note : nécessite l'accès au calculator, sinon on met 0
                base_value = 0  # Valeur par défaut, à améliorer si possible
            else:
                raise ValueError("Unexpected format for SHAP values from predictor")
                
            # Récupération des données de l'échantillon pour l'affichage
            sample_values = sample_data.iloc[sample_idx][feature_names].values
            
        else:
            # Utilisation des valeurs pré-calculées
            if feature_names is None or base_value is None:
                raise ValueError(
                    "'feature_names' and 'base_value' must be provided "
                    "when using pre-computed 'shap_values'"
                )
            
            # Vérification de l'index
            if sample_idx >= len(shap_values):
                raise IndexError(
                    f"sample_idx {sample_idx} out of range for shap_values "
                    f"with {len(shap_values)} samples"
                )
            
            shap_values_sample = shap_values[sample_idx]
            
            # Récupération des valeurs de l'échantillon si disponible
            if sample_data is not None and sample_idx < len(sample_data):
                sample_values = sample_data.iloc[sample_idx][feature_names].values
            else:
                # Valeurs nulles par défaut
                sample_values = np.zeros(len(feature_names))
        
        # Configuration de la figure
        figsize = figsize or (10, 8)
        plt.figure(figsize=figsize, dpi=self.dpi)
        
        # Création de l'objet Explanation pour SHAP
        explanation = shap.Explanation(
            values=shap_values_sample,
            base_values=base_value,
            data=sample_values,
            feature_names=feature_names
        )
        
        # Création du waterfall plot
        shap.plots.waterfall(explanation, max_display=max_display, show=False)
        
        plt.tight_layout()
        
        # Sauvegarde ou affichage
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches="tight")
            plt.close()
        else:
            plt.show()
    
    # Méthode de visualisation de la dépendance d'une feature
    def plot_shap_dependence(
        self,
        predictor: Optional[PredictorType] = None,
        sample_data: Optional[pd.DataFrame] = None,
        shap_values: Optional[np.ndarray] = None,
        feature: Optional[str] = None,
        feature_names: Optional[List[str]] = None,
        interaction_feature: Optional[str] = None,
        preprocessing_step: Optional[str] = None,
        figsize: Optional[Tuple[int, int]] = None,
        save_path: Optional[os.PathLike] = None
    ) -> None:
        """Plot SHAP dependence plot showing feature interaction effects.
        
        Shows how a feature's value affects predictions, colored by another
        feature to reveal interactions.
        
        Args:
            predictor: Trained predictor instance. Required if shap_values is None.
            sample_data: DataFrame with samples. Required if predictor is provided.
            shap_values: Pre-computed SHAP values. If provided, predictor is ignored.
            feature: Feature name to plot dependence for. Required.
            feature_names: List of feature names for pre-computed values.
                Required if shap_values is provided.
            interaction_feature: Feature to color by (automatic selection if None).
            preprocessing_step: Name of preprocessing step for feature names.
            figsize: Figure size tuple.
            save_path: Path to save figure.
            
        Raises:
            ValueError: If feature is not provided or not found in feature names.
        """
        # Validation de la feature demandée
        if feature is None:
            raise ValueError("'feature' parameter is required")
        
        # Validation des arguments
        if shap_values is None:
            if predictor is None or sample_data is None:
                raise ValueError(
                    "Either provide 'predictor' with 'sample_data', "
                    "or 'shap_values' with 'feature_names'"
                )
            
            # Validation du prédicteur
            try:
                check_is_fitted(predictor, ['feature_names_in_'])
            except Exception:
                raise ValueError("Predictor must be fitted before creating SHAP plots.")
            
            # Calcul des valeurs SHAP via le predictor
            local_importance = predictor.get_local_importance(
                sample=sample_data,
                X_train=sample_data,
                preprocessing_step=preprocessing_step
            )
            
            # Extraction des valeurs SHAP
            if isinstance(local_importance, dict) and 'shap' in local_importance:
                shap_results = local_importance['shap']
            else:
                shap_results = local_importance
            
            # Conversion en array numpy
            if isinstance(shap_results, dict):
                feature_names = list(next(iter(shap_results.values())).keys())
                shap_values = np.array([
                    [sample_imp[feat] for feat in feature_names]
                    for sample_imp in shap_results.values()
                ])
            else:
                raise ValueError("Unexpected format for SHAP values from predictor")
                
        else:
            # Utilisation des valeurs pré-calculées
            if feature_names is None:
                raise ValueError("'feature_names' must be provided when using pre-computed 'shap_values'")
        
        # Vérification que la feature existe
        if feature not in feature_names:
            raise ValueError(
                f"Feature '{feature}' not found in feature names. "
                f"Available: {feature_names}"
            )
        
        # Index de la feature
        feature_idx = feature_names.index(feature)
        
        # Index de la feature d'interaction si spécifiée
        if interaction_feature is not None:
            if interaction_feature not in feature_names:
                raise ValueError(
                    f"Interaction feature '{interaction_feature}' not found. "
                    f"Available: {feature_names}"
                )
            interaction_idx = feature_names.index(interaction_feature)
        else:
            interaction_idx = "auto"
        
        # Extraction des valeurs de features pour l'axe X
        if sample_data is not None:
            feature_values = sample_data[feature_names].values
        else:
            # Création de valeurs par défaut si pas de données
            feature_values = np.zeros((shap_values.shape[0], len(feature_names)))
        
        # Configuration de la figure
        figsize = figsize or self.default_figsize
        plt.figure(figsize=figsize, dpi=self.dpi)
        
        # Création du dependence plot
        shap.dependence_plot(
            feature_idx,
            shap_values,
            feature_values,
            feature_names=feature_names,
            interaction_index=interaction_idx,
            show=False
        )
        
        plt.tight_layout()
        
        # Sauvegarde ou affichage
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches="tight")
            plt.close()
        else:
            plt.show()


# Classe de visualisation des valeurs LIME
class LIMEVisualizer(BaseVisualizer):
    """Visualizer for LIME explanation results.
    
    Provides methods to create LIME-specific visualizations for local
    interpretability.
    
    Example:
        ```python
        from models import FeatureImportanceClassifier
        from graphs import LIMEVisualizer
        
        # Entraînement du prédicteur
        predictor = FeatureImportanceClassifier(
            model=RandomForestClassifier(),
            local_importance_methods=["lime"]
        )
        predictor.fit(X, y, column_types)
        
        # Création des visualisations
        visualizer = LIMEVisualizer()
        visualizer.plot_lime_explanation(predictor=predictor, sample_data=sample_data, sample_idx=0)
        ```
    """
    
    # Méthode de visualisation de l'explication LIME pour un échantillon
    def plot_lime_explanation(
        self,
        predictor: Optional[PredictorType] = None,
        sample_data: Optional[pd.DataFrame] = None,
        X_train: Optional[pd.DataFrame] = None,
        lime_values: Optional[Dict[str, float]] = None,
        feature_names: Optional[List[str]] = None,
        sample_idx: int = 0,
        preprocessing_step: Optional[str] = None,
        figsize: Optional[Tuple[int, int]] = None,
        save_path: Optional[os.PathLike] = None,
        max_features: int = 10
    ) -> None:
        """Plot LIME explanation for a single sample.
        
        Creates a horizontal bar plot showing feature contributions to the
        prediction according to LIME.
        
        Args:
            predictor: Trained predictor instance. Required if lime_values is None.
            sample_data: DataFrame with samples to explain. Required if predictor
                is provided.
            X_train: Training data (preprocessed) for statistical reference.
                Required if predictor is provided.
            lime_values: Pre-computed LIME values as dict mapping feature names
                to importance values. If provided, predictor is ignored.
            feature_names: List of feature names for display. Optional.
            sample_idx: Index of the sample to explain.
            preprocessing_step: Name of preprocessing step for feature names.
            figsize: Figure size tuple.
            save_path: Path to save figure.
            max_features: Maximum number of features to display.
            
        Raises:
            ValueError: If neither predictor+sample_data nor lime_values are provided.
            IndexError: If sample_idx is out of range.
        """
        # Validation des arguments
        if lime_values is None:
            if predictor is None or sample_data is None:
                raise ValueError(
                    "Either provide 'predictor' with 'sample_data', "
                    "or 'lime_values'"
                )
            
            # Validation du prédicteur
            try:
                check_is_fitted(predictor, ['feature_names_in_'])
            except Exception:
                raise ValueError("Predictor must be fitted before creating LIME plots.")
            
            # Vérification de l'index
            if sample_idx >= len(sample_data):
                raise IndexError(
                    f"sample_idx {sample_idx} out of range for data "
                    f"with {len(sample_data)} samples"
                )
            
            # Calcul des valeurs LIME via le predictor
            local_importance = predictor.get_local_importance(
                sample=sample_data,
                X_train=X_train,
                preprocessing_step=preprocessing_step
            )
            
            # Extraction des valeurs LIME
            if isinstance(local_importance, dict) and 'lime' in local_importance:
                lime_results = local_importance['lime']
            else:
                lime_results = local_importance
            
            # Extraction de l'échantillon spécifique
            if isinstance(lime_results, dict):
                sample_keys = list(lime_results.keys())
                sample_key = sample_keys[sample_idx]
                lime_values = lime_results[sample_key]
            else:
                raise ValueError("Unexpected format for LIME values from predictor")
        
        # Tri et sélection des top features par importance absolue
        sorted_features = sorted(
            lime_values.items(),
            key=lambda x: abs(x[1]),
            reverse=True
        )[:max_features]
        
        if not sorted_features:
            raise ValueError("No LIME values to plot.")
        
        features, values = zip(*sorted_features)
        
        # Configuration de la figure
        fig, ax = self._setup_figure(figsize or (10, max(6, len(features) * 0.4)))
        
        # Création du barplot horizontal
        y_pos = range(len(features))
        colors = ['green' if v > 0 else 'red' for v in values]
        
        ax.barh(y_pos, values, color=colors, alpha=0.7)
        
        # Configuration des axes
        ax.set_yticks(y_pos)
        display_features = [
            f[:25] + "..." if len(f) > 25 else f 
            for f in features
        ]
        ax.set_yticklabels(display_features)
        ax.invert_yaxis()  # Top feature en haut
        
        # Ajout d'une ligne verticale à zéro
        ax.axvline(x=0, color='black', linestyle='-', linewidth=0.8)
        
        # Finalisation du plot
        self._finalize_plot(
            ax,
            title="LIME Feature Importance",
            xlabel="Feature Contribution",
            ylabel="Features",
            save_path=save_path
        )
    
    # Méthode de visualisation de multiples explications LIME
    def plot_lime_comparison(
        self,
        lime_dict: Dict[str, Dict[str, float]],
        figsize: Optional[Tuple[int, int]] = None,
        save_path: Optional[os.PathLike] = None,
        title: str = "LIME Explanations Comparison",
        max_features: int = 10
    ) -> None:
        """Compare LIME explanations across multiple samples.
        
        Creates a heatmap showing feature contributions across samples.
        
        Args:
            lime_dict: Dict mapping sample IDs to their LIME values.
            figsize: Figure size tuple.
            save_path: Path to save figure.
            title: Plot title.
            max_features: Maximum number of features to display.
        """
        if not lime_dict:
            raise ValueError("No LIME data provided.")
        
        # Collecte de toutes les features uniques
        all_features = set()
        for lime_vals in lime_dict.values():
            all_features.update(lime_vals.keys())
        
        # Calcul de l'importance moyenne absolue pour le tri
        feature_avg = {}
        for feature in all_features:
            values = [
                abs(lime_vals.get(feature, 0)) 
                for lime_vals in lime_dict.values()
            ]
            feature_avg[feature] = np.mean(values)
        
        # Sélection des top features
        top_features = sorted(
            feature_avg.items(),
            key=lambda x: x[1],
            reverse=True
        )[:max_features]
        selected_features = [item[0] for item in top_features]
        
        sample_ids = list(lime_dict.keys())
        
        # Construction de la matrice
        matrix = np.zeros((len(sample_ids), len(selected_features)))
        for i, sample_id in enumerate(sample_ids):
            for j, feature in enumerate(selected_features):
                matrix[i, j] = lime_dict[sample_id].get(feature, 0)
        
        # Configuration de la figure
        fig, ax = self._setup_figure(
            figsize or (12, max(6, len(sample_ids) * 0.3))
        )
        
        # Création du heatmap
        im = ax.imshow(matrix, cmap='RdBu_r', aspect='auto')
        
        # Colorbar
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label("Feature Contribution", fontsize=12)
        
        # Configuration des axes
        ax.set_xticks(range(len(selected_features)))
        display_features = [
            f[:12] + "..." if len(f) > 12 else f 
            for f in selected_features
        ]
        ax.set_xticklabels(display_features, rotation=45, ha="right")
        
        ax.set_yticks(range(len(sample_ids)))
        ax.set_yticklabels(sample_ids)
        
        # Finalisation
        self._finalize_plot(
            ax,
            title=title,
            xlabel="Features",
            ylabel="Samples",
            save_path=save_path
        )


# Classe de visualisation générale des features importances
class FeatureImportanceVisualizer(BaseVisualizer):
    """Visualizer for general feature importance analysis.
    
    Provides methods for visualizing and comparing feature importances from
    different methods (native, permutation, SHAP global, etc.).
    
    Example:
        ```python
        from models import FeatureImportanceClassifier
        from graphs import FeatureImportanceVisualizer
        
        # Entraînement du prédicteur
        predictor = FeatureImportanceClassifier(
            model=RandomForestClassifier(),
            global_importance_methods=["native", "permutation", "shap"]
        )
        predictor.fit(X, y, column_types)
        
        # Création des visualisations
        visualizer = FeatureImportanceVisualizer()
        visualizer.plot_from_predictor(predictor=predictor, X=X_test, y=y_test)
        ```
    """
    
    # Méthode de visualisation en barres d'une feature importance
    def plot_importance_bar(
        self,
        importances: Dict[str, float],
        title: str = "Feature Importance",
        figsize: Optional[Tuple[int, int]] = None,
        save_path: Optional[os.PathLike] = None,
        max_features: int = 20,
        color: str = "#0074D9"
    ) -> None:
        """Plot feature importances as a horizontal bar chart.
        
        Args:
            importances: Dict mapping feature names to importance values.
            title: Plot title.
            figsize: Figure size tuple.
            save_path: Path to save figure.
            max_features: Maximum number of features to display.
            color: Bar color.
        """
        # Tri et sélection des top features
        sorted_imp = sorted(
            importances.items(),
            key=lambda x: x[1],
            reverse=True
        )[:max_features]
        
        if not sorted_imp:
            raise ValueError("No importance data to plot.")
        
        features, values = zip(*sorted_imp)
        
        # Configuration de la figure
        fig, ax = self._setup_figure(
            figsize or (10, max(6, len(features) * 0.4))
        )
        
        # Création du barplot
        y_pos = range(len(features))
        ax.barh(y_pos, values, color=color, alpha=0.8)
        
        # Annotations des valeurs
        max_val = max(values) if values else 1
        for i, (feature, val) in enumerate(zip(features, values)):
            ax.text(
                val + max_val * 0.01,
                i,
                f"{val:.4f}",
                va="center",
                fontsize=10
            )
        
        # Configuration des axes
        ax.set_yticks(y_pos)
        display_features = [
            f[:25] + "..." if len(f) > 25 else f 
            for f in features
        ]
        ax.set_yticklabels(display_features)
        ax.invert_yaxis()  # Top feature en haut
        
        # Finalisation
        self._finalize_plot(
            ax,
            title=title,
            xlabel="Importance",
            ylabel="Features",
            save_path=save_path
        )
    
    # Méthode de comparaison de multiples features importances
    def plot_importance_comparison(
        self,
        importance_dict: Dict[str, Dict[str, float]],
        figsize: Optional[Tuple[int, int]] = None,
        save_path: Optional[os.PathLike] = None,
        title: str = "Feature Importance Comparison",
        max_features: int = 15
    ) -> None:
        """Compare feature importances from different methods.
        
        Creates a grouped horizontal bar chart comparing importances across
        different calculation methods.
        
        Args:
            importance_dict: Dict mapping method names to their importance dicts.
            figsize: Figure size tuple.
            save_path: Path to save figure.
            title: Plot title.
            max_features: Maximum number of features to display.
        """
        if not importance_dict:
            raise ValueError("No importance data provided.")
        
        # Collecte des features uniques
        all_features = set()
        for imp in importance_dict.values():
            all_features.update(imp.keys())
        
        # Calcul de l'importance moyenne pour le tri
        feature_avg = {}
        for feature in all_features:
            values = [
                imp.get(feature, 0) 
                for imp in importance_dict.values()
            ]
            feature_avg[feature] = np.mean(values)
        
        # Sélection des top features
        top_features = sorted(
            feature_avg.items(),
            key=lambda x: x[1],
            reverse=True
        )[:max_features]
        selected_features = [item[0] for item in top_features]
        
        method_names = list(importance_dict.keys())
        n_methods = len(method_names)
        n_features = len(selected_features)
        
        # Configuration de la figure
        fig, ax = self._setup_figure(
            figsize or (12, max(8, n_features * 0.5))
        )
        
        # Calcul des positions des barres
        bar_height = 0.8 / n_methods
        y_positions = np.arange(n_features)
        colors = self._get_colors(n_methods, categorical=True)
        
        # Tracé des barres pour chaque méthode
        for i, (method_name, imp) in enumerate(importance_dict.items()):
            values = [imp.get(feature, 0) for feature in selected_features]
            y_pos = y_positions + i * bar_height - (n_methods - 1) * bar_height / 2
            ax.barh(
                y_pos,
                values,
                bar_height,
                label=method_name,
                color=colors[i],
                alpha=0.8
            )
        
        # Configuration des axes
        ax.set_yticks(y_positions)
        display_features = [
            f[:20] + "..." if len(f) > 20 else f 
            for f in selected_features
        ]
        ax.set_yticklabels(display_features)
        ax.invert_yaxis()
        ax.legend(loc="lower right")
        
        # Finalisation
        self._finalize_plot(
            ax,
            title=title,
            xlabel="Importance",
            ylabel="Features",
            save_path=save_path
        )
    
    # Méthode de visualisation d'un heatmap des importances locales
    def plot_local_importance_heatmap(
        self,
        local_importances: Dict[str, Dict[str, float]],
        figsize: Optional[Tuple[int, int]] = None,
        save_path: Optional[os.PathLike] = None,
        title: str = "Local Feature Importance Heatmap",
        max_features: int = 15,
        cmap: str = "RdBu_r"
    ) -> None:
        """Plot heatmap of local feature importances across samples.
        
        Creates a heatmap showing how feature importances vary across samples.
        
        Args:
            local_importances: Dict mapping sample indices to their importance dicts.
            figsize: Figure size tuple.
            save_path: Path to save figure.
            title: Plot title.
            max_features: Maximum number of features to display.
            cmap: Colormap name.
        """
        if not local_importances:
            raise ValueError("No local importance data provided.")
        
        # Collecte des features
        all_features = set()
        for imp in local_importances.values():
            all_features.update(imp.keys())
        
        # Calcul de l'importance moyenne absolue
        feature_avg = {}
        for feature in all_features:
            values = [
                abs(imp.get(feature, 0)) 
                for imp in local_importances.values()
            ]
            feature_avg[feature] = np.mean(values)
        
        # Sélection des top features
        top_features = sorted(
            feature_avg.items(),
            key=lambda x: x[1],
            reverse=True
        )[:max_features]
        selected_features = [item[0] for item in top_features]
        
        sample_names = list(local_importances.keys())
        
        # Construction de la matrice
        matrix = np.zeros((len(sample_names), len(selected_features)))
        for i, sample in enumerate(sample_names):
            for j, feature in enumerate(selected_features):
                matrix[i, j] = local_importances[sample].get(feature, 0)
        
        # Configuration de la figure
        fig, ax = self._setup_figure(
            figsize or (12, max(6, len(sample_names) * 0.3))
        )
        
        # Création du heatmap
        im = ax.imshow(matrix, cmap=cmap, aspect="auto")
        
        # Colorbar
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label("Importance", fontsize=12)
        
        # Configuration des axes
        ax.set_xticks(range(len(selected_features)))
        display_features = [
            f[:12] + "..." if len(f) > 12 else f 
            for f in selected_features
        ]
        ax.set_xticklabels(display_features, rotation=45, ha="right")
        
        ax.set_yticks(range(len(sample_names)))
        ax.set_yticklabels(sample_names)
        
        # Finalisation
        self._finalize_plot(
            ax,
            title=title,
            xlabel="Features",
            ylabel="Samples",
            save_path=save_path
        )

    # Méthode de visualisation directe depuis un predictor
    def plot_from_predictor(
        self,
        predictor: PredictorType,
        X: pd.DataFrame,
        y: pd.Series,
        method: Optional[str] = None,
        preprocessing_step: Optional[str] = None,
        figsize: Optional[Tuple[int, int]] = None,
        save_path: Optional[os.PathLike] = None,
        max_features: int = 20
    ) -> None:
        """Plot feature importances directly from a predictor.
        
        Automatically retrieves feature importances from the predictor and
        creates appropriate visualizations.
        
        Args:
            predictor: Trained predictor instance (FeatureImportanceClassifier
                or FeatureImportanceRegressor).
            X: Feature data for importance computation.
            y: Target data for importance computation.
            method: Specific method to plot (if None, plots all available methods).
            preprocessing_step: Preprocessing step for importance computation.
            figsize: Figure size tuple.
            save_path: Path to save figure.
            max_features: Maximum features to display.
        """
        # Récupération des importances via le predictor
        importances = predictor.get_global_importance(
            X=X,
            y=y,
            preprocessing_step=preprocessing_step
        )
        
        # Sélection de la visualisation appropriée selon le format des données
        if method is not None and isinstance(importances, dict) and method in importances:
            # Visualisation d'une méthode spécifique
            self.plot_importance_bar(
                importances=importances[method],
                title=f"Feature Importance - {method.upper()}",
                figsize=figsize,
                save_path=save_path,
                max_features=max_features
            )
        elif isinstance(importances, dict) and all(isinstance(v, dict) for v in importances.values()):
            # Visualisation comparative de multiples méthodes
            self.plot_importance_comparison(
                importance_dict=importances,
                figsize=figsize,
                save_path=save_path,
                max_features=max_features
            )
        else:
            # Visualisation d'une seule méthode (format simple)
            method_name = (
                predictor.global_importance_methods[0] 
                if predictor.global_importance_methods 
                else "unknown"
            )
            self.plot_importance_bar(
                importances=importances,
                title=f"Feature Importance - {method_name.upper()}",
                figsize=figsize,
                save_path=save_path,
                max_features=max_features
            )