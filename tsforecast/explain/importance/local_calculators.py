"""Local feature importance calculators: SHAP and LIME.

``SHAPLocalCalculator`` returns the SHAP value of each row and feature (and the SHAP interaction
values of a tree model); ``LIMELocalCalculator`` returns the weights of a local linear surrogate,
placed by feature index, and its raw LIME explanations through ``explain``. Both return a
``DataFrame`` indexed like the explained rows and register their names with
``ImportanceCalculatorFactory``.
"""
# Importation des modules
# Modules standards
from typing import Any, Dict, List, Optional, Sequence, Tuple

# Modules de data science
import numpy as np
import pandas as pd

# Modules du package
from tsforecast.utils._optional import import_optional

from .protocols import ImportanceCalculatorFactory
from .utils import (
    _as_frame,
    _CalculatorRepr,
    _check_missing,
    _check_numeric,
    _class_selection,
    _ClassSelection,
    _explained_row,
    _is_classifier,
    _local_frame,
    _numeric_values,
    _prediction_function,
    _probe,
    _seed_from,
    _select_classes,
    _SHAPCalculatorBase,
    _unfrozen,
)

# Clé des poids de la prédiction dans as_map() d'une explication LIME de régression
_LIME_REGRESSION_KEY = 1


# Calculateur des valeurs SHAP de chaque ligne
class SHAPLocalCalculator(_SHAPCalculatorBase):
    """SHAP value of each feature for the prediction of each row.

    The values of a row add up, with the base value, to the prediction of
    the model (``predict`` for a regressor, the probability of the explained
    class for a classifier).

    Args:
        algorithm: Algorithm of ``shap.Explainer``: ``'auto'`` (exact up to
            ten features, permutation beyond), ``'exact'``, ``'permutation'``,
            ``'partition'``, ``'tree'`` or ``'linear'``.
        max_evals: Evaluations of the model per row, None for the default.
        random_state: Seed of numpy's global generator before each call.

    Examples:
        >>> import pandas as pd
        >>> from sklearn.linear_model import LinearRegression
        >>> X = pd.DataFrame({'a': [0.0, 1.0, 2.0, 3.0], 'b': [1.0, 0.0, 1.0, 0.0]})
        >>> model = LinearRegression().fit(X, 2 * X['a'])
        >>> SHAPLocalCalculator().compute(model, X.iloc[:1], background=X).round(3)
        feature    a    b
        0       -3.0  0.0
    """

    # Nom de la méthode
    name = "shap"
    # Type d'importance
    kind = "local"

    # Méthode de calcul des valeurs SHAP de chaque ligne
    def compute(
        self,
        model: Any,
        X: Any,
        *,
        background: Any = None,
        feature_names: Optional[Sequence[str]] = None,
        explainer: Any = None,
        classes: Any = None,
        explanation: Any = None,
    ) -> pd.DataFrame:
        """Compute the SHAP value of each row and feature of ``X``.

        Args:
            model: Fitted explained model.
            X: Rows to explain.
            background: Reference rows, needed without ``explainer`` and
                ``explanation``.
            feature_names: Names of the columns of ``X``.
            explainer: Explainer to reuse.
            classes: Classes explained for a classifier: None for the
                predicted class of each row, a label, or a list of labels.
            explanation: ``shap.Explanation`` of the rows of ``X`` to read
                instead of computing one.

        Returns:
            ``DataFrame`` indexed like ``X``.

        Raises:
            ImportError: If shap is not installed and an explanation is computed.
            ValueError: If ``explanation`` describes other features or rows,
                or see :meth:`explain`.
        """
        # Lignes expliquées, nommées
        frame = _as_frame(X, feature_names)
        # Explication : celle donnée, ou calculée sur les lignes
        if explanation is None:
            explanation = self.explain(model, frame, background=background, explainer=explainer)
        # Refus d'une explication d'autres variables ou d'autres lignes
        names = [str(name) for name in explanation.feature_names]
        # Refus d'une explication d'autres variables
        if names != list(frame.columns):
            raise ValueError(f"The explanation describes the features {names}, and X has {list(frame.columns)}")
        # Refus d'une explication d'un autre nombre de lignes
        if len(explanation.values) != len(frame):
            raise ValueError(f"The explanation has {len(explanation.values)} rows, and X has {len(frame)}")
        # Classes expliquées, puis valeurs gardées
        selection = _class_selection(model, frame, classes)
        values = _select_classes(np.asarray(explanation.values, dtype="float64"), selection)
        # Table des contributions, indexée comme X (colonnes par classe pour une liste de classes)
        return _local_frame(values, frame.index, names, None if selection is None else selection.labels)

    # Méthode de calcul des valeurs d'interaction SHAP d'un modèle à arbres
    def compute_interactions(self, model: Any, X: Any) -> np.ndarray:
        """Compute the SHAP interaction values of a tree model.

        Args:
            model: Fitted tree model (forest, boosting).
            X: Rows to explain.

        Returns:
            Array ``(n, f, f)`` of the interaction values of each pair of features.

        Raises:
            ImportError: If shap is not installed.
            ValueError: If the model is not a tree model.
        """
        # Estimateur désenveloppé, refusé s'il n'est pas à arbres
        estimator = _unfrozen(model)
        # Refus d'un modèle qui n'est ni un ensemble d'arbres ni un booster
        if not (hasattr(estimator, "get_booster") or hasattr(estimator, "estimators_")):
            raise ValueError(
                "SHAP interaction values are only available for tree models (forests, gradient boosting, XGBoost)"
            )
        # Import différé de shap, dépendance optionnelle
        shap = import_optional("shap", "explain-shap")
        frame = _as_frame(X)
        # Valeurs d'interaction de chaque paire de variables, par l'explainer des arbres
        return shap.TreeExplainer(estimator).shap_interaction_values(_numeric_values(frame))


# Fonction de détection des colonnes catégorielles des lignes de référence
def _detect_categorical(values: np.ndarray, threshold: int) -> Tuple[List[int], Dict[int, List[str]]]:
    """Return the columns with few distinct values, and the names of their values.

    A column is categorical when it has at most ``threshold`` distinct values
    that are all integers, or at most five distinct values.

    Args:
        values: Reference rows, float array.
        threshold: Maximum number of distinct values of a categorical column.

    Returns:
        Positions of the categorical columns, and dictionary position -> names
        of the sorted distinct values.

    Examples:
        >>> import numpy as np
        >>> _detect_categorical(np.array([[0.0, 0.5], [1.0, 1.7], [0.0, 2.9]]), 10)
        ([0, 1], {0: ['0', '1'], 1: ['0.5', '1.7', '2.9']})
    """
    # Positions et noms des valeurs des colonnes catégorielles
    positions, names = [], {}
    # Parcours des colonnes : nombre et nature des valeurs distinctes
    for position in range(values.shape[1]):
        distinct = np.unique(values[:, position])
        # Cas d'une colonne aux valeurs distinctes peu nombreuses, entières ou très peu nombreuses
        if len(distinct) <= threshold and (np.all(distinct == np.round(distinct)) or len(distinct) <= 5):
            positions.append(position)
            names[position] = [str(int(value)) if value == int(value) else str(value) for value in distinct]
    return positions, names


# Calculateur des poids LIME de chaque ligne
class LIMELocalCalculator(_CalculatorRepr):
    """Weights of a local linear surrogate of the model around each row.

    Each row gets its own ``LimeTabularExplainer``, seeded with the same
    seed, so that its weights do not depend on the other rows. The mode
    (classification or regression) follows the model; the weights are read
    by feature index, a feature left out of the surrogate weighing 0.0.
    Errors of the model or of LIME are raised. A regressor declaring
    ``predict_rowwise`` receives the samples of a row at the labels of that
    row.

    Args:
        num_features: Number of features of the surrogate; None for all of
            them, without feature selection.
        num_samples: Number of rows sampled around each row.
        discretize_continuous: If True, the continuous features are
            discretized into quartiles.
        model_regressor: Surrogate regressor, None for LIME's ridge.
        categorical_features: Positions or names of the categorical features;
            None to detect them when ``auto_detect_categorical`` is True.
        categorical_names: Dictionary position -> names of the values of a
            categorical feature.
        auto_detect_categorical: If True, the columns with few distinct
            values are categorical.
        categorical_threshold: Maximum number of distinct values of a
            detected categorical column.
        random_state: Seed of each explainer.

    Examples:
        >>> LIMELocalCalculator(num_samples=500)
        LIMELocalCalculator(num_samples=500)
    """

    # Nom de la méthode
    name = "lime"
    # Type d'importance
    kind = "local"
    # Règle de remontée : poids du substitut linéaire sommés
    aggregation = "local"

    # Initialisation : stockage des paramètres
    def __init__(
        self,
        num_features: Optional[int] = None,
        num_samples: int = 5000,
        discretize_continuous: bool = True,
        model_regressor: Any = None,
        categorical_features: Optional[Sequence[Any]] = None,
        categorical_names: Optional[Dict[int, List[str]]] = None,
        auto_detect_categorical: bool = True,
        categorical_threshold: int = 10,
        random_state: Any = None,
    ) -> None:
        """Store the parameters unchanged."""
        # Stockage des paramètres tels que reçus (convention sklearn)
        self.num_features = num_features
        self.num_samples = num_samples
        self.discretize_continuous = discretize_continuous
        self.model_regressor = model_regressor
        self.categorical_features = categorical_features
        self.categorical_names = categorical_names
        self.auto_detect_categorical = auto_detect_categorical
        self.categorical_threshold = categorical_threshold
        self.random_state = random_state

    # Méthode de résolution des colonnes catégorielles
    def _categorical(self, values: np.ndarray, names: List[str]) -> Tuple[List[int], Optional[Dict[int, List[str]]]]:
        """Return the positions of the categorical columns and the names of their values."""
        # Cas de colonnes données : noms convertis en positions
        if self.categorical_features is not None:
            # Position de chaque colonne donnée par son nom ou par sa position
            positions = [names.index(str(item)) if isinstance(item, str) else int(item) for item in self.categorical_features]
            return positions, self.categorical_names
        # Cas de la détection automatique
        if self.auto_detect_categorical:
            # Colonnes catégorielles détectées, et noms de leurs valeurs
            positions, detected = _detect_categorical(values, self.categorical_threshold)
            return positions, self.categorical_names if self.categorical_names is not None else detected
        # Cas sans colonne catégorielle
        return [], self.categorical_names

    # Méthode de calcul des explications LIME des lignes
    def _explain_rows(
        self, model: Any, X: Any, background: Any, feature_names: Optional[Sequence[str]], classes: Any
    ) -> Tuple[pd.DataFrame, List[str], List[Any], Optional[_ClassSelection]]:
        """Return the rows, the names, one LIME explanation per row and the explained classes."""
        # Import différé de lime, dépendance optionnelle
        lime_tabular = import_optional("lime.lime_tabular", "explain-lime")
        # Contrôles des lignes expliquées et de référence : colonnes numériques, valeurs manquantes
        frame = _as_frame(X, feature_names)
        names = list(frame.columns)
        # Lignes de référence, aux mêmes colonnes
        reference = _as_frame(background, names)
        _check_numeric(frame, "LIME")
        _check_numeric(reference, "LIME")
        # Valeurs flottantes des lignes expliquées et de référence
        values, reference_values = _numeric_values(frame), _numeric_values(reference)
        _check_missing(values, names, "LIME", model)
        _check_missing(reference_values, names, "LIME", model)
        # Fonction de prédiction, essayée sur une ligne de référence (aux étiquettes de la première ligne
        # expliquée pour un modèle ligne à ligne)
        prediction = _prediction_function(model, names, "LIME")
        _probe(prediction, reference_values[:1], "LIME", labels=frame.index[:1])
        # Mode, classes expliquées et colonnes catégorielles
        classifier = _is_classifier(model)
        selection = _class_selection(model, frame, classes)
        categorical, categorical_names = self._categorical(reference_values, names)
        # Graine commune aux explainers des lignes
        seed = _seed_from(self.random_state)
        # Nombre de variables du substitut : toutes, sans sélection, quand None
        num_features = len(names) if self.num_features is None else self.num_features
        # Explication LIME de chaque ligne, dans l'ordre des lignes
        explanations = []
        # Parcours des lignes : un explainer et une explication LIME par ligne
        for row in range(len(values)):
            # Explainer propre à la ligne, ensemencé comme les autres
            explainer = lime_tabular.LimeTabularExplainer(
                reference_values,
                mode="classification" if classifier else "regression",
                feature_names=names,
                class_names=[str(label) for label in model.classes_] if classifier else None,
                categorical_features=categorical,
                categorical_names=categorical_names,
                discretize_continuous=self.discretize_continuous,
                feature_selection="none" if self.num_features is None else "auto",
                random_state=seed,
            )
            # Classes expliquées de la ligne : celle de la ligne, ou les classes listées
            if selection is None:
                # Cas d'un régresseur : clé unique de LIME
                labels = (_LIME_REGRESSION_KEY,)
            # Cas d'une classe par ligne
            elif selection.rows is not None:
                labels = (int(selection.rows[row]),)
            else:
                # Cas d'une liste de classes : un jeu de poids par classe
                labels = tuple(int(position) for position in selection.blocks)
            # Échantillons de la ligne prédits à ses étiquettes (modèle ligne à ligne)
            with _explained_row(frame.index[[row]]):
                explanations.append(
                    explainer.explain_instance(
                        values[row],
                        prediction,
                        labels=labels,
                        num_features=num_features,
                        num_samples=self.num_samples,
                        model_regressor=self.model_regressor,
                    )
                )
        # Lignes, noms, explications et classes expliquées
        return frame, names, explanations, selection

    # Méthode des explications LIME brutes
    def explain(
        self,
        model: Any,
        X: Any,
        *,
        background: Any,
        feature_names: Optional[Sequence[str]] = None,
        classes: Any = None,
    ) -> pd.Series:
        """Return the LIME explanation of each row of ``X``.

        Args:
            model: Fitted explained model.
            X: Rows to explain.
            background: Reference rows (statistics and sampling of LIME).
            feature_names: Names of the columns of ``X``.
            classes: Classes explained for a classifier (see :meth:`compute`).

        Returns:
            ``Series`` indexed like ``X`` of ``lime.explanation.Explanation``
            objects (``as_list()``, ``as_pyplot_figure()``...).

        Raises:
            ImportError: If lime is not installed.
            ValueError: If a column is not numeric, if a value is missing, or
                if the model fails without the index of ``X`` (or, explained
                row by row, at the labels of the first row).
        """
        # Explications LIME de chaque ligne
        frame, _, explanations, _ = self._explain_rows(model, X, background, feature_names, classes)
        # Dtype object explicite : objets explication LIME, hétérogènes pour pandas
        return pd.Series(explanations, index=frame.index, dtype=object, name=self.name)

    # Méthode de calcul des poids LIME de chaque ligne
    def compute(
        self,
        model: Any,
        X: Any,
        *,
        background: Any,
        feature_names: Optional[Sequence[str]] = None,
        explainer: Any = None,
        classes: Any = None,
    ) -> pd.DataFrame:
        """Compute the weight of each feature in the surrogate of each row.

        Args:
            model: Fitted explained model.
            X: Rows to explain.
            background: Reference rows (statistics and sampling of LIME).
            feature_names: Names of the columns of ``X``.
            explainer: Ignored, each row builds its own explainer.
            classes: Classes explained for a classifier: None for the
                predicted class of each row, a label, or a list of labels.

        Returns:
            ``DataFrame`` indexed like ``X``, 0.0 for a feature left out of a
            surrogate.

        Raises:
            ImportError: If lime is not installed.
            ValueError: See :meth:`explain`.
        """
        # Explications LIME de chaque ligne, avec les classes expliquées
        frame, names, explanations, selection = self._explain_rows(model, X, background, feature_names, classes)
        # Clés lues dans as_map() de chaque ligne : une colonne de clés par classe listée
        if selection is None:
            # Cas d'un régresseur : une clé unique par ligne
            keys = np.full((len(frame), 1), _LIME_REGRESSION_KEY)
        elif selection.rows is not None:
            # Cas d'une classe par ligne : la clé de cette classe
            keys = selection.rows.reshape(-1, 1)
        else:
            # Cas d'une liste de classes : les mêmes clés pour toutes les lignes
            keys = np.tile(selection.blocks, (len(frame), 1))
        # Poids (lignes, classes, variables), nuls pour une variable hors du substitut
        weights = np.zeros((len(frame), keys.shape[1], len(names)), dtype="float64")
        # Parcours des lignes et des classes : poids placés par indice de variable
        for row, explanation in enumerate(explanations):
            # Poids de la ligne : dictionnaire clé -> couples (variable, poids)
            local = explanation.as_map()
            for block, key in enumerate(keys[row]):
                for position, weight in local[int(key)]:
                    weights[row, block, position] = weight
        # Cas d'une classe par ligne ou d'un régresseur : une colonne par variable
        if selection is None or selection.rows is not None:
            return _local_frame(weights[:, 0, :], frame.index, names)
        # Cas d'une liste de classes : un bloc de colonnes par classe
        return _local_frame(weights, frame.index, names, selection.labels)


# Enregistrement des calculateurs locaux du paquet
ImportanceCalculatorFactory.register_local("shap", SHAPLocalCalculator)
ImportanceCalculatorFactory.register_local("lime", LIMELocalCalculator)
