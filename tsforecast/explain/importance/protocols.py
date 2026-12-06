"""Protocols of the feature importance calculators and their registry.

``GlobalImportanceCalculator`` and ``LocalImportanceCalculator`` describe what the explanation
functions call: a ``compute`` method on the fitted explained model, a ``name``, a ``kind`` and an
``aggregation`` rule saying how the importances reach the columns of an earlier step.
``ImportanceCalculatorFactory`` creates the registered calculators from their names.
"""
# Importation des modules
# Modules standards
from typing import Any, Dict, List, Optional, Protocol, Sequence, runtime_checkable

# Modules de data science
import pandas as pd

# Règles de remontée des importances vers les colonnes d'une étape antérieure
AGGREGATIONS = ("global", "local", None)


# Protocole des calculateurs d'importance globale
@runtime_checkable
class GlobalImportanceCalculator(Protocol):
    """Calculator of one global importance per feature.

    Attributes:
        name: Name of the method, also the main column of the result.
        kind: ``'global'``.
        aggregation: How the importances reach the columns of an earlier step.
            ``None``: computed directly at the requested level, the columns of
            that level going through the rest of the pipeline (permutation).
            ``'global'``: importances of the inputs of the final estimator,
            read without data and summed over the children of each column
            (native importances). ``'local'``: derived from local values,
            which are summed before the global importance is taken (SHAP).

    Examples:
        >>> from tsforecast.explain.importance import PermutationImportanceCalculator
        >>> isinstance(PermutationImportanceCalculator(), GlobalImportanceCalculator)
        True
    """

    # Nom de la méthode et colonne principale du résultat
    name: str
    # Type d'importance : 'global'
    kind: str
    # Règle de remontée des importances vers une étape antérieure
    aggregation: Optional[str]

    # Méthode de calcul des importances globales
    def compute(
        self,
        model: Any,
        X: Any,
        *,
        y: Any = None,
        feature_names: Optional[Sequence[str]] = None,
        explainer: Any = None,
    ) -> pd.DataFrame:
        """Compute the global importance of each feature of ``X``.

        Args:
            model: Fitted model explained, which receives ``X``.
            X: Features, a ``DataFrame`` whose columns are the explained
                features (None when the method reads the model alone).
            y: Target, for the methods that score the model.
            feature_names: Names of the features, in the order of the columns.
            explainer: Explainer reused by the method, when it builds one.

        Returns:
            ``DataFrame`` of float64 indexed by the feature names (index named
            ``'feature'``): a column named after the method, and optional
            companion columns ``<name>_<statistic>``.
        """
        ...


# Protocole des calculateurs d'importance locale
@runtime_checkable
class LocalImportanceCalculator(Protocol):
    """Calculator of one contribution per row and feature.

    Attributes:
        name: Name of the method.
        kind: ``'local'``.
        aggregation: ``'local'`` when the contributions of the children of a
            column add up to the contribution of the column (SHAP, LIME);
            ``None`` when the method computes directly at the requested level.

    Examples:
        >>> from tsforecast.explain.importance import LIMELocalCalculator
        >>> isinstance(LIMELocalCalculator(), LocalImportanceCalculator)
        True
    """

    # Nom de la méthode
    name: str
    # Type d'importance : 'local'
    kind: str
    # Règle de remontée des contributions vers une étape antérieure
    aggregation: Optional[str]

    # Méthode de calcul des contributions locales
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
        """Compute the contribution of each feature to the prediction of each row of ``X``.

        Args:
            model: Fitted model explained, which receives ``X``.
            X: Rows to explain, a ``DataFrame`` whose columns are the
                explained features.
            background: Reference rows, with the columns of ``X``.
            feature_names: Names of the features, in the order of the columns.
            explainer: Explainer reused by the method, when it builds one.
            classes: Classes explained for a classifier: None for the
                predicted class of each row, a label, or a list of labels.

        Returns:
            ``DataFrame`` of float64 indexed like ``X``: one column per feature
            (index of the columns named ``'feature'``), or a ``(class, feature)``
            ``MultiIndex`` for a list of classes.
        """
        ...


# Registre des calculateurs d'importance, créés à partir de leur nom
class ImportanceCalculatorFactory:
    """Registry creating the importance calculators from their names.

    The calculators of the package register at import: ``'native'``,
    ``'permutation'`` and ``'shap'`` for the global importance, ``'shap'``
    and ``'lime'`` for the local importance.

    Examples:
        >>> ImportanceCalculatorFactory.list_global_methods()
        ['native', 'permutation', 'shap']
        >>> ImportanceCalculatorFactory.get_local_calculator('lime').kind
        'local'
    """

    # Dictionnaire nom -> classe des calculateurs globaux
    _global_calculators: Dict[str, type] = {}
    # Dictionnaire nom -> classe des calculateurs locaux
    _local_calculators: Dict[str, type] = {}

    # Méthode d'ajout d'un calculateur global au registre
    @classmethod
    def register_global(cls, name: str, calculator_class: type) -> None:
        """Register a global importance calculator under ``name``.

        Args:
            name: Name of the method.
            calculator_class: Class following :class:`GlobalImportanceCalculator`.
        """
        # Enregistrement de la classe sous son nom
        cls._global_calculators[name] = calculator_class

    # Méthode d'ajout d'un calculateur local au registre
    @classmethod
    def register_local(cls, name: str, calculator_class: type) -> None:
        """Register a local importance calculator under ``name``.

        Args:
            name: Name of the method.
            calculator_class: Class following :class:`LocalImportanceCalculator`.
        """
        # Enregistrement de la classe sous son nom
        cls._local_calculators[name] = calculator_class

    # Méthode de création d'un calculateur global
    @classmethod
    def get_global_calculator(cls, method: str, **kwargs: Any) -> GlobalImportanceCalculator:
        """Create the global importance calculator registered under ``method``.

        Args:
            method: Name of the method.
            **kwargs: Parameters of the calculator.

        Returns:
            A new calculator.

        Raises:
            ValueError: If ``method`` is not registered.

        Examples:
            >>> ImportanceCalculatorFactory.get_global_calculator('permutation', n_repeats=3).n_repeats
            3
        """
        # Refus d'une méthode absente du registre
        if method not in cls._global_calculators:
            raise ValueError(
                f"Unknown global importance method {method!r}; available methods: {cls.list_global_methods()}"
            )
        # Nouvelle instance de la classe enregistrée
        return cls._global_calculators[method](**kwargs)

    # Méthode de création d'un calculateur local
    @classmethod
    def get_local_calculator(cls, method: str, **kwargs: Any) -> LocalImportanceCalculator:
        """Create the local importance calculator registered under ``method``.

        Args:
            method: Name of the method.
            **kwargs: Parameters of the calculator.

        Returns:
            A new calculator.

        Raises:
            ValueError: If ``method`` is not registered.

        Examples:
            >>> ImportanceCalculatorFactory.get_local_calculator('shap').name
            'shap'
        """
        # Refus d'une méthode absente du registre
        if method not in cls._local_calculators:
            raise ValueError(
                f"Unknown local importance method {method!r}; available methods: {cls.list_local_methods()}"
            )
        # Nouvelle instance de la classe enregistrée
        return cls._local_calculators[method](**kwargs)

    # Méthode d'énumération des méthodes globales
    @classmethod
    def list_global_methods(cls) -> List[str]:
        """Return the names of the registered global methods, in order of registration."""
        return list(cls._global_calculators)

    # Méthode d'énumération des méthodes locales
    @classmethod
    def list_local_methods(cls) -> List[str]:
        """Return the names of the registered local methods, in order of registration."""
        return list(cls._local_calculators)
