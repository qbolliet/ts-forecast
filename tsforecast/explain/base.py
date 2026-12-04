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
# Importation des modules
# Modules standards
import logging
from abc import ABC
from copy import deepcopy
from numbers import Integral
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Sequence, Tuple, Union

# Modules de data science
import numpy as np
import pandas as pd
import scipy.sparse as sp

# Sklearn
from sklearn.base import BaseEstimator, ClassifierMixin, MetaEstimatorMixin, RegressorMixin, clone, is_classifier
from sklearn.compose import ColumnTransformer
from sklearn.frozen import FrozenEstimator
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.utils import check_random_state, get_tags
from sklearn.utils.metadata_routing import MetadataRouter, MethodMapping, _routing_enabled, process_routing
from sklearn.utils.metaestimators import available_if
from sklearn.utils.validation import _num_samples, check_is_fitted, validate_data

# Modules du package
# Features importances
from .importance.protocols import ImportanceCalculatorFactory

# Journalisation : aucun handler n'est configuré ici, c'est à l'application d'en fournir un
logger = logging.getLogger(__name__)

# Étape d'explication désignant les colonnes d'origine de X
_ORIGINAL_STEP = "original"
# Méthodes de l'estimateur enveloppé appelées par le prédicteur, chacune routant ses métadonnées
_ROUTED_METHODS = ("fit", "predict", "score", "predict_proba", "predict_log_proba", "decision_function")
# Méthodes d'importance recevant X sous la forme apprise par le modèle (DataFrame indexé compris)
_FRAME_METHODS = ("native", "permutation")


# Fonction de contrôle, pour available_if, de la présence d'une méthode sur l'estimateur enveloppé
def _estimator_has(attr: str) -> Callable[[Any], bool]:
    """Return a check that the wrapped estimator has the method ``attr``.

    The check reads the fitted copy ``estimator_`` once it exists, the
    ``estimator`` parameter before. A missing method raises
    ``AttributeError``, which ``available_if`` turns into a missing method of
    the predictor.

    Args:
        attr: Name of the method.

    Returns:
        Function of the predictor returning True, or raising ``AttributeError``.

    Examples:
        >>> from sklearn.linear_model import LinearRegression
        >>> explained = FeatureImportanceRegressor(LinearRegression())
        >>> _estimator_has('predict')(explained)
        True
        >>> _estimator_has('predict_proba')(explained)
        Traceback (most recent call last):
            ...
        AttributeError: 'LinearRegression' object has no attribute 'predict_proba'
    """

    # Fonction de contrôle appliquée au prédicteur
    def check(predictor: Any) -> bool:
        # Copie entraînée après le fit, paramètre avant
        wrapped = predictor.estimator_ if hasattr(predictor, "estimator_") else predictor.estimator
        getattr(wrapped, attr)
        return True

    return check


# Fonction de lecture des étiquettes sklearn de l'estimateur enveloppé
def _wrapped_tags(estimator: Any) -> Optional[Any]:
    """Return the sklearn tags of ``estimator``, or None for an object without tags.

    Args:
        estimator: Wrapped estimator.

    Returns:
        The tags of ``estimator``, or None when ``get_tags`` cannot read them.

    Examples:
        >>> from sklearn.ensemble import HistGradientBoostingRegressor
        >>> _wrapped_tags(HistGradientBoostingRegressor()).input_tags.allow_nan
        True
        >>> _wrapped_tags(object()) is None
        True
    """
    # Lecture des étiquettes, absentes d'un objet qui n'hérite pas de BaseEstimator
    try:
        return get_tags(estimator)
    # Cas d'un objet sans étiquettes
    except (AttributeError, TypeError, ValueError):
        return None


# Fonction de normalisation et de validation des méthodes d'importance demandées
def _check_methods(methods: Any, kind: str) -> List[Any]:
    """Return the requested importance methods as a list, after validation.

    A method is the name of a registered calculator or a calculator instance,
    that is an object with a ``name`` and a ``compute`` method. None means no
    method, and a single name or instance is a list of one method.

    Args:
        methods: None, a name, a calculator instance, or a list or tuple of them.
        kind: ``'global'`` or ``'local'``, the registry the names are read from.

    Returns:
        List of names and calculator instances, in the requested order.

    Raises:
        TypeError: If a method is neither a name nor a calculator instance.
        ValueError: If a name is not registered for ``kind``, or if two methods
            share a name.

    Examples:
        >>> _check_methods('permutation', 'global')
        ['permutation']
        >>> _check_methods(None, 'local')
        []
        >>> _check_methods(['shap', 'shap'], 'local')
        Traceback (most recent call last):
            ...
        ValueError: The local importance method 'shap' is requested twice
    """
    # Noms enregistrés pour ce type d'importance
    registered = (
        ImportanceCalculatorFactory.list_global_methods()
        if kind == "global"
        else ImportanceCalculatorFactory.list_local_methods()
    )
    # Liste des méthodes demandées : aucune, une seule, ou une suite
    if methods is None:
        requested = []
    elif isinstance(methods, (list, tuple)):
        requested = list(methods)
    else:
        requested = [methods]

    # Noms des méthodes déjà rencontrées, pour le refus des doublons
    seen = set()
    # Contrôle de chaque méthode : nom enregistré ou instance de calculateur
    for method in requested:
        # Cas d'un nom : présence au registre
        if isinstance(method, str):
            if method not in registered:
                raise ValueError(f"Unknown {kind} importance method {method!r}; available methods: {registered}")
            name = method
        # Cas d'une instance de calculateur : nom et méthode compute
        elif isinstance(getattr(method, "name", None), str) and callable(getattr(method, "compute", None)):
            name = method.name
        # Cas d'un autre objet
        else:
            raise TypeError(
                f"A {kind} importance method must be a method name or a calculator instance "
                f"(with a name and a compute method), got {type(method).__name__}"
            )
        # Refus d'une méthode demandée deux fois
        if name in seen:
            raise ValueError(f"The {kind} importance method {name!r} is requested twice")
        seen.add(name)
    return requested


# Fonction de validation de la taille de l'échantillon de référence
def _check_n_background(n_background: Any) -> int:
    """Return ``n_background`` after checking that it is an integer of at least 1.

    Args:
        n_background: Requested size of the background sample.

    Returns:
        The size, as an ``int``.

    Raises:
        ValueError: If ``n_background`` is not an integer of at least 1 (a
            boolean is refused).

    Examples:
        >>> _check_n_background(10)
        10
        >>> _check_n_background(0)
        Traceback (most recent call last):
            ...
        ValueError: n_background must be an integer of at least 1, got 0
    """
    # Refus des booléens, des non-entiers et des tailles nulles ou négatives
    if isinstance(n_background, bool) or not isinstance(n_background, Integral) or n_background < 1:
        raise ValueError(f"n_background must be an integer of at least 1, got {n_background!r}")
    return int(n_background)


# Fonction de tirage de l'échantillon de référence parmi les lignes de X
def _sample_rows(X: Any, n_rows: int, random_state: Any) -> Any:
    """Draw ``n_rows`` rows of ``X`` without replacement, kept in the order of ``X``.

    Every row is kept when ``X`` has at most ``n_rows`` rows. A ``DataFrame``
    or a ``Series`` keeps its index and dtypes, a sparse matrix becomes a CSR
    matrix, and any other input becomes a ``numpy`` array. ``X`` is never
    modified.

    Args:
        X: Features.
        n_rows: Number of rows to draw.
        random_state: Seed or generator of the draw (``check_random_state``).

    Returns:
        The drawn rows, as a new object.

    Examples:
        >>> import pandas as pd
        >>> X = pd.DataFrame({'x': [0.0, 1.0, 2.0, 3.0, 4.0]}, index=list('abcde'))
        >>> sample = _sample_rows(X, 3, random_state=0)
        >>> len(sample), sample.index.is_monotonic_increasing
        (3, True)
        >>> _sample_rows(X, 10, random_state=0).index.tolist()
        ['a', 'b', 'c', 'd', 'e']
    """
    # Générateur du tirage
    rng = check_random_state(random_state)
    # Positions des lignes gardées : toutes, ou un tirage sans remise remis dans l'ordre de X
    n_samples = _num_samples(X)
    if n_samples <= n_rows:
        positions = np.arange(n_samples)
    else:
        positions = np.sort(rng.choice(n_samples, size=n_rows, replace=False))
    # Extraction des lignes selon le type de X
    if isinstance(X, (pd.DataFrame, pd.Series)):
        return X.iloc[positions]
    if sp.issparse(X):
        return X.tocsr()[positions]
    return np.asarray(X)[positions]


# Fonction de retrait des enveloppes FrozenEstimator d'un modèle
def _unfrozen(model: Any) -> Any:
    """Return the model inside ``FrozenEstimator`` envelopes, or ``model`` itself.

    Args:
        model: Fitted model, possibly wrapped in ``FrozenEstimator``.

    Returns:
        The innermost wrapped model.

    Examples:
        >>> from sklearn.frozen import FrozenEstimator
        >>> from sklearn.linear_model import Ridge
        >>> ridge = Ridge()
        >>> _unfrozen(FrozenEstimator(FrozenEstimator(ridge))) is ridge
        True
    """
    # Parcours des enveloppes successives
    while isinstance(model, FrozenEstimator):
        model = model.estimator
    return model


# Modèle entraîné coupé à une étape d'explication
class _StepSplit(NamedTuple):
    """A fitted model cut at an explanation step.

    Attributes:
        transformer: Slice transforming ``X`` up to the step, or None when the
            explanation reads the columns of ``X``.
        model: Explained model, which receives the output of ``transformer``.
    """

    # Tranche qui transforme X jusqu'à l'étape, None pour les colonnes de X
    transformer: Optional[Any]
    # Modèle expliqué, qui reçoit la sortie de la tranche
    model: Any


# Fonction de découpage d'un modèle entraîné à une étape d'explication
def _split_at_step(model: Any, step: Optional[str]) -> _StepSplit:
    """Cut a fitted model at an explanation step.

    A pipeline (``Pipeline`` or ``XYPipeline``, possibly wrapped in
    ``FrozenEstimator``) is sliced by indexing, which keeps its class: the
    steps up to ``step`` transform ``X`` and the following ones are explained.
    None explains the input of the final estimator. ``'original'``, like any
    step of a model without steps, explains the columns of ``X``.

    Args:
        model: Fitted estimator or pipeline.
        step: None, ``'original'`` or the name of a step before the final
            estimator.

    Returns:
        The slice transforming ``X`` (or None) and the explained model.

    Raises:
        ValueError: If ``step`` names a step of a model without steps, an
            unknown step, or the final estimator.

    Examples:
        >>> import numpy as np
        >>> from sklearn.linear_model import Ridge
        >>> from sklearn.pipeline import make_pipeline
        >>> from sklearn.preprocessing import StandardScaler
        >>> pipeline = make_pipeline(StandardScaler(), Ridge()).fit(np.eye(3), [0.0, 1.0, 2.0])
        >>> split = _split_at_step(pipeline, None)
        >>> [name for name, _ in split.transformer.steps], type(split.model).__name__
        (['standardscaler'], 'Ridge')
        >>> _split_at_step(pipeline, 'original').transformer is None
        True
    """
    # Modèle désenveloppé : les étapes d'un pipeline gelé restent lisibles
    unwrapped = _unfrozen(model)
    # Cas d'un modèle sans étapes : seules les colonnes de X s'expliquent
    if not isinstance(unwrapped, Pipeline):
        if step not in (None, _ORIGINAL_STEP):
            raise ValueError(
                f"Step {step!r} requested, but {type(unwrapped).__name__} has no steps; "
                f"use None or {_ORIGINAL_STEP!r}"
            )
        return _StepSplit(None, model)
    # Cas des colonnes d'origine : tout le modèle est expliqué
    if step == _ORIGINAL_STEP:
        return _StepSplit(None, model)

    # Noms des étapes, dans l'ordre du pipeline
    names = [name for name, _ in unwrapped.steps]
    # Cas de l'entrée de l'estimateur final
    if step is None:
        # Pipeline réduit à son estimateur final : colonnes de X
        if len(names) == 1:
            return _StepSplit(None, unwrapped[-1])
        return _StepSplit(unwrapped[:-1], unwrapped[-1])
    # Cas d'une étape nommée : connue, et antérieure à l'estimateur final
    if step not in names:
        raise ValueError(f"Unknown step {step!r}; the steps are {names}")
    position = names.index(step)
    if position == len(names) - 1:
        raise ValueError(f"Step {step!r} is the final estimator; use None to explain its input")
    return _StepSplit(unwrapped[: position + 1], unwrapped[position + 1 :])


# Fonction des noms des colonnes reçues par le modèle expliqué
def _feature_names_at(split: _StepSplit, input_names: Sequence[str], n_features: int) -> List[str]:
    """Return the names of the columns received by the explained model.

    Without slice, they are the names of the columns of ``X``. Otherwise, in
    this order: ``get_feature_names_out()`` of the slice, ``feature_names_in_``
    of the explained model, positional names ``x0, x1, ...``.

    Args:
        split: Model cut at the explanation step.
        input_names: Names of the columns of ``X``.
        n_features: Number of columns produced by the slice, for the
            positional names.

    Returns:
        Names as strings, one per column.

    Examples:
        >>> import numpy as np
        >>> from sklearn.linear_model import Ridge
        >>> from sklearn.pipeline import make_pipeline
        >>> from sklearn.preprocessing import FunctionTransformer
        >>> _feature_names_at(_StepSplit(None, Ridge()), ['a', 'b'], 2)
        ['a', 'b']
        >>> pipeline = make_pipeline(FunctionTransformer(), Ridge()).fit(np.eye(2), [0.0, 1.0])
        >>> _feature_names_at(_StepSplit(pipeline[:-1], pipeline[-1]), ['a', 'b'], 2)
        ['x0', 'x1']
    """
    # Cas sans tranche : colonnes de X
    if split.transformer is None:
        return list(input_names)
    # Noms donnés par la tranche, quand chacune de ses étapes sait les produire
    try:
        return [str(name) for name in split.transformer.get_feature_names_out()]
    # Cas d'une étape sans noms de sortie : repli sur le modèle expliqué
    except (AttributeError, TypeError, ValueError):
        pass
    # Noms appris par le modèle expliqué
    learnt = getattr(split.model, "feature_names_in_", None)
    if learnt is not None:
        return [str(name) for name in learnt]
    # Noms positionnels, comme sklearn
    return [f"x{position}" for position in range(n_features)]


# Fonction de mise en forme de X pour le modèle expliqué
def _model_input(model: Any, X: Any) -> Any:
    """Return ``X`` in the form the explained model learnt.

    A model that learnt column names (``feature_names_in_``), such as an
    estimator fitted on a ``DataFrame`` or a forecasting adapter reading the
    date index, receives ``X`` unchanged. Any other model receives the values
    of a ``DataFrame``.

    Args:
        model: Explained model.
        X: Features at the explanation step.

    Returns:
        ``X`` itself, or the array of its values.

    Examples:
        >>> import pandas as pd
        >>> from sklearn.linear_model import Ridge
        >>> X = pd.DataFrame({'a': [0.0, 1.0, 2.0]})
        >>> type(_model_input(Ridge().fit(X, [0.0, 1.0, 2.0]), X)).__name__
        'DataFrame'
        >>> type(_model_input(Ridge().fit(X.to_numpy(), [0.0, 1.0, 2.0]), X)).__name__
        'ndarray'
    """
    # Cas d'un DataFrame donné à un modèle entraîné sans noms de colonnes : valeurs seules
    if isinstance(X, pd.DataFrame) and getattr(model, "feature_names_in_", None) is None:
        return X.to_numpy()
    return X


# Classe de base pour tous les prédicteurs avec des features importances
class BaseFeatureImportancePredictor(MetaEstimatorMixin, BaseEstimator, ABC):
    """Meta-estimator predicting like a wrapped estimator and explaining its predictions.

    The wrapped estimator is a regressor or a classifier, a ``Pipeline``, an
    ``XYPipeline``, a forecasting adapter, or a model already fitted and
    wrapped in ``sklearn.frozen.FrozenEstimator``. ``fit`` fits a clone of it,
    whose predictions are those of the predictor, and records what the
    explanations need: the names of the columns and a background sample of
    rows. The pipeline is cut at the explanation step, and the importance
    calculators are built, when an explanation is requested.

    Args:
        estimator: Estimator to fit and explain.
        global_importance_methods: Global importance method(s): a registered
            name (``'native'``, ``'permutation'``, ``'shap'``), a calculator
            instance, a list of both, or None.
        local_importance_methods: Local importance method(s): ``'shap'``,
            ``'lime'``, a calculator instance, a list of both, or None.
        importance_step: Default explanation step: None (input of the final
            estimator), ``'original'`` (columns of ``X``) or the name of a step
            of a pipeline.
        n_background: Number of rows of ``X`` kept as background sample.
        random_state: Seed of the draw of the background sample.

    Attributes:
        estimator_: Fitted clone of ``estimator`` (``estimator`` itself for a
            ``FrozenEstimator``).
        n_features_in_: Number of columns of ``X``.
        feature_names_in_: Names of the columns of ``X``, when they are all
            strings.
        background_: Background sample: at most ``n_background`` rows of ``X``,
            in the order and with the labels of ``X``.

    Examples:
        >>> from sklearn.linear_model import Ridge
        >>> explained = FeatureImportanceRegressor(Ridge(), global_importance_methods='native')
        >>> explained.get_params()['global_importance_methods']
        'native'
    """

    # Initialisation : stockage des paramètres, sans conversion ni validation
    def __init__(
        self,
        estimator: Any,
        *,
        global_importance_methods: Any = "permutation",
        local_importance_methods: Any = None,
        importance_step: Optional[str] = None,
        n_background: int = 100,
        random_state: Any = None,
    ) -> None:
        """Store the parameters unchanged; they are validated at ``fit``.

        Args:
            estimator: Estimator to fit and explain.
            global_importance_methods: Global importance method(s), or None.
            local_importance_methods: Local importance method(s), or None.
            importance_step: Default explanation step.
            n_background: Size of the background sample.
            random_state: Seed of the draw of the background sample.
        """
        self.estimator = estimator
        self.global_importance_methods = global_importance_methods
        self.local_importance_methods = local_importance_methods
        self.importance_step = importance_step
        self.n_background = n_background
        self.random_state = random_state

    # Méthode de lecture des paramètres destinés à une méthode de l'estimateur enveloppé
    def _wrapped_params(self, method: str, params: Dict[str, Any]) -> Dict[str, Any]:
        """Return the parameters of ``method`` of the wrapped estimator.

        With metadata routing enabled, the parameters are routed, and refused
        when the wrapped estimator does not request them. Otherwise they are
        passed unchanged.

        Args:
            method: Name of the method of the wrapped estimator.
            params: Parameters received by the predictor.

        Returns:
            Parameters to pass to the wrapped estimator.
        """
        # Cas du routage actif : paramètres demandés par l'estimateur enveloppé
        if _routing_enabled():
            return process_routing(self, method, **params).estimator[method]
        return params

    # Méthode d'appel d'une méthode de l'estimateur entraîné, après contrôle de l'entraînement
    def _delegate(self, method: str, *args: Any, **params: Any) -> Any:
        """Call ``method`` of ``estimator_`` once the predictor is fitted.

        Args:
            method: Name of the method of the wrapped estimator.
            *args: Positional arguments (``X``, and ``y`` for ``score``).
            **params: Parameters of the method, routed when routing is enabled.

        Returns:
            The output of the wrapped estimator.

        Raises:
            NotFittedError: If the predictor is not fitted.
        """
        # Vérification de l'entraînement du prédicteur lui-même
        check_is_fitted(self)
        return getattr(self.estimator_, method)(*args, **self._wrapped_params(method, params))

    # Méthode d'entraînement du prédicteur
    def fit(self, X: Any, y: Any, **fit_params: Any) -> "BaseFeatureImportancePredictor":
        """Fit a clone of the wrapped estimator and record what the explanations need.

        The importance methods, ``n_background`` and ``random_state`` are
        validated first. The fit parameters (``sample_weight``...) go to the
        wrapped estimator, routed when metadata routing is enabled. The cache
        of the explainers is emptied.

        Args:
            X: Features, in any form the wrapped estimator accepts
                (``DataFrame``, array, sparse matrix...).
            y: Target.
            **fit_params: Parameters of the fit of the wrapped estimator.

        Returns:
            self

        Raises:
            TypeError: If an importance method is neither a name nor a
                calculator instance, or if the column names of ``X`` mix
                strings and other types.
            ValueError: If an importance method is unknown or requested twice,
                or if ``n_background`` or ``random_state`` is invalid.
        """
        # Validation des méthodes d'importance et des paramètres de l'échantillon de référence
        _check_methods(self.global_importance_methods, "global")
        _check_methods(self.local_importance_methods, "local")
        n_background = _check_n_background(self.n_background)
        check_random_state(self.random_state)

        # Paramètres de l'estimateur enveloppé : routés si le routage est actif, transmis tels quels sinon
        params = self._wrapped_params("fit", fit_params)
        # Entraînement d'une copie de l'estimateur (clone rend un FrozenEstimator tel quel)
        estimator = clone(self.estimator).fit(X, y, **params)

        # Nombre et noms des colonnes de X, sans conversion de X
        validate_data(self, X, reset=True, skip_check_array=True)
        # Attributs ajustés : estimateur entraîné, classes d'un classifieur, échantillon de référence
        self.estimator_ = estimator
        if is_classifier(self):
            self.classes_ = estimator.classes_
        self.background_ = _sample_rows(X, n_background, self.random_state)
        # Cache des explainers vidé : ceux d'un fit précédent ne valent plus
        self._explainer_cache = {}
        return self

    # Méthode de prédiction
    def predict(self, X: Any, **params: Any) -> Any:
        """Predict with the fitted wrapped estimator.

        Args:
            X: Features.
            **params: Parameters of ``predict`` of the wrapped estimator.

        Returns:
            The predictions of the wrapped estimator.

        Raises:
            NotFittedError: If the predictor is not fitted.
        """
        return self._delegate("predict", X, **params)

    # Méthode des noms des colonnes de X vues au fit
    def _input_feature_names(self) -> List[str]:
        """Return the names of the columns of ``X``: ``feature_names_in_``, or ``x0, x1, ...``."""
        # Cas de colonnes nommées par des chaînes
        if hasattr(self, "feature_names_in_"):
            return [str(name) for name in self.feature_names_in_]
        return [f"x{position}" for position in range(self.n_features_in_)]

    # Méthode de création des calculateurs d'importance demandés
    def _calculators(self, kind: str) -> List[Tuple[str, Any]]:
        """Return a ``(name, calculator)`` pair per requested method of ``kind``.

        A calculator instance is used as given; a name is resolved by
        ``ImportanceCalculatorFactory`` at each call.

        Args:
            kind: ``'global'`` or ``'local'``.

        Returns:
            Pairs in the requested order.
        """
        # Type de tâche transmis aux calculateurs locaux qui en dépendent
        task_type = "classification" if is_classifier(self) else "regression"
        # Méthodes demandées, revalidées : les paramètres ont pu changer depuis le fit
        methods = _check_methods(getattr(self, f"{kind}_importance_methods"), kind)
        # Couples (nom, calculateur), dans l'ordre demandé
        calculators = []
        for method in methods:
            # Cas d'une instance : reprise telle quelle
            if not isinstance(method, str):
                calculators.append((method.name, method))
            # Cas d'un nom de méthode globale
            elif kind == "global":
                calculators.append((method, ImportanceCalculatorFactory.get_global_calculator(method=method)))
            # Cas d'un nom de méthode locale
            else:
                calculators.append(
                    (method, ImportanceCalculatorFactory.get_local_calculator(method=method, task_type=task_type))
                )
        return calculators

    # Méthode de découpage de l'estimateur entraîné et de transformation des données à une étape
    def _transform_at(self, step: Optional[str], *datasets: Any) -> Tuple[_StepSplit, List[Any], List[str]]:
        """Cut ``estimator_`` at ``step`` and transform each dataset up to it.

        Args:
            step: Explanation step.
            *datasets: Data with the columns of ``X``.

        Returns:
            The cut model, the transformed datasets in the given order, and the
            names of their columns.

        Raises:
            ValueError: If the step is invalid.
        """
        # Découpage du modèle entraîné à l'étape
        split = _split_at_step(self.estimator_, step)
        # Cas sans tranche : données et colonnes de X
        if split.transformer is None:
            return split, list(datasets), self._input_feature_names()
        # Transformation de chaque jeu par la tranche, sans cible
        transformed = [split.transformer.transform(data) for data in datasets]
        names = _feature_names_at(split, self._input_feature_names(), transformed[0].shape[1])
        return split, transformed, names

    # Méthode de calcul de l'importance globale
    def get_global_importance(
        self,
        X: Optional[Any] = None,
        y: Optional[Any] = None,
        preprocessing_step: Optional[str] = None,
    ) -> Union[Dict[str, float], Dict[str, Dict[str, float]]]:
        """Compute the global feature importances of the fitted estimator.

        The fitted estimator is cut at the explanation step: ``X`` goes through
        the steps up to it, and the following ones are explained. ``'native'``
        always reads the final estimator. ``'native'`` and ``'permutation'``
        receive ``X`` in the form the explained model learnt (a ``DataFrame``
        with its index for a model fitted on one), ``'shap'`` an array.

        Args:
            X: Features. Required by ``'permutation'`` and ``'shap'``.
            y: Target. Required by ``'permutation'``.
            preprocessing_step: Explanation step: None for ``importance_step``,
                ``'original'`` or the name of a step of a pipeline.

        Returns:
            For a single method, a dictionary feature name -> importance; for
            several, a dictionary method name -> such a dictionary.

        Raises:
            NotFittedError: If the predictor is not fitted.
            ValueError: If a method lacks the data it needs, if ``'native'`` is
                requested for a final estimator without native importances, or
                if the step is invalid.
        """
        # Vérification de l'entraînement du prédicteur
        check_is_fitted(self)
        # Étape d'explication : celle de l'appel, à défaut celle du constructeur
        step = self.importance_step if preprocessing_step is None else preprocessing_step
        # Calculateurs créés pour cet appel
        calculators = self._calculators("global")

        # Dictionnaire méthode -> importances des variables
        results = {}
        # Données de l'étape (modèle coupé, X transformé, noms), préparées au premier besoin
        prepared = None
        # Parcours des méthodes demandées
        for name, calculator in calculators:
            # Vérification des données requises
            if name == "permutation" and (X is None or y is None):
                raise ValueError(
                    "Permutation importance requires X and y data. "
                    "Pass them as arguments to get_global_importance()."
                )
            if name == "shap" and X is None:
                raise ValueError(
                    "SHAP requires X data for background samples. Pass X as argument to get_global_importance()."
                )

            # Cas des importances natives : estimateur final, sans données
            if name == "native":
                split = _split_at_step(self.estimator_, None)
                final = _unfrozen(split.model)
                # Refus d'un estimateur final sans importances natives
                if not (hasattr(final, "feature_importances_") or hasattr(final, "get_booster")):
                    raise ValueError(
                        f"Native importance not available for {type(final).__name__}: the final estimator "
                        "has neither a feature_importances_ attribute nor a get_booster method. "
                        "Use 'permutation' or 'shap' instead."
                    )
                feature_names = _feature_names_at(
                    split, self._input_feature_names(), getattr(final, "n_features_in_", 0)
                )
                results[name] = calculator.compute(model=final, X=None, y=None, feature_names=feature_names)
                continue

            # Découpage du modèle et transformation de X, une seule fois par appel
            if prepared is None:
                split, (X_step,), feature_names = self._transform_at(step, X)
                prepared = (split, X_step, feature_names)
            split, X_step, feature_names = prepared
            # Entrée du calculateur : forme apprise par le modèle pour native et permutation, tableau sinon
            X_input = _model_input(split.model, X_step) if name in _FRAME_METHODS else np.asarray(X_step)
            results[name] = calculator.compute(model=split.model, X=X_input, y=y, feature_names=feature_names)

        # Retour direct des importances d'une méthode unique
        if len(results) == 1:
            return next(iter(results.values()))
        return results

    # Méthode de calcul des importances locales
    def get_local_importance(
        self,
        sample: Any,
        X_train: Optional[Any] = None,
        sample_indices: Optional[List[str]] = None,
        preprocessing_step: Optional[str] = None,
    ) -> Union[Dict[str, Dict[str, float]], Dict[str, Dict[str, Dict[str, float]]]]:
        """Compute the local feature importances of the rows of ``sample``.

        The fitted estimator is cut at the explanation step, and ``sample``
        and the background data go through the steps up to it.

        Args:
            sample: Rows to explain.
            X_train: Background data of SHAP and reference data of LIME;
                ``background_`` when None.
            sample_indices: Identifier of each row; when None, the index of a
                pandas ``sample`` as strings, the positions otherwise.
            preprocessing_step: Explanation step: None for ``importance_step``,
                ``'original'`` or the name of a step of a pipeline.

        Returns:
            For a single method, a dictionary row identifier -> (feature name
            -> contribution); for several, a dictionary method name -> such a
            dictionary.

        Raises:
            NotFittedError: If the predictor is not fitted.
            ValueError: If no local method is configured, or if the step is
                invalid.
        """
        # Vérification de l'entraînement du prédicteur
        check_is_fitted(self)
        # Calculateurs créés pour cet appel
        calculators = self._calculators("local")
        if not calculators:
            raise ValueError(
                "No local importance method configured. Set local_importance_methods in constructor."
            )
        # Étape d'explication : celle de l'appel, à défaut celle du constructeur
        step = self.importance_step if preprocessing_step is None else preprocessing_step
        # Données de référence : celles de l'appel, à défaut l'échantillon mémorisé au fit
        background = self.background_ if X_train is None else X_train
        # Identifiants des lignes : index d'un objet pandas, positions sinon
        if sample_indices is None:
            if isinstance(sample, (pd.DataFrame, pd.Series)):
                sample_indices = [str(label) for label in sample.index]
            else:
                sample_indices = [str(position) for position in range(_num_samples(sample))]

        # Découpage du modèle et transformation des lignes expliquées et du fond, une fois par appel
        split, (sample_step, background_step), feature_names = self._transform_at(step, sample, background)

        # Dictionnaire méthode -> importances de chaque ligne
        results = {}
        # Parcours des méthodes demandées, sur des tableaux
        for name, calculator in calculators:
            results[name] = calculator.compute(
                model=split.model,
                X_train=np.asarray(background_step),
                sample=np.asarray(sample_step),
                feature_names=feature_names,
                sample_indices=sample_indices,
            )

        # Retour direct des importances d'une méthode unique
        if len(results) == 1:
            return next(iter(results.values()))
        return results

    # Méthode d'extraction des étapes de prétraitement du pipeline entraîné
    def _preprocessing_steps(self) -> Optional[Pipeline]:
        """Return the slice of the fitted pipeline before its final estimator, or None."""
        # Pipeline désenveloppé : un pipeline gelé garde ses étapes
        unwrapped = _unfrozen(self.estimator_)
        # Cas d'un estimateur sans étapes de prétraitement
        if not isinstance(unwrapped, Pipeline) or len(unwrapped.steps) < 2:
            return None
        return unwrapped[:-1]

    # Méthode des noms des sorties d'une étape de prétraitement
    def _step_output_names(self, index: int) -> List[str]:
        """Return the names of the outputs of the step at ``index``; the columns of ``X`` for -1."""
        # Cas des colonnes d'origine
        if index < 0:
            return self._input_feature_names()
        # Tranche jusqu'à l'étape et suite du pipeline, qui reçoit ses sorties
        unwrapped = _unfrozen(self.estimator_)
        split = _StepSplit(unwrapped[: index + 1], unwrapped[index + 1 :])
        return _feature_names_at(split, self._input_feature_names(), getattr(split.model, "n_features_in_", 0))

    # Méthode de mapping des importances vers une étape antérieure du pipeline
    def compute_feature_importances_at_step(
        self,
        importances: Dict[str, float],
        from_step: Optional[str] = None,
        to_step: Optional[str] = None,
    ) -> Dict[str, float]:
        """Map feature importances back from a preprocessing step to an earlier one.

        The importances of the outputs of a step are carried to its inputs,
        step after step, back to ``to_step``: summed over the columns a one-hot
        encoding creates, kept one to one through a column-wise transformer,
        and spread equally over the inputs of a transformer that mixes them (an
        approximation, logged as a warning).

        Args:
            importances: Dictionary feature name -> importance at the outputs
                of ``from_step``.
            from_step: Step whose outputs the importances describe; None for
                the last preprocessing step (input of the final estimator).
            to_step: Earlier step to map them to; None or ``'original'`` for
                the columns of ``X``.

        Returns:
            Dictionary feature name -> importance at the outputs of ``to_step``.

        Raises:
            NotFittedError: If the predictor is not fitted.
            ValueError: If a step is unknown, or if ``to_step`` comes after
                ``from_step``.
        """
        # Vérification de l'entraînement du prédicteur
        check_is_fitted(self)
        # Étapes de prétraitement : sans elles, importances inchangées
        preprocessing = self._preprocessing_steps()
        if preprocessing is None:
            return importances
        step_names = [name for name, _ in preprocessing.steps]

        # Position de l'étape de départ
        if from_step is None:
            from_index = len(step_names) - 1
        elif from_step in step_names:
            from_index = step_names.index(from_step)
        else:
            raise ValueError(f"Step '{from_step}' not found in pipeline. Available steps: {step_names}")
        # Position de l'étape d'arrivée, -1 pour les colonnes de X
        if to_step is None or to_step == _ORIGINAL_STEP:
            to_index = -1
        elif to_step in step_names:
            to_index = step_names.index(to_step)
        else:
            raise ValueError(f"Step '{to_step}' not found in pipeline. Available steps: {step_names}")

        # Cas d'une étape d'arrivée postérieure : aucune répartition vers l'aval
        if to_index > from_index:
            raise ValueError(
                f"Importances are only mapped back to an earlier step: {to_step!r} comes after {from_step!r}"
            )
        # Cas d'une même étape : importances inchangées
        if to_index == from_index:
            return importances
        return self._map_backward(importances, from_index, to_index, preprocessing)

    # Méthode auxiliaire de mapping backward (désagrégation -> agrégation)
    def _map_backward(
        self,
        output_importances: Dict[str, float],
        from_index: int,
        to_index: int,
        preprocessing: Pipeline,
    ) -> Dict[str, float]:
        """Map importances back through the preprocessing steps.

        Args:
            output_importances: Importances at the outputs of step ``from_index``.
            from_index: Position of the step the importances describe.
            to_index: Position of the target step (-1 for the columns of ``X``).
            preprocessing: Preprocessing steps of the fitted pipeline.

        Returns:
            Importances at the outputs of step ``to_index``.
        """
        # Initialisation des importances
        input_importances = output_importances.copy()

        # Parcours des étapes en ordre inverse, de l'étape de départ à celle qui suit l'arrivée
        for step_index in range(from_index, to_index, -1):
            step_name, transformer = preprocessing.steps[step_index]
            # Noms des entrées et des sorties de l'étape
            input_features = self._step_output_names(step_index - 1)
            output_features = self._step_output_names(step_index)
            # Application du mapping inversé
            input_importances = self._map_backward_through_transformer(
                input_importances,
                input_features,
                output_features,
                transformer,
                step_name,
            )

        return input_importances

    # Méthode auxiliaire de mapping backward à travers un transformer
    def _map_backward_through_transformer(
        self,
        output_importances: Dict[str, float],
        input_features: List[str],
        output_features: List[str],
        transformer: Any,
        step_name: str,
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

                # Identification des features de sortie pour ce transformer, sans le préfixe de l'étape
                if hasattr(trans, "get_feature_names_out"):
                    trans_output_features = list(trans.get_feature_names_out(columns))
                else:
                    trans_output_features = list(columns)
                # Dictionnaire nom sans préfixe -> nom de sortie de l'étape (préfixé par le ColumnTransformer)
                step_output_features = output_features[transformer.output_indices_[trans_name]]
                alias = (
                    dict(zip(trans_output_features, step_output_features))
                    if len(step_output_features) == len(trans_output_features)
                    else {}
                )

                # Agrégation des importances
                if isinstance(trans, OneHotEncoder):
                    # Cas OneHotEncoder : somme des colonnes encodées
                    for input_col in columns:
                        # Recherche des colonnes encodées correspondantes
                        encoded_cols = [f for f in trans_output_features if f.startswith(f"{input_col}_")]
                        # Somme des importances
                        input_importances[input_col] = sum(
                            output_importances.get(alias.get(col, col), 0.0) for col in encoded_cols
                        )
                # Cas général : mapping 1-1 ou agrégation
                elif len(trans_output_features) == len(columns):
                    # Mapping 1-1
                    for input_col, output_col in zip(columns, trans_output_features):
                        input_importances[input_col] = output_importances.get(alias.get(output_col, output_col), 0.0)
                else:
                    # Agrégation (approximation par équirépartition)
                    total_importance = sum(
                        output_importances.get(alias.get(col, col), 0.0) for col in trans_output_features
                    )
                    n_input = len(columns)
                    for input_col in columns:
                        input_importances[input_col] = total_importance / n_input
                    # Avertissement de l'approximation
                    logger.warning(
                        f"Approximation: importance equally distributed for aggregation "
                        f"in step '{step_name}' (transformer '{trans_name}'). "
                        f"{len(trans_output_features)} features mapped to {n_input} features."
                    )
        # Transformer simple : mapping 1-1
        elif len(output_features) == len(input_features):
            for input_feat, output_feat in zip(input_features, output_features):
                input_importances[input_feat] = output_importances.get(output_feat, 0.0)
        # Désagrégation (ex: OneHotEncoder) -> somme
        elif len(output_features) > len(input_features):
            # Construction d'un mapping basé sur les préfixes
            for input_feat in input_features:
                # Recherche des features de sortie correspondantes
                related_output = [f for f in output_features if f.startswith(f"{input_feat}_") or f == input_feat]
                if related_output:
                    input_importances[input_feat] = sum(output_importances.get(f, 0.0) for f in related_output)
        # Agrégation (ex: PCA) -> équirépartition
        else:
            total_importance = sum(output_importances.values())
            n_input = len(input_features)
            for input_feat in input_features:
                input_importances[input_feat] = total_importance / n_input
            # Avertissement de l'approximation
            logger.warning(
                f"Approximation: importance equally distributed for aggregation "
                f"in step '{step_name}'. "
                f"{len(output_features)} features mapped to {n_input} features."
            )

        return input_importances

    # Étiquettes sklearn des données, reprises de l'estimateur enveloppé
    def __sklearn_tags__(self) -> Any:
        """Return the tags of the predictor, with those of the wrapped estimator for its data.

        The input tags (``allow_nan``, ``sparse``, ``pairwise``...), the target
        tags and the non-determinism come from ``estimator``. The classifier
        or regressor tags are copied by the concrete classes, after the sklearn
        mixin that sets their defaults.

        Returns:
            The tags of the predictor.
        """
        # Étiquettes de la classe du prédicteur
        tags = super().__sklearn_tags__()
        # Étiquettes de l'estimateur enveloppé
        wrapped = _wrapped_tags(self.estimator)
        # Cas d'un objet sans étiquettes : celles de la classe seules
        if wrapped is None:
            return tags
        # Entrées et cibles acceptées par l'estimateur enveloppé
        tags.input_tags = deepcopy(wrapped.input_tags)
        tags.target_tags = deepcopy(wrapped.target_tags)
        tags.non_deterministic = wrapped.non_deterministic
        return tags

    # Routage des métadonnées vers l'estimateur enveloppé
    def get_metadata_routing(self) -> MetadataRouter:
        """Return the routing of the metadata to the wrapped estimator.

        Each method of the predictor (``fit``, ``predict``, ``score``,
        ``predict_proba``, ``predict_log_proba``, ``decision_function``) routes
        its metadata to the same method of ``estimator``.

        Returns:
            The metadata router of the predictor.
        """
        # Correspondance de chaque méthode du prédicteur avec celle de l'estimateur enveloppé
        mapping = MethodMapping()
        for method in _ROUTED_METHODS:
            mapping.add(caller=method, callee=method)
        return MetadataRouter(owner=self).add(estimator=self.estimator, method_mapping=mapping)


# Classe de base pour les classifieurs avec features importances
class FeatureImportanceClassifier(ClassifierMixin, BaseFeatureImportancePredictor):
    """Classifier predicting like a wrapped classifier and explaining its predictions.

    ``predict_proba``, ``predict_log_proba`` and ``decision_function`` exist
    when the wrapped classifier has them. The parameters and the other fitted
    attributes are those of :class:`BaseFeatureImportancePredictor`.

    Attributes:
        classes_: Class labels of the fitted wrapped classifier.

    Examples:
        >>> import pandas as pd
        >>> from sklearn.linear_model import LogisticRegression
        >>> X = pd.DataFrame({'a': [-2.0, -1.0, 1.0, 2.0], 'b': [0.0, 1.0, 0.0, 1.0]})
        >>> labels = ['down', 'down', 'up', 'up']
        >>> explained = FeatureImportanceClassifier(LogisticRegression()).fit(X, labels)
        >>> explained.classes_.tolist(), explained.predict(X).tolist()
        (['down', 'up'], ['down', 'down', 'up', 'up'])
        >>> explained.predict_proba(X).shape
        (4, 2)
    """

    # Étiquettes de classifieur reprises du classifieur enveloppé
    def __sklearn_tags__(self) -> Any:
        """Return the tags of the predictor, with the classifier tags of the wrapped classifier.

        Returns:
            The tags of the predictor (``multi_label``, ``poor_score``... of
            ``estimator``).
        """
        # Étiquettes de la base et du mixin de classifieur
        tags = super().__sklearn_tags__()
        # Étiquettes de classifieur de l'estimateur enveloppé, quand il en a
        wrapped = _wrapped_tags(self.estimator)
        if wrapped is not None and wrapped.classifier_tags is not None:
            tags.classifier_tags = deepcopy(wrapped.classifier_tags)
        return tags

    # Score délégué au classifieur entraîné
    @available_if(_estimator_has("score"))
    def score(self, X: Any, y: Any, **params: Any) -> float:
        """Return the score of the fitted wrapped classifier on ``(X, y)``.

        Args:
            X: Features.
            y: True labels.
            **params: Parameters of ``score`` of the wrapped classifier
                (``sample_weight``...).

        Returns:
            The score of the wrapped classifier.

        Raises:
            NotFittedError: If the predictor is not fitted.
        """
        return self._delegate("score", X, y, **params)

    # Probabilités des classes déléguées au classifieur entraîné
    @available_if(_estimator_has("predict_proba"))
    def predict_proba(self, X: Any, **params: Any) -> np.ndarray:
        """Predict the class probabilities with the fitted wrapped classifier.

        Args:
            X: Features.
            **params: Parameters of ``predict_proba`` of the wrapped classifier.

        Returns:
            Array of shape ``(n_samples, n_classes)``, columns in the order of
            ``classes_``.

        Raises:
            NotFittedError: If the predictor is not fitted.
        """
        return self._delegate("predict_proba", X, **params)

    # Logarithmes des probabilités des classes délégués au classifieur entraîné
    @available_if(_estimator_has("predict_log_proba"))
    def predict_log_proba(self, X: Any, **params: Any) -> np.ndarray:
        """Predict the logarithms of the class probabilities with the fitted wrapped classifier.

        Args:
            X: Features.
            **params: Parameters of ``predict_log_proba`` of the wrapped classifier.

        Returns:
            Array of shape ``(n_samples, n_classes)``, columns in the order of
            ``classes_``.

        Raises:
            NotFittedError: If the predictor is not fitted.
        """
        return self._delegate("predict_log_proba", X, **params)

    # Fonction de décision déléguée au classifieur entraîné
    @available_if(_estimator_has("decision_function"))
    def decision_function(self, X: Any, **params: Any) -> np.ndarray:
        """Return the decision function of the fitted wrapped classifier.

        Args:
            X: Features.
            **params: Parameters of ``decision_function`` of the wrapped classifier.

        Returns:
            The decision function of the wrapped classifier.

        Raises:
            NotFittedError: If the predictor is not fitted.
        """
        return self._delegate("decision_function", X, **params)


# Classe de base pour les régresseurs avec features importances
class FeatureImportanceRegressor(RegressorMixin, BaseFeatureImportancePredictor):
    """Regressor predicting like a wrapped regressor and explaining its predictions.

    The parameters and fitted attributes are those of
    :class:`BaseFeatureImportancePredictor`.

    Examples:
        >>> import numpy as np
        >>> import pandas as pd
        >>> from sklearn.linear_model import LinearRegression
        >>> from tsforecast.explain.importance import PermutationImportanceCalculator
        >>> X = pd.DataFrame({'a': [0.0, 1.0, 2.0, 3.0, 4.0], 'b': [1.0, 0.0, 1.0, 0.0, 1.0]})
        >>> y = 2 * X['a']
        >>> explained = FeatureImportanceRegressor(
        ...     LinearRegression(),
        ...     global_importance_methods=PermutationImportanceCalculator(n_jobs=1),
        ...     n_background=3,
        ...     random_state=0,
        ... ).fit(X, y)
        >>> bool(np.allclose(explained.predict(X), y)), explained.background_.shape
        (True, (3, 2))
        >>> importances = explained.get_global_importance(X, y)
        >>> max(importances, key=importances.get)
        'a'
    """

    # Étiquettes de régresseur reprises du régresseur enveloppé
    def __sklearn_tags__(self) -> Any:
        """Return the tags of the predictor, with the regressor tags of the wrapped regressor.

        Returns:
            The tags of the predictor (``poor_score`` of ``estimator``).
        """
        # Étiquettes de la base et du mixin de régresseur
        tags = super().__sklearn_tags__()
        # Étiquettes de régresseur de l'estimateur enveloppé, quand il en a
        wrapped = _wrapped_tags(self.estimator)
        if wrapped is not None and wrapped.regressor_tags is not None:
            tags.regressor_tags = deepcopy(wrapped.regressor_tags)
        return tags

    # Score délégué au régresseur entraîné
    @available_if(_estimator_has("score"))
    def score(self, X: Any, y: Any, **params: Any) -> float:
        """Return the score of the fitted wrapped regressor on ``(X, y)``.

        Args:
            X: Features.
            y: True target.
            **params: Parameters of ``score`` of the wrapped regressor
                (``sample_weight``...).

        Returns:
            The score of the wrapped regressor.

        Raises:
            NotFittedError: If the predictor is not fitted.
        """
        return self._delegate("score", X, y, **params)
