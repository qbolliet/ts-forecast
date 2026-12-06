"""Feature importance predictors: sklearn meta-estimators that predict like a wrapped model and explain it.

``FeatureImportanceRegressor`` and ``FeatureImportanceClassifier`` fit a clone of the wrapped
estimator, keep a background sample of rows, and explain the fitted model through the functions of
:mod:`tsforecast.explain.functions`: global and local importances as pandas objects, the
``shap.Explanation`` and the LIME explanations, with one SHAP explainer cached per level.
"""
# Importation des modules
# Modules standards
from abc import ABC
from copy import deepcopy
from numbers import Integral
from typing import Any, Callable, Dict, List, Mapping, Optional

# Modules de data science
import numpy as np
import pandas as pd
import scipy.sparse as sp

# Sklearn
from sklearn.base import BaseEstimator, ClassifierMixin, MetaEstimatorMixin, RegressorMixin, clone, is_classifier
from sklearn.utils import check_random_state, get_tags
from sklearn.utils.metadata_routing import MetadataRouter, MethodMapping, _routing_enabled, process_routing
from sklearn.utils.metaestimators import available_if
from sklearn.utils.validation import _num_samples, check_is_fitted, validate_data

# Modules du package
from ._pipeline_steps import FINAL_LEVEL
from .functions import (
    _calculators,
    _check_methods,
    _global_importance,
    _lime_explanations,
    _local_importance,
    _shap_explanation,
)
from .importance.local_calculators import LIMELocalCalculator, SHAPLocalCalculator
from .importance.utils import _SHAPCalculatorBase

# Méthodes de l'estimateur enveloppé appelées par le prédicteur, chacune routant ses métadonnées
_ROUTED_METHODS = ("fit", "predict", "score", "predict_proba", "predict_log_proba", "decision_function")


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
    # Cas d'un X qui n'a pas plus de lignes que demandé : toutes sont gardées
    if n_samples <= n_rows:
        positions = np.arange(n_samples)
    else:
        # Cas d'un tirage sans remise, remis dans l'ordre de X
        positions = np.sort(rng.choice(n_samples, size=n_rows, replace=False))
    # Extraction des lignes selon le type de X
    if isinstance(X, (pd.DataFrame, pd.Series)):
        return X.iloc[positions]
    # Cas d'une matrice creuse : format CSR
    if sp.issparse(X):
        return X.tocsr()[positions]
    # Cas de toute autre entrée : tableau numpy
    return np.asarray(X)[positions]


# Classe de base pour tous les prédicteurs avec des features importances
class BaseFeatureImportancePredictor(MetaEstimatorMixin, BaseEstimator, ABC):
    """Meta-estimator predicting like a wrapped estimator and explaining its predictions.

    The wrapped estimator is a regressor or a classifier, a ``Pipeline``, an
    ``XYPipeline``, a forecasting adapter, or a model already fitted and
    wrapped in ``sklearn.frozen.FrozenEstimator``. ``fit`` fits a clone of it,
    whose predictions are those of the predictor, and records what the
    explanations need: the names of the columns and a background sample of
    rows. The explanations read the fitted copy at a level (``'final'``,
    ``'original'`` or a step) and give pandas objects aligned on the index
    of ``X``; the SHAP explainers built on the background sample are cached
    per level and algorithm, emptied at each ``fit`` and left out of pickles.

    Args:
        estimator: Estimator to fit and explain.
        global_importance_methods: Global importance method(s): a registered
            name (``'native'``, ``'permutation'``, ``'shap'``), a calculator
            instance, a list of both, or None.
        local_importance_methods: Local importance method(s): ``'shap'``,
            ``'lime'``, a calculator instance, a list of both, or None.
        importance_step: Default explanation level: None or ``'final'``
            (input of the final estimator), ``'original'`` (columns of ``X``)
            or the name of a step of a pipeline.
        n_background: Number of rows of ``X`` kept as background sample.
        random_state: Seed of the draw of the background sample, also given
            to the methods named by a string.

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
        # Stockage des paramètres tels que reçus (convention sklearn)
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
        # Cas sans routage : paramètres transmis tels quels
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
        # Cas d'un classifieur : classes de l'estimateur entraîné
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
        # Cas de colonnes sans noms de chaînes : noms positionnels
        return [f"x{position}" for position in range(self.n_features_in_)]

    # Méthode du niveau d'explication d'un appel
    def _explanation_step(self, step: Optional[str]) -> str:
        """Return ``step``, else ``importance_step``, else ``'final'``."""
        # Cas d'un niveau donné à l'appel
        if step is not None:
            return step
        # Niveau par défaut du prédicteur, à défaut l'entrée de l'estimateur final
        return FINAL_LEVEL if self.importance_step is None else self.importance_step

    # Méthode d'accès au cache des explainers SHAP, créé au premier besoin
    def _cache(self) -> Dict[Any, Any]:
        """Return the dictionary ``(level, algorithm) -> explainer`` built on ``background_``."""
        return self.__dict__.setdefault("_explainer_cache", {})

    # État picklé : cache des explainers retiré, reconstruit au besoin
    def __getstate__(self) -> Dict[str, Any]:
        """Return the state of the predictor without the cache of the SHAP explainers.

        Returns:
            A copy of the state, which never holds the explainers (closures
            of shap, rebuilt at the next explanation).
        """
        # Copie de l'état : celui de la classe parente peut être le dictionnaire de l'instance lui-même
        state = dict(super().__getstate__())
        state.pop("_explainer_cache", None)
        return state

    # Méthode du calculateur SHAP portant les réglages des explications
    def _shap_calculator(self) -> _SHAPCalculatorBase:
        """Return the SHAP calculator of the local methods, else of the global ones, else a default one."""
        # Parcours des méthodes locales puis globales : premier calculateur SHAP
        for kind in ("local", "global"):
            # Calculateurs de ce type, dans l'ordre déclaré
            for calculator in _calculators(getattr(self, f"{kind}_importance_methods"), kind, self.random_state):
                # Cas du premier calculateur SHAP déclaré
                if isinstance(calculator, _SHAPCalculatorBase):
                    return calculator
        # Cas sans calculateur SHAP déclaré : réglages par défaut
        return SHAPLocalCalculator(random_state=self.random_state)

    # Méthode du calculateur LIME portant les réglages des explications
    def _lime_calculator(self) -> LIMELocalCalculator:
        """Return the LIME calculator of the local methods, else a default one."""
        # Parcours des méthodes locales : premier calculateur LIME
        for calculator in _calculators(self.local_importance_methods, "local", self.random_state):
            # Cas du premier calculateur LIME déclaré
            if isinstance(calculator, LIMELocalCalculator):
                return calculator
        # Cas sans calculateur LIME déclaré : réglages par défaut
        return LIMELocalCalculator(random_state=self.random_state)

    # Méthode de calcul des importances globales
    def get_global_importance(
        self,
        X: Optional[Any] = None,
        y: Optional[Any] = None,
        *,
        step: Optional[str] = None,
        aggregate_to: Optional[str] = None,
        lineage: Optional[Mapping[str, Mapping[str, str]]] = None,
        explanation: Any = None,
    ) -> pd.DataFrame:
        """Compute the global importance of each feature with ``global_importance_methods``.

        The fitted estimator is explained at ``step`` and the importances are
        given at ``aggregate_to`` (see
        :func:`tsforecast.explain.functions.global_importance`). SHAP uses
        ``background_`` as reference rows, with a cached explainer.

        Args:
            X: Features; required by ``'permutation'`` and by ``'shap'``
                without ``explanation``.
            y: Target aligned on ``X``; required by ``'permutation'``.
            step: Explanation level: ``'final'``, ``'original'`` or a step
                name; None for ``importance_step``.
            aggregate_to: Output level, earlier than or equal to ``step``.
            lineage: Lineages given by step name, ``{step: {output: input}}``.
            explanation: ``shap.Explanation`` reused by ``'shap'``.

        Returns:
            ``DataFrame`` of float64 indexed by the features (``'feature'``),
            a column per method, plus ``'permutation_std'``.

        Raises:
            NotFittedError: If the predictor is not fitted.
            ValueError: If a method lacks data, if a level is invalid, or if
                a method cannot explain the model.
        """
        # Vérification de l'entraînement du prédicteur
        check_is_fitted(self)
        # Calcul sur l'estimateur entraîné, avec l'échantillon de référence et le cache des explainers
        return _global_importance(
            self.estimator_,
            X,
            y,
            methods=self.global_importance_methods,
            step=self._explanation_step(step),
            aggregate_to=aggregate_to,
            lineage=lineage,
            background=self.background_,
            explanation=explanation,
            random_state=self.random_state,
            input_names=self._input_feature_names(),
            cache=self._cache(),
        )

    # Méthode de calcul des importances locales
    def get_local_importance(
        self,
        X: Any,
        *,
        step: Optional[str] = None,
        aggregate_to: Optional[str] = None,
        lineage: Optional[Mapping[str, Mapping[str, str]]] = None,
        background: Optional[Any] = None,
        classes: Any = None,
        explanation: Any = None,
    ) -> Dict[str, pd.DataFrame]:
        """Compute the contributions of each feature to each row of ``X`` with ``local_importance_methods``.

        Args:
            X: Rows to explain.
            step: Explanation level: ``'final'``, ``'original'`` or a step
                name; None for ``importance_step``.
            aggregate_to: Output level, earlier than or equal to ``step``.
            lineage: Lineages given by step name, ``{step: {output: input}}``.
            background: Reference rows; ``background_`` (with a cached SHAP
                explainer) when None.
            classes: For a classifier: None for the predicted class of each
                row, a label, or a list of labels.
            explanation: ``shap.Explanation`` of the rows of ``X`` reused by
                ``'shap'``.

        Returns:
            Dictionary method name -> ``DataFrame`` of float64 indexed like ``X``.

        Raises:
            NotFittedError: If the predictor is not fitted.
            ValueError: If no local method is configured, if a level is
                invalid, or if a method cannot explain the model or the data.
        """
        # Vérification de l'entraînement du prédicteur et de la présence de méthodes locales
        check_is_fitted(self)
        # Refus d'un appel sans méthode locale configurée
        if not _check_methods(self.local_importance_methods, "local"):
            raise ValueError("No local importance method configured: set local_importance_methods")
        # Calcul sur l'estimateur entraîné ; le cache ne sert qu'avec l'échantillon de référence du fit
        return _local_importance(
            self.estimator_,
            X,
            self.background_ if background is None else background,
            methods=self.local_importance_methods,
            step=self._explanation_step(step),
            aggregate_to=aggregate_to,
            lineage=lineage,
            classes=classes,
            explanation=explanation,
            random_state=self.random_state,
            input_names=self._input_feature_names(),
            cache=self._cache() if background is None else None,
        )

    # Méthode de calcul de la shap.Explanation
    def get_shap_explanation(
        self,
        X: Any,
        *,
        step: Optional[str] = None,
        aggregate_to: Optional[str] = None,
        lineage: Optional[Mapping[str, Mapping[str, str]]] = None,
        background: Optional[Any] = None,
    ) -> Any:
        """Compute the ``shap.Explanation`` of the rows of ``X``, ready for ``shap.plots``.

        The settings (algorithm, evaluations, seed) are those of the SHAP
        calculator of the local methods, else of the global ones, else the
        defaults with ``random_state``. The explanation can be given back to
        :meth:`get_global_importance` and :meth:`get_local_importance`.

        Args:
            X: Rows to explain.
            step: Explanation level: ``'final'``, ``'original'`` or a step
                name; None for ``importance_step``.
            aggregate_to: Output level, earlier than or equal to ``step``.
            lineage: Lineages given by step name, ``{step: {output: input}}``.
            background: Reference rows; ``background_`` (with a cached
                explainer) when None.

        Returns:
            ``shap.Explanation`` (see :func:`tsforecast.explain.functions.shap_explanation`).

        Raises:
            NotFittedError: If the predictor is not fitted.
            ImportError: If shap is not installed.
            ValueError: If a level is invalid or if SHAP cannot explain the
                model or the data.
        """
        # Vérification de l'entraînement du prédicteur
        check_is_fitted(self)
        # Calcul sur l'estimateur entraîné ; le cache ne sert qu'avec l'échantillon de référence du fit
        return _shap_explanation(
            self.estimator_,
            X,
            self.background_ if background is None else background,
            calculator=self._shap_calculator(),
            step=self._explanation_step(step),
            aggregate_to=aggregate_to,
            lineage=lineage,
            input_names=self._input_feature_names(),
            cache=self._cache() if background is None else None,
        )

    # Méthode des explications LIME
    def get_lime_explanations(
        self,
        X: Any,
        *,
        step: Optional[str] = None,
        background: Optional[Any] = None,
        classes: Any = None,
    ) -> pd.Series:
        """Return the LIME explanation of each row of ``X``.

        The settings are those of the LIME calculator of the local methods,
        else the defaults with ``random_state``.

        Args:
            X: Rows to explain.
            step: Explanation level; None for ``importance_step``.
            background: Reference rows; ``background_`` when None.
            classes: For a classifier: None for the predicted class of each
                row, a label, or a list of labels.

        Returns:
            ``Series`` indexed like ``X`` of ``lime.explanation.Explanation`` objects.

        Raises:
            NotFittedError: If the predictor is not fitted.
            ImportError: If lime is not installed.
            ValueError: If a level is invalid or if LIME cannot explain the
                model or the data.
        """
        # Vérification de l'entraînement du prédicteur
        check_is_fitted(self)
        # Calcul sur l'estimateur entraîné, ligne par ligne
        return _lime_explanations(
            self.estimator_,
            X,
            self.background_ if background is None else background,
            calculator=self._lime_calculator(),
            step=self._explanation_step(step),
            classes=classes,
            input_names=self._input_feature_names(),
        )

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
        # Parcours des méthodes routées : chacune vers la même méthode de l'estimateur enveloppé
        for method in _ROUTED_METHODS:
            mapping.add(caller=method, callee=method)
        # Routeur dont l'unique destinataire est l'estimateur enveloppé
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
        # Cas d'un estimateur enveloppé qui déclare des étiquettes de classifieur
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
        >>> importances.columns.tolist(), importances['permutation'].idxmax()
        (['permutation', 'permutation_std'], 'a')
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
        # Cas d'un estimateur enveloppé qui déclare des étiquettes de régresseur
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
