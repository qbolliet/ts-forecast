"""Explanation functions of a fitted model: global and local importances, SHAP and LIME explanations.

``global_importance``, ``local_importance``, ``shap_explanation``, ``lime_explanations`` and
``feature_lineage`` explain any fitted estimator or pipeline at a level (``'final'``, ``'original'``
or a step), and aggregate the importances to an earlier level through the exact lineage of the
features. ``X`` is transformed once per call. The feature importance predictors call the private
versions with their explainer cache.
"""
# Importation des modules
# Modules standards
import inspect
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

# Modules de data science
import numpy as np
import pandas as pd

# Modules du package
from ._pipeline_steps import (
    FINAL_LEVEL,
    ORIGINAL_LEVEL,
    _aggregate_explanation,
    _aggregate_global,
    _aggregate_local,
    _check_unique,
    _membership,
    _PipelineLevels,
)
from .importance.local_calculators import LIMELocalCalculator, SHAPLocalCalculator
from .importance.protocols import ImportanceCalculatorFactory
from .importance.utils import _feature_index, _SHAPCalculatorBase


# Fonction de normalisation et de validation des méthodes d'importance demandées
def _check_methods(methods: Any, kind: str) -> List[Any]:
    """Return the requested importance methods as a list, after validation.

    A method is the name of a registered calculator or a calculator instance:
    an object with a ``name``, a ``compute`` method and a ``kind`` equal to
    ``kind``. None means no method, and a single name or instance is a list
    of one method.

    Args:
        methods: None, a name, a calculator instance, or a list or tuple of them.
        kind: ``'global'`` or ``'local'``, the registry the names are read from.

    Returns:
        List of names and calculator instances, in the requested order.

    Raises:
        TypeError: If a method is neither a name nor a calculator instance of
            this kind.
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
    # Cas d'une suite de méthodes
    elif isinstance(methods, (list, tuple)):
        requested = list(methods)
    else:
        # Cas d'une méthode seule
        requested = [methods]

    # Noms des méthodes déjà rencontrées, pour le refus des doublons
    seen = set()
    # Contrôle de chaque méthode : nom enregistré ou instance de calculateur de ce type
    for method in requested:
        # Cas d'un nom : présence au registre
        if isinstance(method, str):
            # Refus d'un nom absent du registre
            if method not in registered:
                raise ValueError(f"Unknown {kind} importance method {method!r}; available methods: {registered}")
            name = method
        # Cas d'une instance de calculateur : nom, méthode compute et type
        elif isinstance(getattr(method, "name", None), str) and callable(getattr(method, "compute", None)):
            # Refus d'un calculateur d'un autre type d'importance
            if getattr(method, "kind", None) != kind:
                raise TypeError(
                    f"{type(method).__name__} computes {getattr(method, 'kind', None)!r} importances, and a {kind} "
                    "importance method is expected"
                )
            # Nom porté par l'instance
            name = method.name
        # Cas d'un autre objet
        else:
            raise TypeError(
                f"A {kind} importance method must be a method name or a calculator instance "
                f"(with a name, a kind and a compute method), got {type(method).__name__}"
            )
        # Refus d'une méthode demandée deux fois
        if name in seen:
            raise ValueError(f"The {kind} importance method {name!r} is requested twice")
        # Nom noté comme rencontré
        seen.add(name)
    return requested


# Fonction de création des calculateurs demandés
def _calculators(methods: Any, kind: str, random_state: Any) -> List[Any]:
    """Return the calculators of the requested methods, in order.

    A name creates a new calculator, with ``random_state`` when its class
    takes one; an instance is used as given.

    Examples:
        >>> [calculator.name for calculator in _calculators(['native', 'permutation'], 'global', 0)]
        ['native', 'permutation']
        >>> _calculators('permutation', 'global', 0)[0].random_state
        0
    """
    # Registre des classes de ce type d'importance
    registry = (
        ImportanceCalculatorFactory._global_calculators if kind == "global" else ImportanceCalculatorFactory._local_calculators
    )
    # Calculateurs dans l'ordre demandé
    calculators = []
    for method in _check_methods(methods, kind):
        # Cas d'une instance : reprise telle quelle
        if not isinstance(method, str):
            calculators.append(method)
            continue
        # Cas d'un nom : nouvelle instance, avec l'état aléatoire si la classe en prend un
        parameters = inspect.signature(registry[method]).parameters
        calculators.append(registry[method](**({"random_state": random_state} if "random_state" in parameters else {})))
    return calculators


# Fonction des noms des colonnes de X
def _input_names(model: Any, X: Any) -> List[str]:
    """Return the names of the columns of ``X``: learnt by the model, of a ``DataFrame``, or ``x0, x1, ...``.

    Raises:
        ValueError: If neither the model nor ``X`` gives the number of columns.

    Examples:
        >>> import numpy as np
        >>> from sklearn.linear_model import Ridge
        >>> _input_names(Ridge().fit(np.eye(2), [0.0, 1.0]), None)
        ['x0', 'x1']
    """
    # Cas des noms appris par le modèle
    learnt = getattr(model, "feature_names_in_", None)
    # Cas de noms appris par le modèle
    if learnt is not None:
        return [str(name) for name in learnt]
    # Cas d'un DataFrame aux colonnes nommées par des chaînes
    if isinstance(X, pd.DataFrame) and all(isinstance(name, str) for name in X.columns):
        return list(X.columns)
    # Noms positionnels, comme sklearn
    n_features = X.shape[1] if X is not None else getattr(model, "n_features_in_", None)
    # Refus d'un nombre de colonnes inconnu
    if n_features is None:
        raise ValueError("The number of columns of X is unknown: pass X")
    return [f"x{column}" for column in range(n_features)]


# Fonction de résolution des niveaux d'explication et de rendu
def _resolve_levels(levels: _PipelineLevels, step: Any, aggregate_to: Any) -> Tuple[int, int]:
    """Return the positions of the explanation level and of the output level, the latter not after the former."""
    # Niveau d'explication, puis niveau de rendu (le même par défaut)
    step_position = levels.position(FINAL_LEVEL if step is None else step)
    aggregate_position = step_position if aggregate_to is None else levels.position(aggregate_to)
    # Refus d'un niveau de rendu postérieur
    if aggregate_position > step_position:
        raise ValueError(
            f"Importances are aggregated to an earlier level only: aggregate_to={levels.label(aggregate_position)!r} "
            f"comes after step={levels.label(step_position)!r}"
        )
    return step_position, aggregate_position


# Fonction d'alignement de la cible sur les lignes de X et de retrait des lignes sans cible
def _rows_with_target(frame: pd.DataFrame, y: Any, X: Any) -> Tuple[pd.DataFrame, Any]:
    """Return the rows of ``frame`` and the values of ``y`` where the target is known.

    Raises:
        ValueError: If ``y`` is a pandas object whose index differs from that
            of ``X``, or has another number of rows.
    """
    # Refus d'une cible d'une autre longueur
    if len(y) != len(frame):
        raise ValueError(f"y has {len(y)} rows, and X has {len(frame)}")
    # Refus d'une cible pandas indexée autrement que X
    if isinstance(y, (pd.Series, pd.DataFrame)) and isinstance(X, (pd.Series, pd.DataFrame)) and not y.index.equals(X.index):
        raise ValueError("y must have the index of X")
    # Lignes dont la cible est connue
    known = ~np.asarray(pd.isna(pd.DataFrame(np.asarray(y, dtype=object).reshape(len(frame), -1))).any(axis=1))
    # Cas d'une cible complète : données inchangées
    if known.all():
        return frame, y
    # Positions des lignes à cible connue
    positions = np.flatnonzero(known)
    # Cible restreinte à ces lignes, selon son type
    y_known = y.iloc[positions] if isinstance(y, (pd.Series, pd.DataFrame)) else np.asarray(y)[positions]
    return frame.iloc[positions], y_known


# Fonction de calcul de l'explication SHAP au niveau d'explication, avec cache de l'explainer
def _step_explanation(
    calculator: _SHAPCalculatorBase,
    levels: _PipelineLevels,
    position: int,
    X_step: pd.DataFrame,
    background_step: Optional[pd.DataFrame],
    explainer: Any = None,
    cache: Optional[Dict[Any, Any]] = None,
) -> Any:
    """Return the ``shap.Explanation`` of ``X_step``, reusing or caching the explainer of the level."""
    # Modèle expliqué au niveau
    model = levels.explained(position)
    # Explainer mis en cache par niveau et algorithme, construit au premier besoin
    if explainer is None and cache is not None:
        key = (levels.label(position), calculator.algorithm)
        # Cas d'un explainer pas encore construit pour ce niveau et cet algorithme
        if key not in cache:
            if background_step is None:
                raise ValueError("SHAP needs background rows: pass background=")
            cache[key] = calculator.build_explainer(model, background_step)
        # Explainer du niveau, construit ou repris du cache
        explainer = cache[key]
    # Refus de SHAP sans lignes de référence ni explainer
    if explainer is None and background_step is None:
        raise ValueError("SHAP needs background rows: pass background=")
    # Explication des lignes par le calculateur SHAP
    return calculator.explain(model, X_step, background=background_step, explainer=explainer)


# Fonction de contrôle des noms d'une explication donnée
def _check_explanation(explanation: Any, levels: _PipelineLevels, position: int) -> None:
    """Refuse an explanation whose features are not the columns of the explanation level."""
    # Noms de l'explication et du niveau
    names = [str(name) for name in explanation.feature_names]
    expected = levels.names(position, len(names))
    # Refus d'une explication qui décrit d'autres colonnes que celles du niveau
    if names != expected:
        raise ValueError(
            f"The explanation describes the features {names}, and step {levels.label(position)!r} has {expected}"
        )


# Fonction de calcul des importances globales, avec cache de l'explainer
def _global_importance(
    model: Any,
    X: Any = None,
    y: Any = None,
    *,
    methods: Any = "permutation",
    step: Any = FINAL_LEVEL,
    aggregate_to: Any = None,
    lineage: Optional[Mapping[str, Mapping[str, str]]] = None,
    background: Any = None,
    explanation: Any = None,
    random_state: Any = None,
    input_names: Optional[Sequence[str]] = None,
    cache: Optional[Dict[Any, Any]] = None,
) -> pd.DataFrame:
    """Compute the global importances; see :func:`global_importance`, plus ``input_names`` and ``cache``."""
    # Calculateurs demandés, et refus d'une explication sans méthode SHAP
    calculators = _calculators(methods, "global", random_state)
    if explanation is not None and not any(isinstance(calculator, _SHAPCalculatorBase) for calculator in calculators):
        raise ValueError("explanation= is read by a SHAP method, and none is requested")
    # Niveaux du modèle, d'explication et de rendu
    levels = _PipelineLevels(model, input_names if input_names is not None else _input_names(model, X))
    step_position, aggregate_position = _resolve_levels(levels, step, aggregate_to)

    # Niveaux de X nécessaires : rendu (calcul direct), explication (SHAP sans explication donnée)
    direct = [calculator for calculator in calculators if calculator.aggregation is None]
    # Méthodes SHAP qui calculent leurs valeurs locales au niveau d'explication
    computed = [
        calculator for calculator in calculators if calculator.aggregation == "local" and explanation is None
    ]
    # Niveaux de X à produire
    positions = ([aggregate_position] if direct else []) + ([step_position] if computed else [])
    # Refus d'un calcul sans X
    if positions and X is None:
        raise ValueError(f"The global importance methods {[c.name for c in direct + computed]} require X")
    # Transformation de X et du fond, une seule fois par appel
    frames = levels.transform(X, positions) if positions else {}
    # Fond au niveau d'explication, pour les méthodes qui calculent leurs valeurs
    backgrounds = (
        levels.transform(background, [step_position]) if computed and background is not None else {}
    )
    # Noms du niveau de rendu, uniques dès qu'une remontée a lieu
    target_names = levels.names(aggregate_position)
    # Cas d'une remontée : noms uniques exigés
    if aggregate_position < levels.final_position:
        _check_unique(target_names, levels.label(aggregate_position))

    # Résultats de chaque méthode, indexés par les colonnes du niveau de rendu
    results = []
    for calculator in calculators:
        # Cas d'un calcul direct au niveau de rendu
        if calculator.aggregation is None:
            # Lignes à cible connue au niveau de rendu, sans filtre quand la cible manque
            frame, y_known = _rows_with_target(frames[aggregate_position], y, X) if y is not None else (frames[aggregate_position], None)
            results.append(
                calculator.compute(
                    levels.explained(aggregate_position), frame, y=y_known, feature_names=list(frame.columns)
                )
            )
        # Cas d'importances de l'estimateur final sommées par filiation
        elif calculator.aggregation == "global":
            # Position de l'entrée de l'estimateur final
            final = levels.final_position
            # Importances de l'estimateur final, indexées par les colonnes de son entrée
            result = calculator.compute(levels.explained(final), None, feature_names=levels.names(final))
            # Cas d'un niveau de rendu antérieur : somme sur les colonnes filles
            if aggregate_position < final:
                # Refus des importances dont la somme n'a pas de sens
                if hasattr(calculator, "check_aggregation"):
                    calculator.check_aggregation(model)
                # Colonne mère de chaque colonne de l'estimateur final au niveau de rendu
                parents = levels.parents(final, aggregate_position, lineage)
                result = _aggregate_global(result, _membership(parents, len(target_names)), target_names)
            results.append(result)
        # Cas d'une importance tirée de valeurs locales sommées par filiation
        else:
            # Cas d'une explication fournie : noms contrôlés, lecture sans appel du modèle
            if explanation is not None:
                _check_explanation(explanation, levels, step_position)
                step_explanation = explanation
            else:
                # Cas sans explication fournie : calcul au niveau d'explication
                step_explanation = _step_explanation(
                    calculator, levels, step_position, frames[step_position], backgrounds.get(step_position), cache=cache
                )
            # Cas d'un niveau de rendu antérieur : somme des valeurs locales des colonnes filles
            if aggregate_position < step_position:
                # Colonne mère de chaque colonne du niveau d'explication au niveau de rendu
                parents = levels.parents(step_position, aggregate_position, lineage)
                step_explanation = _aggregate_explanation(
                    step_explanation, _membership(parents, len(target_names)), target_names
                )
            # Importance globale lue dans l'explication, sans appel du modèle
            results.append(calculator.compute(None, None, explanation=step_explanation))
    # Assemblage des colonnes, dans l'ordre des méthodes
    combined = pd.concat([result.set_axis(_feature_index(target_names), axis=0) for result in results], axis=1)
    return combined.astype("float64")


# Fonction publique des importances globales d'un modèle entraîné
def global_importance(
    model: Any,
    X: Any = None,
    y: Any = None,
    *,
    methods: Any = "permutation",
    step: Any = FINAL_LEVEL,
    aggregate_to: Any = None,
    lineage: Optional[Mapping[str, Mapping[str, str]]] = None,
    background: Any = None,
    explanation: Any = None,
    random_state: Any = None,
) -> pd.DataFrame:
    """Compute the global importance of each feature of a fitted model.

    The model is explained at ``step`` and the importances are given at
    ``aggregate_to``, an earlier or equal level. Each method reaches that
    level exactly: the permutation permutes the columns of ``aggregate_to``
    through the rest of the pipeline; the native importances of the final
    estimator are summed over the children of each column; SHAP sums the
    local values of the children of each column before taking their mean
    absolute value.

    Args:
        model: Fitted estimator or pipeline.
        X: Features with the columns of ``X`` at fit; required by
            ``'permutation'`` and by ``'shap'`` without ``explanation``.
        y: Target aligned on ``X``, required by ``'permutation'``; the rows
            without target are left out.
        methods: Method(s): ``'native'``, ``'permutation'``, ``'shap'``, a
            calculator instance, or a list of them.
        step: Explanation level: ``'final'`` (input of the final estimator),
            ``'original'`` (columns of ``X``) or the name of a step.
        aggregate_to: Output level, earlier than or equal to ``step``; None
            for ``step``.
        lineage: Lineages given by step name, ``{step: {output: input}}``,
            for the steps without an exact automatic lineage (PCA...).
        background: Reference rows of SHAP, with the columns of ``X``.
        explanation: ``shap.Explanation`` of the columns of ``step``, reused
            by ``'shap'`` without calling the model.
        random_state: Seed given to the methods named by a string.

    Returns:
        ``DataFrame`` of float64 indexed by the columns of ``aggregate_to``
        (index named ``'feature'``), a column per method in the requested
        order, plus ``'permutation_std'``.

    Raises:
        ValueError: If a level is invalid, if a method lacks data, if a step
            has no exact lineage, or if SHAP cannot explain the model.

    Examples:
        >>> import numpy as np
        >>> import pandas as pd
        >>> from sklearn.compose import ColumnTransformer
        >>> from sklearn.linear_model import LinearRegression
        >>> from sklearn.pipeline import Pipeline
        >>> from sklearn.preprocessing import OneHotEncoder
        >>> rng = np.random.default_rng(0)
        >>> X = pd.DataFrame({'a': rng.normal(size=60), 'c': np.resize(['u', 'v', 'w'], 60)})
        >>> y = 3 * X['a'] + (X['c'] == 'u')
        >>> encode = ColumnTransformer([('cat', OneHotEncoder(), ['c'])], remainder='passthrough')
        >>> model = Pipeline([('encode', encode), ('model', LinearRegression())]).fit(X, y)
        >>> importances = global_importance(model, X, y, aggregate_to='original', random_state=0)
        >>> importances.index.tolist(), importances['permutation'].idxmax()
        (['a', 'c'], 'a')
    """
    # Calcul commun avec les prédicteurs, sans noms d'entrée ni cache
    return _global_importance(
        model,
        X,
        y,
        methods=methods,
        step=step,
        aggregate_to=aggregate_to,
        lineage=lineage,
        background=background,
        explanation=explanation,
        random_state=random_state,
    )


# Fonction de calcul des importances locales, avec cache de l'explainer
def _local_importance(
    model: Any,
    X: Any,
    background: Any = None,
    *,
    methods: Any = "shap",
    step: Any = FINAL_LEVEL,
    aggregate_to: Any = None,
    lineage: Optional[Mapping[str, Mapping[str, str]]] = None,
    classes: Any = None,
    explanation: Any = None,
    random_state: Any = None,
    input_names: Optional[Sequence[str]] = None,
    cache: Optional[Dict[Any, Any]] = None,
) -> Dict[str, pd.DataFrame]:
    """Compute the local importances; see :func:`local_importance`, plus ``input_names`` and ``cache``."""
    # Calculateurs demandés, au moins un, et refus d'une explication sans méthode SHAP
    calculators = _calculators(methods, "local", random_state)
    # Refus d'un appel sans méthode locale
    if not calculators:
        raise ValueError("No local importance method requested")
    if explanation is not None and not any(isinstance(calculator, _SHAPCalculatorBase) for calculator in calculators):
        raise ValueError("explanation= is read by a SHAP method, and none is requested")
    # Niveaux du modèle, d'explication et de rendu
    levels = _PipelineLevels(model, input_names if input_names is not None else _input_names(model, X))
    step_position, aggregate_position = _resolve_levels(levels, step, aggregate_to)
    # Niveaux nécessaires : explication pour les contributions sommées, rendu pour un calcul direct
    positions = sorted(
        {aggregate_position if calculator.aggregation is None else step_position for calculator in calculators}
    )
    # Transformation de X et du fond, une seule fois par appel
    frames = levels.transform(X, positions)
    backgrounds = levels.transform(background, positions) if background is not None else {}
    # Noms du niveau de rendu, uniques dès qu'une remontée a lieu
    if aggregate_position < step_position:
        target_names = levels.names(aggregate_position)
        _check_unique(target_names, levels.label(aggregate_position))

    # Dictionnaire méthode -> contributions
    results: Dict[str, pd.DataFrame] = {}
    for calculator in calculators:
        # Cas d'un calcul direct au niveau de rendu
        if calculator.aggregation is None:
            results[calculator.name] = calculator.compute(
                levels.explained(aggregate_position),
                frames[aggregate_position],
                background=backgrounds.get(aggregate_position),
                classes=classes,
            )
            continue
        # Cas de SHAP : explication donnée ou calculée au niveau d'explication
        model_step = levels.explained(step_position)
        if isinstance(calculator, _SHAPCalculatorBase):
            # Cas d'une explication fournie : noms contrôlés, lecture sans appel du modèle
            if explanation is not None:
                _check_explanation(explanation, levels, step_position)
                step_explanation = explanation
            else:
                # Cas sans explication fournie : calcul au niveau d'explication
                step_explanation = _step_explanation(
                    calculator, levels, step_position, frames[step_position], backgrounds.get(step_position), cache=cache
                )
            # Contributions lues dans l'explication, sans appel du modèle
            frame = calculator.compute(model_step, frames[step_position], explanation=step_explanation, classes=classes)
        # Cas d'une autre méthode : calcul au niveau d'explication
        else:
            # Refus d'une méthode sans lignes de référence
            if step_position not in backgrounds:
                raise ValueError(f"The local importance method {calculator.name!r} needs background rows: pass background=")
            frame = calculator.compute(
                model_step, frames[step_position], background=backgrounds[step_position], classes=classes
            )
        # Remontée des contributions vers le niveau de rendu
        if aggregate_position < step_position:
            # Colonne mère de chaque colonne du niveau d'explication au niveau de rendu
            parents = levels.parents(step_position, aggregate_position, lineage)
            frame = _aggregate_local(frame, _membership(parents, len(target_names)), target_names)
        # Contributions de la méthode
        results[calculator.name] = frame
    return results


# Fonction publique des importances locales d'un modèle entraîné
def local_importance(
    model: Any,
    X: Any,
    background: Any,
    *,
    methods: Any = "shap",
    step: Any = FINAL_LEVEL,
    aggregate_to: Any = None,
    lineage: Optional[Mapping[str, Mapping[str, str]]] = None,
    classes: Any = None,
    explanation: Any = None,
    random_state: Any = None,
) -> Dict[str, pd.DataFrame]:
    """Compute the contribution of each feature to the prediction of each row of ``X``.

    SHAP and LIME explain the model at ``step``; the contributions of the
    children of each column of ``aggregate_to`` are summed.

    Args:
        model: Fitted estimator or pipeline.
        X: Rows to explain, with the columns of ``X`` at fit.
        background: Reference rows, with the same columns (None is accepted
            when SHAP reads ``explanation`` alone).
        methods: Method(s): ``'shap'``, ``'lime'``, a calculator instance, or
            a list of them.
        step: Explanation level: ``'final'``, ``'original'`` or a step name.
        aggregate_to: Output level, earlier than or equal to ``step``.
        lineage: Lineages given by step name, ``{step: {output: input}}``.
        classes: For a classifier: None for the predicted class of each row,
            a label for that class, or a list of labels for a block of
            columns per class.
        explanation: ``shap.Explanation`` of the rows of ``X`` at ``step``,
            reused by ``'shap'``.
        random_state: Seed given to the methods named by a string.

    Returns:
        Dictionary method name -> ``DataFrame`` of float64 indexed like ``X``:
        a column per feature of ``aggregate_to``, or a ``(class, feature)``
        ``MultiIndex`` for a list of classes.

    Raises:
        ValueError: If a level is invalid, if a step has no exact lineage, or
            if a method cannot explain the model or the data.

    Examples:
        >>> import pandas as pd
        >>> from sklearn.linear_model import LinearRegression
        >>> X = pd.DataFrame({'a': [0.0, 1.0, 2.0, 3.0], 'b': [1.0, 0.0, 1.0, 0.0]})
        >>> model = LinearRegression().fit(X, 2 * X['a'])
        >>> local_importance(model, X.iloc[:2], X)['shap'].round(3)
        feature    a    b
        0       -3.0  0.0
        1       -1.0  0.0
    """
    # Calcul commun avec les prédicteurs, sans noms d'entrée ni cache
    return _local_importance(
        model,
        X,
        background,
        methods=methods,
        step=step,
        aggregate_to=aggregate_to,
        lineage=lineage,
        classes=classes,
        explanation=explanation,
        random_state=random_state,
    )


# Fonction de calcul de la shap.Explanation, avec cache de l'explainer
def _shap_explanation(
    model: Any,
    X: Any,
    background: Any = None,
    *,
    calculator: _SHAPCalculatorBase,
    step: Any = FINAL_LEVEL,
    aggregate_to: Any = None,
    lineage: Optional[Mapping[str, Mapping[str, str]]] = None,
    explainer: Any = None,
    input_names: Optional[Sequence[str]] = None,
    cache: Optional[Dict[Any, Any]] = None,
) -> Any:
    """Compute the ``shap.Explanation``; see :func:`shap_explanation`, plus ``input_names`` and ``cache``."""
    # Niveaux du modèle, d'explication et de rendu
    levels = _PipelineLevels(model, input_names if input_names is not None else _input_names(model, X))
    step_position, aggregate_position = _resolve_levels(levels, step, aggregate_to)
    # Transformation de X jusqu'aux deux niveaux, et du fond jusqu'au niveau d'explication
    frames = levels.transform(X, [aggregate_position, step_position])
    backgrounds = levels.transform(background, [step_position]) if background is not None else {}
    # Explication au niveau d'explication
    explanation = _step_explanation(
        calculator, levels, step_position, frames[step_position], backgrounds.get(step_position), explainer, cache
    )
    # Cas sans remontée
    if aggregate_position == step_position:
        return explanation
    # Remontée vers le niveau de rendu, valeurs des lignes à ce niveau
    target_names = levels.names(aggregate_position)
    _check_unique(target_names, levels.label(aggregate_position))
    # Colonne mère de chaque colonne du niveau d'explication au niveau de rendu
    parents = levels.parents(step_position, aggregate_position, lineage)
    # Explication sommée sur les colonnes filles, avec les valeurs des lignes au niveau de rendu
    return _aggregate_explanation(
        explanation, _membership(parents, len(target_names)), target_names, frames[aggregate_position]
    )


# Fonction publique de la shap.Explanation d'un modèle entraîné
def shap_explanation(
    model: Any,
    X: Any,
    background: Any,
    *,
    step: Any = FINAL_LEVEL,
    aggregate_to: Any = None,
    lineage: Optional[Mapping[str, Mapping[str, str]]] = None,
    algorithm: str = "auto",
    max_evals: Optional[int] = None,
    explainer: Any = None,
    random_state: Any = None,
) -> Any:
    """Compute the ``shap.Explanation`` of the rows of ``X``, ready for ``shap.plots``.

    The values are computed at ``step`` and summed over the children of each
    column of ``aggregate_to``; the base values do not change, so a row still
    adds up to its prediction.

    Args:
        model: Fitted estimator or pipeline.
        X: Rows to explain, with the columns of ``X`` at fit.
        background: Reference rows, with the same columns (unused with
            ``explainer``).
        step: Explanation level: ``'final'``, ``'original'`` or a step name.
        aggregate_to: Output level, earlier than or equal to ``step``.
        lineage: Lineages given by step name, ``{step: {output: input}}``.
        algorithm: Algorithm of ``shap.Explainer``.
        max_evals: Evaluations of the model per row, None for the default.
        explainer: Explainer of the model at ``step``, reused as given.
        random_state: Seed of numpy's global generator before each call.

    Returns:
        ``shap.Explanation``: ``values`` ``(n, f)`` or ``(n, f, k)``,
        ``base_values`` ``(n,)`` or ``(n, k)``, ``data``, ``feature_names``,
        ``output_names`` (classes of a classifier). Aggregated, ``data`` holds
        the float values of ``aggregate_to``, NaN for a non-numeric column,
        whose values go to ``display_data``.

    Raises:
        ImportError: If shap is not installed.
        ValueError: If a level is invalid, if a step has no exact lineage, or
            if SHAP cannot explain the model or the data.

    Examples:
        >>> import pandas as pd
        >>> from sklearn.linear_model import LinearRegression
        >>> X = pd.DataFrame({'a': [0.0, 1.0, 2.0, 3.0], 'b': [1.0, 0.0, 1.0, 0.0]})
        >>> model = LinearRegression().fit(X, 2 * X['a'])
        >>> explanation = shap_explanation(model, X, X)
        >>> explanation.values.shape, round(float(explanation.base_values[0]), 3)
        ((4, 2), 3.0)
    """
    # Calcul commun avec les prédicteurs : calculateur SHAP aux réglages demandés
    return _shap_explanation(
        model,
        X,
        background,
        calculator=SHAPLocalCalculator(algorithm=algorithm, max_evals=max_evals, random_state=random_state),
        step=step,
        aggregate_to=aggregate_to,
        lineage=lineage,
        explainer=explainer,
    )


# Fonction des explications LIME, avec noms des colonnes de X imposés
def _lime_explanations(
    model: Any,
    X: Any,
    background: Any,
    *,
    calculator: LIMELocalCalculator,
    step: Any = FINAL_LEVEL,
    classes: Any = None,
    input_names: Optional[Sequence[str]] = None,
) -> pd.Series:
    """Compute the LIME explanations; see :func:`lime_explanations`, plus ``input_names``."""
    # Niveaux du modèle et niveau d'explication
    levels = _PipelineLevels(model, input_names if input_names is not None else _input_names(model, X))
    position = levels.position(FINAL_LEVEL if step is None else step)
    # Transformation de X et du fond jusqu'au niveau
    X_step = levels.transform(X, [position])[position]
    background_step = levels.transform(background, [position])[position]
    # Explications LIME ligne par ligne
    return calculator.explain(levels.explained(position), X_step, background=background_step, classes=classes)


# Fonction publique des explications LIME d'un modèle entraîné
def lime_explanations(
    model: Any,
    X: Any,
    background: Any,
    *,
    step: Any = FINAL_LEVEL,
    classes: Any = None,
    calculator: Optional[LIMELocalCalculator] = None,
    random_state: Any = None,
) -> pd.Series:
    """Return the LIME explanation of each row of ``X``, ready for its own plots.

    Args:
        model: Fitted estimator or pipeline.
        X: Rows to explain, with the columns of ``X`` at fit.
        background: Reference rows, with the same columns.
        step: Explanation level: ``'final'``, ``'original'`` or a step name.
        classes: For a classifier: None for the predicted class of each row,
            a label, or a list of labels.
        calculator: ``LIMELocalCalculator`` holding the settings; a default
            one seeded with ``random_state`` when None.
        random_state: Seed of the default calculator.

    Returns:
        ``Series`` indexed like ``X`` of ``lime.explanation.Explanation``
        objects (``as_list()``, ``as_pyplot_figure()``...).

    Raises:
        ImportError: If lime is not installed.
        ValueError: If a level is invalid or if LIME cannot explain the model
            or the data.

    Examples:
        >>> import numpy as np
        >>> import pandas as pd
        >>> from sklearn.linear_model import LinearRegression
        >>> rng = np.random.default_rng(0)
        >>> X = pd.DataFrame(rng.normal(size=(30, 2)), columns=['a', 'b'])
        >>> model = LinearRegression().fit(X, 2 * X['a'])
        >>> explanations = lime_explanations(model, X.iloc[:2], X, calculator=LIMELocalCalculator(num_samples=200))
        >>> len(explanations), type(explanations.iloc[0]).__name__
        (2, 'Explanation')
    """
    # Calcul commun avec les prédicteurs : calculateur LIME donné ou par défaut
    return _lime_explanations(
        model,
        X,
        background,
        calculator=calculator if calculator is not None else LIMELocalCalculator(random_state=random_state),
        step=step,
        classes=classes,
    )


# Fonction publique de filiation des colonnes d'un niveau vers un niveau antérieur
def feature_lineage(
    model: Any,
    *,
    step: Any = FINAL_LEVEL,
    aggregate_to: Any = ORIGINAL_LEVEL,
    lineage: Optional[Mapping[str, Mapping[str, str]]] = None,
) -> pd.Series:
    """Return the column of ``aggregate_to`` each column of ``step`` comes from.

    Args:
        model: Fitted estimator or pipeline.
        step: Later level: ``'final'``, ``'original'`` or a step name.
        aggregate_to: Earlier or equal level.
        lineage: Lineages given by step name, ``{step: {output: input}}``.

    Returns:
        ``Series`` of dtype ``str`` indexed by the columns of ``step`` (index
        named ``'feature'``), valued by their parent in ``aggregate_to``.

    Raises:
        ValueError: If a level is invalid or if a step has no exact lineage.

    Examples:
        >>> import pandas as pd
        >>> from sklearn.compose import ColumnTransformer
        >>> from sklearn.linear_model import LinearRegression
        >>> from sklearn.pipeline import Pipeline
        >>> from sklearn.preprocessing import OneHotEncoder, StandardScaler
        >>> X = pd.DataFrame({'a': [0.0, 1.0, 2.0, 3.0], 'c': ['u', 'v', 'u', 'v']})
        >>> encode = ColumnTransformer([('num', StandardScaler(), ['a']), ('cat', OneHotEncoder(), ['c'])])
        >>> model = Pipeline([('encode', encode), ('model', LinearRegression())]).fit(X, X['a'])
        >>> feature_lineage(model).to_dict()
        {'num__a': 'a', 'cat__c_u': 'c', 'cat__c_v': 'c'}
    """
    # Niveaux du modèle, de départ et d'arrivée
    levels = _PipelineLevels(model, _input_names(model, None))
    step_position, aggregate_position = _resolve_levels(levels, step, aggregate_to)
    # Colonne mère de chaque colonne de départ
    parents = levels.parents(step_position, aggregate_position, lineage)
    # Nom de la colonne mère de chaque colonne de départ
    parent_names = np.asarray(levels.names(aggregate_position), dtype=object)[parents]
    # Filiation indexée par les colonnes de départ
    return pd.Series(
        parent_names, index=_feature_index(levels.names(step_position)), dtype="str", name=levels.label(aggregate_position)
    )
