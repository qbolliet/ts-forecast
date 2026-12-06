"""Shared helpers of the feature importance calculators.

The picklable prediction function given to SHAP and LIME, the checks run before them (numeric
columns, missing values, trial call of the prediction without the index of ``X``), the labels of
the explained row given to a model that predicts rows independently (``predict_rowwise``), the
seed of numpy's global generator, the classes explained for a classifier, the pandas results, and
``_SHAPCalculatorBase``, which builds the SHAP explainers and their ``shap.Explanation``.
"""
# Importation des modules
# Modules standards
import inspect
from contextlib import contextmanager
from contextvars import ContextVar
from numbers import Integral
from typing import Any, Dict, Iterator, List, NamedTuple, Optional, Sequence

# Modules de data science
import numpy as np
import pandas as pd
import scipy.sparse as sp

# Sklearn
from sklearn.base import is_classifier
from sklearn.frozen import FrozenEstimator
from sklearn.pipeline import Pipeline
from sklearn.utils import get_tags

# Modules du package
from tsforecast.utils._optional import import_optional

# Nom de l'axe des variables dans les résultats
FEATURE_AXIS = "feature"
# Nom de l'axe des classes dans les résultats d'un classifieur
CLASS_AXIS = "class"
# Fin commune des messages de refus de SHAP et LIME
_INSTEAD = (
    "Explain the input of the final estimator (step='final') and aggregate to the original columns "
    "(aggregate_to='original'), or use the 'permutation' importance at step='original'."
)
# Dictionnaire méthode -> raison du besoin de colonnes numériques
_NUMERIC_REASONS = {
    "SHAP": "SHAP replaces column values by those of background rows",
    "LIME": "LIME samples new column values around each row",
}
# Méthode d'un modèle qui prévoit des lignes indépendantes, étiquettes répétées admises
ROWWISE_METHOD = "predict_rowwise"
# Index (une ligne) de la ligne expliquée, lu par la fonction de prédiction d'un modèle ligne à ligne
_EXPLAINED_ROW: ContextVar[Optional[pd.Index]] = ContextVar("explained_row", default=None)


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


# Fonction de description d'un modèle dans les messages
def _describe(model: Any) -> str:
    """Return the class name of ``model``, with its final estimator for a pipeline.

    Args:
        model: Fitted model.

    Returns:
        A short description, such as ``'Ridge'`` or ``'Pipeline ending with Ridge'``.

    Examples:
        >>> from sklearn.linear_model import Ridge
        >>> from sklearn.pipeline import make_pipeline
        >>> from sklearn.preprocessing import StandardScaler
        >>> _describe(make_pipeline(StandardScaler(), Ridge()))
        'Pipeline ending with Ridge'
    """
    # Modèle désenveloppé
    unwrapped = _unfrozen(model)
    # Cas d'un pipeline : classe de son estimateur final
    if isinstance(unwrapped, Pipeline):
        return f"{type(unwrapped).__name__} ending with {type(_unfrozen(unwrapped.steps[-1][1])).__name__}"
    return type(unwrapped).__name__


# Fonction de détection d'un classifieur, sans échec pour un objet sans étiquettes
def _is_classifier(model: Any) -> bool:
    """Return True when ``model`` is a classifier for sklearn.

    Args:
        model: Fitted model.

    Returns:
        ``is_classifier(model)``, or False when its tags cannot be read.

    Examples:
        >>> from sklearn.linear_model import LogisticRegression, Ridge
        >>> _is_classifier(LogisticRegression()), _is_classifier(Ridge()), _is_classifier(object())
        (True, False, False)
    """
    # Lecture des étiquettes sklearn
    try:
        return bool(is_classifier(model))
    # Cas d'un objet sans étiquettes
    except (AttributeError, TypeError, ValueError):
        return False


# Fonction de lecture de l'étiquette allow_nan d'un modèle
def _allows_nan(model: Any) -> bool:
    """Return True when the tags of ``model`` say it accepts missing values.

    Args:
        model: Fitted model.

    Returns:
        ``get_tags(model).input_tags.allow_nan``, False when the tags cannot be read.

    Examples:
        >>> from sklearn.ensemble import HistGradientBoostingRegressor
        >>> from sklearn.linear_model import Ridge
        >>> _allows_nan(HistGradientBoostingRegressor()), _allows_nan(Ridge())
        (True, False)
    """
    # Lecture des étiquettes sklearn
    try:
        return bool(get_tags(model).input_tags.allow_nan)
    # Cas d'un objet sans étiquettes
    except (AttributeError, TypeError, ValueError):
        return False


# Fonction des noms des variables d'un jeu de données
def _feature_names(X: Any, feature_names: Optional[Sequence[str]] = None) -> List[str]:
    """Return the names of the features of ``X``.

    Args:
        X: Features (``DataFrame``, array or sparse matrix).
        feature_names: Names given by the caller, used first.

    Returns:
        ``feature_names``, the columns of a ``DataFrame``, or ``x0, x1, ...``.

    Examples:
        >>> import numpy as np
        >>> _feature_names(np.zeros((2, 3)))
        ['x0', 'x1', 'x2']
    """
    # Cas des noms donnés par l'appelant
    if feature_names is not None:
        return [str(name) for name in feature_names]
    # Cas d'un DataFrame : ses colonnes
    if isinstance(X, pd.DataFrame):
        return [str(name) for name in X.columns]
    # Noms positionnels, comme sklearn
    return [f"x{position}" for position in range(X.shape[1])]


# Fonction de mise en DataFrame d'un jeu de données
def _as_frame(X: Any, feature_names: Optional[Sequence[str]] = None) -> pd.DataFrame:
    """Return ``X`` as a ``DataFrame`` whose columns are the feature names.

    A ``DataFrame`` keeps its index and dtypes; an array or a sparse matrix
    gets a ``RangeIndex``. ``X`` is never modified.

    Args:
        X: Features.
        feature_names: Names of the columns, the current ones when None.

    Returns:
        A ``DataFrame``, ``X`` itself when nothing changes.

    Raises:
        ValueError: If ``feature_names`` does not have one name per column.

    Examples:
        >>> import numpy as np
        >>> _as_frame(np.eye(2), ['a', 'b']).columns.tolist()
        ['a', 'b']
    """
    # Noms des colonnes
    names = _feature_names(X, feature_names)
    # Cas d'un DataFrame : renommage des colonnes seulement si nécessaire
    if isinstance(X, pd.DataFrame):
        # Refus d'un nombre de noms différent du nombre de colonnes
        if len(names) != X.shape[1]:
            raise ValueError(f"{len(names)} feature names given for {X.shape[1]} columns")
        # Cas de noms déjà portés par le DataFrame : renvoyé tel quel
        if [str(name) for name in X.columns] == names:
            return X
        # Cas de noms différents : copie aux colonnes renommées
        return X.set_axis(names, axis=1)
    # Cas d'un tableau ou d'une matrice creuse : valeurs denses
    values = X.toarray() if sp.issparse(X) else np.asarray(X)
    # Refus d'un nombre de noms différent du nombre de colonnes
    if len(names) != values.shape[1]:
        raise ValueError(f"{len(names)} feature names given for {values.shape[1]} columns")
    # DataFrame de valeurs denses, à l'index par défaut
    return pd.DataFrame(values, columns=names)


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


# Fonction de contrôle des colonnes numériques avant SHAP ou LIME
def _check_numeric(X: pd.DataFrame, method: str) -> None:
    """Refuse a column whose values are not all numbers.

    A column of numbers stored as objects is accepted.

    Args:
        X: Features at the explanation step.
        method: ``'SHAP'`` or ``'LIME'``, named in the message.

    Raises:
        ValueError: If a column is not numeric, with what to do instead.

    Examples:
        >>> import pandas as pd
        >>> _check_numeric(pd.DataFrame({'a': [1.0], 'b': [True]}), 'SHAP')
        >>> _check_numeric(pd.DataFrame({'region': ['north']}), 'SHAP')
        Traceback (most recent call last):
            ...
        ValueError: SHAP replaces column values by those of background rows, which needs numeric columns, and 'region' is not numeric. Explain the input of the final estimator (step='final') and aggregate to the original columns (aggregate_to='original'), or use the 'permutation' importance at step='original'.
    """
    # Parcours des colonnes, arrêté à la première non numérique
    for position, dtype in enumerate(X.dtypes):
        # Cas d'un type numérique ou booléen
        if pd.api.types.is_numeric_dtype(dtype):
            continue
        # Cas d'un autre type : conversion de ses valeurs en flottants
        try:
            np.asarray(X.iloc[:, position].to_numpy(), dtype="float64")
        # Cas de valeurs non numériques : refus
        except (TypeError, ValueError):
            raise ValueError(
                f"{_NUMERIC_REASONS[method]}, which needs numeric columns, and {str(X.columns[position])!r} "
                f"is not numeric. {_INSTEAD}"
            ) from None


# Fonction des valeurs flottantes d'un DataFrame, dans un tableau modifiable
def _numeric_values(X: pd.DataFrame) -> np.ndarray:
    """Return the values of ``X`` as a new writable float64 array, NaN for missing values.

    Args:
        X: Numeric features.

    Returns:
        Array of shape ``(n_rows, n_columns)``, a copy.

    Examples:
        >>> import pandas as pd
        >>> _numeric_values(pd.DataFrame({'a': [1, 2]})).flags.writeable
        True
    """
    return X.to_numpy(dtype="float64", copy=True, na_value=np.nan)


# Fonction de contrôle des valeurs manquantes avant SHAP ou LIME
def _check_missing(values: np.ndarray, feature_names: Sequence[str], method: str, model: Any) -> None:
    """Refuse missing values, unless SHAP explains a model that accepts them.

    Args:
        values: Features as a float array.
        feature_names: Names of the columns.
        method: ``'SHAP'`` or ``'LIME'``.
        model: Explained model, whose ``allow_nan`` tag lets SHAP through.

    Raises:
        ValueError: If a value is missing and the method cannot handle it.

    Examples:
        >>> import numpy as np
        >>> from sklearn.linear_model import Ridge
        >>> _check_missing(np.array([[np.nan]]), ['a'], 'LIME', Ridge())
        Traceback (most recent call last):
            ...
        ValueError: LIME cannot explain rows with missing values, and column 'a' has some. Impute them in the pipeline before the explained step, or use the 'permutation' importance.
    """
    # Cas de SHAP sur un modèle qui accepte les valeurs manquantes
    if method == "SHAP" and _allows_nan(model):
        return
    # Colonnes ayant au moins une valeur manquante
    missing = np.flatnonzero(np.isnan(values).any(axis=0))
    # Refus en nommant la première
    if missing.size:
        raise ValueError(
            f"{method} cannot explain rows with missing values, and column {str(feature_names[missing[0]])!r} "
            "has some. Impute them in the pipeline before the explained step, or use the 'permutation' importance."
        )


# Fonction de détection d'un modèle expliqué ligne à ligne
def _is_rowwise(model: Any) -> bool:
    """Return True when SHAP and LIME call ``predict_rowwise`` of the model, at the labels of each row.

    A regressor declaring ``predict_rowwise`` predicts each row from its own
    features and labels (entity, date), rows sharing their labels allowed.

    Args:
        model: Fitted explained model.

    Returns:
        True for a regressor with ``predict_rowwise``.

    Examples:
        >>> from sklearn.linear_model import Ridge
        >>> _is_rowwise(Ridge())
        False
    """
    return not _is_classifier(model) and hasattr(_unfrozen(model), ROWWISE_METHOD)


# Gestionnaire de contexte de la ligne expliquée, lue par un modèle ligne à ligne
@contextmanager
def _explained_row(labels: pd.Index) -> Iterator[None]:
    """Give the labels of the explained row to the prediction functions called inside the block.

    SHAP and LIME call the prediction function on synthetic variants of one
    row at a time: inside the block, a model explained row by row receives
    them at ``labels``. A context variable reaches the prediction functions
    of the explainers kept in cache, built before the rows are known.

    Args:
        labels: Index of the explained row (length 1).

    Examples:
        >>> import pandas as pd
        >>> with _explained_row(pd.DatetimeIndex(['2024-01-01'])):
        ...     _EXPLAINED_ROW.get().strftime('%Y-%m').tolist()
        ['2024-01']
        >>> _EXPLAINED_ROW.get() is None
        True
    """
    # Pose des étiquettes, retirées en sortie du bloc
    token = _EXPLAINED_ROW.set(labels)
    try:
        yield
    finally:
        _EXPLAINED_ROW.reset(token)


# Fonction de prédiction appelée par SHAP et LIME sur des tableaux
class _PredictionFunction:
    """Prediction of a fitted model called on arrays of rows, picklable.

    The array becomes a ``DataFrame`` with the columns the model learnt
    (``feature_names_in_``) when it learnt some, and stays an array
    otherwise. The output is ``predict`` flattened for a regressor and
    ``predict_proba`` for a classifier. A regressor declaring
    ``predict_rowwise`` is explained row by row: its ``predict_rowwise``
    receives the rows at the labels of the explained row (see
    :func:`_explained_row`), each row repeating them.

    Args:
        model: Fitted model.
        feature_names: Names of the columns of the arrays received.
        method: ``'predict'`` or ``'predict_proba'``.

    Raises:
        ValueError: If the model learnt other columns than ``feature_names``.

    Examples:
        >>> import numpy as np
        >>> import pandas as pd
        >>> from sklearn.linear_model import LinearRegression
        >>> X = pd.DataFrame({'a': [0.0, 1.0, 2.0], 'b': [1.0, 0.0, 1.0]})
        >>> model = LinearRegression().fit(X, 2 * X['a'])
        >>> prediction = _PredictionFunction(model, ['a', 'b'], 'predict')
        >>> prediction(np.array([[3.0, 0.0]])).round(6).tolist()
        [6.0]
    """

    # Initialisation : modèle, noms des colonnes reçues et méthode appelée
    def __init__(self, model: Any, feature_names: Sequence[str], method: str) -> None:
        """Store the model and resolve the columns it learnt."""
        self.model = model
        self.feature_names = [str(name) for name in feature_names]
        self.method = method
        # Modèle prévu ligne à ligne, aux étiquettes de la ligne expliquée
        self.rowwise = method == "predict" and _is_rowwise(model)
        # Colonnes apprises par le modèle, dans leur ordre, None pour un modèle entraîné sans noms
        learnt = getattr(model, "feature_names_in_", None)
        self.columns = None if learnt is None else [str(name) for name in learnt]
        # Refus d'un modèle qui a appris d'autres colonnes que celles expliquées
        if self.columns is not None and sorted(self.columns) != sorted(self.feature_names):
            raise ValueError(
                f"The explained model learnt the columns {self.columns}, but the explained features are "
                f"{self.feature_names}"
            )

    # Méthode d'appel du modèle, sans mise en forme de la sortie
    def raw(self, values: np.ndarray) -> Any:
        """Call the method of the model on ``values`` and return its output unchanged."""
        # Tableau de flottants reçu de SHAP ou de LIME
        values = np.asarray(values, dtype="float64")
        # Cas d'un modèle ligne à ligne : lignes placées aux étiquettes de la ligne expliquée
        if self.rowwise:
            return self._rowwise(values)
        # Entrée du modèle : DataFrame aux colonnes apprises, ou tableau
        if self.columns is not None:
            # Cas d'un modèle aux colonnes apprises : DataFrame dans leur ordre
            inputs = pd.DataFrame(values, columns=self.feature_names)[self.columns]
        else:
            # Cas d'un modèle sans noms de colonnes : tableau tel quel
            inputs = values
        return getattr(self.model, self.method)(inputs)

    # Méthode d'appel de predict_rowwise aux étiquettes de la ligne expliquée
    def _rowwise(self, values: np.ndarray) -> Any:
        """Call ``predict_rowwise`` on ``values``, every row at the labels of the explained row.

        Raises:
            RuntimeError: If no explained row is set (call outside
                :func:`_explained_row`).
        """
        # Étiquettes de la ligne expliquée, posées par le calculateur
        labels = _EXPLAINED_ROW.get()
        # Cas d'un appel hors d'une ligne expliquée
        if labels is None:
            raise RuntimeError(
                f"{_describe(self.model)} is explained row by row, and no explained row is set: "
                "call the explainer through the importance calculators"
            )
        # DataFrame des lignes reçues, colonnes remises dans l'ordre appris quand le modèle en a un
        inputs = pd.DataFrame(values, columns=self.feature_names)
        if self.columns is not None:
            inputs = inputs[self.columns]
        # Index de la ligne expliquée répété sur chaque ligne (noms, types et unité des dates gardés)
        inputs.index = labels[np.zeros(len(values), dtype=np.intp)]
        return getattr(_unfrozen(self.model), ROWWISE_METHOD)(inputs)

    # Méthode de mise en forme de la sortie du modèle
    def shape_output(self, output: Any) -> np.ndarray:
        """Return the output as a float array: ``(n,)`` for ``predict``, ``(n, k)`` for ``predict_proba``.

        Raises:
            ValueError: If the model has several outputs (multi-label
                classifier, multi-output regressor).
        """
        # Refus d'une sortie multi-étiquettes, rendue en liste par predict_proba
        if isinstance(output, list):
            raise ValueError("SHAP and LIME explain one output: a multi-label classifier is not supported")
        # Sortie en tableau de flottants
        output = np.asarray(output, dtype="float64")
        # Cas de predict : une colonne unique aplatie, plusieurs refusées
        if self.method == "predict":
            # Cas d'une colonne unique : aplatie
            if output.ndim == 2 and output.shape[1] == 1:
                return output[:, 0]
            # Refus d'une prédiction à plusieurs cibles
            if output.ndim != 1:
                raise ValueError(
                    "SHAP and LIME explain one output: a regressor predicting "
                    f"{output.shape[1]} targets is not supported"
                )
        return output

    # Appel complet : modèle puis mise en forme
    def __call__(self, values: np.ndarray) -> np.ndarray:
        """Return the prediction of the rows of ``values``."""
        return self.shape_output(self.raw(values))


# Fonction de création de la fonction de prédiction adaptée au modèle
def _prediction_function(model: Any, feature_names: Sequence[str], method: str) -> _PredictionFunction:
    """Return the prediction function explained by SHAP or LIME.

    Args:
        model: Fitted model.
        feature_names: Names of the explained features.
        method: ``'SHAP'`` or ``'LIME'``, named in the messages.

    Returns:
        ``predict_proba`` for a classifier, ``predict`` otherwise.

    Raises:
        ValueError: If a classifier has no ``predict_proba``.

    Examples:
        >>> from sklearn.linear_model import LogisticRegression
        >>> model = LogisticRegression().fit([[0.0], [1.0]], ['a', 'b'])
        >>> _prediction_function(model, ['x0'], 'SHAP').method
        'predict_proba'
    """
    # Cas d'un classifieur : probabilités des classes, obligatoires
    if _is_classifier(model):
        # Refus d'un classifieur sans probabilités
        if not hasattr(model, "predict_proba"):
            raise ValueError(
                f"{method} explains the class probabilities of a classifier, and {_describe(model)} has no "
                "predict_proba. Use the 'permutation' importance instead."
            )
        return _PredictionFunction(model, feature_names, "predict_proba")
    # Cas d'un régresseur : prédiction
    return _PredictionFunction(model, feature_names, "predict")


# Fonction d'appel d'essai de la prédiction sur des lignes synthétiques
def _probe(prediction: _PredictionFunction, values: np.ndarray, method: str, labels: Optional[pd.Index] = None) -> None:
    """Call the prediction on a few rows, as SHAP and LIME will, and refuse a model that fails.

    SHAP and LIME call the model on arrays of synthetic rows, without the
    index of ``X``: a model that needs it (forecasting adapters, online
    aggregation, rolling windows) fails there, unless it declares
    ``predict_rowwise``. Such a model is called on two copies of the first
    row, both at ``labels``, as SHAP and LIME will call it on many variants
    of each explained row.

    Args:
        prediction: Prediction function of the explained model.
        values: A few rows, as a float array.
        method: ``'SHAP'`` or ``'LIME'``.
        labels: Index of the first explained row, read by a model explained
            row by row; its call is skipped when None or empty.

    Raises:
        ValueError: If the call fails, with the original error chained and
            the importance to use instead.

    Examples:
        >>> import numpy as np
        >>> from sklearn.linear_model import Ridge
        >>> prediction = _PredictionFunction(Ridge().fit(np.eye(2), [0.0, 1.0]), ['x0', 'x1'], 'predict')
        >>> _probe(prediction, np.eye(2)[:1], 'SHAP')
    """
    # Cas d'un modèle ligne à ligne : deux copies d'une ligne aux étiquettes de la ligne expliquée
    if prediction.rowwise:
        # Cas sans ligne expliquée : aucun appel possible
        if labels is None or len(labels) == 0:
            return
        # Appel sur deux copies de la première ligne, aux étiquettes de la première ligne expliquée
        try:
            with _explained_row(labels[:1]):
                output = prediction.raw(np.repeat(values[:1], 2, axis=0))
        # Cas d'un échec du modèle ou de l'un de ses experts
        except Exception as error:
            raise ValueError(
                f"{method} calls {ROWWISE_METHOD} of {_describe(prediction.model)} on synthetic rows placed at "
                f"the labels of the explained row, and it fails on them ({type(error).__name__}: {error}). "
                "Use the 'permutation' global importance, which keeps the index of X."
            ) from error
    else:
        # Appel du modèle sur les lignes, sans index de dates
        try:
            output = prediction.raw(values)
        # Cas d'un échec : modèle dépendant de l'index de X
        except Exception as error:
            raise ValueError(
                f"{method} calls the prediction of {_describe(prediction.model)} on arrays of synthetic rows, "
                f"without the index of X, and this prediction fails on them ({type(error).__name__}: {error}). "
                f"A model predicting each row from its own features and labels (entity, date) is explained "
                f"row by row when it declares {ROWWISE_METHOD}; a prediction that depends on the history or on "
                "other rows is not. Use the 'permutation' global importance, which keeps the index of X."
            ) from error
    # Contrôle de la forme de la sortie
    prediction.shape_output(output)


# Fonction de conversion d'un état aléatoire en graine entière
def _seed_from(random_state: Any) -> Optional[int]:
    """Return an integer seed drawn from ``random_state``, or None.

    Args:
        random_state: None, an integer, a ``numpy.random.RandomState`` or a
            ``numpy.random.Generator`` (one draw is taken from a generator).

    Returns:
        None for None, the integer itself, or a drawn integer.

    Raises:
        ValueError: If ``random_state`` is of another type.

    Examples:
        >>> _seed_from(3), _seed_from(None)
        (3, None)
        >>> import numpy as np
        >>> _seed_from(np.random.RandomState(0)) == _seed_from(np.random.RandomState(0))
        True
    """
    # Cas de l'absence de graine
    if random_state is None:
        return None
    # Cas d'un entier, booléens exclus
    if isinstance(random_state, Integral) and not isinstance(random_state, bool):
        return int(random_state)
    # Borne supérieure exclue des tirages, comme sklearn
    upper = np.iinfo(np.int32).max + 1
    # Cas d'un RandomState ou d'un Generator : un tirage
    if isinstance(random_state, np.random.RandomState):
        return int(random_state.randint(upper))
    # Cas d'un Generator : un tirage
    if isinstance(random_state, np.random.Generator):
        return int(random_state.integers(upper))
    # Refus de tout autre type
    raise ValueError(f"random_state must be None, an integer or a numpy random generator, got {random_state!r}")


# Gestionnaire de contexte d'ensemencement temporaire du générateur global de numpy
@contextmanager
def _global_seed(seed: Optional[int]) -> Iterator[None]:
    """Seed numpy's global generator inside the block, and restore its state after.

    The permutation explainer of SHAP draws from numpy's global generator.
    Seeding it before each call makes the values reproducible; restoring it
    leaves the caller's random draws unchanged. Not safe across threads.
    With ``seed=None`` the generator is left alone.

    Args:
        seed: Integer seed, or None.

    Examples:
        >>> import numpy as np
        >>> state = np.random.get_state()[1][:3].tolist()
        >>> with _global_seed(0):
        ...     first = np.random.rand()
        >>> np.random.get_state()[1][:3].tolist() == state
        True
    """
    # Cas sans graine : générateur global inchangé
    if seed is None:
        yield
        return
    # Sauvegarde de l'état, ensemencement, puis restauration en sortie
    state = np.random.get_state()
    np.random.seed(seed)
    try:
        yield
    finally:
        np.random.set_state(state)


# Classes expliquées d'un classifieur
class _ClassSelection(NamedTuple):
    """Classes explained for a classifier.

    Attributes:
        rows: Position in ``classes_`` of the class explained for each row,
            or None for a list of classes.
        blocks: Positions of the listed classes, or None.
        labels: Labels of the listed classes, or None.
    """

    # Position de la classe expliquée de chaque ligne
    rows: Optional[np.ndarray]
    # Positions des classes listées
    blocks: Optional[np.ndarray]
    # Étiquettes des classes listées
    labels: Optional[List[Any]]


# Fonction de résolution des classes expliquées
def _class_selection(model: Any, X: pd.DataFrame, classes: Any) -> Optional[_ClassSelection]:
    """Resolve the classes explained for each row of ``X``.

    Args:
        model: Fitted explained model, which receives ``X``.
        X: Rows to explain.
        classes: None for the predicted class of each row (one call of
            ``predict``), a label for that class, or a list of labels for a
            block of columns per class.

    Returns:
        None for a regressor, the selection otherwise.

    Raises:
        ValueError: If ``classes`` is given for a regressor, names an unknown
            class or a class twice, or if a predicted label is not in
            ``classes_``.

    Examples:
        >>> import pandas as pd
        >>> from sklearn.linear_model import LogisticRegression
        >>> X = pd.DataFrame({'a': [-1.0, 1.0]})
        >>> model = LogisticRegression().fit(X, ['down', 'up'])
        >>> _class_selection(model, X, None).rows.tolist()
        [0, 1]
        >>> _class_selection(model, X, ['up']).labels
        ['up']
    """
    # Cas d'un régresseur : aucune classe
    if not _is_classifier(model):
        if classes is not None:
            raise ValueError("classes is only for a classifier")
        return None
    # Étiquettes des classes, dans l'ordre des probabilités
    labels = pd.Index(model.classes_)
    # Cas de la classe prédite de chaque ligne
    if classes is None:
        # Classe prédite de chaque ligne, en position dans classes_
        predicted = model.predict(_model_input(model, X))
        positions = labels.get_indexer(np.asarray(predicted))
        # Refus d'une classe prédite absente de classes_
        if (positions < 0).any():
            raise ValueError(f"The predicted labels are not all in classes_ {labels.tolist()}")
        return _ClassSelection(positions.astype(np.intp), None, None)
    # Cas d'une liste de classes : un bloc de colonnes par classe
    if isinstance(classes, (list, tuple, np.ndarray, pd.Index)):
        # Classes demandées, sans doublon ni inconnue
        requested = list(classes)
        # Refus d'une classe listée deux fois
        if len(set(requested)) != len(requested):
            raise ValueError(f"A class is listed twice in classes={requested}")
        # Position de chaque classe demandée
        positions = labels.get_indexer(requested)
        if (positions < 0).any():
            raise ValueError(f"Unknown classes in {requested}; the classes are {labels.tolist()}")
        return _ClassSelection(None, positions.astype(np.intp), requested)
    # Cas d'une étiquette : même classe pour toutes les lignes
    position = labels.get_indexer([classes])[0]
    # Refus d'une classe inconnue
    if position < 0:
        raise ValueError(f"Unknown class {classes!r}; the classes are {labels.tolist()}")
    return _ClassSelection(np.full(len(X), position, dtype=np.intp), None, None)


# Fonction de sélection des classes expliquées dans des valeurs locales
def _select_classes(values: np.ndarray, selection: Optional[_ClassSelection]) -> np.ndarray:
    """Keep the explained classes of local values.

    Args:
        values: Array ``(n, f)`` for a regressor, ``(n, f, k)`` for a classifier.
        selection: Classes explained, None for a regressor.

    Returns:
        ``(n, f)`` for a class per row, ``(n, m, f)`` for ``m`` listed classes.

    Examples:
        >>> import numpy as np
        >>> values = np.arange(8.0).reshape(2, 2, 2)
        >>> _select_classes(values, _ClassSelection(np.array([0, 1]), None, None)).tolist()
        [[0.0, 2.0], [5.0, 7.0]]
    """
    # Cas d'un régresseur : valeurs inchangées
    if selection is None:
        return values
    # Cas d'une classe par ligne
    if selection.rows is not None:
        return values[np.arange(values.shape[0]), :, selection.rows]
    # Cas des classes listées : axe des classes avant celui des variables
    return np.moveaxis(values[:, :, selection.blocks], 2, 1)


# Fonction de construction de l'index des variables
def _feature_index(feature_names: Sequence[str]) -> pd.Index:
    """Return the names as an index of dtype ``str`` named ``'feature'``."""
    return pd.Index([str(name) for name in feature_names], dtype="str", name=FEATURE_AXIS)


# Fonction de construction du résultat d'une importance globale
def _global_frame(columns: Dict[str, Any], feature_names: Sequence[str]) -> pd.DataFrame:
    """Return the global importances as a ``DataFrame`` indexed by the features.

    Args:
        columns: Dictionary column name -> one value per feature.
        feature_names: Names of the features.

    Returns:
        ``DataFrame`` of float64, index named ``'feature'``.

    Examples:
        >>> _global_frame({'native': [0.75, 0.25]}, ['a', 'b'])
                 native
        feature
        a          0.75
        b          0.25
    """
    return pd.DataFrame(
        {name: np.asarray(values, dtype="float64") for name, values in columns.items()},
        index=_feature_index(feature_names),
    )


# Fonction de construction du résultat d'une importance locale
def _local_frame(
    values: np.ndarray,
    index: pd.Index,
    feature_names: Sequence[str],
    labels: Optional[Sequence[Any]] = None,
) -> pd.DataFrame:
    """Return local contributions as a ``DataFrame`` indexed like the explained rows.

    Args:
        values: Array ``(n, f)``, or ``(n, m, f)`` with ``labels``.
        index: Index of the explained rows.
        feature_names: Names of the features.
        labels: Labels of the ``m`` classes of a block layout, or None.

    Returns:
        ``DataFrame`` of float64: columns named ``'feature'``, or a
        ``(class, feature)`` ``MultiIndex`` with ``labels``.

    Examples:
        >>> import numpy as np
        >>> import pandas as pd
        >>> frame = _local_frame(np.zeros((1, 2, 1)), pd.RangeIndex(1), ['a'], ['down', 'up'])
        >>> frame.columns.tolist()
        [('down', 'a'), ('up', 'a')]
    """
    # Index des variables
    features = _feature_index(feature_names)
    # Cas d'une colonne par variable
    if labels is None:
        return pd.DataFrame(np.asarray(values, dtype="float64"), index=index, columns=features)
    # Cas d'un bloc de colonnes par classe, dans l'ordre des classes listées
    columns = pd.MultiIndex.from_product([pd.Index(list(labels), name=CLASS_AXIS), features])
    flat = np.asarray(values, dtype="float64").reshape(values.shape[0], -1)
    return pd.DataFrame(flat, index=index, columns=columns)


# Fonction des paramètres acceptés par une méthode appelable
def _accepted(function: Any, candidates: Dict[str, Any]) -> Dict[str, Any]:
    """Keep the candidates that ``function`` accepts by name.

    Args:
        function: Callable.
        candidates: Dictionary parameter -> value.

    Returns:
        All the candidates when ``function`` takes ``**kwargs``, the named
        ones otherwise.

    Examples:
        >>> def explain(X, silent=False):
        ...     return X
        >>> _accepted(explain, {'silent': True, 'max_evals': 10})
        {'silent': True}
    """
    # Paramètres de la signature
    parameters = inspect.signature(function).parameters
    # Cas d'une fonction à paramètres nommés libres
    if any(parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in parameters.values()):
        return dict(candidates)
    return {name: value for name, value in candidates.items() if name in parameters}


# Représentation commune des calculateurs : classe et paramètres du constructeur
class _CalculatorRepr:
    """Representation of a calculator by its class and the parameters of its constructor."""

    # Représentation textuelle
    def __repr__(self) -> str:
        """Return ``Class(param=value, ...)`` for the parameters that differ from their default."""
        # Paramètres nommés du constructeur, sans self
        parameters = [
            parameter
            for name, parameter in inspect.signature(type(self).__init__).parameters.items()
            if name != "self" and parameter.kind is not inspect.Parameter.VAR_KEYWORD
        ]
        # Textes « nom=valeur » des paramètres différents de leur valeur par défaut
        shown = []
        # Parcours des paramètres : texte de ceux qui changent
        for parameter in parameters:
            # Valeur du paramètre sur l'instance
            value = getattr(self, parameter.name, parameter.default)
            # Cas d'une valeur par défaut : omise
            if value is parameter.default or (np.isscalar(value) and value == parameter.default):
                continue
            # Paramètre modifié : affiché
            shown.append(f"{parameter.name}={value!r}")
        return f"{type(self).__name__}({', '.join(shown)})"


# Classe de base des calculateurs SHAP : explainer et shap.Explanation
class _SHAPCalculatorBase(_CalculatorRepr):
    """Builder of the SHAP explainers and of their ``shap.Explanation``.

    The model is called through a picklable prediction function on float
    arrays (``predict`` for a regressor, ``predict_proba`` for a classifier),
    with an independent masker holding every background row. ``'tree'`` and
    ``'linear'`` give shap the estimator itself: they need a single fitted
    estimator, and explain its margins for a classifier when shap reads them
    so (a boosted classifier, a logistic regression). A regressor declaring
    ``predict_rowwise`` is explained one row at a time, its synthetic rows
    placed at the labels of the explained row, the seed set again for each
    row so that a row does not depend on the others; its base value then
    varies from row to row.

    Args:
        algorithm: Algorithm of ``shap.Explainer``: ``'auto'`` (exact up to
            ten features, permutation beyond), ``'exact'``, ``'permutation'``,
            ``'partition'``, ``'tree'`` or ``'linear'``.
        max_evals: Evaluations of the model per row; None leaves shap's
            default, except for the permutation explainer which needs at
            least ``2·f + 1``: ``max(500, 2·f + 1)``.
        random_state: Seed of numpy's global generator before each call of
            the explainer (restored after), or None to leave it alone.
    """

    # Règle de remontée : contributions locales sommées
    aggregation = "local"
    # Algorithmes qui reçoivent l'estimateur lui-même plutôt qu'une fonction de prédiction
    _MODEL_ALGORITHMS = ("tree", "linear")

    # Initialisation : stockage des paramètres
    def __init__(self, algorithm: str = "auto", max_evals: Optional[int] = None, random_state: Any = None) -> None:
        """Store the parameters unchanged."""
        self.algorithm = algorithm
        self.max_evals = max_evals
        self.random_state = random_state

    # Méthode de construction d'un explainer sur des lignes de référence
    def build_explainer(self, model: Any, background: Any, *, feature_names: Optional[Sequence[str]] = None) -> Any:
        """Build the SHAP explainer of ``model`` with ``background`` as reference rows.

        The background is checked (numeric columns, missing values) and the
        prediction is called once on a background row, without the index of
        ``X``, before the explainer is built. A model explained row by row
        (``predict_rowwise``) is tried by :meth:`explain`, at the labels of
        the first explained row.

        Args:
            model: Fitted explained model.
            background: Reference rows, with the explained columns.
            feature_names: Names of the columns.

        Returns:
            A ``shap.Explainer``, reusable for any rows with these columns.

        Raises:
            ImportError: If shap is not installed.
            ValueError: If a column is not numeric, if a value is missing and
                the model does not accept missing values, if the model fails
                without the index of ``X``, or if ``'tree'`` or ``'linear'``
                is asked for a pipeline.
        """
        # Import différé de shap, dépendance optionnelle
        shap = import_optional("shap", "explain-shap")
        # Contrôles des lignes de référence : colonnes numériques, valeurs manquantes
        frame = _as_frame(background, feature_names)
        names = list(frame.columns)
        _check_numeric(frame, "SHAP")
        values = _numeric_values(frame)
        _check_missing(values, names, "SHAP", model)
        # Masqueur indépendant gardant toutes les lignes de référence
        masker = shap.maskers.Independent(values, max_samples=len(values))
        # Cas des algorithmes lisant l'estimateur lui-même
        if self.algorithm in self._MODEL_ALGORITHMS:
            # Estimateur désenveloppé, qui doit être un modèle seul
            estimator = _unfrozen(model)
            # Refus d'un pipeline pour un algorithme qui lit un estimateur
            if isinstance(estimator, Pipeline):
                raise ValueError(
                    f"algorithm={self.algorithm!r} reads a single fitted estimator, and the explained part "
                    f"is a {_describe(estimator)}. Explain the input of the final estimator (step='final')."
                )
            return shap.Explainer(estimator, masker, algorithm=self.algorithm, feature_names=names)
        # Fonction de prédiction, essayée sur une ligne de référence sans index (sauf modèle ligne à ligne)
        prediction = _prediction_function(model, names, "SHAP")
        _probe(prediction, values[:1], "SHAP")
        # Construction sous graine : l'état global du générateur reste celui de l'appelant
        with _global_seed(_seed_from(self.random_state)):
            return shap.Explainer(prediction, masker, algorithm=self.algorithm, feature_names=names)

    # Méthode de calcul de la shap.Explanation de lignes
    def explain(
        self,
        model: Any,
        X: Any,
        *,
        background: Any = None,
        feature_names: Optional[Sequence[str]] = None,
        explainer: Any = None,
    ) -> Any:
        """Compute the ``shap.Explanation`` of the rows of ``X``.

        Args:
            model: Fitted explained model.
            X: Rows to explain.
            background: Reference rows, needed when ``explainer`` is None.
            feature_names: Names of the columns.
            explainer: Explainer to reuse, used as given (no trial call).

        Returns:
            ``shap.Explanation``: ``values`` ``(n, f)`` for a regressor,
            ``(n, f, k)`` for a classifier (``output_names`` = ``classes_``),
            ``base_values`` ``(n,)`` or ``(n, k)``, ``data`` the float values
            of ``X``, ``feature_names``.

        Raises:
            ImportError: If shap is not installed.
            ValueError: If the data or the model cannot be explained (see
                :meth:`build_explainer`), if neither ``background`` nor
                ``explainer`` is given, or if the explainer gives values for
                another number of features.
        """
        # Import différé de shap, dépendance optionnelle
        shap = import_optional("shap", "explain-shap")
        # Contrôles des lignes expliquées : colonnes numériques, valeurs manquantes
        frame = _as_frame(X, feature_names)
        names = list(frame.columns)
        _check_numeric(frame, "SHAP")
        values = _numeric_values(frame)
        _check_missing(values, names, "SHAP", model)
        # Explainer : celui donné, ou construit sur les lignes de référence
        if explainer is None:
            # Refus d'un calcul sans lignes de référence ni explainer
            if background is None:
                raise ValueError("SHAP needs background rows: pass background=")
            # Explainer construit sur les lignes de référence
            explainer = self.build_explainer(model, background, feature_names=names)
        # Paramètres de l'appel acceptés par l'explainer
        candidates = {"silent": True}
        if self.max_evals is not None:
            candidates["max_evals"] = self.max_evals
        elif type(explainer).__name__ == "PermutationExplainer":
            candidates["max_evals"] = max(500, 2 * len(names) + 1)
        # Paramètres retenus par la signature de l'explainer
        arguments = _accepted(explainer.__call__, candidates)
        # Graine commune aux appels de l'explainer
        seed = _seed_from(self.random_state)
        # Cas d'un modèle ligne à ligne : essai aux étiquettes de la première ligne, puis une ligne par appel
        if _is_rowwise(model):
            _probe(_prediction_function(model, names, "SHAP"), values[:1], "SHAP", labels=frame.index[:1])
            raw = self._explain_rowwise(explainer, values, frame.index, seed, arguments)
        else:
            # Calcul sous graine, générateur global restauré ensuite
            with _global_seed(seed):
                raw = explainer(values, **arguments)
        # Classes d'un classifieur, noms des sorties
        classes = list(model.classes_) if _is_classifier(model) else None
        return _shap_explanation(shap, raw, values, names, classes)

    # Méthode de calcul ligne par ligne, aux étiquettes de chaque ligne
    @staticmethod
    def _explain_rowwise(
        explainer: Any, values: np.ndarray, index: pd.Index, seed: Optional[int], arguments: Dict[str, Any]
    ) -> "_RawExplanation":
        """Explain each row on its own, its synthetic rows placed at its labels.

        Args:
            explainer: SHAP explainer of the prediction function.
            values: Explained rows, float array ``(n, f)``.
            index: Index of the explained rows.
            seed: Seed of numpy's global generator before each row, or None.
            arguments: Keyword arguments of the explainer call.

        Returns:
            Values ``(n, f)`` and base values ``(n,)`` of the rows, stacked
            in the order of the rows.
        """
        # Valeurs et valeurs de base de chaque ligne, dans l'ordre des lignes
        row_values, row_bases = [], []
        # Parcours des lignes : une explication par ligne, sous la même graine
        for row in range(len(values)):
            with _explained_row(index[[row]]), _global_seed(seed):
                explained = explainer(values[row : row + 1], **arguments)
            # Valeurs (1, f) et valeur de base (1,) de la ligne
            row_values.append(np.asarray(explained.values, dtype="float64"))
            row_bases.append(np.asarray(explained.base_values, dtype="float64").reshape(-1))
        # Cas sans ligne : tableaux vides de la bonne largeur
        if not row_values:
            return _RawExplanation(np.empty((0, values.shape[1])), np.empty(0))
        return _RawExplanation(np.concatenate(row_values), np.concatenate(row_bases))


# Valeurs SHAP brutes assemblées ligne par ligne
class _RawExplanation(NamedTuple):
    """Values and base values of explained rows, read like a ``shap.Explanation``."""

    # Valeurs SHAP, (n, f)
    values: np.ndarray
    # Valeurs de base, (n,)
    base_values: np.ndarray


# Fonction de reconstruction d'une shap.Explanation nommée et de formes stables
def _shap_explanation(shap: Any, raw: Any, data: np.ndarray, feature_names: List[str], classes: Optional[List[Any]]) -> Any:
    """Return a ``shap.Explanation`` with names, classes and broadcast base values.

    A binary classifier explained by a single margin (``'tree'`` on a
    boosted classifier, ``'linear'`` on a logistic regression) gets the
    opposite margin for its first class.

    Args:
        shap: The shap module.
        raw: Explanation returned by the explainer.
        data: Explained rows, float array ``(n, f)``.
        feature_names: Names of the features.
        classes: Labels of the classes of a classifier, or None.

    Returns:
        The rebuilt ``shap.Explanation``.

    Raises:
        ValueError: If the values do not have one column per feature, or a
            single output for a classifier with more than two classes.
    """
    # Valeurs et valeurs de base en flottants
    values = np.asarray(raw.values, dtype="float64")
    base = np.asarray(raw.base_values, dtype="float64")
    # Refus de valeurs d'une autre largeur que les variables expliquées
    if values.ndim < 2 or values.shape[1] != len(feature_names):
        raise ValueError(
            f"The explainer gives values for {values.shape[1] if values.ndim > 1 else 0} features, "
            f"and {len(feature_names)} are explained"
        )
    # Cas d'une marge unique d'un classifieur binaire : marge opposée pour la première classe
    if classes is not None and values.ndim == 2:
        # Refus d'une marge unique pour un nombre de classes différent de deux
        if len(classes) != 2:
            raise ValueError(f"The explainer gives a single output for {len(classes)} classes")
        # Valeur de base de chaque ligne
        base = np.broadcast_to(base.reshape(-1) if base.ndim else base, (values.shape[0],))
        # Marge opposée pour la première classe, marge pour la seconde
        values = np.stack([-values, values], axis=-1)
        base = np.stack([-base, base], axis=-1)
    # Valeurs de base diffusées sur les lignes : (n,) ou (n, k)
    base = np.array(np.broadcast_to(base, (values.shape[0],) + values.shape[2:]), dtype="float64")
    # Explication aux valeurs, valeurs de base, données et noms des variables
    return shap.Explanation(
        values=values,
        base_values=base,
        data=data,
        feature_names=list(feature_names),
        output_names=classes,
    )
