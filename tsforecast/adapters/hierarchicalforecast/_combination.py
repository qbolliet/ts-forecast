"""Combination of the base forecast columns of ``HierarchicalForecastAdapter`` into one forecast.

``resolve_combination`` validates the ``model_combination`` parameter (None, ``'mean'``,
a ``{level: column}`` mapping, or a scikit-learn regressor) into a ``CombinationSpec``;
``fit_combination`` fits a clone of the regressor on the training rows and computes the
combined forecast of these rows, out of sample of the combiner when it can
(``FittedCombination``); ``combine`` combines the base forecasts of any rows.
"""
# Importation des modules
# Modules de base
import copy
from collections.abc import Hashable, Mapping
from dataclasses import dataclass
from typing import Any, Optional, Sequence

# Modules de manipulation de données
import numpy as np
import pandas as pd
from sklearn.base import clone

# tsforecast
from tsforecast.adapters._base import _preview

# Nom de la prévision de base combinée dans les sorties de reconcile et diagnose
COMBINED_NAME = "combined"
# Formes de combinaison : aucune (une seule colonne), moyenne, une colonne par niveau, régresseur
NO_COMBINATION = "none"
MEAN_COMBINATION = "mean"
LEVEL_COMBINATION = "levels"
REGRESSOR_COMBINATION = "regressor"
# Formes admises du paramètre, pour les messages d'erreur
_ACCEPTED_FORMS = "None, 'mean', a {level: column} mapping or a regressor"


# Fonction de reconnaissance d'un régresseur
def is_regressor_like(value: Any) -> bool:
    """Whether ``value`` is an estimator instance with ``fit`` and ``predict`` methods.

    Args:
        value: Value of ``model_combination``.

    Returns:
        True for an estimator instance; False for a column name, a mapping or a class.

    Examples:
        >>> from sklearn.linear_model import LinearRegression
        >>> is_regressor_like(LinearRegression()), is_regressor_like('m1'), is_regressor_like(LinearRegression)
        (True, False, False)
    """
    # Chaînes, dictionnaires et classes ne sont jamais des régresseurs
    if isinstance(value, (str, bytes, Mapping, type)):
        return False
    # Méthodes d'ajustement et de prévision appelables
    return callable(getattr(value, "fit", None)) and callable(getattr(value, "predict", None))


# Fonction de reconnaissance d'un agrégateur en ligne en mode passthrough
def _is_online_passthrough(regressor: Any) -> bool:
    """Whether ``regressor`` is an ``OnlineAggregator`` whose columns of ``X`` are the expert forecasts.

    Args:
        regressor: Regressor of the combination (fitted or not).

    Returns:
        True for ``OnlineAggregator('passthrough', ...)``.
    """
    # Import différé : tsforecast.ensemble importe tsforecast.adapters, qui importe ce module
    from tsforecast.ensemble.online import PASSTHROUGH, OnlineAggregator

    return isinstance(regressor, OnlineAggregator) and isinstance(regressor.experts, str) and (
        regressor.experts == PASSTHROUGH
    )


# Classe de description d'une combinaison validée, avant ajustement
@dataclass(frozen=True, eq=False)
class CombinationSpec:
    """Validated ``model_combination``, before any fit.

    Attributes:
        kind: ``'none'`` (a single base column), ``'mean'`` (row-wise mean of
            the base columns), ``'levels'`` (one base column per level of the
            hierarchy) or ``'regressor'`` (a regressor common to every node).
        columns: For ``'levels'``: position in the base columns of the column
            of each level; None otherwise.
        regressor: For ``'regressor'``: the unfitted regressor; None otherwise.
    """

    # Forme de la combinaison
    kind: str
    # Position de la colonne de chaque niveau (forme 'levels')
    columns: Optional[np.ndarray] = None
    # Régresseur non ajusté (forme 'regressor')
    regressor: Any = None

    # Indicatrice de prévisions combinées hors échantillon sur les lignes d'entraînement
    @property
    def out_of_sample(self) -> bool:
        """Whether the combined forecasts of the training rows are out of sample of the combiner.

        True without regressor (the combination of out-of-sample base forecasts
        reads no target), and for an ``OnlineAggregator`` in passthrough mode,
        whose weights before each date only read earlier targets.
        """
        return self.kind != REGRESSOR_COMBINATION or _is_online_passthrough(self.regressor)


# Classe d'une combinaison ajustée
@dataclass(frozen=True, eq=False)
class FittedCombination:
    """Combination fitted on the training rows.

    Attributes:
        spec: Validated combination.
        regressor: Fitted clone of the regressor of ``spec``, None without one.
        training_values: Combined forecast of each training row; for a
            regressor, out of sample of it when ``spec.out_of_sample``, NaN
            otherwise (and on rows without the data it needs); None without
            combination.
    """

    # Combinaison validée
    spec: CombinationSpec
    # Clone ajusté du régresseur (forme 'regressor')
    regressor: Any = None
    # Prévision combinée de chaque ligne d'entraînement (None sans combinaison)
    training_values: Optional[np.ndarray] = None


# Fonction de résolution de la combinaison des modèles de base
def resolve_combination(
    model_combination: Any, level_names: Sequence[str], base: Sequence[Hashable]
) -> CombinationSpec:
    """Validate ``model_combination`` against the levels of the hierarchy and the base columns.

    Args:
        model_combination: None (a single base column), ``'mean'``, a mapping
            level -> base column covering every level, or a regressor fitted on
            the base columns and common to every node.
        level_names: Names of the levels of the hierarchy, most aggregated first.
        base: Base forecast columns.

    Returns:
        The validated combination.

    Raises:
        ValueError: If several base columns are given without combination, if
            a base column is named like the combined forecast, or if the
            combination is not a valid form or mapping of the levels.

    Examples:
        >>> from sklearn.linear_model import LinearRegression
        >>> resolve_combination({'top': 'm2', 'bottom': 'm1'}, ['top', 'bottom'], ['m1', 'm2']).columns.tolist()
        [1, 0]
        >>> resolve_combination(LinearRegression(), ['top', 'bottom'], ['m1', 'm2']).kind
        'regressor'
    """
    # Cas sans combinaison : une seule prévision de base admise
    if model_combination is None:
        if len(base) != 1:
            raise ValueError(
                f"X has {len(base)} base forecast columns {_preview(base)}: combine them with "
                "model_combination ('mean', {level: column} or a regressor) or select one with forecast_columns"
            )
        return CombinationSpec(kind=NO_COMBINATION)
    # Vérification que le nom de la prévision combinée reste disponible
    if COMBINED_NAME in base:
        raise ValueError(
            f"A base forecast column is named {COMBINED_NAME!r}, the name of the combined forecast: rename it"
        )
    # Cas d'un régresseur, commun à tous les nœuds
    if is_regressor_like(model_combination):
        return CombinationSpec(kind=REGRESSOR_COMBINATION, regressor=model_combination)
    # Cas d'une combinaison désignée par son nom : la moyenne
    if isinstance(model_combination, str):
        if model_combination != MEAN_COMBINATION:
            raise ValueError(f"model_combination must be {_ACCEPTED_FORMS}, got {model_combination!r}")
        return CombinationSpec(kind=MEAN_COMBINATION)
    # Vérification que la dernière forme admise est un dictionnaire niveau -> colonne
    if not isinstance(model_combination, Mapping):
        raise ValueError(f"model_combination must be {_ACCEPTED_FORMS}, got {model_combination!r}")
    # Vérification que chaque niveau de la hiérarchie a une colonne, sans niveau inconnu
    missing = [level for level in level_names if level not in model_combination]
    extra = [level for level in model_combination if level not in level_names]
    if missing or extra:
        raise ValueError(
            f"model_combination must map each level of the hierarchy {list(level_names)} to a column; "
            f"missing levels: {missing}, unknown levels: {extra}"
        )
    # Vérification que les valeurs sont des prévisions de base (un régresseur n'est admis que seul)
    unknown = [value for value in model_combination.values() if is_regressor_like(value) or value not in base]
    if unknown:
        raise ValueError(
            f"model_combination names columns that are no base forecast: {_preview(unknown)} (a regressor "
            "combines every level: pass it alone)"
        )
    # Position de la colonne retenue pour chaque niveau, dans l'ordre des niveaux
    positions = [list(base).index(model_combination[level]) for level in level_names]
    return CombinationSpec(kind=LEVEL_COMBINATION, columns=np.array(positions, dtype=np.intp))


# Fonction de mise en forme des prévisions d'un régresseur
def _flatten_prediction(values: Any, n_rows: int) -> np.ndarray:
    """Return the predictions of a regressor as a float array of shape ``(n_rows,)``.

    Args:
        values: Output of the ``predict`` method of the regressor.
        n_rows: Number of rows predicted.

    Returns:
        One combined forecast per row.

    Raises:
        ValueError: If the output does not hold one value per row.
    """
    # Conversion en tableau de flottants
    array = np.asarray(values, dtype=np.float64)
    # Sortie en colonne unique (n, 1) acceptée et aplatie
    if array.ndim == 2 and array.shape[1] == 1:
        array = array[:, 0]
    # Refus d'une sortie qui n'a pas une valeur par ligne
    if array.shape != (n_rows,):
        raise ValueError(f"The model_combination regressor returned shape {array.shape}, expected ({n_rows},)")
    return array


# Fonction de combinaison sans ajustement : moyenne ou colonne par niveau
def _combine_columns(spec: CombinationSpec, base: np.ndarray, row_level: np.ndarray) -> np.ndarray:
    """Row-wise mean of the base forecasts, or the column of the level of each row.

    Args:
        spec: Validated combination of kind ``'mean'`` or ``'levels'``.
        base: Base forecasts, one row per row and one column per base model.
        row_level: Position of the level of the node of each row.

    Returns:
        The combined forecast of each row.
    """
    # Moyenne ligne à ligne, ou colonne du niveau de chaque ligne
    if spec.kind == MEAN_COMBINATION:
        return base.mean(axis=1)
    return base[np.arange(len(base)), spec.columns[row_level]]


# Fonction d'ajustement de la combinaison sur les lignes d'entraînement
def fit_combination(
    spec: CombinationSpec, X_base: pd.DataFrame, target: np.ndarray, row_level: np.ndarray
) -> FittedCombination:
    """Fit a clone of the regressor and compute the combined forecast of the training rows.

    The regressor is fitted on the base forecast columns of the training rows
    whose target and base forecasts are all finite, the index kept intact (an
    ``OnlineAggregator`` with ``pooling='per_entity'`` then learns one set of
    weights per node). The combined forecast of a training row is out of
    sample of the combiner for an ``OnlineAggregator`` in passthrough mode: the
    forecasts of the experts weighted by the weights it held before the date of
    the row (``weights_history_``). Any other regressor leaves NaN, since a
    forecast fitted on its own target understates the errors.

    Args:
        spec: Validated combination.
        X_base: Base forecast columns of the training rows, indexed like ``X``.
        target: Target of each training row (NaN for a row without target).
        row_level: Position of the level of the node of each training row.

    Returns:
        The fitted combination.

    Raises:
        ValueError: If the regressor has no training row with a finite target
            and finite base forecasts.

    Examples:
        >>> import pandas as pd
        >>> from tsforecast.ensemble import OnlineAggregator
        >>> dates = pd.date_range('2024-01-01', periods=3, freq='MS', name='date')
        >>> X = pd.DataFrame({'m1': [1.0, 2.0, 3.0], 'm2': [3.0, 4.0, 5.0]}, index=dates)
        >>> resolved = resolve_combination(OnlineAggregator('passthrough', aggregation='MLpol'), ['all'], ['m1', 'm2'])
        >>> fitted = fit_combination(resolved, X, np.array([1.0, 2.0, 3.0]), np.zeros(3, dtype=np.intp))
        >>> fitted.training_values.tolist()  # uniform weights on the first date, then all on m1
        [2.0, 2.0, 3.0]
    """
    # Cas sans combinaison : aucune valeur à combiner
    if spec.kind == NO_COMBINATION:
        return FittedCombination(spec=spec)
    # Matrice des prévisions de base (lignes × colonnes)
    base = X_base.to_numpy(dtype=np.float64)
    # Moyenne ou colonne par niveau : aucun ajustement
    if spec.kind != REGRESSOR_COMBINATION:
        return FittedCombination(spec=spec, training_values=_combine_columns(spec, base, row_level))
    # Lignes d'ajustement : cible et prévisions de base toutes finies
    rows = np.flatnonzero(np.isfinite(target) & np.isfinite(base).all(axis=1))
    if not rows.size:
        raise ValueError("The model_combination regressor has no training row with a finite target and finite "
                         "base forecasts")
    # Ajustement d'une copie (clone sklearn, copie profonde sinon) sur les lignes retenues, index intact
    X_fit = X_base.iloc[rows]
    copied = clone(spec.regressor) if hasattr(spec.regressor, "get_params") else copy.deepcopy(spec.regressor)
    model = copied.fit(X_fit, pd.Series(target[rows], index=X_fit.index))
    # Prévision combinée des lignes d'entraînement, NaN faute de prévision hors échantillon
    values = np.full(len(X_base), np.nan)
    # Agrégateur en ligne passthrough : poids d'avant la date de chaque ligne, lus dans son historique
    if _is_online_passthrough(model):
        # Poids de chaque ligne ajustée, alignés sur ses lignes (colonnes dans l'ordre des prévisions de base)
        history = model.weights_history_.reindex(X_fit.index).to_numpy(dtype=np.float64)
        values[rows] = (base[rows] * history).sum(axis=1)
    return FittedCombination(spec=spec, regressor=model, training_values=values)


# Fonction de combinaison des prévisions de base de lignes quelconques
def combine(fitted: FittedCombination, X_base: pd.DataFrame, row_level: np.ndarray) -> Optional[np.ndarray]:
    """Combine the base forecasts of rows with the fitted combination.

    Args:
        fitted: Fitted combination.
        X_base: Base forecast columns of the rows, indexed like ``X``.
        row_level: Position of the level of the node of each row.

    Returns:
        The combined forecast of each row, or None without combination.

    Raises:
        ValueError: If the regressor returns a wrong shape.

    Examples:
        >>> import pandas as pd
        >>> dates = pd.date_range('2024-01-01', periods=2, freq='MS', name='date')
        >>> X = pd.DataFrame({'m1': [1.0, 2.0], 'm2': [3.0, 4.0]}, index=dates)
        >>> resolved = resolve_combination({'top': 'm2', 'bottom': 'm1'}, ['top', 'bottom'], ['m1', 'm2'])
        >>> combine(FittedCombination(resolved), X, np.array([0, 1])).tolist()
        [3.0, 2.0]
    """
    # Cas sans combinaison
    spec = fitted.spec
    if spec.kind == NO_COMBINATION:
        return None
    # Régresseur : prévision de toutes les lignes, index intact
    if spec.kind == REGRESSOR_COMBINATION:
        return _flatten_prediction(fitted.regressor.predict(X_base), len(X_base))
    # Moyenne ou colonne par niveau
    return _combine_columns(spec, X_base.to_numpy(dtype=np.float64), row_level)
