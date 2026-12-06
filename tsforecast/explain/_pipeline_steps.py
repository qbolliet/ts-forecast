"""Levels of a fitted pipeline and exact lineage of its features, for the explanations.

``_PipelineLevels`` names the levels of a fitted model (the columns of ``X``, the outputs of each
step before the final estimator), gives the model explained at each level, transforms ``X`` once
through chained slices into labelled frames, and gives the parent column of each feature in an
earlier level. The parents are exact or refused: ``ColumnTransformer``, ``OneHotEncoder``,
column-wise transformers, selectors and imputers are read from their fitted attributes, other
transformers need a lineage given by the caller. The ``_aggregate_*`` functions sum importances
over the children of each parent.
"""
# Importation des modules
# Modules standards
from typing import Any, Dict, List, Mapping, Optional, Sequence

# Modules de data science
import numpy as np
import pandas as pd
import scipy.sparse as sp

# Sklearn
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import SelectorMixin
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    Binarizer,
    FunctionTransformer,
    KBinsDiscretizer,
    MaxAbsScaler,
    MinMaxScaler,
    OneHotEncoder,
    OrdinalEncoder,
    PowerTransformer,
    QuantileTransformer,
    RobustScaler,
    SplineTransformer,
    StandardScaler,
    TargetEncoder,
)

# Modules du package
from tsforecast.xy import DropNaNTarget, MaskUnpublishedTarget, RollingAggregator

from .importance.utils import _unfrozen

# Niveau des colonnes de X
ORIGINAL_LEVEL = "original"
# Niveau de l'entrée de l'estimateur final
FINAL_LEVEL = "final"
# Transformateurs colonne à colonne : chaque sortie est la transformée de l'entrée de même position
_IDENTITY_TRANSFORMERS = (
    StandardScaler,
    MinMaxScaler,
    MaxAbsScaler,
    RobustScaler,
    QuantileTransformer,
    PowerTransformer,
    Binarizer,
    OrdinalEncoder,
    DropNaNTarget,
    MaskUnpublishedTarget,
)
# Transformateurs produisant un bloc de sorties consécutives par entrée
_BLOCK_TRANSFORMERS = (SplineTransformer, TargetEncoder)
# Modules sklearn dont les transformateurs combinent leurs entrées
_MIXING_MODULES = (
    "sklearn.decomposition",
    "sklearn.cross_decomposition",
    "sklearn.random_projection",
    "sklearn.kernel_approximation",
    "sklearn.manifold",
)
# Transformateurs combinant leurs entrées hors de ces modules
_MIXING_NAMES = ("PolynomialFeatures", "Normalizer", "KNNImputer", "IterativeImputer")


# Exception interne : transformateur sans filiation exacte connue
class _NoLineage(Exception):
    """Raised by :func:`_transformer_parents` for a transformer without known exact lineage."""

    # Initialisation : transformateur en cause
    def __init__(self, transformer: Any) -> None:
        """Store the transformer."""
        super().__init__(type(transformer).__name__)
        self.transformer = transformer


# Fonction de détection d'un transformateur qui combine ses entrées
def _mixes_columns(transformer: Any) -> bool:
    """Return True for a transformer known to combine its input columns (PCA, polynomials...).

    Examples:
        >>> from sklearn.decomposition import PCA
        >>> from sklearn.preprocessing import StandardScaler
        >>> _mixes_columns(PCA()), _mixes_columns(StandardScaler())
        (True, False)
    """
    return type(transformer).__module__.startswith(_MIXING_MODULES) or type(transformer).__name__ in _MIXING_NAMES


# Fonction des positions des colonnes mères des sorties d'un transformateur entraîné
def _transformer_parents(transformer: Any, n_inputs: int) -> np.ndarray:
    """Return the position of the input column of each output of a fitted transformer.

    Args:
        transformer: Fitted transformer, ``'passthrough'`` or None.
        n_inputs: Number of input columns.

    Returns:
        Integer array, one input position per output, in the order of the outputs.

    Raises:
        _NoLineage: If the transformer, or one it contains, has no known
            exact lineage.

    Examples:
        >>> import pandas as pd
        >>> from sklearn.preprocessing import OneHotEncoder
        >>> X = pd.DataFrame({'a': ['u', 'v', 'u'], 'b': ['p', 'p', 'q']})
        >>> _transformer_parents(OneHotEncoder(drop='first').fit(X), 2).tolist()
        [0, 1]
        >>> _transformer_parents('passthrough', 3).tolist()
        [0, 1, 2]
    """
    # Transformateur désenveloppé
    transformer = _unfrozen(transformer)
    # Cas d'une étape vide ou transparente
    if transformer is None or (isinstance(transformer, str) and transformer == "passthrough"):
        return np.arange(n_inputs)
    # Cas d'un pipeline imbriqué : composition des filiations de ses étapes
    if isinstance(transformer, Pipeline):
        # Colonne d'entrée du pipeline de chaque sortie de la dernière étape parcourue
        parents = np.arange(n_inputs)
        # Parcours des étapes : la filiation de chacune se compose à celle des précédentes
        for _, step in transformer.steps:
            parents = parents[_transformer_parents(step, len(parents))]
        return parents
    # Cas d'un ColumnTransformer : filiation de chaque transformateur sur ses colonnes résolues au fit
    if isinstance(transformer, ColumnTransformer):
        return _column_transformer_parents(transformer)
    # Cas d'un encodage one-hot : une sortie par catégorie gardée de chaque entrée
    if isinstance(transformer, OneHotEncoder):
        return np.repeat(np.arange(n_inputs), _one_hot_counts(transformer))
    # Cas d'une discrétisation : un bloc par entrée en one-hot, identité en ordinal
    if isinstance(transformer, KBinsDiscretizer):
        # Cas d'un encodage ordinal : une sortie par entrée
        if transformer.encode == "ordinal":
            return np.arange(n_inputs)
        # Cas d'un encodage one-hot : un bloc de sorties par entrée, de la taille de son nombre de classes
        return np.repeat(np.arange(n_inputs), np.asarray(transformer.n_bins_, dtype=np.intp))
    # Cas d'un bloc de sorties consécutives par entrée (splines, encodage cible multiclasse)
    if isinstance(transformer, _BLOCK_TRANSFORMERS):
        # Nombre de sorties, à répartir également entre les entrées
        n_outputs = len(transformer.get_feature_names_out())
        # Cas d'un nombre de sorties qui ne se répartit pas entre les entrées
        if n_inputs == 0 or n_outputs % n_inputs:
            raise _NoLineage(transformer)
        return np.repeat(np.arange(n_inputs), n_outputs // n_inputs)
    # Cas d'un sélecteur : colonnes gardées
    if isinstance(transformer, SelectorMixin):
        return np.flatnonzero(transformer.get_support())
    # Cas des indicatrices de valeurs manquantes : colonnes indiquées
    if isinstance(transformer, MissingIndicator):
        return np.asarray(transformer.features_, dtype=np.intp)
    # Cas d'une imputation simple : colonnes gardées, puis indicatrices
    if isinstance(transformer, SimpleImputer):
        return _simple_imputer_parents(transformer, n_inputs)
    # Cas d'une fonction déclarée colonne à colonne, ou de l'identité
    if isinstance(transformer, FunctionTransformer):
        # Cas d'une fonction déclarée un à un, ou de l'identité
        if transformer.feature_names_out == "one-to-one" or transformer.func is None:
            return np.arange(n_inputs)
        # Cas d'une fonction qui peut mélanger ses entrées
        raise _NoLineage(transformer)
    # Cas d'une agrégation glissante : colonnes agrégées, puis agrégats suffixés
    if isinstance(transformer, RollingAggregator):
        # Noms des colonnes d'entrée, pour retrouver la colonne mère de chaque agrégat
        inputs = [str(name) for name in transformer.feature_names_in_]
        # Position de la colonne mère de chaque agrégat suffixé, aucun sans suffixe
        suffixed = [] if transformer.suffix is None else [inputs.index(str(column)) for column in transformer.aggregations_]
        return np.concatenate([np.arange(n_inputs), np.asarray(suffixed, dtype=np.intp)])
    # Cas d'un transformateur colonne à colonne
    if isinstance(transformer, _IDENTITY_TRANSFORMERS):
        return np.arange(n_inputs)
    # Cas d'un transformateur sans filiation exacte connue
    raise _NoLineage(transformer)


# Fonction du nombre de sorties de chaque entrée d'un encodage one-hot
def _one_hot_counts(encoder: OneHotEncoder) -> np.ndarray:
    """Return the number of outputs of each input of a fitted ``OneHotEncoder``.

    A column gives one output per category, minus the dropped one, the rare
    categories sharing a single output.

    Examples:
        >>> import pandas as pd
        >>> from sklearn.preprocessing import OneHotEncoder
        >>> X = pd.DataFrame({'c': list('uuuvvw')})
        >>> _one_hot_counts(OneHotEncoder(drop='first', min_frequency=2).fit(X)).tolist()
        [2]
    """
    # Catégories de chaque entrée
    counts = np.array([len(categories) for categories in encoder.categories_], dtype=np.intp)
    # Catégorie écartée de chaque entrée, quand il y en a une
    if encoder.drop_idx_ is not None:
        counts -= np.array([position is not None for position in encoder.drop_idx_], dtype=np.intp)
    # Catégories rares regroupées en une sortie, absentes sans regroupement
    infrequent = getattr(encoder, "infrequent_categories_", None)
    # Cas d'un regroupement de catégories rares : elles ne forment qu'une sortie
    if infrequent is not None:
        counts -= np.array([0 if rare is None else len(rare) - 1 for rare in infrequent], dtype=np.intp)
    return counts


# Fonction de filiation d'une imputation simple
def _simple_imputer_parents(imputer: SimpleImputer, n_inputs: int) -> np.ndarray:
    """Return the parents of the outputs of a fitted ``SimpleImputer``.

    The columns without statistic (entirely missing at fit) are dropped,
    unless the strategy is a constant or ``keep_empty_features`` is set; the
    missing indicators follow.

    Examples:
        >>> import numpy as np
        >>> from sklearn.impute import SimpleImputer
        >>> imputer = SimpleImputer(add_indicator=True).fit(np.array([[np.nan, 1.0], [np.nan, np.nan]]))
        >>> _simple_imputer_parents(imputer, 2).tolist()
        [1, 0, 1]
    """
    # Colonnes gardées : toutes, ou celles dont la statistique existe
    if imputer.keep_empty_features or imputer.strategy == "constant":
        kept = np.arange(n_inputs)
    else:
        kept = np.flatnonzero(~pd.isna(pd.Series(imputer.statistics_, dtype=object)).to_numpy())
    # Indicatrices de valeurs manquantes ajoutées après les colonnes imputées
    if imputer.add_indicator:
        return np.concatenate([kept, np.asarray(imputer.indicator_.features_, dtype=np.intp)])
    return kept


# Fonction de filiation d'un ColumnTransformer
def _column_transformer_parents(transformer: ColumnTransformer) -> np.ndarray:
    """Return the parents of the outputs of a fitted ``ColumnTransformer``.

    Each transformer reads the input columns resolved at fit (names, masks,
    slices or callables already applied) and writes the outputs of its slice.

    Examples:
        >>> import pandas as pd
        >>> from sklearn.compose import ColumnTransformer
        >>> from sklearn.preprocessing import OneHotEncoder, StandardScaler
        >>> X = pd.DataFrame({'a': [1.0, 2.0], 'c': ['u', 'v'], 'b': [0.0, 1.0]})
        >>> encode = ColumnTransformer([('num', StandardScaler(), ['a', 'b']), ('cat', OneHotEncoder(), ['c'])])
        >>> _column_transformer_parents(encode.fit(X)).tolist()
        [0, 2, 1, 1]
    """
    # Nombre de sorties : fin de la dernière tranche de sortie
    n_outputs = max((indices.stop for indices in transformer.output_indices_.values()), default=0)
    # Colonne d'entrée de chaque sortie
    parents = np.full(n_outputs, -1, dtype=np.intp)
    # Parcours des transformateurs : filiation sur leurs colonnes, placée dans leur tranche de sortie
    for name, indices in transformer.output_indices_.items():
        # Cas d'un transformateur sans sortie ('drop', reste écarté)
        if indices.stop == indices.start:
            continue
        # Positions des colonnes de X lues par le transformateur, résolues au fit
        inputs = np.asarray(transformer._transformer_to_input_indices[name], dtype=np.intp)
        # Filiation du transformateur sur ses propres colonnes d'entrée
        local = _transformer_parents(transformer.named_transformers_[name], len(inputs))
        # Refus d'une filiation qui ne décrit pas toutes les sorties de la tranche
        if len(local) != indices.stop - indices.start:
            raise _NoLineage(transformer.named_transformers_[name])
        # Placement des colonnes mères dans la tranche de sortie du transformateur
        parents[indices] = inputs[local]
    return parents


# Niveaux d'un modèle entraîné : colonnes de X, puis sorties de chaque étape
class _PipelineLevels:
    """Levels of a fitted model, from the columns of ``X`` to the input of its final estimator.

    A level is a position: -1 for the columns of ``X`` (``'original'``), ``p``
    for the outputs of step ``p`` of a pipeline. ``'final'`` is the input of
    the final estimator, the last step before it; for a model without steps
    it is the columns of ``X``.

    Args:
        model: Fitted estimator or pipeline (``Pipeline``, ``XYPipeline``),
            possibly wrapped in ``FrozenEstimator``.
        input_names: Names of the columns of ``X``.

    Examples:
        >>> import numpy as np
        >>> from sklearn.linear_model import Ridge
        >>> from sklearn.pipeline import make_pipeline
        >>> from sklearn.preprocessing import StandardScaler
        >>> pipeline = make_pipeline(StandardScaler(), Ridge()).fit(np.eye(3), [0.0, 1.0, 2.0])
        >>> levels = _PipelineLevels(pipeline, ['a', 'b', 'c'])
        >>> levels.position('final'), levels.position('original'), type(levels.explained(0)).__name__
        (0, -1, 'Ridge')
    """

    # Initialisation : modèle, pipeline désenveloppé et noms des colonnes de X
    def __init__(self, model: Any, input_names: Sequence[str]) -> None:
        """Store the model and read its steps."""
        self.model = model
        unwrapped = _unfrozen(model)
        # Pipeline désenveloppé, None pour un modèle sans étapes
        self.pipeline = unwrapped if isinstance(unwrapped, Pipeline) else None
        # Noms des étapes, dans l'ordre
        self.step_names = [] if self.pipeline is None else [name for name, _ in self.pipeline.steps]
        # Dictionnaire position -> noms des colonnes du niveau, rempli au premier besoin
        self._names: Dict[int, List[str]] = {-1: [str(name) for name in input_names]}

    # Position du niveau de l'entrée de l'estimateur final
    @property
    def final_position(self) -> int:
        """Position of ``'final'``: the step before the final estimator, -1 without such a step."""
        return len(self.step_names) - 2 if len(self.step_names) >= 2 else -1

    # Méthode de résolution d'un niveau en position
    def position(self, level: Any) -> int:
        """Return the position of ``level``.

        Args:
            level: ``'original'``, ``'final'`` or the name of a step before
                the final estimator.

        Returns:
            -1 for the columns of ``X``, the position of the step otherwise.

        Raises:
            TypeError: If ``level`` is not a string.
            ValueError: If ``level`` is a step of a model without steps, an
                unknown step, the final estimator, or a reserved name that is
                also the name of a step.
        """
        # Refus d'un niveau qui n'est pas une chaîne
        if not isinstance(level, str):
            raise TypeError(f"A step must be 'final', 'original' or the name of a step, got {level!r}")
        # Refus d'un nom réservé porté aussi par une étape
        if level in (ORIGINAL_LEVEL, FINAL_LEVEL) and level in self.step_names:
            raise ValueError(
                f"The pipeline has a step named {level!r}, which also names a level of the explanations: "
                "rename the step"
            )
        # Cas des niveaux réservés
        if level == ORIGINAL_LEVEL:
            return -1
        if level == FINAL_LEVEL:
            return self.final_position
        # Cas d'un modèle sans étapes
        if self.pipeline is None:
            raise ValueError(
                f"Step {level!r} requested, but {type(_unfrozen(self.model)).__name__} has no steps; "
                f"use {FINAL_LEVEL!r} or {ORIGINAL_LEVEL!r}"
            )
        # Cas d'une étape nommée : connue, et antérieure à l'estimateur final
        if level not in self.step_names:
            raise ValueError(f"Unknown step {level!r}; the steps are {self.step_names}")
        # Position de l'étape, qui ne peut pas être celle de l'estimateur final
        position = self.step_names.index(level)
        if position == len(self.step_names) - 1:
            raise ValueError(f"Step {level!r} is the final estimator; use {FINAL_LEVEL!r} to explain its input")
        return position

    # Méthode du nom d'un niveau
    def label(self, position: int) -> str:
        """Return ``'original'`` for -1, the name of the step otherwise."""
        return ORIGINAL_LEVEL if position < 0 else self.step_names[position]

    # Méthode du modèle expliqué à un niveau
    def explained(self, position: int) -> Any:
        """Return the model that receives the columns of level ``position``.

        The final estimator itself when it is the only step left, the whole
        model for the columns of ``X``, the slice of the following steps
        otherwise.
        """
        # Cas d'un modèle sans étapes
        if self.pipeline is None:
            return self.model
        # Étapes qui suivent le niveau
        rest = self.pipeline.steps[position + 1 :]
        # Cas d'une seule étape restante : l'estimateur final lui-même
        if len(rest) == 1:
            return rest[0][1]
        # Cas des colonnes de X : le modèle entier
        if position < 0:
            return self.model
        # Cas d'un niveau intermédiaire : tranche des étapes suivantes, de même classe que le pipeline
        return self.pipeline[position + 1 :]

    # Méthode de la tranche transformant un niveau en un niveau postérieur
    def segment(self, start: int, stop: int) -> Pipeline:
        """Return the slice of steps ``start + 1`` to ``stop``, which keeps the class of the pipeline."""
        # Tranche par indexation, qui conserve la classe du pipeline (XYPipeline compris)
        return self.pipeline[start + 1 : stop + 1]

    # Méthode des noms des colonnes d'un niveau
    def names(self, position: int, n_features: Optional[int] = None) -> List[str]:
        """Return the names of the columns of level ``position``.

        In this order: ``get_feature_names_out()`` of the slice up to the
        level, ``feature_names_in_`` of the model that follows, positional
        names ``x0, x1, ...``.

        Args:
            position: Level.
            n_features: Number of columns, for the positional names.

        Returns:
            Names as strings, one per column.

        Raises:
            ValueError: If no name source exists and ``n_features`` is unknown.
        """
        # Cas d'un niveau déjà nommé
        if position in self._names:
            return self._names[position]
        # Noms donnés par la tranche, quand chacune de ses étapes sait les produire
        try:
            # Noms produits par la tranche jusqu'au niveau
            names = [str(name) for name in self.pipeline[: position + 1].get_feature_names_out()]
        # Cas d'une étape sans noms de sortie : noms appris par le modèle qui suit, ou positionnels
        except (AttributeError, TypeError, ValueError):
            # Modèle qui reçoit les colonnes du niveau
            following = self.explained(position)
            # Noms appris par ce modèle, quand il en a
            learnt = getattr(following, "feature_names_in_", None)
            # Nombre de colonnes, donné ou appris par le modèle
            n_features = n_features if n_features is not None else getattr(following, "n_features_in_", None)
            # Cas de noms appris
            if learnt is not None:
                names = [str(name) for name in learnt]
            # Cas d'un nombre connu de colonnes : noms positionnels
            elif n_features is not None:
                names = [f"x{column}" for column in range(n_features)]
            else:
                # Cas sans aucune source de noms
                raise ValueError(f"The columns of step {self.label(position)!r} cannot be named") from None
        # Mémorisation des noms du niveau
        self._names[position] = names
        return names

    # Méthode de mise en DataFrame étiqueté de la sortie d'un niveau
    def _frame(self, output: Any, position: int, index: pd.Index) -> pd.DataFrame:
        """Return the output of a level as a ``DataFrame`` with its names and the index of ``X``."""
        # Cas d'une matrice creuse : valeurs denses
        if sp.issparse(output):
            output = output.toarray()
        # Noms des colonnes du niveau
        names = self.names(position, output.shape[1])
        # Refus d'un nombre de noms différent du nombre de colonnes
        if len(names) != output.shape[1]:
            raise ValueError(f"Step {self.label(position)!r} gives {output.shape[1]} columns for {len(names)} names")
        # Refus d'une tranche qui change le nombre de lignes
        if output.shape[0] != len(index):
            raise ValueError(
                f"Step {self.label(position)!r} changes the rows of X ({len(index)} rows in, {output.shape[0]} "
                "out): the explanations need one output row per row of X"
            )
        # Cas d'un tableau : index de X
        if not isinstance(output, pd.DataFrame):
            return pd.DataFrame(np.asarray(output), index=index, columns=names)
        # Cas d'un DataFrame aux étiquettes de X dans un autre ordre : remise dans l'ordre de X
        frame = output
        # Cas d'étiquettes différentes de celles de X (hors index par défaut)
        if not frame.index.equals(index) and not frame.index.equals(pd.RangeIndex(len(index))):
            # Refus d'étiquettes ambiguës ou étrangères à X
            if not (frame.index.is_unique and index.is_unique and frame.index.isin(index).all()):
                raise ValueError(
                    f"Step {self.label(position)!r} changes the labels of the rows of X: the explanations "
                    "need one output row per row of X"
                )
            # Remise des lignes dans l'ordre de X
            frame = frame.reindex(index)
        # Noms du niveau en colonnes et index de X en lignes
        return frame.set_axis(names, axis=1).set_axis(index, axis=0)

    # Méthode de transformation de X jusqu'à plusieurs niveaux, une seule fois
    def transform(self, X: Any, positions: Sequence[int]) -> Dict[int, pd.DataFrame]:
        """Transform ``X`` once through chained slices, keeping the frame of each requested level.

        Args:
            X: Features with the columns of ``X`` at fit.
            positions: Requested levels.

        Returns:
            Dictionary position -> ``DataFrame`` of the level: index of ``X``
            (a ``RangeIndex`` for an array), columns named after the level.

        Raises:
            ValueError: If a slice changes the rows of ``X``.
        """
        # Index des lignes de X
        index = X.index if isinstance(X, (pd.DataFrame, pd.Series)) else pd.RangeIndex(X.shape[0])
        # Dictionnaire position -> DataFrame du niveau
        frames: Dict[int, pd.DataFrame] = {}
        # Sortie brute du dernier niveau atteint, transmise telle quelle à la tranche suivante
        current, current_position = X, -1
        # Parcours des niveaux demandés, dans l'ordre du pipeline
        for position in sorted(set(positions)):
            # Cas d'un niveau pas encore atteint : transformation par la tranche qui y mène
            if position > current_position:
                current = self.segment(current_position, position).transform(current)
                current_position = position
            # DataFrame étiqueté du niveau
            frames[position] = self._frame(current, position, index)
        return frames

    # Méthode de filiation d'une étape
    def _step_parents(self, position: int, lineage: Optional[Mapping[str, Mapping[str, str]]]) -> np.ndarray:
        """Return the input position of each output of step ``position``."""
        # Nom et transformateur de l'étape
        name, transformer = self.pipeline.steps[position]
        # Noms des colonnes avant et après l'étape
        inputs, outputs = self.names(position - 1), self.names(position)
        # Cas d'une filiation fournie pour l'étape
        if lineage is not None and name in lineage:
            # Dictionnaire sortie -> entrée fourni pour l'étape
            mapping = {str(child): str(parent) for child, parent in lineage[name].items()}
            # Sorties inconnues de l'étape, et sorties sans entrée donnée
            unknown = sorted(set(mapping) - set(outputs))
            missing = [child for child in outputs if child not in mapping]
            # Refus d'une filiation qui n'est pas celle des sorties de l'étape
            if unknown or missing:
                raise ValueError(
                    f"lineage[{name!r}] must give the input of each output of the step: unknown outputs {unknown}, "
                    f"outputs without input {missing}"
                )
            # Dictionnaire nom d'entrée -> position
            lookup = {parent: column for column, parent in enumerate(inputs)}
            # Entrées nommées qui ne sont pas des colonnes de l'étape
            strays = sorted({parent for parent in mapping.values() if parent not in lookup})
            # Refus d'entrées inconnues
            if strays:
                raise ValueError(f"lineage[{name!r}] names unknown inputs {strays}; the inputs are {inputs}")
            # Position d'entrée de chaque sortie, dans l'ordre des sorties
            return np.array([lookup[mapping[child]] for child in outputs], dtype=np.intp)
        # Cas des règles automatiques
        try:
            # Filiation par les règles de chaque transformateur
            parents = _transformer_parents(transformer, len(inputs))
        # Cas d'un transformateur sans filiation exacte
        except _NoLineage as error:
            # Transformateur en cause, qui peut être imbriqué dans l'étape
            inner = type(error.transformer).__name__
            reason = "mixes its input columns" if _mixes_columns(error.transformer) else "has no known exact lineage"
            described = type(_unfrozen(transformer)).__name__
            through = "" if inner == described else f", through {inner}"
            raise ValueError(
                f"Step {name!r} ({described}{through}) {reason}: no exact lineage from its outputs to its inputs. "
                f"Pass lineage={{{name!r}: {{output: input}}}} to aggregate anyway, or use the 'permutation' "
                "importance at the level you want."
            ) from None
        # Contrôle du nombre de sorties contre les noms de l'étape
        if len(parents) != len(outputs):
            raise ValueError(
                f"Step {name!r} gives {len(outputs)} outputs, and its lineage describes {len(parents)}"
            )
        return parents

    # Méthode de filiation d'un niveau vers un niveau antérieur
    def parents(
        self, from_position: int, to_position: int, lineage: Optional[Mapping[str, Mapping[str, str]]] = None
    ) -> np.ndarray:
        """Return the column of level ``to_position`` each column of level ``from_position`` comes from.

        Args:
            from_position: Later level.
            to_position: Earlier or equal level.
            lineage: Lineages given by step name, ``{step: {output: input}}``,
                used instead of the automatic rules for those steps.

        Returns:
            Integer array, one position of ``to_position`` per column of
            ``from_position``.

        Raises:
            ValueError: If ``to_position`` comes after ``from_position``, if a
                step of ``lineage`` is unknown, or if a step has no exact
                lineage.
        """
        # Refus d'un niveau d'arrivée postérieur
        if to_position > from_position:
            raise ValueError(
                f"Importances are aggregated to an earlier level only: {self.label(to_position)!r} comes after "
                f"{self.label(from_position)!r}"
            )
        # Refus d'une filiation fournie pour une étape inconnue
        unknown = sorted(set(lineage or {}) - set(self.step_names))
        if unknown:
            raise ValueError(f"lineage names unknown steps {unknown}; the steps are {self.step_names}")
        # Colonne du niveau atteint de chaque colonne de départ, en remontant étape par étape
        parents = np.arange(len(self.names(from_position)))
        # Parcours des étapes de la dernière à la première : colonne mère de chaque colonne à chaque étape
        for position in range(from_position, to_position, -1):
            parents = self._step_parents(position, lineage)[parents]
        return parents


# Fonction de contrôle des noms en double d'un niveau
def _check_unique(names: Sequence[str], label: str) -> None:
    """Refuse a level with twice the same column name, which an aggregation cannot tell apart.

    Examples:
        >>> _check_unique(['a', 'a'], 'final')
        Traceback (most recent call last):
            ...
        ValueError: The columns of level 'final' are not unique (['a']): rename them to aggregate importances
    """
    # Noms présents plusieurs fois
    duplicated = sorted(pd.Index(names)[pd.Index(names).duplicated()].unique().tolist())
    # Refus de noms en double
    if duplicated:
        raise ValueError(
            f"The columns of level {label!r} are not unique ({duplicated}): rename them to aggregate importances"
        )


# Fonction de la matrice d'appartenance des enfants à leurs parents
def _membership(parents: np.ndarray, n_parents: int) -> np.ndarray:
    """Return the float matrix ``(n_children, n_parents)`` with a 1 at the parent of each child.

    Examples:
        >>> import numpy as np
        >>> _membership(np.array([0, 1, 1]), 3).tolist()
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 1.0, 0.0]]
    """
    # Matrice enfants x parents, nulle hors de la colonne mère de chaque enfant
    matrix = np.zeros((len(parents), n_parents), dtype="float64")
    # Un 1 à la colonne mère de chaque enfant
    matrix[np.arange(len(parents)), parents] = 1.0
    return matrix


# Fonction de remontée d'importances globales
def _aggregate_global(frame: pd.DataFrame, membership: np.ndarray, parent_names: Sequence[str]) -> pd.DataFrame:
    """Sum the global importances of the children of each parent.

    Args:
        frame: Importances indexed by the children.
        membership: Matrix ``(n_children, n_parents)``.
        parent_names: Names of the parents.

    Returns:
        Importances indexed by the parents (0.0 for a parent without child).

    Examples:
        >>> import numpy as np
        >>> import pandas as pd
        >>> frame = pd.DataFrame({'native': [0.5, 0.2, 0.3]}, index=['a', 'c_u', 'c_v'])
        >>> _aggregate_global(frame, _membership(np.array([0, 1, 1]), 2), ['a', 'c'])['native'].round(3).tolist()
        [0.5, 0.5]
    """
    # Somme des importances des enfants de chaque parent, un parent sans enfant recevant 0.0
    values = membership.T @ frame.to_numpy(dtype="float64")
    # Index des parents, en chaînes
    index = pd.Index([str(name) for name in parent_names], dtype="str", name=frame.index.name)
    return pd.DataFrame(values, index=index, columns=frame.columns)


# Fonction de remontée de contributions locales
def _aggregate_local(frame: pd.DataFrame, membership: np.ndarray, parent_names: Sequence[str]) -> pd.DataFrame:
    """Sum the local contributions of the children of each parent, row by row and class by class.

    Args:
        frame: Contributions indexed by rows, columns the children, or a
            ``(class, feature)`` ``MultiIndex`` with a block per class.
        membership: Matrix ``(n_children, n_parents)``.
        parent_names: Names of the parents.

    Returns:
        Contributions with the parents as columns, in the same layout.

    Examples:
        >>> import numpy as np
        >>> import pandas as pd
        >>> frame = pd.DataFrame([[1.0, 2.0, 3.0]], columns=['a', 'c_u', 'c_v'])
        >>> _aggregate_local(frame, _membership(np.array([0, 1, 1]), 2), ['a', 'c']).to_numpy().tolist()
        [[1.0, 5.0]]
    """
    # Index des parents
    features = pd.Index([str(name) for name in parent_names], dtype="str", name="feature")
    # Contributions en flottants
    values = frame.to_numpy(dtype="float64")
    # Cas d'une colonne par variable
    if not isinstance(frame.columns, pd.MultiIndex):
        # Somme des contributions des enfants de chaque parent, ligne par ligne
        return pd.DataFrame(values @ membership, index=frame.index, columns=features)
    # Cas d'un bloc par classe : (lignes, classes, enfants) -> (lignes, classes, parents)
    classes = frame.columns.get_level_values(0).unique()
    # Somme par classe sur les enfants de chaque parent
    blocks = values.reshape(len(frame), len(classes), -1) @ membership
    # Colonnes (classe, parent) du résultat
    columns = pd.MultiIndex.from_product([pd.Index(classes, name=frame.columns.names[0]), features])
    return pd.DataFrame(blocks.reshape(len(frame), -1), index=frame.index, columns=columns)


# Fonction des valeurs flottantes d'un niveau pour une explication
def _float_data(frame: pd.DataFrame) -> tuple:
    """Return the float values of ``frame`` (NaN for a non-numeric column) and its raw values when some are not.

    Examples:
        >>> import pandas as pd
        >>> data, display = _float_data(pd.DataFrame({'a': [1.0], 'r': ['north']}))
        >>> data.tolist(), display.tolist()
        ([[1.0, nan]], [[1.0, 'north']])
    """
    # Valeurs flottantes, NaN par défaut
    data = np.full(frame.shape, np.nan, dtype="float64")
    # Présence d'une colonne non numérique
    textual = False
    # Parcours des colonnes : conversion en flottants, NaN si impossible
    for column in range(frame.shape[1]):
        # Conversion de la colonne en flottants
        try:
            data[:, column] = frame.iloc[:, column].to_numpy(dtype="float64", na_value=np.nan)
        except (TypeError, ValueError):
            # Cas d'une colonne non numérique : NaN dans les valeurs flottantes, valeurs brutes gardées à l'affichage
            textual = True
    # Dtype object explicite : valeurs brutes hétérogènes (nombres et chaînes)
    display = frame.to_numpy(dtype=object) if textual else None
    return data, display


# Fonction de remontée d'une shap.Explanation
def _aggregate_explanation(
    explanation: Any, membership: np.ndarray, parent_names: Sequence[str], parent_frame: Optional[pd.DataFrame] = None
) -> Any:
    """Sum the SHAP values of the children of each parent; the base values do not change.

    Args:
        explanation: ``shap.Explanation`` with the children as features.
        membership: Matrix ``(n_children, n_parents)``.
        parent_names: Names of the parents.
        parent_frame: Explained rows at the level of the parents, or None
            for an explanation without data.

    Returns:
        A ``shap.Explanation`` of the parents: ``data`` the float values of
        ``parent_frame`` (NaN for a non-numeric column, whose values go to
        ``display_data``).
    """
    # Valeurs de SHAP des enfants : (lignes, enfants) ou (lignes, enfants, classes)
    values = np.asarray(explanation.values, dtype="float64")
    # Somme des enfants : (n, f) ou (n, f, k)
    aggregated = np.einsum("nf...,fg->ng...", values, membership)
    # Valeurs des lignes au niveau des parents, absentes sans DataFrame
    data, display = (None, None) if parent_frame is None else _float_data(parent_frame)
    # Nouvelle explication des parents, de valeur de base inchangée
    return type(explanation)(
        values=aggregated,
        base_values=np.asarray(explanation.base_values, dtype="float64"),
        data=data,
        display_data=display,
        feature_names=[str(name) for name in parent_names],
        output_names=explanation.output_names,
    )
