"""Global feature importance calculators: native, permutation and SHAP.

``NativeImportanceCalculator`` reads the importances learnt by the final estimator,
``PermutationImportanceCalculator`` measures the loss of score when a feature is permuted (over
all rows, or inside each entity of a panel), and ``SHAPGlobalCalculator`` takes the mean absolute
SHAP value. Each returns a ``DataFrame`` indexed by the features and registers its name with
``ImportanceCalculatorFactory``.
"""
# Importation des modules
# Modules standards
from typing import Any, List, Optional, Sequence

# Modules de data science
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

# Sklearn
from sklearn.inspection import permutation_importance
from sklearn.metrics import check_scoring
from sklearn.pipeline import Pipeline
from sklearn.utils import check_array, check_random_state

# Modules du package
from tsforecast.panel.utils import check_entity_labels, get_entity_codes

from .protocols import ImportanceCalculatorFactory
from .utils import (
    _CalculatorRepr,
    _feature_names,
    _global_frame,
    _model_input,
    _SHAPCalculatorBase,
    _unfrozen,
)

# Types d'importance XGBoost qui sont des moyennes par division, non additives
_AVERAGED_BOOSTER_TYPES = ("gain", "cover")


# Calculateur des importances natives de l'estimateur final
class NativeImportanceCalculator(_CalculatorRepr):
    """Global importances learnt by the final estimator.

    ``feature_importances_`` of the estimator (impurity decrease of the
    sklearn forests and boosting, split counts of LightGBM...), or the score
    of an XGBoost booster for ``importance_type``. The values are returned
    as the estimator gives them.

    Args:
        importance_type: Type of score of an XGBoost booster (``'weight'``,
            ``'gain'``, ``'cover'``, ``'total_gain'``, ``'total_cover'``), or
            None for ``feature_importances_``.

    Examples:
        >>> import pandas as pd
        >>> from sklearn.tree import DecisionTreeRegressor
        >>> X = pd.DataFrame({'a': [0.0, 1.0, 2.0, 3.0], 'b': [1.0, 1.0, 1.0, 1.0]})
        >>> model = DecisionTreeRegressor(random_state=0).fit(X, X['a'])
        >>> NativeImportanceCalculator().compute(model)
                 native
        feature
        a           1.0
        b           0.0
    """

    # Nom de la méthode
    name = "native"
    # Type d'importance
    kind = "global"
    # Règle de remontée : importances de l'estimateur final sommées
    aggregation = "global"

    # Initialisation : stockage du type d'importance
    def __init__(self, importance_type: Optional[str] = None) -> None:
        """Store the parameter unchanged."""
        self.importance_type = importance_type

    # Méthode d'extraction de l'estimateur final
    @staticmethod
    def _final_estimator(model: Any) -> Any:
        """Return the final estimator of ``model``, outside ``FrozenEstimator`` envelopes."""
        # Modèle désenveloppé, puis dernière étape d'un pipeline
        estimator = _unfrozen(model)
        # Cas d'un pipeline : estimateur de sa dernière étape
        if isinstance(estimator, Pipeline):
            estimator = _unfrozen(estimator.steps[-1][1])
        return estimator

    # Méthode de contrôle de la remontée des importances par somme
    def check_aggregation(self, model: Any) -> None:
        """Refuse to sum importances that are averages.

        The gain and cover of XGBoost are averages over the splits of a
        feature: the sum over the children of a column is not the importance
        of the column. ``'weight'``, ``'total_gain'`` and ``'total_cover'``
        add up.

        Args:
            model: Fitted model whose final estimator is read.

        Raises:
            ValueError: If the importances are XGBoost averages.

        Examples:
            >>> from sklearn.ensemble import RandomForestRegressor
            >>> NativeImportanceCalculator().check_aggregation(RandomForestRegressor())
        """
        # Estimateur final lu
        estimator = self._final_estimator(model)
        # Cas d'un estimateur sans booster XGBoost : importances additives
        if not hasattr(estimator, "get_booster"):
            return
        # Type d'importance lu : celui du calculateur, sinon celui de l'estimateur (gain par défaut)
        importance_type = self.importance_type or getattr(estimator, "importance_type", None) or "gain"
        # Refus d'une moyenne par coupure, dont la somme sur les colonnes filles n'a pas de sens
        if importance_type in _AVERAGED_BOOSTER_TYPES:
            raise ValueError(
                f"The {importance_type!r} importance of XGBoost is an average over splits: it does not add up "
                "over the children of a column. Use importance_type='total_gain' or 'weight', or keep the "
                "importances at the input of the final estimator."
            )

    # Méthode de calcul des importances natives
    def compute(
        self,
        model: Any,
        X: Any = None,
        *,
        y: Any = None,
        feature_names: Optional[Sequence[str]] = None,
        explainer: Any = None,
    ) -> pd.DataFrame:
        """Read the importances of the final estimator of ``model``.

        Args:
            model: Fitted estimator or pipeline; its final estimator is read.
            X: Ignored, accepted for the common signature.
            y: Ignored.
            feature_names: Names of the inputs of the final estimator; its
                ``feature_names_in_``, or ``x0, x1, ...``, when None.
            explainer: Ignored.

        Returns:
            ``DataFrame`` with the column ``'native'``.

        Raises:
            ValueError: If the final estimator has no native importances, if
                ``importance_type`` is given for an estimator without XGBoost
                booster, or if the number of names differs from the number of
                importances.
        """
        # Estimateur final lu
        estimator = self._final_estimator(model)
        # Cas d'un type d'importance XGBoost : score du booster
        if self.importance_type is not None:
            # Refus d'un type d'importance demandé à un estimateur sans booster
            if not hasattr(estimator, "get_booster"):
                raise ValueError(
                    f"importance_type={self.importance_type!r} reads an XGBoost booster, and "
                    f"{type(estimator).__name__} has none"
                )
            # Booster de l'estimateur
            booster = estimator.get_booster()
            # Dictionnaire nom du booster -> score, sans les variables jamais utilisées
            scores = booster.get_score(importance_type=self.importance_type)
            # Noms des variables du booster : appris, ou f0, f1... sans noms
            booster_names = booster.feature_names or [f"f{position}" for position in range(booster.num_features())]
            # Score de chaque variable du booster, dans l'ordre de ses noms
            importances = np.array([scores.get(name, 0.0) for name in booster_names], dtype="float64")
        # Cas d'un attribut feature_importances_
        elif hasattr(estimator, "feature_importances_"):
            # Importances apprises par l'estimateur
            importances = np.asarray(estimator.feature_importances_, dtype="float64")
        # Cas d'un estimateur sans importances natives
        else:
            raise ValueError(
                f"Native importance not available for {type(estimator).__name__}: the final estimator has "
                "neither a feature_importances_ attribute nor a get_booster method. Use 'permutation' or "
                "'shap' instead."
            )
        # Noms des entrées de l'estimateur final
        if feature_names is None:
            learnt = getattr(estimator, "feature_names_in_", None)
            feature_names = (
                [str(name) for name in learnt]
                if learnt is not None
                else [f"x{position}" for position in range(len(importances))]
            )
        # Refus d'un nombre de noms différent du nombre d'importances
        if len(feature_names) != len(importances):
            raise ValueError(f"{len(feature_names)} feature names given for {len(importances)} importances")
        # Table d'une colonne, indexée par les noms des variables
        return _global_frame({self.name: importances}, feature_names)


# Fonction des scores d'une variable permutée à l'intérieur de chaque entité
def _within_entity_scores(
    model: Any,
    X: Any,
    y: Any,
    column: int,
    seed: int,
    n_repeats: int,
    scorer: Any,
    groups: List[np.ndarray],
) -> np.ndarray:
    """Score ``model`` ``n_repeats`` times with ``column`` permuted inside each entity.

    The permutation follows sklearn's: one array of positions shuffled in
    place at each repeat, here block by block (one block per entity), and the
    column replaced by its permuted values. With a single entity, the draws
    and the scores are those of ``sklearn.inspection.permutation_importance``.

    Args:
        model: Fitted model.
        X: Features in the form the model learnt (``DataFrame`` or array).
        y: Target.
        column: Position of the permuted column.
        seed: Seed shared by every column.
        n_repeats: Number of permutations.
        scorer: Scorer of the model.
        groups: Positions of the rows of each entity.

    Returns:
        Array of the ``n_repeats`` scores.
    """
    # Générateur de la variable, ensemencé comme pour toute autre variable
    random_state = check_random_state(seed)
    # Copie modifiable de X, colonne permutée en place
    X_permuted = X.copy()
    # Position source de chaque ligne, permutée bloc par bloc
    shuffling_idx = np.arange(X_permuted.shape[0])
    # Scores successifs
    scores = []
    # Parcours des répétitions : permutation de chaque entité, remplacement de la colonne, score
    for _ in range(n_repeats):
        # Parcours des entités : mélange des positions de chacune parmi les siennes
        for positions in groups:
            block = shuffling_idx[positions]
            random_state.shuffle(block)
            shuffling_idx[positions] = block
        # Cas d'un DataFrame : colonne permutée réalignée sur l'index
        if hasattr(X_permuted, "iloc"):
            permuted = X_permuted.iloc[shuffling_idx, column]
            permuted.index = X_permuted.index
            X_permuted[X_permuted.columns[column]] = permuted
        # Cas d'un tableau
        else:
            X_permuted[:, column] = X_permuted[shuffling_idx, column]
        scores.append(scorer(model, X_permuted, y))
    return np.array(scores)


# Calculateur des importances par permutation
class PermutationImportanceCalculator(_CalculatorRepr):
    """Loss of score when the values of a feature are permuted.

    The importance of a feature is the mean, over ``n_repeats``
    permutations, of the score of the model minus its score with the feature
    permuted; its standard deviation is returned too. Both keep their sign:
    a feature whose permutation improves the score has a negative importance.
    The model receives ``X`` in the form it learnt, a ``DataFrame`` with its
    index included, so any fitted model can be scored.

    Args:
        n_repeats: Number of permutations of each feature.
        scoring: Scoring of the model (name, callable, or None for its
            ``score``); a single metric.
        n_jobs: Number of parallel jobs over the features.
        random_state: Seed of the permutations.
        within_entity: If True, each feature is permuted inside each entity
            of a panel ``X`` indexed by ``(entity..., date)``: the importance
            measures what the feature adds to the differences between rows of
            a same entity, a feature constant within entities scoring zero.

    Examples:
        >>> import numpy as np
        >>> import pandas as pd
        >>> from sklearn.linear_model import LinearRegression
        >>> rng = np.random.default_rng(0)
        >>> X = pd.DataFrame(rng.normal(size=(40, 2)), columns=['a', 'b'])
        >>> model = LinearRegression().fit(X, 3 * X['a'])
        >>> importances = PermutationImportanceCalculator(random_state=0).compute(model, X, y=3 * X['a'])
        >>> importances.columns.tolist(), importances['permutation'].idxmax()
        (['permutation', 'permutation_std'], 'a')
    """

    # Nom de la méthode
    name = "permutation"
    # Type d'importance
    kind = "global"
    # Règle de remontée : calcul direct au niveau demandé
    aggregation = None

    # Initialisation : stockage des paramètres
    def __init__(
        self,
        n_repeats: int = 10,
        scoring: Any = None,
        n_jobs: Optional[int] = None,
        random_state: Any = None,
        within_entity: bool = False,
    ) -> None:
        """Store the parameters unchanged."""
        # Stockage des paramètres tels que reçus (convention sklearn)
        self.n_repeats = n_repeats
        self.scoring = scoring
        self.n_jobs = n_jobs
        self.random_state = random_state
        self.within_entity = within_entity

    # Méthode de calcul des importances par permutation
    def compute(
        self,
        model: Any,
        X: Any,
        *,
        y: Any = None,
        feature_names: Optional[Sequence[str]] = None,
        explainer: Any = None,
    ) -> pd.DataFrame:
        """Compute the permutation importance of each column of ``X``.

        Args:
            model: Fitted model, which receives ``X``.
            X: Features, a ``DataFrame`` indexed by ``(entity..., date)`` for
                ``within_entity=True``.
            y: Target, aligned on the rows of ``X``.
            feature_names: Names of the columns of ``X``.
            explainer: Ignored.

        Returns:
            ``DataFrame`` with the columns ``'permutation'`` (mean) and
            ``'permutation_std'`` (standard deviation).

        Raises:
            ValueError: If ``y`` is missing, if ``scoring`` names several
                metrics, or if ``within_entity=True`` and ``X`` is not a panel.
        """
        # Vérification des données requises
        if X is None or y is None:
            raise ValueError("Permutation importance requires X and y")
        # Refus d'une évaluation à plusieurs métriques
        if isinstance(self.scoring, (list, tuple, set, dict)):
            raise ValueError("Permutation importance takes a single scoring, got several metrics")
        # Noms des variables et entrée du modèle dans la forme apprise
        names = _feature_names(X, feature_names)
        X_model = _model_input(model, X)
        # Cas de la permutation sur toutes les lignes : calcul de sklearn
        if not self.within_entity:
            # Permutation sur toutes les lignes, par sklearn
            result = permutation_importance(
                model,
                X_model,
                y,
                scoring=self.scoring,
                n_repeats=self.n_repeats,
                n_jobs=self.n_jobs,
                random_state=self.random_state,
            )
            return _global_frame(
                {self.name: result.importances_mean, f"{self.name}_std": result.importances_std}, names
            )
        # Cas de la permutation à l'intérieur de chaque entité
        mean, std = self._within_entity(model, X, X_model, y)
        return _global_frame({self.name: mean, f"{self.name}_std": std}, names)

    # Méthode de calcul de la permutation à l'intérieur de chaque entité
    def _within_entity(self, model: Any, X: Any, X_model: Any, y: Any) -> tuple:
        """Return the mean and standard deviation of the importances permuted inside each entity."""
        # Refus d'un X sans index de panel
        if not (isinstance(X, pd.DataFrame) and isinstance(X.index, pd.MultiIndex) and X.index.nlevels >= 2):
            raise ValueError(
                "within_entity=True permutes each feature inside each entity: X must be a DataFrame indexed by "
                "(entity..., date)"
            )
        # Contrôle des étiquettes d'entité, puis positions des lignes de chaque entité
        check_entity_labels(X.index)
        codes, entities = get_entity_codes(X.index)
        # Positions des lignes de chaque entité
        groups = [np.flatnonzero(codes == code) for code in range(len(entities))]
        # Tableau validé comme par sklearn, un DataFrame restant tel quel
        if not hasattr(X_model, "iloc"):
            X_model = check_array(X_model, ensure_all_finite="allow-nan", dtype=None)
        # Graine commune aux variables, tirée comme par sklearn
        seed = check_random_state(self.random_state).randint(np.iinfo(np.int32).max + 1)
        # Score de référence, sans permutation
        scorer = check_scoring(model, scoring=self.scoring)
        baseline = scorer(model, X_model, y)
        # Scores des répétitions de chaque variable : tableau (variables, répétitions)
        scores = Parallel(n_jobs=self.n_jobs)(
            delayed(_within_entity_scores)(model, X_model, y, column, seed, self.n_repeats, scorer, groups)
            for column in range(X_model.shape[1])
        )
        # Importance : baisse du score de référence, par variable et par répétition
        importances = baseline - np.array(scores)
        return np.mean(importances, axis=1), np.std(importances, axis=1)


# Calculateur de l'importance globale SHAP
class SHAPGlobalCalculator(_SHAPCalculatorBase):
    """Mean absolute SHAP value of each feature.

    The mean is taken over the rows, and over the classes for a classifier.
    Given an ``explanation``, the calculator reads it without calling the
    model.

    Args:
        algorithm: Algorithm of ``shap.Explainer`` (see
            :class:`SHAPLocalCalculator`).
        max_evals: Evaluations of the model per row, None for the default.
        random_state: Seed of numpy's global generator before each call.

    Examples:
        >>> import numpy as np
        >>> import pandas as pd
        >>> from sklearn.linear_model import LinearRegression
        >>> X = pd.DataFrame({'a': [0.0, 1.0, 2.0, 3.0], 'b': [1.0, 0.0, 1.0, 0.0]})
        >>> model = LinearRegression().fit(X, 2 * X['a'])
        >>> SHAPGlobalCalculator().compute(model, X, background=X).round(3)
                 shap
        feature
        a         2.0
        b         0.0
    """

    # Nom de la méthode
    name = "shap"
    # Type d'importance
    kind = "global"

    # Méthode de calcul de l'importance globale SHAP
    def compute(
        self,
        model: Any,
        X: Any,
        *,
        y: Any = None,
        feature_names: Optional[Sequence[str]] = None,
        explainer: Any = None,
        background: Any = None,
        explanation: Any = None,
    ) -> pd.DataFrame:
        """Compute the mean absolute SHAP value of each feature.

        Args:
            model: Fitted explained model.
            X: Rows whose explanations are averaged.
            y: Ignored.
            feature_names: Names of the columns of ``X``.
            explainer: Explainer to reuse.
            background: Reference rows, needed without ``explainer`` and
                ``explanation``.
            explanation: ``shap.Explanation`` to read instead of computing one.

        Returns:
            ``DataFrame`` with the column ``'shap'``.

        Raises:
            ImportError: If shap is not installed and an explanation is computed.
            ValueError: See :meth:`SHAPLocalCalculator.explain`.
        """
        # Explication : celle donnée, ou calculée sur les lignes de X
        if explanation is None:
            explanation = self.explain(
                model, X, background=background, feature_names=feature_names, explainer=explainer
            )
        # Moyenne des valeurs absolues sur les lignes, puis sur les classes
        magnitudes = np.abs(np.asarray(explanation.values, dtype="float64"))
        # Moyenne sur les lignes
        importances = magnitudes.mean(axis=0)
        # Cas d'un classifieur : moyenne sur les classes
        if importances.ndim == 2:
            importances = importances.mean(axis=1)
        # Table d'une colonne, indexée par les variables de l'explication
        return _global_frame({self.name: importances}, list(explanation.feature_names))


# Enregistrement des calculateurs globaux du paquet
ImportanceCalculatorFactory.register_global("native", NativeImportanceCalculator)
ImportanceCalculatorFactory.register_global("permutation", PermutationImportanceCalculator)
ImportanceCalculatorFactory.register_global("shap", SHAPGlobalCalculator)
