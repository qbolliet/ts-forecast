"""XY step hiding, at the training pass, the targets not yet published at the end of
the training data: ``MaskUnpublishedTarget``. Used as the first step of an
``XYPipeline`` with a splitter without ``gap``, it gives a forecaster the features
of the last dates (known covariates) without their targets, as in production."""
# Importation des modules
# Modules de base
from typing import Any, Optional, Tuple
# Manipulation de données
import numpy as np
import pandas as pd
# Sklearn
from sklearn.base import BaseEstimator, OneToOneFeatureMixin
from sklearn.utils.validation import check_is_fitted, validate_data
# Module du package
from ..panel.utils import check_entity_labels, get_entity_codes
from ..utils.frequency import detect_common_frequency, to_pandas_freq
from ..utils.time import as_exact_unit
from .transformers import XYTransformerMixin

# Conseil donné quand la grille des dates ne se lit pas
_GRID_HINT = (
    "diagnose the dates with tsforecast.utils.frequency.diagnose_grid and snap them onto their grid "
    "with snap_to_grid"
)


# Étape XY de masquage des cibles non publiées à la fin de l'entraînement ;
# sorties rendues dans les types d'entrée, d'où l'absence d'enveloppe set_output
class MaskUnpublishedTarget(OneToOneFeatureMixin, BaseEstimator, XYTransformerMixin, auto_wrap_output_keys=None):
    """Hide, at the training pass, the targets not yet published at the end of training.

    In a pseudo-real-time training set (a row dated ``t`` carries the features
    known at ``t`` and the target ``y(t + h)``, published ``d`` steps after
    ``t + h``), the last ``h + d - 1`` dates of a training set ending at
    ``T - 1`` hold features known at ``T`` but targets that are not: a
    splitter removes them with ``gap = h + d - 1``, and with them the
    features that a forecaster reading covariates up to the forecast date
    needs. This step keeps the rows and hides their targets instead: with a
    splitter without ``gap`` (``gap=0``), the model sees the features up to
    ``T - 1`` and the targets up to ``T - h - d``, exactly what it sees in
    production, where those targets are still missing (the step then changes
    nothing).

    The training pass (``fit_transform(X, y)``) returns ``X`` unchanged and a
    copy of ``y`` with ``NaN`` on the rows dated after ``cutoff_``, the grid
    date ``gap`` steps before the last date of ``X``. The cutoff is common to
    all the entities of a panel: an entity whose rows stop earlier keeps the
    targets published by then. The other passes (``transform(X)`` for
    ``predict``, ``transform(X, y)`` for ``score``) return their inputs
    unchanged: the observed targets of a test are never hidden.

    In an ``XYPipeline``, the step must come first: a step placed before it
    would read, at fit, the targets it hides. A forecaster that reads the
    trailing rows without target as known covariates (``SktimeAdapter``,
    ``DartsAdapter``, ``FoundationModelAdapter``) comes right after it; a
    regression, which learns from the rows with a target only, comes after
    ``DropNaNTarget``, with the predictions of a splitter with ``gap``.

    Args:
        gap: Number of last grid dates of the training data whose target is
            not published at its end (default 0: nothing is hidden). With the
            target of a row dated ``t`` being ``y(t + h)`` published with a
            delay of ``d`` steps, ``h + d - 1``, the ``gap`` of the splitter
            the step replaces; ``d - 1`` for a raw target ``y(t)`` shifted by
            a later step.

    Attributes:
        cutoff_: Last date whose target is kept, in the unit of the dates of
            ``X``; the rows dated after it have their target hidden.
        freq_: Grid frequency read on the dates (pandas alias), None when
            ``gap`` is 0, which needs no grid.
        n_features_in_: Number of columns of ``X`` seen at ``fit``.
        feature_names_in_: Names of the columns of ``X`` seen at ``fit``
            (string column names only).

    Examples:
        >>> import numpy as np
        >>> import pandas as pd
        >>> dates = pd.date_range('2024-01-01', periods=5, freq='MS', name='date')
        >>> X = pd.DataFrame({'x': [1.0, 2.0, 3.0, 4.0, 5.0]}, index=dates)
        >>> y = pd.Series([10, 20, 30, 40, 50], index=dates, name='y')
        >>> step = MaskUnpublishedTarget(gap=2)
        >>> X_t, y_t = step.fit_transform(X, y)
        >>> y_t.tolist(), step.cutoff_.strftime('%Y-%m-%d')
        ([10.0, 20.0, 30.0, nan, nan], '2024-03-01')
        >>> step.transform(X) is X
        True

        Panel: one cutoff for all the entities, an entity stopped earlier
        keeps its published targets.

        >>> index = pd.MultiIndex.from_arrays(
        ...     [['A', 'A', 'A', 'B', 'B'], dates[[0, 1, 2, 0, 1]]], names=['entity', 'date'])
        >>> X_panel = pd.DataFrame({'x': np.arange(5.0)}, index=index)
        >>> y_panel = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0], index=index)
        >>> MaskUnpublishedTarget(gap=1).fit_transform(X_panel, y_panel)[1].tolist()
        [1.0, 2.0, nan, 4.0, 5.0]
    """

    # Initialisation des paramètres
    def __init__(self, gap: int = 0):
        self.gap = gap

    # Apprentissage : dernière date gardée et colonnes d'entrée
    def _fit(self, X: Any, y: Any = None) -> "MaskUnpublishedTarget":
        """Read the grid of the dates of ``X`` and the last date whose target is kept.

        Args:
            X: Features indexed by dates (``DatetimeIndex``) or by
                ``(entity..., date)`` (``MultiIndex`` whose last level holds
                the dates).
            y: Target, ignored: the cutoff depends on the dates only.

        Returns:
            self

        Raises:
            ValueError: If ``gap`` is not a non-negative integer, if a date or
                an entity label is missing, if the grid cannot be read or the
                last date is off it (``gap`` > 0), or if every row would lose
                its target.
            TypeError: If the dates of ``X`` are not ``datetime64``.
        """
        # Vérification du paramètre
        if isinstance(self.gap, (bool, np.bool_)) or not isinstance(self.gap, (int, np.integer)) or self.gap < 0:
            raise ValueError(f"gap must be a non-negative integer, got {self.gap!r}")
        # Dates et codes d'entité des lignes
        dates, codes = self._row_dates(X)
        # Colonnes d'entrée, pour les noms de sortie
        if np.ndim(X) == 2:
            validate_data(self, X, reset=True, skip_check_array=True)

        # Cas d'un écart nul : aucune grille requise, dernière date gardée
        last = dates.max()
        if self.gap == 0:
            self.freq_ = None
            self.cutoff_ = last
            return self

        # Grille commune aux entités, lue sur leurs dates distinctes
        freq = detect_common_frequency(dates, codes)
        if freq is None:
            raise ValueError(
                f"The grid frequency of the dates of X cannot be read, while gap={self.gap} counts grid "
                f"dates; {_GRID_HINT}"
            )
        # Dates de grille de la dernière date à gap pas avant elle
        grid = pd.date_range(end=last, periods=self.gap + 1, freq=to_pandas_freq(freq))
        # Cas d'une dernière date hors de la grille détectée
        if grid[-1] != last:
            raise ValueError(f"The last date of X, {last}, is not on its '{freq}' grid; {_GRID_HINT}")
        cutoff = as_exact_unit(grid[0], dates.unit)

        # Refus d'un masque qui viderait l'entraînement de toute cible
        if not (dates <= cutoff).any():
            raise ValueError(
                f"gap={self.gap} hides the target of every row of X: its dates run from {dates.min()} "
                f"to {last}, the targets kept would end on {cutoff}"
            )
        self.freq_ = freq
        self.cutoff_ = cutoff
        return self

    # Passe d'entraînement : cibles postérieures à la coupure masquées
    def fit_transform(self, X: Any, y: Any = None) -> Any:
        """Fit, then hide the targets dated after ``cutoff_`` (training pass).

        Args:
            X: Features indexed by dates or by ``(entity..., date)``.
            y: Target (Series, DataFrame or array), optional, matched with
                the rows of ``X`` by position.

        Returns:
            ``X`` unchanged if ``y`` is None, the pair ``(X, y_masked)``
            otherwise: a copy of ``y``, in its own type, with ``NaN`` on the
            rows dated after ``cutoff_`` (a target that is not a float
            becomes ``float64``).

        Raises:
            ValueError: If ``X`` and ``y`` differ in length, or as ``fit``.

        Examples:
            >>> import pandas as pd
            >>> dates = pd.date_range('2024-01-01', periods=3, freq='D')
            >>> X = pd.DataFrame({'x': [1.0, 2.0, 3.0]}, index=dates)
            >>> MaskUnpublishedTarget(gap=1).fit_transform(X, [1, 2, 3])[1].tolist()
            [1.0, 2.0, nan]
        """
        # Entraînement
        self.fit(X, y)
        if y is None:
            return X
        # Vérification de l'appariement par position
        if len(X) != len(y):
            raise ValueError(f"X and y must have the same length, got {len(X)} and {len(y)}")
        # Lignes dont la cible n'est pas encore publiée
        dates, _ = self._row_dates(X)
        hidden = np.asarray(dates > self.cutoff_)
        return X, self._hide(y, hidden)

    # Passes de prédiction et de score : entrées rendues telles quelles
    def _transform(self, X: Any, y: Any = None) -> Any:
        """Return the inputs unchanged (prediction and score passes).

        Args:
            X: Features.
            y: Observed target, optional, returned as is.

        Returns:
            ``X`` if ``y`` is None, the pair ``(X, y)`` otherwise.
        """
        check_is_fitted(self)
        return X if y is None else (X, y)

    # Sorties dans les types d'entrée : configuration de sortie sans effet
    def set_output(self, *, transform: Any = None) -> "MaskUnpublishedTarget":
        """Accept an output configuration and ignore it.

        The step returns its inputs in their own types; it accepts
        ``set_output`` so that ``XYPipeline.set_output`` can configure the
        other steps.

        Args:
            transform: Output container requested (``'pandas'``,
                ``'default'``...), ignored.

        Returns:
            self

        Examples:
            >>> step = MaskUnpublishedTarget()
            >>> step.set_output(transform='pandas') is step
            True
        """
        return self

    # Méthode auxiliaire de lecture des dates et des codes d'entité des lignes
    @staticmethod
    def _row_dates(X: Any) -> Tuple[pd.DatetimeIndex, np.ndarray]:
        """Read the date and the entity code of each row of ``X`` on its index.

        Args:
            X: Features indexed by dates or by ``(entity..., date)``.

        Returns:
            The date of each row and its integer entity code (a single code
            for a time series).

        Raises:
            TypeError: If ``X`` has no index or its dates are not
                ``datetime64``.
            ValueError: If a date or an entity label is missing, or if ``X``
                has no row.
        """
        # Index porteur des dates
        index: Optional[pd.Index] = getattr(X, 'index', None)
        if not isinstance(index, pd.Index):
            raise TypeError(
                f"X must be a pandas object indexed by dates or by (entity..., date), got {type(X).__name__}"
            )
        # Dates : dernier niveau d'un panel, index d'une série
        dates = index.get_level_values(-1) if isinstance(index, pd.MultiIndex) else index
        # Cas de dates en périodes ou d'un autre type que datetime64
        if isinstance(dates, pd.PeriodIndex):
            raise TypeError("The dates of X are periods: convert them with to_timestamp() first")
        if not isinstance(dates, pd.DatetimeIndex):
            raise TypeError(f"The dates of X must be datetime64, got {dates.dtype}")
        # Cas de données vides ou de dates manquantes
        if len(dates) == 0:
            raise ValueError("X has no row")
        if dates.hasnans:
            raise ValueError("The dates of X must not be missing (NaT)")
        # Étiquettes d'entité renseignées, puis codes entiers
        check_entity_labels(index)
        codes, _ = get_entity_codes(index)
        return dates, codes

    # Méthode auxiliaire de masquage des cibles, quel que soit le type
    @staticmethod
    def _hide(y: Any, hidden: np.ndarray) -> Any:
        """Return a copy of ``y`` with ``NaN`` on the rows flagged by ``hidden``.

        Args:
            y: Target (Series, DataFrame or array).
            hidden: Boolean flag of the rows to hide, by position.

        Returns:
            A copy of ``y`` in its own type; the columns that are not floats
            become ``float64``.
        """
        # Cas d'une série ou d'un DataFrame pandas
        if isinstance(y, pd.Series):
            masked = y.copy() if pd.api.types.is_float_dtype(y.dtype) else y.astype(np.float64)
            masked.iloc[hidden] = np.nan
            return masked
        if isinstance(y, pd.DataFrame):
            # Colonnes à convertir en flottants : celles qui ne le sont pas
            casts = {
                column: np.float64
                for column, dtype in y.dtypes.items()
                if not pd.api.types.is_float_dtype(dtype)
            }
            masked = y.astype(casts) if casts else y.copy()
            masked.iloc[hidden, :] = np.nan
            return masked
        # Cas d'un tableau : copie inscriptible en flottants
        values = np.asarray(y)
        masked = np.array(values, dtype=values.dtype if np.issubdtype(values.dtype, np.floating) else np.float64)
        masked[hidden] = np.nan
        return masked
