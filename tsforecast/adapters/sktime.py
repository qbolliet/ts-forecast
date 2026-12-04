"""Sklearn adapter for sktime forecasters: ``SktimeAdapter``.

The wrapped forecaster predicts the rows of ``X``: the forecasting horizon is
made of the dates of these rows, as absolute dates, never of a user parameter.
Time series and panels (entity levels, then a date level) are passed to sktime
in its native formats, and the predictions are returned as an array in the row
order of ``X``. The last training rows without target (targets not yet
published, hidden by ``MaskUnpublishedTarget``) end the target history and give
their features as the known covariates of the first forecast steps.
"""
# Importation des modules
# Modules de base
from contextlib import contextmanager
from typing import Any, Iterator, List, Tuple, Union

# Modules de manipulation de données
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.utils.validation import check_is_fitted

# tsforecast
from tsforecast.adapters._base import (
    TemporalLayout,
    _preview,
    check_adapter_input,
    check_regular_grid,
    find_trailing_rows,
    restore_row_order,
    steps_between,
)
from tsforecast.utils._optional import import_optional
from tsforecast.utils.frequency import to_pandas_freq

# Extra installant sktime
_EXTRA = "adapters-sktime"
# Nom de la colonne de cible transmise à sktime quand la cible n'a pas de nom
_DEFAULT_TARGET_NAME = "target"
# Nombre de dates d'entraînement dont sktime a besoin pour lire la fréquence d'une entité de panel
_MIN_DATES_PER_ENTITY = 3


# Fonction auxiliaire de lecture d'un tag sktime
def _tag(forecaster: Any, name: str, default: Any) -> Any:
    """Read a tag of a sktime forecaster, with a default when the tag is unknown.

    Args:
        forecaster: Sktime forecaster.
        name: Name of the tag (``'capability:exogenous'``, ...).
        default: Value returned when the forecaster does not define the tag.

    Returns:
        The value of the tag, or ``default``.
    """
    return forecaster.get_tag(name, tag_value_default=default, raise_error=False)


# Fonction auxiliaire : bornes temporelles et nombre de lignes de chaque entité
def _entity_bounds(layout: TemporalLayout) -> Tuple[pd.DatetimeIndex, pd.DatetimeIndex, np.ndarray]:
    """Return the first date, the last date and the row count of each entity, in code order.

    Args:
        layout: Temporal and entity structure of the rows.

    Returns:
        Triple ``(first, last, counts)``: first and last date of each entity
        and its number of rows, indexed by entity code.
    """
    first = pd.Series(layout.dates).groupby(layout.codes, sort=True).min()
    return (
        pd.DatetimeIndex(first),
        layout.last_dates(),
        np.bincount(layout.codes, minlength=layout.n_entities),
    )


# Fonction auxiliaire : index d'origine des entités, un libellé par code
def _entity_labels(index: pd.Index, layout: TemporalLayout) -> pd.Index:
    """Return the entity part of ``index`` for each entity code (dtypes of the input kept).

    Args:
        index: Panel ``MultiIndex`` of the rows described by ``layout``.
        layout: Temporal and entity structure of ``index``.

    Returns:
        Index of the entity levels, one entry per entity code, in code order.
    """
    _, first_rows = np.unique(layout.codes, return_index=True)
    return index[first_rows].droplevel(-1)


# Fonction auxiliaire : index complet de la grille de chaque entité
def _complete_index(index: pd.Index, layout: TemporalLayout) -> pd.Index:
    """Index covering every grid date between the first and the last date of each entity.

    Args:
        index: Index of the rows described by ``layout``.
        layout: Temporal and entity structure of ``index``; its frequency is known.

    Returns:
        A ``DatetimeIndex`` for a time series, or a panel ``MultiIndex`` with
        the names of ``index``, dates in the unit of the input.
    """
    first, last, _ = _entity_bounds(layout)
    grid = pd.date_range(first.min(), last.max(), freq=to_pandas_freq(layout.freq))
    start, stop = grid.get_indexer(first), grid.get_indexer(last)
    # Positions de grille de chaque entité, entité par entité
    positions = np.concatenate([np.arange(a, b + 1) for a, b in zip(start, stop)])
    dates = pd.DatetimeIndex(grid[positions], name=layout.time_name).as_unit(layout.unit)
    if not layout.is_panel:
        return dates
    codes = np.repeat(np.arange(layout.n_entities), stop - start + 1)
    labels = _entity_labels(index, layout).take(codes)
    arrays = [labels.get_level_values(level) for level in range(labels.nlevels)] + [dates]
    return pd.MultiIndex.from_arrays(arrays, names=index.names)


# Fonction auxiliaire : fréquence posée sur un index de dates contigu
def _with_freq(obj: Union[pd.Series, pd.DataFrame], freq: str) -> Union[pd.Series, pd.DataFrame]:
    """Set ``freq`` on the ``DatetimeIndex`` of ``obj`` when its dates are contiguous on the grid.

    Args:
        obj: Series or frame indexed by dates.
        freq: Pandas alias of the grid frequency.

    Returns:
        ``obj`` with ``freq`` set on its index, or ``obj`` unchanged when its
        index is a ``MultiIndex``, has fewer than two dates or skips grid dates.
    """
    dates = obj.index
    if isinstance(dates, pd.MultiIndex) or len(dates) < 2:
        return obj
    if steps_between(dates[:1], dates[-1:], freq)[0] + 1 != len(dates):
        return obj
    return obj.set_axis(pd.DatetimeIndex(dates, freq=to_pandas_freq(freq)), axis=0)


# Gestionnaire de contexte d'explication d'un échec de sktime sur un panel à entités trop courtes
@contextmanager
def _explain_short_entities(forecaster: Any, short_entities: List[tuple]) -> Iterator[None]:
    """Turn a failure of sktime into an explicit ``ValueError`` when panel entities are too short.

    Whether sktime reads the frequency of a short entity depends on the
    forecaster and on the other entities: the calls are attempted, and only
    their failure is rewritten.

    Args:
        forecaster: Forecaster called inside the block.
        short_entities: Keys of the panel entities involved in the call that
            have too few training dates (empty for a time series).

    Yields:
        None: the block calls sktime.

    Raises:
        ValueError: If the block raises a ``TypeError``, a ``ValueError`` or a
            ``NotImplementedError`` while ``short_entities`` is not empty; the
            error of sktime is its cause. Without short entities, that error
            propagates unchanged.
    """
    try:
        yield
    except (TypeError, ValueError, NotImplementedError) as error:
        # Aucune entité trop courte : erreur sans rapport, remontée telle quelle
        if not short_entities:
            raise
        raise ValueError(
            f"{type(forecaster).__name__} failed on a panel where the entities {_preview(short_entities)} have "
            f"fewer than {_MIN_DATES_PER_ENTITY} training dates: sktime reads the frequency of each entity from "
            f"its training dates, which takes {_MIN_DATES_PER_ENTITY} of them. Give every entity at least "
            f"{_MIN_DATES_PER_ENTITY} training dates, or leave these entities out. sktime raised "
            f"{type(error).__name__}: {error}"
        ) from error


# Wrapper des forecasters sktime dans un régresseur sklearn
class SktimeAdapter(RegressorMixin, BaseEstimator):
    """Sklearn regressor predicting the rows of ``X`` with a sktime forecaster.

    Rows are indexed by forecast origin: a ``DatetimeIndex`` for a time series,
    or a ``MultiIndex`` whose last level holds the dates and whose other levels
    identify the entity for a panel. ``fit`` gives the forecaster the training
    target (and ``X`` as exogenous data when the forecaster uses it);
    ``predict`` forecasts the dates of the rows of ``X``, entity by entity, as
    an absolute horizon: a row ``k`` grid steps after the last observed target
    of its entity is a ``k``-step-ahead forecast. Nothing is shifted.

    The last training rows of an entity without target (a target not yet
    published at the end of training, hidden by ``MaskUnpublishedTarget``)
    are not holes: the target history ends at the last observed target, and
    the features of these trailing rows are known covariates, given to the
    forecaster with ``X`` at ``predict``. A forecaster ignoring ``X``
    forecasts as if they were absent.

    The forecaster passed to the constructor is never modified: ``fit`` fits a
    clone stored in ``forecaster_``. Its parameters are tunable through
    ``forecaster__<param>``.

    On a panel, sktime fits a forecaster without native panel support once per
    entity (``NaiveForecaster``, ``YfromX``, ``SARIMAX``...): the model is local
    and an entity unknown at fit cannot be predicted. For a regression of ``y``
    on ``X`` pooled over the entities, use the scikit-learn regressor directly.

    Constraints, each raising an explicit ``ValueError``:

    - the dates must lie on a regular grid (holes are allowed);
    - forecasters needing the horizon at fit (``requires-fh-in-fit``, direct
      reductions) are refused;
    - every entity has at least one observed target;
    - training rows with holes (rows dropped by ``DropNaNTarget``) require a
      forecaster that handles missing values; a forecaster ignoring ``X`` sees
      the holes as missing target values on the complete grid;
    - a forecaster that needs ``X`` on every date between the last observed
      target and the forecast (``capability:non_contiguous_X`` false, e.g.
      ``SARIMAX``) cannot skip a gap absent from ``X`` and from the trailing
      training rows: no value is invented;
    - on a panel, sktime reads the frequency of each entity from its training
      dates, which takes three of them: when the forecaster fails while an
      entity has fewer (``NaiveForecaster``, ``ThetaForecaster``...), ``fit``
      or ``predict`` raises a ``ValueError`` naming the entities. A forecaster
      that does without it (``YfromX``) predicts such entities.

    Args:
        forecaster: Unfitted sktime forecaster.

    Attributes:
        forecaster_: Fitted clone of ``forecaster``.
        target_names_: Names of the target columns given to sktime
            (``'target'`` for an unnamed ``Series``).
        layout_: Temporal layout of the training rows, trailing rows without
            target included (entities, dates, grid frequency).
        n_features_in_: Number of columns of ``X`` seen at fit.
        feature_names_in_: Column names of ``X`` seen at fit.

    Examples:
        >>> import pandas as pd
        >>> from sktime.forecasting.naive import NaiveForecaster
        >>> from tsforecast.adapters import SktimeAdapter
        >>> dates = pd.date_range('2024-01-01', periods=6, freq='MS', name='date')
        >>> X = pd.DataFrame({'x': [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]}, index=dates)
        >>> y = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], index=dates)
        >>> model = SktimeAdapter(NaiveForecaster(strategy='drift')).fit(X.iloc[:3], y.iloc[:3])
        >>> # Rows 3 and 2 months after the last training date, a one-month gap left out
        >>> model.predict(X.iloc[[5, 4]]).round(6)
        array([6., 5.])
    """

    # Initialisation
    def __init__(self, forecaster: Any):
        self.forecaster = forecaster

    # Méthode d'entraînement
    def fit(self, X: pd.DataFrame, y: Any) -> "SktimeAdapter":
        """Fit a clone of the forecaster on the training rows.

        Args:
            X: Features indexed by a ``DatetimeIndex`` or an
                ``(entity..., date)`` ``MultiIndex``, rows in any order.
            y: Target aligned with ``X``: ``Series`` (one target) or
                ``DataFrame`` (several targets).

        Returns:
            The fitted adapter.

        Raises:
            ImportError: If sktime is not installed.
            TypeError: If ``X`` is not a ``DataFrame``, if its dates are not
                ``datetime64``, or if ``forecaster`` is not a sktime forecaster.
            ValueError: If the dates are not on a regular grid (a date off
                the grid included), if the forecaster needs the horizon at fit,
                if an entity has no observed target, if the training rows have
                holes that the forecaster cannot handle, or if the forecaster
                fails while a panel entity has fewer than three training dates.
        """
        # Importation de sktime
        base = import_optional("sktime.forecasting.base", _EXTRA)
        # Vérification des entrées X et y
        X, y, layout = check_adapter_input(self, X, y, reset=True)
        # Vérification de la grille : fréquence lisible, toutes les dates sur la grille
        check_regular_grid(layout, "sktime needs a frequency to forecast the dates of the rows of X")
        # Vérification que le forecaster est un forecaster sktime, puis copie non ajustée
        if not isinstance(self.forecaster, base.BaseForecaster):
            raise TypeError(
                f"forecaster must be a sktime forecaster, got {type(self.forecaster).__name__}"
            )
        forecaster = clone(self.forecaster)
        # Vérification de l'horizon
        if _tag(forecaster, "requires-fh-in-fit", False):
            raise ValueError(
                f"{type(forecaster).__name__} needs the forecasting horizon at fit; "
                "the horizon of SktimeAdapter is only known at predict (dates of the rows of X)"
            )
        # Forecaster qui ignore X : X jamais transmis
        uses_X = bool(_tag(forecaster, "capability:exogenous", True))

        # Lignes finales sans cible : fin de l'historique à la dernière cible observée
        trailing = find_trailing_rows(layout, y)
        if trailing.empty.size:
            entities = [layout.entities[code] for code in trailing.empty]
            whose = f"The entities {_preview(entities)} have" if layout.is_panel else "y has"
            raise ValueError(f"{whose} no observed target: nothing to forecast from")
        # Lignes ajustées par sktime et covariables connues des lignes finales
        kept = ~trailing.trailing
        X_known = X.iloc[trailing.trailing].sort_index() if uses_X and trailing.any else None
        X, y, layout_all, layout = X.iloc[kept], y.iloc[kept], layout, layout.select(kept)

        # Cible au format sktime : DataFrame, colonnes mémorisées pour la sortie
        target_ndim = y.ndim
        if isinstance(y, pd.Series):
            y = y.to_frame(_DEFAULT_TARGET_NAME if y.name is None else y.name)

        # Lignes triées par entité puis par date, X et y de la même façon
        y_fit = y.sort_index()
        X_fit = X.sort_index() if uses_X else None

        # Trous dans la grille d'une entité : dates manquantes
        first, last, n_rows = _entity_bounds(layout)
        first_to_last = steps_between(first, last, layout.freq) + 1
        holes = first_to_last > n_rows
        if holes.any():
            if not _tag(forecaster, "capability:missing_values", False):
                entities = [layout.entities[code] for code in np.flatnonzero(holes)]
                rows = f"of the entities {_preview(entities)} " if layout.is_panel else ""
                raise ValueError(
                    f"The training rows {rows}do not cover every date of the "
                    f"'{layout.freq}' grid, and {type(forecaster).__name__} does not handle missing "
                    "values: train on contiguous rows"
                )
            # Forecaster sans X : cible manquante déclarée sur la grille complète
            if not uses_X:
                y_fit = y_fit.reindex(_complete_index(y.index, layout)).sort_index()

        if not layout.is_panel:
            y_fit = _with_freq(y_fit, layout.freq)
            X_fit = None if X_fit is None else _with_freq(X_fit, layout.freq)
        # Nombre de dates de chaque entité vues par sktime : la grille complète quand les trous sont
        # déclarés manquants, les lignes d'entraînement sinon
        seen = first_to_last if holes.any() and not uses_X else n_rows
        # Entités de panel trop courtes pour la lecture de leur fréquence
        short_entities = (
            [layout.entities[code] for code in np.flatnonzero(seen < _MIN_DATES_PER_ENTITY)]
            if layout.is_panel
            else []
        )
        with _explain_short_entities(forecaster, short_entities):
            forecaster.fit(y=y_fit, X=X_fit)

        # Attributs ajustés, posés une fois l'ajustement réussi
        self.forecaster_ = forecaster
        self.layout_ = layout_all
        self.target_names_ = list(y.columns)
        self._target_ndim = target_ndim
        self._short_entities = short_entities
        # Dernière cible observée par code d'entité, covariables des lignes finales
        self._last_target_dates = trailing.last_target_dates
        self._known_X = X_known
        return self

    # Contrôle des dates de X exigées par un forecaster à X contigu
    def _check_contiguous_X(self, dates: pd.DatetimeIndex, codes: np.ndarray) -> None:
        """Refuse rows of ``X`` that leave grid dates without ``X`` after the last observed target.

        Args:
            dates: Dates of the rows given to sktime: the rows to predict and
                the trailing training rows added as known covariates.
            codes: Training entity code of each of these rows.

        Raises:
            ValueError: If an entity has no row on a grid date between its last
                observed target and its last date to predict.
        """
        # Extraction de la fréquence et de la dernière cible observée de chaque ligne
        freq = self.layout_.freq
        last_target = self._last_target_dates[codes]
        # Par entité : nombre de lignes postérieures à la dernière cible observée et dernière date
        after = np.asarray(dates > last_target)
        n_after = np.bincount(codes[after], minlength=self.layout_.n_entities)
        last_rows = pd.Series(dates).groupby(codes, sort=True).max()
        present = last_rows.index.to_numpy()
        # Fin de l'historique de cible des entités présentes
        target_end = self._last_target_dates[present]
        # Nombre de pas entre la dernière cible observée et la dernière date à prévoir
        needed = np.maximum(steps_between(target_end, pd.DatetimeIndex(last_rows), freq), 0)
        incomplete = np.flatnonzero(n_after[present] < needed)
        # Cas d'une entité à qui manquent des dates de X : la première nommée
        if incomplete.size:
            position = incomplete[0]
            code = present[position]
            # Dates de grille attendues et dates absentes
            expected = pd.date_range(
                target_end[position], last_rows.iloc[position], freq=to_pandas_freq(freq)
            )[1:]
            missing = expected.difference(dates[codes == code])
            entity = self.layout_.entities[code]
            where = f" for entity {entity!r}" if self.layout_.is_panel else ""
            raise ValueError(
                f"{type(self.forecaster_).__name__} needs X on every date between the end of "
                f"training and the forecast date, but X has no row{where} on "
                f"{_preview(missing.strftime('%Y-%m-%d %H:%M:%S'))}; no value is invented for "
                "them: use a forecaster that accepts non-contiguous X (YfromX, ...), no gap, or keep "
                "the rows of the gap in training with their target hidden (MaskUnpublishedTarget)"
            )

    # Lignes finales d'entraînement à joindre aux lignes à prévoir
    def _known_rows(self, layout: TemporalLayout, codes: np.ndarray) -> Tuple[pd.DataFrame, np.ndarray]:
        """Select the trailing training rows that sktime reads as known covariates.

        A trailing row is kept when its entity has rows to predict, when it is
        dated up to the last of them, and when ``X`` has no row on its date.

        Args:
            layout: Temporal and entity structure of the rows to predict.
            codes: Training entity code of each row to predict.

        Returns:
            The kept trailing rows of ``X`` seen at fit (empty without any)
            and their training entity codes.
        """
        # Cas sans ligne finale mémorisée
        if self._known_X is None:
            return pd.DataFrame(), np.empty(0, dtype=np.intp)
        # Disposition des lignes finales et code d'entraînement de chacune
        known = self._known_X
        known_layout = TemporalLayout.from_index(known.index, detect_freq=False)
        known_codes = self.layout_.match_entities(known_layout)
        # Dernière date à prévoir par code d'entraînement (NaT sans ligne à prévoir)
        last_rows = pd.Series(layout.dates).groupby(codes, sort=True).max().reindex(range(self.layout_.n_entities))
        last_rows = pd.DatetimeIndex(last_rows)
        # Lignes des entités à prévoir, datées au plus tard de leur dernière date à prévoir
        keep = np.asarray(known_layout.dates <= last_rows[known_codes])
        # Dates déjà portées par une ligne à prévoir de la même entité
        keys = pd.MultiIndex.from_arrays([known_codes, known_layout.dates])
        given = pd.MultiIndex.from_arrays([codes, layout.dates])
        keep &= ~keys.isin(given)
        return known.iloc[keep], known_codes[keep]

    # Prévision entité par entité par les forecasters vectorisés de sktime
    def _predict_per_entity(
        self,
        X: pd.DataFrame,
        layout: TemporalLayout,
        codes: np.ndarray,
        columns: List[Any],
        known: Tuple[pd.DataFrame, np.ndarray],
    ) -> np.ndarray:
        """Forecast each entity of ``X`` with its own dates and features.

        Args:
            X: Features of the rows to predict.
            layout: Temporal and entity structure of ``X``.
            codes: Training entity code of each row of ``X``.
            columns: Target columns to extract from the sktime forecasts.
            known: Trailing training rows given as known covariates and their
                training entity codes (see ``_known_rows``).

        Returns:
            Predictions of shape ``(len(X), len(columns))``, in the order of
            the rows of ``X``.
        """
        # Importation de l'horizon de prévision de sktime
        ForecastingHorizon = import_optional("sktime.forecasting.base", _EXTRA).ForecastingHorizon
        # Extraction des prédicteurs
        table = self.forecaster_.forecasters_
        # Lignes finales jointes et leurs dates
        known_X, known_codes = known
        known_dates = (
            pd.DatetimeIndex(known_X.index.get_level_values(-1)) if len(known_X) else pd.DatetimeIndex([])
        )
        # Initialisation des prévisions, de forme (lignes de X, cibles)
        result = np.empty((len(X), len(columns)))
        # Parcours des entités à prévoir : prévisions de leurs lignes, dans l'ordre de X
        for code in np.unique(layout.codes):
            rows = np.flatnonzero(layout.codes == code)
            rows = rows[np.argsort(layout.dates[rows])]
            dates = pd.DatetimeIndex(layout.dates[rows], name=layout.time_name)
            # Covariables de l'entité : lignes finales jointes puis lignes à prévoir, par date
            extra = np.flatnonzero(known_codes == codes[rows[0]])
            parts = [X.iloc[rows].set_axis(dates, axis=0)]
            if extra.size:
                extra_dates = pd.DatetimeIndex(known_dates[extra], name=layout.time_name)
                parts.insert(0, known_X.iloc[extra].set_axis(extra_dates, axis=0))
            X_entity = _with_freq(pd.concat(parts).sort_index(), self.layout_.freq)
            # Création de l'horizon de prédiction
            fh = ForecastingHorizon(dates, is_relative=False, freq=self.layout_.freq)
            # Ligne de la table des forecasters : clé simple ou tuple selon les niveaux d'entité
            entity = self.layout_.entities[codes[rows[0]]]
            cells = table.loc[entity[0] if len(entity) == 1 else entity]
            # Concaténation des prédictions
            with _explain_short_entities(self.forecaster_, [entity] if entity in self._short_entities else []):
                forecasts = pd.concat([cell.predict(fh=fh, X=X_entity) for cell in cells], axis=1)
            result[rows] = restore_row_order(forecasts[columns].to_numpy(), forecasts.index, dates)
        return result

    # Méthode de prédiction
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Forecast the dates of the rows of ``X``.

        Args:
            X: Features of the rows to predict, with the columns seen at fit;
                rows in any order, entities known at fit.

        Returns:
            Predictions in the row order of ``X``: shape ``(n_samples,)`` for a
            ``Series`` target, ``(n_samples, n_targets)`` for a ``DataFrame``.

        Raises:
            ImportError: If sktime is not installed.
            NotFittedError: If the adapter is not fitted.
            ValueError: If an entity is unknown at fit, if the columns differ
                from those seen at fit, if a date is off the training grid, if
                the forecaster needs ``X`` on dates absent from ``X`` and from
                the trailing training rows, or if it fails while a panel entity
                has fewer than three training dates.
        """
        # Vérification que l'estimateur est entraîné
        check_is_fitted(self)
        # Importation de l'horizon de prédiction
        ForecastingHorizon = import_optional("sktime.forecasting.base", _EXTRA).ForecastingHorizon
        # Vérification de l'entrée X et de ses dates sur la grille d'entraînement
        X, _, layout = check_adapter_input(self, X, reset=False, freq=self.layout_.freq)
        check_regular_grid(layout, "", anchor=self.layout_.dates.min())
        # Nombre de variables à prévoir
        n_targets = len(self.target_names_)
        # Vérification que le jeu de données de prédictions n'est pas vide
        if len(X) == 0:
            return np.empty((0,) if self._target_ndim == 1 else (0, n_targets))

        # Entités inconnues : aucun modèle ajusté pour elles
        codes = self.layout_.match_entities(layout)
        if (codes < 0).any():
            unknown = [layout.entities[code] for code in np.unique(layout.codes[codes < 0])]
            raise ValueError(f"Entities unknown at fit: {_preview(unknown)}")

        # Utilisation de variables exogènes par l'estimateur
        uses_X = bool(_tag(self.forecaster_, "capability:exogenous", True))
        # Lignes finales d'entraînement jointes aux lignes à prévoir, covariables connues
        known = self._known_rows(layout, codes) if uses_X else (pd.DataFrame(), np.empty(0, dtype=np.intp))
        known_X, known_codes = known
        # Vérification de la contiguité des observations de X et des lignes finales
        if uses_X and not _tag(self.forecaster_, "capability:non_contiguous_X", True):
            known_dates = known_X.index.get_level_values(-1) if len(known_X) else layout.dates[:0]
            self._check_contiguous_X(
                pd.DatetimeIndex(layout.dates.append(pd.DatetimeIndex(known_dates))),
                np.concatenate([codes, known_codes]),
            )

        columns = self.target_names_
        dates = layout.dates.unique().sort_values()

        # Lignes de test couvrant toutes les entités ajustées à toutes les dates : un appel sktime
        rectangular = len(X) == self.layout_.n_entities * len(dates)
        if not uses_X or rectangular:
            # Construction du jeu de données de variables exogènes attendues par sktime
            X_sk = None
            if uses_X:
                X_sk = (pd.concat([X, known_X]) if len(known_X) else X).sort_index()
                X_sk = X_sk if layout.is_panel else _with_freq(X_sk, self.layout_.freq)
            # Construction de l'horizon de prédiction
            fh = ForecastingHorizon(dates, is_relative=False, freq=self.layout_.freq)
            # Le predict de sktime mémorise l'horizon dans le forecaster, sans effet sur ses prévisions
            with _explain_short_entities(self.forecaster_, self._short_entities):
                forecasts = self.forecaster_.predict(fh=fh, X=X_sk)
            values = restore_row_order(forecasts[columns].to_numpy(), forecasts.index, X.index)
        # Forecaster vectorisé par sktime : un forecaster ajusté par entité, chacune à ses dates
        elif hasattr(self.forecaster_, "forecasters_"):
            values = self._predict_per_entity(X, layout, codes, columns, known)
        else:
            raise ValueError(
                f"{type(self.forecaster_).__name__} forecasts every entity on the same dates and "
                f"needs X on each of them; X lacks {self.layout_.n_entities * len(dates) - len(X)} "
                "(entity, date) row(s)"
            )
        values = np.asarray(values, dtype=float)
        return values.reshape(len(X)) if self._target_ndim == 1 else values.reshape(len(X), n_targets)
