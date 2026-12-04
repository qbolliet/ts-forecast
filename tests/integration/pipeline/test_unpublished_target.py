"""Integration tests of ``MaskUnpublishedTarget`` in pseudo-real-time workflows.

Covers the training set of a horizon ``h = 2`` with a target published ``d = 1``
month late: ``XYPipeline([MaskUnpublishedTarget, DropNaNTarget, Ridge])`` with
splitters without gap gives the scores of ``Ridge`` with ``gap = h + d - 1``
(series, panel with an entity stopping earlier, per-entity splitter), the hidden
targets are never read, and the same pipeline fitted on the production data
(targets of the last origins missing) predicts like the pipeline fitted on the
full history.
"""
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.linear_model import Ridge
from sklearn.model_selection import cross_validate

from tsforecast.crossvals import PanelOutOfSampleSplit, PanelOutOfSampleSplitPerEntity, TSOutOfSampleSplit
from tsforecast.xy import DropNaNTarget, MaskUnpublishedTarget, XYPipeline

# Horizon de prévision et délai de publication de la cible, en mois
H, D = 2, 1
# Écart sans fuite entre l'entraînement et la première origine de test
GAP = H + D - 1


# Fonction de construction des données d'une entité
def monthly_data(start: str, end: str, seed: int) -> pd.DataFrame:
    """Monthly production following a business climate indicator three months late."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, end, freq='MS', name='date')
    t = np.arange(len(dates) + 3)
    climate = np.sin(2 * np.pi * t / 30) + rng.normal(0, 0.2, len(t))
    return pd.DataFrame({
        'climat': climate[3:],
        'production': 100 + 0.1 * t[3:] + 3 * climate[:-3] + rng.normal(0, 0.5, len(dates)),
    }, index=dates)


# Fonction de construction du jeu supervisé, cible manquante sur les dernières origines
def supervised(data: pd.DataFrame) -> pd.DataFrame:
    """Rows indexed by origin: features known at ``t``, target ``y(t + h)``; the first row dropped."""
    # Regroupement par entité d'un panel, série telle quelle
    grouped = data.groupby(level='entity') if isinstance(data.index, pd.MultiIndex) else data
    frame = pd.DataFrame({
        'climat': data['climat'],
        'climat_lag1': grouped['climat'].shift(1),
        'production_publiee': grouped['production'].shift(D),
        'cible': grouped['production'].shift(-H),
    })
    return frame.dropna(subset=['climat_lag1', 'production_publiee'])


# Fonction de construction du panel à couvertures différentes
def panel_data() -> pd.DataFrame:
    """Three countries; ``DE`` stops three months earlier, ``IT`` starts two years later."""
    spans = {'FR': ('2015-01-01', '2024-12-01'), 'DE': ('2015-01-01', '2024-09-01'), 'IT': ('2017-01-01', '2024-12-01')}
    frames = {entity: monthly_data(start, end, seed) for seed, (entity, (start, end)) in enumerate(spans.items())}
    return pd.concat(frames, names=['entity'])


# Pipeline masqué de la régression
def masked_ridge() -> XYPipeline:
    """Mask of the unpublished targets, rows without target dropped, then a ridge regression."""
    return XYPipeline([('mask', MaskUnpublishedTarget(gap=GAP)), ('drop', DropNaNTarget()), ('model', Ridge())])


@pytest.fixture(scope='module')
def series_xy():
    """Supervised series with an observed target on every row (training history)."""
    frame = supervised(monthly_data('2015-01-01', '2024-12-01', seed=0)).dropna()
    return frame.drop(columns='cible'), frame['cible']


@pytest.fixture(scope='module')
def panel_xy():
    """Supervised panel with an observed target on every row."""
    frame = supervised(panel_data()).dropna()
    return frame.drop(columns='cible'), frame['cible']


class TestSameScoresAsTheGap:
    """The masked pipeline without gap scores like the regression with ``gap = h + d - 1``."""

    def test_series(self, series_xy):
        X, y = series_xy
        masked = cross_validate(masked_ridge(), X, y, cv=TSOutOfSampleSplit(n_splits=4, test_size=6),
                                scoring='neg_mean_absolute_error')
        gapped = cross_validate(Ridge(), X, y, cv=TSOutOfSampleSplit(n_splits=4, test_size=6, gap=GAP),
                                scoring='neg_mean_absolute_error')
        np.testing.assert_allclose(masked['test_score'], gapped['test_score'])

    @pytest.mark.filterwarnings('ignore:Cannot find test period')
    def test_panel_common_dates(self, panel_xy):
        X, y = panel_xy
        masked = cross_validate(masked_ridge(), X, y, cv=PanelOutOfSampleSplit(n_splits=4, test_size=3),
                                scoring='neg_mean_absolute_error')
        gapped = cross_validate(Ridge(), X, y, cv=PanelOutOfSampleSplit(n_splits=4, test_size=3, gap=GAP),
                                scoring='neg_mean_absolute_error')
        np.testing.assert_allclose(masked['test_score'], gapped['test_score'])

    def test_panel_per_entity(self, panel_xy):
        X, y = panel_xy
        masked = cross_validate(masked_ridge(), X, y, cv=PanelOutOfSampleSplitPerEntity(n_splits=2, test_size=3),
                                scoring='neg_mean_absolute_error')
        gapped = cross_validate(Ridge(), X, y, cv=PanelOutOfSampleSplitPerEntity(n_splits=2, test_size=3, gap=GAP),
                                scoring='neg_mean_absolute_error')
        np.testing.assert_allclose(masked['test_score'], gapped['test_score'])


class TestHiddenTargetsNeverRead:
    """Altering the targets of the last ``gap`` training dates changes no prediction."""

    def test_series_folds(self, series_xy):
        X, y = series_xy
        # Parcours des plis : cibles cachées décalées, mêmes prévisions
        for train, test in TSOutOfSampleSplit(n_splits=4, test_size=6).split(X):
            X_train, y_train = X.iloc[train], y.iloc[train]
            hidden = X_train.index > X_train.index[-1 - GAP]
            reference = masked_ridge().fit(X_train, y_train).predict(X.iloc[test])
            altered = masked_ridge().fit(X_train, y_train.where(~hidden, y_train + 1000.0)).predict(X.iloc[test])
            np.testing.assert_allclose(altered, reference)


class TestProduction:
    """Fitted on the data known at an origin, the pipeline predicts like a fit on the full history."""

    def test_same_prediction_as_the_history_masked(self):
        frame = supervised(monthly_data('2015-01-01', '2024-12-01', seed=0))
        X, y = frame.drop(columns='cible'), frame['cible']
        # Origine de production : dernière ligne ; entraînement sur les lignes antérieures
        X_train, y_train, X_origin = X.iloc[:-1], y.iloc[:-1], X.iloc[[-1]]
        # Données temps réel : cibles des gap dernières lignes encore manquantes
        published = y_train.copy()
        published.iloc[-GAP:] = np.nan
        model = masked_ridge()
        live = clone(model).fit(X_train, published)
        history = clone(model).fit(X_train, y_train)
        np.testing.assert_allclose(live.predict(X_origin), history.predict(X_origin))
        assert live['mask'].cutoff_ == X_train.index[-1 - GAP]
