"""Preparation of a regular grid before the adapters, end to end.

A raw monthly panel (publication dates varying within the month, one country dated at
month ends, one duplicated release) is diagnosed with ``diagnose_grid``, refused by the
adapters with a message pointing to the preparation helpers, snapped with
``snap_to_grid``, turned into a supervised set, and evaluated by ``cross_val_score``
with ``SktimeAdapter(YfromX(Ridge()))`` and a row-wise ``DartsAdapter``. The same
recipe applied to the rows to predict keeps one prediction per row.
"""
import numpy as np
import pandas as pd
import pytest

pytest.importorskip('sktime')
pytest.importorskip('darts')

from darts.models import LinearRegressionModel  # noqa: E402
from sklearn.linear_model import Ridge  # noqa: E402
from sklearn.model_selection import cross_val_score  # noqa: E402
from sktime.forecasting.compose import YfromX  # noqa: E402

from tsforecast.adapters import DartsAdapter, SktimeAdapter  # noqa: E402
from tsforecast.crossvals import PanelOutOfSampleSplit  # noqa: E402
from tsforecast.utils.frequency import diagnose_grid, snap_to_grid  # noqa: E402

# Horizon de prévision, en mois
_H = 2


# Fonction de construction du panel brut
def _raw_panel() -> pd.DataFrame:
    """Raw monthly panel: FR and IT published between the 2nd and the 9th, DE dated at month ends."""
    frames = {}
    # Parcours des pays : dates de publication et valeurs d'un pays
    for seed, country in enumerate(['FR', 'DE', 'IT']):
        rng = np.random.default_rng(seed)
        months = pd.date_range('2019-01-01', periods=48, freq='MS', name='date')
        # Dates brutes : fin de mois pour DE, jour de publication variable pour les autres
        if country == 'DE':
            dates = months + pd.offsets.MonthEnd(0)
        else:
            dates = months + pd.to_timedelta(rng.integers(1, 9, len(months)), unit='D')
        climate = np.sin(np.arange(48) / 5) + rng.normal(0, 0.1, 48)
        frames[country] = pd.DataFrame({
            'climat': climate,
            'production': 100 + 2 * climate + rng.normal(0, 0.2, 48),
        }, index=pd.DatetimeIndex(dates, name='date'))
    return pd.concat(frames, names=['country'])


# Fonction de construction du jeu supervisé
def _supervised(panel: pd.DataFrame):
    """Rows of origin ``t``: covariate known at ``t``, target ``y(t + h)``."""
    by_country = panel.groupby(level='country')
    data = pd.DataFrame({
        'climat': panel['climat'],
        'cible': by_country['production'].shift(-_H),
    }).dropna()
    return data[['climat']], data['cible']


class TestGridPreparation:
    """Diagnose, refuse, snap, then evaluate."""

    def test_raw_panel_has_no_common_grid(self):
        """The diagnosis reads month ends for DE and no position elsewhere."""
        diagnosis = diagnose_grid(_raw_panel())
        assert diagnosis.entities.loc['DE', 'frequency'] == 'ME'
        assert diagnosis.frequency is None and not diagnosis.is_regular

    @pytest.mark.parametrize('adapter', [
        SktimeAdapter(YfromX(Ridge())),
        DartsAdapter(LinearRegressionModel(lags=None, lags_future_covariates=[0])),
    ], ids=['sktime', 'darts'])
    def test_adapters_refuse_the_raw_panel_with_a_hint(self, adapter):
        """The error names the preparation helpers."""
        X, y = _supervised(_raw_panel())
        with pytest.raises(ValueError, match='snap_to_grid'):
            adapter.fit(X, y)

    def test_snapped_panel_is_regular(self):
        """After snapping on ``'MS'`` every country is on the same complete grid."""
        diagnosis = diagnose_grid(snap_to_grid(_raw_panel(), 'MS'))
        assert diagnosis.frequency == 'MS' and diagnosis.is_regular

    @pytest.mark.parametrize('adapter', [
        SktimeAdapter(YfromX(Ridge())),
        DartsAdapter(LinearRegressionModel(lags=None, lags_future_covariates=[0])),
    ], ids=['sktime', 'darts'])
    def test_cross_validation_on_the_snapped_panel(self, adapter):
        """``cross_val_score`` runs on the supervised set built from the snapped panel."""
        X, y = _supervised(snap_to_grid(_raw_panel(), 'MS'))
        cv = PanelOutOfSampleSplit(n_splits=3, test_size=3, gap=_H)
        scores = cross_val_score(adapter, X, y, cv=cv, scoring='neg_mean_absolute_error')
        assert scores.shape == (3,) and np.isfinite(scores).all()

    def test_rows_to_predict_snapped_the_same_way(self):
        """New raw rows snapped on the same grid get one prediction each, in their order."""
        X, y = _supervised(snap_to_grid(_raw_panel(), 'MS'))
        model = SktimeAdapter(YfromX(Ridge())).fit(X, y)
        raw = pd.DataFrame(
            {'climat': [0.1, 0.2, 0.3]},
            index=pd.MultiIndex.from_arrays(
                [['IT', 'FR', 'DE'], pd.to_datetime(['2023-01-06', '2023-01-04', '2023-01-31'])],
                names=['country', 'date'],
            ),
        )
        new = snap_to_grid(raw, 'MS')
        assert new.index.get_level_values('date').strftime('%Y-%m').unique().tolist() == ['2023-01']
        assert model.predict(new).shape == (3,)

    def test_duplicated_release_is_refused(self):
        """Two releases of one month cannot be snapped: they must be aggregated first."""
        panel = _raw_panel()
        extra = panel.loc[[('FR', panel.loc['FR'].index[0])]].rename(
            index={panel.loc['FR'].index[0]: panel.loc['FR'].index[0] + pd.Timedelta(days=15)}, level='date'
        )
        with pytest.raises(ValueError, match="same period of the 'MS' grid: \\('FR'"):
            snap_to_grid(pd.concat([panel, extra]), 'MS')
