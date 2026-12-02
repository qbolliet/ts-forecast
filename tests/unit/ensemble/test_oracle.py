"""Unit tests of ``tsforecast.ensemble.oracle``: ``oracle_report`` and ``OracleReport``.

Scenarios: cumulative losses and regrets computed by hand on a time series and on
a panel whose rows of a date form one round; shapes, labels and dtypes of the
report; regrets as differences of cumulative losses; invariance to the row
order; one sequence per entity with ``pooling='per_entity'`` (equal to the
report of each entity alone, the same as ``'global'`` on a series, two entity
levels); input validation; resolution of the dates.
"""
import numpy as np
import pandas as pd
import pytest

from tests.support.adapter_cases import expert_forecast_data
from tests.support.perturbations import DATETIME_UNITS, datetime_units, shuffle_rows, with_datetime_resolution
from tsforecast.ensemble import OracleReport, oracle_report

# Dates mensuelles du jeu calculé à la main
DATES = pd.date_range('2024-01-01', periods=3, freq='MS', name='date')


# Fonction du jeu calculé à la main sur une série
def _hand_series():
    """Two experts and a target on three dates (oracles derived by hand)."""
    forecasts = pd.DataFrame({'low': [0.0, 1.0, 2.0], 'high': [2.0, 3.0, 3.0]}, index=DATES)
    y = pd.Series([1.0, 1.0, 3.0], index=DATES)
    return forecasts, y


# Fonction de la prévision moyenne des experts d'un jeu
def _mean_prediction(forecasts):
    """Equal-weight forecast of the experts, a stand-in for an aggregation."""
    return forecasts.mean(axis=1)


class TestHandComputed:
    """Cumulative losses and regrets derived by hand."""

    def test_series(self):
        forecasts, y = _hand_series()
        report = oracle_report(forecasts, y, prediction=[1.0, 2.0, 2.0])
        assert isinstance(report, OracleReport) and report.loss == 'mse'
        # Pertes des oracles par date : (1, 0, 1), (1/9, 4/9, 4/9), écarts linéaires
        linear = forecasts.to_numpy() @ np.array([28 / 29, 7 / 29]) - y.to_numpy()
        expected = pd.DataFrame(
            {
                'aggregation': [0.0, 1.0, 2.0],
                'expert': [1.0, 1.0, 2.0],
                'convex': [1 / 9, 5 / 9, 1.0],
                'linear': np.cumsum(linear ** 2),
            },
            index=DATES,
        )
        expected.columns = expected.columns.astype('str')
        pd.testing.assert_frame_equal(report.losses, expected, check_freq=False, rtol=1e-12)
        # Regret final : 2 - 2, 2 - 1, 2 - 25/29
        np.testing.assert_allclose(report.regrets.iloc[-1], [0.0, 1.0, 2.0 - 25 / 29], rtol=1e-12)

    def test_panel_rows_of_a_date_form_one_round(self):
        # Date 1 : cibles 0 (A) et 2 (B), poids ½ chacune ; date 2 : cible 2 (A) ; prévisions 0 et 2
        index = pd.MultiIndex.from_tuples(
            [('A', DATES[0]), ('B', DATES[0]), ('A', DATES[1])], names=['entity', 'date']
        )
        forecasts = pd.DataFrame({'zero': 0.0, 'two': 2.0}, index=index)
        y = pd.Series([0.0, 2.0, 2.0], index=index)
        report = oracle_report(forecasts, y)
        # Prévision convexe 1,5 : w = (1/4, 3/4), pertes par date 1,25 puis 0,25
        np.testing.assert_allclose(report.weights.loc['convex'], [0.25, 0.75], rtol=1e-12)
        np.testing.assert_allclose(report.losses['convex'], [1.25, 1.5], rtol=1e-12)
        assert report.losses.index.equals(pd.DatetimeIndex(DATES[:2], name='date'))
        assert report.regrets is None


class TestReport:
    """Shape, labels and dtypes of the report."""

    def test_labels_and_dtypes(self):
        forecasts, y = expert_forecast_data('series')
        report = oracle_report(forecasts, y, _mean_prediction(forecasts), loss='mae')
        assert report.weights.index.tolist() == ['expert', 'convex', 'linear']
        assert report.weights.index.name == 'oracle' and report.weights.index.dtype == 'str'
        assert report.weights.columns.equals(forecasts.columns)
        assert report.losses.columns.tolist() == ['aggregation', 'expert', 'convex', 'linear']
        assert report.losses.columns.dtype == 'str' and report.regrets.columns.dtype == 'str'
        assert (report.losses.dtypes == 'float64').all() and (report.weights.dtypes == 'float64').all()
        assert report.losses.index.equals(forecasts.index.sort_values())

    def test_regrets_are_differences_of_cumulative_losses(self):
        forecasts, y = expert_forecast_data('panel')
        report = oracle_report(forecasts, y, _mean_prediction(forecasts), loss='pinball', quantile=0.7)
        for kind in ('expert', 'convex', 'linear'):
            np.testing.assert_allclose(
                report.regrets[kind], report.losses['aggregation'] - report.losses[kind], rtol=1e-12
            )
        # Pertes cumulées croissantes, oracle linéaire sous l'oracle convexe sous le meilleur expert
        assert (report.losses.diff().dropna() >= -1e-12).all().all()
        final = report.losses.iloc[-1]
        assert final['linear'] <= final['convex'] + 1e-9 <= final['expert'] + 2e-9

    def test_oracles_without_aggregation(self):
        forecasts, y = expert_forecast_data('series')
        report = oracle_report(forecasts, y)
        assert report.regrets is None and report.losses.columns.tolist() == ['expert', 'convex', 'linear']

    @pytest.mark.parametrize('kind', ['series', 'unbalanced_panel'])
    def test_independent_of_the_row_order(self, kind):
        forecasts, y = expert_forecast_data(kind)
        reference = oracle_report(forecasts, y, _mean_prediction(forecasts))
        shuffled = shuffle_rows(forecasts, seed=3)
        report = oracle_report(shuffled, y, _mean_prediction(forecasts))
        pd.testing.assert_frame_equal(report.weights, reference.weights, rtol=1e-9)
        pd.testing.assert_frame_equal(report.losses, reference.losses, check_freq=False, rtol=1e-9)

    def test_target_as_an_array_or_a_frame(self):
        forecasts, y = _hand_series()
        from_series = oracle_report(forecasts, y)
        from_array = oracle_report(forecasts, y.to_numpy())
        from_frame = oracle_report(forecasts, y.to_frame('cible'))
        pd.testing.assert_frame_equal(from_array.losses, from_series.losses)
        pd.testing.assert_frame_equal(from_frame.losses, from_series.losses)


class TestPerEntity:
    """One sequence per entity with ``pooling='per_entity'``."""

    def test_equal_to_each_entity_alone(self):
        forecasts, y = expert_forecast_data('unbalanced_panel')
        prediction = _mean_prediction(forecasts)
        report = oracle_report(forecasts, y, prediction, pooling='per_entity')
        entity_level = forecasts.index.names[0]
        for entity in forecasts.index.get_level_values(entity_level).unique():
            alone = oracle_report(
                forecasts.xs(entity, level=entity_level),
                y.xs(entity, level=entity_level),
                prediction.xs(entity, level=entity_level),
            )
            np.testing.assert_allclose(report.weights.xs(entity, level=entity_level), alone.weights, atol=1e-9)
            np.testing.assert_allclose(report.regrets.xs(entity, level=entity_level), alone.regrets, rtol=1e-9)
            assert report.losses.xs(entity, level=entity_level).index.equals(alone.losses.index)
        # Niveaux : entité (dtype des données) puis oracle
        assert report.weights.index.names == [entity_level, 'oracle']
        assert report.weights.index.get_level_values(0).dtype == forecasts.index.get_level_values(0).dtype
        assert report.losses.index.names == list(forecasts.index.names)

    def test_a_series_has_a_single_sequence(self):
        forecasts, y = expert_forecast_data('series')
        per_entity = oracle_report(forecasts, y, pooling='per_entity')
        pooled = oracle_report(forecasts, y)
        pd.testing.assert_frame_equal(per_entity.losses, pooled.losses)

    def test_two_entity_levels(self):
        forecasts, y = expert_forecast_data('panel')
        # Second niveau d'entité constant ajouté devant les dates
        index = pd.MultiIndex.from_arrays(
            [forecasts.index.get_level_values(0), ['x'] * len(forecasts), forecasts.index.get_level_values(-1)],
            names=['entity', 'kind', 'date'],
        )
        report = oracle_report(forecasts.set_axis(index), y.set_axis(index), pooling='per_entity')
        assert report.weights.index.names == ['entity', 'kind', 'oracle']
        assert report.losses.index.names == ['entity', 'kind', 'date']


class TestValidation:
    """Invalid inputs raise explicit errors."""

    def test_forecasts_must_be_a_non_empty_frame(self):
        forecasts, y = _hand_series()
        with pytest.raises(TypeError, match='DataFrame'):
            oracle_report(forecasts['low'], y)
        with pytest.raises(ValueError, match='at least one row'):
            oracle_report(forecasts.iloc[:0], y.iloc[:0])

    def test_values_must_be_finite(self):
        forecasts, y = _hand_series()
        with pytest.raises(ValueError, match='forecasts contains non-finite'):
            oracle_report(forecasts.mask(forecasts > 2.5), y)
        with pytest.raises(ValueError, match='y contains non-finite'):
            oracle_report(forecasts, y.where(y < 3.0))
        with pytest.raises(ValueError, match='prediction contains non-finite'):
            oracle_report(forecasts, y, [1.0, np.inf, 2.0])

    def test_target_must_be_aligned(self):
        forecasts, y = _hand_series()
        with pytest.raises(ValueError, match='indexed like'):
            oracle_report(forecasts, y.iloc[:2])
        with pytest.raises(ValueError, match='one value per row'):
            oracle_report(forecasts, [1.0, 2.0])
        with pytest.raises(ValueError, match='single column'):
            oracle_report(forecasts, pd.DataFrame({'a': y, 'b': y}))

    def test_invalid_parameters(self):
        forecasts, y = _hand_series()
        with pytest.raises(ValueError, match='pooling'):
            oracle_report(forecasts, y, pooling='entity')
        with pytest.raises(ValueError, match='quantile'):
            oracle_report(forecasts, y, loss='pinball', quantile=1.5)

    def test_dates_must_be_datetimes_without_duplicates(self):
        forecasts, y = _hand_series()
        with pytest.raises(TypeError, match='datetime64'):
            oracle_report(forecasts.reset_index(drop=True), y.to_numpy())
        doubled = pd.concat([forecasts, forecasts.iloc[:1]])
        with pytest.raises(ValueError, match='Duplicated'):
            oracle_report(doubled, np.ones(4))


class TestDatetimeResolution:
    """Returned dates keep the unit of the input; the oracles do not depend on it."""

    @pytest.mark.parametrize('unit', DATETIME_UNITS)
    @pytest.mark.parametrize('pooling', ['global', 'per_entity'])
    def test_units(self, unit, pooling):
        forecasts, y = expert_forecast_data('panel')
        reference = oracle_report(forecasts, y, pooling=pooling)
        report = oracle_report(with_datetime_resolution(forecasts, unit), with_datetime_resolution(y, unit),
                               pooling=pooling)
        np.testing.assert_allclose(report.losses.to_numpy(), reference.losses.to_numpy(), rtol=1e-12)
        assert set(datetime_units(report.losses).values()) == {unit}
