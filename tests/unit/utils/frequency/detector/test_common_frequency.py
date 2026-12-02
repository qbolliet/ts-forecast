"""Tests for ``detect_common_frequency`` (``utils/frequency/utils.py``).

The grid shared by the entities of a panel, each detected on its own distinct
dates: common grids (staggered entities, holes, rows in any order), entities
with a single date ignored, no detectable grid, entities on different grids,
misaligned inputs and the resolution of the dates.
"""
# Importation des modules
import numpy as np
import pandas as pd
import pytest

from tests.support.perturbations import DATETIME_UNITS
from tsforecast.utils.frequency import detect_common_frequency


class TestDetectCommonFrequency:
    """Common grid of several entities."""

    def test_single_series(self):
        dates = pd.date_range('2024-01-31', periods=6, freq='ME')
        assert detect_common_frequency(dates, np.zeros(6, dtype=int)) == 'ME'

    def test_staggered_entities_in_any_order(self):
        first = pd.date_range('2020-01-01', periods=8, freq='QS')
        second = pd.date_range('2021-07-01', periods=3, freq='QS')
        dates = first.append(second)[::-1]
        codes = np.array([0] * 8 + [1] * 3)[::-1]
        assert detect_common_frequency(dates, codes) == 'QS-JAN'

    def test_single_date_entities_are_ignored(self):
        dates = pd.date_range('2024-01-01', periods=4, freq='D').append(pd.DatetimeIndex(['2024-02-01']))
        assert detect_common_frequency(dates, np.array([0, 0, 0, 0, 1])) == 'D'

    def test_no_detectable_grid(self):
        dates = pd.DatetimeIndex(['2024-01-01', '2024-03-05'])
        assert detect_common_frequency(dates, np.array([0, 1])) is None
        assert detect_common_frequency(dates[:0], np.array([], dtype=int)) is None

    def test_entities_on_different_grids(self):
        dates = pd.date_range('2024-01-01', periods=3, freq='MS').append(
            pd.date_range('2024-01-31', periods=3, freq='ME')
        )
        with pytest.raises(ValueError, match='not on a common time grid'):
            detect_common_frequency(dates, np.array([0] * 3 + [1] * 3))

    def test_misaligned_inputs(self):
        with pytest.raises(ValueError, match='same length'):
            detect_common_frequency(pd.date_range('2024-01-01', periods=3, freq='D'), np.zeros(2, dtype=int))

    @pytest.mark.parametrize('unit', DATETIME_UNITS)
    def test_resolution(self, unit):
        dates = pd.date_range('2024-01-31', periods=6, freq='ME').as_unit(unit)
        assert detect_common_frequency(dates, np.array([0, 0, 0, 1, 1, 1])) == 'ME'
