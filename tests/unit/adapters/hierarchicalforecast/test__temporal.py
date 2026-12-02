"""Unit tests of ``tsforecast.adapters.hierarchicalforecast._temporal``.

``temporal_structure`` (summing matrix of one period), ``cross_structure``
(Kronecker product, aggregates first, bottom identity, cross level names),
``read_temporal_index`` and ``detect_fine_frequency`` on an index layout. The
calendar itself is tested with :mod:`tsforecast.utils.time.hierarchy`.
"""
import numpy as np
import pandas as pd
import pytest

from tsforecast.adapters._base import TemporalLayout
from tsforecast.adapters.hierarchicalforecast._structure import tree_structure
from tsforecast.adapters.hierarchicalforecast._temporal import (
    cross_structure,
    detect_fine_frequency,
    parse_temporal_hierarchy,
    read_temporal_index,
    temporal_structure,
)

# Hiérarchie temporelle mensuelle de référence
MONTHLY = {'year': 12, 'quarter': 3, 'month': 1}


class TestTemporalStructure:
    """Summing matrix of one period of the most aggregated level."""

    def test_monthly_structure(self):
        structure = temporal_structure(parse_temporal_hierarchy(MONTHLY))
        assert structure.n_nodes == 17 and structure.n_bottom == 12
        assert structure.node_keys[:6] == ('year-1', 'quarter-1', 'quarter-2', 'quarter-3', 'quarter-4', 'month-1')
        np.testing.assert_array_equal(structure.summing[0], np.ones(12))
        np.testing.assert_array_equal(structure.summing[2], [0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0])
        np.testing.assert_array_equal(structure.summing[5:], np.eye(12))
        assert structure.levels == ('year', 'quarter', 'month')
        assert structure.bottom_is_finest_level()

    def test_tags_name_levels(self):
        structure = temporal_structure(parse_temporal_hierarchy({'year': 4, 'semester': 2, 'quarter': 1}))
        assert {level: len(ids) for level, ids in structure.tags().items()} == {'year': 1, 'semester': 2, 'quarter': 4}


class TestCrossStructure:
    """Kronecker product of a cross-sectional and a temporal structure."""

    @pytest.fixture
    def cross(self):
        temporal = temporal_structure(parse_temporal_hierarchy({'year': 2, 'half': 1}))
        return cross_structure(tree_structure({'a': ['b', 'c'], 'c': ['d', 'e']}), temporal)

    def test_shape_levels_and_bottom_identity(self, cross):
        structure = cross.structure
        assert structure.summing.shape == (15, 6)
        np.testing.assert_array_equal(structure.summing[-6:], np.eye(6))
        assert structure.levels[0] == 'depth_0//year' and structure.levels[-1] == 'depth_2//half'
        assert len(structure.levels) == 6

    def test_rows_are_kronecker_rows(self, cross):
        kron = np.kron(cross.cross_section.summing, temporal_structure(
            parse_temporal_hierarchy({'year': 2, 'half': 1})).summing)
        for pair, position in enumerate(cross.positions):
            np.testing.assert_array_equal(cross.structure.summing[position], kron[pair])
        assert sorted(cross.positions.tolist()) == list(range(15))

    def test_node_keys_and_level_of_each_pair(self, cross):
        position = cross.positions[1 * 3 + 0]
        assert cross.structure.node_keys[position] == ('c', 'year-1')
        assert cross.structure.levels[cross.structure.node_levels[position]] == 'depth_1//year'

    def test_aggregates_ordered_by_cross_level(self, cross):
        aggregates = cross.structure.node_levels[:-6]
        assert np.all(np.diff(aggregates) >= 0)

    def test_positions_are_read_only(self, cross):
        with pytest.raises(ValueError):
            cross.positions[0] = 1


class TestTemporalIndex:
    """Reading of the temporal index level and detection of the fine grid."""

    @staticmethod
    def _layout(levels, dates, names=('entity', 'level', 'date'), entities=None):
        entities = ['A'] * len(levels) if entities is None else entities
        index = pd.MultiIndex.from_arrays([entities, levels, pd.DatetimeIndex(dates)], names=list(names))
        return TemporalLayout.from_index(index, detect_freq=False)

    def test_level_codes_and_default_position(self):
        layout = self._layout(['month', 'month', 'year'], ['2024-01-01', '2024-02-01', '2024-01-01'])
        temporal = read_temporal_index(layout, parse_temporal_hierarchy({'year': 12, 'month': 1}))
        assert temporal.position == 1
        assert temporal.row_levels.tolist() == [1, 1, 0]

    def test_level_by_name_and_position(self):
        spec = parse_temporal_hierarchy({'year': 12, 'month': 1})
        # Niveau temporel en tête de l'index, désigné par son nom ou sa position
        index = pd.MultiIndex.from_arrays(
            [['month', 'year'], ['A', 'A'], pd.DatetimeIndex(['2024-01-01', '2024-01-01'])],
            names=['level', 'entity', 'date'],
        )
        layout = TemporalLayout.from_index(index, detect_freq=False)
        assert read_temporal_index(layout, spec, 'level').row_levels.tolist() == [1, 0]
        assert read_temporal_index(layout, spec, 0).position == 0

    def test_unknown_label(self):
        layout = self._layout(['month', 'week'], ['2024-01-01', '2024-01-01'])
        with pytest.raises(ValueError, match="'week' of the temporal index level 'level'"):
            read_temporal_index(layout, parse_temporal_hierarchy({'year': 12, 'month': 1}))

    def test_no_level_before_the_date(self):
        layout = TemporalLayout.from_index(pd.date_range('2024-01-01', periods=2, freq='MS'))
        with pytest.raises(ValueError, match='before the date level'):
            read_temporal_index(layout, parse_temporal_hierarchy({'year': 12, 'month': 1}))

    def test_fine_frequency_read_on_the_finest_rows(self):
        months = pd.date_range('2024-01-31', periods=12, freq='ME')
        layout = self._layout(['month'] * 12 + ['year'], months.append(months[-1:]), entities=['A'] * 13)
        spec = parse_temporal_hierarchy({'year': 12, 'month': 1})
        temporal = read_temporal_index(layout, spec)
        assert detect_fine_frequency(layout, temporal.row_levels, spec) == 'ME'

    def test_undetectable_fine_frequency(self):
        layout = self._layout(['month', 'year'], ['2024-01-01', '2024-01-01'])
        spec = parse_temporal_hierarchy({'year': 12, 'month': 1})
        temporal = read_temporal_index(layout, spec)
        with pytest.raises(ValueError, match="grid of the finest temporal level 'month' cannot be detected"):
            detect_fine_frequency(layout, temporal.row_levels, spec)
