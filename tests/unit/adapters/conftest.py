"""Shared fixtures of the ``tsforecast.adapters`` unit tests.

The origin-indexed datasets of the adapter contract (``adapter_series``,
``adapter_panel``, ``adapter_unbalanced_panel``).
"""
import pytest

from tests.support.datasets import build_adapter_panel, build_adapter_series


@pytest.fixture
def adapter_series():
    """``(X, y)``: 36 month starts from 2020-01, columns ``x1``, ``x2``, ``y = 2·x1 − x2 + noise``."""
    return build_adapter_series()


@pytest.fixture
def adapter_panel():
    """``(X, y)``: entities ``A``, ``B``, ``C`` over 36 month starts, same relation."""
    return build_adapter_panel(balanced=True)


@pytest.fixture
def adapter_unbalanced_panel():
    """``(X, y)``: ``B`` starts six months and ``C`` three months after ``A``, common end."""
    return build_adapter_panel(balanced=False)
