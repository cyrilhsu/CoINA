"""Communication-native attention primitives for PyTorch."""

from .attention import DomainScorer, LogitAggregator

__all__ = ["DomainScorer", "LogitAggregator"]
