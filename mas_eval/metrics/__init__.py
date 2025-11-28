"""Metrics engine for evaluating multi-agent systems."""

from mas_eval.metrics.base import MetricPlugin
from mas_eval.metrics.registry import MetricRegistry, register_metric
from mas_eval.metrics.composition import CompositeMetric, aggregate_metrics

__all__ = [
    "MetricPlugin",
    "MetricRegistry",
    "register_metric",
    "CompositeMetric",
    "aggregate_metrics",
]

