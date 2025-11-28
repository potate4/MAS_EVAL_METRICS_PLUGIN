"""Metric composition and aggregation utilities."""

from typing import Any, Callable, Dict, List, Optional
import numpy as np
from mas_eval.metrics.base import MetricPlugin


class CompositeMetric(MetricPlugin):
    """A metric that combines multiple other metrics.
    
    This class allows creating composite metrics that aggregate or combine
    the results of multiple base metrics. Useful for creating overall
    scores or weighted combinations of metrics.
    
    Example:
        >>> accuracy = AccuracyMetric()
        >>> cost = CostMetric()
        >>> composite = CompositeMetric(
        ...     metrics=[accuracy, cost],
        ...     aggregation="weighted_mean",
        ...     weights=[0.8, 0.2]
        ... )
    """
    
    def __init__(
        self,
        metrics: List[MetricPlugin],
        aggregation: str = "mean",
        weights: Optional[List[float]] = None,
        name: Optional[str] = None,
        description: Optional[str] = None
    ):
        """Initialize composite metric.
        
        Args:
            metrics: List of MetricPlugin instances to combine.
            aggregation: Aggregation method: "mean", "weighted_mean", "min", "max", "sum".
            weights: Optional weights for weighted aggregation. Must match metrics length.
            name: Optional name override.
            description: Optional description.
        """
        super().__init__(
            name=name or f"composite_{aggregation}",
            description=description or f"Composite metric using {aggregation}"
        )
        self.metrics = metrics
        self.aggregation = aggregation
        self.weights = weights or [1.0] * len(metrics)
        
        if len(self.weights) != len(metrics):
            raise ValueError("Weights length must match metrics length")
    
    def compute(
        self,
        scenario: Dict[str, Any],
        output: Dict[str, Any],
        trace: Dict[str, Any]
    ) -> float:
        """Compute composite metric by aggregating base metrics.
        
        Args:
            scenario: Evaluation scenario.
            output: Agent system output.
            trace: Execution trace.
        
        Returns:
            Aggregated metric value.
        """
        values = [
            metric.compute(scenario, output, trace)
            for metric in self.metrics
        ]
        
        if self.aggregation == "mean":
            return float(np.mean(values))
        elif self.aggregation == "weighted_mean":
            return float(np.average(values, weights=self.weights))
        elif self.aggregation == "min":
            return float(np.min(values))
        elif self.aggregation == "max":
            return float(np.max(values))
        elif self.aggregation == "sum":
            return float(np.sum(values))
        else:
            raise ValueError(f"Unknown aggregation method: {self.aggregation}")
    
    def name(self) -> str:
        return self._name


def aggregate_metrics(
    metric_values: Dict[str, float],
    method: str = "mean",
    weights: Optional[Dict[str, float]] = None
) -> float:
    """Aggregate multiple metric values into a single score.
    
    Args:
        metric_values: Dictionary mapping metric names to their values.
        method: Aggregation method: "mean", "weighted_mean", "min", "max", "sum".
        weights: Optional weights dictionary for weighted aggregation.
    
    Returns:
        Aggregated score.
    """
    values = list(metric_values.values())
    
    if method == "mean":
        return float(np.mean(values))
    elif method == "weighted_mean":
        if weights is None:
            weights = {k: 1.0 for k in metric_values.keys()}
        weight_list = [weights.get(k, 1.0) for k in metric_values.keys()]
        return float(np.average(values, weights=weight_list))
    elif method == "min":
        return float(np.min(values))
    elif method == "max":
        return float(np.max(values))
    elif method == "sum":
        return float(np.sum(values))
    else:
        raise ValueError(f"Unknown aggregation method: {method}")


def percentile(values: List[float], p: float) -> float:
    """Calculate percentile of a list of values.
    
    Args:
        values: List of numeric values.
        p: Percentile (0-100).
    
    Returns:
        The p-th percentile value.
    """
    return float(np.percentile(values, p))

