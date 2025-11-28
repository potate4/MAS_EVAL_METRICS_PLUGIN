# Developer Guide: Adding New Metrics

This guide explains how to add new metrics to the MAS-Eval framework.

## Quick Start

1. Create a new metric class inheriting from `MetricPlugin`
2. Implement the required methods
3. Optionally register with the registry
4. Write tests
5. Add documentation

## Step-by-Step Example

### 1. Create the Metric Class

Create a new file in the appropriate directory:

```python
# mas_eval/metrics/phase1/my_metric.py

from mas_eval.metrics.base import MetricPlugin
from typing import Any, Dict

class MyMetric(MetricPlugin):
    """Description of what this metric measures."""
    
    def __init__(self):
        super().__init__(
            name="my_metric",
            description="What this metric measures"
        )
    
    def compute(
        self,
        scenario: Dict[str, Any],
        output: Dict[str, Any],
        trace: Dict[str, Any]
    ) -> float:
        """Compute the metric value.
        
        Args:
            scenario: Evaluation scenario with ground truth
            output: Agent system output
            trace: Execution trace with API calls, timestamps, etc.
        
        Returns:
            Metric value as float (typically 0.0 to 1.0)
        """
        # Your computation logic here
        return 0.95
    
    def name(self) -> str:
        return "my_metric"
```

### 2. Register the Metric (Optional)

Add to the appropriate `__init__.py`:

```python
# mas_eval/metrics/phase1/__init__.py

from mas_eval.metrics.phase1.my_metric import MyMetric

__all__ = [..., "MyMetric"]
```

Or use the decorator:

```python
from mas_eval.metrics.registry import register_metric

@register_metric("my_metric")
class MyMetric(MetricPlugin):
    ...
```

### 3. Write Tests

Create test file:

```python
# tests/metrics/test_my_metric.py

import pytest
from mas_eval.metrics.phase1.my_metric import MyMetric

class TestMyMetric:
    def test_basic_computation(self):
        metric = MyMetric()
        scenario = {...}
        output = {...}
        trace = {...}
        
        result = metric.compute(scenario, output, trace)
        assert 0.0 <= result <= 1.0
    
    def test_edge_cases(self):
        metric = MyMetric()
        # Test empty inputs, missing data, etc.
        ...
```

### 4. Add Documentation

Update the architecture documentation and add docstrings.

## Metric Categories

### Trivial Metrics
Simple metrics that don't require complex computation:
- Location: `mas_eval/metrics/trivial/`
- Examples: Cost, Latency, Token Count

### Phase 1 Metrics
Core evaluation metrics:
- Location: `mas_eval/metrics/phase1/`
- Examples: Accuracy, HQS, Cost Efficiency

### Phase 2+ Metrics
Advanced metrics (to be implemented):
- Location: `mas_eval/metrics/phase2/`, etc.

## Best Practices

1. **Handle Missing Data**: Always handle cases where expected data is missing
2. **Return Valid Ranges**: Ensure metric values are in expected range (typically 0.0-1.0)
3. **Document Assumptions**: Clearly document what the metric measures
4. **Write Tests**: Include unit tests with edge cases
5. **Use Type Hints**: Always use type hints for better code clarity
6. **Error Handling**: Use try-except for operations that might fail (e.g., embeddings)

## Common Patterns

### Using Embeddings

```python
from mas_eval.metrics.utils.embeddings import get_semantic_similarity

similarity = get_semantic_similarity(text1, text2)
```

### Accessing Trace Data

```python
# API calls
api_calls = trace.get("api_calls", [])
for call in api_calls:
    cost = call.get("cost", 0.0)
    tokens = call.get("input_tokens", 0)

# Timestamps
timestamps = trace.get("timestamps", {})
start_time = timestamps.get("start")
end_time = timestamps.get("end")

# Handoffs
handoffs = trace.get("handoffs", [])
```

### Creating Composite Metrics

```python
from mas_eval.metrics.composition import CompositeMetric

composite = CompositeMetric(
    metrics=[accuracy_metric, cost_metric],
    aggregation="weighted_mean",
    weights=[0.8, 0.2]
)
```

## Testing Checklist

- [ ] Basic computation works
- [ ] Edge cases handled (empty inputs, missing data)
- [ ] Return values in expected range
- [ ] Error handling for failures
- [ ] Integration with registry (if registered)

## Questions?

Refer to:
- Architecture documentation: `docs/architecture.md`
- Example usage: `examples/metrics_usage.py`
- Existing metrics for reference patterns

