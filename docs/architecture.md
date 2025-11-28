# MAS-Eval Metrics Engine Architecture

## Overview

The MAS-Eval Metrics Engine provides a plugin-based architecture for computing evaluation metrics on multi-agent systems. The design emphasizes extensibility, modularity, and ease of use.

## Core Components

### 1. Plugin Architecture

All metrics inherit from the `MetricPlugin` base class, which defines the interface:

```python
class MetricPlugin(ABC):
    @abstractmethod
    def compute(scenario, output, trace) -> float:
        """Compute metric value."""
        pass
    
    @abstractmethod
    def name() -> str:
        """Return metric name."""
        pass
```

**Key Features:**
- Abstract base class ensures consistent interface
- Optional lifecycle hooks (`setup()`, `teardown()`) for initialization
- Metadata support (name, description, version)

### 2. Registry System

The `MetricRegistry` implements the singleton pattern for metric discovery:

```python
registry = MetricRegistry()
registry.register(MyMetric)
metric = registry.get("MyMetric")
```

**Features:**
- Decorator-based registration: `@register_metric("name")`
- Metadata storage for each metric
- Dynamic metric discovery

### 3. Metric Composition

The `CompositeMetric` class allows combining multiple metrics:

```python
composite = CompositeMetric(
    metrics=[accuracy, cost],
    aggregation="weighted_mean",
    weights=[0.8, 0.2]
)
```

**Aggregation Methods:**
- `mean`: Simple average
- `weighted_mean`: Weighted average
- `min`, `max`, `sum`: Statistical aggregations

## Metric Categories

### Trivial Metrics

Basic metrics that don't require complex computation:

- **CostMetric**: Tracks API call costs
- **LatencyMetric**: Measures execution time
- **TokenCountMetric**: Counts token usage

### Phase 1 Metrics

Core evaluation metrics:

- **AccuracyMetric**: Task success and accuracy
  - Modes: exact match, semantic similarity, F1 score
  - Auto-detection of appropriate mode
  
- **HQSMetric**: Handoff Quality Score
  - Components: semantic similarity, completeness, noise ratio
  - Weighted aggregation: HQS = α·similarity + β·completeness + γ·(1-noise)
  
- **CostEfficiencyMetric**: Cost relative to task value
  - Formula: efficiency = task_value / cost
  - Cost breakdown by component

## Data Structures

### Scenario

```python
{
    "scenario_id": "qa_001",
    "domain": "question_answering",
    "initial_context": {...},
    "ground_truth": {
        "answer": "...",
        "evidence": [...]
    },
    "expected_handoffs": [...],
    "task_value": 10.0
}
```

### Output

```python
{
    "result": "...",
    "intermediate_steps": [...]
}
```

### Trace

```python
{
    "api_calls": [
        {
            "provider": "openai",
            "model": "gpt-4",
            "input_tokens": 1000,
            "output_tokens": 500,
            "cost": 0.06
        }
    ],
    "timestamps": {
        "start": 1000.0,
        "end": 1005.5
    },
    "handoffs": [
        {
            "from": "agent1",
            "to": "agent2",
            "content": "..."
        }
    ],
    "agent_timings": [
        {"agent": "agent1", "duration": 2.5}
    ]
}
```

## Embedding Utilities

The `EmbeddingModel` class provides semantic similarity computation:

- Default model: `all-MiniLM-L6-v2` (fast, good quality)
- Alternative: `all-mpnet-base-v2` (slower, higher quality)
- Cosine similarity for text comparison

## Extension Points

### Adding a New Metric

1. Create a class inheriting from `MetricPlugin`
2. Implement `compute()` and `name()` methods
3. Optionally register with `@register_metric` decorator

```python
@register_metric("my_metric")
class MyMetric(MetricPlugin):
    def compute(self, scenario, output, trace):
        # Your computation logic
        return score
    
    def name(self):
        return "my_metric"
```

### Custom Aggregation

Use `CompositeMetric` or `aggregate_metrics()` function:

```python
from mas_eval.metrics.composition import aggregate_metrics

scores = {
    "accuracy": 0.95,
    "cost": 0.05
}

overall = aggregate_metrics(
    scores,
    method="weighted_mean",
    weights={"accuracy": 0.8, "cost": 0.2}
)
```

## Testing

All metrics include comprehensive unit tests:

- Test fixtures for scenarios, outputs, traces
- Edge case handling (empty inputs, missing data)
- Validation of metric calculations

Run tests:
```bash
pytest tests/metrics/
```

## Future Extensions

- Phase 2 metrics: Deflection, Hallucination, Robustness
- Phase 3 metrics: Security, Adversarial testing
- Performance optimizations: Caching, batch processing
- Additional aggregation methods: Percentiles, quantiles

