# MAS-Eval: Multi-Agent System Evaluation Framework

A comprehensive framework for evaluating multi-agent AI systems, providing rigorous metrics for agent collaboration, reasoning quality, cost efficiency, and security.

## Project Status

This is the Metrics Engine (Track B E2) implementation for weeks 1-3 deliverables.

## Installation

1. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Project Structure

```
mas_eval/
├── metrics/
│   ├── base.py              # MetricPlugin base class
│   ├── registry.py          # Plugin registration system
│   ├── trivial/             # Trivial metrics (cost, latency, tokens)
│   ├── phase1/              # Phase 1 metrics (accuracy, HQS, etc.)
│   └── utils/               # Utility modules (embeddings, etc.)
├── tests/                    # Test suite
└── examples/                 # Usage examples
```

## Running Tests

```bash
pytest
```

With coverage:
```bash
pytest --cov=mas_eval --cov-report=html
```

## Usage Example

```python
from mas_eval.metrics.trivial import CostMetric, LatencyMetric
from mas_eval.metrics.registry import MetricRegistry

# Create metrics
cost_metric = CostMetric()
latency_metric = LatencyMetric()

# Example trace
trace = {
    "api_calls": [
        {"cost": 0.05, "input_tokens": 100, "output_tokens": 50}
    ],
    "timestamps": {
        "start": 1000.0,
        "end": 1003.5
    }
}

# Compute metrics
cost = cost_metric.compute({}, {}, trace)
latency = latency_metric.compute({}, {}, trace)

print(f"Cost: ${cost:.4f}")
print(f"Latency: {latency:.2f}s")
```

## Development

This project follows the MAS-Eval contributor guide. See the plan document for detailed implementation tasks.

## License

[To be determined]

