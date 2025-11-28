"""Example usage of MAS-Eval metrics."""

from mas_eval.metrics.trivial import CostMetric, LatencyMetric, TokenCountMetric
from mas_eval.metrics.phase1 import AccuracyMetric, HQSMetric, CostEfficiencyMetric
from mas_eval.metrics.registry import MetricRegistry, register_metric


def example_trivial_metrics():
    """Example: Using trivial metrics (cost, latency, tokens)."""
    print("=== Trivial Metrics Example ===\n")
    
    # Create metrics
    cost_metric = CostMetric()
    latency_metric = LatencyMetric()
    token_metric = TokenCountMetric()
    
    # Example trace from agent execution
    trace = {
        "api_calls": [
            {
                "provider": "openai",
                "model": "gpt-4",
                "input_tokens": 1000,
                "output_tokens": 500,
                "cost": 0.06
            },
            {
                "provider": "anthropic",
                "model": "claude-3-sonnet",
                "input_tokens": 500,
                "output_tokens": 250,
                "cost": 0.015
            }
        ],
        "timestamps": {
            "start": 1000.0,
            "end": 1005.5
        }
    }
    
    # Compute metrics
    cost = cost_metric.compute({}, {}, trace)
    latency = latency_metric.compute({}, {}, trace)
    tokens = token_metric.compute({}, {}, trace)
    
    print(f"Total Cost: ${cost:.4f}")
    print(f"Latency: {latency:.2f} seconds")
    print(f"Total Tokens: {tokens:.0f}")
    print(f"Input Tokens: {token_metric.get_input_tokens(trace)}")
    print(f"Output Tokens: {token_metric.get_output_tokens(trace)}")
    print()


def example_accuracy_metric():
    """Example: Using accuracy metric."""
    print("=== Accuracy Metric Example ===\n")
    
    metric = AccuracyMetric(mode="auto")
    
    # Example 1: Exact match
    scenario1 = {
        "ground_truth": {"answer": "42", "status": "success"}
    }
    output1 = {
        "result": {"answer": "42", "status": "success"}
    }
    
    accuracy1 = metric.compute(scenario1, output1, {})
    print(f"Exact Match Accuracy: {accuracy1:.2f}")
    
    # Example 2: Semantic similarity
    scenario2 = {
        "ground_truth": {"answer": "The capital of France is Paris"}
    }
    output2 = {
        "result": "Paris is the capital city of France"
    }
    
    accuracy2 = metric.compute(scenario2, output2, {})
    print(f"Semantic Similarity Accuracy: {accuracy2:.2f}")
    print()


def example_hqs_metric():
    """Example: Using HQS metric."""
    print("=== HQS Metric Example ===\n")
    
    metric = HQSMetric()
    
    scenario = {
        "expected_handoffs": [
            {
                "from": "retriever_agent",
                "to": "reasoning_agent",
                "content": "Here are the relevant documents",
                "documents": ["doc1", "doc2", "doc3"]
            }
        ]
    }
    
    trace = {
        "handoffs": [
            {
                "from": "retriever_agent",
                "to": "reasoning_agent",
                "content": "Here are the relevant documents",
                "documents": ["doc1", "doc2", "doc3"]
            }
        ]
    }
    
    hqs = metric.compute(scenario, {}, trace)
    print(f"Handoff Quality Score: {hqs:.2f}")
    print()


def example_cost_efficiency():
    """Example: Using cost efficiency metric."""
    print("=== Cost Efficiency Example ===\n")
    
    metric = CostEfficiencyMetric()
    
    scenario = {
        "task_value": 10.0  # Task is worth $10
    }
    
    trace = {
        "api_calls": [
            {"cost": 0.05}
        ]
    }
    
    efficiency = metric.compute(scenario, {}, trace)
    cost_per_task = metric.get_cost_per_task(scenario, {}, trace)
    breakdown = metric.get_cost_breakdown(trace)
    
    print(f"Cost Efficiency: {efficiency:.2f}")
    print(f"Cost per Task: ${cost_per_task:.4f}")
    print(f"Cost Breakdown: {breakdown}")
    print()


def example_registry():
    """Example: Using metric registry."""
    print("=== Metric Registry Example ===\n")
    
    registry = MetricRegistry()
    
    # Register a custom metric
    @register_metric("custom_metric")
    class CustomMetric(CostMetric):
        def name(self):
            return "custom_metric"
    
    # List all metrics
    print("Registered metrics:", registry.list_metrics())
    
    # Get a metric instance
    metric = registry.get("custom_metric")
    print(f"Retrieved metric: {metric}")
    print()


if __name__ == "__main__":
    example_trivial_metrics()
    example_accuracy_metric()
    example_hqs_metric()
    example_cost_efficiency()
    example_registry()

