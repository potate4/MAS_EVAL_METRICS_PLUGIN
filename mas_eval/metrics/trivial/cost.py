"""Cost tracking metric for API calls and resource usage."""

from typing import Any, Dict, Optional
from mas_eval.metrics.base import MetricPlugin


class CostMetric(MetricPlugin):
    """Tracks total cost of API calls and resource usage.
    
    This metric aggregates costs from API calls in the execution trace,
    supporting multiple providers (OpenAI, Anthropic, etc.). It handles
    missing cost data gracefully and provides per-task cost calculations.
    
    Supported providers:
        - OpenAI (GPT-3.5, GPT-4, etc.)
        - Anthropic (Claude models)
        - Custom providers with cost information in trace
    """
    
    # Pricing per 1K tokens (as of 2024, update as needed)
    PRICING = {
        "openai": {
            "gpt-4": {"input": 0.03, "output": 0.06},
            "gpt-4-turbo": {"input": 0.01, "output": 0.03},
            "gpt-3.5-turbo": {"input": 0.0015, "output": 0.002},
        },
        "anthropic": {
            "claude-3-opus": {"input": 0.015, "output": 0.075},
            "claude-3-sonnet": {"input": 0.003, "output": 0.015},
            "claude-3-haiku": {"input": 0.00025, "output": 0.00125},
        }
    }
    
    def __init__(self):
        super().__init__(
            name="cost",
            description="Total cost of API calls and resource usage"
        )
    
    def compute(
        self,
        scenario: Dict[str, Any],
        output: Dict[str, Any],
        trace: Dict[str, Any]
    ) -> float:
        """Compute total cost from API calls in the trace.
        
        Args:
            scenario: Evaluation scenario (not used for cost calculation).
            output: Agent system output (not used for cost calculation).
            trace: Execution trace containing API call information.
        
        Returns:
            Total cost in USD as a float. Returns 0.0 if no cost data available.
        """
        total_cost = 0.0
        api_calls = trace.get("api_calls", [])
        
        for call in api_calls:
            # If cost is directly provided, use it
            if "cost" in call and call["cost"] is not None:
                total_cost += float(call["cost"])
                continue
            
            # Otherwise, calculate from tokens and provider
            provider = call.get("provider", "").lower()
            model = call.get("model", "").lower()
            input_tokens = call.get("input_tokens", 0)
            output_tokens = call.get("output_tokens", 0)
            
            if not provider or not model:
                continue
            
            # Try to get pricing from our pricing table
            provider_pricing = self.PRICING.get(provider, {})
            model_pricing = provider_pricing.get(model, {})
            
            if model_pricing:
                input_cost = (input_tokens / 1000.0) * model_pricing.get("input", 0.0)
                output_cost = (output_tokens / 1000.0) * model_pricing.get("output", 0.0)
                total_cost += input_cost + output_cost
            else:
                # If we don't have pricing, try to infer from trace metadata
                # or use a default fallback
                pass
        
        return round(total_cost, 6)
    
    def name(self) -> str:
        return "cost"

