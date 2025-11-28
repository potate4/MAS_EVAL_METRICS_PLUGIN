"""Token counting metric for API usage tracking."""

from typing import Any, Dict
from mas_eval.metrics.base import MetricPlugin


class TokenCountMetric(MetricPlugin):
    """Tracks token usage across API calls.
    
    This metric aggregates token counts from API calls in the execution
    trace, providing separate tracking for input and output tokens, as
    well as total token usage.
    """
    
    def __init__(self):
        super().__init__(
            name="token_count",
            description="Total token usage across all API calls"
        )
    
    def compute(
        self,
        scenario: Dict[str, Any],
        output: Dict[str, Any],
        trace: Dict[str, Any]
    ) -> float:
        """Compute total token count from API calls in the trace.
        
        Args:
            scenario: Evaluation scenario (not used for token counting).
            output: Agent system output (not used for token counting).
            trace: Execution trace containing API call information.
        
        Returns:
            Total number of tokens (input + output) as a float.
        """
        total_tokens = 0
        api_calls = trace.get("api_calls", [])
        
        for call in api_calls:
            input_tokens = call.get("input_tokens", 0)
            output_tokens = call.get("output_tokens", 0)
            total_tokens += input_tokens + output_tokens
        
        return float(total_tokens)
    
    def get_input_tokens(self, trace: Dict[str, Any]) -> int:
        """Extract total input tokens from trace.
        
        Args:
            trace: Execution trace containing API call information.
        
        Returns:
            Total number of input tokens.
        """
        total = 0
        api_calls = trace.get("api_calls", [])
        
        for call in api_calls:
            total += call.get("input_tokens", 0)
        
        return total
    
    def get_output_tokens(self, trace: Dict[str, Any]) -> int:
        """Extract total output tokens from trace.
        
        Args:
            trace: Execution trace containing API call information.
        
        Returns:
            Total number of output tokens.
        """
        total = 0
        api_calls = trace.get("api_calls", [])
        
        for call in api_calls:
            total += call.get("output_tokens", 0)
        
        return total
    
    def name(self) -> str:
        return "token_count"

