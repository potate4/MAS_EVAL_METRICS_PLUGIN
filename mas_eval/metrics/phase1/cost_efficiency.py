"""Cost Efficiency metric implementation."""

from typing import Any, Dict, Optional
from mas_eval.metrics.base import MetricPlugin
from mas_eval.metrics.trivial.cost import CostMetric


class CostEfficiencyMetric(MetricPlugin):
    """Measures cost efficiency relative to task value.
    
    Cost Efficiency = Task Value / Total Cost
    
    This metric extends the basic CostMetric to calculate efficiency by
    normalizing cost against task value (if available) or providing
    cost-per-task calculations.
    """
    
    def __init__(self):
        super().__init__(
            name="cost_efficiency",
            description="Cost efficiency relative to task value"
        )
        self.cost_metric = CostMetric()
    
    def compute(
        self,
        scenario: Dict[str, Any],
        output: Dict[str, Any],
        trace: Dict[str, Any]
    ) -> float:
        """Compute cost efficiency.
        
        Args:
            scenario: Evaluation scenario (may contain task_value).
            output: Agent system output (not used).
            trace: Execution trace containing cost information.
        
        Returns:
            Cost efficiency score. Higher is better.
            - If task_value is available: returns task_value / cost
            - Otherwise: returns 1.0 / cost (inverse cost, higher is better)
            - Returns 0.0 if cost is 0 or negative
        """
        # Get total cost
        total_cost = self.cost_metric.compute(scenario, output, trace)
        
        if total_cost <= 0:
            return 0.0
        
        # Try to get task value from scenario
        task_value = scenario.get("task_value") or scenario.get("evaluation_rubric", {}).get("task_value")
        
        if task_value is not None:
            # Cost efficiency = task value / cost
            efficiency = float(task_value) / total_cost
            return efficiency
        else:
            # Fallback: return inverse cost (higher is better)
            # Normalize to reasonable range (assuming cost is in dollars)
            return 1.0 / (total_cost + 0.001)  # Add small epsilon to avoid division by zero
    
    def get_cost_per_task(
        self,
        scenario: Dict[str, Any],
        output: Dict[str, Any],
        trace: Dict[str, Any]
    ) -> float:
        """Calculate cost per task.
        
        Args:
            scenario: Evaluation scenario.
            output: Agent system output.
            trace: Execution trace.
        
        Returns:
            Cost per task in USD.
        """
        return self.cost_metric.compute(scenario, output, trace)
    
    def get_cost_breakdown(
        self,
        trace: Dict[str, Any]
    ) -> Dict[str, float]:
        """Get cost breakdown by component.
        
        Args:
            trace: Execution trace.
        
        Returns:
            Dictionary with cost breakdown:
            - total: Total cost
            - api_calls: Cost from API calls
            - tokens: Estimated cost from tokens (if not in api_calls)
            - tools: Cost from tool invocations (if available)
        """
        breakdown = {
            "total": 0.0,
            "api_calls": 0.0,
            "tokens": 0.0,
            "tools": 0.0
        }
        
        api_calls = trace.get("api_calls", [])
        
        for call in api_calls:
            cost = call.get("cost")
            if cost is not None:
                breakdown["api_calls"] += float(cost)
            else:
                # Estimate from tokens if cost not provided
                # This is a simplified estimation
                pass
        
        breakdown["total"] = breakdown["api_calls"] + breakdown["tokens"] + breakdown["tools"]
        
        return breakdown
    
    def name(self) -> str:
        return "cost_efficiency"

