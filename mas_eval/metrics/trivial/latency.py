"""Latency measurement metric for agent execution timing."""

import time
from functools import wraps
from typing import Any, Callable, Dict, Optional
from mas_eval.metrics.base import MetricPlugin


def measure_time(func: Callable) -> Callable:
    """Decorator to measure function execution time.
    
    Usage:
        @measure_time
        def my_function():
            ...
    
    The timing information is stored in the function's __timing__ attribute.
    """
    @wraps(func)
    def wrapper(*args, **kwargs):
        start = time.time()
        result = func(*args, **kwargs)
        end = time.time()
        wrapper.__timing__ = end - start
        return result
    wrapper.__timing__ = 0.0
    return wrapper


class LatencyMetric(MetricPlugin):
    """Measures latency and throughput of agent execution.
    
    This metric calculates:
    - End-to-end latency (total time from start to completion)
    - Per-agent latency (time spent by each agent)
    - Throughput (tasks completed per unit time)
    
    Timing information is extracted from the execution trace.
    """
    
    def __init__(self):
        super().__init__(
            name="latency",
            description="End-to-end latency and throughput measurement"
        )
    
    def compute(
        self,
        scenario: Dict[str, Any],
        output: Dict[str, Any],
        trace: Dict[str, Any]
    ) -> float:
        """Compute end-to-end latency from the trace.
        
        Args:
            scenario: Evaluation scenario (not used for latency calculation).
            output: Agent system output (not used for latency calculation).
            trace: Execution trace containing timing information.
        
        Returns:
            End-to-end latency in seconds as a float. Returns 0.0 if no
            timing data is available.
        """
        timestamps = trace.get("timestamps", {})
        
        # Try to get start and end times
        start_time = timestamps.get("start")
        end_time = timestamps.get("end") or timestamps.get("complete")
        
        if start_time and end_time:
            return float(end_time - start_time)
        
        # Fallback: calculate from agent-level timings
        agent_timings = trace.get("agent_timings", [])
        if agent_timings:
            total_time = sum(
                timing.get("duration", 0.0) for timing in agent_timings
            )
            return float(total_time)
        
        # If no timing data available, return 0
        return 0.0
    
    def get_agent_latencies(self, trace: Dict[str, Any]) -> Dict[str, float]:
        """Extract per-agent latency information.
        
        Args:
            trace: Execution trace containing agent timing information.
        
        Returns:
            Dictionary mapping agent names to their latency in seconds.
        """
        agent_timings = trace.get("agent_timings", [])
        latencies = {}
        
        for timing in agent_timings:
            agent_name = timing.get("agent", "unknown")
            duration = timing.get("duration", 0.0)
            latencies[agent_name] = float(duration)
        
        return latencies
    
    def calculate_throughput(
        self,
        tasks_completed: int,
        time_window: float
    ) -> float:
        """Calculate throughput (tasks per second).
        
        Args:
            tasks_completed: Number of tasks completed.
            time_window: Time window in seconds.
        
        Returns:
            Throughput as tasks per second. Returns 0.0 if time_window is 0.
        """
        if time_window <= 0:
            return 0.0
        return float(tasks_completed) / time_window
    
    def name(self) -> str:
        return "latency"

