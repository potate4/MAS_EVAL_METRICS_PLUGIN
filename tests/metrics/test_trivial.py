"""Tests for trivial metrics (cost, latency, tokens)."""

import pytest
from mas_eval.metrics.trivial.cost import CostMetric
from mas_eval.metrics.trivial.latency import LatencyMetric
from mas_eval.metrics.trivial.tokens import TokenCountMetric


class TestCostMetric:
    """Test cases for CostMetric."""
    
    def test_compute_with_direct_cost(self):
        """Test cost calculation with direct cost values."""
        metric = CostMetric()
        
        trace = {
            "api_calls": [
                {"cost": 0.05},
                {"cost": 0.03},
            ]
        }
        
        cost = metric.compute({}, {}, trace)
        assert cost == 0.08
    
    def test_compute_with_tokens_openai(self):
        """Test cost calculation from tokens for OpenAI."""
        metric = CostMetric()
        
        trace = {
            "api_calls": [
                {
                    "provider": "openai",
                    "model": "gpt-4",
                    "input_tokens": 1000,
                    "output_tokens": 500,
                }
            ]
        }
        
        cost = metric.compute({}, {}, trace)
        # Expected: (1000/1000 * 0.03) + (500/1000 * 0.06) = 0.03 + 0.03 = 0.06
        assert abs(cost - 0.06) < 0.001
    
    def test_compute_with_tokens_anthropic(self):
        """Test cost calculation from tokens for Anthropic."""
        metric = CostMetric()
        
        trace = {
            "api_calls": [
                {
                    "provider": "anthropic",
                    "model": "claude-3-sonnet",
                    "input_tokens": 2000,
                    "output_tokens": 1000,
                }
            ]
        }
        
        cost = metric.compute({}, {}, trace)
        # Expected: (2000/1000 * 0.003) + (1000/1000 * 0.015) = 0.006 + 0.015 = 0.021
        assert abs(cost - 0.021) < 0.001
    
    def test_compute_with_missing_data(self):
        """Test cost calculation with missing cost data."""
        metric = CostMetric()
        
        trace = {
            "api_calls": [
                {"provider": "unknown", "model": "unknown"}
            ]
        }
        
        cost = metric.compute({}, {}, trace)
        assert cost == 0.0
    
    def test_compute_empty_trace(self):
        """Test cost calculation with empty trace."""
        metric = CostMetric()
        cost = metric.compute({}, {}, {})
        assert cost == 0.0


class TestLatencyMetric:
    """Test cases for LatencyMetric."""
    
    def test_compute_with_timestamps(self):
        """Test latency calculation from timestamps."""
        metric = LatencyMetric()
        
        trace = {
            "timestamps": {
                "start": 1000.0,
                "end": 1003.5,
            }
        }
        
        latency = metric.compute({}, {}, trace)
        assert latency == 3.5
    
    def test_compute_with_complete_timestamp(self):
        """Test latency calculation using 'complete' timestamp."""
        metric = LatencyMetric()
        
        trace = {
            "timestamps": {
                "start": 1000.0,
                "complete": 1002.0,
            }
        }
        
        latency = metric.compute({}, {}, trace)
        assert latency == 2.0
    
    def test_compute_with_agent_timings(self):
        """Test latency calculation from agent timings."""
        metric = LatencyMetric()
        
        trace = {
            "agent_timings": [
                {"agent": "agent1", "duration": 1.5},
                {"agent": "agent2", "duration": 2.0},
            ]
        }
        
        latency = metric.compute({}, {}, trace)
        assert latency == 3.5
    
    def test_compute_empty_trace(self):
        """Test latency calculation with empty trace."""
        metric = LatencyMetric()
        latency = metric.compute({}, {}, {})
        assert latency == 0.0
    
    def test_get_agent_latencies(self):
        """Test extracting per-agent latencies."""
        metric = LatencyMetric()
        
        trace = {
            "agent_timings": [
                {"agent": "agent1", "duration": 1.5},
                {"agent": "agent2", "duration": 2.0},
            ]
        }
        
        latencies = metric.get_agent_latencies(trace)
        assert latencies["agent1"] == 1.5
        assert latencies["agent2"] == 2.0
    
    def test_calculate_throughput(self):
        """Test throughput calculation."""
        metric = LatencyMetric()
        
        throughput = metric.calculate_throughput(tasks_completed=10, time_window=5.0)
        assert throughput == 2.0
        
        throughput = metric.calculate_throughput(tasks_completed=0, time_window=5.0)
        assert throughput == 0.0
        
        throughput = metric.calculate_throughput(tasks_completed=10, time_window=0.0)
        assert throughput == 0.0


class TestTokenCountMetric:
    """Test cases for TokenCountMetric."""
    
    def test_compute_total_tokens(self):
        """Test total token count calculation."""
        metric = TokenCountMetric()
        
        trace = {
            "api_calls": [
                {"input_tokens": 100, "output_tokens": 50},
                {"input_tokens": 200, "output_tokens": 100},
            ]
        }
        
        total = metric.compute({}, {}, trace)
        assert total == 450.0
    
    def test_get_input_tokens(self):
        """Test extracting input tokens."""
        metric = TokenCountMetric()
        
        trace = {
            "api_calls": [
                {"input_tokens": 100, "output_tokens": 50},
                {"input_tokens": 200, "output_tokens": 100},
            ]
        }
        
        input_tokens = metric.get_input_tokens(trace)
        assert input_tokens == 300
    
    def test_get_output_tokens(self):
        """Test extracting output tokens."""
        metric = TokenCountMetric()
        
        trace = {
            "api_calls": [
                {"input_tokens": 100, "output_tokens": 50},
                {"input_tokens": 200, "output_tokens": 100},
            ]
        }
        
        output_tokens = metric.get_output_tokens(trace)
        assert output_tokens == 150
    
    def test_compute_empty_trace(self):
        """Test token count with empty trace."""
        metric = TokenCountMetric()
        total = metric.compute({}, {}, {})
        assert total == 0.0

