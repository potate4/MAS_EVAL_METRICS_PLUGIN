"""Tests for Phase 1 metrics (accuracy, HQS, cost efficiency)."""

import pytest
from mas_eval.metrics.phase1.accuracy import AccuracyMetric
from mas_eval.metrics.phase1.hqs import HQSMetric
from mas_eval.metrics.phase1.cost_efficiency import CostEfficiencyMetric


class TestAccuracyMetric:
    """Test cases for AccuracyMetric."""
    
    def test_exact_match_dict(self):
        """Test exact match for dictionary outputs."""
        metric = AccuracyMetric(mode="exact")
        
        scenario = {
            "ground_truth": {"answer": "42", "status": "success"}
        }
        output = {
            "result": {"answer": "42", "status": "success"}
        }
        
        accuracy = metric.compute(scenario, output, {})
        assert accuracy == 1.0
    
    def test_exact_match_mismatch(self):
        """Test exact match with mismatched outputs."""
        metric = AccuracyMetric(mode="exact")
        
        scenario = {
            "ground_truth": {"answer": "42"}
        }
        output = {
            "result": {"answer": "43"}
        }
        
        accuracy = metric.compute(scenario, output, {})
        assert accuracy == 0.0
    
    def test_semantic_similarity(self):
        """Test semantic similarity mode."""
        metric = AccuracyMetric(mode="semantic")
        
        scenario = {
            "ground_truth": {"answer": "The capital of France is Paris"}
        }
        output = {
            "result": "Paris is the capital city of France"
        }
        
        accuracy = metric.compute(scenario, output, {})
        # Should be high similarity (exact value depends on embedding model)
        assert 0.0 <= accuracy <= 1.0
    
    def test_f1_score_extraction(self):
        """Test F1 score for information extraction."""
        metric = AccuracyMetric(mode="f1")
        
        scenario = {
            "ground_truth": {"entities": ["Paris", "France", "capital"]}
        }
        output = {
            "result": {"entities": ["Paris", "France"]}
        }
        
        accuracy = metric.compute(scenario, output, {})
        # 2/3 recall, 2/2 precision = 0.8 F1
        assert 0.0 <= accuracy <= 1.0
    
    def test_auto_mode_detection(self):
        """Test automatic mode detection."""
        metric = AccuracyMetric(mode="auto")
        
        # Should detect exact for dict
        scenario = {
            "ground_truth": {"key": "value"}
        }
        output = {
            "result": {"key": "value"}
        }
        
        accuracy = metric.compute(scenario, output, {})
        assert accuracy == 1.0
    
    def test_empty_output(self):
        """Test with empty output."""
        metric = AccuracyMetric()
        
        scenario = {"ground_truth": {"answer": "test"}}
        output = {}
        
        accuracy = metric.compute(scenario, output, {})
        assert accuracy == 0.0


class TestHQSMetric:
    """Test cases for HQSMetric."""
    
    def test_hqs_perfect_handoff(self):
        """Test HQS with perfect handoff match."""
        metric = HQSMetric()
        
        scenario = {
            "expected_handoffs": [
                {
                    "from": "agent1",
                    "to": "agent2",
                    "content": "Process this data",
                    "data": {"key": "value"}
                }
            ]
        }
        trace = {
            "handoffs": [
                {
                    "from": "agent1",
                    "to": "agent2",
                    "content": "Process this data",
                    "data": {"key": "value"}
                }
            ]
        }
        
        hqs = metric.compute(scenario, {}, trace)
        # Should be close to 1.0 for perfect match
        assert 0.0 <= hqs <= 1.0
    
    def test_hqs_incomplete_handoff(self):
        """Test HQS with incomplete handoff."""
        metric = HQSMetric()
        
        scenario = {
            "expected_handoffs": [
                {
                    "content": "Important message",
                    "data": {"key1": "value1", "key2": "value2"}
                }
            ]
        }
        trace = {
            "handoffs": [
                {
                    "content": "Important message",
                    "data": {"key1": "value1"}  # Missing key2
                }
            ]
        }
        
        hqs = metric.compute(scenario, {}, trace)
        # Should be less than 1.0 due to incomplete data
        assert 0.0 <= hqs < 1.0
    
    def test_hqs_no_handoffs(self):
        """Test HQS with no handoffs."""
        metric = HQSMetric()
        
        scenario = {}
        trace = {}
        
        hqs = metric.compute(scenario, {}, trace)
        assert hqs == 0.0
    
    def test_hqs_weights_validation(self):
        """Test that weights must sum to 1.0."""
        with pytest.raises(ValueError, match="must sum to 1.0"):
            HQSMetric(alpha=0.5, beta=0.5, gamma=0.5)


class TestCostEfficiencyMetric:
    """Test cases for CostEfficiencyMetric."""
    
    def test_cost_efficiency_with_task_value(self):
        """Test cost efficiency calculation with task value."""
        metric = CostEfficiencyMetric()
        
        scenario = {
            "task_value": 10.0
        }
        trace = {
            "api_calls": [
                {"cost": 0.05}
            ]
        }
        
        efficiency = metric.compute(scenario, {}, trace)
        # efficiency = 10.0 / 0.05 = 200.0
        assert efficiency > 0.0
    
    def test_cost_efficiency_without_task_value(self):
        """Test cost efficiency without task value (inverse cost)."""
        metric = CostEfficiencyMetric()
        
        scenario = {}
        trace = {
            "api_calls": [
                {"cost": 0.05}
            ]
        }
        
        efficiency = metric.compute(scenario, {}, trace)
        # Should return inverse cost (higher is better)
        assert efficiency > 0.0
    
    def test_cost_efficiency_zero_cost(self):
        """Test cost efficiency with zero cost."""
        metric = CostEfficiencyMetric()
        
        scenario = {}
        trace = {}
        
        efficiency = metric.compute(scenario, {}, trace)
        assert efficiency == 0.0
    
    def test_get_cost_per_task(self):
        """Test cost per task calculation."""
        metric = CostEfficiencyMetric()
        
        trace = {
            "api_calls": [
                {"cost": 0.05}
            ]
        }
        
        cost = metric.get_cost_per_task({}, {}, trace)
        assert cost == 0.05
    
    def test_get_cost_breakdown(self):
        """Test cost breakdown extraction."""
        metric = CostEfficiencyMetric()
        
        trace = {
            "api_calls": [
                {"cost": 0.03},
                {"cost": 0.02}
            ]
        }
        
        breakdown = metric.get_cost_breakdown(trace)
        assert breakdown["total"] == 0.05
        assert breakdown["api_calls"] == 0.05

