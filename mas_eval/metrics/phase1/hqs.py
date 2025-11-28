"""Handoff Quality Score (HQS) metric implementation."""

from typing import Any, Dict, List, Optional
from mas_eval.metrics.base import MetricPlugin
from mas_eval.metrics.utils.embeddings import get_semantic_similarity


class HQSMetric(MetricPlugin):
    """Measures the quality of information handoffs between agents.
    
    Handoff Quality Score (HQS) is a composite metric that evaluates:
    - Semantic Similarity: How well the intended message matches received context
    - Completeness: Fraction of required fields successfully transferred
    - Noise Ratio: Proportion of irrelevant information in handoff
    
    Formula: HQS = α·Semantic Similarity + β·Completeness + γ·(1 - Noise Ratio)
    where α + β + γ = 1 (default: α=0.4, β=0.4, γ=0.2)
    
    Note: This is a foundation implementation. Full specification will be
    provided by Team R1 in metrics_spec_phase1.pdf.
    """
    
    def __init__(
        self,
        alpha: float = 0.4,
        beta: float = 0.4,
        gamma: float = 0.2
    ):
        """Initialize HQS metric.
        
        Args:
            alpha: Weight for semantic similarity component.
            beta: Weight for completeness component.
            gamma: Weight for noise ratio component.
        
        Raises:
            ValueError: If weights don't sum to approximately 1.0.
        """
        if abs(alpha + beta + gamma - 1.0) > 0.01:
            raise ValueError("Weights (alpha, beta, gamma) must sum to 1.0")
        
        super().__init__(
            name="hqs",
            description="Handoff Quality Score for inter-agent communication"
        )
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
    
    def compute(
        self,
        scenario: Dict[str, Any],
        output: Dict[str, Any],
        trace: Dict[str, Any]
    ) -> float:
        """Compute HQS from handoffs in the trace.
        
        Args:
            scenario: Evaluation scenario containing expected_handoffs.
            output: Agent system output (not directly used).
            trace: Execution trace containing actual handoffs.
        
        Returns:
            HQS score between 0.0 and 1.0. Returns 0.0 if no handoffs found.
        """
        expected_handoffs = scenario.get("expected_handoffs", [])
        actual_handoffs = trace.get("handoffs", [])
        
        if not expected_handoffs or not actual_handoffs:
            return 0.0
        
        # Compute HQS for each handoff and average
        hqs_scores = []
        
        # Match expected with actual handoffs (simple matching by order)
        min_len = min(len(expected_handoffs), len(actual_handoffs))
        
        for i in range(min_len):
            expected = expected_handoffs[i]
            actual = actual_handoffs[i]
            
            hqs = self._compute_single_handoff(expected, actual)
            hqs_scores.append(hqs)
        
        # Average HQS across all handoffs
        if not hqs_scores:
            return 0.0
        
        return sum(hqs_scores) / len(hqs_scores)
    
    def _compute_single_handoff(
        self,
        expected: Dict[str, Any],
        actual: Dict[str, Any]
    ) -> float:
        """Compute HQS for a single handoff.
        
        Args:
            expected: Expected handoff content.
            actual: Actual handoff content.
        
        Returns:
            HQS score for this handoff.
        """
        # Semantic similarity component
        semantic_sim = self._semantic_similarity_component(expected, actual)
        
        # Completeness component
        completeness = self._completeness_component(expected, actual)
        
        # Noise ratio component (inverted, so higher is better)
        noise_ratio = self._noise_ratio_component(expected, actual)
        noise_score = 1.0 - noise_ratio
        
        # Weighted aggregation
        hqs = (
            self.alpha * semantic_sim +
            self.beta * completeness +
            self.gamma * noise_score
        )
        
        return max(0.0, min(1.0, hqs))
    
    def _semantic_similarity_component(
        self,
        expected: Dict[str, Any],
        actual: Dict[str, Any]
    ) -> float:
        """Compute semantic similarity between expected and actual handoff.
        
        Args:
            expected: Expected handoff content.
            actual: Actual handoff content.
        
        Returns:
            Semantic similarity score between 0.0 and 1.0.
        """
        # Extract text content
        expected_text = self._extract_text(expected)
        actual_text = self._extract_text(actual)
        
        if not expected_text or not actual_text:
            return 0.0
        
        try:
            similarity = get_semantic_similarity(expected_text, actual_text)
            return max(0.0, min(1.0, similarity))
        except Exception:
            # Fallback: simple string comparison
            return 1.0 if expected_text == actual_text else 0.0
    
    def _completeness_component(
        self,
        expected: Dict[str, Any],
        actual: Dict[str, Any]
    ) -> float:
        """Compute completeness: fraction of required fields present.
        
        Args:
            expected: Expected handoff with required fields.
            actual: Actual handoff to check.
        
        Returns:
            Completeness score between 0.0 and 1.0.
        """
        return self._check_completeness_recursive(expected, actual)
    
    def _check_completeness_recursive(
        self,
        expected: Any,
        actual: Any
    ) -> float:
        """Recursively check completeness for nested structures.
        
        Args:
            expected: Expected value (dict, list, or primitive).
            actual: Actual value to check.
        
        Returns:
            Completeness score between 0.0 and 1.0.
        """
        # If both are dicts, check keys recursively
        if isinstance(expected, dict) and isinstance(actual, dict):
            required_keys = set(expected.keys())
            if not required_keys:
                return 1.0
            
            present_keys = set(actual.keys())
            matching_keys = required_keys & present_keys
            
            if not matching_keys:
                return 0.0
            
            # Check completeness for each matching key
            scores = []
            for key in matching_keys:
                if actual.get(key) not in (None, "", []):
                    key_score = self._check_completeness_recursive(
                        expected[key], actual[key]
                    )
                    scores.append(key_score)
                else:
                    scores.append(0.0)
            
            # Also account for missing keys
            missing_count = len(required_keys - matching_keys)
            total_keys = len(required_keys)
            
            if total_keys == 0:
                return 1.0
            
            # Average of present keys, weighted by presence
            if scores:
                avg_present = sum(scores) / len(scores)
                presence_ratio = len(matching_keys) / total_keys
                return avg_present * presence_ratio
            else:
                return 0.0
        
        # If both are lists, check elements (simplified)
        elif isinstance(expected, list) and isinstance(actual, list):
            if len(expected) == 0:
                return 1.0 if len(actual) == 0 else 0.0
            if len(actual) == 0:
                return 0.0
            # Simple check: ratio of lengths (can be improved)
            return min(1.0, len(actual) / len(expected))
        
        # For primitives, check if they match
        else:
            return 1.0 if expected == actual else 0.0
    
    def _noise_ratio_component(
        self,
        expected: Dict[str, Any],
        actual: Dict[str, Any]
    ) -> float:
        """Compute noise ratio: proportion of irrelevant information.
        
        Args:
            expected: Expected handoff (defines relevant fields).
            actual: Actual handoff to analyze.
        
        Returns:
            Noise ratio between 0.0 and 1.0 (lower is better).
        """
        # Relevant fields are those in expected
        relevant_fields = set(expected.keys())
        actual_fields = set(actual.keys())
        
        if not actual_fields:
            return 0.0  # No fields means no noise
        
        # Noise = fields not in expected
        noise_fields = actual_fields - relevant_fields
        
        # Also check for empty or irrelevant values
        noise_count = len(noise_fields)
        for field in actual_fields & relevant_fields:
            value = actual.get(field)
            if value in (None, "", []):
                noise_count += 1
        
        return noise_count / len(actual_fields) if actual_fields else 0.0
    
    def _extract_text(self, handoff: Dict[str, Any]) -> str:
        """Extract text content from handoff dictionary.
        
        Args:
            handoff: Handoff dictionary.
        
        Returns:
            Concatenated text content.
        """
        # Try common field names
        text_fields = ["content", "message", "text", "data", "context"]
        
        for field in text_fields:
            if field in handoff:
                value = handoff[field]
                if isinstance(value, str):
                    return value
                elif isinstance(value, dict):
                    return str(value)
        
        # Fallback: convert entire dict to string
        return str(handoff)
    
    def name(self) -> str:
        return "hqs"

