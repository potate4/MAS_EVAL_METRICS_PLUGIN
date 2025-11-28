"""Task Success and Accuracy metric implementation."""

import json
from typing import Any, Dict, List, Optional, Union
from mas_eval.metrics.base import MetricPlugin
from mas_eval.metrics.utils.embeddings import get_semantic_similarity


class AccuracyMetric(MetricPlugin):
    """Measures task success and accuracy across different output types.
    
    This metric supports multiple accuracy calculation modes:
    - Exact match: For structured outputs (JSON, lists, etc.)
    - Semantic similarity: For text outputs using embeddings
    - F1 score: For information extraction tasks
    
    The metric automatically selects the appropriate mode based on the
    output type, or can be configured explicitly.
    """
    
    def __init__(
        self,
        mode: str = "auto",
        similarity_threshold: float = 0.8
    ):
        """Initialize accuracy metric.
        
        Args:
            mode: Calculation mode: "auto", "exact", "semantic", or "f1".
            similarity_threshold: Minimum similarity score for semantic mode.
        """
        super().__init__(
            name="accuracy",
            description="Task success and accuracy measurement"
        )
        self.mode = mode
        self.similarity_threshold = similarity_threshold
    
    def compute(
        self,
        scenario: Dict[str, Any],
        output: Dict[str, Any],
        trace: Dict[str, Any]
    ) -> float:
        """Compute accuracy based on ground truth and agent output.
        
        Args:
            scenario: Evaluation scenario containing ground_truth.
            output: Agent system output containing result.
            trace: Execution trace (not used for accuracy).
        
        Returns:
            Accuracy score between 0.0 and 1.0.
        """
        ground_truth = scenario.get("ground_truth", {})
        agent_output = output.get("result", "")
        
        if not ground_truth or not agent_output:
            return 0.0
        
        # Determine mode
        mode = self.mode
        if mode == "auto":
            mode = self._detect_mode(ground_truth, agent_output)
        
        # Compute accuracy based on mode
        if mode == "exact":
            return self._exact_match(ground_truth, agent_output)
        elif mode == "semantic":
            return self._semantic_similarity(ground_truth, agent_output)
        elif mode == "f1":
            return self._f1_score(ground_truth, agent_output)
        else:
            raise ValueError(f"Unknown accuracy mode: {mode}")
    
    def _detect_mode(
        self,
        ground_truth: Union[Dict, str, List],
        agent_output: Union[Dict, str, List]
    ) -> str:
        """Automatically detect the appropriate accuracy mode.
        
        Args:
            ground_truth: Ground truth value.
            agent_output: Agent output value.
        
        Returns:
            Detected mode: "exact", "semantic", or "f1".
        """
        # If both are structured (dict/list), use exact match
        if isinstance(ground_truth, (dict, list)) and isinstance(agent_output, (dict, list)):
            return "exact"
        
        # If ground truth has "answer" key, try semantic similarity
        if isinstance(ground_truth, dict) and "answer" in ground_truth:
            return "semantic"
        
        # If ground truth has "entities" or "extracted", use F1
        if isinstance(ground_truth, dict) and any(
            key in ground_truth for key in ["entities", "extracted", "items"]
        ):
            return "f1"
        
        # Default to semantic for text
        return "semantic"
    
    def _exact_match(
        self,
        ground_truth: Union[Dict, str, List],
        agent_output: Union[Dict, str, List]
    ) -> float:
        """Compute exact match accuracy.
        
        Args:
            ground_truth: Expected output.
            agent_output: Actual output.
        
        Returns:
            1.0 if exact match, 0.0 otherwise.
        """
        # Normalize JSON strings
        if isinstance(ground_truth, str):
            try:
                ground_truth = json.loads(ground_truth)
            except json.JSONDecodeError:
                pass
        
        if isinstance(agent_output, str):
            try:
                agent_output = json.loads(agent_output)
            except json.JSONDecodeError:
                pass
        
        # Compare
        if isinstance(ground_truth, dict) and isinstance(agent_output, dict):
            return 1.0 if ground_truth == agent_output else 0.0
        elif isinstance(ground_truth, list) and isinstance(agent_output, list):
            return 1.0 if ground_truth == agent_output else 0.0
        else:
            return 1.0 if ground_truth == agent_output else 0.0
    
    def _semantic_similarity(
        self,
        ground_truth: Union[Dict, str],
        agent_output: Union[Dict, str]
    ) -> float:
        """Compute semantic similarity accuracy.
        
        Args:
            ground_truth: Expected output (dict with "answer" or string).
            agent_output: Actual output (string).
        
        Returns:
            Semantic similarity score between 0.0 and 1.0.
        """
        # Extract text from ground truth
        if isinstance(ground_truth, dict):
            truth_text = ground_truth.get("answer", str(ground_truth))
        else:
            truth_text = str(ground_truth)
        
        output_text = str(agent_output)
        
        # Compute similarity
        try:
            similarity = get_semantic_similarity(truth_text, output_text)
            # Normalize to 0-1 range (cosine similarity is typically 0-1)
            return max(0.0, min(1.0, similarity))
        except Exception:
            # Fallback to exact match if embedding fails
            return 1.0 if truth_text == output_text else 0.0
    
    def _f1_score(
        self,
        ground_truth: Union[Dict, List],
        agent_output: Union[Dict, List]
    ) -> float:
        """Compute F1 score for information extraction.
        
        Args:
            ground_truth: Expected extracted information.
            agent_output: Actually extracted information.
        
        Returns:
            F1 score between 0.0 and 1.0.
        """
        # Extract items/entities
        if isinstance(ground_truth, dict):
            truth_items = set(ground_truth.get("entities", ground_truth.get("extracted", ground_truth.get("items", []))))
        elif isinstance(ground_truth, list):
            truth_items = set(ground_truth)
        else:
            truth_items = {str(ground_truth)}
        
        if isinstance(agent_output, dict):
            output_items = set(agent_output.get("entities", agent_output.get("extracted", agent_output.get("items", []))))
        elif isinstance(agent_output, list):
            output_items = set(agent_output)
        else:
            output_items = {str(agent_output)}
        
        # Convert to sets of strings for comparison
        truth_items = {str(item) for item in truth_items}
        output_items = {str(item) for item in output_items}
        
        # Calculate precision, recall, F1
        if len(output_items) == 0:
            return 0.0
        
        if len(truth_items) == 0:
            return 1.0 if len(output_items) == 0 else 0.0
        
        true_positives = len(truth_items & output_items)
        precision = true_positives / len(output_items) if len(output_items) > 0 else 0.0
        recall = true_positives / len(truth_items) if len(truth_items) > 0 else 0.0
        
        if precision + recall == 0:
            return 0.0
        
        f1 = 2 * (precision * recall) / (precision + recall)
        return float(f1)
    
    def name(self) -> str:
        return "accuracy"

