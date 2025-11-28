"""Embedding utilities for semantic similarity computation."""

from typing import List, Optional, Tuple
import numpy as np

try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False
    SentenceTransformer = None


class EmbeddingModel:
    """Wrapper for sentence transformer models for semantic similarity.
    
    This class provides a unified interface for computing embeddings and
    calculating semantic similarity between texts. It uses the
    sentence-transformers library with configurable model selection.
    
    Default model: all-MiniLM-L6-v2 (fast, good quality)
    Alternative: all-mpnet-base-v2 (slower, higher quality)
    
    Attributes:
        model_name: Name of the sentence transformer model to use.
        model: The loaded SentenceTransformer instance.
    """
    
    DEFAULT_MODEL = "all-MiniLM-L6-v2"
    HIGH_QUALITY_MODEL = "all-mpnet-base-v2"
    
    def __init__(self, model_name: Optional[str] = None):
        """Initialize the embedding model.
        
        Args:
            model_name: Name of the sentence transformer model.
                       Defaults to all-MiniLM-L6-v2 for speed/quality balance.
        
        Raises:
            ImportError: If sentence-transformers is not installed.
        """
        if not SENTENCE_TRANSFORMERS_AVAILABLE:
            raise ImportError(
                "sentence-transformers is required for semantic similarity. "
                "Install it with: pip install sentence-transformers"
            )
        
        self.model_name = model_name or self.DEFAULT_MODEL
        self.model = SentenceTransformer(self.model_name)
    
    def encode(self, texts: List[str]) -> np.ndarray:
        """Encode texts into embedding vectors.
        
        Args:
            texts: List of text strings to encode.
        
        Returns:
            Numpy array of shape (len(texts), embedding_dim) containing
            the embeddings.
        """
        return self.model.encode(texts, convert_to_numpy=True)
    
    def similarity(self, text1: str, text2: str) -> float:
        """Compute cosine similarity between two texts.
        
        Args:
            text1: First text string.
            text2: Second text string.
        
        Returns:
            Cosine similarity score between -1 and 1 (typically 0 to 1).
        """
        embeddings = self.encode([text1, text2])
        return float(np.dot(embeddings[0], embeddings[1]) / (
            np.linalg.norm(embeddings[0]) * np.linalg.norm(embeddings[1])
        ))
    
    def batch_similarity(
        self,
        texts1: List[str],
        texts2: List[str]
    ) -> np.ndarray:
        """Compute pairwise cosine similarities between two lists of texts.
        
        Args:
            texts1: First list of text strings.
            texts2: Second list of text strings.
        
        Returns:
            Numpy array of shape (len(texts1), len(texts2)) containing
            pairwise similarity scores.
        """
        embeddings1 = self.encode(texts1)
        embeddings2 = self.encode(texts2)
        
        # Normalize embeddings
        embeddings1 = embeddings1 / np.linalg.norm(embeddings1, axis=1, keepdims=True)
        embeddings2 = embeddings2 / np.linalg.norm(embeddings2, axis=1, keepdims=True)
        
        # Compute cosine similarity matrix
        similarity_matrix = np.dot(embeddings1, embeddings2.T)
        return similarity_matrix


# Global model instance (lazy-loaded)
_global_model: Optional[EmbeddingModel] = None


def get_semantic_similarity(
    text1: str,
    text2: str,
    model_name: Optional[str] = None
) -> float:
    """Convenience function to compute semantic similarity between two texts.
    
    This function uses a global embedding model instance for efficiency.
    The model is loaded on first use.
    
    Args:
        text1: First text string.
        text2: Second text string.
        model_name: Optional model name override. Uses default if not provided.
    
    Returns:
        Cosine similarity score between -1 and 1 (typically 0 to 1).
    """
    global _global_model
    
    if _global_model is None or (
        model_name is not None and _global_model.model_name != model_name
    ):
        _global_model = EmbeddingModel(model_name=model_name)
    
    return _global_model.similarity(text1, text2)

