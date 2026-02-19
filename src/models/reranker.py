"""
Reranker model wrapper for Qwen3-VL-Reranker.
"""

import sys
import os
import torch
import logging
from typing import List, Dict, Any

# Add Qwen3-VL-Embedding to path
qwen_path = os.path.join(os.path.dirname(__file__), '../../Qwen3-VL-Embedding')
if os.path.exists(qwen_path):
    sys.path.insert(0, qwen_path)


from src.models.qwen3_vl_reranker import Qwen3VLReranker as QwenReranker


logger = logging.getLogger(__name__)


class Reranker:
    """
    Wrapper for Qwen3-VL reranker model with simplified interface.
    """

    def __init__(
        self,
        model_path: str,
        max_length: int = 8192,
        device: str = None,
        **kwargs
    ):
        """
        Initialize the reranker.

        Args:
            model_path: Path to the reranker model
            max_length: Maximum sequence length
            device: Device to use ('cuda' or 'cpu')
            **kwargs: Additional model arguments
        """
        if QwenReranker is None:
            raise ImportError(
                "Could not import Qwen3VLReranker. "
                "Make sure Qwen3-VL-Embedding directory exists."
            )

        self.model_path = model_path
        self.max_length = max_length

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device

        logger.info(f"Loading reranker model from {model_path}...")
        logger.info(f"Using device: {self.device}")

        # Initialize the model
        self.model = QwenReranker(
            model_name_or_path=model_path,
            max_length=max_length,
            **kwargs
        )

        logger.info("Reranker model loaded successfully")

    def rerank(
        self,
        query: Dict[str, Any],
        documents: List[Dict[str, Any]],
        instruction: str = None,
        fps: float = None,
        max_frames: int = None
    ) -> List[float]:
        """
        Rerank documents based on relevance to query.

        Args:
            query: Query dictionary with text/image/video
            documents: List of document dictionaries
            instruction: Optional task instruction

        Returns:
            List of relevance scores
        """
        if not documents:
            return []

        # Prepare reranker inputs
        reranker_inputs = {
            'query': query,
            'documents': documents,
        }

        if instruction:
            reranker_inputs['instruction'] = instruction
        else:
            reranker_inputs['instruction'] = query.get(
                'instruction',
                'Retrieve relevant documents.'
            )
        if fps is not None:
            reranker_inputs['fps'] = fps
        if max_frames is not None:
            reranker_inputs['max_frames'] = max_frames

        # Get scores
        scores = self.model.process(reranker_inputs)

        return scores

    def compute_scores(
        self,
        query: str,
        documents: List[str],
        instruction: str = None
    ) -> List[float]:
        """
        Compute relevance scores for text documents (simplified interface).

        Args:
            query: Query text string
            documents: List of document text strings
            instruction: Optional task instruction

        Returns:
            List of relevance scores
        """
        # Convert strings to dictionary format
        query_dict = {'text': query}
        doc_dicts = [{'text': doc} for doc in documents]

        # Call the main rerank method
        return self.rerank(query_dict, doc_dicts, instruction)

if __name__ == "__main__":
    # Quick test for Reranker
    query = "What is AI?"
    docs = [
        "AI is artificial intelligence",
        "Pizza is delicious food",
        "Machine learning is part of AI"
    ]

    reranker = Reranker(
        model_path="Qwen/Qwen3-VL-Reranker-2B",
        device='cuda'  # or 'cpu'
    )

    scores = reranker.compute_scores(query, docs)
    print("Relevance Scores:")
    for doc, score in zip(docs, scores):
        print(f"  {doc[:40]}...: {score:.4f}")
