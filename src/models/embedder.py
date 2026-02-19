"""
Embedder model wrapper for Qwen3-VL-Embedding.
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

from src.models.qwen3_vl_embedding import Qwen3VLEmbedder as QwenEmbedder


logger = logging.getLogger(__name__)


class Embedder:
    """
    Wrapper for Qwen3-VL embedding model with simplified interface.
    """

    def __init__(
        self,
        model_path: str,
        max_length: int = 8192,
        device: str = None,
        **kwargs
    ):
        """
        Initialize the embedder.

        Args:
            model_path: Path to the embedding model
            max_length: Maximum sequence length
            device: Device to use ('cuda' or 'cpu')
            **kwargs: Additional model arguments
        """
        if QwenEmbedder is None:
            raise ImportError(
                "Could not import Qwen3VLEmbedder. "
                "Make sure Qwen3-VL-Embedding directory exists."
            )

        self.model_path = model_path
        self.max_length = max_length

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device

        logger.info(f"Loading embedding model from {model_path}...")
        logger.info(f"Using device: {self.device}")

        # Initialize the model
        self.model = QwenEmbedder(
            model_name_or_path=model_path,
            max_length=max_length,
            **kwargs
        )

        # self.embedding_dim = self.model.model.config.hidden_size
        # logger.info(f"Embedding model loaded (dim={self.embedding_dim})")

    def embed(
        self,
        inputs: List[Dict[str, Any]],
        normalize: bool = True,
        show_progress: bool = False
    ) -> torch.Tensor:
        """
        Generate embeddings for inputs.

        Args:
            inputs: List of input dictionaries with text/image/video
            normalize: Whether to normalize embeddings
            show_progress: Whether to show progress

        Returns:
            Tensor of embeddings
        """
        if show_progress:
            logger.info(f"Generating embeddings for {len(inputs)} inputs...")

        embeddings = self.model.process(inputs, normalize=normalize)

        if show_progress:
            logger.info(f"Generated embeddings with shape {embeddings.shape}")

        return embeddings

    def embed_batch(
        self,
        inputs: List[Dict[str, Any]],
        batch_size: int = 8,
        normalize: bool = True,
        show_progress: bool = True
    ) -> torch.Tensor:
        """
        Generate embeddings in batches.

        Args:
            inputs: List of input dictionaries
            batch_size: Batch size for processing
            normalize: Whether to normalize embeddings
            show_progress: Whether to show progress

        Returns:
            Tensor of all embeddings
        """
        all_embeddings = []

        for i in range(0, len(inputs), batch_size):
            batch = inputs[i:i + batch_size]
            embeddings = self.embed(batch, normalize=normalize, show_progress=False)
            all_embeddings.append(embeddings)

            if show_progress:
                logger.info(
                    f"Processed {min(i + batch_size, len(inputs))}/{len(inputs)} inputs"
                )

        return torch.cat(all_embeddings, dim=0)

    # def get_embedding_dim(self) -> int:
    #     """Get the embedding dimension."""
    #     return self.embedding_dim

if __name__ == "__main__":
    # Quick test for Embedder
    embedder = Embedder(
        model_path="Qwen/Qwen3-VL-Embedding-2B",
        device='cuda'  # or 'cpu'
    )

    inputs = [
        {"text": "What is AI?"},
        {"text": "Explain the concept of artificial intelligence."},
        {"text": "What are the applications of machine learning?"},
        {
        "image": "https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen-VL/assets/demo.jpeg"
    }
    ]

    embeddings = embedder.embed(inputs)
    print("Generated Embeddings:")
    for i, emb in enumerate(embeddings):
        print(f"  Input {i}: {emb[:5]}...")
