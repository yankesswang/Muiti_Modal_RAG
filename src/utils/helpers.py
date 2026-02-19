"""
Helper utilities for the RAG system.
"""

import logging
from typing import Optional
from src.core.rag import MultimodalRAG

logger = logging.getLogger(__name__)


def create_rag_system(
    embedding_model: str = "Qwen/Qwen3-VL-Embedding-2B",
    reranker_model: Optional[str] = "Qwen/Qwen3-VL-Reranker-2B",
    use_gpu: bool = True,
    **kwargs
) -> MultimodalRAG:
    """
    Convenience function to create a RAG system with default settings.

    Args:
        embedding_model: Path to embedding model (default: 2B model)
        reranker_model: Path to reranker model (default: 2B model, set to None to disable)
        use_gpu: Whether to use GPU
        **kwargs: Additional model arguments (e.g., torch_dtype, attn_implementation)

    Returns:
        Configured MultimodalRAG system

    Example:
        ```python
        # Basic usage
        rag = create_rag_system()

        # Without reranker
        rag = create_rag_system(reranker_model=None)

        # With custom settings
        import torch
        rag = create_rag_system(
            torch_dtype=torch.bfloat16,
            attn_implementation="flash_attention_2"
        )
        ```
    """
    logger.info("Creating RAG system with:")
    logger.info(f"  Embedding model: {embedding_model}")
    logger.info(f"  Reranker model: {reranker_model or 'None (disabled)'}")
    logger.info(f"  GPU: {use_gpu}")

    rag = MultimodalRAG(
        embedding_model_path=embedding_model,
        reranker_model_path=reranker_model,
        use_gpu=use_gpu,
        **kwargs
    )

    return rag


def setup_logging(level=logging.INFO, log_file: Optional[str] = None):
    """
    Setup logging configuration with both console and file output.

    Args:
        level: Logging level (default: INFO)
        log_file: Path to log file (default: logs/rag_system.log)
    """
    import os
    from datetime import datetime

    # Create logs directory
    log_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 'logs')
    os.makedirs(log_dir, exist_ok=True)

    # Default log file with timestamp
    if log_file is None:
        log_file = os.path.join(log_dir, 'rag_system.log')

    # Create formatters
    detailed_formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )

    # Get root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(level)

    # Clear existing handlers
    root_logger.handlers = []

    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(level)
    console_handler.setFormatter(detailed_formatter)
    root_logger.addHandler(console_handler)

    # File handler (append mode)
    file_handler = logging.FileHandler(log_file, mode='a', encoding='utf-8')
    file_handler.setLevel(level)
    file_handler.setFormatter(detailed_formatter)
    root_logger.addHandler(file_handler)

    # Log startup message
    logging.info("=" * 60)
    logging.info(f"Logging initialized - Log file: {log_file}")
    logging.info("=" * 60)
