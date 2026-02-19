"""
Multimodal RAG System

A production-ready multimodal RAG system with embedding and reranking.
"""

__version__ = "1.0.0"

from src.core.document import Document, RetrievalResult
from src.core.rag import MultimodalRAG
from src.utils.helpers import create_rag_system

__all__ = [
    'Document',
    'RetrievalResult',
    'MultimodalRAG',
    'create_rag_system',
]
