"""
Vector store for efficient document storage and retrieval.
"""

import os
import torch
import numpy as np
import faiss
import pickle
import logging
from typing import List, Tuple, Dict, Any, Optional

from src.core.document import Document

logger = logging.getLogger(__name__)


class VectorStore:
    """
    FAISS-based vector store for efficient similarity search.
    """

    def __init__(self, embedding_dim: int, use_gpu: bool = True):
        """
        Initialize the vector store.

        Args:
            embedding_dim: Dimension of embeddings
            use_gpu: Whether to use GPU for FAISS
        """
        self.embedding_dim = embedding_dim
        self.use_gpu = use_gpu

        # Create FAISS index
        # if use_gpu and torch.cuda.is_available():
        #     res = faiss.StandardGpuResources()
        #     self.index = faiss.GpuIndexFlatIP(res, embedding_dim)
        #     logger.info(f"Initialized GPU FAISS index (dim={embedding_dim})")
        # else:
        self.index = faiss.IndexFlatIP(embedding_dim)
        logger.info(f"Initialized CPU FAISS index (dim={embedding_dim})")

        self.documents: List[Document] = []
        self.embeddings_cache: Dict[str, np.ndarray] = {}

    def add_documents(self, documents: List[Document], embeddings: np.ndarray):
        """
        Add documents and their embeddings to the store.

        Args:
            documents: List of documents to add
            embeddings: Corresponding embeddings (normalized)
        """
        if len(documents) != len(embeddings):
            raise ValueError("Number of documents must match number of embeddings")

        # Convert to numpy if tensor
        if torch.is_tensor(embeddings):
            embeddings = embeddings.cpu().numpy()

        # Ensure correct shape and dtype
        embeddings = embeddings.astype('float32')

        # Add to FAISS index
        self.index.add(embeddings)

        # Store documents and cache embeddings
        for i, doc in enumerate(documents):
            self.documents.append(doc)
            self.embeddings_cache[doc.id] = embeddings[i]

        logger.info(f"Added {len(documents)} documents. Total: {len(self.documents)}")

    def search(
        self,
        query_embedding: np.ndarray,
        k: int = 5
    ) -> List[Tuple[Document, float]]:
        """
        Search for similar documents.

        Args:
            query_embedding: Query embedding vector
            k: Number of results to return

        Returns:
            List of (document, score) tuples
        """
        if torch.is_tensor(query_embedding):
            query_embedding = query_embedding.cpu().numpy()

        query_embedding = query_embedding.astype('float32')
        if len(query_embedding.shape) == 1:
            query_embedding = query_embedding.reshape(1, -1)

        # Search in FAISS
        k_actual = min(k, len(self.documents))
        if k_actual == 0:
            return []

        scores, indices = self.index.search(query_embedding, k_actual)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < len(self.documents) and idx >= 0:
                results.append((self.documents[idx], float(score)))

        return results

    def get_document_by_id(self, doc_id: str) -> Optional[Document]:
        """Get a document by its ID."""
        for doc in self.documents:
            if doc.id == doc_id:
                return doc
        return None

    def clear(self):
        """Clear all documents from the store."""
        self.index.reset()
        self.documents.clear()
        self.embeddings_cache.clear()
        logger.info("Vector store cleared")

    def save(self, directory: str):
        """Save the store to disk."""
        os.makedirs(directory, exist_ok=True)

        # Save FAISS index
        if self.use_gpu and torch.cuda.is_available():
            cpu_index = faiss.index_gpu_to_cpu(self.index)
            faiss.write_index(cpu_index, os.path.join(directory, 'faiss.index'))
        else:
            faiss.write_index(self.index, os.path.join(directory, 'faiss.index'))

        # Save documents and metadata
        with open(os.path.join(directory, 'documents.pkl'), 'wb') as f:
            pickle.dump({
                'documents': self.documents,
                'embeddings_cache': self.embeddings_cache,
                'embedding_dim': self.embedding_dim
            }, f)

        logger.info(f"Vector store saved to {directory}")

    @classmethod
    def load(cls, directory: str, use_gpu: bool = True):
        """Load the store from disk."""
        # Load metadata
        with open(os.path.join(directory, 'documents.pkl'), 'rb') as f:
            data = pickle.load(f)

        # Create store
        store = cls(data['embedding_dim'], use_gpu)
        store.documents = data['documents']
        store.embeddings_cache = data['embeddings_cache']

        # Load FAISS index
        cpu_index = faiss.read_index(os.path.join(directory, 'faiss.index'))
        if use_gpu and torch.cuda.is_available():
            res = faiss.StandardGpuResources()
            store.index = faiss.index_cpu_to_gpu(res, 0, cpu_index)
        else:
            store.index = cpu_index

        logger.info(f"Vector store loaded from {directory} with {len(store.documents)} documents")
        return store

    def __len__(self) -> int:
        """Return the number of documents in the store."""
        return len(self.documents)
