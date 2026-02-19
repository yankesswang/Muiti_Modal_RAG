import os
import faiss
import pickle
import torch
import numpy as np
import logging
from typing import List, Dict, Tuple, Optional
from src.core.types import Document

logger = logging.getLogger(__name__)

class MultiEmbeddingStore:
    """
    Vector store with support for multiple embedding models.
    Combines embeddings from different models for richer representation.
    """

    def __init__(self, embedding_dim: int, use_gpu: bool = True):
        """
        Initialize the multi-embedding store.

        Args:
            embedding_dim: Dimension of embeddings
            use_gpu: Whether to use GPU for FAISS
        """
        self.embedding_dim = embedding_dim
        self.use_gpu = use_gpu

        # Create FAISS index
        self.use_gpu = use_gpu and torch.cuda.is_available() and hasattr(faiss, 'StandardGpuResources')
        
        if self.use_gpu:
            try:
                res = faiss.StandardGpuResources()
                self.index = faiss.GpuIndexFlatIP(res, embedding_dim)
            except Exception as e:
                logger.warning(f"Failed to initialize FAISS GPU index: {e}. Falling back to CPU.")
                self.use_gpu = False
                self.index = faiss.IndexFlatIP(embedding_dim)
        else:
            self.index = faiss.IndexFlatIP(embedding_dim)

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
        start_idx = len(self.documents)
        for i, doc in enumerate(documents):
            self.documents.append(doc)
            self.embeddings_cache[doc.id] = embeddings[i]

        logger.info(f"Added {len(documents)} documents. Total: {len(self.documents)}")

    def search(self, query_embedding: np.ndarray, k: int = 5) -> List[Tuple[Document, float]]:
        """
        Search for similar documents.

        Args:
            query_embedding: Query embedding vector
            k: Number of results to return

        Returns:
            List of (document, score) tuples
        """
        n_docs = len(self.documents)
        n_vectors = self.index.ntotal

        logger.info(f"Search called: k={k}, documents={n_docs}, index_vectors={n_vectors}")

        # Early return if index is empty
        if n_vectors == 0 or n_docs == 0:
            logger.warning("Search on empty store: no documents or no vectors in index")
            return []

        if torch.is_tensor(query_embedding):
            query_embedding = query_embedding.cpu().numpy()

        query_embedding = query_embedding.astype('float32')
        if len(query_embedding.shape) == 1:
            query_embedding = query_embedding.reshape(1, -1)

        # Use index.ntotal for the actual FAISS vector count
        actual_k = min(k, n_vectors)

        # Search in FAISS
        scores, indices = self.index.search(query_embedding, actual_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if 0 <= idx < n_docs:
                results.append((self.documents[idx], float(score)))

        logger.info(f"Search returned {len(results)} results")
        return results

    def save(self, directory: str):
        """Save the store to disk."""
        os.makedirs(directory, exist_ok=True)

        # Save FAISS index
        if self.use_gpu:
            # Convert GPU index to CPU for saving
            try:
                cpu_index = faiss.index_gpu_to_cpu(self.index)
            except Exception as e:
                logger.warning(f"Could not convert GPU index to CPU: {e}. Saving as is.")
                cpu_index = self.index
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

        logger.info(f"Store saved to {directory}")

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
        
        # Check if we should use GPU
        use_gpu_for_index = use_gpu and torch.cuda.is_available() and hasattr(faiss, 'StandardGpuResources')
        
        if use_gpu_for_index:
            try:
                res = faiss.StandardGpuResources()
                store.index = faiss.index_cpu_to_gpu(res, 0, cpu_index)
                store.use_gpu = True
            except Exception as e:
                logger.warning(f"Failed to move FAISS index to GPU: {e}. Using CPU.")
                store.index = cpu_index
                store.use_gpu = False
        else:
            store.index = cpu_index
            store.use_gpu = False

        logger.info(f"Store loaded from {directory}")
        return store
