import os
import torch
import logging
from typing import List, Dict, Union, Optional, Any
from PIL import Image

# Import internal modules
from src.core.types import Document, RetrievalResult
from src.core.store import MultiEmbeddingStore
from src.models.qwen3_vl_embedding import Qwen3VLEmbedder
from src.models.qwen3_vl_reranker import Qwen3VLReranker
from transformers import Qwen3VLForConditionalGeneration, AutoProcessor

logger = logging.getLogger(__name__)

class MultimodalRAG:
    """
    Comprehensive multimodal RAG system with multi-embedding and reranking.
    """

    def __init__(
        self,
        embedding_models: List[Dict[str, Any]],
        reranker_model: Optional[str] = None,
        generator_model: Optional[str] = None,
        use_gpu: bool = True,
        **kwargs
    ):
        """
        Initialize the multimodal RAG system.

        Args:
            embedding_models: List of embedding model configurations
                Example: [
                    {"path": "Qwen/Qwen3-VL-Embedding-2B", "weight": 0.5},
                    {"path": "Qwen/Qwen3-VL-Embedding-8B", "weight": 0.5}
                ]
            reranker_model: Path to reranker model
            generator_model: Path to generator model
            use_gpu: Whether to use GPU
            **kwargs: Additional arguments for models
        """
        self.device = torch.device("cuda" if torch.cuda.is_available() and use_gpu else "cpu")
        self.use_gpu = use_gpu

        # Initialize embedding models
        logger.info("Initializing embedding models...")
        self.embedders = []
        self.embedding_weights = []

        for config in embedding_models:
            model_path = config.get('path')
            weight = config.get('weight', 1.0 / len(embedding_models))
            model_kwargs = config.get('kwargs', {})
            model_kwargs.update(kwargs)

            embedder = Qwen3VLEmbedder(model_path, **model_kwargs)
            self.embedders.append(embedder)
            self.embedding_weights.append(weight)
            logger.info(f"Loaded embedding model: {model_path} (weight: {weight})")

        # Normalize weights
        total_weight = sum(self.embedding_weights)
        self.embedding_weights = [w / total_weight for w in self.embedding_weights]

        # Determine actual embedding dimension by running a test embedding
        # This is more reliable than reading from config which may not match
        try:
            test_input = [{'text': 'test', 'instruction': 'test'}]
            test_embedding = self.embedders[0].process(test_input, normalize=True)
            self.embedding_dim = test_embedding.shape[-1]
            logger.info(f"Embedding dimension: {self.embedding_dim}")
        except Exception as e:
            # Fallback to config if test fails
            try:
                self.embedding_dim = self.embedders[0].model.config.hidden_size
            except AttributeError:
                config = self.embedders[0].model.config
                self.embedding_dim = getattr(config, 'hidden_size', getattr(config, 'd_model', 1536))
            logger.warning(f"Could not determine embedding dim from test ({e}), using config: {self.embedding_dim}")

        # Initialize vector store
        self.store = MultiEmbeddingStore(self.embedding_dim, use_gpu)

        # Initialize reranker (optional)
        self.reranker = None
        if reranker_model:
            logger.info(f"Initializing reranker: {reranker_model}")
            reranker_kwargs = kwargs.copy()
            self.reranker = Qwen3VLReranker(reranker_model, **reranker_kwargs)

        # Initialize generator (optional)
        self.generator = None
        self.processor = None
        if generator_model:
            logger.info(f"Initializing generator: {generator_model}")
            self.generator = Qwen3VLForConditionalGeneration.from_pretrained(
                generator_model,
                torch_dtype=kwargs.get('torch_dtype', torch.bfloat16),
                device_map="auto"
            )
            self.processor = AutoProcessor.from_pretrained(generator_model)
            self.generator.eval()

    def _compute_multi_embeddings(self, inputs: List[Dict[str, Any]]) -> torch.Tensor:
        """
        Compute embeddings using multiple models and combine them.

        Args:
            inputs: List of input dictionaries

        Returns:
            Combined embeddings tensor
        """
        all_embeddings = []

        for embedder, weight in zip(self.embedders, self.embedding_weights):
            embeddings = embedder.process(inputs, normalize=True)
            all_embeddings.append(embeddings * weight)

        # Combine embeddings (weighted sum)
        combined = torch.stack(all_embeddings).sum(dim=0)

        # Re-normalize after combination
        combined = torch.nn.functional.normalize(combined, p=2, dim=-1)

        return combined

    def add_documents(
        self,
        documents: List[Document],
        batch_size: int = 8,
        show_progress: bool = True
    ):
        """
        Add documents to the RAG system.

        Args:
            documents: List of documents to add
            batch_size: Batch size for embedding computation
            show_progress: Whether to show progress
        """
        logger.info(f"Adding {len(documents)} documents...")

        all_embeddings = []
        successful_docs = []

        # Process in batches
        for i in range(0, len(documents), batch_size):
            batch = documents[i:i + batch_size]
            batch_inputs = [doc.to_dict() for doc in batch]

            try:
                # Compute multi-embeddings
                embeddings = self._compute_multi_embeddings(batch_inputs)
                all_embeddings.append(embeddings)
                successful_docs.extend(batch)
            except Exception as e:
                logger.warning(f"Batch {i}-{i+len(batch)} failed ({e}), retrying one by one...")
                # Fall back to per-document processing
                for j, (doc, single_input) in enumerate(zip(batch, batch_inputs)):
                    try:
                        single_emb = self._compute_multi_embeddings([single_input])
                        all_embeddings.append(single_emb)
                        successful_docs.append(doc)
                    except Exception as e2:
                        logger.error(f"Skipping document '{doc.metadata.get('filename', doc.id)}': {e2}")

            if show_progress:
                logger.info(f"Processed {min(i + batch_size, len(documents))}/{len(documents)} documents "
                            f"({len(successful_docs)} successful)")

        if not all_embeddings:
            logger.error("No documents were successfully embedded")
            return

        # Concatenate all embeddings
        all_embeddings = torch.cat(all_embeddings, dim=0)

        # Add to store
        self.store.add_documents(successful_docs, all_embeddings)
        logger.info(f"Successfully indexed {len(successful_docs)}/{len(documents)} documents")

    def retrieve(
        self,
        query: Dict[str, Any],
        k: int = 5,
        use_reranker: bool = True,
        rerank_top_k: Optional[int] = None
    ) -> List[RetrievalResult]:
        """
        Retrieve relevant documents for a query.

        Args:
            query: Query dictionary with text/image/video
            k: Number of results to return
            use_reranker: Whether to use reranker
            rerank_top_k: Number of top results to rerank (default: k*3)

        Returns:
            List of retrieval results
        """
        # Compute query embedding
        query_embedding = self._compute_multi_embeddings([query])

        # Initial retrieval
        initial_k = rerank_top_k or (k * 3 if use_reranker and self.reranker else k)
        initial_results = self.store.search(query_embedding, k=initial_k)

        logger.info(f"Initial retrieval: requested={initial_k}, got={len(initial_results)}")

        if not initial_results:
            return []

        # Apply reranking if enabled
        if use_reranker and self.reranker:
            logger.info(f"Reranking top {len(initial_results)} results...")

            # Prepare reranker inputs
            reranker_inputs = {
                'query': query,
                'documents': [doc.to_dict() for doc, _ in initial_results],
                'instruction': query.get('instruction', 'Retrieve relevant documents.')
            }

            # Get reranker scores
            rerank_scores = self.reranker.process(reranker_inputs)

            logger.info(f"Reranker returned {len(rerank_scores)} scores for {len(initial_results)} candidates")

            # If reranker returned no scores, fall back to initial results
            if not rerank_scores:
                logger.warning("Reranker returned empty scores, falling back to initial ranking")
                return [
                    RetrievalResult(doc, score, rank=i+1)
                    for i, (doc, score) in enumerate(initial_results[:k])
                ]

            # Combine with initial scores
            combined_results = []
            for i, ((doc, initial_score), rerank_score) in enumerate(zip(initial_results, rerank_scores)):
                combined_results.append((doc, rerank_score, initial_score))

            # Sort by reranker score
            combined_results.sort(key=lambda x: x[1], reverse=True)

            # Take top k
            final_results = [
                RetrievalResult(doc, score, rank=i+1)
                for i, (doc, score, _) in enumerate(combined_results[:k])
            ]
        else:
            final_results = [
                RetrievalResult(doc, score, rank=i+1)
                for i, (doc, score) in enumerate(initial_results[:k])
            ]

        return final_results

    def generate(
        self,
        query: str,
        retrieved_docs: List[RetrievalResult],
        max_new_tokens: int = 512,
        include_images: bool = True,
        max_context_docs: int = 3
    ) -> str:
        """
        Generate an answer using retrieved documents.

        Args:
            query: Query string
            retrieved_docs: Retrieved documents
            max_new_tokens: Maximum tokens to generate
            include_images: Whether to include images in context
            max_context_docs: Maximum documents to include in context

        Returns:
            Generated answer
        """
        if not self.generator or not self.processor:
            raise ValueError("Generator model not initialized")

        # Build context from retrieved documents
        context_parts = []
        images = []

        for i, result in enumerate(retrieved_docs[:max_context_docs]):
            doc = result.document
            context_parts.append(f"[Document {i+1}]")

            if doc.text:
                context_parts.append(doc.text)

            if include_images and doc.image:
                images.append(doc.image)

        context = "\n\n".join(context_parts)

        # Build prompt
        prompt = f"Based on the following documents, please answer the question.\n\n{context}\n\nQuestion: {query}\n\nAnswer:"

        # Prepare messages
        content = [{"type": "text", "text": prompt}]

        # Add images if available
        for img in images[:3]:  # Limit to 3 images
            if isinstance(img, str):
                content.insert(0, {"type": "image", "image": img})
            elif isinstance(img, Image.Image):
                content.insert(0, {"type": "image", "image": img})

        messages = [{"role": "user", "content": content}]

        # Generate
        inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt"
        )
        inputs = inputs.to(self.generator.device)

        with torch.no_grad():
            generated_ids = self.generator.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False
            )

        # Decode
        generated_ids_trimmed = [
            out_ids[len(in_ids):]
            for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]

        answer = self.processor.batch_decode(
            generated_ids_trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False
        )[0]

        return answer

    def query(
        self,
        query: Union[str, Dict[str, Any]],
        k: int = 5,
        use_reranker: bool = True,
        generate_answer: bool = True,
        **kwargs
    ) -> Dict[str, Any]:
        """
        End-to-end query pipeline.

        Args:
            query: Query string or dictionary
            k: Number of documents to retrieve
            use_reranker: Whether to use reranker
            generate_answer: Whether to generate an answer
            **kwargs: Additional arguments

        Returns:
            Dictionary with results and optionally generated answer
        """
        # Convert query to dict if string
        if isinstance(query, str):
            query_dict = {'text': query}
            query_str = query
        else:
            query_dict = query
            query_str = query.get('text', 'Query')

        # Retrieve documents
        results = self.retrieve(
            query_dict,
            k=k,
            use_reranker=use_reranker,
            **kwargs
        )

        output = {
            'query': query_str,
            'results': results,
            'num_results': len(results)
        }

        # Generate answer if requested
        if generate_answer and self.generator and results:
            answer = self.generate(
                query_str,
                results,
                **kwargs
            )
            output['answer'] = answer

        return output

    def save(self, directory: str):
        """Save the RAG system to disk."""
        os.makedirs(directory, exist_ok=True)
        self.store.save(os.path.join(directory, 'store'))
        logger.info(f"RAG system saved to {directory}")

    def load_store(self, directory: str):
        """Load document store from disk."""
        self.store = MultiEmbeddingStore.load(
            os.path.join(directory, 'store'),
            use_gpu=self.use_gpu
        )
        logger.info(f"Loaded {len(self.store.documents)} documents")


def create_rag_system(
    embedding_model: str = "Qwen/Qwen3-VL-Embedding-2B",
    reranker_model: Optional[str] = "Qwen/Qwen3-VL-Reranker-2B",
    generator_model: Optional[str] = "Qwen/Qwen3-VL-2B-Instruct",
    use_multi_embedding: bool = False,
    **kwargs
) -> MultimodalRAG:
    """
    Convenience function to create a RAG system.

    Args:
        embedding_model: Path to embedding model
        reranker_model: Path to reranker model (optional)
        generator_model: Path to generator model (optional)
        use_multi_embedding: Whether to use multiple embedding models
        **kwargs: Additional model arguments

    Returns:
        Configured MultimodalRAG system
    """
    if use_multi_embedding:
        # Use both 2B and 8B models
        embedding_models = [
            {"path": "Qwen/Qwen3-VL-Embedding-2B", "weight": 0.4},
            {"path": "Qwen/Qwen3-VL-Embedding-8B", "weight": 0.6}
        ]
    else:
        embedding_models = [{"path": embedding_model, "weight": 1.0}]

    return MultimodalRAG(
        embedding_models=embedding_models,
        reranker_model=reranker_model,
        generator_model=generator_model,
        **kwargs
    )
