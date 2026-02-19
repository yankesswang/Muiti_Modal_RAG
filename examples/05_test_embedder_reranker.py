"""
Example: Direct usage of Embedder and Reranker models.

This example shows how to use the Qwen3-VL embedder and reranker directly
without the full RAG system.

Run:
    python examples/05_test_embedder_reranker.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import numpy as np
from pathlib import Path
from src.models.embedder import Embedder
from src.models.reranker import Reranker

print("\n" + "="*70)
print("  Qwen3-VL Embedder and Reranker Example")
print("="*70 + "\n")

# ============================================================================
# Part 1: Using the Embedder
# ============================================================================

print("PART 1: Using the Embedder")
print("-"*70 + "\n")

# Initialize embedder
print("1. Initializing embedder...")
embedder = Embedder(
    model_path="Qwen/Qwen3-VL-Embedding-2B",  # or path to local model
    max_length=8192,
    device='cuda'  # or 'cpu'
)
print("✓ Embedder initialized\n")

# Example 1: Encode text
print("2. Encoding text documents...")
documents = [
    "The quick brown fox jumps over the lazy dog.",
    "Machine learning is a subset of artificial intelligence.",
    "Python is a popular programming language for data science.",
    "The weather is sunny today."
]

# Generate embeddings
text_embeddings = embedder.encode_text(documents)

print(f"✓ Generated embeddings for {len(documents)} documents")
print(f"  Embedding shape: {text_embeddings.shape}")
print(f"  Each document → {text_embeddings.shape[1]}-dimensional vector\n")

# Example 2: Encode images
print("3. Encoding images...")
data_folder = Path(__file__).parent.parent / "data"
image_files = list(data_folder.glob("*.jpg")) + list(data_folder.glob("*.png"))

if len(image_files) > 0:
    # Encode first image
    image_paths = [str(image_files[0])]
    image_embeddings = embedder.encode_image(image_paths)

    print(f"✓ Generated embedding for: {image_files[0].name}")
    print(f"  Embedding shape: {image_embeddings.shape}\n")
else:
    print("⚠️  No images found in data/ folder\n")

# Example 3: Compute similarity
print("4. Computing text similarity...")
query = "Tell me about programming languages"
query_embedding = embedder.encode_text([query])[0]

# Calculate cosine similarity (dot product for normalized vectors)
similarities = []
for i, doc in enumerate(documents):
    doc_emb = text_embeddings[i]
    similarity = np.dot(query_embedding, doc_emb)
    similarities.append((i, similarity, doc))

# Sort by similarity
similarities.sort(key=lambda x: x[1], reverse=True)

print(f"Query: '{query}'")
print("\nMost similar documents:")
for rank, (idx, sim, doc) in enumerate(similarities[:3], 1):
    print(f"  {rank}. Similarity: {sim:.4f}")
    print(f"     Document: {doc[:60]}...\n")

# ============================================================================
# Part 2: Using the Reranker
# ============================================================================

print("="*70)
print("PART 2: Using the Reranker")
print("-"*70 + "\n")

# Initialize reranker
print("1. Initializing reranker...")
reranker = Reranker(
    model_path="Qwen/Qwen3-VL-Reranker-2B",  # or path to local model
    device='cuda'  # or 'cpu'
)
print("✓ Reranker initialized\n")

# Example: Rerank documents
print("2. Reranking documents...")
query = "What is machine learning and AI?"
candidates = [
    "Artificial intelligence enables machines to perform tasks that typically require human intelligence.",
    "Machine learning is a method where computers learn from data without explicit programming.",
    "Pizza is a traditional Italian dish consisting of a flat base of dough topped with sauce and cheese.",
    "Deep learning uses neural networks with multiple layers to learn hierarchical representations.",
    "The capital of France is Paris, located in the north-central part of the country."
]

print(f"Query: '{query}'")
print(f"\nReranking {len(candidates)} candidate documents...")

# Compute relevance scores
scores = reranker.compute_scores(query, candidates)

print("\n✓ Reranking complete!")
print("\nRanked results:")

# Sort by score
ranked_results = sorted(
    zip(scores, candidates),
    key=lambda x: x[0],
    reverse=True
)

for rank, (score, doc) in enumerate(ranked_results, 1):
    print(f"\n{rank}. Score: {score:.4f}")
    print(f"   {doc[:70]}...")

# ============================================================================
# Part 3: Combined Pipeline
# ============================================================================

print("\n" + "="*70)
print("PART 3: Combined Retrieval + Reranking Pipeline")
print("-"*70 + "\n")

# Corpus of documents
corpus = [
    {"id": "doc1", "text": "Python is widely used for web development and data analysis."},
    {"id": "doc2", "text": "Machine learning algorithms can predict future trends from historical data."},
    {"id": "doc3", "text": "Chocolate cake is a popular dessert made with cocoa powder."},
    {"id": "doc4", "text": "Neural networks are computational models inspired by biological neurons."},
    {"id": "doc5", "text": "Basketball is a team sport played on a rectangular court."},
    {"id": "doc6", "text": "Deep learning has revolutionized computer vision and natural language processing."},
]

query = "How does AI learn from data?"

print(f"Corpus: {len(corpus)} documents")
print(f"Query: '{query}'\n")

# STAGE 1: Initial retrieval with embeddings
print("STAGE 1: Embedding-based retrieval")
print("-"*50)

# Encode query and documents
query_emb = embedder.encode_text([query])[0]
doc_texts = [d['text'] for d in corpus]
doc_embs = embedder.encode_text(doc_texts)

# Calculate similarities
similarities = [np.dot(query_emb, doc_emb) for doc_emb in doc_embs]

# Get top-k candidates (e.g., top 3)
k = 3
top_k_indices = np.argsort(similarities)[::-1][:k]

print(f"Top {k} candidates:")
for i, idx in enumerate(top_k_indices, 1):
    print(f"  {i}. {corpus[idx]['id']} (similarity: {similarities[idx]:.4f})")
    print(f"     {corpus[idx]['text'][:60]}...")

# STAGE 2: Rerank top candidates
print(f"\nSTAGE 2: Reranking top {k} candidates")
print("-"*50)

candidate_texts = [corpus[idx]['text'] for idx in top_k_indices]
rerank_scores = reranker.compute_scores(query, candidate_texts)

# Combine indices with scores
reranked = sorted(
    zip(top_k_indices, rerank_scores),
    key=lambda x: x[1],
    reverse=True
)

print("Final ranked results:")
for rank, (idx, score) in enumerate(reranked, 1):
    print(f"\n{rank}. {corpus[idx]['id']} (rerank score: {score:.4f})")
    print(f"   {corpus[idx]['text']}")

# ============================================================================
# Summary
# ============================================================================

print("\n" + "="*70)
print("Summary")
print("="*70)
print("""
✓ Embedder: Converts text/images to dense vectors for similarity search
✓ Reranker: Computes precise relevance scores for query-document pairs

Pipeline:
  1. Embedder retrieves top-k candidates (fast, approximate)
  2. Reranker re-scores candidates (slower, more accurate)
  3. Final results combine both stages for best performance

This is the core of the RAG system!
""")
print("="*70 + "\n")
