"""
Quick test for Embedder and Reranker - Minimal example.

This script tests if your models load and work with minimal code.

Usage:
    python quick_test.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

print("\n" + "="*60)
print("  Quick Model Test")
print("="*60 + "\n")

# ============================================================================
# Test Embedder
# ============================================================================

print("TEST 1: Embedder")
print("-"*60)

try:
    from src.models.embedder import Embedder
    import numpy as np

    print("Loading embedder...")
    embedder = Embedder(
        model_path="Qwen/Qwen3-VL-Embedding-2B",
        device='cuda'  # or 'cpu'
    )
    print("✓ Loaded!\n")

    # Test 1: Text embeddings
    # print("Encoding texts...")
    # texts = ["Hello world", "Machine learning", "Cooking recipes"]
    # embeddings = embedder.embed(texts)

    # print(f"✓ Generated {len(embeddings)} embeddings")
    # print(f"  Shape: {embeddings.shape}")
    # print(f"  First 3 values: {embeddings[0, :3]}\n")

    # Test 2: Image embedding (if images available)
    # from pathlib import Path

    # images = list(Path("data").glob("*.jpg"))

    # if images:
    #     print(f"Encoding image: {images[0].name}")
    #     img_emb = embedder.encode_image([str(images[0])])
    #     print(f"✓ Generated image embedding")
    #     print(f"  Shape: {img_emb.shape}")
    #     print(f"  First 3 values: {img_emb[0, :3]}\n")
    inputs = [{
    "text": "A man playing basketball.",
    "video": "/home/trx50/Project/LLM_algorithm/llm_test/multi_rag/data/5.mp4",
}]
    embeddings = embedder.embed(inputs)

    print(f"✓ Generated {len(embeddings)} embeddings")
    print(f"  Shape: {embeddings.shape}")
    print(f"  First 3 values: {embeddings[0, :3]}\n")
    print("✓ Embedder test PASSED!\n")

except Exception as e:
    print(f"❌ Embedder test FAILED: {e}\n")
    import traceback
    traceback.print_exc()

