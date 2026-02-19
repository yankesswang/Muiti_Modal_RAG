"""
Test script to verify the Multimodal RAG system setup.

This script checks:
1. Required dependencies are installed
2. Models can be loaded
3. Basic functionality works
"""

import sys
import os


def test_imports():
    """Test that all required packages can be imported."""
    print("Testing imports...")

    required_packages = [
        ('torch', 'PyTorch'),
        ('transformers', 'Transformers'),
        ('faiss', 'FAISS'),
        ('PIL', 'Pillow'),
        ('numpy', 'NumPy'),
        ('scipy', 'SciPy'),
    ]

    failed = []
    for package, name in required_packages:
        try:
            __import__(package)
            print(f"  ✓ {name} installed")
        except ImportError:
            print(f"  ✗ {name} NOT installed")
            failed.append(name)

    if failed:
        print(f"\nMissing packages: {', '.join(failed)}")
        print("Install them with: pip install -r requirements.txt")
        return False

    print("All required packages installed!\n")
    return True


def test_cuda():
    """Test CUDA availability."""
    print("Testing CUDA...")
    import torch

    if torch.cuda.is_available():
        print(f"  ✓ CUDA available")
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        print(f"  Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    else:
        print(f"  ✗ CUDA not available (will use CPU)")

    print()
    return True


def test_multimodal_rag_import():
    """Test that the multimodal RAG system can be imported."""
    print("Testing multimodal_rag import...")

    try:
        from src.core import (
            MultimodalRAG,
            Document,
            create_rag_system
        )
        print("  ✓ multimodal_rag module imported successfully")
        return True
    except ImportError as e:
        print(f"  ✗ Failed to import multimodal_rag: {e}")
        print("\nMake sure:")
        print("  1. You're in the correct directory")
        print("  2. Qwen3-VL-Embedding directory exists")
        print("  3. All dependencies are installed")
        return False


def test_model_availability():
    """Test if models are available."""
    print("\nTesting model availability...")

    models_to_check = [
        ("Qwen/Qwen3-VL-Embedding-2B", "Embedding 2B"),
        ("Qwen/Qwen3-VL-Reranker-2B", "Reranker 2B"),
        ("Qwen/Qwen3-VL-2B-Instruct", "Generator 2B"),
    ]

    available = []
    for model_path, name in models_to_check:
        # Check if model exists locally
        local_path = f"./models/{model_path.split('/')[-1]}"
        if os.path.exists(local_path):
            print(f"  ✓ {name} found locally at {local_path}")
            available.append(name)
        else:
            print(f"  ✗ {name} not found locally (will download from HuggingFace)")

    if not available:
        print("\nNo models found locally. They will be downloaded on first use.")
        print("To download manually:")
        for model_path, name in models_to_check:
            print(f"  huggingface-cli download {model_path} --local-dir ./models/{model_path.split('/')[-1]}")

    print()
    return True


def test_basic_functionality():
    """Test basic RAG functionality."""
    print("Testing basic functionality...")

    try:
        from src.core import Document

        # Test Document creation
        doc = Document(
            id="test_doc",
            text="This is a test document.",
            metadata={"test": True}
        )

        assert doc.id == "test_doc"
        assert doc.text == "This is a test document."
        assert doc.metadata["test"] == True

        print("  ✓ Document creation works")

        # Test document to_dict
        doc_dict = doc.to_dict()
        assert "text" in doc_dict
        print("  ✓ Document serialization works")

        return True

    except Exception as e:
        print(f"  ✗ Basic functionality test failed: {e}")
        return False


def test_faiss():
    """Test FAISS functionality."""
    print("\nTesting FAISS...")

    try:
        import faiss
        import numpy as np

        # Create a simple index
        dim = 128
        index = faiss.IndexFlatIP(dim)

        # Add some vectors
        vectors = np.random.randn(10, dim).astype('float32')
        vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
        index.add(vectors)

        # Search
        query = np.random.randn(1, dim).astype('float32')
        query = query / np.linalg.norm(query)
        scores, indices = index.search(query, k=3)

        print("  ✓ FAISS working correctly")

        # Test GPU FAISS if available
        import torch
        if torch.cuda.is_available():
            try:
                res = faiss.StandardGpuResources()
                gpu_index = faiss.GpuIndexFlatIP(res, dim)
                gpu_index.add(vectors)
                scores, indices = gpu_index.search(query, k=3)
                print("  ✓ FAISS GPU acceleration available")
            except Exception as e:
                print(f"  ✗ FAISS GPU not available: {e}")
                print("    (This is OK, CPU version will be used)")

        return True

    except Exception as e:
        print(f"  ✗ FAISS test failed: {e}")
        return False


def test_full_system():
    """Test creating a full RAG system (without loading heavy models)."""
    print("\nTesting full system initialization...")

    try:
        print("  Note: Not loading actual models to save time/memory")
        print("  This just tests the system structure")

        from src.core import MultiEmbeddingStore
        import numpy as np

        # Test vector store
        store = MultiEmbeddingStore(embedding_dim=128, use_gpu=False)

        # Create dummy documents
        from src.core import Document
        docs = [
            Document(id="1", text="Test doc 1"),
            Document(id="2", text="Test doc 2"),
        ]

        # Create dummy embeddings
        embeddings = np.random.randn(2, 128).astype('float32')
        embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)

        # Add to store
        store.add_documents(docs, embeddings)

        # Search
        query_emb = np.random.randn(1, 128).astype('float32')
        query_emb = query_emb / np.linalg.norm(query_emb)
        results = store.search(query_emb, k=2)

        assert len(results) == 2
        print("  ✓ Vector store working correctly")

        # Test save/load
        import tempfile
        import shutil

        temp_dir = tempfile.mkdtemp()
        try:
            store.save(temp_dir)
            loaded_store = MultiEmbeddingStore.load(temp_dir, use_gpu=False)
            assert len(loaded_store.documents) == 2
            print("  ✓ Save/load working correctly")
        finally:
            shutil.rmtree(temp_dir)

        return True

    except Exception as e:
        print(f"  ✗ Full system test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all tests."""
    print("="*80)
    print("MULTIMODAL RAG SYSTEM - SETUP TEST")
    print("="*80)
    print()

    all_passed = True

    # Run tests
    all_passed &= test_imports()
    all_passed &= test_cuda()
    all_passed &= test_multimodal_rag_import()
    all_passed &= test_model_availability()
    all_passed &= test_basic_functionality()
    all_passed &= test_faiss()
    all_passed &= test_full_system()

    print("\n" + "="*80)
    if all_passed:
        print("✓ ALL TESTS PASSED!")
        print("="*80)
        print("\nYour setup is ready to use!")
        print("\nNext steps:")
        print("  1. Download models if needed (see above)")
        print("  2. Run example_usage.py to see the system in action")
        print("  3. Check README_RAG.md for detailed documentation")
    else:
        print("✗ SOME TESTS FAILED")
        print("="*80)
        print("\nPlease fix the issues above before proceeding.")

    return all_passed


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
