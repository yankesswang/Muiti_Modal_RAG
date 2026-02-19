"""
Setup verification script for Multimodal RAG System.

This script checks:
1. All dependencies are installed
2. CUDA availability
3. System can import modules
4. Basic functionality works
"""

import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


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
            print(f"  ✓ {name}")
        except ImportError:
            print(f"  ✗ {name} NOT installed")
            failed.append(name)

    if failed:
        print(f"\nMissing packages: {', '.join(failed)}")
        print("Install with: pip install -r requirements.txt")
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


def test_src_imports():
    """Test that src modules can be imported."""
    print("Testing src module imports...")

    try:
        from src import Document, RetrievalResult, MultimodalRAG, create_rag_system
        print("  ✓ src modules imported successfully")
        print(f"    - Document")
        print(f"    - RetrievalResult")
        print(f"    - MultimodalRAG")
        print(f"    - create_rag_system")
        print()
        return True
    except ImportError as e:
        print(f"  ✗ Failed to import src modules: {e}")
        print("\nMake sure you're in the correct directory")
        print()
        return False


def test_document_creation():
    """Test Document creation."""
    print("Testing Document creation...")

    try:
        from src import Document

        # Test basic document
        doc1 = Document(id="test1", text="Test document")
        assert doc1.id == "test1"
        assert doc1.text == "Test document"
        print("  ✓ Basic document creation")

        # Test with metadata
        doc2 = Document(
            id="test2",
            text="Test",
            metadata={"source": "test"}
        )
        assert doc2.metadata["source"] == "test"
        print("  ✓ Document with metadata")

        # Test to_dict
        doc_dict = doc1.to_dict()
        assert "text" in doc_dict
        print("  ✓ Document serialization")

        print()
        return True

    except Exception as e:
        print(f"  ✗ Document test failed: {e}")
        print()
        return False


def test_faiss():
    """Test FAISS functionality."""
    print("Testing FAISS...")

    try:
        import faiss
        import numpy as np
        import torch

        # Create a simple index
        dim = 128
        index = faiss.IndexFlatIP(dim)

        # Add vectors
        vectors = np.random.randn(10, dim).astype('float32')
        vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
        index.add(vectors)

        # Search
        query = np.random.randn(1, dim).astype('float32')
        query = query / np.linalg.norm(query)
        scores, indices = index.search(query, k=3)

        print("  ✓ FAISS CPU working")

        # Test GPU if available
        if torch.cuda.is_available():
            try:
                res = faiss.StandardGpuResources()
                gpu_index = faiss.GpuIndexFlatIP(res, dim)
                gpu_index.add(vectors)
                scores, indices = gpu_index.search(query, k=3)
                print("  ✓ FAISS GPU available")
            except Exception as e:
                print(f"  ⚠ FAISS GPU not available: {e}")

        print()
        return True

    except Exception as e:
        print(f"  ✗ FAISS test failed: {e}")
        print()
        return False


def test_vector_store():
    """Test VectorStore functionality."""
    print("Testing VectorStore...")

    try:
        from src.core.vector_store import VectorStore
        from src import Document
        import numpy as np

        # Create store
        store = VectorStore(embedding_dim=128, use_gpu=False)
        print("  ✓ VectorStore creation")

        # Create documents
        docs = [
            Document(id="1", text="Test doc 1"),
            Document(id="2", text="Test doc 2"),
        ]

        # Create embeddings
        embeddings = np.random.randn(2, 128).astype('float32')
        embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)

        # Add documents
        store.add_documents(docs, embeddings)
        assert len(store) == 2
        print("  ✓ Document addition")

        # Search
        query_emb = np.random.randn(1, 128).astype('float32')
        query_emb = query_emb / np.linalg.norm(query_emb)
        results = store.search(query_emb, k=2)
        assert len(results) == 2
        print("  ✓ Vector search")

        # Save/Load
        import tempfile
        import shutil
        temp_dir = tempfile.mkdtemp()
        try:
            store.save(temp_dir)
            loaded_store = VectorStore.load(temp_dir, use_gpu=False)
            assert len(loaded_store) == 2
            print("  ✓ Save/load")
        finally:
            shutil.rmtree(temp_dir)

        print()
        return True

    except Exception as e:
        print(f"  ✗ VectorStore test failed: {e}")
        import traceback
        traceback.print_exc()
        print()
        return False


def test_model_paths():
    """Test if models are available."""
    print("Testing model availability...")

    models = [
        ("Qwen/Qwen3-VL-Embedding-2B", "Embedding 2B"),
        ("Qwen/Qwen3-VL-Reranker-2B", "Reranker 2B"),
    ]

    for model_path, name in models:
        local_path = f"./models/{model_path.split('/')[-1]}"
        if os.path.exists(local_path):
            print(f"  ✓ {name} found at {local_path}")
        else:
            print(f"  ⚠ {name} not found locally (will download from HuggingFace)")

    print()
    return True


def test_qwen_models():
    """Test if Qwen models can be imported."""
    print("Testing Qwen model imports...")

    qwen_path = "./Qwen3-VL-Embedding"
    if not os.path.exists(qwen_path):
        print(f"  ✗ Qwen3-VL-Embedding directory not found at {qwen_path}")
        print()
        return False

    required_files = [
        "src/models/qwen3_vl_embedding.py",
        "src/models/qwen3_vl_reranker.py",
    ]

    all_found = True
    for file_path in required_files:
        full_path = os.path.join(qwen_path, file_path)
        if os.path.exists(full_path):
            print(f"  ✓ {file_path}")
        else:
            print(f"  ✗ {file_path} not found")
            all_found = False

    if all_found:
        print("  ✓ All Qwen model files found")
    else:
        print("\n  Make sure Qwen3-VL-Embedding repository is cloned")

    print()
    return all_found


def test_project_structure():
    """Test project structure."""
    print("Testing project structure...")

    required_dirs = [
        "src/core",
        "src/models",
        "src/utils",
        "examples",
        "config",
    ]

    all_found = True
    for dir_path in required_dirs:
        if os.path.exists(dir_path):
            print(f"  ✓ {dir_path}/")
        else:
            print(f"  ✗ {dir_path}/ not found")
            all_found = False

    print()
    return all_found


def main():
    """Run all tests."""
    print("="*70)
    print("MULTIMODAL RAG SYSTEM - SETUP VERIFICATION")
    print("="*70)
    print()

    all_passed = True

    # Run tests
    all_passed &= test_project_structure()
    all_passed &= test_imports()
    all_passed &= test_cuda()
    all_passed &= test_qwen_models()
    all_passed &= test_src_imports()
    all_passed &= test_document_creation()
    all_passed &= test_faiss()
    all_passed &= test_vector_store()
    all_passed &= test_model_paths()

    print("="*70)
    if all_passed:
        print("✓ ALL TESTS PASSED!")
        print("="*70)
        print("\n✅ Your setup is ready to use!")
        print("\nNext steps:")
        print("  1. Download models (if not done already)")
        print("     huggingface-cli download Qwen/Qwen3-VL-Embedding-2B --local-dir ./models/Qwen3-VL-Embedding-2B")
        print("  2. Run examples:")
        print("     python examples/01_basic_text_rag.py")
        print("  3. Check README.md for full documentation")
    else:
        print("✗ SOME TESTS FAILED")
        print("="*70)
        print("\n❌ Please fix the issues above before proceeding.")
        print("\nCommon fixes:")
        print("  - Install dependencies: pip install -r requirements.txt")
        print("  - Make sure you're in the project root directory")
        print("  - Clone Qwen3-VL-Embedding if not present")

    return all_passed


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
