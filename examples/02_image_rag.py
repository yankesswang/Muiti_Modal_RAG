"""
Example 2: Image-Based RAG

This example demonstrates:
- Adding documents with images
- Querying image collections with text
- Multimodal retrieval
"""

import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import Document, create_rag_system
from src.utils.helpers import setup_logging

# Setup logging
setup_logging()


def main():
    print("\n" + "="*70)
    print("EXAMPLE 2: Image-Based RAG")
    print("="*70)

    # Create RAG system
    print("\n[1/3] Creating RAG system...")
    rag = create_rag_system()

    # Create documents with images
    print("\n[2/3] Creating image documents...")

    # Note: Using the demo image from Qwen
    # In practice, replace with your own image paths
    documents = [
        Document(
            id="img_1",
            text="A woman playing with her dog on a beach at sunset",
            image="https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen-VL/assets/demo.jpeg",
            metadata={"category": "beach", "scene": "outdoor"}
        ),
        # Add more images if you have them locally
        # Document(
        #     id="img_2",
        #     image="path/to/your/image2.jpg",
        #     text="Description of image 2",
        #     metadata={"category": "nature"}
        # ),
    ]

    print(f"Created {len(documents)} documents with images")

    # Add to RAG
    print("\n[3/3] Adding documents to RAG system...")
    rag.add_documents(documents, batch_size=1, show_progress=True)

    # Query 1: Search by text description
    print("\n" + "="*70)
    print("Query 1: Search for beach scenes")
    print("="*70)

    results = rag.query(
        query="woman playing with dog on beach",
        k=min(3, len(documents)),
        use_reranker=True
    )

    print(f"\nQuery: {results['query']}")
    print(f"Found {results['num_results']} results:\n")

    for result in results['results']:
        print(f"🖼️  Rank {result.rank} (Score: {result.score:.4f})")
        print(f"   ID: {result.document.id}")
        print(f"   Caption: {result.document.text}")
        print(f"   Has image: {result.document.image is not None}")
        print(f"   Metadata: {result.document.metadata}")
        print()

    # Query 2: Search with instruction
    print("\n" + "="*70)
    print("Query 2: Search with custom instruction")
    print("="*70)

    results2 = rag.query(
        query={
            "text": "sunset scene",
            "instruction": "Retrieve images showing sunset or beach scenes."
        },
        k=2,
        use_reranker=True
    )

    print(f"\nQuery: {results2['query']}")
    print(f"Found {results2['num_results']} results:\n")

    for result in results2['results']:
        print(f"🖼️  Rank {result.rank} (Score: {result.score:.4f})")
        print(f"   ID: {result.document.id}")
        print()

    print("\n" + "="*70)
    print("Tips for Image RAG:")
    print("="*70)
    print("""
    1. Add more images by creating Document objects with image paths
    2. Images can be:
       - Local file paths: "path/to/image.jpg"
       - URLs: "https://example.com/image.jpg"
       - PIL Image objects
    3. Add captions/descriptions for better retrieval
    4. Use metadata to organize images by category, date, etc.

    Example:
        Document(
            id="my_photo",
            image="photos/vacation.jpg",
            text="Family vacation at the mountains",
            metadata={"date": "2024-01", "location": "Alps"}
        )
    """)

    print("\n" + "="*70)
    print("Example completed!")
    print("="*70)


if __name__ == "__main__":
    main()
