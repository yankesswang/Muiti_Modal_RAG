"""
Comprehensive Examples for Multimodal RAG System

This file demonstrates various usage patterns:
1. Text-only RAG
2. Image-based RAG
3. Video-based RAG
4. Mixed multimodal RAG
5. Multi-embedding strategies
"""

import os
import sys
from src.core import (
    MultimodalRAG,
    Document,
    create_rag_system
)
from PIL import Image
import requests
from io import BytesIO


def download_image(url: str) -> Image.Image:
    """Download an image from URL."""
    response = requests.get(url)
    return Image.open(BytesIO(response.content)).convert("RGB")


def example_1_text_rag():
    """Example 1: Text-only RAG system."""
    print("\n" + "="*80)
    print("EXAMPLE 1: Text-only RAG")
    print("="*80)

    # Create RAG system (text-only, no generator for simplicity)
    rag = create_rag_system(
        embedding_model="Qwen/Qwen3-VL-Embedding-2B",
        reranker_model="Qwen/Qwen3-VL-Reranker-2B",
        generator_model=None  # Set path if you want generation
    )

    # Create text documents
    documents = [
        Document(
            id="doc1",
            text="Climate change is causing global temperatures to rise. "
                 "The world has warmed by approximately 1.1°C since pre-industrial times.",
            metadata={"source": "climate_report", "page": 1}
        ),
        Document(
            id="doc2",
            text="The main causes of climate change include greenhouse gas emissions "
                 "from fossil fuels, deforestation, and industrial processes.",
            metadata={"source": "climate_report", "page": 2}
        ),
        Document(
            id="doc3",
            text="Renewable energy sources like solar and wind power are crucial "
                 "for reducing carbon emissions and combating climate change.",
            metadata={"source": "energy_report", "page": 5}
        ),
        Document(
            id="doc4",
            text="Machine learning models have achieved remarkable performance "
                 "in natural language processing tasks, including translation and summarization.",
            metadata={"source": "ai_paper", "page": 3}
        ),
        Document(
            id="doc5",
            text="The transformer architecture revolutionized deep learning, "
                 "enabling models to process sequential data more effectively.",
            metadata={"source": "ai_paper", "page": 8}
        )
    ]

    # Add documents to RAG
    print("\nAdding documents to RAG system...")
    rag.add_documents(documents, batch_size=2)

    # Query 1: Climate change
    print("\n--- Query 1: Climate change ---")
    query1 = "What are the main causes of climate change?"
    results1 = rag.query(
        query1,
        k=3,
        use_reranker=True,
        generate_answer=False
    )

    print(f"Query: {results1['query']}")
    print(f"Found {results1['num_results']} results:\n")

    for result in results1['results']:
        print(f"Rank {result.rank} (Score: {result.score:.4f})")
        print(f"Document ID: {result.document.id}")
        print(f"Text: {result.document.text[:100]}...")
        print(f"Metadata: {result.document.metadata}")
        print()

    # Query 2: Machine learning
    print("\n--- Query 2: Machine learning ---")
    query2 = "Tell me about transformer models in deep learning"
    results2 = rag.query(
        query2,
        k=2,
        use_reranker=True,
        generate_answer=False
    )

    print(f"Query: {results2['query']}")
    print(f"Found {results2['num_results']} results:\n")

    for result in results2['results']:
        print(f"Rank {result.rank} (Score: {result.score:.4f})")
        print(f"Document ID: {result.document.id}")
        print(f"Text: {result.document.text[:100]}...")
        print()

    # Save the system
    print("\nSaving RAG system...")
    rag.save("./rag_save_example1")
    print("Saved successfully!")

    return rag


def example_2_image_rag():
    """Example 2: Image-based RAG system."""
    print("\n" + "="*80)
    print("EXAMPLE 2: Image-based RAG")
    print("="*80)

    # Create RAG system
    rag = create_rag_system(
        embedding_model="Qwen/Qwen3-VL-Embedding-2B",
        reranker_model="Qwen/Qwen3-VL-Reranker-2B",
        generator_model=None
    )

    # Sample images (you should replace with actual image paths)
    # These are example image URLs - replace with your own
    documents = [
        Document(
            id="img1",
            text="A woman playing with her dog on a beach at sunset",
            image="https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen-VL/assets/demo.jpeg",
            metadata={"category": "nature", "scene": "beach"}
        ),
        Document(
            id="img2",
            text="Golden retriever playing fetch in a park",
            metadata={"category": "animals", "scene": "park"}
            # Note: Add actual image path/URL if available
        ),
        Document(
            id="img3",
            text="Sunset over the ocean with waves",
            metadata={"category": "nature", "scene": "ocean"}
            # Note: Add actual image path/URL if available
        )
    ]

    # Add documents
    print("\nAdding image documents...")
    rag.add_documents([documents[0]], batch_size=1)  # Add first one with actual image

    # Query with text
    print("\n--- Query: Search for beach scenes ---")
    results = rag.query(
        {"text": "beach with dog"},
        k=2,
        use_reranker=True,
        generate_answer=False
    )

    print(f"Query: {results['query']}")
    for result in results['results']:
        print(f"\nRank {result.rank} (Score: {result.score:.4f})")
        print(f"Document ID: {result.document.id}")
        print(f"Caption: {result.document.text}")
        print(f"Has image: {result.document.image is not None}")

    return rag


def example_3_mixed_multimodal_rag():
    """Example 3: Mixed multimodal RAG with text + images."""
    print("\n" + "="*80)
    print("EXAMPLE 3: Mixed Multimodal RAG")
    print("="*80)

    rag = create_rag_system(
        embedding_model="Qwen/Qwen3-VL-Embedding-2B",
        reranker_model="Qwen/Qwen3-VL-Reranker-2B",
        generator_model=None
    )

    # Create mixed documents (text + image)
    documents = [
        Document(
            id="mixed1",
            text="Climate change impacts on coastal regions. Rising sea levels threaten "
                 "coastal communities and ecosystems.",
            # Add image if available
            metadata={"type": "report", "topic": "climate"}
        ),
        Document(
            id="mixed2",
            text="Renewable energy infrastructure. Solar panels installed on residential rooftops "
                 "provide clean energy for homes.",
            # Add image if available
            metadata={"type": "report", "topic": "energy"}
        ),
        Document(
            id="text_only",
            text="The Paris Agreement aims to limit global warming to well below 2°C, "
                 "preferably to 1.5°C compared to pre-industrial levels.",
            metadata={"type": "report", "topic": "policy"}
        )
    ]

    print("\nAdding mixed multimodal documents...")
    rag.add_documents(documents, batch_size=2)

    # Query
    print("\n--- Query: Climate policy ---")
    results = rag.query(
        {
            "text": "What are the goals for limiting global warming?",
            "instruction": "Retrieve documents about climate policy and targets."
        },
        k=3,
        use_reranker=True,
        generate_answer=False
    )

    print(f"Query: {results['query']}")
    for result in results['results']:
        print(f"\nRank {result.rank} (Score: {result.score:.4f})")
        print(f"Document ID: {result.document.id}")
        print(f"Text: {result.document.text[:150]}...")
        print(f"Has image: {result.document.image is not None}")

    return rag


def example_4_multi_embedding():
    """Example 4: Using multiple embedding models for better representation."""
    print("\n" + "="*80)
    print("EXAMPLE 4: Multi-Embedding Strategy")
    print("="*80)

    # Create RAG with multiple embedding models
    # Note: This requires more GPU memory
    rag = MultimodalRAG(
        embedding_models=[
            {
                "path": "Qwen/Qwen3-VL-Embedding-2B",
                "weight": 0.4,  # 40% weight
            },
            {
                "path": "Qwen/Qwen3-VL-Embedding-8B",
                "weight": 0.6,  # 60% weight (8B model gets more weight)
            }
        ],
        reranker_model="Qwen/Qwen3-VL-Reranker-2B",
        generator_model=None
    )

    # Add documents
    documents = [
        Document(
            id="tech1",
            text="Artificial intelligence is transforming industries through automation "
                 "and intelligent decision-making systems.",
            metadata={"category": "technology"}
        ),
        Document(
            id="tech2",
            text="Neural networks learn patterns from data through multiple layers "
                 "of interconnected nodes.",
            metadata={"category": "technology"}
        ),
        Document(
            id="health1",
            text="Regular exercise and balanced nutrition are essential for maintaining "
                 "good health and preventing chronic diseases.",
            metadata={"category": "health"}
        )
    ]

    print("\nAdding documents with multi-embedding strategy...")
    print("Using weighted combination of 2B (40%) and 8B (60%) models")
    rag.add_documents(documents, batch_size=2)

    # Query
    print("\n--- Query: AI and learning ---")
    results = rag.query(
        "How do artificial intelligence systems learn?",
        k=2,
        use_reranker=True,
        generate_answer=False
    )

    print(f"Query: {results['query']}")
    for result in results['results']:
        print(f"\nRank {result.rank} (Score: {result.score:.4f})")
        print(f"Text: {result.document.text}")

    return rag


def example_5_pdf_rag():
    """Example 5: RAG with PDF documents (converted to images)."""
    print("\n" + "="*80)
    print("EXAMPLE 5: PDF Document RAG")
    print("="*80)

    print("This example shows how to work with PDF documents.")
    print("For actual implementation, you would:")
    print("1. Convert PDF pages to images using pdf2image")
    print("2. Create Document objects with page images")
    print("3. Add metadata like page numbers and document source")
    print()

    # Example code structure (requires pdf2image)
    code_example = '''
    from pdf2image import convert_from_path

    # Convert PDF to images
    pdf_path = "document.pdf"
    page_images = convert_from_path(pdf_path)

    # Create documents for each page
    documents = []
    for i, page_img in enumerate(page_images):
        # Save page image
        img_path = f"page_{i+1}.png"
        page_img.save(img_path)

        # Create document
        doc = Document(
            id=f"pdf_page_{i+1}",
            image=img_path,
            text=f"Page {i+1} from {pdf_path}",  # Optional OCR text
            metadata={
                "source": pdf_path,
                "page_number": i+1,
                "total_pages": len(page_images)
            }
        )
        documents.append(doc)

    # Add to RAG
    rag.add_documents(documents)

    # Query
    results = rag.query(
        {"text": "What information is on page 3?"},
        k=5,
        use_reranker=True
    )
    '''

    print("Example code:")
    print(code_example)


def example_6_with_generation():
    """Example 6: End-to-end RAG with answer generation."""
    print("\n" + "="*80)
    print("EXAMPLE 6: RAG with Answer Generation")
    print("="*80)

    print("Initializing RAG with generator model...")
    print("Note: This requires the generator model to be available")

    # Create RAG with generator
    rag = create_rag_system(
        embedding_model="Qwen/Qwen3-VL-Embedding-2B",
        reranker_model="Qwen/Qwen3-VL-Reranker-2B",
        generator_model="Qwen/Qwen3-VL-2B-Instruct"  # Enable generation
    )

    # Add knowledge base
    documents = [
        Document(
            id="climate1",
            text="The global average temperature has increased by approximately 1.1°C "
                 "since the late 19th century, primarily due to human activities.",
            metadata={"topic": "climate_change"}
        ),
        Document(
            id="climate2",
            text="The main greenhouse gases include carbon dioxide (CO2), methane (CH4), "
                 "and nitrous oxide (N2O). CO2 accounts for about 75% of emissions.",
            metadata={"topic": "climate_change"}
        ),
        Document(
            id="climate3",
            text="Climate change impacts include rising sea levels, more frequent extreme "
                 "weather events, ocean acidification, and disruption of ecosystems.",
            metadata={"topic": "climate_impacts"}
        )
    ]

    print("\nAdding documents...")
    rag.add_documents(documents, batch_size=2)

    # Query with generation
    print("\n--- Query with Answer Generation ---")
    results = rag.query(
        "How much has the Earth's temperature increased?",
        k=3,
        use_reranker=True,
        generate_answer=True,  # Enable answer generation
        max_new_tokens=256
    )

    print(f"\nQuery: {results['query']}")
    print(f"\nRetrieved {results['num_results']} documents:")
    for result in results['results']:
        print(f"  - Rank {result.rank} (Score: {result.score:.4f}): {result.document.id}")

    if 'answer' in results:
        print(f"\nGenerated Answer:\n{results['answer']}")
    else:
        print("\nGeneration was skipped (generator not available)")

    return rag


def main():
    """Run all examples."""
    print("\n" + "="*80)
    print("MULTIMODAL RAG SYSTEM - COMPREHENSIVE EXAMPLES")
    print("="*80)

    print("\nThese examples demonstrate various capabilities of the multimodal RAG system.")
    print("Some examples may require models to be downloaded first.")
    print("\nNote: Examples with generation require the generator model and significant GPU memory.")

    # Run examples
    try:
        # Example 1: Basic text RAG
        example_1_text_rag()

        # Example 2: Image RAG
        # example_2_image_rag()  # Uncomment when you have images

        # Example 3: Mixed multimodal
        example_3_mixed_multimodal_rag()

        # Example 4: Multi-embedding (requires both 2B and 8B models)
        # example_4_multi_embedding()  # Uncomment if you have both models

        # Example 5: PDF RAG (informational)
        example_5_pdf_rag()

        # Example 6: With generation (requires generator model)
        # example_6_with_generation()  # Uncomment if you have generator

        print("\n" + "="*80)
        print("Examples completed successfully!")
        print("="*80)

    except Exception as e:
        print(f"\nError running examples: {e}")
        print("Make sure you have the required models downloaded.")
        print("You can download models using:")
        print("  huggingface-cli download Qwen/Qwen3-VL-Embedding-2B --local-dir ./models/Qwen3-VL-Embedding-2B")


if __name__ == "__main__":
    main()
