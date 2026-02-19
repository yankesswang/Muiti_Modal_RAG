"""
Example 1: Basic Text-Only RAG

This example demonstrates:
- Creating a RAG system with default 2B embedding model
- Adding text documents
- Querying with reranking
- Viewing results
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
    print("EXAMPLE 1: Basic Text-Only RAG")
    print("="*70)

    # Create RAG system with default 2B models
    print("\n[1/4] Creating RAG system...")
    rag = create_rag_system(
        embedding_model="Qwen/Qwen3-VL-Embedding-2B",
        reranker_model="Qwen/Qwen3-VL-Reranker-2B",
        use_gpu=True
    )

    # Create sample documents about various topics
    print("\n[2/4] Creating documents...")
    documents = [
        Document(
            id="climate_1",
            text="Climate change has caused global temperatures to rise by approximately "
                 "1.1°C since pre-industrial times. This warming is primarily driven by "
                 "human activities, especially the burning of fossil fuels.",
            metadata={"topic": "climate", "source": "report_2024"}
        ),
        Document(
            id="climate_2",
            text="The main greenhouse gases contributing to climate change include carbon "
                 "dioxide (CO2), methane (CH4), and nitrous oxide (N2O). CO2 from fossil "
                 "fuel combustion accounts for about 75% of total emissions.",
            metadata={"topic": "climate", "source": "report_2024"}
        ),
        Document(
            id="climate_3",
            text="Renewable energy sources like solar and wind power are essential for "
                 "reducing carbon emissions. Solar panel efficiency has improved significantly, "
                 "making it cost-competitive with traditional energy sources.",
            metadata={"topic": "energy", "source": "tech_review"}
        ),
        Document(
            id="ai_1",
            text="Machine learning has revolutionized artificial intelligence, enabling "
                 "systems to learn from data without explicit programming. Deep learning, "
                 "a subset of ML, uses neural networks with multiple layers.",
            metadata={"topic": "ai", "source": "tech_magazine"}
        ),
        Document(
            id="ai_2",
            text="The transformer architecture, introduced in 2017, has become the foundation "
                 "for modern natural language processing models. Transformers use attention "
                 "mechanisms to process sequential data more effectively than previous approaches.",
            metadata={"topic": "ai", "source": "research_paper"}
        ),
        Document(
            id="health_1",
            text="Regular physical exercise combined with a balanced diet is crucial for "
                 "maintaining good health. Studies show that 150 minutes of moderate exercise "
                 "per week can significantly reduce the risk of chronic diseases.",
            metadata={"topic": "health", "source": "health_guide"}
        ),
    ]

    # Add documents to RAG
    print(f"\n[3/4] Adding {len(documents)} documents to RAG system...")
    rag.add_documents(documents, batch_size=2, show_progress=True)

    # Query 1: Climate change causes
    print("\n" + "="*70)
    print("Query 1: What causes climate change?")
    print("="*70)

    results1 = rag.query(
        query="What are the main causes of climate change?",
        k=3,
        use_reranker=True
    )

    print(f"\nQuery: {results1['query']}")
    print(f"Reranker used: {results1['reranker_used']}")
    print(f"Found {results1['num_results']} results:\n")

    for result in results1['results']:
        print(f"📄 Rank {result.rank} (Score: {result.score:.4f})")
        print(f"   ID: {result.document.id}")
        print(f"   Text: {result.document.text[:150]}...")
        print(f"   Metadata: {result.document.metadata}")
        print()

    # Query 2: AI and machine learning
    print("\n" + "="*70)
    print("Query 2: Tell me about transformers in AI")
    print("="*70)

    results2 = rag.query(
        query="Tell me about transformer models in deep learning",
        k=2,
        use_reranker=True
    )

    print(f"\nQuery: {results2['query']}")
    print(f"Found {results2['num_results']} results:\n")

    for result in results2['results']:
        print(f"📄 Rank {result.rank} (Score: {result.score:.4f})")
        print(f"   ID: {result.document.id}")
        print(f"   Text: {result.document.text[:150]}...")
        print()

    # Query 3: Compare with and without reranker
    print("\n" + "="*70)
    print("Query 3: Renewable energy (Comparing with/without reranker)")
    print("="*70)

    query_text = "How can renewable energy help with climate change?"

    # Without reranker
    print("\n--- Without Reranker ---")
    results_no_rerank = rag.query(
        query=query_text,
        k=2,
        use_reranker=False
    )

    for result in results_no_rerank['results']:
        print(f"Rank {result.rank} (Score: {result.score:.4f}) - {result.document.id}")

    # With reranker
    print("\n--- With Reranker ---")
    results_with_rerank = rag.query(
        query=query_text,
        k=2,
        use_reranker=True
    )

    for result in results_with_rerank['results']:
        print(f"Rank {result.rank} (Score: {result.score:.4f}) - {result.document.id}")

    # Show system stats
    print("\n" + "="*70)
    print("System Statistics")
    print("="*70)
    stats = rag.get_stats()
    for key, value in stats.items():
        print(f"{key}: {value}")

    # Save the RAG system
    print("\n[4/4] Saving RAG system...")
    save_dir = "./saved_rag_example1"
    rag.save(save_dir)
    print(f"✓ RAG system saved to: {save_dir}")

    print("\n" + "="*70)
    print("Example completed successfully!")
    print("="*70)


if __name__ == "__main__":
    main()
