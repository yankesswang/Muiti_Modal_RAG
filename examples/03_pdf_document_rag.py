"""
Example 3: PDF Document RAG

This example demonstrates:
- Converting PDF pages to images
- Indexing PDF documents
- Searching within PDF content
"""

import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import Document, create_rag_system
from src.utils.helpers import setup_logging

# Setup logging
setup_logging()


def convert_pdf_to_documents(pdf_path: str, start_page: int = 0, end_page: int = None):
    """
    Convert PDF to Document objects.

    Args:
        pdf_path: Path to PDF file
        start_page: Starting page number (0-indexed)
        end_page: Ending page number (None = all pages)

    Returns:
        List of Document objects
    """
    try:
        from pdf2image import convert_from_path
    except ImportError:
        print("Error: pdf2image not installed")
        print("Install it with: pip install pdf2image")
        print("Also requires poppler: sudo apt-get install poppler-utils")
        return []

    print(f"Converting PDF: {pdf_path}")

    # Convert PDF to images
    pages = convert_from_path(pdf_path)

    if end_page is None:
        end_page = len(pages)

    pages = pages[start_page:end_page]

    # Create documents
    documents = []
    for i, page_img in enumerate(pages):
        page_num = start_page + i + 1

        # Save page as image
        img_path = f"temp_page_{page_num}.png"
        page_img.save(img_path)

        # Create document
        doc = Document(
            id=f"page_{page_num}",
            image=img_path,
            text=f"Page {page_num} from {os.path.basename(pdf_path)}",
            metadata={
                "source": pdf_path,
                "page_number": page_num,
                "total_pages": len(pages)
            }
        )
        documents.append(doc)

    print(f"Converted {len(documents)} pages to documents")
    return documents


def main():
    print("\n" + "="*70)
    print("EXAMPLE 3: PDF Document RAG")
    print("="*70)

    # Check if pdf2image is installed
    try:
        from pdf2image import convert_from_path
        import requests
    except ImportError:
        print("\nThis example requires pdf2image and requests:")
        print("  pip install pdf2image requests")
        print("  sudo apt-get install poppler-utils")
        return

    # Create RAG system
    print("\n[1/4] Creating RAG system...")
    rag = create_rag_system()

    # Download sample PDF (climate change magazine from EU)
    print("\n[2/4] Downloading sample PDF...")
    pdf_url = "https://climate.ec.europa.eu/system/files/2018-06/youth_magazine_en.pdf"
    pdf_path = "sample_document.pdf"

    if not os.path.exists(pdf_path):
        print(f"Downloading from {pdf_url}...")
        import requests
        response = requests.get(pdf_url)
        with open(pdf_path, 'wb') as f:
            f.write(response.content)
        print(f"✓ PDF saved to {pdf_path}")
    else:
        print(f"✓ Using existing PDF: {pdf_path}")

    # Convert PDF to documents (using pages 5-10 for demo)
    print("\n[3/4] Converting PDF pages to documents...")
    documents = convert_pdf_to_documents(
        pdf_path,
        start_page=4,  # Page 5 (0-indexed)
        end_page=10    # Page 10
    )

    if not documents:
        print("Failed to convert PDF. Exiting.")
        return

    # Add to RAG
    print("\n[4/4] Adding documents to RAG system...")
    rag.add_documents(documents, batch_size=2, show_progress=True)

    # Query 1: Temperature change
    print("\n" + "="*70)
    print("Query 1: Temperature changes")
    print("="*70)

    results1 = rag.query(
        query="How much has the global temperature increased?",
        k=3,
        use_reranker=True
    )

    print(f"\nQuery: {results1['query']}")
    print(f"Found {results1['num_results']} results:\n")

    for result in results1['results']:
        print(f"📄 Rank {result.rank} (Score: {result.score:.4f})")
        print(f"   {result.document.text}")
        print(f"   Page number: {result.document.metadata['page_number']}")
        print()

    # Query 2: Causes of climate change
    print("\n" + "="*70)
    print("Query 2: Causes of climate change")
    print("="*70)

    results2 = rag.query(
        query="What are the main causes of climate change?",
        k=3,
        use_reranker=True
    )

    print(f"\nQuery: {results2['query']}")
    print(f"Found {results2['num_results']} results:\n")

    for result in results2['results']:
        print(f"📄 Rank {result.rank} (Score: {result.score:.4f})")
        print(f"   {result.document.text}")
        print(f"   Page number: {result.document.metadata['page_number']}")
        print()

    # Query 3: With custom instruction
    print("\n" + "="*70)
    print("Query 3: Impact of climate change (with instruction)")
    print("="*70)

    results3 = rag.query(
        query={
            "text": "What are the impacts of climate change?",
            "instruction": "Retrieve pages discussing climate change impacts and consequences."
        },
        k=2,
        use_reranker=True
    )

    print(f"\nQuery: {results3['query']}")
    print(f"Found {results3['num_results']} results:\n")

    for result in results3['results']:
        print(f"📄 Rank {result.rank} (Score: {result.score:.4f})")
        print(f"   {result.document.text}")
        print()

    print("\n" + "="*70)
    print("Tips for PDF RAG:")
    print("="*70)
    print("""
    1. Use OCR for text extraction if needed (pytesseract, EasyOCR)
    2. Store both image and extracted text in Document
    3. Add metadata like page numbers, sections, chapters
    4. For large PDFs, process in batches
    5. Consider splitting pages into sections for better granularity

    Example with OCR:
        import pytesseract
        text = pytesseract.image_to_string(page_img)
        doc = Document(
            id=f"page_{i}",
            image=img_path,
            text=text,  # OCR extracted text
            metadata={"page": i, "source": pdf_path}
        )
    """)

    print("\n" + "="*70)
    print("Example completed!")
    print("="*70)


if __name__ == "__main__":
    main()
