# Multimodal RAG with Qwen3-VL

This project implements a comprehensive Multimodal RAG (Retrieval-Augmented Generation) system using Qwen3-VL models. It supports text, image, and video inputs, utilizing multi-embedding and reranking strategies for high-quality retrieval.

## Features

-   **Multi-Modal**: Support for Text, Image, and Video inputs.
-   **Multi-Embedding**: Combines embeddings from multiple models (e.g., 2B and 8B) for robust representation.
-   **Reranking**: Two-stage retrieval with a specialized reranker model.
-   **FastAPI Backend**: Ready-to-use API for querying and document management.
-   **Electron Frontend**: Desktop application for easy interaction.

## Installation

This project uses `uv` for dependency management.

1.  **Install `uv`** (if not already installed):
    ```bash
    curl -LsSf https://astral.sh/uv/install.sh | sh
    ```

2.  **Sync Dependencies**:
    ```bash
    uv sync
    ```

3.  **Activate Environment**:
    ```bash
    source .venv/bin/activate
    ```

## Project Structure

```
.
├── src/
│   ├── api/                 # FastAPI server and schemas
│   ├── core/                # Core RAG logic (Store, RAG System)
│   ├── models/              # Qwen3-VL model wrappers
│   └── utils/               # Utility functions
├── evaluation/              # Evaluation scripts (MMEB)
├── frontend-app/            # Electron frontend application
├── scripts/                 # Helper scripts
└── pyproject.toml           # Project dependencies
```

## Usage

### Starting the Server

To start the backend server:

```bash
uv run python -m src.api.server
```
Or use the helper script (ensure you make it executable):
```bash
./scripts/start_backend.sh
```

The API will be available at `http://localhost:8000`.
Swagger UI: `http://localhost:8000/docs`

### Python API

You can also use the RAG system directly in Python:

```python
from src.core import create_rag_system, Document

# Initialize
rag = create_rag_system(use_multi_embedding=True)

# Add Documents
docs = [
    Document(id="1", text="Qwen3-VL is a powerful vision-language model."),
    Document(id="2", image="/path/to/image.jpg")
]
rag.add_documents(docs)

# Query
result = rag.query("What is Qwen3-VL?")
print(result['answer'])
```

## API Endpoints

-   `POST /v1/query`: Perform a RAG query.
-   `POST /v1/documents`: Add documents to the index.
-   `GET /health`: Check server status.

## Frontend

The frontend is an Electron app located in `frontend-app`.

To start it:
```bash
cd frontend-app/electron
npm install
npm start
```
