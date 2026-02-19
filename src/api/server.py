import os
import logging
import uvicorn
from contextlib import asynccontextmanager
from typing import List, Dict, Any, Optional
import traceback

from fastapi import FastAPI, HTTPException, Body, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from src.core.rag import create_rag_system, MultimodalRAG, Document
from src.core.store import MultiEmbeddingStore
from src.api.schema import QueryInput, QueryResponse, DocumentInput, RetrievalResultModel

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Global RAG instance
rag_system: Optional[MultimodalRAG] = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize RAG system on startup."""
    global rag_system
    logger.info("Initializing Multimodal RAG System...")
    
    # Load configuration from environment or defaults
    embedding_model = os.getenv("EMBEDDING_MODEL", "Qwen/Qwen3-VL-Embedding-2B")
    reranker_model = os.getenv("RERANKER_MODEL", "Qwen/Qwen3-VL-Reranker-2B")
    generator_model = os.getenv("GENERATOR_MODEL", "Qwen/Qwen3-VL-2B-Instruct")
    use_multi = os.getenv("USE_MULTI_EMBEDDING", "false").lower() == "true"
    
    try:
        rag_system = create_rag_system(
            embedding_model=embedding_model,
            reranker_model=reranker_model,
            generator_model=generator_model,
            use_multi_embedding=use_multi
        )
        logger.info("RAG System initialized successfully!")
    except Exception as e:
        logger.error(f"Failed to initialize RAG system: {e}")
        raise e
    
    yield
    
    # Cleanup if needed
    logger.info("Shutting down RAG System...")

app = FastAPI(
    title="Multimodal RAG API",
    description="API for Multimodal RAG with Qwen3-VL models",
    version="1.0.0",
    lifespan=lifespan
)

# CORS
origins = [
    "http://localhost",
    "http://localhost:3000",
    "http://localhost:8080",
    "*"
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/health")
async def health_check():
    """Health check endpoint."""
    if rag_system is None:
        raise HTTPException(status_code=503, detail="RAG system not initialized")
    return {
        "status": "ready",
        "device": str(rag_system.device),
        "num_documents": len(rag_system.store.documents),
        "has_reranker": rag_system.reranker is not None
    }

@app.post("/v1/query", response_model=QueryResponse)
async def query(
    text: Optional[str] = Form(None),
    query: Optional[str] = Form(None, alias="query"),
    instruction: str = Form("Retrieve relevant documents."),
    image: Optional[UploadFile] = File(None),
    video: Optional[UploadFile] = File(None),
    k: int = Form(5),
    use_reranker: bool = Form(True)
):
    """
    Perform a RAG query (accepts Multipart Form Data).
    """
    if rag_system is None:
        raise HTTPException(status_code=503, detail="RAG system not initialized")
    
    try:
        # Resolve text
        final_text = text or query

        logger.info(f"Query received: text='{final_text}', k={k}, use_reranker={use_reranker}")
        logger.info(f"Store has {len(rag_system.store.documents)} documents, "
                     f"FAISS index has {rag_system.store.index.ntotal} vectors")

        # Save query files
        image_path = None
        video_path = None
        
        if image:
            file_ext = os.path.splitext(image.filename)[1]
            filename = f"query_img_{uuid.uuid4()}{file_ext}"
            image_path = os.path.join(UPLOAD_DIR, filename)
            with open(image_path, "wb") as buffer:
                shutil.copyfileobj(image.file, buffer)

        if video:
            file_ext = os.path.splitext(video.filename)[1]
            filename = f"query_vid_{uuid.uuid4()}{file_ext}"
            video_path = os.path.join(UPLOAD_DIR, filename)
            with open(video_path, "wb") as buffer:
                shutil.copyfileobj(video.file, buffer)

        # Construct query dict
        q_dict = {}
        if final_text:
            q_dict['text'] = final_text
        if image_path:
            q_dict['image'] = image_path
        if video_path:
            q_dict['video'] = video_path
        
        q_dict['instruction'] = instruction
        
        # Execute query
        result = rag_system.query(
            q_dict,
            k=k,
            use_reranker=use_reranker,
            generate_answer=True
        )

        logger.info(f"Query returned {result['num_results']} results")

        # Format response
        retrieval_results = []
        for res in result['results']:
            doc = res.document
            
            # Determine URLs
            res_image_url = None
            res_video_url = None

            if doc.image and isinstance(doc.image, str):
                res_image_url = _to_served_url(doc.image)

            if doc.video and isinstance(doc.video, str):
                res_video_url = _to_served_url(doc.video)

            retrieval_results.append(RetrievalResultModel(
                document_id=doc.id,
                score=res.score,
                rank=res.rank,
                text=doc.text,
                metadata=doc.metadata,
                image_url=res_image_url,
                video_url=res_video_url,
                has_image=bool(res_image_url),
                has_video=bool(res_video_url)
            ))
            
        return QueryResponse(
            query=str(q_dict.get('text', 'Multimodal Query')),
            results=retrieval_results,
            answer=result.get('answer'),
            num_results=result['num_results'],
            reranker_used=use_reranker and rag_system.reranker is not None
        )
        
    except Exception as e:
        logger.error(f"Error processing query: {e}")
        logger.error(traceback.format_exc())
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/v1/documents")
async def add_documents(documents: List[DocumentInput]):
    """Add documents to the index."""
    if rag_system is None:
        raise HTTPException(status_code=503, detail="RAG system not initialized")
    
    try:
        docs_to_add = []
        for d in documents:
            docs_to_add.append(Document(
                id=d.id,
                text=d.text,
                image=d.image,
                video=d.video,
                metadata=d.metadata
            ))
            
        rag_system.add_documents(docs_to_add)
        return {"status": "success", "added": len(docs_to_add)}
        
    except Exception as e:
        logger.error(f"Error adding documents: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/v1/documents")
async def get_documents():
    """List all documents in the index."""
    if rag_system is None:
        raise HTTPException(status_code=503, detail="RAG system not initialized")
    
    try:
        docs = []
        for doc in rag_system.store.documents:
            # Determine type
            doc_type = 'text'
            image_url = None
            video_url = None
            
            if doc.video:
                doc_type = 'video'
                if isinstance(doc.video, str):
                    video_url = _to_served_url(doc.video)

            elif doc.image:
                doc_type = 'image'
                if isinstance(doc.image, str):
                    image_url = _to_served_url(doc.image)
            
            # Create frontend-compatible doc object
            docs.append({
                "id": doc.id,
                "type": doc_type,
                "filename": doc.metadata.get("filename", f"Doc {doc.id[:8]}"),
                "text_preview": doc.text[:200] if doc.text else "",
                "image_url": image_url,
                "video_url": video_url,
                "metadata": doc.metadata
            })
            
        return {"documents": docs}
    except Exception as e:
        logger.error(f"Error listing documents: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/v1/clear")
async def clear_index():
    """Clear the RAG index."""
    if rag_system is None:
        raise HTTPException(status_code=503, detail="RAG system not initialized")
    
    try:
        # Re-initialize store
        rag_system.store = MultiEmbeddingStore(rag_system.embedding_dim, rag_system.use_gpu)
        rag_system.store.documents = []
        rag_system.store.embeddings_cache = {}
        # Re-create index (MultiEmbeddingStore init does this)
        
        return {"status": "success", "message": "Index cleared"}
    except Exception as e:
        logger.error(f"Error clearing index: {e}")
        raise HTTPException(status_code=500, detail=str(e))

from fastapi.staticfiles import StaticFiles
import shutil
import uuid

UPLOAD_DIR = "uploads"
DATA_DIR = "data"
os.makedirs(UPLOAD_DIR, exist_ok=True)
app.mount("/uploads", StaticFiles(directory=UPLOAD_DIR), name="uploads")
if os.path.isdir(DATA_DIR):
    app.mount("/data", StaticFiles(directory=DATA_DIR), name="data")


def _to_served_url(path: str) -> str:
    """Convert a local file path to a URL served by the API."""
    if path.startswith(("http://", "https://", "/")):
        return path
    # Handle paths like "uploads/file.png" or "data/file.png"
    for prefix in (UPLOAD_DIR, DATA_DIR):
        if prefix in path:
            filename = os.path.basename(path)
            return f"/{prefix}/{filename}"
    # Fallback: try to serve from the path as-is
    return f"/{path}"

@app.post("/v1/ingest/file")
async def ingest_file(file: UploadFile = File(...)):
    """Ingest a file (image, video, or text) and add to index."""
    if rag_system is None:
        raise HTTPException(status_code=503, detail="RAG system not initialized")

    try:
        # Save file
        file_ext = os.path.splitext(file.filename)[1]
        filename = f"{uuid.uuid4()}{file_ext}"
        file_path = os.path.join(UPLOAD_DIR, filename)
        
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
            
        # Determine type and create document
        doc_id = str(uuid.uuid4())
        content_type = file.content_type
        
        doc = Document(id=doc_id, metadata={"filename": file.filename, "source": "upload"})
        
        if content_type.startswith("image/"):
            doc.image = file_path # Local path for internal processing
            # For frontend display, we might need to return the URL.
            # But the RAG system stores the path.
            # When returning results, we should convert path to URL if needed, 
            # or frontend can handle if it's served via static.
            
        elif content_type.startswith("video/"):
            doc.video = file_path
            
        elif content_type.startswith("text/") or file_ext in ['.txt', '.md']:
            with open(file_path, "r", encoding="utf-8") as f:
                doc.text = f.read()
        else:
             # Fallback: try to read as text
             try:
                 with open(file_path, "r", encoding="utf-8") as f:
                     doc.text = f.read()
             except:
                 raise HTTPException(status_code=400, detail="Unsupported file type")

        rag_system.add_documents([doc])
        
        return {
            "status": "success", 
            "doc_id": doc_id, 
            "original_filename": file.filename,
            "url": f"/uploads/{filename}"
        }
        
    except Exception as e:
        logger.error(f"Error ingesting file: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/v1/load-samples")
async def load_sample_documents():
    """Load sample documents from the data/ directory."""
    if rag_system is None:
        raise HTTPException(status_code=503, detail="RAG system not initialized")
    
    data_dir = "data"
    if not os.path.exists(data_dir):
        raise HTTPException(status_code=404, detail="Data directory not found")
    
    try:
        loaded = 0
        docs_to_add = []
        
        for filename in os.listdir(data_dir):
            file_path = os.path.join(data_dir, filename)
            if not os.path.isfile(file_path):
                continue
            
            doc_id = str(uuid.uuid4())
            ext = os.path.splitext(filename)[1].lower()
            
            doc = Document(id=doc_id, metadata={"filename": filename, "source": "sample_data"})
            
            if ext in ['.png', '.jpg', '.jpeg', '.gif', '.webp']:
                doc.image = file_path
            elif ext in ['.mp4', '.avi', '.mov', '.webm']:
                doc.video = file_path
            elif ext in ['.txt', '.md']:
                with open(file_path, 'r', encoding='utf-8') as f:
                    doc.text = f.read()
            else:
                continue  # Skip unsupported files
            
            docs_to_add.append(doc)
            loaded += 1
            
            # Process in batches to avoid memory issues
            if len(docs_to_add) >= 5:
                logger.info(f"Adding batch of {len(docs_to_add)} documents...")
                rag_system.add_documents(docs_to_add)
                docs_to_add = []
        
        # Add remaining documents
        if docs_to_add:
            logger.info(f"Adding final batch of {len(docs_to_add)} documents...")
            rag_system.add_documents(docs_to_add)
        
        return {
            "status": "success",
            "loaded": loaded,
            "total_documents": len(rag_system.store.documents)
        }
        
    except Exception as e:
        logger.error(f"Error loading sample documents: {e}")
        logger.error(traceback.format_exc())
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    port = int(os.getenv("PORT", 8000))
    uvicorn.run("src.api.server:app", host="0.0.0.0", port=port, reload=True)
