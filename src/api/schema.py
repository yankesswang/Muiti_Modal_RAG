from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any, Union

class DocumentInput(BaseModel):
    id: str
    text: Optional[str] = None
    image: Optional[str] = None  # Path or base64
    video: Optional[str] = None  # Path
    metadata: Dict[str, Any] = Field(default_factory=dict)

class QueryInput(BaseModel):
    text: Optional[str] = None
    image: Optional[str] = None
    video: Optional[str] = None
    instruction: Optional[str] = "Retrieve relevant documents."

class RetrievalResultModel(BaseModel):
    document_id: str
    score: float
    rank: int
    text: Optional[str] = None
    metadata: Dict[str, Any]
    image_url: Optional[str] = None
    video_url: Optional[str] = None
    has_image: bool = False
    has_video: bool = False

class QueryResponse(BaseModel):
    query: str
    results: List[RetrievalResultModel]
    answer: Optional[str] = None
    num_results: int
    reranker_used: bool = False
