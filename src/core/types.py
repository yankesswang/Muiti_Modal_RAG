from typing import List, Dict, Union, Optional, Any
from dataclasses import dataclass, field
from PIL import Image

@dataclass
class Document:
    """Represents a multimodal document in the RAG system."""
    id: str
    text: Optional[str] = None
    image: Optional[Union[str, Image.Image]] = None
    video: Optional[Union[str, List]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convert document to dictionary format for embedding."""
        doc_dict = {}
        if self.text:
            doc_dict['text'] = self.text
        if self.image:
            doc_dict['image'] = self.image
        if self.video:
            doc_dict['video'] = self.video
        return doc_dict


@dataclass
class RetrievalResult:
    """Represents a retrieval result with document and score."""
    document: Document
    score: float
    rank: int
