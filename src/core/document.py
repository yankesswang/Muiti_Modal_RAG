"""
Document classes for the RAG system.
"""

from dataclasses import dataclass, field
from typing import Optional, Union, List, Dict, Any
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

    def __repr__(self) -> str:
        parts = [f"Document(id='{self.id}'"]
        if self.text:
            text_preview = self.text[:50] + "..." if len(self.text) > 50 else self.text
            parts.append(f"text='{text_preview}'")
        if self.image:
            parts.append("image=<present>")
        if self.video:
            parts.append("video=<present>")
        if self.metadata:
            parts.append(f"metadata={self.metadata}")
        return ", ".join(parts) + ")"


@dataclass
class RetrievalResult:
    """Represents a retrieval result with document and score."""

    document: Document
    score: float
    rank: int

    def __repr__(self) -> str:
        return f"RetrievalResult(rank={self.rank}, score={self.score:.4f}, doc_id='{self.document.id}')"
