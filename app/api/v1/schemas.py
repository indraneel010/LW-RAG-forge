from pydantic import BaseModel
from typing import List, Dict, Any, Optional
from datetime import datetime


class DocumentCreate(BaseModel):
    content: str
    metadata: Optional[Dict[str, Any]] = None


class DocumentBatch(BaseModel):
    documents: List[DocumentCreate]


class DocumentResponse(BaseModel):
    id: int
    content: str
    metadata: Optional[Dict[str, Any]] = None
    similarity: Optional[float] = None
    created_at: Optional[datetime] = None


class SearchRequest(BaseModel):
    query: str
    limit: Optional[int] = 5
    similarity_threshold: Optional[float] = 0.7


class SearchResponse(BaseModel):
    documents: List[DocumentResponse]
    query: str
    total_results: int


class ContextRequest(BaseModel):
    query: str
    max_tokens: Optional[int] = 4000
    limit: Optional[int] = 10


class ContextResponse(BaseModel):
    context: str
    source_documents: List[DocumentResponse]
    total_tokens_estimate: int
    query: str


class IngestionResponse(BaseModel):
    document_ids: List[int]
    message: str


class BatchIngestionResponse(BaseModel):
    batch_results: List[List[int]]
    total_documents: int
    message: str