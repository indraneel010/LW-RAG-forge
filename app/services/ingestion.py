from typing import List, Dict, Any
from sqlalchemy.orm import Session
from app.core.db import Document
from app.core.embeddings import get_embeddings
from app.core.config import settings
import json


class TextSplitter:
    def __init__(self, chunk_size: int = None, chunk_overlap: int = None):
        self.chunk_size = chunk_size or settings.chunk_size
        self.chunk_overlap = chunk_overlap or settings.chunk_overlap
    
    def split_text(self, text: str) -> List[str]:
        """Split text into chunks with overlap."""
        chunks = []
        start = 0
        
        while start < len(text):
            end = start + self.chunk_size
            chunk = text[start:end]
            chunks.append(chunk)
            
            if end >= len(text):
                break
                
            start = end - self.chunk_overlap
        
        return chunks


class IngestionService:
    def __init__(self, db: Session):
        self.db = db
        self.text_splitter = TextSplitter()
    
    async def ingest_document(
        self, 
        content: str, 
        metadata: Dict[str, Any] = None
    ) -> List[int]:
        """Ingest a document by chunking, embedding, and storing."""
        chunks = self.text_splitter.split_text(content)
        embeddings = await get_embeddings(chunks)
        
        document_ids = []
        metadata_json = json.dumps(metadata) if metadata else None
        
        for chunk, embedding in zip(chunks, embeddings):
            doc = Document(
                content=chunk,
                metadata=metadata_json,
                embedding=embedding
            )
            self.db.add(doc)
            self.db.flush()
            document_ids.append(doc.id)
        
        self.db.commit()
        return document_ids
    
    async def ingest_documents(
        self, 
        documents: List[Dict[str, Any]]
    ) -> List[List[int]]:
        """Ingest multiple documents."""
        results = []
        for doc in documents:
            content = doc.get("content", "")
            metadata = doc.get("metadata", {})
            doc_ids = await self.ingest_document(content, metadata)
            results.append(doc_ids)
        return results