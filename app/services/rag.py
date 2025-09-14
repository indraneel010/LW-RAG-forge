from typing import List, Dict, Any, Optional
from sqlalchemy.orm import Session
from sqlalchemy import text
from app.core.db import Document
from app.core.embeddings import get_embedding
import json


class RAGService:
    def __init__(self, db: Session):
        self.db = db
    
    async def similarity_search(
        self, 
        query: str, 
        limit: int = 5,
        similarity_threshold: float = 0.7
    ) -> List[Dict[str, Any]]:
        """Perform similarity search using pgvector."""
        query_embedding = await get_embedding(query)
        
        # Use pgvector cosine similarity
        sql = text("""
            SELECT id, content, metadata, 
                   1 - (embedding <=> :query_embedding) as similarity
            FROM documents 
            WHERE 1 - (embedding <=> :query_embedding) > :threshold
            ORDER BY embedding <=> :query_embedding
            LIMIT :limit
        """)
        
        result = self.db.execute(
            sql, 
            {
                "query_embedding": str(query_embedding),
                "threshold": similarity_threshold,
                "limit": limit
            }
        )
        
        documents = []
        for row in result:
            metadata = json.loads(row.metadata) if row.metadata else {}
            documents.append({
                "id": row.id,
                "content": row.content,
                "metadata": metadata,
                "similarity": float(row.similarity)
            })
        
        return documents
    
    async def get_context(
        self, 
        query: str, 
        max_tokens: int = 4000,
        limit: int = 10
    ) -> Dict[str, Any]:
        """Get relevant context for a query, respecting token limits."""
        similar_docs = await self.similarity_search(query, limit=limit)
        
        context_parts = []
        total_length = 0
        
        for doc in similar_docs:
            content = doc["content"]
            # Rough token estimation (4 chars per token)
            estimated_tokens = len(content) // 4
            
            if total_length + estimated_tokens > max_tokens:
                break
                
            context_parts.append(content)
            total_length += estimated_tokens
        
        return {
            "context": "\n\n".join(context_parts),
            "source_documents": similar_docs[:len(context_parts)],
            "total_tokens_estimate": total_length
        }
    
    def delete_document(self, document_id: int) -> bool:
        """Delete a document by ID."""
        doc = self.db.query(Document).filter(Document.id == document_id).first()
        if doc:
            self.db.delete(doc)
            self.db.commit()
            return True
        return False