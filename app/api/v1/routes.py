from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from typing import List
from app.core.db import get_db
from app.services.rag import RAGService
from app.services.ingestion import IngestionService
from . import schemas

router = APIRouter()


@router.post("/ingest", response_model=schemas.IngestionResponse)
async def ingest_document(
    document: schemas.DocumentCreate,
    db: Session = Depends(get_db)
):
    """Ingest a single document."""
    ingestion_service = IngestionService(db)
    try:
        document_ids = await ingestion_service.ingest_document(
            document.content, 
            document.metadata
        )
        return schemas.IngestionResponse(
            document_ids=document_ids,
            message=f"Successfully ingested document into {len(document_ids)} chunks"
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/ingest/batch", response_model=schemas.BatchIngestionResponse)
async def ingest_documents_batch(
    batch: schemas.DocumentBatch,
    db: Session = Depends(get_db)
):
    """Ingest multiple documents in batch."""
    ingestion_service = IngestionService(db)
    try:
        batch_results = await ingestion_service.ingest_documents(
            [doc.dict() for doc in batch.documents]
        )
        total_docs = sum(len(result) for result in batch_results)
        
        return schemas.BatchIngestionResponse(
            batch_results=batch_results,
            total_documents=total_docs,
            message=f"Successfully ingested {len(batch.documents)} documents into {total_docs} chunks"
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/search", response_model=schemas.SearchResponse)
async def search_documents(
    request: schemas.SearchRequest,
    db: Session = Depends(get_db)
):
    """Search for similar documents."""
    rag_service = RAGService(db)
    try:
        documents = await rag_service.similarity_search(
            request.query,
            limit=request.limit,
            similarity_threshold=request.similarity_threshold
        )
        
        doc_responses = [
            schemas.DocumentResponse(**doc) for doc in documents
        ]
        
        return schemas.SearchResponse(
            documents=doc_responses,
            query=request.query,
            total_results=len(doc_responses)
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/context", response_model=schemas.ContextResponse)
async def get_context(
    request: schemas.ContextRequest,
    db: Session = Depends(get_db)
):
    """Get relevant context for a query."""
    rag_service = RAGService(db)
    try:
        context_data = await rag_service.get_context(
            request.query,
            max_tokens=request.max_tokens,
            limit=request.limit
        )
        
        source_docs = [
            schemas.DocumentResponse(**doc) 
            for doc in context_data["source_documents"]
        ]
        
        return schemas.ContextResponse(
            context=context_data["context"],
            source_documents=source_docs,
            total_tokens_estimate=context_data["total_tokens_estimate"],
            query=request.query
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.delete("/documents/{document_id}")
async def delete_document(
    document_id: int,
    db: Session = Depends(get_db)
):
    """Delete a document by ID."""
    rag_service = RAGService(db)
    try:
        success = rag_service.delete_document(document_id)
        if success:
            return {"message": f"Document {document_id} deleted successfully"}
        else:
            raise HTTPException(status_code=404, detail="Document not found")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))