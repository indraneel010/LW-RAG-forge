import pytest
from unittest.mock import AsyncMock, MagicMock
from app.services.rag import RAGService
from app.core.db import Document


@pytest.fixture
def mock_db():
    return MagicMock()


@pytest.fixture
def rag_service(mock_db):
    return RAGService(mock_db)


@pytest.mark.asyncio
async def test_similarity_search(rag_service, mock_db, monkeypatch):
    # Mock the get_embedding function
    mock_embedding = [0.1, 0.2, 0.3]
    async def mock_get_embedding(text):
        return mock_embedding
    
    monkeypatch.setattr("app.services.rag.get_embedding", mock_get_embedding)
    
    # Mock database result
    mock_result = MagicMock()
    mock_row = MagicMock()
    mock_row.id = 1
    mock_row.content = "Test content"
    mock_row.metadata = '{"source": "test"}'
    mock_row.similarity = 0.85
    mock_result.__iter__ = lambda x: iter([mock_row])
    
    mock_db.execute.return_value = mock_result
    
    # Test the method
    results = await rag_service.similarity_search("test query")
    
    assert len(results) == 1
    assert results[0]["id"] == 1
    assert results[0]["content"] == "Test content"
    assert results[0]["similarity"] == 0.85


@pytest.mark.asyncio
async def test_get_context(rag_service, monkeypatch):
    # Mock similarity_search
    mock_docs = [
        {"id": 1, "content": "Short content", "metadata": {}, "similarity": 0.9},
        {"id": 2, "content": "Another piece of content", "metadata": {}, "similarity": 0.8}
    ]
    
    async def mock_similarity_search(query, limit):
        return mock_docs
    
    monkeypatch.setattr(rag_service, "similarity_search", mock_similarity_search)
    
    # Test the method
    result = await rag_service.get_context("test query", max_tokens=100)
    
    assert "context" in result
    assert "source_documents" in result
    assert "total_tokens_estimate" in result
    assert len(result["source_documents"]) <= len(mock_docs)


def test_delete_document_success(rag_service, mock_db):
    # Mock successful deletion
    mock_doc = MagicMock()
    mock_db.query.return_value.filter.return_value.first.return_value = mock_doc
    
    result = rag_service.delete_document(1)
    
    assert result is True
    mock_db.delete.assert_called_once_with(mock_doc)
    mock_db.commit.assert_called_once()


def test_delete_document_not_found(rag_service, mock_db):
    # Mock document not found
    mock_db.query.return_value.filter.return_value.first.return_value = None
    
    result = rag_service.delete_document(999)
    
    assert result is False
    mock_db.delete.assert_not_called()
    mock_db.commit.assert_not_called()