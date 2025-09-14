import pytest
from fastapi.testclient import TestClient
from unittest.mock import AsyncMock, MagicMock, patch
from app.main import app

client = TestClient(app)


@pytest.fixture
def mock_db_session():
    return MagicMock()


def test_root_endpoint():
    response = client.get("/")
    assert response.status_code == 200
    assert response.json() == {"message": "Lightweight RAG Backend is running"}


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "healthy"}


@patch("app.api.v1.routes.IngestionService")
@patch("app.core.db.get_db")
def test_ingest_document(mock_get_db, mock_ingestion_service):
    # Setup mocks
    mock_db = MagicMock()
    mock_get_db.return_value = mock_db
    
    mock_service_instance = AsyncMock()
    mock_service_instance.ingest_document.return_value = [1, 2, 3]
    mock_ingestion_service.return_value = mock_service_instance
    
    # Test data
    test_document = {
        "content": "This is a test document",
        "metadata": {"source": "test"}
    }
    
    # Make request
    response = client.post("/api/v1/ingest", json=test_document)
    
    assert response.status_code == 200
    data = response.json()
    assert "document_ids" in data
    assert "message" in data


@patch("app.api.v1.routes.RAGService")
@patch("app.core.db.get_db")
def test_search_documents(mock_get_db, mock_rag_service):
    # Setup mocks
    mock_db = MagicMock()
    mock_get_db.return_value = mock_db
    
    mock_service_instance = AsyncMock()
    mock_service_instance.similarity_search.return_value = [
        {
            "id": 1,
            "content": "Test content",
            "metadata": {},
            "similarity": 0.85
        }
    ]
    mock_rag_service.return_value = mock_service_instance
    
    # Test data
    search_request = {
        "query": "test query",
        "limit": 5,
        "similarity_threshold": 0.7
    }
    
    # Make request
    response = client.post("/api/v1/search", json=search_request)
    
    assert response.status_code == 200
    data = response.json()
    assert "documents" in data
    assert "query" in data
    assert "total_results" in data


@patch("app.api.v1.routes.RAGService")
@patch("app.core.db.get_db")
def test_get_context(mock_get_db, mock_rag_service):
    # Setup mocks
    mock_db = MagicMock()
    mock_get_db.return_value = mock_db
    
    mock_service_instance = AsyncMock()
    mock_service_instance.get_context.return_value = {
        "context": "This is the context",
        "source_documents": [
            {"id": 1, "content": "Test", "metadata": {}, "similarity": 0.9}
        ],
        "total_tokens_estimate": 50
    }
    mock_rag_service.return_value = mock_service_instance
    
    # Test data
    context_request = {
        "query": "test query",
        "max_tokens": 4000,
        "limit": 10
    }
    
    # Make request
    response = client.post("/api/v1/context", json=context_request)
    
    assert response.status_code == 200
    data = response.json()
    assert "context" in data
    assert "source_documents" in data
    assert "total_tokens_estimate" in data
    assert "query" in data