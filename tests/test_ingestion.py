import pytest
from unittest.mock import AsyncMock, MagicMock
from app.services.ingestion import TextSplitter, IngestionService


def test_text_splitter():
    splitter = TextSplitter(chunk_size=10, chunk_overlap=2)
    text = "This is a test document with some content"
    
    chunks = splitter.split_text(text)
    
    assert len(chunks) > 1
    assert all(len(chunk) <= 10 for chunk in chunks)


@pytest.fixture
def mock_db():
    return MagicMock()


@pytest.fixture
def ingestion_service(mock_db):
    return IngestionService(mock_db)


@pytest.mark.asyncio
async def test_ingest_document(ingestion_service, mock_db, monkeypatch):
    # Mock get_embeddings
    mock_embeddings = [[0.1, 0.2], [0.3, 0.4]]
    async def mock_get_embeddings(texts):
        return mock_embeddings
    
    monkeypatch.setattr("app.services.ingestion.get_embeddings", mock_get_embeddings)
    
    # Mock document creation
    mock_doc1 = MagicMock()
    mock_doc1.id = 1
    mock_doc2 = MagicMock()
    mock_doc2.id = 2
    
    def mock_add_side_effect(doc):
        if not hasattr(mock_add_side_effect, 'call_count'):
            mock_add_side_effect.call_count = 0
        mock_add_side_effect.call_count += 1
        if mock_add_side_effect.call_count == 1:
            doc.id = 1
        else:
            doc.id = 2
    
    mock_db.add.side_effect = mock_add_side_effect
    
    # Test the method
    content = "This is a test document that should be split into chunks"
    metadata = {"source": "test"}
    
    result = await ingestion_service.ingest_document(content, metadata)
    
    assert isinstance(result, list)
    assert len(result) > 0
    assert mock_db.add.call_count >= 1
    assert mock_db.commit.called


@pytest.mark.asyncio
async def test_ingest_documents(ingestion_service, monkeypatch):
    # Mock ingest_document
    async def mock_ingest_document(content, metadata):
        return [1, 2]
    
    monkeypatch.setattr(ingestion_service, "ingest_document", mock_ingest_document)
    
    # Test data
    documents = [
        {"content": "Document 1", "metadata": {"source": "test1"}},
        {"content": "Document 2", "metadata": {"source": "test2"}}
    ]
    
    result = await ingestion_service.ingest_documents(documents)
    
    assert len(result) == 2
    assert all(isinstance(doc_ids, list) for doc_ids in result)