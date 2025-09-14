# Lightweight RAG Backend

A production-grade FastAPI service for Retrieval-Augmented Generation (RAG) with PostgreSQL + pgvector, designed for hyperlocal data ingestion and retrieval.

## Features

- **FastAPI** with automatic OpenAPI documentation
- **PostgreSQL + pgvector** for efficient vector similarity search
- **OpenAI embeddings** integration
- **Document chunking** with configurable overlap
- **Batch ingestion** support
- **RESTful API** with comprehensive endpoints
- **Docker containerization** with docker-compose
- **Database migrations** with Alembic
- **Comprehensive testing** with pytest

## Quick Start

### Prerequisites

- Docker and Docker Compose
- Python 3.11+
- OpenAI API key

### Setup

1. Clone and navigate to the project:
```bash
git clone <repository-url>
cd lightweight-rag-backend
```

2. Copy environment variables:
```bash
copy .env.example .env
```

3. Edit `.env` with your OpenAI API key:
```
OPENAI_API_KEY=your_actual_api_key_here
```

4. Start the services:
```bash
docker-compose up -d
```

5. The API will be available at `http://localhost:8000`

### API Documentation

Visit `http://localhost:8000/docs` for interactive Swagger documentation.

## API Endpoints

### Document Ingestion

**POST** `/api/v1/ingest` - Ingest a single document
```json
{
  "content": "Your document content here",
  "metadata": {"source": "example", "category": "docs"}
}
```

**POST** `/api/v1/ingest/batch` - Ingest multiple documents
```json
{
  "documents": [
    {"content": "Document 1", "metadata": {"source": "batch1"}},
    {"content": "Document 2", "metadata": {"source": "batch2"}}
  ]
}
```

### Search and Retrieval

**POST** `/api/v1/search` - Similarity search
```json
{
  "query": "search query",
  "limit": 5,
  "similarity_threshold": 0.7
}
```

**POST** `/api/v1/context` - Get context for RAG
```json
{
  "query": "your question",
  "max_tokens": 4000,
  "limit": 10
}
```

**DELETE** `/api/v1/documents/{document_id}` - Delete a document

## Development

### Local Development Setup

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Start PostgreSQL with pgvector:
```bash
docker-compose up postgres -d
```

3. Run migrations:
```bash
alembic upgrade head
```

4. Start the development server:
```bash
uvicorn app.main:app --reload
```

### Running Tests

```bash
pytest
```

### Database Migrations

Create a new migration:
```bash
alembic revision --autogenerate -m "Description of changes"
```

Apply migrations:
```bash
alembic upgrade head
```

## Configuration

Environment variables in `.env`:

- `DATABASE_URL` - PostgreSQL connection string
- `OPENAI_API_KEY` - Your OpenAI API key
- `EMBEDDING_MODEL` - OpenAI embedding model (default: text-embedding-3-small)
- `CHUNK_SIZE` - Text chunk size for splitting (default: 1000)
- `CHUNK_OVERLAP` - Overlap between chunks (default: 200)
- `VECTOR_DIMENSION` - Embedding dimension (default: 1536)

## Architecture

```
app/
├── api/v1/          # API routes and schemas
├── core/            # Core functionality (config, db, embeddings)
├── services/        # Business logic (RAG, ingestion)
└── main.py          # FastAPI application

migrations/          # Alembic database migrations
tests/              # Test suite
```

## Production Deployment

1. Set production environment variables
2. Use a production WSGI server like Gunicorn:
```bash
gunicorn app.main:app -w 4 -k uvicorn.workers.UvicornWorker
```
3. Configure PostgreSQL with appropriate resources
4. Set up monitoring and logging
5. Use a reverse proxy (nginx) for SSL termination

## License

MIT License