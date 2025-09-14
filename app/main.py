from fastapi import FastAPI
from app.api.v1.routes import router as v1_router
from app.core.db import create_tables

app = FastAPI(
    title="Lightweight RAG Backend",
    description="FastAPI service for hyperlocal data RAG with PostgreSQL + pgvector",
    version="1.0.0"
)

# Create database tables on startup
@app.on_event("startup")
async def startup_event():
    create_tables()

# Include API routes
app.include_router(v1_router, prefix="/api/v1", tags=["RAG"])

@app.get("/")
async def root():
    return {"message": "Lightweight RAG Backend is running"}

@app.get("/health")
async def health_check():
    return {"status": "healthy"}