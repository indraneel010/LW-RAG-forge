from pydantic_settings import BaseSettings
from typing import Optional


class Settings(BaseSettings):
    database_url: str
    openai_api_key: str
    embedding_model: str = "text-embedding-3-small"
    chunk_size: int = 1000
    chunk_overlap: int = 200
    vector_dimension: int = 1536
    
    class Config:
        env_file = ".env"


settings = Settings()