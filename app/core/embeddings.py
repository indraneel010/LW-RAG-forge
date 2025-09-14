from openai import OpenAI
from typing import List
from .config import settings

client = OpenAI(api_key=settings.openai_api_key)


async def get_embeddings(texts: List[str]) -> List[List[float]]:
    """Generate embeddings for a list of texts using OpenAI API."""
    response = client.embeddings.create(
        model=settings.embedding_model,
        input=texts
    )
    return [embedding.embedding for embedding in response.data]


async def get_embedding(text: str) -> List[float]:
    """Generate embedding for a single text."""
    embeddings = await get_embeddings([text])
    return embeddings[0]