
from enum import StrEnum
from functools import cache

from google import genai
from google.genai import types
from langchain.embeddings import init_embeddings

from app.config import settings

class EmbeddingTaskType(StrEnum):
    RETRIEVAL_DOCUMENT = 'RETRIEVAL_DOCUMENT'
    RETRIEVAL_QUERY = 'RETRIEVAL_QUERY'

@cache
def get_embeddings():
    return init_embeddings(
        model=settings.embedding_model,
        provider="google_genai",
        api_key=settings.embedding_api_key,
        output_dimensionality=settings.embedding_dimensions,
    )


def embed(texts: list[str], task_type: EmbeddingTaskType)->list[list[float]]:
    embeddings = get_embeddings()

    if task_type == EmbeddingTaskType.RETRIEVAL_QUERY:
        return [embeddings.embed_query(text) for text in texts]

    return embeddings.embed_documents(texts)

    # # Наприклад, отримуємо 7 текстів і просимо Gemini зробити 7 векторів.
    # with genai.Client(api_key=settings.embedding_api_key) as client:
    #     response = client.models.embed_content(
    #         model=settings.embedding_model,            contents=texts,
    #         config=types.EmbedContentConfig(
    #             task_type=task_type,
    #             output_dimensionality=settings.embedding_dimensions
    #         ),
    #
    #     )
    # # З кожного об’єкта у відповіді беремо список чисел.
    # return [embedding.values for embedding in response.embeddings]
