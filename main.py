import sys
from encodings import utf_8
from enum import StrEnum
from google import genai
from pathlib import Path
import os

from dotenv import load_dotenv
from google.genai import types
from pgvector import Vector
from pgvector.psycopg import register_vector

import psycopg

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent

EMBEDDING_MODEL = "gemini-embedding-001"
DIMENSIONS = 768

DATABASE_URL = os.environ.get("DATABASE_URL")

class EmbeddingTaskType(StrEnum):
    RETRIEVAL_DOCUMENT = 'RETRIEVAL_DOCUMENT'
    RETRIEVAL_QUERY = 'RETRIEVAL_QUERY'


def embed(texts: list[str], task_type: EmbeddingTaskType)->list[list[float]]:
    # Наприклад, отримуємо 7 текстів і просимо Gemini зробити 7 векторів.
    with genai.Client(api_key=os.environ['GEMINI_API_KEY']) as client:
        response = client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=texts,
            config=types.EmbedContentConfig(
                task_type=task_type,
                output_dimensionality=DIMENSIONS
            ),

        )
    # З кожного об’єкта у відповіді беремо список чисел.
    return [embedding.values for embedding in response.embeddings]


def index_documents():
    paths = (BASE_DIR / "data" / "docs").glob("*")
    doc_texts = [path.read_text(encoding="utf_8") for path in paths]

    with psycopg.connect(DATABASE_URL) as conn:
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        conn.execute(f"""
            CREATE TABLE IF NOT EXISTS chunks (
                id SERIAL PRIMARY KEY,
                content TEXT,
                embedding vector({DIMENSIONS}) NOT NULL
                )
            """)
        register_vector(conn) # Psycopg тепер розуміє тип vector.

        # Створюємо вектори для всіх прочитаних текстів.
        vectors = embed(texts = doc_texts, task_type="RETRIEVAL_DOCUMENT")


        # zip бере перший текст із першим вектором, другий із другим тощо.
        # zip бере перший текст із першим вектором, другий із другим тощо.
        for text, vector in zip(doc_texts, vectors, strict=True):
            conn.execute(
                "INSERT INTO chunks (content, embedding) VALUES (%s, %s)",
                (text, Vector(vector)),
            )


def search(question: str, top_k: int):
    with psycopg.connect(DATABASE_URL) as conn:
        register_vector(conn)

        vectors = embed([question], task_type=EmbeddingTaskType.RETRIEVAL_QUERY)
        question_vector = Vector(vectors[0])

        return conn.execute("""
            SELECT id, content, embedding <=> %s AS distance
            FROM chunks
            ORDER BY distance
            LIMIT %s
            """, (question_vector, top_k)
            ).fetchall()

def main():
    if "index" in sys.argv:
        index_documents()
        print("документи проіндексовані")
        return

    while True:
        question = input("Введіть запит: ")
        for id, content, distance in search(question, top_k=2):
            print(f"ID: {id} | Distance: {distance:.4f}")
            print(content)
            print("----------------------")

if __name__ == "__main__":
    main()