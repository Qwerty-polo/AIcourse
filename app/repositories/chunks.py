from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import settings
from app.db.models import Chunk


def search_chunks(db: Session, vector: list[float], top_k: int = 3):
    # Описуємо порівняння кожного вектора в БД із вектором питання.
    distance = Chunk.embedding.cosine_distance(vector) # Той самий <=>.
    stmt = (select(Chunk.id, Chunk.content, distance)
    .where(distance <= settings.max_distance
           )
    .order_by(distance)
    .limit(top_k))

    return db.execute(stmt).all()

    # return conn.execute("""
    #                     SELECT id, content, embedding <=> %s AS distance
    #                     FROM chunks
    #                     ORDER BY distance
    #                         LIMIT %s
    #                     """, (question_vector, top_k)
    #                     ).fetchall()

def add_chunks(db: Session, texts: list[str], vectors: list[list[float]]):
    new_chunks = [
        Chunk(content=text, embedding=vector)  # Один об’єкт на пару.
        for text, vector in zip(texts, vectors, strict=True)
    ]
    db.add_all(new_chunks)  # Додаємо список об’єктів у сесію.
