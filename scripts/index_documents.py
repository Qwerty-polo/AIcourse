from app.ai.embedding import EmbeddingTaskType, embed
from app.config import BASE_DIR
from app.db.session import SessionLocal
from app.repositories.chunks import add_chunks

from sqlalchemy import select
from app.db.models import Chunk

def main()->None:
    paths = sorted((BASE_DIR / "data" / "docs").glob("*.md"))
    texts = [path.read_text(encoding="utf-8") for path in paths]

    with SessionLocal() as db:
        existing = set(db.scalars(select(Chunk.content).where(Chunk.content.in_(texts))))
    pending = [text for text in dict.fromkeys(texts) if text.strip() and text not in existing]
    if pending:
        vectors = embed(pending, EmbeddingTaskType.RETRIEVAL_DOCUMENT)
        with SessionLocal.begin() as db:
            add_chunks(db, pending, vectors)
    print(f"Indexed {len(pending)} new documents.")


if __name__ == "__main__":
    main()
