from sqlalchemy.orm import Session

from app.ai.embedding import EmbeddingTaskType, embed
from app.repositories.chunks import search_chunks





def search(db: Session, question: str, top_k: int = 3):
    vector = embed([question], task_type=EmbeddingTaskType.RETRIEVAL_QUERY)
    return search_chunks(db, vector[0], top_k)



def get_context(db: Session, question: str) -> str:
    chunks = search(db,question, top_k=2)
    return "\n\n".join(f"[{chunk_id}] {content}" for chunk_id, content, _ in chunks)
