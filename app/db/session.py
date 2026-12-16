from collections.abc import Iterator

from sqlalchemy import create_engine
from sqlalchemy.engine import make_url
from sqlalchemy.orm import sessionmaker, Session
from app.config import settings


url = make_url(settings.database_url).set(drivername="postgresql+psycopg")
engine = create_engine(url)
SessionLocal = sessionmaker[Session](engine)


def get_db() -> Iterator[Session]:
    with SessionLocal() as db:
        yield db