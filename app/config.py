from linecache import cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict



BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    chat_model_api_key: str | None = None
    chat_model: str = "ollama:qwen3:1.7b"
    embedding_api_key: str
    embedding_model: str = "gemini-embedding-001"
    embedding_dimensions: int = 768
    database_url: str
    max_distance: float= 0.25

    model_config = SettingsConfigDict(env_file=BASE_DIR / ".env",
                                      case_sensitive=False,
                                      extra="ignore"
                                      )

settings = Settings()