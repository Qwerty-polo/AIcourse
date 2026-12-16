from functools import cache

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel

from app.config import settings


@cache
def get_llm() -> BaseChatModel:
    return init_chat_model(
        model=settings.chat_model,
        client_kwargs={"timeout": 20.0},
        max_retries=0,
    )