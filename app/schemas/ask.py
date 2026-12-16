from pydantic import BaseModel, Field

from app.ai.workflow import Category


class ChatRequest(BaseModel):
    question: str

class Agent_request(BaseModel):
    question: str
    thread_id: int


class ChatResponse(BaseModel):
    answer: str
    source_ids: list[int] = Field(description="Id використаних документів")
    needs_human_support: bool = Field(description="Чи треба допомога підтримки")


class AgentResponse(BaseModel):
    answer: str
    ticket_id: int | None = None

class WorkflowResponse(BaseModel):
    category: Category
    answer: str


