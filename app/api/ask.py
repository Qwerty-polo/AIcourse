from typing import Annotated

from fastapi import APIRouter, Depends
from langchain_core.language_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate
from sqlalchemy.orm import Session

from app.ai.agent import build_agent
from app.ai.llm import get_llm
from app.ai.prompts import SYSTEM_PROMPT
from app.ai.workflow import build_workflow
from app.db.session import get_db
from app.schemas.ask import ChatRequest, ChatResponse, Agent_request, AgentResponse, WorkflowResponse
from app.services.chat import answer

from fastapi.sse import EventSourceResponse, ServerSentEvent

from app.services.knowledge import get_context

router = APIRouter()


@router.post("/ask")
def ask(
    payload: ChatRequest,
    llm: Annotated[BaseChatModel, Depends(get_llm)],
    db: Annotated[Session, Depends(get_db)]
) -> ChatResponse:
    response =  answer(db,payload.question, llm)

    if response.needs_human_support:
        print("Викликаю підтримку")

    return response

@router.post("/agent")
def ask_agent(
        payload: Agent_request,
        llm: Annotated[BaseChatModel, Depends(get_llm)],
):
    agent = build_agent(llm)

    result = agent.invoke({
        "messages": [("human", payload.question)]},
        config={
            "configurable": {
                "thread_id": str(payload.thread_id)
            }
        }
    )

    return result["structured_response"]


@router.post("/workflow")
def ask_agent_graph(
        payload: ChatRequest,
        llm: Annotated[BaseChatModel, Depends(get_llm)],
        db: Annotated[Session, Depends(get_db)]
):
    workflow = build_workflow(db, llm)
    result = workflow.invoke({"question": payload.question})
    return WorkflowResponse(answer=result["answer"], category=result["category"])



@router.post("/ask/stream", response_class=EventSourceResponse)
def ask_stream(
    payload: ChatRequest,
    llm: Annotated[BaseChatModel, Depends(get_llm)],
    db: Annotated[Session, Depends(get_db)]
):

    for text in answer_stream(db,payload.question, llm):
        yield ServerSentEvent(raw_data=text)

    yield ServerSentEvent(event="done",data="done")

def answer_stream(db:Session, question: str, llm) -> ChatResponse:
    context = get_context(db=db, question=question)

    if not context:
        yield "В базі знань нема інформації по цьому запиту."
        return

    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", "Фрагменти: {context} Питання: {question}"),
    ])

    chain = prompt | llm

    for chunk in chain.stream({"context": context, "question": question}):
        yield chunk.text

    # response = chain.invoke({"context": context, "question": question})
    # return response
