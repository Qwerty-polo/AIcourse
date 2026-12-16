from sqlalchemy.orm import Session

from app.repositories.chunks import search_chunks

from langchain_core.prompts import ChatPromptTemplate

from app.ai.prompts import SYSTEM_PROMPT
from app.schemas.ask import ChatResponse
from app.services.knowledge import get_context


def answer(db:Session, question: str, llm) -> ChatResponse:
    context = get_context(db=db, question=question)

    if not context:
        return ChatResponse(answer="В базі знань нема інформації по цьому запиту.",
                            source_ids=[],
                            needs_human_support=True)

    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", f"Фрагменти: {context} Питання: {question}"),
    ])

    llm = llm.with_structured_output(ChatResponse)

    chain = prompt | llm
    response = chain.invoke({"context": context, "question": question})
    return response




