from langchain.agents.structured_output import ToolStrategy
from langchain.tools import tool, ToolRuntime
from langchain_core.language_models import BaseChatModel
from langchain.agents import create_agent


from app.ai.prompts import AGENT_SYSTEM_PROMPT
from app.repositories.support_tickets import save_ticket
from app.schemas.ask import AgentResponse
from app.services.billing import read_subscription, read_payment_history
from app.services.knowledge import get_context
from app.db.session import SessionLocal
from langgraph.checkpoint.memory import InMemorySaver

memory_saver = InMemorySaver()



@tool
def get_subscription():
    """Повертає тариф, статус підписки й ідентифікатор платіжного акаунта."""
    return read_subscription()


@tool
def get_payment_history(billing_id: str):
    """Повертає платежі за billing_id з результату get_subscription."""
    return read_payment_history(billing_id)

@tool
def create_support_ticket(description: str, runtime: ToolRuntime):
    """Створює запит в підтримку з описом проблеми користувача"""
    thread_id = runtime.config["configurable"]["thread_id"]

    with SessionLocal.begin() as db:
        ticket_id = save_ticket(db=db, thread_id=str(thread_id), description=description)

    return {"ticket_id": ticket_id}

 

@tool
def search_base(question: str):
    """Шукає документи за запитом користувача за допомогою векторного пошуку."""
    with SessionLocal() as db:
        return get_context(db, question)



def build_agent(llm: BaseChatModel):
    return create_agent(
        model=llm,
        tools=[search_base, get_subscription, get_payment_history,create_support_ticket],
        system_prompt= AGENT_SYSTEM_PROMPT,
        checkpointer=memory_saver,
        response_format=ToolStrategy(AgentResponse),
    )
