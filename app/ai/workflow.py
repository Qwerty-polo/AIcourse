
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel
from sqlalchemy.orm import Session

from typing import TypedDict, NotRequired, Literal

from langchain_core.language_models import BaseChatModel

from app.ai.prompts import NO_ANSWER, ANSWER_PROMPT
from app.services.billing import read_subscription, read_payment_history
from app.services.knowledge import get_context

Category = Literal["knowledge", "billing"]

CLASSIFY_PROMPT = (
    "Вибери billing для питань про оплату, тариф або підписку. "
    "Для інших питань про сервіс вибери knowledge."
)

class WorkflowState(TypedDict):
    question: str
    category: NotRequired[Category]
    context: NotRequired[str | dict]
    answer: NotRequired[str]



class RequestCategory(BaseModel):
    category: Category


def build_workflow(db: Session,llm: BaseChatModel):
    def classifier(state: WorkflowState) -> dict:
        structured_llm = llm.with_structured_output(RequestCategory)
        result: RequestCategory = structured_llm.invoke([
            ("system", CLASSIFY_PROMPT),
            ("human", state["question"])
        ])
        return {"category": result.category}


    def search_knowledge(state: WorkflowState):
        return {"context": get_context(db, state["question"])}


    def get_billing_info(state: WorkflowState):
        subscription = read_subscription()
        billing_id = subscription.pop("billing_id")
        payments = read_payment_history(billing_id)

        return {"context": {"subscription": subscription, "payments": payments}}


    def generate_answer(state: WorkflowState):
        context = state["context"]
        if not context:
            return {"answer": NO_ANSWER}

        result = llm.invoke([
            ("system", ANSWER_PROMPT),
            ("human", f"Контекст: {context}\nПитання: {state['question']}")
        ])

        return {"answer": result.text}


    graph = StateGraph(WorkflowState)
    graph.add_node("classifier", classifier)
    graph.add_node("search_knowledge", search_knowledge)
    graph.add_node("get_billing_info", get_billing_info)
    graph.add_node("generate_answer", generate_answer)

    graph.add_edge(START, "classifier")
    graph.add_conditional_edges("classifier", lambda state: state["category"],
{
    "knowledge": "search_knowledge",
    "billing": "get_billing_info",
        })

    graph.add_edge("search_knowledge", "generate_answer")
    graph.add_edge("get_billing_info", "generate_answer")
    graph.add_edge("generate_answer", END)
    return graph.compile()


# build_workflow().invoke({})
#
# if __name__ == "__main__":
#     workflow = build_workflow(get_llm())
#     print(workflow.invoke({"question": "Який у мене тариф?"}))
