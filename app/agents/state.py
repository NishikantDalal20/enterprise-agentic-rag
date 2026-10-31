from typing import TypedDict, List, Dict, Any, Annotated
import operator


class AgentState(TypedDict):
    """
    Represents the shared LangGraph agent state across graph nodes.
    `messages` uses operator.add so previous turns are accumulated in conversation memory.
    """
    messages: Annotated[List[dict], operator.add]
    current_query: str
    documents: List[Any]
    plan: List[str]
    status: str
    final_answer: str
