import logfire
from app.agents.state import AgentState
from app.gateway import get_langchain_llm


def planner_node(state: AgentState):
    """
    The Planner determines whether a query requires technical knowledge retrieval
    or can be handled conversationally using conversation memory.
    """
    llm = get_langchain_llm(feature="planner")

    history = ""
    for msg in state.get("messages", [])[:-1]:
        role = "User" if msg.get("role") == "user" else "Assistant"
        history += f"{role}: {msg.get('content', '')}\n"

    user_message = state.get("messages", [])[-1].get("content", "") if state.get("messages") else ""

    prompt = f"""You are an Enterprise Assistant Planner.
Analyze the conversation history and the latest user message.

CONVERSATION HISTORY:
{history}

LATEST MESSAGE:
"{user_message}"

Task:
1. If the latest message is a greeting (e.g., 'hi', 'hello', 'hey'), conversational chit-chat, or a question that can be answered using ONLY the conversation history above (e.g. 'what is my name', 'repeat what you said'), respond with 'CONVERSATIONAL'.
2. If it is a technical question about Kubernetes, Jobs, CronJobs, Pods, Intel architectures, or Networking that requires documentation search, output a focused, refined search query.

Output ONLY 'CONVERSATIONAL' or the refined search query. Do not add quotes or preamble.
"""

    with logfire.span("Planner Decision"):
        decision = llm.invoke(prompt).content.strip()
        logfire.info(f"Planner intent identified: '{decision}'")

    if decision.upper() == "CONVERSATIONAL":
        return {
            "current_query": "CONVERSATIONAL",
            "status": "Handling conversationally using memory...",
            "plan": ["Intent: Conversational/Memory", "Retrieval: Skipped"]
        }

    return {
        "current_query": decision,
        "status": f"Technical research needed. Searching: {decision}",
        "plan": ["Intent: Technical", f"Search Term: {decision}"]
    }
