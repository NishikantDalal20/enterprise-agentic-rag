import logfire
from app.agents.state import AgentState
from app.gateway import portkey_client, extract_cache_status


def generate_node(state: AgentState):
    """
    Synthesizes a response using documentation context and conversation history.
    Enforces source citations for technical responses.
    """
    query = state.get("current_query", "")

    history_str = ""
    for msg in state.get("messages", [])[:-1]:
        role = "User" if msg.get("role") == "user" else "Assistant"
        history_str += f"{role}: {msg.get('content', '')}\n"

    user_msg = state.get("messages", [])[-1].get("content", "") if state.get("messages") else ""

    if query == "CONVERSATIONAL":
        logfire.info("Generating conversational response using conversation memory.")
        prompt = f"""You are a helpful and professional Enterprise AI Assistant.
Answer the user's latest message naturally using the CONVERSATION HISTORY below.

CONVERSATION HISTORY:
{history_str}

LATEST USER MESSAGE:
"{user_msg}"
"""
    else:
        logfire.info("Generating technical RAG response with source grounding.")
        max_context_chars = 25000
        full_context = ""

        documents = state.get("documents", [])
        for doc in documents:
            doc_str = doc if isinstance(doc, str) else str(doc)
            if len(full_context) + len(doc_str) < max_context_chars:
                full_context += doc_str + "\n\n"
            else:
                logfire.warning("Context truncated to fit context limits.")
                break

        prompt = f"""You are a Senior Enterprise Technical Architect and Cloud Infrastructure Specialist.
Answer the user's question thoroughly, accurately, and professionally.

GUIDELINES:
1. Use the TECHNICAL CONTEXT provided below as your primary ground truth.
2. Always cite your sources in the format [Source: <filename>] when discussing architectural principles, configurations, or facts mentioned in the context.
3. If the context covers parts of the question (e.g. definitions, configurations, or specific settings like concurrencyPolicy: Forbid), explain them thoroughly with citations.
4. If the user asks about standard aspects of the topic that complement the documentation (e.g. all available concurrency policy options like Allow, Forbid, Replace), provide the complete technical answer while clearly noting what is explicitly referenced in the enterprise documentation.
5. Provide clear, structured, well-explained answers with bullet points or code snippets where helpful.

TECHNICAL CONTEXT:
{full_context}

CONVERSATION HISTORY:
{history_str}

USER QUESTION:
"{user_msg}"
"""

    with logfire.span("LLM Response Synthesis"):
        try:
            response = portkey_client.chat.completions.create(
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1
            )
            content = response.choices[0].message.content
            cache_status = extract_cache_status(response)
            is_cache_hit = cache_status == "HIT"

            plan_update = list(state.get("plan", []))
            if is_cache_hit:
                logfire.info("Gateway Cache Hit — response served from Portkey cache.")
                plan_update.append("Cache: Hit")
                status = "Cache hit — instant response."
            else:
                logfire.info("Response synthesized via LLM.")
                status = "Response generated."

            return {
                "final_answer": content,
                "status": status,
                "plan": plan_update,
                "messages": [{"role": "assistant", "content": content}]
            }

        except Exception as e:
            logfire.error(f"LLM generation failed: {e}")
            fallback_answer = "I apologize, but I encountered an issue generating a response. Please try asking again."
            return {
                "final_answer": fallback_answer,
                "status": "Generation error.",
                "plan": list(state.get("plan", [])) + ["Generation Error"],
                "messages": [{"role": "assistant", "content": fallback_answer}]
            }
