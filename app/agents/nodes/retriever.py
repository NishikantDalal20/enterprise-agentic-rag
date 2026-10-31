import logfire
from app.agents.state import AgentState
from app.config import settings
from app.services.retrieval.qdrant_service import search_enterprise_knowledge
from app.services.retrieval.ranking_service import rerank_documents


def retrieve_node(state: AgentState):
    """
    Performs vector search in Qdrant and cross-encoder semantic reranking
    for technical queries, preserving source metadata for citations.
    """
    query = state["current_query"]

    with logfire.span("Knowledge Retrieval", query=query):
        logfire.info(f"Searching Qdrant for: {query}")
        raw_results = search_enterprise_knowledge(
            query=query,
            limit=settings.RETRIEVAL_LIMIT
        )
        logfire.info(f"Retrieved {len(raw_results)} candidates from Vector DB")

        if not raw_results:
            logfire.warning("No candidate documents returned from Vector DB.")
            return {
                "documents": [],
                "status": "No matching documentation found.",
                "plan": state.get("plan", []) + ["No Context Found"]
            }

        with logfire.span("Semantic Reranking"):
            reranked_docs = rerank_documents(
                query=query,
                documents=raw_results,
                top_n=settings.RERANK_TOP_N
            )
            logfire.info(f"Reranking complete. Retained top {len(reranked_docs)} most relevant chunks.")

        # Format context for responder with explicit source labels
        formatted_docs = []
        for doc in reranked_docs:
            src = doc.get("source", "Unknown")
            content = doc.get("content", "")
            formatted_docs.append(f"[Source: {src}]\n{content}")

    return {
        "documents": formatted_docs,
        "status": f"Retrieved {len(formatted_docs)} relevant context sources.",
        "plan": state.get("plan", []) + [f"Context Retrieved ({len(formatted_docs)} sources)"]
    }
