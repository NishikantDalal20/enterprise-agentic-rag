import os
from contextlib import asynccontextmanager
from typing import Optional, List, Dict, Any

from dotenv import load_dotenv
load_dotenv()

# Configure logfire safely before other module imports
import logfire
token = os.getenv("LOGFIRE_TOKEN")
if token:
    try:
        logfire.configure(token=token)
    except Exception:
        pass
else:
    # Suppress missing config warnings when running locally without token
    os.environ["LOGFIRE_IGNORE_NO_CONFIG"] = "1"

from fastapi import FastAPI, Response, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app.config import settings
from app.agents.graph import rag_agent
from app.guardrails import initialize_rails, guard
from app.services.retrieval.qdrant_service import get_qdrant_client
from app.ingestion.processor import run_universal_ingestion


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initializes external connections and guardrails on startup."""
    try:
        initialize_rails()
        logfire.info("FastAPI application started and guardrails initialized.")
    except Exception as e:
        logfire.warning(f"Startup initialization notice: {e}")
    yield


app = FastAPI(
    title="Enterprise Agentic RAG API",
    description="Production-grade LangGraph RAG with Qdrant, NeMo Guardrails, FlashRank and Portkey/Groq",
    version="2.0.0",
    lifespan=lifespan
)

# Enable CORS for local and web development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount Static Files (HTML/CSS/JS frontend)
if os.path.exists("static"):
    app.mount("/static", StaticFiles(directory="static"), name="static")


class QueryRequest(BaseModel):
    q: str = Field(..., description="User query or instruction")
    thread_id: Optional[str] = Field(default="default_user", description="Session memory identifier")


class IngestRequest(BaseModel):
    path: str = Field(default="DATA/true_data", description="Path to folder to ingest")
    source_type: Optional[str] = Field(default="true", description="Source category metadata")
    wipe: bool = Field(default=False, description="Wipe existing collection before ingestion")


@app.get("/")
def home():
    """Serves the HTML/CSS/JS Web Dashboard."""
    index_file = os.path.join("static", "index.html")
    if os.path.exists(index_file):
        return FileResponse(index_file)
    return {
        "status": "online",
        "service": "Enterprise Agentic RAG API",
        "version": "2.0.0"
    }


@app.get("/api/status")
def api_status():
    """Raw JSON status endpoint."""
    return {
        "status": "online",
        "service": "Enterprise Agentic RAG API",
        "version": "2.0.0"
    }


@app.get("/health")
def health_check():
    """Detailed health check for all subsystems."""
    qc = get_qdrant_client()
    return {
        "api": "healthy",
        "vector_db": "connected",
        "embedding_provider": settings.EMBEDDING_PROVIDER,
        "embedding_dim": settings.EMBEDDING_DIM,
        "llm_model": settings.GROQ_MODEL,
        "guardrails_enabled": settings.GUARDRAILS_ENABLED,
        "portkey_enabled": settings.USE_PORTKEY,
    }


@app.get("/graph")
def get_graph():
    """
    Returns the Mermaid text representation of the LangGraph agent workflow.
    Works 100% locally and offline without external mermaid.ink dependencies.
    """
    try:
        mermaid_str = rag_agent.get_graph().draw_mermaid()
        return Response(content=mermaid_str, media_type="text/plain")
    except Exception as e:
        return {"error": f"Could not generate graph: {e}"}


@app.post("/query")
def query_agent(request: QueryRequest):
    """
    Executes the Agentic RAG pipeline:
    1. NeMo Guardrails: Scans for prompt injections, jailbreaks, and off-topic queries.
    2. LangGraph Agent: Routes through Planner -> Retriever -> FlashRank Reranker -> Responder.
    3. Conversation Memory: Thread ID preserves multi-turn context across calls.
    """
    q = request.q.strip()
    thread_id = request.thread_id or "default_user"

    if not q:
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    # ── Gate 1: NeMo Guardrails ──────────────────────────────────────────────
    rail_fired, rail_response = guard(q)
    if rail_fired:
        logfire.info(f"Guardrail intercepted query | thread={thread_id}")
        return {
            "question": q,
            "answer": rail_response,
            "thought_process": ["Intent: Guardrails Intercepted", "Retrieval: Skipped"],
            "status": "Blocked by guardrails.",
            "sources": []
        }

    # ── Gate 2: LangGraph Agent Pipeline ─────────────────────────────────────
    initial_state = {
        "messages": [{"role": "user", "content": q}],
        "current_query": q,
        "documents": [],
        "plan": ["Initiate Graph"],
        "status": "Processing request..."
    }

    config = {"configurable": {"thread_id": thread_id}}

    try:
        final_output = rag_agent.invoke(initial_state, config=config)

        # Parse sources cleanly
        raw_docs = final_output.get("documents", [])
        sources_list = []
        for d in raw_docs:
            if isinstance(d, dict):
                sources_list.append(d)
            elif isinstance(d, str):
                lines = d.split("\n", 1)
                src = lines[0].replace("[Source: ", "").replace("]", "") if "[Source:" in lines[0] else "Document"
                content = lines[1] if len(lines) > 1 else lines[0]
                sources_list.append({"source": src, "content": content})

        return {
            "question": q,
            "answer": final_output.get("final_answer", "No answer produced."),
            "thought_process": final_output.get("plan", []),
            "status": final_output.get("status", "Complete"),
            "sources": sources_list
        }

    except Exception as e:
        logfire.error(f"Agent execution failed: {e}")
        return {
            "question": q,
            "answer": "An error occurred while processing your request. Please try again.",
            "thought_process": [f"Error: {e}"],
            "status": "error",
            "sources": []
        }


@app.post("/ingest")
def trigger_ingestion(request: IngestRequest):
    """API endpoint to trigger document ingestion."""
    summary = run_universal_ingestion(
        base_dir=request.path,
        explicit_source_type=request.source_type,
        wipe=request.wipe
    )
    return {
        "status": "completed",
        "summary": summary
    }
