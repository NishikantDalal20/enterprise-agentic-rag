
# Enterprise Agentic RAG System

An agentic Retrieval-Augmented Generation (RAG) web application built with **Python**, **LangGraph**, **FastAPI**, **Qdrant**, and **Groq**. It ingests company documents (PDF, DOCX, PPTX, HTML, and TXT), routes user queries through a LangGraph workflow, reranks retrieved context with FlashRank, and enforces reliability using NeMo Guardrails and Portkey.

## System Architecture

```mermaid
flowchart LR
    U[User / Web UI] --> API[FastAPI + NeMo Guardrails]
    API --> PLAN[LangGraph Planner]
    PLAN -->|Casual Chat| GEN[Responder]
    PLAN -->|Technical Query| RET[Qdrant + FlashRank]
    RET --> GEN
    GEN --> PK[Portkey / Groq LLM]
    PK --> U
```

### How It Works
1. **Guardrails (`NeMo Guardrails`):** Screens incoming queries to block prompt injections and off-topic requests.
2. **Query Planning (`LangGraph`):** Routes casual chat directly to the responder while sending technical questions to retrieval.
3. **Retrieval & Reranking (`Qdrant` + `FlashRank`):** Searches Qdrant for candidate chunks and reranks them with FlashRank to keep the most relevant context.
4. **Reliable Generation (`Portkey` + `Groq`):** Generates grounded answers using Groq, with Portkey handling gateway routing and fallback reliability.

## Key Features

- **Agentic RAG Pipeline:** Uses LangGraph to orchestrate query planning, document retrieval, and context-aware response generation with session memory.
- **Two-Stage Retrieval:** Combines Qdrant vector search with FlashRank reranking to prioritize the most relevant document chunks.
- **Guardrails & Fallback Routing:** Uses NeMo Guardrails for input/output safety and Portkey for LLM fallback routing.
- **Multi-Format Ingestion & Web UI:** Indexes PDF, DOCX, PPTX, HTML, and TXT files and provides a browser dashboard for document upload and chat.

## Tech Stack

- **Backend & UI:** Python, FastAPI, Uvicorn, HTML, CSS, JavaScript
- **Agent Orchestration:** LangGraph, LangChain
- **Vector Search & Reranking:** Qdrant, Google Gemini Embeddings, FlashRank
- **LLM, Guardrails & Gateway:** Groq, NVIDIA NeMo Guardrails, Portkey

## Quick Start

### 1. Clone and Install
```bash
git clone https://github.com/NishikantDalal20/enterprise-agentic-rag.git
cd enterprise-agentic-rag

python -m venv .venv
# Windows: .venv\Scripts\activate | Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure Environment
Copy `.env.example` to `.env` and add your API keys:
```bash
cp .env.example .env
```

```dotenv
GROQ_API_KEY=your_groq_api_key
GEMINI_API_KEY=your_gemini_api_key
QDRANT_PREFER_LOCAL=true
```

### 3. Index Sample Documents
```bash
python app/ingestion/processor.py DATA/true_data true --wipe
```

### 4. Start the App
```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```
Open `http://127.0.0.1:8000/` in your browser.
