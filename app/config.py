import os
from typing import Optional
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """
    Enterprise Agentic RAG Configuration.
    Supports .env file loading with environment variable overrides.
    Validated at startup.
    """
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )

    # --- GEMINI EMBEDDINGS ---
    GEMINI_API_KEY: Optional[str] = Field(default=None, description="Google Gemini API key for embeddings")
    EMBEDDING_PROVIDER: str = Field(default="gemini", description="'gemini' or 'sentence-transformers'")
    EMBEDDING_MODEL: str = Field(default="models/text-embedding-004", description="Embedding model name")
    EMBEDDING_DIM: int = Field(default=768, description="Fixed dimension matching collection schema")
    EMBEDDING_BATCH_SIZE: int = Field(default=50, description="Batch size for embedding calls")

    # --- QDRANT VECTOR DATABASE ---
    QDRANT_URL: Optional[str] = Field(default=None, validation_alias="QDRANT_CLUSTER_ENDPOINT")
    QDRANT_API_KEY: Optional[str] = Field(default=None)
    QDRANT_COLLECTION: str = Field(default="enterprise_rag")
    QDRANT_LOCAL_PATH: str = Field(default="./data/qdrant_db", description="Local storage if cloud unavailable")
    QDRANT_PREFER_LOCAL: bool = Field(default=False, description="Force local Qdrant instance")

    # --- GROQ LLM INFERENCE ---
    GROQ_API_KEY: Optional[str] = Field(default=None)
    GROQ_MODEL: str = Field(default="openai/gpt-oss-20b", description="Primary Groq model: GPT-OSS-20B")
    GROQ_FALLBACK_API_KEY: Optional[str] = Field(default=None)
    GROQ_TIMEOUT: float = Field(default=30.0)
    GROQ_MAX_RETRIES: int = Field(default=3)

    # --- PORTKEY GATEWAY ---
    PORTKEY_API_KEY: Optional[str] = Field(default=None)
    PORTKEY_VIRTUAL_KEY: Optional[str] = Field(default=None)
    PORTKEY_BASE_URL: str = Field(default="https://api.portkey.ai/v1")
    USE_PORTKEY: bool = Field(default=False, description="Enable Portkey routing if key is present")

    # --- CHUNKING & SPLITTING ---
    CHUNK_SIZE: int = Field(default=1000, description="Target chunk size in characters")
    CHUNK_OVERLAP: int = Field(default=200, description="Overlap between consecutive chunks")

    # --- RETRIEVAL & RERANKING ---
    RETRIEVAL_LIMIT: int = Field(default=15, description="Initial candidates retrieved from Qdrant")
    RERANK_TOP_N: int = Field(default=5, description="Top candidates retained after FlashRank reranking")
    FLASHRANK_CACHE_DIR: str = Field(default="./data/flashrank", description="Local cache dir for FlashRank ONNX model")

    # --- GUARDRAILS ---
    GUARDRAILS_ENABLED: bool = Field(default=True, description="Enable NeMo Guardrails")
    GUARDRAILS_CONFIG_PATH: str = Field(default="./app/guardrails/config")

    # --- OBSERVABILITY ---
    LOGFIRE_TOKEN: Optional[str] = Field(default=None)
    LANGSMITH_API_KEY: Optional[str] = Field(default=None)
    LANGSMITH_TRACING: bool = Field(default=False)
    LANGSMITH_PROJECT: str = Field(default="enterprise-agentic-rag")

    # --- SERVER & API ---
    HOST: str = Field(default="127.0.0.1")
    PORT: int = Field(default=8000)
    BACKEND_URL: str = Field(default="http://127.0.0.1:8000")

    def validate_keys(self) -> dict[str, bool]:
        """Returns validation report for all required external services."""
        return {
            "groq_configured": bool(self.GROQ_API_KEY),
            "groq_fallback_configured": bool(self.GROQ_FALLBACK_API_KEY),
            "gemini_configured": bool(self.GEMINI_API_KEY),
            "qdrant_cloud_configured": bool(self.QDRANT_URL and self.QDRANT_API_KEY),
            "portkey_configured": bool(self.PORTKEY_API_KEY),
            "logfire_configured": bool(self.LOGFIRE_TOKEN),
        }


settings = Settings()
