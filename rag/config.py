"""Central configuration, overridable through environment variables (see .env.example)."""

import os
from dataclasses import dataclass, field

from dotenv import load_dotenv

load_dotenv()


def _env(name: str, default: str) -> str:
    return os.getenv(name, default)


@dataclass(frozen=True)
class Settings:
    # auto | claude | groq | extractive  (see rag/llm.py)
    llm_provider: str = field(default_factory=lambda: _env("RAG_LLM_PROVIDER", "auto"))
    groq_model: str = field(default_factory=lambda: _env("RAG_GROQ_MODEL", "llama-3.3-70b-versatile"))
    # Claude model used to generate answers
    llm_model: str = field(default_factory=lambda: _env("RAG_LLM_MODEL", "claude-opus-5-5"))
    llm_effort: str = field(default_factory=lambda: _env("RAG_LLM_EFFORT", "medium"))
    max_tokens: int = field(default_factory=lambda: int(_env("RAG_MAX_TOKENS", "8000")))
    # Local Hugging Face sentence-transformers model used for embeddings (no API key needed)
    embedding_model: str = field(
        default_factory=lambda: _env("RAG_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    )
    chunk_size: int = field(default_factory=lambda: int(_env("RAG_CHUNK_SIZE", "300")))
    chunk_overlap: int = field(default_factory=lambda: int(_env("RAG_CHUNK_OVERLAP", "50")))
    top_k: int = field(default_factory=lambda: int(_env("RAG_TOP_K", "4")))
    # Chunks scoring below this cosine similarity are dropped before prompting
    min_score: float = field(default_factory=lambda: float(_env("RAG_MIN_SCORE", "0.25")))
    index_dir: str = field(default_factory=lambda: _env("RAG_INDEX_DIR", "index"))
    # Public demo protection: max questions per browser session (0 = unlimited)
    max_questions: int = field(default_factory=lambda: int(_env("RAG_MAX_QUESTIONS", "10")))
    sample_dir: str = field(default_factory=lambda: _env("RAG_SAMPLE_DIR", "data/sample"))


settings = Settings()
