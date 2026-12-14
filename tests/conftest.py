import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rag.config import Settings  # noqa: E402
from rag.pipeline import RAGPipeline  # noqa: E402


@pytest.fixture
def cfg(tmp_path) -> Settings:
    # "fake" embeddings: deterministic, offline, no PyTorch needed
    return Settings(
        embedding_model="fake", chunk_size=300, chunk_overlap=50, min_score=-1.0, index_dir=str(tmp_path / "idx")
    )


@pytest.fixture
def pipeline(cfg) -> RAGPipeline:
    rag = RAGPipeline(cfg)
    rag.ingest([ROOT / "data" / "sample"])
    return rag
