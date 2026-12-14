"""End-to-end pipeline: ingest -> index -> retrieve -> generate."""

from collections.abc import Iterator
from pathlib import Path

from .chunking import split_documents
from .config import Settings, settings
from .embeddings import get_embeddings
from .loaders import load_paths
from .vector_store import FaissVectorStore, Hit


class RAGPipeline:
    def __init__(self, cfg: Settings = settings):
        self.cfg = cfg
        self.embeddings = get_embeddings(cfg.embedding_model)
        self.store: FaissVectorStore | None = None

    # ---------- indexing ----------
    def ingest(self, paths: list[str | Path]) -> int:
        docs = load_paths(paths)
        chunks = split_documents(docs, self.cfg.chunk_size, self.cfg.chunk_overlap)
        self.store = FaissVectorStore(self.embeddings)
        self.store.add_documents(chunks)
        return len(chunks)

    def save(self, directory: str | Path | None = None) -> None:
        self._require_store().save(directory or self.cfg.index_dir)

    def load(self, directory: str | Path | None = None) -> None:
        self.store = FaissVectorStore.load(directory or self.cfg.index_dir, self.embeddings)

    # ---------- querying ----------
    def retrieve(self, question: str, k: int | None = None, use_mmr: bool = True) -> list[Hit]:
        store = self._require_store()
        k = k or self.cfg.top_k
        hits = store.mmr_search(question, k=k) if use_mmr else store.search(question, k=k)
        return [h for h in hits if h.score >= self.cfg.min_score]

    def ask(self, question: str, history: list[dict] | None = None) -> tuple[list[Hit], Iterator[str]]:
        from .llm import stream_answer  # imported lazily so retrieval-only use needs no API key

        hits = self.retrieve(question)
        if not hits:
            return [], iter(["I couldn't find anything relevant in the indexed documents."])
        return hits, stream_answer(question, hits, history)

    def _require_store(self) -> FaissVectorStore:
        if self.store is None or len(self.store) == 0:
            raise RuntimeError("No documents indexed yet. Run ingest() or load() first.")
        return self.store
