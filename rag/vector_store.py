"""A small FAISS-backed vector store with cosine similarity and MMR re-ranking."""

import json
from dataclasses import dataclass
from pathlib import Path

import faiss
import numpy as np
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings


@dataclass
class Hit:
    document: Document
    score: float  # cosine similarity, higher is better


def _normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (vectors / norms).astype("float32")


class FaissVectorStore:
    """Inner-product index over L2-normalized vectors (= cosine similarity)."""

    def __init__(self, embeddings: Embeddings, dim: int | None = None):
        self.embeddings = embeddings
        self.index: faiss.Index | None = faiss.IndexFlatIP(dim) if dim else None
        self.docs: list[Document] = []

    def __len__(self) -> int:
        return len(self.docs)

    def add_documents(self, docs: list[Document]) -> None:
        if not docs:
            return
        vectors = _normalize(np.array(self.embeddings.embed_documents([d.page_content for d in docs])))
        if self.index is None:
            self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)
        self.docs.extend(docs)

    def _embed_query(self, query: str) -> np.ndarray:
        return _normalize(np.array([self.embeddings.embed_query(query)]))

    def search(self, query: str, k: int = 4) -> list[Hit]:
        if not self.docs:
            return []
        scores, ids = self.index.search(self._embed_query(query), min(k, len(self.docs)))
        return [Hit(self.docs[i], float(s)) for s, i in zip(scores[0], ids[0], strict=True) if i != -1]

    def mmr_search(self, query: str, k: int = 4, fetch_k: int = 20, lambda_mult: float = 0.6) -> list[Hit]:
        """Maximal Marginal Relevance: balance relevance to the query against diversity of results."""
        if not self.docs:
            return []
        q = self._embed_query(query)
        scores, ids = self.index.search(q, min(fetch_k, len(self.docs)))
        cand = [i for i in ids[0] if i != -1]
        cand_vecs = np.vstack([self.index.reconstruct(int(i)) for i in cand])
        relevance = cand_vecs @ q[0]
        selected: list[int] = []
        while cand and len(selected) < k:
            if selected:
                sel_vecs = np.vstack([self.index.reconstruct(int(s)) for s in selected])
                redundancy = (cand_vecs @ sel_vecs.T).max(axis=1)
            else:
                redundancy = np.zeros(len(cand))
            mmr = lambda_mult * relevance - (1 - lambda_mult) * redundancy
            best = int(np.argmax(mmr))
            selected.append(cand.pop(best))
            relevance = np.delete(relevance, best)
            cand_vecs = np.delete(cand_vecs, best, axis=0)
        sims = {int(i): float(s) for s, i in zip(scores[0], ids[0], strict=True)}
        return [Hit(self.docs[i], sims[i]) for i in selected]

    def save(self, directory: str | Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(directory / "index.faiss"))
        payload = [{"page_content": d.page_content, "metadata": d.metadata} for d in self.docs]
        (directory / "docs.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, directory: str | Path, embeddings: Embeddings) -> "FaissVectorStore":
        directory = Path(directory)
        store = cls(embeddings)
        store.index = faiss.read_index(str(directory / "index.faiss"))
        raw = json.loads((directory / "docs.json").read_text(encoding="utf-8"))
        store.docs = [Document(page_content=r["page_content"], metadata=r["metadata"]) for r in raw]
        return store
