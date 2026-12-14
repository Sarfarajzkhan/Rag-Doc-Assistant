from langchain_core.documents import Document

from rag.embeddings import get_embeddings
from rag.vector_store import FaissVectorStore


def _store():
    store = FaissVectorStore(get_embeddings("fake"))
    texts = ["alpha", "beta", "gamma", "delta"]
    store.add_documents([Document(page_content=t, metadata={"source": f"{i}.txt"}) for i, t in enumerate(texts)])
    return store


def test_exact_text_is_top_hit():
    hits = _store().search("gamma", k=2)
    assert hits[0].document.page_content == "gamma"
    assert hits[0].score > 0.99  # identical text -> cosine similarity ~1


def test_mmr_returns_unique_results():
    hits = _store().mmr_search("alpha", k=3, fetch_k=4)
    texts = [h.document.page_content for h in hits]
    assert len(texts) == len(set(texts)) == 3
    assert texts[0] == "alpha"


def test_save_and_load_roundtrip(tmp_path):
    store = _store()
    store.save(tmp_path)
    loaded = FaissVectorStore.load(tmp_path, get_embeddings("fake"))
    assert len(loaded) == 4
    assert loaded.search("delta", k=1)[0].document.metadata["source"] == "3.txt"


def test_empty_store_returns_nothing():
    assert FaissVectorStore(get_embeddings("fake")).search("x") == []
