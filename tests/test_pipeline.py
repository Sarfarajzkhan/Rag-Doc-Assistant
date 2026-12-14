from langchain_core.documents import Document

from rag.evaluate import first_relevant_rank, score
from rag.prompt import build_user_message
from rag.vector_store import Hit


def test_ingest_and_persist(pipeline, cfg):
    assert len(pipeline.store) > 0
    pipeline.save()
    pipeline.load()
    assert len(pipeline.store) > 0


def test_retrieve_returns_sources(pipeline):
    hits = pipeline.retrieve("leave policy", k=3)
    assert 0 < len(hits) <= 3
    assert all(h.document.metadata["source"].endswith(".md") for h in hits)


def test_prompt_numbers_and_labels_sources():
    hits = [Hit(Document(page_content="24 days", metadata={"source": "hr.pdf", "page": 3}), 0.9)]
    msg = build_user_message("How many days?", hits)
    assert '<source id="1" label="hr.pdf, page 3">' in msg
    assert msg.endswith("Question: How many days?")


def test_metrics():
    assert score([1, 2, None, 1]) == {"questions": 4, "hit_rate": 0.75, "mrr": 0.625}
    hits = [Hit(Document(page_content="x", metadata={"source": s}), 0.5) for s in ["a", "b"]]
    assert first_relevant_rank(hits, "b") == 2
    assert first_relevant_rank(hits, "c") is None
