import pytest
from langchain_core.documents import Document

from rag.chunking import split_documents
from rag.loaders import load_file


def test_chunks_respect_size_and_keep_metadata():
    doc = Document(page_content="word " * 500, metadata={"source": "a.txt", "page": None})
    chunks = split_documents([doc], chunk_size=200, chunk_overlap=20)
    assert len(chunks) > 1
    assert all(len(c.page_content) <= 200 for c in chunks)
    assert all(c.metadata["source"] == "a.txt" for c in chunks)
    assert [c.metadata["chunk_id"] for c in chunks] == list(range(len(chunks)))


def test_overlap_must_be_smaller_than_chunk():
    with pytest.raises(ValueError):
        split_documents([], chunk_size=100, chunk_overlap=100)


def test_unsupported_file_type(tmp_path):
    f = tmp_path / "x.docx"
    f.write_text("hi")
    with pytest.raises(ValueError):
        load_file(f)
