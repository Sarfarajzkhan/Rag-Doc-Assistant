"""Embedding model factory. Imported lazily so tests and CI don't need PyTorch."""

from langchain_core.embeddings import Embeddings


def get_embeddings(model_name: str) -> Embeddings:
    if model_name == "fake":  # deterministic hash embeddings for tests / offline demos
        from langchain_core.embeddings import DeterministicFakeEmbedding

        return DeterministicFakeEmbedding(size=256)
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(model_name=model_name, encode_kwargs={"normalize_embeddings": True})
