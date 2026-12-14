"""Retrieval evaluation: Hit Rate@k and Mean Reciprocal Rank over a labelled question set."""

import json
from pathlib import Path

from .vector_store import Hit


def first_relevant_rank(hits: list[Hit], expected_source: str) -> int | None:
    for rank, hit in enumerate(hits, start=1):
        if hit.document.metadata.get("source") == expected_source:
            return rank
    return None


def score(ranks: list[int | None]) -> dict:
    n = len(ranks) or 1
    return {
        "questions": len(ranks),
        "hit_rate": round(sum(r is not None for r in ranks) / n, 3),
        "mrr": round(sum(1 / r for r in ranks if r) / n, 3),
    }


def evaluate(pipeline, questions_file: str | Path, k: int = 4) -> dict:
    lines = Path(questions_file).read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in lines if line.strip()]
    ranks = [
        first_relevant_rank(pipeline.retrieve(r["question"], k=k, use_mmr=False), r["expected_source"])
        for r in rows
    ]
    result = score(ranks)
    result["k"] = k
    return result
