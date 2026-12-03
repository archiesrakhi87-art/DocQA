"""Evaluation utilities: dataset loading, relevance labelling and retrieval metrics.

Relevance is defined by an *evidence span*: a chunk is relevant to a question iff it contains the
verbatim evidence string. Labelling by text instead of chunk id keeps the dataset valid when the
chunking strategy changes, which is what makes chunk-size ablations possible.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

from . import config
from .index import Index
from .ingest import Chunk

K_VALUES = (1, 3, 5, 10)


@dataclass
class Example:
    id: str
    question: str
    answerable: bool
    evidence: str | None = None
    reference: str | None = None


def load_dataset(path: Path = config.EVAL_DIR / "dataset.jsonl") -> list[Example]:
    with path.open(encoding="utf-8") as f:
        return [Example(**json.loads(line)) for line in f if line.strip()]


def normalize(text: str) -> str:
    text = text.replace("’", "'").replace("“", '"').replace("”", '"')
    text = re.sub(r"[`*]", "", text.lower())
    return re.sub(r"\s+", " ", text).strip()


def is_relevant(chunk: Chunk, evidence: str) -> bool:
    return normalize(evidence) in normalize(chunk.text)


def validate_dataset(examples: list[Example], chunks: list[Chunk]) -> list[str]:
    """Return problems: answerable examples whose evidence is found in no chunk (cannot be scored)."""
    problems = []
    for ex in examples:
        if ex.answerable and not any(is_relevant(c, ex.evidence) for c in chunks):
            problems.append(f"{ex.id}: evidence not found in any chunk: {ex.evidence!r}")
    return problems


# ----------------------------------------------------------------------------- metrics

def ndcg_at_k(rels: list[int], k: int) -> float:
    dcg = sum(r / math.log2(i + 2) for i, r in enumerate(rels[:k]))
    ideal = sum(1 / math.log2(i + 2) for i in range(min(k, max(sum(rels), 1))))
    return dcg / ideal if sum(rels) else 0.0


def retrieval_metrics(index: Index, examples: list[Example], mode: str, reranker=None,
                      candidates: int = config.RERANK_CANDIDATES) -> dict:
    """Recall@k (did any relevant chunk appear in the top k), MRR@10 and nDCG@10, over answerable examples.

    With a ``reranker``, the first stage fetches ``candidates`` chunks and the reranker re-orders them, so
    recall@k for k >= candidates is capped by first-stage recall: rerankers fix ordering, not coverage."""
    answerable = [e for e in examples if e.answerable]
    sums = {f"recall@{k}": 0.0 for k in K_VALUES} | {"mrr@10": 0.0, "ndcg@10": 0.0}
    misses = []
    for ex in answerable:
        if reranker:
            first_stage = index.search(ex.question, k=candidates, mode=mode)
            hits = reranker.rerank(ex.question, first_stage, k=max(K_VALUES))
        else:
            hits = index.search(ex.question, k=max(K_VALUES), mode=mode)
        rels = [int(is_relevant(h.chunk, ex.evidence)) for h in hits]
        for k in K_VALUES:
            sums[f"recall@{k}"] += float(any(rels[:k]))
        first = next((i + 1 for i, r in enumerate(rels) if r), None)
        sums["mrr@10"] += 1 / first if first else 0.0
        sums["ndcg@10"] += ndcg_at_k(rels, 10)
        if first is None:
            misses.append(ex.id)
    n = len(answerable)
    return {**{m: v / n for m, v in sums.items()}, "n": n, "misses": misses}
