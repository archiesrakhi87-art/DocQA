"""Hybrid retrieval index: BM25 (lexical) + dense embeddings (semantic), fused with RRF."""

from __future__ import annotations

import json
import pickle
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from . import config
from .embeddings import make_embedder
from .ingest import Chunk, load_chunks, save_chunks

MODES = ("bm25", "dense", "hybrid")
_TOKEN = re.compile(r"[A-Za-z0-9_]+")


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens. Identifiers like ``response_model`` also emit their parts
    (``response``, ``model``), so both the exact name and loose queries match."""
    tokens: list[str] = []
    for tok in _TOKEN.findall(text.lower()):
        tokens.append(tok)
        if "_" in tok:
            tokens.extend(p for p in tok.split("_") if p)
    return tokens


def retrieval_text(chunk: Chunk) -> str:
    """What gets indexed: the chunk plus its title/heading trail, which carries a lot of signal."""
    return f"{chunk.title} | {chunk.heading}\n{chunk.text}"


@dataclass
class Hit:
    chunk: Chunk
    score: float
    rank: int  # 1-based


def reciprocal_rank_fusion(rankings: list[list[int]], k: int = config.RRF_K) -> list[tuple[int, float]]:
    """Fuse ranked lists of doc indices: score(d) = sum over lists of 1 / (k + rank)."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking, start=1):
            scores[doc] = scores.get(doc, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)


class Index:
    def __init__(self, chunks: list[Chunk], embedder, matrix: np.ndarray):
        self.chunks = chunks
        self.embedder = embedder
        self.matrix = matrix
        self._bm25 = BM25Okapi([tokenize(retrieval_text(c)) for c in chunks])

    # ------------------------------------------------------------------ build / persist
    @classmethod
    def build(cls, chunks: list[Chunk], embedder_name: str = config.EMBEDDER) -> "Index":
        embedder = make_embedder(embedder_name)
        texts = [retrieval_text(c) for c in chunks]
        embedder.fit(texts)
        return cls(chunks, embedder, embedder.encode(texts))

    def save(self, directory: Path = config.INDEX_DIR) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        save_chunks(self.chunks, directory / "chunks.jsonl")
        np.save(directory / "matrix.npy", self.matrix)
        (directory / "meta.json").write_text(json.dumps({"embedder": self.embedder.name}))
        if self.embedder.name == "lsa":  # fitted state must be persisted; pretrained models reload by name
            with (directory / "embedder.pkl").open("wb") as f:
                pickle.dump(self.embedder, f)

    @classmethod
    def load(cls, directory: Path = config.INDEX_DIR) -> "Index":
        # NOTE: embedder.pkl is pickled; only load indexes you built yourself.
        meta = json.loads((directory / "meta.json").read_text())
        if meta["embedder"] == "lsa":
            with (directory / "embedder.pkl").open("rb") as f:
                embedder = pickle.load(f)
        else:
            embedder = make_embedder(meta["embedder"])
        return cls(load_chunks(directory / "chunks.jsonl"), embedder, np.load(directory / "matrix.npy"))

    # ------------------------------------------------------------------ search
    def _rank_bm25(self, query: str, n: int) -> list[int]:
        scores = self._bm25.get_scores(tokenize(query))
        return [int(i) for i in np.argsort(-scores)[:n] if scores[i] > 0]

    def _rank_dense(self, query: str, n: int) -> list[int]:
        scores = self.matrix @ self.embedder.encode([query], is_query=True)[0]
        return [int(i) for i in np.argsort(-scores)[:n]]

    def search(self, query: str, k: int = config.TOP_K, mode: str = "hybrid",
               candidates: int = 50) -> list[Hit]:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if mode == "bm25":
            scores = self._bm25.get_scores(tokenize(query))
            scored = [(i, float(scores[i])) for i in self._rank_bm25(query, k)]
        elif mode == "dense":
            sims = self.matrix @ self.embedder.encode([query], is_query=True)[0]
            scored = [(int(i), float(sims[i])) for i in np.argsort(-sims)[:k]]
        else:
            fused = reciprocal_rank_fusion([self._rank_bm25(query, candidates),
                                            self._rank_dense(query, candidates)])
            scored = fused[:k]
        return [Hit(self.chunks[i], s, r) for r, (i, s) in enumerate(scored, start=1)]
