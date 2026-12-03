"""Central configuration. Everything is overridable through environment variables."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(os.environ.get("DOCQA_ROOT", Path(__file__).resolve().parents[2]))
RAW_DIR = ROOT / "data" / "raw"
INDEX_DIR = ROOT / "data" / "index"
EVAL_DIR = ROOT / "eval"

# Models. Generation and judging are separate so the (cheaper) judge can be swapped independently.
GEN_MODEL = os.environ.get("DOCQA_MODEL", "claude-opus-5-5")
JUDGE_MODEL = os.environ.get("DOCQA_JUDGE_MODEL", GEN_MODEL)
RERANK_MODEL = os.environ.get("DOCQA_RERANK_MODEL", GEN_MODEL)
RERANK_CANDIDATES = int(os.environ.get("DOCQA_RERANK_CANDIDATES", "20"))

# Dense retriever: "lsa" (offline, no downloads) or a sentence-transformers model name.
EMBEDDER = os.environ.get("DOCQA_EMBEDDER", "lsa")

# Chunking
CHUNK_MAX_CHARS = int(os.environ.get("DOCQA_CHUNK_MAX_CHARS", "1400"))
CHUNK_OVERLAP_CHARS = int(os.environ.get("DOCQA_CHUNK_OVERLAP_CHARS", "200"))

# Retrieval
TOP_K = int(os.environ.get("DOCQA_TOP_K", "5"))
RRF_K = 60  # standard Reciprocal Rank Fusion constant (Cormack et al., 2009)
