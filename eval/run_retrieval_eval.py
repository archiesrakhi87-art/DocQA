"""Retrieval ablation: BM25 vs dense vs hybrid (RRF). No API key needed.

    python eval/run_retrieval_eval.py            # uses the saved index
    python eval/run_retrieval_eval.py --embedder BAAI/bge-small-en-v1.5   # rebuild with a neural encoder
"""

from __future__ import annotations

import argparse

from docqa import config
from docqa.evaluation import K_VALUES, load_dataset, retrieval_metrics, validate_dataset
from docqa.index import MODES, Index
from docqa.ingest import build_chunks
from docqa.rerank import make_reranker


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--embedder", help="rebuild the index in memory with this embedder instead of loading the saved one")
    p.add_argument("--rerank", help="add reranked rows: 'claude' (needs credentials) or 'cross-encoder[:model]' (needs the dense extra)")
    p.add_argument("--candidates", type=int, default=config.RERANK_CANDIDATES,
                   help="first-stage candidates handed to the reranker")
    args = p.parse_args()
    reranker = make_reranker(args.rerank)

    index = Index.build(build_chunks(), args.embedder) if args.embedder else Index.load()
    examples = load_dataset()
    problems = validate_dataset(examples, index.chunks)
    if problems:
        raise SystemExit("Dataset problems:\n" + "\n".join(problems))

    cols = [f"recall@{k}" for k in K_VALUES] + ["mrr@10", "ndcg@10"]
    lines = [f"Embedder: `{index.embedder.name}`  |  chunks: {len(index.chunks)}  |  "
             f"answerable questions: {sum(e.answerable for e in examples)}", "",
             "| retriever | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    all_misses = {}
    runs = [(mode, mode, None) for mode in MODES]
    if reranker:  # rerank the strongest first stage and the hybrid one, so the gain is attributable
        runs += [(f"bm25 + {reranker.name}", "bm25", reranker), (f"hybrid + {reranker.name}", "hybrid", reranker)]
    for label, mode, rr in runs:
        m = retrieval_metrics(index, examples, mode, reranker=rr, candidates=args.candidates)
        lines.append(f"| {label} | " + " | ".join(f"{m[c]:.3f}" for c in cols) + " |")
        all_misses[label] = m["misses"]
    lines += ["", "Questions with no relevant chunk in the top 10:"] + [f"- {k}: {v or 'none'}" for k, v in all_misses.items()]

    report = "\n".join(lines)
    print(report)
    out = config.EVAL_DIR / "results"
    out.mkdir(exist_ok=True)
    (out / "retrieval.md").write_text(report + "\n")


if __name__ == "__main__":
    main()
