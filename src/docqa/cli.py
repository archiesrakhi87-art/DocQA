"""Command line interface: ``docqa ingest | search | ask``."""

from __future__ import annotations

import argparse

from . import config
from .generate import answer_question
from .index import MODES, Index
from .ingest import build_chunks, fetch_corpus
from .rerank import make_reranker


def retrieve(args):
    """First-stage search, optionally reranked (the reranker sees --candidates chunks, returns the top k)."""
    index = Index.load()
    reranker = make_reranker(args.rerank)
    if not reranker:
        return index.search(args.query if hasattr(args, 'query') else args.question, k=args.k, mode=args.mode)
    query = args.query if hasattr(args, 'query') else args.question
    return reranker.rerank(query, index.search(query, k=args.candidates, mode=args.mode), k=args.k)


def cmd_ingest(args) -> None:
    files = fetch_corpus()
    chunks = build_chunks()
    index = Index.build(chunks, args.embedder)
    index.save()
    print(f"{len(files)} docs -> {len(chunks)} chunks, embedder={index.embedder.name}, saved to {config.INDEX_DIR}")


def cmd_search(args) -> None:
    for hit in retrieve(args):
        print(f"{hit.rank}. [{hit.score:.3f}] {hit.chunk.display}\n   {hit.chunk.url}")


def cmd_ask(args) -> None:
    hits = retrieve(args)
    ans = answer_question(args.question, hits)
    print(ans.text)
    if ans.invalid_citations:
        print(f"\n! hallucinated citation ids: {ans.invalid_citations}")
    print("\nSources:")
    for n in ans.cited:
        c = ans.hits[n - 1].chunk
        print(f"  [{n}] {c.display}\n      {c.url}")


def main() -> None:
    p = argparse.ArgumentParser(prog="docqa")
    sub = p.add_subparsers(required=True)

    s = sub.add_parser("ingest", help="download docs, chunk them, build the index")
    s.add_argument("--embedder", default=config.EMBEDDER, help='"lsa" (offline) or a sentence-transformers model')
    s.set_defaults(func=cmd_ingest)

    for name, fn in (("search", cmd_search), ("ask", cmd_ask)):
        s = sub.add_parser(name)
        s.add_argument("query" if name == "search" else "question")
        s.add_argument("-k", type=int, default=config.TOP_K)
        s.add_argument("--mode", choices=MODES, default="hybrid")
        s.add_argument("--rerank", help="'claude' or 'cross-encoder[:model]'")
        s.add_argument("--candidates", type=int, default=config.RERANK_CANDIDATES)
        s.set_defaults(func=fn)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
