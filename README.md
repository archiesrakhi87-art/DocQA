# docqa: citation-grounded RAG with a reproducible eval harness

Built by **Archna Kumari** (Chennai, India), AI automation and GenAI solutions developer.

Ask questions about the FastAPI documentation and get answers that cite the exact passages they came from.

**The point is the measurement, not the chat box.** Most RAG demos show one good answer. This project asks
whether each component earns its place: it scores keyword, dense and hybrid retrieval on a labelled question
set, checks every citation programmatically, tests that the system declines unanswerable questions, and grades
answers with an LLM judge. It also reports the result that went against expectation (hybrid search did not beat
BM25 with a weak dense model) instead of hiding it.

**What it demonstrates:** retrieval engineering (heading-aware chunking, BM25, dense, Reciprocal Rank Fusion,
reranking), grounded generation with the Claude API (structured outputs, citation validation, abstention,
prompt-injection hygiene), and evaluation design (evidence-span labels, ablations, LLM-as-judge, offline tests
with a faked model client).

```
docs (markdown) -> heading-aware chunks -> BM25 + dense index -> RRF fusion -> top-k
                                                                               |
        question -> Claude (Opus 5.5) answers only from numbered sources, cites [n] <-+
                                                |
                      citations validated (hallucinated ids flagged) -> LLM judge (correct / faithful)
```

## Try it

* **Code:** this repository (Python package in `src/docqa`, evaluation in `eval/`, tests in `tests/`).
* **Browser demo:** `demo/index.html` is a static page. Search runs in the browser with BM25 over the 735 chunks in `demo/chunks.json`, and you can open it locally (`cd demo && python -m http.server`, then visit http://localhost:8000). The Claude-written answers use Claude's in-browser API, so they work when the page runs as a Claude artifact; elsewhere the page still shows the retrieved passages.
* **Run it yourself:** see Quickstart below.

## What's in it

| Piece | File | Notes |
|---|---|---|
| Ingestion | `src/docqa/ingest.py` | Fetches 61 FastAPI doc pages, strips doc-site macros, splits on headings, never splits a code fence, keeps the heading trail as metadata |
| Retrieval | `src/docqa/index.py` | BM25, dense, and hybrid via Reciprocal Rank Fusion (k=60). Identifier-aware tokenizer (`response_model` also indexes `response`, `model`) |
| Embedders | `src/docqa/embeddings.py` | `lsa` runs offline; any `sentence-transformers` model via `DOCQA_EMBEDDER` |
| Reranking | `src/docqa/rerank.py` | Second stage over ~20 candidates: a cross-encoder (`bge-reranker-base`) or a one-call listwise Claude reranker. Model output is validated, so a sloppy ranking degrades to the first-stage order instead of failing |
| Browser demo | `demo/` | Static page: BM25 runs client-side (a test checks it matches the Python scores exactly), Claude writes the answer, the page verifies citations |
| Generation | `src/docqa/generate.py` | Grounded prompt, inline `[n]` citations, explicit abstention, prompt-injection note, citation validation |
| Judge | `src/docqa/judge.py` | Structured-output LLM judge: `correct` vs a reference answer, `faithful` to the sources |
| Eval | `src/docqa/evaluation.py`, `eval/` | Recall@k, MRR, nDCG; 36 labelled questions (32 answerable, 4 unanswerable) |
| Tests | `tests/` | 18 offline tests; Claude is replaced by a fake client |

### Evaluation design choices worth knowing

* **Relevance is labelled by evidence span, not chunk id.** A chunk is relevant if it contains the verbatim
  evidence sentence. The labels survive changes to chunk size or overlap, so you can ablate chunking without relabelling.
* **`validate_dataset` fails loudly** if a label can't be found in any chunk. This already caught a real
  chunking bug (a short but important sentence was being dropped by the stub filter).
* **Unanswerable questions** test abstention: the system should say it can't answer rather than guess.
* **Citation checks are programmatic**, not just judged: invalid citation ids, and whether a *cited* chunk really contains the evidence.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"            # add ".[dense]" for a neural embedder
docqa ingest                       # download + chunk + index (offline LSA embedder by default)
docqa search "how do I serve static files" --mode hybrid

# retrieval ablation: no API key needed
python eval/run_retrieval_eval.py

# add reranked rows to the ablation (cross-encoder needs the dense extra; claude needs credentials)
python eval/run_retrieval_eval.py --embedder BAAI/bge-small-en-v1.5 --rerank cross-encoder
docqa search "how do I serve static files" --rerank claude

# generation + judge: needs credentials (ant auth login, or export ANTHROPIC_API_KEY=...)
docqa ask "Why does the server ignore X-Forwarded headers by default?"
python eval/run_answer_eval.py --mode hybrid -k 5 --limit 5     # cheap smoke test first
pytest
```

Models are configurable: `DOCQA_MODEL` (generation, default `claude-opus-5-5`) and `DOCQA_JUDGE_MODEL`
(defaults to the generation model). Swapping the judge for a cheaper model is a one-line experiment; check
that its verdicts agree with the stronger judge before trusting it.

## Results

Retrieval, offline `lsa` embedder, 735 chunks, 32 answerable questions (`eval/results/retrieval.md`):

| retriever | recall@1 | recall@3 | recall@5 | recall@10 | mrr@10 | ndcg@10 |
|---|---|---|---|---|---|---|
| bm25 | 0.406 | 0.656 | 0.688 | 0.750 | 0.529 | 0.583 |
| dense (LSA) | 0.312 | 0.438 | 0.594 | 0.750 | 0.427 | 0.503 |
| hybrid (RRF) | 0.344 | 0.625 | 0.656 | 0.750 | 0.488 | 0.552 |

**Reading this honestly:** with the weak LSA dense model, hybrid does *not* beat BM25 here. Fusion only helps
when both rankers are reasonably good. With 32 questions, differences of a few points are within noise.

> **Not measured yet (next runs):**
> 1. `python eval/run_retrieval_eval.py --embedder BAAI/bge-small-en-v1.5 --rerank cross-encoder` (adds neural-dense, hybrid, and reranked rows).
> 2. `python eval/run_retrieval_eval.py --rerank claude` and compare it with the cross-encoder.
> 3. `python eval/run_answer_eval.py` for `bm25` / `hybrid` and report correct / faithful / abstain / invalid-citation rates.
> 4. Grow the dataset (see below) and report confidence intervals.
>
> The rerankers are implemented and unit-tested, but **not yet measured**: no neural model or API credentials
> were available where this was built. Expect reranking to lift MRR / recall@1 more than recall@10, because it
> reorders candidates and cannot add ones the first stage missed.

## Known limitations

* Dataset is small and hand-written; answerable questions have one evidence span each.
* Only the dense path with the offline embedder has been exercised in development; the sentence-transformers path is untested here.
* The browser demo runs BM25 only (no dense or reranking); it exists to show the interaction and citation checking.
* `embedder.pkl` is a pickle: only load indexes you built yourself.

## Roadmap

1. Measure the two rerankers (above) and report the nDCG@10 / MRR change and the added latency.
2. Chunk-size / overlap ablation (the evidence-span labels make this free).
3. Synthesize a larger question set with Claude, then spot-check by hand.
4. Judge calibration: hand-grade 30 answers and report judge/human agreement.
5. Deploy a small Streamlit or FastAPI demo; log latency and token cost per query.
