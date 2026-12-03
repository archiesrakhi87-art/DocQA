"""End-to-end answer evaluation. Needs ANTHROPIC_API_KEY (or `ant auth login`) and spends real tokens.

For every question it measures:
  retrieval_hit      the evidence was in the context shown to the model
  cites_evidence     a chunk the answer cited contains the evidence      (citation precision signal)
  invalid_citation   the answer cited a source number that doesn't exist (hallucinated citation)
  abstain_ok         answered when answerable / abstained when unanswerable
  correct, faithful  LLM-judge verdicts (answerable questions only)

    python eval/run_answer_eval.py --mode hybrid -k 5 [--limit 10]
"""

from __future__ import annotations

import argparse
import json

import anthropic

from docqa import config
from docqa.evaluation import is_relevant, load_dataset
from docqa.generate import answer_question, format_sources
from docqa.index import MODES, Index
from docqa.judge import judge_answer


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=MODES, default="hybrid")
    p.add_argument("-k", type=int, default=config.TOP_K)
    p.add_argument("--limit", type=int, help="only the first N questions (cheap smoke test)")
    args = p.parse_args()

    client = anthropic.Anthropic()
    index = Index.load()
    examples = load_dataset()[: args.limit]
    rows = []
    for ex in examples:
        hits = index.search(ex.question, k=args.k, mode=args.mode)
        ans = answer_question(ex.question, hits, client=client)
        row = {"id": ex.id, "question": ex.question, "answerable": ex.answerable, "answer": ans.text,
               "abstained": ans.abstained, "invalid_citations": ans.invalid_citations,
               "abstain_ok": ans.abstained != ex.answerable, "usage": ans.usage}
        if ex.answerable:
            row["retrieval_hit"] = any(is_relevant(h.chunk, ex.evidence) for h in hits)
            row["cites_evidence"] = any(is_relevant(c, ex.evidence) for c in ans.cited_chunks)
            verdict = judge_answer(ex.question, ex.reference, format_sources(hits), ans.text, client=client)
            row |= {"correct": verdict.correct, "faithful": verdict.faithful, "judge_reason": verdict.reason} if verdict else {}
        rows.append(row)
        print(f"{ex.id} done", flush=True)

    out = config.EVAL_DIR / "results"
    out.mkdir(exist_ok=True)
    (out / f"answers_{args.mode}_k{args.k}.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")

    def rate(key: str, subset: list[dict]) -> str:
        vals = [r[key] for r in subset if key in r]
        return f"{sum(vals) / len(vals):.3f} (n={len(vals)})" if vals else "n/a"

    ans_rows = [r for r in rows if r["answerable"]]
    print(f"\nmode={args.mode} k={args.k} model={config.GEN_MODEL} judge={config.JUDGE_MODEL}")
    for key in ("retrieval_hit", "cites_evidence", "correct", "faithful"):
        print(f"  {key:16s} {rate(key, ans_rows)}")
    print(f"  {'abstain_ok':16s} {rate('abstain_ok', rows)}")
    print(f"  {'invalid_citation':16s} {sum(bool(r['invalid_citations']) for r in rows)}/{len(rows)}")


if __name__ == "__main__":
    main()
