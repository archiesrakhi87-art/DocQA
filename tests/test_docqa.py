"""Offline tests: no network, no API key. The Claude client is replaced by a fake."""

from types import SimpleNamespace

from docqa.evaluation import Example, is_relevant, ndcg_at_k, retrieval_metrics, validate_dataset
from docqa.generate import REFUSAL_TEXT, answer_question, format_sources, parse_citations
from docqa.index import Hit, Index, reciprocal_rank_fusion, tokenize
from docqa.ingest import Chunk, chunk_document, clean_markdown
from docqa.judge import judge_answer

DOC = """# Widgets

Intro paragraph about widgets that is long enough to survive the stub filter easily.

## Colors { #colors }

Widgets come in red and blue. Use `set_color` to change the color of a widget at runtime.

```python
# a code fence with a blank line inside

widget.set_color("red")
```

## Sizes

The `max_size` option limits how large a widget may grow, measured in centimetres.
"""


def make_chunks():
    topics = {
        "a.md": ("Caching", "Use the cache_ttl setting to control how long cached responses stay valid."),
        "b.md": ("Auth", "Pass a bearer token in the Authorization header to authenticate each request."),
        "c.md": ("Retries", "Configure max_retries to retry failed requests with exponential backoff."),
        "d.md": ("Logging", "Set the log level to debug to see every request and response in the logs."),
    }
    return [Chunk(f"{doc}#0", doc, title, title, text, f"https://x/{doc}") for doc, (title, text) in topics.items()]


# ------------------------------------------------------------------ ingest

def test_clean_markdown_strips_anchor_attrs_and_includes():
    md = "# Title { #title }\n\n{* ../../docs_src/x.py *}\n\n/// tip\n\nBody text here.\n\n///\n"
    cleaned = clean_markdown(md)
    assert "#title" not in cleaned and "docs_src" not in cleaned and "///" not in cleaned
    assert "Body text here." in cleaned


def test_chunking_keeps_heading_trail_and_never_splits_code_fence():
    chunks = chunk_document("widgets.md", DOC, max_chars=120, overlap=20)
    assert {c.title for c in chunks} == {"Widgets"}
    assert any(c.heading == "Widgets > Colors" for c in chunks)
    fence_chunks = [c for c in chunks if "```" in c.text]
    assert fence_chunks and all(c.text.count("```") % 2 == 0 for c in fence_chunks)
    assert len({c.id for c in chunks}) == len(chunks)


# ------------------------------------------------------------------ retrieval

def test_tokenize_splits_identifiers_but_keeps_whole_token():
    assert tokenize("response_model") == ["response_model", "response", "model"]


def test_rrf_rewards_agreement_between_rankers():
    fused = dict(reciprocal_rank_fusion([[1, 2, 3], [3, 1, 4]]))
    assert fused[1] > fused[2] and fused[1] > fused[4]
    assert fused[3] > fused[2]


def test_index_roundtrip_and_modes(tmp_path):
    chunks = make_chunks()
    index = Index.build(chunks, "lsa")
    for mode in ("bm25", "dense", "hybrid"):
        hits = index.search("how do I retry failed requests", k=2, mode=mode)
        assert hits and [h.rank for h in hits] == list(range(1, len(hits) + 1))
    assert index.search("max_retries exponential backoff", k=1, mode="bm25")[0].chunk.doc == "c.md"

    index.save(tmp_path)
    loaded = Index.load(tmp_path)
    assert [h.chunk.id for h in loaded.search("bearer token", k=2)] == [h.chunk.id for h in index.search("bearer token", k=2)]


# ------------------------------------------------------------------ evaluation

def test_relevance_is_formatting_insensitive():
    chunk = Chunk("x#0", "x.md", "T", "H", "You can **use** `exclude_unset`\nhere.", "u")
    assert is_relevant(chunk, "you can use exclude_unset here")
    assert not is_relevant(chunk, "something else")


def test_ndcg_perfect_and_zero():
    assert ndcg_at_k([1, 0, 0], 10) == 1.0
    assert ndcg_at_k([0, 0, 0], 10) == 0.0
    assert 0 < ndcg_at_k([0, 1, 0], 10) < 1


def test_retrieval_metrics_and_dataset_validation():
    index = Index.build(make_chunks(), "lsa")
    examples = [
        Example("q1", "how do I retry failed requests", True, evidence="retry failed requests with exponential backoff"),
        Example("q2", "unrelated question", False),
    ]
    assert validate_dataset(examples, index.chunks) == []
    m = retrieval_metrics(index, examples, "bm25")
    assert m["n"] == 1 and m["recall@1"] == 1.0 and m["mrr@10"] == 1.0
    bad = [Example("q3", "x", True, evidence="text that appears nowhere")]
    assert len(validate_dataset(bad, index.chunks)) == 1


# ------------------------------------------------------------------ generation (fake Claude)

class FakeBeta:
    def __init__(self, text, stop_reason="end_turn"):
        self.text, self.stop_reason, self.calls = text, stop_reason, []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(stop_reason=self.stop_reason, model="fake-model",
                               content=[SimpleNamespace(type="text", text=self.text)],
                               usage=SimpleNamespace(input_tokens=10, output_tokens=5))


def fake_client(text, stop_reason="end_turn"):
    beta = FakeBeta(text, stop_reason)
    return SimpleNamespace(beta=SimpleNamespace(messages=beta)), beta


def hits_for_test():
    return [Hit(c, 1.0, i) for i, c in enumerate(make_chunks()[:3], start=1)]


def test_parse_citations_flags_hallucinated_ids():
    assert parse_citations("A [1]. B [3] [1]. C [7].", 3) == ([1, 3], [7])
    assert parse_citations("no citations", 3) == ([], [])


def test_answer_question_validates_citations_and_builds_prompt():
    client, beta = fake_client("Use cache_ttl [1]; also see [9].")
    ans = answer_question("how to cache?", hits_for_test(), client=client)
    assert ans.cited == [1] and ans.invalid_citations == [9] and not ans.abstained
    call = beta.calls[0]
    assert call["fallbacks"] == "default" and "temperature" not in call
    assert '<source id="1"' in call["messages"][0]["content"]
    assert ans.cited_chunks[0].doc == "a.md"


def test_answer_question_detects_abstention_and_refusal_stop():
    client, _ = fake_client(REFUSAL_TEXT)
    assert answer_question("q", hits_for_test(), client=client).abstained
    client, _ = fake_client("", stop_reason="refusal")
    refused = answer_question("q", hits_for_test(), client=client)
    assert refused.abstained and refused.text == REFUSAL_TEXT


def test_format_sources_numbers_from_one():
    out = format_sources(hits_for_test())
    assert out.index('id="1"') < out.index('id="2"') < out.index('id="3"')


def test_judge_parses_structured_verdict_and_handles_refusal():
    def judge_client(text, stop_reason="end_turn"):
        create = lambda **kw: SimpleNamespace(stop_reason=stop_reason, content=[SimpleNamespace(type="text", text=text)])
        return SimpleNamespace(messages=SimpleNamespace(create=create))

    v = judge_answer("q", "ref", "src", "ans", client=judge_client('{"correct": true, "faithful": false, "reason": "r"}'))
    assert v.correct and not v.faithful
    assert judge_answer("q", "ref", "src", "ans", client=judge_client("", "refusal")) is None


# ------------------------------------------------------------------ reranking

from docqa.rerank import ClaudeReranker, CrossEncoderReranker, parse_ranking


def test_parse_ranking_repairs_sloppy_model_output():
    assert parse_ranking('{"ranking": [3, 1, 2]}', 3) == [3, 1, 2]
    assert parse_ranking('{"ranking": [2, 2, 9, 0]}', 3) == [2, 1, 3]   # dupes/unknown dropped, missing appended
    assert parse_ranking("not json", 3) == [1, 2, 3]                     # degrades to first-stage order
    assert parse_ranking('{"ranking": []}', 2) == [1, 2]


def test_cross_encoder_reorders_by_score_and_truncates():
    class FakeModel:
        def predict(self, pairs):  # score = position of "b.md" text boosted
            return [0.1 if "bearer" not in text else 0.9 for _, text in pairs]

    hits = hits_for_test()
    out = CrossEncoderReranker(model=FakeModel()).rerank("auth", hits, k=2)
    assert [h.chunk.doc for h in out][0] == "b.md" and len(out) == 2
    assert [h.rank for h in out] == [1, 2] and out[0].score == 0.9


def test_claude_reranker_applies_validated_order_and_survives_refusal():
    def client(text, stop_reason="end_turn"):
        create = lambda **kw: SimpleNamespace(stop_reason=stop_reason, content=[SimpleNamespace(type="text", text=text)])
        return SimpleNamespace(messages=SimpleNamespace(create=create))

    hits = hits_for_test()
    out = ClaudeReranker(client=client('{"ranking": [3, 1]}')).rerank("q", hits, k=3)
    assert [h.chunk.doc for h in out] == ["c.md", "a.md", "b.md"]
    refused = ClaudeReranker(client=client("", "refusal")).rerank("q", hits, k=3)
    assert [h.chunk.doc for h in refused] == ["a.md", "b.md", "c.md"]
    assert ClaudeReranker(client=client("{}")).rerank("q", [], k=3) == []


def test_retrieval_metrics_with_reranker_changes_order():
    class Reverse:
        name = "reverse"
        def rerank(self, query, hits, k):
            return list(reversed(hits))[:k]

    index = Index.build(make_chunks(), "lsa")
    ex = [Example("q1", "how do I retry failed requests", True, evidence="retry failed requests with exponential backoff")]
    plain = retrieval_metrics(index, ex, "bm25")
    reranked = retrieval_metrics(index, ex, "bm25", reranker=Reverse(), candidates=4)
    assert plain["mrr@10"] == 1.0 and reranked["mrr@10"] < 1.0
