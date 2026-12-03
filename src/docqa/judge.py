"""LLM-as-judge for answer quality. Uses structured output so the verdict is always valid JSON."""

from __future__ import annotations

import json
from dataclasses import dataclass

import anthropic

from . import config

JUDGE_SYSTEM = """You are a strict grader for a documentation question-answering system.
You are given a question, a reference answer, the numbered sources the system saw, and the system's answer.

Grade two things independently:
- correct: does the answer agree with the reference answer on the substance? Extra correct detail is fine; a contradiction or a missing key fact is not.
- faithful: is every factual claim in the answer supported by the provided sources? Claims that rely on outside knowledge count as unfaithful, even if true.

Be strict and brief. Judge only what is on the page."""

VERDICT_SCHEMA = {
    "type": "object",
    "properties": {
        "correct": {"type": "boolean"},
        "faithful": {"type": "boolean"},
        "reason": {"type": "string"},
    },
    "required": ["correct", "faithful", "reason"],
    "additionalProperties": False,
}


@dataclass
class Verdict:
    correct: bool
    faithful: bool
    reason: str


def judge_answer(question: str, reference: str, sources: str, answer: str,
                 client: anthropic.Anthropic | None = None, model: str = config.JUDGE_MODEL) -> Verdict | None:
    """Returns None if the judge declined to grade (refusal) or produced no text."""
    client = client or anthropic.Anthropic()
    prompt = (f"<question>{question}</question>\n<reference_answer>{reference}</reference_answer>\n"
              f"<sources>\n{sources}\n</sources>\n<system_answer>{answer}</system_answer>")
    response = client.messages.create(
        model=model,
        max_tokens=1000,
        system=JUDGE_SYSTEM,
        messages=[{"role": "user", "content": prompt}],
        output_config={"effort": "low", "format": {"type": "json_schema", "schema": VERDICT_SCHEMA}},
    )
    if response.stop_reason == "refusal":
        return None
    text = next((b.text for b in response.content if b.type == "text"), None)
    if text is None:
        return None
    return Verdict(**json.loads(text))
