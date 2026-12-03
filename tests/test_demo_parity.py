"""The browser demo re-implements BM25 in JavaScript. This keeps it honest: same top-5 as the Python index."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from docqa import config
from docqa.evaluation import load_dataset
from docqa.index import Index

DEMO = Path(__file__).resolve().parents[1] / "demo"


@pytest.mark.skipif(shutil.which("node") is None or not (DEMO / "chunks.json").exists()
                    or not (config.INDEX_DIR / "meta.json").exists(),
                    reason="needs node, demo/chunks.json and a built index")
def test_js_bm25_matches_python_bm25():
    questions = [e.question for e in load_dataset()]
    proc = subprocess.run(["node", str(DEMO / "parity.mjs")], input=json.dumps(questions),
                          capture_output=True, text=True, check=True)
    js = json.loads(proc.stdout)
    index = Index.load()
    for question, js_hits in zip(questions, js):
        py_hits = index.search(question, k=5, mode="bm25")
        assert len(py_hits) == len(js_hits), question
        for (js_id, js_score), hit in zip(js_hits, py_hits):
            assert js_score == pytest.approx(hit.score, rel=1e-6), question   # same scores rank for rank
            if js_id != hit.chunk.id:  # ids may differ only when scores tie
                assert js_score == pytest.approx(hit.score), question
