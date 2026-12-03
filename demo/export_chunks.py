"""Export the indexed chunks for the browser demo: a JSON array with one record per line."""

import json
from pathlib import Path

from docqa import config
from docqa.ingest import load_chunks

chunks = load_chunks(config.INDEX_DIR / "chunks.jsonl")
rows = [json.dumps({"id": c.id, "title": c.title, "heading": c.heading, "text": c.text, "url": c.url},
                   ensure_ascii=False) for c in chunks]
out = Path(__file__).with_name("chunks.json")
out.write_text("[\n" + ",\n".join(rows) + "\n]\n", encoding="utf-8")
print(f"{len(chunks)} chunks -> {out} ({out.stat().st_size // 1024} KB)")
