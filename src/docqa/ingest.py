"""Fetch the corpus (FastAPI documentation) and split it into heading-aware chunks."""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path

from . import config

RAW_BASE = "https://raw.githubusercontent.com/fastapi/fastapi/master/docs/en/docs/"
SITE_BASE = "https://fastapi.tiangolo.com/"

# Fixed file list: the GitHub tree API is not always reachable, raw file URLs are.
DOC_PATHS = [
    "tutorial/first-steps.md", "tutorial/path-params.md", "tutorial/query-params.md",
    "tutorial/body.md", "tutorial/query-params-str-validations.md",
    "tutorial/path-params-numeric-validations.md", "tutorial/body-multiple-params.md",
    "tutorial/body-fields.md", "tutorial/body-nested-models.md", "tutorial/extra-data-types.md",
    "tutorial/cookie-params.md", "tutorial/header-params.md", "tutorial/response-model.md",
    "tutorial/extra-models.md", "tutorial/response-status-code.md", "tutorial/request-forms.md",
    "tutorial/request-files.md", "tutorial/handling-errors.md",
    "tutorial/path-operation-configuration.md", "tutorial/dependencies/index.md",
    "tutorial/dependencies/classes-as-dependencies.md", "tutorial/dependencies/sub-dependencies.md",
    "tutorial/dependencies/dependencies-in-path-operation-decorators.md",
    "tutorial/dependencies/global-dependencies.md", "tutorial/dependencies/dependencies-with-yield.md",
    "tutorial/security/index.md", "tutorial/security/first-steps.md",
    "tutorial/security/get-current-user.md", "tutorial/security/simple-oauth2.md",
    "tutorial/security/oauth2-jwt.md", "tutorial/middleware.md", "tutorial/cors.md",
    "tutorial/sql-databases.md", "tutorial/background-tasks.md", "tutorial/testing.md",
    "tutorial/debugging.md", "tutorial/bigger-applications.md", "tutorial/static-files.md",
    "tutorial/metadata.md", "tutorial/encoder.md", "tutorial/body-updates.md",
    "tutorial/schema-extra-example.md",
    "advanced/custom-response.md", "advanced/websockets.md", "advanced/events.md",
    "advanced/middleware.md", "advanced/testing-dependencies.md", "advanced/settings.md",
    "advanced/response-cookies.md", "advanced/response-headers.md", "advanced/path-operation-advanced-configuration.md",
    "advanced/additional-responses.md", "advanced/sub-applications.md", "advanced/behind-a-proxy.md",
    "deployment/docker.md", "deployment/https.md", "deployment/concepts.md", "deployment/manually.md",
    "async.md", "features.md", "python-types.md",
]


@dataclass
class Chunk:
    id: str          # "<doc path>#<n>"
    doc: str         # doc path relative to docs root, e.g. "tutorial/body.md"
    title: str       # document title (first H1)
    heading: str     # heading trail, e.g. "Request Body > Declare it as a parameter"
    text: str
    url: str

    @property
    def display(self) -> str:
        return f"{self.title} / {self.heading}" if self.heading else self.title


# --------------------------------------------------------------------------- fetching

def fetch_corpus(raw_dir: Path = config.RAW_DIR, paths: list[str] | None = None) -> list[Path]:
    """Download docs not already cached. Missing files (404) are skipped, not fatal."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    for rel in paths or DOC_PATHS:
        dest = raw_dir / rel
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            try:
                with urllib.request.urlopen(RAW_BASE + rel, timeout=30) as resp:
                    dest.write_bytes(resp.read())
            except urllib.error.URLError as exc:
                print(f"  skip {rel}: {exc}")
                continue
        saved.append(dest)
    return saved


# --------------------------------------------------------------------------- cleaning

_INCLUDE = re.compile(r"^\{\*.*\*\}\s*$")            # {* ../../docs_src/x.py hl[1] *} code-include macros
_ADMONITION = re.compile(r"^(////|///)\s*(\w+)?.*$")  # "/// tip" and "////" fences
_ATTR = re.compile(r"\s*\{\s*[#.][^}]*\}\s*$")        # trailing { #anchor } / {.class}


def clean_markdown(md: str) -> str:
    md = re.sub(r"^---\n.*?\n---\n", "", md, flags=re.S)  # front matter
    out = []
    for line in md.splitlines():
        if _INCLUDE.match(line) or _ADMONITION.match(line.strip()):
            continue
        out.append(_ATTR.sub("", line))
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip()


# --------------------------------------------------------------------------- chunking

def _sections(md: str) -> list[tuple[str, str]]:
    """Split on ATX headings (outside code fences) into (heading trail, body)."""
    trail: list[str] = []
    sections: list[tuple[str, list[str]]] = [("", [])]
    in_fence = False
    for line in md.splitlines():
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
        m = None if in_fence else re.match(r"^(#{1,4})\s+(.*\S)\s*$", line)
        if m:
            level = len(m.group(1))
            trail = trail[: level - 1] + [m.group(2)]
            sections.append((" > ".join(trail), []))
        else:
            sections[-1][1].append(line)
    return [(h, "\n".join(body).strip()) for h, body in sections if "\n".join(body).strip()]


def _split_long(text: str, max_chars: int, overlap: int) -> list[str]:
    """Pack paragraphs (never splitting a code fence) into windows of <= max_chars with overlap."""
    blocks: list[str] = []
    buf: list[str] = []
    in_fence = False
    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
        buf.append(line)
        if not in_fence and not line.strip():
            blocks.append("\n".join(buf).strip())
            buf = []
    if buf:
        blocks.append("\n".join(buf).strip())
    blocks = [b for b in blocks if b]

    chunks: list[str] = []
    cur = ""
    for block in blocks:
        if cur and len(cur) + len(block) + 2 > max_chars:
            chunks.append(cur)
            tail = cur[-overlap:] if overlap else ""
            cur = (tail[tail.find(" ") + 1:] + "\n\n" if tail else "") + block
        else:
            cur = f"{cur}\n\n{block}" if cur else block
    if cur:
        chunks.append(cur)
    return chunks


def chunk_document(doc: str, markdown: str, max_chars: int = config.CHUNK_MAX_CHARS,
                   overlap: int = config.CHUNK_OVERLAP_CHARS) -> list[Chunk]:
    md = clean_markdown(markdown)
    title_match = re.search(r"^#\s+(.*\S)", md, flags=re.M)
    title = title_match.group(1) if title_match else Path(doc).stem.replace("-", " ").title()
    slug = doc.removesuffix("/index.md").removesuffix(".md")
    url = f"{SITE_BASE}{slug}/"

    chunks: list[Chunk] = []
    for heading, body in _sections(md):
        for piece in _split_long(body, max_chars, overlap):
            if len(piece) < 40:  # drop stubs ("Check it:" etc.)
                continue
            chunks.append(Chunk(id=f"{doc}#{len(chunks)}", doc=doc, title=title,
                                heading=heading, text=piece, url=url))
    return chunks


def build_chunks(raw_dir: Path = config.RAW_DIR) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(raw_dir.rglob("*.md")):
        rel = path.relative_to(raw_dir).as_posix()
        chunks.extend(chunk_document(rel, path.read_text(encoding="utf-8")))
    return chunks


def save_chunks(chunks: list[Chunk], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")


def load_chunks(path: Path) -> list[Chunk]:
    with path.open(encoding="utf-8") as f:
        return [Chunk(**json.loads(line)) for line in f]
