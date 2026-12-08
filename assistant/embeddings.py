"""Optional: embeddings for each handbook section, stored in SQLite and used together with BM25 (hybrid search).

Why: BM25 only matches words. An embedding model turns text into a vector that captures meaning, so "bill" can
land near "receipt". Each section is embedded once and stored in data/embeddings.db, keyed by the handbook's
SHA-256 hash and the model name; the next run loads the vectors instead of calling the model again, and a new
handbook (a different hash) is embedded fresh. At question time only the question is embedded.

Switched on only when EMBED_MODEL is set, for example with Ollama:
    ollama pull nomic-embed-text
    EMBED_MODEL=nomic-embed-text python ask.py
Settings: EMBED_MODEL, EMBED_BASE_URL (default: LLM_BASE_URL, else Ollama at http://localhost:11434/v1),
LLM_API_KEY (if the endpoint needs one), EMBED_STORE_PATH (default data/embeddings.db).
If the model can't be reached, embeddings switch off for the run and BM25 alone is used, so answers never fail.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sqlite3
import urllib.error
import urllib.request
from array import array
from contextlib import closing
from functools import lru_cache
from pathlib import Path

from .handbook import Section

ROOT = Path(__file__).resolve().parents[1]
BATCH = 16           # sections sent to the model per call
RRF_K = 60           # reciprocal rank fusion constant (Cormack et al., 2009)
SCHEMA = """
CREATE TABLE IF NOT EXISTS vectors (
    handbook_sha TEXT NOT NULL,   -- which handbook the vector belongs to
    model        TEXT NOT NULL,   -- which embedding model made it
    section      TEXT NOT NULL,   -- e.g. "4.2"
    vector       BLOB NOT NULL,   -- float32 values
    PRIMARY KEY (handbook_sha, model, section)
)"""

_available = True   # becomes False after the first failed call, so a dead endpoint costs one try, not thirty


def embed_model() -> str:
    return os.environ.get("EMBED_MODEL", "")


def embeddings_enabled() -> bool:
    return _available and bool(embed_model())


def store_path() -> Path:
    return Path(os.environ.get("EMBED_STORE_PATH") or ROOT / "data" / "embeddings.db")


def _post(texts: list[str]) -> list[list[float]]:
    """Call the OpenAI-compatible /embeddings endpoint (Ollama, Azure OpenAI, ...) for a batch of texts."""
    base = (os.environ.get("EMBED_BASE_URL") or os.environ.get("LLM_BASE_URL") or "http://localhost:11434/v1")
    key = os.environ.get("LLM_API_KEY", "")
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
        headers["api-key"] = key
    body = json.dumps({"model": embed_model(), "input": texts}).encode()
    request = urllib.request.Request(f"{base.rstrip('/')}/embeddings", body, headers, method="POST")
    with urllib.request.urlopen(request, timeout=60) as response:
        data = json.load(response)["data"]
    return [item["embedding"] for item in sorted(data, key=lambda item: item["index"])]


def embed(texts: list[str]) -> list[list[float]] | None:
    """Vectors for the texts, or None (and embeddings off for this run) when the model can't be reached."""
    global _available
    try:
        vectors = []
        for start in range(0, len(texts), BATCH):
            vectors += _post(texts[start:start + BATCH])
        return vectors
    except (urllib.error.URLError, TimeoutError, OSError, KeyError, ValueError, TypeError):
        _available = False
        return None


def section_text(section: Section) -> str:
    """What gets embedded for a section: its title, chapter and text."""
    return f"{section.label}. {section.chapter}.\n{section.body}"


def normalise(vector: list[float]) -> list[float]:
    """Scale to length 1, so the dot product of two vectors is their cosine similarity."""
    length = math.sqrt(sum(x * x for x in vector)) or 1.0
    return [x / length for x in vector]


class VectorStore:
    """Section vectors for one handbook: loaded from SQLite if they are there, else embedded once and saved."""

    def __init__(self, sections: list[Section], handbook_text: str, path: Path):
        self.sections = sections
        self.sha = hashlib.sha256(handbook_text.encode("utf-8")).hexdigest()
        self.path = path
        self.vectors: dict[str, list[float]] = self.load()
        if len(self.vectors) < len(sections):
            self.vectors = self.build()

    def connect(self) -> sqlite3.Connection:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.path, timeout=5)
        conn.execute(SCHEMA)
        return conn

    def load(self) -> dict[str, list[float]]:
        try:
            with closing(self.connect()) as conn:
                rows = conn.execute("SELECT section, vector FROM vectors WHERE handbook_sha = ? AND model = ?",
                                    (self.sha, embed_model())).fetchall()
        except (sqlite3.Error, OSError):
            return {}
        return {number: list(array("f", blob)) for number, blob in rows}

    def build(self) -> dict[str, list[float]]:
        raw = embed([section_text(s) for s in self.sections])
        if raw is None:
            return {}
        vectors = {s.number: normalise(v) for s, v in zip(self.sections, raw)}
        try:
            with closing(self.connect()) as conn, conn:
                conn.executemany(
                    "INSERT OR REPLACE INTO vectors (handbook_sha, model, section, vector) VALUES (?, ?, ?, ?)",
                    [(self.sha, embed_model(), n, array("f", v).tobytes()) for n, v in vectors.items()])
        except (sqlite3.Error, OSError):
            pass   # could not save: the vectors still work for this run
        return vectors

    def ranking(self, question: str) -> list[str] | None:
        """Section numbers from most to least similar to the question, or None if embeddings are unavailable."""
        if not self.vectors:
            return None
        query = embed_question(question)
        if query is None:
            return None
        scores = {n: sum(a * b for a, b in zip(query, v)) for n, v in self.vectors.items()}
        return sorted(scores, key=scores.get, reverse=True)


@lru_cache(maxsize=256)
def _embed_question(question: str, model: str) -> tuple[float, ...] | None:
    vectors = embed([question])
    return tuple(normalise(vectors[0])) if vectors else None


def embed_question(question: str) -> tuple[float, ...] | None:
    return _embed_question(question, embed_model())


def fuse(*rankings: list[str]) -> list[str]:
    """Reciprocal rank fusion: each ranking adds 1 / (60 + rank) to a section's score. Used to combine BM25 and
    embeddings without having to compare their very different score scales."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, number in enumerate(ranking):
            scores[number] = scores.get(number, 0.0) + 1.0 / (RRF_K + rank)
    return sorted(scores, key=scores.get, reverse=True)
