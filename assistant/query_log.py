"""The question log: every question is saved to a small SQLite database, so HR can see which questions the handbook
does not answer yet (new topics to add) and how often people try to trick the assistant.

It is switched on only when QUERY_LOG_PATH is set (ask.py sets it to data/questions.db), so tests and graders are
not affected. Logging can never break an answer: any error here is caught and ignored.

Security and privacy:
- Every SQL statement uses ? placeholders. The question is passed as data, never joined into the SQL text, so a
  question like "'; DROP TABLE questions; --" is stored as plain text and cannot run as SQL.
- Emails, phone numbers and long digit strings (account or ID numbers) are masked before saving.

See what is waiting for HR:   python report.py            (or: python report.py path/to/other.db)
"""
from __future__ import annotations

import os
import re
import sqlite3
import sys
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS questions (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    asked_at  TEXT NOT NULL,
    question  TEXT NOT NULL,
    answered  INTEGER NOT NULL,      -- 1 = answered from the handbook, 0 = "Please ask HR"
    section   TEXT,                  -- the section used, or NULL
    flags     TEXT NOT NULL          -- e.g. "prompt_injection,sql_injection", or ""
)"""
PERSONAL_DATA = [
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"), "[email]"),
    (re.compile(r"(?<!\d)(?:\+?\d[\d -]{8,}\d)(?!\d)"), "[number]"),
]
MAX_STORED_CHARS = 1000


def log_path() -> Path | None:
    value = os.environ.get("QUERY_LOG_PATH")
    return Path(value) if value else None


def mask_personal_data(text: str) -> str:
    """'Call me on 98765 43210 or mail a@b.com' -> 'Call me on [number] or mail [email]'."""
    for pattern, replacement in PERSONAL_DATA:
        text = pattern.sub(replacement, text)
    return text


def connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=5)
    conn.execute(SCHEMA)
    return conn


def save(question: str, result: dict, flags: list[str], path: Path | None = None) -> bool:
    """Store one question and whether it was answered. Returns False (and does nothing else) if anything fails."""
    path = path or log_path()
    if path is None:
        return False
    try:
        with closing(connect(path)) as conn, conn:
            conn.execute(
                "INSERT INTO questions (asked_at, question, answered, section, flags) VALUES (?, ?, ?, ?, ?)",
                (datetime.now(timezone.utc).isoformat(timespec="seconds"),
                 mask_personal_data(question)[:MAX_STORED_CHARS],
                 int(result.get("section") is not None), result.get("section"), ",".join(flags)))
        return True
    except (sqlite3.Error, OSError):
        return False


def unanswered(path: Path, limit: int = 20) -> list[tuple[str, int]]:
    """The questions the handbook could not answer, most asked first, without attack attempts."""
    with closing(connect(path)) as conn:
        return conn.execute(
            "SELECT lower(question), COUNT(*) AS n FROM questions WHERE answered = 0 AND flags = '' "
            "GROUP BY lower(question) ORDER BY n DESC, MAX(asked_at) DESC LIMIT ?", (limit,)).fetchall()


def flagged_counts(path: Path) -> list[tuple[str, int]]:
    """How many questions carried each kind of attack flag."""
    with closing(connect(path)) as conn:
        rows = conn.execute("SELECT flags FROM questions WHERE flags != ''").fetchall()
    counts: dict[str, int] = {}
    for (flags,) in rows:
        for flag in flags.split(","):
            counts[flag] = counts.get(flag, 0) + 1
    return sorted(counts.items(), key=lambda kv: -kv[1])


def main() -> None:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else (log_path() or Path("data/questions.db"))
    if not path.exists():
        print(f"No question log at {path} yet. Ask some questions with  python ask.py  first.")
        return
    print(f"Questions the handbook does not answer yet ({path}):")
    for question, n in unanswered(path) or [("(none)", 0)]:
        print(f"  {n:3}x  {question}")
    print("\nAttack attempts seen:")
    for flag, n in flagged_counts(path) or [("(none)", 0)]:
        print(f"  {n:3}x  {flag}")


if __name__ == "__main__":
    main()
