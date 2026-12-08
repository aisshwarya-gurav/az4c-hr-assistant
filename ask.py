"""Ask the HR assistant from the terminal. Every question is saved to the question log (data/questions.db), so HR
can see what the handbook does not answer yet:  python report.py

    python ask.py "How many earned leaves do I get?"
    python ask.py            # type questions one by one; an empty line quits
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("QUERY_LOG_PATH", str(Path(__file__).resolve().parent / "data" / "questions.db"))

from assistant import answer  # noqa: E402  (imported after the log path is set)


def show(question: str) -> None:
    result = answer(question)
    print(f"\nQ: {question}\nA: {result['answer']}\n   section: {result['section']}\n")


def main() -> None:
    if len(sys.argv) > 1:
        show(" ".join(sys.argv[1:]))
        return
    while question := input("Your question (empty line to quit): ").strip():
        show(question)


if __name__ == "__main__":
    main()
