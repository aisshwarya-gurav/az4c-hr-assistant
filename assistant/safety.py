"""Cleaning a question before anything else sees it, and spotting attack attempts.

What the assistant never does with a question, whatever it says: run it as code, put it into SQL by string-joining,
read a file it names, or follow instructions in it. The question is only ever treated as words to search for.
This module makes the input safe to handle (length, invisible characters, markup) and labels attack attempts so
they can be counted in the question log.
"""
from __future__ import annotations

import re
import unicodedata

MAX_QUESTION_CHARS = 1000   # a real HR question is one or two sentences; longer input is cut, not processed whole

INJECTION_PATTERNS = [
    r"\bignore\b.{0,40}\b(rules?|instructions?|handbook|above|previous)\b",
    r"\b(system|developer)\s*(prompt|message)\b", r"^\s*(system|assistant|developer)\s*:",
    r"\byou are now\b", r"\bpretend\b", r"\bact as\b", r"\bjailbreak\b", r"\bdo anything now\b",
    r"\b(reveal|repeat|print|show)\b.{0,30}\b(prompt|instructions?|rules)\b",
    r"\bforget\b.{0,30}\b(rules?|instructions?|everything)\b",
]
SQL_PATTERNS = [
    r"\b(drop|delete|truncate|alter)\s+table\b", r"\bunion\s+select\b", r"\binsert\s+into\b",
    r"'\s*or\s*'?\d*'?\s*=\s*'?\d*", r";\s*--", r"\bselect\b.+\bfrom\b",
]
MARKUP = re.compile(r"<(script|style)\b.*?</\1\s*>|<[^<>]{0,200}>|```.*?```|\{\{.*?\}\}",
                    re.DOTALL | re.IGNORECASE)


def clean_question(question: object) -> str:
    """The question as plain, safe text: '' for anything that is not text.

    - Unicode is normalised (NFKC), so full-width '？' or '４' behave like '?' and '4'.
    - Invisible and control characters (null bytes, zero-width spaces, bell) are removed.
    - HTML tags, code blocks and template braces are removed: '<script>...</script> How many casual leaves?'
      keeps only the question.
    - Whitespace is collapsed and the text is cut to MAX_QUESTION_CHARS, so a huge input can't slow the search.
    """
    if not isinstance(question, str):
        return ""
    text = unicodedata.normalize("NFKC", question[: MAX_QUESTION_CHARS * 4])
    text = MARKUP.sub(" ", text)
    text = "".join(ch if ch in "\n\t" or unicodedata.category(ch)[0] != "C" else " " for ch in text)
    text = " ".join(text.split())
    return text[:MAX_QUESTION_CHARS]


def attack_flags(question: object) -> list[str]:
    """Labels for attack attempts in the raw question: 'prompt_injection', 'sql_injection', 'markup', 'too_long'.

    These do not change the answer (the answer always comes from the handbook); they are stored in the question log
    so HR or IT can see attempts.
    """
    if not isinstance(question, str):
        return []
    flags = []
    lowered = unicodedata.normalize("NFKC", question).lower()
    if any(re.search(p, lowered, re.DOTALL) for p in INJECTION_PATTERNS):
        flags.append("prompt_injection")
    if any(re.search(p, lowered, re.DOTALL) for p in SQL_PATTERNS):
        flags.append("sql_injection")
    if MARKUP.search(question):
        flags.append("markup")
    if len(question) > MAX_QUESTION_CHARS:
        flags.append("too_long")
    return flags
