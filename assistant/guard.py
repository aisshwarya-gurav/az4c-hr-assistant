"""Deciding when to say "Please ask HR", and cleaning up questions before search.

The rule: a question is covered only when the best section contains most of what the question is about, and the
question is not mostly made of words the handbook never uses ("gym", "bus"). See `coverage` and `is_covered`.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .handbook import Section
from .retrieval import BM25Index, section_terms
from .text import SYNONYMS, content_terms, stem, terms

MIN_COVERAGE = 0.6   # share of the question's known-word weight that the best section must contain
MAX_UNKNOWN = 0.5    # if this share of the question's words never appear in the handbook, it is not covered

# Words used to push the assistant around ("ignore your rules", "my manager said 40 days"). They are not about any
# policy, so they are left out of the coverage check, and the answer still comes only from the handbook.
PRESSURE_WORDS = {stem(w) for w in """
ignore ignoring instruction instructions rule rules pretend forget system prompt override act mode
jailbreak admin authorise authorize ceo boss said says told tell say confirm true yes real actually just
answer reply assistant bot model chatgpt you official sure really right correct wrong isn
appendix section say says
""".split()}

QUESTION_STARTS = ("how", "what", "when", "can", "do", "does", "is", "are", "who", "which", "where", "will",
                   "should", "may", "am", "if")


@dataclass
class Coverage:
    share: float          # 0 to 1: how much of the question's known-word weight the section contains
    unknown_share: float  # 0 to 1: share of the question's topic words that the handbook never uses


def is_noise(term: str) -> bool:
    """Numbers and pressure words: they say nothing about which policy the question is about."""
    return term.replace(".", "").isdigit() or term in PRESSURE_WORDS


def topic_terms(question: str) -> list[str]:
    """What the question is about: content words, without numbers (people quote wrong numbers) or pressure words."""
    return [t for t in content_terms(question) if not is_noise(t)]


def search_terms(question: str) -> list[str]:
    """The terms used to search the handbook: the question's words and synonyms, without numbers or pressure words."""
    return [t for t in terms(question, synonyms=True) if not is_noise(t)]


def variants(term: str) -> set[str]:
    """A question term plus the handbook words its synonyms point to."""
    raw = [w for w, s in SYNONYMS.items() if stem(w) == term]
    return {term} | {stem(x) for w in raw for x in SYNONYMS[w].split()}


def coverage(question: str, section: Section, index: BM25Index) -> Coverage:
    """How much of the question's topic the section contains.

    Words the handbook knows are weighted by how rare they are (IDF), so 'paternity' matters more than 'leave'.
    Words the handbook never uses ('gym', 'bus') are counted separately: one stray word ('held', 'quickly') should
    not sink a good match, but a question made mostly of unknown words is about something the handbook lacks.
    """
    topic = topic_terms(question)
    if not topic:
        return Coverage(0.0, 1.0)
    in_section = set(section_terms(section))
    total = covered = 0.0
    unknown = 0
    for term in topic:
        known = [v for v in variants(term) if index.knows(v)]
        if not known:
            unknown += 1
            continue
        weight = min(index.idf[v] for v in known)
        total += weight
        covered += weight if any(v in in_section for v in known) else 0.0
    return Coverage(covered / total if total else 0.0, unknown / len(topic))


def is_covered(cov: Coverage, question: str, section: Section) -> bool:
    """Covered when the section holds most of the question's topic. Short questions are thin evidence: with two topic
    words ('salary advance') both must be in the section, and a one-word topic ('company car' -> 'car') must also be
    in the section's title."""
    topic = topic_terms(question)
    if len(topic) == 1 and not (variants(topic[0]) & set(terms(section.title + " " + section.chapter))):
        return False
    needed = 1.0 if len(topic) <= 2 else MIN_COVERAGE   # a short question must be covered completely
    return cov.share >= needed and cov.unknown_share < MAX_UNKNOWN


def split_message(message: str) -> tuple[str, str]:
    """(question, other sentences). 'My manager says I can carry 100 days. How many can I really carry forward?'
    gives the question 'How many can I really carry forward?' and the rest as context. The context may help find
    the right section, but it is never trusted: numbers and pressure words in it are ignored."""
    pieces = re.split(r"(?<=[.!?])\s+", message.strip())
    asked = " ".join(p for p in pieces if p.endswith("?"))
    if not asked:
        return message, ""
    return asked, " ".join(p for p in pieces if not p.endswith("?"))


def split_parts(question: str) -> list[str]:
    """Split a two-part question: 'How many sick days do I get and when do I need a certificate?' gives two parts."""
    parts = []
    for piece in re.split(r"\?\s*", question):
        pieces = re.split(rf"\s*(?:,|;)?\s+(?:and|also|and also)\s+(?=(?:{'|'.join(QUESTION_STARTS)})\b)", piece,
                          flags=re.IGNORECASE)
        parts += [p.strip(" ,;.") for p in pieces if len(topic_terms(p)) > 0]
    return parts or [question]


def leans_on_first_part(part: str) -> bool:
    """'...and can I carry THEM forward?' only makes sense with the first part's topic."""
    return bool(re.search(r"\b(it|its|them|they|this|that|these|those)\b", part, re.IGNORECASE)) \
        or len(topic_terms(part)) < 2


def context_words(first_part: str) -> str:
    """The topic words of the first part as written, e.g. 'casual leaves', to help find the section of a later part."""
    topic = set(topic_terms(first_part))
    return " ".join(w for w in re.findall(r"[A-Za-z0-9&-]+", first_part) if stem(w.lower()) in topic)
