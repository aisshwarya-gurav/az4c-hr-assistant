"""Finding the right section with BM25 keyword search.

BM25 scores a section higher when it contains the question's words, gives rare words (like "paternity") more weight
than common ones (like "leave"), and stops rewarding a word after it appears a few times. RESEARCH.md compares it with
TF-IDF vectors and dense (LSA) vectors on my own question set.
"""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

from .handbook import Section
from .text import terms

TITLE_WEIGHT = 3   # a word in the section title counts as much as three words in the body


def section_terms(section: Section) -> list[str]:
    """The search terms of a section: its title (weighted), its chapter title and its body."""
    return terms(section.title) * TITLE_WEIGHT + terms(section.chapter) + terms(section.body)


@dataclass
class Hit:
    section: Section
    score: float


class BM25Index:
    """A BM25 index over handbook sections. Build it once, then call `search` for each question."""

    def __init__(self, sections: list[Section], k1: float = 1.2, b: float = 0.75):
        self.sections = sections
        self.k1, self.b = k1, b
        self.docs = [Counter(section_terms(s)) for s in sections]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.avg_length = sum(self.lengths) / len(self.lengths)
        doc_freq = Counter(t for d in self.docs for t in d)
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - df + 0.5) / (df + 0.5)) for t, df in doc_freq.items()}

    def knows(self, term: str) -> bool:
        """True if the term appears anywhere in the (current) handbook."""
        return term in self.idf

    def score(self, query_terms: list[str], i: int) -> float:
        """BM25 score of section i for the query terms."""
        doc, norm = self.docs[i], self.k1 * (1 - self.b + self.b * self.lengths[i] / self.avg_length)
        total = 0.0
        for t in query_terms:
            if t in doc:
                total += self.idf[t] * doc[t] * (self.k1 + 1) / (doc[t] + norm)
        return total

    def search(self, query_terms: list[str], k: int = 3) -> list[Hit]:
        """The k best sections for the query terms, best first."""
        hits = [Hit(s, self.score(query_terms, i)) for i, s in enumerate(self.sections)]
        hits.sort(key=lambda h: h.score, reverse=True)
        return hits[:k]
