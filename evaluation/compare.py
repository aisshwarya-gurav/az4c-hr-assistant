"""Compare chunking and retrieval methods on my own questions: is the right section ranked first (top-1) or in the
top 3? Only questions the handbook covers are used; the "ask HR" decision is measured in evaluate.py.

    python -m evaluation.compare
    EMBED_MODEL=nomic-embed-text python -m evaluation.compare     # also a real embedding model (Ollama running)
"""
from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from assistant.embeddings import VectorStore, embed_model, embeddings_enabled
from assistant.guard import search_terms, split_message, split_parts
from assistant.handbook import Section, current_sections
from assistant.retrieval import BM25Index, section_terms
from assistant.text import terms
from evaluation.questions import blind_questions, dev_questions, holdout_questions, load_generator

WINDOW, OVERLAP = 120, 30   # fixed-size chunks: 120 words, 30 words shared with the next chunk


def fixed_size_chunks(sections: list[Section]) -> list[Section]:
    """The whole handbook cut into 120-word windows. Each window is labelled with the section it starts in, which
    is the best a fixed-size chunker can do when it has to name a section."""
    words_with_section = [(w, s) for s in sections for w in f"{s.title} {s.body}".split()]
    chunks = []
    for start in range(0, len(words_with_section), WINDOW - OVERLAP):
        window = words_with_section[start:start + WINDOW]
        first = window[0][1]
        chunks.append(Section(first.number, first.title, first.chapter, " ".join(w for w, _ in window)))
    return chunks


class VectorRetriever:
    """TF-IDF vectors, optionally reduced to dense 'LSA' vectors (a simple stand-in for embeddings)."""

    def __init__(self, sections: list[Section], dense: bool):
        self.sections = sections
        self.vectorizer = TfidfVectorizer(analyzer=lambda text: terms(text, synonyms=True))
        matrix = self.vectorizer.fit_transform([" ".join(section_terms(s)) for s in sections])
        self.svd = TruncatedSVD(n_components=min(100, len(sections) - 1), random_state=0) if dense else None
        self.matrix = self.svd.fit_transform(matrix) if dense else matrix.toarray()
        self.matrix = self.matrix / (np.linalg.norm(self.matrix, axis=1, keepdims=True) + 1e-9)

    def ranking(self, question: str) -> list[str]:
        vec = self.vectorizer.transform([question])
        vec = self.svd.transform(vec) if self.svd else vec.toarray()
        vec = vec / (np.linalg.norm(vec) + 1e-9)
        order = np.argsort(-(self.matrix @ vec.ravel()))
        return dedupe([self.sections[i].number for i in order])


def dedupe(numbers: list[str]) -> list[str]:
    return list(dict.fromkeys(numbers))


def bm25_ranking(index: BM25Index, question: str) -> list[str]:
    return dedupe([h.section.number for h in index.search(search_terms(question), k=len(index.sections))])


def hybrid_ranking(rankings: list[list[str]], k: int = 60) -> list[str]:
    """Reciprocal rank fusion: add 1/(k + rank) from each method and sort."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, number in enumerate(ranking):
            scores[number] = scores.get(number, 0.0) + 1 / (k + rank)
    return sorted(scores, key=scores.get, reverse=True)


def main(n_handbooks: int = 20) -> None:
    gen = load_generator()
    hits = {}
    n = 0
    with tempfile.TemporaryDirectory() as tmp:
        for i in range(1, n_handbooks + 1):
            email = f"student{i}@example.com"
            text = gen.make(email, Path(tmp) / email).read_text(encoding="utf-8")
            sections = current_sections(text)
            store = VectorStore(sections, text, Path(tmp) / "embeddings.db") if embeddings_enabled() else None
            bm25, bm25_fixed = BM25Index(sections), BM25Index(fixed_size_chunks(sections))
            tfidf, lsa = VectorRetriever(sections, dense=False), VectorRetriever(sections, dense=True)
            v = gen.values(email)
            for item in dev_questions(v) + holdout_questions(v) + blind_questions(v):
                if item["section"] is None:
                    continue
                question = split_parts(split_message(item["question"])[0])[0]
                b, l = bm25_ranking(bm25, question), lsa.ranking(question)
                rankings = {"BM25, section chunks": b,
                            "BM25, fixed 120-word chunks": bm25_ranking(bm25_fixed, question),
                            "TF-IDF cosine": tfidf.ranking(question), "Dense LSA vectors": l,
                            "Hybrid BM25 + LSA (RRF)": hybrid_ranking([b, l])}
                by_meaning = store.ranking(question) if store else None
                if by_meaning:
                    rankings[f"Embeddings ({embed_model()})"] = by_meaning
                    rankings[f"Hybrid BM25 + {embed_model()} (RRF)"] = hybrid_ranking([b, by_meaning])
                n += 1
                for name, ranking in rankings.items():
                    top1, top3 = hits.get(name, (0, 0))
                    hits[name] = (top1 + (ranking[:1] == [item["section"]]), top3 + (item["section"] in ranking[:3]))
    print(f"{n} covered questions over {n_handbooks} handbooks\n")
    print(f"{'method':30} {'top-1':>7} {'top-3':>7}")
    for name, (top1, top3) in hits.items():
        print(f"{name:30} {100 * top1 / n:6.1f}% {100 * top3 / n:6.1f}%")


if __name__ == "__main__":
    main()
