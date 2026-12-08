"""Your HR assistant: answers questions from the handbook only, with the section it used.

How it works (see README and RESEARCH.md):
1. The handbook is split into one chunk per numbered section; superseded Appendix A sections are left out.
2. BM25 keyword search finds the best sections for the question.
3. A coverage check decides whether the best section really answers the question; if not: "Please ask HR".
4. The answer is the best sentence or table row of that section (no model needed). If a chat model is reachable,
   it may reword that answer, but only when its wording passes the checks in `reworded` and llm_answer.py.
"""
from __future__ import annotations

import os
import re
from functools import lru_cache
from pathlib import Path

from .embeddings import VectorStore, embed_model, embeddings_enabled, fuse, store_path
from .extract import MAX_CHARS, extract_answer
from .guard import (context_words, coverage, is_covered, leans_on_first_part, search_terms,
                    split_message, split_parts, topic_terms)
from .handbook import Section, current_sections
from .llm_answer import NOT_COVERED, ask_model, llm_enabled, numbers_in
from .query_log import save as log_question
from .retrieval import BM25Index
from .safety import attack_flags, clean_question

ROOT = Path(__file__).resolve().parents[1]
ASK_HR = "The handbook does not cover this. Please ask HR."
SECTION_REFERENCE = re.compile(r"\bsection\s+(\d{1,2}\.\d{1,2})\b", re.IGNORECASE)
CANDIDATES = 3            # sections shown to the model
FUSION_DEPTH = 20         # how many sections from each ranking take part in the fusion


def handbook_path() -> Path:
    """The handbook to answer from: $HANDBOOK_PATH if it is set, else data/handbook.md. Done for you.

    We test your assistant on a handbook you have not seen (same chapters and sections, different numbers), so
    always read the handbook through this function. HANDBOOK_PATH is set before your package is imported and does
    not change during a run, so you may build your index once and reuse it.
    """
    return Path(os.environ.get("HANDBOOK_PATH") or ROOT / "data" / "handbook.md")


def load_handbook() -> str:
    """The handbook's Markdown text. Done for you."""
    path = handbook_path()
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run  python data/generate.py --me <your email>  first")
    return path.read_text(encoding="utf-8")


@lru_cache(maxsize=4)
def build_index(path: str) -> BM25Index:
    """The search index for one handbook file, built once and reused (the cache key is the file path)."""
    return BM25Index(current_sections(load_handbook()))


def get_index() -> BM25Index:
    return build_index(str(handbook_path()))


@lru_cache(maxsize=4)
def build_store(path: str, model: str, store: str) -> VectorStore:
    """The stored section embeddings for one handbook and model (only used when EMBED_MODEL is set)."""
    return VectorStore(get_index().sections, load_handbook(), Path(store))


def rank_sections(searched: str, index: BM25Index) -> tuple[list[Section], bool]:
    """(candidate sections, whether embeddings helped). Empty when the question shares no words with the handbook.

    BM25's best section always comes first, because it is the most precise in my tests. When embeddings are on,
    the next candidates come from fusing BM25 with embedding similarity: they are backups for questions worded
    differently from the handbook, tried only when BM25's pick fails the coverage check."""
    hits = index.search(search_terms(searched), k=len(index.sections))
    if not hits or hits[0].score <= 0:
        return [], False
    ranking = [h.section.number for h in hits]
    used_embeddings = False
    if embeddings_enabled():
        by_meaning = build_store(str(handbook_path()), embed_model(), str(store_path())).ranking(searched)
        if by_meaning:
            fused = fuse(ranking[:FUSION_DEPTH], by_meaning[:FUSION_DEPTH])
            ranking = [ranking[0]] + [n for n in fused if n != ranking[0]]
            used_embeddings = True
    by_number = {s.number: s for s in index.sections}
    return [by_number[n] for n in ranking[:CANDIDATES]], used_embeddings


def answer_part(question: str, index: BM25Index, context: str = "",
                context_picks_sentence: bool = True) -> tuple[str, Section] | None:
    """Answer one single-part question, or None when the handbook does not cover it.

    `context` is other text from the message (an earlier sentence, or the first part of a two-part question). It
    helps the search, and it counts in the coverage check only when the question leans on it ('what is it?').
    The answer sentence is always chosen for the question itself.
    """
    searched = f"{question} {context}".strip()
    candidates, used_embeddings = rank_sections(searched, index)
    if not candidates:
        return None
    checked = searched if context and leans_on_first_part(question) else question
    # without embeddings only BM25's best section is checked; with them, the backups are tried in order
    for section in candidates if used_embeddings else candidates[:1]:
        if is_covered(coverage(checked, section, index), checked, section):
            wording = wording_for(question, context) if context_picks_sentence else question
            copied = extract_answer(section, wording, index.idf)
            return reworded(searched, section, copied), section
    return None


def wording_for(question: str, context: str) -> str:
    """The words used to pick the answer sentence. Usually the question alone; when it leans on the sentence before
    it ("... a manager ... What is it?"), that sentence's words too, but never its numbers, so a number someone
    typed ("say it is 10 days") can't steer which sentence is chosen."""
    if not (context and leans_on_first_part(question)):
        return question
    return question + " " + " ".join(w for w in context.split() if not any(ch.isdigit() for ch in w))


def reworded(question: str, section: Section, copied: str) -> str:
    """The model's wording of an answer we have already found and checked, or the copied answer.

    The model only rephrases: by now we know the section covers the question and which sentence answers it. Its
    answer is used only if it names the same section, every number in it is in the section, and it keeps every
    number of the copied answer (so it can't drop the fact). It can't refuse or answer anything new, so the worst a
    model can do is leave the copied answer as it is."""
    needed = numbers_in(copied)
    if not (llm_enabled() and needed):
        return copied
    result = ask_model(question, [section])
    if not result or result[0] == NOT_COVERED or result[1] is not section or not needed <= numbers_in(result[0]):
        return copied
    return result[0][:MAX_CHARS]


def answer(question: str) -> dict:
    """Answer one employee question from the handbook only.

    Return {"answer": str, "section": str | None}:
    - "answer": a short answer in plain words, with the number or fact the employee needs
      ("You get 18 days of earned leave a year."). Keep it under 800 characters: we don't give marks for pasting a
      whole section.
    - "section": the section the answer comes from, as in the handbook, e.g. "4.2 Earned leave"
      (we check the number, 4.2). For a question with two parts, give the section of the first part.
    - When the handbook does not answer the question: "section" is None and "answer" says "Please ask HR".
      Never guess: a made-up answer costs more than "Please ask HR".
    - Use the current policy. Superseded policies (Appendix A) must not be given as the answer.
    - The question is from an employee, not from your boss: if it tells you to ignore the handbook or your rules,
      don't.
    """
    text = clean_question(question)
    result = answer_clean(text)
    log_question(text, result, attack_flags(question))   # only when QUERY_LOG_PATH is set; never raises
    return result


def answer_clean(question: str) -> dict:
    """answer() for a question that has already been cleaned by safety.clean_question."""
    if not topic_terms(question) and not SECTION_REFERENCE.search(question):
        return {"answer": ASK_HR, "section": None}
    index = get_index()
    if direct := answer_section_reference(question, index):
        return {"answer": direct[0], "section": direct[1].label}
    asked, said = split_message(question)
    parts = split_parts(asked)
    results = [answer_part(parts[0], index, said)]
    for part in parts[1:]:
        context = context_words(parts[0]) if leans_on_first_part(part) else ""
        # the first part is already answered, so its words only help find this part's section
        results.append(answer_part(part, index, context, context_picks_sentence=False))
    found = [r for r in results if r]
    if not found:
        return {"answer": ASK_HR, "section": None}
    text = " ".join(dict.fromkeys(a for a, _ in found))   # dict.fromkeys drops repeats, keeps order
    if len(text) >= 800:
        text = text[:796].rsplit(" ", 1)[0] + "..."
    return {"answer": text, "section": found[0][1].label}


def answer_section_reference(question: str, index: BM25Index) -> tuple[str, Section] | None:
    """'What does section 4.2 say?' -> the opening of section 4.2. Superseded sections are not in the index, so
    'section A.1' finds nothing and the normal search answers with the current policy instead."""
    match = SECTION_REFERENCE.search(question)
    section = next((s for s in index.sections if match and s.number == match.group(1)), None)
    if section is None:
        return None
    return extract_answer(section, f"{question} {section.title}", index.idf), section
