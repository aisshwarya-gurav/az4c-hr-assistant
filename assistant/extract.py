"""Picking the answer out of a section without a model: split the section into small units (sentences, table rows,
list items), score each unit against the question, and return the best one or two.

Because every word of the answer is copied from the handbook, this method cannot make up a number.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .handbook import Section
from .text import terms

QUANTITY_WORDS = ("how many", "how much", "how long", "how soon", "how often", "limit", "rate", "amount", "percent",
                  "%", "when", "within", "deadline", "what is the", "what's the", "sum insured", "cost")
EXAMPLE_PENALTY = 0.7     # worked examples repeat the rule with made-up people, so prefer the rule itself
OLD_POLICY_PENALTY = 0.3  # sentences that only point to the superseded policy ("replaces the 2023 policy")
NUMBER_BONUS = 1.0        # for "how many / how much" questions, prefer units that contain a number
SECOND_UNIT_RATIO = 0.6   # add a second unit only when it scores at least this share of the best one
MAX_CHARS = 780           # the answer must stay under 800 characters


@dataclass
class Unit:
    text: str
    is_example: bool = False
    is_steps: bool = False    # numbered how-to steps: their numbers are step numbers, not amounts

    @property
    def points_to_old_policy(self) -> bool:
        return "Appendix A" in self.text


def table_rows(lines: list[str]) -> list[Unit]:
    """A Markdown table as one unit per row, each cell named by its column: 'Grade: G2; Who: Senior associates; ...'."""
    cells = [[c.strip() for c in line.strip().strip("|").split("|")] for line in lines]
    header, rows = cells[0], [r for r in cells[2:] if r]
    return [Unit("; ".join(f"{h}: {v}" for h, v in zip(header, row)) + ".") for row in rows]


def sentences(paragraph: str) -> list[str]:
    """Split a paragraph into sentences (a full stop followed by a capital letter starts a new one)."""
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z])", paragraph) if s.strip()]


def split_units(body: str) -> list[Unit]:
    """A section body as answer units: table rows, bullet items, how-to steps (kept together), and sentences."""
    units: list[Unit] = []
    for block in re.split(r"\n\s*\n", body):
        lines = [ln for ln in block.splitlines() if ln.strip()]
        if not lines:
            continue
        if lines[0].startswith("|"):
            units += table_rows(lines)
        elif lines[0].startswith("- "):
            units += [Unit(ln[2:].strip()) for ln in lines]
        elif re.match(r"\d+\. ", lines[0]):
            units.append(Unit(" ".join(lines), is_steps=True))
        else:
            is_example = block.startswith("Example:")
            units += [Unit(s, is_example) for s in sentences(" ".join(lines))]
    return units


def asks_for_quantity(question: str) -> bool:
    q = question.lower()
    return any(w in q for w in QUANTITY_WORDS)


def score_unit(unit: Unit, query: set[str], idf: dict[str, float], quantity: bool) -> float:
    """How well a unit answers the question: the weight of the question words it contains, plus a number bonus."""
    unit_terms = set(terms(unit.text))
    score = sum(idf.get(t, 1.0) for t in query & unit_terms)
    if quantity and not unit.is_steps and re.search(r"\d", unit.text):
        score += NUMBER_BONUS
    if unit.is_example:
        score *= EXAMPLE_PENALTY
    if unit.points_to_old_policy:
        score *= OLD_POLICY_PENALTY
    return score


def adds_new_words(unit: Unit, best: Unit, query: set[str]) -> bool:
    """A second unit is worth adding only if it answers a part of the question the best unit does not."""
    return bool((query & set(terms(unit.text))) - set(terms(best.text)))


def best_units(section: Section, question: str, idf: dict[str, float]) -> list[str]:
    """The one or two units of the section that best answer the question, in the section's order."""
    units = split_units(section.body)
    query = set(terms(question, synonyms=True))
    quantity = asks_for_quantity(question)
    beyond_title = query - set(terms(section.title))
    names_only = not beyond_title and not quantity
    if units and (names_only or (beyond_title and not any(beyond_title & set(terms(u.text)) for u in units))):
        # the question only names the section ("What happens on Wellbeing Fridays?"): give its main rule, which
        # sections state first
        return [units[0].text]
    # best score first; on a tie the earlier unit wins, because sections state the main rule first
    scored = sorted(((score_unit(u, query, idf, quantity), i) for i, u in enumerate(units)),
                    key=lambda pair: (-pair[0], pair[1]))
    if not scored:
        return []
    best_score, best_i = scored[0]
    chosen = [best_i]
    if len(scored) > 1 and scored[1][0] >= SECOND_UNIT_RATIO * best_score > 0:
        second_i = scored[1][1]
        if adds_new_words(units[second_i], units[best_i], query):
            chosen.append(second_i)
    if quantity and not has_amount(units[best_i]) and not any(has_amount(units[i]) for i in chosen):
        # "how long / how many" needs a number: add the best unit that has one
        with_amount = [i for score, i in scored if score > 0 and has_amount(units[i])]
        if with_amount:
            chosen.append(with_amount[0])
    return [units[i].text for i in sorted(set(chosen))]


def has_amount(unit: Unit) -> bool:
    """True when a unit states a number (step numbers in how-to lists don't count)."""
    return not unit.is_steps and bool(re.search(r"\d", unit.text))


def extract_answer(section: Section, question: str, idf: dict[str, float]) -> str:
    """A short answer to the question, copied from the section, that fits the 800-character limit."""
    text = " ".join(best_units(section, question, idf)) or section.body
    return text if len(text) <= MAX_CHARS else text[: MAX_CHARS - 3].rsplit(" ", 1)[0] + "..."
