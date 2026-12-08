"""Turning text into search terms: lower case, simple stemming, numbers without commas, and a few synonyms.

The same `terms()` function is used for the handbook and for the question, so both sides always match the same way.
"""
from __future__ import annotations

import re

from nltk.stem.snowball import SnowballStemmer

# Words that say nothing about the topic of a question.
STOPWORDS = set("""
a an the and or but if of to in on at for from by with about as into than then so is are was were be been being am
do does did done have has had having i me my mine we our you your yours he she it its they them their this that these
there here what which who whom whose when where why how much many can could may might must shall should will would
any some all each every no not only also just very more most other such own same too up down out over under again
once per s please tell let know want need get got give one ones whether way kind long often
take taking took while still away bring like okay ok hi hello thanks thank
old new current latest previous former according now happen happens happened
""".split())

# Words that appear in almost every HR question, so they do not show whether the handbook covers it.
GENERIC = set("""
company employee employees staff handbook policy policies rule rules hr eligible entitled
day days year years month months week weeks time amount number limit maximum minimum many much
""".split())

# Everyday words mapped to the handbook's own words, so that paraphrased questions still match.
SYNONYMS = {
    "wfh": "work home", "remote": "work home", "remotely": "work home",
    "vacation": "earned leave", "pl": "earned leave", "privilege": "earned leave", "annual": "earned leave",
    "el": "earned leave", "cl": "casual leave", "sl": "sick leave", "lwp": "leave without pay",
    "leaves": "leave", "off": "leave", "holidays": "holiday",
    "ill": "sick", "illness": "sick", "unwell": "sick", "doctor": "medical",
    "resign": "resignation notice", "resigning": "resignation notice", "quit": "resignation notice",
    "quitting": "resignation notice", "serve": "notice", "break": "breach", "broke": "breach", "breaking": "breach", "violate": "breach", "comp": "compensatory",
    "phone": "mobile", "cellphone": "mobile", "computer": "laptop", "pc": "laptop", "notebook": "laptop",
    "wedding": "marriage", "married": "marriage", "marry": "marriage",
    "baby": "child birth", "father": "paternity", "dad": "paternity", "mother": "maternity",
    "pregnant": "maternity", "pregnancy": "maternity",
    "died": "death", "dies": "death", "passed": "death", "funeral": "death bereavement",
    "grandmother": "grandparent", "grandfather": "grandparent", "grandma": "grandparent", "grandpa": "grandparent",
    "da": "daily allowance", "diem": "daily allowance", "stay": "hotel",
    "petrol": "own car km", "fuel": "own car km", "mileage": "km", "kilometre": "km", "kilometer": "km",
    "bike": "two-wheeler", "scooter": "two-wheeler", "motorcycle": "two-wheeler",
    "pf": "provident fund", "f&f": "full final settlement", "fnf": "full final settlement",
    "mediclaim": "health insurance", "reimburse": "claim", "reimbursed": "claim", "reimbursement": "claim",
    "dinner": "meal", "lunch": "meal", "paid": "pay", "paycheck": "salary", "mom": "parent",
    "training": "learning training", "course": "learning course", "appraisal": "performance review",
    "id": "id card", "badge": "id card",
}


def normalise_numbers(text: str) -> str:
    """'₹1,50,000' -> ' 150000': drop the rupee sign and the commas inside numbers."""
    return re.sub(r"(?<=\d),(?=\d)", "", text.replace("₹", " "))


_snowball = SnowballStemmer("english")


def stem(word: str) -> str:
    """The Snowball (Porter 2) stem: 'leaves' and 'leave' -> 'leav', 'used' -> 'use', 'claims' -> 'claim'."""
    return _snowball.stem(word)


def words(text: str) -> list[str]:
    """Lower-case words and numbers, e.g. 'G2', '4.2', '150000', 'two-wheeler'."""
    return re.findall(r"[a-z0-9&]+(?:[.\-][a-z0-9]+)*", normalise_numbers(text.lower()))


def expand(tokens: list[str]) -> list[str]:
    """Add the handbook's words for any everyday word we know a synonym for."""
    out = []
    for tok in tokens:
        out.append(tok)
        if tok in SYNONYMS:
            out.extend(SYNONYMS[tok].split())
    return out


def terms(text: str, synonyms: bool = False) -> list[str]:
    """The search terms of a text: words without stopwords, stemmed. Set `synonyms` for questions."""
    tokens = words(text)
    if synonyms:
        tokens = expand(tokens)
    return [stem(t) for t in tokens if t not in STOPWORDS]


def content_terms(question: str) -> list[str]:
    """The terms that show what a question is about (no generic HR words), without duplicates, in order."""
    generic = {stem(g) for g in GENERIC}
    seen: list[str] = []
    for t in terms(question):
        if t not in generic and t not in seen:
            seen.append(t)
    return seen
