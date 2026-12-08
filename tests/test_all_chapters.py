"""One question for each of the six chapters that my other test sets did not touch (15, 16, 20, 23, 24, 25), so
together the tests cover all 25 chapters of the handbook. They run on a handbook generated for a test email."""
from __future__ import annotations

import pytest

from assistant import answer
from evaluation.questions import load_generator

CASES = [
    ("15.1", "Can I email confidential information to my personal account?", "must not"),
    ("15.2", "Who should I report a phishing email to?", "IT desk"),
    ("16.1", "How long does HR take to respond to a grievance?", "working days"),
    ("20.2", "Can I ask for workplace adjustments for a disability?", "adjustments"),
    ("20.3", "What happens on Wellbeing Fridays?", "last Friday"),
    ("23.1", "Within how many days must I update my address on the HR portal?", "days"),
    ("23.3", "How long does HR take to issue a salary certificate?", "working days"),
    ("23.4", "Can HR give me a visa letter for a business trip?", "invitation"),
    ("24.3", "Where can I drop old phones and chargers?", "e-waste"),
    ("25.1", "Who can approve an exception to a policy?", "head of HR"),
    ("25.2", "When does HR review policy suggestions?", "January"),
    ("25.3", "What if the handbook gives me less than the law requires?", "law applies"),
]


@pytest.fixture(autouse=True)
def test_handbook(tmp_path_factory, monkeypatch):
    path = load_generator().make("test.student@example.com", tmp_path_factory.getbasetemp() / "handbook")
    monkeypatch.setenv("HANDBOOK_PATH", str(path))
    monkeypatch.setenv("ASSISTANT_USE_LLM", "0")


@pytest.mark.parametrize("section, question, fact", CASES)
def test_every_chapter_is_answered(section, question, fact):
    got = answer(question)
    assert (got["section"] or "").split()[0] == section
    assert fact.lower() in got["answer"].lower()
