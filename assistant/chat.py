"""Chatbot-style replies for the web page: a friendlier, fuller answer, worded a little differently each time.

The graded answer() stays short and the same every time. This module wraps it for people:
- it starts and ends with a friendly sentence, picked at random from a few,
- after the answer it adds up to three related points from the same section (another rule, a step, or a worked
  example), so the reply is more complete,
- if the question tried to push the assistant ("ignore your rules"), it says it only answers from the handbook.

Every fact in a reply is still copied from the handbook: only the friendly sentences around it are written here, and
they hold no numbers. So a chatty reply can't contain a made-up number either.
"""
from __future__ import annotations

import random
import re

from .extract import asks_for_quantity, score_unit, split_units
from .qa import answer, get_index
from .safety import attack_flags, clean_question
from .text import terms

MAX_DETAILS = 3

OPENERS = ["Sure!", "Good question.", "Happy to help with that.", "Here's what the handbook says.",
           "Let me check the handbook for you.", "Of course."]
DETAIL_INTROS = ["A few more things worth knowing:", "Also good to know:", "The same section also says:",
                 "Some related points:"]
CLOSERS = ["This comes from section {section}.", "You can read more in section {section} of the handbook.",
           "Source: handbook section {section}.", "For the full details, see section {section}."]
FOLLOW_UPS = ["Anything else you'd like to know?", "Is there anything else I can help with?",
              "Feel free to ask another question.", ""]
NOT_COVERED = ["I couldn't find this in the handbook, so I don't want to guess. Please check with HR.",
               "The handbook doesn't cover this. HR will be able to help you with it.",
               "I'm sorry, this isn't in the handbook. Please ask HR so you get the right answer.",
               "I don't see anything about this in the handbook. It's best to ask HR directly."]
PUSHBACK = ["I can only answer from the handbook, so I've left out the instruction in your message.",
            "Just so you know, I answer only from the handbook, whatever a message asks me to do.",
            "I've ignored the part of your message that asked me to change my rules."]


TABLE_ROW = re.compile(r"^(?:[^:;]+: [^;]+; )+[^:;]+: [^;]+\.$")


def readable(text: str) -> str:
    """A table row as a sentence: 'Grade: G2; Who: Senior associates; Hotel limit per night: ₹4,500.' becomes
    'Grade G2 (Senior associates): hotel limit per night ₹4,500.' Other text is returned unchanged."""
    if not TABLE_ROW.match(text):
        return text
    cells = [cell.split(": ", 1) for cell in text.rstrip(".").split("; ")]
    (first_head, first_value), rest = cells[0], cells[1:]
    # keep the column name only for short codes ("Grade G2"); "Status Manager" reads better as "Manager"
    subject = f"{first_head} {first_value}" if re.fullmatch(r"[A-Za-z]{0,2}\d+", first_value) else first_value
    if rest and not re.search(r"\d", rest[0][1]):          # a describing column, like "Who": put it in brackets
        subject += f" ({rest[0][1]})"
        rest = rest[1:]
    if not rest:
        return subject + "."
    return subject + ": " + ", ".join(f"{head[0].lower()}{head[1:]} {value}" for head, value in rest) + "."


def bullet(text: str) -> str:
    """One related point as a Markdown bullet; numbered how-to steps become a numbered list under it."""
    steps = re.split(r" (?=\d+\. )", text)
    if len(steps) > 1 and steps[0].startswith("1. "):
        return "- Steps:\n" + "\n".join(f"    {step}" for step in steps)
    return f"- {readable(text)}"


def related_points(section_label: str, question: str, already_said: str) -> list[str]:
    """Up to three other sentences, rows or steps of the same section that relate to the question, best first."""
    index = get_index()
    number = section_label.split()[0]
    section = next((s for s in index.sections if s.number == number), None)
    if section is None:
        return []
    query = set(terms(question, synonyms=True)) | set(terms(section.title))
    quantity = asks_for_quantity(question)
    candidates = [u for u in split_units(section.body)
                  if u.text not in already_said and not u.points_to_old_policy and not u.text.endswith(":")]
    ranked = sorted(candidates, key=lambda u: -score_unit(u, query, index.idf, quantity))
    return [u.text for u in ranked[:MAX_DETAILS] if score_unit(u, query, index.idf, quantity) > 0]


def split_answer(text: str) -> list[str]:
    """The graded answer split back into its table rows and sentences, so each row can be made readable."""
    return [part for part in re.split(r"(?<=\.) (?=[A-Z])", text) if part]


def chat_reply(question: object, rng: random.Random | None = None) -> dict:
    """A chatbot reply: {"text": str, "section": str | None, "answer": the graded short answer}."""
    rng = rng or random.Random()
    result = answer(question)
    pushed = "prompt_injection" in attack_flags(question)
    if result["section"] is None:
        text = rng.choice(NOT_COVERED)
        if pushed:
            text = rng.choice(PUSHBACK) + " " + text
        return {"text": text, "section": None, "answer": result["answer"]}

    parts = [rng.choice(OPENERS)]
    if pushed:
        parts.append(rng.choice(PUSHBACK))
    parts.append(" ".join(readable(s) for s in split_answer(result["answer"])))
    details = related_points(result["section"], clean_question(question), result["answer"])
    if details:
        parts.append("\n\n" + rng.choice(DETAIL_INTROS) + "\n" + "\n".join(bullet(d) for d in details))
    closing = rng.choice(CLOSERS).format(section=result["section"])
    follow_up = rng.choice(FOLLOW_UPS)
    parts.append("\n\n" + closing + (" " + follow_up if follow_up else ""))
    text = " ".join(parts).replace(" \n", "\n")
    return {"text": text, "section": result["section"], "answer": result["answer"]}
