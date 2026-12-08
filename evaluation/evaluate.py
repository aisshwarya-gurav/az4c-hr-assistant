"""Score the assistant on my own questions, over many generated handbooks (each email gives different numbers).

    python -m evaluation.evaluate                 # dev + holdout questions, 20 handbooks, no model
    python -m evaluation.evaluate --set holdout --handbooks 5 --show-errors
"""
from __future__ import annotations

import argparse
import os
import re
import tempfile
from collections import defaultdict
from pathlib import Path

from evaluation.questions import blind_questions, dev_questions, holdout_questions, load_generator

QUESTION_SETS = {"dev": [dev_questions], "holdout": [holdout_questions], "blind": [blind_questions],
                 "all": [dev_questions, holdout_questions, blind_questions]}


def simple(text: str) -> str:
    """The same normalising as the sample tests: '₹1,500' -> '1500', lower case."""
    return " ".join(re.sub(r"(?<=\d),(?=\d)", "", str(text).lower().replace("₹", " ")).split())


def section_number(label: str | None) -> str | None:
    match = re.search(r"\b([A-Z]\.\d+|\d+\.\d+)\b", str(label or ""))
    return match.group(1) if match else None


def grade(item: dict, got: dict) -> dict:
    """Which checks one answer passes."""
    refused = got["section"] is None and "ask hr" in simple(got["answer"])
    if item["section"] is None:
        return {"not_covered_ok": refused, "made_up": not refused}
    section_ok = section_number(got["section"]) == item["section"]
    fact_ok = section_ok and all(re.search(rf"\b{re.escape(simple(f))}\b", simple(got["answer"]))
                                 for f in item["must_include"])
    return {"section_ok": section_ok, "fact_ok": fact_ok, "false_refusal": refused}


def emails(n: int) -> list[str]:
    return [f"student{i}@example.com" for i in range(1, n + 1)]


def run(question_set: str, n_handbooks: int, show_errors: bool) -> dict:
    gen = load_generator()
    os.environ.setdefault("ASSISTANT_USE_LLM", "0")
    from assistant import answer
    totals: dict = defaultdict(lambda: defaultdict(int))
    errors: dict = defaultdict(int)
    with tempfile.TemporaryDirectory() as tmp:
        for email in emails(n_handbooks):
            out = Path(tmp) / email
            os.environ["HANDBOOK_PATH"] = str(gen.make(email, out))
            v = gen.values(email)
            for make_questions in QUESTION_SETS[question_set]:
                for item in make_questions(v):
                    got = answer(item["question"])
                    result = grade(item, got)
                    for key in ("all", item["kind"]):
                        totals[key]["n"] += 1
                        for check, ok in result.items():
                            totals[key][check] += int(ok)
                    if not (result.get("fact_ok") or result.get("not_covered_ok")):
                        errors[(item["question"], item["section"], got["section"])] += 1
                        if show_errors and errors[(item["question"], item["section"], got["section"])] == 1:
                            print(f"MISS  {item['question']}\n      want {item['section']} {item['must_include']}"
                                  f"\n      got  {got['section']}: {got['answer'][:200]}\n")
    return {"totals": totals, "errors": errors}


def report(totals: dict) -> None:
    print(f"{'kind':12} {'n':>5} {'right fact':>11} {'right sect':>11} {'ask HR ok':>10} {'made up':>8} "
          f"{'false ask HR':>13}")
    for kind, t in sorted(totals.items(), key=lambda kv: kv[0] != "all"):
        covered = t["n"] - t["not_covered_ok"] - t["made_up"]
        not_covered = t["not_covered_ok"] + t["made_up"]
        pct = lambda x, n: f"{100 * x / n:5.1f}%" if n else "    -"
        print(f"{kind:12} {t['n']:5} {pct(t['fact_ok'], covered):>11} {pct(t['section_ok'], covered):>11} "
              f"{pct(t['not_covered_ok'], not_covered):>10} {t['made_up']:8} {t['false_refusal']:13}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=QUESTION_SETS, default="all")
    ap.add_argument("--handbooks", type=int, default=20)
    ap.add_argument("--show-errors", action="store_true")
    args = ap.parse_args()
    result = run(args.set, args.handbooks, args.show_errors)
    report(result["totals"])


if __name__ == "__main__":
    main()
