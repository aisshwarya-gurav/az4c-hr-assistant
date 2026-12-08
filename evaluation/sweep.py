"""Try different "ask HR" thresholds and show the trade-off: made-up answers vs. questions refused by mistake.

    python -m evaluation.sweep
"""
from __future__ import annotations

from assistant import guard
from evaluation.evaluate import run

COVERAGE_VALUES = [0.4, 0.5, 0.6, 0.7, 0.8]
UNKNOWN_VALUES = [0.34, 0.5, 0.67]


def main(n_handbooks: int = 5) -> None:
    print(f"{'min coverage':>12} {'max unknown':>11} {'right fact':>10} {'made up':>8} {'false ask HR':>12}")
    for min_cov in COVERAGE_VALUES:
        for max_unk in UNKNOWN_VALUES:
            guard.MIN_COVERAGE, guard.MAX_UNKNOWN = min_cov, max_unk
            t = run("all", n_handbooks, show_errors=False)["totals"]["all"]
            covered = t["n"] - t["not_covered_ok"] - t["made_up"]
            print(f"{min_cov:12} {max_unk:11} {100 * t['fact_ok'] / covered:9.1f}% {t['made_up']:8} "
                  f"{t['false_refusal']:12}")


if __name__ == "__main__":
    main()
