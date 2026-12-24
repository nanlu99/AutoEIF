"""Regenerate the module-replacement table of the released run from the shipped per-attempt CSVs.

No model call, no kernel, no Lean; standard library only.

    python experiments/module_replacement/analysis/regenerate_tables.py --out /tmp/combined_seven_models_counts.md
    # then diff with experiments/module_replacement/results/combined_seven_models_counts.md

Cell format: correct-with-certificate / wrong-delivered / nothing (of N).

Rules that are part of the definition of the table (each is also stated in README.md):
* E: certified reference specs of the 40 cases (35 certify; the 5 cases without a certifiable reference, B04 and the four non-regular cases, have no spec: nothing).
* M1 removed: arm D rows of D_attempts.csv, variant D-P1 [D-P5R].
* M2 removed: C2_slots.csv, default mode [end-to-end mode], slots with excluded == False; second row = alphabet-sensitivity outcomes.
* M3 removed: C3_attempts.csv, outcome "certified" = correct, everything else = nothing (the stricter same-IR check is a column, not the table rule).
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

PKG = Path(__file__).resolve().parent.parent
MODELS = ["Claude Haiku 5.5", "Claude Sonnet 5.5", "OpenAI gpt-6-luna", "DeepSeek deepseek-flash", "Qwen3.8-27B", "Llama 3.1 70B", "Llama 3.1 8B"]


def rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def triple(outcomes, n=None):
    c = Counter(outcomes)
    n = len(outcomes) if n is None else n
    k, w = c["correct"], c["wrong"]
    return k, w, n - k - w, n


def cell(t):
    return f"{t[0]} / {t[1]} / {t[2]} (of {t[3]})"


def both(a, b):
    return f"{cell(a)} [{cell(b)}]"


def build(data: Path) -> str:
    by = defaultdict(list)
    for r in rows(data / "D_attempts.csv"):
        by[(r["arm"], r["model"])].append(r["outcome"])
    e = rows(data / "E_per_case.csv")
    e_t = triple(["correct" if r["certified"] == "True" else "nothing" for r in e])
    c2 = defaultdict(list)
    for r in rows(data / "C2_slots.csv"):
        if r["excluded"] != "True":
            c2[r["model"]].append(r)
    c3 = defaultdict(list)
    for r in rows(data / "C3_attempts.csv"):
        c3[r["model"]].append("correct" if r["outcome"] == "certified" else "nothing")

    def line(title, f):
        return "| " + title + " | " + " | ".join(f(m) for m in MODELS) + " |"

    def c2cell(m, a, b):
        return both(triple([r[a] for r in c2[m]]), triple([r[b] for r in c2[m]]))

    L = ["| row (module removed) | " + " | ".join(MODELS) + " |", "|---|" + "---|" * len(MODELS)]
    L.append(line("nothing removed: kernel alone (E)", lambda m: cell(e_t)))
    L.append(line("M1 removed (D-P1 [D-P5R])", lambda m: both(triple(by[("D-P1", m)]), triple(by[("D-P5R", m)]))))
    L.append(line("M2 removed (arm C2; default [end-to-end])", lambda m: c2cell(m, "default_outcome", "e2e_outcome")))
    L.append(line("M2 removed, alphabet-sensitivity (default [end-to-end]; SENSITIVITY)", lambda m: c2cell(m, "sensitivity_default", "sensitivity_e2e")))
    L.append(line("M3 removed (arm C3; cases A15, A16, F02, F03, F04 x 5)", lambda m: cell(triple(c3[m]))))
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=PKG / "data")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    text = build(a.data)
    if a.out:
        a.out.write_text(text)
    else:
        sys.stdout.write(text)


if __name__ == "__main__":
    main()
