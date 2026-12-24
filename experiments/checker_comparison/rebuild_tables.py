"""Rebuild the tables of the candidate-verification comparison (LLM judges versus the kernel) from the SHIPPED per-judgment table.

Input: data/rows.csv (one row per judge, prompt and candidate; the kernel's outcome per candidate is in the same file under the judge
"Kernel (direct)", copied from data/kernel/*.json by the original scoring script).  No model call, no kernel, no Lean, no network, no
absolute path; standard library only.

    python experiments/checker_comparison/rebuild_tables.py --check                  # compare with data/ and README.md; exit 1 on a difference
    python experiments/checker_comparison/rebuild_tables.py --out /tmp/checker       # write the rebuilt files

Rebuilt files (names as in data/):
  table.md          byte-for-byte (kernel line, plain table, checklist table)
  summary.json      byte-for-byte
  latex_tables.md   the LaTeX rows of the reported tables "judgments with the standard prompt" (plain) and "judgments with the checklist prompt",
                    and the range of false-accept rates of the LLMs on the plain prompt
README.md must contain the two tables of table.md and the sentence on collected judgments (checked whitespace-insensitively).
Verdict rule of the original scoring (experiments/module_replacement/judge_verdict.py): CORRECT / INCORRECT count as accept / reject; every other verdict
(UNPARSEABLE, TRUNCATED, EMPTY, MISSING) is "unreadable" and stays in the denominator.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
KERNEL = "Kernel (direct)"
PROMPTS = ("plain", "checklist")
DISPLAY_NAME = {"Claude Haiku 5.5": "Claude Haiku 5.5", "Claude Sonnet 5.5": "Claude Sonnet 5.5", "gpt-6-luna": "GPT-6 Luna",
              "deepseek-flash": "DeepSeek Flash", "Qwen3.8-27B": "Qwen3.8-27B", "Llama 3.1 70B": "Llama 3.1 70B", "Llama 3.1 8B": "Llama 3.1 8B"}
SHORT = {"Claude Haiku 5.5": "Haiku", "Claude Sonnet 5.5": "Sonnet", "gpt-6-luna": "gpt-6-luna", "deepseek-flash": "deepseek",
         "Qwen3.8-27B": "Qwen", "Llama 3.1 70B": "Llama 70B", "Llama 3.1 8B": "Llama 8B"}


def unreadable(c):
    return sum(n for k, n in c.items() if k not in ("CORRECT", "INCORRECT"))


def summarise(rows):
    """-> (summary dict as in summary.json, judge order)."""
    judges = []
    for r in rows:
        if r["judge"] not in judges:
            judges.append(r["judge"])
    llms = [j for j in judges if j != KERNEL]
    summ = {}
    for j in llms:
        for p in PROMPTS:
            cv, wv = Counter(), Counter()
            for r in rows:
                if r["judge"] == j and r["prompt"] == p:
                    (cv if r["truth"] == "correct" else wv)[r["verdict"]] += 1
            summ[f"{j}|{p}"] = dict(correct_accepted=cv["CORRECT"], false_reject=cv["INCORRECT"], correct_unreadable=unreadable(cv),
                                    false_accept=wv["CORRECT"], wrong_rejected=wv["INCORRECT"], wrong_unreadable=unreadable(wv),
                                    correct_detail=dict(cv), wrong_detail=dict(wv))
    kc, kw = Counter(), Counter()
    for r in rows:
        if r["judge"] == KERNEL:
            (kc if r["truth"] == "correct" else kw)[r["verdict"]] += 1
    summ[KERNEL] = dict(correct_certified=kc["certified"], correct_detail=dict(kc), false_accept=kw["certified"], wrong_detail=dict(kw),
                        n_correct=sum(kc.values()), n_wrong=sum(kw.values()))
    return summ, llms


def table_md(summ, llms):
    k = summ[KERNEL]
    n_c = sum(summ[f"{llms[0]}|plain"][x] for x in ("correct_accepted", "false_reject", "correct_unreadable"))
    n_w = sum(summ[f"{llms[0]}|plain"][x] for x in ("false_accept", "wrong_rejected", "wrong_unreadable"))
    L = [f"Kernel (internal objects, direct, release system): correct certified {k['correct_certified']} / {k['n_correct']} "
         f"(by construction: the system's own output); wrong certified (false accept) {k['false_accept']} / {k['n_wrong']}; "
         f"wrong outcomes {k['wrong_detail']}; correct outcomes {k['correct_detail']}"]
    for p in PROMPTS:
        L.append(f"\n### {p}\n\n| judge | correct accepted / {n_c} | false reject / {n_c} | unreadable (correct) | false accept / {n_w} | wrong rejected | unreadable (wrong) |\n"
                 "|---|---|---|---|---|---|---|")
        for j in llms:
            s = summ[f"{j}|{p}"]
            L.append(f"| {j} | {s['correct_accepted']} | {s['false_reject']} | {s['correct_unreadable']} | {s['false_accept']} | {s['wrong_rejected']} | {s['wrong_unreadable']} |")
    return "\n".join(L) + "\n", n_c, n_w


def latex_md(summ, llms, n_c, n_w):
    k = summ[KERNEL]
    L = ["# LaTeX rows of the reported tables, rebuilt from data/rows.csv", "",
         "## Judgments with the standard (plain) prompt", "",
         f"Correct candidates ({n_c}): accepted / rejected / unreadable. Incorrect candidates ({n_w}): accepted / unreadable.", "", "```"]
    for j in llms:
        s = summ[f"{j}|plain"]
        L.append(f"{DISPLAY_NAME[j]} & {s['correct_accepted']} & {s['false_reject']} & {s['correct_unreadable']} & {s['false_accept']} & {s['wrong_unreadable']} \\\\")
    L += ["\\midrule", f"AutoEIF & {k['correct_certified']} & {k['n_correct'] - k['correct_certified']} & --- & {k['false_accept']} & --- \\\\", "```", ""]
    rates = {j: summ[f"{j}|plain"]["false_accept"] / n_w for j in llms}
    lo, hi = min(rates, key=rates.get), max(rates, key=rates.get)
    L += [f"False-accept rate of the LLMs on the plain prompt: {summ[f'{lo}|plain']['false_accept']} to {summ[f'{hi}|plain']['false_accept']} of {n_w} "
          f"({rates[lo]:.1%} to {rates[hi]:.1%}; {SHORT[lo]} lowest, {SHORT[hi]} highest).",
          "Kernel wrong outcomes: " + ", ".join(f"{n} {name}" for name, n in k["wrong_detail"].items()) + ".", "",
          "## Judgments with the checklist prompt", "",
          f"Correct candidates ({n_c}): accepted / rejected / unreadable. Incorrect candidates ({n_w}): accepted / rejected / unreadable.", "", "```"]
    for j in llms:
        s = summ[f"{j}|checklist"]
        L.append(f"{DISPLAY_NAME[j]} & {s['correct_accepted']} & {s['false_reject']} & {s['correct_unreadable']} & {s['false_accept']} & {s['wrong_rejected']} & {s['wrong_unreadable']} \\\\")
    L += ["```", ""]
    return "\n".join(L)


def collected_sentence(rows, llms):
    """The README sentence on the number of collected judgments and the unreadable replies of Llama 3.1 70B."""
    n = {j: sum(1 for r in rows if r["judge"] == j) for j in llms}
    per = {p: summ_unread(rows, "Llama 3.1 70B", p) for p in PROMPTS}
    return (f"Collected judgments (of {max(n.values())} per model): " + ", ".join(f"{SHORT[j]} {n[j]}" for j in llms)
            + f". The unreadable counts of the Llama models are replies without a parseable verdict (Llama 3.1 70B: {per['plain']} of the "
              f"{n['Llama 3.1 70B'] // 2} plain-prompt judgments and {per['checklist']} of the {n['Llama 3.1 70B'] // 2} checklist-prompt "
              f"judgments, counting correct and wrong candidates together).")


def summ_unread(rows, judge, prompt):
    return sum(1 for r in rows if r["judge"] == judge and r["prompt"] == prompt and r["verdict"] not in ("CORRECT", "INCORRECT"))


def build(data: Path) -> dict:
    with open(data / "rows.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    summ, llms = summarise(rows)
    table, n_c, n_w = table_md(summ, llms)
    return {"table.md": table, "summary.json": json.dumps(summ, indent=1), "latex_tables.md": latex_md(summ, llms, n_c, n_w),
            "collected.txt": collected_sentence(rows, llms) + "\n"}


def squash(s: str) -> str:
    return " ".join(s.split())


def check(built: dict, data: Path, readme: Path) -> list[str]:
    bad = []
    for name in ("table.md", "summary.json", "latex_tables.md"):
        if (data / name).read_text() != built[name]:
            bad.append(name)
    text = squash(readme.read_text())
    t = built["table.md"]
    for sec in t.split("\n### ")[1:]:
        if squash("### " + sec) not in text:
            bad.append("README.md table: " + sec.split("\n")[0])
    if squash(built["collected.txt"]) not in text:
        bad.append("README.md sentence on collected judgments")
    return bad


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", type=Path, default=HERE / "data")
    ap.add_argument("--readme", type=Path, default=HERE / "README.md")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    built = build(a.data)
    if a.out:
        a.out.mkdir(parents=True, exist_ok=True)
        for k, v in built.items():
            (a.out / k).write_text(v)
    if a.check:
        bad = check(built, a.data, a.readme)
        for b in bad:
            print("DIFF", b)
        print("ok" if not bad else f"{len(bad)} difference(s)")
        return 1 if bad else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
