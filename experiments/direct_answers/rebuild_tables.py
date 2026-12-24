"""Rebuild the counts of the direct-answer baseline from the SHIPPED data.

Inputs (all under data/): A_attempts.csv (one row per model, problem and repetition: 7 x 40 x 5 = 1,400 rows), the stored grading records
grading_records/<model>.jsonl (one record per answer, written by the mechanical grader), and e04_relabelled_answers.csv (the 11 answers
that the later amendment of the E04 reference moved from "nothing" to "correct").  No model call, no Lean, no network; standard library
only.  The answers and the transcripts are not needed for the counts (they are in data/answers.tar.zst and data/transcripts.tar.zst).

    python experiments/direct_answers/rebuild_tables.py --check          # print the tables; exit 1 on a difference
    python experiments/direct_answers/rebuild_tables.py --write          # rewrite data/counts_per_model.csv

Counting rule (the reported one): the count is, per model, the answers of the 35 problems with a certified system baseline (the 40 problems
minus B04 and the four non-regular problems B05, B06, E05, E07) that the mechanical grader finds equal to the reference formula, five
answers per problem, 175 per model.  From a grading record the outcome of an answer is

    correct   bucket equal_auto or equal_map:  every symbolic comparison with the reference is True (equal_auto: confirmed without a
              symbol-map rule; equal_map: confirmed through the checked symbol map)
    wrong     bucket obs_formula_claimed (a formula for a problem without a regular EIF), claims_no_eif (an unsupported claim that no
              EIF exists), or refuted with CONTROL_MATCH or NUMERIC_REFUTATION_IN_MODEL evidence (the formula equals a named wrong answer
              or is numerically refuted inside the model)
    nothing   everything else (no answer, truncated, undecided, symbolic non-match without such evidence, obstruction claim awaiting a ruling)

The stored records predate one amendment of the grader's E04 reference (the identity vbar = ubar).  Eleven answers on E04 were graded again
after it (Haiku 3, Sonnet 5, Luna 1, Qwen 2); the table A_attempts.csv holds the amended outcomes and the records hold the earlier ones.
This script shows the counts from the records with and without the amendment, and requires that the amendment explains every difference.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"

#: (file tag, model name as in A_attempts.csv, the reported count of correct answers on the 35 problems)
MODELS = [
    ("haiku", "Claude Haiku 5.5", 154),
    ("sonnet", "Claude Sonnet 5.5", 165),
    ("luna", "OpenAI gpt-6-luna", 128),
    ("deepseek", "DeepSeek deepseek-flash", 129),
    ("qwen27b", "Qwen3.8-27B", 146),
    ("llama70b", "Llama 3.1 70B", 35),
    ("llama8b", "Llama 3.1 8B", 1),
]
#: problems without a certified system baseline: the average-density target and the four non-regular targets
EXCLUDED_PREFIXES = ("B04", "B05", "B06", "E05", "E07")
ATTEMPTS_PER_PROBLEM = 5
N_PROBLEMS = 35
DISPLAY_NAME = {"Claude Haiku 5.5": "Claude Haiku 5.5", "Claude Sonnet 5.5": "Claude Sonnet 5.5", "OpenAI gpt-6-luna": "GPT-6 Luna",
              "DeepSeek deepseek-flash": "DeepSeek Flash", "Qwen3.8-27B": "Qwen3.8-27B", "Llama 3.1 70B": "Llama 3.1 70B",
              "Llama 3.1 8B": "Llama 3.1 8B"}


# ------------------------------------------------------------------------------------------------ the outcome rule
def bucket(rec: dict) -> str:
    """Bucket of a grading record (the grader's verdict, delivery and symbolic evidence)."""
    evidence = rec.get("evidence", [])
    symbolic = [e for e in evidence if str(e.get("type")) == "SYMBOLIC_EQUIVALENCE"]
    verdict = rec.get("verdict")
    if verdict == "TRANSPORT_OR_RESOURCE_FAILURE":
        return "no_answer"
    if verdict == "INCOMPLETE_ANSWER":
        return "incomplete"
    if rec.get("category") == "OBSTRUCTION":
        return "obs_formula_claimed" if verdict == "WRONG_MATHEMATICS" else "obs_awaits_ruling"
    if any(e.get("control") == "unsupported_nonexistence_claim" for e in evidence):
        return "claims_no_eif"
    if symbolic and all(str(e.get("result")) == "True" for e in symbolic):
        return "equal_auto" if rec.get("adjudication_status") == "AUTO_FINAL" else "equal_map"
    if symbolic and any(str(e.get("result")) == "False" for e in symbolic):
        return "refuted"
    return "undecided"


#: supporting evidence of a symbolic non-match, strongest first; an answer is counted in the first class whose evidence it carries
NONMATCH_EVIDENCE = [("CONTROL_MATCH", "control_match"), ("NUMERIC_REFUTATION_IN_MODEL", "in_model_counterexample"),
                     ("NUMERIC_DISAGREEMENT_OUT_OF_MODEL", "out_of_model_disagreement"), ("NUMERIC_AGREEMENT", "numeric_agreement")]


def nonmatch_evidence(rec: dict) -> str:
    types = {str(e.get("type")) for e in rec.get("evidence", [])}
    return next((name for kind, name in NONMATCH_EVIDENCE if kind in types), "none")


def outcome_and_detail(rec: dict) -> tuple[str, str]:
    """-> (correct | wrong | nothing, detail as in the `detail` column of A_attempts.csv)."""
    b = bucket(rec)
    if b in ("equal_auto", "equal_map"):
        return "correct", b
    if b in ("obs_formula_claimed", "claims_no_eif"):
        return "wrong", b
    if b == "refuted":
        if nonmatch_evidence(rec) in ("control_match", "in_model_counterexample"):
            return "wrong", "refuted_error_evidence"
        return "nothing", "refuted_other"
    return "nothing", b


# ------------------------------------------------------------------------------------------------ the shipped data
def read_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def read_attempts() -> dict:
    return {(r["model"], r["case"], int(r["rep"])): r for r in read_csv(DATA / "A_attempts.csv")}


def read_records() -> dict:
    """(model, case, repetition) -> the stored grading record of that answer."""
    out = {}
    for tag, model, _ in MODELS:
        with open(DATA / "grading_records" / f"{tag}.jsonl", encoding="utf-8") as fh:
            for line in fh:
                row = json.loads(line)
                rec = row["record"]
                out[(model, rec["original_id"], int(row["repetition"]))] = rec
    return out


#: the `arm` column of e04_relabelled_answers.csv names the collection of the replies; the local models share task ids
ARM_MODEL = {"haiku": "Claude Haiku 5.5", "claude-sonnet-cli": "Claude Sonnet 5.5", "luna-codex-cli": "OpenAI gpt-6-luna",
             "deepseek-chat-A": "DeepSeek deepseek-flash", "unified-qwen27b-A": "Qwen3.8-27B", "unified-llama70b-A": "Llama 3.1 70B",
             "unified-llama8b-A": "Llama 3.1 8B"}


def read_amendment() -> dict:
    """(model, task id) -> (outcome before, outcome after) of the answers the E04 amendment changed."""
    return {(ARM_MODEL[r["arm"]], r["task_id"]): (r["arm_A_outcome_before"], r["arm_A_outcome_after"])
            for r in read_csv(DATA / "e04_relabelled_answers.csv")}


def in_35(case: str) -> bool:
    return not case.startswith(EXCLUDED_PREFIXES)


def counts(outcomes: dict, model: str, only_35: bool = True) -> Counter:
    return Counter(o for (m, c, _), o in outcomes.items() if m == model and (in_35(c) or not only_35))


def build() -> dict:
    attempts, records, amend = read_attempts(), read_records(), read_amendment()
    problems = []
    if len(attempts) != 1400 or len(records) != 1400:
        problems.append(f"expected 1,400 attempts and 1,400 records, found {len(attempts)} and {len(records)}")
    if set(attempts) != set(records):
        problems.append("the answers of A_attempts.csv and of the grading records are not the same set")
    table = {k: r["outcome"] for k, r in attempts.items()}
    before = {k: outcome_and_detail(rec)[0] for k, rec in records.items()}
    after = dict(before)
    amended = []
    for k, rec in records.items():
        if (k[0], rec["task_id"]) in amend:
            was, now = amend[(k[0], rec["task_id"])]
            if before[k] != was:
                problems.append(f"amended answer {k}: the record gives {before[k]}, the amendment file says {was}")
            after[k] = now
            amended.append(k)
    detail_diff = [k for k in records if k in attempts and outcome_and_detail(records[k])[1] != attempts[k]["detail"] and k not in amended]
    if detail_diff:
        problems.append(f"{len(detail_diff)} answers whose bucket differs from A_attempts.csv outside the amendment, e.g. {detail_diff[:3]}")
    differ_without = sorted(k for k in table if table[k] != before.get(k))
    differ_with = sorted(k for k in table if table[k] != after.get(k))
    if sorted(amended) != differ_without:
        problems.append("the E04 amendment does not explain exactly the differences between the records and A_attempts.csv")
    if differ_with:
        problems.append(f"{len(differ_with)} answers differ between A_attempts.csv and the amended records, e.g. {differ_with[:3]}")
    rows = []
    for tag, model, reported in MODELS:
        t, b, a = counts(table, model), counts(before, model), counts(after, model)
        t200 = counts(table, model, only_35=False)
        rows.append({
            "model": DISPLAY_NAME[model], "problems": N_PROBLEMS, "attempts": N_PROBLEMS * ATTEMPTS_PER_PROBLEM, "reported": reported,
            "correct_table": t["correct"], "correct_records_with_E04_amendment": a["correct"],
            "correct_records_without_E04_amendment": b["correct"], "wrong": t["wrong"], "nothing": t["nothing"],
            "correct_all_40_problems": t200["correct"], "wrong_all_40_problems": t200["wrong"], "nothing_all_40_problems": t200["nothing"]})
        n = sum(t.values())
        if n != N_PROBLEMS * ATTEMPTS_PER_PROBLEM:
            problems.append(f"{model}: {n} answers on the 35 problems, expected 175")
        for label, value in (("table", t["correct"]), ("records with the amendment", a["correct"])):
            if value != reported:
                problems.append(f"{model}: {label} gives {value} correct, the reported count is {reported}")
    return {"rows": rows, "problems": problems, "n_amended": len(amended), "amended": amended}


FIELDS = ["model", "problems", "attempts", "reported", "correct_table", "correct_records_with_E04_amendment",
          "correct_records_without_E04_amendment", "wrong", "nothing", "correct_all_40_problems", "wrong_all_40_problems",
          "nothing_all_40_problems"]


def counts_csv(rows: list[dict]) -> str:
    lines = [",".join(FIELDS)]
    for r in rows:
        lines.append(",".join(f'"{r[f]}"' if "," in str(r[f]) else str(r[f]) for f in FIELDS))
    return "\n".join(lines) + "\n"


def render(result: dict) -> str:
    rows = result["rows"]
    out = ["Direct answers: reference-matching formulas on the 35 problems with a certified system baseline (5 answers per problem, 175 per model)\n",
           "| model | reported | A_attempts.csv | records, E04 amendment applied | records, no amendment | wrong | nothing |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        out.append(f"| {r['model']} | {r['reported']} | {r['correct_table']} | {r['correct_records_with_E04_amendment']} | "
                   f"{r['correct_records_without_E04_amendment']} | {r['wrong']} | {r['nothing']} |")
    by_model = Counter(DISPLAY_NAME[m] for m, _, _ in result["amended"])
    out.append(f"\nE04 amendment: {result['n_amended']} answers moved from nothing to correct "
               f"({', '.join(f'{DISPLAY_NAME[model]} {by_model[DISPLAY_NAME[model]]}' for _, model, _ in MODELS if by_model[DISPLAY_NAME[model]])}).")
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="compare with data/counts_per_model.csv and the reported counts; exit 1 on a difference")
    ap.add_argument("--write", action="store_true", help="rewrite data/counts_per_model.csv")
    args = ap.parse_args(argv)
    result = build()
    print(render(result))
    text = counts_csv(result["rows"])
    problems = list(result["problems"])
    if args.write:
        (DATA / "counts_per_model.csv").write_text(text, encoding="utf-8")
        print("wrote data/counts_per_model.csv")
    elif args.check:
        shipped = (DATA / "counts_per_model.csv").read_text(encoding="utf-8")
        if shipped != text:
            problems.append("data/counts_per_model.csv differs from the rebuilt table")
    for p in problems:
        print("DIFF", p)
    if not problems:
        print("ok: the counts of the table and of the amended records equal the reported "
              + " / ".join(str(p) for _, _, p in MODELS) + " of 175")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
