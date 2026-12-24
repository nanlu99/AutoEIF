#!/usr/bin/env python3
"""Summarise the per-case journals of the regression suite (protocol M2-S2-FROZEN-01) into one results file.

Input layout (one directory per registered case, as written by run_frozen_array.sh
and as archived next to this script):

    <root>/<CASE>/journal/<CASE>/first-results.jsonl[.gz]   case journal
    <root>/<CASE>/junit.xml                                  pytest JUnit (optional)
    <root>/<CASE>/exit.txt                                   pytest exit code (optional)

A case with no journal is reported as NO_RECORD, never as a pass. A case passes
when its journal ends in the ``complete`` event, there is no ``exception`` event,
and the JUnit file (when present) reports one test with no failure or error.
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

SUITE = Path(__file__).resolve().parents[1]
MANIFEST = SUITE / "cases/cases.json"


def group_of(case: dict) -> str:
    if case["category"] != "supported":
        return "boundary"
    return "matrix" if case["id"].startswith("M2") else "sampling"


def _events(path: Path) -> list[dict]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _journal_path(case_dir: Path, case_id: str) -> Path | None:
    for name in ("first-results.jsonl", "first-results.jsonl.gz"):
        path = case_dir / "journal" / case_id / name
        if path.is_file():
            return path
    return None


def _junit(path: Path) -> dict | None:
    if not path.is_file():
        return None
    suite = ET.parse(path).getroot().find("testsuite")
    return {key: int(suite.get(key)) for key in ("tests", "failures", "errors", "skipped")}


def summarise_case(case: dict, case_dir: Path) -> dict:
    row = {"id": case["id"], "group": group_of(case), "category": case["category"],
           "family": case["family"]}
    expected = {k: v for k, v in case.items() if k.startswith("expected")}
    if expected:
        row["expected"] = expected
    journal = _journal_path(case_dir, case["id"])
    if journal is None:
        row["outcome"] = "NO_RECORD"
        return row
    events = _events(journal)
    names = [e["event"] for e in events]
    row["events"] = names
    junit = _junit(case_dir / "junit.xml")
    if junit is not None:
        row["junit"] = junit
    exit_file = case_dir / "exit.txt"
    if exit_file.is_file():
        row["pytest_exit"] = int(exit_file.read_text().strip())
    for event in events:
        if event["event"] == "expected_boundary":
            row["observed"] = {"status": event["status"], "reason": event["reason"]}
        elif event["event"] == "actual_boundary":
            row["observed"] = {"exception": event["exception_type"], "reason": event["message"]}
        elif event["event"] == "baseline_replay":
            row["baseline_replay"] = event["outcome"]
        elif event["event"] == "production_modules":
            row["modules"] = {name: m["sha256"] for name, m in event["modules"].items()
                              if name in ("autoeif.matrix_pipeline", "autoeif.sampling_experiment")}
        elif event["event"] == "exception":
            row["exception"] = {"type": event["exception_type"],
                                "message": event["message"][:300]}
    row["mutations_rejected"] = names.count("mutation_rejected")
    row["mutations_actual_failed_or_changed"] = names.count("mutation_actual")
    row["mutations_unexpectedly_accepted"] = names.count("mutation_unexpectedly_accepted")
    ok = names[-1] == "complete" and "exception" not in names
    if junit is not None:
        ok = ok and junit["tests"] == 1 and junit["failures"] == 0 and junit["errors"] == 0
    if "pytest_exit" in row:
        ok = ok and row["pytest_exit"] == 0
    row["outcome"] = "PASS" if ok else "FAIL"
    return row


def summarise(root: Path, label: str) -> dict:
    registration = json.loads(MANIFEST.read_text(encoding="utf-8"))
    rows = [summarise_case(case, root / case["id"]) for case in registration["cases"]]
    summary: dict[str, dict[str, int]] = {}
    for row in rows:
        counts = summary.setdefault(row["group"], {"cases": 0, "PASS": 0, "FAIL": 0, "NO_RECORD": 0})
        counts["cases"] += 1
        counts[row["outcome"]] += 1
    total = {"cases": len(rows)}
    for key in ("PASS", "FAIL", "NO_RECORD"):
        total[key] = sum(c[key] for c in summary.values())
    return {"suite": registration["protocol"], "execution": label,
            "case_list": MANIFEST.name, "summary": {**summary, "total": total}, "cases": rows}


def markdown(result: dict) -> str:
    lines = [f"# Results: {result['suite']}", "", result["execution"], "",
             "| family | cases | pass | fail | no record |", "| --- | --- | --- | --- | --- |"]
    for family in ("matrix", "sampling", "boundary", "total"):
        row = result["summary"][family]
        lines.append(f"| {family} | {row['cases']} | {row['PASS']} | {row['FAIL']} | {row['NO_RECORD']} |")
    lines += ["", "| case | family | category | expected | observed | outcome |",
              "| --- | --- | --- | --- | --- | --- |"]
    for row in result["cases"]:
        expected = ", ".join(f"{k.removeprefix('expected_')}: {v}" for k, v in row.get("expected", {}).items())
        observed = ""
        if "observed" in row:
            observed = "; ".join(f"{k}: {v}" for k, v in row["observed"].items())
        elif row.get("baseline_replay"):
            observed = (f"replay {row['baseline_replay']}; corrupted inputs rejected "
                        f"{row['mutations_rejected']}, changed result {row['mutations_actual_failed_or_changed']}")
        lines.append(f"| {row['id']} | {row['family']} | {row['category']} | "
                     f"{expected or 'oracle agreement'} | {observed.replace('|', '/')} | {row['outcome']} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="directory holding one sub-directory per case")
    parser.add_argument("--label", required=True, help="execution label stored in the result")
    parser.add_argument("--out", type=Path, help="write the JSON here (default: stdout)")
    parser.add_argument("--markdown", type=Path, help="also write the results table here")
    args = parser.parse_args(argv)
    result = summarise(args.root, args.label)
    text = json.dumps(result, indent=1, sort_keys=False) + "\n"
    if args.markdown:
        args.markdown.write_text(markdown(result), encoding="utf-8")
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
