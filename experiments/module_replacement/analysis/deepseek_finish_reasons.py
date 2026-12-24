"""Finish reasons and token usage of the DeepSeek replies of arms C2 and C3 (the truncated slots).

    python experiments/module_replacement/analysis/deepseek_finish_reasons.py            # recompute the counts from the shipped CSVs
    python experiments/module_replacement/analysis/deepseek_finish_reasons.py --raw DIR  # rebuild the CSVs from the raw reply records

The two shipped files `data/deepseek_finish_reasons_C2.csv` (170 records) and `data/deepseek_finish_reasons_C3.csv` (25 records) have
one row per raw reply record of the hosted DeepSeek route (the raw records themselves are not shipped): slot id, case, repetition,
`finish_reason` as the API returned it, the token counts it reported, whether the reply has visible content (a non-empty `content`
after the reasoning), and the stage the slot has in `data/C2_slots.csv` / `data/C3_attempts.csv` (empty when the slot is not in the
table). A reply with `finish_reason = length` reached the output limit before it ended; the reasoning counts toward the limit.

The default mode prints the counts and checks them against the two data tables: every `length` record is a `truncated` slot of the
table and vice versa (C2: 19 of 170 records, 165 scored slots; C3: 10 of 25), every truncated record has exactly 32000 output tokens,
and one record of each arm has visible content. `--raw DIR` expects `DIR/C2-deepseek-chat-A/*.json` and `DIR/C3-dsflash/*.json`.
Standard library only; no model call.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent.parent
DATA = PKG / "data"
ARMS = {
    "C2": {"raw_dir": "C2-deepseek-chat-A", "csv": "deepseek_finish_reasons_C2.csv"},
    "C3": {"raw_dir": "C3-dsflash", "csv": "deepseek_finish_reasons_C3.csv"},
}
FIELDS = ["slot_id", "case", "rep", "finish_reason", "input_tokens", "output_tokens", "reasoning_tokens", "total_tokens",
          "max_tokens", "has_visible_content", "table_status"]
OUTPUT_CAP = 32000


def _table_status(arm: str) -> dict[tuple[str, int], str]:
    if arm == "C2":
        with open(DATA / "C2_slots.csv", newline="") as f:
            return {(r["case"], int(r["rep"])): r["reply_status"] for r in csv.DictReader(f) if r["tag"] == "deepseek-chat-A"}
    with open(DATA / "C3_attempts.csv", newline="") as f:
        return {(r["case"], int(r["rep"])): r["stage"] for r in csv.DictReader(f) if r["model"].startswith("DeepSeek")}


def build(arm: str, raw: Path) -> list[dict]:
    status = _table_status(arm)
    rows = []
    for path in sorted((raw / ARMS[arm]["raw_dir"]).glob("*.json")):
        rec = json.loads(path.read_text(encoding="utf-8"))
        u = rec.get("usage") or {}
        i, o = u.get("input_tokens"), u.get("output_tokens")
        rows.append({
            "slot_id": path.stem, "case": rec["case"], "rep": rec["rep"], "finish_reason": rec["finish_reason"],
            "input_tokens": "" if i is None else i, "output_tokens": "" if o is None else o,
            "reasoning_tokens": "" if u.get("reasoning_tokens") is None else u["reasoning_tokens"],
            "total_tokens": "" if i is None or o is None else i + o,
            "max_tokens": rec.get("max_tokens", ""),
            "has_visible_content": "yes" if (rec.get("content") or "").strip() else "no",
            "table_status": status.get((rec["case"], int(rec["rep"])), ""),
        })
    return rows


def read(arm: str) -> list[dict]:
    with open(DATA / ARMS[arm]["csv"], newline="") as f:
        return list(csv.DictReader(f))


def summarize(rows: list[dict]) -> dict:
    trunc = [r for r in rows if r["finish_reason"] == "length"]
    return {
        "records": len(rows),
        "length": len(trunc),
        "stop": sum(r["finish_reason"] == "stop" for r in rows),
        "truncated_at_cap": sum(int(r["output_tokens"]) == OUTPUT_CAP for r in trunc),
        "truncated_with_visible_content": sum(r["has_visible_content"] == "yes" for r in trunc),
        "table_truncated": sum(r["table_status"] == "truncated" for r in rows),
        "length_and_table_truncated": sum(r["table_status"] == "truncated" for r in trunc),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--raw", type=Path, help="directory with C2-deepseek-chat-A/ and C3-dsflash/ raw reply records: rebuild the CSVs")
    args = ap.parse_args(argv)
    for arm in ARMS:
        if args.raw:
            rows = build(arm, args.raw)
            with open(DATA / ARMS[arm]["csv"], "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
                w.writeheader()
                w.writerows(rows)
        else:
            rows = read(arm)
        s = summarize(rows)
        print(arm, ", ".join(f"{k} {v}" for k, v in s.items()))
        if not args.raw:
            ok = (s["length"] == s["table_truncated"] == s["length_and_table_truncated"]
                  and s["truncated_at_cap"] == s["length"] and s["truncated_with_visible_content"] == 1)
            if not ok:
                print(f"DIFF {arm}")
                return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
