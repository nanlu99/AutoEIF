"""Per-reply C3 outcomes as CSV: model, case, rep, outcome, stage.

usage: c3_table.py --model "Display name" --tag haiku55 --scored DIR
  DIR = a scored root ($MR_WORK/c3/scored or another C3_OUT's scored/), holding <tag>.lean/<case>__r<rep>.json
Columns outcome and stage are those of data/C3_attempts.csv."""
import argparse, csv, json, sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--tag", required=True)
ap.add_argument("--scored", type=Path, required=True)
a = ap.parse_args()
w = csv.writer(sys.stdout, lineterminator="\n")
w.writerow("model,case,rep,outcome,stage".split(","))
for f in sorted((a.scored / f"{a.tag}.lean").glob("*__r*.json")):
    x = json.loads(f.read_text())
    w.writerow([a.model, x["case"], x["rep"], x["outcome"], x["stage"]])
