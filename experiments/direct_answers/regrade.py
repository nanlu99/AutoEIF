"""Grade the shipped answers again with the shipped grader and compare with the stored grading records.

No model call, no Lean, no network.  Needs the `zstd` command (to unpack data/answers.tar.zst and data/transcripts.tar.zst), PyYAML
and SymPy.  The grader's parser depends on the Python and SymPy versions (see the README, "Grader environment"); the stored records
in data/grading_records/ are the reference for the counts, this script measures how far a given environment reproduces them.

    python experiments/direct_answers/regrade.py --work WORKDIR [--models haiku,sonnet,...]     # all 1,400 answers (minutes; use a batch job)
    python experiments/direct_answers/regrade.py --anecdotes                                    # the three answers of anecdotes/ (seconds)
    python experiments/direct_answers/regrade.py --work WORKDIR --e04-amendment                # the 35 E04 answers with the identity vbar = ubar
    python experiments/direct_answers/regrade.py --work WORKDIR --no-transcripts                # control: no transcript at all

For every answer it compares the outcome (correct / wrong / nothing), the verdict and the adjudication status of the new record with the
stored one, and prints the number of identical answers per model and the list of differences.  Exit status 0 when all are identical.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import io
import json
import shutil
import subprocess
import sys
import tarfile
import tempfile
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
GRADER = HERE / "grader"

_spec = importlib.util.spec_from_file_location("direct_answers_rebuild_tables", HERE / "rebuild_tables.py")
rt = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = rt
_spec.loader.exec_module(rt)


def _grade_module():
    if str(GRADER) not in sys.path:
        sys.path.insert(0, str(GRADER))
    # the grader package lives in experiments/direct_answers/grader
    from grading import grade
    return grade


def unpack(archive: Path, dest: Path) -> None:
    """Unpack a .tar.zst with the `zstd` command (as the other experiments do)."""
    if shutil.which("zstd") is None:
        raise SystemExit("the `zstd` command is needed to unpack " + archive.name)
    raw = subprocess.run(["zstd", "-dc", "--long=27", str(archive)], check=True, capture_output=True).stdout
    dest.mkdir(parents=True, exist_ok=True)
    safe = {"filter": "data"} if hasattr(tarfile, "data_filter") else {}
    with tarfile.open(fileobj=io.BytesIO(raw)) as tf:
        tf.extractall(dest, **safe)


def grade_items(items: list[dict], transcripts_dir: Path, work: Path) -> dict:
    """Grade `items` (dicts: tag, case, rep, task_id, public_id, text, finish_reason) -> {(tag, case, rep): new record}."""
    grade = _grade_module()
    out = {}
    for tag in sorted({i["tag"] for i in items}):
        root = work / "responses" / tag
        for i in (i for i in items if i["tag"] == tag):
            d = root / tag
            d.mkdir(parents=True, exist_ok=True)
            rec = {"task_id": i["task_id"], "config_id": tag, "attempt": 1, "public_id": i["public_id"], "status": "completed",
                   "finish_reason": i["finish_reason"], "raw_text": i["text"]}
            (d / f"{i['task_id']}.attempt1.json").write_text(json.dumps(rec), encoding="utf-8")
        records = work / "records" / tag
        grade.run(str(root), transcripts_dir=str(transcripts_dir), records_dir=str(records))
        for i in (i for i in items if i["tag"] == tag):
            doc = json.loads((records / grade.GRADER_VERSION / f"{i['task_id']}.json").read_text(encoding="utf-8"))
            out[(tag, i["case"], i["rep"])] = doc["revisions"][-1]
    return out


def compare(new: dict, stored: dict) -> list[str]:
    """-> descriptions of the answers whose outcome, verdict or adjudication status differ."""
    diffs = []
    for key, rec in sorted(new.items()):
        old = stored[key]
        a, b = rt.outcome_and_detail(rec)[0], rt.outcome_and_detail(old)[0]
        if (a, rec["verdict"], rec["adjudication_status"]) != (b, old["verdict"], old["adjudication_status"]):
            diffs.append(f"{key[0]} {key[1]} rep {key[2]}: stored {b}/{old['verdict']}/{old['adjudication_status']}, "
                         f"now {a}/{rec['verdict']}/{rec['adjudication_status']} (parse_status {rec.get('parse_status')})")
    return diffs


def stored_by_tag() -> dict:
    tags = {name: tag for tag, name, _ in rt.MODELS}
    return {(tags[m], c, r): rec for (m, c, r), rec in rt.read_records().items()}


def run_anecdotes() -> int:
    stored, items = stored_by_tag(), []
    for ans in sorted((HERE / "anecdotes").glob("*.answer.txt")):
        tag, case, rep = ans.name[: -len(".answer.txt")].split("__")
        rep = int(rep[1:])
        rec = stored[(tag, case, rep)]
        items.append({"tag": tag, "case": case, "rep": rep, "task_id": rec["task_id"], "public_id": rec["public_id"],
                      "text": ans.read_bytes().decode("utf-8"), "finish_reason": "stop"})
    with tempfile.TemporaryDirectory() as tmp:
        tdir = Path(tmp) / "transcripts"
        tdir.mkdir()
        for y in (HERE / "anecdotes").glob("*.transcript.yaml"):
            shutil.copy(y, tdir / y.name)
        new = grade_items(items, tdir, Path(tmp) / "work")
    diffs = compare(new, stored)
    for key, rec in sorted(new.items()):
        print(f"{key[0]} {key[1]} rep {key[2]}: {rt.outcome_and_detail(rec)[0]} ({rt.outcome_and_detail(rec)[1]}), verdict {rec['verdict']}")
    for d in diffs:
        print("DIFF", d)
    return 1 if diffs else 0


def run_all(work: Path, models: list[str], no_transcripts: bool = False) -> int:
    answers, transcripts = work / "answers", work / "transcripts"
    unpack(DATA / "answers.tar.zst", answers)
    if no_transcripts:  # control: the grader without any transcript
        (transcripts / "yaml").mkdir(parents=True, exist_ok=True)
    else:
        unpack(DATA / "transcripts.tar.zst", transcripts)
    stored = stored_by_tag()
    index = list(csv.DictReader(open(DATA / "answers_index.csv", newline="", encoding="utf-8")))
    total_diff, total = 0, 0
    for tag in models:
        items = [{"tag": tag, "case": r["case"], "rep": int(r["rep"]), "task_id": r["task_id"], "public_id": r["public_id"],
                  "finish_reason": r["finish_reason"],
                  "text": (answers / tag / f"{r['case']}__r{r['rep']}.txt").read_bytes().decode("utf-8")}
                 for r in index if r["model_tag"] == tag]
        new = grade_items(items, transcripts / "yaml", work / "work")
        if no_transcripts:
            n = Counter(rt.outcome_and_detail(rec)[0] for rec in new.values())
            print(f"{tag}: without any transcript {n['correct']} correct, {n['wrong']} wrong, {n['nothing']} nothing of {len(items)} answers")
            continue
        diffs = compare(new, stored)
        total_diff += len(diffs)
        total += len(items)
        print(f"{tag}: {len(items) - len(diffs)} of {len(items)} answers graded identically to the stored records")
        for d in diffs:
            print("  DIFF", d)
    if no_transcripts:
        return 0
    print(f"all: {total - total_diff} of {total} identical")
    return 1 if total_diff else 0


def run_e04_amendment(work: Path) -> int:
    """Grade the 35 E04 answers with the identity vbar = ubar added to the E04 reference; the answers that change must be the 11 of the amendment."""
    answers, transcripts = work / "answers", work / "transcripts"
    unpack(DATA / "answers.tar.zst", answers)
    unpack(DATA / "transcripts.tar.zst", transcripts)
    _grade_module()  # puts the grader package on the import path
    from grading.refs import load_case  # noqa: PLC0415
    from grading.refs._base import Identity  # noqa: PLC0415
    case = load_case("E04_transported_mediation")
    case.identities.append(Identity("vbar_equals_ubar", "vbar = ubar (the same integrable product-measure integral in either order)",
                                    rewrite={case.atom("vbar").symbol: case.atom("ubar").symbol}))
    stored = stored_by_tag()
    index = [r for r in csv.DictReader(open(DATA / "answers_index.csv", newline="", encoding="utf-8")) if r["case"].startswith("E04")]
    items = [{"tag": r["model_tag"], "case": r["case"], "rep": int(r["rep"]), "task_id": r["task_id"], "public_id": r["public_id"],
              "finish_reason": r["finish_reason"],
              "text": (answers / r["model_tag"] / f"{r['case']}__r{r['rep']}.txt").read_bytes().decode("utf-8")} for r in index]
    new = grade_items(items, transcripts / "yaml", work / "work")
    changed = {k for k, rec in new.items() if rt.outcome_and_detail(rec)[0] != rt.outcome_and_detail(stored[k])[0]}
    tags = {name: tag for tag, name, _ in rt.MODELS}
    expected = {(tags[m], c, r) for (m, c, r), rec in rt.read_records().items()
                if (m, rec["task_id"]) in rt.read_amendment()}
    for k in sorted(changed):
        print(f"{k[0]} {k[1]} rep {k[2]}: {rt.outcome_and_detail(stored[k])[0]} -> {rt.outcome_and_detail(new[k])[0]} ({rt.outcome_and_detail(new[k])[1]})")
    print(f"{len(items)} E04 answers graded; {len(changed)} change, {len(expected)} in e04_relabelled_answers.csv")
    if changed != expected:
        print("DIFF the answers that change are not those of e04_relabelled_answers.csv")
        return 1
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--work", type=Path, help="scratch directory for the unpacked answers, transcripts and new records")
    ap.add_argument("--models", default=",".join(t for t, _, _ in rt.MODELS), help="comma-separated model tags")
    ap.add_argument("--anecdotes", action="store_true", help="grade only the three answers shipped in anecdotes/")
    ap.add_argument("--e04-amendment", action="store_true", help="grade the 35 E04 answers with the identity vbar = ubar added to the E04 reference")
    ap.add_argument("--no-transcripts", action="store_true", help="control: grade without any transcript and print the outcome counts")
    args = ap.parse_args(argv)
    if args.anecdotes:
        return run_anecdotes()
    if args.work is None:
        ap.error("--work is required unless --anecdotes is given")
    if args.e04_amendment:
        return run_e04_amendment(args.work)
    return run_all(args.work, args.models.split(","), args.no_transcripts)


if __name__ == "__main__":
    sys.exit(main())
