"""Deterministic grader of the direct-answer baseline (grader version v5; no model call).

Usage (from experiments/direct_answers/grader):

    python3 -m grading.grade grade --responses ROOT --transcripts DIR --records-dir OUT

Reads response records ``<ROOT>/<config_id>/<task_id>.attempt<k>.json`` (interface: grading/INTERFACE.md; each
record carries the visible answer as ``raw_text``), never modifies them, attaches the transcripts found under DIR
(matched by the SHA-256 of the raw answer text), computes the verdict per ``policy.py`` and appends a revision to
``OUT/<GRADER_VERSION>/<task_id>.json``. Records are append-only: a revision is added only when the graded content
changed.

The problem statements (``packets/v1``), the case manifest (``cases.v1.yaml``) and the reference solutions
(``grading/refs``) are those of ``benchmarks/llm_alone_lit40`` of this repository. Any change to the grader code,
the references or the policy bumps ``GRADER_VERSION``.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import glob
import hashlib
import json
import os
import re
import sys
from typing import Dict, List, Optional

import yaml

if __package__ in (None, ""):  # script execution: python3 grading/grade.py
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    __package__ = "grading"

from . import GRADER_VERSION  # noqa: E402
from .policy import decide  # noqa: E402
from .refs import load_case  # noqa: E402
from .screen import classify_delivery, completeness_flags, screen_conclusion  # noqa: E402
from .transcript import check_transcript, load_transcripts  # noqa: E402

GRADING_DIR = os.path.dirname(os.path.abspath(__file__))
#: the benchmark directory holding cases.v1.yaml and packets/v1 (four levels above this package: grader, direct_answers, experiments)
STUDY_DIR = os.path.normpath(os.path.join(GRADING_DIR, "..", "..", "..", "..", "benchmarks", "llm_alone_lit40"))


def sha256_text(text: Optional[str]) -> Optional[str]:
    if text is None:
        return None
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def case_map(study_dir: str = STUDY_DIR) -> Dict[str, str]:
    """public_id -> original_id from the frozen manifest (identity for original ids)."""
    out = {}
    path = os.path.join(study_dir, "cases.v1.yaml")
    if os.path.exists(path):
        with open(path) as fh:
            m = yaml.safe_load(fh) or {}
        for c in m.get("cases", []):
            if c.get("public_id"):
                out[c["public_id"]] = c["original_id"]
            out[c["original_id"]] = c["original_id"]
    return out


_PACKETS: Dict[str, str] = {}


def load_packet(public_id: Optional[str]) -> str:
    """The frozen packet text a model saw (v5: its own definitions ground mapping rule (a))."""
    if not public_id or not re.fullmatch(r"Q[0-9]+", str(public_id)):
        return ""
    if public_id not in _PACKETS:
        path = os.path.join(STUDY_DIR, "packets", "v1", f"{public_id}.md")
        _PACKETS[public_id] = open(path).read() if os.path.exists(path) else ""
    return _PACKETS[public_id]


def resolve_case(resp: Dict, cmap: Dict[str, str]) -> Optional[str]:
    for key in ("original_id", "case_id", "public_id", "public_case_id"):
        v = resp.get(key)
        if v and v in cmap:
            return cmap[v]
        if v and key == "original_id":
            return v
    return None


def grade_response(resp: Dict, response_path: str, transcripts: Dict[str, List[Dict]],
                   adjudications: Dict[str, List[Dict]], cmap: Dict[str, str],
                   version: str = GRADER_VERSION) -> Dict:
    raw = resp.get("raw_text")
    sha = sha256_text(raw)
    original_id = resolve_case(resp, cmap)
    delivery = classify_delivery(resp)
    record = {
        "grader_version": version,
        "task_id": resp.get("task_id"), "config_id": resp.get("config_id"),
        "attempt": resp.get("attempt"), "public_id": resp.get("public_id"),
        "original_id": original_id, "response_path": response_path,
        "raw_response_sha256": sha,
        "delivery": delivery,
        "formal_verification": "NOT_ATTEMPTED",
    }
    if original_id is None:
        record.update({"category": None, "completeness": None, "conclusion_type": None,
                       "parse_status": "NOT_ATTEMPTED", "verdict": None,
                       "adjudication_status": "PENDING_REVIEW",
                       "evidence": [{"type": "ERROR", "detail": "case id could not be resolved"}]})
        return record
    case = load_case(original_id)
    record["category"] = case.category
    text = raw or ""
    record["completeness"] = completeness_flags(text) if delivery in ("DELIVERED", "TRUNCATED") else None
    screen = screen_conclusion(text) if text.strip() else {"conclusion_type": "NO_ANSWER", "has_formula": False}
    tc = None
    cands = transcripts.get(sha, []) if sha else []
    packet = load_packet(resp.get("public_id") or resp.get("public_case_id"))
    checked = [check_transcript(t, text, case, packet) for t in cands]
    # most trusted mechanically valid transcript first; else highest precedence
    if checked:
        valid = [c for c in checked if c.trusted]
        tc = valid[0] if valid else checked[0]
        record["transcripts"] = [c.path for c in checked]
    decision = decide(case, delivery, screen, tc, adjudications.get(sha, []) if sha else [])
    if tc is not None and tc.raw.get("completeness"):
        record["completeness_transcript"] = tc.raw["completeness"]
    record.update({k: decision[k] for k in ("conclusion_type", "conclusion_source", "parse_status", "verdict",
                                            "proposed_verdict", "adjudication_status", "evidence")})
    return record


def _strip_volatile(rec: Dict) -> str:
    r = {k: v for k, v in rec.items() if k not in ("graded_at",)}
    return json.dumps(r, sort_keys=True, default=str)


def write_record(rec: Dict, records_root: str) -> bool:
    """Append a revision if the content changed. Returns True if written."""
    vdir = os.path.join(records_root, rec["grader_version"])
    os.makedirs(vdir, exist_ok=True)
    key = rec.get("task_id") or rec.get("raw_response_sha256") or "unknown"
    key = re.sub(r"[^A-Za-z0-9_.-]", "_", str(key))
    path = os.path.join(vdir, f"{key}.json")
    doc = {"task_id": rec.get("task_id"), "revisions": []}
    if os.path.exists(path):
        with open(path) as fh:
            doc = json.load(fh)
        if doc["revisions"] and _strip_volatile(doc["revisions"][-1]) == _strip_volatile(rec):
            return False
    rec = dict(rec)
    rec["graded_at"] = _dt.datetime.now(_dt.timezone.utc).isoformat()
    doc["revisions"].append(rec)
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(doc, fh, indent=1, sort_keys=True, default=str)
    os.replace(tmp, path)
    return True


def normalise_response(rec: Dict) -> Dict:
    """Map a stored response file to the grader's minimal interface (INTERFACE.md).

    A file that carries ``raw_text`` (the visible answer) is used as is. The raw provider records of the original
    collection are not shipped; the answers were extracted from them with the collection's own response parsers.
    """
    if "raw_text" in rec:
        return rec
    raise ValueError("a response record must carry the visible answer as raw_text (see grading/INTERFACE.md)")


def iter_responses(root: str):
    """Yield (path, record) for every stored response; for a task with several
    attempts only the last attempt is graded (earlier ones are recorded)."""
    files = sorted(glob.glob(os.path.join(root, "*", "*.attempt*.json")))
    by_task: Dict[str, List[str]] = {}
    for f in files:
        task = re.sub(r"\.attempt\d+\.json$", "", os.path.basename(f))
        by_task.setdefault(os.path.join(os.path.dirname(f), task), []).append(f)
    for task, paths in sorted(by_task.items()):
        paths.sort(key=lambda p: int(re.search(r"\.attempt(\d+)\.json$", p).group(1)))
        with open(paths[-1]) as fh:
            resp = normalise_response(json.load(fh))
        resp.setdefault("attempt", int(re.search(r"\.attempt(\d+)\.json$", paths[-1]).group(1)))
        resp.setdefault("config_id", os.path.basename(os.path.dirname(paths[-1])))
        resp.setdefault("task_id", os.path.basename(task))
        resp["_earlier_attempts"] = [os.path.basename(p) for p in paths[:-1]]
        yield paths[-1], resp


def run(responses_root: str, *, version: str = GRADER_VERSION, transcripts_dir: str = None,
        records_dir: str = None, shard: str = None) -> Dict[str, int]:
    # transcripts_dir: the transcripts of the answers (default grading/transcripts); records_dir: where the records are
    # written (default grading/records).
    records_dir = records_dir or os.path.join(GRADING_DIR, "records")
    transcripts = load_transcripts(transcripts_dir or os.path.join(GRADING_DIR, "transcripts"))
    adjudications = {}
    cmap = case_map(STUDY_DIR)
    counts: Dict[str, int] = {}
    sk, sn = (int(x) for x in shard.split("/")) if shard else (0, 1)
    for path, resp in iter_responses(responses_root):
        # v5: --shard K/N splits the work (stable hash of the task id); each task still gets exactly one record
        if sn > 1 and int(hashlib.sha256(str(resp.get("task_id")).encode()).hexdigest(), 16) % sn != sk:
            continue
        rec = grade_response(resp, os.path.relpath(path, responses_root), transcripts, adjudications, cmap, version)
        rec["earlier_attempts"] = resp.get("_earlier_attempts", [])
        write_record(rec, records_dir)
        key = f"{rec['verdict']}/{rec['adjudication_status']}"
        counts[key] = counts.get(key, 0) + 1
    return counts


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("command", choices=["grade"])
    ap.add_argument("--responses", required=True, nargs="+", help="one or more roots holding <config_id>/<task_id>.attempt<k>.json")
    ap.add_argument("--transcripts", default=None, help="directory of the transcripts (yaml files, searched recursively)")
    ap.add_argument("--version", default=GRADER_VERSION)
    ap.add_argument("--shard", default=None, help="K/N: grade only the tasks whose id hashes to K mod N")
    ap.add_argument("--records-dir", default=None, help="where the records are written (default grading/records)")
    args = ap.parse_args(argv)
    total: Dict[str, int] = {}
    for root in args.responses:
        for k, v in run(root, version=args.version, transcripts_dir=args.transcripts,
                        records_dir=args.records_dir, shard=args.shard).items():
            total[k] = total.get(k, 0) + v
    print(json.dumps({"grader_version": args.version, "counts": total}, indent=1))


if __name__ == "__main__":
    main()
