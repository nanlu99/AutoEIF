"""Parse raw replies of one model with the SHIPPED parser, store unique typed specs, emit the kernel queue.

usage: python -m experiments.module_replacement.d_prepare TAG [VARIANT ...]   (work directory $MR_WORK, default ./work)
reads  $MR_RAW/D-<variant>/TAG/<case>__r<rep>.json  (the output of collect.py; MR_RAW defaults to ./runs)
writes work/parsed/TAG/<variant>.jsonl, work/kernel/specs/<key>.json, work/kernel/queue/TAG-<stamp>.txt
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

from autoeif import nl

from .reply_parse import read_reply

ROOT = Path(os.environ.get("MR_WORK", "work")).resolve()
RAW = Path(os.environ.get("MR_RAW", "runs")).resolve()


def spec_key(d: dict) -> str:
    d = {k: v for k, v in d.items() if k != "_comment"}
    return hashlib.sha256(json.dumps(d, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:20]


def first_json_object(text: str):
    """Secondary 'lenient' reading: the first balanced {...} that parses as JSON with a valid status."""
    dec = json.JSONDecoder()
    i = text.find("{")
    while i != -1:
        try:
            obj, _ = dec.raw_decode(text[i:])
            if isinstance(obj, dict) and obj.get("status") in ("ok", "needs_clarification", "out_of_scope"):
                return obj
        except Exception:  # noqa: BLE001
            pass
        i = text.find("{", i + 1)
    return None


def main():
    tag = sys.argv[1]
    variants = sys.argv[2:] or sorted(p.parent.name[2:] for p in RAW.glob("D-*/" + tag) if p.is_dir())
    variants = variants + [v + "_first" for v in variants if v.endswith("R") and v + "_first" not in variants]
    (ROOT / "kernel" / "specs").mkdir(parents=True, exist_ok=True)
    queue = []
    for v in variants:
        rows = []
        # pseudo-variant "<V>_first": the FIRST reply of every attempt of repair variant <V> (before any repair round),
        # i.e. what the same attempt would have delivered with the strict parser and no repair (added for the
        # "gains only from the scaffold" question; same raw files, same kernel).
        first_only = v.endswith("_first")
        rawv = v[:-6] if first_only else v
        for f in sorted((RAW / ("D-" + rawv) / tag).glob("*.json")):
            r = json.loads(f.read_text())
            if first_only:
                r0 = (r.get("rounds") or [r])[0]
                r = {**r, **{k: r0[k] for k in ("content", "finish_reason", "ok", "usage") if k in r0}, "complete": r0.get("ok", r.get("complete"))}
                if "ok" in r0 and not r0["ok"]:
                    r["complete"] = False
            row = {"model": tag, "variant": v, "case": r["case"], "rep": r["rep"], "raw": str(f.relative_to(RAW)),
                   "finish_reason": r.get("finish_reason"), "usage": r.get("usage")}
            if not r.get("complete") or (r.get("ok") is False):
                row.update(status="request_error", detail=str(r.get("error"))[:300])
                rows.append(row); continue
            content = r.get("content") or ""
            status, detail, spec = read_reply(content)
            if r.get("finish_reason") == "length" and status in ("empty", "not_json", "bad_status"):
                status = "truncated"
            row.update(status=status, detail=detail)
            # secondary lenient reading, only where the strict parser refused the reply text
            if status in ("not_json", "bad_status", "truncated"):
                obj = first_json_object(content)
                if obj is not None:
                    ls, ld, lspec = read_reply(json.dumps(obj))
                    row.update(lenient_status=ls, lenient_detail=ld)
                    if ls == "valid_spec":
                        k = spec_key(lspec); row["lenient_spec_key"] = k
                        p = ROOT / "kernel" / "specs" / f"{k}.json"
                        if not p.exists():
                            p.write_text(json.dumps({kk: vv for kk, vv in lspec.items() if kk != "_comment"}, indent=1, ensure_ascii=False))
                        queue.append(k)
            if status == "valid_spec":
                k = spec_key(spec); row["spec_key"] = k
                p = ROOT / "kernel" / "specs" / f"{k}.json"
                if not p.exists():
                    p.write_text(json.dumps({kk: vv for kk, vv in spec.items() if kk != "_comment"}, indent=1, ensure_ascii=False))
                queue.append(k)
            elif spec is not None:
                row["invalid_spec"] = spec
            rows.append(row)
        out = ROOT / "parsed" / tag / f"{v}.jsonl"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows))
        from collections import Counter
        print(tag, v, len(rows), dict(Counter(x["status"] for x in rows)))
    todo = []
    # one kernel task per spec across ALL models (two concurrent arrays writing the same spec would corrupt a summary):
    # kernel/queued.txt records every key ever put in a queue; a key already there is never queued again.
    qf = ROOT / "kernel" / "queued.txt"
    already = set(qf.read_text().split()) if qf.exists() else set()
    for k in dict.fromkeys(queue):
        s = ROOT / "kernel" / "runs" / k / "summary.json"
        if not s.exists() and k not in already:
            todo.append(k)
    if todo:
        with open(qf, "a") as fh:
            fh.write("".join(k + "\n" for k in todo))
    if todo:
        (ROOT / "kernel" / "queue").mkdir(parents=True, exist_ok=True)
        q = ROOT / "kernel" / "queue" / f"{tag}-{time.strftime('%Y%m%dT%H%M%S', time.gmtime())}.txt"
        q.write_text("".join(f"{ROOT}/kernel/specs/{k}.json {ROOT}/kernel/runs/{k}\n" for k in todo))
        print("QUEUE", q.relative_to(ROOT), len(todo))
    else:
        print("QUEUE none")


if __name__ == "__main__":
    main()
