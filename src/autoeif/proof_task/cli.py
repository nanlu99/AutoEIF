"""``autoeif proof-task emit|splice|check``: the provider-agnostic intake of the target-derivative proof task."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def register(sub) -> None:
    pt = sub.add_parser(
        "proof-task",
        help="target-derivative proof task: emit the frozen theorem; check a proof of it "
             "(an LLM or any prover writes the proof, the Lean kernel decides)")
    ps = pt.add_subparsers(dest="proof_task_command", required=True)

    e = ps.add_parser(
        "emit", help="write the frozen statement, its hash, a prover brief and task.json",
        description="Generate the target-derivative theorem for a typed spec of one of the four "
                    "covered kinds (incremental propensity mean, single-time modified treatment "
                    "policy mean, 1/3-quantile threshold root, factorized model with a known "
                    "mechanism) from the spec and AutoEIF's own default certificate. Refuses, "
                    "with the reason, anything the templates do not cover.")
    e.add_argument("--spec", required=True, help="path to a JSON specification")
    e.add_argument("--out-dir", required=True, help="task directory to write")
    e.set_defaults(func=_cmd_emit)

    sp = ps.add_parser(
        "splice", help="write Proof.lean = the frozen text before the region + your region file + the frozen text after it",
        description="Convenience for a prover: the frozen statement with the proof region replaced "
                    "by the contents of --region. The result is what `check` expects; nothing is "
                    "verified here.")
    sp.add_argument("--task", required=True, help="task directory written by `proof-task emit`")
    sp.add_argument("--region", required=True, help="file holding the proof region (the text between the frozen parts)")
    sp.add_argument("--out", required=True, help="where to write Proof.lean")
    sp.set_defaults(func=_cmd_splice)

    c = ps.add_parser(
        "check", help="accept or reject a proposed Proof.lean against the task of a spec",
        description="The task directory is NOT trusted. With --spec the task is regenerated from the "
                    "spec and the directory must equal it; the file is then accepted only if everything "
                    "outside the proof region is byte-identical to that statement AND AutoEIF's "
                    "runner accepts it (compile, kernel replay, declared type re-elaborated outside the "
                    "file, axiom allow-list, candidate and derivative bound) in a sandbox. Needs the "
                    "pinned Lean environment and about 7 GB of free memory (a check takes several "
                    "minutes). Without --spec only --lint is "
                    "possible: a dry check that never says ACCEPTED and yields no scope. Exit codes: "
                    "0 accepted; 1 not accepted (the proof or the task is rejected); 2 usage or "
                    "unreadable task; 3 nothing was decided (toolchain missing, timeout, no sandbox); "
                    "4 lint passed (not a verdict).")
    c.add_argument("--task", required=True, help="task directory written by `proof-task emit`")
    c.add_argument("--proof", required=True, help="the proposed Proof.lean")
    c.add_argument("--spec", help="the JSON specification the task was emitted from; the task is "
                                  "regenerated from it (required for a verdict)")
    c.add_argument("--lint", action="store_true",
                   help="without --spec: only lint the file against the directory (never ACCEPTED)")
    c.add_argument("--json", action="store_true", help="print the machine-readable result")
    c.add_argument("--timeout", type=int, default=3600, help="seconds for the compile and for the audit")
    c.set_defaults(func=_cmd_check)


def _cmd_emit(args: argparse.Namespace) -> int:
    from ..cli import _load_spec
    from ..spec import SpecError
    from .model import TaskRefusal
    from .task import build_task, write_task

    try:
        spec = _load_spec(args.spec, None)
        task = build_task(spec)
    except (SpecError, TaskRefusal) as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2
    out = write_task(task, args.out_dir)
    f = task.frozen
    print(f"wrote {out}/ (kind {f.kind}; task {task.task_sha256[:16]}; statement sha256 {task.statement_sha256})")
    for note in f.notes:
        print(f"note: {note}")
    print(f"next: give {out}/PROVER_BRIEF.md and {out}/Statement.lean to a prover, then "
          f"`autoeif proof-task check --spec {args.spec} --task {out} --proof Proof.lean`")
    return 0


def _cmd_splice(args: argparse.Namespace) -> int:
    from .task import TaskError, load_task

    try:
        task = load_task(args.task)
        region = Path(args.region).read_bytes()
    except (TaskError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    Path(args.out).write_bytes(task.prefix + region + task.suffix)
    print(f"wrote {args.out} ({len(task.prefix) + len(region) + len(task.suffix)} bytes); "
          f"now: autoeif proof-task check --spec <spec.json> --task {args.task} --proof {args.out}")
    return 0


def _cmd_check(args: argparse.Namespace) -> int:
    from ..cli import _load_spec
    from ..spec import SpecError
    from .task import TaskError, check_proof

    spec = None
    if args.spec:
        try:
            spec = _load_spec(args.spec, None)
        except SpecError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
    elif not args.lint:
        print("error: a verdict needs the spec the task was emitted from (--spec SPEC.json); the task "
              "directory alone is not trusted. Use --lint for a dry check that never accepts.",
              file=sys.stderr)
        return 2
    try:
        res = check_proof(args.task, args.proof, spec=spec, timeout=args.timeout)
    except TaskError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(res.to_dict(), indent=2, ensure_ascii=False))
    else:
        for s in res.stages:
            print(f"  [{s['result']}] {s['step']}" + (f" -- {s['detail']}" if s.get("detail") and s["result"] != "PASS" else ""))
        if res.accepted:
            print(f"ACCEPTED: the Lean kernel accepted the proof (task {res.task_sha256[:16]} regenerated from "
                  f"the spec, scope {res.scope_value}, proof_body: proposal, axioms {res.axioms}, "
                  f"contained: {res.containment})")
        elif res.lint:
            print(("LINT OK (NOT a verdict): " if res.lint_ok else "LINT FAILED: ") + res.reason)
        else:
            print(f"NOT ACCEPTED: {res.reason}")
    if res.accepted:
        return 0
    if res.lint:
        return 4 if res.lint_ok else 1
    return 3 if res.unavailable else 1
