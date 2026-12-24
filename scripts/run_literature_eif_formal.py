#!/usr/bin/env python3
"""Layer 6 — the Lean/StatLean certification axis, run on its own.

Separate from the symbolic/numerical runner for two reasons. A certificate takes
roughly twelve minutes, so folding it into the main run would make the corpus
unusable interactively. And its coverage is deliberately narrow — only the typed
surface has proof routes at all — so a single "verified" column next to cases
that never had a route would misrepresent the whole corpus.

What is reported, per the project's trust model (``docs/trust-model.md``)
----------------------------------------------------------------------------
In the core certificate Ψ → DΨ is a **compiler** step; Lean begins at the compiled derivative.
So this script never reports "Lean proved the EIF of the estimand". It reports
each link separately, exactly as ``ProofScope`` records it:

* ``lean_typechecked``            — did the kernel accept the file at all
* ``candidate_representation``    — is the candidate bound to the representer
* ``functional_derivative_lean``  — what, if anything, was proved about Ψ → DΨ
* ``tangent_connection``          — is the declared model tied to the Lean tangent space
* ``candidate_membership``        — does the candidate lie in / project onto it
* ``certified_eif_relative_to_compiled_derivative`` — the single core boolean
* ``axiom_audit``                 — no ``sorryAx``, and which axioms were used

A case with no encoded route returns ``FORMAL_VERIFICATION_UNSUPPORTED`` **with
a reason**, which is a finding about coverage, not a failure.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

import _provenance  # noqa: E402

from benchmarks.literature_eif.harness.paths import RESULTS_DIR  # noqa: E402
from benchmarks.literature_eif.harness.runner import load_case  # noqa: E402
from benchmarks.literature_eif.harness.schema import Manifest  # noqa: E402
from benchmarks.literature_eif.harness.status import EntrySurface  # noqa: E402

FORMAL_DIR = RESULTS_DIR / "_formal"


def _run_isolated(worker, items, *, jobs: int):
    """One fresh interpreter per item; compiler registries are process-global.

    Reusing a worker sequentially also leaks registry state. A single-item
    chunk and worker lifetime keep each derivation independent on Python 3.10+.
    """
    with multiprocessing.get_context("spawn").Pool(
            processes=max(1, jobs), maxtasksperchild=1) as pool:
        return pool.map(worker, items, chunksize=1)


def _scope_fields(result: Any) -> Dict[str, Any]:
    """Every certification link, separately. Never collapsed to one word."""
    scope = getattr(result, "proof_scope", None)
    formal = getattr(result, "formal", None)
    out: Dict[str, Any] = {
        "verdict": getattr(result, "verdict", ""),
        "route": getattr(result, "route", ""),
        "route_unsupported_reason": getattr(result, "route_unsupported_reason", ""),
    }
    if formal is not None:
        try:
            fd = formal.to_dict()
        except Exception:
            fd = {}
        for key in ("status", "type_checked", "candidate_bound", "derivative_bound",
                    "contained", "axioms", "lean_toolchain", "statlean_rev",
                    "certificate_sha256", "artifact_path", "reason", "returncode"):
            if key in fd:
                out[f"formal.{key}"] = fd[key]
    if scope is not None:
        try:
            sd = scope.to_dict()
        except Exception:
            sd = {}
        for key, value in sd.items():
            out[f"scope.{key}"] = value
    return out


def run_one(benchmark_id: str) -> Dict[str, Any]:
    from autoeif.pipeline import run
    from autoeif.spec import ProblemSpec

    man = Manifest.load(RESULTS_DIR.parent / "manifest.yaml")
    row = man.by_id(benchmark_id)
    payload: Dict[str, Any] = {"benchmark_id": benchmark_id,
                               "started_at": time.time()}

    if row.entry_surface != EntrySurface.TYPED_SPEC:
        payload.update(
            skipped=True,
            reason=(f"entry surface {row.entry_surface.value!r} has no Lean route: "
                    f"only the typed ProblemSpec surface produces a canonical IR "
                    f"node, which is what certificate generation starts from"),
            finished_at=time.time(),
        )
    else:
        case_def = load_case(row)
        spec = ProblemSpec.from_dict(
            json.loads((REPO / case_def.spec_path).read_text(encoding="utf-8"))
        )
        t0 = time.perf_counter()
        try:
            result = run(spec, skip_formal=False,
                         artifact_dir=FORMAL_DIR / "_artifacts" / benchmark_id)
            payload.update(_scope_fields(result))
        except Exception as exc:
            payload["error"] = f"{type(exc).__name__}: {exc}"
        payload["seconds"] = time.perf_counter() - t0
        payload["finished_at"] = time.time()

    _provenance.stamp(payload, REPO)
    FORMAL_DIR.mkdir(parents=True, exist_ok=True)
    (FORMAL_DIR / f"{benchmark_id}.json").write_text(
        json.dumps(payload, indent=2, default=str), encoding="utf-8")
    print(f"{benchmark_id:28} {payload.get('verdict', payload.get('reason', 'skipped'))[:70]}")
    return payload


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", metavar="ID")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--merge", action="store_true")
    args = ap.parse_args()

    man = Manifest.load(RESULTS_DIR.parent / "manifest.yaml")
    ids: List[str] = []
    if args.only:
        ids = [args.only]
    elif args.all:
        ids = [r.benchmark_id for r in man.rows]

    if ids:
        _run_isolated(run_one, ids, jobs=args.jobs)

    if args.merge or args.all:
        shards = [(r.benchmark_id, FORMAL_DIR / f"{r.benchmark_id}.json")
                  for r in man.rows]
        present = [(a, b) for a, b in shards if b.is_file()]
        problems = _provenance.identity_problems(
            present, repo=REPO,
            rerun="python scripts/run_literature_eif_formal.py --only {label}")
        if problems:
            print(_provenance.format_refusal(problems), file=sys.stderr)
            raise SystemExit("REFUSING TO MERGE stale formal shards.")
        out = FORMAL_DIR.parent / "formal_baseline.json"
        out.write_text(json.dumps({
            "_provenance": _provenance.merged_provenance(present, repo=REPO),
            "results": {a: json.loads(b.read_text(encoding="utf-8"))
                        for a, b in present},
        }, indent=2, default=str), encoding="utf-8")
        print(f"wrote {out.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
