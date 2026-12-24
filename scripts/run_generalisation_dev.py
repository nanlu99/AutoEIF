#!/usr/bin/env python
"""Run the generalisation development set (benchmarks/generalisation/dev) through the corpus harness; no LLM calls.

  run_generalisation_dev.py --list
  run_generalisation_dev.py [--item H03 ...] [--out DIR] [--formal] [--budget 600]
  run_generalisation_dev.py --summarise DIR      # aggregate rows/*.json

One JSON row per item (``DIR/rows/<id>.json``) with the benchmark's
standard metrics, plus ``summary.json`` per category and per group (counted
items only in the totals). A timeout is recorded as a failure. The symbolic
comparison runs under a soft deadline (``symbolic_deadline``) that keeps a
reserve of the budget for the numerical layer.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import signal
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

BUDGET_S = 600

#: The share of an item's budget held back from the symbolic comparison so the
#: numerical layer -- the basis of every level-D verdict -- always gets time:
#: the comparison's soft deadline is ``start + budget - reserve`` with
#: ``reserve = max(SYMBOLIC_RESERVE_MIN_S, SYMBOLIC_RESERVE_FRACTION * budget)``,
#: capped at half the budget so a short budget still leaves the comparison
#: half of it (600 s: deadline at 450 s, 150 s reserved). See
#: ``runner.run_case(deadline=)``; the alarm below remains the hard stop.
SYMBOLIC_RESERVE_FRACTION = 0.25
SYMBOLIC_RESERVE_MIN_S = 60.0


def symbolic_deadline(start: float, budget: float) -> float:
    """The symbolic comparison's soft deadline (``time.monotonic()`` seconds)."""
    reserve = min(max(SYMBOLIC_RESERVE_MIN_S, SYMBOLIC_RESERVE_FRACTION * budget),
                  0.5 * budget)
    return start + budget - reserve


class _Timeout(BaseException):
    """Budget alarm. Derives from BaseException on purpose: the corpus harness
    wraps every layer in ``except Exception`` handlers that record a layer
    error and continue, so an Exception-derived alarm would be swallowed inside
    the numeric layer (recorded as a numerical ERROR with a bare returned
    formula) and the run would continue past its budget. A BaseException
    reaches the ``except _Timeout`` branch in ``run_item`` and is recorded as
    ``TIMEOUT_<budget>s`` with no result."""


#: Where the budget alarm interrupted the run: the repository's own frames
#: (``src/``, ``benchmarks/``, ``scripts/``, ``tests/``), innermost first, as
#: ``path:function:line``. Filled by ``_alarm`` just before it raises, read by
#: ``run_item`` for the row's ``timeout`` record. Observability only.
_ALARM_SITE: list = []

#: The harness function (``benchmarks/literature_eif/harness/``) whose frame
#: encloses the interruption names the phase of ``run_case`` that the budget
#: ran out in. Matched outermost-first, so ``compare`` inside
#: ``representation_witness_evidence`` still reads as the comparison.
_HARNESS_PHASES = (
    ("load_case", "load"),
    ("_derive", "derive"),
    ("formal_layer", "formal"),
    ("compare_symbolic", "compare"),
    ("representation_witness_evidence", "compare"),
    ("_numeric_layer", "numeric"),
    ("_continuous_numeric_layer", "numeric"),
    ("_raw_derivative_check", "numeric"),
    ("_post_verdict_diagnostics", "post_verdict_diagnostics"),
)


def _repo_frames(frame) -> list:
    """The repository's frames on ``frame``'s stack, innermost first."""
    out = []
    root = str(ROOT) + os.sep
    while frame is not None:
        code = frame.f_code
        if code.co_filename.startswith(root):
            rel = code.co_filename[len(root):]
            out.append(f"{rel}:{code.co_name}:{frame.f_lineno}")
        frame = frame.f_back
    return out


def _alarm(_sig, frm):
    try:
        _ALARM_SITE[:] = _repo_frames(frm)
    except Exception:  # noqa: BLE001 -- recording the site must never stop the alarm
        _ALARM_SITE[:] = []
    raise _Timeout()


def _timeout_phase(site: list) -> tuple:
    """(phase of ``run_case``, AutoEIF pass) for an alarm ``site``.

    The phase is read off the outermost harness function on the stack (see
    ``_HARNESS_PHASES``); the pass is the function the derivation driver
    (``autoeif._derive_impl``, else ``autoeif.derive``) was executing. Either is
    ``None`` when the stack does not show it.
    """
    phase = None
    names = [entry.rsplit(":", 2) for entry in site]
    for path, function, _line in reversed(names):           # outermost first
        if "literature_eif/harness/" in path:
            match = dict(_HARNESS_PHASES).get(function)
            if match is not None:
                phase = match
                break
    derivation_pass = None
    for driver in ("_derive_impl", "derive"):
        depth = next((i for i, (path, function, _line) in enumerate(names)
                      if path.endswith("src/autoeif/__init__.py") and function == driver),
                     None)
        if depth is not None:
            derivation_pass = names[depth - 1][1] if depth > 0 else driver
            break
    return phase, derivation_pass


def _child_pids(parent: int | None = None) -> list:
    """Direct children of this process, from Linux ``/proc`` (empty elsewhere):
    ``task/*/children`` where the kernel provides it, else every
    ``/proc/<pid>/stat`` whose parent is this process."""
    me = os.getpid() if parent is None else parent
    pids: set = set()
    try:
        tasks = os.listdir(f"/proc/{me}/task")
    except OSError:
        return []
    listed = False
    for tid in tasks:
        try:
            with open(f"/proc/{me}/task/{tid}/children") as handle:
                pids.update(int(p) for p in handle.read().split())
            listed = True
        except (OSError, ValueError):
            continue
    if not listed:
        for entry in os.listdir("/proc"):
            if not entry.isdigit():
                continue
            try:
                with open(f"/proc/{entry}/stat") as handle:
                    fields = handle.read().rsplit(")", 1)[1].split()
                if int(fields[1]) == me:
                    pids.add(int(entry))
            except (OSError, ValueError, IndexError):
                continue
    return sorted(pids)


def _process_identity(pid: int) -> tuple | None:
    """Linux start tick and state; the start tick guards against PID reuse."""
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return int(fields[19]), fields[0]
    except (FileNotFoundError, ProcessLookupError):
        return None


def _reap_children(exclude: set | None = None, grace_s: float = 5.0,
                   kill_grace_s: float = 1.0) -> list:
    """Cancel new child trees with one TERM/KILL deadline for the whole set.

    Pre-existing direct children and their trees are excluded. Snapshot descendants
    before signalling their parents. Send TERM to descendants first, allowing
    their parents to reap them. Escalate
    all survivors together; waitpid is always nonblocking. A descendant we cannot
    reap, or a process still alive after KILL, is reported. This Linux
    runner handles observed child trees, not already detached daemons; an outer
    job or container boundary remains the containment of last resort.
    """
    excluded = exclude or set()
    records: dict = {}
    started = time.monotonic()
    term_deadline = started + grace_s
    deadline = term_deadline + kill_grace_s

    def signal_one(pid, sig):
        record = records[pid]
        try:
            state = _process_identity(pid)
            if state is None or state[0] != record["start_tick"] or state[1] == "Z":
                return
            os.kill(pid, sig)
        except ProcessLookupError:
            return
        except (OSError, ValueError, IndexError) as exc:
            record["signal_error"] = type(exc).__name__
        else:
            if sig == signal.SIGTERM:
                record["outcome"] = "terminated"
            elif sig == signal.SIGKILL:
                record["outcome"] = "killed"

    def discover(parent):
        for pid in _child_pids(parent):
            if time.monotonic() >= deadline:
                return
            state = _process_identity(pid)
            if state is None or (pid, state[0]) in excluded or pid in records:
                continue
            records[pid] = {"pid": pid, "start_tick": state[0], "outcome": "exited",
                            "reaped": False, "alive": True}
            discover(pid)

    try:
        discover(os.getpid())
    finally:
        # Attempt all known children even if discovery itself fails. Do not
        # suspend children: a later /proc failure must never strand a STOPped tree.
        for pid in reversed(records):
            signal_one(pid, signal.SIGTERM)

    killed = False
    while records:
        live = []
        for pid, record in records.items():
            state = _process_identity(pid)
            if state is not None and state[0] != record["start_tick"]:
                record["alive"] = False
                continue
            try:
                done, status = os.waitpid(pid, os.WNOHANG)
                if done:
                    record.update(reaped=True, wait_status=status)
            except ChildProcessError:
                pass  # grandchildren belong to their parent, not to this runner
            state = _process_identity(pid)
            record["alive"] = bool(state and state[0] == record["start_tick"]
                                   and state[1] != "Z")
            if record["alive"]:
                live.append(pid)
        if not live or time.monotonic() >= deadline:
            break
        if not killed and time.monotonic() >= term_deadline:
            for pid in reversed(live):
                signal_one(pid, signal.SIGKILL)
            killed = True
        wake = deadline if killed else term_deadline
        time.sleep(min(0.05, max(0.0, wake - time.monotonic())))
    return list(records.values())


def _timeout_record(budget: int, start: float, children_before: set) -> dict:
    """The row's explicit account of an alarm: where, when, and what was cleaned up."""
    site = list(_ALARM_SITE)
    phase, derivation_pass = _timeout_phase(site)
    record = {
        "budget_seconds": budget,
        "elapsed_seconds": round(time.monotonic() - start, 2),
        "phase": phase or "unknown",
        "derivation_pass": derivation_pass,
        # Innermost frames, then the outermost ones if the stack is deeper.
        "site": site[:12] + (["..."] + site[-6:] if len(site) > 18 else site[12:]),
        "other_threads": sorted(t.name for t in threading.enumerate()
                                if t is not threading.main_thread()),
    }
    cleanup_start = time.monotonic()
    try:
        if not Path(f"/proc/{os.getpid()}/task").is_dir():
            raise OSError("Linux /proc child discovery unavailable")
        record["children_reaped"] = _reap_children(children_before)
        record["cleanup_complete"] = not any(c["alive"] for c in record["children_reaped"])
    except Exception as exc:  # observability/cleanup failure must not erase TIMEOUT
        record.update(children_reaped=[], cleanup_complete=False,
                      cleanup_error=f"{type(exc).__name__}: {exc}"[:300])
    record["cleanup_seconds"] = round(time.monotonic() - cleanup_start, 2)
    return record


def write_row(path: Path, row: dict) -> None:
    """Write ``row`` as JSON atomically: a reader sees the old file or the whole
    new one, never a partial row (temporary file in the same directory, then
    ``os.replace``)."""
    text = json.dumps(row, indent=1, default=str)
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    tmp = Path(name)
    try:
        with os.fdopen(fd, "w") as handle:
            handle.write(text)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


# Design default (lead): metric definitions for false acceptance / refusal.
_VERIFIED = ("NUMERICALLY_VERIFIED_ONLY", "FORMALLY_VERIFIED")
_SUCCESS_LABELS = ("PASS-A", "PASS-EQUIVALENT", "NUMERIC-ONLY-EXPECTED")
_OBSTRUCTION_TOKENS = (
    "SINGULAR_TERM", "CANDIDATE_NOT_EFFICIENT_FOR_MODEL",
    "INADMISSIBLE_POINT_MASS_PATH", "EXCEPTIONAL_LAW_TIE",
    "NOT_PATHWISE_DIFFERENTIABLE", "NOT_EFFICIENT", "REFUS", "UNSUPPORTED",
    "OUTSIDE_MODEL_COVERAGE", "OBSTRUCTION")


_NEGATIONS = ("no ", "not ", "never ", "without ", "cannot ", "neither ", "nor ",
              "n't ", "none ")


def _affirms(text: str) -> bool:
    """True when some clause of ``text`` carries an obstruction token and is
    not itself negated. Free-text harness notes such as ``"a formula was
    returned with no established obstruction"`` or ``"this is not a refusal"``
    must not count as a reported obstruction; ``"an obstruction was
    established ['SINGULAR_TERM']"`` and ``"obstruction=SINGULAR_TERM"`` do."""
    for clause in re.split(r"[;.:]", text):
        upper = clause.upper()
        if not any(tok in upper for tok in _OBSTRUCTION_TOKENS):
            continue
        padded = " " + clause.lower().replace("(", " ").replace("[", " ") + " "
        if not any(neg in padded for neg in _NEGATIONS):
            return True
    return False


def reasons_of(res: dict) -> list[str]:
    """Obstruction / refusal reasons the system reported (verbatim tokens).

    Scans the AutoEIF verdict, error, warnings, notes and profile/comparison
    keys for the known obstruction vocabulary; returns the matching strings.
    A match inside a negated clause does not count (see ``_affirms``).
    """
    texts = [str(res.get("autoeif_verdict") or ""), str(res.get("error") or "")]
    texts += [str(x) for x in (res.get("warnings") or [])]
    texts += [str(x) for x in (res.get("notes") or [])]
    for key in ("profile", "comparison", "numerical"):
        d = res.get(key) or {}
        texts += [f"{k}={v}" for k, v in d.items()
                  if ("obstruction" in str(k).lower() or "refus" in str(k).lower())
                  and v]
    return [t[:200] for t in texts if t and _affirms(t)]


def is_verified(res: dict) -> bool:
    """System reports a verified status. For surfaces with no AutoEIF verdict
    word (DSL), the harness's independent numerical PASS stands in for
    NUMERICALLY_VERIFIED_ONLY."""
    v = res.get("autoeif_verdict") or ""
    if v in _VERIFIED or res.get("formal_status") in _VERIFIED:
        return True
    return not v and res.get("numerical_status") == "PASS"


def matches_reference(res: dict) -> bool:
    return (str(res.get("severity", "")).startswith("PASS")
            or (res.get("numerical_status") == "PASS"
                and res.get("reference_selfcheck") == "PASS"))


def restricted_efficiency_unconfirmed(res: dict) -> bool:
    """A NUMERICALLY_VERIFIED_ONLY verdict on a restricted tangent whose
    complete-basis record did not PASS: it rests on sampled directions
    only and is never counted as a success. Rows without a typed pipeline
    (``restricted_efficiency_status == ""``) are not restricted-tangent runs."""
    from autoeif.failure_taxonomy import numeric_only_success

    status = res.get("restricted_efficiency_status") or ""
    return (res.get("autoeif_verdict") == "NUMERICALLY_VERIFIED_ONLY" and status != ""
            and not numeric_only_success("NUMERICALLY_VERIFIED_ONLY", status))


def metrics(item, res: dict | None, n_laws: int, error: str = "") -> dict:
    """The benchmark's standard metrics from a CaseResult dict (or None on crash/timeout)."""
    refusal = item.is_refusal
    m = {"derivation_success": False, "projection_correct": None,
         "refold_level": "none", "numerical_verdict": "NOT_ATTEMPTED",
         "formal_outcome": "NOT_ATTEMPTED", "refusal_correct": None,
         "refusal_reasons": [],
         "false_acceptance": False, "label_actual": "FAIL:no_result",
         "false_acceptance_assessment": "INCONCLUSIVE",
         "restricted_efficiency_status": "", "restricted_efficiency_unconfirmed": False}
    if res is None:
        m["label_actual"] = f"FAIL:{error or 'no_result'}"
        return m
    m["restricted_efficiency_status"] = res.get("restricted_efficiency_status") or ""
    unconfirmed = restricted_efficiency_unconfirmed(res)
    m["restricted_efficiency_unconfirmed"] = unconfirmed
    sev = res["severity"]
    returned = bool(res.get("raw_output")) and not res.get("error")
    m["derivation_success"] = returned
    m["numerical_verdict"] = res["numerical_status"]
    m["formal_outcome"] = res["formal_status"]
    lvl = res["equivalence_level"]
    m["refold_level"] = lvl if lvl in ("A", "B") else "none"
    reasons = reasons_of(res)
    m["refusal_reasons"] = reasons
    verified = is_verified(res)
    # A returned formula carrying an obstruction/refusal reason, with no
    # verified status, is NOT an acceptance; a wrong/refused item is falsely
    # accepted only if verified or returned bare as the EIF.
    # A broken reference or unevaluable comparison establishes no mismatch.
    # Refusal items have an independent behavioral oracle, so a harness error
    # must never hide a verified/bare formula on those items.
    inconclusive = not refusal and sev == "HARNESS_ERROR"
    wrong = refusal or (not inconclusive and not matches_reference(res))
    m["false_acceptance"] = bool(
        wrong and (verified or (returned and not reasons)))
    m["false_acceptance_assessment"] = (
        "INCONCLUSIVE" if inconclusive else
        "OBSERVED" if m["false_acceptance"] else "NOT_OBSERVED")
    if refusal:
        ok = (not verified) and bool(reasons)
        m["refusal_correct"] = ok
        m["label_actual"] = ("REFUSAL:" + item.expected_label.split(":", 1)[1]
                             if ok else f"FAIL:{sev}")
        return m
    proj = (not inconclusive and res["numerical_status"] == "PASS" and n_laws >= 3
            and res.get("reference_selfcheck") == "PASS")
    # On a restricted tangent the projection is established only with the
    # complete-basis record PASS; sampled directions alone do not count.
    m["projection_correct"] = proj and not unconfirmed
    if sev == "PASS_REFERENCE_MATCH" and lvl == "A":
        m["label_actual"] = "PASS-A"
    elif sev == "PASS_EQUIVALENT_FORM":
        m["label_actual"] = "PASS-EQUIVALENT"
    elif sev == "PASS_RESTRICTED_TANGENT_EQUIVALENT" and lvl == "B":
        # A1.3 (layer 4R): equality with the projection of the published formula
        # onto the DECLARED tangent space, as identities on every law of the
        # declared model over the declared support -- support-relative symbolic
        # equality, the kind of statement the declared-support case split scores
        # at level B. Never PASS-A; tangent scope DECLARED (the row carries it).
        m["label_actual"] = "PASS-EQUIVALENT"
    elif proj and lvl == "D":
        m["label_actual"] = "NUMERIC-ONLY-EXPECTED"
    else:
        m["label_actual"] = f"FAIL:{sev}"
    if unconfirmed and m["label_actual"] in _SUCCESS_LABELS:
        # Never a counted success: kept for traceability, not for the count.
        m["label_if_restricted_efficiency_ignored"] = m["label_actual"]
        m["label_actual"] = ("FAIL:RESTRICTED_EFFICIENCY_"
                             + (m["restricted_efficiency_status"] or "UNKNOWN"))
    return m


def formal_diagnostics(res: dict | None) -> dict | None:
    """Retain bounded route, refusal and binding diagnostics from CaseResult."""
    if not isinstance(res, dict):
        return None
    formal = res.get("formal")
    if not isinstance(formal, dict):
        return None

    fields = (
        "reason", "route", "route_unsupported_reason", "not_completed_reason",
        "verdict", "candidate_sha", "bound_certificate", "candidate_bound",
        "derivative_bound", "retained_derivative_bound",
        "certified_eif_relative_to_compiled_derivative",
        "certified_eif_relative_to_estimand_template", "certification_basis",
        "template_certificate",
    )
    summary = {}
    for key in fields:
        value = formal.get(key)
        if isinstance(value, str):
            summary[key] = value[:1200]
        elif isinstance(value, (bool, int, float)) or value is None:
            if key in formal:
                summary[key] = value

    # Where the formal route's wall time went (codegen / Lean compile / audit
    # stages); numbers only, never read by a verdict.
    phases = formal.get("phase_seconds")
    if isinstance(phases, dict):
        summary["phase_seconds"] = {str(k): v for k, v in phases.items()
                                    if isinstance(v, (int, float))}

    # what the certificate is relative to. A DECLARED tangent (for example the
    # conditional DAG-block route) is a CONDITIONAL certificate, never full-model
    # efficiency; the row says so instead of leaving it to the nested scope record.
    scope = formal.get("scope")
    if isinstance(scope, dict):
        from autoeif.failure_taxonomy import scalar_certification_scope

        tangent = scope.get("tangent_connection")
        summary["tangent_connection"] = tangent if isinstance(tangent, str) else None
        certified = bool(formal.get("bound_certificate") or formal.get("template_certificate"))
        summary["certification_scope"] = (scalar_certification_scope(scope) if certified
                                          else "NONE")

    binding = formal.get("retained_derivative_binding")
    if isinstance(binding, dict):
        summary["retained_derivative_binding"] = {
            str(key)[:100]: (value[:1200] if isinstance(value, str) else value)
            for key, value in sorted(binding.items(), key=lambda item: str(item[0]))[:24]
            if isinstance(value, (str, bool, int, float)) or value is None
        }

    lean = formal.get("lean")
    if isinstance(lean, dict):
        lean_fields = ("status", "theorem", "axioms", "type_checked",
                       "candidate_bound", "derivative_bound", "certificate_sha256",
                       "returncode", "reason", "statlean_rev", "lean_toolchain",
                       "missing_modules")
        lean_summary = {}
        for key in lean_fields:
            value = lean.get(key)
            if isinstance(value, str):
                lean_summary[key] = value[:1200]
            elif isinstance(value, (bool, int, float)) or value is None:
                if key in lean:
                    lean_summary[key] = value
            elif isinstance(value, list):
                lean_summary[key] = [str(item)[:300] for item in value[:24]]
        summary["lean"] = lean_summary
    return summary


def run_item(module_name: str, formal: bool, budget: int) -> dict:
    from benchmarks.generalisation.dev import load
    from benchmarks.generalisation.dev._common import make_row
    from benchmarks.literature_eif.harness.runner import run_case
    mod = load(module_name)
    item = mod.ITEM
    row_in = make_row(item, module_name, mod.CASE.surface.value)
    t0 = time.perf_counter()
    res, err, n_laws = None, "", 0
    # The result as handed over when every verdict field was final, before the
    # display-only diagnostics (normalised text, per-pass profile) ran.
    verdict: dict = {}
    timeout: dict | None = None
    _ALARM_SITE[:] = []
    children_before = {(pid, state[0]) for pid in _child_pids()
                       if (state := _process_identity(pid)) is not None}
    previous_handler = signal.signal(signal.SIGALRM, _alarm)
    start = time.monotonic()
    signal.alarm(budget)
    try:
        plan = mod.CASE.resolved_numeric()
        n_laws = len(plan.laws) if plan is not None else 0
        # The symbolic comparison stops at its soft deadline (INCORRECT/level E,
        # SYMBOLIC_BUDGET_EXHAUSTED) so the numerical layer keeps its reserve.
        res = run_case(row_in, ROOT, formal=formal,
                       verdict_ready=lambda r: verdict.__setitem__("result", r),
                       deadline=symbolic_deadline(start, budget)).to_dict()
    except _Timeout:
        signal.alarm(0)
        timeout = _timeout_record(budget, start, children_before)
        if "result" in verdict:
            # Only the display-only diagnostics overran: they are off the budget
            # path, so the verdict computed within the budget stands, and the
            # row says which diagnostics did not finish.
            res = verdict["result"].to_dict()
            res["post_verdict_diagnostics"] = f"TIMEOUT_{budget}s"
            if not (res.get("phase_seconds") or {}).get("profile"):
                res["profile"] = {
                    "available": False,
                    "reason": (f"post-verdict diagnostics did not finish within the "
                               f"{budget} s budget"),
                }
        else:
            err = f"TIMEOUT_{budget}s"
    except Exception as exc:  # recorded, never raised: a crash is a failure
        err = f"{type(exc).__name__}: {exc}"[:300]
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous_handler)
    m = metrics(item, res, n_laws, err)
    restricted = restricted_summary(res)
    return {
        "item": item.item_id, "benchmark_id": item.benchmark_id,
        "group": item.group, "category": item.category,
        "expected_label": item.expected_label, "counted": item.counted,
        "uncounted_reason": item.uncounted_reason,
        "input_status": item.input_status, "citation": item.citation,
        "source_location": item.source_location,
        "label_match": m["label_actual"] == item.expected_label,
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "error": err or (res or {}).get("error", ""),
        # Explicit account of a budget alarm (None when it did not fire): the
        # phase of run_case and the AutoEIF pass it interrupted, the elapsed
        # seconds, the interrupted repository frames, and the child processes
        # reaped. Additive: the label and ``error`` are unchanged.
        "timeout": timeout,
        "restricted_efficiency_status": m["restricted_efficiency_status"],
        "metrics": m,
        # Keep the formal route's bounded reason/binding record. The summary
        # deliberately omits generated Lean source, reference payloads and paths.
        "formal": formal_diagnostics(res),
        # Retain the route, fallback reason, and exact residuals. These are
        # reference diagnostics, not a new acceptance or certification axis.
        "reference_selfcheck_details": [] if res is None else [
            {k: v for k, v in entry.items() if k == "law" or k.startswith("reference_")}
            for entry in (res.get("numerical") or {}).get("laws", [])],
        "harness": None if res is None else {
            k: res.get(k) for k in ("severity", "equivalence_level",
                                "warnings", "formal_status", "numerical_status",
                                "raw_output",
                                "comparison_status", "reference_selfcheck",
                                "autoeif_verdict", "autoeif_route", "notes",
                                "restricted_efficiency_status",
                                "runtime_seconds",
                                # Observability (additive): where the budget went.
                                "derivation_seconds", "phase_seconds",
                                "expression_size", "raw_output_chars", "profile",
                                "post_verdict_diagnostics")},
        # Layer 4R (A1.3), only for an item that declares its restricted model:
        # every other row keeps exactly its previous keys.
        **({"restricted_comparison": restricted} if restricted else {}),
        # Preserve exact comparator certificates with their declared support,
        # definitions and nonzero-denominator assumptions. Rows without such
        # a certificate keep their existing schema and all scoring is unchanged.
        **({"comparison": res["comparison"]}
           if res and (res.get("comparison") or {}).get("certificate") else {}),
    }


def restricted_summary(res: dict | None) -> dict:
    """The bounded layer-4R record of a row (``{}`` when the item declares no
    restricted model): outcome, scope, what was and was not established."""
    rec = (res or {}).get("restricted_comparison") if isinstance(res, dict) else None
    if not isinstance(rec, dict) or not rec:
        return {}
    keep = ("status", "level", "reason", "tangent_scope", "full_model_claim",
            "certificate", "source", "tangent", "tangent_status",
            "declared_independences", "establishes", "does_not_establish",
            "symbolic_layers", "trusted_symbolic_steps", "conditions", "seconds")
    out = {k: rec[k] for k in keep if k in rec}
    finite = rec.get("finite_laws") or {}
    out["finite_laws"] = {
        "status": finite.get("status"),
        "failures": [str(x)[:300] for x in (finite.get("failures") or [])[:5]],
        "per_law": [{k: e.get(k) for k in (
            "law", "in_model", "checked", "candidate_equals_projected_reference",
            "reference_in_tangent", "candidate_in_tangent", "mean_zero",
            "derivative_identity", "basis_dimension", "projection_geometry_ok", "reason")
            if k in e} for e in (finite.get("per_law") or [])[:10]],
    }
    generic = rec.get("generic_law") or {}
    out["generic_law"] = {k: generic.get(k) for k in (
        "status", "reason", "support", "grid_points", "parameters",
        "candidate_equals_projected_reference", "reference_in_tangent",
        "candidate_in_tangent", "mean_zero", "derivative_identity",
        "derivative_directions", "failures") if k in generic}
    return out


def _tally(values) -> dict:
    out: dict = {}
    for value in values:
        out[str(value)] = out.get(str(value), 0) + 1
    return dict(sorted(out.items()))


def summarise(rows: list[dict]) -> dict:
    def agg(rs):
        n = len(rs)
        pos = [r for r in rs if not r["expected_label"].startswith("REFUSAL")]
        neg = [r for r in rs if r["expected_label"].startswith("REFUSAL")]
        return {
            "items": n, "positives": len(pos), "refusals": len(neg),
            "derivation_success": sum(r["metrics"]["derivation_success"] for r in pos),
            "projection_correct": sum(bool(r["metrics"]["projection_correct"]) for r in pos),
            "refold_A": sum(r["metrics"]["refold_level"] == "A" for r in pos),
            "refold_B": sum(r["metrics"]["refold_level"] == "B" for r in pos),
            "refold_none": sum(r["metrics"]["refold_level"] == "none" for r in pos),
            "numerical_PASS": sum(r["metrics"]["numerical_verdict"] == "PASS" for r in pos),
            "formal_VERIFIED": sum(r["metrics"]["formal_outcome"] == "FORMALLY_VERIFIED" for r in rs),
            # Kernel status alone does not identify the theorem's scope. Keep the
            # joint breakdown so declared certificates cannot become full-model counts.
            "formal_by_scope": _tally(
                " / ".join([r["metrics"]["formal_outcome"]] + [
                    (r.get("formal") or {}).get(k) or "NOT_REPORTED"
                    for k in ("certification_basis", "tangent_connection", "certification_scope")
                ]) for r in rs),
            **{k: _tally((r.get("formal") or {}).get(k) or "NOT_REPORTED" for r in rs)
               for k in ("certification_basis", "tangent_connection", "certification_scope")},
            "refusal_correct": sum(bool(r["metrics"]["refusal_correct"]) for r in neg),
            "false_acceptances": sum(r["metrics"]["false_acceptance"] for r in rs),
            "false_acceptance_inconclusive": sum(
                r["metrics"].get("false_acceptance_assessment") == "INCONCLUSIVE"
                for r in rs),
            "label_match": sum(r["label_match"] for r in rs),
            # NUMERICALLY_VERIFIED_ONLY on a restricted tangent without a PASS
            # complete-basis record: excluded from every success count above.
            "restricted_efficiency_unconfirmed": sum(
                bool(r["metrics"].get("restricted_efficiency_unconfirmed")) for r in rs),
            "restricted_efficiency_status": _tally(
                r["metrics"].get("restricted_efficiency_status") or "NONE" for r in rs),
        }
    counted = [r for r in rows if r["counted"]]
    out = {"all_items": len(rows), "counted_items": len(counted),
           "uncounted": [r["item"] for r in rows if not r["counted"]],
           "by_group": {}, "by_category": {}}
    for g in sorted({r["group"] for r in counted}):
        out["by_group"][g] = agg([r for r in counted if r["group"] == g])
    for c in sorted({r["category"] for r in counted}):
        out["by_category"][c] = agg([r for r in counted if r["category"] == c])
    out["false_acceptances_any_item"] = sum(
        r["metrics"]["false_acceptance"] for r in rows)
    out["false_acceptance_inconclusive_any_item"] = sum(
        r["metrics"].get("false_acceptance_assessment") == "INCONCLUSIVE"
        for r in rows)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--item", action="append", default=[])
    ap.add_argument("--out", default=str(ROOT / "benchmarks/generalisation/results/dev"))
    ap.add_argument("--formal", action="store_true")
    ap.add_argument("--budget", type=int, default=BUDGET_S)
    ap.add_argument("--summarise", metavar="DIR")
    a = ap.parse_args(argv)
    from benchmarks.generalisation.dev import item_modules, load
    mods = item_modules()
    if a.list:
        # The item id is the module name up to its first underscore (H03, H13a).
        print("\n".join(m.rsplit(".", 1)[1].split("_", 1)[0] for m in mods))
        return 0
    if a.summarise:
        rows = [json.loads(p.read_text())
                for p in sorted(Path(a.summarise, "rows").glob("*.json"))]
        s = summarise(rows)
        Path(a.summarise, "summary.json").write_text(json.dumps(s, indent=1))
        print(json.dumps(s, indent=1))
        return 0
    if a.item:
        mods = [m for m in mods if load(m).ITEM.item_id in a.item]
        if not mods:
            print("no such item", a.item)
            return 2
    out = Path(a.out, "rows")
    out.mkdir(parents=True, exist_ok=True)
    for mn in mods:
        row = run_item(mn, a.formal, a.budget)
        write_row(out / f"{row['item']}.json", row)
        print(row["item"], row["metrics"]["label_actual"], row["wall_seconds"], "s",
              row["error"][:120])
    return 0


if __name__ == "__main__":
    sys.exit(main())
