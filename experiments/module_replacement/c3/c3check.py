"""One candidate through the unchanged kernel (arm C3 scoring core). Experiment-only code.

Two transports into the SAME checks (pipeline.run(spec, candidate_override=node, prepare_proof_task=True), real Lean):
  path P  = candidate-proposal candidate-proposal format: {"task_sha256", "candidate_ir"} decoded by execution._decode_candidate_proposal
            against the frozen task built by execution.candidate_task (exactly execution.execute's `checked_candidate`).
  path B  = notation bridge (`b/`): {"phi": "<SymPy text in the kernel's alphabet>"} -> kparse -> ir.from_sympy with the keyword arguments
            the kernel itself used for its own candidate (Capture) -> the same candidate_override check.
Stage vocabulary of the outcome (first failing stage): format | binding | decode | numerical | tangent | lean | gate | exception | certified.
"""
import re, json, time, traceback
import sympy as sp
from c3common import *

_HEADS = {"KroneckerDelta": sp.KroneckerDelta, "Heaviside": sp.Heaviside, "Integral": sp.Integral, "Eq": sp.Eq,
          "exp": sp.exp, "log": sp.log, "sqrt": sp.sqrt, "Rational": sp.Rational, "Integer": sp.Integer, "oo": sp.oo,
          "Abs": sp.Abs, "Piecewise": sp.Piecewise, "Max": sp.Max, "Min": sp.Min}


def kparse(text):
    """Same parser as `b/bridge_lib.kparse`: bare identifiers are real Symbols, applied identifiers undefined Functions."""
    from autoeif.symbols import Expectation
    loc = dict(_HEADS); loc["Expectation"] = Expectation
    for m in re.finditer(r"[A-Za-z_][A-Za-z_0-9]*", text):
        name = m.group(0)
        if name in loc:
            continue
        rest = text[m.end():].lstrip()
        loc[name] = sp.Function(name) if rest.startswith("(") else sp.Symbol(name, real=True)
    return sp.sympify(text, locals=loc)


class Capture:
    """Records the keyword arguments of the pipeline's own from_sympy calls (`b/common.py` Capture)."""
    def __init__(self):
        self.calls = []
    def install(self):
        import autoeif.pipeline as P
        self._orig = P.from_sympy
        cap = self
        def wrapped(expr, **kw):
            cap.calls.append((expr, dict(kw)))
            return cap._orig(expr, **kw)
        P.from_sympy = wrapped
        return self
    def uninstall(self):
        import autoeif.pipeline as P
        P.from_sympy = self._orig


def result_record(res):
    """Flat JSON-safe summary of a PipelineResult (`b/common.py` result_record, trimmed)."""
    from autoeif.execution import _certified
    rec = {"verdict": str(res.verdict), "route": res.route, "error": getattr(res, "error", ""),
           "route_unsupported_reason": res.route_unsupported_reason,
           "formal_not_completed_reason": res.formal_not_completed_reason,
           "candidate_sha": res.candidate_sha, "candidate_ir": res.candidate_ir,
           "candidate_sympy": str(res.candidate_sympy) if res.candidate_sympy is not None else None,
           "warnings": [str(w) for w in res.warnings][:12]}
    num = res.numerical
    rec["numerical_status"] = getattr(num, "status", None) if num is not None else None
    rec["numerical_failures"] = [str(x)[:300] for x in (getattr(num, "failures", None) or [])][:5] if num is not None else None
    rec["numerical_incomplete_check"] = getattr(num, "incomplete_check", None) if num is not None else None
    numc = res.numerical_continuous
    rec["numerical_continuous_status"] = getattr(numc, "status", None) if numc is not None else None
    tan = res.tangent
    rec["tangent_status"] = getattr(tan, "status", None) if tan is not None else None
    rec["tangent_membership"] = getattr(tan, "membership", None) if tan is not None else None
    try:
        rec["gate_reasons"] = list((res.candidate_withheld or {}).get("reason_codes", []))
    except Exception:
        rec["gate_reasons"] = None
    f = res.formal
    rec["formal_status"] = getattr(f, "status", None) if f is not None else None
    rec["formal_reason"] = (str(getattr(f, "reason", ""))[:1500]) if f is not None else None
    rec["certificate_sha256"] = getattr(f, "certificate_sha256", None) if f is not None else None
    rec["formal_artifact_path"] = str(getattr(f, "artifact_path", "")) if f is not None else None
    try:
        rec["certification_basis"] = res.proof_scope.to_dict().get("certification_basis") if res.proof_scope is not None else None
    except Exception:
        rec["certification_basis"] = None
    rec["certified"] = bool(_certified(res))
    cb = res.contract_binding or {}
    rec["candidate_is_derived"] = cb.get("candidate_is_derived")
    return rec


def classify(rr, lean=True):
    """First rejecting stage (stage order): numerics -> tangent -> Lean -> gate."""
    if rr.get("certified"):
        return "certified"
    if rr.get("numerical_status") == "FAIL" or rr.get("numerical_continuous_status") == "FAIL":
        return "numerical"
    if rr.get("tangent_membership") == "NOT_IN_TANGENT":
        return "tangent"
    if rr.get("formal_status") == "PROOF_FAILED":
        return "lean"
    return "gate"


def baseline(case, *, skip_formal=True, artifact_dir=None, capture=False):
    from autoeif.pipeline import run
    spec = load_spec(case)
    cap = Capture().install() if capture else None
    try:
        res = run(spec, skip_formal=skip_formal, artifact_dir=str(artifact_dir or (C3 / "scratch" / "bl" / case)))
    finally:
        if cap:
            cap.uninstall()
    return spec, res, cap


def _run_override(spec, node, lean, artifact_dir):
    from autoeif.pipeline import run
    return run(spec, candidate_override=node, prepare_proof_task=True, skip_formal=not lean, artifact_dir=str(artifact_dir))


def check_P(case, proposal, *, lean=True, artifact_dir):
    """Path P. proposal: dict {"task_sha256", "candidate_ir"} (an untrusted reply, already JSON-decoded)."""
    from autoeif import execution as X
    rec = {"case": case, "path": "P", "lean": lean}
    spec, base, _ = baseline(case, skip_formal=True, artifact_dir=str(artifact_dir) + "/pass1")
    try:
        task = X.candidate_task(base)
    except Exception as e:
        rec.update(stage="binding", outcome="no_task", detail=f"{type(e).__name__}: {e}"[:600]); return rec
    rec["task_sha256"] = str(task["task_sha256"])
    try:
        node, transport = X._decode_candidate_proposal(proposal, task["task_sha256"])
    except X._ClassifiedRejection as e:
        lab = e.label or {}
        st = "binding" if (lab.get("failure_stage") == "binding" or "binding" in json.dumps(lab)) else "decode"
        rec.update(stage=st, outcome="rejected_" + st, detail=str(e)[:600], label=lab); return rec
    except Exception as e:
        rec.update(stage="decode", outcome="rejected_decode", detail=f"{type(e).__name__}: {e}"[:600]); return rec
    rec["candidate_transport_hash"] = transport
    return _finish(rec, spec, node, lean, artifact_dir)


def check_B(case, phi_text, *, lean=True, artifact_dir):
    """Path B (notation bridge). phi_text: SymPy text in the kernel's alphabet."""
    from autoeif.ir import from_sympy, UnsupportedConstruct, serialize
    rec = {"case": case, "path": "B", "lean": lean, "phi_text": phi_text}
    try:
        kexpr = kparse(phi_text)
    except Exception as e:
        rec.update(stage="decode", outcome="rejected_decode", detail=f"does not parse: {type(e).__name__}: {e}"[:600]); return rec
    spec, base, cap = baseline(case, skip_formal=True, artifact_dir=str(artifact_dir) + "/pass1", capture=True)
    if not cap.calls:
        rec.update(stage="decode", outcome="no_task", detail=f"baseline verdict {base.verdict}"); return rec
    kw = cap.calls[0][1]
    try:
        node = from_sympy(kexpr, **kw)
    except UnsupportedConstruct as e:
        rec.update(stage="decode", outcome="rejected_decode", detail=f"UnsupportedConstruct: {e}"[:600]); return rec
    except Exception as e:
        rec.update(stage="decode", outcome="rejected_decode", detail=f"{type(e).__name__}: {e}"[:600]); return rec
    rec["candidate_ir_in"] = serialize(node)
    rec["baseline_candidate_sha"] = base.candidate_sha
    return _finish(rec, spec, node, lean, artifact_dir)


def _finish(rec, spec, node, lean, artifact_dir):
    t0 = time.time()
    try:
        res = _run_override(spec, node, lean, str(artifact_dir) + "/check")
    except Exception:
        rec.update(stage="exception", outcome="kernel_exception", detail=traceback.format_exc()[-2500:]); return rec
    rec["check_seconds"] = time.time() - t0
    rr = result_record(res)
    rec["result"] = rr
    rec["outcome"] = classify(rr, lean)
    rec["stage"] = "certified" if rec["outcome"] == "certified" else rec["outcome"]
    if "baseline_candidate_sha" in rec:
        rec["same_as_kernel_candidate"] = (rr["candidate_sha"] == rec["baseline_candidate_sha"])
    return rec


def check_own_node(case, *, lean=True, artifact_dir):
    """Control (i) for path B: the kernel's OWN candidate NODE handed to candidate_override in-process (no text round trip)."""
    rec = {"case": case, "path": "own_node", "lean": lean}
    spec, base, _ = baseline(case, skip_formal=True, artifact_dir=str(artifact_dir) + "/pass1")
    rec["baseline_candidate_sha"] = base.candidate_sha
    return _finish(rec, spec, base.candidate_node, lean, artifact_dir)
