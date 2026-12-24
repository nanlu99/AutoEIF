"""Notation bridge: canonical alphabet of the reference solutions (grading/refs/<case>.py) -> kernel SymPy -> canonical IR.

A bridge module ``bridges/<case>.py`` defines

    BRIDGE = {atom_name: "<kernel SymPy text>", ...}     # one entry per bridged atom
    NOT_EXPRESSIBLE = {atom_name: "<why no kernel counterpart>", ...}
    DOC = "<per-atom rationale, sources read>"
    # optional: SPEC_NOTE, VARIANTS = {"v2": {atom: text, ...}}   (logged alternatives)

Kernel SymPy text uses the kernel's own conventions for the reference problem (the system's own atoms for the
reference problem, read from its candidate): observation coordinates are ``<name>_star``, integration
dummies are the bare coordinate names, ``Expectation(g, cond...)`` is autoeif.symbols.Expectation,
registered nuisances are applied functions (``pi(Z_star)``), plug-in scalars are symbols
(``psi_plug``), indicators are ``KroneckerDelta(1, R_star)`` / ``Heaviside(c - Y_star, 1)``.
The text is parsed by ``kparse`` with every bare identifier a real Symbol and every applied
identifier an undefined Function, except the fixed SymPy heads listed in ``_HEADS``.
"""
import importlib, re, sys
import sympy as sp
from common import *

_HEADS = {"KroneckerDelta": sp.KroneckerDelta, "Heaviside": sp.Heaviside, "Integral": sp.Integral,
          "Eq": sp.Eq, "exp": sp.exp, "log": sp.log, "sqrt": sp.sqrt, "Rational": sp.Rational,
          "Integer": sp.Integer, "oo": sp.oo, "Abs": sp.Abs, "Piecewise": sp.Piecewise, "Max": sp.Max, "Min": sp.Min}


def kparse(text):
    from autoeif.symbols import Expectation
    loc = dict(_HEADS); loc["Expectation"] = Expectation
    for m in re.finditer(r"[A-Za-z_][A-Za-z_0-9]*", text):
        name = m.group(0)
        if name in loc:
            continue
        rest = text[m.end():].lstrip()
        loc[name] = sp.Function(name) if rest.startswith("(") else sp.Symbol(name, real=True)
    return sp.sympify(text, locals=loc)


def grader_case(case_id):
    study = str(WT / "benchmarks/llm_alone_lit40")
    if study not in sys.path:
        sys.path.insert(0, study)
    from grading.refs import load_case
    return load_case(case_id)


def load_bridge(case_id, variant=None):
    mod = importlib.import_module(f"bridges.{case_id}")
    br = dict(mod.BRIDGE)
    if case_id in DEFAULT_NAMED:
        br.update(mod.VARIANTS[DEFAULT_NAMED[case_id]])
    if variant and variant != "v1":
        br.update(mod.VARIANTS[variant])
    return br, dict(getattr(mod, "NOT_EXPRESSIBLE", {})), mod


class NotExpressible(Exception):
    pass




def _cell_rewrite(expr, C, cells):
    """Un-collapse level indicators (bridge variant ``cells``).

    The canonical alphabet has ONE atom for a discrete observed coordinate (``X``, support {0,1}); a
    candidate writes both 1{X=1} and 1{X=0} with it (``X`` and ``1 - X``), and the reference compares
    formulas cell by cell on the support. The kernel's reference problem instead has one indicator per
    level and its numerical laws may put mass outside the packet's support, so ``1 - 1{X=1}`` is not
    ``1{X=0}`` there. Rule (mechanical, exact on the packet's support): with e_l the formula at level l,
    and c the sum of the top-level additive terms common to every e_l,

        e  ->  c + sum_l 1{X=l} * (e_l - c).

    Returns (expr over canonical atoms + placeholder symbols, {placeholder: kernel text})."""
    import itertools
    atoms = [a for a in cells if C.sym(a) in expr.free_symbols]
    if not atoms:
        return expr, {}
    levels = [sorted(cells[a]) for a in atoms]
    cell_exprs = {}
    for combo in itertools.product(*levels):
        cell_exprs[combo] = expr.xreplace({C.sym(a): sp.Integer(l) for a, l in zip(atoms, combo)})
    arglists = [list(sp.Add.make_args(e)) for e in cell_exprs.values()]
    common = []
    for t in list(arglists[0]):
        if all(t in al for al in arglists[1:]):
            common.append(t)
            for al in arglists:
                al.remove(t)
    c = sp.Add(*common)
    ph = {}
    out = c
    for combo, al in zip(cell_exprs, arglists):
        ind = sp.Integer(1)
        for a, l in zip(atoms, combo):
            sym = sp.Symbol(f"__ind_{a}_{l}")
            ph[sym] = cells[a][l]
            ind = ind * sym
        out = out + ind * sp.Add(*al)
    return out, ph


def _cell_list_rewrite(expr, C, cl, br, nx, parts):
    """e -> c + sum_cells ind_cell * (e|cell - c), c = top-level additive terms common to every cell (same
    rule as _cell_rewrite). py."""
    def bridge(e, b):
        missing = sorted(s.name for s in e.free_symbols if s.name not in b)
        if missing:
            raise NotExpressible("atoms without kernel counterpart: " + ", ".join(
                f"{m} ({nx.get(m, 'not in bridge')})" for m in missing))
        return e.xreplace({C.sym(k): kparse(v) for k, v in b.items() if C.sym(k) in e.free_symbols})
    keys = set().union(*[set(s) for s, _, _ in cl])
    if not any(C.sym(k) in expr.free_symbols for k in keys):
        return bridge(expr, br)
    cells = []
    for subst, ind, over in cl:
        sub = {C.sym(a): (C.parse_canonical(v) if isinstance(v, str) else sp.Integer(v)) for a, v in subst.items()}
        b = dict(br); b.update(over)
        ke = bridge(expr.xreplace(sub), b)
        if "cellcancel" in parts:
            ke = sp.Add(*[sp.cancel(t) for t in sp.Add.make_args(ke)])
        cells.append((kparse(ind), ke))
    arglists = [list(sp.Add.make_args(e)) for _, e in cells]
    common = []
    for t in list(arglists[0]):
        if all(t in al for al in arglists[1:]):
            common.append(t)
            for al in arglists:
                al.remove(t)
    k = sp.Add(*common)
    for (ind, _), al in zip(cells, arglists):
        k = k + ind * sp.Add(*al)
    return k


def to_kernel_sympy(case_id, canon_text, variant=None):
    """canonical-alphabet text -> (kernel SymPy expr, canonical expr). Raises NotExpressible.

    variant: "v1" atom-wise substitution; "cells" (PRIMARY) = v1 plus the level-indicator rule where the
    bridge module defines CELLS; "cells+cancel" = cells followed by sympy.cancel (CAS normalisation of the
    candidate before it is handed to the kernel; a sensitivity variant, not the kernel 'as for any
    candidate'). A module-defined named variant (VARIANTS) may be appended after "+", e.g. "v1+v2"."""
    variant = variant or "cells"
    parts = variant.split("+")
    C = grader_case(case_id)
    expr = C.parse_canonical(canon_text) if isinstance(canon_text, str) else canon_text
    named = [p for p in parts if p not in ("v1", "cells", "cancel", "compl", "cellcancel")]
    if "compl" in parts:
        # Secondary variant (never the primary): complements that the
        # canonical alphabet's model identities collapse (A12: P(X=0|Z) written as 1 - pi1_Z) are read as
        # the kernel's own atom for the other level. Module hook COMPLEMENTS = {"1 - pi1_Z": "pi0_Z"}.
        mod0 = importlib.import_module(f"bridges.{case_id}")
        for lhs, rhs in getattr(mod0, "COMPLEMENTS", {}).items():
            expr = expr.subs(C.parse_canonical(lhs), C.parse_canonical(rhs))
    br, nx, mod = load_bridge(case_id, named[0] if named else None)
    ph = {}
    if "cells" in parts and getattr(mod, "CELL_LIST", None):
        # Cell-LIST form of the same rule: cases whose alphabet has DERIVED at-observation atoms (g_A, r_A, Q2_A, ...) need the
        # the reference's own cells_spec substitution and the kernel's level applications inside each cell.
        # CELL_LIST = [(canonical substitution, indicator kernel text, BRIDGE overrides), ...]
        kexpr = _cell_list_rewrite(expr, C, mod.CELL_LIST, br, nx, parts)
        if "cancel" in parts:
            kexpr = sp.cancel(kexpr)
        return kexpr, expr
    if "cells" in parts and getattr(mod, "CELLS", None):
        expr, ph = _cell_rewrite(expr, C, mod.CELLS)
    missing = sorted(s.name for s in expr.free_symbols if s.name not in br and s not in ph)
    if missing:
        raise NotExpressible("atoms without kernel counterpart: " + ", ".join(
            f"{m} ({nx.get(m, 'not in bridge')})" for m in missing))
    sub = {C.sym(k): kparse(v) for k, v in br.items() if C.sym(k) in expr.free_symbols}
    sub.update({k: kparse(v) for k, v in ph.items()})
    kexpr = expr.xreplace(sub)
    if "cancel" in parts:
        kexpr = sp.cancel(kexpr)
    return kexpr, expr


def kernel_check(case_id, canon_text, *, lean, artifact_dir, variant=None, keep_full=None):
    """One candidate through the unchanged kernel on the reference problem. Returns a record."""
    import time, traceback
    from autoeif.pipeline import run
    from autoeif.ir import from_sympy, UnsupportedConstruct, serialize
    rec = {"case": case_id, "canonical": str(canon_text), "variant": variant or "cells", "lean": lean}
    try:
        kexpr, cexpr = to_kernel_sympy(case_id, canon_text, variant)
    except NotExpressible as e:
        rec.update(stage="bridge", outcome="not_expressible", detail=str(e)); return rec
    except Exception as e:
        rec.update(stage="parse", outcome="not_expressible", detail=f"canonical text does not parse: {type(e).__name__}: {e}"); return rec
    rec["kernel_sympy"] = str(kexpr)
    spec = load_spec(case_id)
    cap = Capture().install()
    try:
        t0 = time.time()
        base = run(spec, skip_formal=True, artifact_dir=str(artifact_dir) + "/pass1")
        rec["pass1_seconds"] = time.time() - t0
    finally:
        cap.uninstall()
    if not cap.calls:
        rec.update(stage="pass1", outcome="kernel_no_candidate_slot",
                   detail=f"baseline verdict {base.verdict}; error {getattr(base, 'error', '')}"); return rec
    kw = cap.calls[0][1]
    rec["baseline_candidate_sha"] = getattr(base, "candidate_sha", "")
    try:
        node = from_sympy(kexpr, **kw)
    except UnsupportedConstruct as e:
        rec.update(stage="ir", outcome="not_expressible", detail=f"UnsupportedConstruct: {e}"); return rec
    except Exception as e:
        rec.update(stage="ir", outcome="not_expressible", detail=f"{type(e).__name__}: {e}"); return rec
    rec["candidate_ir_in"] = serialize(node)
    try:
        t0 = time.time()
        res = run(spec, candidate_override=node, skip_formal=not lean, artifact_dir=str(artifact_dir) + "/check")
        rec["check_seconds"] = time.time() - t0
    except Exception:
        rec.update(stage="run", outcome="kernel_exception", detail=traceback.format_exc()[-3000:]); return rec
    rr = result_record(res)
    rec["result"] = rr
    rec["same_as_kernel_candidate"] = (rr.get("candidate_sha") == rec["baseline_candidate_sha"])
    rec["stage"] = "checked"
    rec["outcome"] = classify(rr, lean)
    if keep_full is not None:
        try:
            jdump(keep_full, res.to_dict())
        except Exception as e:
            rec["full_dump_error"] = repr(e)
    return rec


def classify(rr, lean=True):
    """Verdict rule: certified, else the first rejecting check."""
    if rr.get("certified"):
        return "certified"
    if rr.get("numerical_status") == "FAIL" or rr.get("numerical_continuous_status") == "FAIL":
        return "rejected_numerical"
    if rr.get("tangent_membership") == "NOT_IN_TANGENT":
        return "rejected_tangent"
    if rr.get("formal_status") == "PROOF_FAILED":
        return "rejected_lean"
    if not lean and rr.get("verdict") == "NUMERICALLY_VERIFIED_ONLY":
        return "numeric_pass_no_lean"
    return "other:" + str(rr.get("verdict"))
