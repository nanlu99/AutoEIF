"""Lean text for the two-stage incremental-propensity route.

``ψ_δ(P) = E[R₁]`` with Kennedy's Remark-2 recursion, binary ``A₁, A₂`` and NO
positivity hypothesis. The analytic core is
``lean/proofs/IncrementalPropensityLongitudinal.lean``, inlined as the prelude:
the telescoping ``∫ K = ψ`` and ``K ∈ L²`` are proved from the law
(``IPSI2Law``), and at ``δ = 1`` the whole candidate is ``Y − E[Y]``.

Three bound objects, as in the single-stage route:

* ``hRepr`` -- rendered from :func:`two_stage_representer_for`, which reads the
  ESTIMAND only (Theorem 2 at ``T = 2``, uncentred, ``Y`` once); proved pointwise
  equal to the prelude's ``hRepr``;
* ``deriv`` -- ``⟪hRepr, ·⟫``, pinned outside the artifact;
* ``candidate.raw`` -- the IR the derivation produced (the closed derivative in
  its binary split ``A₁ C₁ + (1 − A₁) C₀``); proved pointwise equal to the
  prelude's ``candidateRaw`` on each of the four treatment cells. Each branch's
  denominators involve only that branch's ``D₁`` and ``D₂``, which the law makes
  positive for every ``π ∈ [0, 1]`` and ``δ > 0`` (``D_pos``).
"""
from __future__ import annotations

from fractions import Fraction
from typing import Any, Dict, List, Tuple

import sympy as sp

from ..ir import Add, Const, IRNode, Mul, Nuisance, Obs, Pow, ScalarParam, from_sympy, to_sympy
from ..spec import ProblemSpec
from .lean_codegen import CoordMap, DenominatorFormUnsupported, _rat, lean_expr, lean_lambda
from .lean_names import lean_function_name, lean_name

NS = "AutoEIF.IncrementalPropensityLongitudinal"
TOP = "(⊤ : Submodule ℝ ↥(L2ZeroMean P))"
NUISANCES = ("pi1", "pi2", "mu", "m11", "m10")
#: The route's nuisance heads are the generator's own binders, spelled as they are.
_NUISANCE = {h: f"({h} {{args}})" for h in NUISANCES}
_COORDS = CoordMap(nuisance=_NUISANCE)


def names(spec: ProblemSpec) -> Dict[str, Any]:
    p = spec.estimand.params
    (c1, t1), (c2, t2) = p["stages"]
    sym = bool(p["delta_symbolic"])
    return {"x1": c1, "a1": t1, "x2": c2, "a2": t2, "y": p["outcome"], "symbolic": sym,
            "delta": p["delta"] if sym else None,
            "delta_value": None if sym else p["delta"],
            "delta_lean": p["delta"] if sym else _rat(p["delta"])}


def _lean(n) -> Dict[str, Any]:
    """``n`` with the coordinates and the symbolic ``δ`` spelled as the certificate
    spells them, for the Lean text. The user's names stay under ``"raw"``: the
    call order of a nuisance and the SymPy atoms are looked up by them."""
    out = dict(n, raw=n)
    for r in ("x1", "a1", "x2", "a2", "y"):
        out[r] = lean_name(n[r])
    if n["symbolic"]:
        out["delta"] = out["delta_lean"] = lean_function_name(n["delta"])
    return out


def _order(n, roles) -> List[str]:
    """A nuisance's call order: its conditioning coordinates sorted by the user's NAME."""
    raw = n.get("raw", n)
    return sorted(roles, key=lambda r: raw[r])


def _delta_ir(n) -> IRNode:
    return ScalarParam(n["delta"]) if n["symbolic"] else Const(Fraction(n["delta_value"]))


def _call(n, name: str, vals: Dict[str, IRNode]) -> IRNode:
    return Nuisance(name, tuple(vals[r] for r in _order(n, vals)))


def two_stage_representer_for(spec: ProblemSpec) -> IRNode:
    """The compiled derivative's representer, from the ESTIMAND alone:

        W₁V₁R₁ + W₁W₂V₂R₂ + W₁W₂Y,   W_t = (δA_t + 1 − A_t)/D_t,
        V_t = (A_t(1 − π_t) − (1 − A_t)δπ_t)(1 − δ)/δ,
        R_t = (δπ_t m_t(H_t, 1) + (1 − π_t) m_t(H_t, 0))/D_t,  D_t = δπ_t + 1 − π_t,

    with ``π₂``, ``m₂ = μ`` evaluated on the observed history ``(X₁, A₁, X₂)``.
    """
    n = names(spec)
    X1, A1, X2, A2, Y = (Obs(n[r]) for r in ("x1", "a1", "x2", "a2", "y"))
    d = _delta_ir(n)
    one, neg = Const(Fraction(1)), Const(Fraction(-1))
    p1 = Nuisance("pi1", (X1,))
    p2 = _call(n, "pi2", {"a1": A1, "x1": X1, "x2": X2})
    mu1 = _call(n, "mu", {"a1": A1, "a2": Const(Fraction(1)), "x1": X1, "x2": X2})
    mu0 = _call(n, "mu", {"a1": A1, "a2": Const(Fraction(0)), "x1": X1, "x2": X2})
    m11, m10 = Nuisance("m11", (X1,)), Nuisance("m10", (X1,))
    k: IRNode
    if n["symbolic"]:
        k = Mul((Add((one, Mul((neg, d)))), Pow(d, -1)))
    else:
        dv = Fraction(n["delta_value"])
        k = Const((1 - dv) / dv)

    def inv_D(p):
        return Pow(Add((Mul((d, p)), one, Mul((neg, p)))), -1)

    def W(p, A):
        return Mul((Add((Mul((d, A)), one, Mul((neg, A)))), inv_D(p)))

    def V(p, A):
        return Mul((Add((Mul((A, Add((one, Mul((neg, p)))))),
                         Mul((neg, Add((one, Mul((neg, A)))), d, p)))), k))

    def R(p, g1, g0):
        return Mul((Add((Mul((d, p, g1)), Mul((Add((one, Mul((neg, p)))), g0)))), inv_D(p)))

    W1, W2 = W(p1, A1), W(p2, A2)
    return Add((Mul((W1, V(p1, A1), R(p1, m11, m10))),
                Mul((W1, W2, V(p2, A2), R(p2, mu1, mu0))),
                Mul((W1, W2, Y))))


# ----------------------------------------------------------------- Lean text

def _fns(n) -> str:
    base = f"{n['x1']} {n['a1']} {n['x2']} {n['a2']} {n['y']} pi1 pi2 mu m11 m10"
    return base + (f" {n['delta']}" if n["symbolic"] else "")


def _fn_sig(n) -> str:
    sig = (f"({n['x1']} {n['a1']} {n['x2']} {n['a2']} {n['y']} : Ω → ℝ) "
           f"(pi1 : ℝ → ℝ) (pi2 : ℝ → ℝ → ℝ → ℝ) (mu : ℝ → ℝ → ℝ → ℝ → ℝ) "
           f"(m11 m10 : ℝ → ℝ)")
    return sig + (f" ({n['delta']} : ℝ)" if n["symbolic"] else "")


def _args_text(n, vals: Dict[str, str]) -> str:
    return " ".join(vals[r] for r in _order(n, vals))


def _comp(n) -> Dict[str, str]:
    """The law's history-indexed nuisances, as functions of ω."""
    o = {r: f"({n[r]} ω)" for r in ("x1", "a1", "x2", "a2")}
    pi2 = _args_text(n, {"a1": o["a1"], "x1": o["x1"], "x2": o["x2"]})
    mu1 = _args_text(n, {"a1": o["a1"], "a2": "(1 : ℝ)", "x1": o["x1"], "x2": o["x2"]})
    mu0 = _args_text(n, {"a1": o["a1"], "a2": "(0 : ℝ)", "x1": o["x1"], "x2": o["x2"]})
    return {"pi1": f"(fun ω => pi1 {o['x1']})", "pi2": f"(fun ω => pi2 {pi2})",
            "mu1": f"(fun ω => mu {mu1})", "mu0": f"(fun ω => mu {mu0})",
            "m11": f"(fun ω => m11 {o['x1']})", "m10": f"(fun ω => m10 {o['x1']})"}


def law_args(n) -> str:
    c = _comp(n)
    return (f"{n['delta_lean']} {c['pi1']} {c['pi2']} {n['a1']} {n['a2']} {n['y']} "
            f"{c['mu1']} {c['mu0']} {c['m11']} {c['m10']}")


def hyp_binder(n) -> str:
    """The ONLY hypothesis: the law. It mentions no candidate, influence
    function, tangent space or efficiency, and no positivity."""
    return f"(h : {NS}.IPSI2Law P t1 t1a t2 t2a {law_args(n)})"


_SIG = ("(t1 t1a t2 t2a : MeasurableSpace Ω) [m₀ : MeasurableSpace Ω] (P : Measure Ω) "
        "[IsProbabilityMeasure P]")
_AMBIENT = "[m₀ : MeasurableSpace Ω] (P : Measure Ω) [IsProbabilityMeasure P]"


def _args(n) -> str:
    return f"t1 t1a t2 t2a P {_fns(n)} h"


def _memlp(n) -> str:
    return f"(hRepr_memLp {_args(n)})"


def psi_text(n) -> str:
    c = _comp(n)
    return f"({NS}.psi P {n['delta_lean']} {c['pi1']} {c['m11']} {c['m10']})"


def psi_coords(n) -> CoordMap:
    return CoordMap(param={"psi_plug": psi_text(n)}, nuisance=_NUISANCE)


def expected_type(spec: ProblemSpec) -> str:
    n = _lean(names(spec))
    return (f"∀ {{Ω : Type*}} {_SIG} {_fn_sig(n)}\n    {hyp_binder(n)},\n"
            f"  Pathwise.IsEfficientInfluenceFunction\n"
            f"    P {TOP}\n"
            f"    (deriv P {_fns(n)} {_memlp(n)} {TOP})\n"
            f"    (candidate {_args(n)}).toL2ZeroMean")


def candidate_binding(spec: ProblemSpec, candidate: IRNode) -> str:
    n = _lean(names(spec))
    return (f"∀ {{Ω : Type*}} {_SIG} {_fn_sig(n)}\n    {hyp_binder(n)},\n"
            f"  (candidate {_args(n)}).raw = {lean_lambda(candidate, coords=psi_coords(n))}")


def hrepr_binding(spec: ProblemSpec) -> str:
    n = _lean(names(spec))
    return (f"∀ {{Ω : Type*}} {_fn_sig(n)},\n"
            f"  hRepr {_fns(n)} = {lean_lambda(two_stage_representer_for(spec), coords=_COORDS)}")


def deriv_binding(spec: ProblemSpec, scale: str = "") -> str:
    n = _lean(names(spec))
    rhs = (f"(_root_.innerSL ℝ (hh.toLp (hRepr {_fns(n)}))).comp\n"
           f"      ((L2ZeroMean P).subtypeL.comp T.subtypeL)")
    if scale:
        rhs = f"({scale} : ℝ) • ({rhs})"
    return (f"∀ {{Ω : Type*}} {_AMBIENT} {_fn_sig(n)}\n"
            f"    (hh : MemLp (hRepr {_fns(n)}) 2 P) (T : Submodule ℝ ↥(L2ZeroMean P)),\n"
            f"  deriv P {_fns(n)} hh T = {rhs}")


# ------------------------------------------------------------ the branches

def _sym(n) -> Dict[str, Any]:
    """SymPy atoms as ``to_sympy`` renders the IR (observations ``*_star``)."""
    real = dict(real=True)
    n = n.get("raw", n)
    o = {r: sp.Symbol(f"{n[r]}_star", **real) for r in ("x1", "a1", "x2", "a2", "y")}
    d = (sp.Symbol(n["delta"], **real) if n["symbolic"]
         else sp.Rational(n["delta_value"].numerator, n["delta_value"].denominator))
    return {"o": o, "d": d}


CELLS = ((1, 1), (1, 0), (0, 1), (0, 0))


def split_branches(spec: ProblemSpec, candidate: IRNode) -> Dict[Tuple[int, int], IRNode]:
    """``{(a₁, a₂): C_{a₁a₂}}``: the candidate on each treatment cell, as IR, by
    substitution only (the pipeline's binary normal form is ``Σ 1{cell}·C``, so
    this recovers its cells verbatim). The candidate equals
    ``Σ_cells A₁^{a₁}(1 − A₁)^{1−a₁} A₂^{a₂}(1 − A₂)^{1−a₂} C_{a₁a₂}`` -- an identity
    Lean re-checks by ``ring`` in ``candidate_split``."""
    n = names(spec)
    s = _sym(n)
    a1, a2 = s["o"]["a1"], s["o"]["a2"]
    expr = to_sympy(candidate)
    params = {"psi_plug"} | ({n["delta"]} if n["symbolic"] else set())
    return {(v1, v2): from_sympy(expr.subs({a1: v1, a2: v2}), nuisance_names=NUISANCES,
                                 param_names=params)
            for v1, v2 in CELLS}


def _D_text(n, which: str, a1: str = "") -> str:
    """The prelude's ``Dd δ π ω`` once unfolded and β-reduced: stage 1 at the
    observation, stage 2 at the history with ``A₁`` spelled ``a1``."""
    d = n["delta_lean"]
    if which == "1":
        p = "pi1 (" + n["x1"] + " ω)"
    else:
        vals = {"a1": a1, "x1": "(" + n["x1"] + " ω)", "x2": "(" + n["x2"] + " ω)"}
        p = "pi2 " + _args_text(n, vals)
    return f"{d} * {p} + 1 - {p}"


def _D_sym(n, which: str, a1=None):
    s = _sym(n)
    o, d = s["o"], s["d"]
    if which == "1":
        p = sp.Function("pi1")(o["x1"])
    else:
        vals = {"a1": a1, "x1": o["x1"], "x2": o["x2"]}
        p = sp.Function("pi2")(*[vals[r] for r in _order(n, vals)])
    return d * p + 1 - p


def _neg_pow_bases(node: IRNode, out: List[IRNode]) -> List[IRNode]:
    if isinstance(node, Pow) and node.exp < 0 and node.base not in out:
        out.append(node.base)
    for c in node.children():
        _neg_pow_bases(c, out)
    return out


def _canonical_rewrites(n, branch: IRNode, a1_value: int, coords: CoordMap) -> str:
    """``rw [show base = c * (D₁ * …) * (D₂ * …) by ring]`` for every
    denominator base of ``branch``: SymPy proposes ``(c, k₁, k₂)``, Lean's
    ``ring`` CHECKS it, so a wrong proposal fails the kernel rather than
    passing a proof."""
    s = _sym(n)
    D1 = _D_sym(n, "1")
    D2 = _D_sym(n, "2", sp.Integer(a1_value))
    lines = []
    for b in _neg_pow_bases(branch, []):
        bs = to_sympy(b)
        if bs.is_number or (n["symbolic"] and bs == s["d"]):
            continue
        found = None
        for k1 in range(0, 5):
            for k2 in range(0, 5):
                if k1 == k2 == 0:
                    continue
                c = sp.cancel(bs / (D1 ** k1 * D2 ** k2))
                if not c.atoms(sp.Function) and c != 0 and (
                        c.is_number or (n["symbolic"] and c.free_symbols <= {s["d"]})):
                    found = (c, k1, k2)
                    break
            if found:
                break
        if found is None:
            raise DenominatorFormUnsupported(
                f"denominator {bs} is not c·D₁^k₁·D₂^k₂ on the A₁ = {a1_value} branch",
                code="IPSI_LONGITUDINAL_DENOMINATOR_NOT_D_PRODUCT",
                summary="a denominator of the candidate on a treatment-history cell is not a "
                        "constant multiple of a product of powers of D₁ and D₂ "
                        "(D_t = δπ_t + 1 − π_t); this route assumes no positivity of the "
                        "propensities, so it proves only candidates that divide by such products")
        c, k1, k2 = found
        fac = ([f"({_D_text(n, '1')})"] * k1
               + [f"({_D_text(n, '2', f'({a1_value} : ℝ)')})"] * k2)
        if c.is_number:
            cf = Fraction(int(sp.Rational(c).p), int(sp.Rational(c).q))
            ctext = _rat(cf)
        else:
            ctext = f"({sp.sstr(c)})"
        rendered = lean_expr(b, coords=coords)
        lines.append(f"    rw [show {rendered} = {ctext} * ({' * '.join(fac)}) by ring]")
    return "\n".join(lines) + ("\n" if lines else "")


_UNFOLD = (f"{NS}.candidateRaw, {NS}.hRepr, {NS}.Wt, {NS}.Vt, {NS}.Rt, {NS}.Dd")


def _delta_ne(n) -> str:
    if n["symbolic"]:
        return f"  have hδ0 : {n['delta']} ≠ 0 := ne_of_gt h.delta_pos\n"
    return f"  have hδ0 : {n['delta_lean']} ≠ 0 := by norm_num\n"


def body(spec: ProblemSpec, candidate: IRNode) -> str:
    n = _lean(names(spec))
    fns, sig = _fns(n), _fn_sig(n)
    la = law_args(n)
    pc = psi_coords(n)
    repr_ir = two_stage_representer_for(spec)
    h_term = lean_lambda(repr_ir, coords=_COORDS)
    raw = lean_lambda(candidate, coords=pc)
    raw_body = lean_expr(candidate, coords=pc)
    cells = split_branches(spec, candidate)
    a1, a2 = n["a1"], n["a2"]
    # hRepr_eq: rewrite every representer denominator to the prelude's `D` text.
    repr_rw = []
    for b in _neg_pow_bases(repr_ir, []):
        bs = to_sympy(b)
        if bs.is_number or (n["symbolic"] and bs.is_Symbol):
            continue
        which = "1" if bs.has(sp.Function("pi1")) else "2"
        target = _D_text(n, which, f"({a1} ω)")
        repr_rw.append(f"  rw [show {lean_expr(b, coords=_COORDS)} = {target} by ring]")
    repr_rw_text = "\n".join(repr_rw)
    d_pos = (f"  have hD1 : 0 < {_D_text(n, '1')} :=\n"
             f"    {NS}.D_pos h.delta_pos (h.pi1_unit ω).1 (h.pi1_unit ω).2\n")

    def branch(a1v: int, a2v: int, cbranch: IRNode) -> str:
        e1 = "e1"
        lines = [f"  · -- {n['a1']} = {a1v}, {n['a2']} = {a2v}",
                 "    have hp2 := h.pi2_unit ω",
                 f"    simp only [{e1}] at hp2",
                 f"    have hD2 : 0 < {_D_text(n, '2', f'({a1v} : ℝ)')} :=",
                 f"      {NS}.D_pos h.delta_pos hp2.1 hp2.2",
                 "    have hD10 := ne_of_gt hD1",
                 "    have hD20 := ne_of_gt hD2",
                 f"    rw [candidate_split {_args(n)} ω, {e1}, e2]",
                 "    simp only [mul_one, one_mul, mul_zero, zero_mul, sub_self, sub_zero,",
                 "      add_zero, zero_add]",
                 f"    simp only [branch{a1v}{a2v}]"]
        lines.append(_canonical_rewrites(n, cbranch, a1v, pc).rstrip("\n"))
        lines += [f"    simp only [{_UNFOLD}, {e1}, e2]",
                  f"    generalize hd1 : ({_D_text(n, '1')}) = dd1 at hD10 ⊢",
                  f"    generalize hd2 : ({_D_text(n, '2', f'({a1v} : ℝ)')}) = dd2 at hD20 ⊢",
                  "    field_simp",
                  "    subst hd1 hd2",
                  "    ring1"]
        return "\n".join(ln for ln in lines if ln)

    # `rcases` produces the cells in the order (0,0), (0,1), (1,0), (1,1).
    order = ((0, 0), (0, 1), (1, 0), (1, 1))
    cases = "\n".join(branch(a1v, a2v, cells[(a1v, a2v)]) for a1v, a2v in order)
    branch_defs = "\n".join(
        f"""/-- AutoEIF's candidate on the cell `{a1} = {v1}`, `{a2} = {v2}`, as the
derivation's own IR. -/
noncomputable def branch{v1}{v2} {_AMBIENT} {sig} : Ω → ℝ :=
  {lean_lambda(cells[(v1, v2)], coords=pc)}
""" for v1, v2 in CELLS)

    def ind(v, x):
        return f"{x} ω" if v == 1 else f"(1 - {x} ω)"
    split_rhs = " + ".join(f"{ind(v1, a1)} * {ind(v2, a2)} * branch{v1}{v2} P {fns} ω"
                           for v1, v2 in CELLS)
    branch_names = ", ".join(f"branch{v1}{v2}" for v1, v2 in CELLS)

    at_one = ""
    if not n["symbolic"] and Fraction(n["delta_value"]) == 1:
        at_one = f'''
/-- **δ = 1: the WHOLE candidate is `Y − E[Y]`.** Proved from the law by the
prelude's `candidateRaw_at_one` (telescoping + `hRepr = Y` at `δ = 1`). -/
theorem whole_candidate_at_one {_SIG} {sig}
    {hyp_binder(n)} :
    (candidate {_args(n)}).raw = fun ω => {n['y']} ω - ∫ ω', {n['y']} ω' ∂P := by
  show ({raw}) = _
  rw [candidate_raw_eq {_args(n)}]
  exact {NS}.candidateRaw_at_one h
'''
    return f'''
/-- The compiled derivative's representer, rendered from the canonical IR built
from the ESTIMAND (Kennedy's Theorem 2 at `T = 2`, uncentred). Never from the candidate. -/
noncomputable def hRepr {sig} : Ω → ℝ :=
  {h_term}

/-- `hRepr` IS the prelude's representer, pointwise. -/
theorem hRepr_eq {_SIG} {sig}
    {hyp_binder(n)} :
    hRepr {fns} = {NS}.hRepr {la} := by
  funext ω
  simp only [hRepr]
{repr_rw_text}
  simp only [{NS}.hRepr, {NS}.Wt, {NS}.Vt, {NS}.Rt, {NS}.Dd]
  ring1

/-- Square-integrability of `hRepr`: a CONCLUSION, from the prelude. -/
theorem hRepr_memLp {_SIG} {sig}
    {hyp_binder(n)} :
    MemLp (hRepr {fns}) 2 P := by
  rw [hRepr_eq {_args(n)}]
  exact {NS}.hRepr_memLp h

/-- **The pathwise derivative**, `dψ(g) = ⟪hRepr, g⟫`, from the COMPILED
representer only. -/
noncomputable def deriv {_AMBIENT} {sig}
    (hh : MemLp (hRepr {fns}) 2 P) (T : Submodule ℝ ↥(L2ZeroMean P)) : ↥T →L[ℝ] ℝ :=
  (_root_.innerSL ℝ (hh.toLp (hRepr {fns}))).comp
    ((L2ZeroMean P).subtypeL.comp T.subtypeL)

{branch_defs}
/-- The candidate IS the sum over the four treatment cells of the cell's
indicator times its branch: an identity of the rendered terms, checked by
`ring` (the branches' inverses are shared atoms). -/
theorem candidate_split {_SIG} {sig}
    {hyp_binder(n)} (ω : Ω) :
    {raw_body} = {split_rhs} := by
  simp only [{branch_names}]
  ring1

/-- AutoEIF's candidate IS the prelude's candidate, pointwise, on each of the
four treatment cells. -/
theorem candidate_raw_eq {_SIG} {sig}
    {hyp_binder(n)} :
    ({raw}) = {NS}.candidateRaw P {la} := by
  funext ω
{_delta_ne(n)}{d_pos}  rcases h.A1_binary ω with e1 | e1 <;> rcases h.A2_binary ω with e2 | e2
{cases}

theorem candidate_raw_ae_eq {_SIG} {sig}
    {hyp_binder(n)} :
    ({raw}) =ᵐ[P] {NS}.candidateRaw P {la} :=
  Filter.Eventually.of_forall fun ω => congrFun (candidate_raw_eq {_args(n)}) ω

/-- AutoEIF's candidate as a StatLean `CandidateIF`: obligations transported. -/
noncomputable def candidate {_SIG} {sig}
    {hyp_binder(n)} : CandidateIF P where
  raw := {raw}
  memLp2 := MemLp.ae_eq (candidate_raw_ae_eq {_args(n)}).symm
    ({NS}.candidate_memLp_and_mean_zero h).1
  mean_zero :=
    (integral_congr_ae (candidate_raw_ae_eq {_args(n)})).trans
      ({NS}.candidate_memLp_and_mean_zero h).2

/-- **Headline.** The candidate is the efficient influence function of the
compiled derivative on the full tangent space, at every law satisfying
`IPSI2Law` -- no positivity of either propensity assumed. -/
theorem autoeif_certificate {_SIG} {sig}
    {hyp_binder(n)} :
    Pathwise.IsEfficientInfluenceFunction P {TOP}
      (deriv P {fns} {_memlp(n)} {TOP})
      (candidate {_args(n)}).toL2ZeroMean := by
  have hc : (candidate {_args(n)}).toL2ZeroMean = ({NS}.candidate h).toL2ZeroMean :=
    CandidateIF.toL2ZeroMean_eq_of_aeEq (candidate_raw_ae_eq {_args(n)})
  have hL : {_memlp(n)}.toLp (hRepr {fns})
      = ({NS}.hRepr_memLp h).toLp ({NS}.hRepr {la}) :=
    MemLp.toLp_congr _ _ (Filter.Eventually.of_forall fun ω =>
      congrFun (hRepr_eq {_args(n)}) ω)
  have hd : deriv P {fns} {_memlp(n)} {TOP} = {NS}.derivCLM h {TOP} := by
    simp only [deriv, {NS}.derivCLM, hL]
  rw [hc, hd]
  exact {NS}.incremental_propensity_two_stage_isEIF h
{at_one}'''
