"""Lean text for the incremental-propensity route.

``ψ_δ(P) = E_X[(δπμ₁ + (1−π)μ₀)/D]``, ``D = δπ + 1 − π``, with a binary treatment
and NO positivity hypothesis. The analytic core is
``lean/proofs/IncrementalPropensity.lean``, inlined as the prelude: centring
and square-integrability of the three blocks and the plug-in are proved from
the law (``IPSILaw``), and at ``δ = 1`` the whole candidate is proved to be
``Y − E[Y]``.

Three bound objects, as in the other routes:

* ``hRepr`` -- rendered from :func:`incremental_representer_for`, which reads
  the ESTIMAND only (arms, the propensity term, the plug-in); proved pointwise
  equal to the prelude's ``hRepr``;
* ``deriv`` -- ``⟪hRepr, ·⟫``, pinned outside the artifact;
* ``candidate.raw`` -- the IR the derivation produced; proved pointwise equal to
  the prelude's ``candidateRaw``. Both equalities need only ``D > 0``, which the
  law gives for every ``π ∈ [0, 1]`` and ``δ > 0`` (``D_pos``).

Scope of the pole form (``A/π``, ``(1 − A)/(1 − π)``). Lean reads ``x / 0 = 0``, so at the
positive-probability cell ``{π = 0, A = 0}`` the term ``A(Y − μ₁)/π`` is ``0 · 0 = 0`` (and
``{π = 1, A = 1}`` for the control arm): the arm vanishes there by the model's definition. At
``{π = 0, A = 1}`` (``{π = 1, A = 0}``) the candidate is undefined as a formula; those cells are
null (``π = E[A | X]``, ``A_zero_of_pi_zero_ae`` / ``A_one_of_pi_one_ae``), so for such a candidate
the binding is ALMOST SURE (``candidate_raw_ae_eq``), not pointwise. No positivity hypothesis.
"""
from __future__ import annotations

from fractions import Fraction
from typing import Any, Dict, List

from ..ir import Add, Const, IRNode, Mul, Nuisance, Obs, Pow, ScalarParam
from ..spec import ProblemSpec
from .lean_codegen import (
    CoordMap,
    DenominatorFormUnsupported,
    _rat,
    lean_expr,
    lean_lambda,
)
from .lean_names import lean_function_name, lean_name

NS = "AutoEIF.IncrementalPropensity"
#: The route's nuisance heads are the generator's own binders, spelled as they are.
_NUISANCE = {h: f"({h} {{args}})" for h in ("pi", "mu1", "mu0")}
TOP = "(⊤ : Submodule ℝ ↥(L2ZeroMean P))"


def names(spec: ProblemSpec) -> Dict[str, Any]:
    p = spec.estimand.params
    sym = bool(p["delta_symbolic"])
    return {"out": p["outcome"], "trt": p["treatment"], "cov": p["covariate"],
            "pi": "pi", "mu1": "mu1", "mu0": "mu0", "symbolic": sym,
            "delta": p["delta"] if sym else None,
            "delta_value": None if sym else p["delta"],
            "delta_lean": p["delta"] if sym else _rat(p["delta"])}


def _lean(n) -> Dict[str, Any]:
    """``n`` with the user's coordinates and the symbolic ``δ`` spelled as the
    certificate spells them; the lookups (nuisance atoms, SymPy symbols) keep the
    user's names."""
    out = dict(n, out=lean_name(n["out"]), trt=lean_name(n["trt"]), cov=lean_name(n["cov"]))
    if n["symbolic"]:
        out["delta"] = out["delta_lean"] = lean_function_name(n["delta"])
    return out


def _delta_ir(n) -> IRNode:
    return ScalarParam(n["delta"]) if n["symbolic"] else Const(Fraction(n["delta_value"]))


def incremental_representer_for(spec: ProblemSpec) -> IRNode:
    """The compiled derivative's representer, from the ESTIMAND alone:

        δ/D · A(Y − μ₁) + 1/D · (1 − A)(Y − μ₀) + δ(μ₁ − μ₀)(A − π)/D²
          + (δπμ₁ + (1 − π)μ₀)/D,      D = δπ + 1 − π.
    """
    n = names(spec)
    x = Obs(n["cov"])
    a, y = Obs(n["trt"]), Obs(n["out"])
    pi, m1, m0 = (Nuisance(n["pi"], (x,)), Nuisance(n["mu1"], (x,)),
                  Nuisance(n["mu0"], (x,)))
    d = _delta_ir(n)
    neg = Const(Fraction(-1))
    one = Const(Fraction(1))
    D = Add((Mul((d, pi)), one, Mul((neg, pi))))
    inv = Pow(D, -1)
    arm1 = Mul((d, inv, a, Add((y, Mul((neg, m1))))))
    arm0 = Mul((inv, Add((one, Mul((neg, a)))), Add((y, Mul((neg, m0))))))
    chain = Mul((d, Pow(D, -2), Add((m1, Mul((neg, m0)))), Add((a, Mul((neg, pi))))))
    plug = Mul((inv, Add((Mul((d, pi, m1)), Mul((Add((one, Mul((neg, pi)))), m0))))))
    return Add((arm1, arm0, chain, plug))


def _fns(n) -> str:
    base = f"{n['cov']} {n['trt']} {n['out']} {n['pi']} {n['mu1']} {n['mu0']}"
    return base + (f" {n['delta']}" if n["symbolic"] else "")


def _fn_sig(n) -> str:
    sig = (f"({n['cov']} {n['trt']} {n['out']} : Ω → ℝ) "
           f"({n['pi']} {n['mu1']} {n['mu0']} : ℝ → ℝ)")
    return sig + (f" ({n['delta']} : ℝ)" if n["symbolic"] else "")


def law_args(n) -> str:
    c = n["cov"]
    return (f"{n['delta_lean']} (fun ω => {n['pi']} ({c} ω)) {n['trt']} {n['out']} "
            f"(fun ω => {n['mu1']} ({c} ω)) (fun ω => {n['mu0']} ({c} ω))")


def hyp_binder(n) -> str:
    """The ONLY hypothesis: the law. It mentions no candidate, influence
    function, tangent space or efficiency, and no positivity."""
    return f"(h : {NS}.IPSILaw P mXA mX {law_args(n)})"


_SIG = ("(mXA mX : MeasurableSpace Ω) [m₀ : MeasurableSpace Ω] (P : Measure Ω) "
        "[IsProbabilityMeasure P]")
_AMBIENT = "[m₀ : MeasurableSpace Ω] (P : Measure Ω) [IsProbabilityMeasure P]"


def _args(n) -> str:
    return f"mXA mX P {_fns(n)} h"


def _memlp(n) -> str:
    return f"(hRepr_memLp {_args(n)})"


def psi_coords(n) -> CoordMap:
    c = n["cov"]
    psi = (f"({NS}.psi P {n['delta_lean']} (fun ω => {n['pi']} ({c} ω)) "
           f"(fun ω => {n['mu1']} ({c} ω)) (fun ω => {n['mu0']} ({c} ω)))")
    return CoordMap(param={"psi_plug": psi}, nuisance=_NUISANCE)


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
            f"  hRepr {_fns(n)} = {lean_lambda(incremental_representer_for(spec), coords=CoordMap(nuisance=_NUISANCE))}")


def deriv_binding(spec: ProblemSpec, scale: str = "") -> str:
    n = _lean(names(spec))
    rhs = (f"(_root_.innerSL ℝ (hh.toLp (hRepr {_fns(n)}))).comp\n"
           f"      ((L2ZeroMean P).subtypeL.comp T.subtypeL)")
    if scale:
        rhs = f"({scale} : ℝ) • ({rhs})"
    return (f"∀ {{Ω : Type*}} {_AMBIENT} {_fn_sig(n)}\n"
            f"    (hh : MemLp (hRepr {_fns(n)}) 2 P) (T : Submodule ℝ ↥(L2ZeroMean P)),\n"
            f"  deriv P {_fns(n)} hh T = {rhs}")


def _neg_pow_bases(node: IRNode, out: List[IRNode]) -> List[IRNode]:
    if isinstance(node, Pow) and node.exp < 0 and node.base not in out:
        out.append(node.base)
    for c in node.children():
        _neg_pow_bases(c, out)
    return out


_IPSI_DENOMINATOR_CODE = "IPSI_DENOMINATOR_NOT_D_POWER"
_IPSI_DENOMINATOR_SUMMARY = (
    "a denominator of the candidate is not a constant multiple of D or D² "
    "(D = δπ + 1 − π) and not c·π^i·(1 − π)^j either; this route assumes no "
    "positivity of π, so it proves candidates that divide by powers of D or by "
    "π and 1 − π (the latter equal to the prelude's candidate almost surely, with "
    "x / 0 = 0 at {π = 0, A = 0} and {π = 1, A = 1})")


def _power_of_D(base: IRNode, n):
    """``(c, k)`` with ``base = c · D^k``, ``D = δπ + 1 − π``, ``k ∈ {1, 2}``.

    Computed by SymPy, then CHECKED by Lean (`ring`) in the generated proof: a
    wrong ``(c, k)`` fails the kernel, it cannot make a proof go through.
    """
    import sympy as sp

    from ..ir import to_sympy

    b = to_sympy(base)
    pis = [f for f in b.atoms(sp.Function) if type(f).__name__ == n["pi"]]
    if len(pis) != 1:
        raise DenominatorFormUnsupported(
            f"denominator {b} is not a function of one propensity atom",
            code=_IPSI_DENOMINATOR_CODE, summary=_IPSI_DENOMINATOR_SUMMARY)
    pi = pis[0]
    if n["symbolic"]:
        # δ as `to_sympy` renders it (its assumptions are the IR's, not this module's).
        ds = [s for s in b.free_symbols if s.name == n["delta"]]
        d = ds[0] if ds else sp.Symbol(n["delta"])
    else:
        d = sp.Rational(n["delta_value"].numerator, n["delta_value"].denominator)
    D = d * pi + 1 - pi
    for k in (1, 2):
        c = sp.cancel(b / D ** k)
        if not c.has(pi) and c.is_number and c != 0:
            return sp.Rational(c), k
        if n["symbolic"] and not c.has(pi) and c.free_symbols <= {d} and c.is_constant():
            return c, k
    raise DenominatorFormUnsupported(
        f"denominator {b} is not a constant multiple of D or D²",
        code=_IPSI_DENOMINATOR_CODE, summary=_IPSI_DENOMINATOR_SUMMARY)


def _pole_form(base: IRNode, n) -> bool:
    """``base = c · π^i · (1 − π)^j`` for a numeric ``c``, ``i, j ∈ {0, 1, 2}``, not both 0.

    The AIPW spelling divides by the propensity itself (``A(Y − μ₁)/π``,
    ``(1 − A)(Y − μ₀)/(1 − π)``). Such a candidate is the compiled one only
    where the divisions are not by zero; the proof closes the null set in the
    other cases from ``π = E[A | X]`` (``A_zero_of_pi_zero_ae`` and
    ``A_one_of_pi_one_ae``). Checked by Lean (`field_simp; ring`), so a wrong
    reading cannot make a proof go through."""
    import sympy as sp

    from ..ir import to_sympy

    b = to_sympy(base)
    pis = [f for f in b.atoms(sp.Function) if type(f).__name__ == n["pi"]]
    if len(pis) != 1:
        return False
    pi = pis[0]
    for i in range(3):
        for j in range(3):
            if i == j == 0:
                continue
            c = sp.cancel(b / (pi ** i * (1 - pi) ** j))
            if not c.has(pi) and c.is_number and c != 0:
                return True
    return False


def _D_text(n) -> str:
    c = n["cov"]
    return f"{n['delta_lean']} * {n['pi']} ({c} ω) + 1 - {n['pi']} ({c} ω)"


def _nonzero(bases: List[IRNode], n, coords=None, poles=None) -> str:
    """`D > 0` from the law; then every denominator base is rewritten, by
    `ring`, to `c · D^k` -- so `field_simp` only ever meets `D`, whose
    non-vanishing is `hD0`, whatever order it puts a sum in."""
    dtext = _D_text(_lean(n))
    lines = [f"  have hD : 0 < {dtext} :=\n"
             f"    {NS}.D_pos h.delta_pos (h.pi_unit ω).1 (h.pi_unit ω).2",
             "  have hD0 : " + dtext + " ≠ 0 := ne_of_gt hD",
             ]
    for b in bases:
        if isinstance(b, Const):
            continue                    # a numeral: field_simp needs nothing
        rendered = lean_expr(b, coords=coords or CoordMap(nuisance=_NUISANCE))
        from ..ir import to_sympy

        num = to_sympy(b)
        if num.is_number:               # e.g. D at δ = 1: `1·π + 1 − π`
            lines.append(f"  rw [show {rendered} = {_rat(Fraction(str(num)))} by ring]")
            continue
        try:
            c, k = _power_of_D(b, n)
        except DenominatorFormUnsupported:
            if poles is not None and _pole_form(b, n):
                poles.append(b)         # divides by π or 1 − π: closed a.e. below
                continue
            raise
        cf = Fraction(int(c.p), int(c.q)) if hasattr(c, "p") else None
        ctext = _rat(cf) if cf is not None else f"({c})"
        # A PRODUCT of D's, not a power: `field_simp` discharges `D * D ≠ 0`
        # factor by factor from `hD0`, but expanded `(1 * D ^ 2)⁻¹` into a
        # polynomial it cannot show non-zero.
        dd = " * ".join([f"({dtext})"] * k)
        rhs = dd if (cf is not None and cf == 1) else f"{ctext} * ({dd})"
        lines.append(f"  rw [show {rendered} = {rhs} by ring]")
    return "\n".join(lines) + "\n"


_UNFOLD = (f"{NS}.candidateRaw, {NS}.hRepr, {NS}.arm1, {NS}.arm0, {NS}.chain, "
           f"{NS}.plug, {NS}.w1, {NS}.w0, {NS}.w2, {NS}.Dd")


def body(spec: ProblemSpec, candidate: IRNode) -> str:
    raw_names = names(spec)
    n = _lean(raw_names)
    fns, sig = _fns(n), _fn_sig(n)
    la = law_args(n)
    repr_ir = incremental_representer_for(spec)
    h_term = lean_lambda(repr_ir, coords=CoordMap(nuisance=_NUISANCE))
    raw = lean_lambda(candidate, coords=psi_coords(n))
    hb_repr = _nonzero(_neg_pow_bases(repr_ir, []), raw_names)
    poles: List[IRNode] = []
    hb_cand = _nonzero(_neg_pow_bases(candidate, []), raw_names, psi_coords(n), poles)
    # `field_simp` re-normalises a sum (D became `1 − π + π·δ`) and then cannot
    # match `hD0`, leaving inverses. Abstracting D to an opaque `dd` first
    # means it never sees a sum to reorder; `subst` restores D for `ring`.
    _GEN = (f"  generalize hDdef : ({_D_text(n)}) = dd at hD0 ⊢\n"
            f"  field_simp\n  subst hDdef\n  ring")
    _gen1 = (f"generalize hDdef : ({_D_text(n)}) = dd at hD0 ⊢; field_simp; "
             f"subst hDdef; first | ring1 | (ring_nf; done)")
    # An arrangement written for a BINARY treatment (`(δA + 1 − A)/D · (Y − Aμ₁ − (1−A)μ₀)`
    # uses `A² = A` and `A(1−A) = 0`) is the compiled one on each cell of `A ∈ {0, 1}`
    # (`IPSILaw.A_binary`). AutoEIF's own arrangement closes in the first alternative.
    _GEN_ALT = (f"  first\n    | ({_gen1})\n"
                f"    | (rcases h.A_binary ω with hA | hA <;>\n"
                f"        (simp only [hA]; {_gen1}))")
    at_one = ""
    if not n["symbolic"] and Fraction(n["delta_value"]) == 1 and not poles:
        at_one = f'''
/-- **δ = 1: the WHOLE candidate is `Y − E[Y]`.** Not a term-by-term match:
the prelude's `candidateRaw_at_one` proves it from the law, through
`ψ₁(P) = E_P[Y]` (the tower identity) and `hRepr = Y` at `δ = 1`. -/
theorem whole_candidate_at_one {_SIG} {sig}
    {hyp_binder(n)} :
    (candidate {_args(n)}).raw = fun ω => {n['out']} ω - ∫ ω', {n['out']} ω' ∂P := by
  show ({raw}) = _
  rw [candidate_raw_eq {_args(n)}]
  exact {NS}.candidateRaw_at_one h
'''
    c_, pi_, a_ = n["cov"], n["pi"], n["trt"]
    p_D = f"{n['delta_lean']} * p + 1 - p"
    _gen_p = (f"generalize hDdef : ({p_D}) = dd at hD0 ⊢; field_simp; "
              f"subst hDdef; first | ring1 | (ring_nf; done)")
    if poles:
        eq_block = f'''/-- AutoEIF's candidate IS the prelude's candidate, ALMOST SURELY. The candidate
divides by the propensity (`A(Y − μ₁)/π`, `(1 − A)(Y − μ₀)/(1 − π)`), which equals the
prelude's candidate wherever `0 < π < 1`. At `π = 0` the law forces `A = 0`, and at
`π = 1` it forces `A = 1`, almost surely (`A_zero_of_pi_zero_ae`,
`A_one_of_pi_one_ae`, from `π = E[A | σ(X)]`); on those cells the two sides agree
by `x / 0 = 0`. No positivity hypothesis. -/
theorem candidate_raw_ae_eq {_SIG} {sig}
    {hyp_binder(n)} :
    ({raw}) =ᵐ[P] {NS}.candidateRaw P {la} := by
  filter_upwards [{NS}.A_zero_of_pi_zero_ae h, {NS}.A_one_of_pi_one_ae h] with ω h0 h1
  have hπ := h.pi_unit ω
  have hbin := h.A_binary ω
  try beta_reduce at h0 h1 hπ hbin
  simp only [{_UNFOLD}]
{hb_cand}  generalize {pi_} ({c_} ω) = p at *
  generalize {a_} ω = a at *
  by_cases hp0 : p = 0
  · have ha := h0 hp0
    subst ha
    subst hp0
    first | (simp; ring1) | (simp; ring_nf; done) | (simp; done) | (ring_nf; simp; done)
  by_cases hp1 : p = 1
  · have ha := h1 hp1
    subst ha
    subst hp1
    first | (simp; ring1) | (simp; ring_nf; done) | (simp; done) | (ring_nf; simp; done)
  have hq : 1 - p ≠ 0 := sub_ne_zero.mpr (Ne.symm hp1)
  -- the same fact in the spellings `field_simp` meets (`-1 * p + 1`, `-p + 1`, `1 + -p`)
  have hq1 : -1 * p + 1 ≠ 0 := by intro e; apply hq; linarith
  have hq2 : -p + 1 ≠ 0 := by intro e; apply hq; linarith
  have hq3 : 1 + -p ≠ 0 := by intro e; apply hq; linarith
  rcases hbin with hA | hA <;> subst hA <;> ({_gen_p})
'''
    else:
        eq_block = f'''/-- AutoEIF's candidate IS the prelude's candidate, pointwise. -/
theorem candidate_raw_eq {_SIG} {sig}
    {hyp_binder(n)} :
    ({raw}) = {NS}.candidateRaw P {la} := by
  funext ω
  simp only [{_UNFOLD}]
{hb_cand}{_GEN_ALT}

theorem candidate_raw_ae_eq {_SIG} {sig}
    {hyp_binder(n)} :
    ({raw}) =ᵐ[P] {NS}.candidateRaw P {la} :=
  Filter.Eventually.of_forall fun ω => congrFun (candidate_raw_eq {_args(n)}) ω
'''
    return f'''
/-- The compiled derivative's representer, rendered from the canonical IR built
from the ESTIMAND. Never from the candidate. -/
noncomputable def hRepr {sig} : Ω → ℝ :=
  {h_term}

/-- `hRepr` IS the prelude's representer, pointwise, wherever `D ≠ 0` -- which
the law makes everywhere. -/
theorem hRepr_eq {_SIG} {sig}
    {hyp_binder(n)} :
    hRepr {fns} = {NS}.hRepr {la} := by
  funext ω
  simp only [hRepr, {_UNFOLD}]
{hb_repr}{_GEN}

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

{eq_block}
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
`IPSILaw` -- no positivity of the propensity assumed. -/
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
  exact {NS}.incremental_propensity_isEIF h
{at_one}'''
