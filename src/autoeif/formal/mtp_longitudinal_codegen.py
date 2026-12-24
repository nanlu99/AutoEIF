"""Lean text for the two-stage modified-treatment-policy route.

``θ(P) = E[m₁(A₁ᵈ, L₁)]`` (Díaz et al. 2023, Theorem 1) for binary covariates
and treatments and a policy TABLE per stage. The analytic core is
``lean/proofs/ModifiedTreatmentPolicyLongitudinal.lean``, inlined as the
prelude: the two residual blocks are centred by the regression and by Theorem
1's recursion, so ``∫ K = θ``, and ``K ∈ L²`` from bounded density ratios.

Three bound objects:

* ``hRepr`` -- rendered from :func:`mtp2_representer_for`, which reads the
  ESTIMAND and the policy tables only (Theorem 2 at ``τ = 2``, uncentred, with
  ``r_t = g_tᵈ/g_t`` and the shifted regressions); proved pointwise equal to the
  prelude's ``hRepr`` at the law's arguments;
* ``deriv`` -- ``⟪hRepr, ·⟫``, pinned outside the artifact;
* ``candidate.raw`` -- the IR the derivation produced (the closed derivative in
  its binary normal form over the two treatments); proved pointwise equal to the
  prelude's ``candidateRaw`` on each of the sixteen cells of
  ``(L₁, A₁, L₂, A₂)``, where the policy polynomials evaluate to numerals and the
  denominators are the positive stage propensities ``g_t`` or ``1 − g_t``.
"""
from __future__ import annotations

from fractions import Fraction
from typing import Any, Dict, Tuple

import sympy as sp

from ..ir import Add, Const, IRNode, Mul, Nuisance, Obs, Pow, from_sympy, to_sympy
from ..spec import ProblemSpec
from .lean_codegen import CoordMap, lean_expr, lean_lambda
from .lean_names import lean_name

NS = "AutoEIF.ModifiedTreatmentPolicyLongitudinal"
TOP = "(⊤ : Submodule ℝ ↥(L2ZeroMean P))"
NUISANCES = ("m_1", "m_2", "g_1", "g_2")
#: The route's nuisance heads are the generator's own binders, spelled as they are.
_NUISANCE = {h: f"({h} {{args}})" for h in NUISANCES}
_COORDS = CoordMap(nuisance=_NUISANCE)
ONE, ZERO, NEG = Const(Fraction(1)), Const(Fraction(0)), Const(Fraction(-1))


def names(spec: ProblemSpec) -> Dict[str, Any]:
    p = spec.estimand.params
    (c1, t1), (c2, t2) = p["stages"]
    return {"l1": c1, "a1": t1, "l2": c2, "a2": t2, "y": p["outcome"],
            "tables": [dict(t) for t in p["policy"]]}


def _lean(n) -> Dict[str, Any]:
    """``n`` with the coordinates spelled as the certificate spells them; the
    policy tables and the lookups keep the user's names."""
    return dict(n, **{r: lean_name(n[r]) for r in ("l1", "a1", "l2", "a2", "y")})


def _sub(x: IRNode, y: IRNode) -> IRNode:
    return Add((x, Mul((NEG, y))))


def _ind(x: IRNode, v: int) -> IRNode:
    """``1{x = v}`` for binary ``x``."""
    return x if v == 1 else _sub(ONE, x)


def _policy(table: Dict, a: IRNode, lv: IRNode) -> IRNode:
    """The table's multilinear interpolant (``autoeif.policy_targets.table_polynomial``)."""
    return Add(tuple(Mul((Const(Fraction(int(img))), _ind(a, int(ka)), _ind(lv, int(kl))))
                     for (ka, kl), img in sorted(table.items())))


def _pieces(spec: ProblemSpec) -> Dict[str, IRNode]:
    """The representer's pieces, from the ESTIMAND and the policy tables only."""
    n = names(spec)
    L1, A1, L2, A2, Y = (Obs(n[r]) for r in ("l1", "a1", "l2", "a2", "y"))
    g1 = Nuisance("g_1", (ONE, L1))
    g2 = Nuisance("g_2", (ONE, L1, A1, L2))
    d1, d2 = _policy(n["tables"][0], A1, L1), _policy(n["tables"][1], A2, L2)

    def G(g, s: IRNode) -> IRNode:            # g_t(s | h) for binary s
        return Add((Mul((s, g)), Mul((_sub(ONE, s), _sub(ONE, g)))))

    def gd(g, table, A, L) -> IRNode:         # g_tᵈ(A | h) = Σ_s 1{d(s, L) = A} g_t(s | h)
        terms = []
        for s in (0, 1):
            ds = _policy(table, Const(Fraction(s)), L)
            ind = Add((Mul((ds, A)), Mul((_sub(ONE, ds), _sub(ONE, A)))))
            terms.append(Mul((ind, G(g, Const(Fraction(s))))))
        return Add(tuple(terms))

    r1 = Mul((gd(g1, n["tables"][0], A1, L1), Pow(G(g1, A1), -1)))
    r2 = Mul((gd(g2, n["tables"][1], A2, L2), Pow(G(g2, A2), -1)))
    return {"g1": g1, "g2": g2, "r1": r1, "r2": r2, "Y": Y,
            "M2": Nuisance("m_2", (A2, L1, A1, L2)),
            "M2d": Nuisance("m_2", (d2, L1, A1, L2)),
            "M1": Nuisance("m_1", (A1, L1)),
            "M1d": Nuisance("m_1", (d1, L1))}


def mtp2_representer_for(spec: ProblemSpec) -> IRNode:
    """``K = r₁(M₂ᵈ − M₁) + (r₁ r₂)(Y − M₂) + M₁ᵈ``, Theorem 2 at ``τ = 2``."""
    p = _pieces(spec)
    return Add((Mul((p["r1"], _sub(p["M2d"], p["M1"]))),
                Mul((Mul((p["r1"], p["r2"])), _sub(p["Y"], p["M2"]))),
                p["M1d"]))


# ----------------------------------------------------------------- Lean text

def _fns(n) -> str:
    return f"{n['l1']} {n['a1']} {n['l2']} {n['a2']} {n['y']} m_1 m_2 g_1 g_2"


def _fn_sig(n) -> str:
    return (f"({n['l1']} {n['a1']} {n['l2']} {n['a2']} {n['y']} : Ω → ℝ) "
            f"(m_1 : ℝ → ℝ → ℝ) (m_2 : ℝ → ℝ → ℝ → ℝ → ℝ) "
            f"(g_1 : ℝ → ℝ → ℝ) (g_2 : ℝ → ℝ → ℝ → ℝ → ℝ)")


def law_args(spec: ProblemSpec) -> str:
    p, n = _pieces(spec), _lean(names(spec))
    coords = f"{n['l1']} {n['a1']} {n['l2']} {n['a2']} "
    return coords + " ".join(f"({lean_lambda(p[k], coords=_COORDS)})" if k != "Y" else n["y"]
                             for k in ("g1", "g2", "r1", "r2", "Y", "M2", "M2d", "M1", "M1d"))


def hyp_binder(spec: ProblemSpec) -> str:
    """The ONLY hypothesis: the law (with its positivity). It mentions no
    candidate, influence function, tangent space or efficiency."""
    return f"(h : {NS}.MTP2Law P v1 v2 {law_args(spec)})"


_SIG = ("(v1 v2 : MeasurableSpace Ω) [m₀ : MeasurableSpace Ω] (P : Measure Ω) "
        "[IsProbabilityMeasure P]")
_AMBIENT = "[m₀ : MeasurableSpace Ω] (P : Measure Ω) [IsProbabilityMeasure P]"


def _args(n) -> str:
    return f"v1 v2 P {_fns(n)} h"


def psi_text(spec: ProblemSpec) -> str:
    return f"({NS}.psi P ({lean_lambda(_pieces(spec)['M1d'], coords=_COORDS)}))"


def psi_coords(spec: ProblemSpec) -> CoordMap:
    return CoordMap(param={"psi_plug": psi_text(spec)}, nuisance=_NUISANCE)


def expected_type(spec: ProblemSpec) -> str:
    n = _lean(names(spec))
    return (f"∀ {{Ω : Type*}} {_SIG} {_fn_sig(n)}\n    {hyp_binder(spec)},\n"
            f"  Pathwise.IsEfficientInfluenceFunction\n"
            f"    P {TOP}\n"
            f"    (deriv P {_fns(n)} (hRepr_memLp {_args(n)}) {TOP})\n"
            f"    (candidate {_args(n)}).toL2ZeroMean")


def candidate_binding(spec: ProblemSpec, candidate: IRNode) -> str:
    n = _lean(names(spec))
    return (f"∀ {{Ω : Type*}} {_SIG} {_fn_sig(n)}\n    {hyp_binder(spec)},\n"
            f"  (candidate {_args(n)}).raw = "
            f"{lean_lambda(candidate, coords=psi_coords(spec))}")


def hrepr_binding(spec: ProblemSpec) -> str:
    n = _lean(names(spec))
    return (f"∀ {{Ω : Type*}} {_fn_sig(n)},\n"
            f"  hRepr {_fns(n)} = {lean_lambda(mtp2_representer_for(spec), coords=_COORDS)}")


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

CELLS = ((1, 1), (1, 0), (0, 1), (0, 0))


def split_branches(spec: ProblemSpec, candidate: IRNode) -> Dict[Tuple[int, int], IRNode]:
    """``{(a₁, a₂): C}``: the candidate on each treatment cell, by substitution
    (the pipeline's normal form is ``Σ 1{cell}·C``)."""
    n = names(spec)
    a1 = sp.Symbol(f"{n['a1']}_star", real=True)
    a2 = sp.Symbol(f"{n['a2']}_star", real=True)
    expr = to_sympy(candidate)
    return {(v1, v2): from_sympy(expr.subs({a1: v1, a2: v2}), nuisance_names=NUISANCES,
                                 param_names={"psi_plug"})
            for v1, v2 in CELLS}


#: Enough to evaluate a cell's policy and indicator polynomials to numerals.
#: `neg_add_cancel` matters: the IR spells `1 − x` as `-1 * x + 1`, so `x = 1`
#: leaves `-1 + 1`, and an unevaluated `(… * (-1 + 1) + g)⁻¹` is a denominator
#: `field_simp` cannot show non-zero.
_ARITH = ("pow_two, mul_one, one_mul, mul_zero, zero_mul, sub_zero, sub_self, add_zero, "
          "zero_add, neg_add_cancel, add_neg_cancel")


def _evaluated(node: IRNode, env: Dict[str, Fraction]) -> IRNode:
    """``node`` with the coordinates in ``env`` replaced by numerals and the
    arithmetic the cell's ``simp`` performs carried out: numerals folded, a
    product with a zero factor dropped. Nothing is cancelled against anything
    else, so a denominator that merely equals a numerator survives, as it does
    in the goal."""
    if isinstance(node, Obs):
        return Const(env[node.name]) if node.name in env else node
    if isinstance(node, Add):
        parts = [_evaluated(a, env) for a in node.args]
        total = sum((q.value for q in parts if isinstance(q, Const)), Fraction(0))
        rest = [q for q in parts if not isinstance(q, Const)]
        return Add(tuple(rest + ([Const(total)] if total or not rest else [])))
    if isinstance(node, Mul):
        parts = [_evaluated(a, env) for a in node.args]
        scale = Fraction(1)
        for q in parts:
            if isinstance(q, Const):
                scale *= q.value
        rest = [q for q in parts if not isinstance(q, Const)]
        if scale == 0:
            return ZERO
        return Mul(tuple(rest + ([Const(scale)] if scale != 1 or not rest else [])))
    if isinstance(node, Pow):
        base = _evaluated(node.base, env)
        if isinstance(base, Const) and base.value != 0:
            return Const(base.value ** node.exp)
        return Pow(base, node.exp)
    return node


def _denominators(node: IRNode):
    """Every base raised to a negative power in ``node``."""
    if isinstance(node, Pow) and node.exp < 0:
        yield node.base
    for child in node.children():
        yield from _denominators(child)


def _shifted_denominator_stages(spec: ProblemSpec, branch: IRNode,
                                vl1: int, vl2: int) -> Tuple[int, ...]:
    """The stages ``t`` whose propensity enters the branch, on the cell with the
    covariates at ``(vl1, vl2)``, through a denominator ``-1 + g_t``.

    The IR spells ``1/(1 - g)`` as ``(-1 + g)⁻¹``, a denominator ``field_simp``
    clears only with ``-1 + G ≠ 0`` in context, a fact the cell's ``1 - G ≠ 0``
    gives by ``linarith``. Which stages need it is read off the evaluated
    branch, so a cell where the covariate numerals remove every such
    denominator is left as it is.
    """
    n = names(spec)
    evaluated = _evaluated(branch, {n["l1"]: Fraction(vl1), n["l2"]: Fraction(vl2)})
    stages = set()
    for base in _denominators(evaluated):
        if not isinstance(base, Add):
            continue
        shifts = [a for a in base.args if isinstance(a, Const)]
        gs = [a for a in base.args if isinstance(a, Nuisance) and a.name in ("g_1", "g_2")]
        if len(base.args) == 2 and len(shifts) == 1 and shifts[0].value == -1 and len(gs) == 1:
            stages.add(int(gs[0].name[-1]))
    return tuple(sorted(stages))


def body(spec: ProblemSpec, candidate: IRNode) -> str:
    n = _lean(names(spec))
    fns, sig = _fns(n), _fn_sig(n)
    pc = psi_coords(spec)
    repr_ir = mtp2_representer_for(spec)
    raw = lean_lambda(candidate, coords=pc)
    raw_body = lean_expr(candidate, coords=pc)
    cells = split_branches(spec, candidate)
    l1, a1, l2, a2 = n["l1"], n["a1"], n["l2"], n["a2"]

    def ind(v, x):
        return f"{x} ω" if v == 1 else f"(1 - {x} ω)"
    split_rhs = " + ".join(f"{ind(v1, a1)} * {ind(v2, a2)} * branch{v1}{v2} P {fns} ω"
                           for v1, v2 in CELLS)
    branch_names = ", ".join(f"branch{v1}{v2}" for v1, v2 in CELLS)
    branch_defs = "\n".join(
        f"""/-- AutoEIF's candidate on the cell `{a1} = {v1}`, `{a2} = {v2}`, as the
derivation's own IR. -/
noncomputable def branch{v1}{v2} {_AMBIENT} {sig} : Ω → ℝ :=
  {lean_lambda(cells[(v1, v2)], coords=pc)}
""" for v1, v2 in CELLS)

    def case(vl1, va1, vl2, va2) -> str:
        g1t = f"g_1 1 ({vl1} : ℝ)"
        g2t = f"g_2 1 ({vl1} : ℝ) ({va1} : ℝ) ({vl2} : ℝ)"
        return "\n".join([
            f"  · -- {l1} = {vl1}, {a1} = {va1}, {l2} = {vl2}, {a2} = {va2}",
            "    have hg1 := h.g1_pos ω",
            "    have hg2 := h.g2_pos ω",
            "    simp only [eL1, eA1, eL2, eA2] at hg1 hg2",
            f"    have hp1 : {g1t} ≠ 0 := ne_of_gt hg1.1",
            f"    have hq1 : 1 - {g1t} ≠ 0 := sub_ne_zero.mpr (ne_of_gt hg1.2)",
            f"    have hp2 : {g2t} ≠ 0 := ne_of_gt hg2.1",
            f"    have hq2 : 1 - {g2t} ≠ 0 := sub_ne_zero.mpr (ne_of_gt hg2.2)",
            # the same facts in the spelling the IR renders `1 − g` with, which
            # is what `field_simp` meets before it normalises anything
            f"    have hr1 : -1 * {g1t} + 1 ≠ 0 := by",
            f"      rw [show -1 * {g1t} + 1 = 1 - {g1t} by ring]; exact hq1",
            f"    have hr2 : -1 * {g2t} + 1 ≠ 0 := by",
            f"      rw [show -1 * {g2t} + 1 = 1 - {g2t} by ring]; exact hq2",
            f"    rw [candidate_split {_args(n)} ω]",
            f"    simp only [{branch_names}, {NS}.candidateRaw]",
            # ψ is a term with a binder; make it opaque while both occurrences
            # are still spelled identically, before any rewriting reaches it.
            f"    generalize hΨ : {psi_text(spec)} = Ψ",
            f"    simp only [{NS}.hRepr, eL1, eA1, eL2, eA2]",
            f"    simp only [{_ARITH}]",
            # `field_simp` clears `(1 - g)⁻¹` but not the IR's spelling
            # `(-1 * g + 1)⁻¹`: respell it, by `ring`.
            f"    try rw [show -1 * {g1t} + 1 = 1 - {g1t} by ring]",
            f"    try rw [show -1 * {g2t} + 1 = 1 - {g2t} by ring]",
            # Opaque propensities: `field_simp` then meets only variables with
            # their non-vanishing in context.
            f"    generalize hG1 : {g1t} = G1 at hp1 hq1 ⊢",
            f"    generalize hG2 : {g2t} = G2 at hp2 hq2 ⊢",
            # `(-1 + G)⁻¹` from the IR's spelling of `(1 - G)⁻¹`: its
            # non-vanishing from `hq`, only where this cell keeps one.
            *[f"    have hq{t}' : -1 + G{t} ≠ 0 := fun hh => hq{t} (by linarith)"
              for t in _shifted_denominator_stages(spec, cells[(va1, va2)], vl1, vl2)],
            # One pass clears the stage-one denominators and can leave
            # `G2 * G2⁻¹` on the A₁ ≠ A₂ cells; those pairs are
            # cancelled by name below.
            "    field_simp",
            # `field_simp` leaves `X * G2 * G2⁻¹` with
            # `G2 ≠ 0` in context; cancel such pairs by name, then `ring1`.
            "    try simp only [mul_inv_cancel_right₀ hp1, mul_inv_cancel_right₀ hp2,",
            "      mul_inv_cancel_right₀ hq1, mul_inv_cancel_right₀ hq2]",
            "    ring1",
        ])

    order = [(vl1, va1, vl2, va2) for va1 in (0, 1) for va2 in (0, 1)
             for vl1 in (0, 1) for vl2 in (0, 1)]
    cases = "\n".join(case(*c) for c in order)
    return f'''
/-- The compiled derivative's representer, rendered from the canonical IR built
from the ESTIMAND and the policy tables. Never from the candidate. -/
noncomputable def hRepr {sig} : Ω → ℝ :=
  {lean_lambda(repr_ir, coords=_COORDS)}

/-- `hRepr` IS the prelude's representer at the law's arguments. -/
theorem hRepr_eq {_SIG} {sig}
    {hyp_binder(spec)} :
    hRepr {fns} = {NS}.hRepr {_hrepr_args(spec)} := by
  funext ω
  simp only [hRepr, {NS}.hRepr]
  ring1

/-- Square-integrability of `hRepr`: a CONCLUSION, from the prelude. -/
theorem hRepr_memLp {_SIG} {sig}
    {hyp_binder(spec)} :
    MemLp (hRepr {fns}) 2 P := by
  rw [hRepr_eq {_args(n)}]
  exact {NS}.hRepr_memLp h

/-- **The pathwise derivative**, `dθ(g) = ⟪hRepr, g⟫`, from the COMPILED
representer only. -/
noncomputable def deriv {_AMBIENT} {sig}
    (hh : MemLp (hRepr {fns}) 2 P) (T : Submodule ℝ ↥(L2ZeroMean P)) : ↥T →L[ℝ] ℝ :=
  (_root_.innerSL ℝ (hh.toLp (hRepr {fns}))).comp
    ((L2ZeroMean P).subtypeL.comp T.subtypeL)

{branch_defs}
/-- The candidate IS the sum over the four treatment cells of the cell's
indicator times its branch, checked by `ring`. -/
theorem candidate_split {_SIG} {sig}
    {hyp_binder(spec)} (ω : Ω) :
    {raw_body} = {split_rhs} := by
  simp only [{branch_names}]
  ring1

/-- AutoEIF's candidate IS the prelude's candidate, pointwise, on each of the
sixteen cells of `({l1}, {a1}, {l2}, {a2})`. -/
theorem candidate_raw_eq {_SIG} {sig}
    {hyp_binder(spec)} :
    ({raw}) = {NS}.candidateRaw P {_hrepr_args(spec)} := by
  funext ω
  have bL1 : {l1} ω = 0 ∨ {l1} ω = 1 := h.L1_binary ω
  have bA1 : {a1} ω = 0 ∨ {a1} ω = 1 := h.A1_binary ω
  have bL2 : {l2} ω = 0 ∨ {l2} ω = 1 := h.L2_binary ω
  have bA2 : {a2} ω = 0 ∨ {a2} ω = 1 := h.A2_binary ω
  rcases bA1 with eA1 | eA1 <;> rcases bA2 with eA2 | eA2 <;>
    rcases bL1 with eL1 | eL1 <;> rcases bL2 with eL2 | eL2
{cases}

theorem candidate_raw_ae_eq {_SIG} {sig}
    {hyp_binder(spec)} :
    ({raw}) =ᵐ[P] {NS}.candidateRaw P {_hrepr_args(spec)} :=
  Filter.Eventually.of_forall fun ω => congrFun (candidate_raw_eq {_args(n)}) ω

/-- AutoEIF's candidate as a StatLean `CandidateIF`: obligations transported. -/
noncomputable def candidate {_SIG} {sig}
    {hyp_binder(spec)} : CandidateIF P where
  raw := {raw}
  memLp2 := MemLp.ae_eq (candidate_raw_ae_eq {_args(n)}).symm
    ({NS}.candidate_memLp_and_mean_zero h).1
  mean_zero :=
    (integral_congr_ae (candidate_raw_ae_eq {_args(n)})).trans
      ({NS}.candidate_memLp_and_mean_zero h).2

/-- **Headline.** The candidate is the efficient influence function of the
compiled derivative on the full tangent space, at every law satisfying
`MTP2Law`. -/
theorem autoeif_certificate {_SIG} {sig}
    {hyp_binder(spec)} :
    Pathwise.IsEfficientInfluenceFunction P {TOP}
      (deriv P {fns} (hRepr_memLp {_args(n)}) {TOP})
      (candidate {_args(n)}).toL2ZeroMean := by
  have hc : (candidate {_args(n)}).toL2ZeroMean = ({NS}.candidate h).toL2ZeroMean :=
    CandidateIF.toL2ZeroMean_eq_of_aeEq (candidate_raw_ae_eq {_args(n)})
  have hL : (hRepr_memLp {_args(n)}).toLp (hRepr {fns})
      = ({NS}.hRepr_memLp h).toLp ({NS}.hRepr {_hrepr_args(spec)}) :=
    MemLp.toLp_congr _ _ (Filter.Eventually.of_forall fun ω =>
      congrFun (hRepr_eq {_args(n)}) ω)
  have hd : deriv P {fns} (hRepr_memLp {_args(n)}) {TOP} = {NS}.derivCLM h {TOP} := by
    simp only [deriv, {NS}.derivCLM, hL]
  rw [hc, hd]
  exact {NS}.modified_treatment_policy_two_stage_isEIF h
'''


def _hrepr_args(spec: ProblemSpec) -> str:
    """The prelude's ``hRepr``/``candidateRaw`` arguments: the law's arguments
    without the two propensities (which only the law carries)."""
    p = _pieces(spec)
    return " ".join(f"({lean_lambda(p[k], coords=_COORDS)})" if k != "Y" else _lean(names(spec))["y"]
                    for k in ("r1", "r2", "Y", "M2", "M2d", "M1", "M1d"))
