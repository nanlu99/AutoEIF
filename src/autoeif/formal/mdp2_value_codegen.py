"""Lean text for the two-stage policy value in the MARKOV model M2.

The typed derivation is the non-Markov route's (:mod:`autoeif.formal.nmdp2_value_codegen`): the same
compiled derivative ``dρ = ⟪hRepr, ·⟫`` with ``hRepr = λ₁(R − q1) + η₀(f_012·g1 − q0) +
f_0·g0``. In the Markov model the candidate is its PROJECTION onto ``T_M2``
(:mod:`autoeif.policy_projection`): the stage-1 weight ``λ₁ = η₀η₁`` replaced by
``μ₁ = CondExp(λ₁ | S1, A1)`` (Kallus and Uehara 2020, Theorem 3, Table 4). The analytic
core is ``lean/proofs/MDP2Value.lean``, inlined: the non-Markov route's ``NMDP2Value.lean`` verbatim (the
densities, Assumption 1's η-clause per stage without division, Assumption 2, the
full-history bindings), the Markov-tangent library (``T_M2`` from M2's factorisation, the
projection step ``stage_resid_perp`` derived from the M2 clauses, the tangent connection
for the bounded block tilts as QMD paths), and the two-stage bridge (``MDP2DensityLaw`` =
``NMDP2Law`` at the natural filtration with the Markov ``π^e`` + M2's policy and emission
clauses; ``mdp2_value_isEIF`` via ``candidate_isEIF_of_membership`` on ``T_M2``,
``mdp2_value_isEIF_qmd`` on the closure).

Three bound objects, as for the M1 route:

* ``hRepr`` -- rendered from :func:`~autoeif.formal.nmdp2_value_codegen.representer_for`
  (the ESTIMAND), proved pointwise equal to ``NMDP2Value.hRepr``;
* ``deriv`` -- ``⟪hRepr, ·⟫``, pinned outside the artifact;
* ``candidate.raw`` -- the projected IR, bound to the prelude's ``cand3Raw`` at the
  prelude's ``target`` almost surely. Its atoms render as in the non-Markov route (``q1``, ``g1``, ``q0``,
  ``g0`` through ``NMDP2Law``'s bindings) and ``μ₁`` -- only after the node's whole
  structure is checked to be ``CondExp(λ₁ | S1, A1)`` with ``λ₁`` the derivation's own
  ratio product -- renders as the prelude's ``mu1``, DEFINED as Mathlib's
  ``P[λ₁ | σ(S1) ⊔ σ(A1)]``. Any other node renders as itself, so a wrong candidate
  reaches the kernel and is rejected there.
"""
from __future__ import annotations

from typing import Optional, Tuple

import sympy as sp

from ..ir import CondExp, IRNode
from ..spec import ProblemSpec
from . import nmdp2_value_codegen as m1
from .lean_codegen import lean_expr, lean_lambda

NS1 = m1.NS                       # AutoEIF.NMDP2Value
NS = "AutoEIF.MarkovTangent.MDP2Value"

names = m1.names
name_clash = m1.name_clash
representer_for = m1.representer_for


class _MarkovCoords(m1._TrajCoords):
    """The non-Markov route's spellings, plus ``μ₁`` as the prelude's ``mu1``."""

    BIND_SIGMA = False          # this route's law has no ``sS0 … sH1`` σ-algebras

    def __init__(self, n, spec: ProblemSpec):
        super().__init__(n)
        from ..policy_projection import markov_projection_atoms

        self.mu1 = markov_projection_atoms(spec)["mu1"]

    def _condexp(self, node, omega):
        if node == self.mu1:
            L = self.n["lean"]
            return (f"({NS}.mu1 P {L['pol']} f0 f01 f012 f0123 {L['s0']} {L['a0']} "
                    f"{L['s1']} {L['a1']} {omega})")
        return super()._condexp(node, omega)


def _coords(spec: ProblemSpec) -> _MarkovCoords:
    return _MarkovCoords(names(spec), spec)


class _Atoms(m1._Atoms):
    """The non-Markov route's atoms plus the Markov route's two recognised conditional-expectation shapes.

    A candidate written in textbook (Markov) form carries ``E[λ₁ | A1, S1]`` with the
    ratio product in SOME arrangement and ``E[R | A1, S1]`` in place of the compiled
    ``q1(H_a1)``. Neither is structurally the kernel's node, so both render literally
    (``P[fun ω' => … | comap (A1, S1)]``) and reach Lean as themselves; here they are
    READ as the ``mu1`` and ``q1`` atoms so the proof search can find the binding, and each
    recognised node is recorded so the generated proof states and PROVES the identity
    (``mu1_of_pair_*``: pointwise ``ring`` + the σ-algebra identity ``sig_pair``;
    ``q1_markov_pair_*``: the emission clause, almost surely). Nothing is trusted here:
    a wrong reading makes the generated ``have`` fail in Lean."""

    def __init__(self, n, co):
        super().__init__(n, co)
        #: CondExp nodes read as ``μ₁`` (body ≡ λ₁ polynomially, given {S1, A1}), in order
        self.mu_nodes: list = []
        #: CondExp nodes read as ``q1`` (body = R, given {S1, A1}), in order
        self.q_nodes: list = []

    def _lam1(self) -> sp.Expr:
        x = self.co.x
        base = m1._Atoms.to_sym          # the plain atoms; not the override (no comprehension-scope `super`)
        s = {k: base(self, x[k]) for k in ("pe0", "pe1", "f0", "f012")}
        return s["pe0"] * s["f0"] * self.u01() * s["pe1"] * s["f012"] * self.u0123()

    def to_sym(self, node: IRNode) -> sp.Expr:
        n = self.n
        if node == getattr(self.co, "mu1", None):
            return self.atom(("mu1",), lean_expr(node, coords=self.co))
        if (isinstance(node, CondExp) and len(node.given) == 2
                and set(node.given) == {n["s1"], n["a1"]}):
            if node.body == self.co.x["R"]:
                if node not in self.q_nodes:
                    self.q_nodes.append(node)
                return self.atom(("q1",), f"(q1 {self.S0} {self.A0} {self.S1} {self.A1})")
            body = self.to_sym(node.body)
            if sp.expand(body - self._lam1()) == 0:
                if node not in self.mu_nodes:
                    self.mu_nodes.append(node)
                return self.atom(("mu1",), lean_expr(self.co.mu1, coords=self.co))  # type: ignore[attr-defined]
        return super().to_sym(node)


def binding_plan(spec: ProblemSpec, candidate: IRNode) -> Optional[dict]:
    """``{"c", "uses_theta", "mu_nodes", "q_nodes"}`` with ``raw − cand3Raw(θ) = c·(Θ − θ)``
    as polynomials in the goal's atoms after the recognised Markov-form atoms
    (:class:`_Atoms`) are read as ``mu1``/``q1``, or ``None`` when the difference is not
    such a multiple (the kernel then refuses whatever is emitted). Untrusted proof
    search; the kernel checks it."""
    n = names(spec)
    co = _coords(spec)
    at = _Atoms(n, co)
    raw = at.to_sym(candidate)
    found = _coefficient(at, co, raw)
    if found is None:
        return None
    c, uses_theta = found
    return {"c": c, "uses_theta": uses_theta, "mu_nodes": list(at.mu_nodes),
            "q_nodes": list(at.q_nodes)}


def binding_coefficient(spec: ProblemSpec, candidate: IRNode) -> Optional[Tuple[str, bool]]:
    """``(c, uses_theta)`` of :func:`binding_plan` (no positivity needed: both sides divide
    by the same densities), or ``None``."""
    plan = binding_plan(spec, candidate)
    return None if plan is None else (plan["c"], plan["uses_theta"])


def _coefficient(at: "_Atoms", co: "_MarkovCoords", raw: sp.Expr) -> Optional[Tuple[str, bool]]:
    s = {k: at.to_sym(co.x[k]) for k in ("pe0", "f0", "f012", "q1", "g1", "q0", "g0", "R")}
    mu1 = at.atom(("mu1",), lean_expr(co.mu1, coords=co))  # same key as to_sym's
    T = at.target()
    eta0 = s["pe0"] * s["f0"] * at.u01()
    cand = (mu1 * (s["R"] - s["q1"]) + eta0 * (s["f012"] * s["g1"] - s["q0"])
            + s["f0"] * s["g0"] - T)
    diff = sp.expand(raw - cand)
    th = at.by_key.get(("Θ",))
    if diff == 0:
        return "0", th is not None
    if th is None:
        return None
    c = sp.cancel(diff / (th - T))
    if c.free_symbols & {th, T} or sp.expand(c * (th - T) - diff) != 0:
        return None
    return at.to_lean(sp.expand(c)), True


# ----------------------------------------------------------------- Lean text

_SIG = ("[m₀ : MeasurableSpace Ω] (P : Measure Ω) [IsProbabilityMeasure P] {σ : Type*} "
        "[MeasurableSpace σ] (ν : Measure σ) {α : Type*} [MeasurableSpace α] (μA : Measure α)")


def _hyp(n) -> str:
    L = n["lean"]
    return (f"(h : {NS}.MDP2DensityLaw P ν μA {L['s0']} {L['a0']} {L['s1']} {L['a1']} "
            f"{L['r']} f0 f01 f012 f0123 {L['pol']} q1 g1 q0 g0)")


def _args(n) -> str:
    return f"P ν μA {m1._fns(n)} h"


def _memlp(n) -> str:
    return f"(hRepr_memLp {_args(n)})"


def _tm2(n) -> str:
    L = n["lean"]
    return f"({NS}.TM2 P {L['s0']} {L['a0']} {L['s1']} {L['a1']} {L['r']})"


def _cand3_args(n) -> str:
    L = n["lean"]
    return (f"P {L['pol']} f0 f01 f012 f0123 q1 g1 q0 g0 {L['s0']} {L['a0']} {L['s1']} "
            f"{L['a1']} {L['r']}")


def _pe1(n) -> str:
    """The stage-1 policy as the prelude spells it: ``MDP2Value.peM π^e`` (Markov)."""
    return f"({NS}.peM {n['lean']['pol']})"


def _prelude_args(n) -> str:
    L = n["lean"]
    return (f"{L['pol']} {_pe1(n)} f0 f01 f012 f0123 q1 g1 q0 g0 "
            f"{L['s0']} {L['a0']} {L['s1']} {L['a1']} {L['r']}")


def _target(n) -> str:
    L = n["lean"]
    return (f"({NS1}.target P {L['pol']} {_pe1(n)} f0 f01 f012 f0123 "
            f"{L['s0']} {L['a0']} {L['s1']} {L['a1']} {L['r']})")


def _headline(n) -> str:
    L = n["lean"]
    fns, memlp, tm2 = m1._fns(n), _memlp(n), _tm2(n)
    return (f"Pathwise.IsEfficientInfluenceFunction P {tm2}\n"
            f"      (deriv P {fns} {memlp} {tm2})\n"
            f"      (candidate {_args(n)}).toL2ZeroMean\n"
            f"    ∧ ∃ spec : TangentAbstract.TangentSpec P,\n"
            f"      (∀ x ∈ spec.carrier, ∃ γ : AsymptoticStatistics.Core.QMDPath.QMDPath P,\n"
            f"        γ.score = x ∧ γ.dominating = P ∧ ∀ t, AutoEIF.MarkovTangent.MarkovMDP\n"
            f"          (γ.curve t) 1 ({NS}.σS2 {L['s0']} {L['s1']} {L['r']}) "
            f"({NS}.σA2 {L['a0']} {L['a1']})) ∧\n"
            f"      TangentAbstract.tangentSpace spec = {tm2}.topologicalClosure ∧\n"
            f"      Pathwise.IsEfficientInfluenceFunction P (TangentAbstract.tangentSpace spec)\n"
            f"        (deriv P {fns} {memlp} (TangentAbstract.tangentSpace spec))\n"
            f"        (candidate {_args(n)}).toL2ZeroMean")


def expected_type(spec: ProblemSpec) -> str:
    n = names(spec)
    return f"∀ {{Ω : Type*}} {_SIG} {m1._sig(n)}\n    {_hyp(n)},\n  {_headline(n)}"


def candidate_binding(spec: ProblemSpec, candidate: IRNode) -> str:
    n = names(spec)
    return (f"∀ {{Ω : Type*}} {_SIG} {m1._sig(n)}\n    {_hyp(n)},\n"
            f"  (candidate {_args(n)}).raw = {lean_lambda(candidate, coords=_coords(spec))}")


def hrepr_binding(spec: ProblemSpec) -> str:
    return m1.hrepr_binding(spec)


def deriv_binding(spec: ProblemSpec) -> str:
    return m1.deriv_binding(spec)


def _condexp_fn(node: CondExp, co) -> str:
    """The conditional expectation of ``node`` as a FUNCTION, spelled exactly as
    :meth:`_TrajCoords._condexp` spells its application (minus the evaluation point):
    ``P[fun ω' => body | σ]``."""
    inner = "ω" + chr(39)
    sigma = co.render_sigma(node.given, inner)
    body_text = lean_expr(node.body, omega=inner, coords=co)
    return f"P[fun {inner} => {body_text} | {sigma}]"


def _pair_order(node: CondExp, n) -> str:
    """``"AS"`` when the pair is written ``(A1, S1)``, ``"SA"`` for ``(S1, A1)``."""
    return "AS" if tuple(node.given) == (n["a1"], n["s1"]) else "SA"


def _binding_proof(spec: ProblemSpec, candidate: IRNode) -> str:
    n = names(spec)
    L = n["lean"]
    co = _coords(spec)
    plan = binding_plan(spec, candidate)
    if plan is None:
        plan = {"c": "0", "uses_theta": False, "mu_nodes": [], "q_nodes": []}
    c, uses_theta = plan["c"], plan["uses_theta"]
    coords = f"{L['s0']} {L['a0']} {L['s1']} {L['a1']}"
    S0, A0, S1, A1 = (f"({L[k]} ω)" for k in ("s0", "a0", "s1", "a1"))
    lines = []
    if uses_theta:
        theta = lean_expr(co.x["theta"], coords=co)
        lines.append(
            f"  have hΘ : {theta} = {_target(n)} := by\n"
            f"    unfold {NS1}.target\n"
            f"    refine integral_congr_ae (Filter.Eventually.of_forall fun ω => ?_)\n"
            f"    simp only [div_eq_mul_inv, mul_inv, {NS}.peM]\n"
            f"    ring\n")
    # Markov-form μ₁ atoms: `E[g | (A1, S1)]` with g ≡ λ₁ pointwise IS the prelude's `mu1`.
    for i, node in enumerate(plan["mu_nodes"]):
        lines.append(
            f"  have hμ{i} : {_condexp_fn(node, co)} = {NS}.mu1 P {L['pol']} f0 f01 f012 f0123 "
            f"{coords} :=\n"
            f"    {NS}.mu1_of_pair_{_pair_order(node, n)} P {L['pol']} f0 f01 f012 f0123 {coords} (by\n"
            f"      funext ω'\n"
            f"      simp only [{NS}.lam1, {NS1}.W0, {NS1}.W1, {NS}.peM, div_eq_mul_inv, mul_inv]\n"
            f"      ring)\n")
    # Markov-form reward regressions: `E[R | (A1, S1)] = q1(H_a1)` almost surely.
    for i, node in enumerate(plan["q_nodes"]):
        lines.append(
            f"  have hq{i} : ∀ᵐ ω ∂P, ({_condexp_fn(node, co)}) ω = q1 {S0} {A0} {S1} {A1} :=\n"
            f"    h.q1_markov_pair_{_pair_order(node, n)}\n")
    if plan["mu_nodes"]:
        lines.append(f"  rw [{', '.join(f'hμ{i}' for i in range(len(plan['mu_nodes'])))}]\n")
    qs = [f"hq{i}" for i in range(len(plan["q_nodes"]))]
    if qs:
        es = [f"e{i}" for i in range(len(qs))]
        lines.append(f"  filter_upwards [{', '.join(qs)}] with ω {' '.join(es)}\n")
    else:
        es = []
        lines.append("  refine Filter.Eventually.of_forall fun ω => ?_\n")
    lines.append(
        f"  simp only [{NS}.cand3Raw, {NS1}.W0, {NS1}.v1, {NS1}.v0, div_eq_mul_inv"
        f"{''.join(', ' + e for e in es)}]\n")
    lines.append(f"  linear_combination ({c}) * hΘ\n" if uses_theta
                 else "  ring\n")
    return "".join(lines)


def body(spec: ProblemSpec, candidate: IRNode) -> str:
    n = names(spec)
    sig, fns, pre = m1._sig(n), m1._fns(n), _prelude_args(n)
    co = _coords(spec)
    h_term = lean_lambda(representer_for(spec), coords=co)
    raw = lean_lambda(candidate, coords=co)
    hyp, args, memlp = _hyp(n), _args(n), _memlp(n)
    return f'''
/-- The compiled derivative's representer, rendered from the canonical IR built
from the ESTIMAND (as in the non-Markov route): `λ₁(R − q1) + η₀(f_012·g1 − q0) + f_0·g0`. -/
noncomputable def hRepr {{σ α : Type*}} {sig} : Ω → ℝ :=
  {h_term}

/-- `hRepr` IS the prelude's representer, pointwise. -/
theorem hRepr_eq {{σ α : Type*}} {sig} :
    hRepr {fns} = {NS1}.hRepr {pre} := by
  funext ω
  simp only [hRepr, {NS1}.hRepr, {NS1}.W0, {NS1}.W1, {NS1}.v1, {NS1}.v0, {NS}.peM]
  ring

/-- Square-integrability of `hRepr`: a CONCLUSION, from the prelude. -/
theorem hRepr_memLp {_SIG} {sig}
    {hyp} :
    MemLp (hRepr {fns}) 2 P := by
  rw [hRepr_eq {fns}]
  exact h.base.hRepr_memLp

/-- **The pathwise derivative**, `dρ(s) = ⟪hRepr, s⟫`, from the COMPILED representer. -/
noncomputable def deriv {m1._AMBIENT} {sig}
    (hh : MemLp (hRepr {fns}) 2 P) (T : Submodule ℝ ↥(L2ZeroMean P)) : ↥T →L[ℝ] ℝ :=
  (_root_.innerSL ℝ (hh.toLp (hRepr {fns}))).comp
    ((L2ZeroMean P).subtypeL.comp T.subtypeL)

/-- **AutoEIF's projected candidate IS the prelude's `cand3Raw` at the prelude's target**
(Kallus and Uehara's Theorem 3 at `T = 1`, with `μ₁ = P[λ₁ | σ(S1) ⊔ σ(A1)]`). The
derivation's centring atom is the target by pointwise algebra. -/
theorem candidate_raw_ae_eq {_SIG} {sig}
    {hyp} :
    ({raw}) =ᵐ[P] {NS}.cand3Raw {_cand3_args(n)} {_target(n)} := by
{_binding_proof(spec, candidate)}
/-- AutoEIF's candidate as a StatLean `CandidateIF`: obligations transported. -/
noncomputable def candidate {_SIG} {sig}
    {hyp} : CandidateIF P where
  raw := {raw}
  memLp2 := MemLp.ae_eq (candidate_raw_ae_eq {args}).symm
    h.cand3_memLp_and_mean_zero.1
  mean_zero :=
    (integral_congr_ae (candidate_raw_ae_eq {args})).trans
      h.cand3_memLp_and_mean_zero.2

/-- **Headline.** The derivation's projected candidate is the efficient influence
function of the compiled derivative on the tangent space `T_M2` of Kallus and Uehara's
Markov model M2 -- derived from M2's factorisation, the projection step derived from M2's
clauses -- AND on its closure, the tangent space of a tangent set every element of which is
the score of a QMD path of laws satisfying the M2 clauses; at every law satisfying
`MDP2DensityLaw` (the M2 clauses, Assumption 1's η-clause per stage and Assumption 2, as
printed), for every fixed evaluation policy. -/
theorem autoeif_certificate {_SIG} {sig}
    {hyp} :
    {_headline(n)} := by
  have hc : (candidate {args}).toL2ZeroMean = h.cand3.toL2ZeroMean :=
    CandidateIF.toL2ZeroMean_eq_of_aeEq (candidate_raw_ae_eq {args})
  have hL : {memlp}.toLp (hRepr {fns})
      = h.base.hRepr_memLp.toLp ({NS1}.hRepr {pre}) :=
    MemLp.toLp_congr _ _ (Filter.Eventually.of_forall fun ω => congrFun (hRepr_eq {fns}) ω)
  have hd : ∀ T : Submodule ℝ ↥(L2ZeroMean P),
      deriv P {fns} {memlp} T = {NS1}.derivCLM h.base T := by
    intro T
    simp only [deriv, {NS1}.derivCLM, hL]
  obtain ⟨spec, hgen, hsp, heif⟩ := h.mdp2_value_isEIF_qmd
  refine ⟨?_, spec, hgen, hsp, ?_⟩
  · rw [hc, hd]
    exact h.mdp2_value_isEIF
  · rw [hc, hd]
    exact heif
'''


__all__ = ["names", "name_clash", "representer_for", "expected_type", "candidate_binding",
           "hrepr_binding", "deriv_binding", "body", "binding_coefficient", "binding_plan"]
