"""Lean text for the stochastic-mediation route under an exponential tilt.

``θ(δ) = E[Σ_a m(a, Z, W) g_δ(a | W)]`` (Díaz & Hejazi 2020, Theorem 1; the tilt
of Lemma 2) for a binary exposure. The analytic core is
``lean/proofs/StochasticMediationTilt.lean``, inlined as the prelude: ``D^Y`` is
centred by the regression, ``D^A`` by the tilt average and the tilt's unit mass,
so ``∫ K = θ``, and ``K ∈ L²`` from bounded weights. The two tilt identities are
DERIVED in the prelude from the law's fields
``E[A | σ(W)] = g``, Lemma 2's tilt weight and the definitions of ``Φ`` and ``Φ̄``;
the law therefore also takes ``φ(1, W)`` and ``φ(0, W)``, which :func:`law_args`
binds from the estimand's ``phi`` head, as it binds ``g``.

Three bound objects:

* ``hRepr`` -- rendered from :func:`representer_for`, which reads the ESTIMAND
  only (Theorem 2 + Lemma 2, uncentred: ``r_Y (Y − M) + r_A (Φ − Φ̄) + M_ZW``);
  proved pointwise equal to the prelude's ``hRepr`` at the law's arguments;
* ``deriv`` -- ``⟪hRepr, ·⟫``, pinned outside the artifact;
* ``candidate.raw`` -- the IR the derivation produced (the closed derivative in
  its binary normal form over the exposure); proved pointwise equal to the
  prelude's ``candidateRaw`` on both exposure cells, where the denominators are
  ``g``, ``1 − g``, ``e``, ``1 − e`` and the tilt's ``ε g + 1 − g``.
"""
from __future__ import annotations

from fractions import Fraction
from typing import Any, Dict

import sympy as sp

from ..ir import Add, Const, IRNode, Mul, Nuisance, Obs, Pow, ScalarParam, from_sympy, to_sympy
from ..spec import ProblemSpec
from .lean_codegen import CoordMap, lean_expr, lean_lambda

NS = "AutoEIF.StochasticMediationTilt"
TOP = "(⊤ : Submodule ℝ ↥(L2ZeroMean P))"
NUISANCES = ("m", "g", "e", "phi")
ONE, ZERO, NEG = Const(Fraction(1)), Const(Fraction(0)), Const(Fraction(-1))


#: Identifiers the generated text binds itself (a coordinate named ``T`` would be
#: captured by the tangent-subspace binder of ``deriv``). None starts with ``obs_``.
_RESERVED = frozenset({"T", "P", "h", "hh", "Ω", "ω", "Ψ", "G", "E", "m", "g", "e", "phi",
                       "u0", "u2", "m₀", "deriv", "hRepr", "candidate", "psi"})


def _ln(name: str) -> str:
    """ALWAYS ``obs_<name>``, as :mod:`autoeif.formal.lean_names` spells every other
    route's names: no Lean keyword or library token starts with
    ``obs_``, so neither ``using`` nor a binder of
    the generated text can capture a coordinate, and the spelling is one-to-one. The
    derivation, the IR and the report keep the user's names."""
    assert not any(r.startswith("obs_") for r in _RESERVED)
    return f"obs_{name}"


def name_clash(spec: ProblemSpec):
    """``None``, or why two of the problem's names would be ONE Lean identifier.

    Two binders with one identifier would shadow each other and the certificate
    would be about a law in which the two coordinates are one.
    ``_ln`` is one-to-one, so this cannot happen for distinct names; the check
    stays as a guard, and the route declines if it ever fires."""
    n = names(spec)
    spelled = {k: n["lean"][k] for k in ("y", "a", "z", "w")}
    if n["symbolic"]:
        spelled["eps"] = n["eps_lean"]
    seen: Dict[str, str] = {}
    for role, lean in spelled.items():
        if lean in seen:
            return (f"the {seen[lean]} and the {role} both render to the Lean identifier "
                    f"{lean!r}; a certificate would identify the two")
        seen[lean] = role
    return None


def names(spec: ProblemSpec) -> Dict[str, Any]:
    p = spec.estimand.params
    n = {"y": p["outcome"], "a": p["treatment"], "z": p["mediator"], "w": p["covariate"],
         "symbolic": bool(p["epsilon_symbolic"]), "eps": p["epsilon"]}
    n["lean"] = {k: _ln(n[k]) for k in ("y", "a", "z", "w")}
    n["eps_lean"] = _ln(str(n["eps"])) if n["symbolic"] else None
    return n


def _sub(x: IRNode, y: IRNode) -> IRNode:
    return Add((x, Mul((NEG, y))))


def _eps(n) -> IRNode:
    return ScalarParam(n["eps"]) if n["symbolic"] else Const(Fraction(n["eps"]))


def eps_text(spec: ProblemSpec) -> str:
    n = names(spec)
    return n["eps_lean"] if n["symbolic"] else f"({lean_expr(Const(Fraction(n['eps'])))} : ℝ)"


def _pieces(spec: ProblemSpec) -> Dict[str, IRNode]:
    """The representer's pieces, from the ESTIMAND only."""
    n = names(spec)
    A, Z, W, Y = (Obs(n[k]) for k in ("a", "z", "w", "y"))
    eps = _eps(n)
    g1 = Nuisance("g", (ONE, W))
    e1 = Nuisance("e", (ONE, Z, W))

    def bern(s: IRNode, p: IRNode) -> IRNode:      # P(level s) for a binary level s
        return Add((Mul((s, p)), Mul((_sub(ONE, s), _sub(ONE, p)))))
    D = Add((Mul((eps, g1)), _sub(ONE, g1)))
    gd1 = Mul((eps, g1, Pow(D, -1)))
    gd0 = Mul((_sub(ONE, g1), Pow(D, -1)))
    gdA = Add((Mul((A, gd1)), Mul((_sub(ONE, A), gd0))))
    return {"g": g1, "e": e1, "A": A, "Y": Y,
            "rY": Mul((gdA, Pow(bern(A, e1), -1))),
            "rA": Mul((gdA, Pow(bern(A, g1), -1))),
            "M": Nuisance("m", (A, Z, W)),
            "Phi": Nuisance("phi", (A, W)),
            "phi1": Nuisance("phi", (ONE, W)),
            "phi0": Nuisance("phi", (ZERO, W)),
            "Phib": Add((Mul((Nuisance("phi", (ONE, W)), gd1)),
                         Mul((Nuisance("phi", (ZERO, W)), gd0)))),
            "MZW": Add((Mul((Nuisance("m", (ONE, Z, W)), gd1)),
                        Mul((Nuisance("m", (ZERO, Z, W)), gd0))))}


def representer_for(spec: ProblemSpec) -> IRNode:
    """``K = r_Y (Y − M) + r_A (Φ − Φ̄) + M_ZW``, Theorem 2 + Lemma 2, uncentred."""
    p = _pieces(spec)
    return Add((Mul((p["rY"], _sub(p["Y"], p["M"]))),
                Mul((p["rA"], _sub(p["Phi"], p["Phib"]))),
                p["MZW"]))


# ----------------------------------------------------------------- Lean text

def _fns(n) -> str:
    L = n["lean"]
    eps = f" {n['eps_lean']}" if n["symbolic"] else ""
    return f"{L['a']} {L['z']} {L['w']} {L['y']} m g e phi{eps}"


def _fn_sig(n) -> str:
    L = n["lean"]
    eps = f" ({n['eps_lean']} : ℝ)" if n["symbolic"] else ""
    return (f"({L['a']} {L['z']} {L['w']} {L['y']} : Ω → ℝ) "
            f"(m : ℝ → ℝ → ℝ → ℝ) (g : ℝ → ℝ → ℝ) (e : ℝ → ℝ → ℝ → ℝ) "
            f"(phi : ℝ → ℝ → ℝ){eps}")


def _coords(spec: ProblemSpec, with_psi: bool = False) -> CoordMap:
    n = names(spec)
    param = {n["eps"]: n["eps_lean"]} if n["symbolic"] else {}
    if with_psi:
        param["psi_plug"] = psi_text(spec)
    obs = {n[k]: f"({n['lean'][k]} {{o}})" for k in ("y", "a", "z", "w")}
    return CoordMap(obs=obs, param=param)


def _lam(node: IRNode, spec: ProblemSpec) -> str:
    return lean_lambda(node, coords=_coords(spec))


def law_args(spec: ProblemSpec) -> str:
    """``TiltLaw``'s arguments, every one built from the estimand: the weights,
    the regressions, ``g = g(1 | W)`` (bound by the law's ``nuisance_g``) and
    ``φ(1, W)``, ``φ(0, W)`` (bound by ``Phi_def`` and ``Phib_def``)."""
    p, n = _pieces(spec), names(spec)
    return (f"{eps_text(spec)} {n['lean']['a']} ({_lam(p['g'], spec)}) ({_lam(p['e'], spec)}) "
            f"({_lam(p['rY'], spec)}) {n['lean']['y']} ({_lam(p['M'], spec)}) "
            f"({_lam(p['rA'], spec)}) ({_lam(p['Phi'], spec)}) ({_lam(p['Phib'], spec)}) "
            f"({_lam(p['MZW'], spec)}) ({_lam(p['phi1'], spec)}) ({_lam(p['phi0'], spec)})")


def hyp_binder(spec: ProblemSpec) -> str:
    """The ONLY hypothesis: the law (with its positivity). It mentions no
    candidate, influence function, tangent space or efficiency."""
    return f"(h : {NS}.TiltLaw P u0 u2 {law_args(spec)})"


_SIG = ("(u0 u2 : MeasurableSpace Ω) [m₀ : MeasurableSpace Ω] (P : Measure Ω) "
        "[IsProbabilityMeasure P]")
_AMBIENT = "[m₀ : MeasurableSpace Ω] (P : Measure Ω) [IsProbabilityMeasure P]"


def _args(n) -> str:
    return f"u0 u2 P {_fns(n)} h"


def _hrepr_args(spec: ProblemSpec) -> str:
    p, n = _pieces(spec), names(spec)
    return (f"({_lam(p['rY'], spec)}) {n['lean']['y']} ({_lam(p['M'], spec)}) "
            f"({_lam(p['rA'], spec)}) ({_lam(p['Phi'], spec)}) ({_lam(p['Phib'], spec)}) "
            f"({_lam(p['MZW'], spec)})")


def psi_text(spec: ProblemSpec) -> str:
    return f"({NS}.psi P ({_lam(_pieces(spec)['MZW'], spec)}))"


def expected_type(spec: ProblemSpec) -> str:
    n = names(spec)
    return (f"∀ {{Ω : Type*}} {_SIG} {_fn_sig(n)}\n    {hyp_binder(spec)},\n"
            f"  Pathwise.IsEfficientInfluenceFunction\n"
            f"    P {TOP}\n"
            f"    (deriv P {_fns(n)} (hRepr_memLp {_args(n)}) {TOP})\n"
            f"    (candidate {_args(n)}).toL2ZeroMean")


def candidate_binding(spec: ProblemSpec, candidate: IRNode) -> str:
    n = names(spec)
    return (f"∀ {{Ω : Type*}} {_SIG} {_fn_sig(n)}\n    {hyp_binder(spec)},\n"
            f"  (candidate {_args(n)}).raw = "
            f"{lean_lambda(candidate, coords=_coords(spec, with_psi=True))}")


def hrepr_binding(spec: ProblemSpec) -> str:
    n = names(spec)
    return (f"∀ {{Ω : Type*}} {_fn_sig(n)},\n"
            f"  hRepr {_fns(n)} = {_lam(representer_for(spec), spec)}")


def deriv_binding(spec: ProblemSpec, scale: str = "") -> str:
    n = names(spec)
    rhs = (f"(_root_.innerSL ℝ (hh.toLp (hRepr {_fns(n)}))).comp\n"
           f"      ((L2ZeroMean P).subtypeL.comp T.subtypeL)")
    if scale:
        rhs = f"({scale} : ℝ) • ({rhs})"
    return (f"∀ {{Ω : Type*}} {_AMBIENT} {_fn_sig(n)}\n"
            f"    (hh : MemLp (hRepr {_fns(n)}) 2 P) (T : Submodule ℝ ↥(L2ZeroMean P)),\n"
            f"  deriv P {_fns(n)} hh T = {rhs}")


# ------------------------------------------------------------ the branches

CELLS = (1, 0)


def split_branches(spec: ProblemSpec, candidate: IRNode) -> Dict[int, IRNode]:
    """``{a: C}``: the candidate on each exposure cell, by substitution."""
    n = names(spec)
    a = sp.Symbol(f"{n['a']}_star", real=True)
    expr = to_sympy(candidate)
    params = {"psi_plug"} | ({n["eps"]} if n["symbolic"] else set())
    return {v: from_sympy(expr.subs({a: v}), nuisance_names=NUISANCES, param_names=params)
            for v in CELLS}


_ARITH = ("pow_two, mul_one, one_mul, mul_zero, zero_mul, sub_zero, sub_self, add_zero, "
          "zero_add, neg_add_cancel, add_neg_cancel")


def body(spec: ProblemSpec, candidate: IRNode) -> str:
    n = names(spec)
    fns, sig = _fns(n), _fn_sig(n)
    pc = _coords(spec, with_psi=True)
    raw = lean_lambda(candidate, coords=pc)
    raw_body = lean_expr(candidate, coords=pc)
    cells = split_branches(spec, candidate)
    a, z, w = n["lean"]["a"], n["lean"]["z"], n["lean"]["w"]
    epst = eps_text(spec)

    def ind(v):
        return f"{a} ω" if v == 1 else f"(1 - {a} ω)"
    split_rhs = " + ".join(f"{ind(v)} * branch{v} P {fns} ω" for v in CELLS)
    branch_names = ", ".join(f"branch{v}" for v in CELLS)
    branch_defs = "\n".join(
        f"""/-- AutoEIF's candidate on the cell `{a} = {v}`, as the derivation's own IR. -/
noncomputable def branch{v} {_AMBIENT} {sig} : Ω → ℝ :=
  {lean_lambda(cells[v], coords=pc)}
""" for v in CELLS)
    gt = f"g 1 ({w} ω)"
    et = f"e 1 ({z} ω) ({w} ω)"

    def case(va) -> str:
        return "\n".join([
            f"  · -- {a} = {va}",
            "    have hg := h.g_pos ω",
            "    have he := h.e_pos ω",
            f"    have hp : {gt} ≠ 0 := ne_of_gt hg.1",
            f"    have hq : 1 - {gt} ≠ 0 := sub_ne_zero.mpr (ne_of_gt hg.2)",
            f"    have hep : {et} ≠ 0 := ne_of_gt he.1",
            f"    have heq : 1 - {et} ≠ 0 := sub_ne_zero.mpr (ne_of_gt he.2)",
            f"    have hD : {epst} * {gt} + (1 - {gt}) ≠ 0 := by",
            f"      have := {NS}.D_pos h.eps_pos hg.1.le hg.2.le",
            "      linarith",
            f"    rw [candidate_split {_args(n)} ω]",
            f"    simp only [{branch_names}, {NS}.candidateRaw]",
            f"    generalize hΨ : {psi_text(spec)} = Ψ",
            f"    simp only [{NS}.hRepr, eA]",
            f"    simp only [{_ARITH}]",
            f"    try rw [show -1 * {gt} + 1 = 1 - {gt} by ring]",
            f"    try rw [show -1 * {et} + 1 = 1 - {et} by ring]",
            f"    generalize hG : {gt} = G at hg hp hq hD ⊢",
            f"    generalize hE : {et} = E at he hep heq ⊢",
            # One normal form for the goal's denominators and the facts about
            # them; the derivation spells some as `-1 + E` where the facts say
            # `1 - E`, so the sign-flipped facts are added
            # (`(-1 + E)⁻¹` would otherwise be left uncleared).
            "    ring_nf at hp hq hD hep heq ⊢",
            "    have hq' : -1 + G ≠ 0 := fun h0 => hq (by linarith)",
            "    have heq' : -1 + E ≠ 0 := fun h0 => heq (by linarith)",
            "    field_simp",
            "    ring1",
        ])
    cases = "\n".join(case(v) for v in (0, 1))
    return f'''
/-- The compiled derivative's representer, rendered from the canonical IR built
from the ESTIMAND. Never from the candidate. -/
noncomputable def hRepr {sig} : Ω → ℝ :=
  {_lam(representer_for(spec), spec)}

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
/-- The candidate IS the sum over the two exposure cells of the cell's
indicator times its branch, checked by `ring`. -/
theorem candidate_split {_SIG} {sig}
    {hyp_binder(spec)} (ω : Ω) :
    {raw_body} = {split_rhs} := by
  simp only [{branch_names}]
  ring1

/-- AutoEIF's candidate IS the prelude's candidate, pointwise, on both cells. -/
theorem candidate_raw_eq {_SIG} {sig}
    {hyp_binder(spec)} :
    ({raw}) = {NS}.candidateRaw P {_hrepr_args(spec)} := by
  funext ω
  have bA : {a} ω = 0 ∨ {a} ω = 1 := h.A_binary ω
  rcases bA with eA | eA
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
`TiltLaw`. -/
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
  exact {NS}.stochastic_mediation_tilt_isEIF h
'''
