"""Lean text for the discounted policy-value route.

``ρ(P) = (1 − γ) ∫ ν0 Σ_a π_e q_P`` -- Kallus and Uehara, Operations Research 70(6)
(2022; arXiv:1909.05850v6), Theorem 3 -- in their model ``M_3`` (Definition 3) or
``M_{3,b}``. The analytic core is ``lean/proofs/DiscountedOPE.lean``, inlined (with the
repository's StatLean complement inlined in turn): the law hypotheses
``DiscountedOPELaw`` (Kallus and Uehara's clauses), the value fixed point,
the occupancy and its adjoint (Lemma 1, Eq. (11)), the tangent blocks of ``M_3`` and
``M_{3,b}``, ``φ ∈ T₃ ⊕ T₄``, and the tangent connection by bounded tilts (QMD paths
whose laws satisfy the model's clause; checked against the clause, not against
``DiscountedOPELaw``'s regularity and overlap fields).

Three bound objects, each rendered from the canonical IR the derivation produced:

* ``hRepr`` -- the COMPILED DERIVATIVE (the pipeline's ``derivative_node``: the
  fixed-point derivation's representer before the definitional rewriting),
  ``(c/(1−γ)) d_e(S, A) f_{S,A}(S, A)⁻¹ (R + γ v(S') − E[R | S, A] − γ E[v(S') | S,
  A])``; proved ALMOST SURELY equal to the prelude's ``hRepr`` (the conditional
  expectations by the law's ``condExp_R`` and ``condExp_vS'``, the data density
  positive everywhere by ``pos``);
* ``deriv`` -- ``⟪hRepr, ·⟫``, pinned outside the artifact;
* ``candidate.raw`` -- the candidate IR, ``w(S) η(S, A)(R + γ v(S') − q(S, A))``,
  proved POINTWISE equal to the prelude's ``phiRaw`` (``ring``).

What the IR atoms mean is spelled only after every nuisance atom of the IR node is checked
(:func:`check_atoms`) to be one of ``w(S)``, ``eta(S, A)``, ``q(S, A)``, ``v(S_next)``,
``d_e(S, A)`` and ``f_{S}_{A}(S, A)``; the two conditional expectations given
``σ(S, A)`` of ``R`` and of ``v(S_next)`` are not checked there and render as
themselves. The pipeline admitted each name only after checking the
derivation's recorded binding against the spec. ``d_e`` is spelled as the version
``(d occ_SA / d P_SA)(s, a) · f_S(s) π_b(a | s)`` of the occupancy's density with
respect to ``refS ⊗ refA``. Any other node renders as itself (a conditional
expectation as Mathlib's ``condExp``), so a wrong candidate reaches the kernel and is
rejected there rather than refused here.
"""
from __future__ import annotations

from fractions import Fraction
from typing import Any, Dict, Optional

from ..ir import (
    Add,
    CondExp,
    Const,
    IRNode,
    Mul,
    Nuisance,
    Obs,
    Pow,
    ScalarParam,
)
from ..spec import ProblemSpec
from .lean_codegen import CoordMap, LeanRenderError, _rat, lean_expr, lean_lambda
from .lean_names import Reservations, plain_ascii
from .prelude_pin import pinned_generated

NS = "AutoEIF.DiscountedOPE"

_RESERVED = frozenset({
    "P", "h", "hω", "hne", "hc", "hL", "hd", "hh", "h1", "h2", "h3", "hS", "hA", "Ω", "ω",
    "σ", "α",
    "T", "m₀", "refS", "refA", "refR", "Rmax", "fS", "pb", "κR", "κS", "occDens",
    "deriv", "hRepr", "candidate", "spec", "γq", "x", "s", "a",
    "at", "by", "do", "fun", "have", "in", "let", "then", "else", "if", "match", "with",
    "from", "show", "end", "open", "theorem", "def", "variable", "where", "calc",
    "return", "for", "instance", "namespace", "section", "universe", "Type", "Prop",
    "Sort", "local", "macro", "syntax", "structure", "class", "abbrev", "example"})

_PLACEHOLDERS = {"state": "zzSt", "action": "zzAct", "reward": "zzRew", "next": "zzNext",
                 "policy": "zzPol", "initial": "zzInit", "gamma": "zzGam"}


def _placeholder_spec(model: str = "M3") -> ProblemSpec:
    p = _PLACEHOLDERS
    known = "known" if model == "M3b" else "unrestricted"
    obs = [p["state"], p["action"], p["reward"], p["next"]]
    return ProblemSpec.from_dict({
        "estimand": {"kind": "discounted_policy_value", "state": p["state"],
                     "action": p["action"], "reward": p["reward"], "next_state": p["next"],
                     "policy": p["policy"], "initial_law": p["initial"],
                     "gamma": p["gamma"]},
        "model": {"kind": "factorized", "observation": obs,
                  "conditional_independence": "declared",
                  "factors": [{"of": obs[0], "given": [], "status": known},
                              {"of": obs[1], "given": [obs[0]], "status": known},
                              {"of": obs[2], "given": obs[:2]},
                              {"of": obs[3], "given": obs[:2]}]}})


def _placeholder_text() -> str:
    """This generator's Lean text with placeholder names: what it binds itself."""
    out = []
    for model in ("M3", "M3b"):
        spec = _placeholder_spec(model)
        cand, der = candidate_ir(spec), derivative_ir(spec)
        out += [body(spec, cand, der), expected_type(spec), candidate_binding(spec, cand),
                hrepr_binding(spec, der), deriv_binding(spec)]
    return "\n".join(out)


#: Measured, not hand-kept: see :mod:`autoeif.formal.lean_names`.
_NAMES = Reservations(_placeholder_text, _PLACEHOLDERS.values(), extra=_RESERVED)


def _ln(name: str) -> str:
    return _NAMES.spell(name)


def names(spec: ProblemSpec) -> Dict[str, Any]:
    p = spec.estimand.params
    heads = spec.discounted_heads()
    lean = {"s": _ln(p["state"]), "a": _ln(p["action"]), "r": _ln(p["reward"]),
            "sn": _ln(p["next_state"]), "pe": _ln(p["policy"]),
            "nu0": _ln(p["initial_law"])}
    if p["gamma_symbolic"]:
        lean["g"] = _ln(p["gamma_name"])
        G = lean["g"]
    else:
        G = _rat(p["gamma"])
    return {"s": p["state"], "a": p["action"], "r": p["reward"], "sn": p["next_state"],
            "pe": p["policy"], "nu0": p["initial_law"], "gamma_name": p["gamma_name"],
            "gamma": p["gamma"], "symbolic": p["gamma_symbolic"], "heads": heads,
            "lean": lean, "G": G, "model": spec.discounted_model(),
            "state_measure": p["state_measure"]}


def name_clash(spec: ProblemSpec) -> Optional[str]:
    """``None``, or why two objects would be ONE Lean identifier, or why a name cannot
    be spelled in Lean at all. The route declines."""
    n = names(spec)
    roles = [("state", "s"), ("action", "a"), ("reward", "r"), ("next state", "sn"),
             ("policy", "pe"), ("initial law", "nu0")]
    if n["symbolic"]:
        roles.append(("discount", "gamma_name"))
    for role, key in roles:
        if not plain_ascii(n[key]):
            return (f"the {role} name {n[key]!r} is not a plain ASCII identifier; the Lean "
                    f"certificate cannot spell it")
    seen: Dict[str, str] = {}
    for role, key in roles:
        ident = n["lean"]["g" if key == "gamma_name" else key]
        if ident in seen:
            return (f"the {seen[ident]} and the {role} both render to the Lean identifier "
                    f"{ident!r}; a certificate would identify the two")
        seen[ident] = role
    return None


# ----------------------------------------------------------- the IR the route expects

def _gamma_node(n) -> IRNode:
    return ScalarParam(n["gamma_name"]) if n["symbolic"] else Const(Fraction(n["gamma"]))


def _atoms(n) -> Dict[str, IRNode]:
    S, A, R, Sn = Obs(n["s"]), Obs(n["a"]), Obs(n["r"]), Obs(n["sn"])
    h = n["heads"]
    v = Nuisance(h["v"], (Sn,))
    return {"S": S, "A": A, "R": R, "Sn": Sn,
            "w": Nuisance(h["w"], (S,)), "eta": Nuisance(h["eta"], (S, A)),
            "q": Nuisance(h["q"], (S, A)), "v": v, "d_e": Nuisance(h["d_e"], (S, A)),
            "fSA": Nuisance(h["f_sa"], (S, A)),
            "ER": CondExp(R, (n["a"], n["s"])), "Ev": CondExp(v, (n["a"], n["s"]))}


def candidate_ir(spec: ProblemSpec) -> IRNode:
    """Theorem 3's printed ``w(S) η(S, A)(R + γ v(S') − q(S, A))`` as IR (the
    placeholder rendering and the tests' reference; the route renders whatever IR the
    derivation produced)."""
    n = names(spec)
    x = _atoms(n)
    resid = Add((x["R"], Mul((_gamma_node(n), x["v"])), Mul((Const(Fraction(-1)), x["q"]))))
    return Mul((x["w"], x["eta"], resid))


def derivative_ir(spec: ProblemSpec) -> IRNode:
    """The compiled derivative's shape, ``d_e f_SA⁻¹ (R + γ v(S') − E[R | S, A] − γ
    E[v(S') | S, A])`` (placeholder rendering and tests only)."""
    n = names(spec)
    x = _atoms(n)
    g = _gamma_node(n)
    resid = Add((x["R"], Mul((g, x["v"])), Mul((Const(Fraction(-1)), x["ER"])),
                 Mul((Const(Fraction(-1)), g, x["Ev"]))))
    return Mul((x["d_e"], Pow(x["fSA"], -1), resid))


def check_atoms(spec: ProblemSpec, node: IRNode) -> Optional[str]:
    """``None``, or the first atom of ``node`` this route has no meaning for. Every
    ``Nuisance`` must be one of the bound names at its own arguments; constants, the
    coordinates, the discount and conditional expectations are not checked here. Anything else is NOT refused here -- it renders as itself and
    the kernel judges -- but an unknown NAME cannot be spelled at all."""
    n = names(spec)
    x = _atoms(n)
    allowed = {x[k] for k in ("w", "eta", "q", "v", "d_e", "fSA")}

    def walk(e) -> Optional[str]:
        if isinstance(e, Nuisance) and e not in allowed:
            return f"{e.name}({', '.join(getattr(a, 'name', '?') for a in e.args)})"
        for c in e.children():
            bad = walk(c)
            if bad:
                return bad
        return None

    return walk(node)


# ----------------------------------------------------------- the spellings

class _Coords(CoordMap):
    def __init__(self, n):
        L = n["lean"]
        super().__init__(
            obs={n["s"]: f"({L['s']} {{o}})", n["a"]: f"({L['a']} {{o}})",
                 n["r"]: f"({L['r']} {{o}})", n["sn"]: f"({L['sn']} {{o}})"},
            param=({n["gamma_name"]: L["g"]} if n["symbolic"] else {}),
            condexp=self._condexp)
        self.n = n
        self.x = _atoms(n)

    def render_nuisance(self, name, args, omega):
        n, h = self.n, self.n["heads"]
        L, G = n["lean"], n["G"]
        if name == h["w"] and len(args) == 1:
            return f"({NS}.wfun {G} refS refA {L['nu0']} {L['pe']} fS κS {args[0]})"
        if name == h["eta"] and len(args) == 2:
            return f"({NS}.etaf {L['pe']} pb {args[0]} {args[1]})"
        if name == h["q"] and len(args) == 2:
            return f"({NS}.qF {G} refA {L['pe']} κS Rmax κR ({args[0]}, {args[1]}))"
        if name == h["v"] and len(args) == 1:
            return f"({NS}.vF {G} refA {L['pe']} κS Rmax κR {args[0]})"
        if name == h["d_e"] and len(args) == 2:
            return f"(occDens {G} refS refA {L['nu0']} {L['pe']} fS pb κS {args[0]} {args[1]})"
        if name == h["f_sa"] and len(args) == 2:
            return f"(fS {args[0]} * pb {args[0]} {args[1]})"
        raise LeanRenderError(f"no rendering for nuisance {name!r} in this route")

    def _condexp(self, node, omega):
        L, G = self.n["lean"], self.n["G"]
        inner = omega + chr(39)
        sigma = f"{NS}.sigOf (fun {inner} => ({L['s']} {inner}, {L['a']} {inner}))"
        if node == self.x["ER"]:
            return f"((P[{L['r']} | {sigma}]) {omega})"
        if node == self.x["Ev"]:
            return (f"((P[fun {inner} => {NS}.vF {G} refA {L['pe']} κS Rmax κR "
                    f"({L['sn']} {inner}) | {sigma}]) {omega})")
        # Not one of the two bound conditional expectations: render the literal
        # conditional expectation (Mathlib's condExp), which the kernel judges.
        sig = self.render_sigma(node.given, inner)
        body_text = lean_expr(node.body, omega=inner, coords=self)
        return f"((P[fun {inner} => {body_text} | {sig}]) {omega})"


def _coords(spec: ProblemSpec) -> _Coords:
    return _Coords(names(spec))


# ----------------------------------------------------------------- Lean text

_SIG = ("[m₀ : MeasurableSpace Ω] (P : Measure Ω) [IsProbabilityMeasure P] {σ α : Type*} "
        "[MeasurableSpace σ] [MeasurableSpace α]")
_AMBIENT = _SIG


def _sig(n) -> str:
    L = n["lean"]
    g = f" ({L['g']} : ℝ)" if n["symbolic"] else ""
    return (f"({L['s']} : Ω → σ) ({L['a']} : Ω → α) ({L['r']} : Ω → ℝ) ({L['sn']} : Ω → σ) "
            f"(refS : Measure σ) (refA : Measure α) (refR : Measure ℝ){g} (Rmax : ℝ) "
            f"({L['nu0']} : σ → ℝ) ({L['pe']} : σ → α → ℝ) (fS : σ → ℝ) (pb : σ → α → ℝ) "
            f"(κR : Kernel (σ × α) ℝ) (κS : Kernel (σ × α) σ)")


def _fns(n) -> str:
    L = n["lean"]
    g = f" {L['g']}" if n["symbolic"] else ""
    return (f"{L['s']} {L['a']} {L['r']} {L['sn']} refS refA refR{g} Rmax {L['nu0']} "
            f"{L['pe']} fS pb κR κS")


def _law_args(n) -> str:
    """``DiscountedOPELaw P S A R S' refS refA refR γ Rmax ν0 pe fS pb κR κS``."""
    L = n["lean"]
    return (f"P {L['s']} {L['a']} {L['r']} {L['sn']} refS refA refR {n['G']} Rmax "
            f"{L['nu0']} {L['pe']} fS pb κR κS")


def _hyp(n) -> str:
    return f"(h : {NS}.DiscountedOPELaw {_law_args(n)})"


def _prelude_obj(n) -> str:
    """The prelude's argument order for ``hRepr`` / ``phiRaw``."""
    L = n["lean"]
    return (f"{n['G']} refS refA {L['nu0']} {L['pe']} fS pb κS Rmax κR {L['s']} {L['a']} "
            f"{L['r']} {L['sn']}")


def _args(n) -> str:
    return f"P {_fns(n)} h"


def _memlp(n) -> str:
    return f"(hRepr_memLp {_args(n)})"


def _clause(n) -> str:
    L = n["lean"]
    if n["model"] == "M3b":
        return f"{NS}.M3bClause P (γq.curve t) {L['s']} {L['a']} {L['r']} {L['sn']}"
    return f"{NS}.M3Clause (γq.curve t) {L['s']} {L['a']} {L['r']} {L['sn']}"


def _tangent(n) -> str:
    L = n["lean"]
    t = "tangentM3b" if n["model"] == "M3b" else "tangentM3"
    return f"({NS}.{t} P {L['s']} {L['a']} {L['r']} {L['sn']}).topologicalClosure"


def _conclusion(n, deriv_term: str, cand_term: str) -> str:
    return (f"∃ spec : TangentAbstract.TangentSpec P,\n"
            f"      (∀ x ∈ spec.carrier, ∃ γq : AsymptoticStatistics.Core.QMDPath.QMDPath P,\n"
            f"        γq.score = x ∧ γq.dominating = P ∧\n"
            f"        ∀ t, {_clause(n)}) ∧\n"
            f"      TangentAbstract.tangentSpace spec = {_tangent(n)} ∧\n"
            f"      Pathwise.IsEfficientInfluenceFunction P (TangentAbstract.tangentSpace spec)\n"
            f"        ({deriv_term} (TangentAbstract.tangentSpace spec))\n"
            f"        {cand_term}.toL2ZeroMean")


def expected_type(spec: ProblemSpec) -> str:
    n = names(spec)
    return (f"∀ {{Ω : Type*}} {_SIG} {_sig(n)}\n    {_hyp(n)},\n  "
            + _conclusion(n, f"deriv P {_fns(n)} {_memlp(n)}", f"(candidate {_args(n)})"))


def candidate_binding(spec: ProblemSpec, candidate: IRNode) -> str:
    n = names(spec)
    return (f"∀ {{Ω : Type*}} {_SIG} {_sig(n)}\n    {_hyp(n)},\n"
            f"  (candidate {_args(n)}).raw = {lean_lambda(candidate, coords=_coords(spec))}")


def hrepr_binding(spec: ProblemSpec, derivative: IRNode) -> str:
    n = names(spec)
    return (f"∀ {{Ω : Type*}} {_SIG} {_sig(n)},\n"
            f"  hRepr P {_fns(n)} = {lean_lambda(derivative, coords=_coords(spec))}")


def deriv_binding(spec: ProblemSpec) -> str:
    n = names(spec)
    return (f"∀ {{Ω : Type*}} {_AMBIENT} {_sig(n)}\n"
            f"    (hh : MemLp (hRepr P {_fns(n)}) 2 P) (T : Submodule ℝ ↥(L2ZeroMean P)),\n"
            f"  deriv P {_fns(n)} hh T = (_root_.innerSL ℝ (hh.toLp (hRepr P {_fns(n)}))).comp\n"
            f"      ((L2ZeroMean P).subtypeL.comp T.subtypeL)")


#: The helper the compiled representer is written with. The hRepr binding
#: equation's right-hand side names it, so what it is belongs to what that equation
#: means: it is recorded with `prelude_pin.pinned_generated` and joins the trusted
#: reference from this text, not from the certificate.
OCC_DENS = f"""/-- The occupancy's density with respect to `refS ⊗ refA`, in the version
`(d occ_SA / d P_SA)(s, a) · f_S(s) π_b(a | s)`: the Radon-Nikodym derivative of the
normalised discounted state-action occupancy with respect to the data law of
`(S, A)`, times that law's density. -/
noncomputable def occDens (γ : ℝ) {{σ α : Type*}} [MeasurableSpace σ] [MeasurableSpace α]
    (refS : Measure σ) (refA : Measure α) (ν0 : σ → ℝ) (pe : σ → α → ℝ) (fS : σ → ℝ)
    (pb : σ → α → ℝ) (κS : Kernel (σ × α) σ) (s : σ) (a : α) : ℝ :=
  (({NS}.occSA γ ({NS}.densM refS ν0) ({NS}.polK refA pe) κS).rnDeriv
    ({NS}.densM refS fS ⊗ₘ {NS}.polK refA pb) (s, a)).toReal * (fS s * pb s a)
"""


def body(spec: ProblemSpec, candidate: IRNode, derivative: IRNode) -> str:
    n = names(spec)
    L = n["lean"]
    sig, fns = _sig(n), _fns(n)
    co = _coords(spec)
    h_term = lean_lambda(derivative, coords=co)
    raw = lean_lambda(candidate, coords=co)
    pre = _prelude_obj(n)
    qmd = "f04_isEIF_M3b_qmd" if n["model"] == "M3b" else "f04_isEIF_qmd"
    return f'''
{pinned_generated(OCC_DENS)}
/-- The COMPILED DERIVATIVE's representer, rendered from the canonical IR the
fixed-point derivation produced (before its definitional rewriting). -/
noncomputable def hRepr {_SIG} {sig} : Ω → ℝ :=
  {h_term}

/-- `hRepr` IS the prelude's representer, almost surely: the conditional expectations
by the law (`condExp_R`, `condExp_vS'`, the reward mean clipped only on a null set),
the data density positive everywhere (`pos`). -/
theorem hRepr_ae_eq {_SIG} {sig}
    {_hyp(n)} :
    hRepr P {fns} =ᵐ[P] {NS}.hRepr {pre} := by
  filter_upwards [h.condExp_R, h.condExp_vS', h.ae_SA h.rclip_ae_eq] with ω h1 h2 h3
  have hS : fS ({L['s']} ω) ≠ 0 := (h.pos.1 _).ne'
  have hA : pb ({L['s']} ω) ({L['a']} ω) ≠ 0 := (h.pos.2 _ _).ne'
  simp only [hRepr, occDens, {NS}.hRepr]
  rw [h1, h2, h3]
  field_simp
  ring

/-- Square-integrability of `hRepr`: a CONCLUSION, from the prelude. -/
theorem hRepr_memLp {_SIG} {sig}
    {_hyp(n)} :
    MemLp (hRepr P {fns}) 2 P :=
  MemLp.ae_eq (hRepr_ae_eq {_args(n)}).symm h.hRepr_memLp

/-- **The pathwise derivative**, `dρ(s) = ⟪hRepr, s⟫`, from the COMPILED representer
only. -/
noncomputable def deriv {_AMBIENT} {sig}
    (hh : MemLp (hRepr P {fns}) 2 P) (T : Submodule ℝ ↥(L2ZeroMean P)) : ↥T →L[ℝ] ℝ :=
  (_root_.innerSL ℝ (hh.toLp (hRepr P {fns}))).comp
    ((L2ZeroMean P).subtypeL.comp T.subtypeL)

/-- **AutoEIF's candidate IS Theorem 3's printed function**, pointwise. -/
theorem candidate_raw_eq {_SIG} {sig} :
    ({raw}) = {NS}.phiRaw {pre} := by
  funext ω
  simp only [{NS}.phiRaw]
  ring

/-- AutoEIF's candidate as a StatLean `CandidateIF`: obligations transported. -/
noncomputable def candidate {_SIG} {sig}
    {_hyp(n)} : CandidateIF P where
  raw := {raw}
  memLp2 := by rw [candidate_raw_eq P {fns}]; exact h.phi_memLp
  mean_zero := by rw [candidate_raw_eq P {fns}]; exact h.phi_mean_zero

/-- **Headline.** At every law satisfying `DiscountedOPELaw` (Kallus and Uehara's
model clauses plus the regularity and overlap conditions), there is a tangent specification of the model
({n["model"]}) whose every generator is the score of a QMD path through `P` by a bounded
tilt satisfying the model's clause(s) -- checked against the clause(s), not against
`DiscountedOPELaw`'s regularity fields (densities, `w ≤ C_w`, `η ≤ C_η`) -- whose tangent space is the closure of the model's block sum, and relative to
which the derivation's candidate is the efficient influence function of the compiled
derivative. -/
theorem autoeif_certificate {_SIG} {sig}
    {_hyp(n)} :
    {_conclusion(n, f"deriv P {fns} {_memlp(n)}", f"(candidate {_args(n)})")} := by
  obtain ⟨spec, h1, h2, h3⟩ := h.{qmd}
  refine ⟨spec, h1, h2, ?_⟩
  have hc : (candidate {_args(n)}).toL2ZeroMean = h.candidate.toL2ZeroMean :=
    CandidateIF.toL2ZeroMean_eq_of_aeEq
      (Filter.Eventually.of_forall fun ω => congrFun (candidate_raw_eq P {fns}) ω)
  have hL : {_memlp(n)}.toLp (hRepr P {fns})
      = h.hRepr_memLp.toLp ({NS}.hRepr {pre}) :=
    MemLp.toLp_congr _ _ (hRepr_ae_eq {_args(n)})
  have hd : deriv P {fns} {_memlp(n)} (TangentAbstract.tangentSpace spec)
      = h.derivCLM (TangentAbstract.tangentSpace spec) := by
    simp only [deriv, {NS}.DiscountedOPELaw.derivCLM, hL]
  rw [hc, hd]
  exact h3
'''


__all__ = ["names", "name_clash", "candidate_ir", "derivative_ir", "check_atoms",
           "expected_type", "candidate_binding", "hrepr_binding", "deriv_binding", "body",
           "NS"]
