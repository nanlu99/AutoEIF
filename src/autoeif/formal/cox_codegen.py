"""Lean text for the Cox score-root route.

The hazard ratio ``w = e^β`` solves ``Ψ(w) := E[Δ (X − S1(T; w)/S0(T; w))] = 0`` with the
CLOSED risk sets ``S_k(t; w) = E[X^k w^X 1{T ≥ t}]``. The analytic core is
``lean/proofs/CoxScoreRoot.lean``, inlined: the risk-set derivatives
``∂_w S_k = S_{k+1}/w`` and the Jacobian ``Ψ'(w)`` PROVED from the definitions
(``hasDerivAt_scoreFun``), ``E[κ(T, X)] = 0`` by Fubini, ``E[ρ] = 0`` from the root,
square-integrability, representation and the StatLean adapter.

Three bound objects:

* ``hRepr`` -- rendered from :func:`representer_for` (the ESTIMAND):
  ``−(Δ (X − S1(T)/S0(T)) + κ(T, X)) · J⁻¹`` with ``J = E[−Δ S2(T)/(w S0(T)) +
  Δ S1(T)²/(w S0(T)²)]``, the derivative of the score functional through
  ``∂_w S_k = S_{k+1}/w``; proved equal to the prelude's ``hRepr``, whose
  denominator is Mathlib's ``deriv`` of the estimand's score functional -- so the
  Jacobian in the representer is a theorem (``deriv_scoreFun``), not an input;
* ``deriv`` -- ``⟪hRepr, ·⟫``, pinned outside the artifact;
* ``candidate.raw`` -- the IR the derivation produced (the printed single fraction
  over ``J · S0(T)``); bound to the prelude's ``hRepr`` ALMOST SURELY through
  ``printed_fraction_ae_eq`` -- and only almost surely: on the null set
  ``{S0(T) = 0}`` Lean's ``x / 0 = 0`` makes the two differ. Every expectation the
  candidate prints is proved to be the prelude's ``jacobian`` (``ring`` under the
  integral, after integer powers are normalised); an expectation that is not
  fails the proof.

SCALES. ``estimand.scale == "hazard_ratio"`` (the default) is the ``w`` scale above;
``"log"`` is the Cox coefficient ``β = log w``: the representer is
``−(U + κ(T, X)) · J_β⁻¹`` with ``J_β = E[−Δ S2(T)/S0(T) + Δ S1(T)²/S0(T)²] = −I_β`` (no
``w``), ``hRepr`` is bound to the add-on's ``hReprLog`` (``lean/proofs/CoxScoreRootLog.lean``,
inlined after the prelude), whose Jacobian is Mathlib's ``deriv`` of ``β ↦ Ψ(e^β)``
(the chain rule through ``exp``, proved), and the headline is obtained from the ``w``-scale
certificate by composition (``Contrast.isEfficientInfluenceFunction_smul``, the constant
``(log)'(w₀)``). The generated names are the same in both scales; only their bodies and the
prelude declarations they cite differ.

What the IR atoms MEAN, stated by the law hypothesis ``CoxLaw``: the nuisances
``S0``, ``S1``, ``S2`` at ``t`` are the closed risk-set moments at ``w`` and
``kappa(t, x)`` is the compensator expectation, each by its DEFINITION
(``S0_def`` … ``κ_def``); ``w`` is a root of the score equation (``root``) and the
information is nonsingular (``info_ne``).
"""
from __future__ import annotations

from fractions import Fraction
from typing import Any, Dict, List, Optional

from ..ir import Add, Const, Expectation, IRNode, Mul, Nuisance, Obs, Pow, ScalarParam
from ..spec import ProblemSpec
from .lean_codegen import CoordMap, LeanRenderError, lean_expr, lean_lambda
from .lean_names import Reservations, plain_ascii

NS = "AutoEIF.CoxScoreRoot"
TOP = "(⊤ : Submodule ℝ ↥(L2ZeroMean P))"

#: The candidate's nuisance heads and their arities.
NUISANCES = {"S0": 1, "S1": 1, "S2": 1, "kappa": 2}

#: Identifiers the generated text binds itself, and Lean keywords. Every coordinate
#: and the parameter are spelled ``obs_<name>`` in Lean, prefixed again while that is
#: one of these names (:mod:`autoeif.formal.lean_names`; the parameter falls back to
#: ``obs_par_<name>`` if it would share a coordinate's spelling); the derivation,
#: the IR and the report keep the user's names.
_RESERVED = frozenset({
    "P", "h", "hh", "hω", "hs", "hsb", "s", "M", "Ω", "ω", "Tg", "deriv", "hRepr",
    "candidate", "S0", "S1", "S2", "kappa", "κ", "jac", "at", "by", "do", "fun", "have", "in", "let", "then",
    "else", "if", "match", "with", "from", "show", "end", "open", "theorem", "def",
    "variable", "where", "calc", "return", "for", "instance", "namespace", "section",
    "universe", "Type", "Prop", "Sort", "local", "macro", "syntax", "structure",
    "class", "abbrev", "example"})


_PLACEHOLDERS = {"time": "zzTime", "event": "zzEvent", "covariate": "zzCov",
                 "parameter": "zzParam"}


def _placeholder_text() -> str:
    """This generator's Lean text with placeholder names: what it binds itself."""
    from ..spec import ProblemSpec as _PS

    p = _PLACEHOLDERS
    texts: List[str] = []
    for extra in ({}, {"scale": "log"}):
        spec = _PS.from_dict({"estimand": {"kind": "cox_score_root", **p, **extra},
                              "model": {"kind": "nonparametric",
                                        "observation": [p["time"], p["event"],
                                                        p["covariate"]]}})
        rep = representer_for(spec)
        texts.extend((body(spec, rep), expected_type(spec), candidate_binding(spec, rep),
                      hrepr_binding(spec), deriv_binding(spec)))
    return "\n".join(texts)


#: Measured, not hand-kept: see :mod:`autoeif.formal.lean_names`.
_NAMES = Reservations(_placeholder_text, _PLACEHOLDERS.values(), extra=_RESERVED,
                      patterns=(r"jac_\d+",))


def _ln(name: str) -> str:
    return _NAMES.spell(name)


def names(spec: ProblemSpec) -> Dict[str, Any]:
    p = spec.estimand.params
    lean = {"t": _ln(p["time"]), "d": _ln(p["event"]), "x": _ln(p["covariate"])}
    w = p["parameter"]
    W = _ln(w)
    if W in lean.values():
        W = _ln(f"par_{w}")
    return {"t": p["time"], "d": p["event"], "x": p["covariate"], "w": w, "W": W,
            "lean": lean}


def name_clash(spec: ProblemSpec) -> Optional[str]:
    """``None``, or why two objects would be ONE Lean identifier, or why a name
    cannot be spelled in Lean at all. The route declines, with the reason."""
    p = spec.estimand.params
    for role in ("time", "event", "covariate", "parameter"):
        if not plain_ascii(p[role]):
            return (f"the {role} name {p[role]!r} is not a plain ASCII identifier; the "
                    f"Lean certificate cannot spell it")
    n = names(spec)
    idents = [("time", n["lean"]["t"]), ("event", n["lean"]["d"]),
              ("covariate", n["lean"]["x"]), ("parameter", n["W"])]
    seen: Dict[str, str] = {}
    for role, ident in idents:
        if ident in seen:
            return (f"the {seen[ident]} and the {role} both render to the Lean identifier "
                    f"{ident!r}; a certificate would identify the two")
        seen[ident] = role
    return None


# ----------------------------------------------------------- the representer

def _neg(x: IRNode) -> IRNode:
    return Mul((Const(Fraction(-1)), x))


def is_log_scale(spec: ProblemSpec) -> bool:
    """``True`` for the Cox coefficient ``β = log w``; ``False`` for the hazard ratio ``w``."""
    return spec.estimand.scale == "log"


def jacobian_ir(spec: ProblemSpec) -> IRNode:
    """``J = ∂_w E[Δ (X − S1(T; w)/S0(T; w))] = E[−Δ S2(T)/(w S0(T)) + Δ S1(T)²/(w
    S0(T)²)]``: the quotient rule with ``∂_w S_k = S_{k+1}/w``, from the estimand.

    On the LOG scale the derivative is taken in ``β`` (``w = e^β``, ``∂_β S_k = S_{k+1}``),
    so the same quotient rule gives ``J_β = w J = E[−Δ S2(T)/S0(T) + Δ S1(T)²/S0(T)²]``
    (``= −I_β``): no ``w``."""
    n = names(spec)
    T, D, w = Obs(n["t"]), Obs(n["d"]), ScalarParam(n["w"])
    S = {k: Nuisance(k, (T,)) for k in ("S0", "S1", "S2")}
    inv_s0 = Pow(S["S0"], -1)
    if is_log_scale(spec):
        return Expectation(Add((
            _neg(Mul((D, S["S2"], inv_s0))),
            Mul((D, Pow(S["S1"], 2), Pow(S["S0"], -2))),
        )))
    inv_w = Pow(w, -1)
    return Expectation(Add((
        _neg(Mul((D, S["S2"], inv_w, inv_s0))),
        Mul((D, Pow(S["S1"], 2), inv_w, Pow(S["S0"], -2))),
    )))


def representer_for(spec: ProblemSpec) -> IRNode:
    """``−(Δ (X − S1(T)/S0(T)) + κ(T, X)) · J⁻¹`` from the ESTIMAND alone: the score,
    plus its distribution derivative through the risk sets (the compensator
    ``κ``, by definition), over the Jacobian (of the estimand's own scale: ``w`` or ``β``)."""
    n = names(spec)
    T, D, X = Obs(n["t"]), Obs(n["d"]), Obs(n["x"])
    score = Mul((D, Add((X, _neg(Mul((Nuisance("S1", (T,)),
                                      Pow(Nuisance("S0", (T,)), -1))))))))
    rho = Add((score, Nuisance("kappa", (T, X))))
    return Mul((Const(Fraction(-1)), rho, Pow(jacobian_ir(spec), -1)))


# ----------------------------------------------------------- the spellings

class _CoxCoords(CoordMap):
    """The coordinates by role, the parameter, and exactly the four nuisance heads
    with their arities; anything else is unrenderable here."""

    def __init__(self, n):
        L = n["lean"]
        super().__init__(
            obs={n["t"]: f"({L['t']} {{o}})", n["d"]: f"({L['d']} {{o}})",
                 n["x"]: f"({L['x']} {{o}})"},
            param={n["w"]: f"({n['W']})"})

    def render_nuisance(self, name, args, omega):
        if NUISANCES.get(name) != len(args):
            raise LeanRenderError(f"no rendering for nuisance {name!r}/{len(args)} in the "
                                  f"Cox score-root route")
        return f"({name} {' '.join(args)})"


def _coords(spec: ProblemSpec) -> _CoxCoords:
    return _CoxCoords(names(spec))


def expectations(node: IRNode) -> List[IRNode]:
    """Every expectation in ``node``, outermost first, without duplicates."""
    out: List[IRNode] = []

    def walk(m):
        if isinstance(m, Expectation):
            if m not in out:
                out.append(m)
            return
        for c in m.children():
            walk(c)
    walk(node)
    return out


# ----------------------------------------------------------------- Lean text

_AMBIENT = "[MeasurableSpace Ω] (P : Measure Ω)"
_SIG_P = "[MeasurableSpace Ω] (P : Measure Ω) [IsProbabilityMeasure P]"


def _sig(n) -> str:
    L = n["lean"]
    return (f"({L['t']} {L['d']} {L['x']} : Ω → ℝ) ({n['W']} : ℝ) "
            f"(S0 S1 S2 : ℝ → ℝ) (kappa : ℝ → ℝ → ℝ)")


def _fns(n) -> str:
    L = n["lean"]
    return f"{L['t']} {L['d']} {L['x']} {n['W']} S0 S1 S2 kappa"


def _tdx(n) -> str:
    L = n["lean"]
    return f"{L['t']} {L['d']} {L['x']}"


def _hyp(n) -> str:
    L = n["lean"]
    return (f"(h : {NS}.CoxLaw P {L['t']} {L['d']} {L['x']} {n['W']} "
            f"S0 S1 S2 kappa)")


def _args(n) -> str:
    return f"P {_fns(n)} h"


def _pre_hrepr(n, log: bool = False) -> str:
    L = n["lean"]
    head = "hReprLog" if log else "hRepr"
    return f"{NS}.{head} P {L['t']} {L['d']} {L['x']} S0 S1 kappa {n['W']}"


def _jacobian(n, log: bool = False) -> str:
    L = n["lean"]
    if log:
        return f"{NS}.jacobianLog P {L['t']} {L['d']} S0 S1 S2"
    return f"{NS}.jacobian P {L['t']} {L['d']} S0 S1 S2 {n['W']}"


def _memlp(n) -> str:
    return f"(hRepr_memLp {_args(n)})"


def expected_type(spec: ProblemSpec) -> str:
    n = names(spec)
    return (f"∀ {{Ω : Type*}} {_SIG_P} {_sig(n)}\n    {_hyp(n)},\n"
            f"  Pathwise.IsEfficientInfluenceFunction\n"
            f"    P {TOP}\n"
            f"    (deriv P {_fns(n)} {_memlp(n)} {TOP})\n"
            f"    (candidate {_args(n)}).toL2ZeroMean")


def candidate_binding(spec: ProblemSpec, candidate: IRNode) -> str:
    n = names(spec)
    return (f"∀ {{Ω : Type*}} {_SIG_P} {_sig(n)}\n    {_hyp(n)},\n"
            f"  (candidate {_args(n)}).raw = {lean_lambda(candidate, coords=_coords(spec))}")


def hrepr_binding(spec: ProblemSpec) -> str:
    n = names(spec)
    return (f"∀ {{Ω : Type*}} {_AMBIENT} {_sig(n)},\n"
            f"  hRepr P {_fns(n)} = {lean_lambda(representer_for(spec), coords=_coords(spec))}")


def deriv_binding(spec: ProblemSpec) -> str:
    n = names(spec)
    return (f"∀ {{Ω : Type*}} {_SIG_P} {_sig(n)}\n"
            f"    (hh : MemLp (hRepr P {_fns(n)}) 2 P) (Tg : Submodule ℝ ↥(L2ZeroMean P)),\n"
            f"  deriv P {_fns(n)} hh Tg = (_root_.innerSL ℝ (hh.toLp (hRepr P {_fns(n)}))).comp\n"
            f"      ((L2ZeroMean P).subtypeL.comp Tg.subtypeL)")


#: Integer powers as the renderer spells them (`x ^ (-2 : ℤ)`) become `(x ^ 2)⁻¹`,
#: which `ring` normalises; a no-op when none occur.
_ZPOW = "  try simp only [zpow_neg, zpow_ofNat, zpow_one]\n"


def _jac_lemmas(spec: ProblemSpec, nodes: List[IRNode]) -> str:
    """``jac_i : <rendered expectation i> = jacobian …`` -- ``ring`` under the integral.
    A printed expectation that is not the Jacobian does not prove."""
    n = names(spec)
    co = _coords(spec)
    log = is_log_scale(spec)
    jac_name = "jacobianLog" if log else "jacobian"
    why = (f"`{NS}.CoxLaw.deriv_scoreFunLog`, the chain rule through `exp`" if log
           else f"`{NS}.CoxLaw.deriv_scoreFun`")
    out = []
    for i, e in enumerate(nodes):
        out.append(f'''
/-- The printed expectation #{i} IS the prelude's Jacobian (the derivative of the
estimand's score functional, {why}). -/
theorem jac_{i} {_AMBIENT} {_sig(n)} :
    {lean_expr(e, coords=co)} = {_jacobian(n, log)} := by
  unfold {NS}.{jac_name}
  refine integral_congr_ae (Filter.Eventually.of_forall fun ω' => ?_)
  try dsimp only
{_ZPOW}  ring
''')
    return "".join(out)


def _rw_jac(spec: ProblemSpec, idx: List[int]) -> str:
    n = names(spec)
    if not idx:
        return ""
    return "  rw [" + ", ".join(f"jac_{i} P {_fns(n)}" for i in idx) + "]\n"


def _prelude_names(log: bool) -> Dict[str, str]:
    """The prelude declarations the generated text cites, by scale. The generated names
    are the same in both scales; the declarations they are proved equal to are not."""
    if log:
        return {"hrepr": "hReprLog", "deriv_lemma": "deriv_scoreFunLog",
                "printed": "printed_fraction_log_ae_eq", "memlp": "hReprLog_memLp",
                "integral": "hReprLog_integral", "ift": "representer_ift_binding_log",
                "cand": "candidateLog", "dclm": "derivCLMLog",
                "isEIF": "cox_log_score_root_isEIF"}
    return {"hrepr": "hRepr", "deriv_lemma": "deriv_scoreFun",
            "printed": "printed_fraction_ae_eq", "memlp": "hRepr_memLp",
            "integral": "hRepr_integral", "ift": "representer_ift_binding",
            "cand": "candidate", "dclm": "derivCLM", "isEIF": "cox_score_root_isEIF"}


def _partials_rhs(n, log: bool) -> str:
    tdx, W = _tdx(n), n["W"]
    if log:
        return (f"-(_root_.deriv ({NS}.tiltScoreFun P {tdx} s {W}) 0)\n"
                f"          / _root_.deriv ({NS}.scoreFunLog P {tdx}) (Real.log {W})")
    return (f"-(_root_.deriv ({NS}.tiltScoreFun P {tdx} s {W}) 0)\n"
            f"          / _root_.deriv ({NS}.scoreFun P {tdx}) {W}")


def body(spec: ProblemSpec, candidate: IRNode) -> str:
    n = names(spec)
    sig, fns = _sig(n), _fns(n)
    co = _coords(spec)
    rep = representer_for(spec)
    log = is_log_scale(spec)
    K = _prelude_names(log)
    pre = _pre_hrepr(n, log)
    h_term = lean_lambda(rep, coords=co)
    raw = lean_lambda(candidate, coords=co)
    exps = expectations(rep)
    for e in expectations(candidate):
        if e not in exps:
            exps.append(e)
    rep_idx = [exps.index(e) for e in expectations(rep)]
    cand_idx = [exps.index(e) for e in expectations(candidate)]
    scale_doc = (
        "on the LOG scale (`β = log w`): `−(Δ (X − S1(T)/S0(T)) + κ(T, X)) · J_β⁻¹` with "
        "`J_β = E[−Δ S2(T)/S0(T) + Δ S1(T)²/S0(T)²] = −I_β`" if log else
        "`−(Δ (X − S1(T)/S0(T)) + κ(T, X)) · J⁻¹`")
    repr_doc = (
        "`hRepr` IS the prelude's log-scale representer `−ρ / ∂_βΨ(e^β)`, whose denominator "
        "is Mathlib's derivative of the log-scale score functional (the chain rule through "
        "`exp`, `CoxLaw.deriv_scoreFunLog`) -- the Jacobian is a theorem here. By the delta "
        "method it is `hRepr_w / w` (`CoxLaw.hReprLog_eq_deriv_log_mul`)." if log else
        "`hRepr` IS the prelude's representer `−ρ / Ψ'(w)`, whose denominator is Mathlib's\n"
        "derivative of the estimand's score functional -- the Jacobian is a theorem here.")
    partials_doc = (
        "**Both partial derivatives, computed by Lean.** For every bounded measurable\n"
        "direction `s`, the compiled representer pairs with `s` as `−∂_τΨ(P_τ; w)|₀ / "
        "∂_βΨ(e^β; P)|_{β = log w}`\n"
        "along the tilted laws `dP_τ = (1 + τ s) dP`: the numerator through the risk-set "
        "nuisance\nderivatives and Fubini, the denominator by the chain rule through `exp` "
        "(`representer_ift_binding_log`).\nOnly the implicit-function step is not proved."
        if log else
        "**Both partial derivatives, computed by Lean.** For every bounded measurable\n"
        "direction `s`, the compiled representer pairs with `s` as `−∂_τΨ(P_τ; w)|₀ / "
        "∂_wΨ(P; w)`\nalong the tilted laws `dP_τ = (1 + τ s) dP`: the numerator through the "
        "risk-set nuisance\nderivatives and Fubini, the denominator from the risk-set "
        "definitions\n(`representer_ift_binding`). Only the implicit-function step is not "
        "proved.")
    deriv_doc = ("`dβ(g) = ⟪hRepr, g⟫`, β = log w" if log else "`dw(g) = ⟪hRepr, g⟫`")
    headline_doc = (
        "**Headline.** The derivation's candidate is the efficient influence function of\n"
        "the compiled derivative of `β = log w` -- the Cox coefficient -- on the full tangent\n"
        "space, at every law satisfying `CoxLaw`; obtained from the hazard-ratio certificate\n"
        "by composition (`cox_log_score_root_isEIF`)."
        if log else
        "**Headline.** The derivation's candidate is the efficient influence function of\n"
        "the compiled derivative on the full tangent space, at every law satisfying\n"
        "`CoxLaw`.")
    return f'''
/-- The compiled derivative's representer, rendered from the canonical IR built
from the ESTIMAND: {scale_doc}. -/
noncomputable def hRepr {_AMBIENT} {sig} : Ω → ℝ :=
  {h_term}
{_jac_lemmas(spec, exps)}
/-- {repr_doc} -/
theorem hRepr_eq {_SIG_P} {sig}
    {_hyp(n)} :
    hRepr P {fns} = {pre} := by
  funext ω
  simp only [hRepr, {NS}.{K["hrepr"]}, {NS}.rho, {NS}.scoreU]
  rw [h.{K["deriv_lemma"]}]
{_rw_jac(spec, rep_idx)}{_ZPOW}  ring

/-- Square-integrability of `hRepr`: a CONCLUSION, from the prelude. -/
theorem hRepr_memLp {_SIG_P} {sig}
    {_hyp(n)} :
    MemLp (hRepr P {fns}) 2 P := by
  rw [hRepr_eq P {fns} h]
  exact h.{K["memlp"]}

/-- {partials_doc} -/
theorem autoeif_derivative_partials {_SIG_P} {sig}
    {_hyp(n)} {{s : Ω → ℝ}} (hs : Measurable s) (hsb : ∃ M, ∀ᵐ ω ∂P, |s ω| ≤ M) :
    ∫ ω, hRepr P {fns} ω * s ω ∂P
      = {_partials_rhs(n, log)} := by
  rw [hRepr_eq P {fns} h]
  exact h.{K["ift"]} hs hsb

/-- **The pathwise derivative**, {deriv_doc}, from the COMPILED
representer only. -/
noncomputable def deriv {_SIG_P} {sig}
    (hh : MemLp (hRepr P {fns}) 2 P) (Tg : Submodule ℝ ↥(L2ZeroMean P)) : ↥Tg →L[ℝ] ℝ :=
  (_root_.innerSL ℝ (hh.toLp (hRepr P {fns}))).comp
    ((L2ZeroMean P).subtypeL.comp Tg.subtypeL)

/-- **AutoEIF's candidate IS the prelude's representer, almost surely** -- and only
almost surely: on the null set `{{S0(T) = 0}}` Lean's `x / 0 = 0` makes the two
differ. -/
theorem candidate_raw_ae_eq {_SIG_P} {sig}
    {_hyp(n)} :
    ({raw}) =ᵐ[P] {pre} := by
  filter_upwards [h.{K["printed"]}] with ω hω
  rw [← hω]
  try dsimp only
{_rw_jac(spec, cand_idx)}{_ZPOW}  ring

/-- AutoEIF's candidate as a StatLean `CandidateIF`: obligations transported. -/
noncomputable def candidate {_SIG_P} {sig}
    {_hyp(n)} : CandidateIF P where
  raw := {raw}
  memLp2 := MemLp.ae_eq (candidate_raw_ae_eq {_args(n)}).symm h.{K["memlp"]}
  mean_zero :=
    (integral_congr_ae (candidate_raw_ae_eq {_args(n)})).trans h.{K["integral"]}

/-- {headline_doc} -/
theorem autoeif_certificate {_SIG_P} {sig}
    {_hyp(n)} :
    Pathwise.IsEfficientInfluenceFunction P {TOP}
      (deriv P {fns} {_memlp(n)} {TOP})
      (candidate {_args(n)}).toL2ZeroMean := by
  have hc : (candidate {_args(n)}).toL2ZeroMean = ({NS}.{K["cand"]} h).toL2ZeroMean :=
    CandidateIF.toL2ZeroMean_eq_of_aeEq (candidate_raw_ae_eq {_args(n)})
  have hL : {_memlp(n)}.toLp (hRepr P {fns})
      = h.{K["memlp"]}.toLp ({pre}) :=
    MemLp.toLp_congr _ _ (Filter.Eventually.of_forall fun ω =>
      congrFun (hRepr_eq P {fns} h) ω)
  have hd : deriv P {fns} {_memlp(n)} {TOP} = {NS}.{K["dclm"]} h {TOP} := by
    simp only [deriv, {NS}.{K["dclm"]}, hL]
  rw [hc, hd]
  exact {NS}.{K["isEIF"]} h
'''
