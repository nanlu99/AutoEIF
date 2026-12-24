"""Lean text for the Cox score-operator route.

``θ`` is the regression coefficient of van der Vaart's Cox model (1998, §25.12.1);
the derivation composes the score operator's four equations and prints

    φ = (Δ Z − Δ L1(Y)/L0(Y) + ∫_{[0,Y]} (−Z L0 + L1) e^{Zθ}/L0 dΛ) / ∫_{[0,∞)} (L0 L2 − L1²)/L0 dΛ.

The analytic core is ``lean/proofs/CoxScoreOperatorFull.lean`` -- the score-operator prelude,
the QMD path families, the closed tangent space and the bridge from the printed
model -- inlined with the StatLean complement it imports
(:mod:`autoeif.formal.statlean_ext`). The certificate keeps BOTH forms as the
three conjuncts of ONE headline:

1. THE MODEL FORM: for every law of ``VdVModel`` (van der Vaart's density and his
   hypotheses), every generator of the tangent set is a QMD score of a submodel,
   the closed tangent space is their closed span, and the RENDERED candidate is the
   efficient influence function there for every θ-coordinate ``dψ``
   (``VdVModel.cox_vdv_full``);
2. its corollary for van der Vaart's model AS PRINTED, with the conditional
   end-time condition: every law of ``VdVPrintedCond`` satisfies
   ``VdVModel`` for ``Λ = λ · Lebesgue`` -- positive information DERIVED -- and the
   same holds there (``VdVPrintedCond.cox_full``);
3. THE OBSERVED-DATA FORM: for every law satisfying the counting-process identities
   (``CoxScoreLaw`` and ``CensoringLaw``), the rendered candidate is the efficient
   influence function on the full score span (``cox_full_isEIF_ref``).

Three bound objects, all rendered from the canonical IR and pinned by ``rfl``
outside the artifact:

* ``candidate.raw`` (and ``candidateRef.raw``) -- the IR the derivation produced;
  bound to the prelude's ``φ = Ĩ⁻¹(ℓ̇ − B a*)`` ALMOST SURELY, through the printed
  form (``rendered_eq_printed``: ``ring`` under each Stieltjes integral) and the
  prelude's ``printed_ae_eq_vdv``/``printed_ae_eq`` -- and only almost surely: where
  ``L0 = 0`` inside an observed risk window Lean's ``x / 0 = 0`` differs;
* the DERIVATIVE: this route has no CAS representer. The derivative of ``ψ = θ`` is
  the θ-coordinate, specified on the tangent set's generators (``h1``: 1 on the
  θ-score; ``h0``: 0 on every nuisance score) -- its existence and uniqueness on
  the closed tangent space are proved. What the derivation compiled are the
  generators the specification is stated on: the θ-score (``score_expr``) and the
  score operator (``CoxScoreOperator.apply``) of the ESTIMAND. Both are rendered
  from the estimand through the production builder (never from the candidate) as
  ``thetaScore`` and ``scoreOperator``, pinned by ``rfl``, and the headline proves
  that the generator ``dψ`` is 1 on IS ``thetaScore`` and that every ``B a`` the
  estimand declares IS a generator ``dψ`` vanishes on (almost surely, at the
  observed data).
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import sympy as sp

from ..ir import IRNode, StieltjesIntegral, from_sympy
from ..spec import ProblemSpec
from .lean_codegen import CoordMap, LeanRenderError, lean_expr, lean_lambda
from .lean_names import Reservations, plain_ascii

NS = "AutoEIF.CoxScoreOperator"

#: The candidate's nuisance heads and their arities (the risk-set moments L_k(s, θ)).
NUISANCES = {"L0": 2, "L1": 2, "L2": 2}

#: The registered measure and its Lean binder.
MEASURE, MEASURE_LEAN = "Lambda", "Λ"

#: Identifiers the generated text binds itself and Lean keywords; the reservation is
#: MEASURED (``_NAMES`` renders the generator with placeholder names), this list only
#: adds what a rendering might not show.
_RESERVED = frozenset({
    "P", "K", "Λ", "μ", "f", "τ", "lam", "μC", "fC", "ρ", "pZ", "L0", "L1", "L2",
    "Lam", "a", "ha", "t", "ω", "s", "z", "v", "x", "hx", "hV", "hP", "h", "hC", "r",
    "dψ", "h1", "h0", "e1", "e2", "e3", "Ω", "candidate", "candidateRef",
    "thetaScore", "scoreOperator", "rendered_eq_printed", "candidate_raw_ae_eq",
    "candidate_raw_ae_eq_ref", "thetaScore_ae_vdv", "thetaScore_ae_ref",
    "scoreOperator_ae_vdv", "scoreOperator_ae_ref", "autoeif_certificate"})

_PLACEHOLDERS = {"time": "zzTime", "event": "zzEvent", "covariate": "zzCov",
                 "parameter": "zzParam"}


def _placeholder_text() -> str:
    """This generator's Lean text with placeholder names: what it binds itself."""
    from ..spec import ProblemSpec as _PS

    p = _PLACEHOLDERS
    spec = _PS.from_dict({"estimand": {"kind": "cox_ph_score_operator", **p},
                          "model": {"kind": "cox_proportional_hazards",
                                    "observation": [p["time"], p["event"], p["covariate"]]}})
    score, apply = estimand_objects(spec)
    return "\n".join((body(spec, apply, score=score, apply_ir=apply),
                      expected_type(spec),
                      "\n".join(bindings(spec, apply, score=score, apply_ir=apply))))


#: Measured, not hand-kept: see :mod:`autoeif.formal.lean_names`.
_NAMES = Reservations(_placeholder_text, _PLACEHOLDERS.values(), extra=_RESERVED,
                      patterns=(r"e\d+",))


def _ln(name: str) -> str:
    return _NAMES.spell(name)


def names(spec: ProblemSpec) -> Dict[str, Any]:
    p = spec.estimand.params
    lean = {"t": _ln(p["time"]), "d": _ln(p["event"]), "x": _ln(p["covariate"])}
    th = p["parameter"]
    TH = _ln(th)
    if TH in lean.values():
        TH = _ln(f"par_{th}")
    return {"t": p["time"], "d": p["event"], "x": p["covariate"], "th": th, "TH": TH,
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
              ("covariate", n["lean"]["x"]), ("parameter", n["TH"])]
    seen: Dict[str, str] = {}
    for role, ident in idents:
        if ident in seen:
            return (f"the {seen[ident]} and the {role} both render to the Lean identifier "
                    f"{ident!r}; a certificate would identify the two")
        seen[ident] = role
    return None


# ----------------------------------------------------------- the estimand

def estimand_objects(spec: ProblemSpec) -> Tuple[IRNode, IRNode]:
    """``(θ-score, B a)`` of the ESTIMAND, as canonical IR.

    Built by the production builder the typed derivation used
    (:func:`autoeif.survival_targets.cox_score_operator_target`, i.e.
    :func:`autoeif.tangent.operators.cox.cox_ph_model`): its declared ``score_expr`` and its score operator applied to
    a generic direction ``a(s)``, with the observation's coordinates starred, in a
    scoped registry so the caller's problem is untouched. Nothing here reads the
    candidate. A change to either declaration changes these renderings, and the
    certificate's proofs that the prelude's generators are these objects fail.
    """
    from .. import symbols
    from ..survival_targets import (
        COX_OPERATOR_MEASURE,
        cox_score_operator_observation,
        cox_score_operator_target,
    )

    p = spec.estimand.params
    snap = symbols._snapshot_state()
    try:
        symbols.reset_registry()
        cm, _registered = cox_score_operator_target(p["time"], p["event"], p["covariate"],
                                                    p["parameter"])
        op = cm.score_operator
        a = sp.Function("a")
        score = cox_score_operator_observation(cm.score_expr, cm)
        apply = cox_score_operator_observation(op.apply(a(op.s)), cm)
        score_ir = from_sympy(score, nuisance_names={"Lambda"},
                              param_names={p["parameter"]})
        apply_ir = from_sympy(apply, nuisance_names={"a"}, param_names={p["parameter"]},
                              measures=(COX_OPERATOR_MEASURE,))
    finally:
        symbols._restore_state(snap)
    return score_ir, apply_ir


# ----------------------------------------------------------- the spellings

class _CoxOpCoords(CoordMap):
    """The coordinates by role, the parameter, the registered measure ``Λ``, exactly
    the three risk-set moments with their arity, and the estimand's two atoms."""

    def __init__(self, n):
        L = n["lean"]
        super().__init__(
            obs={n["t"]: f"({L['t']} {{o}})", n["d"]: f"({L['d']} {{o}})",
                 n["x"]: f"({L['x']} {{o}})"},
            param={n["th"]: f"({n['TH']})"},
            measure={MEASURE: MEASURE_LEAN})

    def render_nuisance(self, name, args, omega):
        if NUISANCES.get(name) == len(args):
            return f"({name} {' '.join(args)})"
        if name == "Lambda" and len(args) == 1:
            return f"(Lam {args[0]})"
        if name == "a" and len(args) == 1:
            return f"(a {args[0]})"
        raise LeanRenderError(f"no rendering for nuisance {name!r}/{len(args)} in the "
                              f"Cox score-operator route")


def _coords(spec: ProblemSpec) -> _CoxOpCoords:
    return _CoxOpCoords(names(spec))


def stieltjes_nodes(node: IRNode) -> List[StieltjesIntegral]:
    """Every Stieltjes integral in ``node``, outermost first, without duplicates."""
    out: List[StieltjesIntegral] = []

    def walk(m):
        if isinstance(m, StieltjesIntegral):
            if m not in out:
                out.append(m)
            return
        for c in m.children():
            walk(c)
    walk(node)
    return out


# ----------------------------------------------------------------- Lean text

_BIND_P = "[MeasurableSpace Ω] (P : Measure Ω) [IsProbabilityMeasure P]"


def _obs(n) -> str:
    L = n["lean"]
    return f"{L['t']} {L['d']} {L['x']}"


def _sig_vdv(n) -> str:
    L = n["lean"]
    return (f"({L['t']} {L['d']} {L['x']} : Ω → ℝ) ({n['TH']} K : ℝ) (Λ μ : Measure ℝ) "
            f"(f : ℝ → ℝ → ℝ) (L0 L1 L2 : ℝ → ℝ → ℝ) (Lam : ℝ → ℝ)")


def _sig_ref(n) -> str:
    L = n["lean"]
    return (f"({L['t']} {L['d']} {L['x']} : Ω → ℝ) ({n['TH']} K : ℝ) (Λ : Measure ℝ) "
            f"(L0 L1 L2 : ℝ → ℝ → ℝ) (Lam : ℝ → ℝ)")


def _hv(n, lam: str = "Λ", mu: str = "μ", f: str = "f") -> str:
    L = n["lean"]
    return f"{NS}.VdVModel P {L['t']} {L['d']} {L['x']} {n['TH']} K {lam} {mu} {f}"


def _reg(n, lam: str = "Λ") -> str:
    L = n["lean"]
    return f"{NS}.Registered P {L['t']} {L['x']} {n['TH']} {lam} L0 L1 L2 Lam"


def _law(n) -> str:
    L = n["lean"]
    return f"{NS}.CoxScoreLaw P {L['t']} {L['d']} {L['x']} {n['TH']} K Λ"


def _cens(n) -> str:
    L = n["lean"]
    return f"{NS}.CensoringLaw P {L['t']} {L['d']} {L['x']} μ f"


def _args_vdv(n, lam: str = "Λ") -> str:
    return f"P {_obs(n)} {n['TH']} K {lam} μ f L0 L1 L2 Lam"


def _args_ref(n) -> str:
    return f"P {_obs(n)} {n['TH']} K Λ L0 L1 L2 Lam"


_PRINTED_LAMBDA = "(volume.withDensity fun s => ENNReal.ofReal (lam s))"


def _h1_vdv(hv: str = "hV") -> str:
    return (f"dψ ⟨{hv}.toCoxScoreLaw.thetaGen, {hv}.tangent_le_closedTangent\n"
            f"          ({hv}.toCoxScoreLaw.thetaGen_mem_ref {hv}.toPW.toCensoringLaw)⟩ = 1")


def _h0_vdv(hv: str = "hV") -> str:
    return (f"(∀ x (hx : x ∈ {hv}.toCoxScoreLaw.nuisGenRef {hv}.toPW.toCensoringLaw),\n"
            f"          dψ ⟨x, {hv}.tangent_le_closedTangent\n"
            f"            ({hv}.toCoxScoreLaw.nuisGenRef_mem {hv}.toPW.toCensoringLaw hx)⟩ = 0)")


def _h1_ref() -> str:
    return "dψ ⟨h.thetaGen, h.thetaGen_mem_ref hC⟩ = 1"


def _h0_ref() -> str:
    return "(∀ x (hx : x ∈ h.nuisGenRef hC), dψ ⟨x, h.nuisGenRef_mem hC hx⟩ = 0)"


def _along(n, lam: str = "Λ", hv: str = "hV", indent: str = "      ") -> str:
    """The derivative of θ along the generators' submodels : the
    θ-generator is the QMD score of a submodel with θ_t = θ + t, every nuisance generator
    of one with θ_t = θ."""
    TH = n["TH"]
    return (f"{indent}{NS}.IsQMDModelScoreAlong P {_obs(n)} {TH} {lam} μ f (fun t => {TH} + t)\n"
            f"{indent}  {hv}.toCoxScoreLaw.thetaGen ∧\n"
            f"{indent}(∀ x ∈ {hv}.toCoxScoreLaw.nuisGenRef {hv}.toPW.toCensoringLaw,\n"
            f"{indent}  {NS}.IsQMDModelScoreAlong P {_obs(n)} {TH} {lam} μ f (fun _ => {TH}) x) ∧\n")


def expected_type(spec: ProblemSpec) -> str:
    """The headline's full type, rendered from the SPECIFICATION (not from the proof
    template below, so the typed witness is not true by construction). Each form states
    that the θ-coordinate EXISTS and is unique, so no form can
    hold vacuously."""
    n = names(spec)
    L, TH = n["lean"], n["TH"]
    return (
        f"(∀ {{Ω : Type*}} {_BIND_P}\n"
        f"      {_sig_vdv(n)}\n"
        f"      (hV : {_hv(n)}) (r : {_reg(n)}),\n"
        f"      (∀ x ∈ hV.qmdTangentSpec.carrier,\n"
        f"        {NS}.IsQMDModelScore P {_obs(n)} {TH} Λ μ f x) ∧\n"
        + _along(n) +
        f"      hV.closedTangent = TangentAbstract.tangentSpace hV.qmdTangentSpec ∧\n"
        f"      (∃! dψ : ↥hV.closedTangent →L[ℝ] ℝ,\n"
        f"        {_h1_vdv()} ∧\n"
        f"        {_h0_vdv()}) ∧\n"
        f"      (∀ dψ : ↥hV.closedTangent →L[ℝ] ℝ,\n"
        f"        {_h1_vdv()} →\n"
        f"        {_h0_vdv()} →\n"
        f"        Pathwise.IsEfficientInfluenceFunction P hV.closedTangent dψ\n"
        f"          (candidate {_args_vdv(n)} hV r).toL2ZeroMean) ∧\n"
        f"      ((hV.toCoxScoreLaw.thetaGen : Lp ℝ 2 P) : Ω → ℝ)\n"
        f"        =ᵐ[P] thetaScore {TH} {_obs(n)} Lam ∧\n"
        f"      ∀ (a : ℝ → ℝ), {NS}.TimeDir a →\n"
        f"        ∃ x ∈ hV.toCoxScoreLaw.nuisGenRef hV.toPW.toCensoringLaw,\n"
        f"          ((x : Lp ℝ 2 P) : Ω → ℝ) =ᵐ[P] scoreOperator Λ {TH} {_obs(n)} a) ∧\n"
        f"  (∀ {{Ω : Type*}} {_BIND_P}\n"
        f"      ({L['t']} {L['d']} {L['x']} : Ω → ℝ) ({TH} K τ : ℝ) (lam : ℝ → ℝ)\n"
        f"      (μC : Measure ℝ) (fC : ℝ → ℝ → ℝ) (ρ : Measure ℝ) (pZ : ℝ → ℝ)\n"
        f"      (L0 L1 L2 : ℝ → ℝ → ℝ) (Lam : ℝ → ℝ),\n"
        f"      {NS}.VdVPrintedCond P {_obs(n)} {TH} K τ lam μC fC ρ pZ →\n"
        f"      ∃ (μ : Measure ℝ) (f : ℝ → ℝ → ℝ) (hV : {_hv(n, _PRINTED_LAMBDA)}),\n"
        f"        (∀ z, (μ.withDensity fun v => ENNReal.ofReal (f v z))\n"
        f"          = μC.withDensity fun v => ENNReal.ofReal (fC v z)) ∧\n"
        f"        (∀ x ∈ hV.qmdTangentSpec.carrier,\n"
        f"          {NS}.IsQMDModelScore P {_obs(n)} {TH} {_PRINTED_LAMBDA} μ f x) ∧\n"
        + _along(n, _PRINTED_LAMBDA, indent="        ") +
        f"        hV.closedTangent = TangentAbstract.tangentSpace hV.qmdTangentSpec ∧\n"
        f"        (∃! dψ : ↥hV.closedTangent →L[ℝ] ℝ,\n"
        f"          {_h1_vdv()} ∧\n"
        f"          {_h0_vdv()}) ∧\n"
        f"        ∀ (r : {_reg(n, _PRINTED_LAMBDA)}) (dψ : ↥hV.closedTangent →L[ℝ] ℝ),\n"
        f"          {_h1_vdv()} →\n"
        f"          {_h0_vdv()} →\n"
        f"          Pathwise.IsEfficientInfluenceFunction P hV.closedTangent dψ\n"
        f"            (candidate {_args_vdv(n, _PRINTED_LAMBDA)} hV r).toL2ZeroMean) ∧\n"
        f"  (∀ {{Ω : Type*}} {_BIND_P}\n"
        f"      {_sig_vdv(n)}\n"
        f"      (h : {_law(n)}) (hC : {_cens(n)})\n"
        f"      (r : {_reg(n)}),\n"
        f"      (∃! dψ : ↥(h.tangentRef hC) →L[ℝ] ℝ, {_h1_ref()} ∧\n"
        f"        {_h0_ref()}) ∧\n"
        f"      (∀ dψ : ↥(h.tangentRef hC) →L[ℝ] ℝ, {_h1_ref()} →\n"
        f"        {_h0_ref()} →\n"
        f"        Pathwise.IsEfficientInfluenceFunction P (h.tangentRef hC) dψ\n"
        f"          (candidateRef {_args_ref(n)} h r).toL2ZeroMean) ∧\n"
        f"      ((h.thetaGen : Lp ℝ 2 P) : Ω → ℝ) =ᵐ[P] thetaScore {TH} {_obs(n)} Lam ∧\n"
        f"      ∀ (a : ℝ → ℝ), {NS}.TimeDir a →\n"
        f"        ∃ x ∈ h.nuisGenRef hC,\n"
        f"          ((x : Lp ℝ 2 P) : Ω → ℝ) =ᵐ[P] scoreOperator Λ {TH} {_obs(n)} a)"
    )


def bindings(spec: ProblemSpec, candidate: IRNode, *, score: Optional[IRNode] = None,
             apply_ir: Optional[IRNode] = None) -> Tuple[str, ...]:
    """The equations the audit proves by ``intros; rfl`` OUTSIDE the artifact:
    (0) the model form's candidate, (1) the θ-score -- the derivative's generator --
    and (2) the score operator, both rendered from the ESTIMAND, and (3) the
    observed-data form's candidate."""
    n = names(spec)
    co = _coords(spec)
    if score is None or apply_ir is None:
        score, apply_ir = estimand_objects(spec)
    raw = lean_lambda(candidate, coords=co)
    TH = n["TH"]
    return (
        (f"∀ {{Ω : Type*}} {_BIND_P}\n    {_sig_vdv(n)}\n"
         f"    (hV : {_hv(n)}) (r : {_reg(n)}),\n"
         f"  (candidate {_args_vdv(n)} hV r).raw = {raw}"),
        (f"∀ {{Ω : Type*}} ({TH} : ℝ) ({_obs(n)} : Ω → ℝ) (Lam : ℝ → ℝ),\n"
         f"  thetaScore {TH} {_obs(n)} Lam = {lean_lambda(score, coords=co)}"),
        (f"∀ {{Ω : Type*}} (Λ : Measure ℝ) ({TH} : ℝ) ({_obs(n)} : Ω → ℝ) "
         f"(a : ℝ → ℝ),\n"
         f"  scoreOperator Λ {TH} {_obs(n)} a = {lean_lambda(apply_ir, coords=co)}"),
        (f"∀ {{Ω : Type*}} {_BIND_P}\n    {_sig_ref(n)}\n"
         f"    (h : {_law(n)}) (r : {_reg(n)}),\n"
         f"  (candidateRef {_args_ref(n)} h r).raw = {raw}"),
    )


def _printed_integral(n, node: StieltjesIntegral) -> Optional[str]:
    """The prelude's spelling (``printedRaw``) of the integral ``node`` stands for,
    or ``None`` when ``node`` is neither of the two the printed candidate has -- the
    proof then fails, which is the kernel's answer to a candidate of another shape."""
    L, TH = n["lean"], n["TH"]
    if node.measure != MEASURE:
        return None
    lo = lean_expr(node.lower, coords=_coords_n(n))
    if lo != "(0 : ℝ)":
        return None
    if node.upper is None:
        return (f"∫ t in Set.Ici 0, (L0 t {TH} * L2 t {TH} - L1 t {TH} ^ 2) / "
                f"L0 t {TH} ∂Λ")
    up = lean_expr(node.upper, coords=_coords_n(n))
    if up != f"({L['t']} ω)":
        return None
    return (f"∫ t in Set.Icc 0 ({L['t']} ω), (-({L['x']} ω) * L0 t {TH} + L1 t {TH}) * "
            f"Real.exp ({L['x']} ω * {TH}) / L0 t {TH} ∂Λ")


def _coords_n(n) -> _CoxOpCoords:
    return _CoxOpCoords(n)


def _integral_lemmas(spec: ProblemSpec, candidate: IRNode) -> Tuple[str, str]:
    """``have e_i : <rendered integral i> = <printed integral>`` for each Stieltjes
    integral the candidate prints, and the ``rw`` that uses them."""
    n = names(spec)
    co = _coords(spec)
    haves, names_used = [], []
    for i, node in enumerate(stieltjes_nodes(candidate)):
        printed = _printed_integral(n, node)
        if printed is None:
            continue
        rendered = lean_expr(node, coords=co)
        haves.append(
            f"  have e{i} : {rendered}\n      = {printed} :=\n"
            f"    integral_congr_ae (Filter.Eventually.of_forall fun t => by\n"
            f"      simp only [div_eq_mul_inv]\n"
            f"      ring)\n")
        names_used.append(f"e{i}")
    rw = f"  rw [{', '.join(names_used)}]\n" if names_used else ""
    return "".join(haves), rw


def body(spec: ProblemSpec, candidate: IRNode, *, score: Optional[IRNode] = None,
         apply_ir: Optional[IRNode] = None) -> str:
    n = names(spec)
    L, TH = n["lean"], n["TH"]
    T, D, X = L["t"], L["d"], L["x"]
    co = _coords(spec)
    if score is None or apply_ir is None:
        score, apply_ir = estimand_objects(spec)
    raw = lean_lambda(candidate, coords=co)
    haves, rw = _integral_lemmas(spec, candidate)
    sig_v, sig_r = _sig_vdv(n), _sig_ref(n)
    av, ar = _args_vdv(n), _args_ref(n)
    obs = _obs(n)
    return f'''
/-- **The θ-score the ESTIMAND declares** (`score_expr` of the efficient-score
estimand), rendered from the canonical IR: the generator the derivative of `θ` is
specified to be `1` on. -/
noncomputable def thetaScore ({TH} : ℝ) ({obs} : Ω → ℝ) (Lam : ℝ → ℝ) : Ω → ℝ :=
  {lean_lambda(score, coords=co)}

/-- **The score operator the ESTIMAND declares** (`CoxScoreOperator.apply`), applied
to a direction `a`, rendered from the canonical IR: the baseline-hazard generators
the derivative of `θ` is specified to vanish on. -/
noncomputable def scoreOperator (Λ : Measure ℝ) ({TH} : ℝ) ({obs} : Ω → ℝ)
    (a : ℝ → ℝ) : Ω → ℝ :=
  {lean_lambda(apply_ir, coords=co)}

/-- **Structural step.** The rendered candidate IS the prelude's printed candidate
`printedRaw`, for every `Λ`, `θ` and assignment of the registered symbols: `ring`
under each Stieltjes integral, then `ring`. -/
theorem rendered_eq_printed (Λ : Measure ℝ) ({TH} : ℝ) ({obs} : Ω → ℝ)
    (L0 L1 L2 : ℝ → ℝ → ℝ) :
    ({raw}) = {NS}.printedRaw Λ {TH} {obs} L0 L1 L2 := by
  funext ω
  try dsimp only
{haves}{rw}  unfold {NS}.printedRaw
  simp only [div_eq_mul_inv]
  ring

/-- **The candidate in van der Vaart's model**, bound ALMOST SURELY to the prelude's
`φ = Ĩ⁻¹ (ℓ̇ − B a*)` at the observed `(Y, Δ, Z)` (only almost surely: where `L0 = 0`
inside an observed risk window Lean's `x / 0 = 0` differs). -/
theorem candidate_raw_ae_eq {_BIND_P}
    {sig_v}
    (hV : {_hv(n)}) (r : {_reg(n)}) :
    ({raw}) =ᵐ[P] hV.toCoxScoreLaw.eifC.raw := by
  rw [rendered_eq_printed Λ {TH} {obs} L0 L1 L2]
  exact hV.printed_ae_eq_vdv r

/-- **The candidate under the counting-process identities** (almost-sure observation
constraints), bound almost surely to the formula at the OBSERVED `(Y, Δ, Z)`. -/
theorem candidate_raw_ae_eq_ref {_BIND_P}
    {sig_r}
    (h : {_law(n)}) (r : {_reg(n)}) :
    ({raw}) =ᵐ[P] h.eifC.raw := by
  rw [rendered_eq_printed Λ {TH} {obs} L0 L1 L2]
  exact h.printed_ae_eq r

/-- AutoEIF's candidate in van der Vaart's model, as a StatLean `CandidateIF`:
square-integrability and mean zero transported almost surely. -/
noncomputable def candidate {_BIND_P}
    {sig_v}
    (hV : {_hv(n)}) (r : {_reg(n)}) : CandidateIF P where
  raw := {raw}
  memLp2 := hV.toCoxScoreLaw.eifC.memLp2.ae_eq (candidate_raw_ae_eq {av} hV r).symm
  mean_zero := (integral_congr_ae (candidate_raw_ae_eq {av} hV r)).trans
    hV.toCoxScoreLaw.eifC.mean_zero

/-- AutoEIF's candidate under the counting-process identities, as a `CandidateIF`. -/
noncomputable def candidateRef {_BIND_P}
    {sig_r}
    (h : {_law(n)}) (r : {_reg(n)}) : CandidateIF P where
  raw := {raw}
  memLp2 := h.eifC.memLp2.ae_eq (candidate_raw_ae_eq_ref {ar} h r).symm
  mean_zero := (integral_congr_ae (candidate_raw_ae_eq_ref {ar} h r)).trans h.eifC.mean_zero

/-- The generator `dψ` is specified to be `1` on IS the estimand's θ-score, almost
surely at the observed data (van der Vaart's model). -/
theorem thetaScore_ae_vdv {_BIND_P}
    {sig_v}
    (hV : {_hv(n)}) (r : {_reg(n)}) :
    ((hV.toCoxScoreLaw.thetaGen : Lp ℝ 2 P) : Ω → ℝ) =ᵐ[P] thetaScore {TH} {obs} Lam := by
  filter_upwards [(hV.toCoxScoreLaw.martC (fun _ z => z) ({NS}.mart_id K)).coeFn_toL2ZeroMean,
    hV.modD_ae_eq, hV.modZ_ae_eq] with ω e1 e2 e3
  change ((((hV.toCoxScoreLaw.martC (fun _ z => z) ({NS}.mart_id K)).toL2ZeroMean :
    ↥(L2ZeroMean P)) : Lp ℝ 2 P) : Ω → ℝ) ω = _
  rw [e1]
  change {NS}.martFun Λ {TH} (fun _ z => z) ({T} ω) ({NS}.modD {D} {X} K ω)
    ({NS}.modZ {D} {X} K ω) = _
  rw [e2, e3]
  change {NS}.ellDot Λ {TH} {obs} ω = _
  rw [{NS}.Registered.ellDot_code r]
  simp only [thetaScore]
  ring_nf

/-- ... and under the counting-process identities (almost-sure observation constraints:
the generators are built on the `P`-a.e.-equal modified observation). -/
theorem thetaScore_ae_ref {_BIND_P}
    {sig_r}
    (h : {_law(n)}) (r : {_reg(n)}) :
    ((h.thetaGen : Lp ℝ 2 P) : Ω → ℝ) =ᵐ[P] thetaScore {TH} {obs} Lam := by
  filter_upwards [(h.martC (fun _ z => z) ({NS}.mart_id K)).coeFn_toL2ZeroMean,
    h.modD_ae_eq, h.modZ_ae_eq] with ω e1 e2 e3
  change ((((h.martC (fun _ z => z) ({NS}.mart_id K)).toL2ZeroMean :
    ↥(L2ZeroMean P)) : Lp ℝ 2 P) : Ω → ℝ) ω = _
  rw [e1]
  change {NS}.martFun Λ {TH} (fun _ z => z) ({T} ω) ({NS}.modD {D} {X} K ω)
    ({NS}.modZ {D} {X} K ω) = _
  rw [e2, e3]
  change {NS}.ellDot Λ {TH} {obs} ω = _
  rw [{NS}.Registered.ellDot_code r]
  simp only [thetaScore]
  ring_nf

/-- Every `B a` the estimand declares IS a generator `dψ` is specified to vanish on,
almost surely at the observed data (van der Vaart's model). -/
theorem scoreOperator_ae_vdv {_BIND_P}
    {sig_v}
    (hV : {_hv(n)}) (r : {_reg(n)}) :
    ∀ (a : ℝ → ℝ), {NS}.TimeDir a →
      ∃ x ∈ hV.toCoxScoreLaw.nuisGenRef hV.toPW.toCensoringLaw,
        ((x : Lp ℝ 2 P) : Ω → ℝ) =ᵐ[P] scoreOperator Λ {TH} {obs} a := by
  intro a ha
  refine ⟨(hV.toCoxScoreLaw.martC (fun s _ => a s) ha.mart).toL2ZeroMean,
    Set.mem_union_left _ (Or.inl ⟨a, ha, rfl⟩), ?_⟩
  filter_upwards [(hV.toCoxScoreLaw.martC (fun s _ => a s) ha.mart).coeFn_toL2ZeroMean,
    hV.modD_ae_eq, hV.modZ_ae_eq] with ω e1 e2 e3
  rw [e1]
  change {NS}.martFun Λ {TH} (fun s _ => a s) ({T} ω) ({NS}.modD {D} {X} K ω)
    ({NS}.modZ {D} {X} K ω) = _
  rw [e2, e3]
  change {NS}.scoreOp Λ {TH} {obs} a ω = _
  rw [{NS}.Registered.scoreOp_code r]
  simp only [scoreOperator]
  ring_nf

/-- ... and under the counting-process identities. -/
theorem scoreOperator_ae_ref {_BIND_P}
    {sig_v}
    (h : {_law(n)}) (hC : {_cens(n)}) (r : {_reg(n)}) :
    ∀ (a : ℝ → ℝ), {NS}.TimeDir a →
      ∃ x ∈ h.nuisGenRef hC,
        ((x : Lp ℝ 2 P) : Ω → ℝ) =ᵐ[P] scoreOperator Λ {TH} {obs} a := by
  intro a ha
  refine ⟨(h.martC (fun s _ => a s) ha.mart).toL2ZeroMean,
    Set.mem_union_left _ (Or.inl ⟨a, ha, rfl⟩), ?_⟩
  filter_upwards [(h.martC (fun s _ => a s) ha.mart).coeFn_toL2ZeroMean,
    h.modD_ae_eq, h.modZ_ae_eq] with ω e1 e2 e3
  rw [e1]
  change {NS}.martFun Λ {TH} (fun s _ => a s) ({T} ω) ({NS}.modD {D} {X} K ω)
    ({NS}.modZ {D} {X} K ω) = _
  rw [e2, e3]
  change {NS}.scoreOp Λ {TH} {obs} a ω = _
  rw [{NS}.Registered.scoreOp_code r]
  simp only [scoreOperator]
  ring_nf

/-- **Headline (both forms, each with its own hypotheses).**
(1) In van der Vaart's model (`VdVModel`), the generators are QMD scores of submodels
-- the θ-generator of one with `θ_t = θ + t`, the nuisance generators of ones with
`θ_t = θ` --, the closed tangent space is their closed span, the θ-coordinate `dψ`
EXISTS and is unique, and the RENDERED candidate is the efficient influence function
there for it; the θ-score and the score operator the derivative is specified on are the
estimand's. (2) Every law of van der Vaart's printed model with the conditional end-time condition
and `Λ(τ) > 0` (`VdVPrintedCond`) is such a law, with the same conclusion. (3) Under the counting-process identities (`CoxScoreLaw`, with
`Δ ∈ {{0, 1}}` and `|Z| ≤ K` almost surely, and `CensoringLaw`) the rendered candidate
is the efficient influence function on the full score span for the θ-coordinate, which
exists and is unique, with the same generators. -/
theorem autoeif_certificate :
    (∀ {{Ω : Type*}} {_BIND_P}
      {sig_v}
      (hV : {_hv(n)}) (r : {_reg(n)}),
      (∀ x ∈ hV.qmdTangentSpec.carrier,
        {NS}.IsQMDModelScore P {obs} {TH} Λ μ f x) ∧
      {NS}.IsQMDModelScoreAlong P {obs} {TH} Λ μ f (fun t => {TH} + t)
        hV.toCoxScoreLaw.thetaGen ∧
      (∀ x ∈ hV.toCoxScoreLaw.nuisGenRef hV.toPW.toCensoringLaw,
        {NS}.IsQMDModelScoreAlong P {obs} {TH} Λ μ f (fun _ => {TH}) x) ∧
      hV.closedTangent = TangentAbstract.tangentSpace hV.qmdTangentSpec ∧
      (∃! dψ : ↥hV.closedTangent →L[ℝ] ℝ,
        {_h1_vdv()} ∧
        {_h0_vdv()}) ∧
      (∀ dψ : ↥hV.closedTangent →L[ℝ] ℝ,
        {_h1_vdv()} →
        {_h0_vdv()} →
        Pathwise.IsEfficientInfluenceFunction P hV.closedTangent dψ
          (candidate {av} hV r).toL2ZeroMean) ∧
      ((hV.toCoxScoreLaw.thetaGen : Lp ℝ 2 P) : Ω → ℝ)
        =ᵐ[P] thetaScore {TH} {obs} Lam ∧
      ∀ (a : ℝ → ℝ), {NS}.TimeDir a →
        ∃ x ∈ hV.toCoxScoreLaw.nuisGenRef hV.toPW.toCensoringLaw,
          ((x : Lp ℝ 2 P) : Ω → ℝ) =ᵐ[P] scoreOperator Λ {TH} {obs} a) ∧
  (∀ {{Ω : Type*}} {_BIND_P}
      ({obs} : Ω → ℝ) ({TH} K τ : ℝ) (lam : ℝ → ℝ)
      (μC : Measure ℝ) (fC : ℝ → ℝ → ℝ) (ρ : Measure ℝ) (pZ : ℝ → ℝ)
      (L0 L1 L2 : ℝ → ℝ → ℝ) (Lam : ℝ → ℝ),
      {NS}.VdVPrintedCond P {obs} {TH} K τ lam μC fC ρ pZ →
      ∃ (μ : Measure ℝ) (f : ℝ → ℝ → ℝ) (hV : {_hv(n, _PRINTED_LAMBDA)}),
        (∀ z, (μ.withDensity fun v => ENNReal.ofReal (f v z))
          = μC.withDensity fun v => ENNReal.ofReal (fC v z)) ∧
        (∀ x ∈ hV.qmdTangentSpec.carrier,
          {NS}.IsQMDModelScore P {obs} {TH} {_PRINTED_LAMBDA} μ f x) ∧
        {NS}.IsQMDModelScoreAlong P {obs} {TH} {_PRINTED_LAMBDA} μ f (fun t => {TH} + t)
          hV.toCoxScoreLaw.thetaGen ∧
        (∀ x ∈ hV.toCoxScoreLaw.nuisGenRef hV.toPW.toCensoringLaw,
          {NS}.IsQMDModelScoreAlong P {obs} {TH} {_PRINTED_LAMBDA} μ f (fun _ => {TH}) x) ∧
        hV.closedTangent = TangentAbstract.tangentSpace hV.qmdTangentSpec ∧
        (∃! dψ : ↥hV.closedTangent →L[ℝ] ℝ,
          {_h1_vdv()} ∧
          {_h0_vdv()}) ∧
        ∀ (r : {_reg(n, _PRINTED_LAMBDA)}) (dψ : ↥hV.closedTangent →L[ℝ] ℝ),
          {_h1_vdv()} →
          {_h0_vdv()} →
          Pathwise.IsEfficientInfluenceFunction P hV.closedTangent dψ
            (candidate {_args_vdv(n, _PRINTED_LAMBDA)} hV r).toL2ZeroMean) ∧
  (∀ {{Ω : Type*}} {_BIND_P}
      {sig_v}
      (h : {_law(n)}) (hC : {_cens(n)})
      (r : {_reg(n)}),
      (∃! dψ : ↥(h.tangentRef hC) →L[ℝ] ℝ, dψ ⟨h.thetaGen, h.thetaGen_mem_ref hC⟩ = 1 ∧
        (∀ x (hx : x ∈ h.nuisGenRef hC), dψ ⟨x, h.nuisGenRef_mem hC hx⟩ = 0)) ∧
      (∀ dψ : ↥(h.tangentRef hC) →L[ℝ] ℝ, dψ ⟨h.thetaGen, h.thetaGen_mem_ref hC⟩ = 1 →
        (∀ x (hx : x ∈ h.nuisGenRef hC), dψ ⟨x, h.nuisGenRef_mem hC hx⟩ = 0) →
        Pathwise.IsEfficientInfluenceFunction P (h.tangentRef hC) dψ
          (candidateRef {ar} h r).toL2ZeroMean) ∧
      ((h.thetaGen : Lp ℝ 2 P) : Ω → ℝ) =ᵐ[P] thetaScore {TH} {obs} Lam ∧
      ∀ (a : ℝ → ℝ), {NS}.TimeDir a →
        ∃ x ∈ h.nuisGenRef hC,
          ((x : Lp ℝ 2 P) : Ω → ℝ) =ᵐ[P] scoreOperator Λ {TH} {obs} a) := by
  refine ⟨?_, ?_, ?_⟩
  · intro Ω _ P _ {obs} {TH} K Λ μ f L0 L1 L2 Lam hV r
    obtain ⟨hθ, hN⟩ := hV.generator_isQMDAlong
    refine ⟨hV.generator_isQMDModelScore, hθ, hN, hV.closedTangent_eq_tangentSpace,
      hV.existsUnique_thetaCoord_closed, fun dψ h1 h0 => ?_,
      thetaScore_ae_vdv {av} hV r, scoreOperator_ae_vdv {av} hV r⟩
    rw [CandidateIF.toL2ZeroMean_eq_of_aeEq (φ := candidate {av} hV r)
      (ψ := hV.toCoxScoreLaw.eifC) (candidate_raw_ae_eq {av} hV r)]
    exact (hV.cox_vdv_full dψ h1 h0).2.2
  · intro Ω _ P _ {obs} {TH} K τ lam μC fC ρ pZ L0 L1 L2 Lam hP
    obtain ⟨μ, f, hV, hlaw, hq, hc, hex, he⟩ := hP.cox_full
    obtain ⟨hθ, hN⟩ := hV.generator_isQMDAlong
    refine ⟨μ, f, hV, hlaw, hq, hθ, hN, hc, hex, fun r dψ h1 h0 => ?_⟩
    rw [CandidateIF.toL2ZeroMean_eq_of_aeEq
      (φ := candidate {_args_vdv(n, _PRINTED_LAMBDA)} hV r)
      (ψ := hV.toCoxScoreLaw.eifC) (candidate_raw_ae_eq {_args_vdv(n, _PRINTED_LAMBDA)} hV r)]
    exact he dψ ⟨h1, h0⟩
  · intro Ω _ P _ {obs} {TH} K Λ μ f L0 L1 L2 Lam h hC r
    obtain ⟨d0, e1, e0⟩ := h.exists_thetaCoord_ref hC
    refine ⟨⟨d0, ⟨e1, e0⟩, fun d hd => h.thetaCoord_unique_ref hC d d0 hd.1 hd.2 e1 e0⟩,
      fun dψ h1 h0 => ?_, thetaScore_ae_ref {ar} h r, scoreOperator_ae_ref {av} h hC r⟩
    rw [CandidateIF.toL2ZeroMean_eq_of_aeEq (φ := candidateRef {ar} h r)
      (ψ := h.eifC) (candidate_raw_ae_eq_ref {ar} h r)]
    exact h.cox_full_isEIF_ref hC dψ h1 h0
'''
