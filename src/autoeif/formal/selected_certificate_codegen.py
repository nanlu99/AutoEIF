"""Propose a selected-source certificate over separately retained compiler IR.

This module is not a route or an acceptance authority. The caller supplies the
independently reconstructed statement/bindings. The declared target, the
candidate and the compiled (already centred) derivative are rendered
separately; Lean must prove their connection. In particular the functional is
never defined by integrating the candidate or the retained derivative.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import sympy as sp

from ..bounded_symbolic import SymbolicBoundExceeded, ops, run_bounded
from ..ir import Expectation, IRNode, candidate_hash
from ..spec import ProblemSpec
from . import bounded_path_codegen
from .config import STATLEAN_REV
from .functional_codegen import proof_source, proof_sources_available, psideriv_prelude
from .lean_codegen import RouteRefusal, provenance_block
from .lean_names import lean_name, lean_names
from .prelude_pin import inline_prelude, pin_source, recording
from .scope import NONPARAMETRIC_MODEL_ASSUMPTION, ProofScope
from .selected_target_codegen import (
    SelectedBindings,
    SelectedProgram,
    SelectedSourceUnsupported,
    render_selected_ir,
    selected_ir_view,
    selected_program_domain,
    selected_requires_binary,
    selected_source_for,
    selected_source_term,
)

if TYPE_CHECKING:
    from ..target import Node
    from .routes import GeneratedArtifact, TargetDerivativeContract


_PROOF_FILES = (
    "CondExpPath.lean",
    "CondExpIntegrablePath.lean",
    "SelectedRatioIntegral.lean",
    "SelectedMeanPath.lean",
    "SelectedMeanRepresenter.lean",
)
_ROUTE = "expression_target_derivative_full_tangent"
_CORE_ROUTE = "selected_composition_core"
def _centering_integrals(*nodes: IRNode) -> tuple[Expectation, ...]:
    """Retain literal compiler centering integrals; no replacement of their IR."""
    found: dict[str, Expectation] = {}

    def visit(node: IRNode) -> None:
        for child in node.children():
            visit(child)
        if isinstance(node, Expectation):
            found.setdefault(node.serialize(), node)

    for node in nodes:
        visit(node)
    return tuple(found.values())


def generate_selected_artifact(
    spec: ProblemSpec, candidate: IRNode, derivative: IRNode | None,
    bindings: SelectedBindings, contract: TargetDerivativeContract,
    *, core_only: bool = False,
) -> GeneratedArtifact:
    """Propose the source/IR bridge; copy, never select, the external contract.

    ``core_only=True`` proposes the mandatory core certificate only: the actual
    candidate is the efficient influence function of the derivative represented
    by the separately retained compiled derivative, with source-derived
    centering. Every source-path differentiation theorem (the target-derivative
    claim) is omitted, so it can neither help nor block the core proof.
    """
    from .routes import TargetDerivativeContract

    route_name = _CORE_ROUTE if core_only else _ROUTE
    source_view = selected_source_for(spec)
    composed = isinstance(source_view, SelectedProgram)
    source_shape = source_view.leaves[0][1] if isinstance(source_view, SelectedProgram) else source_view
    if not isinstance(bindings, SelectedBindings) or bindings.source != source_view:
        raise SelectedSourceUnsupported("selected bindings do not belong to the supplied source")
    if derivative is None:
        raise SelectedSourceUnsupported("a separately retained compiled derivative is required")
    # Raw counting IR is rendered through the selected raw-counting normalization;
    # the provenance hash of the actual raw candidate is kept below.
    actual_candidate = candidate
    candidate = selected_ir_view(bindings, candidate)
    derivative = selected_ir_view(bindings, derivative)
    if not isinstance(contract, TargetDerivativeContract):
        raise TypeError("supply the independently constructed TargetDerivativeContract")
    if len(source_shape.given) != 1:
        raise SelectedSourceUnsupported("this selected certificate requires one conditioning coordinate")
    if not proof_sources_available("PsiDeriv.lean", *_PROOF_FILES):
        raise SelectedSourceUnsupported("the selected-source Lean proof files are unavailable in this installation")

    # Shared with the independent contract only as a typed domain obligation.
    # It does not inspect equality to a proposed gradient formula.
    binary = selected_requires_binary(bindings, candidate, derivative)
    coord = lean_names(sorted(source_shape.observation))
    indicator, outcome = lean_name(source_shape.indicator), lean_name(source_shape.outcome)
    given = lean_name(source_shape.given[0])
    event = render_selected_ir(bindings, source_shape.event)
    numerator = render_selected_ir(bindings, source_shape.numerator)
    denominator = render_selected_ir(bindings, source_shape.propensity)
    raw_term = f"fun ω => {render_selected_ir(bindings, candidate)}"
    h_term = f"fun ω => {render_selected_ir(bindings, derivative)}"
    functional = selected_source_term(source_view, "Q")
    base = f"(P : Measure Ω) [IsProbabilityMeasure P] ({coord} : Ω → ℝ)"
    regularity = (f"\n    (hR : Measurable {indicator}) (hZ : Measurable {given})"
                  + (f"\n    (hbinary : ∀ ω, {indicator} ω = 0 ∨ {indicator} ω = 1)"
                     if binary else "")
                  + f"\n    (hIg : Integrable (fun ω => {event} * {outcome} ω) P)"
                  + "\n    (ε : ℝ) (hε : 0 < ε)"
                  + f" (hD : ∀ᵐ ω ∂P, ε ≤ {denominator})")
    source_signature = base + regularity
    source_args = f"P {coord} hR hZ" + (" hbinary" if binary else "") + " hIg ε hε hD"
    signature = source_signature + f"\n    (hh : MemLp (hRepr P {coord}) 2 P)"
    args = source_args + " hh"
    if composed:
        base, regularity, source_args, signature, args = selected_program_domain(bindings, candidate, derivative)
        source_signature = base + regularity
    top = "(⊤ : Submodule ℝ ↥(L2ZeroMean P))"
    uncentered = (f"{event} * {outcome} ω / {denominator}"
                  f" - {event} * {numerator} / ({denominator}) ^ 2"
                  f" + {numerator} / {denominator}")
    helper_args = (f"hZ.comap_le P (sourceIndicator {indicator}) {outcome}"
                   f" (sourceIndicator_measurable {indicator} hR)"
                   f" (sourceIndicator_bounds {indicator}) hIg hε hD")

    def algebra(unfold: str, rewrites: tuple[str, ...] = ()) -> str:
        """A proof attempt over the actual terms, not a Python equality test."""
        rewrite = ("\n  simp only [" + ", ".join(rewrites) + "]" if rewrites else "")
        # Earlier unfolding may already remove psiFun and all integer powers.
        # This normalization is optional; field_simp/ring must still close the
        # actual equality and cannot turn a wrong candidate into a proof.
        finish = (f"  simp only [{unfold}]" + rewrite + "\n"
                  "  try simp only [psiFun, zpow_neg, zpow_ofNat]\n")
        if binary:
            finish += ("  rcases hbinary ω with χzero | χone\n"
                       "  · simp only [χzero, zero_ne_one, if_false]\n"
                       "    field_simp [χden] <;> ring\n"
                       "  · simp only [χone, if_true]\n"
                       "    field_simp [χden] <;> ring")
        else:
            finish += "  field_simp [χden] <;> ring"
        return ("  filter_upwards [hD] with ω χoverlap\n"
                f"  have χden : {denominator} ≠ 0 := ne_of_gt (lt_of_lt_of_le hε χoverlap)\n"
                + finish)

    # The usual explicit scalar center renders directly as psiFun(P). If the
    # compiler instead retains an integral of its uncentered expression, prove
    # that literal integral is the source value using the accepted L1 theorem.
    # Other integral shapes are not guessed: an unsupported reconciliation
    # remains an unsuccessful Lean proof proposal.
    centers = () if composed else _centering_integrals(candidate, derivative)
    center_proofs: list[str] = []
    center_names: list[str] = []
    for index, node in enumerate(centers):
        name = f"source_center_{index}"
        literal = render_selected_ir(bindings, node)
        body = render_selected_ir(bindings, node.body)
        proof = algebra("sourceUncentered", tuple(center_names))
        center_proofs.append(f'''theorem {name} {source_signature} :
    {literal} = psiFun P {coord} := by
  first
  | rfl
  | have χbody : (fun ω => {body}) =ᵐ[P] sourceUncentered P {coord} := by
{chr(10).join("    " + line for line in proof.splitlines())}
    exact (integral_congr_ae χbody).trans
      (sourceUncentered_integrable_mean {source_args}).2
''')
        center_names.append(f"{name} {source_args}")
    centers_block = "\n".join(center_proofs)
    derivative_proof = algebra("hRepr, sourceGradient, sourceUncentered, psiFun",
                               tuple(center_names))
    candidate_proof = algebra("sourceGradient, sourceUncentered, psiFun", tuple(center_names))

    with recording() as recorder:
        library_imports = sorted({line for name in _PROOF_FILES
                                  for line in proof_source(name).splitlines()
                                  if line.startswith("import ")
                                  and not line.startswith("import AutoEIF.")})
        if not core_only:
            # Only the opt-in certificate states the bounded-score clause; the
            # core certificate's text is unchanged.
            library_imports = sorted(set(library_imports) | {
                f"import {module}" for module in bounded_path_codegen.IMPORTS})
        imports = ("import StatLean.AsymptoticStatistics.Core.EIF\nimport Mathlib.Tactic\n"
                   + "\n".join(library_imports))
        prelude = psideriv_prelude() + "\n" + "\n".join(
            inline_prelude(name, "strip_imports_and_axiom_prints") for name in _PROOF_FILES)
        if not core_only:
            prelude += "\n" + bounded_path_codegen.bridge_prelude()
    provenance = provenance_block(actual_candidate, estimand=spec.estimand.describe(),
                                  model=spec.model.describe(), route=route_name,
                                  statlean_rev=STATLEAN_REV)
    if actual_candidate is not candidate:
        provenance += (
            "\n-- Selected raw-counting normalization (a symbolic step, not Lean-proved): "
            "raw candidate "
            f"{candidate_hash(actual_candidate)} rendered as selected IR "
            f"{candidate_hash(candidate)}.\n")
    psi_fn = f"fun Q : Measure Ω => psiFun Q {coord}"
    cand_l2 = f"(candidate {args}).toL2ZeroMean"
    final_prop = bounded_path_codegen.final_clause(psi_fn, f"(deriv {args} {top})", cand_l2,
                                                   pad="    ")
    final_proof = "\n".join("    " + line for line in bounded_path_codegen.final_clause_proof(
        psi_fn, f"deriv {args} {top}", cand_l2, f"eif_clause {args}", "hsecond").splitlines())
    source = f'''{provenance}
{imports}
open MeasureTheory
open AsymptoticStatistics.Core
open AsymptoticStatistics.Core.Hilbert
open scoped ENNReal
{prelude}
namespace AutoEIF.Generated
variable {{Ω : Type*}} [MeasurableSpace Ω]

/-- The declared target Ψ: both conditional moments and the outer law vary with the measure. -/
noncomputable def psiFun (Q : Measure Ω) ({coord} : Ω → ℝ) : ℝ :=
  {functional}

/-- The compiled derivative's IR, centred as compiled. -/
noncomputable def hRepr {base} : Ω → ℝ := {h_term}

noncomputable def sourceIndicator ({indicator} : Ω → ℝ) : Ω → ℝ := fun ω => {event}

theorem sourceIndicator_measurable ({indicator} : Ω → ℝ) (hR : Measurable {indicator}) :
    Measurable (sourceIndicator {indicator}) := by
  exact Measurable.ite (measurableSet_eq_fun hR measurable_const)
    measurable_const measurable_const

theorem sourceIndicator_bounds ({indicator} : Ω → ℝ) :
    ∀ ω, 0 ≤ sourceIndicator {indicator} ω ∧ sourceIndicator {indicator} ω ≤ 1 := by
  intro ω
  dsimp only [sourceIndicator]
  split_ifs <;> norm_num

/-- The target's gradient before centring, defined from Ψ, not from the compiled
derivative or the candidate. -/
noncomputable def sourceUncentered {base} : Ω → ℝ := fun ω => {uncentered}

noncomputable def sourceGradient {base} : Ω → ℝ :=
  fun ω => sourceUncentered P {coord} ω - psiFun P {coord}

theorem sourceUncentered_integrable_mean {source_signature} :
    Integrable (sourceUncentered P {coord}) P ∧
      (∫ ω, sourceUncentered P {coord} ω ∂P) = psiFun P {coord} := by
  simpa only [sourceUncentered, sourceIndicator, psiFun] using
    (AutoEIF.SelectedMeanRepresenter.selectedMean_representer_integrable_mean {helper_args})

theorem sourceGradient_mean_zero {source_signature} :
    (∫ ω, sourceGradient P {coord} ω ∂P) = 0 := by
  have χregular := sourceUncentered_integrable_mean {source_args}
  simp only [sourceGradient]
  rw [integral_sub χregular.1 (integrable_const _), χregular.2]
  simp

{centers_block}
/-- The compiled derivative equals the centred gradient of the target P-a.e. -/
theorem hRepr_ae_source {source_signature} :
    hRepr P {coord} =ᵐ[P] sourceGradient P {coord} := by
{derivative_proof}

/-- The candidate, rendered from its own IR, equals the centred gradient of the target P-a.e. -/
theorem candidate_raw_ae_source {source_signature} :
    ({raw_term}) =ᵐ[P] sourceGradient P {coord} := by
{candidate_proof}

theorem candidate_raw_ae_hRepr {source_signature} :
    ({raw_term}) =ᵐ[P] hRepr P {coord} :=
  (candidate_raw_ae_source {source_args}).trans (hRepr_ae_source {source_args}).symm

noncomputable def candidate {signature} : CandidateIF P where
  raw := {raw_term}
  memLp2 := (memLp_congr_ae (candidate_raw_ae_hRepr {source_args})).mpr hh
  mean_zero := (integral_congr_ae (candidate_raw_ae_source {source_args})).trans
    (sourceGradient_mean_zero {source_args})

theorem candidate_coe {signature} :
    ((candidate {args}).toL2ZeroMean : Lp ℝ 2 P) = hh.toLp (hRepr P {coord}) := by
  have χcoe : ((candidate {args}).toL2ZeroMean : Lp ℝ 2 P) =
      (candidate {args}).memLp2.toLp (candidate {args}).raw := rfl
  rw [χcoe]
  apply Lp.ext
  have χleft := (candidate {args}).memLp2.coeFn_toLp
  have χright := hh.coeFn_toLp
  filter_upwards [χleft, χright, candidate_raw_ae_hRepr {source_args}] with ω χl χr χeq
  rw [χl, χr]
  exact χeq

noncomputable def deriv {signature}
    (T : Submodule ℝ ↥(L2ZeroMean P)) : ↥T →L[ℝ] ℝ :=
  (innerSL ℝ (hh.toLp (hRepr P {coord}))).comp
    ((L2ZeroMean P).subtypeL.comp T.subtypeL)

theorem eif_clause {signature} :
    Pathwise.IsEfficientInfluenceFunction P {top}
      (deriv {args} {top}) (candidate {args}).toL2ZeroMean := by
  refine EIF.candidate_isEIF_of_full_tangent rfl ?_
  intro g
  have χcoe := candidate_coe {args}
  show inner ℝ ((candidate {args}).toL2ZeroMean) ((g : ↥(L2ZeroMean P))) = _
  rw [show (inner ℝ ((candidate {args}).toL2ZeroMean)
        ((g : ↥(L2ZeroMean P))) : ℝ) =
      inner ℝ (((candidate {args}).toL2ZeroMean : Lp ℝ 2 P))
        (((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P)) from rfl]
  rw [χcoe]
  simp only [deriv, ContinuousLinearMap.coe_comp', Function.comp_apply,
    Submodule.coe_subtypeL', Submodule.coe_subtype, innerSL_apply_apply]

theorem deriv_apply_eq_integral {signature}
    (g : ↥{top}) {{s : Ω → ℝ}}
    (hrep : (((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P) : Ω → ℝ) =ᵐ[P] s) :
    deriv {args} {top} g = ∫ ω, hRepr P {coord} ω * s ω ∂P := by
  simp only [deriv, ContinuousLinearMap.coe_comp', Function.comp_apply,
    Submodule.coe_subtypeL', Submodule.coe_subtype, innerSL_apply_apply]
  exact AutoEIF.PsiDeriv.inner_toLp_eq_integral hh _ hrep

theorem psiFun_derivative_is_hRepr_inner {signature}
    (s : Ω → ℝ) (cM : ℝ) (hpositive : 0 < cM)
    (hbound : ∀ ω, |s ω| ≤ cM) (hmeas : Measurable s)
    (hzero : ∫ ω, s ω ∂P = 0) :
    HasDerivAt (fun t => psiFun (AutoEIF.PsiDeriv.affinePath P s t) {coord})
      (∫ ω, hRepr P {coord} ω * s ω ∂P) 0 := by
  have χpath := AutoEIF.SelectedMeanPath.hasDerivAt_selectedMean_affine
    hZ.comap_le P (sourceIndicator {indicator}) {outcome} s
    (sourceIndicator_measurable {indicator} hR) (sourceIndicator_bounds {indicator})
    hIg hε hpositive hD hmeas hbound hzero
  have χscore := AutoEIF.SelectedMeanRepresenter.selectedMean_rate_eq_score
    hZ.comap_le P (sourceIndicator {indicator}) {outcome} s
    (sourceIndicator_measurable {indicator} hR) (sourceIndicator_bounds {indicator})
    hIg hε hpositive hD hmeas hbound
  dsimp only at χpath χscore
  rw [χscore] at χpath
  have χsource : HasDerivAt
      (fun t => psiFun (AutoEIF.PsiDeriv.affinePath P s t) {coord})
      (∫ ω, sourceUncentered P {coord} ω * s ω ∂P) 0 := by
    simpa only [psiFun, sourceUncentered, sourceIndicator,
      AutoEIF.PsiDeriv.affinePath, AutoEIF.CondExpPath.affinePath] using χpath
  have χsi : Integrable s P := AutoEIF.CondExpPath.integrable_of_bounded
    (μ := P) hmeas.stronglyMeasurable.aestronglyMeasurable
    (Filter.Eventually.of_forall hbound)
  have χsnorm : ∀ᵐ ω ∂P, ‖s ω‖ ≤ cM := by
    simpa only [Real.norm_eq_abs] using Filter.Eventually.of_forall hbound
  have χprod : Integrable (fun ω => sourceUncentered P {coord} ω * s ω) P :=
    (sourceUncentered_integrable_mean {source_args}).1.mul_bdd
      hmeas.stronglyMeasurable.aestronglyMeasurable χsnorm
  have χcenter : (∫ ω, sourceGradient P {coord} ω * s ω ∂P) =
      ∫ ω, sourceUncentered P {coord} ω * s ω ∂P := by
    calc
      _ = ∫ ω, sourceUncentered P {coord} ω * s ω - psiFun P {coord} * s ω ∂P :=
        integral_congr_ae (Filter.Eventually.of_forall fun ω => by
          dsimp only [sourceGradient]; ring)
      _ = _ := by
        rw [integral_sub χprod (χsi.const_mul _), integral_const_mul, hzero]
        ring
  have χrate : (∫ ω, sourceUncentered P {coord} ω * s ω ∂P) =
      ∫ ω, hRepr P {coord} ω * s ω ∂P := by
    rw [← χcenter]
    apply integral_congr_ae
    filter_upwards [hRepr_ae_source {source_args}] with ω χeq
    rw [χeq]
  rwa [χrate] at χsource

/-- Three clauses: the candidate's EIF clause; the derivative of the declared
target along each bounded-score affine path; and — in StatLean's own
vocabulary — pathwise differentiability of the target RELATIVE TO THE
BOUNDED-SCORE AFFINE PATHS `dP_t = (1 + t·g) dP`
(`AutoEIF.BoundedScorePath.boundedScoreCone P`) with the candidate as the
efficient influence function of that derivative. Not a statement about every
QMD path. -/
theorem autoeif_certificate {signature} :
    Pathwise.IsEfficientInfluenceFunction P {top}
      (deriv {args} {top}) (candidate {args}).toL2ZeroMean ∧
    (∀ (g : ↥{top}) (s : Ω → ℝ)
      (hrep : (((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P) : Ω → ℝ) =ᵐ[P] s)
      (cM : ℝ) (hpositive : 0 < cM) (hbound : ∀ ω, |s ω| ≤ cM)
      (hmeas : Measurable s) (hintegrable : Integrable s P)
      (hzero : ∫ ω, s ω ∂P = 0),
      AutoEIF.PsiDeriv.affinePath P s 0 = P ∧ 0 < 1 / cM ∧
      (∀ t : ℝ, |t| < 1 / cM →
        IsProbabilityMeasure (AutoEIF.PsiDeriv.affinePath P s t) ∧
        Measure.AbsolutelyContinuous (AutoEIF.PsiDeriv.affinePath P s t) P) ∧
      HasDerivAt (fun t => psiFun (AutoEIF.PsiDeriv.affinePath P s t) {coord})
        (deriv {args} {top} g) 0) ∧
    ({final_prop}) := by
  refine ⟨eif_clause {args}, AutoEIF.BoundedScorePath.and_of_imp ?_ ?_⟩
  · intro g s hrep cM hpositive hbound hmeas hintegrable hzero
    refine ⟨AutoEIF.PsiDeriv.affinePath_zero P s, one_div_pos.mpr hpositive, ?_, ?_⟩
    · intro t ht
      refine ⟨AutoEIF.PsiDeriv.affinePath_isProbabilityMeasure
        hmeas hintegrable hzero hpositive hbound ht, ?_⟩
      exact withDensity_absolutelyContinuous P _
    · rw [deriv_apply_eq_integral {args} g hrep]
      exact psiFun_derivative_is_hRepr_inner {args} s cM hpositive hbound hmeas hzero
  · intro hsecond
{final_proof}

#print axioms autoeif_certificate
end AutoEIF.Generated
'''
    if composed:
        primitives, bridge = _composed_source_blocks(bindings, candidate, derivative,
                                                     core_only=core_only)
        # One common candidate/EIF/headline template. Substitute only the
        # source calculus sections; the single-leaf template bytes are unchanged.
        start = source.index("\nnoncomputable def sourceIndicator (")
        end = source.index("\ntheorem candidate_raw_ae_hRepr ", start)
        source = source[:start] + "\n" + primitives + "\n" + source[end:]
        start = source.index("\ntheorem psiFun_derivative_is_hRepr_inner ")
        end = source.index("\n/-- Three clauses: the candidate's EIF clause", start)
        source = source[:start] + "\n" + bridge + "\n" + source[end:]
    if core_only:
        # Keep the shared certificate text through `eif_clause`; drop the
        # source-path derivative theorems and the conjoined stronger headline.
        start = source.index("\ntheorem deriv_apply_eq_integral ")
        end = source.index("#print axioms autoeif_certificate")
        source = (source[:start] + "\n#print axioms eif_clause"
                  + source[end + len("#print axioms autoeif_certificate"):])
    assumptions: tuple[str, ...] = (
        NONPARAMETRIC_MODEL_ASSUMPTION,
        "The original indicator and conditioning coordinates are measurable. Only the "
        "selected outcome 1{R=1}*Y is required to be integrable; Y need not be bounded.",
        "Uniform conditional overlap is an explicit hypothesis: E_P[1{R=1}|σ(Z)] ≥ ε > 0 "
        "almost everywhere. It is not inferred from pointwise positivity.",
        "The compiled derivative is assumed in L²(P). Its identity with the target's "
        "gradient and the candidate's centering and equality are proved, not hypotheses.",
        "The source derivative concerns bounded measurable mean-zero affine probability "
        "paths, with local domination and P_0=P; not all QMD paths or MAR identification.",
        "The fixed discrete-event source is the ratio of two current-law conditional "
        "moments with a moving outer law. No common pathwise null set is asserted.",
    )
    return _selected_artifact_result(source, assumptions, binary, composed, actual_candidate, contract,
                                     recorder, core_only=core_only)


def _composed_source_blocks(bindings: SelectedBindings, candidate: IRNode,
                            derivative: IRNode, *, core_only: bool = False) -> tuple[str, str]:
    """Parameterize the existing source bridge by checked selected leaves.

    The only source syntax is the original TargetProgram. Its scalar calculus
    is functional_codegen._expression_jet; actual IR is used only in separately
    proved equality/centering obligations, never to construct the source.
    """
    from .functional_codegen import _expression_jet, _ExpressionJet

    source = bindings.source
    assert isinstance(source, SelectedProgram)
    base, regularity, source_args, signature, args = selected_program_domain(bindings, candidate, derivative)
    domain = base + regularity
    coord = lean_names(sorted(source.observation))
    definitions = dict(source.program.definitions)
    leaf_index = {node: i for i, (node, _) in enumerate(source.leaves)}
    values = [f"(leafValue_{i} P {coord})" for i in range(len(source.leaves))]
    names = [f"leafValue_{i}" for i in range(len(source.leaves))]
    unfold = ["sourceGradient", "sourceUncentered", "sourceCenter", "psiFun"]
    blocks = []
    for i, (_, leaf) in enumerate(source.leaves):
        event = render_selected_ir(bindings, leaf.event)
        numerator = render_selected_ir(bindings, leaf.numerator)
        denominator = render_selected_ir(bindings, leaf.propensity)
        outcome, leaf_indicator = lean_name(leaf.outcome), lean_name(leaf.indicator)
        uncentered = (f"{event} * {outcome} ω / {denominator}"
                      f" - {event} * {numerator} / ({denominator}) ^ 2 + {numerator} / {denominator}")
        indicator = f"leafIndicator_{i} {coord}"
        helper = (f"hZ_{i}.comap_le P ({indicator}) {outcome}"
                  f" (leafIndicator_{i}_measurable {coord} hR_{i})"
                  f" (leafIndicator_{i}_bounds {coord}) hIg_{i} hε_{i} hD_{i}")
        unfold += [f"leafU_{i}", f"leafG_{i}", f"leafValue_{i}", f"leafIndicator_{i}"]
        blocks.append(f'''
noncomputable def leafValue_{i} (Q : Measure Ω) ({coord} : Ω → ℝ) : ℝ :=
  {selected_source_term(leaf, "Q")}
noncomputable def leafIndicator_{i} ({coord} : Ω → ℝ) : Ω → ℝ := fun ω => {event}
theorem leafIndicator_{i}_measurable ({coord} : Ω → ℝ) (hR : Measurable {leaf_indicator}) :
    Measurable (leafIndicator_{i} {coord}) := by
  exact Measurable.ite (measurableSet_eq_fun hR measurable_const) measurable_const measurable_const
theorem leafIndicator_{i}_bounds ({coord} : Ω → ℝ) :
    ∀ ω, 0 ≤ leafIndicator_{i} {coord} ω ∧ leafIndicator_{i} {coord} ω ≤ 1 := by
  intro ω
  dsimp only [leafIndicator_{i}]
  split_ifs <;> norm_num
noncomputable def leafU_{i} {base} : Ω → ℝ := fun ω => {uncentered}
noncomputable def leafG_{i} {base} : Ω → ℝ :=
  fun ω => leafU_{i} P {coord} ω - leafValue_{i} P {coord}
theorem leafU_{i}_mean {domain} :
    Integrable (leafU_{i} P {coord}) P ∧
      (∫ ω, leafU_{i} P {coord} ω ∂P) = leafValue_{i} P {coord} := by
  simpa only [leafU_{i}, leafValue_{i}, leafIndicator_{i}] using
    (AutoEIF.SelectedMeanRepresenter.selectedMean_representer_integrable_mean {helper})
theorem leafG_{i}_integrable {domain} : Integrable (leafG_{i} P {coord}) P := by
  exact (leafU_{i}_mean {source_args}).1.sub (integrable_const _)
theorem leafG_{i}_mean {domain} : (∫ ω, leafG_{i} P {coord} ω ∂P) = 0 := by
  simp only [leafG_{i}]
  rw [integral_sub (leafU_{i}_mean {source_args}).1 (integrable_const _),
    (leafU_{i}_mean {source_args}).2]
  simp
''')
        if core_only:
            continue
        blocks.append(f'''
theorem leafG_{i}_path {domain}
    (s : Ω → ℝ) (cM : ℝ) (hpositive : 0 < cM)
    (hbound : ∀ ω, |s ω| ≤ cM) (hmeas : Measurable s) (hzero : ∫ ω, s ω ∂P = 0) :
    HasDerivAt (fun t => leafValue_{i} (AutoEIF.PsiDeriv.affinePath P s t) {coord})
      (∫ ω, leafG_{i} P {coord} ω * s ω ∂P) 0 := by
  have hp := AutoEIF.SelectedMeanPath.hasDerivAt_selectedMean_affine
    hZ_{i}.comap_le P ({indicator}) {outcome} s
    (leafIndicator_{i}_measurable {coord} hR_{i}) (leafIndicator_{i}_bounds {coord})
    hIg_{i} hε_{i} hpositive hD_{i} hmeas hbound hzero
  have hs := AutoEIF.SelectedMeanRepresenter.selectedMean_rate_eq_score
    hZ_{i}.comap_le P ({indicator}) {outcome} s
    (leafIndicator_{i}_measurable {coord} hR_{i}) (leafIndicator_{i}_bounds {coord})
    hIg_{i} hε_{i} hpositive hD_{i} hmeas hbound
  dsimp only at hp hs
  rw [hs] at hp
  have hu : HasDerivAt
      (fun t => leafValue_{i} (AutoEIF.PsiDeriv.affinePath P s t) {coord})
      (∫ ω, leafU_{i} P {coord} ω * s ω ∂P) 0 := by
    simpa only [leafValue_{i}, leafU_{i}, leafIndicator_{i},
      AutoEIF.PsiDeriv.affinePath, AutoEIF.CondExpPath.affinePath] using hp
  have hsi : Integrable s P := AutoEIF.CondExpPath.integrable_of_bounded
    (μ := P) hmeas.stronglyMeasurable.aestronglyMeasurable
    (Filter.Eventually.of_forall hbound)
  have hsnorm : ∀ᵐ ω ∂P, ‖s ω‖ ≤ cM := by
    simpa only [Real.norm_eq_abs] using Filter.Eventually.of_forall hbound
  have hup : Integrable (fun ω => leafU_{i} P {coord} ω * s ω) P :=
    (leafU_{i}_mean {source_args}).1.mul_bdd hmeas.stronglyMeasurable.aestronglyMeasurable hsnorm
  have hc : (∫ ω, leafG_{i} P {coord} ω * s ω ∂P) =
      ∫ ω, leafU_{i} P {coord} ω * s ω ∂P := by
    calc
      _ = ∫ ω, leafU_{i} P {coord} ω * s ω - leafValue_{i} P {coord} * s ω ∂P :=
        integral_congr_ae (Filter.Eventually.of_forall fun ω => by dsimp only [leafG_{i}]; ring)
      _ = _ := by
        rw [integral_sub hup (hsi.const_mul _), integral_const_mul, hzero]
        ring
  rwa [← hc] at hu
''')

    def jet(kind: str, node=None):
        node = source.program.body if node is None else node
        rates = {
            "G": [f"(leafG_{i} P {coord} ω)" for i in range(len(values))],
            "U": [f"(leafU_{i} P {coord} ω)" for i in range(len(values))],
            "V": values,
            "rate": [f"(∫ ω, leafG_{i} P {coord} ω * s ω ∂P)" for i in range(len(values))],
        }[kind]
        leaves = {leaf: _ExpressionJet(values[i], rates[i], f"dleaf_{i}")
                  for leaf, i in leaf_index.items()}
        return _expression_jet(node, definitions, {}, [], leaves)

    def linear_proof(kind: str):
        """L1 and mean of the source jet, by the same original scalar tree."""
        haves: list[str] = []
        memo: dict[Node, tuple[str, str, str, str]] = {}
        def visit(node):
            if node.op == "ref":
                return visit(definitions[node.name])
            if node in memo:
                return memo[node]
            j = jet(kind, node)
            mean = jet("V", node).rate if kind == "U" else "0"
            if node in leaf_index:
                i = leaf_index[node]
                ip = (f"(leafU_{i}_mean {source_args}).1" if kind == "U"
                      else f"(leafG_{i}_integrable {source_args})")
                mp = (f"(leafU_{i}_mean {source_args}).2" if kind == "U"
                      else f"(leafG_{i}_mean {source_args})")
            elif node.op == "const":
                ip, mp = "(integrable_const (0 : ℝ))", "by simp"
            else:
                children = [visit(child) for child in node.args]
                acc = children[0]
                # Sequential arithmetic uses exactly _expression_jet's fold.
                for index, child in enumerate(children[1:], 1):
                    a, ia, ma, va = acc
                    b, ib, mb, vb = child
                    if node.op in {"add", "sub"}:
                        op = "add" if node.op == "add" else "sub"
                        ip = f"({ia}).{op} ({ib})"
                        proof = (f"by\n    rw [integral_{op} ({ia}) ({ib})]\n"
                                 f"    simp only [{ma}, {mb}] <;> ring")
                    else:
                        ip = f"(({ia}).mul_const ({vb})).add (({ib}).const_mul ({va}))"
                        proof = (f"by\n    rw [integral_add (({ia}).mul_const ({vb})) (({ib}).const_mul ({va}))]\n"
                                 f"    simp only [integral_mul_const, integral_const_mul, {ma}, {mb}] <;> ring")
                    # A prefix of a variadic operation is already valid Node syntax.
                    from ..target import Node
                    prefix = Node(node.op, tuple(node.args[:index + 1]))
                    pj = jet(kind, prefix)
                    pm = jet("V", prefix).rate if kind == "U" else "0"
                    k = len(haves)
                    hn, hm = f"hi_{kind}_{k}", f"hm_{kind}_{k}"
                    haves.append(f"  have {hn} : Integrable (fun ω => {pj.rate}) P := {ip}\n"
                                  f"  have {hm} : (∫ ω, {pj.rate} ∂P) = {pm} := {proof}")
                    acc = pj.rate, hn, hm, pj.value
                memo[node] = acc
                return acc
            k = len(haves)
            hn, hm = f"hi_{kind}_{k}", f"hm_{kind}_{k}"
            haves.append(f"  have {hn} : Integrable (fun ω => {j.rate}) P := {ip}\n"
                          f"  have {hm} : (∫ ω, {j.rate} ∂P) = {mean} := {mp}")
            memo[node] = j.rate, hn, hm, j.value
            return memo[node]
        result = visit(source.program.body)
        return "\n".join(haves), result

    gu, ru = linear_proof("U")
    gg, rg = linear_proof("G")
    blocks.append(f'''
noncomputable def sourceUncentered {base} : Ω → ℝ := fun ω => {jet("U").rate}
noncomputable def sourceCenter {base} : ℝ := {jet("V").rate}
noncomputable def sourceGradient {base} : Ω → ℝ := fun ω => {jet("G").rate}
theorem sourceUncentered_integrable_mean {domain} :
    Integrable (sourceUncentered P {coord}) P ∧
      (∫ ω, sourceUncentered P {coord} ω ∂P) = sourceCenter P {coord} := by
{gu}
  exact ⟨{ru[1]}, {ru[2]}⟩
theorem sourceGradient_integrable {domain} : Integrable (sourceGradient P {coord}) P := by
{gg}
  exact {rg[1]}
theorem sourceGradient_mean_zero {domain} : (∫ ω, sourceGradient P {coord} ω ∂P) = 0 := by
{gg}
  exact {rg[2]}
''')

    centers, center_rewrites = _composed_centering(bindings, candidate, derivative,
                                                   domain, source_args, coord, unfold)
    blocks.append(centers)
    denominators = [render_selected_ir(bindings, leaf.propensity) for _, leaf in source.leaves]
    def equality(unfold_first):
        text = "  filter_upwards [" + ", ".join(f"hD_{i}" for i in range(len(values))) + "] with ω"
        text += "".join(f" ho_{i}" for i in range(len(values))) + "\n"
        for i, denominator in enumerate(denominators):
            text += f"  have hd_{i} : {denominator} ≠ 0 := ne_of_gt (lt_of_lt_of_le hε_{i} ho_{i})\n"
        if center_rewrites:
            # Rewrite the actual literal centering integrals to their proved leaf
            # values BEFORE unfolding, so both sides unfold to the same atoms.
            if unfold_first:
                text += "  simp only [" + ", ".join(unfold_first) + "]\n"
            text += "  try simp only [" + ", ".join(center_rewrites) + "]\n"
            text += "  simp only [" + ", ".join(unfold) + "]\n"
        else:
            text += "  simp only [" + ", ".join([*unfold_first, *unfold]) + "]\n"
        text += "  try simp only [zpow_neg, zpow_ofNat]\n"
        if selected_requires_binary(bindings, candidate, derivative):
            text += "  rcases hbinary_0 ω with χzero | χone\n"
            text += "  all_goals simp_all only [if_true, if_false, zero_ne_one, one_ne_zero]\n"
        return text + "  all_goals field_simp [" + ", ".join(f"hd_{i}" for i in range(len(values))) + "] <;> ring"
    raw = f"fun ω => {render_selected_ir(bindings, candidate)}"
    blocks.append(f'''
theorem hRepr_ae_source {domain} :
    hRepr P {coord} =ᵐ[P] sourceGradient P {coord} := by
{equality(["hRepr"])}
theorem candidate_raw_ae_source {domain} :
    ({raw}) =ᵐ[P] sourceGradient P {coord} := by
{equality([])}
''')
    if core_only:
        return "\n".join(blocks), ""
    rate = jet("rate")
    dleafs = "\n".join(
        f"  have dleaf_{i} := leafG_{i}_path {source_args} s cM hpositive hbound hmeas hzero"
        for i in range(len(values)))
    # Linearity is used on the source gradient, not a decomposition of candidate.
    rate_haves, rate_final = _composed_score_linearity(source, jet, coord, source_args)
    bridge = f'''
theorem psiFun_derivative_is_hRepr_inner {signature}
    (s : Ω → ℝ) (cM : ℝ) (hpositive : 0 < cM)
    (hbound : ∀ ω, |s ω| ≤ cM) (hmeas : Measurable s)
    (hzero : ∫ ω, s ω ∂P = 0) :
    HasDerivAt (fun t => psiFun (AutoEIF.PsiDeriv.affinePath P s t) {coord})
      (∫ ω, hRepr P {coord} ω * s ω ∂P) 0 := by
{dleafs}
  have hp : HasDerivAt (fun t => psiFun (AutoEIF.PsiDeriv.affinePath P s t) {coord})
      ({rate.rate}) 0 := by
    simp only [psiFun]
    have hd := {rate.proof}
    simpa only [{", ".join(names)}, AutoEIF.PsiDeriv.affinePath_zero] using hd
  have hsnorm : ∀ᵐ ω ∂P, ‖s ω‖ ≤ cM := by
    simpa only [Real.norm_eq_abs] using Filter.Eventually.of_forall hbound
{rate_haves}
  have hr : ({rate.rate}) = ∫ ω, hRepr P {coord} ω * s ω ∂P := by
    rw [{rate_final}]
    apply integral_congr_ae
    filter_upwards [hRepr_ae_source {source_args}] with ω he
    simpa only [sourceGradient] using congrArg (fun v : ℝ => v * s ω) he.symm
  rwa [hr] at hp
'''
    return "\n".join(blocks), bridge


def _selected_artifact_result(source, assumptions, binary, composed, candidate, contract, recorder,
                              *, core_only: bool = False):
    from .routes import GeneratedArtifact

    if binary:
        assumptions += (
            "Binary indicator support R∈{0,1} is additionally assumed solely to reconcile "
            "raw R in the actual compiler IR with the source event 1{R=1}. The selected "
            "source itself does not require this binary-support restriction.",
        )
    if composed:
        assumptions = (
            "The original scalar TargetProgram composes fixed-discrete-event selected means "
            "using constants, references, addition, subtraction and product only.",
            "Each selected leaf has explicit measurability, selected-outcome L1 integrability "
            "and a separate uniform conditional-overlap bound.",
            "The compiled derivative's L2 membership is a separate hypothesis. The compiled "
            "derivative and the candidate are each proved equal to the target's gradient "
            "almost everywhere.",
            "Full nonparametric tangent and bounded measurable mean-zero affine probability "
            "paths only; no causal identification, no claim for an arbitrary fixed reference "
            "law, and no claim about every QMD path.",
        ) + (("Binary support is explicit solely where actual raw indicator IR requires it.",)
             if binary else ())
    if core_only:
        return _selected_core_artifact(source, assumptions, candidate, contract, recorder)
    return GeneratedArtifact(
        route=_ROUTE, source=source, theorem_name="AutoEIF.Generated.autoeif_certificate",
        module_name="AutoEIFCertificate", assumptions=assumptions,
        candidate_sha=candidate_hash(candidate), expected_type=contract.expected_type,
        candidate_binding=contract.bindings, statement_names=contract.statement_names,
        prelude_pins=pin_source(source, recorder),
        scope=ProofScope(
            candidate_representation="PROVED", tangent_connection="STRUCTURAL",
            candidate_membership="PROVED",
            functional_derivative_lean="PROVED_BOUNDED_SCORE_PATH_CLASS",
            notes=("The headline ends in StatLean's own vocabulary: the declared target "
                   "is pathwise differentiable at P relative to the bounded-score "
                   "affine paths dP_t = (1 + t g) dP, whose scores are dense in L2_0(P), "
                   "and the candidate is the efficient influence function of that pathwise "
                   "derivative. Not covered: other paths with the same score, "
                   "unbounded-score paths, general QMD paths, restricted models.",
                   "Hypotheses of that theorem, stronger than plain positivity: for each "
                   "selected arm, UNIFORM overlap E_P[1{arm} | Z] >= eps > 0 almost surely "
                   "for some eps (not merely > 0); measurable indicator and conditioning "
                   "coordinates; the selected outcome 1{arm}*Y is P-integrable; the "
                   "retained derivative is in L2(P). The target is the observed-data "
                   "functional; identification is not part of the theorem.",
                   "The proof connects the declared target (a conditional mean of the "
                   "selected arm) to the compiled derivative and the candidate shown in "
                   "this report, each rendered separately, by L1 calculus for conditional "
                   "ratios and an explicit L2-membership proof. Like every certificate, it "
                   "is accepted only if its headline type, its four binding equations "
                   "(target, derivative map, compiled derivative and candidate), its "
                   "prelude references and its axiom audit check.",),
        ),
    )


def _selected_core_artifact(source, assumptions, candidate, contract, recorder):
    """The core certificate's metadata: no source-path derivative is claimed."""
    from .routes import GeneratedArtifact

    assumptions = tuple(a for a in assumptions if "affine probability" not in a
                        and "source derivative concerns" not in a) + (
        "Core claim only: the candidate is the EIF, on the full nonparametric tangent, "
        "of the derivative represented by the separately retained compiled derivative "
        "(compiled Ψ → DΨ). No Lean proof that this is the derivative of Ψ is claimed.",
    )
    return GeneratedArtifact(
        route=_CORE_ROUTE, source=source, theorem_name="AutoEIF.Generated.eif_clause",
        module_name="AutoEIFCertificate", assumptions=assumptions,
        candidate_sha=candidate_hash(candidate), expected_type=contract.expected_type,
        candidate_binding=contract.bindings, statement_names=contract.statement_names,
        prelude_pins=pin_source(source, recorder),
        scope=ProofScope(
            candidate_representation="PROVED", tangent_connection="STRUCTURAL",
            candidate_membership="PROVED", functional_derivative_lean="NONE",
            notes=("Core certificate relative to the retained compiled derivative: Lean "
                   "proves the actual (normalized) candidate and retained derivative equal "
                   "the selected source gradient a.e., its centering by source "
                   "conditional-expectation calculus, and EIF membership. Like every "
                   "certificate, it is accepted only if its headline type, its three binding "
                   "equations (candidate, derivative map and compiled derivative), its "
                   "prelude references and its axiom audit check.",),
        ),
    )


def _composed_score_linearity(source, jet, coord, source_args):
    """Prove the source jet's score action, retaining all L1 side conditions."""
    from ..target import Node

    definitions = dict(source.program.definitions)
    leaves = {node: i for i, (node, _) in enumerate(source.leaves)}
    haves, memo = [], {}

    def emit(node):
        if node.op == "ref":
            return emit(definitions[node.name])
        if node in memo:
            return memo[node]
        gj, rj = jet("G", node), jet("rate", node)
        if node in leaves:
            ip = f"(leafG_{leaves[node]}_integrable {source_args})"
            proof = "by rfl"
        elif node.op == "const":
            ip, proof = "(integrable_const (0 : ℝ))", "by simp"
        else:
            children = [emit(child) for child in node.args]
            acc = children[0]
            for i, child in enumerate(children[1:], 1):
                ga, va, ia, sa, ha = acc
                gb, vb, ib, sb, hb = child
                prefix = Node(node.op, tuple(node.args[:i + 1]))
                pg, pr = jet("G", prefix), jet("rate", prefix)
                if node.op in {"add", "sub"}:
                    operation = "add" if node.op == "add" else "sub"
                    symbol = "+" if node.op == "add" else "-"
                    ip = f"({ia}).{operation} ({ib})"
                    step = (f"    _ = (∫ ω, ({ga}) * s ω ∂P) {symbol} "
                            f"(∫ ω, ({gb}) * s ω ∂P) := by simp only [{ha}, {hb}]\n"
                            f"    _ = ∫ ω, ({ga}) * s ω {symbol} ({gb}) * s ω ∂P :=\n"
                            f"      (integral_{operation} ({sa}) ({sb})).symm")
                else:
                    ip = f"(({ia}).mul_const ({vb})).add (({ib}).const_mul ({va}))"
                    step = (f"    _ = (∫ ω, ({ga}) * s ω ∂P) * ({vb}) + "
                            f"({va}) * (∫ ω, ({gb}) * s ω ∂P) := by simp only [{ha}, {hb}]\n"
                            f"    _ = ∫ ω, (({ga}) * s ω) * ({vb}) + ({va}) * (({gb}) * s ω) ∂P := by\n"
                            f"      rw [integral_add (({sa}).mul_const ({vb})) (({sb}).const_mul ({va})),\n"
                            "        integral_mul_const, integral_const_mul]")
                proof = ("by\n  calc\n" + step
                         + f"\n    _ = ∫ ω, ({pg.rate}) * s ω ∂P :=\n"
                         "      integral_congr_ae (Filter.Eventually.of_forall fun ω => by ring)")
                acc = remember(pg, pr, ip, proof)
            memo[node] = acc
            return acc
        result = remember(gj, rj, ip, proof)
        memo[node] = result
        return result

    def remember(gj, rj, integrable, proof):
        i = len(haves)
        hi, hs, hr = f"hgi_{i}", f"hgsi_{i}", f"hgr_{i}"
        proof = proof.replace("\n", "\n  ")
        haves.append(
            f"  have {hi} : Integrable (fun ω => {gj.rate}) P := {integrable}\n"
            f"  have {hs} : Integrable (fun ω => ({gj.rate}) * s ω) P :=\n"
            f"    {hi}.mul_bdd hmeas.stronglyMeasurable.aestronglyMeasurable hsnorm\n"
            f"  have {hr} : ({rj.rate}) = ∫ ω, ({gj.rate}) * s ω ∂P := {proof}")
        return gj.rate, gj.value, hi, hs, hr

    result = emit(source.program.body)
    return "\n".join(haves), result[4]


def _composed_centering(bindings, candidate, derivative, domain, source_args, coord, unfold):
    """Optional normal-form proposal; every chosen reconciliation is proved.

    SymPy only selects among source-derived L1/mean lemmas. It never supplies
    an oracle value or bypasses the pointwise and integral Lean obligations.
    """
    from ..ir import Add, Const, Mul, Nuisance, Obs, Pow, ScalarParam
    from .selected_target_codegen import _alias

    source = bindings.source
    definitions = dict(source.program.definitions)
    leaf_index = {node: i for i, (node, _) in enumerate(source.leaves)}
    leaves = [leaf for _, leaf in source.leaves]
    v = sp.symbols(f"v0:{len(leaves)}")
    e = sp.symbols(f"e0:{len(leaves)}")
    n = sp.symbols(f"n0:{len(leaves)}")
    p = sp.symbols(f"p0:{len(leaves)}")
    observations = {name: sp.Symbol("o_" + name) for name in source.observation}

    def polynomial(node):
        if node.op == "ref":
            return polynomial(definitions[node.name])
        if node in leaf_index:
            return v[leaf_index[node]]
        if node.op == "const":
            return sp.Rational(node.value.numerator, node.value.denominator)
        args = [polynomial(child) for child in node.args]
        if node.op == "add":
            return sp.Add(*args)
        if node.op == "sub":
            return args[0] - args[1]
        return sp.Mul(*args)

    poly = polynomial(source.program.body)
    center_values = {}

    def symbolic(node):
        if isinstance(node, Const):
            return sp.Rational(node.value.numerator, node.value.denominator)
        if isinstance(node, Obs):
            return observations[node.name]
        if isinstance(node, ScalarParam):
            for i, leaf in enumerate(leaves):
                if node.name == leaf.scalar:
                    return v[i]
            if node.name == source.scalar:
                return poly
        if isinstance(node, Nuisance):
            return symbolic(_alias(bindings, node).definition)
        for i, leaf in enumerate(leaves):
            if node == leaf.event:
                return e[i]
            if node == leaf.propensity:
                return p[i]
            if node == leaf.numerator:
                return n[i]
            if node == leaf.regression or node == leaf.target:
                return n[i] / p[i] if node == leaf.regression else v[i]
        if isinstance(node, Expectation) and node.serialize() in center_values:
            return center_values[node.serialize()]
        if isinstance(node, Add):
            return sp.Add(*(symbolic(child) for child in node.args))
        if isinstance(node, Mul):
            return sp.Mul(*(symbolic(child) for child in node.args))
        if isinstance(node, Pow):
            return symbolic(node.base) ** node.exp
        raise SelectedSourceUnsupported(f"cannot propose selected centering for {type(node).__name__}")

    ui = [e[i] * observations[leaf.outcome] / p[i] - e[i] * n[i] / p[i]**2 + n[i] / p[i]
          for i, leaf in enumerate(leaves)]
    gi = [body - v[i] for i, body in enumerate(ui)]
    options = []
    for i, leaf in enumerate(leaves):
        options += [
            (n[i] / p[i], render_selected_ir(bindings, leaf.regression),
             f"(leafValue_{i} P {coord})", v[i], "rfl"),
            (ui[i], f"(leafU_{i} P {coord} ω)", f"(leafValue_{i} P {coord})",
             v[i], f"(leafU_{i}_mean {source_args}).2"),
            (gi[i], f"(leafG_{i} P {coord} ω)", "(0 : ℝ)",
             sp.Integer(0), f"(leafG_{i}_mean {source_args})"),
        ]
    options += [
        (sum((sp.diff(poly, v[i]) * ui[i] for i in range(len(leaves))), sp.Integer(0)),
         f"(sourceUncentered P {coord} ω)", f"(sourceCenter P {coord})",
         sum((sp.diff(poly, v[i]) * v[i] for i in range(len(leaves))), sp.Integer(0)),
         f"(sourceUncentered_integrable_mean {source_args}).2"),
        (sum((sp.diff(poly, v[i]) * gi[i] for i in range(len(leaves))), sp.Integer(0)),
         f"(sourceGradient P {coord} ω)", "(0 : ℝ)", sp.Integer(0),
         f"(sourceGradient_mean_zero {source_args})"),
    ]
    proofs, rewrites = [], []
    denominators = [render_selected_ir(bindings, leaf.propensity) for leaf in leaves]
    for index, node in enumerate(_centering_integrals(candidate, derivative)):
        body = symbolic(node.body)
        found = next((option for option in options if _cancels_to_zero(body, option[0])), None)
        if found is None:
            raise SelectedSourceUnsupported("actual centering integral lacks a source-derived L1 reconciliation")
        _, target, value, meaning, mean_proof = found
        center_values[node.serialize()] = meaning
        name = f"source_center_{index}"
        literal = render_selected_ir(bindings, node)
        rendered_body = render_selected_ir(bindings, node.body)
        algebra = "    filter_upwards [" + ", ".join(f"hD_{i}" for i in range(len(leaves))) + "] with ω"
        algebra += "".join(f" ho_{i}" for i in range(len(leaves))) + "\n"
        for i, denominator in enumerate(denominators):
            algebra += f"    have hd_{i} : {denominator} ≠ 0 := ne_of_gt (lt_of_lt_of_le hε_{i} ho_{i})\n"
        algebra += "    try simp only [" + ", ".join(unfold) + "]\n"
        if rewrites:
            algebra += "    try simp only [" + ", ".join(rewrites) + "]\n"
        algebra += "    try simp only [zpow_neg, zpow_ofNat]\n"
        algebra += "    field_simp [" + ", ".join(f"hd_{i}" for i in range(len(leaves))) + "] <;> ring"
        finish = (f"  exact (integral_congr_ae hb).trans ({mean_proof})"
                  if mean_proof != "rfl" else "  exact integral_congr_ae hb")
        proofs.append(f'''
theorem {name} {domain} : {literal} = {value} := by
  have hb : (fun ω => {rendered_body}) =ᵐ[P] (fun ω => {target}) := by
{algebra}
{finish}
''')
        rewrites.append(f"{name} {source_args}")
    return "\n".join(proofs), tuple(rewrites)


def _cancels_to_zero(body: "sp.Expr", option: "sp.Expr") -> bool:
    """``cancel(body - option) == 0`` under the bounded-symbolic time/size limit (a candidate-sized
    body can make an unbounded ``cancel`` run for hours): past the bound the route refuses
    by name instead."""
    try:
        return bool(run_bounded(
            lambda: sp.cancel(body - option) == 0, size=ops((body, option)),
            what="selected centering-integral reconciliation",
            timeout_code="SELECTED_CENTERING_COMPARISON_TIMEOUT",
            size_code="SELECTED_CENTERING_COMPARISON_TOO_LARGE"))
    except SymbolicBoundExceeded as exc:
        raise RouteRefusal(str(exc), code=exc.code, summary=exc.summary) from exc
