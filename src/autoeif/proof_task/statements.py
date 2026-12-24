"""Statement generators for the four typed kinds the target-derivative proof task covers.

Each generator turns (the typed spec, AutoEIF's own default certificate) into
the frozen ``Statement.lean``, from a fixed, published template per kind
(incremental propensity, single-time modified treatment policy, quantile,
factorized model with a known mechanism). The test suite pins the sha256 of the
output on one example spec per kind (after removal of the system-generated
bridge blocks, see :func:`strip_bridge`).

What is mechanical here: the default certificate is pasted verbatim apart from
its ``import`` lines, which the file states once at the top, the preludes are pasted through
``prelude_pin.inline_prelude`` (so they are pinned outside the artifact like in
every other route), and every binder string comes from the kind's own codegen
module. What is a hand-written template, written for the instance it is stated
for: ``psiFun`` (Ψ as a functional of the measure, with the nuisances recomputed
under it), the statement of the target-derivative theorem(s), the joined theorem
and the type witness. Instances a template does not cover are refused.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from fractions import Fraction
from importlib.resources import files

from ..formal.prelude_pin import inline_prelude
from ..spec import ProblemSpec
from .model import SCOPE_IN_MODEL, SCOPE_NONPARAMETRIC, FrozenStatement, TaskRefusal, sha256

KINDS = ("incremental_propensity_mean", "modified_treatment_policy_mean",
         "quantile_threshold", "factorized_known_mechanism_mean")


@dataclass(frozen=True)
class DefaultCertificate:
    """AutoEIF's own default certificate for the spec, as the pipeline emitted it."""

    #: The certificate file exactly as the runner writes it (source + typed witness).
    text: str
    route: str
    candidate_sha: str


def _template(name: str) -> str:
    return files("autoeif.proof_task").joinpath("templates").joinpath(name).read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# classification
# ---------------------------------------------------------------------------
def classify(spec: ProblemSpec) -> str:
    """The kind of ``spec`` among the four covered ones, or a refusal with the reason."""
    kind = spec.estimand.kind
    if kind == "incremental_propensity_mean":
        return kind
    if kind == "modified_treatment_policy_mean":
        return kind
    if kind == "estimating_equation":
        return "quantile_threshold"
    if kind == "mean" and spec.model.kind == "factorized":
        return "factorized_known_mechanism_mean"
    raise TaskRefusal(
        f"estimand kind {kind!r} on a {spec.model.kind!r} model has no target-derivative statement "
        "template. The covered typed kinds are: incremental propensity mean, single-time modified "
        "treatment policy mean, the threshold (quantile) estimating-equation root, and the mean "
        "under a factorized model with a known mechanism.")


def _check_names(spec: ProblemSpec, reserved: set) -> None:
    clash = reserved & set(spec.model.observation)
    if clash:
        raise TaskRefusal(
            f"observation coordinate(s) {sorted(clash)} collide with a binder name used by the "
            "statement template; alpha-renaming is not implemented, so no statement is generated")


# ---------------------------------------------------------------------------
# The bounded-score bridge (the three nonparametric kinds)
# ---------------------------------------------------------------------------
#: Everything the bridge adds is delimited by these two lines (it is inserted twice: the
#: imports and the prelude before the default certificate, the bridged theorem after the
#: frozen suffix). Deleting every such block gives back the statement template's text
#: byte for byte; `strip_bridge` does exactly that and the test suite checks it.
BRIDGE_BEGIN = ("-- ===== BEGIN BOUNDED-SCORE BRIDGE (system-generated; not part of the "
                "statement template) =====\n")
BRIDGE_END = "-- ===== END BOUNDED-SCORE BRIDGE =====\n"


def strip_bridge(text: str) -> str:
    """``text`` without the system-generated bridge blocks: the statement template's text."""
    out, skipping = [], False
    for ln in text.splitlines(keepends=True):
        if ln == BRIDGE_BEGIN:
            skipping = True
        if not skipping:
            out.append(ln)
        if ln == BRIDGE_END:
            skipping = False
    return "".join(out)


def bridge_head() -> str:
    """The bridge's imports and prelude (``lean/proofs/BoundedScorePath.lean``, pinned)."""
    from ..formal import bounded_path_codegen as B

    prelude = B.bridge_prelude()
    return (BRIDGE_BEGIN + "".join(f"import {m}\n" for m in B.IMPORTS)
            + "open MeasureTheory\nopen AsymptoticStatistics.Core\n"
              "open AsymptoticStatistics.Core.Hilbert\nopen scoped ENNReal\n"
            + prelude + ("" if prelude.endswith("\n") else "\n") + BRIDGE_END)


_BRIDGE_TAIL = '''
@BEGIN@
namespace AutoEIF.Generated

/-- **The bridged headline (system-generated).** From the joined theorem above, by
`AutoEIF.BoundedScorePath.isEIF_relative_to_boundedScorePaths` (`lean/proofs/BoundedScorePath.lean`):
the declared Ψ is pathwise differentiable at `P` RELATIVE TO THE BOUNDED-SCORE AFFINE PATHS
`dP_t = (1 + t g) dP` (StatLean's `NondominatedPathwiseDifferentiableAt` on `boundedScoreCone P`,
van der Vaart 25.3 with the submodels of Example 25.16), the scores of that class are dense in
`L²₀(P)`, and the candidate is the efficient influence function of that pathwise derivative.
No proof content of its own; not about other paths with the same score, unbounded-score paths or
general QMD paths. -/
theorem autoeif_certificate_bounded_score {Ω : Type*} @BINDERS@ :
    @CLAUSE@ := by
  have hj := @JOINED@ @ARGS@
  exact @PROOF@

#print axioms autoeif_certificate_bounded_score

end AutoEIF.Generated

/-- Type witness of the bridged headline (elaborated by the audit OUTSIDE the file as well). -/
theorem AutoEIF.Generated.autoeif_certificate_bounded_score_binds_declared_statement :
    @EXPECTED@ :=
  @AutoEIF.Generated.autoeif_certificate_bounded_score

#print axioms AutoEIF.Generated.autoeif_certificate_bounded_score_binds_declared_statement
@END@'''


def bridge_tail(*, binders: str, psi_fn: str, qualified_psi: str, deriv: str, cand: str, args: str,
                root: tuple = (), joined: str = "autoeif_certificate_joined") -> tuple:
    """``(tail_text, expected_type)`` of the bridged theorem for one kind.

    ``psi_fn`` is Ψ as a Lean function of the measure inside ``AutoEIF.Generated``;
    ``qualified_psi`` the same with ``AutoEIF.Generated.`` in front of every generated name
    (for the witness and the external declared type). ``root = (inside, outside)`` is set when
    the joined theorem is ``IsEIF ∧ <root> ∧ ∀ ...`` (the quantile's ``psiFun P Y = q``): the
    bridged theorem then keeps that conjunct in front.
    """
    from ..formal.bounded_path_contract import bounded_path_clause

    clause_in = bounded_path_clause(psi_fn, deriv, cand)
    clause_out = bounded_path_clause(qualified_psi, deriv, cand)
    score = "cM hpositive hbound hmeas hintegrable hzero"
    bridge = ("AutoEIF.BoundedScorePath.isEIF_relative_to_boundedScorePaths P\n"
              f"    ({psi_fn}) ({deriv}) ({cand}) hj.1\n"
              f"    (fun g s hrep {score} =>\n")
    if root:
        clause_in = f"{root[0]} ∧\n    " + clause_in
        clause_out = f"{root[1]} ∧\n    " + clause_out
        proof = "⟨hj.2.1, " + bridge + f"      (hj.2.2 g s hrep {score}).2.2.2)⟩"
    else:
        proof = bridge + f"      (hj.2 g s hrep {score}).2.2.2)"
    expected = f"∀ {{Ω : Type*}} {binders},\n    {clause_out}"
    tail = (_BRIDGE_TAIL.lstrip("\n").replace("@BEGIN@", BRIDGE_BEGIN.rstrip("\n"))
            .replace("@END@", BRIDGE_END.rstrip("\n"))
            .replace("@BINDERS@", binders).replace("@CLAUSE@", clause_in)
            .replace("@ARGS@", args).replace("@PROOF@", proof).replace("@JOINED@", joined)
            .replace("@EXPECTED@", expected))
    return tail + "\n", expected


# ---------------------------------------------------------------------------
# incremental_propensity_mean -- incremental propensity score intervention
# ---------------------------------------------------------------------------
_D01_BEGIN = ("  -- BEGIN PROOF (prover-written region starts on the next line; nothing up to and "
              "including this line may change)")
_D01_END = "  -- END PROOF (nothing from this line to the end of the file may change)"

_D01_PROOF_FILES = ("CondExpPath.lean", "CondExpIntegrablePath.lean",
                    "SelectedRatioIntegral.lean", "SelectedMeanPath.lean")

_D01_HEADER_FILE = "d01_header.lean"

_D01_TARGET = r'''
/-! ## TARGET BLOCK (the end-to-end clause; the statement is frozen, the proof is the prover's)

Everything in this block except the proof of `target_derivative` is frozen. -/

namespace AutoEIF.Generated

variable {Ω : Type*}

/-- `π_Q = E_Q[@TRT@ | σ(@COV@)]`: the propensity score RECOMPUTED under `Q`.
`mX` plays `σ(@COV@)`, exactly as in the default certificate's law `IPSILaw`. -/
noncomputable def piUnder (mX : MeasurableSpace Ω) [m₀ : MeasurableSpace Ω]
    (Q : Measure Ω) (@TRT@ : Ω → ℝ) : Ω → ℝ :=
  Q[@TRT@ | mX]

/-- `μ₁_Q = E_Q[@OUT@ | @TRT@ = 1, @COV@]`, recomputed under `Q`, written the way the
target routes write a fixed-event conditional mean: the ratio
`E_Q[@TRT@·@OUT@ | σ(@COV@)] / E_Q[@TRT@ | σ(@COV@)]` (for a binary `@TRT@`, `@TRT@ = 1{@TRT@ = 1}`). -/
noncomputable def mu1Under (mX : MeasurableSpace Ω) [m₀ : MeasurableSpace Ω]
    (Q : Measure Ω) (@TRT@ @OUT@ : Ω → ℝ) : Ω → ℝ :=
  fun ω => (Q[fun ω' => @TRT@ ω' * @OUT@ ω' | mX]) ω / (Q[@TRT@ | mX]) ω

/-- `μ₀_Q = E_Q[@OUT@ | @TRT@ = 0, @COV@]`, recomputed under `Q`:
`E_Q[(1−@TRT@)·@OUT@ | σ(@COV@)] / E_Q[1−@TRT@ | σ(@COV@)]`. -/
noncomputable def mu0Under (mX : MeasurableSpace Ω) [m₀ : MeasurableSpace Ω]
    (Q : Measure Ω) (@TRT@ @OUT@ : Ω → ℝ) : Ω → ℝ :=
  fun ω => (Q[fun ω' => (1 - @TRT@ ω') * @OUT@ ω' | mX]) ω / (Q[fun ω' => 1 - @TRT@ ω' | mX]) ω

/-- **Ψ itself, as a function of the MEASURE.**

`Ψ_δ(Q) = E_Q[(δ π_Q μ₁_Q + (1 − π_Q) μ₀_Q) / (δ π_Q + 1 − π_Q)]`: the default
certificate's own `@NS@.psi` (the mean of its plug-in `plug`), evaluated at `Q`
with all three nuisances recomputed under `Q`. Nothing here mentions the
candidate, the representer `hRepr` or the registered nuisance symbols. -/
noncomputable def psiFun (mX : MeasurableSpace Ω) [m₀ : MeasurableSpace Ω]
    (Q : Measure Ω) (@TRT@ @OUT@ : Ω → ℝ)@DELTASIG@ : ℝ :=
  @NS@.psi Q @DELTA@ (piUnder mX Q @TRT@) (mu1Under mX Q @TRT@ @OUT@) (mu0Under mX Q @TRT@ @OUT@)

/-- `psiFun`, fully unfolded (by `rfl`): the literal integral. Kernel-checked, so
the docstring above cannot drift from the definition. -/
theorem psiFun_source_binding (mX : MeasurableSpace Ω) [m₀ : MeasurableSpace Ω]
    (Q : Measure Ω) (@TRT@ @OUT@ : Ω → ℝ)@DELTASIG@ :
    psiFun mX Q @TRT@ @OUT@@DELTAARG@
      = ∫ ω,
          ((@DELTA@ * (@DELTA@ * (Q[@TRT@ | mX]) ω + 1 - (Q[@TRT@ | mX]) ω)⁻¹ * (Q[@TRT@ | mX]) ω)
              * ((Q[fun ω' => @TRT@ ω' * @OUT@ ω' | mX]) ω / (Q[@TRT@ | mX]) ω)
            + ((@DELTA@ * (Q[@TRT@ | mX]) ω + 1 - (Q[@TRT@ | mX]) ω)⁻¹ * (1 - (Q[@TRT@ | mX]) ω))
              * ((Q[fun ω' => (1 - @TRT@ ω') * @OUT@ ω' | mX]) ω
                  / (Q[fun ω' => 1 - @TRT@ ω' | mX]) ω)) ∂Q := by
  rfl

/-- The two inlined copies of the affine path are the same measure (by `rfl`):
the headline is stated with `AutoEIF.PsiDeriv.affinePath`, the conditional
Bayes lemmas with `AutoEIF.CondExpPath.affinePath`. -/
theorem affinePath_psiDeriv_eq_condExpPath [m₀ : MeasurableSpace Ω] (P : Measure Ω)
    (s : Ω → ℝ) (t : ℝ) :
    AutoEIF.PsiDeriv.affinePath P s t = AutoEIF.CondExpPath.affinePath P s t := by
  rfl

/-- `dψ g` as an integral against `hRepr`, for a pointwise representative `s` of
the tangent vector `g`. (The same lemma the target routes emit.) -/
theorem deriv_apply_eq_integral @AMBIENT@ @FNSIG@
    (hh : MemLp (hRepr @FNS@) 2 P)
    (g : ↥@TOP@) {s : Ω → ℝ}
    (hrep : (((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P) : Ω → ℝ) =ᵐ[P] s) :
    deriv P @FNS@ hh @TOP@ g = ∫ ω, hRepr @FNS@ ω * s ω ∂P := by
  simp only [deriv, ContinuousLinearMap.coe_comp', Function.comp_apply,
    Submodule.coe_subtypeL', Submodule.coe_subtype, innerSL_apply_apply]
  exact AutoEIF.PsiDeriv.inner_toLp_eq_integral hh _ hrep

#print axioms deriv_apply_eq_integral

set_option maxHeartbeats 0 in
/-- **THE THEOREM TO BE PROVED (frozen statement).**

At every law satisfying the default certificate's hypothesis `IPSILaw` (no
positivity of the propensity), for every tangent vector `g` of the full
nonparametric tangent space and every bounded, measurable, mean-zero pointwise
representative `s` of `g`: the affine path `dP_t = (1 + t·s) dP` passes through
`P`, is a probability measure `≪ P` for `|t| < 1/cM`, and `t ↦ Ψ(P_t)` — `psiFun`
above, every nuisance recomputed under `P_t` — has derivative `dψ g` at `0`,
where `dψ = ⟨hRepr, ·⟩` is exactly the functional the default certificate is
about. Same shape as the second clause of the joined headline of the route
`expression_target_derivative_full_tangent`. -/
theorem target_derivative @SIG@ @FNSIG@
    @HYP@ :
    ∀ (g : ↥@TOP@) (s : Ω → ℝ)
      (hrep : (((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P) : Ω → ℝ) =ᵐ[P] s)
      (cM : ℝ) (hpositive : 0 < cM) (hbound : ∀ ω, |s ω| ≤ cM)
      (hmeas : Measurable s) (hintegrable : Integrable s P)
      (hzero : ∫ ω, s ω ∂P = 0),
      AutoEIF.PsiDeriv.affinePath P s 0 = P ∧ 0 < 1 / cM ∧
      (∀ t : ℝ, |t| < 1 / cM →
        IsProbabilityMeasure (AutoEIF.PsiDeriv.affinePath P s t) ∧
        Measure.AbsolutelyContinuous (AutoEIF.PsiDeriv.affinePath P s t) P) ∧
      HasDerivAt (fun t => psiFun mX (AutoEIF.PsiDeriv.affinePath P s t) @TRT@ @OUT@@DELTAARG@)
        (deriv P @FNS@ @MEMLP@ @TOP@ g) 0 := by
@BEGIN@
  sorry
@END@

/-- **AutoEIF certificate, joined form.** Clause 1 is the default certificate,
unchanged: the candidate is the efficient influence function of `dψ = ⟨hRepr, ·⟩`
on the full nonparametric tangent space. Clause 2 is `target_derivative`: that
same `dψ` is the derivative of the declared Ψ (`psiFun`) along every bounded
affine path. Assembled from the two with no further obligation. -/
theorem autoeif_certificate_joined @SIG@ @FNSIG@
    @HYP@ :
    Pathwise.IsEfficientInfluenceFunction P @TOP@
      (deriv P @FNS@ @MEMLP@ @TOP@)
      (candidate @ARGS@).toL2ZeroMean
    ∧ ∀ (g : ↥@TOP@) (s : Ω → ℝ)
      (hrep : (((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P) : Ω → ℝ) =ᵐ[P] s)
      (cM : ℝ) (hpositive : 0 < cM) (hbound : ∀ ω, |s ω| ≤ cM)
      (hmeas : Measurable s) (hintegrable : Integrable s P)
      (hzero : ∫ ω, s ω ∂P = 0),
      AutoEIF.PsiDeriv.affinePath P s 0 = P ∧ 0 < 1 / cM ∧
      (∀ t : ℝ, |t| < 1 / cM →
        IsProbabilityMeasure (AutoEIF.PsiDeriv.affinePath P s t) ∧
        Measure.AbsolutelyContinuous (AutoEIF.PsiDeriv.affinePath P s t) P) ∧
      HasDerivAt (fun t => psiFun mX (AutoEIF.PsiDeriv.affinePath P s t) @TRT@ @OUT@@DELTAARG@)
        (deriv P @FNS@ @MEMLP@ @TOP@ g) 0 :=
  ⟨autoeif_certificate @ARGS@, target_derivative @ARGS@⟩

#print axioms autoeif_certificate_joined

end AutoEIF.Generated

/-! ## Type witness for the joined theorem

Elaborated OUTSIDE the `AutoEIF.Generated` namespace body, like the default
certificate's own witness: it elaborates only if `autoeif_certificate_joined`
has exactly this type. -/
theorem AutoEIF.Generated.autoeif_certificate_joined_binds_declared_statement :
@EXPECTED@ :=
  @AutoEIF.Generated.autoeif_certificate_joined

#print axioms AutoEIF.Generated.autoeif_certificate_joined_binds_declared_statement
'''

_D01_EXPECTED = r'''    ∀ {Ω : Type*} @SIG@ @FNSIG@
    @HYP@,
  Pathwise.IsEfficientInfluenceFunction
    P @TOP@
    (deriv P @FNS@ @MEMLP@ @TOP@)
    (candidate @ARGS@).toL2ZeroMean ∧
  ∀ (g : ↥@TOP@) (s : Ω → ℝ)
    (hrep : (((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P) : Ω → ℝ) =ᵐ[P] s)
    (cM : ℝ) (hpositive : 0 < cM) (hbound : ∀ ω, |s ω| ≤ cM)
    (hmeas : Measurable s) (hintegrable : Integrable s P)
    (hzero : ∫ ω, s ω ∂P = 0),
    AutoEIF.PsiDeriv.affinePath P s 0 = P ∧ 0 < 1 / cM ∧
    (∀ t : ℝ, |t| < 1 / cM →
      IsProbabilityMeasure (AutoEIF.PsiDeriv.affinePath P s t) ∧
      Measure.AbsolutelyContinuous (AutoEIF.PsiDeriv.affinePath P s t) P) ∧
    HasDerivAt
      (fun t => AutoEIF.Generated.psiFun mX (AutoEIF.PsiDeriv.affinePath P s t) @TRT@ @OUT@@DELTAARG@)
      (deriv P @FNS@ @MEMLP@ @TOP@ g) 0'''

_D01_BINDING = r'''∀ {Ω : Type*} (mX : MeasurableSpace Ω) [m₀ : MeasurableSpace Ω]
    (Q : Measure Ω) (@TRT@ @OUT@ : Ω → ℝ)@DELTASIG@,
    psiFun mX Q @TRT@ @OUT@@DELTAARG@
      = ∫ ω,
          ((@DELTA@ * (@DELTA@ * (Q[@TRT@ | mX]) ω + 1 - (Q[@TRT@ | mX]) ω)⁻¹ * (Q[@TRT@ | mX]) ω)
              * ((Q[fun ω' => @TRT@ ω' * @OUT@ ω' | mX]) ω / (Q[@TRT@ | mX]) ω)
            + ((@DELTA@ * (Q[@TRT@ | mX]) ω + 1 - (Q[@TRT@ | mX]) ω)⁻¹ * (1 - (Q[@TRT@ | mX]) ω))
              * ((Q[fun ω' => (1 - @TRT@ ω') * @OUT@ ω' | mX]) ω
                  / (Q[fun ω' => 1 - @TRT@ ω' | mX]) ω)) ∂Q'''


def _fill(text: str, subst: dict) -> str:
    for k, v in subst.items():
        text = text.replace(k, v)
    return text


def generate_d01(spec: ProblemSpec, default: DefaultCertificate) -> FrozenStatement:
    from ..formal import incremental_propensity_codegen as C
    from ..formal.functional_codegen import proof_source, psideriv_prelude

    p = spec.estimand.params
    if not p.get("delta_symbolic"):
        raise TaskRefusal(
            "the incremental propensity mean with a NUMERIC delta is not covered: the statement "
            "template covers a symbolic delta > 0 only. Declare delta as a symbol.")
    if spec.model.kind != "nonparametric":
        raise TaskRefusal("the incremental propensity statement template is for the nonparametric model")
    n = C.names(spec)
    _check_names(spec, {"P", "Q", "s", "g", "t", "cM", "h", "mX", "mXA", "hrep", "hpositive",
                        "hbound", "hmeas", "hintegrable", "hzero", "pi", "mu1", "mu0",
                        "hRepr", "deriv", "candidate", "psiFun", "piUnder", "mu1Under", "mu0Under"})

    default_text = default.text
    prelude = psideriv_prelude() + "\n" + "\n".join(
        inline_prelude(name, "strip_imports_and_axiom_prints") for name in _D01_PROOF_FILES)
    prelude_imports = {line for name in _D01_PROOF_FILES
                       for line in proof_source(name).splitlines()
                       if line.startswith("import ") and not line.startswith("import AutoEIF.")}
    lines = default_text.splitlines(keepends=True)
    default_imports = [ln.rstrip("\n") for ln in lines if ln.startswith("import ")]
    default_body = "".join(ln for ln in lines if not ln.startswith("import "))
    imports = list(default_imports)
    for line in ["import Mathlib.Tactic", *sorted(prelude_imports)]:
        if line not in imports:
            imports.append(line)

    delta_sig = f" ({n['delta']} : ℝ)" if n["symbolic"] else ""
    delta_arg = f" {n['delta']}" if n["symbolic"] else ""
    subst = {
        "@SIG@": C._SIG, "@AMBIENT@": C._AMBIENT, "@FNSIG@": C._fn_sig(n),
        "@HYP@": C.hyp_binder(n), "@FNS@": C._fns(n), "@ARGS@": C._args(n),
        "@MEMLP@": C._memlp(n), "@TOP@": C.TOP, "@NS@": C.NS,
        "@TRT@": n["trt"], "@OUT@": n["out"], "@COV@": n["cov"],
        "@DELTA@": n["delta_lean"], "@DELTASIG@": delta_sig, "@DELTAARG@": delta_arg,
        "@BEGIN@": _D01_BEGIN, "@END@": _D01_END,
    }
    expected = _fill(_D01_EXPECTED, subst)
    target = _fill(_D01_TARGET.replace("@EXPECTED@", expected), subst)
    assert "@" not in target.replace("@AutoEIF", "").replace("=ᵐ", ""), "unfilled placeholder"
    out = (_template(_D01_HEADER_FILE) + "\n".join(imports) + "\n" + bridge_head() + "\n"
           + f"-- ===== BEGIN default certificate, verbatim minus `import` lines (source file sha256 {sha256(default_text)}) =====\n"
           + default_body
           + ("" if default_body.endswith("\n") else "\n")
           + "-- ===== END default certificate =====\n\n"
           + "-- ===== BEGIN inlined preludes (prelude_pin.inline_prelude; verbatim from lean/proofs) =====\n"
           + prelude
           + ("" if prelude.endswith("\n") else "\n")
           + "-- ===== END inlined preludes =====\n"
           + target)
    deriv_d = f"(deriv P {C._fns(n)} {C._memlp(n)} {C.TOP})"
    psi_d = f"fun Q => psiFun mX Q {n['trt']} {n['out']}{delta_arg}"
    tail, bridged = bridge_tail(
        binders=f"{C._SIG} {C._fn_sig(n)}\n    {C.hyp_binder(n)}", psi_fn=psi_d,
        qualified_psi=psi_d.replace("psiFun", "AutoEIF.Generated.psiFun"), deriv=deriv_d,
        cand=f"(candidate {C._args(n)}).toL2ZeroMean", args=C._args(n))
    out = out + tail
    i = out.index(_D01_BEGIN + "\n") + len(_D01_BEGIN) + 1
    j = out.index(_D01_END + "\n")
    return _finish(
        kind="incremental_propensity_mean", text=out, begin=out[:i], end=out[j:],
        stub="  sorry\n", joined="AutoEIF.Generated.autoeif_certificate_bounded_score",
        expected_type=bridged, statement_names=("psiFun",),
        bindings=(_fill(_D01_BINDING, subst),), scope_value=SCOPE_NONPARAMETRIC,
        statement_in_words=_D01_WORDS, hypotheses=_D01_HYP, caveats=_D01_CAVEATS,
        reusable=_D01_REUSE,
        region_rule="One tactic proof of `target_derivative`; helper facts only as `have`.",
        prover_theorems=("AutoEIF.Generated.target_derivative",))


_D01_WORDS = (
    "Incremental propensity score intervention, O = (X, A, Y), A binary, nonparametric model, "
    "delta > 0 symbolic: psi_delta(P) = E[(delta pi mu_1 + (1 - pi) mu_0) / (delta pi + 1 - pi)]. "
    "target_derivative: under exactly the default certificate's hypothesis IPSILaw (no positivity), for every "
    "tangent vector g of the full tangent space and every bounded, measurable, mean-zero pointwise "
    "representative s of g, the affine path dP_t = (1 + t s) dP passes through P, is a probability measure "
    "absolutely continuous w.r.t. P for |t| < 1/cM, and t -> psiFun(P_t), with pi, mu_1, mu_0 recomputed under "
    "P_t as conditional means (mu_a as the ratio E_Q[1{A=a} Y | X] / E_Q[1{A=a} | X]), has derivative <hRepr, g> "
    "at 0. The joined theorem pairs this with the default certificate (hRepr's candidate is the EIF).")
_D01_HYP = (
    "the default certificate's own law hypothesis IPSILaw and nothing else: A binary (values in {0,1}), "
    "0 <= pi <= 1 (no positivity), delta > 0, A*Y, (1-A)*Y, mu_1(X), mu_0(X) in L2(P), and the registered "
    "nuisances are the true conditional means under P",)
_D01_CAVEATS = (
    "mu_a in L2(P) is a hypothesis of the certificate (not an extra assumption of the target-derivative step): "
    "the theorem is for every law satisfying IPSILaw, a smaller class than the laws with "
    "E[Y^2] < infinity and no positivity; e.g. X ~ U(0,1), pi(x) = x^2, Y = A/X has E[Y^2] = 1 but "
    "E[mu_1(X)^2] = infinity",
    "X is a scalar real-valued coordinate; psiFun mX P A Y delta equals the certificate's centring constant "
    "psi P ... only as a consequence of the hypothesis h, not by a stated lemma",
    "mu_a under Q is written as a ratio of conditional expectations; where Q[A | X] = 0 Lean's x/0 = 0 gives "
    "mu_1 = 0, harmless because pi_Q multiplies it",
    "mX is the certificate's abstract sigma(X), not comap X; the theorem holds for every such pair",
    "ONE path class: bounded-score affine paths; not all smooth or QMD paths",)
_D01_REUSE = (
    ("SelectedRatioIntegral.lean", "hasDerivAt_integral_weighted_ratio: differentiation under the integral"),
    ("SelectedMeanPath.lean", "hasDerivAt_selectedMean_affine: complete proof of the analogous statement for E[mu_a]"),
    ("CondExpPath.lean", "condExp_affinePath: conditional Bayes along the affine path"),
    ("CondExpIntegrablePath.lean", "condExp_affinePath_of_integrable; affinePath_reverse_ac"),
    ("PsiDeriv.lean", "affinePath and its basic properties; inner_toLp_eq_integral"),)


# ---------------------------------------------------------------------------
# modified_treatment_policy_mean -- single-time modified treatment policy
# ---------------------------------------------------------------------------
_E01_EXTRA_IMPORTS = (
    "Mathlib.Tactic",
    "Mathlib.Analysis.Calculus.Deriv.Add",
    "Mathlib.Analysis.Calculus.Deriv.Inv",
    "Mathlib.Analysis.Calculus.Deriv.Mul",
    "Mathlib.Analysis.Calculus.Deriv.Pow",
    "Mathlib.Analysis.Calculus.ParametricIntegral",
    "Mathlib.MeasureTheory.Integral.Bochner.ContinuousLinearMap",
)

_E01_RESERVED = {"P", "Q", "T", "s", "g", "t", "cM", "a", "l", "h", "m", "fAL", "mSub",
                 "hrep", "hpositive", "hbound", "hmeas", "hintegrable", "hzero",
                 "dPol", "hRepr", "deriv", "candidate", "psiFun", "psiReg",
                 "psiCellMass", "psiCellMoment"}

_E01_PSI = '''
/-! ## Ψ as a functional of the measure (typed kind `modified_treatment_policy_mean`)

Rendered from the SPECIFICATION (coordinate names, the sizes of the declared
supports, the policy table `dPol`); none of `fAL`, `m`, `hRepr`, `candidate`
occurs below. For a measure `Q`:

* `psiCellMass Q … a l   = ∫ 1{{{trt} = a}}·1{{{cov} = l}} dQ`        — `Q({trt} = a, {cov} = l)`;
* `psiCellMoment Q … a l = ∫ 1{{{trt} = a}}·1{{{cov} = l}}·{out} dQ`     — `E_Q[{out}; {trt} = a, {cov} = l]`;
* `psiReg Q … a l        = psiCellMoment / psiCellMass`        — the outcome
  regression `m_Q(a, l) = E_Q[{out} | {trt} = a, {cov} = l]` RECOMPUTED UNDER `Q`
  (elementary conditional expectation given a cell of a finite partition);
* `psiFun Q …            = ∫ m_Q(dPol({trt} ω), {cov} ω) dQ(ω)`   — `θ(Q) = E_Q[m_Q(d({trt}), {cov})]`.

`psiFun` is the certificate prelude's own `target` with the regression table
replaced by the one recomputed under `Q`; `psiFun_unfold` states it without any
auxiliary name. -/

namespace AutoEIF.Generated

variable {{Ω : Type*}}

/-- `Q({trt} = a, {cov} = l)`, as the integral of the cell indicator. -/
noncomputable def psiCellMass [m₀ : MeasurableSpace Ω] (Q : Measure Ω) ({trt} : Ω → Fin {k}) ({cov} : Ω → Fin {j})
    (a : Fin {k}) (l : Fin {j}) : ℝ :=
  ∫ ω, ((if {trt} ω = a then (1 : ℝ) else (0 : ℝ)) * (if {cov} ω = l then (1 : ℝ) else (0 : ℝ))) ∂Q

/-- `E_Q[{out} ; {trt} = a, {cov} = l]`. -/
noncomputable def psiCellMoment [m₀ : MeasurableSpace Ω] (Q : Measure Ω) ({trt} : Ω → Fin {k}) ({cov} : Ω → Fin {j})
    ({out} : Ω → ℝ) (a : Fin {k}) (l : Fin {j}) : ℝ :=
  ∫ ω, ((if {trt} ω = a then (1 : ℝ) else (0 : ℝ)) * (if {cov} ω = l then (1 : ℝ) else (0 : ℝ))) * {out} ω ∂Q

/-- The outcome regression recomputed under `Q`:
`m_Q(a, l) = E_Q[{out} | {trt} = a, {cov} = l]`. -/
noncomputable def psiReg [m₀ : MeasurableSpace Ω] (Q : Measure Ω) ({trt} : Ω → Fin {k}) ({cov} : Ω → Fin {j})
    ({out} : Ω → ℝ) : Fin {k} → Fin {j} → ℝ :=
  fun a l => psiCellMoment Q {trt} {cov} {out} a l / psiCellMass Q {trt} {cov} a l

/-- **Ψ as a functional of the measure.** `θ(Q) = E_Q[ m_Q(d({trt}), {cov}) ]`, the
regression recomputed under `Q`. -/
noncomputable def psiFun [m₀ : MeasurableSpace Ω] (Q : Measure Ω) ({trt} : Ω → Fin {k}) ({cov} : Ω → Fin {j})
    ({out} : Ω → ℝ) : ℝ :=
  AutoEIF.ModifiedTreatmentPolicyMean.target Q dPol (psiReg Q {trt} {cov} {out}) {trt} {cov}

/-- `psiFun` with every auxiliary name unfolded (definitional). -/
theorem psiFun_unfold [m₀ : MeasurableSpace Ω] (Q : Measure Ω) ({trt} : Ω → Fin {k}) ({cov} : Ω → Fin {j})
    ({out} : Ω → ℝ) :
    psiFun Q {trt} {cov} {out} = {unfolded} := rfl
'''

_E01_UNFOLDED = ('∫ ω, ((∫ ω\', ((if {trt} ω\' = dPol ({trt} ω) then (1 : ℝ) else (0 : ℝ)) * '
                 '(if {cov} ω\' = {cov} ω then (1 : ℝ) else (0 : ℝ))) * {out} ω\' ∂({Q})) / '
                 '(∫ ω\', ((if {trt} ω\' = dPol ({trt} ω) then (1 : ℝ) else (0 : ℝ)) * '
                 '(if {cov} ω\' = {cov} ω then (1 : ℝ) else (0 : ℝ))) ∂({Q}))) ∂({Q})')

_E01_PATH = '''(g : ↥{top}) (s : Ω → ℝ)
    {ind}(hrep : (((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P) : Ω → ℝ) =ᵐ[P] s)
    {ind}(cM : ℝ) (hpositive : 0 < cM) (hbound : ∀ ω, |s ω| ≤ cM)
    {ind}(hmeas : Measurable s) (hintegrable : Integrable s P)
    {ind}(hzero : ∫ ω, s ω ∂P = 0){sep}
    {ind}AutoEIF.PsiDeriv.affinePath P s 0 = P ∧ 0 < 1 / cM ∧
    {ind}(∀ t : ℝ, |t| < 1 / cM →
    {ind}  IsProbabilityMeasure (AutoEIF.PsiDeriv.affinePath P s t) ∧
    {ind}  Measure.AbsolutelyContinuous (AutoEIF.PsiDeriv.affinePath P s t) P) ∧
    {ind}HasDerivAt (fun t => {psi_t})
    {ind}  ({deriv} g) 0'''

_E01_STATEMENT = '''
/-- **The target-derivative obligation (FROZEN STATEMENT; the proof is the
prover's).** Under the certificate's own hypotheses `h : MTPLaw …` and nothing
else: for every tangent vector `g` and every bounded, measurable, mean-zero
representative `s` of `g`, the affine path `dP_t = (1 + t·s) dP` passes through
`P`, is a probability measure dominated by `P` for `|t| < 1/cM`, and
`t ↦ psiFun P_t` has derivative `deriv … g` at `0`, where `deriv` is the
functional of the certificate above (`⟪hRepr, ·⟫`). -/
theorem target_derivative {SIG} {sig}
    {hyp}
    {path} := by
'''

_E01_JOINED = '''
/-- **Joined headline.** The default certificate's EIF clause, and the
statement that the functional it is relative to is the derivative of the
declared target along bounded mean-zero affine paths. Assembled from
`autoeif_certificate` and `target_derivative`; nothing else is proved here. -/
theorem autoeif_certificate_joined {SIG} {sig}
    {hyp} :
    Pathwise.IsEfficientInfluenceFunction P {top}
      ({deriv})
      (candidate {args}).toL2ZeroMean ∧
    ∀ {path_all} :=
  ⟨autoeif_certificate {args},
   fun g s hrep cM hpositive hbound hmeas hintegrable hzero =>
     target_derivative {args} g s hrep cM hpositive hbound hmeas hintegrable hzero⟩

#print axioms autoeif_certificate_joined

end AutoEIF.Generated

/-! ## Type witness for the joined headline

Elaborates only if `autoeif_certificate_joined` has exactly this type, with
`psiFun` written out as integrals against the path measure. -/
theorem AutoEIF.Generated.autoeif_certificate_joined_binds_declared_statement :
    ∀ {{Ω : Type*}} {SIG} {sig}
    {hyp},
  Pathwise.IsEfficientInfluenceFunction P {top}
    ({deriv})
    (candidate {args}).toL2ZeroMean ∧
  ∀ {path_all_unfolded} :=
  @AutoEIF.Generated.autoeif_certificate_joined

#print axioms AutoEIF.Generated.autoeif_certificate_joined_binds_declared_statement
'''


def generate_e01(spec: ProblemSpec, default: DefaultCertificate) -> FrozenStatement:
    from ..formal import mtp_codegen as mc
    from ..formal.functional_codegen import psideriv_prelude

    if spec.model.kind != "nonparametric":
        raise TaskRefusal("the modified-treatment-policy statement template is for the nonparametric model")
    n = mc.names(spec)
    if len(spec.model.observation) != 3:
        raise TaskRefusal("the template covers one outcome, one treatment and one covariate coordinate")
    if not _e01_is_literature(spec):
        raise TaskRefusal(
            "the statement template covers only one instance of the single-time modified treatment "
            "policy mean (treatment A in {0,1,2}, binary covariate L in {0,1}, outcome Y, policy "
            "d = [[0,1],[1,2],[2,2]]); this spec is another instantiation, so no proof task is emitted "
            "for it")
    _check_names(spec, _E01_RESERVED)
    cert = default.text
    if f"def dPol : Fin {n['k']} → Fin {n['k']} := {mc.policy_table(n)}" not in cert:
        raise TaskRefusal("the default certificate's policy table is not the one rendered from the spec")

    lines = cert.split("\n")
    last_import = max(i for i, ln in enumerate(lines) if ln.startswith("import "))
    have = {ln[len("import "):].strip() for ln in lines if ln.startswith("import ")}
    extra = [f"import {m}" for m in _E01_EXTRA_IMPORTS if m not in have]
    head = bridge_head()
    part_a = "\n".join(lines[:last_import + 1] + extra + [head.rstrip("\n")] + lines[last_import + 1:])
    part_b = "\n" + psideriv_prelude(())

    f = dict(trt=n["trt"], cov=n["cov"], out=n["out"], k=n["k"], j=n["j"])
    sig, fns = mc._sig(n), mc._fns(n)
    hyp, args, top = mc._hyp(n), mc._args(n), mc.TOP
    deriv = f"deriv P {fns} {mc._memlp(n)} {top}"
    obs = f"{n['trt']} {n['cov']} {n['out']}"
    path_t = "AutoEIF.PsiDeriv.affinePath P s t"
    psi_folded = f"psiFun ({path_t}) {obs}"
    psi_unfolded = _E01_UNFOLDED.format(Q=path_t, **f)
    stmt_path = _E01_PATH.format(top=top, ind="", sep=" :", psi_t=psi_folded, deriv=deriv)
    all_path = _E01_PATH.format(top=top, ind="  ", sep=",", psi_t=psi_folded, deriv=deriv)
    all_path_unf = _E01_PATH.format(top=top, ind="", sep=",", psi_t=psi_unfolded, deriv=deriv)
    psi = _E01_PSI.format(unfolded=_E01_UNFOLDED.format(Q="Q", **f), **f)
    stmt = _E01_STATEMENT.format(SIG=mc._SIG, sig=sig, hyp=hyp, path=stmt_path)
    joined = _E01_JOINED.format(SIG=mc._SIG, sig=sig, hyp=hyp, top=top, deriv=deriv,
                                args=args, path_all=all_path, path_all_unfolded=all_path_unf)
    prefix = part_a + part_b + psi + stmt
    assert prefix.endswith(":= by\n")
    psi_e = f"fun Q => psiFun Q {obs}"
    tail, expected = bridge_tail(
        binders=f"{mc._SIG} {sig}\n    {hyp}", psi_fn=psi_e,
        qualified_psi=psi_e.replace("psiFun", "AutoEIF.Generated.psiFun"), deriv=f"({deriv})",
        cand=f"(candidate {args}).toL2ZeroMean", args=args)
    joined = joined + tail
    text = prefix + "  sorry\n" + joined
    unf_binding = (f"∀ {{Ω : Type*}} [m₀ : MeasurableSpace Ω] (Q : Measure Ω) "
                   f"({n['trt']} : Ω → Fin {n['k']}) ({n['cov']} : Ω → Fin {n['j']}) "
                   f"({n['out']} : Ω → ℝ),\n    psiFun Q {obs} = "
                   + _E01_UNFOLDED.format(Q="Q", **f))
    return _finish(
        kind="modified_treatment_policy_mean", text=text, begin=prefix, end=joined,
        stub="  sorry\n", joined="AutoEIF.Generated.autoeif_certificate_bounded_score",
        expected_type=expected, statement_names=("psiFun", "psiReg", "psiCellMass", "psiCellMoment"),
        bindings=(unf_binding,), scope_value=SCOPE_NONPARAMETRIC,
        statement_in_words=_E01_WORDS, hypotheses=_E01_HYP, caveats=_E01_CAVEATS,
        reusable=_E01_REUSE,
        region_rule="One tactic proof of `target_derivative`; helper facts only as `have`.",
        prover_theorems=("AutoEIF.Generated.target_derivative",),
        statement_pinned=True, notes=())


def _e01_is_literature(spec: ProblemSpec) -> bool:
    p = spec.estimand.params
    return (tuple(p["levels"]) == (0, 1, 2) and tuple(p["covariate_levels"]) == (0, 1)
            and tuple(tuple(r) for r in p["policy"]) == ((0, 1), (1, 2), (2, 2))
            and (p["outcome"], p["treatment"], p["covariate"]) == ("Y", "A", "L"))


_E01_WORDS = (
    "Single-time modified treatment policy mean, O = (L, A, Y) with A, L finite, nonparametric model, "
    "theta(P) = E_P[m_P(d(A), L)], m_P(a, l) = E_P[Y | A = a, L = l], d the policy table of the spec. "
    "psiFun Q = integral of the outcome regression recomputed under Q (ratio of cell integrals) evaluated at the "
    "shifted treatment d(A) and L. target_derivative: under exactly the default certificate's hypothesis MTPLaw, "
    "for every tangent vector g and every bounded, measurable, mean-zero representative s of g, the affine path "
    "dP_t = (1 + t s) dP passes through P, is a probability measure absolutely continuous w.r.t. P for "
    "|t| < 1/cM, and t -> psiFun(P_t) has derivative <hRepr, g> at 0.")
_E01_HYP = (
    "the default certificate's own law hypothesis MTPLaw and nothing else: L binary, A in a finite set, every "
    "(a, l) cell has positive probability under P, Y in L2(P)",)
_E01_CAVEATS = (
    "the covariate L is binary and ALL cells (a, l) are positive under P (hypothesis of the certificate)",
    "the perturbed laws P_t need not stay inside a model with a positivity restriction; the statement does not claim they do, and for |t| >= 1/cM the value psiFun(P_t) is "
    "junk, which is irrelevant to the derivative at 0",
    "the regression is the elementary conditional mean given a cell of a finite partition, written as a ratio "
    "of cell integrals; not a Mathlib condExp",
    "ONE path class: bounded-score affine paths; not all smooth or QMD paths",)
_E01_REUSE = (
    ("PsiDeriv.lean", "affinePath, psiMean_hasDerivAt_affine, inner_toLp_eq_integral"),
    ("ModifiedTreatmentPolicyMean.lean", "the certificate's prelude: target, cell tables, MTPLaw"),
    ("ModifiedTreatmentPolicyEIF.lean", "the EIF prelude of the certificate"),)


# ---------------------------------------------------------------------------
# quantile_threshold -- quantile (threshold estimating-equation root)
# ---------------------------------------------------------------------------
def _a09_check(spec: ProblemSpec) -> None:
    from ..formal.routes import ee_threshold_form

    form = ee_threshold_form(spec)
    if form is None:
        raise TaskRefusal(
            "the estimating equation is not of the threshold form U(theta, O) = c1 * 1{coord <= theta} + c0 "
            "on a nonparametric model with tau = -c0/c1 in (0, 1); only that form has a statement template")
    coord, c1, c0 = form
    tau = -Fraction(c0) / Fraction(c1)
    if tuple(spec.model.observation) != ("Y",) or coord != "Y" or spec.estimand.params["parameter"] != "q":
        raise TaskRefusal(
            "the quantile statement template covers the observation Y and the parameter q only "
            f"(got observation {tuple(spec.model.observation)}, coordinate {coord!r}, "
            f"parameter {spec.estimand.params['parameter']!r})")
    if Fraction(c1) != 1 or tau != Fraction(1, 3):
        raise TaskRefusal(
            f"the quantile statement template covers the level 1/3 with c1 = 1 only (got level "
            f"{tau}, c1 = {c1}): the two bridge lemmas of the statement are proved for that level. "
            "Ask for level 1/3 or write the statement by hand.")


_A09_FIELD = {
    "rev": re.compile(r"StatLean rev\s*:\s*(\S+)"),
    "sha": re.compile(r"Candidate hash \(SHA-256\):\s*([0-9a-f]{64})"),
    "ir": re.compile(r"Canonical candidate \(IR S-expression\):\n\s+(.+)\n"),
}


def generate_a09(spec: ProblemSpec, default: DefaultCertificate) -> FrozenStatement:
    from ..formal.functional_codegen import psideriv_prelude

    _a09_check(spec)
    d = default.text
    fields = {}
    for key, rx in _A09_FIELD.items():
        m = rx.search(d)
        if not m:
            raise TaskRefusal(f"the default certificate header has no `{key}` field, so the template cannot be filled")
        fields[key] = m.group(1)
    ns = d.index("open scoped InnerProductSpace\n\nnamespace AutoEIF.Generated\n")
    en = d.index("\nend AutoEIF.Generated\n")
    body, tail = d[ns:en], d[en:]
    header = _fill(_template("a09_00_header.lean"),
                   {"@REV@": fields["rev"], "@IR@": fields["ir"], "@SHA@": fields["sha"],
                    "@SHA12@": fields["sha"][:12]})
    anchor = "import Mathlib\n"
    assert header.count(anchor) == 1
    header = header.replace(anchor, anchor + bridge_head(), 1)
    prefix = (header + psideriv_prelude() + body + _template("a09_30_target_block.lean")
              + _template("a09_40_frozen_statement.lean"))
    suffix = _template("a09_60_joined.lean") + tail + _template("a09_80_joined_type_witness.lean")
    sig = ("[MeasurableSpace Ω] (P : Measure Ω) [IsProbabilityMeasure P] (Y : Ω → ℝ) (q A : ℝ) "
           "(hY : Measurable Y)\n    (hroot : ∫ ω, scoreU Y q ω ∂P = 0)\n"
           "    (hA : HasDerivAt (fun t => ∫ ω, scoreU Y t ω ∂P) A q) (hA0 : A ≠ 0)\n"
           "    (hh : MemLp (hRepr P Y q A) 2 P)")
    top = "(⊤ : Submodule ℝ ↥(L2ZeroMean P))"
    bridge, expected = bridge_tail(
        binders=sig, psi_fn="fun Q => psiFun Q Y",
        qualified_psi="fun Q => AutoEIF.Generated.psiFun Q Y",
        deriv=f"(deriv P Y q A hh {top})", cand="(candidate P Y q A hY hroot hA hA0 hh).toL2ZeroMean",
        args="P Y q A hY hroot hA hA0 hh",
        root=("psiFun P Y = q", "AutoEIF.Generated.psiFun P Y = q"), joined="joined_certificate")
    suffix = suffix + bridge
    text = prefix + "  sorry\n" + suffix
    psi_binding = ("∀ {Ω : Type*} [MeasurableSpace Ω] (Q : Measure Ω) (Y : Ω → ℝ),\n"
                   "    psiFun Q Y = sInf {y : ℝ | ((1 : ℝ) / (3 : ℝ)) ≤ Q.real {ω | Y ω ≤ y}}")
    return _finish(
        kind="quantile_threshold", text=text, begin=prefix, end=suffix, stub="  sorry\n",
        joined="AutoEIF.Generated.autoeif_certificate_bounded_score", expected_type=expected,
        statement_names=("psiFun",), bindings=(psi_binding,), scope_value=SCOPE_NONPARAMETRIC,
        statement_in_words=_A09_WORDS, hypotheses=_A09_HYP, caveats=_A09_CAVEATS, reusable=_A09_REUSE,
        region_rule="One tactic proof of `target_derivative`; helper facts only as `have`.",
        prover_theorems=("AutoEIF.Generated.target_derivative",))


_A09_WORDS = (
    "The 1/3-quantile of Y as the root of E_P[1{Y <= q} - 1/3] = 0, nonparametric model. Psi(Q) is the "
    "generalized inverse inf {y : F_Q(y) >= 1/3} of the distribution function of the PERTURBED law (not a selected "
    "root). target_derivative: under the default certificate's hypotheses (hroot: F_P(q) = 1/3; hA: F_P has slope "
    "A at q; A != 0; hh: hRepr in L2(P)): (1) Psi(P) = q, and (2) for every tangent vector g and every bounded, "
    "measurable, mean-zero representative s of g, the path dP_t = (1 + t s) dP passes through P, is a probability "
    "measure absolutely continuous w.r.t. P for |t| < 1/cM, and t -> Psi(P_t) has derivative <hRepr, g> = "
    "-E_P[s (1{Y <= q} - 1/3)] / A at 0.")
_A09_HYP = (
    "hroot: the integral of the score at q vanishes (F_P(q) = 1/3)",
    "hA: theta -> E_P[U(theta, .)] is differentiable AT q with derivative A (no differentiability elsewhere)",
    "hA0: A != 0 (a nonzero slope of F at q)", "Y measurable; hRepr in L2(P)")
_A09_CAVEATS = (
    "F differentiable at q with nonzero slope is a hypothesis of the certificate; at a law where it fails the "
    "theorem says nothing",
    "Psi is the generalized inverse (a quantile), the declared target, not 'the root of the estimating equation "
    "selected near q'; for every probability measure it equals the generalized root inf {theta : E_Q[U(theta, .)] >= 0} "
    "of the declared estimating equation (lemma psiFun_eq_sInf_score in the frozen file)",
    "the template covers the level 1/3 only; other levels are refused",
    "ONE path class: bounded-score affine paths; not all smooth or QMD paths",)
_A09_REUSE = (
    ("PsiDeriv.lean", "affinePath and its basic properties; inner_toLp_eq_integral"),
    ("ImplicitScalarSourcePath.lean", "hasDerivAt_selectedRoot (different shape; for orientation)"),
    ("TiltedRootRegularity.lean", "hasDerivAt_selectedRoot_of_tilt (different shape; for orientation)"),)


# ---------------------------------------------------------------------------
# factorized_known_mechanism_mean -- factorized model with a known mechanism, estimand E[Y]
# ---------------------------------------------------------------------------
_A16_BEGIN = "-- ===== BEGIN PROVER REGION (frozen above this line; do not edit this line) =====\n"
_A16_END = "-- ===== END PROVER REGION (frozen from this line to the end of the file; do not edit) =====\n"


def _a16_check(spec: ProblemSpec) -> None:
    if spec.estimand.kind != "mean" or spec.model.kind != "factorized":
        raise TaskRefusal("the factorized-model template is for the mean of the last chain variable")
    facs = {dict(f)["of"]: dict(f) for f in spec.model.factors}
    obs = tuple(spec.model.observation)
    order = [dict(f)["of"] for f in spec.model.factors]
    if len(order) != 3 or len(set(order)) != 3 or set(order) != set(obs):
        raise TaskRefusal("the template covers exactly three factors (a covariate, a treatment with a "
                          "known mechanism, an outcome); other block structures are not covered")
    x, a, y = order
    if (tuple(facs[x]["given"]) != () or tuple(facs[a]["given"]) != (x,)
            or tuple(facs[y]["given"]) != (x, a)):
        raise TaskRefusal("the chain must be p(X) p(A | X) p(Y | X, A); other dependence structures are "
                          "not covered")
    if (facs[x]["status"], facs[a]["status"], facs[y]["status"]) != ("unrestricted", "known", "unrestricted"):
        raise TaskRefusal("the template covers exactly: X free, A | X KNOWN, Y | X, A free. Other status "
                          "vectors (other known/unrestricted blocks) are not covered")
    if spec.estimand.params["of"] != y:
        raise TaskRefusal("the template covers the mean of the outcome (last chain variable) only")
    srt = sorted(obs)
    if (srt.index(x), srt.index(a), srt.index(y)) != (1, 0, 2):
        raise TaskRefusal(
            "the frozen block names the certificate's coordinates by their sorted aliases c0 c1 c2 and "
            "assumes sorted order (A, X, Y) = (treatment, covariate, outcome); this spec sorts differently, "
            "so the aliases would denote different variables and no statement is generated")


_A16_ALIAS = (BRIDGE_BEGIN + """namespace AutoEIF.Generated

/-- The frozen joined theorem `AutoEIF.Final.joined_certificate`, stated again in the namespace
the audit elaborates declared types in (system-generated; no proof content of its own). Its type
is the frozen `Joined_Statement`: the candidate is the EIF of the certificate's functional
relative to the bounded-score affine paths that stay INSIDE the known-mechanism model. -/
theorem autoeif_certificate_in_model : Joined_Statement.{u} :=
  _root_.AutoEIF.Final.joined_certificate

#print axioms autoeif_certificate_in_model

end AutoEIF.Generated
""" + BRIDGE_END)


def generate_a16(spec: ProblemSpec, default: DefaultCertificate) -> FrozenStatement:
    from ..formal.functional_codegen import psideriv_prelude

    _a16_check(spec)
    cert = default.text.encode("utf-8")
    cert_lines = default.text.splitlines(keepends=True)
    n_imp = 0
    while cert_lines[n_imp].startswith("import "):
        n_imp += 1
    cert_imports, cert_body = cert_lines[:n_imp], cert_lines[n_imp:]
    assert not any(ln.startswith("import ") for ln in cert_body)
    host = psideriv_prelude()
    host_lines = host.splitlines(keepends=True)
    a = next(i for i, ln in enumerate(host_lines) if ln.startswith("/-! ## Inlined from `lean/proofs/PsiDeriv.lean`"))
    b = next(i for i, ln in enumerate(host_lines) if ln.startswith("end AutoEIF.PsiDeriv"))
    psi = host_lines[a:b + 1]
    head_tmpl = _template("a16_head.lean")
    before, after = head_tmpl.split("@CERT_IMPORTS@\n")
    head = [before.replace("@CERT_SHA@", sha256(cert)),
            "".join("            " + ln for ln in cert_imports), after]
    part2_head = [
        "\n",
        "/-! # PART 2 — BOUNDED AFFINE PATHS (ALREADY PROVED; VERBATIM PRELUDE) -/\n",
        "\n",
        "open MeasureTheory\n",
        "open AsymptoticStatistics.Core\n",
        "open AsymptoticStatistics.Core.Hilbert\n",
        "open scoped ENNReal\n",
        "\n",
    ]
    block = _template("a16_frozen_block.lean")
    assert block.endswith(_A16_BEGIN)
    stub = _template("a16_region_stub.lean")
    tail = _template("a16_frozen_tail.lean")
    assert tail.startswith(_A16_END)
    prefix = "".join(head) + "".join(cert_body) + "".join(part2_head) + "".join(psi) + block
    # The frozen tail states the joined theorem in `AutoEIF.Final`; the runner elaborates the
    # declared statement and the default certificate's binding equations in the namespace of the
    # audited theorem (`AutoEIF.Generated` for every ordinary certificate). A one-line alias in
    # that namespace, system-generated and delimited like the bridge blocks, is what is audited.
    tail = tail + _A16_ALIAS
    text = prefix + stub + tail
    expected = "AutoEIF.Generated.Joined_Statement.{u}"
    return _finish(
        kind="factorized_known_mechanism_mean", text=text, begin=prefix, end=tail, stub=stub,
        joined="AutoEIF.Generated.autoeif_certificate_in_model", expected_type=expected,
        statement_names=("Joined_Statement", "InModel", "IsModelScore", "boundedModelScores",
                         "pathTangent", "psiFun"),
        bindings=("∀ {Ω : Type*} [MeasurableSpace Ω] (Q : Measure Ω) (c0 c1 c2 : Ω → ℝ),\n"
                  "    AutoEIF.Generated.psiFun Q c0 c1 c2 = ∫ ω, (c2 ω) ∂Q",),
        scope_value=SCOPE_IN_MODEL,
        statement_in_words=_A16_WORDS, hypotheses=_A16_HYP, caveats=_A16_CAVEATS, reusable=_A16_REUSE,
        region_rule=("The region may contain helper lemmas, definitions and `open` lines, and must prove the "
                     "three theorems `target_derivative_along_model_paths`, `tangent_le_pathTangent` and "
                     "`pathTangent_le_tangent` stated in `AutoEIF.LLM`."),
        prover_theorems=("AutoEIF.LLM.target_derivative_along_model_paths",
                         "AutoEIF.LLM.tangent_le_pathTangent", "AutoEIF.LLM.pathTangent_le_tangent"))


_A16_WORDS = (
    "Psi(P) = E_P[Y], observation (X, A, Y), model: the law of X free, the conditional law of A given X a "
    "KNOWN kernel pi_0, the law of Y given (X, A) free, E Y^2 < infinity. Three frozen theorems: (T-A) along every "
    "affine path dP_t = (1 + t (u0 + u2)) dP with bounded scores u0 (a function of X, centred) and u2 "
    "(E[u2 | X, A] = 0), P_t stays INSIDE the known-mechanism model (the conditional law of A given X under P_t is "
    "still pi_0), is absolutely continuous w.r.t. P, and t -> Psi(P_t) = integral of Y dP_t has derivative "
    "<hRepr, u0 + u2> at 0; (T-B1) the declared tangent space is contained in the closure of the span of the "
    "bounded model scores; (T-B2) that span's closure is contained in the declared tangent space (closedness). The "
    "joined theorem says the certificate's candidate is the EIF of Psi relative to the bounded-score affine paths "
    "inside the model.")
_A16_HYP = (
    "the default certificate's hypotheses (hh, hk0, hMeas, hmono, hle, htop: Y in L2, the filtration blocks)",
    "a Markov kernel pi_0 : Kernel R R, the known mechanism, with the law of (X, A) under P equal to the "
    "composition product of the law of X with pi_0 (the model-membership predicate InModel)",
    "X, A, Y are real-valued")
_A16_CAVEATS = (
    "X and A are real-valued: the certificate's coordinates are Omega -> R (the specification allows general "
    "measurable spaces; standard Borel ones are covered up to Borel isomorphism, anything else is not)",
    "hypotheses of the certificate that are harmless but present: hmono always holds for this filtration, "
    "htop forces the ambient sigma-algebra to be sigma(A, X, Y), hMeas follows from hle 3",
    "all three theorems must be proved: the file is accepted only if it contains no sorry at all",
    "MAXIMALITY of the path class is NOT proved: the joined theorem is relative to the bounded-score affine paths "
    "proved to lie inside the model; it does not say every bounded-score affine path inside the model has such a "
    "score",
    "'stays in the model' is formalised by a composition-product identity with the fixed kernel pi_0, because the "
    "repository has no predicate for a known kernel",
    "ONE path class: bounded-score affine paths; not all smooth or QMD paths",)
_A16_REUSE = (
    ("MDP2Value.lean", "AutoEIF.MarkovTangent.mem_closure_bddBlk, Blk_le_closure_span (density of bounded block scores; the template for T-B1)"),
    ("PsiDeriv.lean", "affinePath, psiMean_hasDerivAt_affine"),
    ("RetainedBlockProjection.lean", "retained-block geometry the certificate is built from"),
    ("FactorizedTangent.lean", "factorized tangent space"),)


# ---------------------------------------------------------------------------
def _finish(*, kind, text, begin, end, stub, joined, expected_type, statement_names, bindings,
            scope_value, statement_in_words, hypotheses, caveats, reusable, region_rule,
            prover_theorems, statement_pinned=True, notes=()) -> FrozenStatement:
    """``begin`` is the frozen text before the proof region, ``end`` the frozen text after it."""
    data = text.encode("utf-8")
    b, e = begin.encode("utf-8"), end.encode("utf-8")
    if not data.startswith(b) or not data.endswith(e) or len(b) + len(e) > len(data):
        raise AssertionError("internal: the statement does not start/end with its frozen parts")
    start, stop = len(b), len(data) - len(e)
    if data[start:stop] != stub.encode("utf-8"):
        raise AssertionError("internal: the proof region of the emitted statement is not the stub")
    return FrozenStatement(
        kind=kind, text=text, region_start=start, region_end=stop, joined_theorem=joined,
        expected_type=expected_type, statement_names=tuple(statement_names), bindings=tuple(bindings),
        scope_value=scope_value, statement_in_words=statement_in_words, hypotheses=tuple(hypotheses),
        caveats=tuple(caveats), reusable=tuple(reusable), region_rule=region_rule,
        prover_theorems=tuple(prover_theorems), statement_pinned=statement_pinned, notes=tuple(notes))


_GENERATORS = {
    "incremental_propensity_mean": generate_d01,
    "modified_treatment_policy_mean": generate_e01,
    "quantile_threshold": generate_a09,
    "factorized_known_mechanism_mean": generate_a16,
}


def generate(spec: ProblemSpec, default: DefaultCertificate) -> FrozenStatement:
    """The frozen statement for ``spec`` or a :class:`TaskRefusal` saying why not."""
    return _GENERATORS[classify(spec)](spec, default)
