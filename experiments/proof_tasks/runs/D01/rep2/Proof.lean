/-
  FROZEN STATEMENT FILE -- target-derivative proof task, kind `incremental_propensity_mean`.

  Layout:

    1. imports (those of the default certificate and of the inlined preludes);
    2. the default certificate, verbatim except that its `import` lines are moved
       to the top: `AutoEIF.Generated.autoeif_certificate` proves that the
       candidate is the EIF of `dψ = ⟨hRepr, ·⟩` on the full tangent space;
    3. reusable source-derivative preludes, inlined verbatim from `lean/proofs/`;
    4. the TARGET BLOCK: `psiFun` (Ψ as a functional of the measure, every nuisance
       recomputed under that measure), the theorem `target_derivative`, whose proof
       is the ONLY `sorry` in this file, and the joined theorem
       `autoeif_certificate_joined`, assembled from 2 and `target_derivative`.

  The blocks between the BEGIN / END BOUNDED-SCORE BRIDGE marker lines are
  system-generated and frozen like the rest.

  The proof of `target_derivative` is the only editable region (between the
  BEGIN PROOF / END PROOF marker lines). `autoeif proof-task check` accepts a
  proof file only if everything outside that region is byte-identical to this file.
-/
import StatLean.AsymptoticStatistics.Core.EIF
import Mathlib.MeasureTheory.Function.ConditionalExpectation.Basic
import Mathlib.MeasureTheory.Function.ConditionalExpectation.PullOut
import Mathlib.MeasureTheory.Function.ConditionalExpectation.Real
import Mathlib.Tactic
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Calculus.Deriv.Pow
import Mathlib.Analysis.Calculus.ParametricIntegral
import Mathlib.MeasureTheory.Integral.Bochner.ContinuousLinearMap
-- ===== BEGIN BOUNDED-SCORE BRIDGE (system-generated; not part of the statement template) =====
import StatLean.AsymptoticStatistics.Core.MassMethod
import StatLean.AsymptoticStatistics.Core.NondominatedPathwise
import Mathlib.Analysis.Calculus.Deriv.Slope
open MeasureTheory
open AsymptoticStatistics.Core
open AsymptoticStatistics.Core.Hilbert
open scoped ENNReal
/-
FROM AFFINE-PATH DERIVATIVES TO PATHWISE DIFFERENTIABILITY RELATIVE TO THE
BOUNDED-SCORE PATH CLASS.

WHAT THIS FILE IS FOR. `PsiDeriv.lean` differentiates a functional Ψ along the
affine paths `dP_t = (1 + t·s) dP` with a bounded mean-zero score `s`, and states
that no theorem there bridges this to `PathwiseDifferentiableAt` (all QMD paths).
This file bridges it instead to StatLean's selected-path notion
`NondominatedPathwiseDifferentiableAt`, for ONE class of submodels; the bridge to
all QMD paths stays absent.

van der Vaart (Asymptotic Statistics, §25.3) defines pathwise differentiability
of a functional RELATIVE TO A CHOSEN SET OF SUBMODELS: a tangent set of scores,
each realised by a differentiable-in-quadratic-mean path, and a continuous
linear map on its closed linear span that is the limit of the difference
quotients along those paths. For the nonparametric model his Example 25.16 uses
the paths `dP_t = (1 + t·g) dP` with `g` bounded (alongside the exponential
tilts). StatLean has that
definition, with the submodels selected explicitly:
`NondominatedPathwiseDifferentiableAt P C ψ` for a
`NondominatedTangentCone P` (a score set closed under nonnegative scaling, with
one selected QMD path per score).

WHAT IS PROVED.

  * `boundedScoreCone P` — the cone whose score set is the essentially bounded
    elements of `L²₀(P)` and whose selected path for a score `g` is StatLean's
    `boundedDensityPath g`: the curve `(1 + t·g)·P` for `|t|` below a positive
    radius, proved there to be a QMD path with score `g`.
  * `tangentSpace_boundedScoreCone` — the closed linear span of that score set
    is ALL of `L²₀(P)` (StatLean's `bounded_score_span_dense`).
  * `exists_bounded_representative` — every score of the cone has a measurable,
    POINTWISE bounded, integrable, mean-zero representative. This is the
    adapter between the a.e. classes StatLean's cone is made of and the honest
    functions `PsiDeriv.affinePath` is built from.
  * `tendsto_quotient_selectedPath` — a two-sided `HasDerivAt` at `0` along
    every bounded affine path gives the one-sided difference-quotient limit
    StatLean's definition asks for, along the cone's own selected paths.
  * `derivative_unique` — on any cone, the derivative of a
    `NondominatedPathwiseDifferentiableAt` is unique.
  * `isEIF_relative_to_boundedScorePaths` — THE BRIDGE: affine-path derivatives
    `dψ g` for every bounded score, together with "φ is the efficient influence
    function of `dψ` on `⊤`", give: ψ is pathwise differentiable at `P` relative
    to `boundedScoreCone P`; the tangent space of that cone is `⊤`; and φ is the
    efficient influence function of EVERY (hence the) pathwise derivative of ψ
    relative to that cone, which is `dψ`.

  * `isEIF_of_pathwiseDifferentiableAt` — a corollary: IF ψ is differentiable
    along all QMD paths (StatLean's `PathwiseDifferentiableAt P ⊤ ψ`, taken as a
    hypothesis and proved nowhere here), then φ is the efficient influence
    function of that derivative too.
  * `integrable_mul_bounded`, `affine_coordinateDensity_ne_zero` — per-score
    side conditions of affine-path derivative theorems that hold for EVERY
    bounded measurable score, so a certificate can discharge them instead of
    assuming them.

SCOPE AND LIMITS.

  * ONE PATH CLASS. The conclusion is differentiability relative to the
    bounded-score AFFINE paths `dP_t = (1 + t·g) dP`. Not covered: other paths
    with the same score (an exponential tilt, say), paths with an unbounded
    score, general QMD paths, and restricted models. It is not
    `Pathwise.PathwiseDifferentiableAt`, which quantifies over EVERY QMD path
    with score in the tangent space. The scores of the class are dense in
    `L²₀(P)`, which is why the efficient influence function relative to it is an
    element of the full nonparametric tangent space; density is a statement
    about the scores, not about the paths. Nothing here is a statement about an
    efficiency bound or about any estimator.
  * ONE-SIDED LIMITS. StatLean's selected-path definition asks for the right
    difference quotient (`t ↓ 0`), as van der Vaart's does. The hypothesis here
    is the two-sided `HasDerivAt`, which is stronger; the conclusion does not
    record the left limit.
  * FULL TANGENT SPACE ONLY. The derivative `dψ` is a functional on `⊤`. A
    restricted model needs a cone whose paths stay in the model, which is a
    different construction.
-/

namespace AutoEIF.BoundedScorePath

open MeasureTheory Filter Topology
open scoped ENNReal InnerProductSpace
open AsymptoticStatistics.Core
open AsymptoticStatistics.Core.Hilbert
open AsymptoticStatistics.Core.MassMethod
open AsymptoticStatistics.Core.NondominatedTangent
open AsymptoticStatistics.Core.NondominatedPathwise

variable {Ω : Type*} [MeasurableSpace Ω]

/-! ## The path class -/

/-- **The bounded-score cone.** Scores: the essentially bounded elements of
`L²₀(P)`. Selected path for a score `g`: StatLean's `boundedDensityPath g`,
whose curve is `(1 + t·g)·P` for `|t|` below a positive radius (see
`boundedScoreCone_curve`) and which StatLean proves is differentiable in
quadratic mean with score `g`.

This is the class of submodels of van der Vaart's Example 25.16. -/
noncomputable def boundedScoreCone (P : Measure Ω) [IsProbabilityMeasure P] :
    NondominatedTangentCone P where
  carrier := {g | IsEssBoundedMixtureScore g}
  carrier_nonempty := by
    refine ⟨0, 0, ?_⟩
    have h : (((0 : ↥(L2ZeroMean P)) : Lp ℝ 2 P) : Ω → ℝ) =ᵐ[P] 0 :=
      Lp.coeFn_zero ℝ 2 P
    filter_upwards [h] with ω hω
    simp
  nonneg_smul_mem := fun {a} _ {_} hg => IsEssBoundedMixtureScore.smul hg a
  selectedPath := fun g =>
    AsymptoticStatistics.Core.NondominatedQMDPath.QMDPath.toNondominatedQMDPath
      (boundedDensityPath g.1 g.2)
  selectedPath_score := fun _ => rfl

/-- The score set of the cone, spelled out: `g ∈ L²₀(P)` with `|g| ≤ M`
`P`-almost everywhere for some `M`. -/
theorem mem_boundedScoreCone_iff (P : Measure Ω) [IsProbabilityMeasure P]
    (g : ↥(L2ZeroMean P)) :
    g ∈ (boundedScoreCone P).carrier
      ↔ ∃ M : ℝ, ∀ᵐ ω ∂P, |((g : Lp ℝ 2 P) : Ω → ℝ) ω| ≤ M :=
  Iff.rfl

/-- The selected path of the cone, spelled out: on a genuine neighbourhood of
zero it is the affine path `dP_t = (1 + t·g) dP`. -/
theorem boundedScoreCone_curve (P : Measure Ω) [IsProbabilityMeasure P]
    (g : {g : ↥(L2ZeroMean P) // g ∈ (boundedScoreCone P).carrier}) :
    ∃ δ : ℝ, 0 < δ ∧ ∀ t : ℝ, |t| < δ →
      ((boundedScoreCone P).selectedPath g).curve t
        = P.withDensity (fun ω => ENNReal.ofReal
            (1 + t * (((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P) : Ω → ℝ) ω)) :=
  ⟨boundedDensityPath_truncRadius g.2, boundedDensityPath_truncRadius_pos g.2,
    fun _ ht => boundedDensityPath_curve_eq_withDensity g.1 g.2 ht⟩

/-- **The scores of the class are dense**: the closed linear span of the
bounded scores is all of `L²₀(P)`. -/
theorem tangentSpace_boundedScoreCone (P : Measure Ω) [IsProbabilityMeasure P] :
    tangentSpace (boundedScoreCone P) = ⊤ := by
  refine top_le_iff.mp ?_
  rw [← bounded_score_span_dense (P := P)]
  exact Submodule.topologicalClosure_mono
    (Submodule.span_mono fun _ hg => IsBoundedMixtureScore.toEss hg)

/-! ## From an a.e. class to an honest bounded function -/

/-- An element of `L²₀(P)` integrates to zero. -/
theorem integral_coe_eq_zero {P : Measure Ω} [IsProbabilityMeasure P]
    (g : ↥(L2ZeroMean P)) : ∫ ω, ((g : Lp ℝ 2 P) : Ω → ℝ) ω ∂P = 0 := by
  have h_mem : (g : Lp ℝ 2 P) ∈ L2ZeroMean P := g.2
  change (g : Lp ℝ 2 P) ∈ LinearMap.ker (integralL2 P).toLinearMap at h_mem
  rw [LinearMap.mem_ker] at h_mem
  have h_inner : ⟪oneL2 P, (g : Lp ℝ 2 P)⟫_ℝ = 0 := h_mem
  rw [MeasureTheory.L2.inner_def] at h_inner
  have h_one_ae : (oneL2 P : Ω → ℝ) =ᵐ[P] fun _ => (1 : ℝ) :=
    MemLp.coeFn_toLp (memLp_const (1 : ℝ))
  have h_int_eq :
      ∫ a, ⟪((oneL2 P : Lp ℝ 2 P) : Ω → ℝ) a, ((g : Lp ℝ 2 P) : Ω → ℝ) a⟫_ℝ ∂P
        = ∫ a, ((g : Lp ℝ 2 P) : Ω → ℝ) a ∂P := by
    apply integral_congr_ae
    filter_upwards [h_one_ae] with a ha
    have hcomm :
        ⟪((oneL2 P : Lp ℝ 2 P) : Ω → ℝ) a, ((g : Lp ℝ 2 P) : Ω → ℝ) a⟫_ℝ
          = ((g : Lp ℝ 2 P) : Ω → ℝ) a * ((oneL2 P : Lp ℝ 2 P) : Ω → ℝ) a := rfl
    rw [hcomm, ha, mul_one]
  rw [h_int_eq] at h_inner
  exact h_inner

/-- **Every score of the class has a pointwise bounded representative.**

An essentially bounded `g ∈ L²₀(P)` is an a.e. class; `PsiDeriv.affinePath`
needs a function, bounded at EVERY point. Truncating the canonical
representative outside its essential bound changes it on a null set only, so
the representative is still mean-zero and still represents `g`. -/
theorem exists_bounded_representative {P : Measure Ω} [IsProbabilityMeasure P]
    (g : ↥(L2ZeroMean P)) (hg : IsEssBoundedMixtureScore g) :
    ∃ (s : Ω → ℝ) (M : ℝ), 0 < M ∧ (∀ ω, |s ω| ≤ M) ∧ Measurable s
      ∧ Integrable s P ∧ ∫ ω, s ω ∂P = 0
      ∧ ((g : Lp ℝ 2 P) : Ω → ℝ) =ᵐ[P] s := by
  obtain ⟨M0, hM0⟩ := hg
  have hfm : Measurable ((g : Lp ℝ 2 P) : Ω → ℝ) :=
    (Lp.stronglyMeasurable (g : Lp ℝ 2 P)).measurable
  have hMpos : 0 < |M0| + 1 := by positivity
  let s : Ω → ℝ := fun ω =>
    if |((g : Lp ℝ 2 P) : Ω → ℝ) ω| ≤ |M0| + 1 then ((g : Lp ℝ 2 P) : Ω → ℝ) ω else 0
  have hsm : Measurable s :=
    Measurable.ite (measurableSet_le (continuous_abs.measurable.comp hfm) measurable_const)
      hfm measurable_const
  have hsb : ∀ ω, |s ω| ≤ |M0| + 1 := by
    intro ω
    by_cases h : |((g : Lp ℝ 2 P) : Ω → ℝ) ω| ≤ |M0| + 1
    · simp only [s, if_pos h]; exact h
    · simp only [s, if_neg h, abs_zero]; exact hMpos.le
  have hae : ((g : Lp ℝ 2 P) : Ω → ℝ) =ᵐ[P] s := by
    filter_upwards [hM0] with ω hω
    have h : |((g : Lp ℝ 2 P) : Ω → ℝ) ω| ≤ |M0| + 1 :=
      hω.trans ((le_abs_self M0).trans (by linarith))
    simp only [s, if_pos h]
  have hsint : Integrable s P :=
    Integrable.of_bound hsm.aestronglyMeasurable (|M0| + 1)
      (Eventually.of_forall fun ω => by simpa [Real.norm_eq_abs] using hsb ω)
  have hmean : ∫ ω, s ω ∂P = 0 := by
    rw [← integral_congr_ae hae]
    exact integral_coe_eq_zero g
  exact ⟨s, |M0| + 1, hMpos, hsb, hsm, hsint, hmean, hae⟩

/-- A bounded measurable factor keeps an integrable kernel integrable. This is
what turns the per-score moment conditions of an affine-path derivative theorem
(`Integrable (K·s)`) into consequences of the score-free one (`Integrable K`),
so that a certificate quantifying over the whole class assumes nothing about
individual scores. -/
theorem integrable_mul_bounded {P : Measure Ω} {K s : Ω → ℝ} {M : ℝ}
    (hK : Integrable K P) (hs : Measurable s) (hb : ∀ ω, |s ω| ≤ M) :
    Integrable (fun ω => K ω * s ω) P := by
  refine Integrable.mono' (hK.norm.const_mul M)
    (hK.aestronglyMeasurable.mul hs.aestronglyMeasurable)
    (Eventually.of_forall fun ω => ?_)
  rw [norm_mul, Real.norm_eq_abs (s ω), mul_comm]
  exact mul_le_mul_of_nonneg_right (hb ω) (norm_nonneg _)

/-- `a ∧ b` from `a` and `a → b`. Lets a certificate prove its affine-path
clause once and use it for the clause after it, without restating it. -/
theorem and_of_imp {a b : Prop} (ha : a) (hb : a → b) : a ∧ b := ⟨ha, hb ha⟩

/-- **A positive affine tilt has a positive coordinate density.**

For a measurable score bounded by `M` and `|t| < 1/M`, the tilted law
`Q = (1 + t·s)·P` and `P` are mutually absolutely continuous, so the density of
any coordinate's law under `Q` with respect to its law under `P` is positive and
finite `P`-almost everywhere. A derivative theorem that takes this
non-vanishing as a per-score hypothesis therefore assumes nothing about the
score beyond boundedness. -/
theorem affine_coordinateDensity_ne_zero {P : Measure Ω} [IsProbabilityMeasure P]
    {C : Type*} [MeasurableSpace C] {X : Ω → C} (hX : Measurable X)
    {s : Ω → ℝ} (hs : Measurable s) {M : ℝ} (hM : 0 < M) (hb : ∀ ω, |s ω| ≤ M)
    {t : ℝ} (ht : |t| < 1 / M) :
    ∀ᵐ ω ∂P,
      ((((P.withDensity (fun ω => ENNReal.ofReal (1 + t * s ω))).map X).rnDeriv
        (P.map X)) (X ω)).toReal ≠ 0 := by
  have hpos : ∀ ω, 0 < 1 + t * s ω := by
    intro ω
    have h1 : |t * s ω| < 1 := by
      rw [abs_mul]
      calc |t| * |s ω| ≤ |t| * M := mul_le_mul_of_nonneg_left (hb ω) (abs_nonneg t)
        _ < (1 / M) * M := mul_lt_mul_of_pos_right ht hM
        _ = 1 := by field_simp
    have := neg_lt_of_abs_lt h1
    linarith
  have hmeas : Measurable (fun ω => ENNReal.ofReal (1 + t * s ω)) :=
    (measurable_const.add (measurable_const.mul hs)).ennreal_ofReal
  have hsint : Integrable s P :=
    Integrable.of_bound hs.aestronglyMeasurable M
      (Eventually.of_forall fun ω => by simpa [Real.norm_eq_abs] using hb ω)
  have hdint : Integrable (fun ω => 1 + t * s ω) P :=
    (integrable_const 1).add (hsint.const_mul t)
  haveI : IsFiniteMeasure (P.withDensity (fun ω => ENNReal.ofReal (1 + t * s ω))) :=
    isFiniteMeasure_withDensity_ofReal hdint.hasFiniteIntegral
  have hPQ : P ≪ P.withDensity (fun ω => ENNReal.ofReal (1 + t * s ω)) :=
    withDensity_absolutelyContinuous' hmeas.aemeasurable
      (Eventually.of_forall fun ω => by
        simpa [ENNReal.ofReal_eq_zero, not_le] using hpos ω)
  have hmap : P.map X ≪ (P.withDensity (fun ω => ENNReal.ofReal (1 + t * s ω))).map X :=
    hPQ.map hX
  have hpos' := Measure.rnDeriv_pos' hmap
  have hfin := Measure.rnDeriv_lt_top
    ((P.withDensity (fun ω => ENNReal.ofReal (1 + t * s ω))).map X) (P.map X)
  have hboth : ∀ᵐ x ∂(P.map X),
      ((((P.withDensity (fun ω => ENNReal.ofReal (1 + t * s ω))).map X).rnDeriv
        (P.map X)) x).toReal ≠ 0 := by
    filter_upwards [hpos', hfin] with x h1 h2
    exact (ENNReal.toReal_pos h1.ne' h2.ne).ne'
  exact ae_of_ae_map hX.aemeasurable hboth

/-! ## The difference quotient along the selected paths -/

/-- **Affine-path derivatives give the selected-path difference quotients.**

`hderiv` is the statement a generated certificate proves about its own Ψ: for
every tangent vector `g` and every measurable, pointwise bounded, integrable,
mean-zero function `s` representing it, `t ↦ ψ((1 + t·s)·P)` has derivative
`dψ g` at zero. The conclusion is StatLean's `derivative_spec` for the
bounded-score cone: the right difference quotient along the cone's OWN selected
path converges to `dψ g`.

Three adapters, each a lemma above or a Mathlib fact: the selected curve is the
affine path on a neighbourhood of zero; the a.e. class has a bounded
representative, and equal-a.e. densities give equal measures; `HasDerivAt` is
the two-sided slope limit, restricted here to `t ↓ 0`. -/
theorem tendsto_quotient_selectedPath (P : Measure Ω) [IsProbabilityMeasure P]
    (ψ : Measure Ω → ℝ) (dψ : ↥(⊤ : Submodule ℝ ↥(L2ZeroMean P)) →L[ℝ] ℝ)
    (hderiv : ∀ (g : ↥(⊤ : Submodule ℝ ↥(L2ZeroMean P))) (s : Ω → ℝ),
      (((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P) : Ω → ℝ) =ᵐ[P] s →
      ∀ M : ℝ, 0 < M → (∀ ω, |s ω| ≤ M) → Measurable s → Integrable s P →
      ∫ ω, s ω ∂P = 0 →
      HasDerivAt
        (fun t : ℝ => ψ (P.withDensity (fun ω => ENNReal.ofReal (1 + t * s ω))))
        (dψ g) 0)
    (g : {g : ↥(L2ZeroMean P) // g ∈ (boundedScoreCone P).carrier}) :
    Tendsto
      (fun t : ℝ => (ψ (((boundedScoreCone P).selectedPath g).curve t) - ψ P) / t)
      (nhdsWithin 0 (Set.Ioi 0))
      (nhds (dψ ⟨(g : ↥(L2ZeroMean P)), Submodule.mem_top⟩)) := by
  obtain ⟨s, M, hM, hsb, hsm, hsint, hmean, hae⟩ :=
    exists_bounded_representative g.1 g.2
  have hd := hderiv ⟨g.1, Submodule.mem_top⟩ s hae M hM hsb hsm hsint hmean
  have hslope := hasDerivAt_iff_tendsto_slope_zero.mp hd
  have hsub : nhdsWithin (0 : ℝ) (Set.Ioi 0) ≤ nhdsWithin (0 : ℝ) {0}ᶜ :=
    nhdsWithin_mono _ fun t ht => ne_of_gt ht
  have h0 : P.withDensity (fun ω => ENNReal.ofReal (1 + (0 : ℝ) * s ω)) = P := by
    simp
  have hev : ∀ᶠ t in nhdsWithin (0 : ℝ) (Set.Ioi 0),
      |t| < boundedDensityPath_truncRadius g.2 := by
    have hball : ∀ᶠ t in nhds (0 : ℝ), |t| < boundedDensityPath_truncRadius g.2 := by
      filter_upwards [Metric.ball_mem_nhds (0 : ℝ)
        (boundedDensityPath_truncRadius_pos g.2)] with t ht
      simpa [Real.dist_eq] using ht
    exact hball.filter_mono nhdsWithin_le_nhds
  refine Tendsto.congr' ?_ (hslope.mono_left hsub)
  filter_upwards [hev] with t ht
  have hcurve : ((boundedScoreCone P).selectedPath g).curve t
      = P.withDensity (fun ω => ENNReal.ofReal (1 + t * s ω)) := by
    have h1 : ((boundedScoreCone P).selectedPath g).curve t
        = P.withDensity (fun ω => ENNReal.ofReal
            (1 + t * (((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P) : Ω → ℝ) ω)) :=
      boundedDensityPath_curve_eq_withDensity g.1 g.2 ht
    rw [h1]
    apply withDensity_congr_ae
    filter_upwards [hae] with ω hω
    rw [hω]
  simp only [zero_add, smul_eq_mul]
  rw [hcurve, h0]
  ring

/-- **ψ is pathwise differentiable at `P` relative to the bounded-score
affine paths**, with derivative `dψ` (read on the cone's tangent space, which is `⊤`).

A structure, in StatLean's own vocabulary, built from the affine-path
derivatives. -/
noncomputable def pathwiseDifferentiableAt (P : Measure Ω) [IsProbabilityMeasure P]
    (ψ : Measure Ω → ℝ) (dψ : ↥(⊤ : Submodule ℝ ↥(L2ZeroMean P)) →L[ℝ] ℝ)
    (hderiv : ∀ (g : ↥(⊤ : Submodule ℝ ↥(L2ZeroMean P))) (s : Ω → ℝ),
      (((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P) : Ω → ℝ) =ᵐ[P] s →
      ∀ M : ℝ, 0 < M → (∀ ω, |s ω| ≤ M) → Measurable s → Integrable s P →
      ∫ ω, s ω ∂P = 0 →
      HasDerivAt
        (fun t : ℝ => ψ (P.withDensity (fun ω => ENNReal.ofReal (1 + t * s ω))))
        (dψ g) 0) :
    NondominatedPathwiseDifferentiableAt P (boundedScoreCone P) ψ where
  derivative := dψ.comp
    ((tangentSpace (boundedScoreCone P)).subtypeL.codRestrict
      (⊤ : Submodule ℝ ↥(L2ZeroMean P)) fun _ => Submodule.mem_top)
  derivative_spec := fun g => tendsto_quotient_selectedPath P ψ dψ hderiv g

/-! ## Uniqueness of the derivative -/

/-- **The pathwise derivative relative to a cone is unique.** Two derivatives
agree on every selected score, because both are the limit of the same
difference quotient; a continuous linear map vanishing on the scores vanishes
on their closed linear span. -/
theorem derivative_unique {P : Measure Ω} [IsProbabilityMeasure P]
    (C : NondominatedTangentCone P) {ψ : Measure Ω → ℝ}
    (h₁ h₂ : NondominatedPathwiseDifferentiableAt P C ψ) :
    h₁.derivative = h₂.derivative := by
  have hcar : ∀ g : {g : ↥(L2ZeroMean P) // g ∈ C.carrier},
      (h₁.derivative - h₂.derivative) ⟨g, selected_mem_tangentSpace C g⟩ = 0 := by
    intro g
    have h := tendsto_nhds_unique (h₁.derivative_spec g) (h₂.derivative_spec g)
    rw [ContinuousLinearMap.sub_apply, h, sub_self]
  let K : Submodule ℝ ↥(L2ZeroMean P) :=
    (LinearMap.ker (h₁.derivative - h₂.derivative).toLinearMap).map
      (tangentSpace C).subtype
  have hKclosed : IsClosed (K : Set ↥(L2ZeroMean P)) := by
    have hker : IsClosed
        (LinearMap.ker (h₁.derivative - h₂.derivative).toLinearMap :
          Set ↥(tangentSpace C)) :=
      (h₁.derivative - h₂.derivative).isClosed_ker
    have hemb : Topology.IsClosedEmbedding
        ((↑) : ↥(tangentSpace C) → ↥(L2ZeroMean P)) :=
      (Submodule.isClosed_topologicalClosure _).isClosedEmbedding_subtypeVal
    have himg := hemb.isClosedMap _ hker
    have hset : (K : Set ↥(L2ZeroMean P))
        = ((↑) : ↥(tangentSpace C) → ↥(L2ZeroMean P)) ''
            (LinearMap.ker (h₁.derivative - h₂.derivative).toLinearMap :
              Set ↥(tangentSpace C)) := by
      ext x
      simp [K]
    rw [hset]
    exact himg
  have hspan : Submodule.span ℝ C.carrier ≤ K := by
    refine Submodule.span_le.mpr ?_
    intro g hg
    exact ⟨⟨g, selected_mem_tangentSpace C ⟨g, hg⟩⟩, hcar ⟨g, hg⟩, rfl⟩
  have hle : tangentSpace C ≤ K :=
    Submodule.topologicalClosure_minimal _ hspan hKclosed
  ext x
  obtain ⟨y, hy, hyx⟩ := hle x.2
  have hxy : y = x := Subtype.ext hyx
  rw [hxy] at hy
  have h0 : (h₁.derivative - h₂.derivative) x = 0 := hy
  rw [ContinuousLinearMap.sub_apply] at h0
  linarith

/-! ## The bridge -/

/-- **End to end, relative to the bounded-score affine paths.**

Hypotheses, both of which a generated certificate proves about its own objects:

* `hφ` — φ is the efficient influence function of the continuous linear
  functional `dψ` on the full tangent space `⊤ = L²₀(P)`;
* `hderiv` — along every affine path `dP_t = (1 + t·s) dP` whose score `s` is
  measurable, pointwise bounded, integrable and mean-zero, the functional ψ
  itself has derivative `dψ g` at zero, `g` being the tangent vector `s`
  represents.

Conclusion, in StatLean's vocabulary:

1. ψ is pathwise differentiable at `P` relative to `boundedScoreCone P`
   (`NondominatedPathwiseDifferentiableAt`, van der Vaart §25.3 with the
   submodels of Example 25.16);
2. the tangent space of that cone is all of `L²₀(P)`;
3. for EVERY such pathwise derivative — there is exactly one, by
   `derivative_unique` — φ is its efficient influence function, and the
   derivative is `dψ`.

The path class is named in the statement. This is not differentiability along
all QMD paths. -/
theorem isEIF_relative_to_boundedScorePaths
    (P : Measure Ω) [IsProbabilityMeasure P] (ψ : Measure Ω → ℝ)
    (dψ : ↥(⊤ : Submodule ℝ ↥(L2ZeroMean P)) →L[ℝ] ℝ) (φ : ↥(L2ZeroMean P))
    (hφ : Pathwise.IsEfficientInfluenceFunction P
      (⊤ : Submodule ℝ ↥(L2ZeroMean P)) dψ φ)
    (hderiv : ∀ (g : ↥(⊤ : Submodule ℝ ↥(L2ZeroMean P))) (s : Ω → ℝ),
      (((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P) : Ω → ℝ) =ᵐ[P] s →
      ∀ M : ℝ, 0 < M → (∀ ω, |s ω| ≤ M) → Measurable s → Integrable s P →
      ∫ ω, s ω ∂P = 0 →
      HasDerivAt
        (fun t : ℝ => ψ (P.withDensity (fun ω => ENNReal.ofReal (1 + t * s ω))))
        (dψ g) 0) :
    Nonempty (NondominatedPathwiseDifferentiableAt P (boundedScoreCone P) ψ)
    ∧ tangentSpace (boundedScoreCone P) = ⊤
    ∧ ∀ hpd : NondominatedPathwiseDifferentiableAt P (boundedScoreCone P) ψ,
        Pathwise.IsEfficientInfluenceFunction P
          (tangentSpace (boundedScoreCone P)) hpd.derivative φ
        ∧ ∀ g : ↥(tangentSpace (boundedScoreCone P)),
            hpd.derivative g = dψ ⟨(g : ↥(L2ZeroMean P)), Submodule.mem_top⟩ := by
  refine ⟨⟨pathwiseDifferentiableAt P ψ dψ hderiv⟩,
    tangentSpace_boundedScoreCone P, ?_⟩
  intro hpd
  have hu : hpd.derivative = (pathwiseDifferentiableAt P ψ dψ hderiv).derivative :=
    derivative_unique _ hpd _
  have hval : ∀ g : ↥(tangentSpace (boundedScoreCone P)),
      hpd.derivative g = dψ ⟨(g : ↥(L2ZeroMean P)), Submodule.mem_top⟩ := by
    intro g
    rw [hu]
    rfl
  refine ⟨⟨?_, ?_⟩, hval⟩
  · intro g
    rw [hval g]
    exact hφ.1 ⟨(g : ↥(L2ZeroMean P)), Submodule.mem_top⟩
  · rw [tangentSpace_boundedScoreCone P]
    exact Submodule.mem_top

/-- **If ψ happens to be differentiable along ALL QMD paths, its efficient
influence function is φ.**

A corollary, not the certificate's claim: nothing here proves the hypothesis
`hall`, and for many targets it is false without further conditions (the mean
of an unbounded outcome is not differentiable along every QMD path). What it
says is that the bounded-score class already determines the answer: any
derivative StatLean's all-paths `PathwiseDifferentiableAt P ⊤ ψ` could have
must agree with `dψ` on the bounded scores, hence everywhere. -/
theorem isEIF_of_pathwiseDifferentiableAt
    (P : Measure Ω) [IsProbabilityMeasure P] (ψ : Measure Ω → ℝ)
    (dψ : ↥(⊤ : Submodule ℝ ↥(L2ZeroMean P)) →L[ℝ] ℝ) (φ : ↥(L2ZeroMean P))
    (hφ : Pathwise.IsEfficientInfluenceFunction P
      (⊤ : Submodule ℝ ↥(L2ZeroMean P)) dψ φ)
    (hderiv : ∀ (g : ↥(⊤ : Submodule ℝ ↥(L2ZeroMean P))) (s : Ω → ℝ),
      (((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P) : Ω → ℝ) =ᵐ[P] s →
      ∀ M : ℝ, 0 < M → (∀ ω, |s ω| ≤ M) → Measurable s → Integrable s P →
      ∫ ω, s ω ∂P = 0 →
      HasDerivAt
        (fun t : ℝ => ψ (P.withDensity (fun ω => ENNReal.ofReal (1 + t * s ω))))
        (dψ g) 0)
    (hall : Pathwise.PathwiseDifferentiableAt P
      (⊤ : Submodule ℝ ↥(L2ZeroMean P)) ψ) :
    Pathwise.IsEfficientInfluenceFunction P
      (⊤ : Submodule ℝ ↥(L2ZeroMean P)) hall.derivative φ := by
  let hnd : NondominatedPathwiseDifferentiableAt P (boundedScoreCone P) ψ :=
    { derivative := hall.derivative.comp
        ((tangentSpace (boundedScoreCone P)).subtypeL.codRestrict
          (⊤ : Submodule ℝ ↥(L2ZeroMean P)) fun _ => Submodule.mem_top)
      derivative_spec := fun g => by
        have h := hall.derivative_spec (boundedDensityPath g.1 g.2) Submodule.mem_top
        have hsub : nhdsWithin (0 : ℝ) (Set.Ioi 0) ≤ nhdsWithin (0 : ℝ) {0}ᶜ :=
          nhdsWithin_mono _ fun t ht => ne_of_gt ht
        exact h.mono_left hsub }
  have key := (isEIF_relative_to_boundedScorePaths P ψ dψ φ hφ hderiv).2.2 hnd
  refine ⟨?_, Submodule.mem_top⟩
  intro g
  have hg : (g : ↥(L2ZeroMean P)) ∈ tangentSpace (boundedScoreCone P) := by
    rw [tangentSpace_boundedScoreCone P]
    exact Submodule.mem_top
  exact key.1.1 ⟨(g : ↥(L2ZeroMean P)), hg⟩


end AutoEIF.BoundedScorePath
-- ===== END BOUNDED-SCORE BRIDGE =====

-- ===== BEGIN default certificate, verbatim minus `import` lines (source file sha256 a5e40c0b564a4e841345c86027cc5b72ab080ab61223c71ee9cfc714ca0354e0) =====
/-
  AUTOMATICALLY GENERATED BY AutoEIF — DO NOT EDIT BY HAND.

  Estimand      : Ψ_δ(P) = E_X[(δπ(X)μ₁ + (1−π(X))μ₀)/(δπ(X) + 1 − π(X))], π = E[A | X], μ_a = E[Y | A=a, X], δ = delta (symbolic, > 0)  (incremental propensity score intervention)
  Model         : nonparametric model on observation (Y, A, X); T = L²₀(P) (full; locally nonparametric model)
  Proof route   : incremental_propensity_mean
  StatLean rev  : 0e16c01ad98bfc76110491598c334ce8aec273ee

  Canonical candidate (IR S-expression):
    (* (+ (* (^ (nuisance pi (obs X)) 2) (^ (param delta) 2) (const -1/1) (param psi_plug)) (* (^ (nuisance pi (obs X)) 2) (^ (param delta) 2) (nuisance mu1 (obs X))) (* (^ (nuisance pi (obs X)) 2) (const -1/1) (nuisance mu0 (obs X)) (param delta)) (* (^ (nuisance pi (obs X)) 2) (const -1/1) (nuisance mu1 (obs X)) (param delta)) (* (^ (nuisance pi (obs X)) 2) (const -1/1) (param psi_plug)) (* (^ (nuisance pi (obs X)) 2) (const 2/1) (param delta) (param psi_plug)) (* (^ (nuisance pi (obs X)) 2) (nuisance mu0 (obs X))) (* (^ (param delta) 2) (const -1/1) (nuisance mu1 (obs X)) (nuisance pi (obs X)) (obs A)) (* (^ (param delta) 2) (nuisance pi (obs X)) (obs A) (obs Y)) (* (const -1/1) (nuisance mu0 (obs X)) (nuisance pi (obs X)) (obs A)) (* (const -1/1) (nuisance mu0 (obs X)) (nuisance pi (obs X))) (* (const -1/1) (nuisance mu0 (obs X)) (obs A) (param delta)) (* (const -1/1) (nuisance pi (obs X)) (obs Y)) (* (const -1/1) (obs A) (obs Y)) (* (const -1/1) (param psi_plug)) (* (const -2/1) (nuisance pi (obs X)) (obs A) (obs Y) (param delta)) (* (const -2/1) (nuisance pi (obs X)) (param delta) (param psi_plug)) (* (const 2/1) (nuisance pi (obs X)) (param psi_plug)) (* (nuisance mu0 (obs X)) (nuisance pi (obs X)) (obs A) (param delta)) (* (nuisance mu0 (obs X)) (nuisance pi (obs X)) (param delta)) (* (nuisance mu0 (obs X)) (obs A)) (* (nuisance mu1 (obs X)) (nuisance pi (obs X)) (obs A) (param delta)) (* (nuisance pi (obs X)) (obs A) (obs Y)) (* (nuisance pi (obs X)) (obs Y) (param delta)) (* (obs A) (obs Y) (param delta)) (obs Y)) (^ (+ (* (^ (nuisance pi (obs X)) 2) (^ (param delta) 2)) (* (^ (nuisance pi (obs X)) 2) (const -2/1) (param delta)) (* (const -2/1) (nuisance pi (obs X))) (* (const 2/1) (nuisance pi (obs X)) (param delta)) (^ (nuisance pi (obs X)) 2) (const 1/1)) -1))

  Candidate hash (SHA-256): 01f50185e954e6584753ed5e97d04e4165a6cd7700c530f68a7cdb7d0f189142

  The Lean term below is RENDERED from the canonical IR above rather
  than transcribed, so the two were produced together by one generator
  in one run. This records how the file was made; it is a comment and
  the kernel never reads it.

  What ties the definition to the term above is the structural binding
  the audit elaborates OUTSIDE this artifact, where the route supplies
  one. The report records whether that happened, as `candidate_bound`.
-/

open MeasureTheory
open AsymptoticStatistics.Core
open AsymptoticStatistics.Core.Hilbert
open scoped ENNReal

/-
# The analytic core, and the certificate, for the incremental propensity
  score intervention

The parameter (Kennedy 2019) is, for a binary treatment `A`, covariates `X`, an
odds-ratio shift `δ > 0` and `π(x) = P(A = 1 | X = x)`,

    ψ_δ(P) = E_P[ (δ π(X) μ₁(X) + (1 − π(X)) μ₀(X)) / D(X) ],
    D(x)   = δ π(x) + 1 − π(x),

and the compiled derivative's representer is

    K = δ/D · A (Y − μ₁) + 1/D · (1 − A)(Y − μ₀)            (weighted residuals)
        + δ (μ₁ − μ₀)(A − π) / D²                            (the propensity term)
        + (δ π μ₁ + (1 − π) μ₀) / D                          (the plug-in).

## What is proved here

* `D_pos` — `D > 0` whenever `δ > 0` and `0 ≤ π ≤ 1`. NO positivity of `π` is
  needed: the weights `δ/D`, `1/D`, `δ/D²` are bounded by `(δ+1)`,
  `(δ+1)/δ` and `δ((δ+1)/δ)²` (`w1_abs_le`, `w0_abs_le`, `w2_abs_le`).
* the two arm blocks and the propensity block are `L²` and mean zero, through
  ONE generic lemma (`weighted_residual_memLp_and_mean_zero`): a bounded,
  sub-σ-algebra-measurable weight times a conditionally centred residual. The
  arms are centred given `σ(X, A)` by the regression identities; the propensity
  block is centred given `σ(X)` by `E[A | σ(X)] = π`, pulled through the
  `σ(X)`-measurable factor `μ₁ − μ₀` (`chain_condExp`);
* `hRepr_memLp`, `hRepr_integral` — `K ∈ L²(P)` and `∫ K dP = ψ_δ(P)`;
* `incremental_propensity_isEIF` — the headline, from StatLean's
  `EIF.candidate_isEIF_of_full_tangent`;
* `hRepr_at_one`, `psi_at_one`, `candidateRaw_at_one` — at `δ = 1` the WHOLE
  representer is `Y` (an identity in `ℝ`, no hypothesis), so `ψ₁ = E[Y]` and the
  candidate is `Y − E[Y]`, proved rather than matched term by term.

## Scope — `docs/trust-model.md`

Lean verification begins at the compiled derivative. `hRepr` is the
representer the symbolic layer compiled (the law-dependent policy's
chain term included); nothing here re-proves that it is the Gâteaux derivative
of `ψ_δ`. The conclusion is the EIF property relative to that derivative and
the full nonparametric tangent space.

## What is NOT here

No hypothesis mentions an influence function, a candidate, a tangent space or
efficiency. No positivity hypothesis on `π` either: `0 ≤ π ≤ 1` is what a
probability is. The generic lemmas of §2 are `AutoEIF.SelectedMaximum`'s,
restated, because generated certificates inline their prelude's text, so
it must stand alone.

## Binder order

As in `SelectedMaximum.lean`: `{m m₀ : MeasurableSpace Ω}` with the ambient
`m₀` last, and every measure written `Measure[m₀] Ω`, so StatLean's
`CandidateIF P` / `L2ZeroMean P` synthesize the ambient σ-algebra.
-/

open MeasureTheory
open AsymptoticStatistics.Core
open AsymptoticStatistics.Core.Hilbert
open scoped ENNReal InnerProductSpace

namespace AutoEIF.IncrementalPropensity

/-! ## §1 The shift's denominator is bounded below, without positivity -/

theorem D_pos {δ p : ℝ} (hδ : 0 < δ) (h0 : 0 ≤ p) (h1 : p ≤ 1) :
    0 < δ * p + 1 - p := by
  rcases eq_or_lt_of_le h1 with h | h
  · rw [h]; linarith
  · nlinarith [mul_nonneg hδ.le h0]

/-- `δ ≤ (δ + 1)·D`: the one inequality every weight bound below reduces to. -/
theorem delta_le {δ p : ℝ} (hδ : 0 < δ) (h0 : 0 ≤ p) (h1 : p ≤ 1) :
    δ ≤ (δ + 1) * (δ * p + 1 - p) := by
  nlinarith [mul_nonneg (sub_nonneg.mpr h1) zero_le_one, mul_nonneg (sq_nonneg δ) h0,
    mul_nonneg hδ.le h0]

/-! ## §2 Generic analytic lemmas (restated from `AutoEIF.SelectedMaximum`) -/

-- `mX` (σ(X)) and `m` (σ(X,A)) are declared BEFORE the ambient `m₀`, so `m₀` is
-- the last local `MeasurableSpace` and instance search never picks a sub-σ-algebra.
variable {Ω : Type*} {mX m m₀ : MeasurableSpace Ω}

/-- A bounded factor times an `L²` factor is `L²`. -/
theorem memLp2_mul_of_bounded {P : Measure[m₀] Ω} {W U : Ω → ℝ} {C : ℝ}
    (hWm : AEStronglyMeasurable W P) (hb : ∀ᵐ ω ∂P, |W ω| ≤ C)
    (hU : MemLp U 2 P) : MemLp (fun ω => W ω * U ω) 2 P := by
  refine MemLp.mono (hU.const_mul C) (hWm.mul hU.aestronglyMeasurable) ?_
  filter_upwards [hb] with ω hω
  have h1 : ‖W ω * U ω‖ = |W ω| * |U ω| := by simp [Real.norm_eq_abs]
  have h2 : ‖C * U ω‖ = |C| * |U ω| := by simp [Real.norm_eq_abs]
  rw [h1, h2]
  exact mul_le_mul_of_nonneg_right (le_trans hω (le_abs_self C)) (abs_nonneg _)

theorem resid_condExp_eq_zero {P : Measure[m₀] Ω} [IsProbabilityMeasure P]
    (hm : m ≤ m₀) {RY Ry : Ω → ℝ}
    (hRYint : Integrable RY P) (hRyint : Integrable Ry P)
    (hRySM : StronglyMeasurable[m] Ry)
    (hnuis : P[RY | m] =ᵐ[P] Ry) :
    P[fun ω => RY ω - Ry ω | m] =ᵐ[P] 0 := by
  have hsub : P[fun ω => RY ω - Ry ω | m] =ᵐ[P] P[RY | m] - P[Ry | m] :=
    condExp_sub hRYint hRyint m
  have hself : P[Ry | m] = Ry := condExp_of_stronglyMeasurable hm hRySM hRyint
  filter_upwards [hsub, hnuis] with ω e1 e2
  rw [e1]
  simp only [Pi.sub_apply, hself, e2]
  simp

theorem integral_mul_eq_zero_of_condExp_eq_zero {P : Measure[m₀] Ω}
    [IsProbabilityMeasure P] (hm : m ≤ m₀) {W U : Ω → ℝ}
    (hWm : StronglyMeasurable[m] W) (hU : Integrable U P)
    (hWU : Integrable (fun ω => W ω * U ω) P)
    (hUc : P[U | m] =ᵐ[P] 0) :
    ∫ ω, W ω * U ω ∂P = 0 := by
  have h1 : ∫ ω, (P[fun ω => W ω * U ω | m]) ω ∂P = ∫ ω, W ω * U ω ∂P :=
    integral_condExp hm
  have h2 : P[fun ω => W ω * U ω | m] =ᵐ[P] fun ω => W ω * (P[U | m]) ω :=
    condExp_mul_of_stronglyMeasurable_left hWm hWU hU
  rw [← h1, integral_congr_ae h2]
  have h3 : (fun ω => W ω * (P[U | m]) ω) =ᵐ[P] fun _ => (0 : ℝ) := by
    filter_upwards [hUc] with ω hω
    simp only [Pi.zero_apply] at hω
    simp [hω]
  rw [integral_congr_ae h3]
  simp

theorem weighted_residual_memLp_and_mean_zero {P : Measure[m₀] Ω}
    [IsProbabilityMeasure P] (hm : m ≤ m₀)
    {W RY Ry : Ω → ℝ} {C : ℝ}
    (hWm : StronglyMeasurable[m] W) (hb : ∀ᵐ ω ∂P, |W ω| ≤ C)
    (hRySM : StronglyMeasurable[m] Ry)
    (hRY2 : MemLp RY 2 P)
    (hnuis : P[RY | m] =ᵐ[P] Ry) :
    MemLp (fun ω => W ω * (RY ω - Ry ω)) 2 P
      ∧ ∫ ω, W ω * (RY ω - Ry ω) ∂P = 0 := by
  have hRy2 : MemLp Ry 2 P := MemLp.ae_eq hnuis (hRY2.condExp (m := m))
  have hU2 : MemLp (fun ω => RY ω - Ry ω) 2 P := hRY2.sub hRy2
  have hWU2 : MemLp (fun ω => W ω * (RY ω - Ry ω)) 2 P :=
    memLp2_mul_of_bounded ((hWm.mono hm).aestronglyMeasurable) hb hU2
  refine ⟨hWU2, ?_⟩
  have hUint : Integrable (fun ω => RY ω - Ry ω) P := hU2.integrable (by norm_num)
  have hWUint : Integrable (fun ω => W ω * (RY ω - Ry ω)) P :=
    hWU2.integrable (by norm_num)
  have hUc : P[fun ω => RY ω - Ry ω | m] =ᵐ[P] 0 :=
    resid_condExp_eq_zero hm (hRY2.integrable (by norm_num))
      (hRy2.integrable (by norm_num)) hRySM hnuis
  exact integral_mul_eq_zero_of_condExp_eq_zero hm hWm hUint hWUint hUc

/-! ## §3 The incremental-propensity objects -/

/-- `D = δπ + 1 − π`. -/
noncomputable def Dd (δ : ℝ) (pi : Ω → ℝ) : Ω → ℝ := fun ω => δ * pi ω + 1 - pi ω

/-- Arm-1 weight `δ/D` (= the shifted propensity over `π`, with `π` cancelled). -/
noncomputable def w1 (δ : ℝ) (pi : Ω → ℝ) : Ω → ℝ := fun ω => δ * (Dd δ pi ω)⁻¹

/-- Arm-0 weight `1/D`. -/
noncomputable def w0 (δ : ℝ) (pi : Ω → ℝ) : Ω → ℝ := fun ω => (Dd δ pi ω)⁻¹

/-- Propensity-term weight `δ/D²` -- the derivative of the shifted propensity
with respect to `π`. -/
noncomputable def w2 (δ : ℝ) (pi : Ω → ℝ) : Ω → ℝ :=
  fun ω => δ * ((Dd δ pi ω)⁻¹ * (Dd δ pi ω)⁻¹)

noncomputable def arm1 (δ : ℝ) (pi A Y mu1 : Ω → ℝ) : Ω → ℝ :=
  fun ω => w1 δ pi ω * (A ω * Y ω - A ω * mu1 ω)

noncomputable def arm0 (δ : ℝ) (pi A Y mu0 : Ω → ℝ) : Ω → ℝ :=
  fun ω => w0 δ pi ω * ((1 - A ω) * Y ω - (1 - A ω) * mu0 ω)

/-- The propensity (law-dependent policy) term `δ(μ₁ − μ₀)(A − π)/D²`. -/
noncomputable def chain (δ : ℝ) (pi A mu1 mu0 : Ω → ℝ) : Ω → ℝ :=
  fun ω => w2 δ pi ω * ((mu1 ω - mu0 ω) * A ω - (mu1 ω - mu0 ω) * pi ω)

/-- The plug-in `m_δ = (δπμ₁ + (1−π)μ₀)/D`. -/
noncomputable def plug (δ : ℝ) (pi mu1 mu0 : Ω → ℝ) : Ω → ℝ :=
  fun ω => (w1 δ pi ω * pi ω) * mu1 ω + (w0 δ pi ω * (1 - pi ω)) * mu0 ω

/-- **The compiled derivative's representer.** Built from the ESTIMAND's
nuisances, never from a candidate. -/
noncomputable def hRepr (δ : ℝ) (pi A Y mu1 mu0 : Ω → ℝ) : Ω → ℝ :=
  fun ω => arm1 δ pi A Y mu1 ω + arm0 δ pi A Y mu0 ω + chain δ pi A mu1 mu0 ω
    + plug δ pi mu1 mu0 ω

/-- `ψ_δ(P) = E_P[m_δ]`. -/
noncomputable def psi (P : Measure[m₀] Ω) (δ : ℝ) (pi mu1 mu0 : Ω → ℝ) : ℝ :=
  ∫ ω, plug δ pi mu1 mu0 ω ∂P

noncomputable def candidateRaw (P : Measure[m₀] Ω) (δ : ℝ) (pi A Y mu1 mu0 : Ω → ℝ) :
    Ω → ℝ :=
  fun ω => hRepr δ pi A Y mu1 mu0 ω - psi P δ pi mu1 mu0

/-! ## §4 The hypotheses

Every field constrains the law `P`, the two sub-σ-algebras or the registered
nuisance symbols. `sXA` plays `σ(X, A)` and `sX` plays `σ(X)`; they are
explicit parameters named apart from the section variables `m`, `mX`. -/
structure IPSILaw (P : Measure[m₀] Ω) (sXA sX : MeasurableSpace Ω)
    (δ : ℝ) (pi A Y mu1 mu0 : Ω → ℝ) : Prop where
  sigmaXA_le : sXA ≤ m₀
  sigmaX_le : sX ≤ sXA
  A_meas : StronglyMeasurable[sXA] A
  pi_meas : StronglyMeasurable[sX] pi
  mu1_meas : StronglyMeasurable[sX] mu1
  mu0_meas : StronglyMeasurable[sX] mu0
  /-- `A` is a binary treatment. -/
  A_binary : ∀ ω, A ω = 0 ∨ A ω = 1
  /-- `π` is a probability (no positivity: `π` may be `0` or `1`). -/
  pi_unit : ∀ ω, 0 ≤ pi ω ∧ pi ω ≤ 1
  delta_pos : 0 < δ
  armY1_L2 : MemLp (fun ω => A ω * Y ω) 2 P
  armY0_L2 : MemLp (fun ω => (1 - A ω) * Y ω) 2 P
  mu1_L2 : MemLp mu1 2 P
  mu0_L2 : MemLp mu0 2 P
  /-- The registered propensity IS `E[A | σ(X)]`. -/
  nuisance_pi : P[A | sX] =ᵐ[P] pi
  /-- `E[A·Y | σ(X,A)] = A·μ₁`. -/
  nuisance1 : P[fun ω => A ω * Y ω | sXA] =ᵐ[P] fun ω => A ω * mu1 ω
  /-- `E[(1−A)·Y | σ(X,A)] = (1−A)·μ₀`. -/
  nuisance0 : P[fun ω => (1 - A ω) * Y ω | sXA] =ᵐ[P] fun ω => (1 - A ω) * mu0 ω

variable {P : Measure[m₀] Ω} {δ : ℝ} {pi A Y mu1 mu0 : Ω → ℝ}

/-! ## §5 Bounded, measurable weights -/

theorem Dd_pos (h : IPSILaw P m mX δ pi A Y mu1 mu0) (ω : Ω) : 0 < Dd δ pi ω :=
  D_pos h.delta_pos (h.pi_unit ω).1 (h.pi_unit ω).2

theorem Dd_meas (h : IPSILaw P m mX δ pi A Y mu1 mu0) :
    Measurable[mX] (fun ω => (Dd δ pi ω)⁻¹) :=
  ((measurable_const.mul h.pi_meas.measurable).add measurable_const
    |>.sub h.pi_meas.measurable).inv

theorem w1_meas (h : IPSILaw P m mX δ pi A Y mu1 mu0) :
    StronglyMeasurable[mX] (w1 δ pi) :=
  (measurable_const.mul (Dd_meas h)).stronglyMeasurable

theorem w0_meas (h : IPSILaw P m mX δ pi A Y mu1 mu0) :
    StronglyMeasurable[mX] (w0 δ pi) :=
  (Dd_meas h).stronglyMeasurable

theorem w2_meas (h : IPSILaw P m mX δ pi A Y mu1 mu0) :
    StronglyMeasurable[mX] (w2 δ pi) :=
  (measurable_const.mul ((Dd_meas h).mul (Dd_meas h))).stronglyMeasurable

/-- `0 ≤ 1/D ≤ (δ+1)/δ`. -/
theorem w0_bounds (h : IPSILaw P m mX δ pi A Y mu1 mu0) (ω : Ω) :
    0 ≤ w0 δ pi ω ∧ w0 δ pi ω ≤ (δ + 1) / δ := by
  have hD := Dd_pos h ω
  have hδ := h.delta_pos
  have key := delta_le hδ (h.pi_unit ω).1 (h.pi_unit ω).2
  refine ⟨(inv_pos.mpr hD).le, ?_⟩
  show (Dd δ pi ω)⁻¹ ≤ (δ + 1) / δ
  rw [inv_eq_one_div, div_le_div_iff₀ hD hδ]
  simp only [Dd] at hD ⊢
  linarith

theorem w0_abs_le (h : IPSILaw P m mX δ pi A Y mu1 mu0) :
    ∀ᵐ ω ∂P, |w0 δ pi ω| ≤ (δ + 1) / δ :=
  Filter.Eventually.of_forall fun ω => by
    rw [abs_of_nonneg (w0_bounds h ω).1]; exact (w0_bounds h ω).2

theorem w1_abs_le (h : IPSILaw P m mX δ pi A Y mu1 mu0) :
    ∀ᵐ ω ∂P, |w1 δ pi ω| ≤ δ * ((δ + 1) / δ) :=
  Filter.Eventually.of_forall fun ω => by
    have hb := w0_bounds h ω
    have hδ := h.delta_pos
    have e : w1 δ pi ω = δ * w0 δ pi ω := rfl
    rw [e, abs_of_nonneg (mul_nonneg hδ.le hb.1)]
    exact mul_le_mul_of_nonneg_left hb.2 hδ.le

theorem w2_abs_le (h : IPSILaw P m mX δ pi A Y mu1 mu0) :
    ∀ᵐ ω ∂P, |w2 δ pi ω| ≤ δ * (((δ + 1) / δ) * ((δ + 1) / δ)) :=
  Filter.Eventually.of_forall fun ω => by
    have hb := w0_bounds h ω
    have hδ := h.delta_pos
    have e : w2 δ pi ω = δ * (w0 δ pi ω * w0 δ pi ω) := rfl
    have hsq : w0 δ pi ω * w0 δ pi ω ≤ ((δ + 1) / δ) * ((δ + 1) / δ) :=
      mul_self_le_mul_self hb.1 hb.2
    rw [e, abs_of_nonneg (mul_nonneg hδ.le (mul_nonneg hb.1 hb.1))]
    exact mul_le_mul_of_nonneg_left hsq hδ.le

/-! ## §6 The three centred blocks and the plug-in -/

section Core

variable [IsProbabilityMeasure P]

theorem arm1_memLp_and_mean_zero (h : IPSILaw P m mX δ pi A Y mu1 mu0) :
    MemLp (arm1 δ pi A Y mu1) 2 P ∧ ∫ ω, arm1 δ pi A Y mu1 ω ∂P = 0 :=
  weighted_residual_memLp_and_mean_zero (m := m) h.sigmaXA_le
    ((w1_meas h).mono h.sigmaX_le) (w1_abs_le h)
    (h.A_meas.mul (h.mu1_meas.mono h.sigmaX_le)) h.armY1_L2 h.nuisance1

theorem arm0_memLp_and_mean_zero (h : IPSILaw P m mX δ pi A Y mu1 mu0) :
    MemLp (arm0 δ pi A Y mu0) 2 P ∧ ∫ ω, arm0 δ pi A Y mu0 ω ∂P = 0 :=
  weighted_residual_memLp_and_mean_zero (m := m) h.sigmaXA_le
    ((w0_meas h).mono h.sigmaX_le) (w0_abs_le h)
    ((stronglyMeasurable_const.sub h.A_meas).mul (h.mu0_meas.mono h.sigmaX_le))
    h.armY0_L2 h.nuisance0

/-- `|A| ≤ 1` for a binary `A`. -/
theorem A_abs_le (h : IPSILaw P m mX δ pi A Y mu1 mu0) :
    ∀ᵐ ω ∂P, |A ω| ≤ 1 :=
  Filter.Eventually.of_forall fun ω => by
    rcases h.A_binary ω with e | e <;> rw [e] <;> norm_num

/-- `(μ₁ − μ₀)·A ∈ L²`: a bounded factor times an `L²` one. -/
theorem contrastA_L2 (h : IPSILaw P m mX δ pi A Y mu1 mu0) :
    MemLp (fun ω => (mu1 ω - mu0 ω) * A ω) 2 P := by
  have hA : AEStronglyMeasurable A P :=
    ((h.A_meas.mono h.sigmaXA_le).aestronglyMeasurable)
  have := memLp2_mul_of_bounded hA (A_abs_le h) (h.mu1_L2.sub h.mu0_L2)
  simpa [mul_comm] using this

/-- **The propensity identity, pulled through `σ(X)`.**
`E[(μ₁ − μ₀)·A | σ(X)] = (μ₁ − μ₀)·π`, from `E[A | σ(X)] = π` and the
`σ(X)`-measurability of `μ₁ − μ₀`. -/
theorem chain_condExp (h : IPSILaw P m mX δ pi A Y mu1 mu0) :
    P[fun ω => (mu1 ω - mu0 ω) * A ω | mX]
      =ᵐ[P] fun ω => (mu1 ω - mu0 ω) * pi ω := by
  have hmX : mX ≤ m₀ := h.sigmaX_le.trans h.sigmaXA_le
  have hcm : StronglyMeasurable[mX] (fun ω => mu1 ω - mu0 ω) :=
    h.mu1_meas.sub h.mu0_meas
  have hAint : Integrable A P := by
    have hA2 : MemLp A 2 P := by
      have hA : AEStronglyMeasurable A P :=
        ((h.A_meas.mono h.sigmaXA_le).aestronglyMeasurable)
      refine MemLp.mono (memLp_const (1 : ℝ)) hA ?_
      filter_upwards [A_abs_le h] with ω hω
      simpa [Real.norm_eq_abs] using hω
    exact hA2.integrable (by norm_num)
  have hprod : Integrable (fun ω => (mu1 ω - mu0 ω) * A ω) P :=
    (contrastA_L2 h).integrable (by norm_num)
  have hpull : P[fun ω => (mu1 ω - mu0 ω) * A ω | mX]
      =ᵐ[P] fun ω => (mu1 ω - mu0 ω) * (P[A | mX]) ω :=
    condExp_mul_of_stronglyMeasurable_left hcm hprod hAint
  filter_upwards [hpull, h.nuisance_pi] with ω e1 e2
  rw [e1, e2]

theorem chain_memLp_and_mean_zero (h : IPSILaw P m mX δ pi A Y mu1 mu0) :
    MemLp (chain δ pi A mu1 mu0) 2 P ∧ ∫ ω, chain δ pi A mu1 mu0 ω ∂P = 0 :=
  weighted_residual_memLp_and_mean_zero (m := mX)
    (h.sigmaX_le.trans h.sigmaXA_le) (w2_meas h) (w2_abs_le h)
    ((h.mu1_meas.sub h.mu0_meas).mul h.pi_meas) (contrastA_L2 h) (chain_condExp h)

/-- `A` is integrable (bounded, measurable). -/
theorem A_integrable (h : IPSILaw P m mX δ pi A Y mu1 mu0) : Integrable A P := by
  have hA : AEStronglyMeasurable A P :=
    ((h.A_meas.mono h.sigmaXA_le).aestronglyMeasurable)
  have hA2 : MemLp A 2 P := by
    refine MemLp.mono (memLp_const (1 : ℝ)) hA ?_
    filter_upwards [A_abs_le h] with ω hω
    simpa [Real.norm_eq_abs] using hω
  exact hA2.integrable (by norm_num)

/-- **A zero propensity forces the control arm, almost surely.** `π = E[A | σ(X)]`
and `A ≥ 0`: on the `σ(X)`-set `{π = 0}` the integral of `A` is `∫ π = 0`, so `A = 0`
a.e. there. This is what lets a candidate that divides by `π` be proved equal to the
bounded representer without a positivity hypothesis: the pole is only ever met on a
null set. -/
theorem A_zero_of_pi_zero_ae (h : IPSILaw P m mX δ pi A Y mu1 mu0) :
    ∀ᵐ ω ∂P, pi ω = 0 → A ω = 0 := by
  have hmX : mX ≤ m₀ := h.sigmaX_le.trans h.sigmaXA_le
  have hAint := A_integrable h
  have hB : MeasurableSet[mX] {ω | pi ω = 0} :=
    h.pi_meas.measurable (measurableSet_singleton (0 : ℝ))
  have hB' : MeasurableSet {ω | pi ω = 0} := hmX _ hB
  have h1 : ∫ ω in {ω | pi ω = 0}, A ω ∂P = 0 := by
    rw [← setIntegral_condExp hmX hAint hB]
    have : ∫ ω in {ω | pi ω = 0}, (P[A | mX]) ω ∂P = ∫ ω in {ω | pi ω = 0}, (0 : ℝ) ∂P :=
      setIntegral_congr_ae hB' (by
        filter_upwards [h.nuisance_pi] with ω e hmem
        rw [e]; exact hmem)
    rw [this]; simp
  have hnn : 0 ≤ᵐ[P.restrict {ω | pi ω = 0}] A :=
    Filter.Eventually.of_forall fun ω => by
      rcases h.A_binary ω with e | e <;> rw [e] <;> norm_num
  have h2 := (setIntegral_eq_zero_iff_of_nonneg_ae hnn hAint.integrableOn).1 h1
  rw [Filter.EventuallyEq, ae_restrict_iff' hB'] at h2
  filter_upwards [h2] with ω hω hπ
  exact hω hπ

/-- **A unit propensity forces the treated arm, almost surely** (the mirror of
`A_zero_of_pi_zero_ae`, for `1 − A ≥ 0`). -/
theorem A_one_of_pi_one_ae (h : IPSILaw P m mX δ pi A Y mu1 mu0) :
    ∀ᵐ ω ∂P, pi ω = 1 → A ω = 1 := by
  have hmX : mX ≤ m₀ := h.sigmaX_le.trans h.sigmaXA_le
  have hAint := A_integrable h
  have hB : MeasurableSet[mX] {ω | pi ω = 1} :=
    h.pi_meas.measurable (measurableSet_singleton (1 : ℝ))
  have hB' : MeasurableSet {ω | pi ω = 1} := hmX _ hB
  have h1 : ∫ ω in {ω | pi ω = 1}, (1 - A ω) ∂P = 0 := by
    rw [integral_sub (integrable_const (1 : ℝ)).integrableOn hAint.integrableOn,
      ← setIntegral_condExp hmX hAint hB]
    have : ∫ ω in {ω | pi ω = 1}, (P[A | mX]) ω ∂P = ∫ ω in {ω | pi ω = 1}, (1 : ℝ) ∂P :=
      setIntegral_congr_ae hB' (by
        filter_upwards [h.nuisance_pi] with ω e hmem
        rw [e]; exact hmem)
    rw [this]; simp
  have hnn : 0 ≤ᵐ[P.restrict {ω | pi ω = 1}] fun ω => 1 - A ω :=
    Filter.Eventually.of_forall fun ω => by
      show (0 : ℝ) ≤ 1 - A ω
      rcases h.A_binary ω with e | e <;> rw [e] <;> norm_num
  have h2 := (setIntegral_eq_zero_iff_of_nonneg_ae hnn
    ((integrable_const (1 : ℝ)).sub hAint).integrableOn).1 h1
  rw [Filter.EventuallyEq, ae_restrict_iff' hB'] at h2
  filter_upwards [h2] with ω hω hπ
  have := hω hπ
  simp only [Pi.zero_apply] at this
  linarith

theorem plug_memLp (h : IPSILaw P m mX δ pi A Y mu1 mu0) :
    MemLp (plug δ pi mu1 mu0) 2 P := by
  have hm : mX ≤ m₀ := h.sigmaX_le.trans h.sigmaXA_le
  have b1 : ∀ᵐ ω ∂P, |w1 δ pi ω * pi ω| ≤ δ * ((δ + 1) / δ) := by
    filter_upwards [w1_abs_le h] with ω hω
    rw [abs_mul, abs_of_nonneg (h.pi_unit ω).1]
    calc |w1 δ pi ω| * pi ω ≤ |w1 δ pi ω| * 1 :=
          mul_le_mul_of_nonneg_left (h.pi_unit ω).2 (abs_nonneg _)
      _ ≤ δ * ((δ + 1) / δ) := by rw [mul_one]; exact hω
  have b0 : ∀ᵐ ω ∂P, |w0 δ pi ω * (1 - pi ω)| ≤ (δ + 1) / δ := by
    filter_upwards [w0_abs_le h] with ω hω
    rw [abs_mul, abs_of_nonneg (sub_nonneg.mpr (h.pi_unit ω).2)]
    calc |w0 δ pi ω| * (1 - pi ω) ≤ |w0 δ pi ω| * 1 :=
          mul_le_mul_of_nonneg_left (by linarith [(h.pi_unit ω).1]) (abs_nonneg _)
      _ ≤ (δ + 1) / δ := by rw [mul_one]; exact hω
  have m1 : AEStronglyMeasurable (fun ω => w1 δ pi ω * pi ω) P :=
    (((w1_meas h).mul h.pi_meas).mono hm).aestronglyMeasurable
  have m0 : AEStronglyMeasurable (fun ω => w0 δ pi ω * (1 - pi ω)) P :=
    (((w0_meas h).mul (stronglyMeasurable_const.sub h.pi_meas)).mono hm).aestronglyMeasurable
  exact (memLp2_mul_of_bounded m1 b1 h.mu1_L2).add (memLp2_mul_of_bounded m0 b0 h.mu0_L2)

theorem hRepr_memLp (h : IPSILaw P m mX δ pi A Y mu1 mu0) :
    MemLp (hRepr δ pi A Y mu1 mu0) 2 P :=
  (((arm1_memLp_and_mean_zero h).1.add (arm0_memLp_and_mean_zero h).1).add
    (chain_memLp_and_mean_zero h).1).add (plug_memLp h)

theorem hRepr_integral (h : IPSILaw P m mX δ pi A Y mu1 mu0) :
    ∫ ω, hRepr δ pi A Y mu1 mu0 ω ∂P = psi P δ pi mu1 mu0 := by
  have i1 := (arm1_memLp_and_mean_zero h).1.integrable (by norm_num : (1 : ℝ≥0∞) ≤ 2)
  have i0 := (arm0_memLp_and_mean_zero h).1.integrable (by norm_num : (1 : ℝ≥0∞) ≤ 2)
  have ic := (chain_memLp_and_mean_zero h).1.integrable (by norm_num : (1 : ℝ≥0∞) ≤ 2)
  have ip := (plug_memLp h).integrable (by norm_num : (1 : ℝ≥0∞) ≤ 2)
  have s3 : ∫ ω, hRepr δ pi A Y mu1 mu0 ω ∂P
      = ∫ ω, (arm1 δ pi A Y mu1 ω + arm0 δ pi A Y mu0 ω + chain δ pi A mu1 mu0 ω) ∂P
        + ∫ ω, plug δ pi mu1 mu0 ω ∂P :=
    integral_add ((i1.add i0).add ic) ip
  have s2 : ∫ ω, (arm1 δ pi A Y mu1 ω + arm0 δ pi A Y mu0 ω + chain δ pi A mu1 mu0 ω) ∂P
      = ∫ ω, (arm1 δ pi A Y mu1 ω + arm0 δ pi A Y mu0 ω) ∂P
        + ∫ ω, chain δ pi A mu1 mu0 ω ∂P :=
    integral_add (i1.add i0) ic
  have s1 : ∫ ω, (arm1 δ pi A Y mu1 ω + arm0 δ pi A Y mu0 ω) ∂P
      = ∫ ω, arm1 δ pi A Y mu1 ω ∂P + ∫ ω, arm0 δ pi A Y mu0 ω ∂P :=
    integral_add i1 i0
  rw [s3, s2, s1, (arm1_memLp_and_mean_zero h).2, (arm0_memLp_and_mean_zero h).2,
    (chain_memLp_and_mean_zero h).2]
  simp [psi]

theorem candidate_memLp_and_mean_zero (h : IPSILaw P m mX δ pi A Y mu1 mu0) :
    MemLp (candidateRaw P δ pi A Y mu1 mu0) 2 P
      ∧ ∫ ω, candidateRaw P δ pi A Y mu1 mu0 ω ∂P = 0 := by
  have hh := hRepr_memLp h
  have hint : Integrable (hRepr δ pi A Y mu1 mu0) P := hh.integrable (by norm_num)
  constructor
  · show MemLp (fun ω => hRepr δ pi A Y mu1 mu0 ω - psi P δ pi mu1 mu0) 2 P
    exact hh.sub (memLp_const _)
  · show ∫ ω, (hRepr δ pi A Y mu1 mu0 ω - psi P δ pi mu1 mu0) ∂P = 0
    rw [integral_sub hint (integrable_const _), hRepr_integral h]
    simp

end Core

/-! ## §7 The certificate -/

section Certificate

variable [IsProbabilityMeasure P]

noncomputable def candidate (h : IPSILaw P m mX δ pi A Y mu1 mu0) : CandidateIF P where
  raw := candidateRaw P δ pi A Y mu1 mu0
  memLp2 := (candidate_memLp_and_mean_zero h).1
  mean_zero := (candidate_memLp_and_mean_zero h).2

/-- **The pathwise derivative** `dψ(g) = ⟪hRepr, g⟫`, from the COMPILED
representer only. -/
noncomputable def derivCLM (h : IPSILaw P m mX δ pi A Y mu1 mu0)
    (T : Submodule ℝ ↥(L2ZeroMean P)) : ↥T →L[ℝ] ℝ :=
  (innerSL ℝ ((hRepr_memLp h).toLp (hRepr δ pi A Y mu1 mu0))).comp
    ((L2ZeroMean P).subtypeL.comp T.subtypeL)

theorem candidate_coe (h : IPSILaw P m mX δ pi A Y mu1 mu0) :
    ((candidate h).toL2ZeroMean : Lp ℝ 2 P)
      = (hRepr_memLp h).toLp (hRepr δ pi A Y mu1 mu0)
        - (∫ ω, hRepr δ pi A Y mu1 mu0 ω ∂P) • oneL2 P := by
  have hcast : ((candidate h).toL2ZeroMean : Lp ℝ 2 P)
      = (candidate h).memLp2.toLp (candidate h).raw := rfl
  rw [hcast]
  apply Lp.ext
  have e1 := (candidate h).memLp2.coeFn_toLp
  have e2 := (hRepr_memLp h).coeFn_toLp
  have e3 := (memLp_const (1 : ℝ) (μ := P) (p := 2)).coeFn_toLp
  have e4 := Lp.coeFn_sub ((hRepr_memLp h).toLp (hRepr δ pi A Y mu1 mu0))
    ((∫ ω, hRepr δ pi A Y mu1 mu0 ω ∂P) • oneL2 P)
  have e5 := Lp.coeFn_smul (∫ ω, hRepr δ pi A Y mu1 mu0 ω ∂P) (oneL2 P)
  filter_upwards [e1, e2, e3, e4, e5] with ω f1 f2 f3 f4 f5
  simp only [f4, f5, Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
  rw [f1, f2]
  simp only [oneL2]
  rw [f3]
  simp only [candidate, candidateRaw]
  rw [hRepr_integral h]
  ring

theorem eif_clause (h : IPSILaw P m mX δ pi A Y mu1 mu0) :
    Pathwise.IsEfficientInfluenceFunction P (⊤ : Submodule ℝ ↥(L2ZeroMean P))
      (derivCLM h (⊤ : Submodule ℝ ↥(L2ZeroMean P)))
      (candidate h).toL2ZeroMean := by
  refine EIF.candidate_isEIF_of_full_tangent rfl ?_
  intro g
  have hg : integralL2 P ((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P) = 0 := by
    have hmem := (g : ↥(L2ZeroMean P)).property
    simpa [L2ZeroMean, LinearMap.mem_ker] using hmem
  have hcoe := candidate_coe h
  show inner ℝ ((candidate h).toL2ZeroMean) ((g : ↥(L2ZeroMean P))) = _
  rw [show (inner ℝ ((candidate h).toL2ZeroMean) ((g : ↥(L2ZeroMean P))) : ℝ)
        = inner ℝ (((candidate h).toL2ZeroMean : Lp ℝ 2 P))
            (((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P)) from rfl]
  rw [hcoe, inner_sub_left, real_inner_smul_left]
  simp only [derivCLM, ContinuousLinearMap.coe_comp', Function.comp_apply,
    Submodule.coe_subtypeL', Submodule.coe_subtype, innerSL_apply_apply]
  rw [show (inner ℝ (oneL2 P) (((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P)) : ℝ)
        = integralL2 P (((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P)) from rfl]
  rw [hg]
  ring

/-- **Headline.** The incremental-propensity candidate is the efficient
influence function of `dψ = ⟪hRepr, ·⟫` on the full nonparametric tangent
space, for every `δ > 0`, with no positivity hypothesis on `π`. -/
theorem incremental_propensity_isEIF (h : IPSILaw P m mX δ pi A Y mu1 mu0) :
    Pathwise.IsEfficientInfluenceFunction P (⊤ : Submodule ℝ ↥(L2ZeroMean P))
      (derivCLM h (⊤ : Submodule ℝ ↥(L2ZeroMean P)))
      (candidate h).toL2ZeroMean :=
  eif_clause h

end Certificate

/-! ## §8 `δ = 1`: the whole candidate is `Y − E[Y]` -/

/-- At `δ = 1` the representer IS `Y`, pointwise, with no hypothesis at all:
the propensity term exactly cancels what the arm weights and the plug-in
leave over. -/
theorem hRepr_at_one (pi A Y mu1 mu0 : Ω → ℝ) :
    hRepr 1 pi A Y mu1 mu0 = Y := by
  funext ω
  simp only [hRepr, arm1, arm0, chain, plug, w1, w0, w2, Dd]
  have e : (1 : ℝ) * pi ω + 1 - pi ω = 1 := by ring
  rw [e]
  simp only [inv_one, one_mul, mul_one]
  ring

/-- `ψ₁(P) = E_P[Y]`: from `∫ hRepr = ψ` and `hRepr = Y`. -/
theorem psi_at_one [IsProbabilityMeasure P] (h : IPSILaw P m mX 1 pi A Y mu1 mu0) :
    psi P 1 pi mu1 mu0 = ∫ ω, Y ω ∂P := by
  rw [← hRepr_integral h, hRepr_at_one]

/-- **The whole candidate at `δ = 1` is `Y − E[Y]`.** -/
theorem candidateRaw_at_one [IsProbabilityMeasure P]
    (h : IPSILaw P m mX 1 pi A Y mu1 mu0) :
    candidateRaw P 1 pi A Y mu1 mu0 = fun ω => Y ω - ∫ ω', Y ω' ∂P := by
  funext ω
  simp only [candidateRaw, psi_at_one h, hRepr_at_one]


end AutoEIF.IncrementalPropensity

namespace AutoEIF.Generated

variable {Ω : Type*}

/-- The compiled derivative's representer, rendered from the canonical IR built
from the ESTIMAND. Never from the candidate. -/
noncomputable def hRepr (X A Y : Ω → ℝ) (pi mu1 mu0 : ℝ → ℝ) (delta : ℝ) : Ω → ℝ :=
  fun ω => (((((((-1 : ℝ) * (pi (X ω))) + (1 : ℝ)) * (mu0 (X ω))) + ((mu1 (X ω)) * (pi (X ω)) * (delta))) * ((((-1 : ℝ) * (pi (X ω))) + ((pi (X ω)) * (delta)) + (1 : ℝ)))⁻¹) + ((((-1 : ℝ) * (mu0 (X ω))) + (mu1 (X ω))) * (((-1 : ℝ) * (pi (X ω))) + (A ω)) * (((((-1 : ℝ) * (pi (X ω))) + ((pi (X ω)) * (delta)) + (1 : ℝ))) ^ (-2 : ℤ)) * (delta)) + ((((-1 : ℝ) * (mu0 (X ω))) + (Y ω)) * (((-1 : ℝ) * (A ω)) + (1 : ℝ)) * ((((-1 : ℝ) * (pi (X ω))) + ((pi (X ω)) * (delta)) + (1 : ℝ)))⁻¹) + ((((-1 : ℝ) * (mu1 (X ω))) + (Y ω)) * ((((-1 : ℝ) * (pi (X ω))) + ((pi (X ω)) * (delta)) + (1 : ℝ)))⁻¹ * (A ω) * (delta)))

/-- `hRepr` IS the prelude's representer, pointwise, wherever `D ≠ 0` -- which
the law makes everywhere. -/
theorem hRepr_eq (mXA mX : MeasurableSpace Ω) [m₀ : MeasurableSpace Ω] (P : Measure Ω) [IsProbabilityMeasure P] (X A Y : Ω → ℝ) (pi mu1 mu0 : ℝ → ℝ) (delta : ℝ)
    (h : AutoEIF.IncrementalPropensity.IPSILaw P mXA mX delta (fun ω => pi (X ω)) A Y (fun ω => mu1 (X ω)) (fun ω => mu0 (X ω))) :
    hRepr X A Y pi mu1 mu0 delta = AutoEIF.IncrementalPropensity.hRepr delta (fun ω => pi (X ω)) A Y (fun ω => mu1 (X ω)) (fun ω => mu0 (X ω)) := by
  funext ω
  simp only [hRepr, AutoEIF.IncrementalPropensity.candidateRaw, AutoEIF.IncrementalPropensity.hRepr, AutoEIF.IncrementalPropensity.arm1, AutoEIF.IncrementalPropensity.arm0, AutoEIF.IncrementalPropensity.chain, AutoEIF.IncrementalPropensity.plug, AutoEIF.IncrementalPropensity.w1, AutoEIF.IncrementalPropensity.w0, AutoEIF.IncrementalPropensity.w2, AutoEIF.IncrementalPropensity.Dd]
  have hD : 0 < delta * pi (X ω) + 1 - pi (X ω) :=
    AutoEIF.IncrementalPropensity.D_pos h.delta_pos (h.pi_unit ω).1 (h.pi_unit ω).2
  have hD0 : delta * pi (X ω) + 1 - pi (X ω) ≠ 0 := ne_of_gt hD
  rw [show (((-1 : ℝ) * (pi (X ω))) + ((pi (X ω)) * (delta)) + (1 : ℝ)) = (delta * pi (X ω) + 1 - pi (X ω)) by ring]
  generalize hDdef : (delta * pi (X ω) + 1 - pi (X ω)) = dd at hD0 ⊢
  field_simp
  subst hDdef
  ring

/-- Square-integrability of `hRepr`: a CONCLUSION, from the prelude. -/
theorem hRepr_memLp (mXA mX : MeasurableSpace Ω) [m₀ : MeasurableSpace Ω] (P : Measure Ω) [IsProbabilityMeasure P] (X A Y : Ω → ℝ) (pi mu1 mu0 : ℝ → ℝ) (delta : ℝ)
    (h : AutoEIF.IncrementalPropensity.IPSILaw P mXA mX delta (fun ω => pi (X ω)) A Y (fun ω => mu1 (X ω)) (fun ω => mu0 (X ω))) :
    MemLp (hRepr X A Y pi mu1 mu0 delta) 2 P := by
  rw [hRepr_eq mXA mX P X A Y pi mu1 mu0 delta h]
  exact AutoEIF.IncrementalPropensity.hRepr_memLp h

/-- **The pathwise derivative**, `dψ(g) = ⟪hRepr, g⟫`, from the COMPILED
representer only. -/
noncomputable def deriv [m₀ : MeasurableSpace Ω] (P : Measure Ω) [IsProbabilityMeasure P] (X A Y : Ω → ℝ) (pi mu1 mu0 : ℝ → ℝ) (delta : ℝ)
    (hh : MemLp (hRepr X A Y pi mu1 mu0 delta) 2 P) (T : Submodule ℝ ↥(L2ZeroMean P)) : ↥T →L[ℝ] ℝ :=
  (_root_.innerSL ℝ (hh.toLp (hRepr X A Y pi mu1 mu0 delta))).comp
    ((L2ZeroMean P).subtypeL.comp T.subtypeL)

/-- AutoEIF's candidate IS the prelude's candidate, pointwise. -/
theorem candidate_raw_eq (mXA mX : MeasurableSpace Ω) [m₀ : MeasurableSpace Ω] (P : Measure Ω) [IsProbabilityMeasure P] (X A Y : Ω → ℝ) (pi mu1 mu0 : ℝ → ℝ) (delta : ℝ)
    (h : AutoEIF.IncrementalPropensity.IPSILaw P mXA mX delta (fun ω => pi (X ω)) A Y (fun ω => mu1 (X ω)) (fun ω => mu0 (X ω))) :
    (fun ω => ((((((pi (X ω))) ^ (2 : ℕ)) * (((delta)) ^ (2 : ℕ)) * (-1 : ℝ) * (AutoEIF.IncrementalPropensity.psi P delta (fun ω => pi (X ω)) (fun ω => mu1 (X ω)) (fun ω => mu0 (X ω)))) + ((((pi (X ω))) ^ (2 : ℕ)) * (((delta)) ^ (2 : ℕ)) * (mu1 (X ω))) + ((((pi (X ω))) ^ (2 : ℕ)) * (-1 : ℝ) * (mu0 (X ω)) * (delta)) + ((((pi (X ω))) ^ (2 : ℕ)) * (-1 : ℝ) * (mu1 (X ω)) * (delta)) + ((((pi (X ω))) ^ (2 : ℕ)) * (-1 : ℝ) * (AutoEIF.IncrementalPropensity.psi P delta (fun ω => pi (X ω)) (fun ω => mu1 (X ω)) (fun ω => mu0 (X ω)))) + ((((pi (X ω))) ^ (2 : ℕ)) * (2 : ℝ) * (delta) * (AutoEIF.IncrementalPropensity.psi P delta (fun ω => pi (X ω)) (fun ω => mu1 (X ω)) (fun ω => mu0 (X ω)))) + ((((pi (X ω))) ^ (2 : ℕ)) * (mu0 (X ω))) + ((((delta)) ^ (2 : ℕ)) * (-1 : ℝ) * (mu1 (X ω)) * (pi (X ω)) * (A ω)) + ((((delta)) ^ (2 : ℕ)) * (pi (X ω)) * (A ω) * (Y ω)) + ((-1 : ℝ) * (mu0 (X ω)) * (pi (X ω)) * (A ω)) + ((-1 : ℝ) * (mu0 (X ω)) * (pi (X ω))) + ((-1 : ℝ) * (mu0 (X ω)) * (A ω) * (delta)) + ((-1 : ℝ) * (pi (X ω)) * (Y ω)) + ((-1 : ℝ) * (A ω) * (Y ω)) + ((-1 : ℝ) * (AutoEIF.IncrementalPropensity.psi P delta (fun ω => pi (X ω)) (fun ω => mu1 (X ω)) (fun ω => mu0 (X ω)))) + ((-2 : ℝ) * (pi (X ω)) * (A ω) * (Y ω) * (delta)) + ((-2 : ℝ) * (pi (X ω)) * (delta) * (AutoEIF.IncrementalPropensity.psi P delta (fun ω => pi (X ω)) (fun ω => mu1 (X ω)) (fun ω => mu0 (X ω)))) + ((2 : ℝ) * (pi (X ω)) * (AutoEIF.IncrementalPropensity.psi P delta (fun ω => pi (X ω)) (fun ω => mu1 (X ω)) (fun ω => mu0 (X ω)))) + ((mu0 (X ω)) * (pi (X ω)) * (A ω) * (delta)) + ((mu0 (X ω)) * (pi (X ω)) * (delta)) + ((mu0 (X ω)) * (A ω)) + ((mu1 (X ω)) * (pi (X ω)) * (A ω) * (delta)) + ((pi (X ω)) * (A ω) * (Y ω)) + ((pi (X ω)) * (Y ω) * (delta)) + ((A ω) * (Y ω) * (delta)) + (Y ω)) * ((((((pi (X ω))) ^ (2 : ℕ)) * (((delta)) ^ (2 : ℕ))) + ((((pi (X ω))) ^ (2 : ℕ)) * (-2 : ℝ) * (delta)) + ((-2 : ℝ) * (pi (X ω))) + ((2 : ℝ) * (pi (X ω)) * (delta)) + (((pi (X ω))) ^ (2 : ℕ)) + (1 : ℝ)))⁻¹)) = AutoEIF.IncrementalPropensity.candidateRaw P delta (fun ω => pi (X ω)) A Y (fun ω => mu1 (X ω)) (fun ω => mu0 (X ω)) := by
  funext ω
  simp only [AutoEIF.IncrementalPropensity.candidateRaw, AutoEIF.IncrementalPropensity.hRepr, AutoEIF.IncrementalPropensity.arm1, AutoEIF.IncrementalPropensity.arm0, AutoEIF.IncrementalPropensity.chain, AutoEIF.IncrementalPropensity.plug, AutoEIF.IncrementalPropensity.w1, AutoEIF.IncrementalPropensity.w0, AutoEIF.IncrementalPropensity.w2, AutoEIF.IncrementalPropensity.Dd]
  have hD : 0 < delta * pi (X ω) + 1 - pi (X ω) :=
    AutoEIF.IncrementalPropensity.D_pos h.delta_pos (h.pi_unit ω).1 (h.pi_unit ω).2
  have hD0 : delta * pi (X ω) + 1 - pi (X ω) ≠ 0 := ne_of_gt hD
  rw [show (((((pi (X ω))) ^ (2 : ℕ)) * (((delta)) ^ (2 : ℕ))) + ((((pi (X ω))) ^ (2 : ℕ)) * (-2 : ℝ) * (delta)) + ((-2 : ℝ) * (pi (X ω))) + ((2 : ℝ) * (pi (X ω)) * (delta)) + (((pi (X ω))) ^ (2 : ℕ)) + (1 : ℝ)) = (delta * pi (X ω) + 1 - pi (X ω)) * (delta * pi (X ω) + 1 - pi (X ω)) by ring]
  first
    | (generalize hDdef : (delta * pi (X ω) + 1 - pi (X ω)) = dd at hD0 ⊢; field_simp; subst hDdef; first | ring1 | (ring_nf; done))
    | (rcases h.A_binary ω with hA | hA <;>
        (simp only [hA]; generalize hDdef : (delta * pi (X ω) + 1 - pi (X ω)) = dd at hD0 ⊢; field_simp; subst hDdef; first | ring1 | (ring_nf; done)))

theorem candidate_raw_ae_eq (mXA mX : MeasurableSpace Ω) [m₀ : MeasurableSpace Ω] (P : Measure Ω) [IsProbabilityMeasure P] (X A Y : Ω → ℝ) (pi mu1 mu0 : ℝ → ℝ) (delta : ℝ)
    (h : AutoEIF.IncrementalPropensity.IPSILaw P mXA mX delta (fun ω => pi (X ω)) A Y (fun ω => mu1 (X ω)) (fun ω => mu0 (X ω))) :
    (fun ω => ((((((pi (X ω))) ^ (2 : ℕ)) * (((delta)) ^ (2 : ℕ)) * (-1 : ℝ) * (AutoEIF.IncrementalPropensity.psi P delta (fun ω => pi (X ω)) (fun ω => mu1 (X ω)) (fun ω => mu0 (X ω)))) + ((((pi (X ω))) ^ (2 : ℕ)) * (((delta)) ^ (2 : ℕ)) * (mu1 (X ω))) + ((((pi (X ω))) ^ (2 : ℕ)) * (-1 : ℝ) * (mu0 (X ω)) * (delta)) + ((((pi (X ω))) ^ (2 : ℕ)) * (-1 : ℝ) * (mu1 (X ω)) * (delta)) + ((((pi (X ω))) ^ (2 : ℕ)) * (-1 : ℝ) * (AutoEIF.IncrementalPropensity.psi P delta (fun ω => pi (X ω)) (fun ω => mu1 (X ω)) (fun ω => mu0 (X ω)))) + ((((pi (X ω))) ^ (2 : ℕ)) * (2 : ℝ) * (delta) * (AutoEIF.IncrementalPropensity.psi P delta (fun ω => pi (X ω)) (fun ω => mu1 (X ω)) (fun ω => mu0 (X ω)))) + ((((pi (X ω))) ^ (2 : ℕ)) * (mu0 (X ω))) + ((((delta)) ^ (2 : ℕ)) * (-1 : ℝ) * (mu1 (X ω)) * (pi (X ω)) * (A ω)) + ((((delta)) ^ (2 : ℕ)) * (pi (X ω)) * (A ω) * (Y ω)) + ((-1 : ℝ) * (mu0 (X ω)) * (pi (X ω)) * (A ω)) + ((-1 : ℝ) * (mu0 (X ω)) * (pi (X ω))) + ((-1 : ℝ) * (mu0 (X ω)) * (A ω) * (delta)) + ((-1 : ℝ) * (pi (X ω)) * (Y ω)) + ((-1 : ℝ) * (A ω) * (Y ω)) + ((-1 : ℝ) * (AutoEIF.IncrementalPropensity.psi P delta (fun ω => pi (X ω)) (fun ω => mu1 (X ω)) (fun ω => mu0 (X ω)))) + ((-2 : ℝ) * (pi (X ω)) * (A ω) * (Y ω) * (delta)) + ((-2 : ℝ) * (pi (X ω)) * (delta) * (AutoEIF.IncrementalPropensity.psi P delta (fun ω => pi (X ω)) (fun ω => mu1 (X ω)) (fun ω => mu0 (X ω)))) + ((2 : ℝ) * (pi (X ω)) * (AutoEIF.IncrementalPropensity.psi P delta (fun ω => pi (X ω)) (fun ω => mu1 (X ω)) (fun ω => mu0 (X ω)))) + ((mu0 (X ω)) * (pi (X ω)) * (A ω) * (delta)) + ((mu0 (X ω)) * (pi (X ω)) * (delta)) + ((mu0 (X ω)) * (A ω)) + ((mu1 (X ω)) * (pi (X ω)) * (A ω) * (delta)) + ((pi (X ω)) * (A ω) * (Y ω)) + ((pi (X ω)) * (Y ω) * (delta)) + ((A ω) * (Y ω) * (delta)) + (Y ω)) * ((((((pi (X ω))) ^ (2 : ℕ)) * (((delta)) ^ (2 : ℕ))) + ((((pi (X ω))) ^ (2 : ℕ)) * (-2 : ℝ) * (delta)) + ((-2 : ℝ) * (pi (X ω))) + ((2 : ℝ) * (pi (X ω)) * (delta)) + (((pi (X ω))) ^ (2 : ℕ)) + (1 : ℝ)))⁻¹)) =ᵐ[P] AutoEIF.IncrementalPropensity.candidateRaw P delta (fun ω => pi (X ω)) A Y (fun ω => mu1 (X ω)) (fun ω => mu0 (X ω)) :=
  Filter.Eventually.of_forall fun ω => congrFun (candidate_raw_eq mXA mX P X A Y pi mu1 mu0 delta h) ω

/-- AutoEIF's candidate as a StatLean `CandidateIF`: obligations transported. -/
noncomputable def candidate (mXA mX : MeasurableSpace Ω) [m₀ : MeasurableSpace Ω] (P : Measure Ω) [IsProbabilityMeasure P] (X A Y : Ω → ℝ) (pi mu1 mu0 : ℝ → ℝ) (delta : ℝ)
    (h : AutoEIF.IncrementalPropensity.IPSILaw P mXA mX delta (fun ω => pi (X ω)) A Y (fun ω => mu1 (X ω)) (fun ω => mu0 (X ω))) : CandidateIF P where
  raw := fun ω => ((((((pi (X ω))) ^ (2 : ℕ)) * (((delta)) ^ (2 : ℕ)) * (-1 : ℝ) * (AutoEIF.IncrementalPropensity.psi P delta (fun ω => pi (X ω)) (fun ω => mu1 (X ω)) (fun ω => mu0 (X ω)))) + ((((pi (X ω))) ^ (2 : ℕ)) * (((delta)) ^ (2 : ℕ)) * (mu1 (X ω))) + ((((pi (X ω))) ^ (2 : ℕ)) * (-1 : ℝ) * (mu0 (X ω)) * (delta)) + ((((pi (X ω))) ^ (2 : ℕ)) * (-1 : ℝ) * (mu1 (X ω)) * (delta)) + ((((pi (X ω))) ^ (2 : ℕ)) * (-1 : ℝ) * (AutoEIF.IncrementalPropensity.psi P delta (fun ω => pi (X ω)) (fun ω => mu1 (X ω)) (fun ω => mu0 (X ω)))) + ((((pi (X ω))) ^ (2 : ℕ)) * (2 : ℝ) * (delta) * (AutoEIF.IncrementalPropensity.psi P delta (fun ω => pi (X ω)) (fun ω => mu1 (X ω)) (fun ω => mu0 (X ω)))) + ((((pi (X ω))) ^ (2 : ℕ)) * (mu0 (X ω))) + ((((delta)) ^ (2 : ℕ)) * (-1 : ℝ) * (mu1 (X ω)) * (pi (X ω)) * (A ω)) + ((((delta)) ^ (2 : ℕ)) * (pi (X ω)) * (A ω) * (Y ω)) + ((-1 : ℝ) * (mu0 (X ω)) * (pi (X ω)) * (A ω)) + ((-1 : ℝ) * (mu0 (X ω)) * (pi (X ω))) + ((-1 : ℝ) * (mu0 (X ω)) * (A ω) * (delta)) + ((-1 : ℝ) * (pi (X ω)) * (Y ω)) + ((-1 : ℝ) * (A ω) * (Y ω)) + ((-1 : ℝ) * (AutoEIF.IncrementalPropensity.psi P delta (fun ω => pi (X ω)) (fun ω => mu1 (X ω)) (fun ω => mu0 (X ω)))) + ((-2 : ℝ) * (pi (X ω)) * (A ω) * (Y ω) * (delta)) + ((-2 : ℝ) * (pi (X ω)) * (delta) * (AutoEIF.IncrementalPropensity.psi P delta (fun ω => pi (X ω)) (fun ω => mu1 (X ω)) (fun ω => mu0 (X ω)))) + ((2 : ℝ) * (pi (X ω)) * (AutoEIF.IncrementalPropensity.psi P delta (fun ω => pi (X ω)) (fun ω => mu1 (X ω)) (fun ω => mu0 (X ω)))) + ((mu0 (X ω)) * (pi (X ω)) * (A ω) * (delta)) + ((mu0 (X ω)) * (pi (X ω)) * (delta)) + ((mu0 (X ω)) * (A ω)) + ((mu1 (X ω)) * (pi (X ω)) * (A ω) * (delta)) + ((pi (X ω)) * (A ω) * (Y ω)) + ((pi (X ω)) * (Y ω) * (delta)) + ((A ω) * (Y ω) * (delta)) + (Y ω)) * ((((((pi (X ω))) ^ (2 : ℕ)) * (((delta)) ^ (2 : ℕ))) + ((((pi (X ω))) ^ (2 : ℕ)) * (-2 : ℝ) * (delta)) + ((-2 : ℝ) * (pi (X ω))) + ((2 : ℝ) * (pi (X ω)) * (delta)) + (((pi (X ω))) ^ (2 : ℕ)) + (1 : ℝ)))⁻¹)
  memLp2 := MemLp.ae_eq (candidate_raw_ae_eq mXA mX P X A Y pi mu1 mu0 delta h).symm
    (AutoEIF.IncrementalPropensity.candidate_memLp_and_mean_zero h).1
  mean_zero :=
    (integral_congr_ae (candidate_raw_ae_eq mXA mX P X A Y pi mu1 mu0 delta h)).trans
      (AutoEIF.IncrementalPropensity.candidate_memLp_and_mean_zero h).2

/-- **Headline.** The candidate is the efficient influence function of the
compiled derivative on the full tangent space, at every law satisfying
`IPSILaw` -- no positivity of the propensity assumed. -/
theorem autoeif_certificate (mXA mX : MeasurableSpace Ω) [m₀ : MeasurableSpace Ω] (P : Measure Ω) [IsProbabilityMeasure P] (X A Y : Ω → ℝ) (pi mu1 mu0 : ℝ → ℝ) (delta : ℝ)
    (h : AutoEIF.IncrementalPropensity.IPSILaw P mXA mX delta (fun ω => pi (X ω)) A Y (fun ω => mu1 (X ω)) (fun ω => mu0 (X ω))) :
    Pathwise.IsEfficientInfluenceFunction P (⊤ : Submodule ℝ ↥(L2ZeroMean P))
      (deriv P X A Y pi mu1 mu0 delta (hRepr_memLp mXA mX P X A Y pi mu1 mu0 delta h) (⊤ : Submodule ℝ ↥(L2ZeroMean P)))
      (candidate mXA mX P X A Y pi mu1 mu0 delta h).toL2ZeroMean := by
  have hc : (candidate mXA mX P X A Y pi mu1 mu0 delta h).toL2ZeroMean = (AutoEIF.IncrementalPropensity.candidate h).toL2ZeroMean :=
    CandidateIF.toL2ZeroMean_eq_of_aeEq (candidate_raw_ae_eq mXA mX P X A Y pi mu1 mu0 delta h)
  have hL : (hRepr_memLp mXA mX P X A Y pi mu1 mu0 delta h).toLp (hRepr X A Y pi mu1 mu0 delta)
      = (AutoEIF.IncrementalPropensity.hRepr_memLp h).toLp (AutoEIF.IncrementalPropensity.hRepr delta (fun ω => pi (X ω)) A Y (fun ω => mu1 (X ω)) (fun ω => mu0 (X ω))) :=
    MemLp.toLp_congr _ _ (Filter.Eventually.of_forall fun ω =>
      congrFun (hRepr_eq mXA mX P X A Y pi mu1 mu0 delta h) ω)
  have hd : deriv P X A Y pi mu1 mu0 delta (hRepr_memLp mXA mX P X A Y pi mu1 mu0 delta h) (⊤ : Submodule ℝ ↥(L2ZeroMean P)) = AutoEIF.IncrementalPropensity.derivCLM h (⊤ : Submodule ℝ ↥(L2ZeroMean P)) := by
    simp only [deriv, AutoEIF.IncrementalPropensity.derivCLM, hL]
  rw [hc, hd]
  exact AutoEIF.IncrementalPropensity.incremental_propensity_isEIF h

#print axioms autoeif_certificate

end AutoEIF.Generated


/-! ## Type witness

Compilation and a clean axiom print establish that *something* was proved. They
do not establish *which* proposition. This declaration elaborates only if
`AutoEIF.Generated.autoeif_certificate` has exactly the type the proof route declared it would prove: the
declared functional, tangent space, derivative and candidate.

This copy lets anyone re-checking this file with `lean` re-check the binding. It
is generated together with the theorem, so it is not the check the verdict rests
on: AutoEIF's audit re-elaborates the same declared type outside this file, in
an environment rebuilt from the pinned imports where this file's own syntax and
elaborator extensions are not active, and accepts the certificate only if that
elaboration succeeds. -/
theorem AutoEIF.Generated.autoeif_certificate_binds_declared_statement :
    ∀ {Ω : Type*} (mXA mX : MeasurableSpace Ω) [m₀ : MeasurableSpace Ω] (P : Measure Ω) [IsProbabilityMeasure P] (X A Y : Ω → ℝ) (pi mu1 mu0 : ℝ → ℝ) (delta : ℝ)
    (h : AutoEIF.IncrementalPropensity.IPSILaw P mXA mX delta (fun ω => pi (X ω)) A Y (fun ω => mu1 (X ω)) (fun ω => mu0 (X ω))),
  Pathwise.IsEfficientInfluenceFunction
    P (⊤ : Submodule ℝ ↥(L2ZeroMean P))
    (deriv P X A Y pi mu1 mu0 delta (hRepr_memLp mXA mX P X A Y pi mu1 mu0 delta h) (⊤ : Submodule ℝ ↥(L2ZeroMean P)))
    (candidate mXA mX P X A Y pi mu1 mu0 delta h).toL2ZeroMean :=
  @AutoEIF.Generated.autoeif_certificate

#print axioms AutoEIF.Generated.autoeif_certificate_binds_declared_statement
-- ===== END default certificate =====

-- ===== BEGIN inlined preludes (prelude_pin.inline_prelude; verbatim from lean/proofs) =====
/-! ## Inlined from `lean/proofs/PsiDeriv.lean`

Verbatim, so this certificate is self-contained: a reader re-checking
it needs only `lean` and the pinned StatLean, not an AutoEIF checkout. -/
namespace AutoEIF.PsiDeriv

variable {Ω : Type*} [MeasurableSpace Ω]

/-- The affine path `dP_t/dP = 1 + t·s`, as a measure.

`ENNReal.ofReal` clips negatives to zero, so this definition only means what it
says where `1 + t·s ≥ 0`. Every theorem below therefore carries an explicit
admissibility hypothesis rather than relying on the clipping. -/
noncomputable def affinePath (P : Measure Ω) (s : Ω → ℝ) (t : ℝ) : Measure Ω :=
  P.withDensity (fun ω => ENNReal.ofReal (1 + t * s ω))

/-- **Ψ for the mean.** `Ψ(P) = ∫ Y dP`, as a function OF THE MEASURE — which is
the thing `representer_for` cannot supply. -/
noncomputable def psiMean (Y : Ω → ℝ) (P : Measure Ω) : ℝ := ∫ ω, Y ω ∂P

/-! ## Why a global-positivity hypothesis is vacuous -/

/-- Requiring `0 ≤ 1 + t·s ω` for EVERY real `t` forces `s ≡ 0`.

Stated as a theorem, not a comment: it is the precise reason a derivative
theorem with that hypothesis establishes nothing, and a test asserts that this
declaration exists. -/
theorem forall_t_pos_forces_zero (s : Ω → ℝ)
    (h : ∀ (t : ℝ) (ω : Ω), 0 ≤ 1 + t * s ω) : ∀ ω, s ω = 0 := by
  intro ω
  by_contra hne
  have := h (-2 / s ω) ω
  rw [div_mul_cancel₀] at this
  · norm_num at this
  · exact hne

/-! ## Local admissibility, which is what a derivative at zero actually needs -/

/-- A bounded score is admissible on a genuine neighbourhood of zero: if
`|s| ≤ M` and `|t| < 1/M` then the density `1 + t·s` is STRICTLY positive.

Strict positivity, not just `≥ 0`, so that nothing downstream depends on
`ENNReal.ofReal`'s clipping behaviour at the boundary. -/
theorem affine_density_pos {s : Ω → ℝ} {M : ℝ} (hM : 0 < M)
    (hb : ∀ ω, |s ω| ≤ M) {t : ℝ} (ht : |t| < 1 / M) (ω : Ω) :
    0 < 1 + t * s ω := by
  have h1 : |t * s ω| < 1 := by
    rw [abs_mul]
    calc |t| * |s ω| ≤ |t| * M := mul_le_mul_of_nonneg_left (hb ω) (abs_nonneg t)
      _ < (1 / M) * M := mul_lt_mul_of_pos_right ht hM
      _ = 1 := by field_simp
  have := neg_lt_of_abs_lt h1
  linarith

/-- **The path really is a probability measure** on the admissible interval.

This is the obligation that makes `affinePath` a submodel rather than an
arbitrary signed perturbation: total mass one, for every `t` with `|t| < 1/M`.
It needs the score to be mean-zero, which is what being a score means. -/
theorem affinePath_isProbabilityMeasure {P : Measure Ω} [IsProbabilityMeasure P]
    {s : Ω → ℝ} (hs : Measurable s) (hint : Integrable s P)
    (hmean : ∫ ω, s ω ∂P = 0)
    {M : ℝ} (hM : 0 < M) (hb : ∀ ω, |s ω| ≤ M) {t : ℝ} (ht : |t| < 1 / M) :
    IsProbabilityMeasure (affinePath P s t) := by
  constructor
  have hnn : 0 ≤ᵐ[P] fun ω => 1 + t * s ω :=
    Filter.Eventually.of_forall (fun ω => (affine_density_pos hM hb ht ω).le)
  have hintg : Integrable (fun ω => 1 + t * s ω) P :=
    (integrable_const 1).add (hint.const_mul t)
  have hmeas : Measurable (fun ω => ENNReal.ofReal (1 + t * s ω)) :=
    (measurable_const.add (measurable_const.mul hs)).ennreal_ofReal
  rw [affinePath, withDensity_apply _ MeasurableSet.univ, Measure.restrict_univ]
  rw [← ofReal_integral_eq_lintegral_ofReal hintg hnn]
  rw [integral_add (integrable_const 1) (hint.const_mul t), integral_const_mul,
      hmean]
  simp

/-! ## The path at its base point

Composed derivative rules state the product and quotient rules in terms of the
factors evaluated at the base point: `HasDerivAt.mul` produces `c' * d x + c x *
d'`. For the affine path that base point is `P` itself, but saying so is a
lemma, not an unfolding — `withDensity` has to be collapsed. Every nonlinear
functional below needs it, and needs it in exactly this form, because the
alternative is to leave a moment frozen at a measure that only *looks* like `P`.
-/

/-- `P_0 = P`. The path passes through the base measure. -/
theorem affinePath_zero (P : Measure Ω) (s : Ω → ℝ) : affinePath P s 0 = P := by
  simp [affinePath]

/-- Any moment of the path at `t = 0` is the corresponding moment of `P`.

Stated separately because it is the rewrite that turns a composed derivative's
base-point factors into honest baseline moments. A generated proof that could
not perform this step would have to *assume* the baseline value, that is, freeze
a moment at the baseline instead of differentiating it along the path. -/
theorem psiMean_affinePath_zero (P : Measure Ω) (Y s : Ω → ℝ) :
    psiMean Y (affinePath P s 0) = psiMean Y P := by
  rw [affinePath_zero]

#print axioms affinePath_zero
#print axioms psiMean_affinePath_zero

/-! ## The functional along the path -/

/-- `Ψ(P_t) = Ψ(P) + t·⟪Y, s⟫`, for a single admissible `t`.

The admissibility hypothesis is per-`t` and therefore satisfiable by nonzero
scores — contrast `forall_t_pos_forces_zero`. -/
theorem psiMean_affine (P : Measure Ω) [IsProbabilityMeasure P]
    (Y s : Ω → ℝ) (t : ℝ)
    (hY : Integrable Y P) (hYs : Integrable (fun ω => Y ω * s ω) P)
    (hpos : ∀ ω, 0 ≤ 1 + t * s ω)
    (hmeas : Measurable (fun ω => ENNReal.ofReal (1 + t * s ω))) :
    psiMean Y (affinePath P s t)
      = psiMean Y P + t * (∫ ω, Y ω * s ω ∂P) := by
  have hcoe : ∀ ω, (ENNReal.ofReal (1 + t * s ω)).toReal = 1 + t * s ω :=
    fun ω => ENNReal.toReal_ofReal (hpos ω)
  simp only [psiMean, affinePath]
  have hfin : ∀ᵐ ω ∂P, ENNReal.ofReal (1 + t * s ω) < ⊤ :=
    Filter.Eventually.of_forall (fun ω => ENNReal.ofReal_lt_top)
  rw [integral_withDensity_eq_integral_toReal_smul hmeas hfin]
  have : ∀ ω, (ENNReal.ofReal (1 + t * s ω)).toReal • Y ω
      = Y ω + t * (Y ω * s ω) := by
    intro ω; rw [smul_eq_mul, hcoe ω]; ring
  simp only [this]
  rw [integral_add hY (hYs.const_mul t), integral_const_mul]

/-- **The derivative, along bounded affine paths.**

`d/dt Ψ(P_t)|₀ = ⟪Y, s⟫`. The equality with the affine expression holds only on
`|t| < 1/M`, so the proof is local: it transfers the derivative across an
eventual equality on a neighbourhood of zero, rather than claiming a global
identity that would need the vacuous hypothesis.

SCOPE. This is differentiability along ONE path class. It is not
`PathwiseDifferentiableAt`, which quantifies over all QMD paths with score in
the tangent space. -/
theorem psiMean_hasDerivAt_affine (P : Measure Ω) [IsProbabilityMeasure P]
    (Y s : Ω → ℝ) {M : ℝ} (hM : 0 < M) (hb : ∀ ω, |s ω| ≤ M)
    (hs : Measurable s)
    (hY : Integrable Y P) (hYs : Integrable (fun ω => Y ω * s ω) P) :
    HasDerivAt (fun t => psiMean Y (affinePath P s t))
      (∫ ω, Y ω * s ω ∂P) 0 := by
  have hbase : HasDerivAt
      (fun t : ℝ => psiMean Y P + t * (∫ ω, Y ω * s ω ∂P))
      (∫ ω, Y ω * s ω ∂P) 0 := by
    simpa using ((hasDerivAt_id (0 : ℝ)).mul_const
      (∫ ω, Y ω * s ω ∂P)).const_add (psiMean Y P)
  refine hbase.congr_of_eventuallyEq ?_
  have hball : Metric.ball (0 : ℝ) (1 / M) ∈ nhds (0 : ℝ) :=
    Metric.ball_mem_nhds _ (by positivity)
  filter_upwards [hball] with t ht
  have ht' : |t| < 1 / M := by simpa [Real.dist_eq] using ht
  exact psiMean_affine P Y s t hY hYs
    (fun ω => (affine_density_pos hM hb ht' ω).le)
    ((measurable_const.add (measurable_const.mul hs)).ennreal_ofReal)

#print axioms forall_t_pos_forces_zero
#print axioms affine_density_pos
#print axioms affinePath_isProbabilityMeasure
#print axioms psiMean_affine
#print axioms psiMean_hasDerivAt_affine

/-! ## From the inner product to the integral

An efficient-influence-function statement is about an INNER PRODUCT in `L²₀(P)`;
the Ψ-derivative above is an INTEGRAL. A certificate whose headline mentions only
the first, while its functional block proves only the second, has two halves that
never meet — and a bridge that never reaches the headline is decorative: deleting
it leaves the headline provable. Without this lemma, a generated `mean`
certificate with the entire `psiFun` block removed still compiles and still
reports only the three standard axioms.

This lemma is the join. It lets a generated headline state its rate as `dψ g`
for the very `dψ` the influence-function clause is about, and discharge that rate
from the Ψ-derivative theorem — so the functional block becomes load-bearing in
the headline's own statement.
-/

/-- `⟪f, y⟫_{L²(P)} = ∫ f·s dP` whenever `s` is a pointwise representative of `y`.

`y` is an a.e.-equivalence class, while `affinePath P s t` needs an honest
function, so the representative is an explicit argument rather than one chosen by
the lemma. That is the whole content: the number the inner product produces and
the number the path differentiates to are the same number. -/
theorem inner_toLp_eq_integral {P : Measure Ω} [IsFiniteMeasure P]
    {f : Ω → ℝ} (hf : MemLp f 2 P) (y : Lp ℝ 2 P) {s : Ω → ℝ}
    (hy : (y : Ω → ℝ) =ᵐ[P] s) :
    inner ℝ (hf.toLp f) y = ∫ ω, f ω * s ω ∂P := by
  rw [MeasureTheory.L2.inner_def]
  apply integral_congr_ae
  filter_upwards [hf.coeFn_toLp, hy] with ω e1 e2
  have hcomm : inner ℝ (((hf.toLp f : Lp ℝ 2 P) : Ω → ℝ) ω) ((y : Ω → ℝ) ω)
      = ((y : Ω → ℝ) ω) * (((hf.toLp f : Lp ℝ 2 P) : Ω → ℝ) ω) := rfl
  rw [hcomm, e1, e2]
  ring

#print axioms inner_toLp_eq_integral



end AutoEIF.PsiDeriv

/-
CONDITIONAL EXPECTATION AS A FUNCTION OF THE MEASURE.

WHAT THIS FILE IS FOR. `autoeif.ir.CondExp(body, given)` denotes the random
function `E_P[body | σ(given)]`, and `autoeif.formal.lean_codegen.lean_expr` renders it
as Mathlib's `condExp` applied to the observation. That rendering is only
honest if the properties the derivation uses are properties `condExp` actually
has, and if the DEPENDENCE ON P is taken seriously: a conditional expectation
moves when the measure moves, and treating it as a frozen nuisance while
differentiating a functional that contains it loses terms.

This file records the second half. The first half — linearity, the tower
property, pull-out, a.e. congruence — is Mathlib's (`condExp_add`,
`condExp_smul`, `condExp_condExp_of_le`, `condExp_mul_of_stronglyMeasurable_*`,
`condExp_congr_ae`), so it is used rather than restated; the one shape the
Bayes formula needs, `P[1 + t·s | m] = 1 + t·P[s | m]`, is assembled from those
here.

WHAT IS PROVED.

  * `condExp_affinePath` — **conditional Bayes along the affine path.** For
    `dP_t/dP = 1 + t·s` with `|s| ≤ M` and `|t| < 1/M`,

        E_{P_t}[g | G] = (E_P[g|G] + t·E_P[g·s|G]) / (1 + t·E_P[s|G])   a.e.-P_t.

  * `condExp_residual_score` — `E[g·s|G] − E[g|G]·E[s|G] = E[(g − E[g|G])·s|G]`,
    the identity that turns the derivative of the Bayes formula into the
    residual form of the derivative rule below.

  * `hasDerivAt_condExp_ratio` — the derivative of the closed form at `t = 0`:
    `d/dt (A + t·B)/(1 + t·C)|₀ = B − A·C`. With `A = E[g|G]`, `B = E[g·s|G]`,
    `C = E[s|G]` and `condExp_residual_score`, that is the derivative rule
    `d/dt E_{P_t}[g|G]|₀ = E_P[(g − E_P[g|G])·s | G]`.

  * `residual_condExp_eq_zero`, `residual_orthogonal` — `E[Y − E[Y|G] | G] = 0`
    and its consequence, which is the cancellation the estimand
    `Ψ(P) = E[(Y − m_P(Z))²]` turns on.

  * `hasDerivAt_condExp_square_affine` — the COMPLETE scalar derivative of
    `E_{P_t}[E_{P_t}[g|G]^2]`. Reverse absolute continuity first transports the
    per-t Bayes identity to P. Local scalar integral equality then connects the
    target to a fixed-coefficient rational curve, whose derivative has the
    uniform integrable bound `144 K² M` on `|t| < 1/(2M)`.
  * `hasDerivAt_condExp_square_fixed` — fixed-Q outer integration on the SAME
    measurable observation space, with explicit `Q ≪ P`. There is no outer
    score term. A coordinate-domain Q_X requires a separate version/map bridge.

SCOPE AND LIMITS.

  * ONE PATH CLASS. `affinePath` with a BOUNDED score, exactly as in
    `PsiDeriv.lean`. It is not `PathwiseDifferentiableAt`, which quantifies over
    every QMD path with score in the tangent space.
  * PER-`t` ALMOST EVERYWHERE, NOT A COMMON NULL SET. `condExp_affinePath` is an
    a.e. identity FOR EACH FIXED `t`, and the exceptional set may depend on `t`.
    Nothing here upgrades that to "one null set outside which the identity holds
    for every nearby `t`", and the upgrade is not a presentational detail: the
    measure and the conditional version both move with `t`, so it would need an
    uncountable union of null sets. Any argument that differentiates
    `t ↦ E_{P_t}[g|G]` pointwise in `ω` needs the common-null-set form and must
    therefore supply it itself. `hasDerivAt_condExp_path_pointwise` does not need
    it: it is a statement about the CLOSED FORM `t ↦ (A ω + tB ω)/(1 + tC ω)`
    at a fixed `ω`, which is `t`-independent data, so no common null set is
    needed.
  * BOUNDED INTEGRAND. `g` is assumed bounded, which is what makes every
    interchange below elementary; the unbounded case is not covered.
  * `hasDerivAt_condExp_ratio` differentiates the CLOSED FORM the Bayes
    formula supplies. It is a statement about `t ↦ (A + tB)/(1 + tC)` at a
    fixed `ω`, not about differentiating `t ↦ E_{P_t}[g|G]` as a curve in L²,
    and it says nothing about interchanging that derivative with an outer
    integral. So it is NOT by itself a derivative of a functional: the
    bounded conditional-square theorem below supplies differentiation under the
    integral for its fixed-coefficient rational curve and proves the outer
    scalar derivative of that bounded target. It does not prove differentiation
    in L² or a moving-integrand conditional rule. The separate residual-square
    functional `Ψ(P) = E[(Y − m_P(Z))²]` is not claimed here.
  * GENERATION SCOPE. This lemma file alone is not a certificate for arbitrary
    input. A generated instance must bind the actual source, path, derivative
    and candidate, and establish the required outer scalar argument within its
    declared scope.
-/

open MeasureTheory
open scoped ENNReal

namespace AutoEIF.CondExpPath

variable {Ω : Type*} {m₀ : MeasurableSpace Ω}

/-- The affine path `dP_t/dP = 1 + t·s`, as in `AutoEIF.PsiDeriv`. -/
noncomputable def affinePath (P : Measure[m₀] Ω) (s : Ω → ℝ) (t : ℝ) :
    Measure[m₀] Ω :=
  P.withDensity (fun ω => ENNReal.ofReal (1 + t * s ω))

/-- A bounded score is admissible on a genuine neighbourhood of zero. -/
theorem affine_density_pos {s : Ω → ℝ} {M : ℝ} (hM : 0 < M)
    (hb : ∀ ω, |s ω| ≤ M) {t : ℝ} (ht : |t| < 1 / M) (ω : Ω) :
    0 < 1 + t * s ω := by
  have h1 : |t * s ω| < 1 := by
    rw [abs_mul]
    calc |t| * |s ω| ≤ |t| * M := mul_le_mul_of_nonneg_left (hb ω) (abs_nonneg t)
      _ < (1 / M) * M := mul_lt_mul_of_pos_right ht hM
      _ = 1 := by field_simp
  have := neg_lt_of_abs_lt h1
  linarith

theorem abs_t_mul_M_lt_one {M t : ℝ} (hM : 0 < M) (ht : |t| < 1 / M) :
    |t| * M < 1 := by
  have := mul_lt_mul_of_pos_right ht hM
  rwa [one_div, inv_mul_cancel₀ (ne_of_gt hM)] at this

/-- A set integral against the path is a weighted set integral against `P`. -/
theorem setIntegral_affinePath (P : Measure[m₀] Ω) (s : Ω → ℝ) (t : ℝ)
    (hs : Measurable s) (hpos : ∀ ω, 0 ≤ 1 + t * s ω)
    {A : Set Ω} (hA : MeasurableSet A) (h : Ω → ℝ) :
    ∫ ω in A, h ω ∂(affinePath P s t) = ∫ ω in A, (1 + t * s ω) * h ω ∂P := by
  have hmeas : Measurable (fun ω => ENNReal.ofReal (1 + t * s ω)) :=
    (measurable_const.add (measurable_const.mul hs)).ennreal_ofReal
  rw [affinePath, setIntegral_withDensity_eq_setIntegral_toReal_smul hmeas
      (Filter.Eventually.of_forall (fun ω => ENNReal.ofReal_lt_top)) h hA]
  refine integral_congr_ae (Filter.Eventually.of_forall (fun ω => ?_))
  show (ENNReal.ofReal (1 + t * s ω)).toReal • h ω = (1 + t * s ω) * h ω
  rw [smul_eq_mul, ENNReal.toReal_ofReal (hpos ω)]

/-- The same, over the whole space. -/
theorem integral_affinePath (P : Measure[m₀] Ω) (s : Ω → ℝ) (t : ℝ)
    (hs : Measurable s) (hpos : ∀ ω, 0 ≤ 1 + t * s ω) (h : Ω → ℝ) :
    ∫ ω, h ω ∂(affinePath P s t) = ∫ ω, (1 + t * s ω) * h ω ∂P := by
  have hmeas : Measurable (fun ω => ENNReal.ofReal (1 + t * s ω)) :=
    (measurable_const.add (measurable_const.mul hs)).ennreal_ofReal
  rw [affinePath, integral_withDensity_eq_integral_toReal_smul hmeas
      (Filter.Eventually.of_forall (fun ω => ENNReal.ofReal_lt_top)) h]
  refine integral_congr_ae (Filter.Eventually.of_forall (fun ω => ?_))
  show (ENNReal.ofReal (1 + t * s ω)).toReal • h ω = (1 + t * s ω) * h ω
  rw [smul_eq_mul, ENNReal.toReal_ofReal (hpos ω)]

theorem isFiniteMeasure_affinePath (P : Measure[m₀] Ω) [IsProbabilityMeasure P]
    (s : Ω → ℝ) {M : ℝ} (hsb : ∀ ω, |s ω| ≤ M) (t : ℝ) :
    IsFiniteMeasure (affinePath P s t) := by
  refine isFiniteMeasure_withDensity ?_
  have hb : ∀ ω, ENNReal.ofReal (1 + t * s ω) ≤ ENNReal.ofReal (1 + |t| * M) := by
    intro ω
    refine ENNReal.ofReal_le_ofReal ?_
    have : t * s ω ≤ |t| * M := by
      calc t * s ω ≤ |t * s ω| := le_abs_self _
        _ = |t| * |s ω| := abs_mul t (s ω)
        _ ≤ |t| * M := mul_le_mul_of_nonneg_left (hsb ω) (abs_nonneg t)
    linarith
  have hle : ∫⁻ ω, ENNReal.ofReal (1 + t * s ω) ∂P ≤ ENNReal.ofReal (1 + |t| * M) := by
    calc ∫⁻ ω, ENNReal.ofReal (1 + t * s ω) ∂P
        ≤ ∫⁻ _, ENNReal.ofReal (1 + |t| * M) ∂P := lintegral_mono hb
      _ = ENNReal.ofReal (1 + |t| * M) * P Set.univ := by simp
      _ = ENNReal.ofReal (1 + |t| * M) := by simp
  exact ne_top_of_le_ne_top (by simp) hle

theorem affinePath_ac (P : Measure[m₀] Ω) (s : Ω → ℝ) (t : ℝ) :
    affinePath P s t ≪ P := withDensity_absolutelyContinuous P _

/-- A bounded a.e.-strongly-measurable function is integrable on a finite
measure. -/
theorem integrable_of_bounded {μ : Measure[m₀] Ω} [IsFiniteMeasure μ] {f : Ω → ℝ}
    (hf : AEStronglyMeasurable f μ) {K : ℝ} (hb : ∀ᵐ ω ∂μ, |f ω| ≤ K) :
    Integrable f μ :=
  (integrable_const K).mono' hf (by simpa [Real.norm_eq_abs] using hb)

/-- A bounded function has a bounded conditional expectation. -/
theorem condExp_abs_le {m : MeasurableSpace Ω} {P : Measure[m₀] Ω}
    [IsProbabilityMeasure P] {f : Ω → ℝ} {K : ℝ} (hK : 0 ≤ K)
    (hb : ∀ ω, |f ω| ≤ K) : ∀ᵐ ω ∂P, |(P[f | m]) ω| ≤ K := by
  have := ae_bdd_condExp_of_ae_bdd (m := m) (μ := P) (f := f) (R := ⟨K, hK⟩)
    (Filter.Eventually.of_forall hb)
  filter_upwards [this] with ω hω
  simpa using hω

/-- The conditional denominator is bounded away from zero on the admissible
interval — which is what lets the Bayes formula below divide by it. -/
theorem condExp_denom_pos {m : MeasurableSpace Ω}
    (P : Measure[m₀] Ω) [IsProbabilityMeasure P] {s : Ω → ℝ} {M : ℝ} (hM : 0 < M)
    (hsb : ∀ ω, |s ω| ≤ M) {t : ℝ} (ht : |t| < 1 / M) :
    ∀ᵐ ω ∂P, 0 < 1 + t * (P[s | m]) ω := by
  have hbdd : ∀ᵐ ω ∂P, |s ω| ≤ (⟨M, hM.le⟩ : NNReal) :=
    Filter.Eventually.of_forall (fun ω => hsb ω)
  have hC := ae_bdd_condExp_of_ae_bdd (m := m) (μ := P) hbdd
  filter_upwards [hC] with ω hω
  have hle : |(P[s | m]) ω| ≤ M := by simpa using hω
  have h1 : |t * (P[s | m]) ω| < 1 := by
    rw [abs_mul]
    calc |t| * |(P[s | m]) ω| ≤ |t| * M := mul_le_mul_of_nonneg_left hle (abs_nonneg t)
      _ < (1 / M) * M := mul_lt_mul_of_pos_right ht hM
      _ = 1 := by field_simp
  have := neg_lt_of_abs_lt h1
  linarith

/-- Linearity, in the exact shape the Bayes formula needs. -/
theorem condExp_one_add_smul {m : MeasurableSpace Ω} (hm : m ≤ m₀)
    {P : Measure[m₀] Ω} [IsProbabilityMeasure P] {s : Ω → ℝ}
    (hs : Integrable s P) (t : ℝ) :
    P[fun ω => 1 + t * s ω | m] =ᵐ[P] fun ω => 1 + t * (P[s | m]) ω := by
  have hadd : P[fun ω => 1 + t * s ω | m]
      =ᵐ[P] P[fun _ => (1 : ℝ) | m] + P[fun ω => t * s ω | m] :=
    condExp_add (integrable_const 1) (hs.const_mul t) m
  have hconst : P[fun _ => (1 : ℝ) | m] = fun _ => (1 : ℝ) :=
    condExp_const (μ := P) hm 1
  have hsmul : P[fun ω => t * s ω | m] =ᵐ[P] fun ω => t * (P[s | m]) ω := by
    simpa [smul_eq_mul] using (condExp_smul (𝕜 := ℝ) (μ := P) t s m)
  filter_upwards [hadd, hsmul] with ω h1 h2
  rw [h1]
  simp [Pi.add_apply, hconst, h2]

/-! ## Conditional Bayes along the path -/

/-- **Conditional Bayes along the affine path.**

`E_{P_t}[g | G] = (E_P[g|G] + t·E_P[g·s|G]) / (1 + t·E_P[s|G])`.

This is the statement that makes a conditional expectation a function OF THE
MEASURE. Freezing `E_P[g|G]` while differentiating a functional that contains
it loses exactly the terms this formula supplies. -/
theorem condExp_affinePath {m : MeasurableSpace Ω} (hm : m ≤ m₀)
    (P : Measure[m₀] Ω) [IsProbabilityMeasure P] {g s : Ω → ℝ}
    {K M : ℝ} (hK : 0 ≤ K) (hM : 0 < M)
    (hs : Measurable[m₀] s) (hsb : ∀ ω, |s ω| ≤ M)
    (hg : StronglyMeasurable[m₀] g) (hgb : ∀ ω, |g ω| ≤ K)
    {t : ℝ} (ht : |t| < 1 / M) :
    (affinePath P s t)[g | m] =ᵐ[affinePath P s t]
      fun ω => ((P[g | m]) ω + t * (P[fun ω => g ω * s ω | m]) ω)
                 / (1 + t * (P[s | m]) ω) := by
  haveI hfin : IsFiniteMeasure (affinePath P s t) :=
    isFiniteMeasure_affinePath P s hsb t
  have hpos : ∀ ω, (0:ℝ) < 1 + t * s ω := affine_density_pos hM hsb ht
  have hac : affinePath P s t ≪ P := affinePath_ac P s t
  have hlow : 0 < 1 - |t| * M := by
    have := abs_t_mul_M_lt_one hM ht; linarith
  have hsi : Integrable s P :=
    integrable_of_bounded hs.stronglyMeasurable.aestronglyMeasurable
      (Filter.Eventually.of_forall hsb)
  have hgi : Integrable g P :=
    integrable_of_bounded hg.aestronglyMeasurable (Filter.Eventually.of_forall hgb)
  have hgsb : ∀ ω, |g ω * s ω| ≤ K * M := by
    intro ω
    rw [abs_mul]
    exact mul_le_mul (hgb ω) (hsb ω) (abs_nonneg _) hK
  have hgsi : Integrable (fun ω => g ω * s ω) P :=
    integrable_of_bounded (hg.mul hs.stronglyMeasurable).aestronglyMeasurable
      (Filter.Eventually.of_forall hgsb)
  set A := P[g | m] with hAdef
  set B := P[fun ω => g ω * s ω | m] with hBdef
  set C := P[s | m] with hCdef
  set cand : Ω → ℝ := fun ω => (A ω + t * B ω) / (1 + t * C ω) with hcanddef
  have hcm : StronglyMeasurable[m] cand :=
    ((stronglyMeasurable_condExp (m := m) (f := g)).add
        (stronglyMeasurable_const.mul stronglyMeasurable_condExp)).div
      (stronglyMeasurable_const.add
        (stronglyMeasurable_const.mul stronglyMeasurable_condExp))
  have hAb : ∀ᵐ ω ∂P, |A ω| ≤ K := condExp_abs_le hK hgb
  have hBb : ∀ᵐ ω ∂P, |B ω| ≤ K * M := condExp_abs_le (by positivity) hgsb
  have hCb : ∀ᵐ ω ∂P, |C ω| ≤ M := condExp_abs_le hM.le hsb
  have hdenlb : ∀ᵐ ω ∂P, 1 - |t| * M ≤ 1 + t * C ω := by
    filter_upwards [hCb] with ω hc
    have h2 : |t * C ω| ≤ |t| * M := by
      rw [abs_mul]; exact mul_le_mul_of_nonneg_left hc (abs_nonneg t)
    have := (abs_le.1 h2).1
    linarith
  have hdenpos : ∀ᵐ ω ∂P, 0 < 1 + t * C ω := by
    filter_upwards [hdenlb] with ω h; linarith
  set Kb : ℝ := (K + |t| * (K * M)) / (1 - |t| * M) with hKbdef
  have hKb0 : 0 ≤ Kb := by
    refine div_nonneg ?_ hlow.le
    have : 0 ≤ |t| * (K * M) := by positivity
    linarith
  have hcandb : ∀ᵐ ω ∂P, |cand ω| ≤ Kb := by
    filter_upwards [hAb, hBb, hdenlb, hdenpos] with ω ha hb hdl hd
    have hN : |A ω + t * B ω| ≤ K + |t| * (K * M) := by
      calc |A ω + t * B ω| ≤ |A ω| + |t * B ω| := abs_add_le _ _
        _ ≤ K + |t| * (K * M) := by
            rw [abs_mul]
            exact add_le_add ha (mul_le_mul_of_nonneg_left hb (abs_nonneg t))
    have hNnn : (0:ℝ) ≤ |A ω + t * B ω| := abs_nonneg _
    have hKbD : Kb * (1 - |t| * M) = K + |t| * (K * M) := by
      rw [hKbdef]; field_simp
    have heq : |cand ω| * (1 + t * C ω) = |A ω + t * B ω| := by
      rw [hcanddef]
      simp only
      rw [abs_div, abs_of_pos hd]
      field_simp
    have hkey : |cand ω| * (1 + t * C ω) ≤ Kb * (1 + t * C ω) := by
      rw [heq]
      nlinarith [hN, hdl, hKb0, hKbD]
    exact le_of_mul_le_mul_right hkey hd
  have hcandμ' : Integrable cand (affinePath P s t) :=
    integrable_of_bounded (hcm.mono hm).aestronglyMeasurable (hac.ae_le hcandb)
  have hgμ' : Integrable g (affinePath P s t) :=
    integrable_of_bounded hg.aestronglyMeasurable (Filter.Eventually.of_forall hgb)
  have hdensP : Integrable (fun ω => 1 + t * s ω) P :=
    (integrable_const 1).add (hsi.const_mul t)
  have hprodP : Integrable (fun ω => (1 + t * s ω) * cand ω) P := by
    refine integrable_of_bounded
      (((stronglyMeasurable_const.add
        (stronglyMeasurable_const.mul hs.stronglyMeasurable)).mul
          (hcm.mono hm)).aestronglyMeasurable)
      (K := (1 + |t| * M) * Kb) ?_
    filter_upwards [hcandb] with ω hc
    rw [abs_mul, abs_of_pos (hpos ω)]
    refine mul_le_mul ?_ hc (abs_nonneg _) (by positivity)
    have h2 : t * s ω ≤ |t| * M := by
      calc t * s ω ≤ |t * s ω| := le_abs_self _
        _ = |t| * |s ω| := abs_mul t (s ω)
        _ ≤ |t| * M := mul_le_mul_of_nonneg_left (hsb ω) (abs_nonneg t)
    linarith
  refine (ae_eq_condExp_of_forall_setIntegral_eq hm hgμ'
    (fun E _ _ => hcandμ'.integrableOn) ?_ (hcm.aestronglyMeasurable)).symm
  intro E hE _
  have hE₀ : MeasurableSet[m₀] E := hm E hE
  rw [setIntegral_affinePath P s t hs (fun ω => (hpos ω).le) hE₀,
      setIntegral_affinePath P s t hs (fun ω => (hpos ω).le) hE₀]
  have hR : ∫ ω in E, (1 + t * s ω) * g ω ∂P
      = ∫ ω in E, A ω ∂P + t * ∫ ω in E, B ω ∂P := by
    rw [hAdef, hBdef, setIntegral_condExp hm hgi hE, setIntegral_condExp hm hgsi hE]
    rw [setIntegral_congr_ae hE₀ (Filter.Eventually.of_forall
      (fun ω _ => by ring :
        ∀ ω, ω ∈ E → (1 + t * s ω) * g ω = g ω + t * (g ω * s ω)))]
    rw [integral_add hgi.integrableOn (hgsi.const_mul t).integrableOn,
        integral_const_mul]
  have hpull : P[fun ω => (1 + t * s ω) * cand ω | m]
      =ᵐ[P] (P[fun ω => 1 + t * s ω | m]) * cand :=
    condExp_mul_of_stronglyMeasurable_right hcm hprodP hdensP
  have hclear : ∀ᵐ ω ∂P, (1 + t * C ω) * cand ω = A ω + t * B ω := by
    filter_upwards [hdenpos] with ω hd
    rw [hcanddef]
    field_simp
  have hL : ∫ ω in E, (1 + t * s ω) * cand ω ∂P
      = ∫ ω in E, A ω ∂P + t * ∫ ω in E, B ω ∂P := by
    rw [← setIntegral_condExp hm hprodP hE]
    have hcongr : ∀ᵐ ω ∂P, (P[fun ω => (1 + t * s ω) * cand ω | m]) ω
        = A ω + t * B ω := by
      filter_upwards [hpull, condExp_one_add_smul hm hsi t, hclear] with ω e1 e2 e3
      rw [e1]
      simp only [Pi.mul_apply]
      rw [e2]
      exact e3
    rw [setIntegral_congr_ae hE₀ (by filter_upwards [hcongr] with ω h using
      fun _ => h)]
    have hAint : IntegrableOn A E P := integrable_condExp.integrableOn
    have hBint : IntegrableOn (fun ω => t * B ω) E P :=
      (integrable_condExp.const_mul t).integrableOn
    rw [integral_add hAint hBint, integral_const_mul]
  rw [hL, hR]

/-! ## The derivative rule -/

/-- `E[g·s|G] − E[g|G]·E[s|G] = E[(g − E[g|G])·s | G]`.

The bridge between the derivative of the Bayes formula and the residual form
of the derivative rule. Pull-out is what does the work: `E[g|G]` is
`G`-measurable, so it comes out of the inner conditional expectation. -/
theorem condExp_residual_score {m : MeasurableSpace Ω} (hm : m ≤ m₀)
    {P : Measure[m₀] Ω} [IsProbabilityMeasure P] {g s : Ω → ℝ}
    (hgs : Integrable (fun ω => g ω * s ω) P)
    (hs : Integrable s P)
    (hAs : Integrable (fun ω => (P[g | m]) ω * s ω) P) :
    P[fun ω => (g ω - (P[g | m]) ω) * s ω | m]
      =ᵐ[P] fun ω => (P[fun ω => g ω * s ω | m]) ω
                       - (P[g | m]) ω * (P[s | m]) ω := by
  have hexp : (fun ω => (g ω - (P[g | m]) ω) * s ω)
      = fun ω => g ω * s ω - (P[g | m]) ω * s ω := by
    funext ω; ring
  rw [hexp]
  have hsub : P[fun ω => g ω * s ω - (P[g | m]) ω * s ω | m]
      =ᵐ[P] P[fun ω => g ω * s ω | m] - P[fun ω => (P[g | m]) ω * s ω | m] :=
    condExp_sub hgs hAs m
  have hpull : P[fun ω => (P[g | m]) ω * s ω | m]
      =ᵐ[P] fun ω => (P[g | m]) ω * (P[s | m]) ω :=
    condExp_mul_of_stronglyMeasurable_left stronglyMeasurable_condExp hAs hs
  filter_upwards [hsub, hpull] with ω h1 h2
  rw [h1]
  simp [Pi.sub_apply, h2]

/-- **The density-path derivative rule for a conditional expectation.**

`d/dt (E_P[g|G] + t·E_P[g·s|G]) / (1 + t·E_P[s|G])` at `t = 0` equals
`E_P[g·s|G] − E_P[g|G]·E_P[s|G]`, which `condExp_residual_score` identifies
with `E_P[(g − E_P[g|G])·s | G]`.

SCOPE. Combined with `condExp_affinePath` this is the derivative rule for a
`t`-independent integrand. It differentiates the closed form at a fixed `ω`; it
is not a statement in `L²`, and it does not interchange with an outer
integral. -/
theorem hasDerivAt_condExp_ratio (a b c : ℝ) :
    HasDerivAt (fun t : ℝ => (a + t * b) / (1 + t * c)) (b - a * c) 0 := by
  have hnum : HasDerivAt (fun t : ℝ => a + t * b) b 0 := by
    simpa using ((hasDerivAt_id (0 : ℝ)).mul_const b).const_add a
  have hden : HasDerivAt (fun t : ℝ => 1 + t * c) c 0 := by
    simpa using ((hasDerivAt_id (0 : ℝ)).mul_const c).const_add (1 : ℝ)
  have hne : (1 : ℝ) + 0 * c ≠ 0 := by norm_num
  have := hnum.div hden hne
  convert this using 1
  ring

/-- **The conditional-expectation derivative rule, assembled.**

`d/dt E_{P_t}[g | G]|₀ = E_P[(g − E_P[g|G])·s | G]`, almost everywhere,
where the left side is the closed form `condExp_affinePath` supplies.

The two ingredients are `hasDerivAt_condExp_ratio` (the derivative of the
closed form is `B − A·C`) and `condExp_residual_score` (`B − A·C` IS
`E[(g − E[g|G])·s | G]`). Stated as a theorem so that Lean checks the
combination of the two lemmas.

SCOPE, again: this differentiates the closed form pointwise in `ω`. It is not a
derivative in L², and it does not interchange with an outer integral. -/
theorem hasDerivAt_condExp_path_pointwise {m : MeasurableSpace Ω} (hm : m ≤ m₀)
    {P : Measure[m₀] Ω} [IsProbabilityMeasure P] {g s : Ω → ℝ}
    (hgs : Integrable (fun ω => g ω * s ω) P)
    (hs : Integrable s P)
    (hAs : Integrable (fun ω => (P[g | m]) ω * s ω) P) :
    ∀ᵐ ω ∂P, HasDerivAt
      (fun t : ℝ => ((P[g | m]) ω + t * (P[fun ω => g ω * s ω | m]) ω)
                      / (1 + t * (P[s | m]) ω))
      ((P[fun ω => (g ω - (P[g | m]) ω) * s ω | m]) ω) 0 := by
  filter_upwards [condExp_residual_score hm hgs hs hAs] with ω hω
  have h := hasDerivAt_condExp_ratio ((P[g | m]) ω)
    ((P[fun ω => g ω * s ω | m]) ω) ((P[s | m]) ω)
  rwa [← hω] at h

/-! ## Complete outer scalar derivatives

The fixed baseline functions in the rational curve have a common a.e. bound.
The moving conditional version is used only to prove a scalar equality for each
fixed nearby t. In particular no interchange of `∀ t, ∀ᵐ ω` is made.
-/

/-- Strict local positivity supplies the missing direction of absolute continuity. -/
theorem affinePath_reverse_ac (P : Measure[m₀] Ω) {s : Ω → ℝ}
    (hs : Measurable s) {M : ℝ} (hM : 0 < M) (hsb : ∀ ω, |s ω| ≤ M)
    {t : ℝ} (ht : |t| < 1 / M) : P ≪ affinePath P s t := by
  apply withDensity_absolutelyContinuous'
    (measurable_const.add (measurable_const.mul hs)).ennreal_ofReal.aemeasurable
  exact Filter.Eventually.of_forall fun ω =>
    ne_of_gt (ENNReal.ofReal_pos.mpr (affine_density_pos hM hsb ht ω))

/-- Bayes at each fixed t, transported from P_t to P by reverse AC. -/
theorem condExp_affinePath_baseline_ae {m : MeasurableSpace Ω} (hm : m ≤ m₀)
    (P : Measure[m₀] Ω) [IsProbabilityMeasure P] {g s : Ω → ℝ}
    {K M : ℝ} (hK : 0 ≤ K) (hM : 0 < M)
    (hs : Measurable[m₀] s) (hsb : ∀ ω, |s ω| ≤ M)
    (hg : StronglyMeasurable[m₀] g) (hgb : ∀ ω, |g ω| ≤ K)
    {t : ℝ} (ht : |t| < 1 / M) :
    (affinePath P s t)[g | m] =ᵐ[P]
      fun ω => ((P[g | m]) ω + t * (P[fun ω => g ω * s ω | m]) ω)
        / (1 + t * (P[s | m]) ω) :=
  (affinePath_reverse_ac P hs hM hsb ht).ae_le
    (condExp_affinePath hm P hK hM hs hsb hg hgb ht)

/-- Scalar integrand for a rational conditional curve and an affine outer weight.
The same construction with v=0 is the fixed-measure rule. -/
noncomputable def weightedRatioSquare (a b c v t : ℝ) : ℝ :=
  (1 + t * v) * ((a + t * b) / (1 + t * c)) ^ 2

noncomputable def weightedRatioSquareDeriv (a b c v t : ℝ) : ℝ :=
  v * ((a + t * b) / (1 + t * c)) ^ 2 +
    (1 + t * v) * (2 * ((a + t * b) / (1 + t * c)) *
      ((b - a * c) / (1 + t * c) ^ 2))

theorem hasDerivAt_weightedRatioSquare (a b c v t : ℝ)
    (hd : 1 + t * c ≠ 0) :
    HasDerivAt (weightedRatioSquare a b c v)
      (weightedRatioSquareDeriv a b c v t) t := by
  have hn : HasDerivAt (fun x : ℝ => a + x * b) b t := by
    simpa using ((hasDerivAt_id t).mul_const b).const_add a
  have hd' : HasDerivAt (fun x : ℝ => 1 + x * c) c t := by
    simpa using ((hasDerivAt_id t).mul_const c).const_add (1 : ℝ)
  have hq : HasDerivAt (fun x : ℝ => (a + x * b) / (1 + x * c))
      ((b - a * c) / (1 + t * c) ^ 2) t := by
    convert hn.div hd' hd using 1 <;> ring
  have hv : HasDerivAt (fun x : ℝ => 1 + x * v) v t := by
    simpa using ((hasDerivAt_id t).mul_const v).const_add (1 : ℝ)
  convert hv.mul (hq.pow 2) using 1 <;>
    simp only [weightedRatioSquare, weightedRatioSquareDeriv, Pi.pow_apply,
      Nat.cast_ofNat, pow_one] <;> ring

/-- Explicit uniform envelope on the half-radius. It depends only on the
bounded input and score, not t or an uncountable family of conditional versions. -/
theorem weightedRatioSquareDeriv_bound {a b c v t K M : ℝ}
    (hK : 0 ≤ K) (hM : 0 < M) (ha : |a| ≤ K) (hb : |b| ≤ K * M)
    (hc : |c| ≤ M) (hv : |v| ≤ M) (ht : |t| < 1 / (2 * M)) :
    |weightedRatioSquareDeriv a b c v t| ≤ 144 * K ^ 2 * M := by
  have htM : |t| * M < 1 / 2 := by
    have := abs_t_mul_M_lt_one (by positivity : 0 < 2 * M) ht
    nlinarith
  have htc : |t * c| ≤ |t| * M := by
    rw [abs_mul]; exact mul_le_mul_of_nonneg_left hc (abs_nonneg _)
  have htv : |t * v| ≤ |t| * M := by
    rw [abs_mul]; exact mul_le_mul_of_nonneg_left hv (abs_nonneg _)
  have hden : 1 / 2 < 1 + t * c := by
    have := (abs_le.mp htc).1; linarith
  have hnum : |a + t * b| ≤ 2 * K := by
    calc |a + t * b| ≤ |a| + |t * b| := abs_add_le _ _
      _ ≤ K + |t| * (K * M) := by
        rw [abs_mul]
        exact add_le_add ha (mul_le_mul_of_nonneg_left hb (abs_nonneg _))
      _ ≤ 2 * K := by
        nlinarith [mul_nonneg hK (sub_nonneg.mpr htM.le)]
  have hq : |(a + t * b) / (1 + t * c)| ≤ 4 * K := by
    rw [abs_div, abs_of_pos (by linarith : 0 < 1 + t * c), div_le_iff₀ (by linarith)]
    nlinarith [mul_nonneg hK (sub_nonneg.mpr hden.le)]
  have hbc : |b - a * c| ≤ 2 * K * M := by
    calc |b - a * c| ≤ |b| + |a * c| := by simpa using abs_sub_le b 0 (a * c)
      _ ≤ K * M + K * M := by
        rw [abs_mul]
        exact add_le_add hb (mul_le_mul ha hc (abs_nonneg _) hK)
      _ = 2 * K * M := by ring
  have hqd : |(b - a * c) / (1 + t * c) ^ 2| ≤ 8 * K * M := by
    rw [abs_div, abs_of_nonneg (sq_nonneg (1 + t * c)),
      div_le_iff₀ (sq_pos_of_pos (by linarith))]
    have hsq : 1 / 4 ≤ (1 + t * c) ^ 2 := by nlinarith
    nlinarith [mul_nonneg (by positivity : 0 ≤ K * M) (sub_nonneg.mpr hsq)]
  have hw : |1 + t * v| ≤ 2 := by
    calc |1 + t * v| ≤ |(1 : ℝ)| + |t * v| := abs_add_le _ _
      _ ≤ 2 := by norm_num at *; linarith
  unfold weightedRatioSquareDeriv
  calc
    |v * ((a + t * b) / (1 + t * c)) ^ 2 +
        (1 + t * v) * (2 * ((a + t * b) / (1 + t * c)) *
          ((b - a * c) / (1 + t * c) ^ 2))|
      ≤ |v| * |(a + t * b) / (1 + t * c)| ^ 2 +
        |1 + t * v| * (2 * |(a + t * b) / (1 + t * c)| *
          |(b - a * c) / (1 + t * c) ^ 2|) := by
        calc _ ≤ |v * ((a + t * b) / (1 + t * c)) ^ 2| +
            |(1 + t * v) * (2 * ((a + t * b) / (1 + t * c)) *
              ((b - a * c) / (1 + t * c) ^ 2))| := abs_add_le _ _
          _ = _ := by
            rw [abs_mul, abs_pow, abs_mul, abs_mul, abs_mul]
            norm_num
    _ ≤ M * (4 * K) ^ 2 + 2 * (2 * (4 * K) * (8 * K * M)) := by
      gcongr
    _ = 144 * K ^ 2 * M := by ring

/-- Generic outer-integral rule. All derivative and domination hypotheses are
proved here from bounds on four fixed measurable functions. -/
theorem hasDerivAt_integral_weighted_ratio_square
    (Q : Measure[m₀] Ω) [IsFiniteMeasure Q] (A B C V : Ω → ℝ)
    (hA : StronglyMeasurable A) (hB : StronglyMeasurable B)
    (hC : StronglyMeasurable C) (hV : StronglyMeasurable V)
    {K M : ℝ} (hK : 0 ≤ K) (hM : 0 < M)
    (hb : ∀ᵐ ω ∂Q, |A ω| ≤ K ∧ |B ω| ≤ K * M ∧ |C ω| ≤ M ∧ |V ω| ≤ M) :
    HasDerivAt (fun t => ∫ ω, weightedRatioSquare (A ω) (B ω) (C ω) (V ω) t ∂Q)
      (∫ ω, V ω * (A ω) ^ 2 + 2 * A ω * (B ω - A ω * C ω) ∂Q) 0 := by
  let F := fun t ω => weightedRatioSquare (A ω) (B ω) (C ω) (V ω) t
  let F' := fun t ω => weightedRatioSquareDeriv (A ω) (B ω) (C ω) (V ω) t
  have hFm (t : ℝ) : StronglyMeasurable (F t) := by
    dsimp [F, weightedRatioSquare]
    exact (stronglyMeasurable_const.add (stronglyMeasurable_const.mul hV)).mul
      (((hA.add (stronglyMeasurable_const.mul hB)).div
        (stronglyMeasurable_const.add (stronglyMeasurable_const.mul hC))).pow 2)
  have hFi : Integrable (F 0) Q := by
    apply integrable_of_bounded (hFm 0).aestronglyMeasurable (K := K ^ 2)
    filter_upwards [hb] with ω h
    simpa [F, weightedRatioSquare, abs_pow] using pow_le_pow_left₀ (abs_nonneg _) h.1 2
  have hF'm : AEStronglyMeasurable (F' 0) Q := by
    simpa [F', weightedRatioSquareDeriv] using
      ((hV.mul (hA.pow 2)).add
        ((stronglyMeasurable_const.mul hA).mul (hB.sub (hA.mul hC)))).aestronglyMeasurable
  have hbound : ∀ᵐ ω ∂Q, ∀ t ∈ Metric.ball (0 : ℝ) (1 / (2 * M)),
      ‖F' t ω‖ ≤ 144 * K ^ 2 * M := by
    filter_upwards [hb] with ω h t ht
    exact weightedRatioSquareDeriv_bound hK hM h.1 h.2.1 h.2.2.1 h.2.2.2
      (by simpa [Real.dist_eq] using ht)
  have hdiff : ∀ᵐ ω ∂Q, ∀ t ∈ Metric.ball (0 : ℝ) (1 / (2 * M)),
      HasDerivAt (fun x => F x ω) (F' t ω) t := by
    filter_upwards [hb] with ω h t ht
    apply hasDerivAt_weightedRatioSquare
    have ht' : |t| < 1 / M := by
      have ht'' : |t| < 1 / (2 * M) := by simpa [Real.dist_eq] using ht
      have : 1 / (2 * M) < 1 / M := one_div_lt_one_div_of_lt hM (by linarith)
      exact ht''.trans this
    exact ne_of_gt (affine_density_pos hM (fun _ : Unit => h.2.2.1) ht' ())
  have hd := (hasDerivAt_integral_of_dominated_loc_of_deriv_le
    (Metric.ball_mem_nhds (0 : ℝ) (by positivity : 0 < 1 / (2 * M)))
    (Filter.Eventually.of_forall fun t => (hFm t).aestronglyMeasurable)
    hFi hF'm hbound (integrable_const (144 * K ^ 2 * M)) hdiff).2
  simpa [F, F', weightedRatioSquareDeriv] using hd

/-- Derivative of the COMPLETE scalar target E_{P_t}[E_{P_t}[g|m]^2].
The outer variation is the first summand. Mean-zero scores additionally give
probability paths by the PsiDeriv adapter; the calculus holds even for
the finite positive tilted measures when that statistical restriction is absent. -/
theorem hasDerivAt_condExp_square_affine {m : MeasurableSpace Ω} (hm : m ≤ m₀)
    (P : Measure[m₀] Ω) [IsProbabilityMeasure P] {g s : Ω → ℝ}
    {K M : ℝ} (hK : 0 ≤ K) (hM : 0 < M)
    (hs : Measurable[m₀] s) (hsb : ∀ ω, |s ω| ≤ M)
    (hg : StronglyMeasurable[m₀] g) (hgb : ∀ ω, |g ω| ≤ K) :
    HasDerivAt (fun t => ∫ ω, ((affinePath P s t)[g | m] ω) ^ 2
      ∂(affinePath P s t))
      (∫ ω, s ω * (P[g | m] ω) ^ 2 + 2 * (P[g | m] ω) *
        ((P[fun x => g x * s x | m] ω) - (P[g | m] ω) * (P[s | m] ω)) ∂P) 0 := by
  have hbB : ∀ ω, |g ω * s ω| ≤ K * M := by
    intro ω
    rw [abs_mul]
    exact mul_le_mul (hgb ω) (hsb ω) (abs_nonneg _) hK
  have hb : ∀ᵐ ω ∂P, |P[g | m] ω| ≤ K ∧
      |P[fun x => g x * s x | m] ω| ≤ K * M ∧ |P[s | m] ω| ≤ M ∧ |s ω| ≤ M := by
    filter_upwards [condExp_abs_le hK hgb,
      condExp_abs_le (mul_nonneg hK hM.le) hbB, condExp_abs_le hM.le hsb] with ω ha hb hc
    exact ⟨ha, hb, hc, hsb ω⟩
  have hd := hasDerivAt_integral_weighted_ratio_square P
    (P[g | m]) (P[fun x => g x * s x | m]) (P[s | m]) s
    (stronglyMeasurable_condExp.mono hm) (stronglyMeasurable_condExp.mono hm)
    (stronglyMeasurable_condExp.mono hm) hs.stronglyMeasurable hK hM hb
  refine hd.congr_of_eventuallyEq ?_
  filter_upwards [Metric.ball_mem_nhds (0 : ℝ) (by positivity : 0 < 1 / M)] with t ht
  have ht' : |t| < 1 / M := by simpa [Real.dist_eq] using ht
  rw [integral_affinePath P s t hs (fun ω => (affine_density_pos hM hsb ht' ω).le)]
  apply integral_congr_ae
  filter_upwards [condExp_affinePath_baseline_ae hm P hK hM hs hsb hg hgb ht'] with ω he
  simp only [he, weightedRatioSquare]

/-- Fixed-Q control on the SAME measurable observation space. Q≪P transports
the chosen conditional version to Q. A coordinate-domain Q_X needs a separate
map/representative bridge and is not claimed by this theorem.
The derivative contains no variation of the outer law. -/
theorem hasDerivAt_condExp_square_fixed {m : MeasurableSpace Ω} (hm : m ≤ m₀)
    (P Q : Measure[m₀] Ω) [IsProbabilityMeasure P] [IsFiniteMeasure Q]
    (hQP : Q ≪ P) {g s : Ω → ℝ}
    {K M : ℝ} (hK : 0 ≤ K) (hM : 0 < M)
    (hs : Measurable[m₀] s) (hsb : ∀ ω, |s ω| ≤ M)
    (hg : StronglyMeasurable[m₀] g) (hgb : ∀ ω, |g ω| ≤ K) :
    HasDerivAt (fun t => ∫ ω, ((affinePath P s t)[g | m] ω) ^ 2 ∂Q)
      (∫ ω, 2 * (P[g | m] ω) *
        ((P[fun x => g x * s x | m] ω) - (P[g | m] ω) * (P[s | m] ω)) ∂Q) 0 := by
  have hbB : ∀ ω, |g ω * s ω| ≤ K * M := by
    intro ω
    rw [abs_mul]
    exact mul_le_mul (hgb ω) (hsb ω) (abs_nonneg _) hK
  have hb : ∀ᵐ ω ∂Q, |P[g | m] ω| ≤ K ∧
      |P[fun x => g x * s x | m] ω| ≤ K * M ∧ |P[s | m] ω| ≤ M ∧ |(0 : ℝ)| ≤ M := by
    apply hQP.ae_le
    filter_upwards [condExp_abs_le hK hgb,
      condExp_abs_le (mul_nonneg hK hM.le) hbB, condExp_abs_le hM.le hsb] with ω ha hb hc
    exact ⟨ha, hb, hc, by simpa using hM.le⟩
  have hd := hasDerivAt_integral_weighted_ratio_square Q
    (P[g | m]) (P[fun x => g x * s x | m]) (P[s | m]) (fun _ => 0)
    (stronglyMeasurable_condExp.mono hm) (stronglyMeasurable_condExp.mono hm)
    (stronglyMeasurable_condExp.mono hm) stronglyMeasurable_const hK hM hb
  simp only [zero_mul, zero_add] at hd
  refine hd.congr_of_eventuallyEq ?_
  filter_upwards [Metric.ball_mem_nhds (0 : ℝ) (by positivity : 0 < 1 / M)] with t ht
  have ht' : |t| < 1 / M := by simpa [Real.dist_eq] using ht
  apply integral_congr_ae
  filter_upwards [hQP.ae_le (condExp_affinePath_baseline_ae hm P hK hM hs hsb hg hgb ht')]
    with ω he
  simp [he, weightedRatioSquare]

/-- Pull-out converts the complete scalar rate into its raw score representer.
The hypotheses are integrability obligations, not a derivative or correctness
assumption; bounded g and s discharge them in the centered theorem below. -/
theorem condExp_square_rate_eq_integral {m : MeasurableSpace Ω} (hm : m ≤ m₀)
    (P : Measure[m₀] Ω) [IsProbabilityMeasure P] {g s : Ω → ℝ}
    (hs : Integrable s P) (hgs : Integrable (fun ω => g ω * s ω) P)
    (hAgs : Integrable (fun ω => (P[g | m] ω) * (g ω * s ω)) P)
    (hAAs : Integrable (fun ω => (P[g | m] ω) ^ 2 * s ω) P) :
    (∫ ω, s ω * (P[g | m] ω) ^ 2 + 2 * (P[g | m] ω) *
      ((P[fun x => g x * s x | m] ω) - (P[g | m] ω) * (P[s | m] ω)) ∂P) =
    ∫ ω, (2 * (P[g | m] ω) * g ω - (P[g | m] ω) ^ 2) * s ω ∂P := by
  let A := P[g | m]
  let B := P[fun x => g x * s x | m]
  let C := P[s | m]
  have hpB := condExp_mul_of_stronglyMeasurable_left
    (f := A) (g := fun ω => g ω * s ω) stronglyMeasurable_condExp hAgs hgs
  have hpC := condExp_mul_of_stronglyMeasurable_left
    (f := fun ω => A ω ^ 2) (g := s) (stronglyMeasurable_condExp.pow 2) hAAs hs
  have hAB : Integrable (fun ω => A ω * B ω) P := integrable_condExp.congr hpB
  have hAC : Integrable (fun ω => A ω ^ 2 * C ω) P := integrable_condExp.congr hpC
  have hU : Integrable (fun ω => s ω * A ω ^ 2) P :=
    hAAs.congr (Filter.Eventually.of_forall fun ω => mul_comm _ _)
  have hsum : Integrable (fun ω => s ω * A ω ^ 2 + 2 * (A ω * B ω)) P := by
    simpa only [Pi.add_apply] using hU.add (hAB.const_mul 2)
  have hBeq : (∫ ω, A ω * B ω ∂P) = ∫ ω, A ω * (g ω * s ω) ∂P := by
    calc _ = ∫ ω, (P[fun x => A x * (g x * s x) | m]) ω ∂P := integral_congr_ae hpB.symm
      _ = _ := integral_condExp hm
  have hCeq : (∫ ω, A ω ^ 2 * C ω ∂P) = ∫ ω, A ω ^ 2 * s ω ∂P := by
    calc _ = ∫ ω, (P[fun x => A x ^ 2 * s x | m]) ω ∂P := integral_congr_ae hpC.symm
      _ = _ := integral_condExp hm
  have hUeq : (∫ ω, s ω * A ω ^ 2 ∂P) = ∫ ω, A ω ^ 2 * s ω ∂P :=
    integral_congr_ae (Filter.Eventually.of_forall fun ω => mul_comm _ _)
  change (∫ ω, s ω * A ω ^ 2 + 2 * A ω * (B ω - A ω * C ω) ∂P) = _
  calc
    _ = ∫ ω, (s ω * A ω ^ 2 + 2 * (A ω * B ω)) - 2 * (A ω ^ 2 * C ω) ∂P :=
      integral_congr_ae (Filter.Eventually.of_forall fun ω => by ring)
    _ = (∫ ω, s ω * A ω ^ 2 ∂P) + 2 * (∫ ω, A ω * B ω ∂P) -
        2 * (∫ ω, A ω ^ 2 * C ω ∂P) := by
      rw [integral_sub hsum (hAC.const_mul 2),
        integral_add hU (hAB.const_mul 2), integral_const_mul, integral_const_mul]
    _ = 2 * (∫ ω, A ω * (g ω * s ω) ∂P) - (∫ ω, A ω ^ 2 * s ω ∂P) := by
      rw [hUeq, hBeq, hCeq]; ring
    _ = ∫ ω, 2 * (A ω * (g ω * s ω)) - A ω ^ 2 * s ω ∂P := by
      rw [integral_sub (hAgs.const_mul 2) hAAs, integral_const_mul]
    _ = _ := integral_congr_ae (Filter.Eventually.of_forall fun ω => by dsimp [A]; ring)

/-- Centering is defined from the original conditional-square target. -/
noncomputable def condExpSquareGradient (P : Measure[m₀] Ω)
    (m : MeasurableSpace Ω) (g : Ω → ℝ) : Ω → ℝ :=
  fun ω => 2 * (P[g | m] ω) * g ω - (P[g | m] ω) ^ 2 -
    ∫ x, (P[g | m] x) ^ 2 ∂P

/-- The source-derived centered gradient has both required regularity properties.
Its zero mean is proved by pull-out; it is not assumed from the score identity. -/
theorem condExp_square_gradient_memLp_zero {m : MeasurableSpace Ω} (hm : m ≤ m₀)
    (P : Measure[m₀] Ω) [IsProbabilityMeasure P] {g : Ω → ℝ}
    {K : ℝ} (hK : 0 ≤ K) (hg : StronglyMeasurable[m₀] g) (hgb : ∀ ω, |g ω| ≤ K) :
    MemLp (condExpSquareGradient P m g) 2 P ∧
      (∫ ω, condExpSquareGradient P m g ω ∂P) = 0 := by
  let A := P[g | m]
  let ψ := ∫ ω, A ω ^ 2 ∂P
  have hA : StronglyMeasurable[m₀] A := stronglyMeasurable_condExp.mono hm
  have hAb : ∀ᵐ ω ∂P, |A ω| ≤ K := condExp_abs_le hK hgb
  have hgi : Integrable g P := integrable_of_bounded hg.aestronglyMeasurable
    (Filter.Eventually.of_forall hgb)
  have hAg : Integrable (fun ω => A ω * g ω) P := by
    apply integrable_of_bounded (hA.mul hg).aestronglyMeasurable (K := K * K)
    filter_upwards [hAb] with ω ha
    change |A ω * g ω| ≤ K * K
    rw [abs_mul]
    exact mul_le_mul ha (hgb ω) (abs_nonneg _) hK
  have hAA : Integrable (fun ω => A ω ^ 2) P := by
    apply integrable_of_bounded (hA.pow 2).aestronglyMeasurable (K := K ^ 2)
    filter_upwards [hAb] with ω ha
    simpa [abs_pow] using pow_le_pow_left₀ (abs_nonneg _) ha 2
  have hp := condExp_mul_of_stronglyMeasurable_left
    (f := A) (g := g) stronglyMeasurable_condExp hAg hgi
  have hAgeq : (∫ ω, A ω * g ω ∂P) = ψ := by
    calc _ = ∫ ω, (P[fun x => A x * g x | m]) ω ∂P := (integral_condExp hm).symm
      _ = ψ := integral_congr_ae (by
        filter_upwards [hp] with ω he
        simpa [A, pow_two] using he)
  have hR : Integrable (fun ω => 2 * A ω * g ω - A ω ^ 2) P :=
    ((hAg.const_mul 2).sub hAA).congr (Filter.Eventually.of_forall fun ω => by
      simp only [Pi.sub_apply]; ring)
  have hRmean : (∫ ω, 2 * A ω * g ω - A ω ^ 2 ∂P) = ψ := by
    calc _ = ∫ ω, 2 * (A ω * g ω) - A ω ^ 2 ∂P :=
        integral_congr_ae (Filter.Eventually.of_forall fun ω => by ring)
      _ = 2 * ψ - ψ := by rw [integral_sub (hAg.const_mul 2) hAA, integral_const_mul, hAgeq]
      _ = ψ := by ring
  have hRb : ∀ᵐ ω ∂P, |2 * A ω * g ω - A ω ^ 2| ≤ 3 * K ^ 2 := by
    filter_upwards [hAb] with ω ha
    have hgω := hgb ω
    calc
      _ ≤ |2 * A ω * g ω| + |A ω ^ 2| := by
        simpa only [sub_zero, zero_sub, abs_neg] using
          abs_sub_le (2 * A ω * g ω) 0 (A ω ^ 2)
      _ = 2 * |A ω| * |g ω| + |A ω| ^ 2 := by rw [abs_mul, abs_mul, abs_pow]; norm_num
      _ ≤ 2 * K * K + K ^ 2 := by gcongr
      _ = 3 * K ^ 2 := by ring
  have hφ : StronglyMeasurable[m₀] (condExpSquareGradient P m g) :=
    (((stronglyMeasurable_const.mul hA).mul hg).sub (hA.pow 2)).sub stronglyMeasurable_const
  constructor
  · apply MemLp.of_bound hφ.aestronglyMeasurable (3 * K ^ 2 + |ψ|)
    filter_upwards [hRb] with ω hr
    change |(2 * A ω * g ω - A ω ^ 2) - ψ| ≤ _
    calc
      _ ≤ |2 * A ω * g ω - A ω ^ 2| + |ψ| := by
        simpa using abs_sub_le (2 * A ω * g ω - A ω ^ 2) 0 ψ
      _ ≤ _ := add_le_add hr le_rfl
  · change (∫ ω, (2 * A ω * g ω - A ω ^ 2) - ψ ∂P) = 0
    rw [integral_sub hR (integrable_const ψ), hRmean]
    simp

/-- Complete target derivative represented by the centered gradient on every
bounded measurable mean-zero score. Statistical probability-path legality is
the separate PsiDeriv affine adapter, not an all-QMD claim. -/
theorem hasDerivAt_condExp_square_centered {m : MeasurableSpace Ω} (hm : m ≤ m₀)
    (P : Measure[m₀] Ω) [IsProbabilityMeasure P] {g s : Ω → ℝ}
    {K M : ℝ} (hK : 0 ≤ K) (hM : 0 < M)
    (hs : Measurable[m₀] s) (hsb : ∀ ω, |s ω| ≤ M) (hmean : ∫ ω, s ω ∂P = 0)
    (hg : StronglyMeasurable[m₀] g) (hgb : ∀ ω, |g ω| ≤ K) :
    HasDerivAt (fun t => ∫ ω, ((affinePath P s t)[g | m] ω) ^ 2 ∂(affinePath P s t))
      (∫ ω, condExpSquareGradient P m g ω * s ω ∂P) 0 := by
  let A := P[g | m]
  let ψ := ∫ ω, A ω ^ 2 ∂P
  have hA : StronglyMeasurable[m₀] A := stronglyMeasurable_condExp.mono hm
  have hAb : ∀ᵐ ω ∂P, |A ω| ≤ K := condExp_abs_le hK hgb
  have hsi : Integrable s P := integrable_of_bounded hs.stronglyMeasurable.aestronglyMeasurable
    (Filter.Eventually.of_forall hsb)
  have hgsb : ∀ ω, |g ω * s ω| ≤ K * M := by
    intro ω; rw [abs_mul]
    exact mul_le_mul (hgb ω) (hsb ω) (abs_nonneg _) hK
  have hgsi : Integrable (fun ω => g ω * s ω) P :=
    integrable_of_bounded (hg.mul hs.stronglyMeasurable).aestronglyMeasurable
      (Filter.Eventually.of_forall hgsb)
  have hAgs : Integrable (fun ω => A ω * (g ω * s ω)) P := by
    apply integrable_of_bounded (hA.mul (hg.mul hs.stronglyMeasurable)).aestronglyMeasurable
      (K := K * (K * M))
    filter_upwards [hAb] with ω ha
    change |A ω * (g ω * s ω)| ≤ K * (K * M)
    rw [abs_mul]
    exact mul_le_mul ha (hgsb ω) (abs_nonneg _) hK
  have hAAs : Integrable (fun ω => A ω ^ 2 * s ω) P := by
    apply integrable_of_bounded ((hA.pow 2).mul hs.stronglyMeasurable).aestronglyMeasurable
      (K := K ^ 2 * M)
    filter_upwards [hAb] with ω ha
    change |A ω ^ 2 * s ω| ≤ K ^ 2 * M
    rw [abs_mul, abs_pow]
    exact mul_le_mul (pow_le_pow_left₀ (abs_nonneg _) ha 2) (hsb ω) (abs_nonneg _) (sq_nonneg K)
  have hraw : Integrable (fun ω => (2 * A ω * g ω - A ω ^ 2) * s ω) P :=
    ((hAgs.const_mul 2).sub hAAs).congr (Filter.Eventually.of_forall fun ω => by
      simp only [Pi.sub_apply]; ring)
  have hcenter : (∫ ω, condExpSquareGradient P m g ω * s ω ∂P) =
      ∫ ω, (2 * A ω * g ω - A ω ^ 2) * s ω ∂P := by
    calc _ = ∫ ω, (2 * A ω * g ω - A ω ^ 2) * s ω - ψ * s ω ∂P :=
        integral_congr_ae (Filter.Eventually.of_forall fun ω => by
          dsimp [condExpSquareGradient, A, ψ]; ring)
      _ = _ := by rw [integral_sub hraw (hsi.const_mul ψ), integral_const_mul, hmean]; ring
  have hd := hasDerivAt_condExp_square_affine hm P hK hM hs hsb hg hgb
  rw [condExp_square_rate_eq_integral hm P hsi hgsi hAgs hAAs] at hd
  rwa [← hcenter] at hd


/-! ## The residual cancellation -/

/-- `E[Y − E[Y|G] | G] = 0`. -/
theorem residual_condExp_eq_zero
    {m : MeasurableSpace Ω} (hm : m ≤ m₀) {P : Measure[m₀] Ω}
    [IsProbabilityMeasure P] {Y : Ω → ℝ} (hY : Integrable Y P) :
    P[fun ω => Y ω - (P[Y | m]) ω | m] =ᵐ[P] 0 := by
  have hsub : P[fun ω => Y ω - (P[Y | m]) ω | m]
      =ᵐ[P] P[Y | m] - P[P[Y | m] | m] :=
    condExp_sub hY integrable_condExp m
  have hidem : P[P[Y | m] | m] =ᵐ[P] P[Y | m] := condExp_condExp_of_le le_rfl hm
  filter_upwards [hsub, hidem] with ω h1 h2
  rw [h1]
  simp [Pi.sub_apply, h2]

/-- The residual is orthogonal to every `G`-measurable function.

This is the cancellation the estimand `Ψ(P) = E[(Y − m_P(Z))²]` turns on: the terms
carrying the derivative of `m_P` are integrated against the residual and
vanish. -/
theorem residual_orthogonal
    {m : MeasurableSpace Ω} (hm : m ≤ m₀) {P : Measure[m₀] Ω}
    [IsProbabilityMeasure P]
    {Y g : Ω → ℝ} (hY : Integrable Y P) (hg : StronglyMeasurable[m] g)
    (hres : Integrable (fun ω => Y ω - (P[Y | m]) ω) P)
    (hprod : Integrable (fun ω => g ω * (Y ω - (P[Y | m]) ω)) P) :
    ∫ ω, g ω * (Y ω - (P[Y | m]) ω) ∂P = 0 := by
  have h1 : ∫ ω, (P[fun ω => g ω * (Y ω - (P[Y | m]) ω) | m]) ω ∂P
      = ∫ ω, g ω * (Y ω - (P[Y | m]) ω) ∂P := integral_condExp hm
  have h2 : P[fun ω => g ω * (Y ω - (P[Y | m]) ω) | m]
      =ᵐ[P] fun ω => g ω * (P[fun ω => Y ω - (P[Y | m]) ω | m]) ω :=
    condExp_mul_of_stronglyMeasurable_left hg hprod hres
  rw [← h1, integral_congr_ae h2]
  have h3 : (fun ω => g ω * (P[fun ω => Y ω - (P[Y | m]) ω | m]) ω)
      =ᵐ[P] fun _ => (0 : ℝ) := by
    filter_upwards [residual_condExp_eq_zero hm hY] with ω hω
    simp only [Pi.zero_apply] at hω
    simp [hω]
  rw [integral_congr_ae h3]
  simp

/-! ## A worked instance, on a genuinely intermediate σ-algebra

WHY THIS IS HERE. Everything above is stated for an ARBITRARY sub-σ-algebra `m`.
A theorem whose hypotheses nothing interesting satisfies compiles, prints clean
axioms, and says nothing (compare `PsiDeriv.forall_t_pos_forces_zero`). The
instance below shows these hypotheses are satisfiable, on
the smallest space where every ingredient is non-degenerate at once:

  * four equally likely atoms `(Z, V)`, with `Z` and `V` independent fair signs;
  * `m = σ(Z)`, STRICTLY between `⊥` and the full σ-algebra —
    `mZ_does_not_see_V` proves the strictness, so the conditioning is not a
    disguised expectation and not a disguised identity;
  * `Y = s = Z + V`: the score is bounded (`|s| ≤ 2`), mean-zero and NOT
    a.e. zero, so the path is a genuine submodel on `|t| < 1/2`;
  * `E_P[Y|Z] = Z`, `E_P[Y·s|Z] = 2`, `E_P[s|Z] = Z`, so BOTH the numerator and
    the denominator of the Bayes formula move with `t`:

        E_{P_t}[Y | Z] = (Z + 2t) / (1 + t·Z),

    and the derivative at `t = 0` is `2 − Z² = 1`. Not zero.

LIMITATION OF THIS INSTANCE.

`condExp_affinePath` delivers, FOR EACH FIXED `t`, an almost-everywhere
identity, and the exceptional set is allowed to depend on `t`. That is NOT the
same statement as "there is one common null set outside which the identity holds
for every nearby `t`", and nothing in this file upgrades it. The upgrade is not a
presentational detail: both the measure and the conditional version move with
`t`, so passing from per-`t` a.e. to a common a.e. would need an uncountable
union of null sets, which is exactly the step that is unavailable. Every
Bayes statement in this file is therefore per-`t`, and
`hasDerivAt_condExp_path_pointwise` is phrased as "for a.e. `ω`, THE CLOSED FORM
has a derivative" — a statement about `t ↦ (A ω + tB ω)/(1 + tC ω)` at a fixed
`ω`, not about differentiating `t ↦ E_{P_t}[g|G]` as a curve. Read literally,
that is all the pointwise result says. The complete scalar-integral theorem
above avoids this obstacle by transporting each fixed-t identity and integrating
it before transferring a derivative across local equality of scalar functions.
-/

namespace Example

open scoped ENNReal

/-- The four-atom sample space: `(Z, V)`, each coordinate a fair sign. -/
abbrev Atom := Bool × Bool

/-- The uniform law on the four atoms. -/
noncomputable def unif : Measure Atom := (4 : ℝ≥0∞)⁻¹ • Measure.count

instance : IsProbabilityMeasure unif := by
  constructor
  have h : Measure.count (Set.univ : Set Atom) = 4 := by
    rw [Measure.count_univ]
    simp
  rw [unif, Measure.smul_apply, smul_eq_mul, h]
  rw [ENNReal.inv_mul_cancel] <;> norm_num

theorem unif_real_singleton (x : Atom) : unif.real {x} = 1 / 4 := by
  rw [measureReal_def, unif, Measure.smul_apply, smul_eq_mul,
    Measure.count_singleton, mul_one]
  norm_num

theorem integrable_atom (f : Atom → ℝ) : Integrable f unif := Integrable.of_finite

/-- `±1` from a Boolean coordinate. -/
noncomputable def sgn (b : Bool) : ℝ := if b then 1 else -1

/-- `Z`: the coordinate the conditioning σ-algebra is generated by. -/
noncomputable def Zc (ω : Atom) : ℝ := sgn ω.1

/-- `V`: the coordinate it is NOT. -/
noncomputable def Vc (ω : Atom) : ℝ := sgn ω.2

/-- `Y = s = Z + V`. Bounded, mean-zero, and not `σ(Z)`-measurable. -/
noncomputable def Ys (ω : Atom) : ℝ := Zc ω + Vc ω

/-- `σ(Z)`. -/
@[reducible] def mZ : MeasurableSpace Atom :=
  MeasurableSpace.comap Prod.fst (inferInstance : MeasurableSpace Bool)

theorem mZ_le : mZ ≤ (inferInstance : MeasurableSpace Atom) :=
  measurable_fst.comap_le

theorem measurable_fst_mZ : Measurable[mZ] (Prod.fst : Atom → Bool) :=
  measurable_iff_comap_le.mpr le_rfl

/-- **The conditioning σ-algebra is strictly intermediate.**

`{Z = true}` is in it and `{V = true}` is not, so `mZ` is neither `⊥` nor the
full σ-algebra. Without this the instance below could be a disguised
unconditional expectation, which is the degenerate case the whole file is about
avoiding. -/
theorem mZ_does_not_see_V :
    MeasurableSet[mZ] {ω : Atom | ω.1 = true}
      ∧ ¬ MeasurableSet[mZ] {ω : Atom | ω.2 = true} := by
  constructor
  · exact ⟨{true}, trivial, by ext ⟨a, b⟩; simp⟩
  · rintro ⟨u, -, hu⟩
    have h1 : ((true, true) : Atom) ∈ Prod.fst ⁻¹' u := by rw [hu]; simp
    have h2 : ((true, false) : Atom) ∉ Prod.fst ⁻¹' u := by rw [hu]; simp
    exact h2 h1

/-- **Conditioning on `Z` averages over `V`.**

Proved once, from the defining property of the conditional expectation, and used
three times below. The `σ(Z)`-measurable sets are exactly the four cylinders
`Prod.fst ⁻¹' u`, so the set-integral obligation is a finite identity. -/
theorem condExp_fst (g : Atom → ℝ) :
    unif[g | mZ] =ᵐ[unif] fun ω => (g (ω.1, true) + g (ω.1, false)) / 2 := by
  refine (ae_eq_condExp_of_forall_setIntegral_eq mZ_le (integrable_atom g)
    (fun s _ _ => (integrable_atom _).integrableOn)
    (fun s hs _ => ?_) ?_).symm
  · obtain ⟨u, -, rfl⟩ := hs
    rw [← integral_indicator (MeasurableSet.of_discrete),
      ← integral_indicator (MeasurableSet.of_discrete),
      integral_fintype (integrable_atom _),
      integral_fintype (integrable_atom _)]
    by_cases h1 : true ∈ u <;> by_cases h2 : false ∈ u <;>
      simp [Fintype.sum_prod_type, Set.indicator_apply, unif_real_singleton,
        Set.mem_preimage, h1, h2] <;> ring
  · exact ((Measurable.of_discrete
      (f := fun b : Bool => (g (b, true) + g (b, false)) / 2)).comp
      measurable_fst_mZ).aestronglyMeasurable

theorem condExp_Ys_eq_Zc : unif[Ys | mZ] =ᵐ[unif] Zc := by
  refine (condExp_fst Ys).trans (Filter.Eventually.of_forall fun ω => ?_)
  obtain ⟨a, b⟩ := ω
  cases a <;> norm_num [Ys, Zc, Vc, sgn]

theorem condExp_Ys_sq : unif[fun ω => Ys ω * Ys ω | mZ] =ᵐ[unif] fun _ => (2 : ℝ) := by
  refine (condExp_fst _).trans (Filter.Eventually.of_forall fun ω => ?_)
  obtain ⟨a, b⟩ := ω
  cases a <;> norm_num [Ys, Zc, Vc, sgn]

theorem Ys_bounded : ∀ ω, |Ys ω| ≤ 2 := by
  rintro ⟨a, b⟩
  cases a <;> cases b <;> norm_num [Ys, Zc, Vc, sgn]

/-- The score is genuinely non-zero: contrast `PsiDeriv.forall_t_pos_forces_zero`. -/
theorem Ys_ne_zero : Ys (true, true) = 2 := by norm_num [Ys, Zc, Vc, sgn]

theorem Ys_mean_zero : ∫ ω, Ys ω ∂unif = 0 := by
  rw [integral_fintype (integrable_atom _)]
  norm_num [Fintype.sum_prod_type, unif_real_singleton, Ys, Zc, Vc, sgn]

theorem Zc_sq (ω : Atom) : Zc ω * Zc ω = 1 := by
  obtain ⟨a, b⟩ := ω
  cases a <;> norm_num [Zc, sgn]

/-- **The instantiated Bayes formula.** `E_{P_t}[Y | Z] = (Z + 2t)/(1 + tZ)`,
for every admissible `t` — a per-`t` statement, as the header insists. -/
theorem coin4_condExp_affinePath {t : ℝ} (ht : |t| < 1 / 2) :
    (affinePath unif Ys t)[Ys | mZ] =ᵐ[affinePath unif Ys t]
      fun ω => (Zc ω + 2 * t) / (1 + t * Zc ω) := by
  have hmain := condExp_affinePath mZ_le unif (g := Ys) (s := Ys)
    (K := 2) (M := 2) (by norm_num) (by norm_num)
    Measurable.of_discrete Ys_bounded
    (Measurable.of_discrete (f := Ys)).stronglyMeasurable Ys_bounded
    (by simpa using ht)
  refine hmain.trans ?_
  have hac := (affinePath_ac unif Ys t).ae_le
  filter_upwards [condExp_Ys_eq_Zc.filter_mono hac,
    condExp_Ys_sq.filter_mono hac] with ω e1 e2
  rw [e1, e2]
  ring

/-- **The instantiated derivative: it is `1`, and `1 ≠ 0`.**

A nonzero derivative, on a nontrivial intermediate σ-algebra, with both the
numerator and the denominator of the Bayes formula moving. That is what makes
`hasDerivAt_condExp_ratio` a statement about something. -/
theorem coin4_hasDerivAt (ω : Atom) :
    HasDerivAt (fun t : ℝ => (Zc ω + t * 2) / (1 + t * Zc ω)) 1 0 := by
  have h := hasDerivAt_condExp_ratio (Zc ω) 2 (Zc ω)
  have hz : (2 : ℝ) - Zc ω * Zc ω = 1 := by rw [Zc_sq]; norm_num
  rwa [hz] at h


end Example


end AutoEIF.CondExpPath


/-!
# Conditional Bayes along a bounded-score affine path for an L1 outcome

This companion preserves `CondExpPath` and replaces its bounded-outcome
integrability argument by an L1 envelope. The equality is for each fixed local
path parameter, almost everywhere under that parameter's measure. It neither
asserts a common null set nor a derivative of a selected-arm functional.
-/

open MeasureTheory
open scoped ENNReal
open AutoEIF.CondExpPath

namespace AutoEIF.CondExpIntegrablePath

variable {Ω : Type*} {m₀ : MeasurableSpace Ω}

/-- Conditional Bayes on an affine path, requiring only an integrable outcome.
The score bound gives a strictly positive uniform denominator at the fixed
local parameter; no boundedness assumption on `g` is used. -/
theorem condExp_affinePath_of_integrable {m : MeasurableSpace Ω} (hm : m ≤ m₀)
    (P : Measure[m₀] Ω) [IsProbabilityMeasure P] {g s : Ω → ℝ}
    {M : ℝ} (hM : 0 < M) (hs : Measurable[m₀] s)
    (hsb : ∀ ω, |s ω| ≤ M) (hg : Integrable g P)
    {t : ℝ} (ht : |t| < 1 / M) :
    (affinePath P s t)[g | m] =ᵐ[affinePath P s t]
      fun ω => ((P[g | m]) ω + t * (P[fun ω => g ω * s ω | m]) ω)
        / (1 + t * (P[s | m]) ω) := by
  haveI hfin : IsFiniteMeasure (affinePath P s t) :=
    isFiniteMeasure_affinePath P s hsb t
  have hpos : ∀ ω, (0 : ℝ) < 1 + t * s ω := affine_density_pos hM hsb ht
  have hlow : 0 < 1 - |t| * M := by
    have := abs_t_mul_M_lt_one hM ht
    linarith
  have hsi : Integrable s P :=
    integrable_of_bounded hs.stronglyMeasurable.aestronglyMeasurable
      (Filter.Eventually.of_forall hsb)
  have hsnorm : ∀ᵐ ω ∂P, ‖s ω‖ ≤ M := by
    simpa only [Real.norm_eq_abs] using Filter.Eventually.of_forall hsb
  have hgsi : Integrable (fun ω => g ω * s ω) P :=
    hg.mul_bdd hs.stronglyMeasurable.aestronglyMeasurable hsnorm
  set A := P[g | m] with hAdef
  set B := P[fun ω => g ω * s ω | m] with hBdef
  set C := P[s | m] with hCdef
  set cand : Ω → ℝ := fun ω => (A ω + t * B ω) / (1 + t * C ω) with hcanddef
  have hcm : StronglyMeasurable[m] cand :=
    ((stronglyMeasurable_condExp (m := m) (f := g)).add
        (stronglyMeasurable_const.mul stronglyMeasurable_condExp)).div
      (stronglyMeasurable_const.add
        (stronglyMeasurable_const.mul stronglyMeasurable_condExp))
  have hCb : ∀ᵐ ω ∂P, |C ω| ≤ M := condExp_abs_le hM.le hsb
  have hdenlb : ∀ᵐ ω ∂P, 1 - |t| * M ≤ 1 + t * C ω := by
    filter_upwards [hCb] with ω hc
    have h2 : |t * C ω| ≤ |t| * M := by
      rw [abs_mul]
      exact mul_le_mul_of_nonneg_left hc (abs_nonneg t)
    have := (abs_le.1 h2).1
    linarith
  have hdenpos : ∀ᵐ ω ∂P, 0 < 1 + t * C ω := by
    filter_upwards [hdenlb] with ω h
    linarith
  -- Unlike a constant bound, this envelope allows unbounded integrable `g`.
  set H : Ω → ℝ := fun ω => (|A ω| + |t| * |B ω|) / (1 - |t| * M) with hHdef
  have hAi : Integrable A P := integrable_condExp
  have hBi : Integrable B P := integrable_condExp
  have hHi : Integrable H P :=
    (hAi.abs.add (hBi.abs.const_mul |t|)).div_const (1 - |t| * M)
  have hcandb : ∀ᵐ ω ∂P, |cand ω| ≤ H ω := by
    filter_upwards [hdenlb, hdenpos] with ω hdl hd
    have hH0 : 0 ≤ H ω := by
      dsimp only [H]
      exact div_nonneg (by positivity) hlow.le
    have hN : |A ω + t * B ω| ≤ |A ω| + |t| * |B ω| := by
      simpa only [abs_mul] using abs_add_le (A ω) (t * B ω)
    have hHD : H ω * (1 - |t| * M) = |A ω| + |t| * |B ω| := by
      dsimp only [H]
      field_simp
    have heq : |cand ω| * (1 + t * C ω) = |A ω + t * B ω| := by
      rw [hcanddef]
      simp only
      rw [abs_div, abs_of_pos hd]
      field_simp
    have hkey : |cand ω| * (1 + t * C ω) ≤ H ω * (1 + t * C ω) := by
      rw [heq]
      nlinarith [hN, hdl, hH0, hHD]
    exact le_of_mul_le_mul_right hkey hd
  have hcandP : Integrable cand P := by
    refine hHi.mono' (hcm.mono hm).aestronglyMeasurable ?_
    simpa only [Real.norm_eq_abs] using hcandb
  have hdensm : Measurable[m₀] (fun ω => 1 + t * s ω) :=
    measurable_const.add (measurable_const.mul hs)
  have hdensb : ∀ᵐ ω ∂P, ‖1 + t * s ω‖ ≤ 1 + |t| * M := by
    filter_upwards [] with ω
    rw [Real.norm_eq_abs]
    calc |1 + t * s ω| ≤ |(1 : ℝ)| + |t * s ω| := abs_add_le _ _
      _ ≤ 1 + |t| * M := by
        rw [abs_one, abs_mul]
        exact add_le_add le_rfl (mul_le_mul_of_nonneg_left (hsb ω) (abs_nonneg t))
  have hprodP : Integrable (fun ω => (1 + t * s ω) * cand ω) P :=
    hcandP.bdd_mul hdensm.stronglyMeasurable.aestronglyMeasurable hdensb
  have hgprodP : Integrable (fun ω => (1 + t * s ω) * g ω) P :=
    hg.bdd_mul hdensm.stronglyMeasurable.aestronglyMeasurable hdensb
  have htransfer : ∀ f : Ω → ℝ,
      Integrable (fun ω => (1 + t * s ω) * f ω) P →
        Integrable f (affinePath P s t) := by
    intro f hf
    change Integrable f (P.withDensity (fun ω => ENNReal.ofReal (1 + t * s ω)))
    refine (integrable_withDensity_iff_integrable_smul'
      hdensm.ennreal_ofReal
      (Filter.Eventually.of_forall fun _ => ENNReal.ofReal_lt_top)).2 ?_
    refine hf.congr ?_
    filter_upwards [] with ω
    simp only [smul_eq_mul, ENNReal.toReal_ofReal (hpos ω).le]
  have hcandμ' : Integrable cand (affinePath P s t) := htransfer cand hprodP
  have hgμ' : Integrable g (affinePath P s t) := htransfer g hgprodP
  have hdensP : Integrable (fun ω => 1 + t * s ω) P :=
    (integrable_const 1).add (hsi.const_mul t)
  refine (ae_eq_condExp_of_forall_setIntegral_eq hm hgμ'
    (fun E _ _ => hcandμ'.integrableOn) ?_ hcm.aestronglyMeasurable).symm
  intro E hE _
  have hE₀ : MeasurableSet[m₀] E := hm E hE
  rw [setIntegral_affinePath P s t hs (fun ω => (hpos ω).le) hE₀,
      setIntegral_affinePath P s t hs (fun ω => (hpos ω).le) hE₀]
  have hR : ∫ ω in E, (1 + t * s ω) * g ω ∂P
      = ∫ ω in E, A ω ∂P + t * ∫ ω in E, B ω ∂P := by
    rw [hAdef, hBdef, setIntegral_condExp hm hg hE, setIntegral_condExp hm hgsi hE]
    rw [setIntegral_congr_ae hE₀ (Filter.Eventually.of_forall
      (fun ω _ => by ring :
        ∀ ω, ω ∈ E → (1 + t * s ω) * g ω = g ω + t * (g ω * s ω)))]
    rw [integral_add hg.integrableOn (hgsi.const_mul t).integrableOn,
        integral_const_mul]
  have hpull : P[fun ω => (1 + t * s ω) * cand ω | m]
      =ᵐ[P] (P[fun ω => 1 + t * s ω | m]) * cand :=
    condExp_mul_of_stronglyMeasurable_right hcm hprodP hdensP
  have hclear : ∀ᵐ ω ∂P, (1 + t * C ω) * cand ω = A ω + t * B ω := by
    filter_upwards [hdenpos] with ω hd
    rw [hcanddef]
    field_simp
  have hL : ∫ ω in E, (1 + t * s ω) * cand ω ∂P
      = ∫ ω in E, A ω ∂P + t * ∫ ω in E, B ω ∂P := by
    rw [← setIntegral_condExp hm hprodP hE]
    have hcongr : ∀ᵐ ω ∂P, (P[fun ω => (1 + t * s ω) * cand ω | m]) ω
        = A ω + t * B ω := by
      filter_upwards [hpull, condExp_one_add_smul hm hsi t, hclear] with ω e1 e2 e3
      rw [e1]
      simp only [Pi.mul_apply]
      rw [e2]
      exact e3
    rw [setIntegral_congr_ae hE₀ (by filter_upwards [hcongr] with ω h using
      fun _ => h)]
    have hAint : IntegrableOn A E P := integrable_condExp.integrableOn
    have hBint : IntegrableOn (fun ω => t * B ω) E P :=
      (integrable_condExp.const_mul t).integrableOn
    rw [integral_add hAint hBint, integral_const_mul]
  rw [hL, hR]

end AutoEIF.CondExpIntegrablePath


/-!
# An L1 outer-integral rule for a selected conditional-ratio curve

The coefficients are fixed functions on an arbitrary measure space. Uniform
overlap and an integrable envelope suffice; neither bounded outcomes nor a
finite measure are assumed. This calculus lemma does not identify coefficients
with a source's conditional expectations or certify a candidate representer.
-/

open MeasureTheory
open AutoEIF.CondExpPath

namespace AutoEIF.SelectedRatioIntegral

private noncomputable def weightedRatio (a b c v t : ℝ) : ℝ :=
  (1 + t * v) * ((a + t * b) / (1 + t * c))

private noncomputable def weightedRatioDeriv (a b c v t : ℝ) : ℝ :=
  v * ((a + t * b) / (1 + t * c)) +
    (1 + t * v) * ((b - a * c) / (1 + t * c) ^ 2)

private theorem hasDerivAt_weightedRatio (a b c v t : ℝ)
    (hd : 1 + t * c ≠ 0) :
    HasDerivAt (weightedRatio a b c v) (weightedRatioDeriv a b c v t) t := by
  have hn : HasDerivAt (fun x : ℝ => a + x * b) b t := by
    simpa using ((hasDerivAt_id t).mul_const b).const_add a
  have hd' : HasDerivAt (fun x : ℝ => 1 + x * c) c t := by
    simpa using ((hasDerivAt_id t).mul_const c).const_add (1 : ℝ)
  have hq : HasDerivAt (fun x : ℝ => (a + x * b) / (1 + x * c))
      ((b - a * c) / (1 + t * c) ^ 2) t := by
    convert hn.div hd' hd using 1 <;> ring
  have hv : HasDerivAt (fun x : ℝ => 1 + x * v) v t := by
    simpa using ((hasDerivAt_id t).mul_const v).const_add (1 : ℝ)
  exact hv.mul hq

/-- A pointwise bound. In the integral theorem `K` varies with the observation
and is integrable; it is not a global bound on the outcome. -/
private theorem weightedRatioDeriv_bound {a b c v t K M : ℝ}
    (hK : 0 ≤ K) (hM : 0 < M) (ha : |a| ≤ K) (hb : |b| ≤ K * M)
    (hc : |c| ≤ M) (hv : |v| ≤ M) (ht : |t| < 1 / (2 * M)) :
    |weightedRatioDeriv a b c v t| ≤ 20 * K * M := by
  have htM : |t| * M < 1 / 2 := by
    have := abs_t_mul_M_lt_one (by positivity : 0 < 2 * M) ht
    nlinarith
  have htc : |t * c| ≤ |t| * M := by
    rw [abs_mul]
    exact mul_le_mul_of_nonneg_left hc (abs_nonneg _)
  have htv : |t * v| ≤ |t| * M := by
    rw [abs_mul]
    exact mul_le_mul_of_nonneg_left hv (abs_nonneg _)
  have hden : 1 / 2 < 1 + t * c := by
    have := (abs_le.mp htc).1
    linarith
  have hnum : |a + t * b| ≤ 2 * K := by
    calc |a + t * b| ≤ |a| + |t * b| := abs_add_le _ _
      _ ≤ K + |t| * (K * M) := by
        rw [abs_mul]
        exact add_le_add ha (mul_le_mul_of_nonneg_left hb (abs_nonneg _))
      _ ≤ 2 * K := by
        nlinarith [mul_nonneg hK (sub_nonneg.mpr htM.le)]
  have hq : |(a + t * b) / (1 + t * c)| ≤ 4 * K := by
    rw [abs_div, abs_of_pos (by linarith : 0 < 1 + t * c),
      div_le_iff₀ (by linarith)]
    nlinarith [mul_nonneg hK (sub_nonneg.mpr hden.le)]
  have hbc : |b - a * c| ≤ 2 * K * M := by
    calc |b - a * c| ≤ |b| + |a * c| := by simpa using abs_sub_le b 0 (a * c)
      _ ≤ K * M + K * M := by
        rw [abs_mul]
        exact add_le_add hb (mul_le_mul ha hc (abs_nonneg _) hK)
      _ = 2 * K * M := by ring
  have hqd : |(b - a * c) / (1 + t * c) ^ 2| ≤ 8 * K * M := by
    rw [abs_div, abs_of_nonneg (sq_nonneg (1 + t * c)),
      div_le_iff₀ (sq_pos_of_pos (by linarith))]
    have hsq : 1 / 4 ≤ (1 + t * c) ^ 2 := by nlinarith
    nlinarith [mul_nonneg (by positivity : 0 ≤ K * M) (sub_nonneg.mpr hsq)]
  have hw : |1 + t * v| ≤ 2 := by
    calc |1 + t * v| ≤ |(1 : ℝ)| + |t * v| := abs_add_le _ _
      _ ≤ 2 := by norm_num at *; linarith
  unfold weightedRatioDeriv
  calc
    |v * ((a + t * b) / (1 + t * c)) +
        (1 + t * v) * ((b - a * c) / (1 + t * c) ^ 2)|
      ≤ |v| * |(a + t * b) / (1 + t * c)| +
        |1 + t * v| * |(b - a * c) / (1 + t * c) ^ 2| := by
          calc
            _ ≤ |v * ((a + t * b) / (1 + t * c))| +
                |(1 + t * v) * ((b - a * c) / (1 + t * c) ^ 2)| :=
              abs_add_le _ _
            _ = _ := by rw [abs_mul, abs_mul]
    _ ≤ M * (4 * K) + 2 * (8 * K * M) := by gcongr
    _ = 20 * K * M := by ring

/-- Normalization changes neither the curve nor its zero-denominator
convention; this identity needs only the baseline denominator to be nonzero. -/
private theorem weightedRatio_normalize (a b d c v t : ℝ) (hd : d ≠ 0) :
    weightedRatio (a / d) (b / d) (c / d) v t =
      (1 + t * v) * ((a + t * b) / (d + t * c)) := by
  have hn : a / d + t * (b / d) = (a + t * b) / d := by ring
  have hden : 1 + t * (c / d) = (d + t * c) / d := by
    rw [add_div, div_self hd]
    ring
  unfold weightedRatio
  rw [hn, hden, div_div_div_cancel_right₀ hd]

variable {Ω : Type*} {m₀ : MeasurableSpace Ω}

/-- Differentiate the complete weighted ratio integral using an L1 envelope
and uniform positive overlap. All differentiation and domination claims are
derived from the displayed coefficient hypotheses. -/
theorem hasDerivAt_integral_weighted_ratio
    (P : Measure[m₀] Ω) (A B D C V H : Ω → ℝ)
    (hA : AEStronglyMeasurable A P)
    (hB : AEStronglyMeasurable B P)
    (hD : AEStronglyMeasurable D P)
    (hC : AEStronglyMeasurable C P)
    (hV : AEStronglyMeasurable V P)
    (hH : Integrable H P)
    {ε M : ℝ} (hε : 0 < ε) (hM : 0 < M)
    (hb : ∀ᵐ ω ∂P,
      ε ≤ D ω ∧ |A ω| ≤ H ω ∧ |B ω| ≤ M * H ω ∧
      |C ω| ≤ M * D ω ∧ |V ω| ≤ M) :
    HasDerivAt
      (fun t : ℝ => ∫ ω,
        (1 + t * V ω) * ((A ω + t * B ω) / (D ω + t * C ω)) ∂P)
      (∫ ω, V ω * A ω / D ω + B ω / D ω
        - A ω * C ω / (D ω)^2 ∂P) 0 := by
  let a := fun ω => A ω / D ω
  let b := fun ω => B ω / D ω
  let c := fun ω => C ω / D ω
  let K := fun ω => H ω / ε
  have ham : AEStronglyMeasurable a P := hA.div₀ hD
  have hbm : AEStronglyMeasurable b P := hB.div₀ hD
  have hcm : AEStronglyMeasurable c P := hC.div₀ hD
  have hKi : Integrable K P := hH.div_const ε
  have hnorm : ∀ᵐ ω ∂P, 0 ≤ K ω ∧ |a ω| ≤ K ω ∧
      |b ω| ≤ K ω * M ∧ |c ω| ≤ M ∧ |V ω| ≤ M := by
    filter_upwards [hb] with ω h
    have hεD : ε ≤ D ω := h.1
    have hd : 0 < D ω := lt_of_lt_of_le hε h.1
    have hH0 : 0 ≤ H ω := (abs_nonneg (A ω)).trans h.2.1
    have ha : |a ω| ≤ K ω := by
      dsimp [a, K]
      rw [abs_div, abs_of_pos hd]
      calc |A ω| / D ω ≤ H ω / D ω :=
          div_le_div_of_nonneg_right h.2.1 hd.le
        _ ≤ H ω / ε := by gcongr
    have hb' : |b ω| ≤ K ω * M := by
      dsimp [b, K]
      rw [abs_div, abs_of_pos hd]
      calc |B ω| / D ω ≤ (M * H ω) / D ω :=
          div_le_div_of_nonneg_right h.2.2.1 hd.le
        _ ≤ (M * H ω) / ε := by gcongr
        _ = H ω / ε * M := by ring
    have hc : |c ω| ≤ M := by
      dsimp [c]
      rw [abs_div, abs_of_pos hd, div_le_iff₀ hd]
      exact h.2.2.2.1
    exact ⟨div_nonneg hH0 hε.le, ha, hb', hc, h.2.2.2.2⟩
  let F := fun t ω => weightedRatio (a ω) (b ω) (c ω) (V ω) t
  let F' := fun t ω => weightedRatioDeriv (a ω) (b ω) (c ω) (V ω) t
  have hFm (t : ℝ) : AEStronglyMeasurable (F t) P := by
    dsimp [F, weightedRatio]
    exact (aestronglyMeasurable_const.add (aestronglyMeasurable_const.mul hV)).mul
      ((ham.add (aestronglyMeasurable_const.mul hbm)).div₀
        (aestronglyMeasurable_const.add (aestronglyMeasurable_const.mul hcm)))
  have hFi : Integrable (F 0) P := by
    refine hKi.mono' (hFm 0) ?_
    filter_upwards [hnorm] with ω h
    simpa [F, weightedRatio, Real.norm_eq_abs] using h.2.1
  have hF'm : AEStronglyMeasurable (F' 0) P := by
    simpa [F', weightedRatioDeriv] using
      ((hV.mul ham).add (hbm.sub (ham.mul hcm)))
  have hbound : ∀ᵐ ω ∂P, ∀ t ∈ Metric.ball (0 : ℝ) (1 / (2 * M)),
      ‖F' t ω‖ ≤ 20 * K ω * M := by
    filter_upwards [hnorm] with ω h t ht
    exact weightedRatioDeriv_bound h.1 hM h.2.1 h.2.2.1 h.2.2.2.1 h.2.2.2.2
      (by simpa [Real.dist_eq] using ht)
  have hdiff : ∀ᵐ ω ∂P, ∀ t ∈ Metric.ball (0 : ℝ) (1 / (2 * M)),
      HasDerivAt (fun x => F x ω) (F' t ω) t := by
    filter_upwards [hnorm] with ω h t ht
    apply hasDerivAt_weightedRatio
    have ht' : |t| < 1 / M := by
      have ht'' : |t| < 1 / (2 * M) := by simpa [Real.dist_eq] using ht
      have : 1 / (2 * M) < 1 / M := one_div_lt_one_div_of_lt hM (by linarith)
      exact ht''.trans this
    exact ne_of_gt (affine_density_pos hM (fun _ : Unit => h.2.2.2.1) ht' ())
  have hd := (hasDerivAt_integral_of_dominated_loc_of_deriv_le
    (Metric.ball_mem_nhds (0 : ℝ) (by positivity : 0 < 1 / (2 * M)))
    (Filter.Eventually.of_forall hFm) hFi hF'm hbound
    ((hKi.const_mul 20).mul_const M) hdiff).2
  have hrate : (∫ ω, F' 0 ω ∂P) =
      ∫ ω, V ω * A ω / D ω + B ω / D ω - A ω * C ω / (D ω)^2 ∂P := by
    apply integral_congr_ae
    filter_upwards [hb] with ω h
    have hd0 : D ω ≠ 0 := ne_of_gt (lt_of_lt_of_le hε h.1)
    simp only [F', weightedRatioDeriv, zero_mul, add_zero, zero_add,
      one_mul, one_pow, div_one]
    dsimp [a, b, c]
    field_simp [hd0] <;> ring
  rw [hrate] at hd
  refine hd.congr_of_eventuallyEq (Filter.Eventually.of_forall fun t => ?_)
  apply integral_congr_ae
  filter_upwards [hb] with ω h
  exact (weightedRatio_normalize (A ω) (B ω) (D ω) (C ω) (V ω) t
    (ne_of_gt (lt_of_lt_of_le hε h.1))).symm

end AutoEIF.SelectedRatioIntegral


/-!
# The complete moving selected-mean source along an affine path

The source is the outer average of the ratio of two conditional moments, both
under the moving law. Only the selected outcome `I * g` must be integrable.
The fixed baseline coefficients have a common integrable envelope. Bayes is
used separately for each local parameter, under that parameter's measure;
no common null set for moving conditional-expectation versions is asserted.

This is a scalar source derivative, not a candidate or efficiency certificate.
The mean-zero score premise records the probability-path restriction; the
calculus argument also holds for the corresponding finite positive tilts.
-/

open MeasureTheory
open scoped ENNReal
open AutoEIF.CondExpPath
open AutoEIF.CondExpIntegrablePath
open AutoEIF.SelectedRatioIntegral

namespace AutoEIF.SelectedMeanPath

variable {Ω : Type*} {m₀ : MeasurableSpace Ω}

/-- Conditional domination from monotonicity applied to both signs. -/
private theorem condExp_abs_le_condExp {m : MeasurableSpace Ω}
    {P : Measure[m₀] Ω} {f h : Ω → ℝ}
    (hf : Integrable f P) (hh : Integrable h P)
    (hbound : ∀ᵐ ω ∂P, |f ω| ≤ h ω) :
    ∀ᵐ ω ∂P, |(P[f | m]) ω| ≤ (P[h | m]) ω := by
  have hu : f ≤ᵐ[P] h := by
    filter_upwards [hbound] with ω hb
    exact (le_abs_self (f ω)).trans hb
  have hl : -f ≤ᵐ[P] h := by
    filter_upwards [hbound] with ω hb
    exact (neg_le_abs (f ω)).trans hb
  filter_upwards [condExp_mono hf hh hu, condExp_mono hf.neg hh hl,
    condExp_neg (μ := P) f m] with ω hu' hl' hn
  have hn' : (P[-f | m]) ω = -(P[f | m]) ω := by
    simpa only [Pi.neg_apply] using hn
  rw [hn'] at hl'
  exact abs_le.mpr ⟨by linarith, hu'⟩

/-- Derivative of the actual selected-mean source, with all three laws moving.
No global bound or integrability assumption on the unselected outcome is used. -/
theorem hasDerivAt_selectedMean_affine {m : MeasurableSpace Ω} (hm : m ≤ m₀)
    (P : Measure[m₀] Ω) [IsProbabilityMeasure P] (I g s : Ω → ℝ)
    (hI : Measurable[m₀] I) (hIb : ∀ ω, 0 ≤ I ω ∧ I ω ≤ 1)
    (hIg : Integrable (fun ω => I ω * g ω) P)
    {ε M : ℝ} (hε : 0 < ε) (hM : 0 < M)
    (hD : ∀ᵐ ω ∂P, ε ≤ (P[I | m]) ω)
    (hs : Measurable[m₀] s) (hsb : ∀ ω, |s ω| ≤ M)
    (hsmean : ∫ ω, s ω ∂P = 0) :
    let A := P[fun ω => I ω * g ω | m]
    let B := P[fun ω => I ω * g ω * s ω | m]
    let D := P[I | m]
    let C := P[fun ω => I ω * s ω | m]
    HasDerivAt
      (fun t : ℝ => ∫ ω,
        (((affinePath P s t)[fun x => I x * g x | m]) ω)
          / (((affinePath P s t)[I | m]) ω) ∂(affinePath P s t))
      (∫ ω, s ω * A ω / D ω + B ω / D ω
        - A ω * C ω / (D ω)^2 ∂P) 0 := by
  dsimp only
  let A := P[fun ω => I ω * g ω | m]
  let B := P[fun ω => I ω * g ω * s ω | m]
  let D := P[I | m]
  let C := P[fun ω => I ω * s ω | m]
  let H := P[fun ω => |I ω * g ω| | m]
  have hIi : Integrable I P := by
    apply integrable_of_bounded (μ := P) hI.stronglyMeasurable.aestronglyMeasurable
      (K := 1)
    exact Filter.Eventually.of_forall fun ω => by
      rw [abs_of_nonneg (hIb ω).1]
      exact (hIb ω).2
  have hsnorm : ∀ᵐ ω ∂P, ‖s ω‖ ≤ M := by
    simpa only [Real.norm_eq_abs] using Filter.Eventually.of_forall hsb
  have hIgs : Integrable (fun ω => I ω * g ω * s ω) P :=
    hIg.mul_bdd hs.stronglyMeasurable.aestronglyMeasurable hsnorm
  have hIs : Integrable (fun ω => I ω * s ω) P :=
    hIi.mul_bdd hs.stronglyMeasurable.aestronglyMeasurable hsnorm
  have hHi : Integrable H P := integrable_condExp
  have hAb : ∀ᵐ ω ∂P, |A ω| ≤ H ω :=
    condExp_abs_le_condExp hIg hIg.abs
      (Filter.Eventually.of_forall fun _ => le_rfl)
  have hBraw : ∀ᵐ ω ∂P, |B ω| ≤
      (P[fun x => M * |I x * g x| | m]) ω := by
    apply condExp_abs_le_condExp hIgs (hIg.abs.const_mul M)
    exact Filter.Eventually.of_forall fun ω => by
      rw [abs_mul]
      calc |I ω * g ω| * |s ω| ≤ |I ω * g ω| * M :=
          mul_le_mul_of_nonneg_left (hsb ω) (abs_nonneg _)
        _ = M * |I ω * g ω| := mul_comm _ _
  have hMH : P[fun ω => M * |I ω * g ω| | m] =ᵐ[P]
      fun ω => M * H ω := by
    simpa [H, smul_eq_mul] using
      (condExp_smul (𝕜 := ℝ) (μ := P) M (fun ω => |I ω * g ω|) m)
  have hBb : ∀ᵐ ω ∂P, |B ω| ≤ M * H ω := by
    filter_upwards [hBraw, hMH] with ω hb he
    rwa [he] at hb
  have hCraw : ∀ᵐ ω ∂P, |C ω| ≤ (P[fun x => M * I x | m]) ω := by
    apply condExp_abs_le_condExp hIs (hIi.const_mul M)
    exact Filter.Eventually.of_forall fun ω => by
      rw [abs_mul, abs_of_nonneg (hIb ω).1]
      calc I ω * |s ω| ≤ I ω * M :=
          mul_le_mul_of_nonneg_left (hsb ω) (hIb ω).1
        _ = M * I ω := mul_comm _ _
  have hMD : P[fun ω => M * I ω | m] =ᵐ[P] fun ω => M * D ω := by
    simpa [D, smul_eq_mul] using (condExp_smul (𝕜 := ℝ) (μ := P) M I m)
  have hCb : ∀ᵐ ω ∂P, |C ω| ≤ M * D ω := by
    filter_upwards [hCraw, hMD] with ω hb he
    rwa [he] at hb
  have hb : ∀ᵐ ω ∂P, ε ≤ D ω ∧ |A ω| ≤ H ω ∧
      |B ω| ≤ M * H ω ∧ |C ω| ≤ M * D ω ∧ |s ω| ≤ M := by
    filter_upwards [hD, hAb, hBb, hCb] with ω hd ha hb hc
    exact ⟨hd, ha, hb, hc, hsb ω⟩
  have hd := hasDerivAt_integral_weighted_ratio P A B D C s H
    (stronglyMeasurable_condExp.mono hm).aestronglyMeasurable
    (stronglyMeasurable_condExp.mono hm).aestronglyMeasurable
    (stronglyMeasurable_condExp.mono hm).aestronglyMeasurable
    (stronglyMeasurable_condExp.mono hm).aestronglyMeasurable
    hs.stronglyMeasurable.aestronglyMeasurable hHi hε hM hb
  refine hd.congr_of_eventuallyEq ?_
  filter_upwards [Metric.ball_mem_nhds (0 : ℝ) (by positivity : 0 < 1 / M)] with t ht
  have ht' : |t| < 1 / M := by simpa [Real.dist_eq] using ht
  have hApath := condExp_affinePath_of_integrable hm P hM hs hsb hIg ht'
  have hDpath := condExp_affinePath_of_integrable hm P hM hs hsb hIi ht'
  have hTpos : ∀ᵐ ω ∂(affinePath P s t), 0 < 1 + t * (P[s | m]) ω :=
    (affinePath_ac P s t).ae_le (condExp_denom_pos P hM hsb ht')
  calc
    (∫ ω, (((affinePath P s t)[fun x => I x * g x | m]) ω)
        / (((affinePath P s t)[I | m]) ω) ∂(affinePath P s t))
      = ∫ ω, (A ω + t * B ω) / (D ω + t * C ω) ∂(affinePath P s t) := by
        apply integral_congr_ae
        filter_upwards [hApath, hDpath, hTpos] with ω ha hd htpos
        rw [ha, hd]
        exact div_div_div_cancel_right₀ (ne_of_gt htpos) _ _
    _ = ∫ ω, (1 + t * s ω) * ((A ω + t * B ω) / (D ω + t * C ω)) ∂P :=
      integral_affinePath P s t hs (fun ω => (affine_density_pos hM hsb ht' ω).le)
        (fun ω => (A ω + t * B ω) / (D ω + t * C ω))

end AutoEIF.SelectedMeanPath
-- ===== END inlined preludes =====

/-! ## TARGET BLOCK (the end-to-end clause; the statement is frozen, the proof is the prover's)

Everything in this block except the proof of `target_derivative` is frozen. -/

namespace AutoEIF.Generated

variable {Ω : Type*}

/-- `π_Q = E_Q[A | σ(X)]`: the propensity score RECOMPUTED under `Q`.
`mX` plays `σ(X)`, exactly as in the default certificate's law `IPSILaw`. -/
noncomputable def piUnder (mX : MeasurableSpace Ω) [m₀ : MeasurableSpace Ω]
    (Q : Measure Ω) (A : Ω → ℝ) : Ω → ℝ :=
  Q[A | mX]

/-- `μ₁_Q = E_Q[Y | A = 1, X]`, recomputed under `Q`, written the way the
target routes write a fixed-event conditional mean: the ratio
`E_Q[A·Y | σ(X)] / E_Q[A | σ(X)]` (for a binary `A`, `A = 1{A = 1}`). -/
noncomputable def mu1Under (mX : MeasurableSpace Ω) [m₀ : MeasurableSpace Ω]
    (Q : Measure Ω) (A Y : Ω → ℝ) : Ω → ℝ :=
  fun ω => (Q[fun ω' => A ω' * Y ω' | mX]) ω / (Q[A | mX]) ω

/-- `μ₀_Q = E_Q[Y | A = 0, X]`, recomputed under `Q`:
`E_Q[(1−A)·Y | σ(X)] / E_Q[1−A | σ(X)]`. -/
noncomputable def mu0Under (mX : MeasurableSpace Ω) [m₀ : MeasurableSpace Ω]
    (Q : Measure Ω) (A Y : Ω → ℝ) : Ω → ℝ :=
  fun ω => (Q[fun ω' => (1 - A ω') * Y ω' | mX]) ω / (Q[fun ω' => 1 - A ω' | mX]) ω

/-- **Ψ itself, as a function of the MEASURE.**

`Ψ_δ(Q) = E_Q[(δ π_Q μ₁_Q + (1 − π_Q) μ₀_Q) / (δ π_Q + 1 − π_Q)]`: the default
certificate's own `AutoEIF.IncrementalPropensity.psi` (the mean of its plug-in `plug`), evaluated at `Q`
with all three nuisances recomputed under `Q`. Nothing here mentions the
candidate, the representer `hRepr` or the registered nuisance symbols. -/
noncomputable def psiFun (mX : MeasurableSpace Ω) [m₀ : MeasurableSpace Ω]
    (Q : Measure Ω) (A Y : Ω → ℝ) (delta : ℝ) : ℝ :=
  AutoEIF.IncrementalPropensity.psi Q delta (piUnder mX Q A) (mu1Under mX Q A Y) (mu0Under mX Q A Y)

/-- `psiFun`, fully unfolded (by `rfl`): the literal integral. Kernel-checked, so
the docstring above cannot drift from the definition. -/
theorem psiFun_source_binding (mX : MeasurableSpace Ω) [m₀ : MeasurableSpace Ω]
    (Q : Measure Ω) (A Y : Ω → ℝ) (delta : ℝ) :
    psiFun mX Q A Y delta
      = ∫ ω,
          ((delta * (delta * (Q[A | mX]) ω + 1 - (Q[A | mX]) ω)⁻¹ * (Q[A | mX]) ω)
              * ((Q[fun ω' => A ω' * Y ω' | mX]) ω / (Q[A | mX]) ω)
            + ((delta * (Q[A | mX]) ω + 1 - (Q[A | mX]) ω)⁻¹ * (1 - (Q[A | mX]) ω))
              * ((Q[fun ω' => (1 - A ω') * Y ω' | mX]) ω
                  / (Q[fun ω' => 1 - A ω' | mX]) ω)) ∂Q := by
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
theorem deriv_apply_eq_integral [m₀ : MeasurableSpace Ω] (P : Measure Ω) [IsProbabilityMeasure P] (X A Y : Ω → ℝ) (pi mu1 mu0 : ℝ → ℝ) (delta : ℝ)
    (hh : MemLp (hRepr X A Y pi mu1 mu0 delta) 2 P)
    (g : ↥(⊤ : Submodule ℝ ↥(L2ZeroMean P))) {s : Ω → ℝ}
    (hrep : (((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P) : Ω → ℝ) =ᵐ[P] s) :
    deriv P X A Y pi mu1 mu0 delta hh (⊤ : Submodule ℝ ↥(L2ZeroMean P)) g = ∫ ω, hRepr X A Y pi mu1 mu0 delta ω * s ω ∂P := by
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
theorem target_derivative (mXA mX : MeasurableSpace Ω) [m₀ : MeasurableSpace Ω] (P : Measure Ω) [IsProbabilityMeasure P] (X A Y : Ω → ℝ) (pi mu1 mu0 : ℝ → ℝ) (delta : ℝ)
    (h : AutoEIF.IncrementalPropensity.IPSILaw P mXA mX delta (fun ω => pi (X ω)) A Y (fun ω => mu1 (X ω)) (fun ω => mu0 (X ω))) :
    ∀ (g : ↥(⊤ : Submodule ℝ ↥(L2ZeroMean P))) (s : Ω → ℝ)
      (hrep : (((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P) : Ω → ℝ) =ᵐ[P] s)
      (cM : ℝ) (hpositive : 0 < cM) (hbound : ∀ ω, |s ω| ≤ cM)
      (hmeas : Measurable s) (hintegrable : Integrable s P)
      (hzero : ∫ ω, s ω ∂P = 0),
      AutoEIF.PsiDeriv.affinePath P s 0 = P ∧ 0 < 1 / cM ∧
      (∀ t : ℝ, |t| < 1 / cM →
        IsProbabilityMeasure (AutoEIF.PsiDeriv.affinePath P s t) ∧
        Measure.AbsolutelyContinuous (AutoEIF.PsiDeriv.affinePath P s t) P) ∧
      HasDerivAt (fun t => psiFun mX (AutoEIF.PsiDeriv.affinePath P s t) A Y delta)
        (deriv P X A Y pi mu1 mu0 delta (hRepr_memLp mXA mX P X A Y pi mu1 mu0 delta h) (⊤ : Submodule ℝ ↥(L2ZeroMean P)) g) 0 := by
  -- BEGIN PROOF (prover-written region starts on the next line; nothing up to and including this line may change)
  intro g s hrep cM hpos hbound hmeas hintegrable hzero
  have hm : mX ≤ m₀ := h.sigmaX_le.trans h.sigmaXA_le
  have hderiv := deriv_apply_eq_integral P X A Y pi mu1 mu0 delta
    (hRepr_memLp mXA mX P X A Y pi mu1 mu0 delta h) g hrep
  rw [hderiv, hRepr_eq mXA mX P X A Y pi mu1 mu0 delta h]
  clear hderiv
  generalize (fun ω => pi (X ω)) = pg at h ⊢
  generalize (fun ω => mu1 (X ω)) = m1 at h ⊢
  generalize (fun ω => mu0 (X ω)) = m0 at h ⊢
  have hδ : 0 < delta := h.delta_pos
  have hAm : Measurable A := (h.A_meas.mono h.sigmaXA_le).measurable
  have hA01 : ∀ ω, 0 ≤ A ω ∧ A ω ≤ 1 := by
    intro ω; rcases h.A_binary ω with h0 | h0 <;> simp [h0]
  have hsb : ∀ ω, |s ω| ≤ cM := hbound
  have hZ1 : Integrable (fun ω => A ω * Y ω) P := h.armY1_L2.integrable (by norm_num)
  have hZ0 : Integrable (fun ω => (1 - A ω) * Y ω) P := h.armY0_L2.integrable (by norm_num)
  have hAi : Integrable A P := integrable_of_bounded hAm.stronglyMeasurable.aestronglyMeasurable
    (K := 1) (Filter.Eventually.of_forall fun ω => by
      rw [abs_of_nonneg (hA01 ω).1]; exact (hA01 ω).2)
  have hA1i : Integrable (fun ω => 1 - A ω) P := (integrable_const 1).sub hAi
  have hsnorm : ∀ᵐ ω ∂P, ‖s ω‖ ≤ cM :=
    Filter.Eventually.of_forall fun ω => by simpa [Real.norm_eq_abs] using hsb ω
  have hsm : AEStronglyMeasurable s P := hmeas.stronglyMeasurable.aestronglyMeasurable
  have hAs : Integrable (fun ω => A ω * s ω) P := hAi.mul_bdd hsm hsnorm
  have hA1s : Integrable (fun ω => (1 - A ω) * s ω) P := hA1i.mul_bdd hsm hsnorm
  have hZ1s : Integrable (fun ω => A ω * Y ω * s ω) P := hZ1.mul_bdd hsm hsnorm
  have hZ0s : Integrable (fun ω => (1 - A ω) * Y ω * s ω) P := hZ0.mul_bdd hsm hsnorm
  refine ⟨AutoEIF.PsiDeriv.affinePath_zero P s, one_div_pos.mpr hpos, ?_, ?_⟩
  · intro t ht
    exact ⟨AutoEIF.PsiDeriv.affinePath_isProbabilityMeasure hmeas hintegrable hzero hpos hbound ht,
      withDensity_absolutelyContinuous _ _⟩
  have hcpos : 0 < cM := hpos
  obtain ⟨ε, hεdef⟩ : ∃ ε : ℝ, ε = min 1 delta := ⟨_, rfl⟩
  have hε : 0 < ε := by rw [hεdef]; exact lt_min one_pos hδ
  have hε1 : ε ≤ 1 := by rw [hεdef]; exact min_le_left _ _
  have hεδ : ε ≤ delta := by rw [hεdef]; exact min_le_right _ _
  obtain ⟨M', hM'def⟩ : ∃ M' : ℝ, M' = cM + (|delta - 1| + 1) * cM / ε := ⟨_, rfl⟩
  have hM'pos : 0 < M' := by rw [hM'def]; positivity
  have hcM' : cM ≤ M' := by
    rw [hM'def]
    have : 0 ≤ (|delta - 1| + 1) * cM / ε := by positivity
    linarith
  set p : Ω → ℝ := P[A | mX] with hpdef
  set q : Ω → ℝ := P[fun ω => 1 - A ω | mX] with hqdef
  set e : Ω → ℝ := P[s | mX] with hedef
  set a : Ω → ℝ := P[fun ω => A ω * s ω | mX] with hadef
  set a' : Ω → ℝ := P[fun ω => (1 - A ω) * s ω | mX] with ha'def
  set n1 : Ω → ℝ := P[fun ω => A ω * Y ω | mX] with hn1def
  set n0 : Ω → ℝ := P[fun ω => (1 - A ω) * Y ω | mX] with hn0def
  set b1 : Ω → ℝ := P[fun ω => A ω * Y ω * s ω | mX] with hb1def
  set b0 : Ω → ℝ := P[fun ω => (1 - A ω) * Y ω * s ω | mX] with hb0def
  have hp_eq : p =ᵐ[P] pg := h.nuisance_pi
  have hp01 : ∀ᵐ ω ∂P, 0 ≤ p ω ∧ p ω ≤ 1 := by
    filter_upwards [hp_eq] with ω hω
    rw [hω]; exact h.pi_unit ω
  have hq_eq : q =ᵐ[P] fun ω => 1 - p ω := by
    have h1 : P[fun ω => 1 - A ω | mX] =ᵐ[P] P[fun _ => (1 : ℝ) | mX] - P[A | mX] :=
      condExp_sub (integrable_const 1) hAi mX
    have h2 : P[fun _ => (1 : ℝ) | mX] = fun _ => (1 : ℝ) := condExp_const hm 1
    filter_upwards [h1] with ω hω
    have hω' : q ω = (P[fun _ => (1 : ℝ) | mX]) ω - p ω := hω
    rw [hω', h2]
  have ha'_eq : a' =ᵐ[P] fun ω => e ω - a ω := by
    have hf : (fun ω => (1 - A ω) * s ω) = fun ω => s ω - A ω * s ω := by
      funext ω; ring
    have h1 : P[fun ω => s ω - A ω * s ω | mX] =ᵐ[P]
        P[s | mX] - P[fun ω => A ω * s ω | mX] := condExp_sub hintegrable hAs mX
    have h3 : a' = P[fun ω => s ω - A ω * s ω | mX] := by rw [ha'def, hf]
    filter_upwards [h1] with ω hω
    rw [h3]; exact hω
  have hn1_eq : n1 =ᵐ[P] fun ω => pg ω * m1 ω := by
    have hm1i : Integrable m1 P := h.mu1_L2.integrable (by norm_num)
    have hAm1i : Integrable (fun ω => A ω * m1 ω) P :=
      hm1i.bdd_mul hAm.stronglyMeasurable.aestronglyMeasurable
        (Filter.Eventually.of_forall fun ω => by
          rw [Real.norm_eq_abs, abs_of_nonneg (hA01 ω).1]; exact (hA01 ω).2)
    have e1 : P[fun ω => A ω * Y ω | mXA] =ᵐ[P] fun ω => A ω * m1 ω := h.nuisance1
    have e2 : P[P[fun ω => A ω * Y ω | mXA] | mX] =ᵐ[P] P[fun ω => A ω * Y ω | mX] :=
      condExp_condExp_of_le h.sigmaX_le h.sigmaXA_le
    have e3 : P[P[fun ω => A ω * Y ω | mXA] | mX] =ᵐ[P] P[fun ω => A ω * m1 ω | mX] :=
      condExp_congr_ae e1
    have e4 : P[fun ω => A ω * m1 ω | mX] =ᵐ[P] fun ω => p ω * m1 ω :=
      condExp_mul_of_stronglyMeasurable_right h.mu1_meas hAm1i hAi
    filter_upwards [e2, e3, e4, hp_eq] with ω h2 h3 h4 h5
    have : n1 ω = p ω * m1 ω := by
      have h2' : (P[P[fun ω => A ω * Y ω | mXA] | mX]) ω = n1 ω := h2
      rw [← h2', h3, h4]
    rw [this, h5]
  have hn0_eq : n0 =ᵐ[P] fun ω => (1 - pg ω) * m0 ω := by
    have hm0i : Integrable m0 P := h.mu0_L2.integrable (by norm_num)
    have hAm0i : Integrable (fun ω => (1 - A ω) * m0 ω) P :=
      hm0i.bdd_mul (f := fun ω => 1 - A ω)
        (aestronglyMeasurable_const.sub hAm.stronglyMeasurable.aestronglyMeasurable)
        (Filter.Eventually.of_forall fun ω => by
          show ‖1 - A ω‖ ≤ 1
          rw [Real.norm_eq_abs, abs_of_nonneg (sub_nonneg.2 (hA01 ω).2)]
          linarith [(hA01 ω).1])
    have e1 : P[fun ω => (1 - A ω) * Y ω | mXA] =ᵐ[P] fun ω => (1 - A ω) * m0 ω := h.nuisance0
    have e2 : P[P[fun ω => (1 - A ω) * Y ω | mXA] | mX] =ᵐ[P] P[fun ω => (1 - A ω) * Y ω | mX] :=
      condExp_condExp_of_le h.sigmaX_le h.sigmaXA_le
    have e3 : P[P[fun ω => (1 - A ω) * Y ω | mXA] | mX] =ᵐ[P] P[fun ω => (1 - A ω) * m0 ω | mX] :=
      condExp_congr_ae e1
    have e4 : P[fun ω => (1 - A ω) * m0 ω | mX] =ᵐ[P] fun ω => q ω * m0 ω :=
      condExp_mul_of_stronglyMeasurable_right h.mu0_meas hAm0i hA1i
    filter_upwards [e2, e3, e4, hp_eq, hq_eq] with ω h2 h3 h4 h5 h6
    have : n0 ω = q ω * m0 ω := by
      have h2' : (P[P[fun ω => (1 - A ω) * Y ω | mXA] | mX]) ω = n0 ω := h2
      rw [← h2', h3, h4]
    rw [this, h6, h5]
  have zlem : ∀ (Q : Measure Ω) [IsFiniteMeasure Q] (f Z : Ω → ℝ), (∀ ω, 0 ≤ f ω) →
      Integrable f Q → Integrable Z Q → (∀ ω, f ω = 0 → Z ω = 0) →
      ∀ᵐ ω ∂Q, (Q[f | mX]) ω = 0 → (Q[Z | mX]) ω = 0 := by
    intro Q _ f Z hf0 hfi hZi himp
    set B : Set Ω := {ω | (Q[f | mX]) ω = 0} with hB
    have hBm : MeasurableSet[mX] B :=
      (stronglyMeasurable_condExp (m := mX) (f := f) (μ := Q)).measurable
        (measurableSet_singleton 0)
    have hint0 : ∫ ω in B, f ω ∂Q = 0 := by
      rw [← setIntegral_condExp hm hfi hBm]
      exact setIntegral_eq_zero_of_forall_eq_zero (fun ω hω => hω)
    have hae : f =ᵐ[Q.restrict B] 0 :=
      (setIntegral_eq_zero_iff_of_nonneg_ae (Filter.Eventually.of_forall hf0)
        hfi.integrableOn).1 hint0
    have hZ : ∀ᵐ ω ∂Q, ω ∈ B → Z ω = 0 :=
      (ae_restrict_iff' (hm B hBm)).1 (hae.mono fun ω hω => himp ω hω)
    have hind : B.indicator Z =ᵐ[Q] 0 := by
      filter_upwards [hZ] with ω hω
      by_cases hωB : ω ∈ B
      · simp [Set.indicator_of_mem hωB, hω hωB]
      · simp [Set.indicator_of_notMem hωB]
    have h1 := condExp_indicator hZi hBm
    have h2 : Q[B.indicator Z | mX] =ᵐ[Q] 0 := by
      have := condExp_congr_ae (m := mX) hind
      simpa using this
    filter_upwards [h1, h2] with ω e1 e2 hω
    have h3 : (B.indicator (Q[Z | mX])) ω = 0 := by rw [← e1]; exact e2
    simpa [Set.indicator_of_mem (show ω ∈ B from hω)] using h3
  have alg1 : ∀ (x y N1 N0 : ℝ), y = 1 - x → 0 < delta * x + 1 - x →
      (x = 0 → N1 = 0) → (y = 0 → N0 = 0) →
      (delta * (delta * x + 1 - x)⁻¹ * x) * (N1 / x)
        + ((delta * x + 1 - x)⁻¹ * (1 - x)) * (N0 / y)
        = (delta * x + 1 - x)⁻¹ * (delta * N1 + N0) := by
    intro x y N1 N0 hy hD h1 h2
    subst hy
    by_cases hx : x = 0
    · have := h1 hx
      subst hx
      simp [this]
    · by_cases hy0 : 1 - x = 0
      · have := h2 hy0
        have hx1 : x = 1 := by linarith
        subst hx1
        have hδ0 : delta ≠ 0 := ne_of_gt hδ
        simp [this]
        field_simp
      · have hD0 : delta * x + 1 - x ≠ 0 := ne_of_gt hD
        field_simp
  have alg3 : ∀ (c p a e t : ℝ), 0 < c → c = 1 + t * e →
      delta * ((p + t * a) / c) + 1 - (p + t * a) / c
        = ((delta * p + 1 - p) + t * ((delta - 1) * a + e)) / c := by
    intro c p a e t hc hce
    have hc0 : c ≠ 0 := ne_of_gt hc
    field_simp
    rw [hce]; ring
  have alg2 : ∀ (c p a e n1 b1 n0 b0 t : ℝ), 0 < c → c = 1 + t * e →
      0 < (delta * p + 1 - p) + t * ((delta - 1) * a + e) →
      (delta * ((p + t * a) / c) + 1 - (p + t * a) / c)⁻¹
          * (delta * ((n1 + t * b1) / c) + (n0 + t * b0) / c)
        = ((delta * n1 + n0) + t * (delta * b1 + b0))
            / ((delta * p + 1 - p) + t * ((delta - 1) * a + e)) := by
    intro c p a e n1 b1 n0 b0 t hc hce hD
    have hc0 : c ≠ 0 := ne_of_gt hc
    have hD0 : (delta * p + 1 - p) + t * ((delta - 1) * a + e) ≠ 0 := ne_of_gt hD
    rw [alg3 c p a e t hc hce, inv_div]
    field_simp
    ring
  have hQint : ∀ t : ℝ, |t| < 1 / cM → ∀ f : Ω → ℝ, Integrable f P →
      Integrable f (affinePath P s t) := by
    intro t ht f hf
    have hpos' := affine_density_pos hcpos hsb ht
    have hdensm : Measurable[m₀] (fun ω => 1 + t * s ω) :=
      measurable_const.add (measurable_const.mul hmeas)
    have hdensb : ∀ᵐ ω ∂P, ‖1 + t * s ω‖ ≤ 1 + |t| * cM := by
      filter_upwards [] with ω
      rw [Real.norm_eq_abs]
      calc |1 + t * s ω| ≤ |(1 : ℝ)| + |t * s ω| := abs_add_le _ _
        _ ≤ 1 + |t| * cM := by
          rw [abs_one, abs_mul]
          exact add_le_add le_rfl (mul_le_mul_of_nonneg_left (hsb ω) (abs_nonneg t))
    have hf' : Integrable (fun ω => (1 + t * s ω) * f ω) P :=
      hf.bdd_mul hdensm.stronglyMeasurable.aestronglyMeasurable hdensb
    change Integrable f (P.withDensity (fun ω => ENNReal.ofReal (1 + t * s ω)))
    refine (integrable_withDensity_iff_integrable_smul'
      hdensm.ennreal_ofReal
      (Filter.Eventually.of_forall fun _ => ENNReal.ofReal_lt_top)).2 ?_
    refine hf'.congr ?_
    filter_upwards [] with ω
    simp only [smul_eq_mul, ENNReal.toReal_ofReal (hpos' ω).le]
  have hPsi : ∀ t : ℝ, |t| < 1 / cM →
      (∀ᵐ ω ∂P, 0 < (delta * p ω + 1 - p ω) + t * ((delta - 1) * a ω + e ω)) →
      psiFun mX (affinePath P s t) A Y delta =
        ∫ ω, (1 + t * s ω) * (((delta * n1 ω + n0 ω) + t * (delta * b1 ω + b0 ω)) /
              ((delta * p ω + 1 - p ω) + t * ((delta - 1) * a ω + e ω))) ∂P := by
    intro t ht hDW
    have hQ : affinePath P s t ≪ P := affinePath_ac P s t
    haveI : IsFiniteMeasure (affinePath P s t) := isFiniteMeasure_affinePath P s hsb t
    have hpos' := affine_density_pos hcpos hsb ht
    have bA : (affinePath P s t)[A | mX] =ᵐ[affinePath P s t]
        fun ω => (p ω + t * a ω) / (1 + t * e ω) :=
      condExp_affinePath_of_integrable hm P hcpos hmeas hsb hAi ht
    have bA1 : (affinePath P s t)[fun ω => 1 - A ω | mX] =ᵐ[affinePath P s t]
        fun ω => (q ω + t * a' ω) / (1 + t * e ω) :=
      condExp_affinePath_of_integrable hm P hcpos hmeas hsb hA1i ht
    have bZ1 : (affinePath P s t)[fun ω => A ω * Y ω | mX] =ᵐ[affinePath P s t]
        fun ω => (n1 ω + t * b1 ω) / (1 + t * e ω) :=
      condExp_affinePath_of_integrable hm P hcpos hmeas hsb hZ1 ht
    have bZ0 : (affinePath P s t)[fun ω => (1 - A ω) * Y ω | mX] =ᵐ[affinePath P s t]
        fun ω => (n0 ω + t * b0 ω) / (1 + t * e ω) :=
      condExp_affinePath_of_integrable hm P hcpos hmeas hsb hZ0 ht
    have hcden : ∀ᵐ ω ∂(affinePath P s t), 0 < 1 + t * e ω :=
      hQ.ae_le (condExp_denom_pos P hcpos hsb ht)
    have zA := zlem (affinePath P s t) A (fun ω => A ω * Y ω) (fun ω => (hA01 ω).1)
      (hQint t ht _ hAi) (hQint t ht _ hZ1) (fun ω hω => by simp [hω])
    have zA1 := zlem (affinePath P s t) (fun ω => 1 - A ω) (fun ω => (1 - A ω) * Y ω)
      (fun ω => sub_nonneg.2 (hA01 ω).2)
      (hQint t ht _ hA1i) (hQint t ht _ hZ0) (fun ω hω => by simp [hω])
    have hqQ := hQ.ae_le hq_eq
    have ha'Q := hQ.ae_le ha'_eq
    have hDWQ := hQ.ae_le hDW
    have hstep : ∫ ω, (delta * (delta * ((affinePath P s t)[A | mX]) ω + 1
              - ((affinePath P s t)[A | mX]) ω)⁻¹ * ((affinePath P s t)[A | mX]) ω)
            * (((affinePath P s t)[fun ω' => A ω' * Y ω' | mX]) ω
                / ((affinePath P s t)[A | mX]) ω)
          + ((delta * ((affinePath P s t)[A | mX]) ω + 1 - ((affinePath P s t)[A | mX]) ω)⁻¹
              * (1 - ((affinePath P s t)[A | mX]) ω))
            * (((affinePath P s t)[fun ω' => (1 - A ω') * Y ω' | mX]) ω
                / ((affinePath P s t)[fun ω' => 1 - A ω' | mX]) ω) ∂(affinePath P s t)
        = ∫ ω, ((delta * n1 ω + n0 ω) + t * (delta * b1 ω + b0 ω)) /
              ((delta * p ω + 1 - p ω) + t * ((delta - 1) * a ω + e ω))
            ∂(affinePath P s t) := by
      apply integral_congr_ae
      filter_upwards [bA, bA1, bZ1, bZ0, hcden, zA, zA1, hqQ, ha'Q, hDWQ] with
        ω hA' hA1' hZ1' hZ0' hc hz1 hz0 hq' ha'' hDW'
      have hy : ((affinePath P s t)[fun ω => 1 - A ω | mX]) ω
          = 1 - ((affinePath P s t)[A | mX]) ω := by
        rw [hA1', hA', hq', ha'']
        have hc0 : (1 + t * e ω) ≠ 0 := ne_of_gt hc
        field_simp
        ring
      have hD' : 0 < delta * ((affinePath P s t)[A | mX]) ω + 1
          - ((affinePath P s t)[A | mX]) ω := by
        rw [hA', alg3 _ _ _ _ _ hc rfl]
        exact div_pos hDW' hc
      refine (alg1 _ _ _ _ hy hD' hz1 (fun h0 => hz0 h0)).trans ?_
      rw [hA', hZ1', hZ0']
      exact alg2 _ _ _ _ _ _ _ _ _ hc rfl hDW'
    rw [psiFun_source_binding, hstep]
    exact integral_affinePath P s t hmeas (fun ω => (hpos' ω).le) _
  obtain ⟨U, hU⟩ : ∃ U : Ω → ℝ, U = fun ω => delta * n1 ω + n0 ω := ⟨_, rfl⟩
  obtain ⟨Vv, hVv⟩ : ∃ Vv : Ω → ℝ, Vv = fun ω => delta * b1 ω + b0 ω := ⟨_, rfl⟩
  obtain ⟨Dn, hDn⟩ : ∃ Dn : Ω → ℝ, Dn = fun ω => delta * p ω + 1 - p ω := ⟨_, rfl⟩
  obtain ⟨W, hW⟩ : ∃ W : Ω → ℝ, W = fun ω => (delta - 1) * a ω + e ω := ⟨_, rfl⟩
  have hUω : ∀ ω, U ω = delta * n1 ω + n0 ω := fun ω => by rw [hU]
  have hVvω : ∀ ω, Vv ω = delta * b1 ω + b0 ω := fun ω => by rw [hVv]
  have hDnω : ∀ ω, Dn ω = delta * p ω + 1 - p ω := fun ω => by rw [hDn]
  have hWω : ∀ ω, W ω = (delta - 1) * a ω + e ω := fun ω => by rw [hW]
  have hPsi' : ∀ t : ℝ, |t| < 1 / cM → (∀ᵐ ω ∂P, 0 < Dn ω + t * W ω) →
      psiFun mX (affinePath P s t) A Y delta =
        ∫ ω, (1 + t * s ω) * ((U ω + t * Vv ω) / (Dn ω + t * W ω)) ∂P := by
    intro t ht hD
    rw [hPsi t ht (by filter_upwards [hD] with ω hω; rw [hDnω, hWω] at hω; exact hω)]
    refine integral_congr_ae (Filter.Eventually.of_forall fun ω => ?_)
    simp only [hUω, hVvω, hDnω, hWω]
  have habs : ∀ (f h' : Ω → ℝ), Integrable f P → Integrable h' P →
      (∀ᵐ ω ∂P, |f ω| ≤ h' ω) → ∀ᵐ ω ∂P, |(P[f | mX]) ω| ≤ (P[h' | mX]) ω := by
    intro f h' hf hh hbound'
    have hu : f ≤ᵐ[P] h' := by
      filter_upwards [hbound'] with ω hb
      exact (le_abs_self (f ω)).trans hb
    have hl : -f ≤ᵐ[P] h' := by
      filter_upwards [hbound'] with ω hb
      exact (neg_le_abs (f ω)).trans hb
    filter_upwards [condExp_mono hf hh hu, condExp_mono hf.neg hh hl,
      condExp_neg (μ := P) f mX] with ω hu' hl' hn
    have hn' : (P[-f | mX]) ω = -(P[f | mX]) ω := by
      simpa only [Pi.neg_apply] using hn
    rw [hn'] at hl'
    exact abs_le.mpr ⟨by linarith, hu'⟩
  have mm : ∀ f : Ω → ℝ, AEStronglyMeasurable (P[f | mX]) P :=
    fun f => (stronglyMeasurable_condExp.mono hm).aestronglyMeasurable
  set H1 : Ω → ℝ := P[fun ω => |A ω * Y ω| | mX] with hH1
  set H0 : Ω → ℝ := P[fun ω => |(1 - A ω) * Y ω| | mX] with hH0
  obtain ⟨H, hH⟩ : ∃ H : Ω → ℝ, H = fun ω => delta * H1 ω + H0 ω := ⟨_, rfl⟩
  have hHω : ∀ ω, H ω = delta * H1 ω + H0 ω := fun ω => by rw [hH]
  have hHi : Integrable H P := by
    rw [hH]; exact (integrable_condExp.const_mul delta).add integrable_condExp
  have hDge : ∀ᵐ ω ∂P, ε ≤ Dn ω := by
    filter_upwards [hp01] with ω hω
    rw [hDnω]
    nlinarith [mul_nonneg hω.1 (sub_nonneg.2 hεδ), mul_nonneg (sub_nonneg.2 hω.2) (sub_nonneg.2 hε1)]
  have hn1b : ∀ᵐ ω ∂P, |n1 ω| ≤ H1 ω :=
    habs _ _ hZ1 hZ1.abs (Filter.Eventually.of_forall fun _ => le_rfl)
  have hn0b : ∀ᵐ ω ∂P, |n0 ω| ≤ H0 ω :=
    habs _ _ hZ0 hZ0.abs (Filter.Eventually.of_forall fun _ => le_rfl)
  have hUb : ∀ᵐ ω ∂P, |U ω| ≤ H ω := by
    filter_upwards [hn1b, hn0b] with ω h1 h0
    rw [hUω, hHω]
    calc |delta * n1 ω + n0 ω| ≤ |delta * n1 ω| + |n0 ω| := abs_add_le _ _
      _ = delta * |n1 ω| + |n0 ω| := by rw [abs_mul, abs_of_pos hδ]
      _ ≤ delta * H1 ω + H0 ω := add_le_add (mul_le_mul_of_nonneg_left h1 hδ.le) h0
  have hMH1 : P[fun ω => cM * |A ω * Y ω| | mX] =ᵐ[P] fun ω => cM * H1 ω := by
    simpa [H1, smul_eq_mul] using
      (condExp_smul (𝕜 := ℝ) (μ := P) cM (fun ω => |A ω * Y ω|) mX)
  have hMH0 : P[fun ω => cM * |(1 - A ω) * Y ω| | mX] =ᵐ[P] fun ω => cM * H0 ω := by
    simpa [H0, smul_eq_mul] using
      (condExp_smul (𝕜 := ℝ) (μ := P) cM (fun ω => |(1 - A ω) * Y ω|) mX)
  have hb1b : ∀ᵐ ω ∂P, |b1 ω| ≤ cM * H1 ω := by
    have := habs (fun ω => A ω * Y ω * s ω) (fun ω => cM * |A ω * Y ω|) hZ1s
      (hZ1.abs.const_mul cM)
      (Filter.Eventually.of_forall fun ω => by
        rw [abs_mul]
        calc |A ω * Y ω| * |s ω| ≤ |A ω * Y ω| * cM :=
            mul_le_mul_of_nonneg_left (hsb ω) (abs_nonneg _)
          _ = cM * |A ω * Y ω| := mul_comm _ _)
    filter_upwards [this, hMH1] with ω h1 h2
    rw [h2] at h1; exact h1
  have hb0b : ∀ᵐ ω ∂P, |b0 ω| ≤ cM * H0 ω := by
    have := habs (fun ω => (1 - A ω) * Y ω * s ω) (fun ω => cM * |(1 - A ω) * Y ω|) hZ0s
      (hZ0.abs.const_mul cM)
      (Filter.Eventually.of_forall fun ω => by
        rw [abs_mul]
        calc |(1 - A ω) * Y ω| * |s ω| ≤ |(1 - A ω) * Y ω| * cM :=
            mul_le_mul_of_nonneg_left (hsb ω) (abs_nonneg _)
          _ = cM * |(1 - A ω) * Y ω| := mul_comm _ _)
    filter_upwards [this, hMH0] with ω h1 h2
    rw [h2] at h1; exact h1
  have hHnn : ∀ᵐ ω ∂P, 0 ≤ H ω := by
    filter_upwards [hUb] with ω h
    exact (abs_nonneg _).trans h
  have hVb : ∀ᵐ ω ∂P, |Vv ω| ≤ M' * H ω := by
    filter_upwards [hb1b, hb0b, hHnn] with ω h1 h0 hH0'
    rw [hVvω]
    rw [hHω] at hH0' ⊢
    calc |delta * b1 ω + b0 ω| ≤ |delta * b1 ω| + |b0 ω| := abs_add_le _ _
      _ = delta * |b1 ω| + |b0 ω| := by rw [abs_mul, abs_of_pos hδ]
      _ ≤ delta * (cM * H1 ω) + cM * H0 ω :=
          add_le_add (mul_le_mul_of_nonneg_left h1 hδ.le) h0
      _ = cM * (delta * H1 ω + H0 ω) := by ring
      _ ≤ M' * (delta * H1 ω + H0 ω) := mul_le_mul_of_nonneg_right hcM' hH0'
  have hMp : P[fun ω => cM * A ω | mX] =ᵐ[P] fun ω => cM * p ω := by
    simpa [p, smul_eq_mul] using (condExp_smul (𝕜 := ℝ) (μ := P) cM A mX)
  have hab : ∀ᵐ ω ∂P, |a ω| ≤ cM * p ω := by
    have := habs (fun ω => A ω * s ω) (fun ω => cM * A ω) hAs (hAi.const_mul cM)
      (Filter.Eventually.of_forall fun ω => by
        rw [abs_mul, abs_of_nonneg (hA01 ω).1]
        calc A ω * |s ω| ≤ A ω * cM := mul_le_mul_of_nonneg_left (hsb ω) (hA01 ω).1
          _ = cM * A ω := mul_comm _ _)
    filter_upwards [this, hMp] with ω h1 h2
    rw [h2] at h1; exact h1
  have heb : ∀ᵐ ω ∂P, |e ω| ≤ cM := condExp_abs_le (m := mX) (P := P) hcpos.le hsb
  have hM'c : M' - cM = (|delta - 1| + 1) * cM / ε := by rw [hM'def]; ring
  have hK0 : (|delta - 1| + 1) * cM ≤ (M' - cM) * ε := by
    rw [hM'c, div_mul_cancel₀ _ hε.ne']
  have hWb : ∀ᵐ ω ∂P, |W ω| ≤ M' * Dn ω := by
    filter_upwards [hDge, hab, heb, hp01] with ω hd ha he hp
    have ha1 : |a ω| ≤ cM := by nlinarith [hp.2, hcpos]
    have h1 : |W ω| ≤ (|delta - 1| + 1) * cM := by
      rw [hWω]
      calc |(delta - 1) * a ω + e ω| ≤ |(delta - 1) * a ω| + |e ω| := abs_add_le _ _
        _ = |delta - 1| * |a ω| + |e ω| := by rw [abs_mul]
        _ ≤ |delta - 1| * cM + cM :=
            add_le_add (mul_le_mul_of_nonneg_left ha1 (abs_nonneg _)) he
        _ = (|delta - 1| + 1) * cM := by ring
    have hMc : 0 ≤ M' - cM := by rw [hM'c]; positivity
    calc |W ω| ≤ (M' - cM) * ε := h1.trans hK0
      _ ≤ (M' - cM) * Dn ω := mul_le_mul_of_nonneg_left hd hMc
      _ ≤ M' * Dn ω := by nlinarith [mul_nonneg hcpos.le (hε.le.trans hd)]
  have hb : ∀ᵐ ω ∂P, ε ≤ Dn ω ∧ |U ω| ≤ H ω ∧ |Vv ω| ≤ M' * H ω ∧
      |W ω| ≤ M' * Dn ω ∧ |s ω| ≤ M' := by
    filter_upwards [hDge, hUb, hVb, hWb] with ω h1 h2 h3 h4
    exact ⟨h1, h2, h3, h4, (hsb ω).trans hcM'⟩
  have hder := hasDerivAt_integral_weighted_ratio P U Vv Dn W s H
    (by rw [hU]; exact ((mm _).const_mul delta).add (mm _))
    (by rw [hVv]; exact ((mm _).const_mul delta).add (mm _))
    (by rw [hDn]; exact (((mm _).const_mul delta).add aestronglyMeasurable_const).sub (mm _))
    (by rw [hW]; exact ((mm _).const_mul (delta - 1)).add (mm _))
    hsm hHi hε hM'pos hb
  have hEv : (fun t => psiFun mX (AutoEIF.PsiDeriv.affinePath P s t) A Y delta)
      =ᶠ[nhds 0] fun t => ∫ ω, (1 + t * s ω) * ((U ω + t * Vv ω) / (Dn ω + t * W ω)) ∂P := by
    filter_upwards [Metric.ball_mem_nhds (0 : ℝ) (by positivity : 0 < 1 / (2 * M'))] with t ht
    have ht' : |t| < 1 / (2 * M') := by simpa [Real.dist_eq] using ht
    have ht1 : |t| < 1 / cM :=
      lt_of_lt_of_le ht' (one_div_le_one_div_of_le hcpos (by linarith))
    have hle : |t| * M' ≤ 1 / 2 := by
      have := (lt_div_iff₀ (by positivity : 0 < 2 * M')).1 ht'
      nlinarith
    have hDW : ∀ᵐ ω ∂P, 0 < Dn ω + t * W ω := by
      filter_upwards [hDge, hWb] with ω hd hw
      have hDn0 : 0 < Dn ω := hε.trans_le hd
      have h1 : -|t * W ω| ≤ t * W ω := neg_abs_le _
      rw [abs_mul] at h1
      have h2 : |t| * |W ω| ≤ |t| * (M' * Dn ω) := mul_le_mul_of_nonneg_left hw (abs_nonneg t)
      have h3 : (|t| * M') * Dn ω ≤ (1 / 2) * Dn ω := mul_le_mul_of_nonneg_right hle hDn0.le
      nlinarith
    exact hPsi' t ht1 hDW
  have hdone := hder.congr_of_eventuallyEq hEv
  have tower : ∀ (w f : Ω → ℝ), StronglyMeasurable[mX] w → Integrable f P →
      Integrable (fun ω => w ω * f ω) P →
      Integrable (fun ω => w ω * (P[f | mX]) ω) P ∧
        ∫ ω, w ω * f ω ∂P = ∫ ω, w ω * (P[f | mX]) ω ∂P := by
    intro w f hw hf hwf
    have hc : P[fun ω => w ω * f ω | mX] =ᵐ[P] fun ω => w ω * (P[f | mX]) ω :=
      condExp_mul_of_stronglyMeasurable_left hw hwf hf
    refine ⟨integrable_condExp.congr hc, ?_⟩
    calc ∫ ω, w ω * f ω ∂P = ∫ ω, (P[fun ω => w ω * f ω | mX]) ω ∂P :=
          (integral_condExp hm).symm
      _ = _ := integral_congr_ae hc
  obtain ⟨Bd, hBd⟩ : ∃ Bd : (Ω → ℝ) → Prop, ∀ c, Bd c ↔
      (StronglyMeasurable[mX] c ∧ ∃ C, ∀ ω, |c ω| ≤ C) := ⟨_, fun _ => Iff.rfl⟩
  have Bd_add : ∀ c d : Ω → ℝ, Bd c → Bd d → Bd (fun ω => c ω + d ω) := by
    intro c d hc hd
    rw [hBd] at *
    obtain ⟨hc, C, hC⟩ := hc
    obtain ⟨hd, D, hD⟩ := hd
    exact ⟨hc.add hd, C + D, fun ω => (abs_add_le _ _).trans (add_le_add (hC ω) (hD ω))⟩
  have Bd_sub : ∀ c d : Ω → ℝ, Bd c → Bd d → Bd (fun ω => c ω - d ω) := by
    intro c d hc hd
    rw [hBd] at *
    obtain ⟨hc, C, hC⟩ := hc
    obtain ⟨hd, D, hD⟩ := hd
    exact ⟨hc.sub hd, C + D, fun ω => (abs_sub _ _).trans (add_le_add (hC ω) (hD ω))⟩
  have Bd_neg : ∀ c : Ω → ℝ, Bd c → Bd (fun ω => -c ω) := by
    intro c hc
    rw [hBd] at *
    obtain ⟨hc, C, hC⟩ := hc
    exact ⟨hc.neg, C, fun ω => by rw [abs_neg]; exact hC ω⟩
  have Bd_mul : ∀ c d : Ω → ℝ, Bd c → Bd d → Bd (fun ω => c ω * d ω) := by
    intro c d hc hd
    rw [hBd] at *
    obtain ⟨hc, C, hC⟩ := hc
    obtain ⟨hd, D, hD⟩ := hd
    refine ⟨hc.mul hd, C * D, fun ω => ?_⟩
    rw [abs_mul]
    exact mul_le_mul (hC ω) (hD ω) (abs_nonneg _) ((abs_nonneg _).trans (hC ω))
  have Bd_const : ∀ r : ℝ, Bd (fun _ => r) := by
    intro r
    rw [hBd]
    exact ⟨stronglyMeasurable_const, |r|, fun _ => le_rfl⟩
  have Bd_pg : Bd pg := by
    rw [hBd]
    exact ⟨h.pi_meas, 1, fun ω => by
      rw [abs_of_nonneg (h.pi_unit ω).1]; exact (h.pi_unit ω).2⟩
  have hDd : ∀ ω, ε ≤ delta * pg ω + 1 - pg ω := by
    intro ω
    have := h.pi_unit ω
    nlinarith [mul_nonneg this.1 (sub_nonneg.2 hεδ), mul_nonneg (sub_nonneg.2 this.2) (sub_nonneg.2 hε1)]
  obtain ⟨x, hx⟩ : ∃ x : Ω → ℝ, x = fun ω => (delta * pg ω + 1 - pg ω)⁻¹ := ⟨_, rfl⟩
  have hxω : ∀ ω, x ω = (delta * pg ω + 1 - pg ω)⁻¹ := fun ω => by rw [hx]
  have Bd_x : Bd x := by
    rw [hBd]
    refine ⟨?_, ε⁻¹, fun ω => ?_⟩
    · rw [hx]
      exact ((((stronglyMeasurable_const.mul h.pi_meas).add stronglyMeasurable_const
        |>.sub h.pi_meas).measurable).inv).stronglyMeasurable
    · rw [hxω, abs_of_pos (inv_pos.2 (hε.trans_le (hDd ω)))]
      exact inv_anti₀ hε (hDd ω)
  have hDdpos : ∀ ω, 0 < delta * pg ω + 1 - pg ω := fun ω => hε.trans_le (hDd ω)
  obtain ⟨ca, hca⟩ : ∃ ca : Ω → ℝ, ca = fun ω => -(delta * x ω) + delta * (x ω * x ω) := ⟨_, rfl⟩
  obtain ⟨cb, hcb⟩ : ∃ cb : Ω → ℝ, cb = fun ω => -(delta * (x ω * x ω)) + x ω := ⟨_, rfl⟩
  obtain ⟨cc, hcc⟩ : ∃ cc : Ω → ℝ, cc = fun ω =>
      -(delta * (x ω * x ω) * pg ω) + (delta * x ω) * pg ω := ⟨_, rfl⟩
  obtain ⟨cd, hcd⟩ : ∃ cd : Ω → ℝ, cd = fun ω =>
      delta * (x ω * x ω) * pg ω + x ω * (1 - pg ω) - x ω := ⟨_, rfl⟩
  obtain ⟨cz, hcz⟩ : ∃ cz : Ω → ℝ, cz = fun ω => delta * x ω := ⟨_, rfl⟩
  have Bd_cz : Bd cz := by rw [hcz]; exact Bd_mul _ _ (Bd_const delta) Bd_x
  have Bd_xx : Bd (fun ω => x ω * x ω) := Bd_mul _ _ Bd_x Bd_x
  have Bd_ca : Bd ca := by
    rw [hca]
    exact Bd_add _ _ (Bd_neg _ (Bd_mul _ _ (Bd_const delta) Bd_x))
      (Bd_mul _ _ (Bd_const delta) Bd_xx)
  have Bd_cb : Bd cb := by
    rw [hcb]
    exact Bd_add _ _ (Bd_neg _ (Bd_mul _ _ (Bd_const delta) Bd_xx)) Bd_x
  have Bd_cc : Bd cc := by
    rw [hcc]
    exact Bd_add _ _ (Bd_neg _ (Bd_mul _ _ (Bd_mul _ _ (Bd_const delta) Bd_xx) Bd_pg))
      (Bd_mul _ _ (Bd_mul _ _ (Bd_const delta) Bd_x) Bd_pg)
  have Bd_cd : Bd cd := by
    rw [hcd]
    exact Bd_sub _ _ (Bd_add _ _ (Bd_mul _ _ (Bd_mul _ _ (Bd_const delta) Bd_xx) Bd_pg)
      (Bd_mul _ _ Bd_x (Bd_sub _ _ (Bd_const 1) Bd_pg))) Bd_x
  have BdI : ∀ (c g : Ω → ℝ), Bd c → Integrable g P → Integrable (fun ω => c ω * g ω) P := by
    intro c g hc hg
    rw [hBd] at hc
    obtain ⟨hcm, C, hC⟩ := hc
    exact hg.bdd_mul (hcm.mono hm).aestronglyMeasurable
      (Filter.Eventually.of_forall fun ω => by simpa [Real.norm_eq_abs] using hC ω)
  have hm1i : Integrable m1 P := h.mu1_L2.integrable (by norm_num)
  have hm0i : Integrable m0 P := h.mu0_L2.integrable (by norm_num)
  have hcm : ∀ c : Ω → ℝ, Bd c → StronglyMeasurable[mX] c := fun c hc => ((hBd c).1 hc).1
  obtain ⟨wA, hwA⟩ : ∃ wA : Ω → ℝ, wA = fun ω => ca ω * m1 ω + cb ω * m0 ω := ⟨_, rfl⟩
  obtain ⟨wS, hwS⟩ : ∃ wS : Ω → ℝ, wS = fun ω => cc ω * m1 ω + cd ω * m0 ω := ⟨_, rfl⟩
  have hwAm : StronglyMeasurable[mX] wA := by
    rw [hwA]; exact ((hcm _ Bd_ca).mul h.mu1_meas).add ((hcm _ Bd_cb).mul h.mu0_meas)
  have hwSm : StronglyMeasurable[mX] wS := by
    rw [hwS]; exact ((hcm _ Bd_cc).mul h.mu1_meas).add ((hcm _ Bd_cd).mul h.mu0_meas)
  have hwAi : Integrable wA P := by
    rw [hwA]; exact (BdI _ _ Bd_ca hm1i).add (BdI _ _ Bd_cb hm0i)
  have hwSi : Integrable wS P := by
    rw [hwS]; exact (BdI _ _ Bd_cc hm1i).add (BdI _ _ Bd_cd hm0i)
  have hAsn : ∀ᵐ ω ∂P, ‖A ω * s ω‖ ≤ cM :=
    Filter.Eventually.of_forall fun ω => by
      rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg (hA01 ω).1]
      calc A ω * |s ω| ≤ 1 * cM :=
          mul_le_mul (hA01 ω).2 (hsb ω) (abs_nonneg _) zero_le_one
        _ = cM := one_mul _
  have T1 := tower cz (fun ω => A ω * Y ω * s ω) (hcm _ Bd_cz) hZ1s (BdI _ _ Bd_cz hZ1s)
  have T2 := tower x (fun ω => (1 - A ω) * Y ω * s ω) (hcm _ Bd_x) hZ0s (BdI _ _ Bd_x hZ0s)
  have T3 := tower wA (fun ω => A ω * s ω) hwAm hAs (hwAi.mul_bdd hAs.aestronglyMeasurable hAsn)
  have T4 := tower wS s hwSm hintegrable (hwSi.mul_bdd hsm hsnorm)
  have hRs : ∀ ω, AutoEIF.IncrementalPropensity.hRepr delta pg A Y m1 m0 ω * s ω =
      cz ω * (A ω * Y ω * s ω) + x ω * ((1 - A ω) * Y ω * s ω)
        + wA ω * (A ω * s ω) + wS ω * s ω := by
    intro ω
    simp only [AutoEIF.IncrementalPropensity.hRepr, AutoEIF.IncrementalPropensity.arm1,
      AutoEIF.IncrementalPropensity.arm0, AutoEIF.IncrementalPropensity.chain,
      AutoEIF.IncrementalPropensity.plug, AutoEIF.IncrementalPropensity.w1,
      AutoEIF.IncrementalPropensity.w0, AutoEIF.IncrementalPropensity.w2,
      AutoEIF.IncrementalPropensity.Dd, hwA, hwS, hca, hcb, hcc, hcd, hcz, hxω]
    ring
  have T1' : Integrable (fun ω => cz ω * b1 ω) P ∧
      ∫ ω, cz ω * (A ω * Y ω * s ω) ∂P = ∫ ω, cz ω * b1 ω ∂P := T1
  have T2' : Integrable (fun ω => x ω * b0 ω) P ∧
      ∫ ω, x ω * ((1 - A ω) * Y ω * s ω) ∂P = ∫ ω, x ω * b0 ω ∂P := T2
  have T3' : Integrable (fun ω => wA ω * a ω) P ∧
      ∫ ω, wA ω * (A ω * s ω) ∂P = ∫ ω, wA ω * a ω ∂P := T3
  have T4' : Integrable (fun ω => wS ω * e ω) P ∧
      ∫ ω, wS ω * s ω ∂P = ∫ ω, wS ω * e ω ∂P := T4
  have hint1 : Integrable (fun ω => cz ω * (A ω * Y ω * s ω)) P := BdI _ _ Bd_cz hZ1s
  have hint2 : Integrable (fun ω => x ω * ((1 - A ω) * Y ω * s ω)) P := BdI _ _ Bd_x hZ0s
  have hint3 : Integrable (fun ω => wA ω * (A ω * s ω)) P :=
    hwAi.mul_bdd hAs.aestronglyMeasurable hAsn
  have hint4 : Integrable (fun ω => wS ω * s ω) P := hwSi.mul_bdd hsm hsnorm
  have hL : ∫ ω, AutoEIF.IncrementalPropensity.hRepr delta pg A Y m1 m0 ω * s ω ∂P
      = ∫ ω, (cz ω * b1 ω + x ω * b0 ω + wA ω * a ω + wS ω * e ω) ∂P := by
    calc ∫ ω, AutoEIF.IncrementalPropensity.hRepr delta pg A Y m1 m0 ω * s ω ∂P
        = ∫ ω, (cz ω * (A ω * Y ω * s ω) + x ω * ((1 - A ω) * Y ω * s ω)
            + wA ω * (A ω * s ω) + wS ω * s ω) ∂P :=
          integral_congr_ae (Filter.Eventually.of_forall hRs)
      _ = ∫ ω, cz ω * (A ω * Y ω * s ω) ∂P + ∫ ω, x ω * ((1 - A ω) * Y ω * s ω) ∂P
            + ∫ ω, wA ω * (A ω * s ω) ∂P + ∫ ω, wS ω * s ω ∂P := by
          have hi12 : Integrable (fun ω => cz ω * (A ω * Y ω * s ω)
              + x ω * ((1 - A ω) * Y ω * s ω)) P := hint1.add hint2
          have hi123 : Integrable (fun ω => cz ω * (A ω * Y ω * s ω)
              + x ω * ((1 - A ω) * Y ω * s ω) + wA ω * (A ω * s ω)) P := hi12.add hint3
          rw [integral_add hi123 hint4, integral_add hi12 hint3, integral_add hint1 hint2]
      _ = ∫ ω, cz ω * b1 ω ∂P + ∫ ω, x ω * b0 ω ∂P
            + ∫ ω, wA ω * a ω ∂P + ∫ ω, wS ω * e ω ∂P := by
          rw [T1'.2, T2'.2, T3'.2, T4'.2]
      _ = _ := by
          have hj12 : Integrable (fun ω => cz ω * b1 ω + x ω * b0 ω) P := T1'.1.add T2'.1
          have hj123 : Integrable (fun ω => cz ω * b1 ω + x ω * b0 ω + wA ω * a ω) P :=
            hj12.add T3'.1
          rw [integral_add hj123 T4'.1, integral_add hj12 T3'.1, integral_add T1'.1 T2'.1]
  have hVm : StronglyMeasurable[mX] Vv := by
    rw [hVv]; exact (stronglyMeasurable_condExp.const_mul delta).add stronglyMeasurable_condExp
  have hUm : StronglyMeasurable[mX] U := by
    rw [hU]; exact (stronglyMeasurable_condExp.const_mul delta).add stronglyMeasurable_condExp
  have hDm : StronglyMeasurable[mX] Dn := by
    rw [hDn]
    exact ((stronglyMeasurable_const.mul stronglyMeasurable_condExp).add
      stronglyMeasurable_const).sub stronglyMeasurable_condExp
  have hWm : StronglyMeasurable[mX] W := by
    rw [hW]
    exact (stronglyMeasurable_condExp.const_mul (delta - 1)).add stronglyMeasurable_condExp
  have hdiv : ∀ x y D : ℝ, |x| ≤ y → ε ≤ D → |x / D| ≤ y / ε := by
    intro x y D hx hD
    have hD0 : 0 < D := hε.trans_le hD
    rw [abs_div, abs_of_pos hD0]
    calc |x| / D ≤ y / D := div_le_div_of_nonneg_right hx hD0.le
      _ ≤ y / ε := div_le_div_of_nonneg_left ((abs_nonneg x).trans hx) hε hD
  have hUDm : StronglyMeasurable[mX] (fun ω => U ω / Dn ω) := hUm.div hDm
  have hUDi : Integrable (fun ω => U ω / Dn ω) P := by
    refine (hHi.div_const ε).mono' (hUDm.mono hm).aestronglyMeasurable ?_
    filter_upwards [hDge, hUb] with ω hd hu
    rw [Real.norm_eq_abs]
    exact hdiv _ _ _ hu hd
  have T5 := tower (fun ω => U ω / Dn ω) s hUDm hintegrable (hUDi.mul_bdd hsm hsnorm)
  have T5' : Integrable (fun ω => (U ω / Dn ω) * e ω) P ∧
      ∫ ω, (U ω / Dn ω) * s ω ∂P = ∫ ω, (U ω / Dn ω) * e ω ∂P := T5
  obtain ⟨Rm, hRm⟩ : ∃ Rm : Ω → ℝ, Rm = fun ω => Vv ω / Dn ω - U ω * W ω / (Dn ω) ^ 2 :=
    ⟨_, rfl⟩
  have hRmi : Integrable Rm P := by
    refine (hHi.const_mul (2 * M' / ε)).mono' ?_ ?_
    · rw [hRm]
      exact (((hVm.div hDm).sub ((hUm.mul hWm).div (hDm.pow 2))).mono hm).aestronglyMeasurable
    · filter_upwards [hDge, hUb, hVb, hWb] with ω hd hu hv hw
      have hD0 : 0 < Dn ω := hε.trans_le hd
      have h1 : |Vv ω / Dn ω| ≤ M' * H ω / ε := hdiv _ _ _ hv hd
      have h2 : |U ω / Dn ω| ≤ H ω / ε := hdiv _ _ _ hu hd
      have h3 : |W ω / Dn ω| ≤ M' := by
        rw [abs_div, abs_of_pos hD0, div_le_iff₀ hD0]; exact hw
      have h4 : |U ω * W ω / Dn ω ^ 2| ≤ M' * H ω / ε := by
        have : U ω * W ω / Dn ω ^ 2 = (U ω / Dn ω) * (W ω / Dn ω) := by ring
        rw [this, abs_mul]
        calc |U ω / Dn ω| * |W ω / Dn ω| ≤ (H ω / ε) * M' :=
            mul_le_mul h2 h3 (abs_nonneg _) ((abs_nonneg _).trans h2)
          _ = M' * H ω / ε := by ring
      rw [Real.norm_eq_abs, hRm]
      calc |Vv ω / Dn ω - U ω * W ω / Dn ω ^ 2|
          ≤ |Vv ω / Dn ω| + |U ω * W ω / Dn ω ^ 2| := abs_sub _ _
        _ ≤ M' * H ω / ε + M' * H ω / ε := add_le_add h1 h4
        _ = 2 * M' / ε * H ω := by ring
  have hval : ∫ ω, AutoEIF.IncrementalPropensity.hRepr delta pg A Y m1 m0 ω * s ω ∂P
      = ∫ ω, s ω * U ω / Dn ω + Vv ω / Dn ω - U ω * W ω / (Dn ω) ^ 2 ∂P := by
    rw [hL]
    have hsplit : ∫ ω, s ω * U ω / Dn ω + Vv ω / Dn ω - U ω * W ω / (Dn ω) ^ 2 ∂P
        = ∫ ω, (U ω / Dn ω) * s ω ∂P + ∫ ω, Rm ω ∂P := by
      rw [← integral_add (hUDi.mul_bdd hsm hsnorm) hRmi]
      refine integral_congr_ae (Filter.Eventually.of_forall fun ω => ?_)
      simp only [hRm]
      ring
    rw [hsplit, T5'.2, ← integral_add T5'.1 hRmi]
    refine integral_congr_ae ?_
    filter_upwards [hn1_eq, hn0_eq, hp_eq] with ω h1 h2 h3
    have hD0 : delta * pg ω + 1 - pg ω ≠ 0 := (hDdpos ω).ne'
    simp only [hRm, hUω, hVvω, hDnω, hWω, h1, h2, h3, hwA, hwS, hca, hcb, hcc, hcd, hcz, hxω]
    field_simp
    ring
  rw [hval]
  exact hdone
  -- END PROOF (nothing from this line to the end of the file may change)

/-- **AutoEIF certificate, joined form.** Clause 1 is the default certificate,
unchanged: the candidate is the efficient influence function of `dψ = ⟨hRepr, ·⟩`
on the full nonparametric tangent space. Clause 2 is `target_derivative`: that
same `dψ` is the derivative of the declared Ψ (`psiFun`) along every bounded
affine path. Assembled from the two with no further obligation. -/
theorem autoeif_certificate_joined (mXA mX : MeasurableSpace Ω) [m₀ : MeasurableSpace Ω] (P : Measure Ω) [IsProbabilityMeasure P] (X A Y : Ω → ℝ) (pi mu1 mu0 : ℝ → ℝ) (delta : ℝ)
    (h : AutoEIF.IncrementalPropensity.IPSILaw P mXA mX delta (fun ω => pi (X ω)) A Y (fun ω => mu1 (X ω)) (fun ω => mu0 (X ω))) :
    Pathwise.IsEfficientInfluenceFunction P (⊤ : Submodule ℝ ↥(L2ZeroMean P))
      (deriv P X A Y pi mu1 mu0 delta (hRepr_memLp mXA mX P X A Y pi mu1 mu0 delta h) (⊤ : Submodule ℝ ↥(L2ZeroMean P)))
      (candidate mXA mX P X A Y pi mu1 mu0 delta h).toL2ZeroMean
    ∧ ∀ (g : ↥(⊤ : Submodule ℝ ↥(L2ZeroMean P))) (s : Ω → ℝ)
      (hrep : (((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P) : Ω → ℝ) =ᵐ[P] s)
      (cM : ℝ) (hpositive : 0 < cM) (hbound : ∀ ω, |s ω| ≤ cM)
      (hmeas : Measurable s) (hintegrable : Integrable s P)
      (hzero : ∫ ω, s ω ∂P = 0),
      AutoEIF.PsiDeriv.affinePath P s 0 = P ∧ 0 < 1 / cM ∧
      (∀ t : ℝ, |t| < 1 / cM →
        IsProbabilityMeasure (AutoEIF.PsiDeriv.affinePath P s t) ∧
        Measure.AbsolutelyContinuous (AutoEIF.PsiDeriv.affinePath P s t) P) ∧
      HasDerivAt (fun t => psiFun mX (AutoEIF.PsiDeriv.affinePath P s t) A Y delta)
        (deriv P X A Y pi mu1 mu0 delta (hRepr_memLp mXA mX P X A Y pi mu1 mu0 delta h) (⊤ : Submodule ℝ ↥(L2ZeroMean P)) g) 0 :=
  ⟨autoeif_certificate mXA mX P X A Y pi mu1 mu0 delta h, target_derivative mXA mX P X A Y pi mu1 mu0 delta h⟩

#print axioms autoeif_certificate_joined

end AutoEIF.Generated

/-! ## Type witness for the joined theorem

Elaborated OUTSIDE the `AutoEIF.Generated` namespace body, like the default
certificate's own witness: it elaborates only if `autoeif_certificate_joined`
has exactly this type. -/
theorem AutoEIF.Generated.autoeif_certificate_joined_binds_declared_statement :
    ∀ {Ω : Type*} (mXA mX : MeasurableSpace Ω) [m₀ : MeasurableSpace Ω] (P : Measure Ω) [IsProbabilityMeasure P] (X A Y : Ω → ℝ) (pi mu1 mu0 : ℝ → ℝ) (delta : ℝ)
    (h : AutoEIF.IncrementalPropensity.IPSILaw P mXA mX delta (fun ω => pi (X ω)) A Y (fun ω => mu1 (X ω)) (fun ω => mu0 (X ω))),
  Pathwise.IsEfficientInfluenceFunction
    P (⊤ : Submodule ℝ ↥(L2ZeroMean P))
    (deriv P X A Y pi mu1 mu0 delta (hRepr_memLp mXA mX P X A Y pi mu1 mu0 delta h) (⊤ : Submodule ℝ ↥(L2ZeroMean P)))
    (candidate mXA mX P X A Y pi mu1 mu0 delta h).toL2ZeroMean ∧
  ∀ (g : ↥(⊤ : Submodule ℝ ↥(L2ZeroMean P))) (s : Ω → ℝ)
    (hrep : (((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P) : Ω → ℝ) =ᵐ[P] s)
    (cM : ℝ) (hpositive : 0 < cM) (hbound : ∀ ω, |s ω| ≤ cM)
    (hmeas : Measurable s) (hintegrable : Integrable s P)
    (hzero : ∫ ω, s ω ∂P = 0),
    AutoEIF.PsiDeriv.affinePath P s 0 = P ∧ 0 < 1 / cM ∧
    (∀ t : ℝ, |t| < 1 / cM →
      IsProbabilityMeasure (AutoEIF.PsiDeriv.affinePath P s t) ∧
      Measure.AbsolutelyContinuous (AutoEIF.PsiDeriv.affinePath P s t) P) ∧
    HasDerivAt
      (fun t => AutoEIF.Generated.psiFun mX (AutoEIF.PsiDeriv.affinePath P s t) A Y delta)
      (deriv P X A Y pi mu1 mu0 delta (hRepr_memLp mXA mX P X A Y pi mu1 mu0 delta h) (⊤ : Submodule ℝ ↥(L2ZeroMean P)) g) 0 :=
  @AutoEIF.Generated.autoeif_certificate_joined

#print axioms AutoEIF.Generated.autoeif_certificate_joined_binds_declared_statement
-- ===== BEGIN BOUNDED-SCORE BRIDGE (system-generated; not part of the statement template) =====
namespace AutoEIF.Generated

/-- **The bridged headline (system-generated).** From the joined theorem above, by
`AutoEIF.BoundedScorePath.isEIF_relative_to_boundedScorePaths` (`lean/proofs/BoundedScorePath.lean`):
the declared Ψ is pathwise differentiable at `P` RELATIVE TO THE BOUNDED-SCORE AFFINE PATHS
`dP_t = (1 + t g) dP` (StatLean's `NondominatedPathwiseDifferentiableAt` on `boundedScoreCone P`,
van der Vaart 25.3 with the submodels of Example 25.16), the scores of that class are dense in
`L²₀(P)`, and the candidate is the efficient influence function of that pathwise derivative.
No proof content of its own; not about other paths with the same score, unbounded-score paths or
general QMD paths. -/
theorem autoeif_certificate_bounded_score {Ω : Type*} (mXA mX : MeasurableSpace Ω) [m₀ : MeasurableSpace Ω] (P : Measure Ω) [IsProbabilityMeasure P] (X A Y : Ω → ℝ) (pi mu1 mu0 : ℝ → ℝ) (delta : ℝ)
    (h : AutoEIF.IncrementalPropensity.IPSILaw P mXA mX delta (fun ω => pi (X ω)) A Y (fun ω => mu1 (X ω)) (fun ω => mu0 (X ω))) :
    Nonempty (AsymptoticStatistics.Core.NondominatedPathwise.NondominatedPathwiseDifferentiableAt P (AutoEIF.BoundedScorePath.boundedScoreCone P)
      (fun Q => psiFun mX Q A Y delta)) ∧
    AsymptoticStatistics.Core.NondominatedTangent.tangentSpace (AutoEIF.BoundedScorePath.boundedScoreCone P) = ⊤ ∧
    ∀ (hpd : AsymptoticStatistics.Core.NondominatedPathwise.NondominatedPathwiseDifferentiableAt P (AutoEIF.BoundedScorePath.boundedScoreCone P)
      (fun Q => psiFun mX Q A Y delta)),
      Pathwise.IsEfficientInfluenceFunction P (AsymptoticStatistics.Core.NondominatedTangent.tangentSpace (AutoEIF.BoundedScorePath.boundedScoreCone P))
        hpd.derivative (candidate mXA mX P X A Y pi mu1 mu0 delta h).toL2ZeroMean ∧
      ∀ (v : ↥(AsymptoticStatistics.Core.NondominatedTangent.tangentSpace (AutoEIF.BoundedScorePath.boundedScoreCone P))),
        hpd.derivative v = (deriv P X A Y pi mu1 mu0 delta (hRepr_memLp mXA mX P X A Y pi mu1 mu0 delta h) (⊤ : Submodule ℝ ↥(L2ZeroMean P))) ⟨(v : ↥(L2ZeroMean P)), Submodule.mem_top⟩ := by
  have hj := autoeif_certificate_joined mXA mX P X A Y pi mu1 mu0 delta h
  exact AutoEIF.BoundedScorePath.isEIF_relative_to_boundedScorePaths P
    (fun Q => psiFun mX Q A Y delta) ((deriv P X A Y pi mu1 mu0 delta (hRepr_memLp mXA mX P X A Y pi mu1 mu0 delta h) (⊤ : Submodule ℝ ↥(L2ZeroMean P)))) ((candidate mXA mX P X A Y pi mu1 mu0 delta h).toL2ZeroMean) hj.1
    (fun g s hrep cM hpositive hbound hmeas hintegrable hzero =>
      (hj.2 g s hrep cM hpositive hbound hmeas hintegrable hzero).2.2.2)

#print axioms autoeif_certificate_bounded_score

end AutoEIF.Generated

/-- Type witness of the bridged headline (elaborated by the audit OUTSIDE the file as well). -/
theorem AutoEIF.Generated.autoeif_certificate_bounded_score_binds_declared_statement :
    ∀ {Ω : Type*} (mXA mX : MeasurableSpace Ω) [m₀ : MeasurableSpace Ω] (P : Measure Ω) [IsProbabilityMeasure P] (X A Y : Ω → ℝ) (pi mu1 mu0 : ℝ → ℝ) (delta : ℝ)
    (h : AutoEIF.IncrementalPropensity.IPSILaw P mXA mX delta (fun ω => pi (X ω)) A Y (fun ω => mu1 (X ω)) (fun ω => mu0 (X ω))),
    Nonempty (AsymptoticStatistics.Core.NondominatedPathwise.NondominatedPathwiseDifferentiableAt P (AutoEIF.BoundedScorePath.boundedScoreCone P)
      (fun Q => AutoEIF.Generated.psiFun mX Q A Y delta)) ∧
    AsymptoticStatistics.Core.NondominatedTangent.tangentSpace (AutoEIF.BoundedScorePath.boundedScoreCone P) = ⊤ ∧
    ∀ (hpd : AsymptoticStatistics.Core.NondominatedPathwise.NondominatedPathwiseDifferentiableAt P (AutoEIF.BoundedScorePath.boundedScoreCone P)
      (fun Q => AutoEIF.Generated.psiFun mX Q A Y delta)),
      Pathwise.IsEfficientInfluenceFunction P (AsymptoticStatistics.Core.NondominatedTangent.tangentSpace (AutoEIF.BoundedScorePath.boundedScoreCone P))
        hpd.derivative (candidate mXA mX P X A Y pi mu1 mu0 delta h).toL2ZeroMean ∧
      ∀ (v : ↥(AsymptoticStatistics.Core.NondominatedTangent.tangentSpace (AutoEIF.BoundedScorePath.boundedScoreCone P))),
        hpd.derivative v = (deriv P X A Y pi mu1 mu0 delta (hRepr_memLp mXA mX P X A Y pi mu1 mu0 delta h) (⊤ : Submodule ℝ ↥(L2ZeroMean P))) ⟨(v : ↥(L2ZeroMean P)), Submodule.mem_top⟩ :=
  @AutoEIF.Generated.autoeif_certificate_bounded_score

#print axioms AutoEIF.Generated.autoeif_certificate_bounded_score_binds_declared_statement
-- ===== END BOUNDED-SCORE BRIDGE =====
