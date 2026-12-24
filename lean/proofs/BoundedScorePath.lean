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
import StatLean.AsymptoticStatistics.Core.EIF
import StatLean.AsymptoticStatistics.Core.MassMethod
import StatLean.AsymptoticStatistics.Core.NondominatedPathwise
import Mathlib.Analysis.Calculus.Deriv.Slope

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

#print axioms boundedScoreCone
#print axioms tangentSpace_boundedScoreCone
#print axioms exists_bounded_representative
#print axioms integrable_mul_bounded
#print axioms affine_coordinateDensity_ne_zero
#print axioms tendsto_quotient_selectedPath
#print axioms pathwiseDifferentiableAt
#print axioms derivative_unique
#print axioms isEIF_relative_to_boundedScorePaths
#print axioms isEIF_of_pathwiseDifferentiableAt

end AutoEIF.BoundedScorePath
