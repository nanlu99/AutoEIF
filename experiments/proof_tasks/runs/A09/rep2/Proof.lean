/-
  FROZEN STATEMENT FILE -- target-derivative proof task, kind `quantile_threshold`.

  Estimand      : Ψ(P) = q_P = F_P⁻¹(1/3) = inf {y : F_P(y) ≥ 1/3}
                  (typed spec: the root of E_P[U(O, q)] = 0 with U(O, q) = 1{Y <= q} − 1/3)
  Model         : nonparametric model on observation (Y); T = L²₀(P) (full; locally nonparametric model)
  Default route : scalar_estimating_equation_threshold
                  (certificate AutoEIFCertificate_02a211cd8714.lean, inlined verbatim below)
  StatLean rev  : 0e16c01ad98bfc76110491598c334ce8aec273ee

  Canonical candidate (IR S-expression):
    (* (+ (* (const -3/1) (step (+ (* (const -1/1) (obs Y)) (param q)))) (const 1/1)) (^ (density Y (param q)) -1) (const 1/3))

  Candidate hash (SHA-256): 02a211cd87143b917d83a5620ba43b67c69b6c0521692013d22d7c7f12a6bbc6

  WHAT THIS FILE IS.  The default certificate proves that the candidate is the
  efficient influence function of the functional s ↦ ⟪hRepr, s⟫ on T = ⊤.  It does
  not prove that this functional is the pathwise derivative of Ψ.  This file adds
  Ψ as a function of the measure (`psiFun`), the FROZEN statement of the missing
  half (`target_derivative`, the only `sorry`), and the joined theorem
  (`joined_certificate`), assembled from the two halves with no further `sorry`.

  RULE.  Everything up to and including the statement of `target_derivative`
  (through its `:= by`) is frozen, and so is everything after its proof.  A
  prover replaces the single `sorry` by a tactic proof and changes nothing else;
  `autoeif proof-task check` compares the frozen text byte for byte.
-/
import StatLean.AsymptoticStatistics.Core.EIF
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Calculus.Deriv.Add
-- The whole of Mathlib is made available to the prover, because the prover may
-- not add imports (they would precede the frozen statement).
import Mathlib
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

open MeasureTheory
open AsymptoticStatistics.Core
open AsymptoticStatistics.Core.Hilbert
open scoped ENNReal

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
open scoped InnerProductSpace

namespace AutoEIF.Generated

variable {Ω : Type*} [MeasurableSpace Ω]

/-- The score `U(t, ω)`, rendered from the SPECIFICATION's canonical terms. -/
noncomputable def scoreU (Y : Ω → ℝ) (t : ℝ) (ω : Ω) : ℝ :=
  ((1 : ℝ) * (if (0 : ℝ) ≤ t - Y ω then (1 : ℝ) else (0 : ℝ)) + ((-1 : ℝ) / (3 : ℝ)))

/-- The compiled derivative's representer `h = −U(θ, ·)/A`. Built from the
score; it never mentions the candidate. -/
noncomputable def hRepr (P : Measure Ω) [IsProbabilityMeasure P]
    (Y : Ω → ℝ) (q A : ℝ) : Ω → ℝ :=
  fun ω => -(scoreU Y q ω) / A

/-- Under `hA`, the CDF of `Y` has slope `A / c1` at `q`. -/
theorem cdf_hasDerivAt (P : Measure Ω) [IsProbabilityMeasure P]
    (Y : Ω → ℝ) (q A : ℝ) (hY : Measurable Y)
    (hA : HasDerivAt (fun t => ∫ ω, scoreU Y t ω ∂P) A q) :
    HasDerivAt (fun ξ => ∫ ω₀, (if (0 : ℝ) ≤ ξ - Y ω₀ then (1 : ℝ) else (0 : ℝ)) ∂P) (A / (1 : ℝ)) q := by
  have hint : ∀ ξ : ℝ, Integrable (fun ω₀ => (if (0 : ℝ) ≤ ξ - Y ω₀ then (1 : ℝ) else (0 : ℝ))) P := by
    intro ξ
    have hm : Measurable (fun ω₀ => (if (0 : ℝ) ≤ ξ - Y ω₀ then (1 : ℝ) else (0 : ℝ))) :=
      Measurable.ite (measurableSet_le measurable_const (measurable_const.sub hY))
        measurable_const measurable_const
    exact (memLp_top_of_bound hm.aestronglyMeasurable 1
      (Filter.Eventually.of_forall (fun ω₀ => by split_ifs <;> simp))).integrable le_top
  have hG : ∀ ξ : ℝ, ∫ ω, scoreU Y ξ ω ∂P
      = (1 : ℝ) * (∫ ω₀, (if (0 : ℝ) ≤ ξ - Y ω₀ then (1 : ℝ) else (0 : ℝ)) ∂P) + ((-1 : ℝ) / (3 : ℝ)) := by
    intro ξ
    simp only [scoreU]
    rw [integral_add ((hint ξ).const_mul _) (integrable_const _), integral_const_mul]
    simp
  have hfun : (fun ξ => ∫ ω₀, (if (0 : ℝ) ≤ ξ - Y ω₀ then (1 : ℝ) else (0 : ℝ)) ∂P) = fun ξ => ((1 : ℝ))⁻¹ * ((∫ ω, scoreU Y ξ ω ∂P) - ((-1 : ℝ) / (3 : ℝ))) := by
    funext ξ
    rw [hG ξ]
    first | ring1 | (field_simp; done) | (field_simp; ring1)
  rw [hfun]
  have h := (hA.sub_const ((-1 : ℝ) / (3 : ℝ))).const_mul (((1 : ℝ))⁻¹)
  convert h using 1
  first | ring1 | (field_simp; done) | (field_simp; ring1)

theorem cdf_slope (P : Measure Ω) [IsProbabilityMeasure P]
    (Y : Ω → ℝ) (q A : ℝ) (hY : Measurable Y)
    (hA : HasDerivAt (fun t => ∫ ω, scoreU Y t ω ∂P) A q) :
    _root_.deriv (fun ξ => ∫ ω₀, (if (0 : ℝ) ≤ ξ - Y ω₀ then (1 : ℝ) else (0 : ℝ)) ∂P) q = A / (1 : ℝ) :=
  (cdf_hasDerivAt P Y q A hY hA).deriv

/-- The candidate, rendered from the IR with its density spelled as the CDF's
slope, IS `h`. Proved, with the slope supplied by `hA`. -/
theorem candidate_raw_eq (P : Measure Ω) [IsProbabilityMeasure P]
    (Y : Ω → ℝ) (q A : ℝ) (hY : Measurable Y)
    (hA : HasDerivAt (fun t => ∫ ω, scoreU Y t ω ∂P) A q) (hA0 : A ≠ 0) :
    (fun ω => ((((-3 : ℝ) * (if (0 : ℝ) ≤ (((-1 : ℝ) * (Y ω)) + (q)) then (1 : ℝ) else (0 : ℝ))) + (1 : ℝ)) * ((_root_.deriv (fun ξ => ∫ ω₀, (if (0 : ℝ) ≤ ξ - Y ω₀ then (1 : ℝ) else (0 : ℝ)) ∂P) (q)))⁻¹ * ((1 : ℝ) / (3 : ℝ)))) = hRepr P Y q A := by
  have hd := cdf_slope P Y q A hY hA
  funext ω
  simp only [hRepr, scoreU]
  first | rw [hd] | simp only [hd]
  split_ifs <;> first | (exfalso; linarith) | ring1 | (field_simp; ring1)

/-- The AutoEIF candidate, rendered verbatim from the canonical IR. -/
noncomputable def candidate (P : Measure Ω) [IsProbabilityMeasure P]
    (Y : Ω → ℝ) (q A : ℝ) (hY : Measurable Y)
    (hroot : ∫ ω, scoreU Y q ω ∂P = 0)
    (hA : HasDerivAt (fun t => ∫ ω, scoreU Y t ω ∂P) A q) (hA0 : A ≠ 0)
    (hh : MemLp (hRepr P Y q A) 2 P) : CandidateIF P where
  raw := fun ω => ((((-3 : ℝ) * (if (0 : ℝ) ≤ (((-1 : ℝ) * (Y ω)) + (q)) then (1 : ℝ) else (0 : ℝ))) + (1 : ℝ)) * ((_root_.deriv (fun ξ => ∫ ω₀, (if (0 : ℝ) ≤ ξ - Y ω₀ then (1 : ℝ) else (0 : ℝ)) ∂P) (q)))⁻¹ * ((1 : ℝ) / (3 : ℝ)))
  memLp2 := by
    rw [candidate_raw_eq P Y q A hY hA hA0]
    exact hh
  mean_zero := by
    rw [candidate_raw_eq P Y q A hY hA hA0]
    show ∫ ω, -(scoreU Y q ω) / A ∂P = 0
    rw [integral_div, integral_neg, hroot]
    simp

theorem candidate_coe (P : Measure Ω) [IsProbabilityMeasure P]
    (Y : Ω → ℝ) (q A : ℝ) (hY : Measurable Y)
    (hroot : ∫ ω, scoreU Y q ω ∂P = 0)
    (hA : HasDerivAt (fun t => ∫ ω, scoreU Y t ω ∂P) A q) (hA0 : A ≠ 0)
    (hh : MemLp (hRepr P Y q A) 2 P) :
    ((candidate P Y q A hY hroot hA hA0 hh).toL2ZeroMean : Lp ℝ 2 P) = hh.toLp (hRepr P Y q A) := by
  have h : ((candidate P Y q A hY hroot hA hA0 hh).toL2ZeroMean : Lp ℝ 2 P)
      = (candidate P Y q A hY hroot hA hA0 hh).memLp2.toLp (candidate P Y q A hY hroot hA hA0 hh).raw := rfl
  rw [h]
  apply Lp.ext
  have h1 := (candidate P Y q A hY hroot hA hA0 hh).memLp2.coeFn_toLp
  have h2 := hh.coeFn_toLp
  filter_upwards [h1, h2] with ω e1 e2
  rw [e1, e2]
  exact congrFun (candidate_raw_eq P Y q A hY hA hA0) ω

/-- The compiled derivative `dθ(s) = −L(s)/A = ⟪h, s⟫`, as a continuous linear
functional on the tangent space. -/
noncomputable def deriv (P : Measure Ω) [IsProbabilityMeasure P]
    (Y : Ω → ℝ) (q A : ℝ) (hh : MemLp (hRepr P Y q A) 2 P)
    (T : Submodule ℝ ↥(L2ZeroMean P)) : ↥T →L[ℝ] ℝ :=
  (innerSL ℝ (hh.toLp (hRepr P Y q A))).comp
    ((L2ZeroMean P).subtypeL.comp T.subtypeL)

/-- **AutoEIF certificate.** Relative to the compiled derivative `−L/A`. -/
theorem autoeif_certificate (P : Measure Ω) [IsProbabilityMeasure P]
    (Y : Ω → ℝ) (q A : ℝ) (hY : Measurable Y)
    (hroot : ∫ ω, scoreU Y q ω ∂P = 0)
    (hA : HasDerivAt (fun t => ∫ ω, scoreU Y t ω ∂P) A q) (hA0 : A ≠ 0)
    (hh : MemLp (hRepr P Y q A) 2 P) :
    Pathwise.IsEfficientInfluenceFunction
      P (⊤ : Submodule ℝ ↥(L2ZeroMean P))
      (deriv P Y q A hh (⊤ : Submodule ℝ ↥(L2ZeroMean P)))
      (candidate P Y q A hY hroot hA hA0 hh).toL2ZeroMean := by
  refine EIF.candidate_isEIF_of_full_tangent rfl ?_
  intro g
  have hcoe := candidate_coe P Y q A hY hroot hA hA0 hh
  show inner ℝ ((candidate P Y q A hY hroot hA hA0 hh).toL2ZeroMean) ((g : ↥(L2ZeroMean P))) = _
  rw [show (inner ℝ ((candidate P Y q A hY hroot hA hA0 hh).toL2ZeroMean) ((g : ↥(L2ZeroMean P))) : ℝ)
        = inner ℝ (((candidate P Y q A hY hroot hA hA0 hh).toL2ZeroMean : Lp ℝ 2 P))
            (((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P)) from rfl]
  rw [hcoe]
  simp only [deriv, ContinuousLinearMap.coe_comp', Function.comp_apply,
    Submodule.coe_subtypeL', Submodule.coe_subtype, innerSL_apply_apply]

#print axioms autoeif_certificate

/-! ## Ψ itself, as a function of the measure

Everything from here to the end of the namespace extends the default
certificate above, which is inlined unchanged. -/

/-- **Ψ as a function of the MEASURE**: the declared estimand, the
generalized inverse of the distribution function of `Y` at level `1/3`,

    Ψ(Q) = F_Q⁻¹(1/3) = inf {y : F_Q(y) ≥ 1/3},     F_Q(y) = Q{Y ≤ y}.

It is NOT "a root of the estimating equation selected near `q`": no base point,
no bracket and no uniqueness assumption enters the definition, so `psiFun` of a
perturbed law is a property of that law alone.  (`Q.real B = (Q B).toReal`.) -/
noncomputable def psiFun (Q : Measure Ω) (Y : Ω → ℝ) : ℝ :=
  sInf {y : ℝ | ((1 : ℝ) / (3 : ℝ)) ≤ Q.real {ω | Y ω ≤ y}}

/-- For a probability measure the declared estimating function integrates to
`F_Q(θ) − 1/3`.  This is what ties the hypotheses `hroot`, `hA` of the default
certificate (stated through `scoreU`) to the distribution function in `psiFun`:
`hroot` says `F_P(q) = 1/3` and `hA` says `F_P` has slope `A` at `q`. -/
theorem integral_scoreU_eq_cdf (Q : Measure Ω) [IsProbabilityMeasure Q]
    (Y : Ω → ℝ) (hY : Measurable Y) (θ : ℝ) :
    ∫ ω, scoreU Y θ ω ∂Q = Q.real {ω | Y ω ≤ θ} - (1 : ℝ) / (3 : ℝ) := by
  have hset : MeasurableSet {ω | Y ω ≤ θ} := measurableSet_le hY measurable_const
  have hform : (fun ω => scoreU Y θ ω)
      = fun ω => Set.indicator {ω | Y ω ≤ θ} (fun _ => (1 : ℝ)) ω + ((-1 : ℝ) / (3 : ℝ)) := by
    funext ω
    by_cases h : Y ω ≤ θ
    · have h' : (0 : ℝ) ≤ θ - Y ω := by linarith
      simp [scoreU, Set.indicator, h, h']
    · have h' : ¬ (0 : ℝ) ≤ θ - Y ω := by intro h0; exact h (by linarith)
      simp [scoreU, Set.indicator, h, h']
  rw [hform, integral_add ((integrable_const (1 : ℝ)).indicator hset) (integrable_const _),
    integral_indicator_const _ hset]
  simp
  ring

/-- **`psiFun` is the generalized root of the declared estimating equation.**
For a probability measure, `psiFun Q Y = inf {θ : E_Q[U(θ, ·)] ≥ 0}` with `U` the
specification's score `scoreU`.  This is the form a generator renders from the
typed specification alone; it coincides with the definition of `psiFun`. -/
theorem psiFun_eq_sInf_score (Q : Measure Ω) [IsProbabilityMeasure Q]
    (Y : Ω → ℝ) (hY : Measurable Y) :
    psiFun Q Y = sInf {θ : ℝ | 0 ≤ ∫ ω, scoreU Y θ ω ∂Q} := by
  unfold psiFun
  congr 1
  ext θ
  simp only [Set.mem_setOf_eq]
  rw [integral_scoreU_eq_cdf Q Y hY θ]
  constructor <;> intro h <;> linarith

#print axioms integral_scoreU_eq_cdf
#print axioms psiFun_eq_sInf_score

/-- The derivative `dψ` evaluated at a tangent direction, as an integral against
`hRepr`.

`s` is a pointwise representative of the tangent vector `g`: the affine path is
built from an honest function while `g` is an a.e. class, and this is the only
place the two are tied. -/
theorem deriv_apply_eq_integral (P : Measure Ω) [IsProbabilityMeasure P]
    (Y : Ω → ℝ) (q A : ℝ) (hh : MemLp (hRepr P Y q A) 2 P)
    (g : ↥(⊤ : Submodule ℝ ↥(L2ZeroMean P))) {s : Ω → ℝ}
    (hrep : (((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P) : Ω → ℝ) =ᵐ[P] s) :
    deriv P Y q A hh (⊤ : Submodule ℝ ↥(L2ZeroMean P)) g = ∫ ω, hRepr P Y q A ω * s ω ∂P := by
  simp only [deriv, ContinuousLinearMap.coe_comp', Function.comp_apply,
    Submodule.coe_subtypeL', Submodule.coe_subtype, innerSL_apply_apply]
  exact AutoEIF.PsiDeriv.inner_toLp_eq_integral hh _ hrep

#print axioms deriv_apply_eq_integral

/-! ## The frozen statement: the functional of the default certificate IS the
derivative of Ψ along bounded affine paths -/

-- A generous elaboration budget for the prover's proof (default 200000).  It is
-- part of the frozen text because the prover may not write before the statement.
set_option maxHeartbeats 4000000 in
/-- **Target derivative (FROZEN STATEMENT; the proof is the prover's).**

Under exactly the hypotheses of the default certificate -- `F_P(q) = 1/3`
(`hroot`), `F_P` differentiable at `q` with slope `A` (`hA`), `A ≠ 0` (`hA0`):

1. `q` IS the target: `Ψ(P) = q`;
2. for every tangent vector `g` and every bounded, measurable, mean-zero
   representative `s` of it, the path `dP_t = (1 + t·s) dP` passes through `P`,
   is a probability measure dominated by `P` for `|t| < 1/cM`, and
   `t ↦ Ψ(P_t)` -- the generalized inverse of the PERTURBED law, not a selected
   root -- has derivative `dψ(g) = ⟪hRepr, g⟫ = −E_P[s·(1{Y ≤ q} − 1/3)]/A` at
   `t = 0` (two-sided). -/
theorem target_derivative (P : Measure Ω) [IsProbabilityMeasure P]
    (Y : Ω → ℝ) (q A : ℝ) (hY : Measurable Y)
    (hroot : ∫ ω, scoreU Y q ω ∂P = 0)
    (hA : HasDerivAt (fun t => ∫ ω, scoreU Y t ω ∂P) A q) (hA0 : A ≠ 0)
    (hh : MemLp (hRepr P Y q A) 2 P) :
    psiFun P Y = q
    ∧ ∀ (g : ↥(⊤ : Submodule ℝ ↥(L2ZeroMean P))) (s : Ω → ℝ)
      (hrep : (((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P) : Ω → ℝ) =ᵐ[P] s) (cM : ℝ) (hcMpos : 0 < cM)
      (hcbdd : ∀ ω, |s ω| ≤ cM) (hcmeas : Measurable s)
      (hcsint : Integrable s P) (hcszero : ∫ ω, s ω ∂P = 0),
      AutoEIF.PsiDeriv.affinePath P s 0 = P ∧ 0 < 1 / cM ∧
      (∀ t : ℝ, |t| < 1 / cM →
        IsProbabilityMeasure (AutoEIF.PsiDeriv.affinePath P s t) ∧
        Measure.AbsolutelyContinuous (AutoEIF.PsiDeriv.affinePath P s t) P) ∧
      HasDerivAt (fun t => psiFun (AutoEIF.PsiDeriv.affinePath P s t) Y)
        (deriv P Y q A hh (⊤ : Submodule ℝ ↥(L2ZeroMean P)) g) 0 := by
  have core : ∀ (q A cM : ℝ) (F G : ℝ → ℝ), 0 < A → 0 < cM → HasDerivAt F A q → F q = 1/3 →
      (∀ y, |G y - G q| ≤ cM * |F y - F q|) →
      ∀ ε > 0, ∃ η > 0, ∀ t : ℝ, 0 < |t| → |t| < η →
        1/3 ≤ F (q + (-G q / A) * t + ε*|t|) + t * G (q + (-G q/A)*t + ε*|t|) ∧
        F (q + (-G q / A) * t - ε*|t|) + t * G (q + (-G q/A)*t - ε*|t|) < 1/3 := by
    intro q A cM F G hA hcM hF hq hG ε hε
    set c := -G q / A with hc
    have hAc : A * c = - G q := by rw [hc]; field_simp
    set K := |c| + ε with hK
    have hKpos : 0 < K := by have := abs_nonneg c; rw [hK]; linarith
    set κ := min 1 (A*ε/(4*K)) with hκ
    have hκpos : 0 < κ := lt_min one_pos (by positivity)
    have hκ1 : κ ≤ 1 := min_le_left _ _
    have hκK : κ * K ≤ A*ε/4 := by
      have : κ ≤ A*ε/(4*K) := min_le_right _ _
      calc κ * K ≤ A*ε/(4*K) * K := by gcongr
        _ = A*ε/4 := by field_simp
    have hlo := (hasDerivAt_iff_isLittleO.1 hF).def hκpos
    obtain ⟨ρ, hρ, hρF⟩ := Metric.eventually_nhds_iff.1 hlo
    set η := min (ρ/K) (A*ε/(4*cM*(1+A)*K)) with hη
    have hηpos : 0 < η := lt_min (by positivity) (by positivity)
    refine ⟨η, hηpos, ?_⟩
    intro t ht0 htη
    have ht1 : |t| < ρ / K := lt_of_lt_of_le htη (min_le_left _ _)
    have ht2 : |t| ≤ A*ε/(4*cM*(1+A)*K) := (lt_of_lt_of_le htη (min_le_right _ _)).le
    have ht2' : |t| * (cM * (1+A) * K) ≤ A*ε/4 := by
      have h4 : 0 < cM * (1+A) * K := by positivity
      calc |t| * (cM * (1+A) * K) ≤ A*ε/(4*cM*(1+A)*K) * (cM * (1+A) * K) := by gcongr
        _ = A*ε/4 := by field_simp
    have key : ∀ δ : ℝ, |δ| ≤ K * |t| →
        |F (q+δ) + t * G (q+δ) - 1/3 - (A*δ + t * G q)| ≤ A*ε/2 * |t| := by
      intro δ hδ
      have hδρ : |δ| < ρ := by
        have : K * |t| < ρ := by
          have := (lt_div_iff₀ hKpos).1 ht1
          linarith
        linarith
      have hd := hρF (y := q + δ) (by rw [Real.dist_eq]; simpa using hδρ)
      simp only [Real.norm_eq_abs, smul_eq_mul, add_sub_cancel_left] at hd
      have hd' : |F (q+δ) - 1/3 - A*δ| ≤ κ * |δ| := by
        rw [← hq]; convert hd using 2; ring
      have hGb := hG (q+δ)
      rw [hq] at hGb
      have hFb : |F (q+δ) - 1/3| ≤ (1+A) * |δ| := by
        have h1 : F (q+δ) - 1/3 = (F (q+δ) - 1/3 - A*δ) + A*δ := by ring
        rw [h1]
        calc |(F (q+δ) - 1/3 - A*δ) + A*δ| ≤ |F (q+δ) - 1/3 - A*δ| + |A*δ| := abs_add_le _ _
          _ ≤ κ*|δ| + A*|δ| := by rw [abs_mul, abs_of_pos hA]; linarith
          _ ≤ (1+A)*|δ| := by nlinarith [abs_nonneg δ]
      have hGb2 : |G (q+δ) - G q| ≤ cM*((1+A)*|δ|) :=
        hGb.trans (by gcongr)
      have hE : F (q+δ) + t * G (q+δ) - 1/3 - (A*δ + t * G q)
          = (F (q+δ) - 1/3 - A*δ) + t * (G (q+δ) - G q) := by ring
      rw [hE]
      have h3 : |t * (G (q+δ) - G q)| ≤ |t| * (cM*((1+A)*(K*|t|))) := by
        rw [abs_mul]
        gcongr
        calc |G (q+δ) - G q| ≤ cM*((1+A)*|δ|) := hGb2
          _ ≤ cM*((1+A)*(K*|t|)) := by gcongr
      have h5 : κ * |δ| ≤ A*ε/4 * |t| := by
        calc κ * |δ| ≤ κ * (K*|t|) := by gcongr
          _ = (κ*K) * |t| := by ring
          _ ≤ A*ε/4 * |t| := by gcongr
      have h6 : |t| * (cM*((1+A)*(K*|t|))) ≤ A*ε/4*|t| := by
        calc |t| * (cM*((1+A)*(K*|t|))) = (|t| * (cM * (1+A) * K)) * |t| := by ring
          _ ≤ A*ε/4*|t| := by gcongr
      calc |(F (q+δ) - 1/3 - A*δ) + t * (G (q+δ) - G q)|
          ≤ |F (q+δ) - 1/3 - A*δ| + |t * (G (q+δ) - G q)| := abs_add_le _ _
        _ ≤ A*ε/2*|t| := by nlinarith
    have hδ1 : |(c*t + ε*|t|)| ≤ K*|t| := by
      calc |(c*t + ε*|t|)| ≤ |c*t| + |(ε*|t|)| := abs_add_le _ _
        _ = |c| * |t| + ε*|t| := by rw [abs_mul, abs_mul, abs_of_pos hε, abs_abs]
        _ = K*|t| := by rw [hK]; ring
    have hδ2 : |(c*t - ε*|t|)| ≤ K*|t| := by
      calc |(c*t - ε*|t|)| ≤ |c*t| + |(ε*|t|)| := abs_sub _ _
        _ = |c| * |t| + ε*|t| := by rw [abs_mul, abs_mul, abs_of_pos hε, abs_abs]
        _ = K*|t| := by rw [hK]; ring
    have k1 := key _ hδ1
    have k2 := key _ hδ2
    have htp : 0 < |t| := ht0
    have e1 : A*(c*t + ε*|t|) + t * G q = A*ε*|t| := by
      have : A*(c*t) = -(t*G q) := by rw [← mul_assoc, hAc]; ring
      linarith
    have e2 : A*(c*t - ε*|t|) + t * G q = -(A*ε*|t|) := by
      have : A*(c*t) = -(t*G q) := by rw [← mul_assoc, hAc]; ring
      linarith
    have p : 0 < A*ε*|t| := by positivity
    constructor
    · have := (abs_le.1 k1).1
      have e : q + c*t + ε*|t| = q + (c*t + ε*|t|) := by ring
      rw [e]; linarith
    · have := (abs_le.1 k2).2
      have e : q + c*t - ε*|t| = q + (c*t - ε*|t|) := by ring
      rw [e]; linarith
  classical
  set F : ℝ → ℝ := fun y => P.real {ω | Y ω ≤ y} with hFdef
  have hFA : HasDerivAt F A q := by
    have h : (fun t => ∫ ω, scoreU Y t ω ∂P) = fun t => F t - 1/3 := by
      funext t; exact integral_scoreU_eq_cdf P Y hY t
    rw [h] at hA
    simpa using hA.add_const ((1:ℝ)/3)
  have hFq : F q = 1/3 := by
    have := integral_scoreU_eq_cdf P Y hY q
    rw [hroot] at this
    simp only [hFdef]; linarith
  have hFmono : Monotone F := by
    intro a b hab
    exact measureReal_mono (fun ω h => le_trans h hab) (measure_ne_top _ _)
  have hApos : 0 < A := by
    rcases lt_or_gt_of_ne hA0 with h | h
    · exfalso
      have hlo := (hasDerivAt_iff_isLittleO.1 hFA).def (show 0 < -A/2 by linarith)
      obtain ⟨ρ, hρ, hρF⟩ := Metric.eventually_nhds_iff.1 hlo
      have h1 := hρF (y := q + ρ/2) (by rw [Real.dist_eq]; simp only [add_sub_cancel_left]; rw [abs_of_pos (by linarith)]; linarith)
      simp only [Real.norm_eq_abs, smul_eq_mul, add_sub_cancel_left] at h1
      have hmono := hFmono (show q ≤ q + ρ/2 by linarith)
      rw [abs_of_pos (by linarith : 0 < ρ/2)] at h1
      have h2 := (abs_le.1 h1).2
      nlinarith
    · exact h
  have hFlt : ∀ y, y < q → F y < 1/3 := by
    have hlo := (hasDerivAt_iff_isLittleO.1 hFA).def (show 0 < A/2 by linarith)
    obtain ⟨ρ, hρ, hρF⟩ := Metric.eventually_nhds_iff.1 hlo
    intro y hy
    have hy2 : max y (q - ρ/2) < q := max_lt hy (by linarith)
    have h1 := hρF (y := max y (q - ρ/2)) (by
      rw [Real.dist_eq, abs_lt]
      constructor
      · have := le_max_right y (q - ρ/2); linarith
      · linarith)
    simp only [Real.norm_eq_abs, smul_eq_mul] at h1
    have e1 : |max y (q - ρ/2) - q| = q - max y (q - ρ/2) := by
      rw [abs_of_neg (by linarith)]; ring
    rw [e1] at h1
    have h2 := (abs_le.1 h1).2
    have h3 := hFmono (le_max_left y (q - ρ/2))
    nlinarith
  have hΨgen : ∀ H : ℝ → ℝ, 1/3 ≤ H q → (∀ y, y < q → H y < 1/3) →
      sInf {y : ℝ | 1/3 ≤ H y} = q := by
    intro H h1 h2
    apply IsLeast.csInf_eq
    refine ⟨h1, ?_⟩
    intro y hy
    by_contra hlt
    exact absurd (h2 y (not_le.1 hlt)) (not_lt.2 hy)
  have hpsi : psiFun P Y = q := by
    unfold psiFun
    exact hΨgen F hFq.ge hFlt
  refine ⟨hpsi, ?_⟩
  intro g s hrep cM hcMpos hcbdd hcmeas hcsint hcszero
  refine ⟨AutoEIF.PsiDeriv.affinePath_zero P s, by positivity, ?_, ?_⟩
  · intro t ht
    exact ⟨AutoEIF.PsiDeriv.affinePath_isProbabilityMeasure hcmeas hcsint hcszero hcMpos hcbdd ht,
      withDensity_absolutelyContinuous _ _⟩
  set G : ℝ → ℝ := fun y => ∫ ω, Set.indicator {ω | Y ω ≤ y} s ω ∂P with hGdef
  have hmeasS : ∀ y, MeasurableSet {ω | Y ω ≤ y} := fun y => measurableSet_le hY measurable_const
  -- the CDF of the perturbed law
  have hFt : ∀ t : ℝ, |t| < 1 / cM → ∀ y,
      (AutoEIF.PsiDeriv.affinePath P s t).real {ω | Y ω ≤ y} = F y + t * G y := by
    intro t ht y
    have hpos : ∀ ω, 0 ≤ 1 + t * s ω := fun ω => (AutoEIF.PsiDeriv.affine_density_pos hcMpos hcbdd ht ω).le
    have hint : Integrable (fun ω => 1 + t * s ω) P :=
      (integrable_const 1).add (hcsint.const_mul t)
    have e1 : (AutoEIF.PsiDeriv.affinePath P s t) {ω | Y ω ≤ y}
        = ENNReal.ofReal (∫ ω in {ω | Y ω ≤ y}, (1 + t * s ω) ∂P) := by
      unfold AutoEIF.PsiDeriv.affinePath
      rw [withDensity_apply _ (hmeasS y)]
      rw [ofReal_integral_eq_lintegral_ofReal hint.integrableOn
        (Filter.Eventually.of_forall hpos)]
    have e2 : ∫ ω in {ω | Y ω ≤ y}, (1 + t * s ω) ∂P = F y + t * G y := by
      rw [integral_add (integrable_const 1).integrableOn (hcsint.const_mul t).integrableOn,
        integral_const_mul]
      simp only [hFdef, hGdef, setIntegral_const, smul_eq_mul, mul_one]
      rw [integral_indicator (hmeasS y)]
    have e3 : 0 ≤ ∫ ω in {ω | Y ω ≤ y}, (1 + t * s ω) ∂P :=
      setIntegral_nonneg (hmeasS y) (fun ω _ => hpos ω)
    rw [measureReal_def, e1, ENNReal.toReal_ofReal e3, e2]
  have hprob : ∀ t : ℝ, |t| < 1 / cM → IsProbabilityMeasure (AutoEIF.PsiDeriv.affinePath P s t) :=
    fun t ht => AutoEIF.PsiDeriv.affinePath_isProbabilityMeasure hcmeas hcsint hcszero hcMpos hcbdd ht
  have hmonoT : ∀ t : ℝ, |t| < 1 / cM → Monotone (fun y => F y + t * G y) := by
    intro t ht a b hab
    haveI := hprob t ht
    have h1 := hFt t ht a
    have h2 := hFt t ht b
    have h3 := measureReal_mono (μ := AutoEIF.PsiDeriv.affinePath P s t)
      (show {ω | Y ω ≤ a} ⊆ {ω | Y ω ≤ b} from fun ω h => le_trans h hab) (measure_ne_top _ _)
    simp only
    linarith
  -- G is Lipschitz w.r.t. F
  have hGint : ∀ y, Integrable (Set.indicator {ω | Y ω ≤ y} s) P :=
    fun y => hcsint.indicator (hmeasS y)
  have hGlip1 : ∀ a b : ℝ, a ≤ b → |G b - G a| ≤ cM * (F b - F a) := by
    intro a b hab
    have hI1 : Integrable (fun ω => Set.indicator {ω | Y ω ≤ b} (fun _ => (1:ℝ)) ω
        - Set.indicator {ω | Y ω ≤ a} (fun _ => (1:ℝ)) ω) P :=
      ((integrable_const (1:ℝ)).indicator (hmeasS b)).sub ((integrable_const (1:ℝ)).indicator (hmeasS a))
    have hsub : G b - G a = ∫ ω, (Set.indicator {ω | Y ω ≤ b} s ω - Set.indicator {ω | Y ω ≤ a} s ω) ∂P := by
      simp only [hGdef]; rw [integral_sub (hGint b) (hGint a)]
    have hFsub : F b - F a = ∫ ω, (Set.indicator {ω | Y ω ≤ b} (fun _ => (1:ℝ)) ω
        - Set.indicator {ω | Y ω ≤ a} (fun _ => (1:ℝ)) ω) ∂P := by
      rw [integral_sub ((integrable_const (1:ℝ)).indicator (hmeasS b)) ((integrable_const (1:ℝ)).indicator (hmeasS a)),
        integral_indicator_const _ (hmeasS b), integral_indicator_const _ (hmeasS a)]
      simp [hFdef]
    rw [hsub, hFsub, ← integral_const_mul]
    refine le_trans (le_of_eq (Real.norm_eq_abs _).symm) ((norm_integral_le_integral_norm _).trans ?_)
    refine integral_mono_of_nonneg (Filter.Eventually.of_forall (fun ω => norm_nonneg _)) ?_ ?_
    · exact (hI1.const_mul cM)
    · refine Filter.Eventually.of_forall (fun ω => ?_)
      have hb := hcbdd ω
      by_cases h1 : Y ω ≤ a
      · have h2 : Y ω ≤ b := le_trans h1 hab
        simp [Set.indicator, h1, h2]
      · by_cases h2 : Y ω ≤ b
        · simp [Set.indicator, h1, h2]; exact hb
        · simp [Set.indicator, h1, h2]
  have hGlip : ∀ y, |G y - G q| ≤ cM * |F y - F q| := by
    intro y
    rcases le_total y q with h | h
    · have h1 := hGlip1 y q h
      have hF1 : |F y - F q| = F q - F y := by
        rw [abs_of_nonpos (by linarith [hFmono h])]; ring
      rw [hF1, abs_sub_comm]
      exact h1
    · have h1 := hGlip1 q y h
      have hF1 : |F y - F q| = F y - F q := abs_of_nonneg (by linarith [hFmono h])
      rw [hF1]
      exact h1
  -- the derivative value
  have hval : deriv P Y q A hh (⊤ : Submodule ℝ ↥(L2ZeroMean P)) g = -G q / A := by
    rw [deriv_apply_eq_integral P Y q A hh g hrep]
    have hform : (fun ω => hRepr P Y q A ω * s ω)
        = fun ω => (-1/A) * Set.indicator {ω | Y ω ≤ q} s ω + (1/(3*A)) * s ω := by
      funext ω
      by_cases h : Y ω ≤ q
      · have h' : (0 : ℝ) ≤ q - Y ω := by linarith
        simp only [hRepr, scoreU, Set.indicator, Set.mem_setOf_eq, h, h', if_true]
        field_simp
        ring
      · have h' : ¬ (0 : ℝ) ≤ q - Y ω := by intro h0; exact h (by linarith)
        simp only [hRepr, scoreU, Set.indicator, Set.mem_setOf_eq, h, h', if_false]
        field_simp
        ring
    rw [hform, integral_add ((hGint q).const_mul _) (hcsint.const_mul _), integral_const_mul,
      integral_const_mul, hcszero]
    simp only [hGdef]
    ring
  rw [hval]
  -- the quantile of the perturbed law, as an infimum
  have hΨt : ∀ t : ℝ, |t| < 1 / cM →
      psiFun (AutoEIF.PsiDeriv.affinePath P s t) Y = sInf {y : ℝ | 1/3 ≤ F y + t * G y} := by
    intro t ht
    unfold psiFun
    congr 1
    ext y
    simp only [Set.mem_setOf_eq]
    rw [hFt t ht y]
  have hΨ0 : psiFun (AutoEIF.PsiDeriv.affinePath P s 0) Y = q := by
    rw [AutoEIF.PsiDeriv.affinePath_zero]; exact hpsi
  rw [hasDerivAt_iff_isLittleO, Asymptotics.isLittleO_iff]
  intro ε hε
  obtain ⟨η, hη, hcore⟩ := core q A cM F G hApos hcMpos hFA hFq hGlip ε hε
  rw [Metric.eventually_nhds_iff]
  refine ⟨min η (1 / cM), lt_min hη (by positivity), ?_⟩
  intro t ht
  rw [Real.dist_eq, sub_zero] at ht
  have htη : |t| < η := lt_of_lt_of_le ht (min_le_left _ _)
  have htc : |t| < 1 / cM := lt_of_lt_of_le ht (min_le_right _ _)
  simp only [Real.norm_eq_abs, smul_eq_mul, sub_zero]
  rw [hΨ0]
  rcases eq_or_ne t 0 with h0 | h0
  · subst h0
    simp [hΨ0]
  have htp : 0 < |t| := abs_pos.2 h0
  obtain ⟨hup, hlo⟩ := hcore t htp htη
  rw [hΨt t htc]
  set S := {y : ℝ | 1/3 ≤ F y + t * G y} with hS
  have hmem : q + (-G q / A) * t + ε * |t| ∈ S := hup
  have hlb : ∀ y ∈ S, q + (-G q / A) * t - ε * |t| ≤ y := by
    intro y hy
    by_contra hlt
    have := hmonoT t htc (le_of_lt (not_le.1 hlt))
    have h2 : F y + t * G y < 1/3 := lt_of_le_of_lt this hlo
    exact absurd hy (not_le.2 h2)
  have hbdd : BddBelow S := ⟨_, hlb⟩
  have hu : sInf S ≤ q + (-G q / A) * t + ε * |t| := csInf_le hbdd hmem
  have hl : q + (-G q / A) * t - ε * |t| ≤ sInf S := le_csInf ⟨_, hmem⟩ hlb
  rw [abs_le]
  constructor <;> nlinarith


#print axioms target_derivative

/-- **AutoEIF joined certificate.**  Three clauses under the hypotheses of the
default certificate, and the last two are what make the first a statement about
the DECLARED estimand:

1. the candidate is the efficient influence function of `dψ = ⟪hRepr, ·⟫` on the
   full nonparametric tangent space (the default certificate, unchanged);
2. the parameter value `q` named by the hypotheses is `Ψ(P)`;
3. along every bounded affine path whose score `s` represents a tangent vector
   `g`, the derivative of Ψ -- defined in Lean from the specification, above --
   is exactly `dψ g`.

Assembled from `autoeif_certificate` and `target_derivative`; no proof content
of its own. -/
theorem joined_certificate (P : Measure Ω) [IsProbabilityMeasure P]
    (Y : Ω → ℝ) (q A : ℝ) (hY : Measurable Y)
    (hroot : ∫ ω, scoreU Y q ω ∂P = 0)
    (hA : HasDerivAt (fun t => ∫ ω, scoreU Y t ω ∂P) A q) (hA0 : A ≠ 0)
    (hh : MemLp (hRepr P Y q A) 2 P) :
    Pathwise.IsEfficientInfluenceFunction
      P (⊤ : Submodule ℝ ↥(L2ZeroMean P))
      (deriv P Y q A hh (⊤ : Submodule ℝ ↥(L2ZeroMean P)))
      (candidate P Y q A hY hroot hA hA0 hh).toL2ZeroMean
    ∧ psiFun P Y = q
    ∧ ∀ (g : ↥(⊤ : Submodule ℝ ↥(L2ZeroMean P))) (s : Ω → ℝ)
      (hrep : (((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P) : Ω → ℝ) =ᵐ[P] s) (cM : ℝ) (hcMpos : 0 < cM)
      (hcbdd : ∀ ω, |s ω| ≤ cM) (hcmeas : Measurable s)
      (hcsint : Integrable s P) (hcszero : ∫ ω, s ω ∂P = 0),
      AutoEIF.PsiDeriv.affinePath P s 0 = P ∧ 0 < 1 / cM ∧
      (∀ t : ℝ, |t| < 1 / cM →
        IsProbabilityMeasure (AutoEIF.PsiDeriv.affinePath P s t) ∧
        Measure.AbsolutelyContinuous (AutoEIF.PsiDeriv.affinePath P s t) P) ∧
      HasDerivAt (fun t => psiFun (AutoEIF.PsiDeriv.affinePath P s t) Y)
        (deriv P Y q A hh (⊤ : Submodule ℝ ↥(L2ZeroMean P)) g) 0 :=
  ⟨autoeif_certificate P Y q A hY hroot hA hA0 hh,
   target_derivative P Y q A hY hroot hA hA0 hh⟩

#print axioms joined_certificate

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
    ∀ {Ω : Type*} [MeasurableSpace Ω] (P : Measure Ω) [IsProbabilityMeasure P] (Y : Ω → ℝ) (q A : ℝ) (hY : Measurable Y)
    (hroot : ∫ ω, scoreU Y q ω ∂P = 0)
    (hA : HasDerivAt (fun t => ∫ ω, scoreU Y t ω ∂P) A q) (hA0 : A ≠ 0)
    (hh : MemLp (hRepr P Y q A) 2 P),
  Pathwise.IsEfficientInfluenceFunction
    P (⊤ : Submodule ℝ ↥(L2ZeroMean P))
    (deriv P Y q A hh (⊤ : Submodule ℝ ↥(L2ZeroMean P)))
    (candidate P Y q A hY hroot hA hA0 hh).toL2ZeroMean :=
  @AutoEIF.Generated.autoeif_certificate

#print axioms AutoEIF.Generated.autoeif_certificate_binds_declared_statement

/-! ## Type witness for the joined certificate

Same purpose as the witness above, for `joined_certificate`.  Ψ is written
INLINE here (the generalized inverse, not the name `psiFun`), so this
declaration elaborates only if `psiFun` unfolds to exactly this term: the
definition of the target is bound into the checked statement. -/
theorem AutoEIF.Generated.joined_certificate_binds_declared_statement :
    ∀ {Ω : Type*} [MeasurableSpace Ω] (P : Measure Ω) [IsProbabilityMeasure P] (Y : Ω → ℝ) (q A : ℝ) (hY : Measurable Y)
    (hroot : ∫ ω, scoreU Y q ω ∂P = 0)
    (hA : HasDerivAt (fun t => ∫ ω, scoreU Y t ω ∂P) A q) (hA0 : A ≠ 0)
    (hh : MemLp (hRepr P Y q A) 2 P),
  Pathwise.IsEfficientInfluenceFunction
    P (⊤ : Submodule ℝ ↥(L2ZeroMean P))
    (deriv P Y q A hh (⊤ : Submodule ℝ ↥(L2ZeroMean P)))
    (candidate P Y q A hY hroot hA hA0 hh).toL2ZeroMean ∧
  sInf {y : ℝ | ((1 : ℝ) / (3 : ℝ)) ≤ P.real {ω | Y ω ≤ y}} = q ∧
  ∀ (g : ↥(⊤ : Submodule ℝ ↥(L2ZeroMean P))) (s : Ω → ℝ)
    (hrep : (((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P) : Ω → ℝ) =ᵐ[P] s)
    (cM : ℝ) (hpositive : 0 < cM) (hbound : ∀ ω, |s ω| ≤ cM)
    (hmeas : Measurable s) (hintegrable : Integrable s P)
    (hzero : ∫ ω, s ω ∂P = 0),
    AutoEIF.PsiDeriv.affinePath P s 0 = P ∧ 0 < 1 / cM ∧
    (∀ t : ℝ, |t| < 1 / cM →
      IsProbabilityMeasure (AutoEIF.PsiDeriv.affinePath P s t) ∧
      Measure.AbsolutelyContinuous (AutoEIF.PsiDeriv.affinePath P s t) P) ∧
    HasDerivAt (fun t => sInf {y : ℝ | ((1 : ℝ) / (3 : ℝ)) ≤
        (AutoEIF.PsiDeriv.affinePath P s t).real {ω | Y ω ≤ y}})
      (deriv P Y q A hh (⊤ : Submodule ℝ ↥(L2ZeroMean P)) g) 0 :=
  @AutoEIF.Generated.joined_certificate

#print axioms AutoEIF.Generated.joined_certificate_binds_declared_statement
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
theorem autoeif_certificate_bounded_score {Ω : Type*} [MeasurableSpace Ω] (P : Measure Ω) [IsProbabilityMeasure P] (Y : Ω → ℝ) (q A : ℝ) (hY : Measurable Y)
    (hroot : ∫ ω, scoreU Y q ω ∂P = 0)
    (hA : HasDerivAt (fun t => ∫ ω, scoreU Y t ω ∂P) A q) (hA0 : A ≠ 0)
    (hh : MemLp (hRepr P Y q A) 2 P) :
    psiFun P Y = q ∧
    Nonempty (AsymptoticStatistics.Core.NondominatedPathwise.NondominatedPathwiseDifferentiableAt P (AutoEIF.BoundedScorePath.boundedScoreCone P)
      (fun Q => psiFun Q Y)) ∧
    AsymptoticStatistics.Core.NondominatedTangent.tangentSpace (AutoEIF.BoundedScorePath.boundedScoreCone P) = ⊤ ∧
    ∀ (hpd : AsymptoticStatistics.Core.NondominatedPathwise.NondominatedPathwiseDifferentiableAt P (AutoEIF.BoundedScorePath.boundedScoreCone P)
      (fun Q => psiFun Q Y)),
      Pathwise.IsEfficientInfluenceFunction P (AsymptoticStatistics.Core.NondominatedTangent.tangentSpace (AutoEIF.BoundedScorePath.boundedScoreCone P))
        hpd.derivative (candidate P Y q A hY hroot hA hA0 hh).toL2ZeroMean ∧
      ∀ (v : ↥(AsymptoticStatistics.Core.NondominatedTangent.tangentSpace (AutoEIF.BoundedScorePath.boundedScoreCone P))),
        hpd.derivative v = (deriv P Y q A hh (⊤ : Submodule ℝ ↥(L2ZeroMean P))) ⟨(v : ↥(L2ZeroMean P)), Submodule.mem_top⟩ := by
  have hj := joined_certificate P Y q A hY hroot hA hA0 hh
  exact ⟨hj.2.1, AutoEIF.BoundedScorePath.isEIF_relative_to_boundedScorePaths P
    (fun Q => psiFun Q Y) ((deriv P Y q A hh (⊤ : Submodule ℝ ↥(L2ZeroMean P)))) ((candidate P Y q A hY hroot hA hA0 hh).toL2ZeroMean) hj.1
    (fun g s hrep cM hpositive hbound hmeas hintegrable hzero =>
      (hj.2.2 g s hrep cM hpositive hbound hmeas hintegrable hzero).2.2.2)⟩

#print axioms autoeif_certificate_bounded_score

end AutoEIF.Generated

/-- Type witness of the bridged headline (elaborated by the audit OUTSIDE the file as well). -/
theorem AutoEIF.Generated.autoeif_certificate_bounded_score_binds_declared_statement :
    ∀ {Ω : Type*} [MeasurableSpace Ω] (P : Measure Ω) [IsProbabilityMeasure P] (Y : Ω → ℝ) (q A : ℝ) (hY : Measurable Y)
    (hroot : ∫ ω, scoreU Y q ω ∂P = 0)
    (hA : HasDerivAt (fun t => ∫ ω, scoreU Y t ω ∂P) A q) (hA0 : A ≠ 0)
    (hh : MemLp (hRepr P Y q A) 2 P),
    AutoEIF.Generated.psiFun P Y = q ∧
    Nonempty (AsymptoticStatistics.Core.NondominatedPathwise.NondominatedPathwiseDifferentiableAt P (AutoEIF.BoundedScorePath.boundedScoreCone P)
      (fun Q => AutoEIF.Generated.psiFun Q Y)) ∧
    AsymptoticStatistics.Core.NondominatedTangent.tangentSpace (AutoEIF.BoundedScorePath.boundedScoreCone P) = ⊤ ∧
    ∀ (hpd : AsymptoticStatistics.Core.NondominatedPathwise.NondominatedPathwiseDifferentiableAt P (AutoEIF.BoundedScorePath.boundedScoreCone P)
      (fun Q => AutoEIF.Generated.psiFun Q Y)),
      Pathwise.IsEfficientInfluenceFunction P (AsymptoticStatistics.Core.NondominatedTangent.tangentSpace (AutoEIF.BoundedScorePath.boundedScoreCone P))
        hpd.derivative (candidate P Y q A hY hroot hA hA0 hh).toL2ZeroMean ∧
      ∀ (v : ↥(AsymptoticStatistics.Core.NondominatedTangent.tangentSpace (AutoEIF.BoundedScorePath.boundedScoreCone P))),
        hpd.derivative v = (deriv P Y q A hh (⊤ : Submodule ℝ ↥(L2ZeroMean P))) ⟨(v : ↥(L2ZeroMean P)), Submodule.mem_top⟩ :=
  @AutoEIF.Generated.autoeif_certificate_bounded_score

#print axioms AutoEIF.Generated.autoeif_certificate_bounded_score_binds_declared_statement
-- ===== END BOUNDED-SCORE BRIDGE =====
