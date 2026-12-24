import AutoEIF.FinitePolicySourcePath
import AutoEIF.SelectedRatioIntegral
import AutoEIF.SelectedProductRatioIntegral

/-!
# Pathwise derivative of a finite-horizon trajectory source

`AutoEIF.FinitePolicySourcePath` establishes the literal CURVE identities for
the one- and two-stage trajectory sources along an affine tilt: it rewrites
`oneStepSource … (affinePath P s t)` and `twoStepSource … (affinePath P s t)`
as explicit affine-ratio integrals against the FIXED baseline `P`. It proves no
derivative; it contains no `HasDerivAt`.

This module differentiates those curves. The two headline theorems are

    HasDerivAt (fun t => oneStepSource hmB hmA P W R (affinePath P s t))
      (∫ ω, R ω * W ω * (s ω + stageScore mB mA P s ω) ∂P) 0

    HasDerivAt (fun t => twoStepSource … P W₀ W₁ R (affinePath P s t))
      (∫ ω, R ω * W₀ ω * W₁ ω *
        (s ω + stageScore mB₀ mA₀ P s ω + stageScore mB₁ mA₁ P s ω) ∂P) 0

and the shape is uniform in the horizon: the rate is the source integrand times
the tilt score plus ONE `stageScore` per moving marginal ratio. That uniformity
is the point — `horizonRate` below states it once, so a caller renders one
horizon-parameterised source binding rather than one per horizon.

## A note on ascription

Every `AEStronglyMeasurable` below is ascribed `[m₀]` explicitly. Left
unascribed, Lean resolves the `MeasurableSpace` instance from whichever
sub-sigma-algebra happens to be in scope — in the two-stage theorem there are
four of them — and the hypothesis silently means measurability for a SUB-sigma
algebra, which is a different and stronger statement, and the applications to
ambient-measurable integrands then do not typecheck.

## Scope

Nothing here is specific to any estimand or horizon value. The
history sigma algebras `mB`, `mA` are arbitrary sub-sigma-algebras of `m₀`, and
`W`, `R`, `s` are arbitrary functions subject only to the displayed
measurability, boundedness and envelope hypotheses.

The second half moves every conditional expectation off the score and onto the
source integrand, giving

    ∫ J * (s + stageScore mB mA P s) ∂P
      = ∫ (J + stageRepresenter mB mA P J) * s ∂P

so the rate is an inner product against the EXPLICIT function
`J + stageRepresenter`, with no conditional expectation left on the score. That
is the form a candidate binding is checked against.

What this module does NOT do: it does not identify `W` with any particular
coordinate-density source, does not bind a candidate or a compiled derivative,
and does not assert that `J + stageRepresenter` is the representer of any
NAMED compiled derivative. Those remain separate obligations for a caller.
-/

open MeasureTheory
open AutoEIF.CondExpPath
open AutoEIF.FinitePolicySourcePath
open AutoEIF.SelectedRatioIntegral
open AutoEIF.SelectedProductRatioIntegral

namespace AutoEIF.TrajectorySourceDerivative

variable {Ω : Type*} {m₀ : MeasurableSpace Ω}

/-- The score correction contributed by ONE moving marginal ratio: the tilt
score conditioned on the before-action history, minus the same score
conditioned on the after-action history. A stage whose two histories agree
contributes nothing; that is the degenerate case. -/
noncomputable def stageScore (mB mA : MeasurableSpace Ω)
    (P : Measure[m₀] Ω) (s : Ω → ℝ) : Ω → ℝ :=
  fun ω => (P[s | mB]) ω - (P[s | mA]) ω

/-- The horizon-uniform rate: a source integrand `J` times the tilt score plus
one `stageScore` per moving stage. Stated once so that a caller renders a
single horizon-parameterised binding. -/
noncomputable def horizonRate (P : Measure[m₀] Ω) (J s : Ω → ℝ)
    (stages : List (MeasurableSpace Ω × MeasurableSpace Ω)) : ℝ :=
  ∫ ω, J ω * (s ω +
    (stages.map (fun p => stageScore p.1 p.2 P s ω)).sum) ∂P

@[simp] theorem horizonRate_nil (P : Measure[m₀] Ω) (J s : Ω → ℝ) :
    horizonRate P J s [] = ∫ ω, J ω * s ω ∂P := by
  simp [horizonRate]

theorem horizonRate_one (P : Measure[m₀] Ω) (J s : Ω → ℝ)
    (mB mA : MeasurableSpace Ω) :
    horizonRate P J s [(mB, mA)] =
      ∫ ω, J ω * (s ω + stageScore mB mA P s ω) ∂P := by
  simp [horizonRate]

theorem horizonRate_two (P : Measure[m₀] Ω) (J s : Ω → ℝ)
    (mB₀ mA₀ mB₁ mA₁ : MeasurableSpace Ω) :
    horizonRate P J s [(mB₀, mA₀), (mB₁, mA₁)] =
      ∫ ω, J ω * (s ω + stageScore mB₀ mA₀ P s ω
        + stageScore mB₁ mA₁ P s ω) ∂P := by
  simp [horizonRate, add_assoc]

/-- A conditional tilt score is bounded by the same constant as the score, and
is measurable for the ambient sigma algebra. Packaged once because both
headline proofs need it for every stage. -/
theorem condExp_score_bounds {m : MeasurableSpace Ω} (hm : m ≤ m₀)
    (P : Measure[m₀] Ω) [IsProbabilityMeasure P] {s : Ω → ℝ} {M : ℝ}
    (hM : 0 < M) (hsb : ∀ ω, |s ω| ≤ M) :
    AEStronglyMeasurable[m₀] (P[s | m]) P ∧ ∀ᵐ ω ∂P, |(P[s | m]) ω| ≤ M :=
  ⟨(stronglyMeasurable_condExp.mono hm).aestronglyMeasurable,
    condExp_abs_le hM.le hsb⟩

/-- **One moving stage.** The derivative of the literal one-step trajectory
source along an affine tilt. The rate is the source integrand `R * W` against
the tilt score corrected by the single stage's conditional-score difference. -/
theorem hasDerivAt_oneStepSource {mB mA : MeasurableSpace Ω}
    (hmB : mB ≤ m₀) (hmA : mA ≤ m₀)
    (P : Measure[m₀] Ω) [IsProbabilityMeasure P] (W R s H : Ω → ℝ)
    {M : ℝ} (hM : 0 < M) (hs : Measurable[m₀] s) (hsb : ∀ ω, |s ω| ≤ M)
    (hW : AEStronglyMeasurable[m₀] W P) (hR : AEStronglyMeasurable[m₀] R P)
    (hH : Integrable H P) (hRW : ∀ᵐ ω ∂P, |R ω * W ω| ≤ H ω) :
    HasDerivAt (fun t : ℝ => oneStepSource hmB hmA P W R (affinePath P s t))
      (∫ ω, R ω * W ω * (s ω + stageScore mB mA P s ω) ∂P) 0 := by
  set A : Ω → ℝ := fun ω => R ω * W ω with hA_def
  set B : Ω → ℝ := fun ω => R ω * W ω * (P[s | mB]) ω with hB_def
  set D : Ω → ℝ := fun _ => (1 : ℝ) with hD_def
  set C : Ω → ℝ := fun ω => (P[s | mA]) ω with hC_def
  obtain ⟨hBm, hBb⟩ := condExp_score_bounds hmB P hM hsb
  obtain ⟨hCm, hCb⟩ := condExp_score_bounds hmA P hM hsb
  have hAm : AEStronglyMeasurable[m₀] A P := hR.mul hW
  have hBmul : AEStronglyMeasurable[m₀] B P := (hR.mul hW).mul hBm
  have hDm : AEStronglyMeasurable[m₀] D P := aestronglyMeasurable_const
  have hb : ∀ᵐ ω ∂P, (1 : ℝ) ≤ D ω ∧ |A ω| ≤ H ω ∧
      |B ω| ≤ M * H ω ∧ |C ω| ≤ M * D ω ∧ |s ω| ≤ M := by
    filter_upwards [hRW, hBb, hCb] with ω ha hbb hcb
    refine ⟨le_refl _, ha, ?_, ?_, hsb ω⟩
    · have h0 : (0 : ℝ) ≤ H ω := (abs_nonneg _).trans ha
      calc |B ω| = |R ω * W ω| * |(P[s | mB]) ω| := by
            simp [hB_def, abs_mul]
        _ ≤ H ω * M := mul_le_mul ha hbb (abs_nonneg _) h0
        _ = M * H ω := mul_comm _ _
    · simpa [hD_def] using hcb
  have hd := hasDerivAt_integral_weighted_ratio P A B D C s H
    hAm hBmul hDm hCm hs.stronglyMeasurable.aestronglyMeasurable hH
    one_pos hM hb
  have hrate : (∫ ω, s ω * A ω / D ω + B ω / D ω
      - A ω * C ω / (D ω) ^ 2 ∂P)
      = ∫ ω, R ω * W ω * (s ω + stageScore mB mA P s ω) ∂P := by
    refine integral_congr_ae (Filter.Eventually.of_forall fun ω => ?_)
    simp only [hA_def, hB_def, hC_def, hD_def, stageScore, one_pow, div_one]
    ring
  rw [hrate] at hd
  refine hd.congr_of_eventuallyEq ?_
  filter_upwards [Metric.ball_mem_nhds (0 : ℝ) (by positivity : 0 < 1 / M)]
    with t ht
  have ht' : |t| < 1 / M := by simpa [Real.dist_eq] using ht
  rw [oneStepSource_affinePath hmB hmA P W R s hM hs hsb ht']
  refine integral_congr_ae ?_
  filter_upwards [condExp_denom_pos (m := mA) P hM hsb ht'] with ω h₀
  have e₀ : (1 : ℝ) + t * (P[s | mA]) ω ≠ 0 := ne_of_gt h₀
  simp only [hA_def, hB_def, hC_def, hD_def]
  field_simp

/-- **Two moving stages.** The derivative of the literal two-step trajectory
source. Both marginal ratios move; each contributes exactly one `stageScore`,
and no stage is frozen. -/
theorem hasDerivAt_twoStepSource {mB₀ mA₀ mB₁ mA₁ : MeasurableSpace Ω}
    (hmB₀ : mB₀ ≤ m₀) (hmA₀ : mA₀ ≤ m₀) (hmB₁ : mB₁ ≤ m₀) (hmA₁ : mA₁ ≤ m₀)
    (P : Measure[m₀] Ω) [IsProbabilityMeasure P] (W₀ W₁ R s H : Ω → ℝ)
    {M : ℝ} (hM : 0 < M) (hs : Measurable[m₀] s) (hsb : ∀ ω, |s ω| ≤ M)
    (hW₀ : AEStronglyMeasurable[m₀] W₀ P) (hW₁ : AEStronglyMeasurable[m₀] W₁ P)
    (hR : AEStronglyMeasurable[m₀] R P) (hH : Integrable H P)
    (hRW : ∀ᵐ ω ∂P, |R ω * W₀ ω * W₁ ω| ≤ H ω) :
    HasDerivAt
      (fun t : ℝ => twoStepSource hmB₀ hmA₀ hmB₁ hmA₁ P W₀ W₁ R
        (affinePath P s t))
      (∫ ω, R ω * W₀ ω * W₁ ω *
        (s ω + stageScore mB₀ mA₀ P s ω + stageScore mB₁ mA₁ P s ω) ∂P) 0 := by
  set A : Ω → ℝ := fun ω => R ω * W₀ ω * W₁ ω with hA_def
  set D : Ω → ℝ := fun _ => (1 : ℝ) with hD_def
  obtain ⟨hB₀m, hB₀b⟩ := condExp_score_bounds hmB₀ P hM hsb
  obtain ⟨hA₀m, hA₀b⟩ := condExp_score_bounds hmA₀ P hM hsb
  obtain ⟨hB₁m, hB₁b⟩ := condExp_score_bounds hmB₁ P hM hsb
  obtain ⟨hA₁m, hA₁b⟩ := condExp_score_bounds hmA₁ P hM hsb
  have hAm : AEStronglyMeasurable[m₀] A P := (hR.mul hW₀).mul hW₁
  have hDm : AEStronglyMeasurable[m₀] D P := aestronglyMeasurable_const
  have hb : ∀ᵐ ω ∂P, (1 : ℝ) ≤ D ω ∧ (1 : ℝ) ≤ D ω ∧ |A ω| ≤ H ω ∧
      |(P[s | mA₀]) ω| ≤ M * D ω ∧ |(P[s | mA₁]) ω| ≤ M * D ω ∧
      |s ω| ≤ M ∧ |(P[s | mB₀]) ω| ≤ M ∧ |(P[s | mB₁]) ω| ≤ M := by
    filter_upwards [hRW, hB₀b, hA₀b, hB₁b, hA₁b] with ω ha hb₀ ha₀ hb₁ ha₁
    exact ⟨le_refl _, le_refl _, ha, by simpa [hD_def] using ha₀,
      by simpa [hD_def] using ha₁, hsb ω, hb₀, hb₁⟩
  have hd := hasDerivAt_integral_product_ratio P A D D
    (P[s | mA₀]) (P[s | mA₁]) s (P[s | mB₀]) (P[s | mB₁]) H
    hAm hDm hDm hA₀m hA₁m hs.stronglyMeasurable.aestronglyMeasurable
    hB₀m hB₁m hH one_pos one_pos hM hb
  have hrate : (∫ ω, A ω / (D ω * D ω) *
      (s ω + (P[s | mB₀]) ω + (P[s | mB₁]) ω
        - (P[s | mA₀]) ω / D ω - (P[s | mA₁]) ω / D ω) ∂P)
      = ∫ ω, R ω * W₀ ω * W₁ ω *
        (s ω + stageScore mB₀ mA₀ P s ω + stageScore mB₁ mA₁ P s ω) ∂P := by
    refine integral_congr_ae (Filter.Eventually.of_forall fun ω => ?_)
    simp only [hA_def, hD_def, stageScore, mul_one, div_one]
    ring
  rw [hrate] at hd
  refine hd.congr_of_eventuallyEq ?_
  filter_upwards [Metric.ball_mem_nhds (0 : ℝ) (by positivity : 0 < 1 / M)]
    with t ht
  have ht' : |t| < 1 / M := by simpa [Real.dist_eq] using ht
  rw [twoStepSource_affinePath hmB₀ hmA₀ hmB₁ hmA₁ P W₀ W₁ R s hM hs hsb ht']
  refine integral_congr_ae ?_
  filter_upwards [condExp_denom_pos (m := mA₀) P hM hsb ht',
    condExp_denom_pos (m := mA₁) P hM hsb ht'] with ω h₀ h₁
  have e₀ : (1 : ℝ) + t * (P[s | mA₀]) ω ≠ 0 := ne_of_gt h₀
  have e₁ : (1 : ℝ) + t * (P[s | mA₁]) ω ≠ 0 := ne_of_gt h₁
  simp only [hA_def, hD_def]
  field_simp

/-- The one-stage rate is the horizon-uniform rate at one stage. -/
theorem hasDerivAt_oneStepSource_horizonRate {mB mA : MeasurableSpace Ω}
    (hmB : mB ≤ m₀) (hmA : mA ≤ m₀)
    (P : Measure[m₀] Ω) [IsProbabilityMeasure P] (W R s H : Ω → ℝ)
    {M : ℝ} (hM : 0 < M) (hs : Measurable[m₀] s) (hsb : ∀ ω, |s ω| ≤ M)
    (hW : AEStronglyMeasurable[m₀] W P) (hR : AEStronglyMeasurable[m₀] R P)
    (hH : Integrable H P) (hRW : ∀ᵐ ω ∂P, |R ω * W ω| ≤ H ω) :
    HasDerivAt (fun t : ℝ => oneStepSource hmB hmA P W R (affinePath P s t))
      (horizonRate P (fun ω => R ω * W ω) s [(mB, mA)]) 0 := by
  rw [horizonRate_one]
  exact hasDerivAt_oneStepSource hmB hmA P W R s H hM hs hsb hW hR hH hRW

/-- The two-stage rate is the horizon-uniform rate at two stages. One
statement, two horizons: this is what lets a caller render a single
horizon-parameterised source binding instead of one renderer per horizon. -/
theorem hasDerivAt_twoStepSource_horizonRate
    {mB₀ mA₀ mB₁ mA₁ : MeasurableSpace Ω}
    (hmB₀ : mB₀ ≤ m₀) (hmA₀ : mA₀ ≤ m₀) (hmB₁ : mB₁ ≤ m₀) (hmA₁ : mA₁ ≤ m₀)
    (P : Measure[m₀] Ω) [IsProbabilityMeasure P] (W₀ W₁ R s H : Ω → ℝ)
    {M : ℝ} (hM : 0 < M) (hs : Measurable[m₀] s) (hsb : ∀ ω, |s ω| ≤ M)
    (hW₀ : AEStronglyMeasurable[m₀] W₀ P) (hW₁ : AEStronglyMeasurable[m₀] W₁ P)
    (hR : AEStronglyMeasurable[m₀] R P) (hH : Integrable H P)
    (hRW : ∀ᵐ ω ∂P, |R ω * W₀ ω * W₁ ω| ≤ H ω) :
    HasDerivAt
      (fun t : ℝ => twoStepSource hmB₀ hmA₀ hmB₁ hmA₁ P W₀ W₁ R
        (affinePath P s t))
      (horizonRate P (fun ω => R ω * W₀ ω * W₁ ω) s
        [(mB₀, mA₀), (mB₁, mA₁)]) 0 := by
  rw [horizonRate_two]
  exact hasDerivAt_twoStepSource hmB₀ hmA₀ hmB₁ hmA₁ P W₀ W₁ R s H hM hs hsb
    hW₀ hW₁ hR hH hRW

/-- A stage whose two histories coincide contributes nothing to the rate. This
is the degenerate reading a frozen-stage mutation produces, and it must NOT be
provable for a genuinely moving stage. -/
theorem stageScore_self (m : MeasurableSpace Ω) (P : Measure[m₀] Ω)
    (s : Ω → ℝ) : stageScore m m P s = fun _ => (0 : ℝ) := by
  funext ω
  simp [stageScore]

#print axioms hasDerivAt_oneStepSource
#print axioms hasDerivAt_twoStepSource
#print axioms hasDerivAt_oneStepSource_horizonRate
#print axioms hasDerivAt_twoStepSource_horizonRate


/-! ## From the rate to a representer

The rate above pairs the source integrand `J` with the tilt score `s` and with
each stage's CONDITIONAL score. Moving every conditional expectation off the
score and onto `J` turns the rate into a plain inner product against a single
explicit function of `J`, which is the form a candidate binding is checked
against.

The two conditioning lemmas are restated here rather than imported. They also
appear in `AutoEIF.DiscountedOPE`, but that module is several thousand lines long and pulls
`StatLean.AsymptoticStatistics.Core.EIF` into the closure; restating them keeps
this module's dependency closure to the four modules it already needs. -/

/-- `∫ Z·f = ∫ Z·E[f | m]` for `Z` `m`-measurable and bounded, `f` integrable. -/
theorem integral_bdd_mul_condExp' {m : MeasurableSpace Ω} (hm : m ≤ m₀)
    (P : Measure[m₀] Ω) [IsFiniteMeasure P] {Z f : Ω → ℝ} {c : ℝ}
    (hZ : StronglyMeasurable[m] Z) (hZb : ∀ᵐ ω ∂P, |Z ω| ≤ c)
    (hf : Integrable f P) :
    ∫ ω, Z ω * f ω ∂P = ∫ ω, Z ω * (P[f | m]) ω ∂P := by
  have hZb' : ∀ᵐ ω ∂P, ‖Z ω‖ ≤ c := hZb.mono fun ω h => by rwa [Real.norm_eq_abs]
  have h1 : ∫ ω, (P[Z * f | m]) ω ∂P = ∫ ω, (Z * f) ω ∂P := integral_condExp hm
  have h2 : P[Z * f | m] =ᵐ[P] Z * P[f | m] :=
    condExp_stronglyMeasurable_mul_of_bound hm hZ hf c hZb'
  calc ∫ ω, Z ω * f ω ∂P = ∫ ω, (Z * f) ω ∂P := rfl
    _ = ∫ ω, (P[Z * f | m]) ω ∂P := h1.symm
    _ = ∫ ω, (Z * P[f | m]) ω ∂P := integral_congr_ae h2
    _ = ∫ ω, Z ω * (P[f | m]) ω ∂P := rfl

/-- `∫ X·Y = ∫ X·E[Y | m]` for `X` `m`-measurable and integrable, `Y` bounded. -/
theorem integral_mul_condExp_right' {m : MeasurableSpace Ω} (hm : m ≤ m₀)
    (P : Measure[m₀] Ω) [IsFiniteMeasure P] {X Y : Ω → ℝ} {c : ℝ}
    (hX : StronglyMeasurable[m] X) (hXi : Integrable X P)
    (hYm : AEStronglyMeasurable[m₀] Y P) (hYb : ∀ᵐ ω ∂P, |Y ω| ≤ c) :
    ∫ ω, X ω * Y ω ∂P = ∫ ω, X ω * (P[Y | m]) ω ∂P := by
  have hYb' : ∀ᵐ ω ∂P, ‖Y ω‖ ≤ c := hYb.mono fun ω h => by rwa [Real.norm_eq_abs]
  have hYi : Integrable Y P := integrable_of_bounded hYm hYb
  have hXY : Integrable (X * Y) P := hXi.mul_bdd hYm hYb'
  have h1 : ∫ ω, (P[X * Y | m]) ω ∂P = ∫ ω, (X * Y) ω ∂P := integral_condExp hm
  have h2 : P[X * Y | m] =ᵐ[P] X * P[Y | m] :=
    condExp_mul_of_stronglyMeasurable_left hX hXY hYi
  calc ∫ ω, X ω * Y ω ∂P = ∫ ω, (X * Y) ω ∂P := rfl
    _ = ∫ ω, (P[X * Y | m]) ω ∂P := h1.symm
    _ = ∫ ω, (X * P[Y | m]) ω ∂P := integral_congr_ae h2
    _ = ∫ ω, X ω * (P[Y | m]) ω ∂P := rfl

/-- **Self-adjointness of conditional expectation under the baseline integral.**
Both sides reduce to `∫ E[s | m] * E[J | m]`. -/
theorem integral_mul_condExp_comm {m : MeasurableSpace Ω} (hm : m ≤ m₀)
    (P : Measure[m₀] Ω) [IsProbabilityMeasure P] {J s : Ω → ℝ} {M : ℝ}
    (hM : 0 ≤ M) (hJ : Integrable J P)
    (hsm : AEStronglyMeasurable[m₀] s P) (hsb : ∀ ω, |s ω| ≤ M) :
    ∫ ω, J ω * (P[s | m]) ω ∂P = ∫ ω, (P[J | m]) ω * s ω ∂P := by
  have hcb : ∀ᵐ ω ∂P, |(P[s | m]) ω| ≤ M := condExp_abs_le hM hsb
  have h1 : ∫ ω, (P[s | m]) ω * J ω ∂P
      = ∫ ω, (P[s | m]) ω * (P[J | m]) ω ∂P :=
    integral_bdd_mul_condExp' hm P stronglyMeasurable_condExp hcb hJ
  have h2 : ∫ ω, (P[J | m]) ω * s ω ∂P
      = ∫ ω, (P[J | m]) ω * (P[s | m]) ω ∂P :=
    integral_mul_condExp_right' hm P stronglyMeasurable_condExp integrable_condExp
      hsm (Filter.Eventually.of_forall hsb)
  calc ∫ ω, J ω * (P[s | m]) ω ∂P
      = ∫ ω, (P[s | m]) ω * J ω ∂P :=
        integral_congr_ae (Filter.Eventually.of_forall fun ω => mul_comm _ _)
    _ = ∫ ω, (P[s | m]) ω * (P[J | m]) ω ∂P := h1
    _ = ∫ ω, (P[J | m]) ω * (P[s | m]) ω ∂P :=
        integral_congr_ae (Filter.Eventually.of_forall fun ω => mul_comm _ _)
    _ = ∫ ω, (P[J | m]) ω * s ω ∂P := h2.symm

/-- The contribution ONE stage makes to the representer: dual to `stageScore`,
with the source integrand in place of the tilt score. -/
noncomputable def stageRepresenter (mB mA : MeasurableSpace Ω)
    (P : Measure[m₀] Ω) (J : Ω → ℝ) : Ω → ℝ :=
  fun ω => (P[J | mB]) ω - (P[J | mA]) ω

/-- A stage whose two histories coincide contributes nothing to the
representer, matching `stageScore_self` on the other side. -/
theorem stageRepresenter_self (m : MeasurableSpace Ω) (P : Measure[m₀] Ω)
    (J : Ω → ℝ) : stageRepresenter m m P J = fun _ => (0 : ℝ) := by
  funext ω
  simp [stageRepresenter]

theorem stageScore_aestronglyMeasurable {mB mA : MeasurableSpace Ω}
    (hmB : mB ≤ m₀) (hmA : mA ≤ m₀) (P : Measure[m₀] Ω) (s : Ω → ℝ) :
    AEStronglyMeasurable[m₀] (stageScore mB mA P s) P :=
  (stronglyMeasurable_condExp.mono hmB).aestronglyMeasurable.sub
    (stronglyMeasurable_condExp.mono hmA).aestronglyMeasurable

theorem stageScore_abs_le {mB mA : MeasurableSpace Ω} (P : Measure[m₀] Ω)
    [IsProbabilityMeasure P] {s : Ω → ℝ} {M : ℝ} (hM : 0 ≤ M)
    (hsb : ∀ ω, |s ω| ≤ M) :
    ∀ᵐ ω ∂P, |stageScore mB mA P s ω| ≤ M + M := by
  filter_upwards [condExp_abs_le hM hsb (m := mB),
    condExp_abs_le hM hsb (m := mA)] with ω hb ha
  rw [stageScore, abs_le]
  rcases abs_le.mp hb with ⟨hb1, hb2⟩
  rcases abs_le.mp ha with ⟨ha1, ha2⟩
  constructor <;> linarith

/-- **One stage: the score pairing equals the representer pairing.** -/
theorem integral_stageScore_eq {mB mA : MeasurableSpace Ω}
    (hmB : mB ≤ m₀) (hmA : mA ≤ m₀)
    (P : Measure[m₀] Ω) [IsProbabilityMeasure P] {J s : Ω → ℝ} {M : ℝ}
    (hM : 0 ≤ M) (hJ : Integrable J P)
    (hsm : AEStronglyMeasurable[m₀] s P) (hsb : ∀ ω, |s ω| ≤ M) :
    ∫ ω, J ω * stageScore mB mA P s ω ∂P
      = ∫ ω, stageRepresenter mB mA P J ω * s ω ∂P := by
  have hcbB : ∀ᵐ ω ∂P, ‖(P[s | mB]) ω‖ ≤ M :=
    (condExp_abs_le hM hsb (m := mB)).mono fun ω h => by rwa [Real.norm_eq_abs]
  have hcbA : ∀ᵐ ω ∂P, ‖(P[s | mA]) ω‖ ≤ M :=
    (condExp_abs_le hM hsb (m := mA)).mono fun ω h => by rwa [Real.norm_eq_abs]
  have hsn : ∀ᵐ ω ∂P, ‖s ω‖ ≤ M :=
    Filter.Eventually.of_forall fun ω => by
      rw [Real.norm_eq_abs]; exact hsb ω
  have hJsB : Integrable (fun ω => J ω * (P[s | mB]) ω) P :=
    hJ.mul_bdd (stronglyMeasurable_condExp.mono hmB).aestronglyMeasurable hcbB
  have hJsA : Integrable (fun ω => J ω * (P[s | mA]) ω) P :=
    hJ.mul_bdd (stronglyMeasurable_condExp.mono hmA).aestronglyMeasurable hcbA
  have hBs : Integrable (fun ω => (P[J | mB]) ω * s ω) P :=
    integrable_condExp.mul_bdd hsm hsn
  have hAs : Integrable (fun ω => (P[J | mA]) ω * s ω) P :=
    integrable_condExp.mul_bdd hsm hsn
  calc ∫ ω, J ω * stageScore mB mA P s ω ∂P
      = ∫ ω, (J ω * (P[s | mB]) ω - J ω * (P[s | mA]) ω) ∂P := by
        refine integral_congr_ae (Filter.Eventually.of_forall fun ω => ?_)
        simp only [stageScore]
        ring
    _ = (∫ ω, J ω * (P[s | mB]) ω ∂P) - ∫ ω, J ω * (P[s | mA]) ω ∂P :=
        integral_sub hJsB hJsA
    _ = (∫ ω, (P[J | mB]) ω * s ω ∂P) - ∫ ω, (P[J | mA]) ω * s ω ∂P := by
        rw [integral_mul_condExp_comm hmB P hM hJ hsm hsb,
          integral_mul_condExp_comm hmA P hM hJ hsm hsb]
    _ = ∫ ω, ((P[J | mB]) ω * s ω - (P[J | mA]) ω * s ω) ∂P :=
        (integral_sub hBs hAs).symm
    _ = ∫ ω, stageRepresenter mB mA P J ω * s ω ∂P := by
        refine integral_congr_ae (Filter.Eventually.of_forall fun ω => ?_)
        simp only [stageRepresenter]
        ring

/-- **The one-stage rate IS an inner product against an explicit representer.**
The representer is the source integrand plus the stage's representer
contribution, and no conditional expectation remains on the score. This is the
form a candidate binding is checked against. -/
theorem oneStepRate_eq_integral_representer {mB mA : MeasurableSpace Ω}
    (hmB : mB ≤ m₀) (hmA : mA ≤ m₀)
    (P : Measure[m₀] Ω) [IsProbabilityMeasure P] {J s : Ω → ℝ} {M : ℝ}
    (hM : 0 ≤ M) (hJ : Integrable J P)
    (hsm : AEStronglyMeasurable[m₀] s P) (hsb : ∀ ω, |s ω| ≤ M) :
    ∫ ω, J ω * (s ω + stageScore mB mA P s ω) ∂P
      = ∫ ω, (J ω + stageRepresenter mB mA P J ω) * s ω ∂P := by
  have hsn : ∀ᵐ ω ∂P, ‖s ω‖ ≤ M :=
    Filter.Eventually.of_forall fun ω => by
      rw [Real.norm_eq_abs]; exact hsb ω
  have hJs : Integrable (fun ω => J ω * s ω) P := hJ.mul_bdd hsm hsn
  have hJss : Integrable (fun ω => J ω * stageScore mB mA P s ω) P :=
    hJ.mul_bdd (stageScore_aestronglyMeasurable hmB hmA P s)
      ((stageScore_abs_le P hM hsb).mono fun ω h => by rwa [Real.norm_eq_abs])
  have hRs : Integrable (fun ω => stageRepresenter mB mA P J ω * s ω) P := by
    have : Integrable (fun ω => (P[J | mB]) ω - (P[J | mA]) ω) P :=
      integrable_condExp.sub integrable_condExp
    exact this.mul_bdd hsm hsn
  calc ∫ ω, J ω * (s ω + stageScore mB mA P s ω) ∂P
      = ∫ ω, (J ω * s ω + J ω * stageScore mB mA P s ω) ∂P := by
        refine integral_congr_ae (Filter.Eventually.of_forall fun ω => ?_)
        ring
    _ = (∫ ω, J ω * s ω ∂P) + ∫ ω, J ω * stageScore mB mA P s ω ∂P :=
        integral_add hJs hJss
    _ = (∫ ω, J ω * s ω ∂P)
          + ∫ ω, stageRepresenter mB mA P J ω * s ω ∂P := by
        rw [integral_stageScore_eq hmB hmA P hM hJ hsm hsb]
    _ = ∫ ω, (J ω * s ω + stageRepresenter mB mA P J ω * s ω) ∂P :=
        (integral_add hJs hRs).symm
    _ = ∫ ω, (J ω + stageRepresenter mB mA P J ω) * s ω ∂P := by
        refine integral_congr_ae (Filter.Eventually.of_forall fun ω => ?_)
        ring

#print axioms integral_mul_condExp_comm
#print axioms integral_stageScore_eq
#print axioms oneStepRate_eq_integral_representer

/-! ## What the rate does NOT distinguish

Two invariances are stated here rather than left implicit, because each bounds
what a mutation of the rate's VALUE can possibly discriminate. A mutation that
changes only the pairing, or that swaps a single stage's two histories, has to be
rejected on its written terms; the rate's value cannot reject it. -/

/-- Swapping ONE stage's two histories negates that stage's contribution, so for
a single stage "swap the histories" and "reverse the sign" are the same edit. -/
theorem stageScore_swap (mB mA : MeasurableSpace Ω) (P : Measure[m₀] Ω)
    (s : Ω → ℝ) (ω : Ω) :
    stageScore mA mB P s ω = -stageScore mB mA P s ω := by
  simp only [stageScore]
  ring

/-- The two-stage total depends only on WHICH before-action and after-action
histories occur, not on how they are paired across stages:
`(b₀ - a₁) + (b₁ - a₀) = (b₀ - a₀) + (b₁ - a₁)`. Cross-pairing the stages
therefore leaves the rate's value unchanged. -/
theorem stageScore_pairing_invariant
    (mB₀ mA₀ mB₁ mA₁ : MeasurableSpace Ω) (P : Measure[m₀] Ω)
    (s : Ω → ℝ) (ω : Ω) :
    stageScore mB₀ mA₁ P s ω + stageScore mB₁ mA₀ P s ω
      = stageScore mB₀ mA₀ P s ω + stageScore mB₁ mA₁ P s ω := by
  simp only [stageScore]
  ring

#print axioms stageScore_swap
#print axioms stageScore_pairing_invariant

/-- **The two-stage rate is an inner product against an explicit representer.**
The representer is the source integrand plus ONE `stageRepresenter` per moving
stage, exactly mirroring the rate's one `stageScore` per stage. Together with
the one-stage case this is the horizon-uniform representer statement a caller
needs for either horizon. -/
theorem twoStepRate_eq_integral_representer
    {mB₀ mA₀ mB₁ mA₁ : MeasurableSpace Ω}
    (hmB₀ : mB₀ ≤ m₀) (hmA₀ : mA₀ ≤ m₀) (hmB₁ : mB₁ ≤ m₀) (hmA₁ : mA₁ ≤ m₀)
    (P : Measure[m₀] Ω) [IsProbabilityMeasure P] {J s : Ω → ℝ} {M : ℝ}
    (hM : 0 ≤ M) (hJ : Integrable J P)
    (hsm : AEStronglyMeasurable[m₀] s P) (hsb : ∀ ω, |s ω| ≤ M) :
    ∫ ω, J ω * (s ω + stageScore mB₀ mA₀ P s ω + stageScore mB₁ mA₁ P s ω) ∂P
      = ∫ ω, (J ω + stageRepresenter mB₀ mA₀ P J ω
          + stageRepresenter mB₁ mA₁ P J ω) * s ω ∂P := by
  have hsn : ∀ᵐ ω ∂P, ‖s ω‖ ≤ M :=
    Filter.Eventually.of_forall fun ω => by
      rw [Real.norm_eq_abs]; exact hsb ω
  have hJs : Integrable (fun ω => J ω * s ω) P := hJ.mul_bdd hsm hsn
  have hJ0 : Integrable (fun ω => J ω * stageScore mB₀ mA₀ P s ω) P :=
    hJ.mul_bdd (stageScore_aestronglyMeasurable hmB₀ hmA₀ P s)
      ((stageScore_abs_le P hM hsb).mono fun ω h => by rwa [Real.norm_eq_abs])
  have hJ1 : Integrable (fun ω => J ω * stageScore mB₁ mA₁ P s ω) P :=
    hJ.mul_bdd (stageScore_aestronglyMeasurable hmB₁ hmA₁ P s)
      ((stageScore_abs_le P hM hsb).mono fun ω h => by rwa [Real.norm_eq_abs])
  have hR0 : Integrable (fun ω => stageRepresenter mB₀ mA₀ P J ω * s ω) P := by
    have : Integrable (fun ω => (P[J | mB₀]) ω - (P[J | mA₀]) ω) P :=
      integrable_condExp.sub integrable_condExp
    exact this.mul_bdd hsm hsn
  have hR1 : Integrable (fun ω => stageRepresenter mB₁ mA₁ P J ω * s ω) P := by
    have : Integrable (fun ω => (P[J | mB₁]) ω - (P[J | mA₁]) ω) P :=
      integrable_condExp.sub integrable_condExp
    exact this.mul_bdd hsm hsn
  calc ∫ ω, J ω * (s ω + stageScore mB₀ mA₀ P s ω
        + stageScore mB₁ mA₁ P s ω) ∂P
      = ∫ ω, (J ω * s ω + J ω * stageScore mB₀ mA₀ P s ω
          + J ω * stageScore mB₁ mA₁ P s ω) ∂P := by
        refine integral_congr_ae (Filter.Eventually.of_forall fun ω => ?_)
        ring
    _ = (∫ ω, (J ω * s ω + J ω * stageScore mB₀ mA₀ P s ω) ∂P)
          + ∫ ω, J ω * stageScore mB₁ mA₁ P s ω ∂P :=
        integral_add (hJs.add hJ0) hJ1
    _ = ((∫ ω, J ω * s ω ∂P) + ∫ ω, J ω * stageScore mB₀ mA₀ P s ω ∂P)
          + ∫ ω, J ω * stageScore mB₁ mA₁ P s ω ∂P := by
        rw [integral_add hJs hJ0]
    _ = ((∫ ω, J ω * s ω ∂P)
          + ∫ ω, stageRepresenter mB₀ mA₀ P J ω * s ω ∂P)
          + ∫ ω, stageRepresenter mB₁ mA₁ P J ω * s ω ∂P := by
        rw [integral_stageScore_eq hmB₀ hmA₀ P hM hJ hsm hsb,
          integral_stageScore_eq hmB₁ hmA₁ P hM hJ hsm hsb]
    _ = (∫ ω, (J ω * s ω + stageRepresenter mB₀ mA₀ P J ω * s ω) ∂P)
          + ∫ ω, stageRepresenter mB₁ mA₁ P J ω * s ω ∂P := by
        rw [integral_add hJs hR0]
    _ = ∫ ω, (J ω * s ω + stageRepresenter mB₀ mA₀ P J ω * s ω
          + stageRepresenter mB₁ mA₁ P J ω * s ω) ∂P :=
        (integral_add (hJs.add hR0) hR1).symm
    _ = ∫ ω, (J ω + stageRepresenter mB₀ mA₀ P J ω
          + stageRepresenter mB₁ mA₁ P J ω) * s ω ∂P := by
        refine integral_congr_ae (Filter.Eventually.of_forall fun ω => ?_)
        ring

#print axioms twoStepRate_eq_integral_representer

end AutoEIF.TrajectorySourceDerivative
