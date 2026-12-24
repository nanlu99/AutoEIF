import AutoEIF.ComplementaryConditionalBranches
import AutoEIF.PositiveWeightedMeanSource

/-!
# A moving-weight conditional mixture, differentiated along a bounded-score path

## The object

Fix a sub-sigma-algebra `m ≤ m₀`, a selection `I` with values in `[0,1]`, an
outcome `g` and a constant `δ > 0`. For a law `Q` write

  `p = Q[I|m]`, `u₁ = Q[I*g|m]/p`, `u₀ = Q[(1-I)*g|m]/(1-p)`,
  `q₁ = δ*p/(δ*p + (1-p))`, `q₀ = (1-p)/(δ*p + (1-p))`,

and consider the outer average of the two-term mixture `u₁*q₁ + u₀*q₀` against
`Q` itself. THREE things move with `Q` here: the two arm means, the two mixture
WEIGHTS (because `p` is a conditional object of `Q`), and the outer averaging
measure. This file differentiates that functional along the affine path
`dQ_t/dP = 1 + t*s` at `t = 0`.

## What this file adds, and what it reuses

Nothing here re-derives a derivative. It composes two components proved elsewhere:

* `ComplementaryConditionalBranches.integral_selected_mixture_eq_integral_weighted_condExp`
  collapses the mixture, for ONE law at a time, to the single ratio
  `Q[w*g|m]/Q[w|m]` with the LAW-INDEPENDENT weight `w = δ*I + (1-I)`;
* `PositiveWeightedMeanSource.hasDerivAt_positiveWeightedMean_affine`
  differentiates `t ↦ ∫ Q_t[w*g|m]/Q_t[w|m] dQ_t` for a law-independent `w`
  with `0 < l ≤ w ≤ K`, with no overlap hypothesis.

The only new content is the COMPOSITION, and the composition is not free: the
collapse has hypotheses under its argument law, so they must be re-established
at every `Q_t` on a neighbourhood of `0`, not just at `P`. That is what
`integral_mixture_eq_tiltedWeight_affinePath` does, and it is why the
`l ≤ w ≤ K` bookkeeping below is pointwise rather than almost-everywhere: an
almost-everywhere bound under `P` is not a bound under `Q_t` without a further
null-set argument, whereas a pointwise bound transfers for free.

`integrable_affinePath_of_integrable` is a verbatim restatement of the private
helper `FixedSelectedCoordinatePath.lean:118-138`; it is restated rather than
imported so that this module does not inherit that file's finite-table
dependency chain.

## Scope — what this file does NOT do

* It is NOT an influence function, a representer, a candidate certificate, an
  efficiency or L2 claim, or a centering statement. The derivative is returned
  in the UNREDUCED moment form `∫ s*A/D + B/D - A*C/D² dP`; no score pairing
  and no tower-property reduction to an explicit representer is performed.
* The weight alphabet of the rate is `w = δ*I + (1-I)`, NOT the mixture
  alphabet `(p, u₁, u₀)`. Rewriting the rate in the mixture alphabet is a
  separate obligation.
* The outer integral is against the ambient law over `Ω`, not against a
  covariate marginal. The integrand is `m`-measurable, so a pullback statement
  is plausible, but no pullback is proved here.
* Nothing identifies `I`, `g`, `m` or `δ` with any external specification's
  treatment, outcome, covariate sigma-algebra or intervention parameter, and
  nothing here binds a candidate, a derivative operator or a source denotation.
* The path is affine with a BOUNDED measurable mean-zero score and the
  conclusion is at `t = 0` only; this is a restriction on the tangent
  directions covered, inherited from the reused kernel.
* `δ = 1` makes the weight constantly `1` (`tiltedWeight_at_one`), but the
  reduction of the RATE at `δ = 1` to the ordinary mean's rate is NOT proved
  here: it needs a tower-property cancellation that this file does not contain.
-/

open MeasureTheory
open scoped ENNReal
open AutoEIF.CondExpPath

namespace AutoEIF.MovingMixtureWeightSource

variable {Ω : Type*} {m₀ : MeasurableSpace Ω}

/-! ### The tilted weight: pointwise algebra only

No measure, no conditional expectation and no `min`/`max` identifier appears in
this subsection, so the two-sided bound can be audited on its own. -/

/-- **The tilted weight is pointwise two-sided bounded, by convexity.** For a
`[0,1]`-valued selection, `δ*I + (1-I)` is the convex combination of `δ` and
`1`, hence lies between any lower bound of the pair and any upper bound of the
pair. Binarity of `I` is NOT used and would not improve the bound. This is the
step at which the reused kernel's `0 < l` premise is discharged WITHOUT any
propensity-overlap assumption: the weight is bounded away from zero even on a
cell where the conditional selection mass is `0` or `1`, because the other arm
contributes weight `1` there. -/
theorem tiltedWeight_bounds {δ l K : ℝ} (hl₁ : l ≤ 1) (hlδ : l ≤ δ)
    (hK₁ : 1 ≤ K) (hKδ : δ ≤ K) {I : Ω → ℝ}
    (hIb : ∀ ω, 0 ≤ I ω ∧ I ω ≤ 1) (ω : Ω) :
    l ≤ δ * I ω + (1 - I ω) ∧ δ * I ω + (1 - I ω) ≤ K := by
  obtain ⟨h0, h1⟩ := hIb ω
  refine ⟨?_, ?_⟩
  · nlinarith [mul_nonneg (sub_nonneg.mpr hl₁) (sub_nonneg.mpr h1),
      mul_nonneg (sub_nonneg.mpr hlδ) h0]
  · nlinarith [mul_nonneg (sub_nonneg.mpr hK₁) (sub_nonneg.mpr h1),
      mul_nonneg (sub_nonneg.mpr hKδ) h0]

/-- At the degenerate parameter value the weight is constantly `1`, for EVERY
selection, fractional or binary. This records the pointwise collapse of the
weight and nothing else: it is NOT the statement that the derivative at `δ = 1`
reduces to the ordinary mean's derivative, which this file does not prove. -/
theorem tiltedWeight_at_one (I : Ω → ℝ) (ω : Ω) :
    (1 : ℝ) * I ω + (1 - I ω) = 1 := by ring

/-- Measurability of the tilted weight, from measurability of the selection. -/
theorem measurable_tiltedWeight {δ : ℝ} {I : Ω → ℝ} (hI : Measurable[m₀] I) :
    Measurable[m₀] fun ω => δ * I ω + (1 - I ω) :=
  (hI.const_mul δ).add (measurable_const.sub hI)

/-! ### Integrability under the path law

This is bookkeeping, not mathematics: the affine density is bounded on the
admissible interval, so L1 is preserved. The script is the one already compiled
as the private helper in `FixedSelectedCoordinatePath.lean:118-138`. -/

private theorem integrable_affinePath_of_integrable (P : Measure[m₀] Ω)
    {f s : Ω → ℝ} (hf : Integrable f P) {M : ℝ} (hM : 0 < M)
    (hs : Measurable[m₀] s) (hsb : ∀ ω, |s ω| ≤ M)
    {t : ℝ} (ht : |t| < 1 / M) : Integrable f (affinePath P s t) := by
  have hdm : Measurable[m₀] (fun ω => 1 + t * s ω) :=
    measurable_const.add (measurable_const.mul hs)
  have hdb : ∀ᵐ ω ∂P, ‖1 + t * s ω‖ ≤ 1 + |t| * M := by
    filter_upwards [] with ω
    rw [Real.norm_eq_abs]
    calc |1 + t * s ω| ≤ |(1 : ℝ)| + |t * s ω| := abs_add_le _ _
      _ ≤ 1 + |t| * M := by
        rw [abs_one, abs_mul]
        exact add_le_add le_rfl (mul_le_mul_of_nonneg_left (hsb ω) (abs_nonneg t))
  have hprod : Integrable (fun ω => (1 + t * s ω) * f ω) P :=
    hf.bdd_mul hdm.stronglyMeasurable.aestronglyMeasurable hdb
  change Integrable f (P.withDensity (fun ω => ENNReal.ofReal (1 + t * s ω)))
  refine (integrable_withDensity_iff_integrable_smul' hdm.ennreal_ofReal
    (Filter.Eventually.of_forall fun _ => ENNReal.ofReal_lt_top)).2 ?_
  refine hprod.congr ?_
  exact Filter.Eventually.of_forall fun ω => by
    simp only [smul_eq_mul,
      ENNReal.toReal_ofReal (affine_density_pos hM hsb ht ω).le]

/-! ### The collapse, re-established at every admissible path time -/

/-- **The moving-weight mixture equals the tilted-weight ratio, AT EVERY
admissible path time.** The collapse
(`ComplementaryConditionalBranches.integral_selected_mixture_eq_integral_weighted_condExp`) is a
one-law statement; this
re-establishes its hypotheses under `affinePath P s t` for `|t| < 1/M` and so
turns it into a statement about the whole curve. Nothing is frozen at `P`: both
sides are read at the path law, and the outer integral is against the path law.
No common null set for the family is asserted — each `t` is handled under its
own measure. -/
theorem integral_mixture_eq_tiltedWeight_affinePath {m : MeasurableSpace Ω}
    (hm : m ≤ m₀) (P : Measure[m₀] Ω) [IsProbabilityMeasure P]
    (I g s : Ω → ℝ) (δ : ℝ) (hδ : 0 < δ)
    (hI : Measurable[m₀] I) (hIb : ∀ ω, 0 ≤ I ω ∧ I ω ≤ 1)
    (hg : Integrable g P)
    {M : ℝ} (hM : 0 < M) (hs : Measurable[m₀] s) (hsb : ∀ ω, |s ω| ≤ M)
    {t : ℝ} (ht : |t| < 1 / M) :
    (∫ x,
      (((affinePath P s t)[fun y => I y * g y | m]) x /
          ((affinePath P s t)[I | m]) x) *
        (δ * ((affinePath P s t)[I | m]) x /
          (δ * ((affinePath P s t)[I | m]) x +
            (1 - ((affinePath P s t)[I | m]) x))) +
      (((affinePath P s t)[fun y => (1 - I y) * g y | m]) x /
          (1 - ((affinePath P s t)[I | m]) x)) *
        ((1 - ((affinePath P s t)[I | m]) x) /
          (δ * ((affinePath P s t)[I | m]) x +
            (1 - ((affinePath P s t)[I | m]) x))) ∂(affinePath P s t)) =
    ∫ x, ((affinePath P s t)[fun y => (δ * I y + (1 - I y)) * g y | m]) x /
      ((affinePath P s t)[fun y => δ * I y + (1 - I y) | m]) x
      ∂(affinePath P s t) := by
  haveI hfin : IsFiniteMeasure (affinePath P s t) :=
    isFiniteMeasure_affinePath P s hsb t
  have hIn : ∀ᵐ ω ∂P, ‖I ω‖ ≤ (1 : ℝ) :=
    Filter.Eventually.of_forall fun ω => by
      rw [Real.norm_eq_abs, abs_of_nonneg (hIb ω).1]
      exact (hIb ω).2
  have hJn : ∀ᵐ ω ∂P, ‖1 - I ω‖ ≤ (1 : ℝ) :=
    Filter.Eventually.of_forall fun ω => by
      rw [Real.norm_eq_abs, abs_of_nonneg (sub_nonneg.mpr (hIb ω).2)]
      linarith [(hIb ω).1]
  have hIi : Integrable I P := by
    apply integrable_of_bounded (μ := P)
      hI.stronglyMeasurable.aestronglyMeasurable (K := 1)
    exact Filter.Eventually.of_forall fun ω => by
      rw [abs_of_nonneg (hIb ω).1]
      exact (hIb ω).2
  have hIg : Integrable (fun x => I x * g x) P :=
    hg.bdd_mul hI.stronglyMeasurable.aestronglyMeasurable hIn
  have hJg : Integrable (fun x => (1 - I x) * g x) P :=
    hg.bdd_mul (measurable_const.sub hI).stronglyMeasurable.aestronglyMeasurable
      hJn
  exact AutoEIF.ComplementaryConditionalBranches.integral_selected_mixture_eq_integral_weighted_condExp
    hm (affinePath P s t) I g δ hδ
    (integrable_affinePath_of_integrable P hIi hM hs hsb ht)
    (Filter.Eventually.of_forall hIb)
    (integrable_affinePath_of_integrable P hIg hM hs hsb ht)
    (integrable_affinePath_of_integrable P hJg hM hs hsb ht)

/-! ### The derivative of the moving-weight mixture source -/

/-- **Derivative of the outer average of a MOVING-WEIGHT conditional mixture.**

The differentiated curve carries no frozen object: at each `t` the two arm
means, the two mixture weights and the outer averaging measure are all read at
`affinePath P s t`. The rate is returned in the tilted-weight moment alphabet
`A, B, D, C`; it is NOT a representer, and no centering, pairing or efficiency
statement is made. The denominator lower bound needed by the reused kernel is
supplied by `tiltedWeight_bounds`, so NO propensity-overlap hypothesis appears:
`l` bounds the WEIGHT, not the conditional selection mass. Only `g` is assumed
integrable, and the selection bounds are pointwise because they must survive a
change of measure. -/
theorem hasDerivAt_movingMixtureWeight_affine {m : MeasurableSpace Ω}
    (hm : m ≤ m₀) (P : Measure[m₀] Ω) [IsProbabilityMeasure P]
    (I g s : Ω → ℝ) (δ : ℝ) (hδ : 0 < δ)
    {l K : ℝ} (hl : 0 < l) (hl₁ : l ≤ 1) (hlδ : l ≤ δ)
    (hK₁ : 1 ≤ K) (hKδ : δ ≤ K)
    (hI : Measurable[m₀] I) (hIb : ∀ ω, 0 ≤ I ω ∧ I ω ≤ 1)
    (hg : Integrable g P)
    {M : ℝ} (hM : 0 < M) (hs : Measurable[m₀] s) (hsb : ∀ ω, |s ω| ≤ M)
    (hsmean : ∫ ω, s ω ∂P = 0) :
    let A := P[fun ω => (δ * I ω + (1 - I ω)) * g ω | m]
    let B := P[fun ω => (δ * I ω + (1 - I ω)) * g ω * s ω | m]
    let D := P[fun ω => δ * I ω + (1 - I ω) | m]
    let C := P[fun ω => (δ * I ω + (1 - I ω)) * s ω | m]
    HasDerivAt
      (fun t : ℝ => ∫ x,
        (((affinePath P s t)[fun y => I y * g y | m]) x /
            ((affinePath P s t)[I | m]) x) *
          (δ * ((affinePath P s t)[I | m]) x /
            (δ * ((affinePath P s t)[I | m]) x +
              (1 - ((affinePath P s t)[I | m]) x))) +
        (((affinePath P s t)[fun y => (1 - I y) * g y | m]) x /
            (1 - ((affinePath P s t)[I | m]) x)) *
          ((1 - ((affinePath P s t)[I | m]) x) /
            (δ * ((affinePath P s t)[I | m]) x +
              (1 - ((affinePath P s t)[I | m]) x))) ∂(affinePath P s t))
      (∫ ω, s ω * A ω / D ω + B ω / D ω -
        A ω * C ω / (D ω)^2 ∂P) 0 := by
  dsimp only
  have hK : 0 < K := lt_of_lt_of_le zero_lt_one hK₁
  have hw : Measurable[m₀] fun ω => δ * I ω + (1 - I ω) :=
    measurable_tiltedWeight hI
  have hwb : ∀ ω, l ≤ δ * I ω + (1 - I ω) ∧ δ * I ω + (1 - I ω) ≤ K :=
    fun ω => tiltedWeight_bounds hl₁ hlδ hK₁ hKδ hIb ω
  have hwn : ∀ᵐ ω ∂P, ‖δ * I ω + (1 - I ω)‖ ≤ K :=
    Filter.Eventually.of_forall fun ω => by
      rw [Real.norm_eq_abs, abs_of_nonneg (hl.le.trans (hwb ω).1)]
      exact (hwb ω).2
  have hwg : Integrable (fun ω => (δ * I ω + (1 - I ω)) * g ω) P :=
    hg.bdd_mul hw.stronglyMeasurable.aestronglyMeasurable hwn
  have hd :=
    AutoEIF.PositiveWeightedMeanSource.hasDerivAt_positiveWeightedMean_affine
      hm P (fun ω => δ * I ω + (1 - I ω)) g s hw hl hK hwb hwg hM hs hsb hsmean
  dsimp only at hd
  refine hd.congr_of_eventuallyEq ?_
  filter_upwards [Metric.ball_mem_nhds (0 : ℝ) (by positivity : 0 < 1 / M)]
    with t ht
  have ht' : |t| < 1 / M := by simpa [Real.dist_eq] using ht
  exact integral_mixture_eq_tiltedWeight_affinePath hm P I g s δ hδ hI hIb hg
    hM hs hsb ht'

/-- The same derivative with the two-sided weight bound instantiated at the
sharpest law-free choice, so that `0 < δ` is the only premise on the mixture
parameter. The lower bound `min 1 δ` is strictly positive for every `δ > 0`,
which is the precise sense in which this family needs no overlap. -/
theorem hasDerivAt_movingMixtureWeight_affine_of_pos {m : MeasurableSpace Ω}
    (hm : m ≤ m₀) (P : Measure[m₀] Ω) [IsProbabilityMeasure P]
    (I g s : Ω → ℝ) (δ : ℝ) (hδ : 0 < δ)
    (hI : Measurable[m₀] I) (hIb : ∀ ω, 0 ≤ I ω ∧ I ω ≤ 1)
    (hg : Integrable g P)
    {M : ℝ} (hM : 0 < M) (hs : Measurable[m₀] s) (hsb : ∀ ω, |s ω| ≤ M)
    (hsmean : ∫ ω, s ω ∂P = 0) :
    let A := P[fun ω => (δ * I ω + (1 - I ω)) * g ω | m]
    let B := P[fun ω => (δ * I ω + (1 - I ω)) * g ω * s ω | m]
    let D := P[fun ω => δ * I ω + (1 - I ω) | m]
    let C := P[fun ω => (δ * I ω + (1 - I ω)) * s ω | m]
    HasDerivAt
      (fun t : ℝ => ∫ x,
        (((affinePath P s t)[fun y => I y * g y | m]) x /
            ((affinePath P s t)[I | m]) x) *
          (δ * ((affinePath P s t)[I | m]) x /
            (δ * ((affinePath P s t)[I | m]) x +
              (1 - ((affinePath P s t)[I | m]) x))) +
        (((affinePath P s t)[fun y => (1 - I y) * g y | m]) x /
            (1 - ((affinePath P s t)[I | m]) x)) *
          ((1 - ((affinePath P s t)[I | m]) x) /
            (δ * ((affinePath P s t)[I | m]) x +
              (1 - ((affinePath P s t)[I | m]) x))) ∂(affinePath P s t))
      (∫ ω, s ω * A ω / D ω + B ω / D ω -
        A ω * C ω / (D ω)^2 ∂P) 0 :=
  hasDerivAt_movingMixtureWeight_affine hm P I g s δ hδ
    (lt_min zero_lt_one hδ) (min_le_left 1 δ) (min_le_right 1 δ)
    (le_max_left 1 δ) (le_max_right 1 δ) hI hIb hg hM hs hsb hsmean

end AutoEIF.MovingMixtureWeightSource
