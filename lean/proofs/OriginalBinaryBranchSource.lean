import AutoEIF.WeightedBranchSourcePath

/-!
Original binary-arm SOURCE adapter, built on `WeightedBranchSourcePath`.

The definition retains pi = E_Q[A|sigma(X)] and BOTH literal event ratios.
It is law-indexed throughout. The theorem takes no nuisance correctness,
source equality, derivative, candidate or overlap premise. Pointwise binary
A matches the IPSILaw contract; an a.e.-binary extension is separate.
This is a source-to-moment-rate theorem, not a certificate for the original estimand.
-/

open MeasureTheory
open scoped ENNReal Topology
open AutoEIF.CondExpPath

namespace AutoEIF.OriginalBinaryBranchSource

variable {Ω : Type*} {m₀ : MeasurableSpace Ω}

noncomputable def event (A : Ω → ℝ) (a : ℝ) : Ω → ℝ :=
  fun x => if A x = a then 1 else 0

noncomputable def source (Q : Measure[m₀] Ω) (X A Y : Ω → ℝ) (δ : ℝ) : ℝ :=
  let m := MeasurableSpace.comap X (inferInstance : MeasurableSpace ℝ)
  let p := Q[A | m]
  let u₁ := fun x => (Q[fun y => event A 1 y * Y y | m]) x /
    (Q[event A 1 | m]) x
  let u₀ := fun x => (Q[fun y => event A 0 y * Y y | m]) x /
    (Q[event A 0 | m]) x
  ∫ x, u₁ x * (δ * p x / (δ * p x + (1 - p x))) +
    u₀ x * ((1 - p x) / (δ * p x + (1 - p x))) ∂Q

theorem event_one_eq (A : Ω → ℝ) (hA : ∀ x, A x = 0 ∨ A x = 1) :
    event A 1 = A := by
  funext x
  rcases hA x with hx | hx <;> simp [event, hx]

theorem event_zero_eq (A : Ω → ℝ) (hA : ∀ x, A x = 0 ∨ A x = 1) :
    event A 0 = fun x => 1 - A x := by
  funext x
  rcases hA x with hx | hx <;> simp [event, hx]

/-- The source's actual two event denominators are retained until the
same-law conditional-complement identity is proved. -/
theorem source_eq_weighted
    (Q : Measure[m₀] Ω) [IsFiniteMeasure Q] (X A Y : Ω → ℝ) (δ : ℝ)
    (hX : Measurable X) (hδ : 0 < δ)
    (hA : Integrable A Q) (hAb : ∀ x, A x = 0 ∨ A x = 1)
    (hAY : Integrable (fun x => A x * Y x) Q)
    (hJY : Integrable (fun x => (1 - A x) * Y x) Q) :
    source Q X A Y δ =
      let m := MeasurableSpace.comap X (inferInstance : MeasurableSpace ℝ)
      ∫ x, (Q[fun y => (δ * A y + (1 - A y)) * Y y | m]) x /
        (Q[fun y => δ * A y + (1 - A y) | m]) x ∂Q := by
  let m := MeasurableSpace.comap X (inferInstance : MeasurableSpace ℝ)
  have hm : m ≤ m₀ := hX.comap_le
  have hsub : Q[fun x => 1 - A x | m] =ᵐ[Q]
      Q[fun _ => (1 : ℝ) | m] - Q[A | m] :=
    condExp_sub (integrable_const (1 : ℝ)) hA m
  have hconst : Q[fun _ => (1 : ℝ) | m] = fun _ => (1 : ℝ) :=
    condExp_const (μ := Q) hm 1
  have hc : ∀ᵐ x ∂Q, (Q[fun y => 1 - A y | m]) x = 1 - (Q[A | m]) x := by
    filter_upwards [hsub] with x hx
    rw [hx]
    simp only [Pi.sub_apply, hconst]
  have hb := ComplementaryConditionalBranches.complementary_branch_eq_weighted_condExp
    hm Q A Y δ hδ hA (Filter.Eventually.of_forall hAb) hAY hJY
  unfold source
  rw [event_one_eq A hAb, event_zero_eq A hAb]
  apply integral_congr_ae
  filter_upwards [hc, hb] with x hc' hb'
  change ((Q[fun y => A y * Y y | m]) x / (Q[A | m]) x) *
      (δ * (Q[A | m]) x / (δ * (Q[A | m]) x + (1 - (Q[A | m]) x))) +
    ((Q[fun y => (1 - A y) * Y y | m]) x /
      (Q[fun y => 1 - A y | m]) x) *
      ((1 - (Q[A | m]) x) / (δ * (Q[A | m]) x + (1 - (Q[A | m]) x))) = _
  rw [hc']
  exact hb'

/-- Unit tilt simplifies the SAME branch source; it does not replace the
input with an independently declared outcome-mean target. -/
theorem source_at_one
    (Q : Measure[m₀] Ω) [IsFiniteMeasure Q] (X A Y : Ω → ℝ)
    (hX : Measurable X) (hA : Integrable A Q)
    (hAb : ∀ x, A x = 0 ∨ A x = 1)
    (hAY : Integrable (fun x => A x * Y x) Q)
    (hJY : Integrable (fun x => (1 - A x) * Y x) Q) :
    source Q X A Y 1 = ∫ x, Y x ∂Q := by
  have he := source_eq_weighted Q X A Y 1 hX (by norm_num) hA hAb hAY hJY
  have hw : (fun x => (1 : ℝ) * A x + (1 - A x)) = fun _ => (1 : ℝ) := by
    funext x
    ring
  have hwY : (fun x => ((1 : ℝ) * A x + (1 - A x)) * Y x) = Y := by
    funext x
    ring
  dsimp only at he
  rw [hwY, hw, condExp_const hX.comap_le (1 : ℝ)] at he
  simp only [div_one] at he
  exact he.trans (integral_condExp hX.comap_le)

/-- Original-coordinate canonical source derivative. All three conditional
objects and the outer integral use the same current law; delta stays fixed. -/
theorem hasDerivAt_source_affine
    (P : Measure[m₀] Ω) [IsProbabilityMeasure P]
    (X A Y s : Ω → ℝ) (δ : ℝ)
    (hX : Measurable X) (hA : Measurable A)
    (hAb : ∀ x, A x = 0 ∨ A x = 1) (hδ : 0 < δ)
    (hAY : Integrable (fun x => A x * Y x) P)
    (hJY : Integrable (fun x => (1 - A x) * Y x) P)
    {M : ℝ} (hM : 0 < M) (hs : Measurable s)
    (hsb : ∀ x, |s x| ≤ M) (hsmean : ∫ x, s x ∂P = 0) :
    let m := MeasurableSpace.comap X (inferInstance : MeasurableSpace ℝ)
    let w := fun x => δ * A x + (1 - A x)
    let N := P[fun x => w x * Y x | m]
    let B := P[fun x => w x * Y x * s x | m]
    let D := P[w | m]
    let C := P[fun x => w x * s x | m]
    HasDerivAt (fun t : ℝ => source (affinePath P s t) X A Y δ)
      (∫ x, s x * N x / D x + B x / D x - N x * C x / (D x)^2 ∂P) 0 := by
  dsimp only
  let m := MeasurableSpace.comap X (inferInstance : MeasurableSpace ℝ)
  let w : Ω → ℝ := fun x => δ * A x + (1 - A x)
  have hm : m ≤ m₀ := hX.comap_le
  -- The weight is ambient-measurable; the local comap m is only for conditioning.
  have hw : Measurable[m₀] w :=
    (measurable_const.mul hA).add (measurable_const.sub hA)
  have hl : 0 < min (1 : ℝ) δ := lt_min_iff.mpr ⟨by norm_num, hδ⟩
  have hK : 0 < max (1 : ℝ) δ :=
    lt_of_lt_of_le (by norm_num : (0 : ℝ) < 1) (le_max_left 1 δ)
  have hwb : ∀ x, min (1 : ℝ) δ ≤ w x ∧ w x ≤ max (1 : ℝ) δ := by
    intro x
    dsimp only [w]
    rcases hAb x with hx | hx
    · simp only [hx, mul_zero, sub_zero, zero_add]
      exact ⟨min_le_left 1 δ, le_max_left 1 δ⟩
    · simp only [hx, mul_one, sub_self, add_zero]
      exact ⟨min_le_right 1 δ, le_max_right 1 δ⟩
  have hwY : Integrable (fun x => w x * Y x) P := by
    refine ((hAY.const_mul δ).add hJY).congr ?_
    exact Filter.Eventually.of_forall fun x => by
      change δ * (A x * Y x) + (1 - A x) * Y x =
        (δ * A x + (1 - A x)) * Y x
      ring
  have hd := PositiveWeightedMeanSource.hasDerivAt_positiveWeightedMean_affine
    hm P w Y s hw hl hK hwb hwY hM hs hsb hsmean
  dsimp only at hd
  have hAnorm : ∀ x, |A x| ≤ 1 := by
    intro x
    rcases hAb x with hx | hx <;> simp [hx]
  apply hd.congr_of_eventuallyEq
  filter_upwards [Metric.ball_mem_nhds (0 : ℝ) (by positivity : 0 < 1 / M)]
    with t ht
  have ht' : |t| < 1 / M := by simpa [Real.dist_eq] using ht
  have hpos : ∀ x, 0 ≤ 1 + t * s x :=
    fun x => (affine_density_pos hM hsb ht' x).le
  letI : IsFiniteMeasure (affinePath P s t) := isFiniteMeasure_affinePath P s hsb t
  have hAi : Integrable A (affinePath P s t) :=
    integrable_of_bounded hA.stronglyMeasurable.aestronglyMeasurable
      (Filter.Eventually.of_forall hAnorm)
  have hAYt := WeightedBranchSourcePath.integrable_affinePath_of_integrable
    P s (fun x => A x * Y x) t hs hsb hpos hAY
  have hJYt := WeightedBranchSourcePath.integrable_affinePath_of_integrable
    P s (fun x => (1 - A x) * Y x) t hs hsb hpos hJY
  exact source_eq_weighted (affinePath P s t) X A Y δ hX hδ hAi hAb hAYt hJYt

/-- Algebra needed to attach the source-derived weighted representer to the
retained branch expression. It is valid even at p=0 and p=1; only the combined
positive-weight denominator must be nonzero. This is not an IR binding. -/
theorem weighted_representer_eq_branch (a y p u₁ u₀ δ : ℝ)
    (hD : δ * p + (1 - p) ≠ 0) :
    let D := δ * p + (1 - p)
    let v := (δ * p * u₁ + (1 - p) * u₀) / D
    v + (δ * a + (1 - a)) * (y - v) / D =
      δ * a * (y - u₁) / D + (1 - a) * (y - u₀) / D +
        δ * (u₁ - u₀) * (a - p) / D^2 + v := by
  dsimp only
  field_simp [hD] <;> ring

end AutoEIF.OriginalBinaryBranchSource
