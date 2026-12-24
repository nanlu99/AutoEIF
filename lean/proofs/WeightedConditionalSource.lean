import AutoEIF.ComplementaryConditionalBranches
import Mathlib.MeasureTheory.Function.ConditionalExpectation.PullOut

/-!
# Weighted conditional mixtures with arbitrary regression versions

For each argument law Q separately, nested conditional regression equations
imply conditional MOMENT identities. These identify the weighted mixture with
the fixed-observation positive-weight conditional ratio, including cells where
either arm has zero conditional mass. Individual arm versions are never equated
to a totalized ratio on those cells.

The binary hypothesis supplies the complementary-branch interpretation.
Outcome integrability is supplied through the two arm products; together these
imply integrability of g. Global integrability of the arbitrary versions u1/u0
is not assumed. Their selected products are integrable by their conditional
regression equations. No propensity overlap, derivative, candidate correctness,
or source-equality hypothesis is assumed.

This is a single-law source identity, including its ambient outer integral.
It is not a covariate-marginal pullback, a law-path theorem, an original-input
binding, or an EIF certificate. Once the original source denotation and local
path hypotheses are bound, its RHS is the source of the theorem
PositiveWeightedMeanSource.hasDerivAt_positiveWeightedMean_affine, with fixed
w = delta * I + (1 - I). No moving intermediate is frozen by this identity.
-/

open MeasureTheory

namespace AutoEIF.WeightedConditionalSource

variable {Ω : Type*} {m₀ : MeasurableSpace Ω}

/-- Tower plus pull-out identifies a selected conditional moment, without
dividing by the selection mass. Integrability of the selected regression
product follows from the nuisance equation itself. The explicit outcome
integrability premise records the supported conditional-expectation domain. -/
theorem selected_moment_of_nested_regression
    {m n : MeasurableSpace Ω} (hmn : m ≤ n) (hn : n ≤ m₀)
    (Q : Measure[m₀] Ω) [IsFiniteMeasure Q]
    (I g u : Ω → ℝ) (hI : Integrable I Q)
    (_hIg : Integrable (fun x => I x * g x) Q)
    (hu : StronglyMeasurable[m] u)
    (hreg : Q[fun x => I x * g x | n] =ᵐ[Q] fun x => I x * u x) :
    Q[fun x => I x * g x | m] =ᵐ[Q]
      fun x => (Q[I | m]) x * u x := by
  have hIu : Integrable (fun x => I x * u x) Q :=
    integrable_condExp.congr hreg
  calc
    Q[fun x => I x * g x | m] =ᵐ[Q]
        Q[Q[fun x => I x * g x | n] | m] :=
      (condExp_condExp_of_le hmn hn).symm
    _ =ᵐ[Q] Q[fun x => I x * u x | m] := condExp_congr_ae hreg
    _ =ᵐ[Q] fun x => (Q[I | m]) x * u x := by
      simpa only [Pi.mul_apply] using
        (condExp_mul_of_stronglyMeasurable_right hu hIu hI)

/-- The original version-based complementary mixture equals the canonical
positive-weight conditional ratio. The two nested nuisance equations and the
propensity equation all use the SAME argument law Q. -/
theorem branch_mixture_eq_weighted_condExp
    {m n : MeasurableSpace Ω} (hmn : m ≤ n) (hn : n ≤ m₀)
    (Q : Measure[m₀] Ω) [IsFiniteMeasure Q]
    (I g p u₁ u₀ : Ω → ℝ) (δ : ℝ) (hδ : 0 < δ)
    (hI : Integrable I Q)
    (hIbinary : ∀ᵐ x ∂Q, I x = 0 ∨ I x = 1)
    (hIg : Integrable (fun x => I x * g x) Q)
    (hJg : Integrable (fun x => (1 - I x) * g x) Q)
    (hu₁ : StronglyMeasurable[m] u₁)
    (hu₀ : StronglyMeasurable[m] u₀)
    (hp : Q[I | m] =ᵐ[Q] p)
    (hreg₁ : Q[fun x => I x * g x | n] =ᵐ[Q] fun x => I x * u₁ x)
    (hreg₀ : Q[fun x => (1 - I x) * g x | n] =ᵐ[Q]
      fun x => (1 - I x) * u₀ x) :
    ∀ᵐ x ∂Q,
      u₁ x * (δ * p x / (δ * p x + (1 - p x))) +
        u₀ x * ((1 - p x) / (δ * p x + (1 - p x))) =
      (Q[fun y => (δ * I y + (1 - I y)) * g y | m]) x /
        (Q[fun y => δ * I y + (1 - I y) | m]) x := by
  have hm : m ≤ m₀ := hmn.trans hn
  have hJ : Integrable (fun x => 1 - I x) Q :=
    (integrable_const (1 : ℝ)).sub hI
  have hb := ComplementaryConditionalBranches.bounds_of_binary hIbinary
  have hInonneg : ∀ᵐ x ∂Q, 0 ≤ I x := by
    filter_upwards [hb] with x hx
    exact hx.1
  have hJnonneg : ∀ᵐ x ∂Q, 0 ≤ 1 - I x := by
    filter_upwards [hb] with x hx
    exact sub_nonneg.mpr hx.2
  have hsub : Q[fun x => 1 - I x | m] =ᵐ[Q]
      Q[fun _ => (1 : ℝ) | m] - Q[I | m] :=
    condExp_sub (integrable_const (1 : ℝ)) hI m
  have hconst : Q[fun _ => (1 : ℝ) | m] = fun _ => (1 : ℝ) :=
    condExp_const (μ := Q) hm 1
  have hcomp : ∀ᵐ x ∂Q,
      (Q[fun y => 1 - I y | m]) x = 1 - (Q[I | m]) x := by
    filter_upwards [hsub] with x hx
    rw [hx]
    simp only [Pi.sub_apply, hconst]
  have hm₁ := selected_moment_of_nested_regression hmn hn Q I g u₁
    hI hIg hu₁ hreg₁
  have hm₀ := selected_moment_of_nested_regression hmn hn Q
    (fun x => 1 - I x) g u₀ hJ hJg hu₀ hreg₀
  have hc₁ := ConditionalWeightedSupport.condExp_mul_eq_condExp_mul_div
    hm Q I g hI hInonneg hIg
  have hc₀ := ConditionalWeightedSupport.condExp_mul_eq_condExp_mul_div
    hm Q (fun x => 1 - I x) g hJ hJnonneg hJg
  have hcanonical :=
    ComplementaryConditionalBranches.complementary_branch_eq_weighted_condExp
      hm Q I g δ hδ hI hIbinary hIg hJg
  filter_upwards [hp, hcomp, hm₁, hm₀, hc₁, hc₀, hcanonical]
    with x hp' hcomp' hm₁' hm₀' hc₁' hc₀' hcanonical'
  rw [hcomp'] at hm₀' hc₀'
  rw [← hp']
  calc
    _ = (δ * (Q[fun y => I y * g y | m]) x +
          (Q[fun y => (1 - I y) * g y | m]) x) /
          (δ * (Q[I | m]) x + (1 - (Q[I | m]) x)) :=
      ComplementaryConditionalBranches.mixture_eq_weighted_ratio
        δ ((Q[I | m]) x) ((Q[fun y => I y * g y | m]) x)
        ((Q[fun y => (1 - I y) * g y | m]) x)
        (u₁ x) (u₀ x) hm₁' hm₀'
    _ = ((Q[fun y => I y * g y | m]) x / (Q[I | m]) x) *
          (δ * (Q[I | m]) x / (δ * (Q[I | m]) x + (1 - (Q[I | m]) x))) +
        ((Q[fun y => (1 - I y) * g y | m]) x / (1 - (Q[I | m]) x)) *
          ((1 - (Q[I | m]) x) /
            (δ * (Q[I | m]) x + (1 - (Q[I | m]) x))) :=
      (ComplementaryConditionalBranches.mixture_eq_weighted_ratio
        δ ((Q[I | m]) x) ((Q[fun y => I y * g y | m]) x)
        ((Q[fun y => (1 - I y) * g y | m]) x)
        ((Q[fun y => I y * g y | m]) x / (Q[I | m]) x)
        ((Q[fun y => (1 - I y) * g y | m]) x / (1 - (Q[I | m]) x))
        hc₁' hc₀').symm
    _ = _ := hcanonical'

/-- Aggregate the proved identity under its same argument law. No source
equality is supplied as a premise and no arm version is divided by propensity. -/
theorem integral_branch_mixture_eq_weighted_condExp
    {m n : MeasurableSpace Ω} (hmn : m ≤ n) (hn : n ≤ m₀)
    (Q : Measure[m₀] Ω) [IsFiniteMeasure Q]
    (I g p u₁ u₀ : Ω → ℝ) (δ : ℝ) (hδ : 0 < δ)
    (hI : Integrable I Q)
    (hIbinary : ∀ᵐ x ∂Q, I x = 0 ∨ I x = 1)
    (hIg : Integrable (fun x => I x * g x) Q)
    (hJg : Integrable (fun x => (1 - I x) * g x) Q)
    (hu₁ : StronglyMeasurable[m] u₁)
    (hu₀ : StronglyMeasurable[m] u₀)
    (hp : Q[I | m] =ᵐ[Q] p)
    (hreg₁ : Q[fun x => I x * g x | n] =ᵐ[Q] fun x => I x * u₁ x)
    (hreg₀ : Q[fun x => (1 - I x) * g x | n] =ᵐ[Q]
      fun x => (1 - I x) * u₀ x) :
    (∫ x, u₁ x * (δ * p x / (δ * p x + (1 - p x))) +
        u₀ x * ((1 - p x) / (δ * p x + (1 - p x))) ∂Q) =
      ∫ x, (Q[fun y => (δ * I y + (1 - I y)) * g y | m]) x /
        (Q[fun y => δ * I y + (1 - I y) | m]) x ∂Q :=
  integral_congr_ae
    (branch_mixture_eq_weighted_condExp hmn hn Q I g p u₁ u₀ δ hδ
      hI hIbinary hIg hJg hu₁ hu₀ hp hreg₁ hreg₀)

/-- At unit tilt the SAME original branch source equals the outcome mean.
This specializes the generic source identity, not a substituted mean input. -/
theorem integral_branch_mixture_at_one
    {m n : MeasurableSpace Ω} (hmn : m ≤ n) (hn : n ≤ m₀)
    (Q : Measure[m₀] Ω) [IsFiniteMeasure Q]
    (I g p u₁ u₀ : Ω → ℝ)
    (hI : Integrable I Q)
    (hIbinary : ∀ᵐ x ∂Q, I x = 0 ∨ I x = 1)
    (hIg : Integrable (fun x => I x * g x) Q)
    (hJg : Integrable (fun x => (1 - I x) * g x) Q)
    (hu₁ : StronglyMeasurable[m] u₁)
    (hu₀ : StronglyMeasurable[m] u₀)
    (hp : Q[I | m] =ᵐ[Q] p)
    (hreg₁ : Q[fun x => I x * g x | n] =ᵐ[Q] fun x => I x * u₁ x)
    (hreg₀ : Q[fun x => (1 - I x) * g x | n] =ᵐ[Q]
      fun x => (1 - I x) * u₀ x) :
    (∫ x, u₁ x * (1 * p x / (1 * p x + (1 - p x))) +
        u₀ x * ((1 - p x) / (1 * p x + (1 - p x))) ∂Q) =
      ∫ x, g x ∂Q := by
  have he := integral_branch_mixture_eq_weighted_condExp hmn hn Q I g p u₁ u₀
    1 (by norm_num) hI hIbinary hIg hJg hu₁ hu₀ hp hreg₁ hreg₀
  have hw : (fun y => (1 : ℝ) * I y + (1 - I y)) = fun _ => (1 : ℝ) := by
    funext y
    ring
  have hwg : (fun y => ((1 : ℝ) * I y + (1 - I y)) * g y) = g := by
    funext y
    ring
  rw [hwg, hw, condExp_const (hmn.trans hn) (1 : ℝ)] at he
  simp only [div_one] at he
  exact he.trans (integral_condExp (hmn.trans hn))

end AutoEIF.WeightedConditionalSource
