import Mathlib.MeasureTheory.Function.ConditionalExpectation.Indicator
import Mathlib.Tactic

/-!
# Conditional weighted support, without overlap

For a finite measure Q and a sub-sigma-algebra m, a nonnegative integrable
weight I vanishes Q-a.e. on the m-measurable set where Q[I | m] is zero.
The conditional-expectation locality theorem then transfers this
zero set to Q[I * g | m], even for a signed, unbounded g.

The weighted-outcome integrability premise keeps the public statement in
the usual conditional-expectation domain. Mathlib's locality lemma itself
also covers its totalized zero definition outside that domain; this file
does not use that convention to claim an unsupported source derivative.

Each statement is about one argument measure Q. It does not assert a common
null set for a family of laws, model-path legality, a branch-source identity,
or an influence-function formula. Finite measures include probability laws;
no strictly positive conditional propensity, bounded g, or L2 premise is used.
-/

open MeasureTheory

namespace AutoEIF.ConditionalWeightedSupport

variable {Ω : Type*} {m₀ : MeasurableSpace Ω}

/-- A selected weighted moment has no conditional mass where its nonnegative
weight has zero conditional mass. The outcome may have either sign. -/
theorem condExp_mul_eq_zero_on_condExp_zero
    {m : MeasurableSpace Ω} (hm : m ≤ m₀)
    (Q : Measure[m₀] Ω) [IsFiniteMeasure Q]
    (I g : Ω → ℝ) (hI : Integrable I Q)
    (hInonneg : ∀ᵐ ω ∂Q, 0 ≤ I ω)
    (_hIg : Integrable (fun ω => I ω * g ω) Q) :
    ∀ᵐ ω ∂Q, (Q[I | m]) ω = 0 →
      (Q[fun x => I x * g x | m]) ω = 0 := by
  let Z : Set Ω := (Q[I | m]) ⁻¹' {0}
  have hZm : MeasurableSet[m] Z :=
    (stronglyMeasurable_condExp (μ := Q) (m := m) (f := I)).measurable
      (measurableSet_singleton (0 : ℝ))
  have hCEzero : (∫ ω in Z, (Q[I | m]) ω ∂Q) = 0 := by
    calc
      _ = ∫ _ in Z, (0 : ℝ) ∂Q :=
        setIntegral_congr_fun (hm Z hZm) (by
          intro ω hω
          simpa only [Z, Set.mem_preimage, Set.mem_singleton_iff] using hω)
      _ = 0 := by simp
  have hIZ : I =ᵐ[Q.restrict Z] 0 := by
    apply (integral_eq_zero_iff_of_nonneg_ae
      (ae_restrict_of_ae hInonneg) hI.integrableOn).mp
    exact (setIntegral_condExp hm hI hZm).symm.trans hCEzero
  have hIgZ : (fun ω => I ω * g ω) =ᵐ[Q.restrict Z] 0 := by
    filter_upwards [hIZ] with ω hω
    change I ω = 0 at hω
    change I ω * g ω = 0
    rw [hω, zero_mul]
  have hNZ : Q[fun x => I x * g x | m] =ᵐ[Q.restrict Z] 0 :=
    condExp_ae_eq_restrict_zero hZm hIgZ
  filter_upwards [ae_imp_of_ae_restrict hNZ] with ω hω
  intro hzero
  apply hω
  simpa only [Z, Set.mem_preimage, Set.mem_singleton_iff] using hzero

/-- Cancel the conditional weight using total real division, including
zero-propensity cells. No positive lower bound is required. -/
theorem condExp_mul_eq_condExp_mul_div
    {m : MeasurableSpace Ω} (hm : m ≤ m₀)
    (Q : Measure[m₀] Ω) [IsFiniteMeasure Q]
    (I g : Ω → ℝ) (hI : Integrable I Q)
    (hInonneg : ∀ᵐ ω ∂Q, 0 ≤ I ω)
    (hIg : Integrable (fun ω => I ω * g ω) Q) :
    Q[fun x => I x * g x | m] =ᵐ[Q]
      fun ω => (Q[I | m]) ω *
        ((Q[fun x => I x * g x | m]) ω / (Q[I | m]) ω) := by
  filter_upwards [condExp_mul_eq_zero_on_condExp_zero hm Q I g hI hInonneg hIg]
    with ω hω
  exact (mul_div_cancel_of_imp' hω).symm

end AutoEIF.ConditionalWeightedSupport
