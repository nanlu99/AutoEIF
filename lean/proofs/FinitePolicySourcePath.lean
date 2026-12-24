import AutoEIF.CondExpPath
import Mathlib.MeasureTheory.Measure.Decomposition.RadonNikodym

/-!
# Actual marginal-law ratios along a finite-policy affine path

`marginalDensity hm P Q` is the real Radon--Nikodym derivative of the
restriction of Q to a history sigma algebra, relative to the same restriction
of baseline P. It is NOT defined to be a conditional-score formula. The first
two theorems derive that formula from equality of the actual restricted laws.

`updatedWeight` updates a fixed baseline policy/behaviour weight W by the ratio
of the actual before-action and after-action marginal densities. The H1
(one-step source) and H2 (two-step source) integral identities below therefore move both marginal laws and the outer law.
They do not assume a source equality, derivative, or candidate identity.

This is a relative-marginal source component, only used here on positive
affine tilts. To identify W with the original coordinate-density source, a
caller must still bind the history sigma algebras and W = pi_e * f_before /
f_after, and reconcile coordinate reference densities with these restricted-law
RN derivatives. No global equality for arbitrary, possibly singular Q is
claimed. Nor is a coordinate-density bridge, derivative, L1/L2 result, Markov
path legality, efficiency, or certificate claim made here. W must NOT be
manufactured from a candidate or derivative. The evaluation policy stays fixed.

The identities require no uniform propensity lower bound. Positivity is only
that of a bounded affine tilt on |t| < 1/M. Mean-zero scores additionally make
these tilts probability measures, using the probability-path lemma;
normalization is not needed for the measure identities themselves. Equalities
of RN versions are for each fixed t, not a common null set over all t. Integrals
are Lean's total Bochner integrals; integrability/differentiation is separate.
-/

open MeasureTheory
open scoped ENNReal
open AutoEIF.CondExpPath

namespace AutoEIF.FinitePolicySourcePath

variable {Ω : Type*} {m₀ : MeasurableSpace Ω}

/-- Restrict the ACTUAL tilted law to a history sigma algebra. Its density is
derived by equality on all history-measurable sets, not posited as a premise. -/
theorem trim_affinePath_eq_withDensity {m : MeasurableSpace Ω} (hm : m ≤ m₀)
    (P : Measure[m₀] Ω) [IsProbabilityMeasure P] (s : Ω → ℝ)
    {M : ℝ} (hM : 0 < M) (hs : Measurable[m₀] s) (hsb : ∀ ω, |s ω| ≤ M)
    {t : ℝ} (ht : |t| < 1 / M) :
    (affinePath P s t).trim hm =
      (P.trim hm).withDensity (fun ω => ENNReal.ofReal (1 + t * (P[s | m]) ω)) := by
  have hsi : Integrable s P := integrable_of_bounded
    hs.stronglyMeasurable.aestronglyMeasurable (Filter.Eventually.of_forall hsb)
  have hci : Integrable (P[s | m]) P := integrable_condExp
  have hdi : Integrable (fun ω => 1 + t * s ω) P :=
    (integrable_const 1).add (hsi.const_mul t)
  have hdci : Integrable (fun ω => 1 + t * (P[s | m]) ω) P :=
    (integrable_const 1).add (hci.const_mul t)
  have hdp : ∀ᵐ ω ∂P, 0 ≤ 1 + t * s ω :=
    Filter.Eventually.of_forall (fun ω => (affine_density_pos hM hsb ht ω).le)
  have hdcp : ∀ᵐ ω ∂P, 0 ≤ 1 + t * (P[s | m]) ω :=
    (condExp_denom_pos P hM hsb ht).mono (fun _ h => h.le)
  have hcm : Measurable[m] (fun ω => ENNReal.ofReal (1 + t * (P[s | m]) ω)) :=
    (measurable_const.add
      (measurable_const.mul stronglyMeasurable_condExp.measurable)).ennreal_ofReal
  have htrim : (affinePath P s t).trim hm =
      (affinePath P (P[s | m]) t).trim hm := by
    refine Measure.ext (fun E hE => ?_)
    rw [trim_measurableSet_eq hm hE, trim_measurableSet_eq hm hE]
    unfold affinePath
    rw [withDensity_apply _ (hm E hE), withDensity_apply _ (hm E hE)]
    rw [← ofReal_integral_eq_lintegral_ofReal hdi.restrict (ae_restrict_of_ae hdp),
      ← ofReal_integral_eq_lintegral_ofReal hdci.restrict (ae_restrict_of_ae hdcp)]
    congr 1
    rw [integral_add (integrable_const 1) (hsi.restrict.const_mul t),
      integral_add (integrable_const 1) (hci.restrict.const_mul t),
      integral_const_mul, integral_const_mul, setIntegral_condExp hm hsi hE]
  exact htrim.trans (trim_withDensity hm hcm)

/-- Relative density of an actual argument-law marginal, not a chosen score
formula. A coordinate application uses the sigma algebra of that coordinate. -/
noncomputable def marginalDensity {m : MeasurableSpace Ω} (hm : m ≤ m₀)
    (P Q : Measure[m₀] Ω) : Ω → ℝ :=
  fun ω => ((Q.trim hm).rnDeriv (P.trim hm) ω).toReal

/-- Identify the actual marginal RN density under the baseline law. -/
theorem marginalDensity_affinePath {m : MeasurableSpace Ω} (hm : m ≤ m₀)
    (P : Measure[m₀] Ω) [IsProbabilityMeasure P] (s : Ω → ℝ)
    {M : ℝ} (hM : 0 < M) (hs : Measurable[m₀] s) (hsb : ∀ ω, |s ω| ≤ M)
    {t : ℝ} (ht : |t| < 1 / M) :
    marginalDensity hm P (affinePath P s t) =ᵐ[P]
      fun ω => 1 + t * (P[s | m]) ω := by
  have hcm : Measurable[m] (fun ω => ENNReal.ofReal (1 + t * (P[s | m]) ω)) :=
    (measurable_const.add
      (measurable_const.mul stronglyMeasurable_condExp.measurable)).ennreal_ofReal
  have hrn : ((affinePath P s t).trim hm).rnDeriv (P.trim hm) =ᵐ[P.trim hm]
      (fun ω => ENNReal.ofReal (1 + t * (P[s | m]) ω)) := by
    rw [trim_affinePath_eq_withDensity hm P s hM hs hsb ht]
    exact Measure.rnDeriv_withDensity (P.trim hm) hcm
  have hrnP := ae_of_ae_trim hm hrn
  filter_upwards [hrnP, condExp_denom_pos P hM hsb ht] with ω he hp
  dsimp only [marginalDensity]
  rw [he, ENNReal.toReal_ofReal hp.le]

/-- The fixed baseline policy weight is multiplied by actual before/after
history marginal ratios. No conditional version at Q is frozen at P. -/
noncomputable def updatedWeight {mB mA : MeasurableSpace Ω}
    (hmB : mB ≤ m₀) (hmA : mA ≤ m₀) (P Q : Measure[m₀] Ω)
    (W : Ω → ℝ) : Ω → ℝ :=
  fun ω => W ω * marginalDensity hmB P Q ω / marginalDensity hmA P Q ω

theorem updatedWeight_affinePath {mB mA : MeasurableSpace Ω}
    (hmB : mB ≤ m₀) (hmA : mA ≤ m₀)
    (P : Measure[m₀] Ω) [IsProbabilityMeasure P] (W s : Ω → ℝ)
    {M : ℝ} (hM : 0 < M) (hs : Measurable[m₀] s) (hsb : ∀ ω, |s ω| ≤ M)
    {t : ℝ} (ht : |t| < 1 / M) :
    updatedWeight hmB hmA P (affinePath P s t) W =ᵐ[P]
      fun ω => W ω * (1 + t * (P[s | mB]) ω) / (1 + t * (P[s | mA]) ω) := by
  filter_upwards [marginalDensity_affinePath hmB P s hM hs hsb ht,
    marginalDensity_affinePath hmA P s hM hs hsb ht] with ω hB hA
  simp only [updatedWeight, hB, hA]

/-- H1 relative-marginal policy source, with the outer argument law moving. -/
noncomputable def oneStepSource {mB mA : MeasurableSpace Ω}
    (hmB : mB ≤ m₀) (hmA : mA ≤ m₀) (P : Measure[m₀] Ω)
    (W R : Ω → ℝ) (Q : Measure[m₀] Ω) : ℝ :=
  ∫ ω, R ω * updatedWeight hmB hmA P Q W ω ∂Q

/-- Literal H1 source identity. The source's marginal RN factors were derived
above; this theorem also transforms its actual outer measure. -/
theorem oneStepSource_affinePath {mB mA : MeasurableSpace Ω}
    (hmB : mB ≤ m₀) (hmA : mA ≤ m₀)
    (P : Measure[m₀] Ω) [IsProbabilityMeasure P] (W R s : Ω → ℝ)
    {M : ℝ} (hM : 0 < M) (hs : Measurable[m₀] s) (hsb : ∀ ω, |s ω| ≤ M)
    {t : ℝ} (ht : |t| < 1 / M) :
    oneStepSource hmB hmA P W R (affinePath P s t) =
      ∫ ω, (1 + t * s ω) *
        (R ω * (W ω * (1 + t * (P[s | mB]) ω) / (1 + t * (P[s | mA]) ω))) ∂P := by
  have hw := (affinePath_ac P s t).ae_le
    (updatedWeight_affinePath hmB hmA P W s hM hs hsb ht)
  unfold oneStepSource
  calc
    _ = ∫ ω, R ω * (W ω * (1 + t * (P[s | mB]) ω) /
        (1 + t * (P[s | mA]) ω)) ∂(affinePath P s t) := by
      apply integral_congr_ae
      filter_upwards [hw] with ω he
      rw [he]
    _ = _ := integral_affinePath P s t hs
      (fun ω => (affine_density_pos hM hsb ht ω).le) _

/-- H2 has two actual moving marginal ratios, not a frozen second-stage
behavior policy. Both baseline weights remain fixed policy inputs. -/
noncomputable def twoStepSource {mB₀ mA₀ mB₁ mA₁ : MeasurableSpace Ω}
    (hmB₀ : mB₀ ≤ m₀) (hmA₀ : mA₀ ≤ m₀)
    (hmB₁ : mB₁ ≤ m₀) (hmA₁ : mA₁ ≤ m₀) (P : Measure[m₀] Ω)
    (W₀ W₁ R : Ω → ℝ) (Q : Measure[m₀] Ω) : ℝ :=
  ∫ ω, R ω * updatedWeight hmB₀ hmA₀ P Q W₀ ω *
    updatedWeight hmB₁ hmA₁ P Q W₁ ω ∂Q

/-- H2 literal curve. Regrouping this expression gives three affine numerator
factors and two affine denominator factors; no differentiation is assumed. -/
theorem twoStepSource_affinePath {mB₀ mA₀ mB₁ mA₁ : MeasurableSpace Ω}
    (hmB₀ : mB₀ ≤ m₀) (hmA₀ : mA₀ ≤ m₀)
    (hmB₁ : mB₁ ≤ m₀) (hmA₁ : mA₁ ≤ m₀)
    (P : Measure[m₀] Ω) [IsProbabilityMeasure P] (W₀ W₁ R s : Ω → ℝ)
    {M : ℝ} (hM : 0 < M) (hs : Measurable[m₀] s) (hsb : ∀ ω, |s ω| ≤ M)
    {t : ℝ} (ht : |t| < 1 / M) :
    twoStepSource hmB₀ hmA₀ hmB₁ hmA₁ P W₀ W₁ R (affinePath P s t) =
      ∫ ω, (1 + t * s ω) *
        (R ω * (W₀ ω * (1 + t * (P[s | mB₀]) ω) / (1 + t * (P[s | mA₀]) ω)) *
          (W₁ ω * (1 + t * (P[s | mB₁]) ω) / (1 + t * (P[s | mA₁]) ω))) ∂P := by
  have hw₀ := (affinePath_ac P s t).ae_le
    (updatedWeight_affinePath hmB₀ hmA₀ P W₀ s hM hs hsb ht)
  have hw₁ := (affinePath_ac P s t).ae_le
    (updatedWeight_affinePath hmB₁ hmA₁ P W₁ s hM hs hsb ht)
  unfold twoStepSource
  calc
    _ = ∫ ω, R ω *
        (W₀ ω * (1 + t * (P[s | mB₀]) ω) / (1 + t * (P[s | mA₀]) ω)) *
        (W₁ ω * (1 + t * (P[s | mB₁]) ω) / (1 + t * (P[s | mA₁]) ω))
        ∂(affinePath P s t) := by
      apply integral_congr_ae
      filter_upwards [hw₀, hw₁] with ω h₀ h₁
      rw [h₀, h₁]
    _ = _ := integral_affinePath P s t hs
      (fun ω => (affine_density_pos hM hsb ht ω).le) _

end AutoEIF.FinitePolicySourcePath
