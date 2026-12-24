import E01Candidate
/-
  FROZEN AUDIT for `check.sh` — generated together with Statement.lean; do not edit.
-/
open MeasureTheory
open AsymptoticStatistics.Core
open AsymptoticStatistics.Core.Hilbert
open scoped ENNReal

theorem AutoEIF.Generated.audit_joined_type :
    ∀ {Ω : Type*} (mSub : MeasurableSpace Ω) [m₀ : MeasurableSpace Ω] (P : Measure Ω) [IsProbabilityMeasure P] (A : Ω → Fin 3) (L : Ω → Fin 2) (Y : Ω → ℝ) (fAL m : Fin 3 → Fin 2 → ℝ)
    (h : AutoEIF.ModifiedTreatmentPolicyEIF.MTPLaw P mSub A L Y fAL m),
  Pathwise.IsEfficientInfluenceFunction P (⊤ : Submodule ℝ ↥(L2ZeroMean P))
    (deriv P A L Y fAL m (hRepr_memLp mSub P A L Y fAL m h) (⊤ : Submodule ℝ ↥(L2ZeroMean P)))
    (candidate mSub P A L Y fAL m h).toL2ZeroMean ∧
  ∀ (g : ↥(⊤ : Submodule ℝ ↥(L2ZeroMean P))) (s : Ω → ℝ)
    (hrep : (((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P) : Ω → ℝ) =ᵐ[P] s)
    (cM : ℝ) (hpositive : 0 < cM) (hbound : ∀ ω, |s ω| ≤ cM)
    (hmeas : Measurable s) (hintegrable : Integrable s P)
    (hzero : ∫ ω, s ω ∂P = 0),
    AutoEIF.PsiDeriv.affinePath P s 0 = P ∧ 0 < 1 / cM ∧
    (∀ t : ℝ, |t| < 1 / cM →
      IsProbabilityMeasure (AutoEIF.PsiDeriv.affinePath P s t) ∧
      Measure.AbsolutelyContinuous (AutoEIF.PsiDeriv.affinePath P s t) P) ∧
    HasDerivAt (fun t => ∫ ω, ((∫ ω', ((if A ω' = dPol (A ω) then (1 : ℝ) else (0 : ℝ)) * (if L ω' = L ω then (1 : ℝ) else (0 : ℝ))) * Y ω' ∂(AutoEIF.PsiDeriv.affinePath P s t)) / (∫ ω', ((if A ω' = dPol (A ω) then (1 : ℝ) else (0 : ℝ)) * (if L ω' = L ω then (1 : ℝ) else (0 : ℝ))) ∂(AutoEIF.PsiDeriv.affinePath P s t))) ∂(AutoEIF.PsiDeriv.affinePath P s t))
      (deriv P A L Y fAL m (hRepr_memLp mSub P A L Y fAL m h) (⊤ : Submodule ℝ ↥(L2ZeroMean P)) g) 0 :=
  @AutoEIF.Generated.autoeif_certificate_joined

open Lean Elab Command in
run_cmd do
  for n in [``AutoEIF.Generated.autoeif_certificate_joined,
            ``AutoEIF.Generated.audit_joined_type,
            ``AutoEIF.Generated.target_derivative] do
    let axs ← Lean.collectAxioms n
    IO.println s!"AUDIT_AXIOMS {n} {(axs.qsort Name.lt).toList}"
