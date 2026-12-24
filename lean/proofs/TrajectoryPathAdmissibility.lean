/-
# The affine tilt's admissibility facts, for the σ-algebra-explicit path

`AutoEIF.PsiDeriv.affinePath` and `AutoEIF.CondExpPath.affinePath` are two
DIFFERENT declarations with the same body, `P.withDensity (1 + t·s)`. PsiDeriv's
takes `Measure Ω` at the ambient instance; CondExpPath's takes `Measure[m₀] Ω`
with the σ-algebra explicit, which is what the conditional-expectation chain
needs and therefore what every trajectory source theorem is stated about.

Two admissibility facts exist for PsiDeriv's and NOT for CondExpPath's:
`affinePath_zero` and `affinePath_isProbabilityMeasure`. Rather than reprove
them, this module transports them across the `rfl` that holds BECAUSE the two
bodies are literally the same term. The `rfl` is checked by the kernel: if the
two definitions ever stopped agreeing, this module would fail to compile rather
than silently certify a path nobody proved anything about.

Nothing here is stated about a candidate or a compiled derivative.
-/
import AutoEIF.PsiDeriv
import AutoEIF.CondExpPath

open MeasureTheory

namespace AutoEIF.TrajectoryPathAdmissibility

variable {Ω : Type*} [MeasurableSpace Ω]

/-- The two affine paths ARE the same measure at the ambient σ-algebra. Stated
as a theorem, so the agreement is kernel-checked once and reused below. -/
theorem condExpPath_eq_psiDeriv (P : Measure Ω) (s : Ω → ℝ) (t : ℝ) :
    AutoEIF.CondExpPath.affinePath P s t = AutoEIF.PsiDeriv.affinePath P s t := rfl

/-- The tilt at `t = 0` is the baseline law. -/
theorem affinePath_zero (P : Measure Ω) (s : Ω → ℝ) :
    AutoEIF.CondExpPath.affinePath P s 0 = P := by
  rw [condExpPath_eq_psiDeriv]
  exact AutoEIF.PsiDeriv.affinePath_zero P s

/-- A bounded, measurable, integrable, mean-zero score tilts a probability
measure to a probability measure on `|t| < 1 / M`. -/
theorem affinePath_isProbabilityMeasure {P : Measure Ω} [IsProbabilityMeasure P]
    {s : Ω → ℝ} (hs : Measurable s) (hint : Integrable s P)
    (hmean : ∫ ω, s ω ∂P = 0)
    {M : ℝ} (hM : 0 < M) (hb : ∀ ω, |s ω| ≤ M) {t : ℝ} (ht : |t| < 1 / M) :
    IsProbabilityMeasure (AutoEIF.CondExpPath.affinePath P s t) := by
  rw [condExpPath_eq_psiDeriv]
  exact AutoEIF.PsiDeriv.affinePath_isProbabilityMeasure hs hint hmean hM hb ht

/-- The tilt is dominated by the baseline law. -/
theorem affinePath_ac (P : Measure Ω) (s : Ω → ℝ) (t : ℝ) :
    AutoEIF.CondExpPath.affinePath P s t ≪ P :=
  AutoEIF.CondExpPath.affinePath_ac P s t

#print axioms condExpPath_eq_psiDeriv
#print axioms affinePath_zero
#print axioms affinePath_isProbabilityMeasure
#print axioms affinePath_ac

end AutoEIF.TrajectoryPathAdmissibility
