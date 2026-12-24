/-
The contrast route.

If `φ₁` is the efficient influence function of `dψ₁` and `φ₀` of `dψ₀`, on the
SAME tangent space, then `φ₁ − φ₀` is the efficient influence function of
`dψ₁ − dψ₀`.

This is linearity of the derivative and of the inner product, plus the fact that
a tangent space is a submodule and so closed under subtraction. It is short, and
that is the point: it is the generic piece that turns any two certified
estimands into a certified contrast, rather than a theorem about one estimand.

Its motivating case is the average treatment effect, `Ψ₁ − Ψ₀` over two
potential-outcome means. It applies to any linear combination on a shared
tangent space.

WHY "THE SAME TANGENT SPACE" IS NOT A TECHNICALITY. The efficient influence
function is the one lying IN `T`, and `T` is determined by the model. Two
estimands certified against different models cannot be contrasted this way, and
the hypothesis makes that a type error rather than a silent mistake.

A NOTE ON THE PROOFS. Each one states the inner-product identity it needs as a
local `have` and rewrites with that, rather than rewriting with Mathlib's
`inner_sub_left` / `inner_add_left` / `real_inner_smul_left` directly. The
direct form does not unify: `IsInfluenceFunction` is a definition, so the goal
after `intro g` carries the inner-product instance as elaborated inside
StatLean, while `rw` elaborates the bare lemma against a metavariable and
produces a syntactically different instance term for the same instance. Stating
the identity locally elaborates both sides in the ambient context, the lemma
closes it by `exact`, and the rewrite then matches. This is a unification
detail: `inner_sub_left _ _ _` still has to typecheck against
the stated identity, so the identity is Mathlib's, not an assumption.
-/
import StatLean.AsymptoticStatistics.Core.EIF

open MeasureTheory
open scoped InnerProductSpace ENNReal

namespace AutoEIF.Contrast

open AsymptoticStatistics.Core
open AsymptoticStatistics.Core.Hilbert
open AsymptoticStatistics.Core.Pathwise

variable {Ω : Type*} [MeasurableSpace Ω]
variable {P : Measure Ω} [IsProbabilityMeasure P]
variable {T : Submodule ℝ ↥(L2ZeroMean P)}

/-! ## Rendering a contrast as a difference of arms

The lemmas below compose two *certified* arms. The derivation, though, does not
hand back a pair of arms: it hands back ONE expression over a common
denominator. Bridging the two is what `subC` is for — the difference of two
candidates, as a candidate, so that the single rendered object can be proved
equal to it and the composition can then apply.

Without this the contrast has to be certified monolithically, which is exactly
the thing that hides whether each arm is separately right. -/

/-- `φ − ψ` as a candidate influence function. -/
noncomputable def subC (φ ψ : CandidateIF P) : CandidateIF P where
  raw := fun ω => φ.raw ω - ψ.raw ω
  memLp2 := φ.memLp2.sub ψ.memLp2
  mean_zero := by
    rw [integral_sub (φ.memLp2.integrable (by norm_num))
      (ψ.memLp2.integrable (by norm_num)), φ.mean_zero, ψ.mean_zero, sub_zero]

@[simp] theorem subC_raw (φ ψ : CandidateIF P) :
    (subC φ ψ).raw = fun ω => φ.raw ω - ψ.raw ω := rfl

theorem subC_toL2 (φ ψ : CandidateIF P) :
    (subC φ ψ).toL2ZeroMean = φ.toL2ZeroMean - ψ.toL2ZeroMean := by
  apply Subtype.ext
  have hl : ((subC φ ψ).toL2ZeroMean : Lp ℝ 2 P)
      = (subC φ ψ).memLp2.toLp (subC φ ψ).raw := rfl
  have hr : ((φ.toL2ZeroMean - ψ.toL2ZeroMean : ↥(L2ZeroMean P)) : Lp ℝ 2 P)
      = φ.memLp2.toLp φ.raw - ψ.memLp2.toLp ψ.raw := rfl
  rw [hl, hr]
  apply Lp.ext
  have h1 := (subC φ ψ).memLp2.coeFn_toLp
  have h2 := φ.memLp2.coeFn_toLp
  have h3 := ψ.memLp2.coeFn_toLp
  have h4 := Lp.coeFn_sub (φ.memLp2.toLp φ.raw) (ψ.memLp2.toLp ψ.raw)
  filter_upwards [h1, h2, h3, h4] with ω e1 e2 e3 e4
  rw [e1, e4]
  simp only [Pi.sub_apply]
  rw [e2, e3]
  rfl

/-- An influence function for a difference of derivatives is the difference of
the influence functions. -/
theorem isInfluenceFunction_sub
    {dψ₁ dψ₀ : T →L[ℝ] ℝ} {φ₁ φ₀ : ↥(L2ZeroMean P)}
    (h₁ : IsInfluenceFunction P T dψ₁ φ₁)
    (h₀ : IsInfluenceFunction P T dψ₀ φ₀) :
    IsInfluenceFunction P T (dψ₁ - dψ₀) (φ₁ - φ₀) := by
  intro g
  have hs : ⟪φ₁ - φ₀, (g : ↥(L2ZeroMean P))⟫_ℝ
      = ⟪φ₁, (g : ↥(L2ZeroMean P))⟫_ℝ - ⟪φ₀, (g : ↥(L2ZeroMean P))⟫_ℝ :=
    inner_sub_left _ _ _
  rw [hs, h₁ g, h₀ g]
  simp

/-- An influence function for a sum of derivatives is the sum of the influence
functions. -/
theorem isInfluenceFunction_add
    {dψ₁ dψ₀ : T →L[ℝ] ℝ} {φ₁ φ₀ : ↥(L2ZeroMean P)}
    (h₁ : IsInfluenceFunction P T dψ₁ φ₁)
    (h₀ : IsInfluenceFunction P T dψ₀ φ₀) :
    IsInfluenceFunction P T (dψ₁ + dψ₀) (φ₁ + φ₀) := by
  intro g
  have hs : ⟪φ₁ + φ₀, (g : ↥(L2ZeroMean P))⟫_ℝ
      = ⟪φ₁, (g : ↥(L2ZeroMean P))⟫_ℝ + ⟪φ₀, (g : ↥(L2ZeroMean P))⟫_ℝ :=
    inner_add_left _ _ _
  rw [hs, h₁ g, h₀ g]
  simp

/-- An influence function scales with the derivative. -/
theorem isInfluenceFunction_smul
    {dψ : T →L[ℝ] ℝ} {φ : ↥(L2ZeroMean P)} (c : ℝ)
    (h : IsInfluenceFunction P T dψ φ) :
    IsInfluenceFunction P T (c • dψ) (c • φ) := by
  intro g
  have hs : ⟪c • φ, (g : ↥(L2ZeroMean P))⟫_ℝ
      = c * ⟪φ, (g : ↥(L2ZeroMean P))⟫_ℝ :=
    real_inner_smul_left φ (g : ↥(L2ZeroMean P)) c
  rw [hs, h g]
  simp

/-- **The contrast route.** `EIF(Ψ₁ − Ψ₀) = EIF(Ψ₁) − EIF(Ψ₀)`.

Membership is inherited because `T` is a submodule; representation is inherited
from `isInfluenceFunction_sub`. Neither step assumes anything about how either
influence function was obtained, so this composes with any proof route. -/
theorem isEfficientInfluenceFunction_sub
    {dψ₁ dψ₀ : T →L[ℝ] ℝ} {φ₁ φ₀ : ↥(L2ZeroMean P)}
    (h₁ : IsEfficientInfluenceFunction P T dψ₁ φ₁)
    (h₀ : IsEfficientInfluenceFunction P T dψ₀ φ₀) :
    IsEfficientInfluenceFunction P T (dψ₁ - dψ₀) (φ₁ - φ₀) :=
  ⟨isInfluenceFunction_sub h₁.1 h₀.1, T.sub_mem h₁.2 h₀.2⟩

/-- The same statement for a sum, for completeness. -/
theorem isEfficientInfluenceFunction_add
    {dψ₁ dψ₀ : T →L[ℝ] ℝ} {φ₁ φ₀ : ↥(L2ZeroMean P)}
    (h₁ : IsEfficientInfluenceFunction P T dψ₁ φ₁)
    (h₀ : IsEfficientInfluenceFunction P T dψ₀ φ₀) :
    IsEfficientInfluenceFunction P T (dψ₁ + dψ₀) (φ₁ + φ₀) :=
  ⟨isInfluenceFunction_add h₁.1 h₀.1, T.add_mem h₁.2 h₀.2⟩

/-- Scaling, which with the two above gives every real linear combination. -/
theorem isEfficientInfluenceFunction_smul
    {dψ : T →L[ℝ] ℝ} {φ : ↥(L2ZeroMean P)} (c : ℝ)
    (h : IsEfficientInfluenceFunction P T dψ φ) :
    IsEfficientInfluenceFunction P T (c • dψ) (c • φ) :=
  ⟨isInfluenceFunction_smul c h.1, T.smul_mem c h.2⟩

/-- The general real linear combination, as one statement. The ATE is the case
`c₁ = 1, c₀ = −1`. -/
theorem isEfficientInfluenceFunction_linear_combination
    {dψ₁ dψ₀ : T →L[ℝ] ℝ} {φ₁ φ₀ : ↥(L2ZeroMean P)} (c₁ c₀ : ℝ)
    (h₁ : IsEfficientInfluenceFunction P T dψ₁ φ₁)
    (h₀ : IsEfficientInfluenceFunction P T dψ₀ φ₀) :
    IsEfficientInfluenceFunction P T (c₁ • dψ₁ + c₀ • dψ₀) (c₁ • φ₁ + c₀ • φ₀) :=
  isEfficientInfluenceFunction_add
    (isEfficientInfluenceFunction_smul c₁ h₁)
    (isEfficientInfluenceFunction_smul c₀ h₀)

#print axioms isEfficientInfluenceFunction_sub
#print axioms isEfficientInfluenceFunction_add
#print axioms isEfficientInfluenceFunction_smul
#print axioms isEfficientInfluenceFunction_linear_combination

end AutoEIF.Contrast
