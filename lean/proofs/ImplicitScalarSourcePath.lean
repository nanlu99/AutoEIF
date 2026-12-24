import Mathlib.Analysis.Calculus.ImplicitFunction.ProdDomain
import Mathlib.Analysis.Calculus.Deriv.Basic

/-!
# A selected scalar root as a differentiable source curve

This is a scalar adapter to Mathlib's product-domain implicit-function theorem;
it is not a statistical certificate.

The joint equation F(t, theta) is strictly Frechet differentiable at the
baseline. The selected source q(t) is continuous there, equals the declared
baseline root, and solves the equation on a genuine neighbourhood. These are
explicit obligations: separate partial derivatives, a numerical root solve,
or an arbitrary choice among roots do not establish them. No final derivative
of q and no candidate correctness premise is assumed.

For a statistical application one must additionally identify F with the actual
moving-law source equation, prove its joint regularity, justify the selected
branch/domain and model-path legality, and bind the resulting derivative to the
retained operator. None of those original-case bridges is asserted here.
-/

open Filter
open scoped Topology

namespace AutoEIF.ImplicitScalarSourcePath

private theorem rightPartial_apply (L : (ℝ × ℝ) →L[ℝ] ℝ) (y : ℝ) :
    (L.comp (ContinuousLinearMap.inr ℝ ℝ ℝ)) y = L (0, 1) * y := by
  change L (0, y) = L (0, 1) * y
  have h := L.map_smul y ((0 : ℝ), (1 : ℝ))
  simpa [smul_eq_mul, mul_comm] using h

private theorem rightPartial_invertible (L : (ℝ × ℝ) →L[ℝ] ℝ)
    (hb : L (0, 1) ≠ 0) :
    (L.comp (ContinuousLinearMap.inr ℝ ℝ ℝ)).IsInvertible := by
  let R := L.comp (ContinuousLinearMap.inr ℝ ℝ ℝ)
  refine ContinuousLinearMap.IsInvertible.of_inverse
    (g := (L (0, 1))⁻¹ • ContinuousLinearMap.id ℝ ℝ) ?_ ?_
  · apply ContinuousLinearMap.ext
    intro x
    change R ((L (0, 1))⁻¹ * x) = x
    rw [rightPartial_apply]
    field_simp [hb]
  · apply ContinuousLinearMap.ext
    intro x
    change (L (0, 1))⁻¹ * R x = x
    rw [rightPartial_apply]
    field_simp [hb]

/-- The selected root's derivative, obtained from the joint equation and
Mathlib's local uniqueness theorem. Continuity and the baseline-value condition
identify the selected root germ; both are needed. -/
theorem hasDerivAt_selectedRoot
    (F : ℝ × ℝ → ℝ) (L : (ℝ × ℝ) →L[ℝ] ℝ) (t₀ θ₀ : ℝ)
    (hF : HasStrictFDerivAt F L (t₀, θ₀))
    (hθ : L (0, 1) ≠ 0) (hzero : F (t₀, θ₀) = 0)
    (q : ℝ → ℝ) (hq : ContinuousAt q t₀) (hq₀ : q t₀ = θ₀)
    (hroot : ∀ᶠ t in 𝓝 t₀, F (t, q t) = 0) :
    HasDerivAt q (-L (1, 0) / L (0, 1)) t₀ := by
  let R := L.comp (ContinuousLinearMap.inr ℝ ℝ ℝ)
  have hR : R.IsInvertible := rightPartial_invertible L hθ
  let ψ := hF.implicitFunctionOfProdDomain hR
  have hψ := (hF.hasStrictFDerivAt_implicitFunctionOfProdDomain hR).hasFDerivAt.hasDerivAt
  have hinverse : R.inverse (L (1, 0)) = L (1, 0) / L (0, 1) := by
    apply hR.inverse_apply_eq.mpr
    rw [rightPartial_apply]
    field_simp [hθ]
  have hvalue :
      ((-R.inverse).comp (L.comp (ContinuousLinearMap.inl ℝ ℝ ℝ))) 1 =
        -L (1, 0) / L (0, 1) := by
    change -(R.inverse (L (1, 0))) = -L (1, 0) / L (0, 1)
    rw [hinverse]
    ring
  change HasDerivAt ψ
    (((-R.inverse).comp (L.comp (ContinuousLinearMap.inl ℝ ℝ ℝ))) 1) t₀ at hψ
  rw [hvalue] at hψ
  have hpair : Tendsto (fun t => (t, q t)) (𝓝 t₀) (𝓝 (t₀, θ₀)) := by
    simpa only [hq₀] using (continuousAt_id.prodMk hq).tendsto
  have hlocal := hpair.eventually
    (hF.eventually_apply_eq_iff_implicitFunctionOfProdDomain hR)
  have heq : q =ᶠ[𝓝 t₀] ψ := by
    filter_upwards [hlocal, hroot] with t ht hr
    exact (ht.mp (by rw [hr, hzero])).symm
  exact hψ.congr_of_eventuallyEq heq

end AutoEIF.ImplicitScalarSourcePath
