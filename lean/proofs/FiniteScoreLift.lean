/-
Finite score-span efficiency and finite-dimensional lifting on one experiment.

The generated caller proves the concrete coefficient identities in the kernel.
Only centered L² observations, their covariance, and the declared score span
are hypotheses of its headline. This does not identify that span with all
attainable scores of a Gaussian or sequential statistical model.
-/
import AutoEIF.Projection

open MeasureTheory
open scoped InnerProductSpace ENNReal BigOperators

namespace AutoEIF.FiniteScoreLift

open AsymptoticStatistics.Core
open AsymptoticStatistics.Core.Hilbert
open AsymptoticStatistics.Core.Pathwise

variable {ι κ τ : Type*} [Fintype ι] [Fintype κ] [Fintype τ]
variable {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H]

noncomputable def combination (a : ι → ℝ) (z : ι → H) : H :=
  ∑ i, a i • z i

theorem inner_combination_left (a : ι → ℝ) (z : ι → H) (y : H) :
    ⟪combination a z, y⟫_ℝ = ∑ i, a i * ⟪z i, y⟫_ℝ := by
  unfold combination
  calc
    ⟪∑ i, a i • z i, y⟫_ℝ = ∑ i, ⟪a i • z i, y⟫_ℝ :=
      sum_inner Finset.univ (fun i => a i • z i) y
    _ = _ := by
      apply Finset.sum_congr rfl
      intro i hi
      exact real_inner_smul_left (z i) y (a i)

def covariancePairing (sigma : ι → ι → ℝ) (a b : ι → ℝ) : ℝ :=
  ∑ i, ∑ j, a i * b j * sigma i j

theorem inner_combination (z : ι → H) (sigma : ι → ι → ℝ)
    (hCov : ∀ i j, ⟪z i, z j⟫_ℝ = sigma i j) (a b : ι → ℝ) :
    ⟪combination a z, combination b z⟫_ℝ = covariancePairing sigma a b := by
  simp only [combination, covariancePairing, sum_inner, inner_sum,
    real_inner_smul_left, real_inner_smul_right]
  simp_rw [hCov]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro i hi
  apply Finset.sum_congr rfl
  intro j hj
  ring

theorem combination_comp (a : κ → ℝ) (S : κ → ι → ℝ) (z : ι → H) :
    combination a (fun j => combination (S j) z) =
      combination (fun i => ∑ j, a j * S j i) z := by
  simp only [combination, Finset.smul_sum, smul_smul, Finset.sum_smul]
  rw [Finset.sum_comm]

theorem combination_mem_span (a : κ → ℝ) (s : κ → H) :
    combination a s ∈ Submodule.span ℝ (Set.range s) := by
  unfold combination
  apply Submodule.sum_mem
  intro j hj
  exact Submodule.smul_mem _ _ (Submodule.subset_span ⟨j, rfl⟩)

variable {Ω : Type*} [MeasurableSpace Ω]
variable {P : Measure Ω} [IsProbabilityMeasure P]

noncomputable def tangent (z : ι → ↥(L2ZeroMean P)) (S : κ → ι → ℝ) :
    Submodule ℝ ↥(L2ZeroMean P) :=
  Submodule.span ℝ (Set.range (fun j => combination (S j) z))

noncomputable def derivative (T : Submodule ℝ ↥(L2ZeroMean P))
    (h : ↥(L2ZeroMean P)) : ↥T →L[ℝ] ℝ :=
  (innerSL ℝ h).comp T.subtypeL

/-- Finite rational equalities suffice, but are obligations of the caller.
Neither representation nor membership is assumed. -/
theorem isEIF_of_coefficients
    (z : ι → ↥(L2ZeroMean P)) (sigma : ι → ι → ℝ)
    (S : κ → ι → ℝ) (J C : τ → ι → ℝ) (W : τ → κ → ℝ)
    (hCov : ∀ i j, ⟪z i, z j⟫_ℝ = sigma i j)
    (hNE : ∀ k j, covariancePairing sigma (C k) (S j) = covariancePairing sigma (J k) (S j))
    (hCoefficients : ∀ k i, C k i = ∑ j, W k j * S j i) :
    ∀ k, IsEfficientInfluenceFunction P (tangent z S)
      (derivative (tangent z S) (combination (J k) z)) (combination (C k) z) := by
  intro k
  have hGen : ∀ b ∈ Set.range (fun j => combination (S j) z),
      ⟪combination (C k) z, b⟫_ℝ = ⟪combination (J k) z, b⟫_ℝ := by
    rintro b ⟨j, rfl⟩
    rw [inner_combination z sigma hCov, inner_combination z sigma hCov]
    exact hNE k j
  have hMember : combination (C k) z ∈ tangent z S := by
    have hFunction : C k = fun i => ∑ j, W k j * S j i := funext (hCoefficients k)
    rw [hFunction, ← combination_comp]
    exact combination_mem_span (W k) (fun j => combination (S j) z)
  refine ⟨?_, hMember⟩
  intro g
  exact AutoEIF.Projection.inner_eq_on_span hGen g g.property

/-- One shared probability experiment and one shared tangent yield every fixed
linear contrast, rather than unrelated coordinatewise certificates. -/
theorem contrast_isEIF
    (T : Submodule ℝ ↥(L2ZeroMean P)) (h c : τ → ↥(L2ZeroMean P))
    (hEIF : ∀ k, IsEfficientInfluenceFunction P T (derivative T (h k)) (c k))
    (a : τ → ℝ) :
    IsEfficientInfluenceFunction P T (derivative T (combination a h)) (combination a c) := by
  refine ⟨?_, ?_⟩
  · intro g
    have hLeft : ⟪combination a c, (g : ↥(L2ZeroMean P))⟫_ℝ =
        ∑ k, a k * ⟪c k, (g : ↥(L2ZeroMean P))⟫_ℝ := by
      exact inner_combination_left a c (g : ↥(L2ZeroMean P))
    have hRight : ⟪combination a h, (g : ↥(L2ZeroMean P))⟫_ℝ =
        ∑ k, a k * ⟪h k, (g : ↥(L2ZeroMean P))⟫_ℝ := by
      exact inner_combination_left a h (g : ↥(L2ZeroMean P))
    change ⟪combination a c, (g : ↥(L2ZeroMean P))⟫_ℝ =
      ⟪combination a h, (g : ↥(L2ZeroMean P))⟫_ℝ
    rw [hLeft, hRight]
    apply Finset.sum_congr rfl
    intro k hk
    exact congrArg (fun value : ℝ => a k * value) ((hEIF k).1 g)
  · unfold combination
    apply Submodule.sum_mem
    intro k hk
    exact T.smul_mem (a k) (hEIF k).2

end AutoEIF.FiniteScoreLift

#print axioms AutoEIF.FiniteScoreLift.inner_combination
#print axioms AutoEIF.FiniteScoreLift.inner_combination_left
#print axioms AutoEIF.FiniteScoreLift.combination_comp
#print axioms AutoEIF.FiniteScoreLift.combination_mem_span
#print axioms AutoEIF.FiniteScoreLift.isEIF_of_coefficients
#print axioms AutoEIF.FiniteScoreLift.contrast_isEIF
