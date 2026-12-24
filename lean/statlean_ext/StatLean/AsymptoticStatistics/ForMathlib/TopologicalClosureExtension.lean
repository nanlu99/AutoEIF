import Mathlib.Analysis.Normed.Module.HahnBanach
import Mathlib.Topology.Algebra.Module.Basic

/-!
# Continuous linear functionals on the topological closure of a subspace

Let $T$ be a linear subspace of a real normed space $E$ and let $\overline T$ be its topological
closure. Every continuous linear functional $f : T \to \mathbb R$ has exactly one continuous
linear extension $\bar f : \overline T \to \mathbb R$:

* existence follows from the Hahn–Banach theorem (extend $f$ to all of $E$, then restrict to
  $\overline T$);
* uniqueness holds because $T$ is dense in $\overline T$, and two continuous maps into a Hausdorff
  space that agree on a dense subset agree everywhere.

This is the functional-analytic step behind the passage from the linear span of a tangent set to
the tangent space (its closed linear span) in semiparametric efficiency theory; see
`StatLean.AsymptoticStatistics.Efficiency.TangentSpaceClosure`.

## Main statements

* `AsymptoticStatistics.ForMathlib.denseRange_inclusion_topologicalClosure`: the inclusion of
  $T$ into $\overline T$ has dense range.
* `AsymptoticStatistics.ForMathlib.continuousLinearMap_ext_topologicalClosure`: two continuous
  linear functionals on $\overline T$ that agree on $T$ are equal.
* `AsymptoticStatistics.ForMathlib.existsUnique_extension_topologicalClosure`: the continuous
  linear extension to $\overline T$ exists and is unique.

## References

* W. Rudin, *Functional Analysis*, 2nd ed., McGraw–Hill, 1991, Theorem 3.3 (Hahn–Banach) and
  the uniqueness of continuous extensions from dense subsets.
* A. W. van der Vaart, *Asymptotic Statistics*, Cambridge University Press, 1998, §25.3, where
  the tangent space is the closed linear span of the tangent set.
-/

namespace AsymptoticStatistics.ForMathlib

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- The inclusion of a subspace `T` into its topological closure has dense range. -/
theorem denseRange_inclusion_topologicalClosure (T : Submodule ℝ E) :
    DenseRange (Set.inclusion (SetLike.coe_subset_coe.2 T.le_topologicalClosure)) :=
  (denseRange_inclusion_iff (SetLike.coe_subset_coe.2 T.le_topologicalClosure)).2
    fun _ hx ↦ hx

/-- Two continuous linear functionals on the topological closure of a subspace `T` that agree
on `T` are equal. -/
theorem continuousLinearMap_ext_topologicalClosure {T : Submodule ℝ E}
    {L₁ L₂ : T.topologicalClosure →L[ℝ] ℝ}
    (h : ∀ x : T, L₁ ⟨x, T.le_topologicalClosure x.2⟩ = L₂ ⟨x, T.le_topologicalClosure x.2⟩) :
    L₁ = L₂ :=
  ContinuousLinearMap.ext <| congrFun <|
    (denseRange_inclusion_topologicalClosure T).equalizer L₁.continuous L₂.continuous
      (funext fun x ↦ h x)

/-- **Continuous linear extension to the closure.** A continuous linear functional on a subspace
`T` of a real normed space has exactly one continuous linear extension to the topological closure
of `T` (existence by the Hahn–Banach theorem, uniqueness by density). -/
theorem existsUnique_extension_topologicalClosure (T : Submodule ℝ E) (f : T →L[ℝ] ℝ) :
    ∃! F : T.topologicalClosure →L[ℝ] ℝ,
      ∀ x : T, F ⟨x, T.le_topologicalClosure x.2⟩ = f x := by
  obtain ⟨g, hg, -⟩ := Real.exists_extension_norm_eq T f
  refine ⟨g.comp T.topologicalClosure.subtypeL, fun x ↦ hg x, fun F hF ↦ ?_⟩
  exact continuousLinearMap_ext_topologicalClosure fun x ↦ (hF x).trans (hg x).symm

end AsymptoticStatistics.ForMathlib
