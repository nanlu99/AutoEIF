import StatLean.AsymptoticStatistics.Core.Pathwise
import StatLean.AsymptoticStatistics.ForMathlib.TopologicalClosureExtension

/-!
# Efficient influence functions relative to the closed tangent space

In van der Vaart (1998, §25.3) the scores of the one-dimensional submodels through $P$ form the
tangent set $\dot{\mathcal P}_P \subseteq L^2_0(P)$; the *tangent space* is its closed linear
span, and the efficient influence function of a functional $\psi$ is the element of the
tangent space representing the pathwise derivative $\dot\psi_P$ (§25.3, after Lemma 25.14).
In practice the derivative and the representation are verified on a dense set of directions,
for instance on the algebraic linear span $T$ of finitely many families of scores. This file
records that nothing is lost by doing so:

**Theorem** (`IsEfficientInfluenceFunction.topologicalClosure`). If $\varphi$ is an efficient
influence function relative to a submodule $T \subseteq L^2_0(P)$ for the derivative
$d\psi : T \to \mathbb R$, then $\varphi$ is an efficient influence function relative to the
closure $\overline T$ for the continuous linear extension $\overline{d\psi}$ of $d\psi$; this
extension exists and is unique.

The proof is elementary: the two continuous linear functionals $g \mapsto \langle \varphi, g
\rangle_{L^2(P)}$ and $\overline{d\psi}$ agree on the dense subspace $T$ of $\overline T$, hence
on $\overline T$; and $\varphi \in T \subseteq \overline T$.

## Main statements

* `AsymptoticStatistics.Core.Pathwise.IsInfluenceFunction.topologicalClosure`: influence
  functions pass from $T$ to $\overline T$.
* `AsymptoticStatistics.Core.Pathwise.IsEfficientInfluenceFunction.topologicalClosure`: efficient
  influence functions pass from $T$ to $\overline T$.
* `AsymptoticStatistics.Core.Pathwise.isEfficientInfluenceFunction_iff_topologicalClosure`: the
  converse, so that the two notions coincide for elements of $T$.
* `AsymptoticStatistics.Core.Pathwise.IsEfficientInfluenceFunction.existsUnique_topologicalClosure`:
  the extended derivative exists, is unique, and is represented by $\varphi$.
* `AsymptoticStatistics.Core.Pathwise.IsEfficientInfluenceFunction.tangentSpace`: the same for
  the tangent space `tangentSpace S` of a tangent set `S : TangentSpec P` (the closed linear span
  of the scores of quadratic-mean differentiable paths).

## References

* A. W. van der Vaart, *Asymptotic Statistics*, Cambridge University Press, 1998, §25.3 (tangent
  set, tangent space as its closed linear span, efficient influence function).
* P. J. Bickel, C. A. J. Klaassen, Y. Ritov and J. A. Wellner, *Efficient and Adaptive
  Estimation for Semiparametric Models*, Johns Hopkins University Press, 1993, §3.3.
-/

open MeasureTheory
open scoped InnerProductSpace

namespace AsymptoticStatistics.Core.Pathwise

open AsymptoticStatistics.Core.Hilbert AsymptoticStatistics.Core.TangentAbstract
  AsymptoticStatistics.ForMathlib

variable {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P]
  {T : Submodule ℝ ↥(L2ZeroMean P)}

/-- **Influence functions pass to the closure.** If `φ` represents `dψ` on `T`, then `φ`
represents on `T.topologicalClosure` every continuous linear extension `dψ'` of `dψ`. -/
theorem IsInfluenceFunction.topologicalClosure {dψ : T →L[ℝ] ℝ} {φ : ↥(L2ZeroMean P)}
    (h : IsInfluenceFunction P T dψ φ) {dψ' : T.topologicalClosure →L[ℝ] ℝ}
    (hext : ∀ x : T, dψ' ⟨x, T.le_topologicalClosure x.2⟩ = dψ x) :
    IsInfluenceFunction P T.topologicalClosure dψ' φ := by
  have key : (innerSL ℝ φ).comp T.topologicalClosure.subtypeL = dψ' :=
    continuousLinearMap_ext_topologicalClosure fun x ↦ (h x).trans (hext x).symm
  intro g
  rw [← key]
  rfl

/-- **Restriction of influence functions.** If `φ` represents `dψ'` on `T.topologicalClosure`,
then `φ` represents on `T` the restriction `dψ` of `dψ'`. -/
theorem IsInfluenceFunction.of_topologicalClosure {dψ : T →L[ℝ] ℝ} {φ : ↥(L2ZeroMean P)}
    {dψ' : T.topologicalClosure →L[ℝ] ℝ} (h : IsInfluenceFunction P T.topologicalClosure dψ' φ)
    (hext : ∀ x : T, dψ' ⟨x, T.le_topologicalClosure x.2⟩ = dψ x) :
    IsInfluenceFunction P T dψ φ :=
  fun x ↦ (h ⟨x, T.le_topologicalClosure x.2⟩).trans (hext x)

/-- **Efficient influence functions pass to the closure.** If `φ` is the efficient influence
function relative to `T` for `dψ`, it is the efficient influence function relative to the
closure `T.topologicalClosure` for every continuous linear extension `dψ'` of `dψ`. -/
theorem IsEfficientInfluenceFunction.topologicalClosure {dψ : T →L[ℝ] ℝ}
    {φ : ↥(L2ZeroMean P)} (h : IsEfficientInfluenceFunction P T dψ φ)
    {dψ' : T.topologicalClosure →L[ℝ] ℝ}
    (hext : ∀ x : T, dψ' ⟨x, T.le_topologicalClosure x.2⟩ = dψ x) :
    IsEfficientInfluenceFunction P T.topologicalClosure dψ' φ :=
  ⟨h.1.topologicalClosure hext, T.le_topologicalClosure h.2⟩

/-- For an element `φ` of `T`, being the efficient influence function relative to `T` (for
`dψ`) is the same as being the efficient influence function relative to `T.topologicalClosure`
(for the extension `dψ'` of `dψ`). -/
theorem isEfficientInfluenceFunction_iff_topologicalClosure {dψ : T →L[ℝ] ℝ}
    {φ : ↥(L2ZeroMean P)} {dψ' : T.topologicalClosure →L[ℝ] ℝ}
    (hext : ∀ x : T, dψ' ⟨x, T.le_topologicalClosure x.2⟩ = dψ x) :
    IsEfficientInfluenceFunction P T dψ φ ↔
      φ ∈ T ∧ IsEfficientInfluenceFunction P T.topologicalClosure dψ' φ :=
  ⟨fun h ↦ ⟨h.2, h.topologicalClosure hext⟩,
    fun h ↦ ⟨h.2.1.of_topologicalClosure hext, h.1⟩⟩

/-- **The extended derivative.** If `φ` is the efficient influence function relative to `T`
for `dψ`, then `dψ` has exactly one continuous linear extension to `T.topologicalClosure`, and
`φ` is the efficient influence function relative to `T.topologicalClosure` for it. -/
theorem IsEfficientInfluenceFunction.existsUnique_topologicalClosure {dψ : T →L[ℝ] ℝ}
    {φ : ↥(L2ZeroMean P)} (h : IsEfficientInfluenceFunction P T dψ φ) :
    ∃! dψ' : T.topologicalClosure →L[ℝ] ℝ,
      (∀ x : T, dψ' ⟨x, T.le_topologicalClosure x.2⟩ = dψ x) ∧
        IsEfficientInfluenceFunction P T.topologicalClosure dψ' φ := by
  obtain ⟨F, hF, huniq⟩ := existsUnique_extension_topologicalClosure T dψ
  exact ⟨F, ⟨hF, h.topologicalClosure hF⟩, fun G hG ↦ huniq G hG.1⟩

/-- **The efficient influence function relative to the tangent space.** Let `S` be a tangent
set (scores of quadratic-mean differentiable paths, `TangentSpec P`). If `φ` is the efficient
influence function relative to the algebraic span of `S.carrier` for `dψ`, then `φ` is the
efficient influence function relative to the tangent space `tangentSpace S` (the closed linear
span) for every continuous linear extension `dψ'` of `dψ`. -/
theorem IsEfficientInfluenceFunction.tangentSpace (S : TangentSpec P)
    {dψ : Submodule.span ℝ S.carrier →L[ℝ] ℝ} {φ : ↥(L2ZeroMean P)}
    (h : IsEfficientInfluenceFunction P (Submodule.span ℝ S.carrier) dψ φ)
    {dψ' : TangentAbstract.tangentSpace S →L[ℝ] ℝ}
    (hext : ∀ x : Submodule.span ℝ S.carrier,
      dψ' ⟨x, span_carrier_le_tangentSpace S x.2⟩ = dψ x) :
    IsEfficientInfluenceFunction P (TangentAbstract.tangentSpace S) dψ' φ :=
  h.topologicalClosure hext

end AsymptoticStatistics.Core.Pathwise
