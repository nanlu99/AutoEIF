import StatLean.AsymptoticStatistics.Core.EIF
open MeasureTheory
open AsymptoticStatistics.Core
open AsymptoticStatistics.Core.Hilbert
open AsymptoticStatistics.Core.Pathwise
open scoped InnerProductSpace ENNReal BigOperators

/-! ## Inlined from `lean/proofs/Projection.lean`

Verbatim, so this certificate is self-contained. These are the reusable
pieces: agreement on generators propagates to the span, and a candidate
satisfying the normal equations that lies in the span is the EIF. No
dimension, matrix or determinant appears in any of them. -/
namespace AutoEIF.Projection

open AsymptoticStatistics.Core
open AsymptoticStatistics.Core.Hilbert
open AsymptoticStatistics.Core.Pathwise

variable {Ω : Type*} [MeasurableSpace Ω]
variable {P : Measure Ω} [IsProbabilityMeasure P]

/-! ## Candidates as vectors

`CandidateIF` already packages a raw representative with the two facts needed to
land in `L²₀(P)`. These give it the vector-space operations, so a linear
combination of generators is again a candidate and its `L²₀` class is the
corresponding linear combination — which is exactly what a membership proof
needs. -/

/-- `c · φ` as a candidate. -/
noncomputable def smulC (c : ℝ) (φ : CandidateIF P) : CandidateIF P where
  raw := fun ω => c * φ.raw ω
  memLp2 := φ.memLp2.const_mul c
  mean_zero := by rw [integral_const_mul, φ.mean_zero, mul_zero]

/-- `φ + ψ` as a candidate. -/
noncomputable def addC (φ ψ : CandidateIF P) : CandidateIF P where
  raw := fun ω => φ.raw ω + ψ.raw ω
  memLp2 := φ.memLp2.add ψ.memLp2
  mean_zero := by
    rw [integral_add (φ.memLp2.integrable (by norm_num))
      (ψ.memLp2.integrable (by norm_num)), φ.mean_zero, ψ.mean_zero, add_zero]

@[simp] theorem smulC_raw (c : ℝ) (φ : CandidateIF P) :
    (smulC c φ).raw = fun ω => c * φ.raw ω := rfl

@[simp] theorem addC_raw (φ ψ : CandidateIF P) :
    (addC φ ψ).raw = fun ω => φ.raw ω + ψ.raw ω := rfl

theorem smulC_toL2 (c : ℝ) (φ : CandidateIF P) :
    (smulC c φ).toL2ZeroMean = c • φ.toL2ZeroMean := by
  apply Subtype.ext
  have hl : ((smulC c φ).toL2ZeroMean : Lp ℝ 2 P)
      = (smulC c φ).memLp2.toLp (smulC c φ).raw := rfl
  have hr : ((c • φ.toL2ZeroMean : ↥(L2ZeroMean P)) : Lp ℝ 2 P)
      = c • (φ.memLp2.toLp φ.raw) := rfl
  rw [hl, hr]
  apply Lp.ext
  have h1 := (smulC c φ).memLp2.coeFn_toLp
  have h2 := φ.memLp2.coeFn_toLp
  have h3 := Lp.coeFn_smul c (φ.memLp2.toLp φ.raw)
  filter_upwards [h1, h2, h3] with ω e1 e2 e3
  rw [e1, e3]
  simp only [Pi.smul_apply, smul_eq_mul]
  rw [e2]
  rfl

theorem addC_toL2 (φ ψ : CandidateIF P) :
    (addC φ ψ).toL2ZeroMean = φ.toL2ZeroMean + ψ.toL2ZeroMean := by
  apply Subtype.ext
  have hl : ((addC φ ψ).toL2ZeroMean : Lp ℝ 2 P)
      = (addC φ ψ).memLp2.toLp (addC φ ψ).raw := rfl
  have hr : ((φ.toL2ZeroMean + ψ.toL2ZeroMean : ↥(L2ZeroMean P)) : Lp ℝ 2 P)
      = φ.memLp2.toLp φ.raw + ψ.memLp2.toLp ψ.raw := rfl
  rw [hl, hr]
  apply Lp.ext
  have h1 := (addC φ ψ).memLp2.coeFn_toLp
  have h2 := φ.memLp2.coeFn_toLp
  have h3 := ψ.memLp2.coeFn_toLp
  have h4 := Lp.coeFn_add (φ.memLp2.toLp φ.raw) (ψ.memLp2.toLp ψ.raw)
  filter_upwards [h1, h2, h3, h4] with ω e1 e2 e3 e4
  rw [e1, e4]
  simp only [Pi.add_apply]
  rw [e2, e3]
  rfl

/-! ## Inner products -/

/-- The `L²₀(P)` inner product of two candidates is the integral of the product
of their raw representatives. This is the bridge between the Hilbert-space
statement and the integrals AutoEIF's Gram matrix is built from. -/
theorem inner_candidate (φ ψ : CandidateIF P) :
    ⟪φ.toL2ZeroMean, ψ.toL2ZeroMean⟫_ℝ = ∫ ω, φ.raw ω * ψ.raw ω ∂P := by
  have hcast : ⟪φ.toL2ZeroMean, ψ.toL2ZeroMean⟫_ℝ
      = ⟪((φ.toL2ZeroMean : Lp ℝ 2 P)), ((ψ.toL2ZeroMean : Lp ℝ 2 P))⟫_ℝ := rfl
  rw [hcast, MeasureTheory.L2.inner_def]
  apply integral_congr_ae
  filter_upwards [φ.coeFn_toL2ZeroMean, ψ.coeFn_toL2ZeroMean] with ω e1 e2
  have hcomm : ⟪((φ.toL2ZeroMean : Lp ℝ 2 P) : Ω → ℝ) ω,
        ((ψ.toL2ZeroMean : Lp ℝ 2 P) : Ω → ℝ) ω⟫_ℝ
      = ((ψ.toL2ZeroMean : Lp ℝ 2 P) : Ω → ℝ) ω
        * ((φ.toL2ZeroMean : Lp ℝ 2 P) : Ω → ℝ) ω := rfl
  rw [hcomm, e1, e2]
  ring

theorem inner_smulC_left (c : ℝ) (φ : CandidateIF P) (y : ↥(L2ZeroMean P)) :
    ⟪(smulC c φ).toL2ZeroMean, y⟫_ℝ = c * ⟪φ.toL2ZeroMean, y⟫_ℝ := by
  rw [smulC_toL2]
  exact real_inner_smul_left (φ.toL2ZeroMean) y c

theorem inner_addC_left (φ ψ : CandidateIF P) (y : ↥(L2ZeroMean P)) :
    ⟪(addC φ ψ).toL2ZeroMean, y⟫_ℝ
      = ⟪φ.toL2ZeroMean, y⟫_ℝ + ⟪ψ.toL2ZeroMean, y⟫_ℝ := by
  rw [addC_toL2]
  exact inner_add_left _ _ _

/-! ## Agreement on generators propagates to the span

This is the reusable normal-equation theorem. It is stated for an arbitrary
generating SET, so one proof serves every span dimension: there is no `k`, no
matrix, and no determinant in it. -/

theorem inner_eq_on_span {S : Set ↥(L2ZeroMean P)} {x y : ↥(L2ZeroMean P)}
    (hgen : ∀ b ∈ S, ⟪x, b⟫_ℝ = ⟪y, b⟫_ℝ) :
    ∀ s ∈ Submodule.span ℝ S, ⟪x, s⟫_ℝ = ⟪y, s⟫_ℝ := by
  intro s hs
  induction hs using Submodule.span_induction with
  | mem b hb => exact hgen b hb
  | zero => simp
  | add u v _ _ hu hv =>
      have h1 : ⟪x, u + v⟫_ℝ = ⟪x, u⟫_ℝ + ⟪x, v⟫_ℝ := inner_add_right _ _ _
      have h2 : ⟪y, u + v⟫_ℝ = ⟪y, u⟫_ℝ + ⟪y, v⟫_ℝ := inner_add_right _ _ _
      rw [h1, h2, hu, hv]
  | smul a u _ hu =>
      have h1 : ⟪x, a • u⟫_ℝ = a * ⟪x, u⟫_ℝ := real_inner_smul_right x u a
      have h2 : ⟪y, a • u⟫_ℝ = a * ⟪y, u⟫_ℝ := real_inner_smul_right y u a
      rw [h1, h2, hu]

/-! ## The centred representer

The generated certificates define `dψ` as `⟪h, ·⟫` for the representer `h`
rendered from the estimand. `h` is not itself mean-zero, so it is not an element
of `L²₀(P)`; its centring is. On mean-zero directions the two agree, which is
what lets the normal equations be stated inside `L²₀(P)` while `dψ` keeps the
form the Ψ-derivative block is stated against. -/

theorem candidate_coe_of_centred {hRaw : Ω → ℝ} (hh : MemLp hRaw 2 P)
    (φ : CandidateIF P) (hform : ∀ ω, φ.raw ω = hRaw ω - ∫ ω', hRaw ω' ∂P) :
    ((φ.toL2ZeroMean : Lp ℝ 2 P))
      = hh.toLp hRaw - (∫ ω, hRaw ω ∂P) • oneL2 P := by
  have h : ((φ.toL2ZeroMean : Lp ℝ 2 P)) = φ.memLp2.toLp φ.raw := rfl
  rw [h]
  apply Lp.ext
  have h1 := φ.memLp2.coeFn_toLp
  have h2 := hh.coeFn_toLp
  have h3 := (memLp_const (1 : ℝ) (μ := P) (p := 2)).coeFn_toLp
  have h4 := Lp.coeFn_sub (hh.toLp hRaw) ((∫ ω, hRaw ω ∂P) • oneL2 P)
  have h5 := Lp.coeFn_smul (∫ ω, hRaw ω ∂P) (oneL2 P)
  filter_upwards [h1, h2, h3, h4, h5] with ω e1 e2 e3 e4 e5
  simp only [e4, e5, Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
  rw [e1, e2]
  simp only [oneL2]
  rw [e3, hform ω]
  ring

theorem inner_centred_eq {hRaw : Ω → ℝ} (hh : MemLp hRaw 2 P)
    (φ : CandidateIF P) (hform : ∀ ω, φ.raw ω = hRaw ω - ∫ ω', hRaw ω' ∂P)
    (g : ↥(L2ZeroMean P)) :
    ⟪φ.toL2ZeroMean, g⟫_ℝ = ⟪hh.toLp hRaw, (g : Lp ℝ 2 P)⟫_ℝ := by
  have hg : integralL2 P ((g : Lp ℝ 2 P)) = 0 := by
    have hmem := g.property
    simpa [L2ZeroMean, LinearMap.mem_ker] using hmem
  have hcast : ⟪φ.toL2ZeroMean, g⟫_ℝ
      = ⟪((φ.toL2ZeroMean : Lp ℝ 2 P)), ((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P)⟫_ℝ := rfl
  rw [hcast, candidate_coe_of_centred hh φ hform]
  have hs : ⟪hh.toLp hRaw - (∫ ω, hRaw ω ∂P) • oneL2 P, (g : Lp ℝ 2 P)⟫_ℝ
      = ⟪hh.toLp hRaw, (g : Lp ℝ 2 P)⟫_ℝ
        - ⟪(∫ ω, hRaw ω ∂P) • oneL2 P, (g : Lp ℝ 2 P)⟫_ℝ := inner_sub_left _ _ _
  rw [hs]
  have hsm : ⟪(∫ ω, hRaw ω ∂P) • oneL2 P, (g : Lp ℝ 2 P)⟫_ℝ
      = (∫ ω, hRaw ω ∂P) * ⟪oneL2 P, (g : Lp ℝ 2 P)⟫_ℝ := real_inner_smul_left _ _ _
  rw [hsm]
  have hone : (⟪oneL2 P, (g : Lp ℝ 2 P)⟫_ℝ : ℝ) = integralL2 P ((g : Lp ℝ 2 P)) := rfl
  rw [hone, hg]
  ring

/-! ## The projected certificate -/

/-- **The projected certificate.** A candidate that satisfies the normal
equations against every declared generator, and lies in their span, is the
efficient influence function of the derivative represented by `h`.

Nothing here mentions a dimension, a Gram matrix or a determinant: those live in
the generated file, where the normal equations `hNE` are actual goals to
discharge. If the Gram system were singular the
coefficients would not solve it, `hNE` would not be provable, and no certificate
would issue — whereas folding the linear solve into this theorem would let Lean's
totalised `x / 0 = 0` present a degenerate span as a successful projection. -/
theorem isEIF_of_normal_equations
    {S : Set ↥(L2ZeroMean P)} {hRaw : Ω → ℝ} (hh : MemLp hRaw 2 P)
    {hC φ : CandidateIF P}
    {dψ : ↥(Submodule.span ℝ S) →L[ℝ] ℝ}
    (hd : ∀ g : ↥(Submodule.span ℝ S),
      dψ g = ⟪hh.toLp hRaw, ((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P)⟫_ℝ)
    (hCform : ∀ ω, hC.raw ω = hRaw ω - ∫ ω', hRaw ω' ∂P)
    (hNE : ∀ b ∈ S, ⟪φ.toL2ZeroMean, b⟫_ℝ = ⟪hC.toL2ZeroMean, b⟫_ℝ)
    (hMem : φ.toL2ZeroMean ∈ Submodule.span ℝ S) :
    IsEfficientInfluenceFunction P (Submodule.span ℝ S) dψ φ.toL2ZeroMean := by
  refine EIF.candidate_isEIF_of_membership ?_ hMem
  intro g
  rw [inner_eq_on_span hNE (g : ↥(L2ZeroMean P)) g.2, hd g]
  exact inner_centred_eq hh hC hCform (g : ↥(L2ZeroMean P))

/-- The unprojected influence function is still an influence function on the
restricted tangent space — it simply is not the efficient one. Needed to state
the efficiency bound against it. -/
theorem isIF_centred
    {S : Set ↥(L2ZeroMean P)} {hRaw : Ω → ℝ} (hh : MemLp hRaw 2 P)
    {hC : CandidateIF P}
    {dψ : ↥(Submodule.span ℝ S) →L[ℝ] ℝ}
    (hd : ∀ g : ↥(Submodule.span ℝ S),
      dψ g = ⟪hh.toLp hRaw, ((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P)⟫_ℝ)
    (hCform : ∀ ω, hC.raw ω = hRaw ω - ∫ ω', hRaw ω' ∂P) :
    IsInfluenceFunction P (Submodule.span ℝ S) dψ hC.toL2ZeroMean := by
  intro g
  rw [hd g]
  exact inner_centred_eq hh hC hCform (g : ↥(L2ZeroMean P))

/-- **Projection does not increase variance.** In `L²₀(P)` the squared norm IS
the variance, so this is the efficiency bound: the projected candidate is no more
variable than the influence function it was projected from. Instantiates
StatLean's `efficient_bound_eq_sqNorm`. -/
theorem projected_norm_le
    {S : Set ↥(L2ZeroMean P)} {hRaw : Ω → ℝ} (hh : MemLp hRaw 2 P)
    {hC φ : CandidateIF P}
    {dψ : ↥(Submodule.span ℝ S) →L[ℝ] ℝ}
    (hd : ∀ g : ↥(Submodule.span ℝ S),
      dψ g = ⟪hh.toLp hRaw, ((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P)⟫_ℝ)
    (hCform : ∀ ω, hC.raw ω = hRaw ω - ∫ ω', hRaw ω' ∂P)
    (hNE : ∀ b ∈ S, ⟪φ.toL2ZeroMean, b⟫_ℝ = ⟪hC.toL2ZeroMean, b⟫_ℝ)
    (hMem : φ.toL2ZeroMean ∈ Submodule.span ℝ S) :
    ‖φ.toL2ZeroMean‖ ≤ ‖hC.toL2ZeroMean‖ :=
  EIF.efficient_bound_eq_sqNorm
    (isEIF_of_normal_equations hh hd hCform hNE hMem)
    (isIF_centred hh hd hCform)

/-- **The residual is orthogonal to the tangent space.** The defining property of
a projection, as a theorem about the exact returned candidate. -/
theorem residual_orthogonal
    {S : Set ↥(L2ZeroMean P)} {hC φ : CandidateIF P}
    (hNE : ∀ b ∈ S, ⟪φ.toL2ZeroMean, b⟫_ℝ = ⟪hC.toL2ZeroMean, b⟫_ℝ) :
    ∀ s ∈ Submodule.span ℝ S,
      ⟪hC.toL2ZeroMean - φ.toL2ZeroMean, s⟫_ℝ = 0 := by
  intro s hs
  have hsub : ⟪hC.toL2ZeroMean - φ.toL2ZeroMean, s⟫_ℝ
      = ⟪hC.toL2ZeroMean, s⟫_ℝ - ⟪φ.toL2ZeroMean, s⟫_ℝ := inner_sub_left _ _ _
  rw [hsub, inner_eq_on_span hNE s hs, sub_self]


end AutoEIF.Projection

/-
Finite score-span efficiency and finite-dimensional lifting on one experiment.

The generated caller proves the concrete coefficient identities in the kernel.
Only centered L² observations, their covariance, and the declared score span
are hypotheses of its headline. This does not identify that span with all
attainable scores of a Gaussian or sequential statistical model.
-/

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



namespace AutoEIF.GeneratedFiniteScore

noncomputable def noiseCovariance : Fin 16 → Fin 16 → ℝ := ![![(5 / 36 : ℝ), (-1 / 72 : ℝ), (-1 / 216 : ℝ), (-1 / 108 : ℝ), (-1 / 216 : ℝ), (-1 / 432 : ℝ), (-1 / 144 : ℝ), (-1 / 72 : ℝ), (-1 / 72 : ℝ), (-1 / 144 : ℝ), (-1 / 432 : ℝ), (-1 / 216 : ℝ), (-1 / 108 : ℝ), (-1 / 216 : ℝ), (-1 / 72 : ℝ), (-1 / 36 : ℝ)], ![(-1 / 72 : ℝ), (11 / 144 : ℝ), (-1 / 432 : ℝ), (-1 / 216 : ℝ), (-1 / 432 : ℝ), (-1 / 864 : ℝ), (-1 / 288 : ℝ), (-1 / 144 : ℝ), (-1 / 144 : ℝ), (-1 / 288 : ℝ), (-1 / 864 : ℝ), (-1 / 432 : ℝ), (-1 / 216 : ℝ), (-1 / 432 : ℝ), (-1 / 144 : ℝ), (-1 / 72 : ℝ)], ![(-1 / 216 : ℝ), (-1 / 432 : ℝ), (35 / 1296 : ℝ), (-1 / 648 : ℝ), (-1 / 1296 : ℝ), (-1 / 2592 : ℝ), (-1 / 864 : ℝ), (-1 / 432 : ℝ), (-1 / 432 : ℝ), (-1 / 864 : ℝ), (-1 / 2592 : ℝ), (-1 / 1296 : ℝ), (-1 / 648 : ℝ), (-1 / 1296 : ℝ), (-1 / 432 : ℝ), (-1 / 216 : ℝ)], ![(-1 / 108 : ℝ), (-1 / 216 : ℝ), (-1 / 648 : ℝ), (17 / 324 : ℝ), (-1 / 648 : ℝ), (-1 / 1296 : ℝ), (-1 / 432 : ℝ), (-1 / 216 : ℝ), (-1 / 216 : ℝ), (-1 / 432 : ℝ), (-1 / 1296 : ℝ), (-1 / 648 : ℝ), (-1 / 324 : ℝ), (-1 / 648 : ℝ), (-1 / 216 : ℝ), (-1 / 108 : ℝ)], ![(-1 / 216 : ℝ), (-1 / 432 : ℝ), (-1 / 1296 : ℝ), (-1 / 648 : ℝ), (35 / 1296 : ℝ), (-1 / 2592 : ℝ), (-1 / 864 : ℝ), (-1 / 432 : ℝ), (-1 / 432 : ℝ), (-1 / 864 : ℝ), (-1 / 2592 : ℝ), (-1 / 1296 : ℝ), (-1 / 648 : ℝ), (-1 / 1296 : ℝ), (-1 / 432 : ℝ), (-1 / 216 : ℝ)], ![(-1 / 432 : ℝ), (-1 / 864 : ℝ), (-1 / 2592 : ℝ), (-1 / 1296 : ℝ), (-1 / 2592 : ℝ), (71 / 5184 : ℝ), (-1 / 1728 : ℝ), (-1 / 864 : ℝ), (-1 / 864 : ℝ), (-1 / 1728 : ℝ), (-1 / 5184 : ℝ), (-1 / 2592 : ℝ), (-1 / 1296 : ℝ), (-1 / 2592 : ℝ), (-1 / 864 : ℝ), (-1 / 432 : ℝ)], ![(-1 / 144 : ℝ), (-1 / 288 : ℝ), (-1 / 864 : ℝ), (-1 / 432 : ℝ), (-1 / 864 : ℝ), (-1 / 1728 : ℝ), (23 / 576 : ℝ), (-1 / 288 : ℝ), (-1 / 288 : ℝ), (-1 / 576 : ℝ), (-1 / 1728 : ℝ), (-1 / 864 : ℝ), (-1 / 432 : ℝ), (-1 / 864 : ℝ), (-1 / 288 : ℝ), (-1 / 144 : ℝ)], ![(-1 / 72 : ℝ), (-1 / 144 : ℝ), (-1 / 432 : ℝ), (-1 / 216 : ℝ), (-1 / 432 : ℝ), (-1 / 864 : ℝ), (-1 / 288 : ℝ), (11 / 144 : ℝ), (-1 / 144 : ℝ), (-1 / 288 : ℝ), (-1 / 864 : ℝ), (-1 / 432 : ℝ), (-1 / 216 : ℝ), (-1 / 432 : ℝ), (-1 / 144 : ℝ), (-1 / 72 : ℝ)], ![(-1 / 72 : ℝ), (-1 / 144 : ℝ), (-1 / 432 : ℝ), (-1 / 216 : ℝ), (-1 / 432 : ℝ), (-1 / 864 : ℝ), (-1 / 288 : ℝ), (-1 / 144 : ℝ), (11 / 144 : ℝ), (-1 / 288 : ℝ), (-1 / 864 : ℝ), (-1 / 432 : ℝ), (-1 / 216 : ℝ), (-1 / 432 : ℝ), (-1 / 144 : ℝ), (-1 / 72 : ℝ)], ![(-1 / 144 : ℝ), (-1 / 288 : ℝ), (-1 / 864 : ℝ), (-1 / 432 : ℝ), (-1 / 864 : ℝ), (-1 / 1728 : ℝ), (-1 / 576 : ℝ), (-1 / 288 : ℝ), (-1 / 288 : ℝ), (23 / 576 : ℝ), (-1 / 1728 : ℝ), (-1 / 864 : ℝ), (-1 / 432 : ℝ), (-1 / 864 : ℝ), (-1 / 288 : ℝ), (-1 / 144 : ℝ)], ![(-1 / 432 : ℝ), (-1 / 864 : ℝ), (-1 / 2592 : ℝ), (-1 / 1296 : ℝ), (-1 / 2592 : ℝ), (-1 / 5184 : ℝ), (-1 / 1728 : ℝ), (-1 / 864 : ℝ), (-1 / 864 : ℝ), (-1 / 1728 : ℝ), (71 / 5184 : ℝ), (-1 / 2592 : ℝ), (-1 / 1296 : ℝ), (-1 / 2592 : ℝ), (-1 / 864 : ℝ), (-1 / 432 : ℝ)], ![(-1 / 216 : ℝ), (-1 / 432 : ℝ), (-1 / 1296 : ℝ), (-1 / 648 : ℝ), (-1 / 1296 : ℝ), (-1 / 2592 : ℝ), (-1 / 864 : ℝ), (-1 / 432 : ℝ), (-1 / 432 : ℝ), (-1 / 864 : ℝ), (-1 / 2592 : ℝ), (35 / 1296 : ℝ), (-1 / 648 : ℝ), (-1 / 1296 : ℝ), (-1 / 432 : ℝ), (-1 / 216 : ℝ)], ![(-1 / 108 : ℝ), (-1 / 216 : ℝ), (-1 / 648 : ℝ), (-1 / 324 : ℝ), (-1 / 648 : ℝ), (-1 / 1296 : ℝ), (-1 / 432 : ℝ), (-1 / 216 : ℝ), (-1 / 216 : ℝ), (-1 / 432 : ℝ), (-1 / 1296 : ℝ), (-1 / 648 : ℝ), (17 / 324 : ℝ), (-1 / 648 : ℝ), (-1 / 216 : ℝ), (-1 / 108 : ℝ)], ![(-1 / 216 : ℝ), (-1 / 432 : ℝ), (-1 / 1296 : ℝ), (-1 / 648 : ℝ), (-1 / 1296 : ℝ), (-1 / 2592 : ℝ), (-1 / 864 : ℝ), (-1 / 432 : ℝ), (-1 / 432 : ℝ), (-1 / 864 : ℝ), (-1 / 2592 : ℝ), (-1 / 1296 : ℝ), (-1 / 648 : ℝ), (35 / 1296 : ℝ), (-1 / 432 : ℝ), (-1 / 216 : ℝ)], ![(-1 / 72 : ℝ), (-1 / 144 : ℝ), (-1 / 432 : ℝ), (-1 / 216 : ℝ), (-1 / 432 : ℝ), (-1 / 864 : ℝ), (-1 / 288 : ℝ), (-1 / 144 : ℝ), (-1 / 144 : ℝ), (-1 / 288 : ℝ), (-1 / 864 : ℝ), (-1 / 432 : ℝ), (-1 / 216 : ℝ), (-1 / 432 : ℝ), (11 / 144 : ℝ), (-1 / 72 : ℝ)], ![(-1 / 36 : ℝ), (-1 / 72 : ℝ), (-1 / 216 : ℝ), (-1 / 108 : ℝ), (-1 / 216 : ℝ), (-1 / 432 : ℝ), (-1 / 144 : ℝ), (-1 / 72 : ℝ), (-1 / 72 : ℝ), (-1 / 144 : ℝ), (-1 / 432 : ℝ), (-1 / 216 : ℝ), (-1 / 108 : ℝ), (-1 / 216 : ℝ), (-1 / 72 : ℝ), (5 / 36 : ℝ)]]
noncomputable def scoreCoefficients : Fin 2 → Fin 16 → ℝ := ![![(2 : ℝ), (-1 : ℝ), (1 : ℝ), (1 : ℝ), (-1 : ℝ), (-4 : ℝ), (-2 : ℝ), (-2 : ℝ), (1 : ℝ), (-2 : ℝ), (0 : ℝ), (0 : ℝ), (1 : ℝ), (-2 : ℝ), (0 : ℝ), (0 : ℝ)], ![(0 : ℝ), (0 : ℝ), (1 : ℝ), (-1 / 2 : ℝ), (0 : ℝ), (0 : ℝ), (1 : ℝ), (-1 / 2 : ℝ), (1 : ℝ), (1 : ℝ), (2 : ℝ), (1 / 2 : ℝ), (-1 / 2 : ℝ), (-1 / 2 : ℝ), (1 / 2 : ℝ), (-1 : ℝ)]]
noncomputable def candidateCoefficients : Fin 1 → Fin 16 → ℝ := ![![(-88 / 81 : ℝ), (44 / 81 : ℝ), (-68 / 81 : ℝ), (-32 / 81 : ℝ), (44 / 81 : ℝ), (176 / 81 : ℝ), (64 / 81 : ℝ), (100 / 81 : ℝ), (-68 / 81 : ℝ), (64 / 81 : ℝ), (-16 / 27 : ℝ), (-4 / 27 : ℝ), (-32 / 81 : ℝ), (100 / 81 : ℝ), (-4 / 27 : ℝ), (8 / 27 : ℝ)]]
noncomputable def retainedCoefficients : Fin 1 → Fin 16 → ℝ := ![![(-256 / 243 : ℝ), (8 / 243 : ℝ), (-80 / 81 : ℝ), (-8 / 81 : ℝ), (-4 / 27 : ℝ), (28 / 9 : ℝ), (68 / 81 : ℝ), (92 / 81 : ℝ), (-160 / 243 : ℝ), (104 / 243 : ℝ), (-16 / 27 : ℝ), (8 / 27 : ℝ), (-76 / 81 : ℝ), (188 / 81 : ℝ), (4 / 81 : ℝ), (28 / 81 : ℝ)]]
noncomputable def spanWeights : Fin 1 → Fin 2 → ℝ := ![![(-44 / 81 : ℝ), (-8 / 27 : ℝ)]]
noncomputable def meanCenter : Fin 16 → ℝ := ![(1 / 6 : ℝ), (1 / 12 : ℝ), (1 / 36 : ℝ), (1 / 18 : ℝ), (1 / 36 : ℝ), (1 / 72 : ℝ), (1 / 24 : ℝ), (1 / 12 : ℝ), (1 / 12 : ℝ), (1 / 24 : ℝ), (1 / 72 : ℝ), (1 / 36 : ℝ), (1 / 18 : ℝ), (1 / 36 : ℝ), (1 / 12 : ℝ), (1 / 6 : ℝ)]
def observationNames : Fin 16 → String := !["Trajectory0", "Trajectory1", "Trajectory2", "Trajectory3", "Trajectory4", "Trajectory5", "Trajectory6", "Trajectory7", "Trajectory8", "Trajectory9", "Trajectory10", "Trajectory11", "Trajectory12", "Trajectory13", "Trajectory14", "Trajectory15"]
def sourceBinding : String := "2b7a82bd886cd0c90929a293fc838b5eebfce71e18eeaccdbeb184c6dedd2f07"
def modelBinding : String := "ab48a0fdd6a630cf651d6e2f67bf79058914665df8793382d9e63602c22ddfed"
def pointBinding : String := "5708b72bc84a83052bcdaffe6e5ae599d86d0d927a4e407d1ea7c4a2cf3c9226"
def contractBinding : String := "d6c729607747db72b2603c8b32458ebab36e14d01f89b369431021dabe2f042c"

variable {Ω : Type*} [MeasurableSpace Ω]

noncomputable def candidate (P : Measure Ω) [IsProbabilityMeasure P]
    (z : Fin 16 → ↥(L2ZeroMean P)) (k : Fin 1) : ↥(L2ZeroMean P) :=
  AutoEIF.FiniteScoreLift.combination (candidateCoefficients k) z

noncomputable def retained (P : Measure Ω) [IsProbabilityMeasure P]
    (z : Fin 16 → ↥(L2ZeroMean P)) (k : Fin 1) : ↥(L2ZeroMean P) :=
  AutoEIF.FiniteScoreLift.combination (retainedCoefficients k) z

noncomputable def scoreSpan (P : Measure Ω) [IsProbabilityMeasure P]
    (z : Fin 16 → ↥(L2ZeroMean P)) : Submodule ℝ ↥(L2ZeroMean P) :=
  AutoEIF.FiniteScoreLift.tangent z scoreCoefficients

theorem normal_equation_0_0 :
    AutoEIF.FiniteScoreLift.covariancePairing noiseCovariance (candidateCoefficients (0 : Fin 1))
      (scoreCoefficients (0 : Fin 2)) =
    AutoEIF.FiniteScoreLift.covariancePairing noiseCovariance (retainedCoefficients (0 : Fin 1))
      (scoreCoefficients (0 : Fin 2)) := by
  simp only [AutoEIF.FiniteScoreLift.covariancePairing, noiseCovariance, candidateCoefficients,
    retainedCoefficients, scoreCoefficients, Fin.sum_univ_succ,
    Matrix.cons_val_zero, Matrix.cons_val_succ] <;> norm_num

theorem normal_equation_0_1 :
    AutoEIF.FiniteScoreLift.covariancePairing noiseCovariance (candidateCoefficients (0 : Fin 1))
      (scoreCoefficients (Fin.succ (0 : Fin 1))) =
    AutoEIF.FiniteScoreLift.covariancePairing noiseCovariance (retainedCoefficients (0 : Fin 1))
      (scoreCoefficients (Fin.succ (0 : Fin 1))) := by
  simp only [AutoEIF.FiniteScoreLift.covariancePairing, noiseCovariance, candidateCoefficients,
    retainedCoefficients, scoreCoefficients, Fin.sum_univ_succ,
    Matrix.cons_val_zero, Matrix.cons_val_succ] <;> norm_num

theorem concrete_normal_equations : ∀ k : Fin 1, ∀ j : Fin 2,
    AutoEIF.FiniteScoreLift.covariancePairing noiseCovariance (candidateCoefficients k) (scoreCoefficients j) =
    AutoEIF.FiniteScoreLift.covariancePairing noiseCovariance (retainedCoefficients k) (scoreCoefficients j) := by
  intro k j
  fin_cases k
  · fin_cases j
    · exact normal_equation_0_0
    · exact normal_equation_0_1

theorem span_coefficient_0_0 :
    candidateCoefficients (0 : Fin 1) (0 : Fin 16) =
      ∑ j, spanWeights (0 : Fin 1) j * scoreCoefficients j (0 : Fin 16) := by
  simp only [candidateCoefficients, spanWeights, scoreCoefficients, Fin.sum_univ_succ,
    Matrix.cons_val_zero, Matrix.cons_val_succ] <;> norm_num

theorem span_coefficient_0_1 :
    candidateCoefficients (0 : Fin 1) (Fin.succ (0 : Fin 15)) =
      ∑ j, spanWeights (0 : Fin 1) j * scoreCoefficients j (Fin.succ (0 : Fin 15)) := by
  simp only [candidateCoefficients, spanWeights, scoreCoefficients, Fin.sum_univ_succ,
    Matrix.cons_val_zero, Matrix.cons_val_succ] <;> norm_num

theorem span_coefficient_0_2 :
    candidateCoefficients (0 : Fin 1) (Fin.succ (Fin.succ (0 : Fin 14))) =
      ∑ j, spanWeights (0 : Fin 1) j * scoreCoefficients j (Fin.succ (Fin.succ (0 : Fin 14))) := by
  simp only [candidateCoefficients, spanWeights, scoreCoefficients, Fin.sum_univ_succ,
    Matrix.cons_val_zero, Matrix.cons_val_succ] <;> norm_num

theorem span_coefficient_0_3 :
    candidateCoefficients (0 : Fin 1) (Fin.succ (Fin.succ (Fin.succ (0 : Fin 13)))) =
      ∑ j, spanWeights (0 : Fin 1) j * scoreCoefficients j (Fin.succ (Fin.succ (Fin.succ (0 : Fin 13)))) := by
  simp only [candidateCoefficients, spanWeights, scoreCoefficients, Fin.sum_univ_succ,
    Matrix.cons_val_zero, Matrix.cons_val_succ] <;> norm_num

theorem span_coefficient_0_4 :
    candidateCoefficients (0 : Fin 1) (Fin.succ (Fin.succ (Fin.succ (Fin.succ (0 : Fin 12))))) =
      ∑ j, spanWeights (0 : Fin 1) j * scoreCoefficients j (Fin.succ (Fin.succ (Fin.succ (Fin.succ (0 : Fin 12))))) := by
  simp only [candidateCoefficients, spanWeights, scoreCoefficients, Fin.sum_univ_succ,
    Matrix.cons_val_zero, Matrix.cons_val_succ] <;> norm_num

theorem span_coefficient_0_5 :
    candidateCoefficients (0 : Fin 1) (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (0 : Fin 11)))))) =
      ∑ j, spanWeights (0 : Fin 1) j * scoreCoefficients j (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (0 : Fin 11)))))) := by
  simp only [candidateCoefficients, spanWeights, scoreCoefficients, Fin.sum_univ_succ,
    Matrix.cons_val_zero, Matrix.cons_val_succ] <;> norm_num

theorem span_coefficient_0_6 :
    candidateCoefficients (0 : Fin 1) (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (0 : Fin 10))))))) =
      ∑ j, spanWeights (0 : Fin 1) j * scoreCoefficients j (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (0 : Fin 10))))))) := by
  simp only [candidateCoefficients, spanWeights, scoreCoefficients, Fin.sum_univ_succ,
    Matrix.cons_val_zero, Matrix.cons_val_succ] <;> norm_num

theorem span_coefficient_0_7 :
    candidateCoefficients (0 : Fin 1) (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (0 : Fin 9)))))))) =
      ∑ j, spanWeights (0 : Fin 1) j * scoreCoefficients j (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (0 : Fin 9)))))))) := by
  simp only [candidateCoefficients, spanWeights, scoreCoefficients, Fin.sum_univ_succ,
    Matrix.cons_val_zero, Matrix.cons_val_succ] <;> norm_num

theorem span_coefficient_0_8 :
    candidateCoefficients (0 : Fin 1) (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (0 : Fin 8))))))))) =
      ∑ j, spanWeights (0 : Fin 1) j * scoreCoefficients j (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (0 : Fin 8))))))))) := by
  simp only [candidateCoefficients, spanWeights, scoreCoefficients, Fin.sum_univ_succ,
    Matrix.cons_val_zero, Matrix.cons_val_succ] <;> norm_num

theorem span_coefficient_0_9 :
    candidateCoefficients (0 : Fin 1) (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (0 : Fin 7)))))))))) =
      ∑ j, spanWeights (0 : Fin 1) j * scoreCoefficients j (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (0 : Fin 7)))))))))) := by
  simp only [candidateCoefficients, spanWeights, scoreCoefficients, Fin.sum_univ_succ,
    Matrix.cons_val_zero, Matrix.cons_val_succ] <;> norm_num

theorem span_coefficient_0_10 :
    candidateCoefficients (0 : Fin 1) (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (0 : Fin 6))))))))))) =
      ∑ j, spanWeights (0 : Fin 1) j * scoreCoefficients j (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (0 : Fin 6))))))))))) := by
  simp only [candidateCoefficients, spanWeights, scoreCoefficients, Fin.sum_univ_succ,
    Matrix.cons_val_zero, Matrix.cons_val_succ] <;> norm_num

theorem span_coefficient_0_11 :
    candidateCoefficients (0 : Fin 1) (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (0 : Fin 5)))))))))))) =
      ∑ j, spanWeights (0 : Fin 1) j * scoreCoefficients j (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (0 : Fin 5)))))))))))) := by
  simp only [candidateCoefficients, spanWeights, scoreCoefficients, Fin.sum_univ_succ,
    Matrix.cons_val_zero, Matrix.cons_val_succ] <;> norm_num

theorem span_coefficient_0_12 :
    candidateCoefficients (0 : Fin 1) (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (0 : Fin 4))))))))))))) =
      ∑ j, spanWeights (0 : Fin 1) j * scoreCoefficients j (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (0 : Fin 4))))))))))))) := by
  simp only [candidateCoefficients, spanWeights, scoreCoefficients, Fin.sum_univ_succ,
    Matrix.cons_val_zero, Matrix.cons_val_succ] <;> norm_num

theorem span_coefficient_0_13 :
    candidateCoefficients (0 : Fin 1) (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (0 : Fin 3)))))))))))))) =
      ∑ j, spanWeights (0 : Fin 1) j * scoreCoefficients j (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (0 : Fin 3)))))))))))))) := by
  simp only [candidateCoefficients, spanWeights, scoreCoefficients, Fin.sum_univ_succ,
    Matrix.cons_val_zero, Matrix.cons_val_succ] <;> norm_num

theorem span_coefficient_0_14 :
    candidateCoefficients (0 : Fin 1) (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (0 : Fin 2))))))))))))))) =
      ∑ j, spanWeights (0 : Fin 1) j * scoreCoefficients j (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (0 : Fin 2))))))))))))))) := by
  simp only [candidateCoefficients, spanWeights, scoreCoefficients, Fin.sum_univ_succ,
    Matrix.cons_val_zero, Matrix.cons_val_succ] <;> norm_num

theorem span_coefficient_0_15 :
    candidateCoefficients (0 : Fin 1) (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (0 : Fin 1)))))))))))))))) =
      ∑ j, spanWeights (0 : Fin 1) j * scoreCoefficients j (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (Fin.succ (0 : Fin 1)))))))))))))))) := by
  simp only [candidateCoefficients, spanWeights, scoreCoefficients, Fin.sum_univ_succ,
    Matrix.cons_val_zero, Matrix.cons_val_succ] <;> norm_num

theorem concrete_span_coefficients : ∀ k : Fin 1, ∀ i : Fin 16,
    candidateCoefficients k i = ∑ j, spanWeights k j * scoreCoefficients j i := by
  intro k i
  fin_cases k
  · fin_cases i
    · exact span_coefficient_0_0
    · exact span_coefficient_0_1
    · exact span_coefficient_0_2
    · exact span_coefficient_0_3
    · exact span_coefficient_0_4
    · exact span_coefficient_0_5
    · exact span_coefficient_0_6
    · exact span_coefficient_0_7
    · exact span_coefficient_0_8
    · exact span_coefficient_0_9
    · exact span_coefficient_0_10
    · exact span_coefficient_0_11
    · exact span_coefficient_0_12
    · exact span_coefficient_0_13
    · exact span_coefficient_0_14
    · exact span_coefficient_0_15

/-- Relative to the bound retained derivative and the declared score tangent.
The normal equations and membership are proved above, not hypotheses here. -/
theorem autoeif_certificate (P : Measure Ω) [IsProbabilityMeasure P]
    (z : Fin 16 → ↥(L2ZeroMean P))
    (hCov : ∀ i j, ⟪z i, z j⟫_ℝ = noiseCovariance i j) :
    (∀ k : Fin 1, IsEfficientInfluenceFunction P (scoreSpan P z)
      (AutoEIF.FiniteScoreLift.derivative (scoreSpan P z) (retained P z k)) (candidate P z k)) ∧
    (∀ a : Fin 1 → ℝ, IsEfficientInfluenceFunction P (scoreSpan P z)
      (AutoEIF.FiniteScoreLift.derivative (scoreSpan P z) (AutoEIF.FiniteScoreLift.combination a (retained P z)))
      (AutoEIF.FiniteScoreLift.combination a (candidate P z))) := by
  have hEach := AutoEIF.FiniteScoreLift.isEIF_of_coefficients z noiseCovariance scoreCoefficients
    retainedCoefficients candidateCoefficients spanWeights hCov
    concrete_normal_equations concrete_span_coefficients
  refine ⟨hEach, ?_⟩
  intro a
  exact AutoEIF.FiniteScoreLift.contrast_isEIF (scoreSpan P z) (retained P z) (candidate P z) hEach a

#print axioms concrete_normal_equations
#print axioms concrete_span_coefficients
#print axioms autoeif_certificate
end AutoEIF.GeneratedFiniteScore


/-! ## Type witness

Compilation and a clean axiom print establish that *something* was proved. They
do not establish *which* proposition. This declaration elaborates only if
`AutoEIF.GeneratedFiniteScore.autoeif_certificate` has exactly the type the proof route declared it would prove: the
declared functional, tangent space, derivative and candidate.

This copy lets anyone re-checking this file with `lean` re-check the binding. It
is generated together with the theorem, so it is not the check the verdict rests
on: AutoEIF's audit re-elaborates the same declared type outside this file, in
an environment rebuilt from the pinned imports where this file's own syntax and
elaborator extensions are not active, and accepts the certificate only if that
elaboration succeeds. -/
theorem AutoEIF.GeneratedFiniteScore.autoeif_certificate_binds_declared_statement :
    ∀ {Ω : Type*} [MeasurableSpace Ω] (P : Measure Ω) [IsProbabilityMeasure P] (z : Fin 16 → ↥(L2ZeroMean P)) (hCov : ∀ i j, ⟪z i, z j⟫_ℝ = (![![(5 / 36 : ℝ), (-1 / 72 : ℝ), (-1 / 216 : ℝ), (-1 / 108 : ℝ), (-1 / 216 : ℝ), (-1 / 432 : ℝ), (-1 / 144 : ℝ), (-1 / 72 : ℝ), (-1 / 72 : ℝ), (-1 / 144 : ℝ), (-1 / 432 : ℝ), (-1 / 216 : ℝ), (-1 / 108 : ℝ), (-1 / 216 : ℝ), (-1 / 72 : ℝ), (-1 / 36 : ℝ)], ![(-1 / 72 : ℝ), (11 / 144 : ℝ), (-1 / 432 : ℝ), (-1 / 216 : ℝ), (-1 / 432 : ℝ), (-1 / 864 : ℝ), (-1 / 288 : ℝ), (-1 / 144 : ℝ), (-1 / 144 : ℝ), (-1 / 288 : ℝ), (-1 / 864 : ℝ), (-1 / 432 : ℝ), (-1 / 216 : ℝ), (-1 / 432 : ℝ), (-1 / 144 : ℝ), (-1 / 72 : ℝ)], ![(-1 / 216 : ℝ), (-1 / 432 : ℝ), (35 / 1296 : ℝ), (-1 / 648 : ℝ), (-1 / 1296 : ℝ), (-1 / 2592 : ℝ), (-1 / 864 : ℝ), (-1 / 432 : ℝ), (-1 / 432 : ℝ), (-1 / 864 : ℝ), (-1 / 2592 : ℝ), (-1 / 1296 : ℝ), (-1 / 648 : ℝ), (-1 / 1296 : ℝ), (-1 / 432 : ℝ), (-1 / 216 : ℝ)], ![(-1 / 108 : ℝ), (-1 / 216 : ℝ), (-1 / 648 : ℝ), (17 / 324 : ℝ), (-1 / 648 : ℝ), (-1 / 1296 : ℝ), (-1 / 432 : ℝ), (-1 / 216 : ℝ), (-1 / 216 : ℝ), (-1 / 432 : ℝ), (-1 / 1296 : ℝ), (-1 / 648 : ℝ), (-1 / 324 : ℝ), (-1 / 648 : ℝ), (-1 / 216 : ℝ), (-1 / 108 : ℝ)], ![(-1 / 216 : ℝ), (-1 / 432 : ℝ), (-1 / 1296 : ℝ), (-1 / 648 : ℝ), (35 / 1296 : ℝ), (-1 / 2592 : ℝ), (-1 / 864 : ℝ), (-1 / 432 : ℝ), (-1 / 432 : ℝ), (-1 / 864 : ℝ), (-1 / 2592 : ℝ), (-1 / 1296 : ℝ), (-1 / 648 : ℝ), (-1 / 1296 : ℝ), (-1 / 432 : ℝ), (-1 / 216 : ℝ)], ![(-1 / 432 : ℝ), (-1 / 864 : ℝ), (-1 / 2592 : ℝ), (-1 / 1296 : ℝ), (-1 / 2592 : ℝ), (71 / 5184 : ℝ), (-1 / 1728 : ℝ), (-1 / 864 : ℝ), (-1 / 864 : ℝ), (-1 / 1728 : ℝ), (-1 / 5184 : ℝ), (-1 / 2592 : ℝ), (-1 / 1296 : ℝ), (-1 / 2592 : ℝ), (-1 / 864 : ℝ), (-1 / 432 : ℝ)], ![(-1 / 144 : ℝ), (-1 / 288 : ℝ), (-1 / 864 : ℝ), (-1 / 432 : ℝ), (-1 / 864 : ℝ), (-1 / 1728 : ℝ), (23 / 576 : ℝ), (-1 / 288 : ℝ), (-1 / 288 : ℝ), (-1 / 576 : ℝ), (-1 / 1728 : ℝ), (-1 / 864 : ℝ), (-1 / 432 : ℝ), (-1 / 864 : ℝ), (-1 / 288 : ℝ), (-1 / 144 : ℝ)], ![(-1 / 72 : ℝ), (-1 / 144 : ℝ), (-1 / 432 : ℝ), (-1 / 216 : ℝ), (-1 / 432 : ℝ), (-1 / 864 : ℝ), (-1 / 288 : ℝ), (11 / 144 : ℝ), (-1 / 144 : ℝ), (-1 / 288 : ℝ), (-1 / 864 : ℝ), (-1 / 432 : ℝ), (-1 / 216 : ℝ), (-1 / 432 : ℝ), (-1 / 144 : ℝ), (-1 / 72 : ℝ)], ![(-1 / 72 : ℝ), (-1 / 144 : ℝ), (-1 / 432 : ℝ), (-1 / 216 : ℝ), (-1 / 432 : ℝ), (-1 / 864 : ℝ), (-1 / 288 : ℝ), (-1 / 144 : ℝ), (11 / 144 : ℝ), (-1 / 288 : ℝ), (-1 / 864 : ℝ), (-1 / 432 : ℝ), (-1 / 216 : ℝ), (-1 / 432 : ℝ), (-1 / 144 : ℝ), (-1 / 72 : ℝ)], ![(-1 / 144 : ℝ), (-1 / 288 : ℝ), (-1 / 864 : ℝ), (-1 / 432 : ℝ), (-1 / 864 : ℝ), (-1 / 1728 : ℝ), (-1 / 576 : ℝ), (-1 / 288 : ℝ), (-1 / 288 : ℝ), (23 / 576 : ℝ), (-1 / 1728 : ℝ), (-1 / 864 : ℝ), (-1 / 432 : ℝ), (-1 / 864 : ℝ), (-1 / 288 : ℝ), (-1 / 144 : ℝ)], ![(-1 / 432 : ℝ), (-1 / 864 : ℝ), (-1 / 2592 : ℝ), (-1 / 1296 : ℝ), (-1 / 2592 : ℝ), (-1 / 5184 : ℝ), (-1 / 1728 : ℝ), (-1 / 864 : ℝ), (-1 / 864 : ℝ), (-1 / 1728 : ℝ), (71 / 5184 : ℝ), (-1 / 2592 : ℝ), (-1 / 1296 : ℝ), (-1 / 2592 : ℝ), (-1 / 864 : ℝ), (-1 / 432 : ℝ)], ![(-1 / 216 : ℝ), (-1 / 432 : ℝ), (-1 / 1296 : ℝ), (-1 / 648 : ℝ), (-1 / 1296 : ℝ), (-1 / 2592 : ℝ), (-1 / 864 : ℝ), (-1 / 432 : ℝ), (-1 / 432 : ℝ), (-1 / 864 : ℝ), (-1 / 2592 : ℝ), (35 / 1296 : ℝ), (-1 / 648 : ℝ), (-1 / 1296 : ℝ), (-1 / 432 : ℝ), (-1 / 216 : ℝ)], ![(-1 / 108 : ℝ), (-1 / 216 : ℝ), (-1 / 648 : ℝ), (-1 / 324 : ℝ), (-1 / 648 : ℝ), (-1 / 1296 : ℝ), (-1 / 432 : ℝ), (-1 / 216 : ℝ), (-1 / 216 : ℝ), (-1 / 432 : ℝ), (-1 / 1296 : ℝ), (-1 / 648 : ℝ), (17 / 324 : ℝ), (-1 / 648 : ℝ), (-1 / 216 : ℝ), (-1 / 108 : ℝ)], ![(-1 / 216 : ℝ), (-1 / 432 : ℝ), (-1 / 1296 : ℝ), (-1 / 648 : ℝ), (-1 / 1296 : ℝ), (-1 / 2592 : ℝ), (-1 / 864 : ℝ), (-1 / 432 : ℝ), (-1 / 432 : ℝ), (-1 / 864 : ℝ), (-1 / 2592 : ℝ), (-1 / 1296 : ℝ), (-1 / 648 : ℝ), (35 / 1296 : ℝ), (-1 / 432 : ℝ), (-1 / 216 : ℝ)], ![(-1 / 72 : ℝ), (-1 / 144 : ℝ), (-1 / 432 : ℝ), (-1 / 216 : ℝ), (-1 / 432 : ℝ), (-1 / 864 : ℝ), (-1 / 288 : ℝ), (-1 / 144 : ℝ), (-1 / 144 : ℝ), (-1 / 288 : ℝ), (-1 / 864 : ℝ), (-1 / 432 : ℝ), (-1 / 216 : ℝ), (-1 / 432 : ℝ), (11 / 144 : ℝ), (-1 / 72 : ℝ)], ![(-1 / 36 : ℝ), (-1 / 72 : ℝ), (-1 / 216 : ℝ), (-1 / 108 : ℝ), (-1 / 216 : ℝ), (-1 / 432 : ℝ), (-1 / 144 : ℝ), (-1 / 72 : ℝ), (-1 / 72 : ℝ), (-1 / 144 : ℝ), (-1 / 432 : ℝ), (-1 / 216 : ℝ), (-1 / 108 : ℝ), (-1 / 216 : ℝ), (-1 / 72 : ℝ), (5 / 36 : ℝ)]] : Fin 16 → Fin 16 → ℝ) i j),
  (∀ k : Fin 1, _root_.AsymptoticStatistics.Core.Pathwise.IsEfficientInfluenceFunction P (AutoEIF.FiniteScoreLift.tangent z (![![(2 : ℝ), (-1 : ℝ), (1 : ℝ), (1 : ℝ), (-1 : ℝ), (-4 : ℝ), (-2 : ℝ), (-2 : ℝ), (1 : ℝ), (-2 : ℝ), (0 : ℝ), (0 : ℝ), (1 : ℝ), (-2 : ℝ), (0 : ℝ), (0 : ℝ)], ![(0 : ℝ), (0 : ℝ), (1 : ℝ), (-1 / 2 : ℝ), (0 : ℝ), (0 : ℝ), (1 : ℝ), (-1 / 2 : ℝ), (1 : ℝ), (1 : ℝ), (2 : ℝ), (1 / 2 : ℝ), (-1 / 2 : ℝ), (-1 / 2 : ℝ), (1 / 2 : ℝ), (-1 : ℝ)]] : Fin 2 → Fin 16 → ℝ)) (AutoEIF.FiniteScoreLift.derivative (AutoEIF.FiniteScoreLift.tangent z (![![(2 : ℝ), (-1 : ℝ), (1 : ℝ), (1 : ℝ), (-1 : ℝ), (-4 : ℝ), (-2 : ℝ), (-2 : ℝ), (1 : ℝ), (-2 : ℝ), (0 : ℝ), (0 : ℝ), (1 : ℝ), (-2 : ℝ), (0 : ℝ), (0 : ℝ)], ![(0 : ℝ), (0 : ℝ), (1 : ℝ), (-1 / 2 : ℝ), (0 : ℝ), (0 : ℝ), (1 : ℝ), (-1 / 2 : ℝ), (1 : ℝ), (1 : ℝ), (2 : ℝ), (1 / 2 : ℝ), (-1 / 2 : ℝ), (-1 / 2 : ℝ), (1 / 2 : ℝ), (-1 : ℝ)]] : Fin 2 → Fin 16 → ℝ)) ((fun k : Fin 1 => AutoEIF.FiniteScoreLift.combination ((![![(-256 / 243 : ℝ), (8 / 243 : ℝ), (-80 / 81 : ℝ), (-8 / 81 : ℝ), (-4 / 27 : ℝ), (28 / 9 : ℝ), (68 / 81 : ℝ), (92 / 81 : ℝ), (-160 / 243 : ℝ), (104 / 243 : ℝ), (-16 / 27 : ℝ), (8 / 27 : ℝ), (-76 / 81 : ℝ), (188 / 81 : ℝ), (4 / 81 : ℝ), (28 / 81 : ℝ)]] : Fin 1 → Fin 16 → ℝ) k) z) k)) ((fun k : Fin 1 => AutoEIF.FiniteScoreLift.combination ((![![(-88 / 81 : ℝ), (44 / 81 : ℝ), (-68 / 81 : ℝ), (-32 / 81 : ℝ), (44 / 81 : ℝ), (176 / 81 : ℝ), (64 / 81 : ℝ), (100 / 81 : ℝ), (-68 / 81 : ℝ), (64 / 81 : ℝ), (-16 / 27 : ℝ), (-4 / 27 : ℝ), (-32 / 81 : ℝ), (100 / 81 : ℝ), (-4 / 27 : ℝ), (8 / 27 : ℝ)]] : Fin 1 → Fin 16 → ℝ) k) z) k)) ∧
  (∀ a : Fin 1 → ℝ, _root_.AsymptoticStatistics.Core.Pathwise.IsEfficientInfluenceFunction P (AutoEIF.FiniteScoreLift.tangent z (![![(2 : ℝ), (-1 : ℝ), (1 : ℝ), (1 : ℝ), (-1 : ℝ), (-4 : ℝ), (-2 : ℝ), (-2 : ℝ), (1 : ℝ), (-2 : ℝ), (0 : ℝ), (0 : ℝ), (1 : ℝ), (-2 : ℝ), (0 : ℝ), (0 : ℝ)], ![(0 : ℝ), (0 : ℝ), (1 : ℝ), (-1 / 2 : ℝ), (0 : ℝ), (0 : ℝ), (1 : ℝ), (-1 / 2 : ℝ), (1 : ℝ), (1 : ℝ), (2 : ℝ), (1 / 2 : ℝ), (-1 / 2 : ℝ), (-1 / 2 : ℝ), (1 / 2 : ℝ), (-1 : ℝ)]] : Fin 2 → Fin 16 → ℝ)) (AutoEIF.FiniteScoreLift.derivative (AutoEIF.FiniteScoreLift.tangent z (![![(2 : ℝ), (-1 : ℝ), (1 : ℝ), (1 : ℝ), (-1 : ℝ), (-4 : ℝ), (-2 : ℝ), (-2 : ℝ), (1 : ℝ), (-2 : ℝ), (0 : ℝ), (0 : ℝ), (1 : ℝ), (-2 : ℝ), (0 : ℝ), (0 : ℝ)], ![(0 : ℝ), (0 : ℝ), (1 : ℝ), (-1 / 2 : ℝ), (0 : ℝ), (0 : ℝ), (1 : ℝ), (-1 / 2 : ℝ), (1 : ℝ), (1 : ℝ), (2 : ℝ), (1 / 2 : ℝ), (-1 / 2 : ℝ), (-1 / 2 : ℝ), (1 / 2 : ℝ), (-1 : ℝ)]] : Fin 2 → Fin 16 → ℝ)) (AutoEIF.FiniteScoreLift.combination a (fun k : Fin 1 => AutoEIF.FiniteScoreLift.combination ((![![(-256 / 243 : ℝ), (8 / 243 : ℝ), (-80 / 81 : ℝ), (-8 / 81 : ℝ), (-4 / 27 : ℝ), (28 / 9 : ℝ), (68 / 81 : ℝ), (92 / 81 : ℝ), (-160 / 243 : ℝ), (104 / 243 : ℝ), (-16 / 27 : ℝ), (8 / 27 : ℝ), (-76 / 81 : ℝ), (188 / 81 : ℝ), (4 / 81 : ℝ), (28 / 81 : ℝ)]] : Fin 1 → Fin 16 → ℝ) k) z))) (AutoEIF.FiniteScoreLift.combination a (fun k : Fin 1 => AutoEIF.FiniteScoreLift.combination ((![![(-88 / 81 : ℝ), (44 / 81 : ℝ), (-68 / 81 : ℝ), (-32 / 81 : ℝ), (44 / 81 : ℝ), (176 / 81 : ℝ), (64 / 81 : ℝ), (100 / 81 : ℝ), (-68 / 81 : ℝ), (64 / 81 : ℝ), (-16 / 27 : ℝ), (-4 / 27 : ℝ), (-32 / 81 : ℝ), (100 / 81 : ℝ), (-4 / 27 : ℝ), (8 / 27 : ℝ)]] : Fin 1 → Fin 16 → ℝ) k) z))) :=
  @AutoEIF.GeneratedFiniteScore.autoeif_certificate

#print axioms AutoEIF.GeneratedFiniteScore.autoeif_certificate_binds_declared_statement
