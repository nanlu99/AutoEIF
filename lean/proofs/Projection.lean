/-
THE PROJECTED CERTIFICATE FOR A FINITE DECLARED SPAN.

WHAT THIS FILE IS FOR. On a restricted model `T ⊊ L²₀(P)` the efficient
influence function is the *projection* of any influence function onto `T`.
AutoEIF computes that projection symbolically (`project_symbolic.py`) by
Cramer's rule on the Gram system; this file is what a certificate of that
projection rests on, including when the candidate is not itself a declared
generator (`E[Y]` on `span{Z − E[Z]}`).

WHAT IS PROVED HERE, AND WHY IT IS THE REUSABLE PIECE. Let `S` be a set of
centred generators of `T = span S`, `h` the representer of the derivative, and
`φ` a candidate. The whole content of a projected certificate is

    ⟪φ, b⟫ = ⟪h, b⟫  for every generator b ∈ S      (the normal equations)
    φ ∈ span S                                       (membership)

Everything else — that the identity then holds on the whole of `T`, that `φ` is
therefore the EIF, that its norm does not exceed that of any other influence
function — is generic Hilbert-space reasoning that does not depend on the
dimension, on the estimand, or on how the coefficients were computed. Proving it
once here is what lets a generated certificate stay short as the span grows,
instead of expanding determinants inside an ever larger proof.

WHAT IS *NOT* PROVED HERE. Nothing in this file says the coefficients solve the
normal equations. That obligation lands in the generated certificate, where it
is a real algebraic goal discharged under an explicit non-degeneracy hypothesis
on the Gram determinant. This matters: real division is totalised in Lean
(`x / 0 = 0`), so a "projection" onto a degenerate span could otherwise be
accepted. Here it cannot be: a singular Gram makes the normal equations
unprovable, not automatically true.

The one thing an unsatisfiable non-degeneracy hypothesis WOULD do is make the
generated theorem vacuous. That is why AutoEIF refuses syntactically dependent
generators before generation (see `project_symbolic.project_symbolic`), and why
the hypothesis is shown in the report.
-/
import StatLean.AsymptoticStatistics.Core.EIF

open MeasureTheory
open scoped InnerProductSpace ENNReal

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

#print axioms smulC_toL2
#print axioms addC_toL2
#print axioms inner_candidate
#print axioms inner_eq_on_span
#print axioms inner_centred_eq
#print axioms isEIF_of_normal_equations
#print axioms projected_norm_le
#print axioms residual_orthogonal

end AutoEIF.Projection
