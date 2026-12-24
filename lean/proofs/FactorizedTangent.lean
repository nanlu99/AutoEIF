/-
THE BLOCK DECOMPOSITION OF A CHAIN-FACTORISED TANGENT SPACE.

WHAT THIS FILE IS FOR. `autoeif.model_compiler` compiles a declared chain
factorisation `p(v₁…v_n) = ∏_j p(v_j | v₁…v_{j−1})` into a tangent space

    T = ⊕_j T_j,   T_j = {u ∈ L²(P) : u is F_j-measurable, E[u | F_{j−1}] = 0},

keeping the blocks whose factor is left free and dropping the blocks whose
factor is declared known. Numerically the decomposition is *checked*: the
compiled projection is tested for idempotence, self-adjointness and
block-orthogonality on each law (`autoeif.projection.tangent_diagnostics`).

This file proves the decomposition's pieces against Mathlib's `condExp`:

  * `blocks_orthogonal`                  — distinct blocks are orthogonal;
  * `block_projection_memBlock`          — `E[f|F_{j+1}] − E[f|F_j]` IS in
                                           block `j`, so the blocks are
                                           inhabited for every `f`;
  * `blocks_orthogonal_of_projections`   — the two above, combined, so the
                                           orthogonality statement is visibly
                                           about a nonempty family;
  * `block_sum_eq_centred`               — the blocks TELESCOPE to `f − E[f]`;
  * `exists_nonzero_block_of_not_ae_const` — and therefore cannot all vanish
                                           unless `f` is a.e. constant;
  * `norm_zero_of_mem_span_other_blocks` — a direction in a DROPPED block that
                                           also lies in the finite sum of the
                                           retained blocks has zero norm.

SCOPE AND LIMITS.

  * SCORE ATTAINABILITY IS OPEN. Everything here is a statement about L²(P)
    and a filtration. None of it says that every element of `T_j` is the score
    at `t = 0` of an actual one-dimensional submodel that preserves the
    declared factorisation, nor that a declared parametric factor's generators
    arise from real paths of that factor. "These subspaces are orthogonal and
    sum correctly" is strictly weaker than "these are exactly the model's
    scores", and the second is what a `tangent_connection = "proved"` scope
    would require. A restricted compiled tangent without such a theorem
    reports `TANGENT_UNVERIFIED`; `tangent_connection = PROVED` is recorded
    only for models whose attainability is proved in Lean
    (`src/autoeif/formal/scope.py`, `src/autoeif/formal/request_declarations.py`).
  * `norm_zero_of_mem_span_other_blocks` covers FINITE sums drawn from the
    retained blocks, which is what the compiler builds. It is not a statement
    about the closed span, and closedness of the block sum is not proved here.
  * Generated projection certificates inline this file
    (`src/autoeif/formal/retained_projection_codegen.py`,
    `src/autoeif/formal/dag_projection_codegen.py`); it does not close the
    score-attainability gap above.

WHY THE INHABITATION LEMMAS ARE IN THIS FILE AT ALL. A theorem whose
hypotheses no nonzero object satisfies compiles, reports clean axioms, and says
nothing (compare `PsiDeriv.forall_t_pos_forces_zero`).
`block_projection_memBlock` constructs a block element from an ARBITRARY `f`,
and `exists_nonzero_block_of_not_ae_const` shows those elements are not all
zero whenever `f` is not a.e. constant. Together they are the non-vacuity
argument, as theorems rather than as a comment.
-/
import Mathlib.MeasureTheory.Function.ConditionalExpectation.Basic
import Mathlib.MeasureTheory.Function.ConditionalExpectation.PullOut
import Mathlib.MeasureTheory.Function.ConditionalExpectation.Real

open MeasureTheory
open scoped ENNReal

namespace AutoEIF.FactorizedTangent

variable {Ω : Type*} {m₀ : MeasurableSpace Ω} {P : Measure[m₀] Ω}

/-! ## Centring given a sub-sigma-algebra -/

/-- A conditionally centred function has mean zero. Every block of `T` sits
inside `L²₀(P)` because of this, not by assumption. -/
theorem integral_eq_zero_of_condExp_eq_zero
    {m : MeasurableSpace Ω} (hm : m ≤ m₀) [IsProbabilityMeasure P]
    {u : Ω → ℝ} (hu : P[u | m] =ᵐ[P] 0) :
    ∫ ω, u ω ∂P = 0 := by
  have h : ∫ ω, (P[u | m]) ω ∂P = ∫ ω, u ω ∂P := integral_condExp hm
  rw [← h, integral_congr_ae hu]
  simp

/-- **Orthogonality by conditioning.** If `u` is `m`-measurable and `v` is
centred given `m`, then `⟪u, v⟫ = 0`.

This is the one mechanism behind every orthogonality claim below: condition the
product on the coarser sigma-algebra, pull the measurable factor out, and the
centring kills what is left. -/
theorem inner_eq_zero_of_condExp_eq_zero
    {m : MeasurableSpace Ω} (hm : m ≤ m₀) [IsProbabilityMeasure P]
    {u v : Ω → ℝ} (hu : StronglyMeasurable[m] u)
    (hv : Integrable v P) (huv : Integrable (fun ω => u ω * v ω) P)
    (hvc : P[v | m] =ᵐ[P] 0) :
    ∫ ω, u ω * v ω ∂P = 0 := by
  have h1 : ∫ ω, (P[fun ω => u ω * v ω | m]) ω ∂P = ∫ ω, u ω * v ω ∂P :=
    integral_condExp hm
  have h2 : P[fun ω => u ω * v ω | m] =ᵐ[P] fun ω => u ω * (P[v | m]) ω :=
    condExp_mul_of_stronglyMeasurable_left hu huv hv
  rw [← h1, integral_congr_ae h2]
  have h3 : (fun ω => u ω * (P[v | m]) ω) =ᵐ[P] fun _ => (0 : ℝ) := by
    filter_upwards [hvc] with ω hω
    simp only [Pi.zero_apply] at hω
    simp [hω]
  rw [integral_congr_ae h3]
  simp

/-! ## Blocks -/

/-- Membership of block `j` of the chain: `F (j+1)`-measurable and centred
given `F j`. This is `T_j` written out, with the filtration `F j = σ(V₁…V_j)`
supplied by the caller. -/
structure MemBlock (P : Measure[m₀] Ω) (F : ℕ → MeasurableSpace Ω) (j : ℕ)
    (u : Ω → ℝ) : Prop where
  meas : StronglyMeasurable[F (j + 1)] u
  intg : Integrable u P
  centred : P[u | F j] =ᵐ[P] 0

/-- **Distinct blocks of a chain factorisation are orthogonal.**

Proof: condition the product of an earlier-block function and a later-block
score on the earlier sigma-algebra. -/
theorem blocks_orthogonal
    {F : ℕ → MeasurableSpace Ω} (hmono : Monotone F) (hle : ∀ j, F j ≤ m₀)
    [IsProbabilityMeasure P] {i j : ℕ} (hij : i < j)
    {u v : Ω → ℝ} (hu : MemBlock P F i u) (hv : MemBlock P F j v)
    (huv : Integrable (fun ω => u ω * v ω) P) :
    ∫ ω, u ω * v ω ∂P = 0 :=
  inner_eq_zero_of_condExp_eq_zero (hle j) (hu.meas.mono (hmono hij)) hv.intg huv
    hv.centred

/-- Each telescoped summand really is an element of its block.

This is what makes the blocks INHABITED: an arbitrary integrable `f` supplies
one element of every block, so nothing above is a statement about an empty
family. -/
theorem block_projection_memBlock [IsProbabilityMeasure P]
    (F : ℕ → MeasurableSpace Ω) (hmono : Monotone F) (hle : ∀ j, F j ≤ m₀)
    (j : ℕ) (f : Ω → ℝ) :
    MemBlock P F j ((P[f | F (j + 1)]) - (P[f | F j])) where
  meas := stronglyMeasurable_condExp.sub
    (stronglyMeasurable_condExp.mono (hmono (Nat.le_succ j)))
  intg := integrable_condExp.sub integrable_condExp
  centred := by
    have h1 : P[(P[f | F (j + 1)]) - (P[f | F j]) | F j]
        =ᵐ[P] P[P[f | F (j + 1)] | F j] - P[P[f | F j] | F j] :=
      condExp_sub integrable_condExp integrable_condExp _
    have h2 : P[P[f | F (j + 1)] | F j] =ᵐ[P] P[f | F j] :=
      condExp_condExp_of_le (hmono (Nat.le_succ j)) (hle (j + 1))
    have h3 : P[P[f | F j] | F j] =ᵐ[P] P[f | F j] :=
      condExp_condExp_of_le le_rfl (hle j)
    filter_upwards [h1, h2, h3] with ω e1 e2 e3
    rw [e1]
    simp [Pi.sub_apply, e2, e3]

/-- Orthogonality, instantiated on the block projections of an arbitrary `f`. -/
theorem blocks_orthogonal_of_projections [IsProbabilityMeasure P]
    (F : ℕ → MeasurableSpace Ω) (hmono : Monotone F) (hle : ∀ j, F j ≤ m₀)
    {i j : ℕ} (hij : i < j) (f : Ω → ℝ)
    (hprod : Integrable (fun ω =>
      ((P[f | F (i + 1)]) - (P[f | F i])) ω
        * ((P[f | F (j + 1)]) - (P[f | F j])) ω) P) :
    ∫ ω, ((P[f | F (i + 1)]) - (P[f | F i])) ω
        * ((P[f | F (j + 1)]) - (P[f | F j])) ω ∂P = 0 :=
  blocks_orthogonal hmono hle hij
    (block_projection_memBlock F hmono hle i f)
    (block_projection_memBlock F hmono hle j f) hprod

/-! ## Telescoping: the unrestricted chain is the nonparametric model -/

/-- The martingale telescoping identity, as pure algebra. -/
theorem telescope [IsProbabilityMeasure P]
    (F : ℕ → MeasurableSpace Ω) (n : ℕ) (f : Ω → ℝ) :
    (∑ j ∈ Finset.range n, ((P[f | F (j + 1)]) - (P[f | F j])))
      = (P[f | F n]) - (P[f | F 0]) :=
  Finset.sum_range_sub (fun j => (P[f | F j])) n

/-- **An all-unrestricted chain has the nonparametric tangent space.**

With `F 0` trivial and `F n` the full sigma-algebra, the blocks sum to
`f − E[f]`. This is the theorem behind
`autoeif.model_compiler.FactorizedTangent.is_full`. -/
theorem block_sum_eq_centred [IsProbabilityMeasure P]
    (F : ℕ → MeasurableSpace Ω) (n : ℕ) (hFn : F n = m₀) (hF0 : F 0 = ⊥)
    {f : Ω → ℝ} (hf : StronglyMeasurable f) (hfi : Integrable f P) :
    (∑ j ∈ Finset.range n, ((P[f | F (j + 1)]) - (P[f | F j])))
      =ᵐ[P] fun ω => f ω - ∫ ω, f ω ∂P := by
  rw [telescope, hFn, hF0, condExp_bot]
  have htop : P[f | m₀] =ᵐ[P] f := by
    rw [condExp_of_stronglyMeasurable le_rfl hf hfi]
  filter_upwards [htop] with ω hω
  simp [Pi.sub_apply, hω]

/-- **Not all blocks can vanish** unless `f` is a.e. constant.

The non-vacuity companion to `block_sum_eq_centred`: on any law where `f` is
not a.e. constant, at least one block carries a nonzero direction — which is
what makes "this block was dropped" a genuine restriction rather than
bookkeeping. -/
theorem exists_nonzero_block_of_not_ae_const [IsProbabilityMeasure P]
    (F : ℕ → MeasurableSpace Ω) (n : ℕ) (hFn : F n = m₀) (hF0 : F 0 = ⊥)
    {f : Ω → ℝ} (hf : StronglyMeasurable f) (hfi : Integrable f P)
    (hne : ¬ (f =ᵐ[P] fun _ => ∫ ω, f ω ∂P)) :
    ∃ j ∈ Finset.range n, ¬ ((P[f | F (j + 1)]) =ᵐ[P] (P[f | F j])) := by
  by_contra hall
  push_neg at hall
  have hz : (∑ j ∈ Finset.range n, ((P[f | F (j + 1)]) - (P[f | F j])))
      =ᵐ[P] (0 : Ω → ℝ) := by
    have hcount : ((Finset.range n : Finset ℕ) : Set ℕ).Countable :=
      (Finset.range n).finite_toSet.countable
    have h : ∀ᵐ ω ∂P, ∀ j ∈ (Finset.range n : Finset ℕ),
        (P[f | F (j + 1)]) ω - (P[f | F j]) ω = 0 := by
      refine (ae_ball_iff hcount).2 (fun j hj => ?_)
      filter_upwards [hall j hj] with ω hω
      simp [hω]
    filter_upwards [h] with ω hω
    simp only [Finset.sum_apply, Pi.sub_apply, Pi.zero_apply]
    exact Finset.sum_eq_zero (fun j hj => hω j hj)
  refine hne ((hz.symm.trans (block_sum_eq_centred F n hFn hF0 hf hfi)).mono ?_)
  intro ω h
  simp only [Pi.zero_apply] at h
  linarith

/-! ## Known-factor exclusion -/

/-- **A dropped block is not recoverable from the retained ones.**

If a direction `u` lives in block `k` and is ALSO a finite sum of directions
drawn from blocks other than `k`, then `‖u‖² = 0`. Contrapositively, a nonzero
element of `T_k` — which `exists_nonzero_block_of_not_ae_const` supplies
whenever the block is nondegenerate — is outside the sum of the retained
blocks. That is exactly what "declaring a factor known shrinks `T`" means.

The statement is about FINITE sums, which is what the compiler builds; it is
not a statement about the closed span. -/
theorem norm_zero_of_mem_span_other_blocks
    {F : ℕ → MeasurableSpace Ω} (hmono : Monotone F) (hle : ∀ j, F j ≤ m₀)
    [IsProbabilityMeasure P]
    {k : ℕ} {S : Finset ℕ} (hkS : k ∉ S)
    {u : Ω → ℝ} (hu : MemBlock P F k u)
    {v : ℕ → Ω → ℝ} (hv : ∀ j ∈ S, MemBlock P F j (v j))
    (hsum : ∀ ω, u ω = ∑ j ∈ S, v j ω)
    (hprod : ∀ j ∈ S, Integrable (fun ω => u ω * v j ω) P) :
    ∫ ω, u ω * u ω ∂P = 0 := by
  have hrw : ∀ ω, u ω * u ω = ∑ j ∈ S, u ω * v j ω := by
    intro ω
    rw [← Finset.mul_sum, ← hsum ω]
  rw [integral_congr_ae (Filter.Eventually.of_forall hrw)]
  rw [integral_finset_sum S hprod]
  refine Finset.sum_eq_zero (fun j hj => ?_)
  rcases lt_trichotomy j k with h | h | h
  · have h0 : ∫ ω, v j ω * u ω ∂P = 0 :=
      blocks_orthogonal hmono hle h (hv j hj) hu
        (by simpa [mul_comm] using hprod j hj)
    simpa [mul_comm] using h0
  · exact absurd (h ▸ hj) hkS
  · exact blocks_orthogonal hmono hle h hu (hv j hj) (hprod j hj)

/-! ## L² membership, which is what a tangent space needs

`MemBlock` above records INTEGRABILITY. That is `L¹`, and a tangent space is a
subspace of `L²₀(P)`; the two are not interchangeable, and substituting one for
the other is exactly the class of error this project exists to catch. Every
theorem above is true as stated — orthogonality in the sense `∫ u·v = 0` only
needs the product integrable — but none of them, on its own, places a block
inside a Hilbert subspace.

`MemBlockL2` is the predicate the tangent-space reading needs. It is a separate
structure rather than an extra field on `MemBlock` so that the L¹ lemmas keep
their weaker hypotheses and it is visible at every use site which one is meant.
-/

/-- Block membership in the sense a TANGENT SPACE needs: `MemBlock`, plus square
integrability. `MemBlock` alone is an `L¹` predicate. -/
structure MemBlockL2 (P : Measure[m₀] Ω) (F : ℕ → MeasurableSpace Ω) (j : ℕ)
    (u : Ω → ℝ) : Prop extends MemBlock P F j u where
  sq : MemLp u 2 P

/-- The block projections of a square-integrable `f` are square-integrable.

`MemLp.condExp` is Mathlib's, and it is stated for `p = 2` precisely because
that is the case the conditional-expectation contraction gives. -/
theorem block_projection_memBlockL2 [IsProbabilityMeasure P]
    (F : ℕ → MeasurableSpace Ω) (hmono : Monotone F) (hle : ∀ j, F j ≤ m₀)
    (j : ℕ) {f : Ω → ℝ} (hf : MemLp f 2 P) :
    MemBlockL2 P F j ((P[f | F (j + 1)]) - (P[f | F j])) where
  toMemBlock := block_projection_memBlock F hmono hle j f
  sq := hf.condExp.sub hf.condExp

/-! ## Nondegeneracy of a SPECIFIED block

`exists_nonzero_block_of_not_ae_const` says that SOME block is nonzero. The
known-factor exclusion argument needs more than that: it needs the block that
was DROPPED to be nonzero, and "some block is nonzero" does not deliver it —
the witness it produces may be any of the retained ones.

The theorem below is the specified-block statement. Its hypothesis is a genuine,
law-dependent condition on block `k` — `E[f | F_{k+1}] ≠ E[f | F_k]` — and it is
NOT implied by `f` failing to be a.e. constant. Nothing in this file discharges
it; it has to be supplied per model and per law.
-/

/-- **A specified block is inhabited by a nonzero direction**, exactly when that
block moves `f`.

This, not `exists_nonzero_block_of_not_ae_const`, is what the exclusion argument
in `norm_zero_of_mem_span_other_blocks` needs at block `k`. -/
theorem block_nonzero_of_condExp_ne [IsProbabilityMeasure P]
    (F : ℕ → MeasurableSpace Ω) (hmono : Monotone F) (hle : ∀ j, F j ≤ m₀)
    (k : ℕ) {f : Ω → ℝ} (hf : MemLp f 2 P)
    (hk : ¬ ((P[f | F (k + 1)]) =ᵐ[P] (P[f | F k]))) :
    ∃ u, MemBlockL2 P F k u ∧ ¬ (u =ᵐ[P] (0 : Ω → ℝ)) := by
  refine ⟨(P[f | F (k + 1)]) - (P[f | F k]),
    block_projection_memBlockL2 F hmono hle k hf, ?_⟩
  intro hzero
  refine hk ?_
  filter_upwards [hzero] with ω hω
  simp only [Pi.sub_apply, Pi.zero_apply] at hω
  linarith

/-- The exclusion statement in the form the compiler's argument uses: a nonzero
direction of the DROPPED block `k` is not a finite combination of directions
from the retained blocks.

`norm_zero_of_mem_span_other_blocks` gives `∫ u² = 0`; with `u` square
integrable that is `u = 0` a.e., so the contrapositive is immediate. Stated
separately because "the norm is zero" and "the direction is not in the span"
are different sentences and only the second is the claim. -/
theorem not_mem_span_other_blocks_of_ne_zero
    {F : ℕ → MeasurableSpace Ω} (hmono : Monotone F) (hle : ∀ j, F j ≤ m₀)
    [IsProbabilityMeasure P]
    {k : ℕ} {S : Finset ℕ} (hkS : k ∉ S)
    {u : Ω → ℝ} (hu : MemBlockL2 P F k u) (hune : ¬ (u =ᵐ[P] (0 : Ω → ℝ)))
    {v : ℕ → Ω → ℝ} (hv : ∀ j ∈ S, MemBlock P F j (v j))
    (hprod : ∀ j ∈ S, Integrable (fun ω => u ω * v j ω) P) :
    ¬ (∀ ω, u ω = ∑ j ∈ S, v j ω) := by
  intro hsum
  refine hune ?_
  have h0 : ∫ ω, u ω * u ω ∂P = 0 :=
    norm_zero_of_mem_span_other_blocks hmono hle hkS hu.toMemBlock hv hsum hprod
  have hint : Integrable (fun ω => u ω * u ω) P := by
    have := hu.sq
    simpa using (MemLp.integrable_mul this this)
  have hnn : 0 ≤ᵐ[P] fun ω => u ω * u ω :=
    Filter.Eventually.of_forall (fun ω => mul_self_nonneg (u ω))
  have := (integral_eq_zero_iff_of_nonneg_ae hnn hint).1 h0
  filter_upwards [this] with ω hω
  simp only [Pi.zero_apply] at hω ⊢
  exact mul_self_eq_zero.1 hω

#print axioms block_projection_memBlockL2
#print axioms block_nonzero_of_condExp_ne
#print axioms not_mem_span_other_blocks_of_ne_zero

#print axioms integral_eq_zero_of_condExp_eq_zero
#print axioms inner_eq_zero_of_condExp_eq_zero
#print axioms blocks_orthogonal
#print axioms block_projection_memBlock
#print axioms blocks_orthogonal_of_projections
#print axioms telescope
#print axioms block_sum_eq_centred
#print axioms exists_nonzero_block_of_not_ae_const
#print axioms norm_zero_of_mem_span_other_blocks

end AutoEIF.FactorizedTangent
