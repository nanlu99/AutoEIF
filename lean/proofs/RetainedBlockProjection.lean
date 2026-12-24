/-
RETAINED CHAIN BLOCKS: PROJECTION ONTO THE DECLARED GEOMETRIC SPAN.

Generated certificates inline this prelude fragment after Projection.lean and
FactorizedTangent.lean (`src/autoeif/formal/retained_projection_codegen.py`),
with their imports hoisted.
It reuses those declarations rather than duplicating their foundations.

For an increasing chain F with F 0 trivial and F n ambient, retain any finite
set S of the first n conditional blocks. The returned candidate is the sum of
E[h | F(j+1)] - E[h | F j] for j in S. Its tangent is the algebraic span of ALL
square-integrable, conditionally centered directions in those retained blocks,
not merely the span of the particular projections of h. This file proves membership,
the normal equations, residual orthogonality, and an EIF corollary relative to
an independently supplied linear derivative represented by h.

SCORE ATTAINABILITY IS OPEN. This is a geometric theorem about that declared
span. It does not identify the scores of a statistical model, prove a closed
span characterization, cover arbitrary conditional-independence graphs or
parametric factor restrictions, or prove the compiler's target derivative.
The centered representer h is independent of the constructed candidate; its
relationship to a target derivative remains an external binding obligation.
This file is a library of lemmas; it sets no route or model status.
-/

open MeasureTheory
open scoped InnerProductSpace ENNReal

namespace AutoEIF.RetainedBlockProjection

open AsymptoticStatistics.Core
open AsymptoticStatistics.Core.Hilbert
open AsymptoticStatistics.Core.Pathwise
open AutoEIF.FactorizedTangent (MemBlock block_projection_memBlockL2
  integral_eq_zero_of_condExp_eq_zero blocks_orthogonal block_sum_eq_centred)
open AutoEIF.Projection (smulC smulC_toL2 addC addC_toL2 inner_candidate
  inner_eq_on_span isEIF_of_normal_equations)

variable {Ω : Type*} [m₀ : MeasurableSpace Ω]
variable {P : Measure Ω} [IsProbabilityMeasure P]

/-- A constant plus an integrable function: its conditional expectation is the constant
plus the function's, almost surely (`condExp_add`, `condExp_const`). It lets a candidate
that writes `E[Y | F_j]` stand for the retained block's `E[Y - E Y | F_j]` of the centred
representer, up to a null set. The σ-algebra is `F j` (not a bare variable) so that no
class-typed local shadows the ambient instance. -/
theorem condExp_const_add_ae (F : ℕ → MeasurableSpace Ω) (j : ℕ) (hF : F j ≤ m₀) (K : ℝ)
    {f : Ω → ℝ} (hf : Integrable f P) :
    P[fun ω => K + f ω | F j] =ᵐ[P] fun ω => K + (P[f | F j]) ω := by
  have e : (fun ω => K + f ω) = (fun _ => K) + f := rfl
  rw [e]
  refine (condExp_add (integrable_const K) hf (F j)).trans ?_
  rw [condExp_const hF]
  exact Filter.EventuallyEq.rfl

/-- A conditional block is square-integrable and mean zero, by the
block theorem and the integral law for conditional expectation. -/
noncomputable def blockCandidate
    (F : ℕ → MeasurableSpace Ω) (hmono : Monotone F) (hle : ∀ j, F j ≤ m₀)
    (j : ℕ) (h : CandidateIF P) : CandidateIF P where
  raw := (P[h.raw | F (j + 1)]) - (P[h.raw | F j])
  memLp2 := (block_projection_memBlockL2 F hmono hle j h.memLp2).sq
  mean_zero := integral_eq_zero_of_condExp_eq_zero (hle j)
    (block_projection_memBlockL2 F hmono hle j h.memLp2).centred

theorem blockCandidate_memBlock
    (F : ℕ → MeasurableSpace Ω) (hmono : Monotone F) (hle : ∀ j, F j ≤ m₀)
    (j : ℕ) (h : CandidateIF P) :
    MemBlock P F j (blockCandidate F hmono hle j h).raw :=
  (block_projection_memBlockL2 F hmono hle j h.memLp2).toMemBlock

/-- The actual retained sum, including the empty (all-known) set. -/
noncomputable def retainedCandidate
    (F : ℕ → MeasurableSpace Ω) (hmono : Monotone F) (hle : ∀ j, F j ≤ m₀)
    (S : Finset ℕ) (h : CandidateIF P) : CandidateIF P where
  raw := fun ω => ∑ j ∈ S, (blockCandidate F hmono hle j h).raw ω
  memLp2 := by
    classical
    induction S using Finset.induction_on with
    | empty => simpa using (memLp_const (0 : ℝ) (μ := P) (p := 2))
    | @insert j S hj ih =>
        simpa only [Finset.sum_insert hj] using
          (blockCandidate F hmono hle j h).memLp2.add ih
  mean_zero := by
    rw [integral_finset_sum S (fun j _ =>
      (blockCandidate F hmono hle j h).memLp2.integrable (by norm_num))]
    exact Finset.sum_eq_zero (fun j _ => (blockCandidate F hmono hle j h).mean_zero)

/-- All directions in every retained block, independently of the representer. -/
def retainedGenerators (F : ℕ → MeasurableSpace Ω) (S : Finset ℕ) :
    Set ↥(L2ZeroMean P) :=
  {b | ∃ j ∈ S, ∃ c : CandidateIF P, MemBlock P F j c.raw ∧ b = c.toL2ZeroMean}

private theorem candidate_toL2_eq_of_ae {c d : CandidateIF P}
    (heq : c.raw =ᵐ[P] d.raw) : c.toL2ZeroMean = d.toL2ZeroMean := by
  apply Subtype.ext
  apply Lp.ext
  exact c.coeFn_toL2ZeroMean.trans (heq.trans d.coeFn_toL2ZeroMean.symm)

theorem retainedCandidate_toL2
    (F : ℕ → MeasurableSpace Ω) (hmono : Monotone F) (hle : ∀ j, F j ≤ m₀)
    (S : Finset ℕ) (h : CandidateIF P) :
    (retainedCandidate F hmono hle S h).toL2ZeroMean =
      ∑ j ∈ S, (blockCandidate F hmono hle j h).toL2ZeroMean := by
  classical
  induction S using Finset.induction_on with
  | empty =>
      have heq : (retainedCandidate F hmono hle ∅ h).toL2ZeroMean =
          (smulC 0 h).toL2ZeroMean := by
        apply candidate_toL2_eq_of_ae
        exact Filter.Eventually.of_forall (fun ω => by simp [retainedCandidate, smulC])
      rw [heq, smulC_toL2]
      simp
  | @insert j S hj ih =>
      have heq : (retainedCandidate F hmono hle (insert j S) h).toL2ZeroMean =
          (addC (blockCandidate F hmono hle j h)
            (retainedCandidate F hmono hle S h)).toL2ZeroMean := by
        apply candidate_toL2_eq_of_ae
        exact Filter.Eventually.of_forall (fun ω => by
          simp only [retainedCandidate, addC, Finset.sum_insert hj])
      rw [heq, addC_toL2, ih, Finset.sum_insert hj]

/-- Membership is constructed from the retained blocks, not assumed. -/
theorem retainedCandidate_mem_span
    (F : ℕ → MeasurableSpace Ω) (hmono : Monotone F) (hle : ∀ j, F j ≤ m₀)
    (S : Finset ℕ) (h : CandidateIF P) :
    (retainedCandidate F hmono hle S h).toL2ZeroMean ∈
      Submodule.span ℝ (retainedGenerators (P := P) F S) := by
  rw [retainedCandidate_toL2]
  apply Submodule.sum_mem
  intro j hj
  apply Submodule.subset_span
  exact ⟨j, hj, blockCandidate F hmono hle j h,
    blockCandidate_memBlock F hmono hle j h, rfl⟩

private theorem block_inner_eq_zero
    (F : ℕ → MeasurableSpace Ω) (hmono : Monotone F) (hle : ∀ j, F j ≤ m₀)
    (h : CandidateIF P) {i j : ℕ} (hne : i ≠ j)
    (c : CandidateIF P) (hc : MemBlock P F j c.raw) :
    ⟪(blockCandidate F hmono hle i h).toL2ZeroMean, c.toL2ZeroMean⟫_ℝ = 0 := by
  rw [inner_candidate]
  rcases lt_or_gt_of_ne hne with hij | hji
  · exact blocks_orthogonal hmono hle hij
      (blockCandidate_memBlock F hmono hle i h) hc
      (MemLp.integrable_mul (blockCandidate F hmono hle i h).memLp2 c.memLp2)
  · have hz := blocks_orthogonal hmono hle hji hc
      (blockCandidate_memBlock F hmono hle i h)
      (MemLp.integrable_mul c.memLp2 (blockCandidate F hmono hle i h).memLp2)
    simpa only [mul_comm] using hz

private theorem inner_retained_eq_block
    (F : ℕ → MeasurableSpace Ω) (hmono : Monotone F) (hle : ∀ j, F j ≤ m₀)
    (S : Finset ℕ) (h : CandidateIF P) {k : ℕ} (hk : k ∈ S)
    (c : CandidateIF P) (hc : MemBlock P F k c.raw) :
    ⟪(retainedCandidate F hmono hle S h).toL2ZeroMean, c.toL2ZeroMean⟫_ℝ =
      ⟪(blockCandidate F hmono hle k h).toL2ZeroMean, c.toL2ZeroMean⟫_ℝ := by
  rw [retainedCandidate_toL2]
  have hsum :
      ⟪∑ j ∈ S, (blockCandidate F hmono hle j h).toL2ZeroMean, c.toL2ZeroMean⟫_ℝ =
        ∑ j ∈ S, ⟪(blockCandidate F hmono hle j h).toL2ZeroMean, c.toL2ZeroMean⟫_ℝ :=
    sum_inner S (fun j => (blockCandidate F hmono hle j h).toL2ZeroMean) c.toL2ZeroMean
  rw [hsum]
  exact Finset.sum_eq_single k
    (fun j _ hjk => block_inner_eq_zero F hmono hle h hjk c hc)
    (fun hk' => False.elim (hk' hk))

/-- At the full chain endpoint, telescoping recovers the centered representer. -/
theorem retainedCandidate_full
    (F : ℕ → MeasurableSpace Ω) (hmono : Monotone F) (hle : ∀ j, F j ≤ m₀)
    (n : ℕ) (hFn : F n = m₀) (hF0 : F 0 = ⊥)
    (h : CandidateIF P) (hMeas : StronglyMeasurable h.raw) :
    (retainedCandidate F hmono hle (Finset.range n) h).toL2ZeroMean =
      h.toL2ZeroMean := by
  apply candidate_toL2_eq_of_ae
  have ht := block_sum_eq_centred F n hFn hF0 hMeas
    (h.memLp2.integrable (by norm_num))
  filter_upwards [ht] with ω hω
  change (∑ j ∈ Finset.range n,
    ((P[h.raw | F (j + 1)]) ω - (P[h.raw | F j]) ω)) = h.raw ω
  simpa only [Finset.sum_apply, Pi.sub_apply, h.mean_zero, sub_zero] using hω

/-- Normal equations against the WHOLE span of retained block directions. -/
theorem retained_projection_normal_equations
    (F : ℕ → MeasurableSpace Ω) (hmono : Monotone F) (hle : ∀ j, F j ≤ m₀)
    (n : ℕ) (hFn : F n = m₀) (hF0 : F 0 = ⊥)
    (S : Finset ℕ) (hS : S ⊆ Finset.range n)
    (h : CandidateIF P) (hMeas : StronglyMeasurable h.raw) :
    ∀ s ∈ Submodule.span ℝ (retainedGenerators (P := P) F S),
      ⟪(retainedCandidate F hmono hle S h).toL2ZeroMean, s⟫_ℝ =
        ⟪h.toL2ZeroMean, s⟫_ℝ := by
  apply inner_eq_on_span
  intro b hb
  rcases hb with ⟨k, hk, c, hc, rfl⟩
  calc
    ⟪(retainedCandidate F hmono hle S h).toL2ZeroMean, c.toL2ZeroMean⟫_ℝ =
        ⟪(blockCandidate F hmono hle k h).toL2ZeroMean, c.toL2ZeroMean⟫_ℝ :=
      inner_retained_eq_block F hmono hle S h hk c hc
    _ = ⟪(retainedCandidate F hmono hle (Finset.range n) h).toL2ZeroMean,
        c.toL2ZeroMean⟫_ℝ :=
      (inner_retained_eq_block F hmono hle (Finset.range n) h (hS hk) c hc).symm
    _ = ⟪h.toL2ZeroMean, c.toL2ZeroMean⟫_ℝ := by
      rw [retainedCandidate_full F hmono hle n hFn hF0 h hMeas]

/-- The omitted part is orthogonal to every direction in the declared span. -/
theorem retained_projection_residual_orthogonal
    (F : ℕ → MeasurableSpace Ω) (hmono : Monotone F) (hle : ∀ j, F j ≤ m₀)
    (n : ℕ) (hFn : F n = m₀) (hF0 : F 0 = ⊥)
    (S : Finset ℕ) (hS : S ⊆ Finset.range n)
    (h : CandidateIF P) (hMeas : StronglyMeasurable h.raw) :
    ∀ s ∈ Submodule.span ℝ (retainedGenerators (P := P) F S),
      ⟪h.toL2ZeroMean - (retainedCandidate F hmono hle S h).toL2ZeroMean, s⟫_ℝ = 0 := by
  intro s hs
  have hsub :
      ⟪h.toL2ZeroMean - (retainedCandidate F hmono hle S h).toL2ZeroMean, s⟫_ℝ =
        ⟪h.toL2ZeroMean, s⟫_ℝ -
          ⟪(retainedCandidate F hmono hle S h).toL2ZeroMean, s⟫_ℝ :=
    inner_sub_left _ _ _
  rw [hsub,
    retained_projection_normal_equations F hmono hle n hFn hF0 S hS h hMeas s hs,
    sub_self]

/-- Reuse the generic projected-EIF theorem. The derivative hypothesis binds
the independent representer h, never the returned retained candidate. -/
theorem retained_projection_isEIF
    (F : ℕ → MeasurableSpace Ω) (hmono : Monotone F) (hle : ∀ j, F j ≤ m₀)
    (n : ℕ) (hFn : F n = m₀) (hF0 : F 0 = ⊥)
    (S : Finset ℕ) (hS : S ⊆ Finset.range n)
    (h : CandidateIF P) (hMeas : StronglyMeasurable h.raw)
    (dψ : ↥(Submodule.span ℝ (retainedGenerators (P := P) F S)) →L[ℝ] ℝ)
    (hd : ∀ g : ↥(Submodule.span ℝ (retainedGenerators (P := P) F S)),
      dψ g = ⟪h.memLp2.toLp h.raw, ((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P)⟫_ℝ) :
    IsEfficientInfluenceFunction P
      (Submodule.span ℝ (retainedGenerators (P := P) F S)) dψ
      (retainedCandidate F hmono hle S h).toL2ZeroMean := by
  apply isEIF_of_normal_equations h.memLp2 hd
    (hC := h) (φ := retainedCandidate F hmono hle S h)
  · intro ω
    rw [h.mean_zero, sub_zero]
  · intro b hb
    exact retained_projection_normal_equations F hmono hle n hFn hF0 S hS h hMeas
      b (Submodule.subset_span hb)
  · exact retainedCandidate_mem_span F hmono hle S h

#print axioms blockCandidate_memBlock
#print axioms retainedCandidate_toL2
#print axioms retainedCandidate_mem_span
#print axioms retainedCandidate_full
#print axioms retained_projection_normal_equations
#print axioms retained_projection_residual_orthogonal
#print axioms retained_projection_isEIF

end AutoEIF.RetainedBlockProjection
