/-
Actual QMD score attainment inside an ordered DAG Markov model.

Assembled after the DAGTangent and MDP2Value preludes. Reuses the
MDP2 bounded-density and QMD construction, with the DAG's own geometry. There
is no EIF candidate in the model definition. This establishes the lower
inclusion into the full QMD tangent, not its converse and not a PROVED route.
Known conditional kernels require an additional fixed-kernel path condition;
the model here has unrestricted kernels subject to its Markov clauses.
-/
import AutoEIF.DAGTangent
import AutoEIF.MDP2Value
import AutoEIF.FiniteKernelTangent

open MeasureTheory
open scoped ENNReal

namespace AutoEIF.DAGScoreAttainability

open AsymptoticStatistics.Core
open AsymptoticStatistics.Core.Hilbert
open AsymptoticStatistics.Core.QMDPath


variable {Ω : Type*} {m₀ : MeasurableSpace Ω} {P : Measure[m₀] Ω}

/-- Geometry of a topological order, independent of a law or a candidate. -/
structure Geometry (G H V : ℕ → MeasurableSpace Ω) (S : Finset ℕ) : Prop where
  parents_history : ∀ j ∈ S, G j ≤ H j
  history_ambient : ∀ j ∈ S, H j ≤ m₀
  variable_ambient : ∀ j ∈ S, V j ≤ m₀
  earlier_history : ∀ j ∈ S, ∀ k ∈ S, j < k → H j ⊔ V j ≤ H k

/-- The model's ordered local Markov property, imposed on each law in a path. -/
def Model (Q : Measure[m₀] Ω) (G H V : ℕ → MeasurableSpace Ω) (S : Finset ℕ) : Prop :=
  ∀ j ∈ S, AutoEIF.MarkovTangent.MarkovClause Q (G j) (H j) (V j)

theorem block_tilt_preserves_model [IsProbabilityMeasure P]
    {G H V : ℕ → MeasurableSpace Ω} {S : Finset ℕ}
    (geo : Geometry (m₀ := m₀) G H V S) (hP : Model P G H V S)
    {k : ℕ} (hk : k ∈ S) {u : Ω → ℝ} {M c : ℝ}
    (hu : AutoEIF.MarkovTangent.IsBlk P (G k) (V k) u) (hbound : ∀ ω, |u ω| ≤ M)
    (hc : |c| * M ≤ 1 / 2) :
    Model (AutoEIF.MarkovTangent.tilt P (fun ω => 1 + c * u ω)) G H V S := by
  have hG : ∀ j ∈ S, G j ≤ m₀ :=
    fun j hj => (geo.parents_history j hj).trans (geo.history_ambient j hj)
  have hρ := AutoEIF.MarkovTangent.goodDensity_of_blk (hG k hk) (geo.variable_ambient k hk) hu hbound hc
  have hρm : ∀ {L : MeasurableSpace Ω}, G k ⊔ V k ≤ L →
      StronglyMeasurable[L] (fun ω => 1 + c * u ω) :=
    fun hL => stronglyMeasurable_const.add (stronglyMeasurable_const.mul (hu.meas.mono hL))
  have hhist : P[u | H k] =ᵐ[P] 0 :=
    (AutoEIF.MarkovTangent.condExp_eq_of_markov (geo.parents_history k hk) (geo.history_ambient k hk)
      (geo.variable_ambient k hk) (hP k hk) hu.meas hu.integrable).trans hu.centred
  intro j hj
  rcases lt_trichotomy j k with hjk | rfl | hkj
  · refine AutoEIF.MarkovTangent.markovClause_tilt_of_future (geo.parents_history j hj)
      (geo.history_ambient j hj) (geo.variable_ambient j hj) (hP j hj) hρ
      (AutoEIF.MarkovTangent.condExp_one_add_of_centred
        (sup_le (geo.history_ambient j hj) (geo.variable_ambient j hj)) c hu.integrable ?_)
    exact (condExp_condExp_of_le (geo.earlier_history j hj k hk hjk)
      (geo.history_ambient k hk)).symm.trans
      ((condExp_congr_ae hhist).trans (by rw [condExp_zero]))
  · exact AutoEIF.MarkovTangent.markovClause_tilt_of_same (geo.parents_history j hj)
      (geo.history_ambient j hj) (geo.variable_ambient j hj) (hP j hj) hρ
      (hρm le_rfl) (AutoEIF.MarkovTangent.condExp_one_add_of_centred (hG j hj) c hu.integrable hu.centred)
  · apply AutoEIF.MarkovTangent.markovClause_tilt_of_hist (geo.parents_history j hj)
      (geo.history_ambient j hj) (geo.variable_ambient j hj) (hP j hj) hρ
    exact hρm ((sup_le_sup_right (geo.parents_history k hk) (V k)).trans
      (geo.earlier_history k hk j hj hkj))

/-- Every finite-space DAG block element is the score of a QMD path whose
every law lies in the unrestricted-kernel DAG Markov model. -/
theorem finite_block_isModelScore [Fintype Ω] [IsProbabilityMeasure P]
    {G K H V : ℕ → MeasurableSpace Ω} {S : Finset ℕ}
    (geo : Geometry (m₀ := m₀) G H V S) (hP : Model P G H V S)
    {k : ℕ} (hk : k ∈ S) (hKV : K k ≤ G k ⊔ V k)
    (f : CandidateIF P) (hf : DAGTangent.MemDAGBlock P (G k) (K k) f.raw) :
    ∃ γ : QMDPath P, γ.score = f.toL2ZeroMean ∧
      γ.dominating = P ∧ ∀ t, Model (γ.curve t) G H V S := by
  have hblk : AutoEIF.MarkovTangent.IsBlk P (G k) (V k) f.raw := ⟨hf.meas.mono hKV, hf.sq, hf.centred⟩
  obtain ⟨M, hM, hbound⟩ :=
    FiniteKernelTangent.exists_bound (fun ω : Ω => fun _ : Unit => f.raw ω)
  have hb : ∀ ω, |f.raw ω| ≤ M := fun ω => hbound ω ()
  have hG := (geo.parents_history k hk).trans (geo.history_ambient k hk)
  obtain ⟨γ, hs, hd, ht⟩ := AutoEIF.MarkovTangent.exists_qmdPath_tilt hM
    (hblk.meas.mono (sup_le hG (geo.variable_ambient k hk))) hb f.mean_zero
    f.toL2ZeroMean (CandidateIF.coeFn_toL2ZeroMean f)
  refine ⟨γ, hs, hd, fun t => ?_⟩
  obtain ⟨c, hc, he⟩ := ht t
  rw [he]
  exact block_tilt_preserves_model geo hP hk hblk hb hc

/-- All QMD model scores, defined by paths, not by the declared blocks. -/
def modelScores [IsProbabilityMeasure P]
    (G H V : ℕ → MeasurableSpace Ω) (S : Finset ℕ) : Set ↥(L2ZeroMean P) :=
  {x | ∃ γ : QMDPath P, γ.score = x ∧ ∀ t, Model (γ.curve t) G H V S}

/-- One direction of the tangent connection. The reverse inclusion is still open. -/
theorem declared_span_le_model_tangent [Fintype Ω] [IsProbabilityMeasure P]
    {G K H V : ℕ → MeasurableSpace Ω} {S : Finset ℕ}
    (geo : Geometry (m₀ := m₀) G H V S) (hP : Model P G H V S)
    (hKV : ∀ k ∈ S, K k ≤ G k ⊔ V k) :
    (Submodule.span ℝ (DAGTangent.dagGenerators (P := P) G K S)).topologicalClosure ≤
      (Submodule.span ℝ (modelScores (P := P) G H V S)).topologicalClosure := by
  apply Submodule.topologicalClosure_mono
  apply Submodule.span_mono
  rintro x ⟨k, hk, f, hf, rfl⟩
  obtain ⟨γ, hs, _, hm⟩ := finite_block_isModelScore geo hP hk (hKV k hk) f hf
  exact ⟨γ, hs, hm⟩

#print axioms block_tilt_preserves_model
#print axioms finite_block_isModelScore
#print axioms declared_span_le_model_tangent

end AutoEIF.DAGScoreAttainability
