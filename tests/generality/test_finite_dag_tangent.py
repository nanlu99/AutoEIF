"""Concrete finite-table and unrestricted DAG QMD components, never EIF routes."""
from __future__ import annotations

import pytest
from test_dag_conditional_certificate import _diagnostic, _require_lean
from test_finite_kernel_tangent import _check, _dag_source, _source

from autoeif.formal.runner import STANDARD_AXIOMS, parse_axioms

# Exact Lean member bytes of the finite-DAG tangent table examples.
TABLE_EXAMPLES = r"""
namespace ReviewWR
open AutoEIF.FiniteKernelTangent

noncomputable def ternary : PositiveKernel (Fin 2) (Fin 3) where
  prob := fun a b => if a = 0 then (if b = 0 then 1/2 else 1/4) else 1/3
  positive := by intro a b; split_ifs <;> norm_num
  normalized := by
    intro a
    fin_cases a <;> norm_num [Fin.sum_univ_succ]

def ternaryScore : Fin 2 → Fin 3 → ℝ :=
  fun a b => if a = 0 then (if b = 0 then 1 else -1) else (if b = 0 then 2 else -1)

theorem ternary_attained : IsScore ternary ternaryScore := by
  apply isScore_of_mem_block
  intro a
  fin_cases a <;> norm_num [ternary, ternaryScore, Fin.sum_univ_succ]

theorem ternary_nonzero : ternaryScore 1 0 = 2 := by norm_num [ternaryScore]

noncomputable def quaternary : PositiveKernel (Fin 3) (Fin 4) where
  prob := fun _ _ => 1/4
  positive := by intros; norm_num
  normalized := by intro a; norm_num [Fin.sum_univ_succ]

def quaternaryScore : Fin 3 → Fin 4 → ℝ :=
  fun a b => if b.val = 0 then (a.val : ℝ) + 1 else if b.val = 1 then -((a.val : ℝ) + 1) else 0

def familyScore (j : Fin 3) : Fin 3 → Fin 4 → ℝ :=
  if j = 0 then 0 else quaternaryScore

theorem mixed_family_attained :
    IsFamilyScore (fun _ : Fin 3 => quaternary) {j | j ≠ 0} familyScore := by
  apply isFamilyScore_of_mem
  constructor
  · intro j a
    by_cases hj : j = 0
    · simp [familyScore, hj]
    · norm_num [familyScore, hj, quaternary, quaternaryScore, Fin.sum_univ_succ]
      <;> ring
  · intro j hj
    have hz : j = 0 := by simpa using hj
    simp [familyScore, hz]

theorem mixed_nonzero : familyScore 2 2 0 = 3 := by
  have h2 : (2 : Fin 3) ≠ 0 := by decide
  norm_num [familyScore, h2, quaternaryScore]

theorem known_factor_nonzero_rejected :
    ¬ IsFamilyScore (fun _ : Fin 3 => quaternary) {j | j ≠ 0}
      (fun _ => quaternaryScore) := by
  intro h
  have hz := (mem_familyBlock_of_isFamilyScore _ _ h).2 0 (by simp)
  have hc := congrFun (congrFun hz (0 : Fin 3)) (0 : Fin 4)
  norm_num [quaternaryScore] at hc

theorem mass_change_rejected : ¬ IsScore ternary (fun _ _ => 1) := by
  intro h
  have hm := mem_block_of_isScore ternary h
  have hc := hm (0 : Fin 2)
  norm_num [ternary, Fin.sum_univ_succ] at hc

#print axioms ternary_attained
#print axioms mixed_family_attained
#print axioms known_factor_nonzero_rejected
#print axioms mass_change_rejected
end ReviewWR
"""


def _accepted(result, names):
    assert result.status == "VERIFIED", _diagnostic(result)
    assert result.contained and not result.type_checked
    for name in names:
        axioms = parse_axioms(result.stdout or "", name)
        assert axioms is not None and set(axioms) <= STANDARD_AXIOMS, (name, axioms)


def _rejected(result, diagnostic):
    assert result.status == "PROOF_FAILED", _diagnostic(result)
    assert result.contained, _diagnostic(result)
    output = result.stdout or ""
    first_error = next(line for line in output.splitlines() if ": error" in line)
    assert diagnostic in first_error, _diagnostic(result)
    for bad in ("Unknown identifier", "failed to synthesize", "maximum number of heartbeats",
                "Unknown constant", "don't know how to synthesize", "lean.unknownIdentifier",
                "`simp` made no progress",
                "maximum recursion depth", "failed to compile definition", "unexpected token"):
        assert bad not in output, _diagnostic(result)


@pytest.mark.formal_resource
def test_nonuniform_table_and_mixed_factor_families(tmp_path):
    _require_lean()
    result = _check(_source() + TABLE_EXAMPLES, "ReviewWR.mixed_family_attained",
                    tmp_path / "tables.lean")
    _accepted(result, ["ReviewWR." + name for name in (
        "ternary_attained", "mixed_family_attained", "known_factor_nonzero_rejected",
        "mass_change_rejected")])


@pytest.mark.formal_resource
@pytest.mark.parametrize("old,new,theorem", [
    ("else (if b = 0 then 2 else -1)", "else (if b = 0 then 3 else -1)",
     "ternary_attained"),
    ("if j = 0 then 0 else quaternaryScore",
     "if j = 0 then quaternaryScore else quaternaryScore", "mixed_family_attained"),
])
def test_table_centering_and_fixed_factor_mutations(tmp_path, old, new, theorem):
    _require_lean()
    assert TABLE_EXAMPLES.count(old) == 1
    result = _check(_source() + TABLE_EXAMPLES.replace(old, new), "ReviewWR." + theorem,
                    tmp_path / (theorem + ".lean"))
    _rejected(result, "unsolved goals")


# Full-support uniform laws on two and three points. Each law, block membership,
# geometry, and nonzero L2 class is proved independently before using the bridge.
# Histories advance from bottom to top at different indices. These are saturated
# ordered models: no fixed-kernel claim or full tangent equality is asserted.
BRIDGE_EXAMPLE = r"""
namespace FiniteDAGFamily
open MeasureTheory
open scoped ENNReal
open AsymptoticStatistics.Core AsymptoticStatistics.Core.Hilbert
open AsymptoticStatistics.Core.QMDPath
open AutoEIF.DAGScoreAttainability

local instance : MeasurableSpace (Fin @N@) := ⊤
noncomputable def law : Measure (Fin @N@) := (1 / @N@ : ℝ≥0∞) • Measure.count
instance : IsProbabilityMeasure law := ⟨by
  norm_num [law, Measure.count_apply_finite]
  exact ENNReal.inv_mul_cancel (by norm_num) (by norm_num)⟩

def raw (w : Fin @N@) : ℝ := if w = 0 then @POS@ else -1
lemma raw_sm : StronglyMeasurable raw := StronglyMeasurable.of_discrete
lemma raw_lp : MemLp raw 2 law := by
  refine MemLp.of_bound raw_sm.aestronglyMeasurable @N@ ?_
  exact Filter.Eventually.of_forall (fun w => by
    simp only [raw]; split_ifs <;> norm_num)
lemma raw_mean : ∫ w, raw w ∂law = 0 := by
  norm_num [law, integral_smul_measure, integral_count, raw, Fin.sum_univ_succ]
noncomputable def candidate : CandidateIF law := ⟨raw, raw_lp, raw_mean⟩
lemma candidate_nonzero : candidate.toL2ZeroMean ≠ 0 := by
  intro hz
  have he : (fun w => raw w) =ᵐ[law] 0 := by
    have h := CandidateIF.coeFn_toL2ZeroMean candidate
    rw [hz] at h
    exact h.symm.trans (Lp.coeFn_zero ℝ 2 law)
  have hp : law {(0 : Fin @N@)} ≠ 0 := by norm_num [law]
  have hc := (ae_iff_of_countable.mp he) 0 hp
  norm_num [raw] at hc

def history (j : ℕ) : MeasurableSpace (Fin @N@) := if j ≤ @START@ then ⊥ else ⊤
def child (_ : ℕ) : MeasurableSpace (Fin @N@) := ⊤
def nodes : Finset ℕ := {@START@, @LATER@}
lemma geometry : Geometry (m₀ := ⊤) history history child nodes := by
  constructor
  · intros; exact le_rfl
  · intros; exact le_top
  · intros; exact le_top
  · intro j hj k hk hjk
    have hj' : j = @START@ ∨ j = @LATER@ := by simpa [nodes] using hj
    have hk' : k = @START@ ∨ k = @LATER@ := by simpa [nodes] using hk
    rcases hj' with rfl | rfl <;> rcases hk' with rfl | rfl <;>
      norm_num [history, child] at *
lemma law_model : Model law history history child nodes := by
  intro j _
  exact AutoEIF.MarkovTangent.markovClause_of_eq rfl
lemma block_member : AutoEIF.DAGTangent.MemDAGBlock law
    (history @START@) (child @START@) candidate.raw := by
  refine ⟨raw_sm, raw_lp, ?_⟩
  simp only [history, le_refl, ite_true]
  rw [condExp_bot, candidate]
  simp only [raw_mean, smul_zero]
  exact Filter.EventuallyEq.rfl

-- Mutation point: keep these independent facts and the theorem target fixed.
theorem attained : ∃ γ : QMDPath law,
    γ.score = candidate.toL2ZeroMean ∧ γ.dominating = law ∧
      ∀ t, Model (γ.curve t) history history child nodes := by
  exact finite_block_isModelScore geometry law_model
    (by simp [nodes] : @START@ ∈ nodes)
    (by simp [child] : child @START@ ≤ history @START@ ⊔ child @START@)
    candidate block_member

#print axioms raw_mean
#print axioms geometry
#print axioms law_model
#print axioms block_member
#print axioms candidate_nonzero
#print axioms attained
end FiniteDAGFamily
"""


def _bridge_example(size, start):
    source = BRIDGE_EXAMPLE
    for key, value in {"N": size, "POS": size - 1, "START": start, "LATER": start + 2}.items():
        source = source.replace("@" + key + "@", str(value))
    return source


@pytest.mark.formal_resource
@pytest.mark.parametrize("size,start", [(2, 0), (3, 2)])
def test_nonzero_qmd_witnesses_on_explicit_finite_laws(tmp_path, size, start):
    _require_lean()
    result = _check(_dag_source() + _bridge_example(size, start), "FiniteDAGFamily.attained",
                    tmp_path / "qmd.lean", timeout=3000)
    _accepted(result, ["FiniteDAGFamily." + name for name in (
        "raw_mean", "geometry", "law_model", "block_member", "candidate_nonzero", "attained")])


@pytest.mark.formal_resource
@pytest.mark.parametrize("mutation", ["geometry", "centering", "score_binding"])
def test_qmd_bridge_mathematical_mutations(tmp_path, mutation):
    _require_lean()
    extra = _bridge_example(2, 0)
    if mutation == "geometry":
        # The second history cannot contain the first child when it stays bottom.
        old, new = "if j ≤ 0 then ⊥ else ⊤", "if j ≤ 2 then ⊥ else ⊤"
        diagnostic = "unsolved goals"
    elif mutation == "centering":
        # A globally centered candidate is not centered given the full observation.
        # Reuse the original block proof against the stronger parent sigma algebra.
        # Unfold that sigma algebra so the mutation reaches the conditional check.
        proof_step = "simp only [history, le_refl, ite_true]"
        assert extra.count(proof_step) == 1
        extra = extra.replace(proof_step, "simp only [history, child, le_refl, ite_true]")
        old, new = "(history 0) (child 0) candidate.raw", "(child 0) (child 0) candidate.raw"
        diagnostic = "Tactic `rewrite` failed"
    else:
        # A returned path bound to twice the candidate cannot certify its original score.
        old = "γ.score = candidate.toL2ZeroMean"
        new = "γ.score = (AutoEIF.Projection.smulC 2 candidate).toL2ZeroMean"
        diagnostic = "Type mismatch"
    assert extra.count(old) == 1
    result = _check(_dag_source() + extra.replace(old, new), "FiniteDAGFamily.attained",
                    tmp_path / (mutation + ".lean"), timeout=3000)
    _rejected(result, diagnostic)
