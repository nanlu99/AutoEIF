/-
# The two-stage incremental-propensity hypotheses are satisfiable

WHY THIS FILE EXISTS. A theorem whose hypotheses nothing satisfies compiles,
and is vacuous. `AutoEIF.IncrementalPropensityLongitudinal
.incremental_propensity_two_stage_isEIF` assumes `IPSI2Law`; this file exhibits
one law at which every field holds, with an outcome that is random inside every
treatment cell, a stage-two regression that depends on the history, and BOTH
stages' propensity (law-dependent policy) terms non-zero -- so neither chain
term is vacuously zero at the witness. It says only that the premise set is
inhabited; heterogeneous propensities are covered by the numerical verification
(`docs/numerical-verification.md`).

THE LAW. Eight equally likely atoms `ω = ((A₁, A₂), V)`. There is no stage-one
covariate (`σ(H₁) = ⊥`) and no stage-two covariate (`σ(H₂) = σ(H₁, A₁) =
σ(A₁)`): the chain `⊥ ≤ σ(A₁) ≤ σ(A₁) ≤ σ(A₁, A₂) ≤ ⊤` is what `IPSI2Law`
requires, with the middle inclusion an equality. `Y = A₂(A₁ + V) + (1 − A₂)V`
with `V = ±1`, so `μ(H₂, 1) = A₁`, `μ(H₂, 0) = 0`; both propensities are `1/2`;
`δ = 2`, so `R₂ = 2A₁/3`, `m₁(·, 1) = 2/3`, `m₁(·, 0) = 0`.

WHY THE HYPOTHESES ARE RESTATED RATHER THAN IMPORTED. The prelude is not built
into an olean (certificates inline its text), so this file cannot `import` it. The conjuncts
of `hypotheses_satisfiable` are written out, in order and one for one, against
the fields of `AutoEIF.IncrementalPropensityLongitudinal.IPSI2Law` -- `le1`,
`le2`, `le3`, `le4`, `A1_meas`, `A2_meas`, `pi1_meas`, `m11_meas`, `m10_meas`,
`pi2_meas`, `mu1_meas`, `mu0_meas`, `A1_binary`, `A2_binary`, `pi1_unit`,
`pi2_unit`, `delta_pos`, `Y_L2`, `mu1_L2`, `mu0_L2`, `m11_L2`, `m10_L2`,
`nuisance_pi1`, `nuisance_pi2`, `nuisance_mu`, `nuisance_m1` -- with `R₂`
written out as the prelude's `Rt`, followed by the non-degeneracy facts.
`tests/test_longitudinal_incremental_propensity.py` pins that correspondence by name.
-/
import Mathlib.MeasureTheory.Function.ConditionalExpectation.Basic
import Mathlib.MeasureTheory.Function.ConditionalExpectation.Real
import Mathlib.MeasureTheory.Integral.Bochner.Basic

open MeasureTheory
open scoped ENNReal

namespace AutoEIF.IncrementalPropensityLongitudinalWitness

/-- Eight atoms `((A₁, A₂), V)`, each a fair bit. -/
abbrev Atom := (Bool × Bool) × Bool

noncomputable def unif : Measure Atom := (8 : ℝ≥0∞)⁻¹ • Measure.count

instance : IsProbabilityMeasure unif := by
  constructor
  have h : Measure.count (Set.univ : Set Atom) = 8 := by
    rw [Measure.count_univ]
    simp
  rw [unif, Measure.smul_apply, smul_eq_mul, h]
  rw [ENNReal.inv_mul_cancel] <;> norm_num

theorem unif_real_singleton (x : Atom) : unif.real {x} = 1 / 8 := by
  rw [measureReal_def, unif, Measure.smul_apply, smul_eq_mul,
    Measure.count_singleton, mul_one]
  norm_num

theorem integrable_atom (f : Atom → ℝ) : Integrable f unif := Integrable.of_finite

@[reducible] def mFull : MeasurableSpace Atom := inferInstance

/-- `σ(A₁, A₂)`. -/
@[reducible] def m12 : MeasurableSpace Atom :=
  MeasurableSpace.comap Prod.fst (inferInstance : MeasurableSpace (Bool × Bool))

/-- `σ(A₁)`. -/
@[reducible] def m1 : MeasurableSpace Atom :=
  MeasurableSpace.comap (fun ω : Atom => ω.1.1) (inferInstance : MeasurableSpace Bool)

theorem m12_le : m12 ≤ mFull := measurable_fst.comap_le

theorem measurable_fst_m12 : Measurable[m12] (Prod.fst : Atom → Bool × Bool) :=
  measurable_iff_comap_le.mpr le_rfl

theorem measurable_A1_m1 : Measurable[m1] (fun ω : Atom => ω.1.1) :=
  measurable_iff_comap_le.mpr le_rfl

theorem m1_le_m12 : m1 ≤ m12 :=
  (measurable_fst.comp measurable_fst_m12).comap_le

theorem bot_le_m1 : (⊥ : MeasurableSpace Atom) ≤ m1 := bot_le

theorem stronglyMeasurable_of_fst (f : Bool × Bool → ℝ) :
    StronglyMeasurable[m12] (fun ω : Atom => f ω.1) :=
  ((Measurable.of_discrete (f := f)).comp measurable_fst_m12).stronglyMeasurable

theorem stronglyMeasurable_of_A1 (f : Bool → ℝ) :
    StronglyMeasurable[m1] (fun ω : Atom => f ω.1.1) :=
  ((Measurable.of_discrete (f := f)).comp measurable_A1_m1).stronglyMeasurable

/-- The levels are strict where they should be: `⊥` cannot see `A₁`, `σ(A₁)`
cannot see `A₂`, `σ(A₁, A₂)` cannot see `V`. -/
theorem levels_strict :
    ¬ MeasurableSet[(⊥ : MeasurableSpace Atom)] {ω : Atom | ω.1.1 = true}
      ∧ ¬ MeasurableSet[m1] {ω : Atom | ω.1.2 = true}
      ∧ ¬ MeasurableSet[m12] {ω : Atom | ω.2 = true} := by
  refine ⟨?_, ?_, ?_⟩
  · intro hs
    rcases MeasurableSpace.measurableSet_bot_iff.mp hs with h | h
    · have : (((true, true), true) : Atom) ∈ {ω : Atom | ω.1.1 = true} := by simp
      rw [h] at this; exact this
    · have : (((false, true), true) : Atom) ∈ {ω : Atom | ω.1.1 = true} := by
        rw [h]; exact Set.mem_univ _
      simp at this
  · rintro ⟨u, -, hu⟩
    have h1 : (((true, true), true) : Atom) ∈ (fun ω : Atom => ω.1.1) ⁻¹' u := by
      rw [hu]; simp
    have h2 : (((true, false), true) : Atom) ∉ (fun ω : Atom => ω.1.1) ⁻¹' u := by
      rw [hu]; simp
    exact h2 h1
  · rintro ⟨u, -, hu⟩
    have h1 : (((true, true), true) : Atom) ∈ Prod.fst ⁻¹' u := by rw [hu]; simp
    have h2 : (((true, true), false) : Atom) ∉ Prod.fst ⁻¹' u := by rw [hu]; simp
    exact h2 h1

/-- Conditioning on `(A₁, A₂)` averages over `V`. -/
theorem condExp_fst (g : Atom → ℝ) :
    unif[g | m12] =ᵐ[unif] fun ω => (g (ω.1, true) + g (ω.1, false)) / 2 := by
  refine (ae_eq_condExp_of_forall_setIntegral_eq m12_le (integrable_atom g)
    (fun s _ _ => (integrable_atom _).integrableOn)
    (fun s hs _ => ?_) ?_).symm
  · obtain ⟨u, -, rfl⟩ := hs
    rw [← integral_indicator (MeasurableSet.of_discrete),
      ← integral_indicator (MeasurableSet.of_discrete),
      integral_fintype (integrable_atom _),
      integral_fintype (integrable_atom _)]
    by_cases h1 : ((true, true) : Bool × Bool) ∈ u <;>
    by_cases h2 : ((true, false) : Bool × Bool) ∈ u <;>
    by_cases h3 : ((false, true) : Bool × Bool) ∈ u <;>
    by_cases h4 : ((false, false) : Bool × Bool) ∈ u <;>
      simp [Fintype.sum_prod_type, unif_real_singleton,
        Set.mem_preimage, h1, h2, h3, h4] <;> ring
  · exact ((Measurable.of_discrete
      (f := fun a : Bool × Bool => (g (a, true) + g (a, false)) / 2)).comp
      measurable_fst_m12).aestronglyMeasurable

/-- Conditioning on `A₁` averages over `(A₂, V)`. -/
theorem condExp_A1 (g : Atom → ℝ) :
    unif[g | m1] =ᵐ[unif] fun ω =>
      (g ((ω.1.1, true), true) + g ((ω.1.1, true), false)
        + g ((ω.1.1, false), true) + g ((ω.1.1, false), false)) / 4 := by
  have hle : m1 ≤ mFull := m1_le_m12.trans m12_le
  refine (ae_eq_condExp_of_forall_setIntegral_eq hle (integrable_atom g)
    (fun s _ _ => (integrable_atom _).integrableOn)
    (fun s hs _ => ?_) ?_).symm
  · obtain ⟨u, -, rfl⟩ := hs
    rw [← integral_indicator (MeasurableSet.of_discrete),
      ← integral_indicator (MeasurableSet.of_discrete),
      integral_fintype (integrable_atom _),
      integral_fintype (integrable_atom _)]
    by_cases h1 : true ∈ u <;> by_cases h2 : false ∈ u <;>
      simp [Fintype.sum_prod_type, unif_real_singleton,
        Set.mem_preimage, h1, h2] <;> ring
  · exact ((Measurable.of_discrete
      (f := fun x : Bool => (g ((x, true), true) + g ((x, true), false)
        + g ((x, false), true) + g ((x, false), false)) / 4)).comp
      measurable_A1_m1).aestronglyMeasurable

/-- Conditioning on `⊥` is the mean. -/
theorem condExp_bot_eq (g : Atom → ℝ) :
    unif[g | ⊥] = fun _ => ∫ ω, g ω ∂unif := condExp_bot g

theorem integral_atom (g : Atom → ℝ) :
    ∫ ω, g ω ∂unif = (g ((true, true), true) + g ((true, true), false)
      + g ((true, false), true) + g ((true, false), false)
      + g ((false, true), true) + g ((false, true), false)
      + g ((false, false), true) + g ((false, false), false)) / 8 := by
  rw [integral_fintype (integrable_atom _)]
  simp [Fintype.sum_prod_type, unif_real_singleton]
  ring

/-! ## The model -/

noncomputable def sgn (b : Bool) : ℝ := if b then 1 else -1
noncomputable def A1c (ω : Atom) : ℝ := if ω.1.1 then 1 else 0
noncomputable def A2c (ω : Atom) : ℝ := if ω.1.2 then 1 else 0
noncomputable def Vc (ω : Atom) : ℝ := sgn ω.2

/-- `Y = A₂(A₁ + V) + (1 − A₂)V`: random inside every treatment cell. -/
noncomputable def Yc (ω : Atom) : ℝ := A2c ω * (A1c ω + Vc ω) + (1 - A2c ω) * Vc ω

noncomputable def half : Atom → ℝ := fun _ => 1 / 2
/-- `μ(H₂, 1) = A₁`: the stage-two effect depends on the history. -/
noncomputable def mu1c (ω : Atom) : ℝ := A1c ω
noncomputable def mu0c : Atom → ℝ := fun _ => 0
noncomputable def m11c : Atom → ℝ := fun _ => 2 / 3
noncomputable def m10c : Atom → ℝ := fun _ => 0

/-- The prelude's `Rt δ π g₁ g₀`, written out. -/
noncomputable def Rt (δ : ℝ) (pi g1 g0 : Atom → ℝ) : Atom → ℝ :=
  fun ω => (δ * pi ω * g1 ω + (1 - pi ω) * g0 ω) * (δ * pi ω + 1 - pi ω)⁻¹

theorem bounded2 (f : Atom → ℝ) (hf : ∀ ω, ‖f ω‖ ≤ 2) : MemLp f 2 unif :=
  MemLp.of_bound (Measurable.of_discrete.aestronglyMeasurable) 2
    (Filter.Eventually.of_forall hf)

/-! ## The non-degeneracy facts: both chain terms are non-zero -/

/-- Stage one at `A₁ = 1`: `W₁V₁R₁ = (4/3)(−1/4)(4/9) ≠ 0`. -/
theorem stage1_chain_ne_zero :
    ((2 : ℝ) * 1 + 1 - 1) * ((2 : ℝ) * (1 / 2) + 1 - 1 / 2)⁻¹
      * ((1 * (1 - 1 / 2) - (1 - 1) * 2 * (1 / 2)) * ((1 - 2) / 2))
      * (((2 : ℝ) * (1 / 2) * (2 / 3) + (1 - 1 / 2) * 0) * ((2 : ℝ) * (1 / 2) + 1 - 1 / 2)⁻¹)
      ≠ 0 := by
  norm_num

/-- Stage two at `A₁ = A₂ = 1`: `W₁W₂V₂R₂ ≠ 0`. -/
theorem stage2_chain_ne_zero :
    ((2 : ℝ) * 1 + 1 - 1) * ((2 : ℝ) * (1 / 2) + 1 - 1 / 2)⁻¹
      * (((2 : ℝ) * 1 + 1 - 1) * ((2 : ℝ) * (1 / 2) + 1 - 1 / 2)⁻¹)
      * ((1 * (1 - 1 / 2) - (1 - 1) * 2 * (1 / 2)) * ((1 - 2) / 2))
      * Rt 2 half mu1c mu0c ((true, true), true) ≠ 0 := by
  norm_num [Rt, half, mu1c, mu0c, A1c]

/-! ## The statement -/

/-- **The premise set of `incremental_propensity_two_stage_isEIF` is
inhabited, and not degenerately.** Conjuncts, in order and one for one: the
twenty-six fields of `AutoEIF.IncrementalPropensityLongitudinal.IPSI2Law` (with
`δ = 2`), then the strictness of the levels and both non-zero chain terms. -/
theorem hypotheses_satisfiable :
    ∃ (t1 t1a t2 t2a : MeasurableSpace Atom) (δ : ℝ)
      (pi1 pi2 A1 A2 Y mu1 mu0 m11 m10 : Atom → ℝ),
      t1 ≤ t1a
      ∧ t1a ≤ t2
      ∧ t2 ≤ t2a
      ∧ t2a ≤ mFull
      ∧ StronglyMeasurable[t1a] A1
      ∧ StronglyMeasurable[t2a] A2
      ∧ StronglyMeasurable[t1] pi1
      ∧ StronglyMeasurable[t1] m11
      ∧ StronglyMeasurable[t1] m10
      ∧ StronglyMeasurable[t2] pi2
      ∧ StronglyMeasurable[t2] mu1
      ∧ StronglyMeasurable[t2] mu0
      ∧ (∀ ω, A1 ω = 0 ∨ A1 ω = 1)
      ∧ (∀ ω, A2 ω = 0 ∨ A2 ω = 1)
      ∧ (∀ ω, 0 ≤ pi1 ω ∧ pi1 ω ≤ 1)
      ∧ (∀ ω, 0 ≤ pi2 ω ∧ pi2 ω ≤ 1)
      ∧ 0 < δ
      ∧ MemLp Y 2 unif
      ∧ MemLp mu1 2 unif
      ∧ MemLp mu0 2 unif
      ∧ MemLp m11 2 unif
      ∧ MemLp m10 2 unif
      ∧ unif[A1 | t1] =ᵐ[unif] pi1
      ∧ unif[A2 | t2] =ᵐ[unif] pi2
      ∧ unif[Y | t2a] =ᵐ[unif] (fun ω => A2 ω * mu1 ω + (1 - A2 ω) * mu0 ω)
      ∧ unif[Rt δ pi2 mu1 mu0 | t1a] =ᵐ[unif] (fun ω => A1 ω * m11 ω + (1 - A1 ω) * m10 ω)
      ∧ (¬ MeasurableSet[t1] {ω : Atom | ω.1.1 = true}
          ∧ ¬ MeasurableSet[t2] {ω : Atom | ω.1.2 = true}
          ∧ ¬ MeasurableSet[t2a] {ω : Atom | ω.2 = true}) := by
  refine ⟨⊥, m1, m1, m12, 2, half, half, A1c, A2c, Yc, mu1c, mu0c, m11c, m10c,
    bot_le, le_rfl, m1_le_m12, m12_le,
    stronglyMeasurable_of_A1 (fun b => if b then 1 else 0),
    stronglyMeasurable_of_fst (fun p => if p.2 then 1 else 0),
    stronglyMeasurable_const, stronglyMeasurable_const, stronglyMeasurable_const,
    stronglyMeasurable_const,
    stronglyMeasurable_of_A1 (fun b => if b then 1 else 0),
    stronglyMeasurable_const, ?_, ?_, ?_, ?_, by norm_num, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_,
    levels_strict⟩
  · rintro ⟨⟨a, b⟩, c⟩; cases a
    · exact Or.inl (by norm_num [A1c])
    · exact Or.inr (by norm_num [A1c])
  · rintro ⟨⟨a, b⟩, c⟩; cases b
    · exact Or.inl (by norm_num [A2c])
    · exact Or.inr (by norm_num [A2c])
  · intro ω; norm_num [half]
  · intro ω; norm_num [half]
  · exact bounded2 _ (by rintro ⟨⟨a, b⟩, c⟩; cases a <;> cases b <;> cases c <;>
      norm_num [Yc, A1c, A2c, Vc, sgn])
  · exact bounded2 _ (by rintro ⟨⟨a, b⟩, c⟩; cases a <;> norm_num [mu1c, A1c])
  · exact bounded2 _ (by intro ω; norm_num [mu0c])
  · exact bounded2 _ (by intro ω; norm_num [m11c])
  · exact bounded2 _ (by intro ω; norm_num [m10c])
  · -- E[A₁ | ⊥] = 1/2
    rw [condExp_bot_eq, integral_atom]
    exact Filter.Eventually.of_forall fun ω => by norm_num [A1c, half]
  · -- E[A₂ | σ(A₁)] = 1/2: a genuine average over (A₂, V)
    refine (condExp_A1 _).trans (Filter.Eventually.of_forall fun ω => ?_)
    obtain ⟨⟨a, b⟩, c⟩ := ω
    norm_num [A2c, half]
  · -- E[Y | σ(A₁, A₂)] = A₂ μ₁ + (1 − A₂) μ₀: a genuine average over V
    refine (condExp_fst _).trans (Filter.Eventually.of_forall fun ω => ?_)
    obtain ⟨⟨a, b⟩, c⟩ := ω
    cases a <;> cases b <;> norm_num [Yc, A1c, A2c, Vc, sgn, mu1c, mu0c]
  · -- Remark 2: E[R₂ | σ(A₁)] = A₁ m₁₁ + (1 − A₁) m₁₀
    refine (condExp_A1 _).trans (Filter.Eventually.of_forall fun ω => ?_)
    obtain ⟨⟨a, b⟩, c⟩ := ω
    cases a <;> norm_num [Rt, half, mu1c, mu0c, A1c, m11c, m10c]

#print axioms hypotheses_satisfiable
#print axioms stage1_chain_ne_zero
#print axioms stage2_chain_ne_zero

end AutoEIF.IncrementalPropensityLongitudinalWitness
