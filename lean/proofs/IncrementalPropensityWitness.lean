/-
# The incremental-propensity hypotheses are satisfiable, and not degenerately

WHY THIS FILE EXISTS. A theorem whose hypotheses nothing satisfies compiles,
and is vacuous. `AutoEIF.IncrementalPropensity.incremental_propensity_isEIF`
assumes `IPSILaw`; this file exhibits one law at which every field holds, with
a real two-level conditioning (`σ(X) ⊊ σ(X, A) ⊊` the ambient σ-algebra), a
genuinely random outcome inside each arm, and a NON-ZERO propensity term
`δ(μ₁ − μ₀)(A − π)/D²` -- so the law-dependent policy's chain term is not
vacuously zero at the witness. It says only that the premise set is inhabited.

WHY THE HYPOTHESES ARE RESTATED RATHER THAN IMPORTED. The prelude is not built
into an olean (certificates inline its text), so this file cannot `import` it. The conjuncts
of `hypotheses_satisfiable` are written out, in order and one for one, against
the fields of `AutoEIF.IncrementalPropensity.IPSILaw` -- `sigmaXA_le`,
`sigmaX_le`, `A_meas`, `pi_meas`, `mu1_meas`, `mu0_meas`, `A_binary`,
`pi_unit`, `delta_pos`, `armY1_L2`, `armY0_L2`, `mu1_L2`, `mu0_L2`,
`nuisance_pi`, `nuisance1`, `nuisance0` -- followed by the non-degeneracy
facts. `tests/test_incremental_propensity_intervention.py` pins that correspondence by
name.

The atoms and `condExp_fst` are `AutoEIF.SelectedMaximumWitness`'s; `condExp_X`
is the same argument one level coarser. The propensity here is constant
(`π = 1/2`): satisfiability only; heterogeneous propensities are covered by the
numerical verification (`docs/numerical-verification.md`).
-/
import Mathlib.MeasureTheory.Function.ConditionalExpectation.Basic
import Mathlib.MeasureTheory.Function.ConditionalExpectation.Real
import Mathlib.MeasureTheory.Integral.Bochner.Basic

open MeasureTheory
open scoped ENNReal

namespace AutoEIF.IncrementalPropensityWitness

/-- Eight atoms `((X, A), V)`, each a fair bit. `σ(X, A)` does not see `V`;
`σ(X)` sees neither `A` nor `V`. -/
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

/-- `σ(X, A)`. -/
@[reducible] def mXA : MeasurableSpace Atom :=
  MeasurableSpace.comap Prod.fst (inferInstance : MeasurableSpace (Bool × Bool))

/-- `σ(X)`. -/
@[reducible] def mX : MeasurableSpace Atom :=
  MeasurableSpace.comap (fun ω : Atom => ω.1.1) (inferInstance : MeasurableSpace Bool)

theorem mXA_le : mXA ≤ mFull := measurable_fst.comap_le

theorem measurable_fst_mXA : Measurable[mXA] (Prod.fst : Atom → Bool × Bool) :=
  measurable_iff_comap_le.mpr le_rfl

theorem measurable_X_mX : Measurable[mX] (fun ω : Atom => ω.1.1) :=
  measurable_iff_comap_le.mpr le_rfl

theorem mX_le_mXA : mX ≤ mXA :=
  (measurable_fst.comp measurable_fst_mXA).comap_le

theorem stronglyMeasurable_of_fst (f : Bool × Bool → ℝ) :
    StronglyMeasurable[mXA] (fun ω : Atom => f ω.1) :=
  ((Measurable.of_discrete (f := f)).comp measurable_fst_mXA).stronglyMeasurable

theorem stronglyMeasurable_of_X (f : Bool → ℝ) :
    StronglyMeasurable[mX] (fun ω : Atom => f ω.1.1) :=
  ((Measurable.of_discrete (f := f)).comp measurable_X_mX).stronglyMeasurable

/-- The two levels are strict: `σ(X)` cannot see `A`, `σ(X, A)` cannot see `V`. -/
theorem levels_strict :
    ¬ MeasurableSet[mX] {ω : Atom | ω.1.2 = true}
      ∧ ¬ MeasurableSet[mXA] {ω : Atom | ω.2 = true} := by
  constructor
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

/-- Conditioning on `(X, A)` averages over `V`. -/
theorem condExp_fst (g : Atom → ℝ) :
    unif[g | mXA] =ᵐ[unif] fun ω => (g (ω.1, true) + g (ω.1, false)) / 2 := by
  refine (ae_eq_condExp_of_forall_setIntegral_eq mXA_le (integrable_atom g)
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
      measurable_fst_mXA).aestronglyMeasurable

/-- Conditioning on `X` averages over `(A, V)`. -/
theorem condExp_X (g : Atom → ℝ) :
    unif[g | mX] =ᵐ[unif] fun ω =>
      (g ((ω.1.1, true), true) + g ((ω.1.1, true), false)
        + g ((ω.1.1, false), true) + g ((ω.1.1, false), false)) / 4 := by
  have hle : mX ≤ mFull := mX_le_mXA.trans mXA_le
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
      measurable_X_mX).aestronglyMeasurable

/-! ## The model -/

noncomputable def sgn (b : Bool) : ℝ := if b then 1 else -1

/-- The covariate `X ∈ {−1, +1}`. -/
noncomputable def Xc (ω : Atom) : ℝ := sgn ω.1.1

/-- The treatment `A ∈ {0, 1}`. -/
noncomputable def Ac (ω : Atom) : ℝ := if ω.1.2 then 1 else 0

/-- The coordinate neither σ-algebra sees. -/
noncomputable def Vc (ω : Atom) : ℝ := sgn ω.2

/-- The outcome: `X + V` on arm 1, `V` on arm 0. Random inside each arm. -/
noncomputable def Yc (ω : Atom) : ℝ := Ac ω * (Xc ω + Vc ω) + (1 - Ac ω) * Vc ω

noncomputable def mu1c (ω : Atom) : ℝ := Xc ω
noncomputable def mu0c : Atom → ℝ := fun _ => 0
noncomputable def pic : Atom → ℝ := fun _ => 1 / 2

/-! ## Each field of `IPSILaw`, at this law, with `δ = 2` -/

theorem h_A_meas : StronglyMeasurable[mXA] Ac :=
  stronglyMeasurable_of_fst (fun p => if p.2 then 1 else 0)

theorem h_pi_meas : StronglyMeasurable[mX] pic := stronglyMeasurable_const

theorem h_mu1_meas : StronglyMeasurable[mX] mu1c := stronglyMeasurable_of_X sgn

theorem h_mu0_meas : StronglyMeasurable[mX] mu0c := stronglyMeasurable_const

theorem h_A_binary : ∀ ω, Ac ω = 0 ∨ Ac ω = 1 := by
  rintro ⟨⟨a, b⟩, c⟩
  cases b
  · exact Or.inl (by norm_num [Ac])
  · exact Or.inr (by norm_num [Ac])

theorem h_pi_unit : ∀ ω, 0 ≤ pic ω ∧ pic ω ≤ 1 := fun _ => by norm_num [pic]

theorem h_delta_pos : (0 : ℝ) < 2 := by norm_num

theorem bounded2 (f : Atom → ℝ) (hf : ∀ ω, ‖f ω‖ ≤ 2) : MemLp f 2 unif :=
  MemLp.of_bound (Measurable.of_discrete.aestronglyMeasurable) 2
    (Filter.Eventually.of_forall hf)

theorem h_armY1_L2 : MemLp (fun ω => Ac ω * Yc ω) 2 unif :=
  bounded2 _ (by rintro ⟨⟨a, b⟩, c⟩; cases a <;> cases b <;> cases c <;>
    norm_num [Ac, Yc, Xc, Vc, sgn])

theorem h_armY0_L2 : MemLp (fun ω => (1 - Ac ω) * Yc ω) 2 unif :=
  bounded2 _ (by rintro ⟨⟨a, b⟩, c⟩; cases a <;> cases b <;> cases c <;>
    norm_num [Ac, Yc, Xc, Vc, sgn])

theorem h_mu1_L2 : MemLp mu1c 2 unif :=
  bounded2 _ (by rintro ⟨⟨a, b⟩, c⟩; cases a <;> norm_num [mu1c, Xc, sgn])

theorem h_mu0_L2 : MemLp mu0c 2 unif :=
  bounded2 _ (by intro ω; norm_num [mu0c])

/-- **`E[A | σ(X)] = π = 1/2`.** -/
theorem h_nuisance_pi : unif[Ac | mX] =ᵐ[unif] pic := by
  refine (condExp_X _).trans (Filter.Eventually.of_forall fun ω => ?_)
  obtain ⟨⟨a, b⟩, c⟩ := ω
  norm_num [Ac, pic]

/-- **`E[A·Y | σ(X, A)] = A·μ₁`**: a genuine average over `V`. -/
theorem h_nuisance1 :
    unif[fun ω => Ac ω * Yc ω | mXA] =ᵐ[unif] fun ω => Ac ω * mu1c ω := by
  refine (condExp_fst _).trans (Filter.Eventually.of_forall fun ω => ?_)
  obtain ⟨⟨a, b⟩, c⟩ := ω
  cases a <;> cases b <;> norm_num [Ac, Yc, Xc, Vc, mu1c, sgn]

/-- **`E[(1−A)·Y | σ(X, A)] = (1−A)·μ₀ = 0`.** -/
theorem h_nuisance0 :
    unif[fun ω => (1 - Ac ω) * Yc ω | mXA] =ᵐ[unif] fun ω => (1 - Ac ω) * mu0c ω := by
  refine (condExp_fst _).trans (Filter.Eventually.of_forall fun ω => ?_)
  obtain ⟨⟨a, b⟩, c⟩ := ω
  cases a <;> cases b <;> norm_num [Ac, Yc, Xc, Vc, mu0c, sgn]

/-- **The propensity term is not zero at the witness.** At `((X,A),V) =
((+1, 1), ·)`: `δ(μ₁ − μ₀)(A − π)/D² = 2·1·(1/2)/(3/2)² = 4/9`. -/
theorem chain_term_ne_zero :
    (2 : ℝ) * (mu1c ((true, true), true) - mu0c ((true, true), true))
      * (Ac ((true, true), true) - pic ((true, true), true))
      / ((2 : ℝ) * pic ((true, true), true) + 1 - pic ((true, true), true)) ^ 2 ≠ 0 := by
  norm_num [mu1c, mu0c, Ac, pic, Xc, sgn]

/-! ## The statement -/

/-- **The premise set of `incremental_propensity_isEIF` is inhabited, and not
degenerately.** Conjuncts, in order and one for one: the sixteen fields of
`AutoEIF.IncrementalPropensity.IPSILaw` (with `δ = 2`), then the strictness
of both conditioning levels and the non-zero propensity term. -/
theorem hypotheses_satisfiable :
    ∃ (sXA sX : MeasurableSpace Atom) (δ : ℝ) (pi A Y mu1 mu0 : Atom → ℝ),
      sXA ≤ mFull
      ∧ sX ≤ sXA
      ∧ StronglyMeasurable[sXA] A
      ∧ StronglyMeasurable[sX] pi
      ∧ StronglyMeasurable[sX] mu1
      ∧ StronglyMeasurable[sX] mu0
      ∧ (∀ ω, A ω = 0 ∨ A ω = 1)
      ∧ (∀ ω, 0 ≤ pi ω ∧ pi ω ≤ 1)
      ∧ 0 < δ
      ∧ MemLp (fun ω => A ω * Y ω) 2 unif
      ∧ MemLp (fun ω => (1 - A ω) * Y ω) 2 unif
      ∧ MemLp mu1 2 unif
      ∧ MemLp mu0 2 unif
      ∧ unif[A | sX] =ᵐ[unif] pi
      ∧ unif[fun ω => A ω * Y ω | sXA] =ᵐ[unif] (fun ω => A ω * mu1 ω)
      ∧ unif[fun ω => (1 - A ω) * Y ω | sXA] =ᵐ[unif] (fun ω => (1 - A ω) * mu0 ω)
      ∧ (¬ MeasurableSet[sX] {ω : Atom | ω.1.2 = true}
          ∧ ¬ MeasurableSet[sXA] {ω : Atom | ω.2 = true})
      ∧ δ * (mu1 ((true, true), true) - mu0 ((true, true), true))
          * (A ((true, true), true) - pi ((true, true), true))
          / (δ * pi ((true, true), true) + 1 - pi ((true, true), true)) ^ 2 ≠ 0 :=
  ⟨mXA, mX, 2, pic, Ac, Yc, mu1c, mu0c,
    mXA_le, mX_le_mXA, h_A_meas, h_pi_meas, h_mu1_meas, h_mu0_meas, h_A_binary,
    h_pi_unit, h_delta_pos, h_armY1_L2, h_armY0_L2, h_mu1_L2, h_mu0_L2,
    h_nuisance_pi, h_nuisance1, h_nuisance0, levels_strict, chain_term_ne_zero⟩

#print axioms condExp_X
#print axioms levels_strict
#print axioms chain_term_ne_zero
#print axioms hypotheses_satisfiable

end AutoEIF.IncrementalPropensityWitness
