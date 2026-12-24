/-
# Finite-law infrastructure for the non-vacuity witnesses

Generic lemmas, used verbatim by every finite-law witness: a law on a finite
discrete sample space given by atom weights, its integrals as finite sums,
conditional expectations given `σ(π)` for a coordinate map `π` checked fibre by
fibre, almost-sure statements read at positive-mass atoms, and the generic
representation refutation used for the audit mutants.
-/
import Mathlib.MeasureTheory.Function.ConditionalExpectation.Basic
import Mathlib.MeasureTheory.Function.ConditionalExpectation.Real
import Mathlib.MeasureTheory.Integral.Bochner.Basic

open MeasureTheory
open scoped ENNReal

namespace AutoEIF.FiniteLawInfra

section Generic

/-- A function that depends on `ω` only through `π ω` is `σ(π)`-measurable. -/
theorem measurable_comap_of_factor {Ω L β : Type*} [MeasurableSpace L]
    [DiscreteMeasurableSpace L] [MeasurableSpace β] (π : Ω → L) (f : Ω → β)
    (hf : ∀ ω ω', π ω = π ω' → f ω = f ω') :
    Measurable[MeasurableSpace.comap π inferInstance] f := by
  intro S _
  refine ⟨π '' (f ⁻¹' S), MeasurableSet.of_discrete, ?_⟩
  ext ω
  simp only [Set.mem_preimage, Set.mem_image]
  constructor
  · rintro ⟨ω', hω', he⟩
    rw [← hf ω' ω he]
    exact hω'
  · intro h
    exact ⟨ω, h, rfl⟩

theorem comap_le_of_discrete {Ω L : Type*} [MeasurableSpace Ω] [DiscreteMeasurableSpace Ω]
    [MeasurableSpace L] [DiscreteMeasurableSpace L]
    (π : Ω → L) : MeasurableSpace.comap π inferInstance ≤ (inferInstance : MeasurableSpace Ω) :=
  (Measurable.of_discrete (f := π)).comap_le

variable {Ω : Type*} [Fintype Ω] [MeasurableSpace Ω] [DiscreteMeasurableSpace Ω]

/-- The law with atom weights `p`. -/
noncomputable def lawOf (p : Ω → ℝ) : Measure Ω :=
  Measure.count.withDensity (fun ω => ENNReal.ofReal (p ω))

theorem lawOf_singleton (p : Ω → ℝ) (ω : Ω) : lawOf p {ω} = ENNReal.ofReal (p ω) := by
  rw [lawOf, withDensity_apply _ (measurableSet_singleton ω), lintegral_singleton,
    Measure.count_singleton, mul_one]

theorem lawOf_real_singleton {p : Ω → ℝ} (hp : ∀ ω, 0 ≤ p ω) (ω : Ω) :
    (lawOf p).real {ω} = p ω := by
  rw [measureReal_def, lawOf_singleton, ENNReal.toReal_ofReal (hp ω)]

theorem lawOf_isProbabilityMeasure {p : Ω → ℝ} (hp : ∀ ω, 0 ≤ p ω) (h1 : ∑ ω, p ω = 1) :
    IsProbabilityMeasure (lawOf p) := by
  constructor
  rw [← Finset.coe_univ, ← sum_measure_singleton]
  simp_rw [lawOf_singleton]
  rw [← ENNReal.ofReal_sum_of_nonneg (fun ω _ => hp ω), h1, ENNReal.ofReal_one]

/-- **Integration at a finite law** is the weighted finite sum. -/
theorem integral_lawOf {p : Ω → ℝ} (hp : ∀ ω, 0 ≤ p ω) [IsFiniteMeasure (lawOf p)]
    (f : Ω → ℝ) : ∫ ω, f ω ∂(lawOf p) = ∑ ω, p ω * f ω := by
  rw [integral_fintype Integrable.of_finite]
  simp only [lawOf_real_singleton hp, smul_eq_mul]

/-- An almost-sure property holds at every atom of positive mass. -/
theorem lawOf_ae_at {p : Ω → ℝ} {q : Ω → Prop} (h : ∀ᵐ ω ∂(lawOf p), q ω) (x : Ω)
    (hx : 0 < p x) : q x := by
  by_contra hq
  have h0 : lawOf p {x} = 0 :=
    measure_mono_null (fun y hy => by rw [Set.mem_singleton_iff.1 hy]; exact hq) (ae_iff.1 h)
  rw [lawOf_singleton, ENNReal.ofReal_eq_zero] at h0
  linarith

/-- A function taking two different values at two positive-mass atoms is not
almost surely constant. -/
theorem not_ae_const_of_two_atoms {p : Ω → ℝ} {f : Ω → ℝ} (x y : Ω) (hx : 0 < p x)
    (hy : 0 < p y) (hne : f x ≠ f y) (c : ℝ) : ¬ f =ᵐ[lawOf p] fun _ => c := by
  intro h
  have h1 : f x = c := lawOf_ae_at h x hx
  have h2 : f y = c := lawOf_ae_at h y hy
  exact hne (h1.trans h2.symm)

/-- A function non-zero at a positive-mass atom is not almost surely zero. -/
theorem not_ae_zero_of_atom {p : Ω → ℝ} {f : Ω → ℝ} (x : Ω) (hx : 0 < p x) (hne : f x ≠ 0) :
    ¬ f =ᵐ[lawOf p] fun _ => (0 : ℝ) := fun h => hne (lawOf_ae_at h x hx)

/-- **Conditioning on `σ(π)` at a finite law, fibre by fibre.** If on every fibre
`{π = l}` the weighted residual `Σ p (F − G l)` vanishes, then `E[F | σ(π)] = G ∘ π`. -/
theorem condExp_comap_of_fibre {L : Type*} [Fintype L] [MeasurableSpace L]
    [DiscreteMeasurableSpace L] [DecidableEq L] {p : Ω → ℝ} (hp : ∀ ω, 0 ≤ p ω)
    [IsProbabilityMeasure (lawOf p)] (π : Ω → L) (F : Ω → ℝ) (G : L → ℝ)
    (hfib : ∀ l, ∑ ω, (if π ω = l then p ω * (F ω - G l) else 0) = 0) :
    (lawOf p)[F | MeasurableSpace.comap π inferInstance] =ᵐ[lawOf p] fun ω => G (π ω) := by
  classical
  have hle := comap_le_of_discrete (Ω := Ω) π
  have hGm : Measurable[MeasurableSpace.comap π inferInstance] (fun ω => G (π ω)) :=
    measurable_comap_of_factor π _ (fun ω ω' h => by rw [h])
  refine (ae_eq_condExp_of_forall_setIntegral_eq hle Integrable.of_finite
    (fun t _ _ => Integrable.of_finite.integrableOn) (fun t ht _ => ?_)
    hGm.aestronglyMeasurable).symm
  obtain ⟨B, -, rfl⟩ := ht
  have hmeas : MeasurableSet (π ⁻¹' B) := MeasurableSet.of_discrete
  rw [← integral_indicator hmeas, ← integral_indicator hmeas, integral_lawOf hp,
    integral_lawOf hp, ← sub_eq_zero, ← Finset.sum_sub_distrib]
  have key : ∀ ω, p ω * (π ⁻¹' B).indicator (fun ω => G (π ω)) ω
      - p ω * (π ⁻¹' B).indicator F ω
      = - ∑ l, (if l ∈ B then (if π ω = l then p ω * (F ω - G l) else 0) else 0) := by
    intro ω
    rw [Finset.sum_eq_single (π ω)
      (fun l _ hl => by simp [Ne.symm hl])
      (fun h => absurd (Finset.mem_univ _) h)]
    by_cases h : π ω ∈ B
    · rw [Set.indicator_of_mem (show ω ∈ π ⁻¹' B from h),
        Set.indicator_of_mem (show ω ∈ π ⁻¹' B from h)]
      simp only [h, if_true]
      ring
    · rw [Set.indicator_of_notMem (show ω ∉ π ⁻¹' B from h),
        Set.indicator_of_notMem (show ω ∉ π ⁻¹' B from h)]
      simp [h]
  rw [Finset.sum_congr rfl (fun ω _ => key ω), Finset.sum_neg_distrib, Finset.sum_comm,
    neg_eq_zero]
  refine Finset.sum_eq_zero fun l _ => ?_
  by_cases hl : l ∈ B
  · simp only [hl, if_true]
    exact hfib l
  · simp [hl]

/-- **A generic refutation** (as in `PolicyValueWitness.lean`). If a mutant `φ`
differs from the representer `K` by `g + k` with `g ∈ L²`, `E[g] = c` and `g` NOT
a.s. equal to `c`, then `φ` does not represent `⟪K, ·⟫` on mean-zero scores: the
score `s = g − c` gives `∫ (K − φ) s = ∫ (g − c)² > 0`. -/
theorem mutant_fails {Ω' : Type*} [MeasurableSpace Ω'] {P : Measure Ω'}
    [IsProbabilityMeasure P] {φ K g : Ω' → ℝ} {c k : ℝ} (hφ : MemLp φ 2 P)
    (hK : MemLp K 2 P) (hg : MemLp g 2 P)
    (hgc : ∫ ω, g ω ∂P = c) (hdiff : ∀ ω, K ω - φ ω = g ω + k)
    (hne : ¬ g =ᵐ[P] fun _ => c) :
    ¬ ∀ s : Ω' → ℝ, MemLp s 2 P → ∫ ω, s ω ∂P = 0 →
      ∫ ω, φ ω * s ω ∂P = ∫ ω, K ω * s ω ∂P := by
  intro hrep
  have hs2 : MemLp (fun ω => g ω - c) 2 P := hg.sub (memLp_const c)
  have hs0 : ∫ ω, (g ω - c) ∂P = 0 := by
    rw [integral_sub (hg.integrable (by norm_num)) (integrable_const c), hgc]
    simp
  have i1 : Integrable (fun ω => φ ω * (g ω - c)) P := hφ.integrable_mul hs2
  have i2 : Integrable (fun ω => K ω * (g ω - c)) P := hK.integrable_mul hs2
  have isq : Integrable (fun ω => (g ω - c) ^ 2) P := hs2.integrable_sq
  have is : Integrable (fun ω => g ω - c) P := hs2.integrable (by norm_num)
  have hpt : ∀ ω, K ω * (g ω - c) - φ ω * (g ω - c)
      = (g ω - c) ^ 2 + (c + k) * (g ω - c) := by
    intro ω
    rw [← sub_mul, hdiff ω]
    ring
  have e : ∫ ω, (K ω * (g ω - c) - φ ω * (g ω - c)) ∂P
      = ∫ ω, ((g ω - c) ^ 2 + (c + k) * (g ω - c)) ∂P :=
    integral_congr_ae (Filter.Eventually.of_forall hpt)
  rw [integral_sub i2 i1, integral_add isq (is.const_mul (c + k)), integral_const_mul, hs0,
    mul_zero, add_zero, hrep _ hs2 hs0, sub_self] at e
  have hz := (integral_eq_zero_iff_of_nonneg (fun ω => sq_nonneg (g ω - c)) isq).1 e.symm
  apply hne
  filter_upwards [hz] with ω hω
  have h0 : g ω - c = 0 := pow_eq_zero_iff two_ne_zero |>.1 hω
  linarith

/-- The finite-law form of the refutation: a mutant whose difference from the
representer takes two different values at two positive-mass atoms does not
represent `⟪K, ·⟫` on mean-zero scores. -/
theorem mutant_fails_of_two_atoms {p : Ω → ℝ} [IsProbabilityMeasure (lawOf p)]
    {φ K : Ω → ℝ} (x y : Ω) (hx : 0 < p x) (hy : 0 < p y)
    (hne : K x - φ x ≠ K y - φ y) :
    ¬ ∀ s : Ω → ℝ, MemLp s 2 (lawOf p) → ∫ ω, s ω ∂(lawOf p) = 0 →
      ∫ ω, φ ω * s ω ∂(lawOf p) = ∫ ω, K ω * s ω ∂(lawOf p) :=
  mutant_fails (g := fun ω => K ω - φ ω) (k := 0) MemLp.of_discrete MemLp.of_discrete
    MemLp.of_discrete rfl (fun ω => by ring)
    (not_ae_const_of_two_atoms (f := fun ω => K ω - φ ω) x y hx hy hne _)

end Generic

/-! ## A smoke test: two coins, conditioning on the first -/

section Smoke

abbrev Ω2 := Bool × Bool

def b2r (b : Bool) : ℝ := if b then 1 else 0

@[simp] theorem b2r_true : b2r true = 1 := rfl
@[simp] theorem b2r_false : b2r false = 0 := rfl

/-- `P(X = 1) = 1/4`, `P(Y = 1 | X = 1) = 2/3`, `P(Y = 1 | X = 0) = 1/3`. -/
noncomputable def t2 (x y : Bool) : ℝ :=
  if x then (if y then 1 / 6 else 1 / 12) else (if y then 1 / 4 else 1 / 2)

@[simp] theorem t2_tt : t2 true true = 1 / 6 := rfl
@[simp] theorem t2_tf : t2 true false = 1 / 12 := rfl
@[simp] theorem t2_ft : t2 false true = 1 / 4 := rfl
@[simp] theorem t2_ff : t2 false false = 1 / 2 := rfl

noncomputable def p2 (ω : Ω2) : ℝ := t2 ω.1 ω.2

theorem p2_nonneg : ∀ ω, 0 ≤ p2 ω := by
  rintro ⟨a, b⟩; cases a <;> cases b <;> norm_num [p2]

theorem p2_sum : ∑ ω, p2 ω = 1 := by
  simp only [Fintype.sum_prod_type, Fintype.sum_bool, p2, t2_tt, t2_tf, t2_ft, t2_ff]
  norm_num

noncomputable instance : IsProbabilityMeasure (lawOf p2) :=
  lawOf_isProbabilityMeasure p2_nonneg p2_sum

noncomputable def G2 (x : Bool) : ℝ := if x then 2 / 3 else 1 / 3

theorem smoke_fibre_a (l : Bool) :
    ∑ ω : Ω2, (if ω.1 = l then p2 ω * (b2r ω.2 - G2 l) else 0) = 0 := by
  cases l <;> simp only [Fintype.sum_prod_type, Fintype.sum_bool, p2, t2_tt, t2_tf, t2_ft,
    t2_ff, b2r_true, b2r_false, G2, if_true, if_false, Bool.true_eq_false,
    Bool.false_eq_true] <;> norm_num

theorem smoke_condExp :
    (lawOf p2)[fun ω => b2r ω.2 | MeasurableSpace.comap Prod.fst inferInstance]
      =ᵐ[lawOf p2] fun ω => G2 ω.1 :=
  condExp_comap_of_fibre p2_nonneg Prod.fst _ _ smoke_fibre_a

theorem smoke_integral : ∫ ω, b2r ω.2 ∂(lawOf p2) = 5 / 12 := by
  rw [integral_lawOf p2_nonneg]
  simp only [Fintype.sum_prod_type, Fintype.sum_bool, p2, t2_tt, t2_tf, t2_ft, t2_ff,
    b2r_true, b2r_false]
  norm_num

/-- Variant (b): plain `simp` with the table lemmas, for a three-coordinate fibre. -/
abbrev Ω3 := Bool × Bool × Bool

noncomputable def p3 (ω : Ω3) : ℝ := t2 ω.1 ω.2.1 / 2

theorem p3_nonneg : ∀ ω, 0 ≤ p3 ω := by
  rintro ⟨a, b, c⟩; cases a <;> cases b <;> norm_num [p3]

theorem p3_sum : ∑ ω, p3 ω = 1 := by
  simp only [Fintype.sum_prod_type, Fintype.sum_bool, p3, t2_tt, t2_tf, t2_ft, t2_ff]
  norm_num

noncomputable instance : IsProbabilityMeasure (lawOf p3) :=
  lawOf_isProbabilityMeasure p3_nonneg p3_sum

theorem smoke_fibre_b (l : Bool × Bool) :
    ∑ ω : Ω3, (if (ω.1, ω.2.1) = l then p3 ω * (b2r ω.2.2 - 1 / 2) else 0) = 0 := by
  obtain ⟨x, y⟩ := l
  cases x <;> cases y <;> simp [Fintype.sum_prod_type, p3] <;> norm_num

end Smoke

#print axioms condExp_comap_of_fibre
#print axioms mutant_fails_of_two_atoms
#print axioms smoke_condExp
#print axioms smoke_integral
#print axioms smoke_fibre_b

end AutoEIF.FiniteLawInfra
