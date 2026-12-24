/-
Finite conditional probability tables: score attainability and closure.

This is a component for the DAG tangent connection, NOT a generated EIF route.
The score set is defined by actual, locally positive, normalized differentiable
table paths. It is independent of any influence-function candidate. Both
inclusions are proved: every centered table is attained by a linear tilt, and
every such path has a centered score by differentiating its normalization.

Scope: finite conditional probability tables. This file does not identify them
with `DAGTangent.MemDAGBlock`, does not prove normalization of the joint DAG
product, does not treat arbitrary model QMD paths, and does not identify a chosen
family of tilts with all model scores.
-/
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.Normed.Module.FiniteDimension
import Mathlib.Data.Fintype.BigOperators

open scoped BigOperators Topology
open Filter

namespace AutoEIF.FiniteKernelTangent

variable {A B : Type*} [Fintype A] [Fintype B]

/-- A strictly positive conditional probability table on fixed finite alphabets. -/
structure PositiveKernel (A B : Type*) [Fintype B] where
  prob : A → B → ℝ
  positive : ∀ a b, 0 < prob a b
  normalized : ∀ a, ∑ b, prob a b = 1

/-- The conditional-mean-zero table subspace; it contains no candidate. -/
def block (p : PositiveKernel A B) : Submodule ℝ (A → B → ℝ) where
  carrier := {u | ∀ a, ∑ b, p.prob a b * u a b = 0}
  zero_mem' := by simp
  add_mem' := by
    intro u v hu hv a
    simp only [Pi.add_apply, mul_add, Finset.sum_add_distrib, hu a, hv a, add_zero]
  smul_mem' := by
    intro c u hu a
    simp only [Pi.smul_apply, smul_eq_mul]
    simp_rw [mul_left_comm (p.prob a _) c]
    rw [← Finset.mul_sum, hu a, mul_zero]

/-- A score is witnessed by a probability-table path on a neighborhood of zero.
The derivative is of the probability itself, with score given by q'/p at zero.
The path is not required to be a linear tilt. -/
def IsScore (p : PositiveKernel A B) (u : A → B → ℝ) : Prop :=
  ∃ q : ℝ → A → B → ℝ,
    q 0 = p.prob ∧
    (∀ᶠ t in 𝓝 (0 : ℝ), ∀ a b, 0 < q t a b) ∧
    (∀ᶠ t in 𝓝 (0 : ℝ), ∀ a, ∑ b, q t a b = 1) ∧
    ∀ a b, HasDerivAt (fun t => q t a b) (p.prob a b * u a b) 0

noncomputable def tilt (p : PositiveKernel A B) (u : A → B → ℝ)
    (t : ℝ) (a : A) (b : B) : ℝ := p.prob a b * (1 + t * u a b)

theorem tilt_zero (p : PositiveKernel A B) (u : A → B → ℝ) :
    tilt p u 0 = p.prob := by funext a b; simp [tilt]

theorem tilt_normalized (p : PositiveKernel A B) {u : A → B → ℝ}
    (hu : u ∈ block p) (t : ℝ) (a : A) : ∑ b, tilt p u t a b = 1 := by
  simp only [tilt, mul_add, mul_one]
  simp_rw [mul_left_comm (p.prob a _) t]
  rw [Finset.sum_add_distrib, ← Finset.mul_sum, hu a, p.normalized a]
  ring

/-- The finite table has a uniform bound; there is no boundedness hypothesis. -/
theorem exists_bound (u : A → B → ℝ) : ∃ M : ℝ, 0 < M ∧ ∀ a b, |u a b| ≤ M := by
  refine ⟨1 + ∑ a, ∑ b, |u a b|, ?_, ?_⟩
  · positivity
  · intro a b
    have hb : |u a b| ≤ ∑ b, |u a b| :=
      Finset.single_le_sum (fun b _ => abs_nonneg (u a b)) (Finset.mem_univ b)
    have ha : (∑ b, |u a b|) ≤ ∑ a, ∑ b, |u a b| :=
      Finset.single_le_sum (fun a _ => Finset.sum_nonneg fun b _ => abs_nonneg (u a b))
        (Finset.mem_univ a)
    linarith

/-- A common two-sided positive neighborhood, explicit in the uniform bound. -/
theorem tilt_positive (p : PositiveKernel A B) {u : A → B → ℝ} {M t : ℝ}
    (hM : 0 < M) (hu : ∀ a b, |u a b| ≤ M) (ht : |t| < 1 / (2 * M)) :
    ∀ a b, 0 < tilt p u t a b := by
  intro a b
  have he : 0 < 1 / (2 * M) := by positivity
  have hm : (1 / (2 * M)) * M = 1 / 2 := by field_simp
  have htu : |t * u a b| ≤ 1 / 2 := by
    rw [abs_mul]
    calc |t| * |u a b| ≤ (1 / (2 * M)) * M :=
          mul_le_mul ht.le (hu a b) (abs_nonneg _) he.le
      _ = 1 / 2 := hm
  have hlow := neg_abs_le (t * u a b)
  exact mul_pos (p.positive a b) (by linarith)

theorem tilt_derivative (p : PositiveKernel A B) (u : A → B → ℝ) (a : A) (b : B)
    (t : ℝ) : HasDerivAt (fun s => tilt p u s a b) (p.prob a b * u a b) t := by
  simpa [tilt] using
    (((hasDerivAt_id t).mul_const (u a b)).const_add 1).const_mul (p.prob a b)

/-- The logarithmic derivative at the base law is the requested score. -/
theorem tilt_log_score (p : PositiveKernel A B) (u : A → B → ℝ) (a : A) (b : B) :
    HasDerivAt (fun t => Real.log (tilt p u t a b)) (u a b) 0 := by
  have h := (tilt_derivative p u a b 0).log (by
    simpa [tilt] using (p.positive a b).ne')
  convert h using 1
  simp [tilt, (p.positive a b).ne']

/-- Attainability by a normalized, locally positive linear probability path. -/
theorem isScore_of_mem_block (p : PositiveKernel A B) {u : A → B → ℝ}
    (hu : u ∈ block p) : IsScore p u := by
  obtain ⟨M, hM, hbound⟩ := exists_bound u
  refine ⟨tilt p u, tilt_zero p u, ?_, ?_, fun a b => tilt_derivative p u a b 0⟩
  · have hε : 0 < 1 / (2 * M) := by positivity
    filter_upwards [Metric.ball_mem_nhds (0 : ℝ) hε] with t ht
    apply tilt_positive p hM hbound
    simpa only [Metric.mem_ball, Real.dist_eq, sub_zero] using ht
  · exact Filter.Eventually.of_forall fun t a => tilt_normalized p hu t a

/-- Reverse inclusion for EVERY differentiable normalized kernel path. -/
theorem mem_block_of_isScore (p : PositiveKernel A B) {u : A → B → ℝ}
    (hu : IsScore p u) : u ∈ block p := by
  obtain ⟨q, _, _, hnorm, hderiv⟩ := hu
  intro a
  have hd : HasDerivAt (fun t => ∑ b, q t a b) (∑ b, p.prob a b * u a b) 0 :=
    HasDerivAt.fun_sum fun b _ => hderiv a b
  have hc : HasDerivAt (fun _ : ℝ => (1 : ℝ)) (∑ b, p.prob a b * u a b) 0 :=
    hd.congr_of_eventuallyEq (hnorm.mono fun t ht => (ht a).symm)
  exact hc.unique (hasDerivAt_const (0 : ℝ) (1 : ℝ))

theorem isScore_iff (p : PositiveKernel A B) (u : A → B → ℝ) :
    IsScore p u ↔ u ∈ block p :=
  ⟨mem_block_of_isScore p, isScore_of_mem_block p⟩

/-- Closure is a consequence of finite dimension, not a postulated score span. -/
theorem closed_score_span (p : PositiveKernel A B) :
    (Submodule.span ℝ {u | IsScore p u}).topologicalClosure = block p := by
  have he : {u | IsScore p u} = (block p : Set (A → B → ℝ)) := by
    ext u
    exact isScore_iff p u
  rw [he, Submodule.span_eq]
  exact (block p).closed_of_finiteDimensional.submodule_topologicalClosure_eq

section Families

variable {J Ω : Type*} [Fintype J] [Fintype Ω]

/-- Centered tables for the free factors, zero tables for the known factors. -/
def familyBlock (p : J → PositiveKernel A B) (free : Set J) :
    Submodule ℝ (J → A → B → ℝ) where
  carrier := {u | (∀ j, u j ∈ block (p j)) ∧ ∀ j, j ∉ free → u j = 0}
  zero_mem' := ⟨fun j => (block (p j)).zero_mem, by simp⟩
  add_mem' := by
    rintro u v ⟨hu, hku⟩ ⟨hv, hkv⟩
    exact ⟨fun j => (block (p j)).add_mem (hu j) (hv j),
      fun j hj => by simp [hku j hj, hkv j hj]⟩
  smul_mem' := by
    rintro c u ⟨hu, hku⟩
    exact ⟨fun j => (block (p j)).smul_mem c (hu j),
      fun j hj => by simp [hku j hj]⟩

/-- Actual simultaneous paths of all conditional tables. Known tables stay fixed.
One common neighborhood supplies positivity and normalization for every factor. -/
def IsFamilyScore (p : J → PositiveKernel A B) (free : Set J)
    (u : J → A → B → ℝ) : Prop :=
  ∃ q : ℝ → J → A → B → ℝ,
    (∀ j, q 0 j = (p j).prob) ∧
    (∀ᶠ t in 𝓝 (0 : ℝ), ∀ j a b, 0 < q t j a b) ∧
    (∀ᶠ t in 𝓝 (0 : ℝ), ∀ j a, ∑ b, q t j a b = 1) ∧
    (∀ᶠ t in 𝓝 (0 : ℝ), ∀ j, j ∉ free → q t j = (p j).prob) ∧
    ∀ j a b, HasDerivAt (fun t => q t j a b) ((p j).prob a b * u j a b) 0

theorem isFamilyScore_of_mem (p : J → PositiveKernel A B) (free : Set J)
    {u : J → A → B → ℝ} (hu : u ∈ familyBlock p free) : IsFamilyScore p free u := by
  refine ⟨fun t j => tilt (p j) (u j) t, fun j => tilt_zero (p j) (u j), ?_, ?_, ?_,
    fun j a b => tilt_derivative (p j) (u j) a b 0⟩
  · apply Filter.eventually_all.mpr
    intro j
    obtain ⟨M, hM, hbound⟩ := exists_bound (u j)
    have hε : 0 < 1 / (2 * M) := by positivity
    filter_upwards [Metric.ball_mem_nhds (0 : ℝ) hε] with t ht
    apply tilt_positive (p j) hM hbound
    simpa only [Metric.mem_ball, Real.dist_eq, sub_zero] using ht
  · exact Filter.Eventually.of_forall fun t j a => tilt_normalized (p j) (hu.1 j) t a
  · refine Filter.Eventually.of_forall fun t j hj => ?_
    funext a b
    simp [tilt, hu.2 j hj]

theorem mem_familyBlock_of_isFamilyScore (p : J → PositiveKernel A B) (free : Set J)
    {u : J → A → B → ℝ} (hu : IsFamilyScore p free u) : u ∈ familyBlock p free := by
  obtain ⟨q, hzero, hpos, hnorm, hknown, hd⟩ := hu
  constructor
  · intro j
    exact mem_block_of_isScore (p j) ⟨fun t => q t j, hzero j,
      hpos.mono (fun t ht => ht j), hnorm.mono (fun t ht => ht j), hd j⟩
  · intro j hj
    funext a b
    have hc : HasDerivAt (fun _ : ℝ => (p j).prob a b)
        ((p j).prob a b * u j a b) 0 :=
      (hd j a b).congr_of_eventuallyEq (hknown.mono fun t ht => by
        change (p j).prob a b = q t j a b
        rw [ht j hj])
    have he := hc.unique (hasDerivAt_const (0 : ℝ) ((p j).prob a b))
    exact (mul_eq_zero.mp he).resolve_left ((p j).positive a b).ne'

/-- The score of a product factorization reads each table only at its own coordinates. -/
def jointScoreMap (parents : J → Ω → A) (value : J → Ω → B) :
    (J → A → B → ℝ) →ₗ[ℝ] (Ω → ℝ) where
  toFun u := fun ω => ∑ j, u j (parents j ω) (value j ω)
  map_add' := by intro u v; funext ω; simp [Finset.sum_add_distrib]
  map_smul' := by intro c u; funext ω; simp [Finset.mul_sum]

/-- Log differentiation of the product; no joint normalization is assumed here. -/
theorem product_log_score (p : J → PositiveKernel A B)
    (parents : J → Ω → A) (value : J → Ω → B)
    {u : J → A → B → ℝ} {q : ℝ → J → A → B → ℝ}
    (hzero : ∀ j, q 0 j = (p j).prob)
    (hpos : ∀ᶠ t in 𝓝 (0 : ℝ), ∀ j a b, 0 < q t j a b)
    (hd : ∀ j a b, HasDerivAt (fun t => q t j a b) ((p j).prob a b * u j a b) 0)
    (ω : Ω) :
    HasDerivAt (fun t => Real.log (∏ j, q t j (parents j ω) (value j ω)))
      (jointScoreMap parents value u ω) 0 := by
  have hlog : ∀ j, HasDerivAt (fun t => Real.log (q t j (parents j ω) (value j ω)))
      (u j (parents j ω) (value j ω)) 0 := by
    intro j
    have h := (hd j (parents j ω) (value j ω)).log (by
      rw [hzero j]; exact ((p j).positive _ _).ne')
    simpa [hzero j, ((p j).positive (parents j ω) (value j ω)).ne'] using h
  have hsum := HasDerivAt.fun_sum (u := Finset.univ) (fun j _ => hlog j)
  apply hsum.congr_of_eventuallyEq
  filter_upwards [hpos] with t ht
  exact Real.log_prod fun j _ => (ht j (parents j ω) (value j ω)).ne'

/-- Scores from all differentiable table-family paths, not just the constructed tilts. -/
def jointScores (p : J → PositiveKernel A B) (free : Set J)
    (parents : J → Ω → A) (value : J → Ω → B) : Set (Ω → ℝ) :=
  {s | ∃ u, IsFamilyScore p free u ∧ jointScoreMap parents value u = s}

theorem jointScores_eq (p : J → PositiveKernel A B) (free : Set J)
    (parents : J → Ω → A) (value : J → Ω → B) :
    jointScores p free parents value =
      ((familyBlock p free).map (jointScoreMap parents value) : Set (Ω → ℝ)) := by
  ext s
  constructor
  · rintro ⟨u, hu, he⟩
    exact ⟨u, mem_familyBlock_of_isFamilyScore p free hu, he⟩
  · rintro ⟨u, hu, he⟩
    exact ⟨u, isFamilyScore_of_mem p free hu, he⟩

/-- Finite-dimensional closedness for the image of the entire table-family score set. -/
theorem closed_joint_score_span (p : J → PositiveKernel A B) (free : Set J)
    (parents : J → Ω → A) (value : J → Ω → B) :
    (Submodule.span ℝ (jointScores p free parents value)).topologicalClosure =
      (familyBlock p free).map (jointScoreMap parents value) := by
  rw [jointScores_eq, Submodule.span_eq]
  exact Submodule.closed_of_finiteDimensional _ |>.submodule_topologicalClosure_eq

end Families

/-- Append a child to a finite history, reading any declared parent map from it.
Iterating this operation in topological order constructs a normalized DAG law. -/
noncomputable def extendDensity {H : Type*} (w : H → ℝ) (parents : H → A)
    (q : A → B → ℝ) : H × B → ℝ := fun x => w x.1 * q (parents x.1) x.2

theorem extendDensity_normalized {H : Type*} [Fintype H]
    (w : H → ℝ) (parents : H → A) (q : A → B → ℝ)
    (hw : ∑ h, w h = 1) (hq : ∀ a, ∑ b, q a b = 1) :
    ∑ x, extendDensity w parents q x = 1 := by
  simp only [extendDensity, Fintype.sum_prod_type]
  simp_rw [← Finset.mul_sum, hq, mul_one]
  exact hw

theorem extendDensity_positive {H : Type*} (w : H → ℝ) (parents : H → A)
    (q : A → B → ℝ) (hw : ∀ h, 0 < w h) (hq : ∀ a b, 0 < q a b) :
    ∀ x, 0 < extendDensity w parents q x :=
  fun x => mul_pos (hw x.1) (hq (parents x.1) x.2)

/-- Tilting the appended conditional kernel is the corresponding joint tilt. -/
theorem extendDensity_tilt {H : Type*} (w : H → ℝ) (parents : H → A)
    (p : PositiveKernel A B) (u : A → B → ℝ) (t : ℝ) (x : H × B) :
    extendDensity w parents (tilt p u t) x =
      extendDensity w parents p.prob x * (1 + t * u (parents x.1) x.2) := by
  simp only [extendDensity, tilt]
  ring

/-- A concrete nonzero score shows that the table path contract is inhabited. -/
noncomputable def uniformBinary : PositiveKernel Unit (Fin 2) where
  prob := fun _ _ => 1 / 2
  positive := by intros; norm_num
  normalized := by intro a; simp [Fin.sum_univ_two]

def binaryContrast : Unit → Fin 2 → ℝ := fun _ b => if b = 0 then 1 else -1

theorem binaryContrast_isScore : IsScore uniformBinary binaryContrast := by
  apply isScore_of_mem_block
  intro a
  norm_num [uniformBinary, binaryContrast, Fin.sum_univ_two]

theorem binaryContrast_nonzero : binaryContrast () 0 ≠ 0 := by
  norm_num [binaryContrast]

/-- A two-sided positive *linear* tilt requires a bounded score. This explains
why discreteness alone cannot replace the finite-alphabet hypothesis. It is
not an obstruction to nonlinear regular submodels on infinite supports. -/
theorem bounded_of_positive_linear_tilt {X : Type*} (p u : X → ℝ)
    (hp : ∀ x, 0 < p x) {ε : ℝ} (hε : 0 < ε)
    (htilt : ∀ t : ℝ, |t| < ε → ∀ x, 0 < p x * (1 + t * u x)) :
    ∀ x, |u x| ≤ 2 / ε := by
  intro x
  have hhalf : |ε / 2| < ε := by rw [abs_of_pos (by positivity)]; linarith
  have hneg : |-(ε / 2)| < ε := by simpa only [abs_neg] using hhalf
  have hlo : 0 < 1 + (ε / 2) * u x := (mul_pos_iff_of_pos_left (hp x)).mp
    (htilt (ε / 2) hhalf x)
  have hhi : 0 < 1 + (-(ε / 2)) * u x := (mul_pos_iff_of_pos_left (hp x)).mp
    (htilt (-(ε / 2)) hneg x)
  rw [abs_le]
  constructor
  · have hlow : -u x ≤ 2 / ε := by
      apply (le_div_iff₀ hε).mpr
      nlinarith
    linarith
  · apply (le_div_iff₀ hε).mpr
    nlinarith

theorem unbounded_score_has_no_positive_linear_tilt {X : Type*} (p u : X → ℝ)
    (hp : ∀ x, 0 < p x) (hu : ∀ M : ℝ, ∃ x, M < |u x|) :
    ¬ ∃ ε : ℝ, 0 < ε ∧
      ∀ t : ℝ, |t| < ε → ∀ x, 0 < p x * (1 + t * u x) := by
  rintro ⟨ε, hε, ht⟩
  obtain ⟨x, hx⟩ := hu (2 / ε)
  exact (not_lt_of_ge (bounded_of_positive_linear_tilt p u hp hε ht x)) hx

#print axioms tilt_normalized
#print axioms exists_bound
#print axioms tilt_positive
#print axioms tilt_derivative
#print axioms tilt_log_score
#print axioms isScore_of_mem_block
#print axioms mem_block_of_isScore
#print axioms isScore_iff
#print axioms closed_score_span
#print axioms isFamilyScore_of_mem
#print axioms mem_familyBlock_of_isFamilyScore
#print axioms product_log_score
#print axioms jointScores_eq
#print axioms closed_joint_score_span
#print axioms extendDensity_normalized
#print axioms extendDensity_positive
#print axioms extendDensity_tilt
#print axioms binaryContrast_isScore
#print axioms binaryContrast_nonzero
#print axioms bounded_of_positive_linear_tilt
#print axioms unbounded_score_has_no_positive_linear_tilt

end AutoEIF.FiniteKernelTangent
