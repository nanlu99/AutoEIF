import AutoEIF.LiteralFixedReferenceSource

/-!
# Fixed-weight combinations of selected set-conditional means, and their
# source derivative

## The general functional

For a FIXED finite weight table `q : Fin n → ℝ` and an ARBITRARY finite family
of measurable sets `S : Fin n → Set Ω`, this file differentiates

  tau(mu) = sum_i q i * (integral over S i of I * g dmu)
                      / (integral over S i of I dmu)

along bounded affine paths, and identifies the rate with an explicit
representer built only from source-defined objects. The weights and the sets
are held fixed; only the argument measure inside each selected set integral
moves. There is no compiler candidate, no IR input, no candidate-correctness
assumption and no case dispatch anywhere below.

The family `S` is not required to be disjoint, to cover the space, to come
from a coordinate, or to be indexed by anything but a finite type. The
selector `I` is an arbitrary measurable function, the outcome `g` an arbitrary
measurable function, and `q` an arbitrary nonnegative table that need not be
normalized. Consequently the kernel serves every target of this shape, not one
reference family: taking `I = 1` gives an unselected fixed-weight combination,
taking `S` a partition gives a fixed-reference conditional mean, and taking `S`
the fibers of a discrete coordinate gives a fixed-reference population mean.
The specialization section below records only that last instance, because the
finite-classifier source calculus is stated in those terms.

## Why the proof is elementary

The functional is LINEAR in each selected mean and the index set is finite, so
along `dP_t = (1 + t*s) dP` every numerator and denominator is AFFINE in `t`.
The derivative is therefore ordinary scalar calculus on a finite sum of
ratios. No differentiation under an integral sign, no conditional-expectation
version, no lifted law, no common null set over path times and no dominated
convergence argument is used or needed.

This also keeps the hypotheses weak. Positivity of the selected denominator is
required ONLY at indices carrying positive weight, which is the ordinary weak
positivity of the source, and NOT a uniform lower bound on a selected overlap.
Selected denominators use Lean's totalized real division, so the static
statements remain true where that positivity fails, without thereby making an
undefined conditional mean statistically legitimate there.

## Scope

Weight normalization is needed only to identify the functional with the
finite-classifier source, never for the derivative. Bounded
mean-zero affine scores, an L1 selected outcome, and a bounded outcome for the
L2 representation are explicit hypotheses, not conveniences. Nothing here is a
statement about efficiency, tangent-space completeness, all-QMD transfer,
causal identification, continuous coordinates, change of measure between a
density and point masses, or the correctness of any generated certificate; no
downstream certificate is transferred by this file.
-/

open MeasureTheory
open scoped ENNReal BigOperators

namespace AutoEIF.SelectedReferenceGradient

open AutoEIF.CondExpPath
open AutoEIF.FiniteReferenceCells
open AutoEIF.FixedSelectedCoordinatePath
open AutoEIF.LiteralFixedReferenceSource

variable {Ω : Type*} [mΩ : MeasurableSpace Ω] {n : ℕ}

/-! ### The general kernel over an arbitrary finite family of sets -/

/-- Selected conditional mean on an arbitrary measurable set, with Lean's
zero-division convention (`x / 0 = 0`). For an event indicator `I` the denominator
is the selected mass of that set. -/
noncomputable def selectedSetMean (μ : Measure Ω) (S : Fin n → Set Ω)
    (I g : Ω → ℝ) (i : Fin n) : ℝ :=
  (∫ ω in S i, I ω * g ω ∂μ) / (∫ ω in S i, I ω ∂μ)

/-- A fixed-weight combination of selected set-conditional means. -/
noncomputable def weightedSelectedSetMean (q : Fin n → ℝ) (S : Fin n → Set Ω)
    (I g : Ω → ℝ) (μ : Measure Ω) : ℝ :=
  ∑ i, q i * selectedSetMean μ S I g i

/-- The representer. Each term is supported on one set of the family and
carries the fixed weight divided by that set's selected mass, the selector,
and the selected residual. No disjointness is used in its definition. -/
noncomputable def selectedSetGradient (P : Measure Ω) (q : Fin n → ℝ)
    (S : Fin n → Set Ω) (I g : Ω → ℝ) (ω : Ω) : ℝ :=
  ∑ i, (q i / (∫ ξ in S i, I ξ ∂P)) *
    (S i).indicator (fun x => I x * (g x - selectedSetMean P S I g i)) ω

/-! ### Two general reusable primitives

Neither mentions a reference table, a selector or a coordinate. They are
stated once here and used for every instance below. -/

/-- Scalar calculus: a finite sum of ratios whose WEIGHTS, numerators and
denominators are all affine in the parameter. Nonvanishing of a denominator is
required only at indices whose weight is not identically zero. This is pure
real analysis and involves no measure, selector or reference structure.

The fixed-weight statement is the corollary below, so there is one general
lemma with two legitimate uses rather than two parallel statements. -/
theorem hasDerivAt_sum_affine_weight_ratio (q e a b d c : Fin n → ℝ)
    (hd : ∀ i, (q i ≠ 0 ∨ e i ≠ 0) → d i ≠ 0) :
    HasDerivAt
      (fun t : ℝ => ∑ i, (q i + t * e i) * ((a i + t * b i) / (d i + t * c i)))
      (∑ i, ((e i * a i + q i * b i) * d i - q i * a i * c i) / (d i) ^ 2) 0 := by
  classical
  have hterm : ∀ i ∈ Finset.univ,
      HasDerivAt
        (fun t : ℝ => (q i + t * e i) * ((a i + t * b i) / (d i + t * c i)))
        (((e i * a i + q i * b i) * d i - q i * a i * c i) / (d i) ^ 2) 0 := by
    intro i _
    by_cases hz : q i ≠ 0 ∨ e i ≠ 0
    · have hdi : d i ≠ 0 := hd i hz
      have hw : HasDerivAt (fun t : ℝ => q i + t * e i) (e i) 0 := by
        simpa using ((hasDerivAt_id (0 : ℝ)).mul_const (e i)).const_add (q i)
      have hnum : HasDerivAt (fun t : ℝ => a i + t * b i) (b i) 0 := by
        simpa using ((hasDerivAt_id (0 : ℝ)).mul_const (b i)).const_add (a i)
      have hden : HasDerivAt (fun t : ℝ => d i + t * c i) (c i) 0 := by
        simpa using ((hasDerivAt_id (0 : ℝ)).mul_const (c i)).const_add (d i)
      have hne : (d i + (0 : ℝ) * c i) ≠ 0 := by simpa using hdi
      have hr := hw.mul (hnum.div hden hne)
      have hval :
          ((e i * a i + q i * b i) * d i - q i * a i * c i) / (d i) ^ 2 =
            e i * ((a i + (0 : ℝ) * b i) / (d i + (0 : ℝ) * c i)) +
              (q i + (0 : ℝ) * e i) *
                ((b i * (d i + (0 : ℝ) * c i) -
                    (a i + (0 : ℝ) * b i) * c i) /
                  (d i + (0 : ℝ) * c i) ^ 2) := by
        rw [zero_mul, zero_mul, zero_mul, add_zero, add_zero, add_zero]
        field_simp
        try ring
      rw [hval]
      exact hr
    · push_neg at hz
      obtain ⟨hq0, he0⟩ := hz
      rw [hq0, he0]
      simpa using (hasDerivAt_const (0 : ℝ) (0 : ℝ))
  have hsum := HasDerivAt.sum hterm
  have hfun :
      (∑ i : Fin n, fun t : ℝ =>
          (q i + t * e i) * ((a i + t * b i) / (d i + t * c i))) =
        fun t : ℝ => ∑ i, (q i + t * e i) * ((a i + t * b i) / (d i + t * c i)) := by
    funext t
    first
      | simp only [Finset.sum_apply]
      | simp
      | rfl
  rw [hfun] at hsum
  exact hsum

/-- The fixed-weight case, as a corollary of the affine-weight lemma. -/
theorem hasDerivAt_sum_affine_ratio (q a b d c : Fin n → ℝ)
    (hq : ∀ i, 0 ≤ q i) (hd : ∀ i, 0 < q i → d i ≠ 0) :
    HasDerivAt (fun t : ℝ => ∑ i, q i * ((a i + t * b i) / (d i + t * c i)))
      (∑ i, q i * ((b i * d i - a i * c i) / (d i) ^ 2)) 0 := by
  classical
  have hd' : ∀ i, (q i ≠ 0 ∨ (0 : ℝ) ≠ 0) → d i ≠ 0 := by
    intro i h
    rcases h with h | h
    · exact hd i (lt_of_le_of_ne (hq i) (Ne.symm h))
    · exact absurd rfl h
  have hmain := hasDerivAt_sum_affine_weight_ratio q (fun _ => (0 : ℝ)) a b d c hd'
  have hfun :
      (fun t : ℝ => ∑ i, (q i + t * (0 : ℝ)) * ((a i + t * b i) / (d i + t * c i))) =
        fun t : ℝ => ∑ i, q i * ((a i + t * b i) / (d i + t * c i)) := by
    funext t
    simp
  have hval :
      (∑ i, (((0 : ℝ) * a i + q i * b i) * d i - q i * a i * c i) / (d i) ^ 2) =
        ∑ i, q i * ((b i * d i - a i * c i) / (d i) ^ 2) := by
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [zero_mul, zero_add]
    ring
  rw [hfun, hval] at hmain
  exact hmain

/-- Every set integral along a bounded affine path is affine in the path time.
Stated for an arbitrary integrand, so the numerator and the denominator of a
selected mean are both instances. -/
theorem setIntegral_affinePath_eq_add (P : Measure Ω) {s : Ω → ℝ} {M : ℝ}
    (hM : 0 < M) (hs : Measurable s) (hsb : ∀ ω, |s ω| ≤ M)
    {t : ℝ} (ht : |t| < 1 / M) {S : Set Ω} (hS : MeasurableSet S)
    {f : Ω → ℝ} (hf : Integrable f P)
    (hfs : Integrable (fun ω => f ω * s ω) P) :
    (∫ ω in S, f ω ∂(affinePath P s t)) =
      (∫ ω in S, f ω ∂P) + t * ∫ ω in S, f ω * s ω ∂P := by
  have hdpos : ∀ ω, 0 ≤ 1 + t * s ω := fun ω =>
    (affine_density_pos hM hsb ht ω).le
  rw [setIntegral_affinePath P s t hs hdpos hS f]
  have he : (fun ω => (1 + t * s ω) * f ω) =
      fun ω => f ω + t * (f ω * s ω) := by
    funext ω; ring
  rw [he, integral_add hf.integrableOn ((hfs.const_mul t).integrableOn),
    integral_const_mul]

/-- The representer paired with an arbitrary bounded weight. This is the one
computational lemma of the file; centering and the path rate are both
instances of it, and neither is proved separately. -/
theorem integral_selectedSetGradient_mul (P : Measure Ω) {q : Fin n → ℝ}
    (hq : ∀ i, 0 ≤ q i) {S : Fin n → Set Ω} (hS : ∀ i, MeasurableSet (S i))
    {I g w : Ω → ℝ}
    (hIgw : Integrable (fun ω => I ω * g ω * w ω) P)
    (hIw : Integrable (fun ω => I ω * w ω) P)
    (hpos : ∀ i, 0 < q i → (∫ ω in S i, I ω ∂P) ≠ 0) :
    (∫ ω, selectedSetGradient P q S I g ω * w ω ∂P) =
      ∑ i, q i *
        (((∫ ω in S i, I ω * g ω * w ω ∂P) * (∫ ω in S i, I ω ∂P) -
            (∫ ω in S i, I ω * g ω ∂P) * (∫ ω in S i, I ω * w ω ∂P)) /
          (∫ ω in S i, I ω ∂P) ^ 2) := by
  classical
  have hpt : ∀ ω, selectedSetGradient P q S I g ω * w ω =
      ∑ i, (q i / (∫ ξ in S i, I ξ ∂P)) *
        (S i).indicator
          (fun x => I x * (g x - selectedSetMean P S I g i) * w x) ω := by
    intro ω
    unfold selectedSetGradient
    rw [Finset.sum_mul]
    refine Finset.sum_congr rfl fun i _ => ?_
    by_cases hmem : ω ∈ S i
    · rw [Set.indicator_of_mem hmem, Set.indicator_of_mem hmem, mul_assoc]
    · rw [Set.indicator_of_notMem hmem, Set.indicator_of_notMem hmem]
      simp
  have hint : ∀ i : Fin n, Integrable
      (fun ω => (q i / (∫ ξ in S i, I ξ ∂P)) *
        (S i).indicator
          (fun x => I x * (g x - selectedSetMean P S I g i) * w x) ω) P := by
    intro i
    refine Integrable.const_mul ?_ _
    refine Integrable.indicator ?_ (hS i)
    have he : (fun x => I x * (g x - selectedSetMean P S I g i) * w x) =
        fun x => I x * g x * w x - selectedSetMean P S I g i * (I x * w x) := by
      funext x; ring
    rw [he]
    exact hIgw.sub (hIw.const_mul _)
  rw [integral_congr_ae (Filter.Eventually.of_forall hpt),
    integral_finset_sum Finset.univ (fun i _ => hint i)]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [integral_const_mul, integral_indicator (hS i)]
  have hsplit : (∫ ω in S i, I ω * (g ω - selectedSetMean P S I g i) * w ω ∂P) =
      (∫ ω in S i, I ω * g ω * w ω ∂P) -
        selectedSetMean P S I g i * (∫ ω in S i, I ω * w ω ∂P) := by
    have he : (fun ω => I ω * (g ω - selectedSetMean P S I g i) * w ω) =
        fun ω => I ω * g ω * w ω - selectedSetMean P S I g i * (I ω * w ω) := by
      funext ω; ring
    rw [he, integral_sub hIgw.integrableOn ((hIw.const_mul _).integrableOn),
      integral_const_mul]
  rw [hsplit]
  by_cases hqi : q i = 0
  · rw [hqi]
    simp
  · have hqpos : 0 < q i := lt_of_le_of_ne (hq i) (Ne.symm hqi)
    have hDi : (∫ ω in S i, I ω ∂P) ≠ 0 := hpos i hqpos
    unfold selectedSetMean
    field_simp

/-- Centering of the representer under the baseline law. An instance of the
pairing lemma at the constant weight one; no score or path is involved. -/
theorem integral_selectedSetGradient_eq_zero (P : Measure Ω)
    [IsProbabilityMeasure P] {q : Fin n → ℝ} (hq : ∀ i, 0 ≤ q i)
    {S : Fin n → Set Ω} (hS : ∀ i, MeasurableSet (S i)) {I g : Ω → ℝ}
    (hI : Measurable I) (hIb : ∀ ω, 0 ≤ I ω ∧ I ω ≤ 1)
    (hIg : Integrable (fun ω => I ω * g ω) P)
    (hpos : ∀ i, 0 < q i → (∫ ω in S i, I ω ∂P) ≠ 0) :
    (∫ ω, selectedSetGradient P q S I g ω ∂P) = 0 := by
  classical
  have hIi : Integrable I P := by
    refine integrable_of_bounded (μ := P)
      hI.stronglyMeasurable.aestronglyMeasurable (K := 1) ?_
    exact Filter.Eventually.of_forall fun ω => by
      rw [abs_of_nonneg (hIb ω).1]; exact (hIb ω).2
  have hIgw : Integrable (fun ω => I ω * g ω * (1 : ℝ)) P := by
    simpa only [mul_one] using hIg
  have hIw : Integrable (fun ω => I ω * (1 : ℝ)) P := by
    simpa only [mul_one] using hIi
  have hmain := integral_selectedSetGradient_mul P hq hS
    (w := fun _ => (1 : ℝ)) hIgw hIw hpos
  simp only [mul_one] at hmain
  -- After `mul_one` normalisation each numerator is literally `X * Y - X * Y`.
  rw [hmain]
  simp

/-- The complete derivative of the general fixed-weight selected functional
along a bounded affine path, with rate given by the representer paired with
the score. Only the selected set integrals move; the weights and the sets stay
fixed. Positivity is needed only at indices of positive weight. -/
theorem hasDerivAt_weightedSelectedSetMean (P : Measure Ω)
    [IsProbabilityMeasure P] {q : Fin n → ℝ} (hq : ∀ i, 0 ≤ q i)
    {S : Fin n → Set Ω} (hS : ∀ i, MeasurableSet (S i)) {I g s : Ω → ℝ}
    (hI : Measurable I) (hIb : ∀ ω, 0 ≤ I ω ∧ I ω ≤ 1)
    (hIg : Integrable (fun ω => I ω * g ω) P)
    (hpos : ∀ i, 0 < q i → (∫ ω in S i, I ω ∂P) ≠ 0)
    {M : ℝ} (hM : 0 < M) (hs : Measurable s) (hsb : ∀ ω, |s ω| ≤ M) :
    HasDerivAt (fun t => weightedSelectedSetMean q S I g (affinePath P s t))
      (∫ ω, selectedSetGradient P q S I g ω * s ω ∂P) 0 := by
  classical
  have hIi : Integrable I P := by
    refine integrable_of_bounded (μ := P)
      hI.stronglyMeasurable.aestronglyMeasurable (K := 1) ?_
    exact Filter.Eventually.of_forall fun ω => by
      rw [abs_of_nonneg (hIb ω).1]; exact (hIb ω).2
  have hsnorm : ∀ᵐ ω ∂P, ‖s ω‖ ≤ M := by
    simpa only [Real.norm_eq_abs] using Filter.Eventually.of_forall hsb
  have hIgs : Integrable (fun ω => I ω * g ω * s ω) P :=
    hIg.mul_bdd hs.stronglyMeasurable.aestronglyMeasurable hsnorm
  have hIs : Integrable (fun ω => I ω * s ω) P :=
    hIi.mul_bdd hs.stronglyMeasurable.aestronglyMeasurable hsnorm
  -- Rewrite the claimed rate through the single pairing lemma.
  rw [integral_selectedSetGradient_mul P hq hS hIgs hIs hpos]
  -- The path value is a finite weighted sum of affine ratios.
  have hpath : ∀ t : ℝ, |t| < 1 / M →
      weightedSelectedSetMean q S I g (affinePath P s t) =
        ∑ i, q i *
          (((∫ ω in S i, I ω * g ω ∂P) +
              t * (∫ ω in S i, I ω * g ω * s ω ∂P)) /
            ((∫ ω in S i, I ω ∂P) + t * (∫ ω in S i, I ω * s ω ∂P))) := by
    intro t ht
    unfold weightedSelectedSetMean selectedSetMean
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [setIntegral_affinePath_eq_add P hM hs hsb ht (hS i) hIg hIgs,
      setIntegral_affinePath_eq_add P hM hs hsb ht (hS i) hIi hIs]
  -- Differentiate it by the scalar primitive.
  have hmain := hasDerivAt_sum_affine_ratio q
    (fun i => ∫ ω in S i, I ω * g ω ∂P)
    (fun i => ∫ ω in S i, I ω * g ω * s ω ∂P)
    (fun i => ∫ ω in S i, I ω ∂P)
    (fun i => ∫ ω in S i, I ω * s ω ∂P) hq hpos
  refine hmain.congr_of_eventuallyEq ?_
  filter_upwards [Metric.ball_mem_nhds (0 : ℝ) (by positivity : 0 < 1 / M)] with t ht
  exact hpath t (by simpa [Real.dist_eq] using ht)

/-- Probability-path legality is a separate consequence of score mean zero,
reusing the fixed-weight path construction. -/
theorem weightedSelectedSetMean_legal_bridge (P : Measure Ω)
    [IsProbabilityMeasure P] {q : Fin n → ℝ} (hq : ∀ i, 0 ≤ q i)
    {S : Fin n → Set Ω} (hS : ∀ i, MeasurableSet (S i)) {I g s : Ω → ℝ}
    (hI : Measurable I) (hIb : ∀ ω, 0 ≤ I ω ∧ I ω ≤ 1)
    (hIg : Integrable (fun ω => I ω * g ω) P)
    (hpos : ∀ i, 0 < q i → (∫ ω in S i, I ω ∂P) ≠ 0)
    {M : ℝ} (hM : 0 < M) (hs : Measurable s) (hsb : ∀ ω, |s ω| ≤ M)
    (hsmean : ∫ ω, s ω ∂P = 0) :
    HasDerivAt (fun t => weightedSelectedSetMean q S I g (affinePath P s t))
        (∫ ω, selectedSetGradient P q S I g ω * s ω ∂P) 0 ∧
      ∀ t, |t| < 1 / M → IsProbabilityMeasure (affinePath P s t) := by
  refine ⟨hasDerivAt_weightedSelectedSetMean P hq hS hI hIb hIg hpos hM hs hsb, ?_⟩
  intro t ht
  exact AutoEIF.CondExpFixedWeight.fixed_weight_probability_path P hM hs hsb hsmean ht

/-- L2 regularity of the representer under a bounded outcome. A bounded
outcome is a restriction and is an explicit hypothesis. -/
theorem selectedSetGradient_memLp (P : Measure Ω) [IsProbabilityMeasure P]
    (q : Fin n → ℝ) {S : Fin n → Set Ω} (hS : ∀ i, MeasurableSet (S i))
    {I g : Ω → ℝ} (hI : Measurable I) (hIb : ∀ ω, 0 ≤ I ω ∧ I ω ≤ 1)
    (hg : Measurable g) {K : ℝ} (hgb : ∀ ω, |g ω| ≤ K) :
    MemLp (selectedSetGradient P q S I g) 2 P := by
  classical
  have hmeas : Measurable (selectedSetGradient P q S I g) := by
    unfold selectedSetGradient
    refine Finset.measurable_sum _ fun i _ => ?_
    exact (Measurable.indicator (hI.mul (hg.sub measurable_const)) (hS i)).const_mul _
  refine MemLp.of_bound hmeas.stronglyMeasurable.aestronglyMeasurable
    (∑ i, |q i / (∫ ξ in S i, I ξ ∂P)| * (K + |selectedSetMean P S I g i|)) ?_
  refine Filter.Eventually.of_forall fun ω => ?_
  rw [Real.norm_eq_abs]
  unfold selectedSetGradient
  refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun i _ => ?_)
  rw [abs_mul]
  refine mul_le_mul_of_nonneg_left ?_ (abs_nonneg _)
  by_cases hmem : ω ∈ S i
  · rw [Set.indicator_of_mem hmem, abs_mul]
    have hIabs : |I ω| ≤ 1 := by
      rw [abs_of_nonneg (hIb ω).1]; exact (hIb ω).2
    have hsub : |g ω - selectedSetMean P S I g i| ≤
        |g ω| + |selectedSetMean P S I g i| := by
      have h := abs_add_le (g ω) (-selectedSetMean P S I g i)
      rwa [← sub_eq_add_neg, abs_neg] at h
    calc |I ω| * |g ω - selectedSetMean P S I g i|
        ≤ 1 * |g ω - selectedSetMean P S I g i| :=
          mul_le_mul_of_nonneg_right hIabs (abs_nonneg _)
      _ = |g ω - selectedSetMean P S I g i| := one_mul _
      _ ≤ |g ω| + |selectedSetMean P S I g i| := hsub
      _ ≤ K + |selectedSetMean P S I g i| := by linarith [hgb ω]
  · rw [Set.indicator_of_notMem hmem, abs_zero]
    have hKnn : (0 : ℝ) ≤ K := le_trans (abs_nonneg (g ω)) (hgb ω)
    positivity

/-! ### Specialization to the fibers of a discrete coordinate

Only this section mentions a coordinate. It exists because the established
finite-classifier source calculus is stated in those terms; the kernel above
is independent of it. -/

/-- The fibers of a discrete coordinate at a listed level. -/
def coordinateFiber (level : Fin n → ℝ) (X : Ω → ℝ) (i : Fin n) : Set Ω :=
  X ⁻¹' {level i}

theorem measurableSet_coordinateFiber {level : Fin n → ℝ} {X : Ω → ℝ}
    (hX : Measurable X) (i : Fin n) :
    MeasurableSet (coordinateFiber level X i) :=
  hX (measurableSet_singleton (level i))

/-- The fixed-reference population mean: the general functional at coordinate
fibers. This is a definitional instance, not a new functional. -/
noncomputable def selectedReferenceMean (q level : Fin n → ℝ) (X I g : Ω → ℝ)
    (μ : Measure Ω) : ℝ :=
  weightedSelectedSetMean q (coordinateFiber level X) I g μ

/-- Its representer, likewise an instance of the general one. -/
noncomputable def selectedEventGradient (P : Measure Ω) (q level : Fin n → ℝ)
    (X I g : Ω → ℝ) : Ω → ℝ :=
  selectedSetGradient P q (coordinateFiber level X) I g

/-- On a listed fiber the representer reduces to the printed integrand: fixed
reference weight over selected fiber mass, times selector, times selected
residual. Injectivity of the levels is used HERE and nowhere in the kernel. -/
theorem selectedEventGradient_on_level (P : Measure Ω) (q : Fin n → ℝ)
    {level : Fin n → ℝ} (hlevel : Function.Injective level) (X I g : Ω → ℝ)
    (ω : Ω) (i : Fin n) (hi : X ω = level i) :
    selectedEventGradient P q level X I g ω =
      (q i / (∫ ξ in coordinateFiber level X i, I ξ ∂P)) *
        (I ω * (g ω - selectedSetMean P (coordinateFiber level X) I g i)) := by
  classical
  unfold selectedEventGradient selectedSetGradient
  rw [Finset.sum_eq_single i]
  · rw [Set.indicator_of_mem (show ω ∈ coordinateFiber level X i from hi)]
  · intro j _ hji
    have hj : ω ∉ coordinateFiber level X j := by
      intro hmem
      exact hji (hlevel ((show X ω = level j from hmem).symm.trans hi))
    rw [Set.indicator_of_notMem hj, mul_zero]
  · intro hnot
    exact (hnot (Finset.mem_univ i)).elim

/-- Off every listed level the representer vanishes: unlisted coordinate
values carry no fixed reference weight. -/
theorem selectedEventGradient_off_levels (P : Measure Ω) (q level : Fin n → ℝ)
    (X I g : Ω → ℝ) (ω : Ω) (hother : ∀ i, X ω ≠ level i) :
    selectedEventGradient P q level X I g ω = 0 := by
  classical
  unfold selectedEventGradient selectedSetGradient
  apply Finset.sum_eq_zero
  intro i _
  have hj : ω ∉ coordinateFiber level X i := fun hmem =>
    hother i (show X ω = level i from hmem)
  rw [Set.indicator_of_notMem hj, mul_zero]

/-- Identification with the fixed-coordinate selected mean against
the literal table. -/
theorem selectedReferenceMean_eq_coordinate (μ : Measure Ω) {q : Fin n → ℝ}
    (hq : ∀ i, 0 ≤ q i) (hsum : ∑ i, q i = 1) {level : Fin n → ℝ}
    (hlevel : Function.Injective level) (X I g : Ω → ℝ) :
    selectedReferenceMean q level X I g μ =
      coordinateSelectedMean (literalLaw q) (classifier level X) I g μ := by
  unfold selectedReferenceMean weightedSelectedSetMean selectedSetMean
    coordinateFiber
  exact (coordinateSelectedMean_literal_source μ hq hsum hlevel X I g).symm

/-- The literal nested-if reference table's full density-ratio source equals
the fixed-reference population mean. This chains the literal identity
with the proved cancellation of the moving marginal density. -/
theorem literalDensityRatioSource_eq_selectedReferenceMean (μ : Measure Ω)
    [IsProbabilityMeasure μ] {q : Fin n → ℝ} (hq : ∀ i, 0 ≤ q i)
    (hsum : ∑ i, q i = 1) {level : Fin n → ℝ}
    (hlevel : Function.Injective level) {X : Ω → ℝ} (hX : Measurable X)
    (hoverlap : ∀ i, 0 < q i → 0 < μ (X ⁻¹' {level i})) (I g : Ω → ℝ) :
    literalDensityRatioSource q level X I g μ =
      selectedReferenceMean q level X I g μ := by
  letI := literalLaw_probability hq hsum
  rw [literalDensityRatioSource_eq_classifier μ hq hlevel hX I g,
    densityRatioSelectedMean_eq_coordinate μ (literalLaw q)
      (classifier_measurable hlevel hX)
      ((overlap_iff μ hlevel hX q).mpr hoverlap) I g,
    selectedReferenceMean_eq_coordinate μ hq hsum hlevel X I g]

/-- The source derivative at coordinate fibers, as a direct instance. -/
theorem hasDerivAt_selectedReferenceMean (P : Measure Ω) [IsProbabilityMeasure P]
    {q level : Fin n → ℝ} (hq : ∀ i, 0 ≤ q i) {X I g s : Ω → ℝ}
    (hX : Measurable X) (hI : Measurable I) (hIb : ∀ ω, 0 ≤ I ω ∧ I ω ≤ 1)
    (hIg : Integrable (fun ω => I ω * g ω) P)
    (hpos : ∀ i, 0 < q i → (∫ ω in X ⁻¹' {level i}, I ω ∂P) ≠ 0)
    {M : ℝ} (hM : 0 < M) (hs : Measurable s) (hsb : ∀ ω, |s ω| ≤ M) :
    HasDerivAt (fun t => selectedReferenceMean q level X I g (affinePath P s t))
      (∫ ω, selectedEventGradient P q level X I g ω * s ω ∂P) 0 :=
  hasDerivAt_weightedSelectedSetMean P hq
    (fun i => measurableSet_coordinateFiber hX i) hI hIb hIg hpos hM hs hsb

/-- Centering at coordinate fibers, as a direct instance. -/
theorem integral_selectedEventGradient_eq_zero (P : Measure Ω)
    [IsProbabilityMeasure P] {q level : Fin n → ℝ} (hq : ∀ i, 0 ≤ q i)
    {X I g : Ω → ℝ} (hX : Measurable X) (hI : Measurable I)
    (hIb : ∀ ω, 0 ≤ I ω ∧ I ω ≤ 1)
    (hIg : Integrable (fun ω => I ω * g ω) P)
    (hpos : ∀ i, 0 < q i → (∫ ω in X ⁻¹' {level i}, I ω ∂P) ≠ 0) :
    (∫ ω, selectedEventGradient P q level X I g ω ∂P) = 0 :=
  integral_selectedSetGradient_eq_zero P hq
    (fun i => measurableSet_coordinateFiber hX i) hI hIb hIg hpos

#print axioms hasDerivAt_sum_affine_weight_ratio
#print axioms hasDerivAt_sum_affine_ratio
#print axioms setIntegral_affinePath_eq_add
#print axioms integral_selectedSetGradient_mul
#print axioms integral_selectedSetGradient_eq_zero
#print axioms hasDerivAt_weightedSelectedSetMean
#print axioms weightedSelectedSetMean_legal_bridge
#print axioms selectedSetGradient_memLp
#print axioms selectedEventGradient_on_level
#print axioms selectedEventGradient_off_levels
#print axioms selectedReferenceMean_eq_coordinate
#print axioms literalDensityRatioSource_eq_selectedReferenceMean
#print axioms hasDerivAt_selectedReferenceMean
#print axioms integral_selectedEventGradient_eq_zero

end AutoEIF.SelectedReferenceGradient
