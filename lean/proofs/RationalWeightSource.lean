import AutoEIF.SelectedReferenceGradient

/-!
# Finite combinations whose per-cell weight is a RATIONAL function of the path
# time, and their source derivative

## The functional

For a FIXED finite coefficient table `q : Fin n → ℝ`, two arbitrary finite
families of measurable sets

  `U : Fin n → Fin p → Set Ω`   (numerator cells)
  `V : Fin n → Fin r → Set Ω`   (denominator cells)

and two arbitrary families of integrands `h i j` and `e i k`, this file
differentiates

  `tau(mu) = sum_i q i * (prod_j int_{U i j} h i j dmu)
                       / (prod_k int_{V i k} e i k dmu)`

along bounded affine paths, and identifies the rate with an explicit
representer built only from source-defined objects. The coefficient table, the
two set families and the integrands are held fixed; only the argument measure
inside each cell integral moves.

There is no compiler candidate, no IR input, no candidate-correctness
assumption and no case dispatch anywhere below.

## Why THIS shape, and not a family of shapes

The fixed-weight kernel of `AutoEIF.SelectedReferenceGradient` differentiates
`sum_i q i * (int_{S i} f dmu) / (int_{S i} g dmu)`: ONE moving numerator over
ONE moving denominator per index. That is exactly the case `p = r = 1` of the
display above, and the two subsumption theorems at the end of this file prove
it, at the scalar level and at the representer level, rather than asserting it.

The shape above is the smallest closure of that kernel under the two
operations that actually occur in a weighted finite combination whose weight is
itself built from moving cell masses: MULTIPLYING finitely many moving cell
integrals, and DIVIDING by finitely many moving cell integrals. A weight of the
form `(moving mass) * (moving mass) / (moving mass) * (fixed factors)` times a
cell ratio `(moving numerator)/(moving denominator)` is a single instance: the
fixed factors go into `q i`, every moving factor that appears multiplied goes
into some `U i j`, and every moving factor that appears divided goes into some
`V i k`. Nothing is gained by also allowing a separate distinguished ratio
factor, because such a factor is literally one more numerator index and one
more denominator index. Nothing is gained by allowing nested ratios either,
because a finite tower of quotients of affine functions is a quotient of two
products of affine functions after clearing denominators — but the user has to
do that clearing; this file does not.

The index types are `Fin p` and `Fin r`, UNIFORM in the cell index `i`. A cell
that needs fewer factors pads with a set of full measure and the constant
integrand one, or more simply with a repeated factor and its compensating
denominator; this file does not provide that padding, and the uniformity is a
stated restriction.

## Why the proof stays elementary

The index sets are finite and each cell integral is AFFINE in the path time
along `dP_t = (1 + t*s) dP`, so every numerator and every denominator is a
finite PRODUCT of affine functions, hence a polynomial, and each summand is a
ratio of polynomials. The derivative is therefore ordinary scalar calculus on a
finite sum of ratios of products. No differentiation under an integral sign, no
conditional-expectation version, no lifted law, no common null set over path
times and no dominated convergence argument is used or needed. The affine
increment of each cell integral is supplied by that kernel's own
`setIntegral_affinePath_eq_add`, which is reused and not reproved.

This also keeps the hypotheses weak. Nonvanishing is required
  * only of the DENOMINATOR product, never of any numerator factor, and
  * only at indices carrying strictly positive coefficient `q i`.
That is the ordinary pointwise weak positivity of the source and NOT a uniform
lower bound on any overlap, density ratio or cell mass. Cell integrals use
Lean's totalized real division, so the static statements remain true where that
positivity fails, without thereby making an undefined cell ratio statistically
legitimate there.

## Centering

The raw representer is NOT centered unless `p = r`. Its baseline mean is
computed here exactly, and it is

  `int phi dP = ((p : ℝ) - (r : ℝ)) * tau(P)`.

This is not a defect of the representer: the functional is homogeneous of
degree `p - r` under scaling of the measure, so along the (illegal, non
mean-zero) path with constant score one the value genuinely moves at rate
`(p - r) * tau(P)`. The fixed-weight kernel has `p = r = 1` and is
therefore centered for free; the general case is not. The canonical
object is the explicitly recentred representer `rationalWeightGradientCentered`,
which subtracts that exact constant, is centered unconditionally, and
represents the same rate on every mean-zero score. Both are provided and both
facts are proved, by the SAME single pairing lemma
`integral_rationalWeightGradient_mul` instantiated at the constant weight one
and at the score; neither is proved separately.

## Scope — what is NOT established

Nothing here is a statement about efficiency, tangent-space completeness,
all-QMD transfer, causal identification, continuous coordinates (where every
cell of a nondegenerate family is null and the denominator positivity
hypothesis fails at EVERY index), change of measure between a density and point
masses, a moving inner integrand such as a conditional object that itself
depends on the argument law, or the correctness of any generated certificate.
No downstream certificate is transferred by this file. The L2
statement needs a uniformly bounded family of integrands, which is stronger
than square integrability and is an explicit hypothesis.
Normalization of `q` is never used. Probability-path legality is a separate
consequence of score mean zero and is stated separately.
-/

open MeasureTheory
open scoped ENNReal BigOperators

namespace AutoEIF.RationalWeightSource

open AutoEIF.CondExpPath
open AutoEIF.SelectedReferenceGradient

variable {Ω : Type*} [mΩ : MeasurableSpace Ω] {n p r : ℕ}

/-! ### Source-defined baseline quantities -/

/-- Baseline numerator product of one cell. -/
noncomputable def numProd (μ : Measure Ω) (U : Fin n → Fin p → Set Ω)
    (h : Fin n → Fin p → Ω → ℝ) (i : Fin n) : ℝ :=
  ∏ j, ∫ ω in U i j, h i j ω ∂μ

/-- Baseline denominator product of one cell. -/
noncomputable def denProd (μ : Measure Ω) (V : Fin n → Fin r → Set Ω)
    (e : Fin n → Fin r → Ω → ℝ) (i : Fin n) : ℝ :=
  ∏ k, ∫ ω in V i k, e i k ω ∂μ

/-- The numerator product with one factor deleted. This is the ordinary
product-rule cofactor; no factor is required to be nonzero, so it cannot be
replaced by a quotient. -/
noncomputable def numCofactor (μ : Measure Ω) (U : Fin n → Fin p → Set Ω)
    (h : Fin n → Fin p → Ω → ℝ) (i : Fin n) (j : Fin p) : ℝ :=
  ∏ j' ∈ Finset.univ.erase j, ∫ ω in U i j', h i j' ω ∂μ

/-- The denominator product with one factor deleted. -/
noncomputable def denCofactor (μ : Measure Ω) (V : Fin n → Fin r → Set Ω)
    (e : Fin n → Fin r → Ω → ℝ) (i : Fin n) (k : Fin r) : ℝ :=
  ∏ k' ∈ Finset.univ.erase k, ∫ ω in V i k', e i k' ω ∂μ

/-- The functional: a fixed-coefficient finite combination of cell values whose
per-cell weight-and-value is a product of moving cell integrals over a product
of moving cell integrals. -/
noncomputable def rationalWeightSource (q : Fin n → ℝ)
    (U : Fin n → Fin p → Set Ω) (V : Fin n → Fin r → Set Ω)
    (h : Fin n → Fin p → Ω → ℝ) (e : Fin n → Fin r → Ω → ℝ)
    (μ : Measure Ω) : ℝ :=
  ∑ i, q i * (numProd μ U h i / denProd μ V e i)

/-- The representer. Each cell contributes its coefficient divided by its
denominator product, times the numerator-side influence minus the cell value
times the denominator-side influence. Every term is supported on one cell of
one of the two families. No disjointness and no covering is used. -/
noncomputable def rationalWeightGradient (P : Measure Ω) (q : Fin n → ℝ)
    (U : Fin n → Fin p → Set Ω) (V : Fin n → Fin r → Set Ω)
    (h : Fin n → Fin p → Ω → ℝ) (e : Fin n → Fin r → Ω → ℝ) (ω : Ω) : ℝ :=
  ∑ i, (q i / denProd P V e i) *
    ((∑ j, numCofactor P U h i j * (U i j).indicator (h i j) ω) -
      (numProd P U h i / denProd P V e i) *
        (∑ k, denCofactor P V e i k * (V i k).indicator (e i k) ω))

/-- The recentred representer. The subtracted constant is the exact baseline
mean of the raw representer, computed below; it vanishes when `p = r`. -/
noncomputable def rationalWeightGradientCentered (P : Measure Ω) (q : Fin n → ℝ)
    (U : Fin n → Fin p → Set Ω) (V : Fin n → Fin r → Set Ω)
    (h : Fin n → Fin p → Ω → ℝ) (e : Fin n → Fin r → Ω → ℝ) (ω : Ω) : ℝ :=
  rationalWeightGradient P q U V h e ω -
    ((p : ℝ) - (r : ℝ)) * rationalWeightSource q U V h e P

/-! ### Three general reusable primitives

None of them mentions a coefficient table, a cell family, a selector or a
coordinate. They are stated once and used for every statement below. -/

/-- A finite product of affine functions, differentiated at zero. Pure real
analysis: no measure, no cell and no nonvanishing hypothesis whatsoever. -/
private theorem hasDerivAt_prod_affine {m : ℕ} (A B : Fin m → ℝ) :
    HasDerivAt (fun t : ℝ => ∏ j, (A j + t * B j))
      (∑ j, (∏ j' ∈ Finset.univ.erase j, A j') * B j) 0 := by
  classical
  have h1 : ∀ j ∈ (Finset.univ : Finset (Fin m)),
      HasDerivAt (fun t : ℝ => A j + t * B j) (B j) 0 := by
    intro j _
    simpa using ((hasDerivAt_id (0 : ℝ)).mul_const (B j)).const_add (A j)
  have h2 := HasDerivAt.fun_finset_prod h1
  simpa only [zero_mul, add_zero, smul_eq_mul] using h2

/-- **The scalar primitive.** A finite nonnegatively weighted sum of ratios
whose numerator and denominator are each a finite PRODUCT of affine functions
of the parameter. Nonvanishing is required only of the denominator product, and
only where the weight is strictly positive; no numerator factor is constrained.
This is pure real analysis and involves no measure, cell or selector. It
generalises the single-factor fixed-weight lemma, which is recovered below as a
corollary rather than restated as a second parallel statement. -/
theorem hasDerivAt_sum_affine_prod_ratio (q : Fin n → ℝ)
    (a b : Fin n → Fin p → ℝ) (c d : Fin n → Fin r → ℝ)
    (hq : ∀ i, 0 ≤ q i) (hd : ∀ i, 0 < q i → (∏ k, c i k) ≠ 0) :
    HasDerivAt
      (fun t : ℝ => ∑ i, q i *
        ((∏ j, (a i j + t * b i j)) / (∏ k, (c i k + t * d i k))))
      (∑ i, q i *
        (((∑ j, (∏ j' ∈ Finset.univ.erase j, a i j') * b i j) * (∏ k, c i k) -
            (∏ j, a i j) *
              (∑ k, (∏ k' ∈ Finset.univ.erase k, c i k') * d i k)) /
          (∏ k, c i k) ^ 2)) 0 := by
  classical
  have hterm : ∀ i ∈ (Finset.univ : Finset (Fin n)),
      HasDerivAt (fun t : ℝ => q i *
          ((∏ j, (a i j + t * b i j)) / (∏ k, (c i k + t * d i k))))
        (q i *
          (((∑ j, (∏ j' ∈ Finset.univ.erase j, a i j') * b i j) * (∏ k, c i k) -
              (∏ j, a i j) *
                (∑ k, (∏ k' ∈ Finset.univ.erase k, c i k') * d i k)) /
            (∏ k, c i k) ^ 2)) 0 := by
    intro i _
    by_cases hqi : q i = 0
    · rw [hqi]
      simpa using (hasDerivAt_const (0 : ℝ) (0 : ℝ))
    · have hqpos : 0 < q i := lt_of_le_of_ne (hq i) (Ne.symm hqi)
      have hDi : (∏ k, c i k) ≠ 0 := hd i hqpos
      have hne : (∏ k, (c i k + (0 : ℝ) * d i k)) ≠ 0 := by
        simpa only [zero_mul, add_zero] using hDi
      have hratio := (hasDerivAt_prod_affine (a i) (b i)).fun_div
        (hasDerivAt_prod_affine (c i) (d i)) hne
      simpa only [zero_mul, add_zero] using hratio.const_mul (q i)
  have hsum := HasDerivAt.fun_sum hterm
  exact hsum

/-- The single-factor fixed-weight scalar lemma, as a corollary of the
general one. One general lemma, used here for its own sake. -/
theorem hasDerivAt_sum_affine_ratio_of_prod (q a b d c : Fin n → ℝ)
    (hq : ∀ i, 0 ≤ q i) (hd : ∀ i, 0 < q i → d i ≠ 0) :
    HasDerivAt (fun t : ℝ => ∑ i, q i * ((a i + t * b i) / (d i + t * c i)))
      (∑ i, q i * ((b i * d i - a i * c i) / (d i) ^ 2)) 0 := by
  classical
  have herase : (Finset.univ.erase (0 : Fin 1)) = (∅ : Finset (Fin 1)) :=
    Finset.eq_empty_of_forall_notMem fun x hx =>
      (Finset.mem_erase.mp hx).1 (Fin.fin_one_eq_zero x)
  have hgen := hasDerivAt_sum_affine_prod_ratio (p := 1) (r := 1) q
    (fun i _ => a i) (fun i _ => b i) (fun i _ => d i) (fun i _ => c i) hq
    (fun i hi => by simpa only [Fin.prod_univ_one] using hd i hi)
  simpa only [Fin.prod_univ_one, Fin.sum_univ_one, herase, Finset.prod_empty,
    one_mul] using hgen

/-- Pointwise reshuffling of the representer paired with a weight into two
indicator combinations. Stated separately because the integral identity and the
integrability statement both use it. -/
private theorem rationalWeightGradient_mul_pointwise (P : Measure Ω)
    (q : Fin n → ℝ) (U : Fin n → Fin p → Set Ω) (V : Fin n → Fin r → Set Ω)
    (h : Fin n → Fin p → Ω → ℝ) (e : Fin n → Fin r → Ω → ℝ) (w : Ω → ℝ)
    (ω : Ω) :
    rationalWeightGradient P q U V h e ω * w ω =
      ∑ i, ((q i / denProd P V e i) *
            ((∑ j, numCofactor P U h i j * (U i j).indicator (h i j) ω) * w ω) -
          (q i / denProd P V e i) * (numProd P U h i / denProd P V e i) *
            ((∑ k, denCofactor P V e i k * (V i k).indicator (e i k) ω) *
              w ω)) := by
  classical
  simp only [rationalWeightGradient]
  rw [Finset.sum_mul]
  refine Finset.sum_congr rfl fun i _ => ?_
  ring

/-- Pointwise reshuffling of an arbitrary finite indicator combination paired
with a weight. -/
private theorem indicatorCombination_mul_pointwise {ι : Type*} [Fintype ι]
    (c : ι → ℝ) (T : ι → Set Ω) (f : ι → Ω → ℝ) (w : Ω → ℝ) (ω : Ω) :
    (∑ l, c l * (T l).indicator (f l) ω) * w ω =
      ∑ l, c l * (T l).indicator (fun x => f l x * w x) ω := by
  classical
  rw [Finset.sum_mul]
  refine Finset.sum_congr rfl fun l _ => ?_
  by_cases hmem : ω ∈ T l
  · rw [Set.indicator_of_mem hmem, Set.indicator_of_mem hmem, mul_assoc]
  · rw [Set.indicator_of_notMem hmem, Set.indicator_of_notMem hmem]
    simp

/-- **The measure primitive.** An arbitrary finite indicator combination,
integrated against an arbitrary weight. No coefficient table, no cell family,
no positivity and no path. -/
theorem integral_indicatorCombination_mul {ι : Type*} [Fintype ι]
    (P : Measure Ω) (c : ι → ℝ) (T : ι → Set Ω) (f : ι → Ω → ℝ) {w : Ω → ℝ}
    (hT : ∀ l, MeasurableSet (T l))
    (hfw : ∀ l, Integrable (fun ω => f l ω * w ω) P) :
    (∫ ω, (∑ l, c l * (T l).indicator (f l) ω) * w ω ∂P) =
      ∑ l, c l * ∫ ω in T l, f l ω * w ω ∂P := by
  classical
  rw [integral_congr_ae (Filter.Eventually.of_forall
      (indicatorCombination_mul_pointwise c T f w)),
    integral_finset_sum Finset.univ
      (fun l _ => ((hfw l).indicator (hT l)).const_mul (c l))]
  refine Finset.sum_congr rfl fun l _ => ?_
  rw [integral_const_mul, integral_indicator (hT l)]

/-- Integrability of the same indicator combination against the same weight. -/
theorem integrable_indicatorCombination_mul {ι : Type*} [Fintype ι]
    (P : Measure Ω) (c : ι → ℝ) (T : ι → Set Ω) (f : ι → Ω → ℝ) {w : Ω → ℝ}
    (hT : ∀ l, MeasurableSet (T l))
    (hfw : ∀ l, Integrable (fun ω => f l ω * w ω) P) :
    Integrable (fun ω => (∑ l, c l * (T l).indicator (f l) ω) * w ω) P := by
  classical
  rw [integrable_congr (Filter.Eventually.of_forall
    (indicatorCombination_mul_pointwise c T f w))]
  exact integrable_finset_sum Finset.univ
    (fun l _ => ((hfw l).indicator (hT l)).const_mul (c l))

/-! ### The single pairing lemma, and its uses -/

/-- Integrability of the representer paired with an arbitrary weight. -/
theorem integrable_rationalWeightGradient_mul (P : Measure Ω) (q : Fin n → ℝ)
    {U : Fin n → Fin p → Set Ω} {V : Fin n → Fin r → Set Ω}
    (hU : ∀ i j, MeasurableSet (U i j)) (hV : ∀ i k, MeasurableSet (V i k))
    {h : Fin n → Fin p → Ω → ℝ} {e : Fin n → Fin r → Ω → ℝ} {w : Ω → ℝ}
    (hhw : ∀ i j, Integrable (fun ω => h i j ω * w ω) P)
    (hew : ∀ i k, Integrable (fun ω => e i k ω * w ω) P) :
    Integrable (fun ω => rationalWeightGradient P q U V h e ω * w ω) P := by
  classical
  rw [integrable_congr (Filter.Eventually.of_forall
    (rationalWeightGradient_mul_pointwise P q U V h e w))]
  refine integrable_finset_sum Finset.univ fun i _ => ?_
  exact ((integrable_indicatorCombination_mul P (numCofactor P U h i) (U i)
        (h i) (fun j => hU i j)
        (fun j => hhw i j)).const_mul (q i / denProd P V e i)).sub
    ((integrable_indicatorCombination_mul P (denCofactor P V e i) (V i) (e i)
        (fun k => hV i k) (fun k => hew i k)).const_mul
      ((q i / denProd P V e i) * (numProd P U h i / denProd P V e i)))

/-- **The one computational lemma of the file.** The representer paired with an
arbitrary weight. Centering and the path rate are both instances of it, and
neither is proved separately. Positivity of the denominator product is used
only at indices of strictly positive coefficient. -/
theorem integral_rationalWeightGradient_mul (P : Measure Ω) {q : Fin n → ℝ}
    (hq : ∀ i, 0 ≤ q i)
    {U : Fin n → Fin p → Set Ω} {V : Fin n → Fin r → Set Ω}
    (hU : ∀ i j, MeasurableSet (U i j)) (hV : ∀ i k, MeasurableSet (V i k))
    {h : Fin n → Fin p → Ω → ℝ} {e : Fin n → Fin r → Ω → ℝ} {w : Ω → ℝ}
    (hhw : ∀ i j, Integrable (fun ω => h i j ω * w ω) P)
    (hew : ∀ i k, Integrable (fun ω => e i k ω * w ω) P)
    (hpos : ∀ i, 0 < q i → denProd P V e i ≠ 0) :
    (∫ ω, rationalWeightGradient P q U V h e ω * w ω ∂P) =
      ∑ i, q i *
        (((∑ j, numCofactor P U h i j * ∫ ω in U i j, h i j ω * w ω ∂P) *
              denProd P V e i -
            numProd P U h i *
              (∑ k, denCofactor P V e i k * ∫ ω in V i k, e i k ω * w ω ∂P)) /
          denProd P V e i ^ 2) := by
  classical
  have hNi : ∀ i : Fin n, Integrable
      (fun ω => (∑ j, numCofactor P U h i j * (U i j).indicator (h i j) ω) *
        w ω) P := fun i =>
    integrable_indicatorCombination_mul P (numCofactor P U h i) (U i) (h i)
      (fun j => hU i j) (fun j => hhw i j)
  have hDi : ∀ i : Fin n, Integrable
      (fun ω => (∑ k, denCofactor P V e i k * (V i k).indicator (e i k) ω) *
        w ω) P := fun i =>
    integrable_indicatorCombination_mul P (denCofactor P V e i) (V i) (e i)
      (fun k => hV i k) (fun k => hew i k)
  have hN' : ∀ i : Fin n, Integrable
      (fun ω => (q i / denProd P V e i) *
        ((∑ j, numCofactor P U h i j * (U i j).indicator (h i j) ω) * w ω)) P :=
    fun i => (hNi i).const_mul (q i / denProd P V e i)
  have hD' : ∀ i : Fin n, Integrable
      (fun ω => (q i / denProd P V e i) *
          (numProd P U h i / denProd P V e i) *
        ((∑ k, denCofactor P V e i k * (V i k).indicator (e i k) ω) * w ω)) P :=
    fun i => (hDi i).const_mul
      ((q i / denProd P V e i) * (numProd P U h i / denProd P V e i))
  rw [integral_congr_ae (Filter.Eventually.of_forall
      (rationalWeightGradient_mul_pointwise P q U V h e w))]
  -- Integrability infers subtraction of functions; normalize its application
  -- before matching the pointwise summand in the integral.
  have hsum := integral_finset_sum Finset.univ (fun i _ => (hN' i).sub (hD' i))
  simp only [Pi.sub_apply] at hsum
  rw [hsum]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [integral_sub (hN' i) (hD' i),
    integral_const_mul, integral_const_mul,
    integral_indicatorCombination_mul P (numCofactor P U h i) (U i) (h i)
      (fun j => hU i j) (fun j => hhw i j),
    integral_indicatorCombination_mul P (denCofactor P V e i) (V i) (e i)
      (fun k => hV i k) (fun k => hew i k)]
  by_cases hqi : q i = 0
  · rw [hqi]
    simp
  · have hqpos : 0 < q i := lt_of_le_of_ne (hq i) (Ne.symm hqi)
    have hD : denProd P V e i ≠ 0 := hpos i hqpos
    first
      | (field_simp; ring)
      | (field_simp; ring_nf)
      | field_simp

/-- **The exact baseline mean of the raw representer.** An instance of the
pairing lemma at the constant weight one; no score and no path is involved.
The constant is `p - r` times the functional, which is zero exactly when the
numerator and denominator products have the same number of moving factors.
This is where the only asymmetry with the single-factor kernel
lives; it is computed. -/
theorem integral_rationalWeightGradient (P : Measure Ω) {q : Fin n → ℝ}
    (hq : ∀ i, 0 ≤ q i)
    {U : Fin n → Fin p → Set Ω} {V : Fin n → Fin r → Set Ω}
    (hU : ∀ i j, MeasurableSet (U i j)) (hV : ∀ i k, MeasurableSet (V i k))
    {h : Fin n → Fin p → Ω → ℝ} {e : Fin n → Fin r → Ω → ℝ}
    (hh : ∀ i j, Integrable (h i j) P) (he : ∀ i k, Integrable (e i k) P)
    (hpos : ∀ i, 0 < q i → denProd P V e i ≠ 0) :
    (∫ ω, rationalWeightGradient P q U V h e ω ∂P) =
      ((p : ℝ) - (r : ℝ)) * rationalWeightSource q U V h e P := by
  classical
  have hmain := integral_rationalWeightGradient_mul P hq hU hV
    (w := fun _ => (1 : ℝ))
    (fun i j => by simpa only [mul_one] using hh i j)
    (fun i k => by simpa only [mul_one] using he i k) hpos
  simp only [mul_one] at hmain
  have hnumsum : ∀ i : Fin n,
      (∑ j, numCofactor P U h i j * ∫ ω in U i j, h i j ω ∂P) =
        (p : ℝ) * numProd P U h i := by
    intro i
    have hstep : ∀ j : Fin p,
        numCofactor P U h i j * (∫ ω in U i j, h i j ω ∂P) = numProd P U h i := by
      intro j
      simpa only [numCofactor, numProd] using
        Finset.prod_erase_mul Finset.univ
          (fun j' => ∫ ω in U i j', h i j' ω ∂P) (Finset.mem_univ j)
    rw [Finset.sum_congr rfl fun j _ => hstep j, Finset.sum_const,
      Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  have hdensum : ∀ i : Fin n,
      (∑ k, denCofactor P V e i k * ∫ ω in V i k, e i k ω ∂P) =
        (r : ℝ) * denProd P V e i := by
    intro i
    have hstep : ∀ k : Fin r,
        denCofactor P V e i k * (∫ ω in V i k, e i k ω ∂P) = denProd P V e i := by
      intro k
      simpa only [denCofactor, denProd] using
        Finset.prod_erase_mul Finset.univ
          (fun k' => ∫ ω in V i k', e i k' ω ∂P) (Finset.mem_univ k)
    rw [Finset.sum_congr rfl fun k _ => hstep k, Finset.sum_const,
      Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  refine hmain.trans ?_
  simp only [rationalWeightSource]
  conv_rhs => rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [hnumsum i, hdensum i]
  by_cases hqi : q i = 0
  · rw [hqi]
    simp
  · have hqpos : 0 < q i := lt_of_le_of_ne (hq i) (Ne.symm hqi)
    have hD : denProd P V e i ≠ 0 := hpos i hqpos
    first
      | (field_simp; ring)
      | (field_simp; ring_nf)
      | field_simp

/-- Unconditional centering of the recentred representer. A direct consequence
of the exact mean above; the probability hypothesis is used only to integrate
the subtracted constant. -/
theorem integral_rationalWeightGradientCentered_eq_zero (P : Measure Ω)
    [IsProbabilityMeasure P] {q : Fin n → ℝ} (hq : ∀ i, 0 ≤ q i)
    {U : Fin n → Fin p → Set Ω} {V : Fin n → Fin r → Set Ω}
    (hU : ∀ i j, MeasurableSet (U i j)) (hV : ∀ i k, MeasurableSet (V i k))
    {h : Fin n → Fin p → Ω → ℝ} {e : Fin n → Fin r → Ω → ℝ}
    (hh : ∀ i j, Integrable (h i j) P) (he : ∀ i k, Integrable (e i k) P)
    (hpos : ∀ i, 0 < q i → denProd P V e i ≠ 0) :
    (∫ ω, rationalWeightGradientCentered P q U V h e ω ∂P) = 0 := by
  classical
  have hphi : Integrable (rationalWeightGradient P q U V h e) P := by
    have hraw := integrable_rationalWeightGradient_mul P q hU hV
      (w := fun _ => (1 : ℝ))
      (fun i j => by simpa only [mul_one] using hh i j)
      (fun i k => by simpa only [mul_one] using he i k)
    simpa only [mul_one] using hraw
  simp only [rationalWeightGradientCentered]
  rw [integral_sub hphi
      (integrable_const (((p : ℝ) - (r : ℝ)) * rationalWeightSource q U V h e P)),
    integral_rationalWeightGradient P hq hU hV hh he hpos, integral_const]
  simp

/-- **The derivative of the general functional** along a bounded affine path,
with rate given by the raw representer paired with the score. Only the cell
integrals move; the coefficients, the cell families and the integrands stay
fixed. Positivity is needed only at indices of strictly positive coefficient,
and no finiteness of `P` is needed. -/
theorem hasDerivAt_rationalWeightSource (P : Measure Ω) {q : Fin n → ℝ}
    (hq : ∀ i, 0 ≤ q i)
    {U : Fin n → Fin p → Set Ω} {V : Fin n → Fin r → Set Ω}
    (hU : ∀ i j, MeasurableSet (U i j)) (hV : ∀ i k, MeasurableSet (V i k))
    {h : Fin n → Fin p → Ω → ℝ} {e : Fin n → Fin r → Ω → ℝ} {s : Ω → ℝ}
    (hh : ∀ i j, Integrable (h i j) P) (he : ∀ i k, Integrable (e i k) P)
    (hpos : ∀ i, 0 < q i → denProd P V e i ≠ 0)
    {M : ℝ} (hM : 0 < M) (hs : Measurable s) (hsb : ∀ ω, |s ω| ≤ M) :
    HasDerivAt (fun t => rationalWeightSource q U V h e (affinePath P s t))
      (∫ ω, rationalWeightGradient P q U V h e ω * s ω ∂P) 0 := by
  classical
  have hsnorm : ∀ᵐ ω ∂P, ‖s ω‖ ≤ M := by
    simpa only [Real.norm_eq_abs] using Filter.Eventually.of_forall hsb
  have hhs : ∀ i j, Integrable (fun ω => h i j ω * s ω) P := fun i j =>
    (hh i j).mul_bdd hs.stronglyMeasurable.aestronglyMeasurable hsnorm
  have hes : ∀ i k, Integrable (fun ω => e i k ω * s ω) P := fun i k =>
    (he i k).mul_bdd hs.stronglyMeasurable.aestronglyMeasurable hsnorm
  rw [integral_rationalWeightGradient_mul P hq hU hV hhs hes hpos]
  simp only [numProd, denProd, numCofactor, denCofactor]
  have hpos' : ∀ i, 0 < q i → (∏ k, ∫ ω in V i k, e i k ω ∂P) ≠ 0 := by
    intro i hi
    simpa only [denProd] using hpos i hi
  have hpath : ∀ t : ℝ, |t| < 1 / M →
      rationalWeightSource q U V h e (affinePath P s t) =
        ∑ i, q i *
          ((∏ j, ((∫ ω in U i j, h i j ω ∂P) +
              t * ∫ ω in U i j, h i j ω * s ω ∂P)) /
            (∏ k, ((∫ ω in V i k, e i k ω ∂P) +
              t * ∫ ω in V i k, e i k ω * s ω ∂P))) := by
    intro t ht
    simp only [rationalWeightSource, numProd, denProd]
    refine Finset.sum_congr rfl fun i _ => ?_
    have hnum : (∏ j, ∫ ω in U i j, h i j ω ∂(affinePath P s t)) =
        ∏ j, ((∫ ω in U i j, h i j ω ∂P) +
          t * ∫ ω in U i j, h i j ω * s ω ∂P) :=
      Finset.prod_congr rfl fun j _ =>
        setIntegral_affinePath_eq_add P hM hs hsb ht (hU i j) (hh i j) (hhs i j)
    have hden : (∏ k, ∫ ω in V i k, e i k ω ∂(affinePath P s t)) =
        ∏ k, ((∫ ω in V i k, e i k ω ∂P) +
          t * ∫ ω in V i k, e i k ω * s ω ∂P) :=
      Finset.prod_congr rfl fun k _ =>
        setIntegral_affinePath_eq_add P hM hs hsb ht (hV i k) (he i k) (hes i k)
    rw [hnum, hden]
  have hmain := hasDerivAt_sum_affine_prod_ratio q
    (fun i j => ∫ ω in U i j, h i j ω ∂P)
    (fun i j => ∫ ω in U i j, h i j ω * s ω ∂P)
    (fun i k => ∫ ω in V i k, e i k ω ∂P)
    (fun i k => ∫ ω in V i k, e i k ω * s ω ∂P) hq hpos'
  refine hmain.congr_of_eventuallyEq ?_
  filter_upwards [Metric.ball_mem_nhds (0 : ℝ) (by positivity : 0 < 1 / M)]
    with t ht
  exact hpath t (by simpa [Real.dist_eq] using ht)

/-- The same derivative with the recentred representer. Mean zero of the score
is what makes the two representers interchangeable; it is NOT used for the
derivative identity itself. -/
theorem hasDerivAt_rationalWeightSource_centered (P : Measure Ω)
    [IsProbabilityMeasure P] {q : Fin n → ℝ} (hq : ∀ i, 0 ≤ q i)
    {U : Fin n → Fin p → Set Ω} {V : Fin n → Fin r → Set Ω}
    (hU : ∀ i j, MeasurableSet (U i j)) (hV : ∀ i k, MeasurableSet (V i k))
    {h : Fin n → Fin p → Ω → ℝ} {e : Fin n → Fin r → Ω → ℝ} {s : Ω → ℝ}
    (hh : ∀ i j, Integrable (h i j) P) (he : ∀ i k, Integrable (e i k) P)
    (hpos : ∀ i, 0 < q i → denProd P V e i ≠ 0)
    {M : ℝ} (hM : 0 < M) (hs : Measurable s) (hsb : ∀ ω, |s ω| ≤ M)
    (hsmean : ∫ ω, s ω ∂P = 0) :
    HasDerivAt (fun t => rationalWeightSource q U V h e (affinePath P s t))
      (∫ ω, rationalWeightGradientCentered P q U V h e ω * s ω ∂P) 0 := by
  classical
  have hsnorm : ∀ᵐ ω ∂P, ‖s ω‖ ≤ M := by
    simpa only [Real.norm_eq_abs] using Filter.Eventually.of_forall hsb
  have hsi : Integrable s P :=
    integrable_of_bounded (μ := P)
      hs.stronglyMeasurable.aestronglyMeasurable (K := M)
      (Filter.Eventually.of_forall hsb)
  have hhs : ∀ i j, Integrable (fun ω => h i j ω * s ω) P := fun i j =>
    (hh i j).mul_bdd hs.stronglyMeasurable.aestronglyMeasurable hsnorm
  have hes : ∀ i k, Integrable (fun ω => e i k ω * s ω) P := fun i k =>
    (he i k).mul_bdd hs.stronglyMeasurable.aestronglyMeasurable hsnorm
  have hphis : Integrable
      (fun ω => rationalWeightGradient P q U V h e ω * s ω) P :=
    integrable_rationalWeightGradient_mul P q hU hV hhs hes
  have hkey : (∫ ω, rationalWeightGradientCentered P q U V h e ω * s ω ∂P) =
      ∫ ω, rationalWeightGradient P q U V h e ω * s ω ∂P := by
    have hptw : ∀ ω, rationalWeightGradientCentered P q U V h e ω * s ω =
        rationalWeightGradient P q U V h e ω * s ω -
          (((p : ℝ) - (r : ℝ)) * rationalWeightSource q U V h e P) * s ω := by
      intro ω
      simp only [rationalWeightGradientCentered]
      ring
    rw [integral_congr_ae (Filter.Eventually.of_forall hptw),
      integral_sub hphis (hsi.const_mul
        (((p : ℝ) - (r : ℝ)) * rationalWeightSource q U V h e P)),
      integral_const_mul, hsmean, mul_zero, sub_zero]
  rw [hkey]
  exact hasDerivAt_rationalWeightSource P hq hU hV hh he hpos hM hs hsb

/-- Probability-path legality, centering and the rate in one statement.
Legality is a separate consequence of score mean zero and reuses the
fixed-weight path construction. -/
theorem rationalWeightSource_legal_bridge (P : Measure Ω)
    [IsProbabilityMeasure P] {q : Fin n → ℝ} (hq : ∀ i, 0 ≤ q i)
    {U : Fin n → Fin p → Set Ω} {V : Fin n → Fin r → Set Ω}
    (hU : ∀ i j, MeasurableSet (U i j)) (hV : ∀ i k, MeasurableSet (V i k))
    {h : Fin n → Fin p → Ω → ℝ} {e : Fin n → Fin r → Ω → ℝ} {s : Ω → ℝ}
    (hh : ∀ i j, Integrable (h i j) P) (he : ∀ i k, Integrable (e i k) P)
    (hpos : ∀ i, 0 < q i → denProd P V e i ≠ 0)
    {M : ℝ} (hM : 0 < M) (hs : Measurable s) (hsb : ∀ ω, |s ω| ≤ M)
    (hsmean : ∫ ω, s ω ∂P = 0) :
    HasDerivAt (fun t => rationalWeightSource q U V h e (affinePath P s t))
        (∫ ω, rationalWeightGradientCentered P q U V h e ω * s ω ∂P) 0 ∧
      (∫ ω, rationalWeightGradientCentered P q U V h e ω ∂P) = 0 ∧
      ∀ t, |t| < 1 / M → IsProbabilityMeasure (affinePath P s t) := by
  refine ⟨hasDerivAt_rationalWeightSource_centered P hq hU hV hh he hpos hM hs
      hsb hsmean,
    integral_rationalWeightGradientCentered_eq_zero P hq hU hV hh he hpos, ?_⟩
  intro t ht
  exact AutoEIF.CondExpFixedWeight.fixed_weight_probability_path P hM hs hsb
    hsmean ht

/-! ### L2 regularity

A uniformly bounded family of integrands is a restriction and is an explicit
hypothesis. -/

private theorem abs_indicator_le {K : ℝ} (hK : 0 ≤ K) (T : Set Ω) (f : Ω → ℝ)
    (hf : ∀ ω, |f ω| ≤ K) (ω : Ω) : |T.indicator f ω| ≤ K := by
  by_cases hmem : ω ∈ T
  · rw [Set.indicator_of_mem hmem]
    exact hf ω
  · rw [Set.indicator_of_notMem hmem, abs_zero]
    exact hK

/-- L2 membership of the raw representer under a uniformly bounded family of
integrands. The bound is explicit and is built only from baseline source
quantities. -/
theorem rationalWeightGradient_memLp (P : Measure Ω) [IsFiniteMeasure P]
    (q : Fin n → ℝ)
    {U : Fin n → Fin p → Set Ω} {V : Fin n → Fin r → Set Ω}
    (hU : ∀ i j, MeasurableSet (U i j)) (hV : ∀ i k, MeasurableSet (V i k))
    {h : Fin n → Fin p → Ω → ℝ} {e : Fin n → Fin r → Ω → ℝ}
    (hhm : ∀ i j, Measurable (h i j)) (hem : ∀ i k, Measurable (e i k))
    {K : ℝ} (hK : 0 ≤ K) (hhb : ∀ i j ω, |h i j ω| ≤ K)
    (heb : ∀ i k ω, |e i k ω| ≤ K) :
    MemLp (rationalWeightGradient P q U V h e) 2 P := by
  classical
  have hmeas : Measurable (rationalWeightGradient P q U V h e) := by
    change Measurable (fun ω => ∑ i, (q i / denProd P V e i) *
      ((∑ j, numCofactor P U h i j * (U i j).indicator (h i j) ω) -
        (numProd P U h i / denProd P V e i) *
          (∑ k, denCofactor P V e i k * (V i k).indicator (e i k) ω)))
    refine Finset.measurable_sum _ fun i _ => ?_
    have h1 : Measurable fun ω =>
        ∑ j, numCofactor P U h i j * (U i j).indicator (h i j) ω :=
      Finset.measurable_sum _ fun j _ =>
        ((hhm i j).indicator (hU i j)).const_mul (numCofactor P U h i j)
    have h2 : Measurable fun ω =>
        ∑ k, denCofactor P V e i k * (V i k).indicator (e i k) ω :=
      Finset.measurable_sum _ fun k _ =>
        ((hem i k).indicator (hV i k)).const_mul (denCofactor P V e i k)
    exact (h1.sub (h2.const_mul (numProd P U h i / denProd P V e i))).const_mul
      (q i / denProd P V e i)
  refine MemLp.of_bound hmeas.stronglyMeasurable.aestronglyMeasurable
    (∑ i, |q i / denProd P V e i| *
      ((∑ j, |numCofactor P U h i j| * K) +
        |numProd P U h i / denProd P V e i| *
          (∑ k, |denCofactor P V e i k| * K))) ?_
  refine Filter.Eventually.of_forall fun ω => ?_
  rw [Real.norm_eq_abs]
  simp only [rationalWeightGradient]
  refine (Finset.abs_sum_le_sum_abs _ _).trans
    (Finset.sum_le_sum fun i _ => ?_)
  rw [abs_mul]
  refine mul_le_mul_of_nonneg_left ?_ (abs_nonneg _)
  have hsplit :
      |(∑ j, numCofactor P U h i j * (U i j).indicator (h i j) ω) -
          (numProd P U h i / denProd P V e i) *
            (∑ k, denCofactor P V e i k * (V i k).indicator (e i k) ω)| ≤
        |∑ j, numCofactor P U h i j * (U i j).indicator (h i j) ω| +
          |(numProd P U h i / denProd P V e i) *
            (∑ k, denCofactor P V e i k * (V i k).indicator (e i k) ω)| := by
    have hab := abs_add_le (∑ j, numCofactor P U h i j *
        (U i j).indicator (h i j) ω)
      (-((numProd P U h i / denProd P V e i) *
        (∑ k, denCofactor P V e i k * (V i k).indicator (e i k) ω)))
    rwa [← sub_eq_add_neg, abs_neg] at hab
  refine hsplit.trans (add_le_add ?_ ?_)
  · refine (Finset.abs_sum_le_sum_abs _ _).trans
      (Finset.sum_le_sum fun j _ => ?_)
    rw [abs_mul]
    exact mul_le_mul_of_nonneg_left
      (abs_indicator_le hK (U i j) (h i j) (hhb i j) ω) (abs_nonneg _)
  · rw [abs_mul]
    refine mul_le_mul_of_nonneg_left ?_ (abs_nonneg _)
    refine (Finset.abs_sum_le_sum_abs _ _).trans
      (Finset.sum_le_sum fun k _ => ?_)
    rw [abs_mul]
    exact mul_le_mul_of_nonneg_left
      (abs_indicator_le hK (V i k) (e i k) (heb i k) ω) (abs_nonneg _)

/-! ### Subsumption of the single-factor kernel

The general primitive above specialises to the single-factor kernel of
`AutoEIF.SelectedReferenceGradient`. Nothing here is a new functional. -/

/-- The fixed-weight selected functional is the general functional at
one numerator factor and one denominator factor. -/
theorem rationalWeightSource_eq_weightedSelectedSetMean (μ : Measure Ω)
    (q : Fin n → ℝ) (S : Fin n → Set Ω) (I g : Ω → ℝ) :
    rationalWeightSource q (fun i (_ : Fin 1) => S i) (fun i (_ : Fin 1) => S i)
        (fun i (_ : Fin 1) => fun x => I x * g x) (fun i (_ : Fin 1) => I) μ =
      weightedSelectedSetMean q S I g μ := by
  simp only [rationalWeightSource, numProd, denProd, weightedSelectedSetMean,
    selectedSetMean, Fin.prod_univ_one]

/-- The fixed-weight representer is the general representer at one numerator factor
and one denominator factor. Both cofactors are empty products, and the general
"numerator influence minus value times denominator influence" collapses to the
selected residual. -/
theorem rationalWeightGradient_eq_selectedSetGradient (P : Measure Ω)
    (q : Fin n → ℝ) (S : Fin n → Set Ω) (I g : Ω → ℝ) (ω : Ω) :
    rationalWeightGradient P q (fun i (_ : Fin 1) => S i)
        (fun i (_ : Fin 1) => S i) (fun i (_ : Fin 1) => fun x => I x * g x)
        (fun i (_ : Fin 1) => I) ω =
      selectedSetGradient P q S I g ω := by
  classical
  have herase : (Finset.univ.erase (0 : Fin 1)) = (∅ : Finset (Fin 1)) :=
    Finset.eq_empty_of_forall_notMem fun x hx =>
      (Finset.mem_erase.mp hx).1 (Fin.fin_one_eq_zero x)
  simp only [rationalWeightGradient, selectedSetGradient, selectedSetMean,
    numProd, denProd, numCofactor, denCofactor, Fin.prod_univ_one,
    Fin.sum_univ_one, herase, Finset.prod_empty, one_mul]
  refine Finset.sum_congr rfl fun i _ => ?_
  by_cases hmem : ω ∈ S i
  · rw [Set.indicator_of_mem hmem, Set.indicator_of_mem hmem,
      Set.indicator_of_mem hmem]
    ring
  · rw [Set.indicator_of_notMem hmem, Set.indicator_of_notMem hmem,
      Set.indicator_of_notMem hmem]
    simp

/-- Convenience: per-cell nonvanishing implies nonvanishing of the denominator
product. Stated so that a caller with ordinary pointwise weak positivity of
each moving cell mass can discharge `hpos` without reasoning about products. -/
theorem denProd_ne_zero (P : Measure Ω) (V : Fin n → Fin r → Set Ω)
    (e : Fin n → Fin r → Ω → ℝ) (i : Fin n)
    (hk : ∀ k, (∫ ω in V i k, e i k ω ∂P) ≠ 0) : denProd P V e i ≠ 0 := by
  simp only [denProd]
  exact Finset.prod_ne_zero_iff.mpr fun k _ => hk k

#print axioms hasDerivAt_sum_affine_prod_ratio
#print axioms hasDerivAt_sum_affine_ratio_of_prod
#print axioms integral_indicatorCombination_mul
#print axioms integrable_indicatorCombination_mul
#print axioms integrable_rationalWeightGradient_mul
#print axioms integral_rationalWeightGradient_mul
#print axioms integral_rationalWeightGradient
#print axioms integral_rationalWeightGradientCentered_eq_zero
#print axioms hasDerivAt_rationalWeightSource
#print axioms hasDerivAt_rationalWeightSource_centered
#print axioms rationalWeightSource_legal_bridge
#print axioms rationalWeightGradient_memLp
#print axioms rationalWeightSource_eq_weightedSelectedSetMean
#print axioms rationalWeightGradient_eq_selectedSetGradient
#print axioms denProd_ne_zero

end AutoEIF.RationalWeightSource
