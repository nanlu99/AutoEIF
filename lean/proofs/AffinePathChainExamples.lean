/-
EXAMPLES FOR THE AFFINE-PATH CHAIN LIBRARY.

This text has no imports: it is appended to `AffinePathChain.lean` (which carries
the imports, the `AutoEIF.PsiDeriv` prelude and the library) and compiled together with it.
Each theorem is a concrete functional of the measure, evaluated at
`affinePath P s t`, with its derivative at `0` stated explicitly and proved only
by applying library lemmas:

  * `example_cellMean_sq`      a ratio of cell integrals, squared;
  * `example_sum_cellMeans`    a finite sum over cells of ratios;
  * `example_integral_mul_ratio` a product of an integral and a ratio;
  * `example_chain_product`    the same product of two integrals through the
                               chain rule `hasDerivAt_comp_integrals`;
  * `example_condCov`          `E_Q[XY] - ∑_z Q(Z=z) m_X^z(Q) m_Y^z(Q)` with the
                               derivative written as `∫ φ * s dP`.
-/
namespace AffChain.Examples

open MeasureTheory Filter Topology

/-- Pattern 1: the square of a ratio of cell integrals,
`Ψ(Q) = ((∫_S Y dQ) / Q(S))²`; `Ψ'(0) = 2 m ∫_S (Y - m) s dP / P(S)`, `m = E_P[Y | S]`. -/
theorem example_cellMean_sq {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω}
    [IsFiniteMeasure P] {s : Ω → ℝ} {M : ℝ} (hM : 0 < M) (hb : ∀ ω, |s ω| ≤ M)
    (hs : Measurable s) {S : Set Ω} (hS : MeasurableSet S) {Y : Ω → ℝ}
    (hY : Integrable Y P) (hS0 : P.real S ≠ 0) :
    HasDerivAt
      (fun t => ((∫ ω in S, Y ω ∂(AutoEIF.PsiDeriv.affinePath P s t))
        / (AutoEIF.PsiDeriv.affinePath P s t).real S) ^ 2)
      (2 * ((∫ ω in S, Y ω ∂P) / P.real S)
        * ((∫ ω in S, (Y ω - (∫ ω in S, Y ω ∂P) / P.real S) * s ω ∂P)
          / P.real S)) 0 := by
  have h := (hasDerivAt_cellMean_affinePath hM hb hs hS hY hS0).fun_pow 2
  simp only [AutoEIF.PsiDeriv.affinePath_zero] at h
  convert h using 1
  norm_num

/-- Pattern 2: a finite sum over cells of ratios,
`Ψ(Q) = ∑_z (∫_{S z} Y dQ) / Q(S z)`. -/
theorem example_sum_cellMeans {Ω κ : Type*} [MeasurableSpace Ω] [Fintype κ]
    {P : Measure Ω} [IsFiniteMeasure P] {s : Ω → ℝ} {M : ℝ} (hM : 0 < M)
    (hb : ∀ ω, |s ω| ≤ M) (hs : Measurable s) {S : κ → Set Ω}
    (hS : ∀ z, MeasurableSet (S z)) {Y : Ω → ℝ} (hY : Integrable Y P)
    (hS0 : ∀ z, P.real (S z) ≠ 0) :
    HasDerivAt
      (fun t => ∑ z : κ, (∫ ω in S z, Y ω ∂(AutoEIF.PsiDeriv.affinePath P s t))
        / (AutoEIF.PsiDeriv.affinePath P s t).real (S z))
      (∑ z : κ, (∫ ω in S z, (Y ω - (∫ ω in S z, Y ω ∂P) / P.real (S z)) * s ω ∂P)
        / P.real (S z)) 0 :=
  HasDerivAt.fun_sum (fun z _ =>
    hasDerivAt_cellMean_affinePath hM hb hs (hS z) hY (hS0 z))

/-- Pattern 3: a product of an integral and a ratio of integrals,
`Ψ(Q) = (∫ f dQ) * ((∫ g dQ) / (∫ h dQ))`. -/
theorem example_integral_mul_ratio {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω}
    {s : Ω → ℝ} {M : ℝ} (hM : 0 < M) (hb : ∀ ω, |s ω| ≤ M) (hs : Measurable s)
    {f g h : Ω → ℝ} (hf : Integrable f P) (hg : Integrable g P) (hh : Integrable h P)
    (hh0 : ∫ ω, h ω ∂P ≠ 0) :
    HasDerivAt
      (fun t => (∫ ω, f ω ∂(AutoEIF.PsiDeriv.affinePath P s t))
        * ((∫ ω, g ω ∂(AutoEIF.PsiDeriv.affinePath P s t))
          / ∫ ω, h ω ∂(AutoEIF.PsiDeriv.affinePath P s t)))
      ((∫ ω, f ω * s ω ∂P) * ((∫ ω, g ω ∂P) / ∫ ω, h ω ∂P)
        + (∫ ω, f ω ∂P) * (((∫ ω, g ω * s ω ∂P) * (∫ ω, h ω ∂P)
          - (∫ ω, g ω ∂P) * ∫ ω, h ω * s ω ∂P) / (∫ ω, h ω ∂P) ^ 2)) 0 := by
  have h' := (hasDerivAt_integral_affinePath hM hb hs hf).fun_mul
    (hasDerivAt_integral_div_affinePath hM hb hs hg hh hh0)
  simpa only [AutoEIF.PsiDeriv.affinePath_zero] using h'

/-- Pattern 3 through the chain rule: `g v = v 0 * v 1` on `Fin 2 → ℝ`. -/
theorem example_chain_product {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω}
    {s : Ω → ℝ} {M : ℝ} (hM : 0 < M) (hb : ∀ ω, |s ω| ≤ M) (hs : Measurable s)
    {f g : Ω → ℝ} (hf : Integrable f P) (hg : Integrable g P) :
    HasDerivAt
      (fun t => (∫ ω, f ω ∂(AutoEIF.PsiDeriv.affinePath P s t))
        * ∫ ω, g ω ∂(AutoEIF.PsiDeriv.affinePath P s t))
      ((∫ ω, g ω ∂P) * (∫ ω, f ω * s ω ∂P)
        + (∫ ω, f ω ∂P) * ∫ ω, g ω * s ω ∂P) 0 := by
  let x : Fin 2 → ℝ := fun i => ∫ ω, (![f, g] i) ω ∂P
  have hgx : HasFDerivAt (fun v : Fin 2 → ℝ => v 0 * v 1)
      (x 0 • (ContinuousLinearMap.proj 1 : (Fin 2 → ℝ) →L[ℝ] ℝ)
        + x 1 • (ContinuousLinearMap.proj 0 : (Fin 2 → ℝ) →L[ℝ] ℝ)) x :=
    (hasFDerivAt_apply 0 x).mul (hasFDerivAt_apply 1 x)
  have hfi : ∀ i, Integrable (![f, g] i) P := by
    intro i
    fin_cases i
    · exact hf
    · exact hg
  have h := hasDerivAt_comp_integrals hM hb hs hfi hgx
  simp [x] at h
  convert h using 1
  ring

/-- A cell mean of a function of the observation under a measure `Q`. -/
noncomputable def cellMean {Ω κ : Type*} [MeasurableSpace Ω] [DecidableEq κ]
    (Q : Measure Ω) (Z : Ω → κ) (f : Ω → ℝ) (z : κ) : ℝ :=
  (∫ ω, (if Z ω = z then f ω else 0) ∂Q) / Q.real {ω | Z ω = z}

/-- `Ψ(Q) = E_Q[X Y] - ∑_z Q(Z = z) E_Q[X | Z = z] E_Q[Y | Z = z]`. -/
noncomputable def condCov {Ω κ : Type*} [MeasurableSpace Ω] [Fintype κ] [DecidableEq κ]
    (Q : Measure Ω) (X Y : Ω → ℝ) (Z : Ω → κ) : ℝ :=
  (∫ ω, X ω * Y ω ∂Q)
    - ∑ z : κ, Q.real {ω | Z ω = z} * cellMean Q Z X z * cellMean Q Z Y z

/-- Pattern 4 (the discrete-covariate pattern): the derivative of `condCov` along the
path is `∫ φ * s dP` with
`φ = X Y - X m_Y(Z) - Y m_X(Z) + m_X(Z) m_Y(Z)` (`m` computed under `P`). -/
theorem example_condCov {Ω κ : Type*} [MeasurableSpace Ω] [MeasurableSpace κ]
    [MeasurableSingletonClass κ] [Fintype κ] [DecidableEq κ] {P : Measure Ω}
    [IsFiniteMeasure P] {s : Ω → ℝ} {M : ℝ} (hM : 0 < M) (hb : ∀ ω, |s ω| ≤ M)
    (hs : Measurable s) {X Y : Ω → ℝ} {Z : Ω → κ} (hZ : Measurable Z)
    (hX : Integrable X P) (hY : Integrable Y P)
    (hXY : Integrable (fun ω => X ω * Y ω) P)
    (hZ0 : ∀ z, P.real {ω | Z ω = z} ≠ 0) :
    HasDerivAt (fun t => condCov (AutoEIF.PsiDeriv.affinePath P s t) X Y Z)
      (∫ ω, (X ω * Y ω - X ω * cellMean P Z Y (Z ω) - Y ω * cellMean P Z X (Z ω)
        + cellMean P Z X (Z ω) * cellMean P Z Y (Z ω)) * s ω ∂P) 0 := by
  have h1 := hasDerivAt_integral_affinePath hM hb hs hXY
  have h2 := hasDerivAt_sum_fiber_mass_mul_cellMean_mul_cellMean_affinePath hM hb hs
    hZ hX hY hZ0
  have h := h1.sub h2
  unfold condCov cellMean
  refine h.congr_deriv ?_
  have key : ∀ mX mY : κ → ℝ,
      (∫ ω, X ω * Y ω * s ω ∂P)
        - ∫ ω, (X ω * mY (Z ω) + Y ω * mX (Z ω) - mX (Z ω) * mY (Z ω)) * s ω ∂P
      = ∫ ω, (X ω * Y ω - X ω * mY (Z ω) - Y ω * mX (Z ω)
          + mX (Z ω) * mY (Z ω)) * s ω ∂P := by
    intro mX mY
    have a1 := integrable_mul_comp_finite hZ mY hX
    have a2 := integrable_mul_comp_finite hZ mX hY
    have a3 := integrable_mul_comp_finite hZ (fun z => mX z * mY z)
      (integrable_const (1 : ℝ) : Integrable (fun _ : Ω => (1 : ℝ)) P)
    have iB : Integrable (fun ω => X ω * mY (Z ω) + Y ω * mX (Z ω)
        - mX (Z ω) * mY (Z ω)) P :=
      (a1.add a2).sub (by simpa using a3)
    have iBs := integrable_mul_score hb hs iB
    have i1 := integrable_mul_score hb hs hXY
    rw [← integral_sub i1 iBs]
    congr 1
    funext ω
    ring
  exact key
    (fun z => (∫ ω', (if Z ω' = z then X ω' else 0) ∂P) / P.real {ω' | Z ω' = z})
    (fun z => (∫ ω', (if Z ω' = z then Y ω' else 0) ∂P) / P.real {ω' | Z ω' = z})

end AffChain.Examples
