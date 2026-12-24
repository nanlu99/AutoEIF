
/-! ## Ψ itself, as a function of the measure

Everything from here to the end of the namespace extends the default
certificate above, which is inlined unchanged. -/

/-- **Ψ as a function of the MEASURE**: the declared estimand, the
generalized inverse of the distribution function of `Y` at level `1/3`,

    Ψ(Q) = F_Q⁻¹(1/3) = inf {y : F_Q(y) ≥ 1/3},     F_Q(y) = Q{Y ≤ y}.

It is NOT "a root of the estimating equation selected near `q`": no base point,
no bracket and no uniqueness assumption enters the definition, so `psiFun` of a
perturbed law is a property of that law alone.  (`Q.real B = (Q B).toReal`.) -/
noncomputable def psiFun (Q : Measure Ω) (Y : Ω → ℝ) : ℝ :=
  sInf {y : ℝ | ((1 : ℝ) / (3 : ℝ)) ≤ Q.real {ω | Y ω ≤ y}}

/-- For a probability measure the declared estimating function integrates to
`F_Q(θ) − 1/3`.  This is what ties the hypotheses `hroot`, `hA` of the default
certificate (stated through `scoreU`) to the distribution function in `psiFun`:
`hroot` says `F_P(q) = 1/3` and `hA` says `F_P` has slope `A` at `q`. -/
theorem integral_scoreU_eq_cdf (Q : Measure Ω) [IsProbabilityMeasure Q]
    (Y : Ω → ℝ) (hY : Measurable Y) (θ : ℝ) :
    ∫ ω, scoreU Y θ ω ∂Q = Q.real {ω | Y ω ≤ θ} - (1 : ℝ) / (3 : ℝ) := by
  have hset : MeasurableSet {ω | Y ω ≤ θ} := measurableSet_le hY measurable_const
  have hform : (fun ω => scoreU Y θ ω)
      = fun ω => Set.indicator {ω | Y ω ≤ θ} (fun _ => (1 : ℝ)) ω + ((-1 : ℝ) / (3 : ℝ)) := by
    funext ω
    by_cases h : Y ω ≤ θ
    · have h' : (0 : ℝ) ≤ θ - Y ω := by linarith
      simp [scoreU, Set.indicator, h, h']
    · have h' : ¬ (0 : ℝ) ≤ θ - Y ω := by intro h0; exact h (by linarith)
      simp [scoreU, Set.indicator, h, h']
  rw [hform, integral_add ((integrable_const (1 : ℝ)).indicator hset) (integrable_const _),
    integral_indicator_const _ hset]
  simp
  ring

/-- **`psiFun` is the generalized root of the declared estimating equation.**
For a probability measure, `psiFun Q Y = inf {θ : E_Q[U(θ, ·)] ≥ 0}` with `U` the
specification's score `scoreU`.  This is the form a generator renders from the
typed specification alone; it coincides with the definition of `psiFun`. -/
theorem psiFun_eq_sInf_score (Q : Measure Ω) [IsProbabilityMeasure Q]
    (Y : Ω → ℝ) (hY : Measurable Y) :
    psiFun Q Y = sInf {θ : ℝ | 0 ≤ ∫ ω, scoreU Y θ ω ∂Q} := by
  unfold psiFun
  congr 1
  ext θ
  simp only [Set.mem_setOf_eq]
  rw [integral_scoreU_eq_cdf Q Y hY θ]
  constructor <;> intro h <;> linarith

#print axioms integral_scoreU_eq_cdf
#print axioms psiFun_eq_sInf_score

/-- The derivative `dψ` evaluated at a tangent direction, as an integral against
`hRepr`.

`s` is a pointwise representative of the tangent vector `g`: the affine path is
built from an honest function while `g` is an a.e. class, and this is the only
place the two are tied. -/
theorem deriv_apply_eq_integral (P : Measure Ω) [IsProbabilityMeasure P]
    (Y : Ω → ℝ) (q A : ℝ) (hh : MemLp (hRepr P Y q A) 2 P)
    (g : ↥(⊤ : Submodule ℝ ↥(L2ZeroMean P))) {s : Ω → ℝ}
    (hrep : (((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P) : Ω → ℝ) =ᵐ[P] s) :
    deriv P Y q A hh (⊤ : Submodule ℝ ↥(L2ZeroMean P)) g = ∫ ω, hRepr P Y q A ω * s ω ∂P := by
  simp only [deriv, ContinuousLinearMap.coe_comp', Function.comp_apply,
    Submodule.coe_subtypeL', Submodule.coe_subtype, innerSL_apply_apply]
  exact AutoEIF.PsiDeriv.inner_toLp_eq_integral hh _ hrep

#print axioms deriv_apply_eq_integral

/-! ## The frozen statement: the functional of the default certificate IS the
derivative of Ψ along bounded affine paths -/

