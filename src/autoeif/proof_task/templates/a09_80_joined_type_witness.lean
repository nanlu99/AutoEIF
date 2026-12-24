
/-! ## Type witness for the joined certificate

Same purpose as the witness above, for `joined_certificate`.  Ψ is written
INLINE here (the generalized inverse, not the name `psiFun`), so this
declaration elaborates only if `psiFun` unfolds to exactly this term: the
definition of the target is bound into the checked statement. -/
theorem AutoEIF.Generated.joined_certificate_binds_declared_statement :
    ∀ {Ω : Type*} [MeasurableSpace Ω] (P : Measure Ω) [IsProbabilityMeasure P] (Y : Ω → ℝ) (q A : ℝ) (hY : Measurable Y)
    (hroot : ∫ ω, scoreU Y q ω ∂P = 0)
    (hA : HasDerivAt (fun t => ∫ ω, scoreU Y t ω ∂P) A q) (hA0 : A ≠ 0)
    (hh : MemLp (hRepr P Y q A) 2 P),
  Pathwise.IsEfficientInfluenceFunction
    P (⊤ : Submodule ℝ ↥(L2ZeroMean P))
    (deriv P Y q A hh (⊤ : Submodule ℝ ↥(L2ZeroMean P)))
    (candidate P Y q A hY hroot hA hA0 hh).toL2ZeroMean ∧
  sInf {y : ℝ | ((1 : ℝ) / (3 : ℝ)) ≤ P.real {ω | Y ω ≤ y}} = q ∧
  ∀ (g : ↥(⊤ : Submodule ℝ ↥(L2ZeroMean P))) (s : Ω → ℝ)
    (hrep : (((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P) : Ω → ℝ) =ᵐ[P] s)
    (cM : ℝ) (hpositive : 0 < cM) (hbound : ∀ ω, |s ω| ≤ cM)
    (hmeas : Measurable s) (hintegrable : Integrable s P)
    (hzero : ∫ ω, s ω ∂P = 0),
    AutoEIF.PsiDeriv.affinePath P s 0 = P ∧ 0 < 1 / cM ∧
    (∀ t : ℝ, |t| < 1 / cM →
      IsProbabilityMeasure (AutoEIF.PsiDeriv.affinePath P s t) ∧
      Measure.AbsolutelyContinuous (AutoEIF.PsiDeriv.affinePath P s t) P) ∧
    HasDerivAt (fun t => sInf {y : ℝ | ((1 : ℝ) / (3 : ℝ)) ≤
        (AutoEIF.PsiDeriv.affinePath P s t).real {ω | Y ω ≤ y}})
      (deriv P Y q A hh (⊤ : Submodule ℝ ↥(L2ZeroMean P)) g) 0 :=
  @AutoEIF.Generated.joined_certificate

#print axioms AutoEIF.Generated.joined_certificate_binds_declared_statement
