
/-! ## Non-vacuity witness: the average treatment effect (not part of the certificate)

Appended by `tests/test_bounded_path_bridge.py` to the opt-in certificate of
`examples/specs/ate_aipw.json`. Every hypothesis of the bridged headline is
discharged on the four-atom space of `AutoEIF.CondExpPath.Example`: Ω =
`Bool × Bool`, uniform; `Z = ±1` from the first coordinate, the treatment
`X = 1{second coordinate}`, the outcome `Y = Z + V`. Uniform overlap holds with
`ε = 1/2` in both arms, proved through `σ(Z) =` the first-coordinate σ-algebra.
The conditioning σ-algebra is strictly between `⊥` and the full one
(`mZ_does_not_see_V`), so this is not an unconditional instance. -/
namespace AutoEIF.BoundedPathWitness.ATE

open MeasureTheory
open AsymptoticStatistics.Core
open AsymptoticStatistics.Core.Hilbert
open AutoEIF.CondExpPath.Example
open scoped ENNReal

noncomputable def Xv : Atom → ℝ := fun ω => if ω.2 then 1 else 0

theorem sgn_injective : Function.Injective sgn := by
  intro a b h
  cases a <;> cases b <;> first | rfl | (exfalso; norm_num [sgn] at h)

theorem comap_Zc_eq :
    MeasurableSpace.comap Zc (inferInstance : MeasurableSpace ℝ) = mZ := by
  have h : Zc = sgn ∘ Prod.fst := rfl
  rw [h, ← MeasurableSpace.comap_comp]
  show MeasurableSpace.comap Prod.fst (MeasurableSpace.comap sgn inferInstance)
    = MeasurableSpace.comap Prod.fst inferInstance
  congr 1
  apply le_antisymm
  · exact (Measurable.of_discrete : Measurable sgn).comap_le
  · intro u _
    exact ⟨sgn '' u, (Set.toFinite _).measurableSet, Set.preimage_image_eq u sgn_injective⟩

theorem hX : Measurable Xv := Measurable.of_discrete
theorem hZ : Measurable Zc := Measurable.of_discrete
theorem hε : (0 : ℝ) < 1 / 2 := by norm_num

theorem hIg1 : Integrable (fun ω => (if (Xv ω) = (1 : ℝ) then (1 : ℝ) else (0 : ℝ)) * Ys ω) unif :=
  integrable_atom _
theorem hIg0 : Integrable (fun ω => (if (Xv ω) = (0 : ℝ) then (1 : ℝ) else (0 : ℝ)) * Ys ω) unif :=
  integrable_atom _

/-- Uniform overlap in the treated arm: `P(X = 1 | Z) = 1/2`. -/
theorem hD1 : ∀ᵐ ω ∂unif, (1 / 2 : ℝ) ≤ ((unif[fun ω' => (if (Xv ω') = (1 : ℝ) then (1 : ℝ) else (0 : ℝ)) | (MeasurableSpace.comap Zc (inferInstance : MeasurableSpace ℝ))]) ω) := by
  rw [comap_Zc_eq]
  filter_upwards [condExp_fst (fun ω' => (if (Xv ω') = (1 : ℝ) then (1 : ℝ) else (0 : ℝ)))] with ω hω
  rw [hω]
  norm_num [Xv]

/-- Uniform overlap in the control arm: `P(X = 0 | Z) = 1/2`. -/
theorem hD0 : ∀ᵐ ω ∂unif, (1 / 2 : ℝ) ≤ ((unif[fun ω' => (if (Xv ω') = (0 : ℝ) then (1 : ℝ) else (0 : ℝ)) | (MeasurableSpace.comap Zc (inferInstance : MeasurableSpace ℝ))]) ω) := by
  rw [comap_Zc_eq]
  filter_upwards [condExp_fst (fun ω' => (if (Xv ω') = (0 : ℝ) then (1 : ℝ) else (0 : ℝ)))] with ω hω
  rw [hω]
  norm_num [Xv]

theorem hh : MemLp (AutoEIF.Generated.hRepr unif Xv Ys Zc) 2 unif := MemLp.of_discrete

/-- **The whole bridged headline at this law**: nothing is assumed. -/
theorem end_to_end :
    Nonempty (NondominatedPathwise.NondominatedPathwiseDifferentiableAt unif
        (AutoEIF.BoundedScorePath.boundedScoreCone unif)
        (fun Q : Measure Atom => AutoEIF.Generated.psiFun Q Xv Ys Zc))
    ∧ NondominatedTangent.tangentSpace (AutoEIF.BoundedScorePath.boundedScoreCone unif) = ⊤
    ∧ ∀ hpd : NondominatedPathwise.NondominatedPathwiseDifferentiableAt unif
        (AutoEIF.BoundedScorePath.boundedScoreCone unif)
        (fun Q : Measure Atom => AutoEIF.Generated.psiFun Q Xv Ys Zc),
      Pathwise.IsEfficientInfluenceFunction unif
          (NondominatedTangent.tangentSpace (AutoEIF.BoundedScorePath.boundedScoreCone unif))
          hpd.derivative
          (AutoEIF.Generated.candidate unif Xv Ys Zc hX hZ hIg1 (1 / 2) hε hD1
            hX hZ hIg0 (1 / 2) hε hD0 hh).toL2ZeroMean
        ∧ ∀ v : ↥(NondominatedTangent.tangentSpace
              (AutoEIF.BoundedScorePath.boundedScoreCone unif)),
            hpd.derivative v
              = AutoEIF.Generated.deriv unif Xv Ys Zc hX hZ hIg1 (1 / 2) hε hD1
                  hX hZ hIg0 (1 / 2) hε hD0 hh (⊤ : Submodule ℝ ↥(L2ZeroMean unif))
                  ⟨(v : ↥(L2ZeroMean unif)), Submodule.mem_top⟩ :=
  (AutoEIF.Generated.autoeif_certificate unif Xv Ys Zc hX hZ hIg1 (1 / 2) hε hD1
    hX hZ hIg0 (1 / 2) hε hD0 hh).2.2

noncomputable def sCand : CandidateIF unif where
  raw := Ys
  memLp2 := MemLp.of_discrete
  mean_zero := Ys_mean_zero

/-- The path class at this law contains a score that is not zero: `Ys`, bounded
by `2`, with `Ys (true, true) = 2`. -/
theorem score_mem :
    sCand.toL2ZeroMean ∈ (AutoEIF.BoundedScorePath.boundedScoreCone unif).carrier := by
  have hrep : (((sCand.toL2ZeroMean : ↥(L2ZeroMean unif)) : Lp ℝ 2 unif) : Atom → ℝ)
      =ᵐ[unif] Ys := sCand.memLp2.coeFn_toLp
  refine ⟨2, ?_⟩
  filter_upwards [hrep] with ω hω
  rw [hω]
  exact Ys_bounded ω

theorem score_ne_zero : Ys (true, true) = 2 := by
  norm_num [Ys, Zc, Vc, sgn]

#print axioms end_to_end
#print axioms score_mem

end AutoEIF.BoundedPathWitness.ATE
