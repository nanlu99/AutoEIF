
/-! ## Non-vacuity witness: the mean (not part of the certificate)

Appended by `tests/test_bounded_path_bridge.py` to the opt-in certificate of
`examples/specs/nonparametric_mean.json`. Every hypothesis of the bridged
headline, and the score-free premise of its final clause, is discharged on a
concrete probability space: Ω = `Bool`, `P` uniform, `Y = (3, 1)`. The headline
is then instantiated with no hypothesis left, and the pathwise derivative it
speaks of is evaluated at a score that is not zero: its value is `1`. -/
namespace AutoEIF.BoundedPathWitness.Mean

open MeasureTheory
open AsymptoticStatistics.Core
open AsymptoticStatistics.Core.Hilbert
open scoped ENNReal

noncomputable def P : Measure Bool := (2 : ℝ≥0∞)⁻¹ • Measure.count

instance : IsProbabilityMeasure P := by
  constructor
  have h : Measure.count (Set.univ : Set Bool) = 2 := by
    rw [Measure.count_univ]
    simp
  rw [P, Measure.smul_apply, smul_eq_mul, h]
  rw [ENNReal.inv_mul_cancel] <;> norm_num

theorem P_real_singleton (x : Bool) : P.real {x} = 1 / 2 := by
  rw [measureReal_def, P, Measure.smul_apply, smul_eq_mul,
    Measure.count_singleton, mul_one]
  norm_num

theorem integral_P (f : Bool → ℝ) : ∫ b, f b ∂P = (f true + f false) / 2 := by
  rw [integral_fintype Integrable.of_finite]
  simp [P_real_singleton]
  ring

noncomputable def Y : Bool → ℝ := fun b => if b then 3 else 1
noncomputable def s : Bool → ℝ := fun b => if b then 1 else -1

theorem hh : MemLp (AutoEIF.Generated.hRepr P Y) 2 P := MemLp.of_discrete
theorem hk0 : Integrable (fun ω => (Y ω)) P := Integrable.of_finite

/-- **The whole bridged headline at this law**: nothing is assumed. -/
theorem end_to_end :
    Nonempty (NondominatedPathwise.NondominatedPathwiseDifferentiableAt P
        (AutoEIF.BoundedScorePath.boundedScoreCone P)
        (fun Q : Measure Bool => AutoEIF.Generated.psiFun Q Y))
    ∧ NondominatedTangent.tangentSpace (AutoEIF.BoundedScorePath.boundedScoreCone P) = ⊤
    ∧ ∀ hpd : NondominatedPathwise.NondominatedPathwiseDifferentiableAt P
        (AutoEIF.BoundedScorePath.boundedScoreCone P)
        (fun Q : Measure Bool => AutoEIF.Generated.psiFun Q Y),
      Pathwise.IsEfficientInfluenceFunction P
          (NondominatedTangent.tangentSpace (AutoEIF.BoundedScorePath.boundedScoreCone P))
          hpd.derivative (AutoEIF.Generated.candidate P Y hh hk0).toL2ZeroMean
        ∧ ∀ v : ↥(NondominatedTangent.tangentSpace
              (AutoEIF.BoundedScorePath.boundedScoreCone P)),
            hpd.derivative v
              = AutoEIF.Generated.deriv P Y hh (⊤ : Submodule ℝ ↥(L2ZeroMean P))
                  ⟨(v : ↥(L2ZeroMean P)), Submodule.mem_top⟩ :=
  (AutoEIF.Generated.autoeif_certificate P Y hh hk0).2.2 hk0

theorem s_mean : ∫ ω, s ω ∂P = 0 := by
  rw [integral_P]; norm_num [s]

noncomputable def sCand : CandidateIF P where
  raw := s
  memLp2 := MemLp.of_discrete
  mean_zero := s_mean

noncomputable def g : ↥(⊤ : Submodule ℝ ↥(L2ZeroMean P)) :=
  ⟨sCand.toL2ZeroMean, Submodule.mem_top⟩

theorem g_rep : (((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P) : Bool → ℝ) =ᵐ[P] s :=
  sCand.memLp2.coeFn_toLp

/-- The score `s = (+1, −1)` belongs to the path class: it is bounded. -/
theorem g_mem : (g : ↥(L2ZeroMean P)) ∈ (AutoEIF.BoundedScorePath.boundedScoreCone P).carrier := by
  refine ⟨1, ?_⟩
  filter_upwards [g_rep] with ω hω
  rw [hω]
  cases ω <;> norm_num [s]

/-- **Not a degenerate instance.** For every pathwise derivative of Ψ relative
to the bounded-score class, its value at the score `s` is `1 ≠ 0`. -/
theorem derivative_value
    (hpd : NondominatedPathwise.NondominatedPathwiseDifferentiableAt P
      (AutoEIF.BoundedScorePath.boundedScoreCone P)
      (fun Q : Measure Bool => AutoEIF.Generated.psiFun Q Y)) :
    hpd.derivative ⟨(g : ↥(L2ZeroMean P)),
      NondominatedTangent.selected_mem_tangentSpace _ ⟨_, g_mem⟩⟩ = 1 := by
  rw [(end_to_end.2.2 hpd).2]
  have h := AutoEIF.Generated.deriv_apply_eq_integral P Y hh g g_rep
  rw [show (⟨(g : ↥(L2ZeroMean P)), Submodule.mem_top⟩ :
      ↥(⊤ : Submodule ℝ ↥(L2ZeroMean P))) = g from rfl, h, integral_P]
  simp only [AutoEIF.Generated.hRepr, integral_P, Y, s]
  norm_num

#print axioms end_to_end
#print axioms derivative_value

end AutoEIF.BoundedPathWitness.Mean
