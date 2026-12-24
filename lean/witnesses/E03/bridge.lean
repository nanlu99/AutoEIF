/-! # The generated hypothesis is inhabited

The section above instantiates the prelude's `TiltLaw` with Boolean tables. This one
shows the hypothesis of the certificate's DECLARED statement is inhabited: the law
arguments below are `stochastic_mediation_codegen.law_args` for the codegen's default spec
(ε = 2), pasted verbatim (`tests/test_stochastic_mediation.py` checks that they
equal the codegen's text), at real-line heads read off the witness tables -- so
the codegen's ties `M = m(A, Z, W)`, `Φ = φ(A, W)`, `φ(1, W)`, `φ(0, W)`, the weights
and `Φ̄`, `M_ZW` built from `g`, `e`, `m`, `φ` are satisfied jointly at the witness law. -/
namespace AutoEIF.StochasticMediationTiltWitness.Generated

open MeasureTheory
open AutoEIF.StochasticMediationTilt
open AutoEIF.FiniteLawInfra
open AutoEIF.StochasticMediationTiltWitness

noncomputable section

/-- A real level, read as a Boolean. -/
def rb (x : ℝ) : Bool := decide (x = 1)
@[simp] theorem rb_one : rb 1 = true := by norm_num [rb]
@[simp] theorem rb_zero : rb 0 = false := by norm_num [rb]

abbrev P : Measure ΩE := PE
abbrev u0 : MeasurableSpace ΩE := u0E
abbrev u2 : MeasurableSpace ΩE := u2E
/-- The coordinates, as the certificate names them. -/
def obs_A (ω : ΩE) : ℝ := AE ω
def obs_W (ω : ΩE) : ℝ := b2r ω.1
def obs_Z (ω : ΩE) : ℝ := b2r ω.2.2.1
def obs_Y (ω : ΩE) : ℝ := YE ω
/-- The registered heads on the real line, read off the witness tables. -/
def g (_ w : ℝ) : ℝ := gT (rb w)
def e (_ z w : ℝ) : ℝ := eT (rb z) (rb w)
def m (a z w : ℝ) : ℝ := muT (rb a) (rb z) (rb w)
def phi (a w : ℝ) : ℝ := phiT (rb a) (rb w)

/-- **The certificate's generated hypothesis is inhabited** at the witness law. -/
theorem generated_law_inhabited :
    TiltLaw P u0 u2 ((2 : ℝ) : ℝ) obs_A (fun ω => (g (1 : ℝ) (obs_W ω))) (fun ω => (e (1 : ℝ) (obs_Z ω) (obs_W ω))) (fun ω => (((((((-1 : ℝ) * (g (1 : ℝ) (obs_W ω))) + (1 : ℝ)) * ((((2 : ℝ) * (g (1 : ℝ) (obs_W ω))) + (((-1 : ℝ) * (g (1 : ℝ) (obs_W ω))) + (1 : ℝ))))⁻¹) * (((-1 : ℝ) * (obs_A ω)) + (1 : ℝ))) + ((((((2 : ℝ) * (g (1 : ℝ) (obs_W ω))) + (((-1 : ℝ) * (g (1 : ℝ) (obs_W ω))) + (1 : ℝ))))⁻¹ * (2 : ℝ) * (g (1 : ℝ) (obs_W ω))) * (obs_A ω))) * ((((((-1 : ℝ) * (e (1 : ℝ) (obs_Z ω) (obs_W ω))) + (1 : ℝ)) * (((-1 : ℝ) * (obs_A ω)) + (1 : ℝ))) + ((e (1 : ℝ) (obs_Z ω) (obs_W ω)) * (obs_A ω))))⁻¹)) obs_Y (fun ω => (m (obs_A ω) (obs_Z ω) (obs_W ω))) (fun ω => (((((((-1 : ℝ) * (g (1 : ℝ) (obs_W ω))) + (1 : ℝ)) * ((((2 : ℝ) * (g (1 : ℝ) (obs_W ω))) + (((-1 : ℝ) * (g (1 : ℝ) (obs_W ω))) + (1 : ℝ))))⁻¹) * (((-1 : ℝ) * (obs_A ω)) + (1 : ℝ))) + ((((((2 : ℝ) * (g (1 : ℝ) (obs_W ω))) + (((-1 : ℝ) * (g (1 : ℝ) (obs_W ω))) + (1 : ℝ))))⁻¹ * (2 : ℝ) * (g (1 : ℝ) (obs_W ω))) * (obs_A ω))) * ((((((-1 : ℝ) * (g (1 : ℝ) (obs_W ω))) + (1 : ℝ)) * (((-1 : ℝ) * (obs_A ω)) + (1 : ℝ))) + ((g (1 : ℝ) (obs_W ω)) * (obs_A ω))))⁻¹)) (fun ω => (phi (obs_A ω) (obs_W ω))) (fun ω => ((((((-1 : ℝ) * (g (1 : ℝ) (obs_W ω))) + (1 : ℝ)) * ((((2 : ℝ) * (g (1 : ℝ) (obs_W ω))) + (((-1 : ℝ) * (g (1 : ℝ) (obs_W ω))) + (1 : ℝ))))⁻¹) * (phi (0 : ℝ) (obs_W ω))) + ((((((2 : ℝ) * (g (1 : ℝ) (obs_W ω))) + (((-1 : ℝ) * (g (1 : ℝ) (obs_W ω))) + (1 : ℝ))))⁻¹ * (2 : ℝ) * (g (1 : ℝ) (obs_W ω))) * (phi (1 : ℝ) (obs_W ω))))) (fun ω => ((((((-1 : ℝ) * (g (1 : ℝ) (obs_W ω))) + (1 : ℝ)) * ((((2 : ℝ) * (g (1 : ℝ) (obs_W ω))) + (((-1 : ℝ) * (g (1 : ℝ) (obs_W ω))) + (1 : ℝ))))⁻¹) * (m (0 : ℝ) (obs_Z ω) (obs_W ω))) + ((((((2 : ℝ) * (g (1 : ℝ) (obs_W ω))) + (((-1 : ℝ) * (g (1 : ℝ) (obs_W ω))) + (1 : ℝ))))⁻¹ * (2 : ℝ) * (g (1 : ℝ) (obs_W ω))) * (m (1 : ℝ) (obs_Z ω) (obs_W ω))))) (fun ω => (phi (1 : ℝ) (obs_W ω))) (fun ω => (phi (0 : ℝ) (obs_W ω))) := by
  convert witness_law using 1
  all_goals first
    | rfl
    | (funext ω
       obtain ⟨w, a, z, n⟩ := ω
       cases w <;> cases a <;> cases z <;> cases n <;>
         norm_num [obs_A, obs_W, obs_Z, obs_Y, g, e, m, phi, gE, eE, AE, YE, ME, PhiE, PhibE,
           MZWE, rYE, rAE, gdAE, gd1E, gd0E, DE, epsE, phi1E, phi0E, muT])

#print axioms generated_law_inhabited

end

end AutoEIF.StochasticMediationTiltWitness.Generated
