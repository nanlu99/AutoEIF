import AutoEIF.NMDP2Value
import AutoEIF.TrajectorySourceDerivative

/-!
# The two-stage compiled representer IS the sum of stage representers

`AutoEIF.TrajectoryRepresenterIdentity` settles this for the ONE-stage policy
value. This module settles the two-stage, non-Markov case.

`AutoEIF.NMDP2Value` renders the compiled representer as

    hRepr = W0 * W1 * (R - q1) + W0 * (v1 - q0) + v0

over the filtration `sS0 ≤ sH0 ≤ sS1 ≤ sH1 ≤ m₀`, and its `NMDP2Law` structure
carries FOUR nuisance identities:

    nuis_q1 : P[R | sH1]       =ᵐ[P] q1 (S0, A0, S1, A1)
    nuis_v1 : P[W1 * R | sS1]  =ᵐ[P] v1
    nuis_q0 : P[v1 | sH0]      =ᵐ[P] q0 (S0, A0)
    nuis_v0 : P[W0 * v1 | sS0] =ᵐ[P] v0

With the source integrand `J = W0 * W1 * R` and the two stage pairs
`(sS0, sH0)` and `(sS1, sH1)`, the four conditional means are, in order:

* `P[J | sH1] = W0 * W1 * q1` — pull out `W0 * W1`, which is
  `sH1`-strongly-measurable, then `nuis_q1`;
* `P[J | sS1] = W0 * v1` — pull out `W0`, which is `sS1`-measurable because
  `sH0 ≤ sS1`, then `nuis_v1`;
* `P[J | sH0] = W0 * q0` — the TOWER through `sS1`, then pull out `W0`, then
  `nuis_q0`;
* `P[J | sS0] = v0` — the TOWER through `sS1`, then `nuis_v0`.

Summing the two stage representers,

    J + (P[J|sS0] - P[J|sH0]) + (P[J|sS1] - P[J|sH1])
      = W0 W1 R + (v0 - W0 q0) + (W0 v1 - W0 W1 q1)
      = W0 W1 (R - q1) + W0 (v1 - q0) + v0
      = hRepr.

Derived, not assumed: the inputs are the engine's own four nuisance identities,
its own measurability lemmas, the pull-out property and the tower. No hypothesis
equates the two shapes.

## Scope

This binds no original case. It asserts no source identity and no candidate
identity, and it says nothing about any engine's RENDERED source text.
-/

open MeasureTheory
open AutoEIF.NMDP2Value
open AutoEIF.TrajectorySourceDerivative

namespace AutoEIF.TwoStageRepresenterIdentity

variable {Ω σ α : Type*} {sS0 sH0 sS1 sH1 m₀ : MeasurableSpace Ω}
  {P : Measure[m₀] Ω} [MeasurableSpace σ] {ν : Measure σ}
  [MeasurableSpace α] {μA : Measure α}
  {S0 : Ω → σ} {A0 : Ω → α} {S1 : Ω → σ} {A1 : Ω → α} {R : Ω → ℝ}
  {f0 : σ → ℝ} {f01 : σ → α → ℝ} {f012 : σ → α → σ → ℝ}
  {f0123 : σ → α → σ → α → ℝ} {pe0 : α → σ → ℝ} {pe1 : α → σ → α → σ → ℝ}
  {q1 : σ → α → σ → α → ℝ} {g1 : σ → α → σ → ℝ} {q0 : σ → α → ℝ} {g0 : σ → ℝ}

/-- The two-stage source integrand: both importance weights times the reward. -/
noncomputable def sourceIntegrand (pe0 : α → σ → ℝ) (pe1 : α → σ → α → σ → ℝ)
    (f0 : σ → ℝ) (f01 : σ → α → ℝ) (f012 : σ → α → σ → ℝ)
    (f0123 : σ → α → σ → α → ℝ) (S0 : Ω → σ) (A0 : Ω → α) (S1 : Ω → σ)
    (A1 : Ω → α) (R : Ω → ℝ) : Ω → ℝ :=
  fun ω => W0 pe0 f0 f01 S0 A0 ω * W1 pe1 f012 f0123 S0 A0 S1 A1 ω * R ω

/-- The source integrand is integrable: both weights are bounded and the reward
is square integrable. -/
theorem sourceIntegrand_integrable
    (h : NMDP2Law sS0 sH0 sS1 sH1 P ν μA S0 A0 S1 A1 R f0 f01 f012 f0123
      pe0 pe1 q1 g1 q0 g0) [IsProbabilityMeasure P] :
    Integrable (sourceIntegrand pe0 pe1 f0 f01 f012 f0123 S0 A0 S1 A1 R) P := by
  obtain ⟨C, hC⟩ := h.lam1_abs_le
  exact (memLp2_mul_of_bounded
    (((h.W0_sm.mono h.sH0_le_sH1).mul h.W1_sm).mono h.sH1_le).aestronglyMeasurable
    (Filter.Eventually.of_forall hC) h.R_L2).integrable (by norm_num)

/-- **After the second action.** Pull out both weights and apply the stage-1
regression identity. -/
theorem condExp_sH1
    (h : NMDP2Law sS0 sH0 sS1 sH1 P ν μA S0 A0 S1 A1 R f0 f01 f012 f0123
      pe0 pe1 q1 g1 q0 g0) [IsProbabilityMeasure P] :
    P[sourceIntegrand pe0 pe1 f0 f01 f012 f0123 S0 A0 S1 A1 R | sH1]
      =ᵐ[P] fun ω => W0 pe0 f0 f01 S0 A0 ω * W1 pe1 f012 f0123 S0 A0 S1 A1 ω
        * q1 (S0 ω) (A0 ω) (S1 ω) (A1 ω) := by
  have hR : Integrable R P := h.R_L2.integrable (by norm_num)
  have hJ := sourceIntegrand_integrable h
  -- Present the integrand as the Pi product the pull-out lemma is stated about.
  have heq : sourceIntegrand pe0 pe1 f0 f01 f012 f0123 S0 A0 S1 A1 R
      = W0 pe0 f0 f01 S0 A0 * W1 pe1 f012 f0123 S0 A0 S1 A1 * R := by
    funext ω
    simp only [sourceIntegrand, Pi.mul_apply]
  rw [heq] at hJ ⊢
  have hpull := condExp_mul_of_stronglyMeasurable_left (m := sH1)
    ((h.W0_sm.mono h.sH0_le_sH1).mul h.W1_sm) hJ hR
  filter_upwards [hpull, h.nuis_q1] with ω hx hq
  rw [hx]
  simp only [Pi.mul_apply]
  rw [hq]

/-- **Before the second action.** Pull out the stage-0 weight, which is
`sS1`-measurable because `sH0 ≤ sS1`, and apply the stage-1 value identity. -/
theorem condExp_sS1
    (h : NMDP2Law sS0 sH0 sS1 sH1 P ν μA S0 A0 S1 A1 R f0 f01 f012 f0123
      pe0 pe1 q1 g1 q0 g0) [IsProbabilityMeasure P] :
    P[sourceIntegrand pe0 pe1 f0 f01 f012 f0123 S0 A0 S1 A1 R | sS1]
      =ᵐ[P] fun ω => W0 pe0 f0 f01 S0 A0 ω * v1 f012 g1 S0 A0 S1 ω := by
  have hW1R : Integrable (fun ω => W1 pe1 f012 f0123 S0 A0 S1 A1 ω * R ω) P :=
    h.W1R_memLp.integrable (by norm_num)
  have hassoc : sourceIntegrand pe0 pe1 f0 f01 f012 f0123 S0 A0 S1 A1 R
      = W0 pe0 f0 f01 S0 A0 * fun ω => W1 pe1 f012 f0123 S0 A0 S1 A1 ω * R ω := by
    funext ω
    simp only [sourceIntegrand, Pi.mul_apply]
    ring
  have hJ := sourceIntegrand_integrable h
  rw [hassoc] at hJ ⊢
  have hpull := condExp_mul_of_stronglyMeasurable_left (m := sS1)
    (h.W0_sm.mono h.sH0_le) hJ hW1R
  filter_upwards [hpull, h.nuis_v1] with ω hx hv
  rw [hx]
  simp only [Pi.mul_apply] at *
  rw [hv]

/-- **After the first action.** The tower through the stage-1 before-action
history, then pull out the stage-0 weight and apply the stage-0 regression. -/
theorem condExp_sH0
    (h : NMDP2Law sS0 sH0 sS1 sH1 P ν μA S0 A0 S1 A1 R f0 f01 f012 f0123
      pe0 pe1 q1 g1 q0 g0) [IsProbabilityMeasure P] :
    P[sourceIntegrand pe0 pe1 f0 f01 f012 f0123 S0 A0 S1 A1 R | sH0]
      =ᵐ[P] fun ω => W0 pe0 f0 f01 S0 A0 ω * q0 (S0 ω) (A0 ω) := by
  have htower : P[P[sourceIntegrand pe0 pe1 f0 f01 f012 f0123 S0 A0 S1 A1 R | sS1] | sH0]
      =ᵐ[P] P[sourceIntegrand pe0 pe1 f0 f01 f012 f0123 S0 A0 S1 A1 R | sH0] :=
    condExp_condExp_of_le h.sH0_le h.sS1_le_m
  have hinner : P[P[sourceIntegrand pe0 pe1 f0 f01 f012 f0123 S0 A0 S1 A1 R | sS1] | sH0]
      =ᵐ[P] P[fun ω => W0 pe0 f0 f01 S0 A0 ω * v1 f012 g1 S0 A0 S1 ω | sH0] :=
    condExp_congr_ae (condExp_sS1 h)
  have hv1 : Integrable (v1 f012 g1 S0 A0 S1) P := h.v1_memLp.integrable (by norm_num)
  have hW0v1 : Integrable (fun ω => W0 pe0 f0 f01 S0 A0 ω * v1 f012 g1 S0 A0 S1 ω) P :=
    h.W0v1_memLp.integrable (by norm_num)
  have heq : (fun ω => W0 pe0 f0 f01 S0 A0 ω * v1 f012 g1 S0 A0 S1 ω)
      = W0 pe0 f0 f01 S0 A0 * v1 f012 g1 S0 A0 S1 := by
    funext ω
    simp only [Pi.mul_apply]
  rw [heq] at hW0v1
  have hpull := condExp_mul_of_stronglyMeasurable_left (m := sH0)
    h.W0_sm hW0v1 hv1
  filter_upwards [htower, hinner, hpull, h.nuis_q0] with ω ht hi hp hq
  rw [← ht, hi]
  rw [heq, hp]
  simp only [Pi.mul_apply]
  rw [hq]

/-- **Before the first action.** The tower through the stage-1 before-action
history, then the initial-value identity. -/
theorem condExp_sS0
    (h : NMDP2Law sS0 sH0 sS1 sH1 P ν μA S0 A0 S1 A1 R f0 f01 f012 f0123
      pe0 pe1 q1 g1 q0 g0) [IsProbabilityMeasure P] :
    P[sourceIntegrand pe0 pe1 f0 f01 f012 f0123 S0 A0 S1 A1 R | sS0]
      =ᵐ[P] v0 f0 g0 S0 := by
  have htower : P[P[sourceIntegrand pe0 pe1 f0 f01 f012 f0123 S0 A0 S1 A1 R | sS1] | sS0]
      =ᵐ[P] P[sourceIntegrand pe0 pe1 f0 f01 f012 f0123 S0 A0 S1 A1 R | sS0] :=
    condExp_condExp_of_le h.sS0_le_sS1 h.sS1_le_m
  have hinner : P[P[sourceIntegrand pe0 pe1 f0 f01 f012 f0123 S0 A0 S1 A1 R | sS1] | sS0]
      =ᵐ[P] P[fun ω => W0 pe0 f0 f01 S0 A0 ω * v1 f012 g1 S0 A0 S1 ω | sS0] :=
    condExp_congr_ae (condExp_sS1 h)
  filter_upwards [htower, hinner, h.nuis_v0] with ω ht hi hv
  rw [← ht, hi, hv]

/-- **The two-stage compiled representer is the sum of the stage representers.**
One `stageRepresenter` per moving stage, with the stage pairs taken in the
filtration's own order. -/
theorem hRepr_eq_sum_stageRepresenters
    (h : NMDP2Law sS0 sH0 sS1 sH1 P ν μA S0 A0 S1 A1 R f0 f01 f012 f0123
      pe0 pe1 q1 g1 q0 g0) [IsProbabilityMeasure P] :
    hRepr pe0 pe1 f0 f01 f012 f0123 q1 g1 q0 g0 S0 A0 S1 A1 R
      =ᵐ[P] fun ω =>
        sourceIntegrand pe0 pe1 f0 f01 f012 f0123 S0 A0 S1 A1 R ω
          + stageRepresenter sS0 sH0 P
              (sourceIntegrand pe0 pe1 f0 f01 f012 f0123 S0 A0 S1 A1 R) ω
          + stageRepresenter sS1 sH1 P
              (sourceIntegrand pe0 pe1 f0 f01 f012 f0123 S0 A0 S1 A1 R) ω := by
  filter_upwards [condExp_sS0 h, condExp_sH0 h, condExp_sS1 h, condExp_sH1 h]
    with ω h00 h01 h10 h11
  simp only [hRepr, sourceIntegrand, stageRepresenter, v0, h00, h01, h10, h11]
  ring

#print axioms sourceIntegrand_integrable
#print axioms condExp_sH1
#print axioms condExp_sS1
#print axioms condExp_sH0
#print axioms condExp_sS0
#print axioms hRepr_eq_sum_stageRepresenters

end AutoEIF.TwoStageRepresenterIdentity
