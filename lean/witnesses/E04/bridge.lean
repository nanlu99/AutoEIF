/-! # The generated hypothesis is inhabited

The section above instantiates the prelude's `TransportLaw` with Boolean tables. This
one shows the hypothesis of the certificate's DECLARED statement is inhabited: the law
arguments below are `transported_mediation_codegen.law_args` for the codegen's default spec,
pasted verbatim (`tests/test_transported_mediation.py` checks that they equal the
codegen's text), at real-line heads read off the witness tables -- so the
codegen's ties `U = u(Z, W)`, `Ub = ū(W)`, `V = v(M, W)`, `Vbar = v̄(W)`,
`B = b(a', Z, M, W)` and the held heads are satisfied jointly at the witness law. Each
generated argument is proved equal to the witness's object (`gen_eq_*`, through
`rb (b2r x) = x`, no case split), and the hypothesis is then `witness_law`. -/
namespace AutoEIF.TransportedMediationWitness.Generated

open MeasureTheory
open AutoEIF.TransportedMediation
open AutoEIF.FiniteLawInfra
open AutoEIF.TransportedMediationWitness

noncomputable section

/-- A Boolean level, sent to the real line and read back. -/
theorem rb_b2r (x : Bool) : rb (b2r x) = x := by
  cases x <;> simp

theorem uR_b2r (z w : Bool) : uR (b2r z) (b2r w) = uT z w := by
  cases z <;> cases w <;> norm_num [uR, bR, pM1]

theorem ubarR_b2r (w : Bool) : ubarR (b2r w) = ubarT w := by
  cases w <;> norm_num [ubarR, uR, bR, qZ1, pM1]

theorem vR_b2r (x w : Bool) : vR (b2r x) (b2r w) = vT x w := by
  cases x <;> cases w <;> norm_num [vR, bR, qZ1]

theorem vbarR_b2r (w : Bool) : vbarR (b2r w) = vbarT w := by
  cases w <;> norm_num [vbarR, vR, bR, qZ1, pM1]

abbrev P : Measure ΩW := PW
abbrev κZ : ℝ → Measure ℝ := κZW
abbrev κM : ℝ → Measure ℝ := κMW
abbrev u1 : MeasurableSpace ΩW := u1W
abbrev u2 : MeasurableSpace ΩW := u2W
/-- The coordinates, as the certificate names them. -/
def obs_S (ω : ΩW) : ℝ := SW ω
def obs_W (ω : ΩW) : ℝ := WW ω
def obs_A (ω : ΩW) : ℝ := AW ω
def obs_Z (ω : ΩW) : ℝ := ZW ω
def obs_M (ω : ΩW) : ℝ := MW ω
def obs_Y (ω : ΩW) : ℝ := YW ω
/-- The registered heads on the real line, read off the witness tables. -/
def t (_ : ℝ) : ℝ := t1W
def c (_ _ z m w : ℝ) : ℝ := cT (rb z) (rb m) (rb w)
def r (z _ m w : ℝ) : ℝ := rT (rb z) (rb m) (rb w)
def g (_ w : ℝ) : ℝ := gT (rb w)
def e (_ m w : ℝ) : ℝ := eT (rb m) (rb w)
def q (z _ w : ℝ) : ℝ := qT (rb z) (rb w)
def b (_ z m w : ℝ) : ℝ := bR z m w
def u (z w : ℝ) : ℝ := uR z w
def ubar (w : ℝ) : ℝ := ubarR w
def v (m w : ℝ) : ℝ := vR m w
def vbar (w : ℝ) : ℝ := vbarR w

theorem gen_eq_2 : (fun ω => (obs_A ω)) = IA1W := by
  funext ω
  simp only [obs_A, AW, IA1W]
  try ring

theorem gen_eq_3 : (fun ω => (((-1 : ℝ) * (obs_A ω)) + (1 : ℝ))) = IA0W := by
  funext ω
  simp only [obs_A, AW, IA0W]
  try ring

theorem gen_eq_4 : (fun ω => (c (1 : ℝ) (1 : ℝ) (obs_Z ω) (obs_M ω) (obs_W ω))) = cW := by
  funext ω
  simp only [obs_W, obs_Z, obs_M, c, WW, ZW, MW, rb_b2r, cW]
  try ring

theorem gen_eq_5 : (fun ω => (r (obs_Z ω) (1 : ℝ) (obs_M ω) (obs_W ω))) = rW := by
  funext ω
  simp only [obs_W, obs_Z, obs_M, r, WW, ZW, MW, rb_b2r, rW]
  try ring

theorem gen_eq_6 : (fun ω => (g (1 : ℝ) (obs_W ω))) = gW := by
  funext ω
  simp only [obs_W, g, WW, rb_b2r, gW]
  try ring

theorem gen_eq_7 : (fun ω => (e (1 : ℝ) (obs_M ω) (obs_W ω))) = eW := by
  funext ω
  simp only [obs_W, obs_M, e, WW, MW, rb_b2r, eW]
  try ring

theorem gen_eq_8 : (fun ω => ((((((-1 : ℝ) * (e (1 : ℝ) (obs_M ω) (obs_W ω))) + (1 : ℝ)) * ((e (1 : ℝ) (obs_M ω) (obs_W ω)))⁻¹) * (((((-1 : ℝ) * (g (1 : ℝ) (obs_W ω))) + (1 : ℝ)))⁻¹ * (g (1 : ℝ) (obs_W ω))) * (((r (obs_Z ω) (1 : ℝ) (obs_M ω) (obs_W ω)))⁻¹ * (q (obs_Z ω) (1 : ℝ) (obs_W ω)))) * ((((-1 : ℝ) * (c (1 : ℝ) (1 : ℝ) (obs_Z ω) (obs_M ω) (obs_W ω))) + (1 : ℝ)) * ((c (1 : ℝ) (1 : ℝ) (obs_Z ω) (obs_M ω) (obs_W ω)))⁻¹) * ((((-1 : ℝ) * (t (1 : ℝ))) + (1 : ℝ)))⁻¹ * ((g (1 : ℝ) (obs_W ω)))⁻¹)) = wYW := by
  funext ω
  simp only [obs_W, obs_Z, obs_M, t, c, r, g, e, q, WW, ZW, MW, rb_b2r, cW, rW, gW, eW, qW, wYW]
  try ring

theorem gen_eq_9 : (fun ω => (obs_Y ω)) = YW := by
  funext ω
  simp only [obs_Y]
  try ring

theorem gen_eq_10 : (fun ω => (b (1 : ℝ) (obs_Z ω) (obs_M ω) (obs_W ω))) = BW := by
  funext ω
  simp only [obs_W, obs_Z, obs_M, b, WW, ZW, MW, bR, rb_b2r, BW]
  try ring

theorem gen_eq_11 : (fun ω => (((((-1 : ℝ) * (t (1 : ℝ))) + (1 : ℝ)))⁻¹ * ((g (1 : ℝ) (obs_W ω)))⁻¹)) = wUW := by
  funext ω
  simp only [obs_W, t, g, WW, rb_b2r, gW, wUW]
  try ring

theorem gen_eq_12 : (fun ω => (u (obs_Z ω) (obs_W ω))) = UW := by
  funext ω
  simp only [obs_W, obs_Z, u, WW, ZW, uR_b2r, UW]
  try ring

theorem gen_eq_13 : (fun ω => (ubar (obs_W ω))) = UbW := by
  funext ω
  simp only [obs_W, ubar, WW, ubarR_b2r, UbW]
  try ring

theorem gen_eq_14 : (fun ω => (((((-1 : ℝ) * (g (1 : ℝ) (obs_W ω))) + (1 : ℝ)))⁻¹ * ((((-1 : ℝ) * (t (1 : ℝ))) + (1 : ℝ)))⁻¹)) = wVW := by
  funext ω
  simp only [obs_W, t, g, WW, rb_b2r, gW, wVW]
  try ring

theorem gen_eq_15 : (fun ω => (v (obs_M ω) (obs_W ω))) = VW := by
  funext ω
  simp only [obs_W, obs_M, v, WW, MW, vR_b2r, VW]
  try ring

theorem gen_eq_16 : (fun ω => (vbar (obs_W ω))) = VbarW := by
  funext ω
  simp only [obs_W, vbar, WW, vbarR_b2r, VbarW]
  try ring

theorem gen_eq_20 : (fun z x w => b (1 : ℝ) z x w) = bR := by
  funext z x w
  rfl

/-- **The certificate's generated hypothesis is inhabited** at the witness law. -/
theorem generated_law_inhabited :
    TransportLaw P u1 u2 ((t (1 : ℝ))) obs_S (fun ω => (obs_A ω)) (fun ω => (((-1 : ℝ) * (obs_A ω)) + (1 : ℝ))) (fun ω => (c (1 : ℝ) (1 : ℝ) (obs_Z ω) (obs_M ω) (obs_W ω))) (fun ω => (r (obs_Z ω) (1 : ℝ) (obs_M ω) (obs_W ω))) (fun ω => (g (1 : ℝ) (obs_W ω))) (fun ω => (e (1 : ℝ) (obs_M ω) (obs_W ω))) (fun ω => ((((((-1 : ℝ) * (e (1 : ℝ) (obs_M ω) (obs_W ω))) + (1 : ℝ)) * ((e (1 : ℝ) (obs_M ω) (obs_W ω)))⁻¹) * (((((-1 : ℝ) * (g (1 : ℝ) (obs_W ω))) + (1 : ℝ)))⁻¹ * (g (1 : ℝ) (obs_W ω))) * (((r (obs_Z ω) (1 : ℝ) (obs_M ω) (obs_W ω)))⁻¹ * (q (obs_Z ω) (1 : ℝ) (obs_W ω)))) * ((((-1 : ℝ) * (c (1 : ℝ) (1 : ℝ) (obs_Z ω) (obs_M ω) (obs_W ω))) + (1 : ℝ)) * ((c (1 : ℝ) (1 : ℝ) (obs_Z ω) (obs_M ω) (obs_W ω)))⁻¹) * ((((-1 : ℝ) * (t (1 : ℝ))) + (1 : ℝ)))⁻¹ * ((g (1 : ℝ) (obs_W ω)))⁻¹)) (fun ω => (obs_Y ω)) (fun ω => (b (1 : ℝ) (obs_Z ω) (obs_M ω) (obs_W ω))) (fun ω => (((((-1 : ℝ) * (t (1 : ℝ))) + (1 : ℝ)))⁻¹ * ((g (1 : ℝ) (obs_W ω)))⁻¹)) (fun ω => (u (obs_Z ω) (obs_W ω))) (fun ω => (ubar (obs_W ω))) (fun ω => (((((-1 : ℝ) * (g (1 : ℝ) (obs_W ω))) + (1 : ℝ)))⁻¹ * ((((-1 : ℝ) * (t (1 : ℝ))) + (1 : ℝ)))⁻¹)) (fun ω => (v (obs_M ω) (obs_W ω))) (fun ω => (vbar (obs_W ω))) obs_W κZ κM (fun z x w => b (1 : ℝ) z x w) u ubar v vbar := by
  rw [gen_eq_2, gen_eq_3, gen_eq_4, gen_eq_5, gen_eq_6, gen_eq_7, gen_eq_8, gen_eq_9, gen_eq_10, gen_eq_11, gen_eq_12, gen_eq_13, gen_eq_14, gen_eq_15, gen_eq_16, gen_eq_20]
  exact witness_law

#print axioms rb_b2r
#print axioms generated_law_inhabited

end

end AutoEIF.TransportedMediationWitness.Generated
