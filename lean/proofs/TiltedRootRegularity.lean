/-
JOINT REGULARITY OF A LAW-DEPENDENT SCALAR ESTIMATING EQUATION ALONG AN AFFINE
TILT -- the hypothesis the scalar implicit-function adapter
`ImplicitScalarSourcePath.hasDerivAt_selectedRoot` consumes.

A library lemma, not a certificate.

WHAT THIS FILE SUPPLIES. `ImplicitScalarSourcePath.hasDerivAt_selectedRoot` consumes
`HasStrictFDerivAt F L (t₀, θ₀)` for the JOINT equation and gives back the
derivative of the selected root. This file produces that hypothesis for a
moving-law estimating equation.

THE SHAPE, AND WHY IT IS GENERAL. For any estimating function `U : ℝ → Ω → ℝ`
(parameter, observation) and any bounded score `s`, the affine tilt
`dP_t/dP = 1 + t·s` makes the equation EXACTLY affine in the path time:

    F (t, θ) = ∫ U θ dP_t = (∫ U θ dP) + t · (∫ U θ · s dP) = G θ + t · H θ

-- that identity is `PsiDeriv.psiMean_affine` and is recorded below as
`integral_affinePath_eq_tilt`. So the joint regularity question reduces to a
question about TWO scalar functions of the parameter: the baseline equation `G`
and its score-weighted sibling `H`. There is no indicator, no quantile and no
density anywhere in this file; those are one instantiation of `U`.

WHAT IS ASSUMED ABOUT EACH, AND WHY THE ASYMMETRY IS THE POINT.

* `G` must be STRICTLY differentiable at the root, with nonzero derivative.
  That is unavoidable: it is the invertibility of the parameter partial, i.e.
  the thing that makes the root locally unique and the parameter differentiable
  at all.
* `H` needs only to be LOCALLY LIPSCHITZ near the root. It does NOT need to be
  differentiable.

The asymmetry is load-bearing, not an economy. `H` depends on the perturbation
direction `s`, which ranges over a tangent space; assuming `H` differentiable
would assume regularity of `θ ↦ ∫ U θ · s dP` for every admissible score, which
is a restriction on the MODEL dressed up as a restriction on the parameter. The
Lipschitz hypothesis, by contrast, follows from a locally bounded baseline
equation together with a bounded score -- facts the affine-path machinery already
has. Deriving the joint strict derivative from `HasStrictDerivAt H b θ₀` would be
a shorter proof via Mathlib's product rule; it would also be the wrong theorem.

WHY THE LIPSCHITZ HYPOTHESIS SUFFICES. Write the two-point remainder of
`F (t, θ) = G θ + t·H θ` at the baseline `(0, θ₀)` as

    [G θ − G θ' − a(θ−θ')] + (t−t')(H θ − H θ₀) + t'(H θ − H θ').

The first bracket is `o` by strict differentiability of `G`. The second carries
the factor `H θ − H θ₀`, which tends to zero. The third carries the factor `t'`,
which tends to zero -- and ONLY there is `H`'s modulus of continuity needed, so a
Lipschitz bound is enough. This is why the baseline time must be the untilted
law: at `t₀ ≠ 0` the third term would need `H` differentiable.

WHAT IS NOT PROVED HERE. That `F` is the actual moving-law equation of any
statistical functional; that the selected branch is the right root; that the
resulting derivative is the efficient influence function; and -- the obligation
left to the user of this lemma -- that `G` really is strictly differentiable at the root. For
a cumulative-distribution-shaped `U` the latter follows from the integral
representation of the baseline equation plus continuity of its density at the
root, but that bridge is not in this file.
-/
import AutoEIF.ImplicitScalarSourcePath
import AutoEIF.PsiDeriv

open MeasureTheory

namespace AutoEIF.TiltedRootRegularity

/-! ## The candidate joint derivative -/

/-- The joint derivative of `F (t, θ) = G θ + t·H θ` at `(0, θ₀)`: the time
partial is `H θ₀` and the parameter partial is `a = G'(θ₀)`. -/
noncomputable def tiltedDeriv (a b : ℝ) : (ℝ × ℝ) →L[ℝ] ℝ :=
  b • (ContinuousLinearMap.fst ℝ ℝ ℝ) + a • (ContinuousLinearMap.snd ℝ ℝ ℝ)

theorem tiltedDeriv_apply (a b : ℝ) (p : ℝ × ℝ) :
    tiltedDeriv a b p = b * p.1 + a * p.2 := by
  simp [tiltedDeriv, ContinuousLinearMap.add_apply,
    ContinuousLinearMap.smul_apply, ContinuousLinearMap.coe_fst',
    ContinuousLinearMap.coe_snd', smul_eq_mul]

theorem tiltedDeriv_apply_sub (a b : ℝ) (p q : ℝ × ℝ) :
    tiltedDeriv a b (p - q) = b * (p.1 - q.1) + a * (p.2 - q.2) := by
  rw [tiltedDeriv_apply]
  simp [Prod.fst_sub, Prod.snd_sub]

theorem tiltedDeriv_time (a b : ℝ) : tiltedDeriv a b (1, 0) = b := by
  simp [tiltedDeriv_apply]

theorem tiltedDeriv_parameter (a b : ℝ) : tiltedDeriv a b (0, 1) = a := by
  simp [tiltedDeriv_apply]

/-! ## Strict differentiability of the baseline equation, spelled out -/

/-- `G` is strictly differentiable at `θ₀` with derivative `a`, written as the
two-point remainder bound rather than as `HasStrictDerivAt`.

Spelled out: this is the one hypothesis a statistical application must
discharge, so the limit being taken is written explicitly.
`strictRemainderBound_of_hasStrictDerivAt` below shows it is exactly Mathlib's
notion, so writing it this way is equivalent. -/
def StrictRemainderBound (G : ℝ → ℝ) (a θ₀ : ℝ) : Prop :=
  ∀ c : ℝ, 0 < c → ∀ᶠ p : ℝ × ℝ in nhds (θ₀, θ₀),
    |G p.1 - G p.2 - a * (p.1 - p.2)| ≤ c * |p.1 - p.2|

theorem strictRemainderBound_of_hasStrictDerivAt {G : ℝ → ℝ} {a θ₀ : ℝ}
    (hG : HasStrictDerivAt G a θ₀) : StrictRemainderBound G a θ₀ := by
  intro c hc
  have h := hG.hasStrictFDerivAt.isLittleO.bound hc
  filter_upwards [h] with p hp
  have e : (ContinuousLinearMap.toSpanSingleton ℝ a) (p.1 - p.2)
      = a * (p.1 - p.2) := by
    rw [ContinuousLinearMap.toSpanSingleton_apply, smul_eq_mul, mul_comm]
  rw [Real.norm_eq_abs, Real.norm_eq_abs, e] at hp
  exact hp

/-! ## The joint regularity lemma -/

/-- **The joint strict Frechet derivative of a tilted estimating equation.**

`G` strictly differentiable at the root, `H` merely Lipschitz on a neighbourhood
of it, and the joint equation `F (t, θ) = G θ + t·H θ` is strictly Frechet
differentiable at the untilted baseline `(0, θ₀)` with derivative
`tiltedDeriv a (H θ₀)`.

This is stated exactly so that `hasDerivAt_selectedRoot` consumes it directly:
its `hF` argument is this conclusion, its `hθ` argument is `a ≠ 0` through
`tiltedDeriv_parameter`, and the rate it returns is `-(H θ₀)/a` through
`tiltedDeriv_time`. -/
theorem hasStrictFDerivAt_tiltedEquation
    {G H : ℝ → ℝ} {θ₀ a K ε : ℝ}
    (hG : StrictRemainderBound G a θ₀) (hε : 0 < ε) (hK : 0 ≤ K)
    (hH : ∀ u v : ℝ, |u - θ₀| < ε → |v - θ₀| < ε → |H u - H v| ≤ K * |u - v|) :
    HasStrictFDerivAt (fun p : ℝ × ℝ => G p.2 + p.1 * H p.2)
      (tiltedDeriv a (H θ₀)) (0, θ₀) := by
  apply HasStrictFDerivAt.of_isLittleO
  rw [Asymptotics.isLittleO_iff]
  intro c hc
  have hc3 : (0 : ℝ) < c / 3 := by positivity
  have hKpos : (0 : ℝ) < K + 1 := by linarith
  have hKne : (K : ℝ) + 1 ≠ 0 := ne_of_gt hKpos
  set δ : ℝ := min ε (c / (3 * (K + 1))) with hδdef
  have hδpos : 0 < δ := lt_min hε (by positivity)
  have hδε : δ ≤ ε := min_le_left _ _
  have hKδ : K * δ ≤ c / 3 := by
    have hb1 : K * δ ≤ (K + 1) * δ := by nlinarith [hδpos.le]
    have hb2 : (K + 1) * δ ≤ (K + 1) * (c / (3 * (K + 1))) :=
      mul_le_mul_of_nonneg_left (min_le_right _ _) hKpos.le
    have hb3 : (K + 1) * (c / (3 * (K + 1))) = c / 3 := by
      field_simp
    linarith
  -- the untilted strict remainder bound, pulled back to the paired filter
  have hρ : Filter.Tendsto (fun Q : (ℝ × ℝ) × (ℝ × ℝ) => (Q.1.2, Q.2.2))
      (nhds (((0 : ℝ), θ₀), ((0 : ℝ), θ₀))) (nhds (θ₀, θ₀)) :=
    ((continuous_snd.comp continuous_fst).prodMk
      (continuous_snd.comp continuous_snd)).tendsto _
  have hA := hρ.eventually (hG (c / 3) hc3)
  -- the three coordinates that have to be small
  have h1 : Filter.Tendsto (fun Q : (ℝ × ℝ) × (ℝ × ℝ) => Q.1.2)
      (nhds (((0 : ℝ), θ₀), ((0 : ℝ), θ₀))) (nhds θ₀) :=
    (continuous_snd.comp continuous_fst).tendsto _
  have h2 : Filter.Tendsto (fun Q : (ℝ × ℝ) × (ℝ × ℝ) => Q.2.2)
      (nhds (((0 : ℝ), θ₀), ((0 : ℝ), θ₀))) (nhds θ₀) :=
    (continuous_snd.comp continuous_snd).tendsto _
  have h3 : Filter.Tendsto (fun Q : (ℝ × ℝ) × (ℝ × ℝ) => Q.2.1)
      (nhds (((0 : ℝ), θ₀), ((0 : ℝ), θ₀))) (nhds (0 : ℝ)) :=
    (continuous_fst.comp continuous_snd).tendsto _
  have e1 : ∀ᶠ Q : (ℝ × ℝ) × (ℝ × ℝ) in
      nhds (((0 : ℝ), θ₀), ((0 : ℝ), θ₀)), |Q.1.2 - θ₀| < δ := by
    filter_upwards [h1 (Metric.ball_mem_nhds θ₀ hδpos)] with Q hQ
    simpa [Metric.mem_ball, Real.dist_eq] using hQ
  have e2 : ∀ᶠ Q : (ℝ × ℝ) × (ℝ × ℝ) in
      nhds (((0 : ℝ), θ₀), ((0 : ℝ), θ₀)), |Q.2.2 - θ₀| < δ := by
    filter_upwards [h2 (Metric.ball_mem_nhds θ₀ hδpos)] with Q hQ
    simpa [Metric.mem_ball, Real.dist_eq] using hQ
  have e3 : ∀ᶠ Q : (ℝ × ℝ) × (ℝ × ℝ) in
      nhds (((0 : ℝ), θ₀), ((0 : ℝ), θ₀)), |Q.2.1| < δ := by
    filter_upwards [h3 (Metric.ball_mem_nhds (0 : ℝ) hδpos)] with Q hQ
    simpa [Metric.mem_ball, Real.dist_eq] using hQ
  filter_upwards [hA, e1, e2, e3] with Q hQA hQ1 hQ2 hQ3
  -- the Prod norm dominates each coordinate difference
  have hnorm : ‖Q.1 - Q.2‖ = max |Q.1.1 - Q.2.1| |Q.1.2 - Q.2.2| := rfl
  have hfst : |Q.1.1 - Q.2.1| ≤ ‖Q.1 - Q.2‖ := by rw [hnorm]; exact le_max_left _ _
  have hsnd : |Q.1.2 - Q.2.2| ≤ ‖Q.1 - Q.2‖ := by rw [hnorm]; exact le_max_right _ _
  have hNnn : (0 : ℝ) ≤ ‖Q.1 - Q.2‖ := norm_nonneg _
  -- the three pieces
  have hHθ : |H Q.1.2 - H θ₀| ≤ c / 3 := by
    have hlip := hH Q.1.2 θ₀ (lt_of_lt_of_le hQ1 hδε) (by simpa using hε)
    have hstep : K * |Q.1.2 - θ₀| ≤ K * δ :=
      mul_le_mul_of_nonneg_left hQ1.le hK
    linarith
  have hH2 : |H Q.1.2 - H Q.2.2| ≤ K * |Q.1.2 - Q.2.2| :=
    hH Q.1.2 Q.2.2 (lt_of_lt_of_le hQ1 hδε) (lt_of_lt_of_le hQ2 hδε)
  have hb4 : |Q.2.1| * K ≤ c / 3 :=
    calc |Q.2.1| * K ≤ δ * K := mul_le_mul_of_nonneg_right hQ3.le hK
      _ = K * δ := mul_comm _ _
      _ ≤ c / 3 := hKδ
  have hterm1 : |G Q.1.2 - G Q.2.2 - a * (Q.1.2 - Q.2.2)| ≤ c / 3 * ‖Q.1 - Q.2‖ :=
    le_trans hQA (mul_le_mul_of_nonneg_left hsnd hc3.le)
  have hterm2 : |(Q.1.1 - Q.2.1) * (H Q.1.2 - H θ₀)| ≤ c / 3 * ‖Q.1 - Q.2‖ := by
    rw [abs_mul]
    calc |Q.1.1 - Q.2.1| * |H Q.1.2 - H θ₀| ≤ ‖Q.1 - Q.2‖ * (c / 3) :=
          mul_le_mul hfst hHθ (abs_nonneg _) hNnn
      _ = c / 3 * ‖Q.1 - Q.2‖ := mul_comm _ _
  have hterm3 : |Q.2.1 * (H Q.1.2 - H Q.2.2)| ≤ c / 3 * ‖Q.1 - Q.2‖ := by
    rw [abs_mul]
    calc |Q.2.1| * |H Q.1.2 - H Q.2.2|
        ≤ |Q.2.1| * (K * |Q.1.2 - Q.2.2|) :=
          mul_le_mul_of_nonneg_left hH2 (abs_nonneg _)
      _ = |Q.2.1| * K * |Q.1.2 - Q.2.2| := by ring
      _ ≤ c / 3 * ‖Q.1 - Q.2‖ :=
          mul_le_mul hb4 hsnd (abs_nonneg _) hc3.le
  -- the exact algebraic decomposition of the two-point remainder
  have hgoal : (fun p : ℝ × ℝ => G p.2 + p.1 * H p.2) Q.1
        - (fun p : ℝ × ℝ => G p.2 + p.1 * H p.2) Q.2
        - tiltedDeriv a (H θ₀) (Q.1 - Q.2)
      = (G Q.1.2 - G Q.2.2 - a * (Q.1.2 - Q.2.2))
        + (Q.1.1 - Q.2.1) * (H Q.1.2 - H θ₀)
        + Q.2.1 * (H Q.1.2 - H Q.2.2) := by
    rw [tiltedDeriv_apply_sub]
    ring
  -- The triangle inequality is applied through `abs_le` rather than through a
  -- three-term `abs_add` lemma: the right-hand side is split into three equal
  -- parts FIRST, so every inequality `linarith` sees is linear in the single
  -- atom `c / 3 * ‖Q.1 - Q.2‖`.
  rw [hgoal, Real.norm_eq_abs]
  have hsplit : c * ‖Q.1 - Q.2‖
      = c / 3 * ‖Q.1 - Q.2‖ + c / 3 * ‖Q.1 - Q.2‖ + c / 3 * ‖Q.1 - Q.2‖ := by
    ring
  rw [hsplit, abs_le]
  have d1 := abs_le.mp hterm1
  have d2 := abs_le.mp hterm2
  have d3 := abs_le.mp hterm3
  exact ⟨by linarith [d1.1, d2.1, d3.1], by linarith [d1.2, d2.2, d3.2]⟩

/-! ## Feeding the implicit-function adapter -/

/-- **The selected root of a tilted estimating equation is differentiable at the
untilted law**, with derivative `-(H θ₀)/a`.

Everything the adapter demands is produced here: the joint strict
derivative from `hasStrictFDerivAt_tiltedEquation`, the invertible parameter
partial from `a ≠ 0`, and the baseline root from `G θ₀ = 0`. Continuity of the
selected branch and its baseline value remain explicit obligations -- they
identify WHICH root germ is being differentiated and may not be dropped. -/
theorem hasDerivAt_selectedRoot_of_tilt
    {G H : ℝ → ℝ} {θ₀ a K ε : ℝ}
    (hG : StrictRemainderBound G a θ₀) (ha : a ≠ 0)
    (hε : 0 < ε) (hK : 0 ≤ K)
    (hH : ∀ u v : ℝ, |u - θ₀| < ε → |v - θ₀| < ε → |H u - H v| ≤ K * |u - v|)
    (hzero : G θ₀ = 0)
    (q : ℝ → ℝ) (hq : ContinuousAt q 0) (hq₀ : q 0 = θ₀)
    (hroot : ∀ᶠ t in nhds (0 : ℝ), G (q t) + t * H (q t) = 0) :
    HasDerivAt q (-(H θ₀) / a) 0 := by
  have hF := hasStrictFDerivAt_tiltedEquation hG hε hK hH
  have hθ : tiltedDeriv a (H θ₀) (0, 1) ≠ 0 := by
    rw [tiltedDeriv_parameter]; exact ha
  have hbase : (fun p : ℝ × ℝ => G p.2 + p.1 * H p.2) (0, θ₀) = 0 := by
    simpa using hzero
  have h := AutoEIF.ImplicitScalarSourcePath.hasDerivAt_selectedRoot
    (fun p : ℝ × ℝ => G p.2 + p.1 * H p.2) (tiltedDeriv a (H θ₀)) 0 θ₀
    hF hθ hbase q hq hq₀ hroot
  rw [tiltedDeriv_time, tiltedDeriv_parameter] at h
  exact h

/-! ## The measure-theoretic bridge to the `G θ + t · H θ` shape -/

/-- The moving-law estimating equation along the affine tilt IS affine in the
path time. `G θ := ∫ U θ dP` and `H θ := ∫ U θ · s dP`; the shape the regularity
lemma above is stated for is therefore not an assumption about the problem but
an identity, namely `PsiDeriv.psiMean_affine` at `Y := U θ`.

`U` is an arbitrary parameter-indexed estimating function. Nothing here is about
indicators, quantiles or densities. -/
theorem integral_affinePath_eq_tilt
    {Ω : Type*} [MeasurableSpace Ω] (P : Measure Ω) [IsProbabilityMeasure P]
    (U : ℝ → Ω → ℝ) (s : Ω → ℝ) {M : ℝ} (hM : 0 < M)
    (hb : ∀ ω, |s ω| ≤ M) (hs : Measurable s)
    (hU : ∀ θ, Integrable (U θ) P)
    (hUs : ∀ θ, Integrable (fun ω => U θ ω * s ω) P)
    {t : ℝ} (ht : |t| < 1 / M) (θ : ℝ) :
    (∫ ω, U θ ω ∂(AutoEIF.PsiDeriv.affinePath P s t))
      = (∫ ω, U θ ω ∂P) + t * ∫ ω, U θ ω * s ω ∂P :=
  AutoEIF.PsiDeriv.psiMean_affine P (U θ) s t (hU θ) (hUs θ)
    (fun ω => (AutoEIF.PsiDeriv.affine_density_pos hM hb ht ω).le)
    ((measurable_const.add (measurable_const.mul hs)).ennreal_ofReal)

#print axioms strictRemainderBound_of_hasStrictDerivAt
#print axioms hasStrictFDerivAt_tiltedEquation
#print axioms hasDerivAt_selectedRoot_of_tilt
#print axioms integral_affinePath_eq_tilt

end AutoEIF.TiltedRootRegularity
