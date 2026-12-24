-- CoxScoreRoot.lean verbatim (+4 imports), then the strictness law; tests/test_cox_score_root_implicit.py checks the inclusion byte for byte.
/-
# The analytic core of the Cox partial-likelihood root on the hazard-ratio scale

This route states the Cox coefficient through the hazard ratio `w = e^β`, as the root of the
population partial-likelihood score. With `O = (T, Δ, X)`, `Δ ∈ {0, 1}` and the CLOSED
risk set `1{T ≥ t}` (SymPy `Heaviside(T − t, 1)`, the renderer's `Step`):

    S_k(t; w) = E[X^k w^X 1{T ≥ t}]                       (k = 0, 1, 2),
    Ψ(w)      = E[Δ (X − S₁(T; w)/S₀(T; w))],           the target `w₀` solves Ψ(w₀) = 0,
    U(O)      = Δ (X − S₁(T)/S₀(T)),                     S_k = S_k(·; w₀),
    κ(t, x)   = E_{O'}[−Δ' x w₀^x 1{T' ≤ t}/S₀(T') + Δ' w₀^x S₁(T') 1{T' ≤ t}/S₀(T')²]
              = −w₀^x Σ_{s ≤ t} (x − S₁(s)/S₀(s)) dΛ₀(s),  dΛ₀(s) = P(Δ = 1, T = s)/S₀(s),
    ρ         = U + κ(T, X),
    A         = Ψ'(w₀) = E[−Δ S₂(T)/(w₀ S₀(T)) + Δ S₁(T)²/(w₀ S₀(T)²)] = −I_β / w₀,
    I_β       = E[Δ (S₂/S₀ − (S₁/S₀)²)(T)],
    φ_w       = −ρ / A = w₀ ρ / I_β = w₀ φ_β.

`κ` is the risk-set nuisances' contribution to the derivative of `P ↦ E_P[U(O; w₀, P)]`
(the score depends on `P` through `S₀`, `S₁`); it is the "compensator" expectation
the derivation prints, with the observation's `(T*, X*)` held inside.

## The hypotheses (`CoxLaw`, §3) -- all about the law and the registered symbols

`T`, `Δ`, `X` measurable; `Δ ∈ {0,1}` a.s.; `w₀ > 0`; each registered nuisance symbol IS
its definition (`S0_def`, `S1_def`, `S2_def`: the risk-set moments at `w₀`; `κ_def`: the
compensator expectation as printed); the risk set at every observed time is bounded away
from zero (`risk_lb`, the declared assumption "S0 bounded away from zero on the observation window");
`root` (the estimating-equation route's `hroot`) is `E[U] = 0` for the registered `S₀`, `S₁` -- with their
definitions, `w₀` is a root of the score functional (`scoreFun_root`); the information is
nonsingular (`info_ne`); and three MOMENT conditions on the covariate's law, aligned with
the reference paper, Andersen & Gill (1982), in place of a bounded covariate:

* `ag_moments` -- their Condition D in population form: for some `0 < ε < w₀`,
  `E[(1 + X²)((w₀ − ε)^X + (w₀ + ε)^X)] < ∞`. As `v ↦ v^x` is monotone for fixed `x`, the
  two endpoints dominate every `v ∈ [w₀ − ε, w₀ + ε]`, so this says that
  `s^(j)(v, t) = E[X^j v^X 1{T ≥ t}]`, `j = 0, 1, 2`, are bounded on a neighbourhood of
  `β₀ = log w₀`, uniformly in `t`;
* `DX_L2` -- `E[Δ X²] < ∞` (the covariate at the observed EVENTS; no second moment of `X`
  is assumed on censored observations), and `exp_L2` -- `E[(1 + X²) w₀^{2X}] < ∞`. The
  certificate is in the NONPARAMETRIC model: the score `U = Δ(X − S₁/S₀(T))` is in `L²`
  exactly when `Δ X` is (`S₁/S₀` is bounded at the observed times), and the compensator
  `κ(T, X) = w₀^X (a(T) − X b(T))` (`a`, `b` bounded) once `(1 + X²) w₀^{2X}` is
  integrable -- essentially only then: for `|x| ≥ 2K/c`, `|κ(t, x)| ≥ w₀^x |x| Λ₀(t)/2`,
  so `exp_L2` can fail only where `Λ₀(T) = 0` (before the first event). Andersen and Gill
  obtain the variance from the proportional-hazards martingale structure, which is not
  assumed here.

No field mentions a candidate, an influence function, a tangent space or efficiency; the
moment fields are moments of the covariate's law, and `ρ ∈ L²`, `E[ρ] = 0`, `E[κ] = 0`
are PROVED. The map from Andersen & Gill's conditions to the fields:

    Andersen & Gill (1982)                  CoxLaw
    A    ∫ λ₀ < ∞                           not needed: population statement (the
                                            population cumulative hazard is ≤ 1/c
                                            by `risk_lb`)
    B    asymptotic stability of S^(j)      not needed: sample-level
    C    Lindeberg condition                not needed: sample-level
    D    s^(0), s^(1), s^(2) bounded        `ag_moments`
         near β₀
    D    s^(1) = ∂s^(0), s^(2) = ∂s^(1)     PROVED: `hasDerivAt_riskMoment` (k ≤ 1)
    D    s^(0) bounded away from zero       `risk_lb` (at β₀ and the observed times;
                                            carried to a neighbourhood of β₀:
                                            `riskMoment_zero_ge`, PROVED)
    D    Σ positive definite                `info_ne` (scalar `X`: `Σ = I_β ≥ 0`, so
                                            `I_β ≠ 0` is `Σ > 0`)
    --   (variance outside the PH model)    `DX_L2`, `exp_L2`

The bounded covariate `|X| ≤ B` a.s. (van der Vaart's simplifying assumption, `X_bdd`)
implies `ag_moments`, `DX_L2` and `exp_L2` (`of_bounded_covariate`); `E[X²] < ∞`
(`X_L2 : MemLp X 2 P`) implies `DX_L2` (`DX_L2_of_X_L2`); so every law satisfying either
of those stronger hypotheses is a law of `CoxLaw`.
The `X²`-only form of Condition D implies `ag_moments` (`ag_moments_of_sq`), so its
`k = 0` term is not an extra assumption.

## What is proved here, from those hypotheses alone

* `hasDerivAt_riskMoment` -- `∂_w S_k(t; w) = S_{k+1}(t; w)/w` near `w₀`, for `k ≤ 1`
  (differentiation under the integral, dominated by the AG envelope); `exists_nbhd`
  packages the neighbourhood: every `|S_k(t; v)|`, `k ≤ 2`, bounded by one constant;
  `riskMoment_zero_ge` -- the risk set stays above `c/2` near `w₀`, uniformly at the
  observed times (Lipschitz in `v`, uniformly in `t`);
* **`hasDerivAt_scoreFun`** -- the JACOBIAN BINDING: the estimand's own score functional
  `w ↦ Ψ(w)` (built from the definitions of `S_k`, not from any symbol) has derivative
  `A` = the printed information expression at `w₀`; `deriv_scoreFun`,
  `jacobian_eq_neg_information_div` (`A = −I_β/w₀`), `jacobian_ne_zero`,
  `jacobian_unique`, `wrong_sign_not_derivative`;
* `kappa_integral` -- `E[κ(T, X)] = 0` (Fubini on `P ⊗ P` and the definitions of `S₀`,
  `S₁`); `kappaAt_memLp` -- `κ(T, X) ∈ L²` (`|κ(t, x)| ≤ w₀^x (K/c + |x|)/c`);
  `scoreU_memLp`;
* `rho_integral` -- `E[ρ] = 0` (root + the above), `rho_memLp`;
* `hRepr` is defined as `−ρ / deriv Ψ w₀` -- Mathlib's derivative of the estimand's
  score functional, so no CAS-supplied Jacobian enters the representer; `hRepr_eq`
  (= `−ρ/A` with the printed `A`), `hRepr_eq_w_mul_beta` (`φ_w = w₀ · ρ/I_β`);
* `hRepr_memLp`, `hRepr_integral`, `centring_constant_unique` (`E[φ − c] = 0 ↔ c = 0`:
  the derivation's choice of no centring constant is forced), `representation`;
* `printed_fraction_ae_eq` -- the single fraction the derivation prints,
  `(−Δ X S₀(T) + Δ S₁(T) − κ(T, X) S₀(T)) / (A S₀(T))`, equals `hRepr` ALMOST SURELY
  (and only a.s.: on `{S₀(T) = 0}` Lean's `x/0 = 0` differs);
* §5, THE DISTRIBUTION DERIVATIVE, along the tilted laws `dP_τ = (1 + τ s) dP` (`s`
  bounded, measurable) at the fixed `w₀`: `hasDerivAt_tiltMoment` (the risk-set nuisance
  derivatives), `compensator_fubini`, **`hasDerivAt_tiltScoreFun`** and
  `hasDerivAt_scoreFun_tiltLaw` (the estimand's score functional, differentiated through
  the outer expectation AND the risk sets, has derivative `⟪U + κ(T, X), s⟫`),
  **`rho_unique_distribution_derivative`** (this pins `ρ` almost surely: a dropped,
  open-boundary or otherwise wrong compensator is not the derivative),
  **`representer_ift_binding`** (`⟪hRepr, s⟫ = −∂_τΨ(P_τ; w₀) / ∂_wΨ(P; w₀)`, both
  partial derivatives computed here), `tiltLaw_integral`, `tiltLaw_isProbabilityMeasure`,
  `tiltScoreFun_eq_scoreFun_tiltLaw`;
* §6, `cox_score_root_isEIF` -- the StatLean adapter: the candidate is the efficient
  influence function of `⟪hRepr, ·⟫` on the full tangent space `L²₀(P)`.

## Scope -- `docs/trust-model.md`

Lean verification begins at the compiled derivative: the certificate's statement is
relative to `⟪hRepr, ·⟫`. Beyond that requirement this prelude binds the compiled
derivative independently: the Jacobian is Mathlib's `deriv` of the estimand's score
functional (`hasDerivAt_scoreFun`), and `κ` is the distribution derivative of the score
through the risk sets (`hasDerivAt_tiltScoreFun`, `rho_unique_distribution_derivative`).
NOT proved: the implicit-function step itself (that `−∂_τΨ/∂_wΨ` is the derivative of
the root `τ ↦ w(P_τ)`), and pathwise differentiability along paths other than the
bounded affine tilts (cf. `lean/proofs/PsiDeriv.lean`).
-/
import StatLean.AsymptoticStatistics.Core.EIF
import Mathlib.MeasureTheory.Integral.Prod
import Mathlib.MeasureTheory.Integral.Bochner.ContinuousLinearMap
import Mathlib.MeasureTheory.Function.SpecialFunctions.Basic
import Mathlib.Analysis.Calculus.ParametricIntegral
import Mathlib.Analysis.SpecialFunctions.Pow.Deriv
import Mathlib.MeasureTheory.Integral.Bochner.SumMeasure
import Mathlib.MeasureTheory.Measure.Count
import Mathlib.MeasureTheory.Integral.Lebesgue.Countable
import Mathlib.Analysis.SpecificLimits.Basic

open MeasureTheory
open AsymptoticStatistics.Core
open AsymptoticStatistics.Core.Hilbert
open scoped ENNReal InnerProductSpace

namespace AutoEIF.CoxScoreRoot

noncomputable section

/-! ## §1 Elementary real analysis -/

/-- `Heaviside(u, 1) = 1{u ≥ 0}`, spelled as the renderer spells `Step`. -/
def step (u : ℝ) : ℝ := if (0 : ℝ) ≤ u then 1 else 0

theorem step_nonneg (u : ℝ) : 0 ≤ step u := by
  unfold step; split_ifs <;> norm_num

theorem step_le_one (u : ℝ) : step u ≤ 1 := by
  unfold step; split_ifs <;> norm_num

theorem measurable_step : Measurable step := by
  unfold step
  exact Measurable.ite measurableSet_Ici measurable_const measurable_const

theorem rpow_le_exp {v y L M : ℝ} (hv : 0 < v) (hL : |Real.log v| ≤ L) (hy : |y| ≤ M) :
    v ^ y ≤ Real.exp (L * M) := by
  rw [Real.rpow_def_of_pos hv]
  apply Real.exp_le_exp.mpr
  have hL0 : 0 ≤ L := le_trans (abs_nonneg _) hL
  calc Real.log v * y ≤ |Real.log v * y| := le_abs_self _
    _ = |Real.log v| * |y| := abs_mul _ _
    _ ≤ L * M := mul_le_mul hL hy (abs_nonneg _) hL0

/-- For fixed `x`, `v ↦ v^x` is monotone (increasing for `x ≥ 0`, decreasing for
`x ≤ 0`), so on `[a, b] ⊂ (0, ∞)` it is dominated by the two endpoints. -/
theorem rpow_le_endpoints {a b v x : ℝ} (ha : 0 < a) (hav : a ≤ v) (hvb : v ≤ b) :
    v ^ x ≤ a ^ x + b ^ x := by
  have hv : 0 < v := lt_of_lt_of_le ha hav
  have hb : 0 < b := lt_of_lt_of_le hv hvb
  have h1 := (Real.rpow_pos_of_pos ha x).le
  have h2 := (Real.rpow_pos_of_pos hb x).le
  rcases le_total 0 x with hx | hx
  · have := Real.rpow_le_rpow hv.le hvb hx
    linarith
  · have := Real.rpow_le_rpow_of_nonpos ha hav hx
    linarith

/-- `|x^k| ≤ 1 + x²` for `k ≤ 2`. -/
theorem abs_pow_le_one_add_sq (x : ℝ) {k : ℕ} (hk : k ≤ 2) : |x ^ k| ≤ 1 + x ^ 2 := by
  interval_cases k
  · rw [pow_zero, abs_one]; nlinarith [sq_nonneg x]
  · rw [pow_one]; nlinarith [sq_nonneg (|x| - 1), sq_abs x, abs_nonneg x]
  · rw [abs_of_nonneg (sq_nonneg x)]; linarith

/-- **The Andersen–Gill envelope** on `[w₀ − ε, w₀ + ε]`:
`(1 + x²)((w₀ − ε)^x + (w₀ + ε)^x)`. It dominates `|x^k v^x|` for `k ≤ 2` and every `v`
in the interval (`abs_moment_integrand_le_env`); `ag_moments` says it is integrable. -/
def agEnv (w0 ε x : ℝ) : ℝ := (1 + x ^ 2) * ((w0 - ε) ^ x + (w0 + ε) ^ x)

theorem agEnv_nonneg {w0 ε : ℝ} (hεw : ε < w0) (hε : 0 ≤ ε) (x : ℝ) : 0 ≤ agEnv w0 ε x := by
  unfold agEnv
  have h1 := (Real.rpow_pos_of_pos (by linarith : (0 : ℝ) < w0 - ε) x).le
  have h2 := (Real.rpow_pos_of_pos (by linarith : (0 : ℝ) < w0 + ε) x).le
  exact mul_nonneg (by positivity) (add_nonneg h1 h2)

theorem abs_sub_self_le (w0 : ℝ) {ε : ℝ} (hε : 0 ≤ ε) : |w0 - w0| ≤ ε := by
  rw [sub_self, abs_zero]; exact hε

/-- `|x^k v^x 1{u ≥ 0}| ≤ (1 + x²)(a^x + b^x)` for `k ≤ 2`, `v ∈ [a, b]`, `a > 0`. -/
theorem abs_moment_integrand_le {x v a b : ℝ} {k : ℕ} (hk : k ≤ 2) (ha : 0 < a) (hav : a ≤ v)
    (hvb : v ≤ b) (u : ℝ) :
    |x ^ k * v ^ x * step u| ≤ (1 + x ^ 2) * (a ^ x + b ^ x) := by
  have hv : 0 < v := lt_of_lt_of_le ha hav
  have h1 := abs_pow_le_one_add_sq x hk
  have h2 := rpow_le_endpoints (x := x) ha hav hvb
  have hvx : 0 < v ^ x := Real.rpow_pos_of_pos hv x
  rw [abs_mul, abs_mul, abs_of_pos hvx, abs_of_nonneg (step_nonneg u)]
  calc |x ^ k| * v ^ x * step u ≤ (1 + x ^ 2) * (a ^ x + b ^ x) * 1 :=
        mul_le_mul (mul_le_mul h1 h2 hvx.le (by positivity)) (step_le_one u) (step_nonneg u)
          (mul_nonneg (by positivity) (le_trans hvx.le h2))
    _ = (1 + x ^ 2) * (a ^ x + b ^ x) := mul_one _

/-- The same, on the AG neighbourhood `|v − w₀| ≤ ε < w₀`. -/
theorem abs_moment_integrand_le_env {x v w0 ε : ℝ} (hεw : ε < w0) {k : ℕ} (hk : k ≤ 2)
    (hv : |v - w0| ≤ ε) (u : ℝ) : |x ^ k * v ^ x * step u| ≤ agEnv w0 ε x := by
  obtain ⟨h1, h2⟩ := abs_le.mp hv
  unfold agEnv
  exact abs_moment_integrand_le hk (by linarith) (by linarith) (by linarith) u

/-- At `v = w₀`: `w₀^x ≤ agEnv` and `|x| w₀^x ≤ agEnv`. -/
theorem abs_mul_rpow_le_agEnv {w0 ε x : ℝ} (hε : 0 ≤ ε) (hεw : ε < w0) :
    w0 ^ x ≤ agEnv w0 ε x ∧ |x| * w0 ^ x ≤ agEnv w0 ε x := by
  have hw : 0 < w0 ^ x := Real.rpow_pos_of_pos (by linarith) x
  have h0 := abs_sub_self_le w0 hε
  have h1 := abs_moment_integrand_le_env (x := x) hεw (k := 0) (by norm_num) h0 0
  have h2 := abs_moment_integrand_le_env (x := x) hεw (k := 1) (by norm_num) h0 0
  have hs : step 0 = 1 := by simp [step]
  rw [hs, mul_one, pow_zero, one_mul, abs_of_pos hw] at h1
  rw [hs, mul_one, pow_one, abs_mul, abs_of_pos hw] at h2
  exact ⟨h1, h2⟩

/-- `v^x ≤ v + v⁻¹` for `v > 0`, `|x| ≤ 1`. -/
theorem rpow_le_add_inv {v x : ℝ} (hv : 0 < v) (hx : |x| ≤ 1) : v ^ x ≤ v + v⁻¹ := by
  have hi := inv_pos.mpr hv
  rcases le_total 1 v with h1 | h1
  · have := Real.rpow_le_rpow_of_exponent_le h1 (abs_le.mp hx).2
    rw [Real.rpow_one] at this
    linarith
  · have := Real.rpow_le_rpow_of_exponent_ge hv h1 (abs_le.mp hx).1
    rw [Real.rpow_neg_one] at this
    linarith

theorem rpow_sq_eq {w : ℝ} (hw : 0 < w) (x : ℝ) : (w ^ x) ^ 2 = w ^ (2 * x) := by
  rw [show (2 : ℝ) * x = x * 2 by ring, Real.rpow_mul hw.le, Real.rpow_two]

/-- `|b/a| ≤ B` from `|b| ≤ B a`, `a ≥ 0` (with Lean's `b/0 = 0`). -/
theorem abs_ratio_le {a b B : ℝ} (hB : 0 ≤ B) (ha : 0 ≤ a) (hb : |b| ≤ B * a) :
    |b / a| ≤ B := by
  rcases ha.eq_or_lt with h0 | hpos
  · rw [← h0, div_zero, abs_zero]; exact hB
  · rw [abs_div, abs_of_pos hpos, div_le_iff₀ hpos]; exact hb

/-- `|b/a| ≤ K/c` from `|b| ≤ K` and `a ≥ c > 0`. -/
theorem abs_div_le_div {a b K c : ℝ} (hb : |b| ≤ K) (hc : 0 < c) (ha : c ≤ a) :
    |b / a| ≤ K / c := by
  have hapos : 0 < a := lt_of_lt_of_le hc ha
  rw [abs_div, abs_of_pos hapos]
  exact div_le_div₀ (le_trans (abs_nonneg _) hb) hb hc ha

/-- `|d (x − q)| ≤ |d x| + Q` from `|d| ≤ 1`, `|q| ≤ Q` (the covariate enters only
through `d x`: at the observed events). -/
theorem abs_mul_sub_le {d x q Q : ℝ} (hd : |d| ≤ 1) (hq : |q| ≤ Q) :
    |d * (x - q)| ≤ |d * x| + Q := by
  have h1 : |d * q| ≤ Q := by
    rw [abs_mul]
    calc |d| * |q| ≤ 1 * Q := mul_le_mul hd hq (abs_nonneg _) zero_le_one
      _ = Q := one_mul _
  rw [mul_sub]
  exact le_trans (abs_sub _ _) (add_le_add le_rfl h1)

/-- The algebraic core of the quotient-rule bound: with `a ≥ c > 0`, `|b|, |d| ≤ K`, the
derivative of `b/a` (where `a' = b/v`, `b' = d/v`) is at most `(K/c + (K/c)²)/v`. -/
theorem abs_quot_deriv_le {a b d v K c : ℝ} (hv : 0 < v) (hc : 0 < c) (ha : c ≤ a)
    (hb : |b| ≤ K) (hd : |d| ≤ K) :
    |(d / v * a - b * (b / v)) / a ^ 2| ≤ (K / c + (K / c) ^ 2) / v := by
  have hapos : 0 < a := lt_of_lt_of_le hc ha
  have hv0 : v ≠ 0 := hv.ne'
  have ha0 : a ≠ 0 := hapos.ne'
  have heq : (d / v * a - b * (b / v)) / a ^ 2 = (d / a - (b / a) ^ 2) / v := by
    field_simp
  have hK : 0 ≤ K := le_trans (abs_nonneg b) hb
  have h1 : |d / a| ≤ K / c := by
    rw [abs_div, abs_of_pos hapos]; exact div_le_div₀ hK hd hc ha
  have h2 : |b / a| ≤ K / c := by
    rw [abs_div, abs_of_pos hapos]; exact div_le_div₀ hK hb hc ha
  rw [heq, abs_div, abs_of_pos hv]
  refine div_le_div_of_nonneg_right ?_ hv.le
  calc |d / a - (b / a) ^ 2| ≤ |d / a| + |(b / a) ^ 2| := abs_sub _ _
    _ = |d / a| + |b / a| ^ 2 := by rw [abs_pow]
    _ ≤ K / c + (K / c) ^ 2 := add_le_add h1 (pow_le_pow_left₀ (abs_nonneg _) h2 2)

theorem abs_prod_div_le {d e s r S E R c : ℝ} (hd : |d| ≤ 1) (he0 : 0 ≤ e) (he : e ≤ E)
    (hs0 : 0 ≤ s) (hs : s ≤ 1) (hr : |r| ≤ R) (hc : 0 < c) (hS : c ≤ S) :
    |d * e * s * r / S| ≤ E * R / c := by
  have hSpos : 0 < S := lt_of_lt_of_le hc hS
  have hR : 0 ≤ R := le_trans (abs_nonneg r) hr
  have hE : 0 ≤ E := le_trans he0 he
  rw [abs_div, abs_of_pos hSpos, abs_mul, abs_mul, abs_mul, abs_of_nonneg he0,
    abs_of_nonneg hs0]
  have h2 : |d| * e ≤ 1 * E := mul_le_mul hd he he0 zero_le_one
  have h3 : |d| * e * s ≤ 1 * E * 1 :=
    mul_le_mul h2 hs hs0 (by rw [one_mul]; exact hE)
  have h1 : |d| * e * s * |r| ≤ E * R := by
    calc |d| * e * s * |r| ≤ 1 * E * 1 * R :=
          mul_le_mul h3 hr (abs_nonneg r) (by rw [one_mul, mul_one]; exact hE)
      _ = E * R := by ring
  calc |d| * e * s * |r| / S ≤ E * R / S := div_le_div_of_nonneg_right h1 hSpos.le
    _ ≤ E * R / c := div_le_div_of_nonneg_left (mul_nonneg hE hR) hc hS

/-- The compensator's integrand: with `|d| ≤ 1`, `s₀ ≥ c > 0`, `|s₁| ≤ K` and
`0 ≤ st ≤ 1`, it is at most `w^x (K/c + |x|)/c` in absolute value. -/
theorem abs_comp_integrand_le {d x w s0 s1 st K c : ℝ} (hd : |d| ≤ 1) (hw : 0 < w)
    (hc : 0 < c) (hs0 : c ≤ s0) (hs1 : |s1| ≤ K) (hst0 : 0 ≤ st) (hst1 : st ≤ 1) :
    |-(d * x * w ^ x * st / s0) + d * w ^ x * s1 * st / s0 ^ 2|
      ≤ w ^ x * (K / c + |x|) / c := by
  have hq : |s1 / s0| ≤ K / c := abs_div_le_div hs1 hc hs0
  have hr : |s1 / s0 - x| ≤ K / c + |x| := le_trans (abs_sub _ _) (add_le_add hq le_rfl)
  have heq : -(d * x * w ^ x * st / s0) + d * w ^ x * s1 * st / s0 ^ 2
      = d * w ^ x * st * (s1 / s0 - x) / s0 := by
    ring
  rw [heq]
  exact abs_prod_div_le hd (Real.rpow_pos_of_pos hw x).le le_rfl hst0 hst1 hr hc hs0

/-- **A one-variable Lipschitz bound (mean value theorem).** If `f' = g/v` with `|g| ≤ K`
on `|v − w₀| < ε < w₀`, then `|f v − f w₀| ≤ (2K/w₀)|v − w₀|` on `|v − w₀| < ε/2`. -/
theorem abs_sub_le_of_deriv {f g : ℝ → ℝ} {w0 ε K : ℝ} (hεw : ε < w0)
    (hder : ∀ v, |v - w0| < ε → HasDerivAt f (g v / v) v)
    (hbd : ∀ v, |v - w0| < ε → |g v| ≤ K) {v : ℝ} (hv : |v - w0| < ε / 2) :
    |f v - f w0| ≤ 2 * K / w0 * |v - w0| := by
  have hε : 0 < ε := by have := abs_nonneg (v - w0); linarith
  have hw0 : 0 < w0 := lt_trans hε hεw
  have hK0 : 0 ≤ K := le_trans (abs_nonneg _) (hbd w0 (by rw [sub_self, abs_zero]; exact hε))
  have hderiv : ∀ u ∈ Metric.ball w0 (ε / 2),
      HasDerivWithinAt f (g u / u) (Metric.ball w0 (ε / 2)) u := by
    intro u hu
    rw [Metric.mem_ball, Real.dist_eq] at hu
    exact (hder u (by linarith)).hasDerivWithinAt
  have hbound : ∀ u ∈ Metric.ball w0 (ε / 2), ‖g u / u‖ ≤ 2 * K / w0 := by
    intro u hu
    rw [Metric.mem_ball, Real.dist_eq] at hu
    have hu1 : w0 / 2 < u := by linarith [(abs_lt.mp hu).1]
    have hupos : 0 < u := by linarith
    have hS := hbd u (by linarith)
    rw [Real.norm_eq_abs, abs_div, abs_of_pos hupos]
    calc |g u| / u ≤ K / u := div_le_div_of_nonneg_right hS hupos.le
      _ ≤ K / (w0 / 2) := div_le_div_of_nonneg_left hK0 (half_pos hw0) hu1.le
      _ = 2 * K / w0 := by ring
  have key := (convex_ball w0 (ε / 2)).norm_image_sub_le_of_norm_hasDerivWithin_le hderiv
    hbound (Metric.mem_ball_self (half_pos hε)) (by rw [Metric.mem_ball, Real.dist_eq]; exact hv)
  simpa only [Real.norm_eq_abs] using key

/-- The radius that keeps the Lipschitz change below `c/2`. -/
theorem lipschitz_radius {K w c d : ℝ} (hK : 0 ≤ K) (hw : 0 < w) (hc : 0 < c)
    (hd : d ≤ c * w / (4 * (K + 1))) : 2 * K / w * d ≤ c / 2 := by
  have hw0 : w ≠ 0 := hw.ne'
  have hK1 : K + 1 ≠ 0 := (by linarith : (0 : ℝ) < K + 1).ne'
  have h1 : 2 * K / w * d ≤ 2 * K / w * (c * w / (4 * (K + 1))) :=
    mul_le_mul_of_nonneg_left hd (div_nonneg (mul_nonneg zero_le_two hK) hw.le)
  have h2 : 2 * K / w * (c * w / (4 * (K + 1))) = c / 2 * (K / (K + 1)) := by
    field_simp
    ring
  have h3 : K / (K + 1) ≤ 1 := (div_le_one (by linarith)).mpr (by linarith)
  calc 2 * K / w * d ≤ c / 2 * (K / (K + 1)) := h1.trans h2.le
    _ ≤ c / 2 * 1 := mul_le_mul_of_nonneg_left h3 (by linarith)
    _ = c / 2 := mul_one _

/-! ## §2 The objects -/

section Objects

variable {Ω : Type*} [MeasurableSpace Ω]

/-- The risk-set moments `S_k(t; w) = E_P[X^k w^X 1{T ≥ t}]`, as functions of `w`. -/
def riskMoment (P : Measure Ω) (T X : Ω → ℝ) (k : ℕ) (w t : ℝ) : ℝ :=
  ∫ ω, X ω ^ k * w ^ X ω * step (T ω - t) ∂P

/-- **The estimand's score functional** `Ψ(w) = E_P[Δ (X − S₁(T; w)/S₀(T; w))]`, built
from the DEFINITIONS of the risk sets; the target is its root. -/
def scoreFun (P : Measure Ω) (T Delta X : Ω → ℝ) (w : ℝ) : ℝ :=
  ∫ ω, Delta ω * (X ω - riskMoment P T X 1 w (T ω) / riskMoment P T X 0 w (T ω)) ∂P

/-- The score with the registered symbols: `U = Δ (X − S₁(T)/S₀(T))`. -/
def scoreU (S0 S1 : ℝ → ℝ) (T Delta X : Ω → ℝ) (ω : Ω) : ℝ :=
  Delta ω * (X ω - S1 (T ω) / S0 (T ω))

/-- The compensator's integrand as the derivation prints it, at the held point
`(t, x)` and the integrated observation `ω'`. -/
def compIntegrand (T Delta : Ω → ℝ) (S0 S1 : ℝ → ℝ) (w t x : ℝ) (ω' : Ω) : ℝ :=
  -(Delta ω' * x * w ^ x * step (t - T ω') / S0 (T ω'))
    + Delta ω' * w ^ x * S1 (T ω') * step (t - T ω') / S0 (T ω') ^ 2

/-- `ρ = U + κ(T, X)`: the compiled derivative of the score functional. -/
def rho (S0 S1 : ℝ → ℝ) (κ : ℝ → ℝ → ℝ) (T Delta X : Ω → ℝ) (ω : Ω) : ℝ :=
  scoreU S0 S1 T Delta X ω + κ (T ω) (X ω)

/-- The Jacobian, as the derivation prints it (`Expectation(-Delta*S2(T)/(w*S0(T)) +
Delta*S1(T)**2/(w*S0(T)**2))`). -/
def jacobian (P : Measure Ω) (T Delta : Ω → ℝ) (S0 S1 S2 : ℝ → ℝ) (w : ℝ) : ℝ :=
  ∫ ω, (-(Delta ω * S2 (T ω) / (w * S0 (T ω))) + Delta ω * S1 (T ω) ^ 2 / (w * S0 (T ω) ^ 2)) ∂P

/-- The information `I_β = E[Δ (S₂/S₀ − (S₁/S₀)²)(T)]`. -/
def information (P : Measure Ω) (T Delta : Ω → ℝ) (S0 S1 S2 : ℝ → ℝ) : ℝ :=
  ∫ ω, Delta ω * (S2 (T ω) / S0 (T ω) - (S1 (T ω) / S0 (T ω)) ^ 2) ∂P

/-- **The compiled derivative's representer** `−ρ / Ψ'(w₀)`. The denominator is
Mathlib's `deriv` of the estimand's score functional: no CAS-supplied Jacobian. -/
def hRepr (P : Measure Ω) (T Delta X : Ω → ℝ) (S0 S1 : ℝ → ℝ) (κ : ℝ → ℝ → ℝ) (w0 : ℝ) :
    Ω → ℝ :=
  fun ω => -(rho S0 S1 κ T Delta X ω) / deriv (scoreFun P T Delta X) w0

/-- The candidate with a free centring constant `c`. -/
def candidateRaw (P : Measure Ω) (T Delta X : Ω → ℝ) (S0 S1 : ℝ → ℝ) (κ : ℝ → ℝ → ℝ)
    (w0 c : ℝ) : Ω → ℝ :=
  fun ω => hRepr P T Delta X S0 S1 κ w0 ω - c

/-- The tilted law `dP_τ = (1 + τ s) dP` (a probability law when `|τ| sup|s| ≤ 1` and
`E[s] = 0`: `tiltLaw_isProbabilityMeasure`). -/
def tiltLaw (P : Measure Ω) (s : Ω → ℝ) (τ : ℝ) : Measure Ω :=
  P.withDensity (fun ω => ENNReal.ofReal (1 + τ * s ω))

/-- The risk-set moments of the tilted law at the fixed hazard ratio `w`:
`E_P[X^k w^X 1{T ≥ t} (1 + τ s)]` (`= riskMoment (tiltLaw P s τ) …`:
`tiltMoment_eq_riskMoment_tiltLaw`). -/
def tiltMoment (P : Measure Ω) (T X s : Ω → ℝ) (w : ℝ) (k : ℕ) (t τ : ℝ) : ℝ :=
  ∫ ω, X ω ^ k * w ^ X ω * step (T ω - t) * (1 + τ * s ω) ∂P

/-- The risk-set NUISANCE derivative in the direction `s`: `E_P[X^k w^X 1{T ≥ t} s]`. -/
def tiltDeriv (P : Measure Ω) (T X s : Ω → ℝ) (w : ℝ) (k : ℕ) (t : ℝ) : ℝ :=
  ∫ ω, X ω ^ k * w ^ X ω * step (T ω - t) * s ω ∂P

/-- The estimand's score functional at the FIXED `w`, along the tilted laws:
`E_{P_τ}[Δ (X − S₁^{P_τ}(T; w)/S₀^{P_τ}(T; w))]` (`= scoreFun (tiltLaw P s τ) … w`:
`tiltScoreFun_eq_scoreFun_tiltLaw`). The score depends on the law twice: through the
outer expectation and through the risk sets. -/
def tiltScoreFun (P : Measure Ω) (T Delta X s : Ω → ℝ) (w τ : ℝ) : ℝ :=
  ∫ ω, Delta ω * (X ω - tiltMoment P T X s w 1 (T ω) τ / tiltMoment P T X s w 0 (T ω) τ)
    * (1 + τ * s ω) ∂P

end Objects

/-- At `τ = 0` the tilted moments are the moments of `P`. -/
theorem tiltMoment_zero {Ω : Type*} [MeasurableSpace Ω] (P : Measure Ω) (T X s : Ω → ℝ)
    (w : ℝ) (k : ℕ) (t : ℝ) : tiltMoment P T X s w k t 0 = riskMoment P T X k w t := by
  simp only [tiltMoment, riskMoment, zero_mul, add_zero, mul_one]

/-- `|1 + τ s| ≤ 3/2` and `1/2 ≤ 1 + τ s` when `|s| ≤ M`, `|τ| M ≤ 1/2`. -/
theorem tilt_weight_bounds {τ sv M : ℝ} (hs : |sv| ≤ M) (hτ : |τ| * M ≤ 1 / 2) :
    1 / 2 ≤ 1 + τ * sv ∧ |1 + τ * sv| ≤ 3 / 2 := by
  have h1 : |τ * sv| ≤ 1 / 2 := by
    rw [abs_mul]; exact le_trans (mul_le_mul_of_nonneg_left hs (abs_nonneg τ)) hτ
  have h2 := neg_abs_le (τ * sv)
  have h3 := le_abs_self (τ * sv)
  refine ⟨by linarith, ?_⟩
  rw [abs_le]; constructor <;> linarith

/-- The quotient-rule bound along the tilt: with `a ≥ S/2 > 0`, `|b| ≤ 3B a`,
`|d₀| ≤ M S`, `|d₁| ≤ B M S`, the derivative `(d₁ a − b d₀)/a²` is at most `8BM`. -/
theorem abs_tilt_quot_le {a b d0 d1 S B M : ℝ} (hS : 0 < S) (ha : S / 2 ≤ a)
    (hb : |b| ≤ 3 * B * a) (hd0 : |d0| ≤ M * S) (hd1 : |d1| ≤ B * M * S) (hB : 0 ≤ B)
    (hM : 0 ≤ M) : |(d1 * a - b * d0) / a ^ 2| ≤ 8 * B * M := by
  have hapos : 0 < a := by linarith
  have ha2 : 0 < a ^ 2 := by positivity
  have h3Ba : 0 ≤ 3 * B * a := mul_nonneg (mul_nonneg (by norm_num) hB) hapos.le
  have h1 : |d1 * a| ≤ B * M * S * a := by
    rw [abs_mul, abs_of_pos hapos]; exact mul_le_mul_of_nonneg_right hd1 hapos.le
  have h2 : |b * d0| ≤ (3 * B * a) * (M * S) := by
    rw [abs_mul]; exact mul_le_mul hb hd0 (abs_nonneg _) h3Ba
  have hnum : |d1 * a - b * d0| ≤ 4 * B * M * S * a := by
    calc |d1 * a - b * d0| ≤ |d1 * a| + |b * d0| := abs_sub _ _
      _ ≤ B * M * S * a + (3 * B * a) * (M * S) := add_le_add h1 h2
      _ = 4 * B * M * S * a := by ring
  have key : 0 ≤ 4 * (B * M) * a * (2 * a - S) :=
    mul_nonneg (mul_nonneg (mul_nonneg (by norm_num) (mul_nonneg hB hM)) hapos.le) (by linarith)
  rw [abs_div, abs_of_pos ha2, div_le_iff₀ ha2]
  nlinarith [key, hnum]

/-- The pointwise bound on the `τ`-derivative of the tilted score integrand. -/
theorem abs_tilt_deriv_bound {d q r x y sv B M Q : ℝ} (hd : |d| ≤ 1) (hq : |q| ≤ 8 * B * M)
    (hr : |r| ≤ 3 / 2) (hxy : |d * (x - y)| ≤ Q) (hs : |sv| ≤ M) (hB : 0 ≤ B) (hM : 0 ≤ M) :
    |d * -q * r + d * (x - y) * sv| ≤ 12 * B * M + Q * M := by
  have hQ : 0 ≤ Q := le_trans (abs_nonneg _) hxy
  have e1 : |d * -q * r| ≤ 1 * (8 * B * M) * (3 / 2) := by
    rw [abs_mul, abs_mul, abs_neg]
    exact mul_le_mul (mul_le_mul hd hq (abs_nonneg _) zero_le_one) hr (abs_nonneg _)
      (mul_nonneg zero_le_one (mul_nonneg (mul_nonneg (by norm_num) hB) hM))
  have e2 : |d * (x - y) * sv| ≤ Q * M := by
    rw [abs_mul]
    exact mul_le_mul hxy hs (abs_nonneg _) hQ
  calc |d * -q * r + d * (x - y) * sv| ≤ |d * -q * r| + |d * (x - y) * sv| := abs_add_le _ _
    _ ≤ 1 * (8 * B * M) * (3 / 2) + Q * M := add_le_add e1 e2
    _ = 12 * B * M + Q * M := by ring

/-- **The tilt is a genuine change of law**: integrating against `tiltLaw P s τ` is
integrating against `(1 + τ s) dP`, for `|τ| sup|s| ≤ 1`. -/
theorem tiltLaw_integral {Ω : Type*} [MeasurableSpace Ω] (P : Measure Ω) {s : Ω → ℝ}
    (hs : Measurable s) {τ M : ℝ} (hsM : ∀ᵐ ω ∂P, |s ω| ≤ M) (hτ : |τ| * M ≤ 1)
    (f : Ω → ℝ) : ∫ ω, f ω ∂(tiltLaw P s τ) = ∫ ω, f ω * (1 + τ * s ω) ∂P := by
  have hmeas : Measurable (fun ω => ENNReal.ofReal (1 + τ * s ω)) :=
    (measurable_const.add (measurable_const.mul hs)).ennreal_ofReal
  have hfin : ∀ᵐ ω ∂P, ENNReal.ofReal (1 + τ * s ω) < ⊤ :=
    Filter.Eventually.of_forall fun ω => ENNReal.ofReal_lt_top
  rw [tiltLaw, integral_withDensity_eq_integral_toReal_smul hmeas hfin]
  refine integral_congr_ae ?_
  filter_upwards [hsM] with ω hω
  have h1 : |τ * s ω| ≤ 1 := by
    rw [abs_mul]; exact le_trans (mul_le_mul_of_nonneg_left hω (abs_nonneg τ)) hτ
  have hpos : 0 ≤ 1 + τ * s ω := by
    have := neg_abs_le (τ * s ω); linarith
  show (ENNReal.ofReal (1 + τ * s ω)).toReal • f ω = f ω * (1 + τ * s ω)
  rw [ENNReal.toReal_ofReal hpos, smul_eq_mul, mul_comm]

/-- With `E[s] = 0` the tilt is a probability law. -/
theorem tiltLaw_isProbabilityMeasure {Ω : Type*} [MeasurableSpace Ω] (P : Measure Ω)
    [IsProbabilityMeasure P] {s : Ω → ℝ} (hs : Measurable s) {τ M : ℝ}
    (hsM : ∀ᵐ ω ∂P, |s ω| ≤ M) (hτ : |τ| * M ≤ 1) (hmean : ∫ ω, s ω ∂P = 0) :
    IsProbabilityMeasure (tiltLaw P s τ) := by
  constructor
  have hsint : Integrable s P :=
    Integrable.of_bound hs.aestronglyMeasurable M (hsM.mono fun ω h => by rwa [Real.norm_eq_abs])
  have hint : Integrable (fun ω => 1 + τ * s ω) P := (integrable_const 1).add (hsint.const_mul τ)
  have hnn : 0 ≤ᵐ[P] fun ω => 1 + τ * s ω := by
    filter_upwards [hsM] with ω hω
    have h1 : |τ * s ω| ≤ 1 := by
      rw [abs_mul]; exact le_trans (mul_le_mul_of_nonneg_left hω (abs_nonneg τ)) hτ
    have := neg_abs_le (τ * s ω)
    show (0 : ℝ) ≤ 1 + τ * s ω
    linarith
  rw [tiltLaw, withDensity_apply _ MeasurableSet.univ, Measure.restrict_univ,
    ← ofReal_integral_eq_lintegral_ofReal hint hnn,
    integral_add (integrable_const 1) (hsint.const_mul τ), integral_const_mul, hmean]
  simp

/-- The tilted moments ARE the risk-set moments of the tilted law. -/
theorem tiltMoment_eq_riskMoment_tiltLaw {Ω : Type*} [MeasurableSpace Ω] (P : Measure Ω)
    (T X : Ω → ℝ) {s : Ω → ℝ} (hs : Measurable s) {τ M : ℝ} (hsM : ∀ᵐ ω ∂P, |s ω| ≤ M)
    (hτ : |τ| * M ≤ 1) (w : ℝ) (k : ℕ) (t : ℝ) :
    tiltMoment P T X s w k t τ = riskMoment (tiltLaw P s τ) T X k w t :=
  (tiltLaw_integral P hs hsM hτ (fun ω => X ω ^ k * w ^ X ω * step (T ω - t))).symm

/-- The tilted score functional IS the estimand's score functional at the tilted law. -/
theorem tiltScoreFun_eq_scoreFun_tiltLaw {Ω : Type*} [MeasurableSpace Ω] (P : Measure Ω)
    (T Delta X : Ω → ℝ) {s : Ω → ℝ} (hs : Measurable s) {τ M : ℝ}
    (hsM : ∀ᵐ ω ∂P, |s ω| ≤ M) (hτ : |τ| * M ≤ 1) (w : ℝ) :
    tiltScoreFun P T Delta X s w τ = scoreFun (tiltLaw P s τ) T Delta X w := by
  have hk : ∀ k t, tiltMoment P T X s w k t τ = riskMoment (tiltLaw P s τ) T X k w t :=
    fun k t => tiltMoment_eq_riskMoment_tiltLaw P T X hs hsM hτ w k t
  unfold scoreFun
  rw [tiltLaw_integral P hs hsM hτ]
  simp only [tiltScoreFun, hk]

/-! ### Risk-set moments on the AG neighbourhood (no law hypothesis needed) -/

section Envelope

variable {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω}

theorem riskMoment_zero_nonneg (P : Measure Ω) (T X : Ω → ℝ) {w : ℝ} (hw : 0 < w) (t : ℝ) :
    0 ≤ riskMoment P T X 0 w t :=
  integral_nonneg fun ω => by
    simp only [pow_zero, one_mul]
    exact mul_nonneg (Real.rpow_pos_of_pos hw _).le (step_nonneg _)

/-- `|S_k(t; v)| ≤ ∫ agEnv` for `k ≤ 2` and `|v − w₀| ≤ ε < w₀`, uniformly in `t`. -/
theorem abs_riskMoment_le_env (T : Ω → ℝ) {X : Ω → ℝ} {w0 ε : ℝ} (hεw : ε < w0)
    (hG : Integrable (fun ω => agEnv w0 ε (X ω)) P) {k : ℕ} (hk : k ≤ 2) {v : ℝ}
    (hv : |v - w0| ≤ ε) (t : ℝ) :
    |riskMoment P T X k v t| ≤ ∫ ω, agEnv w0 ε (X ω) ∂P := by
  have key := norm_integral_le_of_norm_le
    (f := fun ω => X ω ^ k * v ^ X ω * step (T ω - t)) hG
    (Filter.Eventually.of_forall fun ω => by
      rw [Real.norm_eq_abs]; exact abs_moment_integrand_le_env hεw hk hv _)
  rw [Real.norm_eq_abs] at key
  exact key

/-- `|E_P[X^k w₀^X 1{T ≥ t} s]| ≤ M ∫ agEnv` for `k ≤ 2` and `|s| ≤ M`. -/
theorem abs_tiltDeriv_le_env (T : Ω → ℝ) {X s : Ω → ℝ} {w0 ε M : ℝ} (hε : 0 ≤ ε)
    (hεw : ε < w0) (hG : Integrable (fun ω => agEnv w0 ε (X ω)) P)
    (hsM : ∀ᵐ ω ∂P, |s ω| ≤ M) (k : ℕ) (hk : k ≤ 2) (t : ℝ) :
    |tiltDeriv P T X s w0 k t| ≤ M * ∫ ω, agEnv w0 ε (X ω) ∂P := by
  have h0 := abs_sub_self_le w0 hε
  have key := norm_integral_le_of_norm_le
    (f := fun ω => X ω ^ k * w0 ^ X ω * step (T ω - t) * s ω) (hG.const_mul M) (by
      filter_upwards [hsM] with ω hsω
      show ‖X ω ^ k * w0 ^ X ω * step (T ω - t) * s ω‖ ≤ M * agEnv w0 ε (X ω)
      rw [Real.norm_eq_abs, abs_mul, mul_comm M]
      exact mul_le_mul (abs_moment_integrand_le_env hεw hk h0 _) hsω (abs_nonneg _)
        (agEnv_nonneg hεw hε _))
  rw [Real.norm_eq_abs, integral_const_mul] at key
  exact key

end Envelope

/-! ## §3 The hypotheses -/

/-- **The law.** `Δ ∈ {0,1}` a.s.; `w₀ > 0`; the registered symbols are their definitions
(`S0_def`, `S1_def`, `S2_def`: the closed risk-set moments at `w₀`; `κ_def`: the
compensator expectation, with the observation's `(t, x)` held); `risk_lb`: the risk set
at every observed time is bounded away from zero; `root`: `w₀` solves the population
partial-likelihood score equation; `info_ne`: the information is nonsingular. The
covariate enters through three moment conditions -- `ag_moments` (Andersen & Gill's
Condition D in population form), `DX_L2` and `exp_L2` (square-integrability of the
covariate at the observed events, `Δ X`, and of `w₀^X`, `X w₀^X`) -- instead of a bound.
Nothing here is about a candidate. -/
structure CoxLaw {Ω : Type*} [MeasurableSpace Ω] (P : Measure Ω) (T Delta X : Ω → ℝ)
    (w0 : ℝ) (S0 S1 S2 : ℝ → ℝ) (κ : ℝ → ℝ → ℝ) : Prop where
  T_meas : Measurable T
  Delta_meas : Measurable Delta
  X_meas : Measurable X
  Delta_bin : ∀ᵐ ω ∂P, Delta ω = 0 ∨ Delta ω = 1
  /-- **Andersen & Gill (1982), Condition D, in population form**: for some `0 < ε < w₀`,
  `E[(1 + X²)((w₀ − ε)^X + (w₀ + ε)^X)] < ∞`. Since `v ↦ v^x` is monotone for fixed `x`,
  this bounds `E[|X|^j v^X 1{T ≥ t}]`, `j ≤ 2`, uniformly in `v ∈ [w₀ − ε, w₀ + ε]` and
  `t`: the risk-set functions `s^(0)`, `s^(1)`, `s^(2)` are bounded near `β₀ = log w₀`. -/
  ag_moments : ∃ ε : ℝ, 0 < ε ∧ ε < w0 ∧
    Integrable (fun ω => (1 + X ω ^ 2) * ((w0 - ε) ^ X ω + (w0 + ε) ^ X ω)) P
  /-- The covariate is square-integrable AT THE OBSERVED EVENTS, `E[Δ X²] < ∞` (so is the
  score `U = Δ(X − S₁/S₀(T))`). Censored observations need no second moment of `X`. -/
  DX_L2 : MemLp (fun ω => Delta ω * X ω) 2 P
  /-- `E[(1 + X²) w₀^{2X}] < ∞` (so the compensator `κ(T, X)` is square-integrable): the
  certificate is in the nonparametric model, where the proportional-hazards martingale
  variance is not available. -/
  exp_L2 : Integrable (fun ω => (1 + X ω ^ 2) * w0 ^ (2 * X ω)) P
  w0_pos : 0 < w0
  S0_def : ∀ t, S0 t = ∫ ω, w0 ^ X ω * step (T ω - t) ∂P
  S1_def : ∀ t, S1 t = ∫ ω, X ω * w0 ^ X ω * step (T ω - t) ∂P
  S2_def : ∀ t, S2 t = ∫ ω, X ω ^ 2 * w0 ^ X ω * step (T ω - t) ∂P
  κ_def : ∀ t x, κ t x = ∫ ω, (-(Delta ω * x * w0 ^ x * step (t - T ω) / S0 (T ω))
      + Delta ω * w0 ^ x * S1 (T ω) * step (t - T ω) / S0 (T ω) ^ 2) ∂P
  risk_lb : ∃ c : ℝ, 0 < c ∧ ∀ᵐ ω ∂P, c ≤ S0 (T ω)
  root : ∫ ω, Delta ω * (X ω - S1 (T ω) / S0 (T ω)) ∂P = 0
  info_ne : ∫ ω, Delta ω * (S2 (T ω) / S0 (T ω) - (S1 (T ω) / S0 (T ω)) ^ 2) ∂P ≠ 0

/-! ### The bounded-covariate hypothesis is a special case; the `k = 0` term is free -/

/-- **The bounded covariate is a special case.** If `|X| ≤ B` a.s. (van der Vaart's
simplifying assumption, `X_bdd`) and `Δ ∈ {0, 1}`, the three moment fields of `CoxLaw`
hold (with `ε = w₀/2`): every law with a bounded covariate is a law of `CoxLaw`. -/
theorem of_bounded_covariate {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω}
    [IsProbabilityMeasure P] {Delta X : Ω → ℝ} (hD : Measurable Delta)
    (hDbin : ∀ᵐ ω ∂P, Delta ω = 0 ∨ Delta ω = 1) (hX : Measurable X) {w0 : ℝ}
    (hw0 : 0 < w0) {B : ℝ} (hB : ∀ᵐ ω ∂P, |X ω| ≤ B) :
    (∃ ε : ℝ, 0 < ε ∧ ε < w0 ∧
      Integrable (fun ω => (1 + X ω ^ 2) * ((w0 - ε) ^ X ω + (w0 + ε) ^ X ω)) P)
    ∧ MemLp (fun ω => Delta ω * X ω) 2 P
    ∧ Integrable (fun ω => (1 + X ω ^ 2) * w0 ^ (2 * X ω)) P := by
  have hsq : ∀ x : ℝ, |x| ≤ B → 1 + x ^ 2 ≤ 1 + B ^ 2 := by
    intro x hx
    have : x ^ 2 ≤ B ^ 2 := by
      rw [← sq_abs]; exact pow_le_pow_left₀ (abs_nonneg _) hx 2
    linarith
  have ha : 0 < w0 - w0 / 2 := by linarith
  have hb : 0 < w0 + w0 / 2 := by linarith
  refine ⟨⟨w0 / 2, half_pos hw0, half_lt_self hw0, ?_⟩, ?_, ?_⟩
  · refine Integrable.of_bound (((measurable_const.add (hX.pow_const 2)).mul
      ((measurable_const.pow hX).add (measurable_const.pow hX))).aestronglyMeasurable)
      ((1 + B ^ 2) * (Real.exp (|Real.log (w0 - w0 / 2)| * B)
        + Real.exp (|Real.log (w0 + w0 / 2)| * B))) ?_
    filter_upwards [hB] with ω hω
    have h1 := Real.rpow_pos_of_pos ha (X ω)
    have h2 := Real.rpow_pos_of_pos hb (X ω)
    rw [Real.norm_eq_abs, abs_of_nonneg (mul_nonneg (by positivity) (add_nonneg h1.le h2.le))]
    exact mul_le_mul (hsq _ hω)
      (add_le_add (rpow_le_exp ha le_rfl hω) (rpow_le_exp hb le_rfl hω))
      (add_nonneg h1.le h2.le) (by positivity)
  · refine MemLp.of_bound (hD.mul hX).aestronglyMeasurable B ?_
    filter_upwards [hB, hDbin] with ω hω hd
    rw [Real.norm_eq_abs]
    rcases hd with e | e
    · rw [e, zero_mul, abs_zero]; exact le_trans (abs_nonneg _) hω
    · rw [e, one_mul]; exact hω
  · refine Integrable.of_bound (((measurable_const.add (hX.pow_const 2)).mul
      (measurable_const.pow (measurable_const.mul hX))).aestronglyMeasurable)
      ((1 + B ^ 2) * Real.exp (|Real.log w0| * (2 * B))) ?_
    filter_upwards [hB] with ω hω
    have h2 : |2 * X ω| ≤ 2 * B := by rw [abs_mul, abs_two]; linarith
    have h1 := Real.rpow_pos_of_pos hw0 (2 * X ω)
    rw [Real.norm_eq_abs, abs_of_nonneg (mul_nonneg (by positivity) h1.le)]
    exact mul_le_mul (hsq _ hω) (rpow_le_exp hw0 le_rfl h2) h1.le (by positivity)

/-- **`X_L2` implies `DX_L2`**: `|Δ X| ≤ |X|` for binary `Δ`, so every law with
`X_L2 : MemLp X 2 P` satisfies `DX_L2`. -/
theorem DX_L2_of_X_L2 {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} {Delta X : Ω → ℝ}
    (hD : Measurable Delta) (hDbin : ∀ᵐ ω ∂P, Delta ω = 0 ∨ Delta ω = 1) (hX : MemLp X 2 P) :
    MemLp (fun ω => Delta ω * X ω) 2 P := by
  refine hX.of_le (hD.aestronglyMeasurable.mul hX.1) ?_
  filter_upwards [hDbin] with ω hd
  rcases hd with e | e
  · simp [e]
  · simp [e]

/-- **The `k = 0` term of `ag_moments` is not an extra assumption.** On a probability
space the `X²`-only form of Condition D implies the form used in `ag_moments`: with
`E(x) = (w₀ − ε)^x + (w₀ + ε)^x` and `C = (w₀ − ε) + (w₀ − ε)⁻¹ + (w₀ + ε) + (w₀ + ε)⁻¹`,
`(1 + x²)E(x) ≤ C + 2x²E(x)` (`E ≤ C` on `|x| ≤ 1`, `E ≤ x²E` on `|x| ≥ 1`). -/
theorem ag_moments_of_sq {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω}
    [IsProbabilityMeasure P] {X : Ω → ℝ} (hX : Measurable X) {w0 ε : ℝ} (hε : 0 < ε)
    (hεw : ε < w0)
    (h2 : Integrable (fun ω => X ω ^ 2 * ((w0 - ε) ^ X ω + (w0 + ε) ^ X ω)) P) :
    Integrable (fun ω => (1 + X ω ^ 2) * ((w0 - ε) ^ X ω + (w0 + ε) ^ X ω)) P := by
  have ha : 0 < w0 - ε := by linarith
  have hb : 0 < w0 + ε := by linarith
  have hai := inv_pos.mpr ha
  have hbi := inv_pos.mpr hb
  have hbound : Integrable (fun ω => ((w0 - ε) + (w0 - ε)⁻¹ + ((w0 + ε) + (w0 + ε)⁻¹))
      + 2 * (X ω ^ 2 * ((w0 - ε) ^ X ω + (w0 + ε) ^ X ω))) P :=
    (integrable_const _).add (h2.const_mul 2)
  refine hbound.mono' (((measurable_const.add (hX.pow_const 2)).mul
    ((measurable_const.pow hX).add (measurable_const.pow hX))).aestronglyMeasurable)
    (Filter.Eventually.of_forall fun ω => ?_)
  have e1 := Real.rpow_pos_of_pos ha (X ω)
  have e2 := Real.rpow_pos_of_pos hb (X ω)
  have hE : 0 ≤ (w0 - ε) ^ X ω + (w0 + ε) ^ X ω := add_nonneg e1.le e2.le
  have hx2 : 0 ≤ X ω ^ 2 * ((w0 - ε) ^ X ω + (w0 + ε) ^ X ω) := mul_nonneg (sq_nonneg _) hE
  rw [Real.norm_eq_abs, abs_of_nonneg (mul_nonneg (by positivity) hE)]
  rcases le_total |X ω| 1 with hx | hx
  · have f1 := rpow_le_add_inv ha hx
    have f2 := rpow_le_add_inv hb hx
    nlinarith
  · have hx1 : 1 ≤ X ω ^ 2 := by nlinarith [abs_nonneg (X ω), sq_abs (X ω)]
    have hC0 : 0 ≤ (w0 - ε) + (w0 - ε)⁻¹ + ((w0 + ε) + (w0 + ε)⁻¹) :=
      add_nonneg (add_nonneg ha.le hai.le) (add_nonneg hb.le hbi.le)
    have hm := mul_le_mul_of_nonneg_right hx1 hE
    nlinarith

/-! ## §4 Consequences of the law -/

section Law

variable {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω}
  {T Delta X : Ω → ℝ} {w0 : ℝ} {S0 S1 S2 : ℝ → ℝ} {κ : ℝ → ℝ → ℝ}

namespace CoxLaw

/-- `ag_moments`, read through the envelope `agEnv`. -/
theorem exists_env (h : CoxLaw P T Delta X w0 S0 S1 S2 κ) :
    ∃ ε : ℝ, 0 < ε ∧ ε < w0 ∧ Integrable (fun ω => agEnv w0 ε (X ω)) P :=
  h.ag_moments

theorem abs_Delta_le (h : CoxLaw P T Delta X w0 S0 S1 S2 κ) : ∀ᵐ ω ∂P, |Delta ω| ≤ 1 :=
  h.Delta_bin.mono fun ω hω => by rcases hω with e | e <;> simp [e]

theorem moment_integrand_meas (h : CoxLaw P T Delta X w0 S0 S1 S2 κ) (k : ℕ) (w t : ℝ) :
    Measurable (fun ω => X ω ^ k * w ^ X ω * step (T ω - t)) :=
  ((h.X_meas.pow_const k).mul (measurable_const.pow h.X_meas)).mul
    (measurable_step.comp (h.T_meas.sub_const t))

theorem integrable_DX (h : CoxLaw P T Delta X w0 S0 S1 S2 κ) [IsProbabilityMeasure P] :
    Integrable (fun ω => Delta ω * X ω) P :=
  h.DX_L2.integrable (by norm_num)

/-- The moment integrands are integrable on the AG neighbourhood, for `k ≤ 2`. -/
theorem integrable_moment (h : CoxLaw P T Delta X w0 S0 S1 S2 κ) {ε : ℝ} (hεw : ε < w0)
    (hG : Integrable (fun ω => agEnv w0 ε (X ω)) P) (k : ℕ) (hk : k ≤ 2) {v : ℝ}
    (hv : |v - w0| ≤ ε) (t : ℝ) :
    Integrable (fun ω => X ω ^ k * v ^ X ω * step (T ω - t)) P :=
  hG.mono' (h.moment_integrand_meas k v t).aestronglyMeasurable
    (Filter.Eventually.of_forall fun ω => by
      rw [Real.norm_eq_abs]; exact abs_moment_integrand_le_env hεw hk hv _)

theorem integrable_rpow_X (h : CoxLaw P T Delta X w0 S0 S1 S2 κ) :
    Integrable (fun ω => w0 ^ X ω) P := by
  obtain ⟨ε, hε, hεw, hG⟩ := h.exists_env
  refine hG.mono' (measurable_const.pow h.X_meas).aestronglyMeasurable
    (Filter.Eventually.of_forall fun ω => ?_)
  rw [Real.norm_eq_abs, abs_of_pos (Real.rpow_pos_of_pos h.w0_pos _)]
  exact (abs_mul_rpow_le_agEnv hε.le hεw).1

theorem integrable_abs_mul_rpow_X (h : CoxLaw P T Delta X w0 S0 S1 S2 κ) :
    Integrable (fun ω => |X ω| * w0 ^ X ω) P := by
  obtain ⟨ε, hε, hεw, hG⟩ := h.exists_env
  refine hG.mono' ((continuous_abs.measurable.comp h.X_meas).mul
    (measurable_const.pow h.X_meas)).aestronglyMeasurable
    (Filter.Eventually.of_forall fun ω => ?_)
  rw [Real.norm_eq_abs,
    abs_of_nonneg (mul_nonneg (abs_nonneg _) (Real.rpow_pos_of_pos h.w0_pos _).le)]
  exact (abs_mul_rpow_le_agEnv hε.le hεw).2

theorem integrable_S0_integrand (h : CoxLaw P T Delta X w0 S0 S1 S2 κ) (t : ℝ) :
    Integrable (fun ω => w0 ^ X ω * step (T ω - t)) P := by
  obtain ⟨ε, hε, hεw, hG⟩ := h.exists_env
  simpa using h.integrable_moment hεw hG 0 (by norm_num) (abs_sub_self_le w0 hε.le) t

theorem integrable_S1_integrand (h : CoxLaw P T Delta X w0 S0 S1 S2 κ) (t : ℝ) :
    Integrable (fun ω => X ω * w0 ^ X ω * step (T ω - t)) P := by
  obtain ⟨ε, hε, hεw, hG⟩ := h.exists_env
  simpa using h.integrable_moment hεw hG 1 (by norm_num) (abs_sub_self_le w0 hε.le) t

theorem measurable_riskMoment (h : CoxLaw P T Delta X w0 S0 S1 S2 κ) [IsProbabilityMeasure P]
    (k : ℕ) (w : ℝ) : Measurable (fun t => riskMoment P T X k w t) := by
  have hmeas : Measurable fun p : ℝ × Ω => X p.2 ^ k * w ^ X p.2 * step (T p.2 - p.1) :=
    (((h.X_meas.comp measurable_snd).pow_const k).mul
      (measurable_const.pow (h.X_meas.comp measurable_snd))).mul
      (measurable_step.comp ((h.T_meas.comp measurable_snd).sub measurable_fst))
  have hm : StronglyMeasurable
      (Function.uncurry fun (t : ℝ) (ω : Ω) => X ω ^ k * w ^ X ω * step (T ω - t)) :=
    hmeas.stronglyMeasurable
  exact (hm.integral_prod_right (ν := P)).measurable

/-! ### The registered symbols are the risk-set moments at `w₀` -/

theorem S0_eq (h : CoxLaw P T Delta X w0 S0 S1 S2 κ) (t : ℝ) :
    S0 t = riskMoment P T X 0 w0 t := by
  rw [h.S0_def, riskMoment]; simp only [pow_zero, one_mul]

theorem S1_eq (h : CoxLaw P T Delta X w0 S0 S1 S2 κ) (t : ℝ) :
    S1 t = riskMoment P T X 1 w0 t := by
  rw [h.S1_def, riskMoment]; simp only [pow_one]

theorem S2_eq (h : CoxLaw P T Delta X w0 S0 S1 S2 κ) (t : ℝ) :
    S2 t = riskMoment P T X 2 w0 t := by
  rw [h.S2_def, riskMoment]

theorem measurable_S0 (h : CoxLaw P T Delta X w0 S0 S1 S2 κ) [IsProbabilityMeasure P] :
    Measurable S0 := by
  have e : S0 = fun t => riskMoment P T X 0 w0 t := funext h.S0_eq
  rw [e]; exact h.measurable_riskMoment 0 w0

theorem measurable_S1 (h : CoxLaw P T Delta X w0 S0 S1 S2 κ) [IsProbabilityMeasure P] :
    Measurable S1 := by
  have e : S1 = fun t => riskMoment P T X 1 w0 t := funext h.S1_eq
  rw [e]; exact h.measurable_riskMoment 1 w0

theorem S0_nonneg (h : CoxLaw P T Delta X w0 S0 S1 S2 κ) (t : ℝ) : 0 ≤ S0 t := by
  rw [h.S0_eq]; exact riskMoment_zero_nonneg P T X h.w0_pos t

/-- `|S₁(t)| ≤ ∫ agEnv`, uniformly in `t`. -/
theorem abs_S1_le (h : CoxLaw P T Delta X w0 S0 S1 S2 κ) {ε : ℝ} (hε : 0 < ε) (hεw : ε < w0)
    (hG : Integrable (fun ω => agEnv w0 ε (X ω)) P) (t : ℝ) :
    |S1 t| ≤ ∫ ω, agEnv w0 ε (X ω) ∂P := by
  rw [h.S1_eq]
  exact abs_riskMoment_le_env T hεw hG (by norm_num) (abs_sub_self_le w0 hε.le) t

theorem exists_S1_bound (h : CoxLaw P T Delta X w0 S0 S1 S2 κ) :
    ∃ K : ℝ, 0 ≤ K ∧ ∀ t, |S1 t| ≤ K := by
  obtain ⟨ε, hε, hεw, hG⟩ := h.exists_env
  exact ⟨_, le_trans (abs_nonneg _) (h.abs_S1_le hε hεw hG 0), h.abs_S1_le hε hεw hG⟩

/-- `w₀` is a root of the estimand's own score functional. -/
theorem scoreFun_root (h : CoxLaw P T Delta X w0 S0 S1 S2 κ) :
    scoreFun P T Delta X w0 = 0 := by
  have e : ∀ ω, Delta ω * (X ω - riskMoment P T X 1 w0 (T ω) / riskMoment P T X 0 w0 (T ω))
      = Delta ω * (X ω - S1 (T ω) / S0 (T ω)) := fun ω => by rw [h.S1_eq, h.S0_eq]
  unfold scoreFun
  simp only [e]
  exact h.root

/-! ### Condition D, made quantitative: the risk sets near `w₀` -/

/-- `∂_v S_k(t; v) = S_{k+1}(t; v)/v` at every `|v − w₀| < ε`, for `k ≤ 1`: differentiation
under the integral sign, dominated on a ball around `v` by `agEnv/(w₀ − ε)` (the envelope
controls `|X|^{k+1} u^X` for `k + 1 ≤ 2`). -/
theorem hasDerivAt_riskMoment_of_env (h : CoxLaw P T Delta X w0 S0 S1 S2 κ) {ε : ℝ}
    (hεw : ε < w0) (hG : Integrable (fun ω => agEnv w0 ε (X ω)) P) {k : ℕ} (hk : k ≤ 1)
    {v : ℝ} (hv : |v - w0| < ε) (t : ℝ) :
    HasDerivAt (fun u => riskMoment P T X k u t) (riskMoment P T X (k + 1) v t / v) v := by
  have hε0 : 0 ≤ ε := le_trans (abs_nonneg _) hv.le
  have hδ : 0 < ε - |v - w0| := by linarith
  have hεpos : 0 < w0 - ε := by linarith
  have hball : ∀ u ∈ Metric.ball v (ε - |v - w0|), |u - w0| < ε := by
    intro u hu
    rw [Metric.mem_ball, Real.dist_eq] at hu
    have := abs_sub_le u v w0
    linarith
  have hv0 : w0 - ε < v := by linarith [(abs_lt.mp hv).1]
  have key := hasDerivAt_integral_of_dominated_loc_of_deriv_le
    (F := fun u ω => X ω ^ k * u ^ X ω * step (T ω - t))
    (F' := fun u ω => X ω ^ k * (X ω * u ^ (X ω - 1)) * step (T ω - t))
    (bound := fun ω => agEnv w0 ε (X ω) / (w0 - ε))
    (Metric.ball_mem_nhds v hδ)
    (Filter.Eventually.of_forall fun u => (h.moment_integrand_meas k u t).aestronglyMeasurable)
    (h.integrable_moment hεw hG k (by omega) hv.le t)
    (((h.X_meas.pow_const k).mul (h.X_meas.mul (measurable_const.pow
      (h.X_meas.sub_const 1)))).mul (measurable_step.comp (h.T_meas.sub_const t))).aestronglyMeasurable
    (Filter.Eventually.of_forall fun ω u hu => ?_)
    (hG.div_const _)
    (Filter.Eventually.of_forall fun ω u hu => ?_)
  · refine key.2.congr_deriv ?_
    rw [riskMoment, ← integral_div]
    refine integral_congr_ae (Filter.Eventually.of_forall fun ω => ?_)
    show X ω ^ k * (X ω * v ^ (X ω - 1)) * step (T ω - t)
      = X ω ^ (k + 1) * v ^ X ω * step (T ω - t) / v
    rw [Real.rpow_sub_one (lt_trans hεpos hv0).ne', pow_succ]
    ring
  · have hu' := hball u hu
    have hu0 : w0 - ε < u := by linarith [(abs_lt.mp hu').1]
    have hupos : 0 < u := lt_trans hεpos hu0
    have e1 : X ω ^ k * (X ω * u ^ (X ω - 1)) * step (T ω - t)
        = X ω ^ (k + 1) * u ^ X ω * step (T ω - t) / u := by
      rw [Real.rpow_sub_one hupos.ne', pow_succ]; ring
    have hb := abs_moment_integrand_le_env (x := X ω) hεw (k := k + 1) (by omega) hu'.le
      (T ω - t)
    show ‖X ω ^ k * (X ω * u ^ (X ω - 1)) * step (T ω - t)‖ ≤ agEnv w0 ε (X ω) / (w0 - ε)
    rw [Real.norm_eq_abs, e1, abs_div, abs_of_pos hupos]
    calc |X ω ^ (k + 1) * u ^ X ω * step (T ω - t)| / u ≤ agEnv w0 ε (X ω) / u :=
          div_le_div_of_nonneg_right hb hupos.le
      _ ≤ agEnv w0 ε (X ω) / (w0 - ε) :=
          div_le_div_of_nonneg_left (agEnv_nonneg hεw hε0 _) hεpos hu0.le
  · have hu' := hball u hu
    have hu0 : w0 - ε < u := by linarith [(abs_lt.mp hu').1]
    have hupos : 0 < u := lt_trans hεpos hu0
    exact ((Real.hasDerivAt_rpow_const (p := X ω) (Or.inl hupos.ne')).const_mul
      (X ω ^ k)).mul_const (step (T ω - t))

/-- **`∂_w S_k(t; w) = S_{k+1}(t; w)/w`** at every `w` near `w₀`, for `k ≤ 1` (Andersen &
Gill's `s^(1) = ∂s^(0)`, `s^(2) = ∂s^(1)`, in the `w = e^β` scale). `k ≤ 1` because
Condition D controls the moments up to order `k + 1 = 2`. -/
theorem hasDerivAt_riskMoment (h : CoxLaw P T Delta X w0 S0 S1 S2 κ) {k : ℕ} (hk : k ≤ 1)
    (t : ℝ) : ∀ᶠ v in nhds w0,
      HasDerivAt (fun u => riskMoment P T X k u t) (riskMoment P T X (k + 1) v t / v) v := by
  obtain ⟨ε, hε, hεw, hG⟩ := h.exists_env
  filter_upwards [Metric.ball_mem_nhds w0 hε] with v hv
  rw [Metric.mem_ball, Real.dist_eq] at hv
  exact h.hasDerivAt_riskMoment_of_env hεw hG hk hv t

/-- **The AG neighbourhood, packaged**: a radius `ε` and ONE constant `K` bounding every
risk-set moment `|S_k(t; v)|` (`k ≤ 2`, `|v − w₀| ≤ ε`, every `t`), and the derivatives
`∂_v S₀ = S₁/v`, `∂_v S₁ = S₂/v` on `|v − w₀| < ε`. -/
theorem exists_nbhd (h : CoxLaw P T Delta X w0 S0 S1 S2 κ) :
    ∃ ε K : ℝ, 0 < ε ∧ ε < w0 ∧ 0 ≤ K ∧
      (∀ k : ℕ, k ≤ 2 → ∀ v, |v - w0| ≤ ε → ∀ t, |riskMoment P T X k v t| ≤ K) ∧
      (∀ v, |v - w0| < ε → ∀ t,
        HasDerivAt (fun u => riskMoment P T X 0 u t) (riskMoment P T X 1 v t / v) v) ∧
      (∀ v, |v - w0| < ε → ∀ t,
        HasDerivAt (fun u => riskMoment P T X 1 u t) (riskMoment P T X 2 v t / v) v) := by
  obtain ⟨ε, hε, hεw, hG⟩ := h.exists_env
  refine ⟨ε, ∫ ω, agEnv w0 ε (X ω) ∂P, hε, hεw,
    integral_nonneg fun ω => agEnv_nonneg hεw hε.le _,
    fun k hk v hv t => abs_riskMoment_le_env T hεw hG hk hv t,
    fun v hv t => ?_, fun v hv t => ?_⟩
  · simpa using h.hasDerivAt_riskMoment_of_env hεw hG (k := 0) (by norm_num) hv t
  · simpa using h.hasDerivAt_riskMoment_of_env hεw hG (k := 1) le_rfl hv t

/-- **`s^(0)` bounded away from zero near `β₀`, DERIVED** (Andersen & Gill assume it on a
neighbourhood; here it follows from the bound at `w₀` and Condition D): if `S₀(T) ≥ c`
a.s., there is `r > 0` with `S₀(T; v) ≥ c/2` for every `|v − w₀| < r`, almost surely.
Lipschitz in `v` uniformly in `t` (`abs_sub_le_of_deriv`: `|S₀(t; v) − S₀(t; w₀)| ≤
(2K/w₀)|v − w₀|`), then `r = min(ε/2, c w₀/(4(K + 1)))` (`lipschitz_radius`). -/
theorem riskMoment_zero_ge (h : CoxLaw P T Delta X w0 S0 S1 S2 κ) {c : ℝ} (hc : 0 < c)
    (hlb : ∀ᵐ ω ∂P, c ≤ S0 (T ω)) :
    ∃ r : ℝ, 0 < r ∧ ∀ᵐ ω ∂P, ∀ v, |v - w0| < r → c / 2 ≤ riskMoment P T X 0 v (T ω) := by
  obtain ⟨ε, K, hε, hεw, hK0, hbd, hder0, -⟩ := h.exists_nbhd
  have hw0 := h.w0_pos
  refine ⟨min (ε / 2) (c * w0 / (4 * (K + 1))),
    lt_min (half_pos hε) (div_pos (mul_pos hc hw0) (by linarith)), ?_⟩
  filter_upwards [hlb] with ω hω v hv
  have h1 : |v - w0| < ε / 2 := lt_of_lt_of_le hv (min_le_left _ _)
  have h2 : |v - w0| ≤ c * w0 / (4 * (K + 1)) := (lt_of_lt_of_le hv (min_le_right _ _)).le
  have hL := abs_sub_le_of_deriv (f := fun u => riskMoment P T X 0 u (T ω))
    (g := fun u => riskMoment P T X 1 u (T ω)) hεw (fun u hu => hder0 u hu (T ω))
    (fun u hu => hbd 1 (by norm_num) u hu.le (T ω)) h1
  have hsmall := lipschitz_radius hK0 hw0 hc h2
  have e := h.S0_eq (T ω)
  have := (abs_le.mp (hL.trans hsmall)).1
  dsimp only at this
  linarith

/-! ### The score and the compensator are square-integrable -/

theorem scoreU_meas (h : CoxLaw P T Delta X w0 S0 S1 S2 κ) [IsProbabilityMeasure P] :
    Measurable (scoreU S0 S1 T Delta X) :=
  h.Delta_meas.mul (h.X_meas.sub ((h.measurable_S1.comp h.T_meas).div
    (h.measurable_S0.comp h.T_meas)))

/-- `U ∈ L²`: `U = Δ X − Δ S₁(T)/S₀(T)` with `Δ X ∈ L²` (`DX_L2`) and
`|Δ S₁(T)/S₀(T)| ≤ K/c` at the observed times. -/
theorem scoreU_memLp (h : CoxLaw P T Delta X w0 S0 S1 S2 κ) [IsProbabilityMeasure P] :
    MemLp (scoreU S0 S1 T Delta X) 2 P := by
  obtain ⟨K, -, hK⟩ := h.exists_S1_bound
  obtain ⟨c, hc, hlb⟩ := h.risk_lb
  have hr : MemLp (fun ω => Delta ω * (S1 (T ω) / S0 (T ω))) 2 P := by
    refine MemLp.of_bound (h.Delta_meas.mul ((h.measurable_S1.comp h.T_meas).div
      (h.measurable_S0.comp h.T_meas))).aestronglyMeasurable (K / c) ?_
    filter_upwards [hlb, h.abs_Delta_le] with ω hω hd
    rw [Real.norm_eq_abs, abs_mul]
    calc |Delta ω| * |S1 (T ω) / S0 (T ω)| ≤ 1 * (K / c) :=
          mul_le_mul hd (abs_div_le_div (hK _) hc hω) (abs_nonneg _) zero_le_one
      _ = K / c := one_mul _
  have e : scoreU S0 S1 T Delta X
      = fun ω => Delta ω * X ω - Delta ω * (S1 (T ω) / S0 (T ω)) := by
    funext ω; simp only [scoreU]; ring
  rw [e]
  exact h.DX_L2.sub hr

theorem measurable_kappa (h : CoxLaw P T Delta X w0 S0 S1 S2 κ) [IsProbabilityMeasure P] :
    Measurable (Function.uncurry κ) := by
  have hS0 := h.measurable_S0
  have hS1 := h.measurable_S1
  have hst := measurable_step
  have hT := h.T_meas
  have hD := h.Delta_meas
  have hk : Function.uncurry κ = fun p : ℝ × ℝ => ∫ ω,
      compIntegrand T Delta S0 S1 w0 p.1 p.2 ω ∂P := by
    funext p; exact h.κ_def p.1 p.2
  rw [hk]
  have hmeas : Measurable fun q : (ℝ × ℝ) × Ω =>
      -(Delta q.2 * q.1.2 * w0 ^ q.1.2 * step (q.1.1 - T q.2) / S0 (T q.2))
        + Delta q.2 * w0 ^ q.1.2 * S1 (T q.2) * step (q.1.1 - T q.2) / S0 (T q.2) ^ 2 := by
    fun_prop
  have hm : StronglyMeasurable
      (Function.uncurry fun (p : ℝ × ℝ) (ω : Ω) => compIntegrand T Delta S0 S1 w0 p.1 p.2 ω) :=
    hmeas.stronglyMeasurable
  exact (hm.integral_prod_right (ν := P)).measurable

/-- `|κ(t, x)| ≤ w₀^x (K/c + |x|)/c` for every `t`, `x` (`|S₁| ≤ K`, `S₀(T) ≥ c`). -/
theorem abs_kappa_le (h : CoxLaw P T Delta X w0 S0 S1 S2 κ) [IsProbabilityMeasure P]
    {K c : ℝ} (hK : ∀ t, |S1 t| ≤ K) (hc : 0 < c) (hlb : ∀ᵐ ω ∂P, c ≤ S0 (T ω))
    (t x : ℝ) : |κ t x| ≤ w0 ^ x * (K / c + |x|) / c := by
  rw [h.κ_def t x]
  have key := norm_integral_le_of_norm_le
    (f := fun ω => -(Delta ω * x * w0 ^ x * step (t - T ω) / S0 (T ω))
      + Delta ω * w0 ^ x * S1 (T ω) * step (t - T ω) / S0 (T ω) ^ 2)
    (integrable_const (w0 ^ x * (K / c + |x|) / c))
    (by
      filter_upwards [h.abs_Delta_le, hlb] with ω hd hω
      rw [Real.norm_eq_abs]
      exact abs_comp_integrand_le hd h.w0_pos hc hω (hK _) (step_nonneg _) (step_le_one _))
  rw [Real.norm_eq_abs] at key
  simpa only [integral_const, probReal_univ, smul_eq_mul, one_mul] using key

theorem memLp_rpow_X (h : CoxLaw P T Delta X w0 S0 S1 S2 κ) :
    MemLp (fun ω => w0 ^ X ω) 2 P := by
  have hm : Measurable (fun ω => w0 ^ X ω) := measurable_const.pow h.X_meas
  refine (memLp_two_iff_integrable_sq hm.aestronglyMeasurable).mpr
    (h.exp_L2.mono' (hm.pow_const 2).aestronglyMeasurable (Filter.Eventually.of_forall fun ω => ?_))
  have hw := Real.rpow_pos_of_pos h.w0_pos (2 * X ω)
  rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _), rpow_sq_eq h.w0_pos]
  exact le_mul_of_one_le_left hw.le (le_add_of_nonneg_right (sq_nonneg _))

theorem memLp_abs_mul_rpow_X (h : CoxLaw P T Delta X w0 S0 S1 S2 κ) :
    MemLp (fun ω => |X ω| * w0 ^ X ω) 2 P := by
  have hm : Measurable (fun ω => |X ω| * w0 ^ X ω) :=
    (continuous_abs.measurable.comp h.X_meas).mul (measurable_const.pow h.X_meas)
  refine (memLp_two_iff_integrable_sq hm.aestronglyMeasurable).mpr
    (h.exp_L2.mono' (hm.pow_const 2).aestronglyMeasurable (Filter.Eventually.of_forall fun ω => ?_))
  have hw := Real.rpow_pos_of_pos h.w0_pos (2 * X ω)
  rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _), mul_pow, sq_abs, rpow_sq_eq h.w0_pos]
  exact mul_le_mul_of_nonneg_right (by linarith) hw.le

/-- `κ(T, X) ∈ L²`: `|κ(T, X)| ≤ (K/c²) w₀^X + (1/c)|X| w₀^X`, both in `L²` by `exp_L2`. -/
theorem kappaAt_memLp (h : CoxLaw P T Delta X w0 S0 S1 S2 κ) [IsProbabilityMeasure P] :
    MemLp (fun ω => κ (T ω) (X ω)) 2 P := by
  obtain ⟨K, hK0, hK⟩ := h.exists_S1_bound
  obtain ⟨c, hc, hlb⟩ := h.risk_lb
  have hw0 := h.w0_pos
  have hg : MemLp (fun ω => K / c / c * w0 ^ X ω + 1 / c * (|X ω| * w0 ^ X ω)) 2 P :=
    (h.memLp_rpow_X.const_mul (K / c / c)).add (h.memLp_abs_mul_rpow_X.const_mul (1 / c))
  refine hg.of_le ((h.measurable_kappa.comp (h.T_meas.prodMk h.X_meas)).aestronglyMeasurable) ?_
  refine Filter.Eventually.of_forall fun ω => ?_
  have hb := h.abs_kappa_le hK hc hlb (T ω) (X ω)
  have hw := Real.rpow_pos_of_pos hw0 (X ω)
  have hnn : 0 ≤ K / c / c * w0 ^ X ω + 1 / c * (|X ω| * w0 ^ X ω) :=
    add_nonneg (mul_nonneg (div_nonneg (div_nonneg hK0 hc.le) hc.le) hw.le)
      (mul_nonneg (div_nonneg zero_le_one hc.le) (mul_nonneg (abs_nonneg _) hw.le))
  show ‖κ (T ω) (X ω)‖ ≤ ‖K / c / c * w0 ^ X ω + 1 / c * (|X ω| * w0 ^ X ω)‖
  rw [Real.norm_eq_abs, Real.norm_eq_abs, abs_of_nonneg hnn]
  calc |κ (T ω) (X ω)| ≤ w0 ^ X ω * (K / c + |X ω|) / c := hb
    _ = K / c / c * w0 ^ X ω + 1 / c * (|X ω| * w0 ^ X ω) := by ring

/-- **`E[κ(T, X)] = 0`.** Fubini on `P ⊗ P` (the integrand is dominated by
`w₀^X (K/c + |X|)/c`, integrable by `ag_moments`), then, for each `ω'`, the inner integral
over `ω` is `−Δ' S₁(T')/S₀(T') + Δ' S₁(T') S₀(T')/S₀(T')² = 0` by the DEFINITIONS of `S₀`,
`S₁` at `t = T(ω')`. -/
theorem kappa_integral (h : CoxLaw P T Delta X w0 S0 S1 S2 κ) [IsProbabilityMeasure P] :
    ∫ ω, κ (T ω) (X ω) ∂P = 0 := by
  obtain ⟨K, -, hK⟩ := h.exists_S1_bound
  obtain ⟨c, hc, hlb⟩ := h.risk_lb
  have hS0 := h.measurable_S0
  have hS1 := h.measurable_S1
  have hst := measurable_step
  have hT := h.T_meas
  have hD := h.Delta_meas
  have hXm := h.X_meas
  have hgi : Integrable (fun ω => K / c / c * w0 ^ X ω + 1 / c * (|X ω| * w0 ^ X ω)) P :=
    (h.integrable_rpow_X.const_mul _).add (h.integrable_abs_mul_rpow_X.const_mul _)
  have hint : Integrable (Function.uncurry fun ω ω' : Ω =>
      -(Delta ω' * X ω * w0 ^ X ω * step (T ω - T ω') / S0 (T ω'))
        + Delta ω' * w0 ^ X ω * S1 (T ω') * step (T ω - T ω') / S0 (T ω') ^ 2) (P.prod P) := by
    have hmeas : Measurable fun p : Ω × Ω =>
        -(Delta p.2 * X p.1 * w0 ^ X p.1 * step (T p.1 - T p.2) / S0 (T p.2))
          + Delta p.2 * w0 ^ X p.1 * S1 (T p.2) * step (T p.1 - T p.2) / S0 (T p.2) ^ 2 := by
      fun_prop
    refine (hgi.comp_fst P).mono' hmeas.aestronglyMeasurable ?_
    have hD2 : ∀ᵐ p ∂(P.prod P), |Delta p.2| ≤ 1 :=
      Measure.quasiMeasurePreserving_snd.ae h.abs_Delta_le
    have hL2 : ∀ᵐ p ∂(P.prod P), c ≤ S0 (T p.2) := Measure.quasiMeasurePreserving_snd.ae hlb
    filter_upwards [hD2, hL2] with p h2 h3
    rw [Real.norm_eq_abs]
    calc _ ≤ w0 ^ X p.1 * (K / c + |X p.1|) / c :=
          abs_comp_integrand_le h2 h.w0_pos hc h3 (hK _) (step_nonneg _) (step_le_one _)
      _ = K / c / c * w0 ^ X p.1 + 1 / c * (|X p.1| * w0 ^ X p.1) := by ring
  have h1 : ∫ ω, κ (T ω) (X ω) ∂P = ∫ ω, ∫ ω', (-(Delta ω' * X ω * w0 ^ X ω
      * step (T ω - T ω') / S0 (T ω')) + Delta ω' * w0 ^ X ω * S1 (T ω')
      * step (T ω - T ω') / S0 (T ω') ^ 2) ∂P ∂P :=
    integral_congr_ae (Filter.Eventually.of_forall fun ω => h.κ_def (T ω) (X ω))
  rw [h1, integral_integral_swap hint]
  have h3 : ∀ᵐ ω' ∂P, ∫ ω, (-(Delta ω' * X ω * w0 ^ X ω * step (T ω - T ω') / S0 (T ω'))
      + Delta ω' * w0 ^ X ω * S1 (T ω') * step (T ω - T ω') / S0 (T ω') ^ 2) ∂P = 0 := by
    filter_upwards [hlb] with ω' hω'
    have hne : S0 (T ω') ≠ 0 := (lt_of_lt_of_le hc hω').ne'
    have hsplit : (fun ω => -(Delta ω' * X ω * w0 ^ X ω * step (T ω - T ω') / S0 (T ω'))
        + Delta ω' * w0 ^ X ω * S1 (T ω') * step (T ω - T ω') / S0 (T ω') ^ 2)
        = fun ω => (-(Delta ω' / S0 (T ω'))) * (X ω * w0 ^ X ω * step (T ω - T ω'))
          + (Delta ω' * S1 (T ω') / S0 (T ω') ^ 2) * (w0 ^ X ω * step (T ω - T ω')) := by
      funext ω; ring
    rw [hsplit, integral_add ((h.integrable_S1_integrand (T ω')).const_mul _)
      ((h.integrable_S0_integrand (T ω')).const_mul _), integral_const_mul, integral_const_mul,
      ← h.S1_def, ← h.S0_def]
    have e1 : Delta ω' * S1 (T ω') / S0 (T ω') ^ 2 * S0 (T ω')
        = Delta ω' * S1 (T ω') / S0 (T ω') := by
      rw [sq, ← div_div, div_mul_cancel₀ _ hne]
    rw [e1]; ring
  rw [integral_congr_ae h3]
  simp

/-! ### The Jacobian binding: differentiating the definitions of `S_k` -/

theorem scoreFun_integrand_meas (h : CoxLaw P T Delta X w0 S0 S1 S2 κ)
    [IsProbabilityMeasure P] (v : ℝ) :
    Measurable (fun ω => Delta ω * (X ω - riskMoment P T X 1 v (T ω)
      / riskMoment P T X 0 v (T ω))) :=
  h.Delta_meas.mul (h.X_meas.sub (((h.measurable_riskMoment 1 v).comp h.T_meas).div
    ((h.measurable_riskMoment 0 v).comp h.T_meas)))

/-- **The Jacobian binding.** The estimand's score functional `w ↦ Ψ(w)`, built from the
definitions of the risk sets, has derivative `A` (the printed information expression)
at the root. Nothing about `A` is assumed. Domination: on a ball around `w₀` every
`|S_k(T; v)| ≤ K` (`exists_nbhd`), and the risk set stays above `c/2` there, uniformly in
the observed time (`riskMoment_zero_ge`); the bound is the constant
`(K/(c/2) + (K/(c/2))²)/(w₀/2)`. -/
theorem hasDerivAt_scoreFun (h : CoxLaw P T Delta X w0 S0 S1 S2 κ) [IsProbabilityMeasure P] :
    HasDerivAt (scoreFun P T Delta X) (jacobian P T Delta S0 S1 S2 w0) w0 := by
  obtain ⟨ε, K, hε, hεw, hK0, hbd, hder0, hder1⟩ := h.exists_nbhd
  obtain ⟨c, hc, hlb⟩ := h.risk_lb
  obtain ⟨r0, hr00, hS0r0⟩ := h.riskMoment_zero_ge hc hlb
  have hw0 := h.w0_pos
  obtain ⟨r, hr0, hr1, hr2⟩ : ∃ r : ℝ, 0 < r ∧ r ≤ ε / 2 ∧ r ≤ r0 :=
    ⟨min (ε / 2) r0, lt_min (half_pos hε) hr00, min_le_left _ _, min_le_right _ _⟩
  have hball : ∀ v ∈ Metric.ball w0 r, |v - w0| < ε / 2 ∧ |v - w0| < r0 ∧ w0 / 2 < v := by
    intro v hv
    rw [Metric.mem_ball, Real.dist_eq] at hv
    refine ⟨by linarith, by linarith, ?_⟩
    have := (abs_lt.mp hv).1
    linarith
  -- the risk set stays above `c/2` on the ball, at every observed time
  have hS0v : ∀ᵐ ω ∂P, ∀ v ∈ Metric.ball w0 r, c / 2 ≤ riskMoment P T X 0 v (T ω) := by
    filter_upwards [hS0r0] with ω hω v hv
    exact hω v (hball v hv).2.1
  have hF'meas : Measurable (fun ω => Delta ω * -((riskMoment P T X 2 w0 (T ω) / w0
      * riskMoment P T X 0 w0 (T ω) - riskMoment P T X 1 w0 (T ω)
      * (riskMoment P T X 1 w0 (T ω) / w0)) / riskMoment P T X 0 w0 (T ω) ^ 2)) := by
    have h0 := (h.measurable_riskMoment 0 w0).comp h.T_meas
    have h1 := (h.measurable_riskMoment 1 w0).comp h.T_meas
    have h2 := (h.measurable_riskMoment 2 w0).comp h.T_meas
    exact h.Delta_meas.mul ((((h2.div_const w0).mul h0).sub (h1.mul (h1.div_const w0))).div
      (h0.pow_const 2)).neg
  have hXc : Integrable (fun ω => |Delta ω * X ω| + K / c) P :=
    h.integrable_DX.abs.add (integrable_const _)
  have hFint : Integrable (fun ω => Delta ω * (X ω - riskMoment P T X 1 w0 (T ω)
      / riskMoment P T X 0 w0 (T ω))) P := by
    refine hXc.mono' (h.scoreFun_integrand_meas w0).aestronglyMeasurable ?_
    filter_upwards [hlb, h.abs_Delta_le] with ω hω hd
    have hS1b : |S1 (T ω)| ≤ K := by
      rw [h.S1_eq]
      exact hbd 1 (by norm_num) w0 (abs_sub_self_le w0 hε.le) (T ω)
    rw [Real.norm_eq_abs, ← h.S0_eq, ← h.S1_eq]
    exact abs_mul_sub_le hd (abs_div_le_div hS1b hc hω)
  have key := hasDerivAt_integral_of_dominated_loc_of_deriv_le
    (F := fun v ω => Delta ω * (X ω - riskMoment P T X 1 v (T ω) / riskMoment P T X 0 v (T ω)))
    (F' := fun v ω => Delta ω * -((riskMoment P T X 2 v (T ω) / v * riskMoment P T X 0 v (T ω)
      - riskMoment P T X 1 v (T ω) * (riskMoment P T X 1 v (T ω) / v))
      / riskMoment P T X 0 v (T ω) ^ 2))
    (bound := fun _ => (K / (c / 2) + (K / (c / 2)) ^ 2) / (w0 / 2))
    (Metric.ball_mem_nhds w0 hr0)
    (Filter.Eventually.of_forall fun v => (h.scoreFun_integrand_meas v).aestronglyMeasurable)
    hFint hF'meas.aestronglyMeasurable
    (by
      filter_upwards [h.abs_Delta_le, hS0v] with ω hd hω v hv
      obtain ⟨h1, -, h3⟩ := hball v hv
      have hv0 : 0 < v := by linarith
      have hq := abs_quot_deriv_le hv0 (half_pos hc) (hω v hv)
        (hbd 1 (by norm_num) v (by linarith) (T ω)) (hbd 2 le_rfl v (by linarith) (T ω))
      have hv2 : (K / (c / 2) + (K / (c / 2)) ^ 2) / v
          ≤ (K / (c / 2) + (K / (c / 2)) ^ 2) / (w0 / 2) :=
        div_le_div_of_nonneg_left (by positivity) (half_pos hw0) h3.le
      show ‖Delta ω * -((riskMoment P T X 2 v (T ω) / v * riskMoment P T X 0 v (T ω)
        - riskMoment P T X 1 v (T ω) * (riskMoment P T X 1 v (T ω) / v))
        / riskMoment P T X 0 v (T ω) ^ 2)‖ ≤ (K / (c / 2) + (K / (c / 2)) ^ 2) / (w0 / 2)
      rw [Real.norm_eq_abs, abs_mul, abs_neg]
      calc |Delta ω| * |(riskMoment P T X 2 v (T ω) / v * riskMoment P T X 0 v (T ω)
            - riskMoment P T X 1 v (T ω) * (riskMoment P T X 1 v (T ω) / v))
            / riskMoment P T X 0 v (T ω) ^ 2|
          ≤ 1 * ((K / (c / 2) + (K / (c / 2)) ^ 2) / (w0 / 2)) :=
            mul_le_mul hd (le_trans hq hv2) (abs_nonneg _) zero_le_one
        _ = (K / (c / 2) + (K / (c / 2)) ^ 2) / (w0 / 2) := one_mul _)
    (integrable_const _)
    (by
      filter_upwards [hS0v] with ω hω v hv
      obtain ⟨h1, -, -⟩ := hball v hv
      have hne : riskMoment P T X 0 v (T ω) ≠ 0 := (lt_of_lt_of_le (half_pos hc) (hω v hv)).ne'
      have hd1 := hder1 v (by linarith) (T ω)
      have hd0 := hder0 v (by linarith) (T ω)
      exact ((hd1.fun_div hd0 hne).const_sub (X ω)).const_mul (Delta ω))
  refine key.2.congr_deriv ?_
  unfold jacobian
  refine integral_congr_ae ?_
  filter_upwards [hlb] with ω hω
  have hne : S0 (T ω) ≠ 0 := (lt_of_lt_of_le hc hω).ne'
  have hw0ne : w0 ≠ 0 := hw0.ne'
  show Delta ω * -((riskMoment P T X 2 w0 (T ω) / w0 * riskMoment P T X 0 w0 (T ω)
      - riskMoment P T X 1 w0 (T ω) * (riskMoment P T X 1 w0 (T ω) / w0))
      / riskMoment P T X 0 w0 (T ω) ^ 2)
    = -(Delta ω * S2 (T ω) / (w0 * S0 (T ω))) + Delta ω * S1 (T ω) ^ 2 / (w0 * S0 (T ω) ^ 2)
  rw [← h.S0_eq, ← h.S1_eq, ← h.S2_eq]
  field_simp
  ring

theorem deriv_scoreFun (h : CoxLaw P T Delta X w0 S0 S1 S2 κ) [IsProbabilityMeasure P] :
    deriv (scoreFun P T Delta X) w0 = jacobian P T Delta S0 S1 S2 w0 :=
  h.hasDerivAt_scoreFun.deriv

/-- `A = −I_β / w₀` (the chain rule `∂_w S_k = S_{k+1}/w` read off the printed form). -/
theorem jacobian_eq_neg_information_div (P : Measure Ω) (T Delta : Ω → ℝ)
    (S0 S1 S2 : ℝ → ℝ) (w : ℝ) :
    jacobian P T Delta S0 S1 S2 w = -(information P T Delta S0 S1 S2) / w := by
  unfold jacobian information
  rw [← integral_neg, ← integral_div]
  refine integral_congr_ae (Filter.Eventually.of_forall fun ω => ?_)
  dsimp only
  ring

theorem jacobian_ne_zero (h : CoxLaw P T Delta X w0 S0 S1 S2 κ) :
    jacobian P T Delta S0 S1 S2 w0 ≠ 0 := by
  rw [jacobian_eq_neg_information_div]
  exact div_ne_zero (neg_ne_zero.mpr h.info_ne) h.w0_pos.ne'

/-- **The Jacobian is pinned**: any derivative of the score functional at `w₀` IS the
printed information expression. -/
theorem jacobian_unique (h : CoxLaw P T Delta X w0 S0 S1 S2 κ) [IsProbabilityMeasure P]
    {A : ℝ} (hA : HasDerivAt (scoreFun P T Delta X) A w0) :
    A = jacobian P T Delta S0 S1 S2 w0 :=
  hA.unique h.hasDerivAt_scoreFun

/-- **Audit: incorrect Jacobian sign.** `−A` is not the derivative of the score
functional (at every law satisfying the hypotheses). -/
theorem wrong_sign_not_derivative (h : CoxLaw P T Delta X w0 S0 S1 S2 κ)
    [IsProbabilityMeasure P] :
    ¬ HasDerivAt (scoreFun P T Delta X) (-(jacobian P T Delta S0 S1 S2 w0)) w0 := by
  intro hA
  have e := h.jacobian_unique hA
  exact h.jacobian_ne_zero (by linarith)

/-! ### The representer: `L²`, centring, representation -/

theorem rho_memLp (h : CoxLaw P T Delta X w0 S0 S1 S2 κ) [IsProbabilityMeasure P] :
    MemLp (rho S0 S1 κ T Delta X) 2 P :=
  h.scoreU_memLp.add h.kappaAt_memLp

/-- **`E[ρ] = 0`**: the root equation plus `E[κ] = 0`. -/
theorem rho_integral (h : CoxLaw P T Delta X w0 S0 S1 S2 κ) [IsProbabilityMeasure P] :
    ∫ ω, rho S0 S1 κ T Delta X ω ∂P = 0 := by
  have i1 := h.scoreU_memLp.integrable (by norm_num : (1 : ℝ≥0∞) ≤ 2)
  have i2 := h.kappaAt_memLp.integrable (by norm_num : (1 : ℝ≥0∞) ≤ 2)
  show ∫ ω, (scoreU S0 S1 T Delta X ω + κ (T ω) (X ω)) ∂P = 0
  rw [integral_add i1 i2, h.kappa_integral, add_zero]
  exact h.root

theorem hRepr_eq (h : CoxLaw P T Delta X w0 S0 S1 S2 κ) [IsProbabilityMeasure P] (ω : Ω) :
    hRepr P T Delta X S0 S1 κ w0 ω
      = -(rho S0 S1 κ T Delta X ω) / jacobian P T Delta S0 S1 S2 w0 := by
  simp only [hRepr]; rw [h.deriv_scoreFun]

/-- **The scales.** `φ_w = w₀ · ρ / I_β = w₀ · φ_β`. -/
theorem hRepr_eq_w_mul_beta (h : CoxLaw P T Delta X w0 S0 S1 S2 κ) [IsProbabilityMeasure P]
    (ω : Ω) :
    hRepr P T Delta X S0 S1 κ w0 ω
      = w0 * (rho S0 S1 κ T Delta X ω / information P T Delta S0 S1 S2) := by
  rw [h.hRepr_eq, jacobian_eq_neg_information_div]
  have hI : information P T Delta S0 S1 S2 ≠ 0 := h.info_ne
  have hw : w0 ≠ 0 := h.w0_pos.ne'
  field_simp

theorem hRepr_memLp (h : CoxLaw P T Delta X w0 S0 S1 S2 κ) [IsProbabilityMeasure P] :
    MemLp (hRepr P T Delta X S0 S1 κ w0) 2 P := by
  have e : hRepr P T Delta X S0 S1 κ w0
      = fun ω => (-(deriv (scoreFun P T Delta X) w0)⁻¹) * rho S0 S1 κ T Delta X ω := by
    funext ω; simp only [hRepr]; ring
  rw [e]
  exact h.rho_memLp.const_mul _

theorem hRepr_integral (h : CoxLaw P T Delta X w0 S0 S1 S2 κ) [IsProbabilityMeasure P] :
    ∫ ω, hRepr P T Delta X S0 S1 κ w0 ω ∂P = 0 := by
  simp only [hRepr]
  rw [integral_div, integral_neg, h.rho_integral, neg_zero, zero_div]

/-- **The centring constant, pinned.** `E[φ − c] = 0` iff `c = 0`: at the root the
estimand's own value of the score functional is `0`, so the derivation's candidate
(which carries no centring term) is the only centred choice. -/
theorem centring_constant_unique (h : CoxLaw P T Delta X w0 S0 S1 S2 κ)
    [IsProbabilityMeasure P] (c : ℝ) :
    ∫ ω, candidateRaw P T Delta X S0 S1 κ w0 c ω ∂P = 0 ↔ c = 0 := by
  have hK := h.hRepr_memLp.integrable (by norm_num : (1 : ℝ≥0∞) ≤ 2)
  have e : ∫ ω, candidateRaw P T Delta X S0 S1 κ w0 c ω ∂P = -c := by
    show ∫ ω, (hRepr P T Delta X S0 S1 κ w0 ω - c) ∂P = -c
    rw [integral_sub hK (integrable_const c), h.hRepr_integral]
    simp
  rw [e, neg_eq_zero]

/-- **Representation against the compiled derivative**, for every constant `c`. -/
theorem representation (h : CoxLaw P T Delta X w0 S0 S1 S2 κ) [IsProbabilityMeasure P]
    (c : ℝ) (s : Ω → ℝ) (hs2 : MemLp s 2 P) (hs0 : ∫ ω, s ω ∂P = 0) :
    ∫ ω, candidateRaw P T Delta X S0 S1 κ w0 c ω * s ω ∂P
      = ∫ ω, hRepr P T Delta X S0 S1 κ w0 ω * s ω ∂P := by
  have hKs : Integrable (fun ω => hRepr P T Delta X S0 S1 κ w0 ω * s ω) P :=
    h.hRepr_memLp.integrable_mul hs2
  have hcs : Integrable (fun ω => c * s ω) P := (hs2.integrable (by norm_num)).const_mul c
  have hrw : (fun ω => candidateRaw P T Delta X S0 S1 κ w0 c ω * s ω)
      = fun ω => hRepr P T Delta X S0 S1 κ w0 ω * s ω - c * s ω := by
    funext ω; simp only [candidateRaw]; ring
  rw [hrw, integral_sub hKs hcs, integral_const_mul, hs0]
  ring

/-- **The printed single fraction.** The derivation's raw output
`(−Δ X S₀(T) + Δ S₁(T) − κ(T, X) S₀(T)) / (A S₀(T))` equals the representer almost
surely (and only almost surely). -/
theorem printed_fraction_ae_eq (h : CoxLaw P T Delta X w0 S0 S1 S2 κ)
    [IsProbabilityMeasure P] :
    ∀ᵐ ω ∂P, (-(Delta ω * X ω * S0 (T ω)) + Delta ω * S1 (T ω) - κ (T ω) (X ω) * S0 (T ω))
        / (jacobian P T Delta S0 S1 S2 w0 * S0 (T ω))
      = hRepr P T Delta X S0 S1 κ w0 ω := by
  obtain ⟨c, hc, hlb⟩ := h.risk_lb
  filter_upwards [hlb] with ω hω
  have hne : S0 (T ω) ≠ 0 := (lt_of_lt_of_le hc hω).ne'
  have hJ := h.jacobian_ne_zero
  rw [h.hRepr_eq]
  simp only [rho, scoreU]
  field_simp
  ring

end CoxLaw

end Law

/-! ## §5 The distribution derivative, through the risk sets

The score depends on the law through the outer expectation AND through the risk sets
`S₀, S₁`. Along the tilted laws `dP_τ = (1 + τ s) dP` (`s` bounded and measurable) at the
fixed `w₀`, Lean differentiates the estimand's own score functional
(`hasDerivAt_tiltScoreFun`, `hasDerivAt_scoreFun_tiltLaw`): the risk-set nuisance
derivatives are `hasDerivAt_tiltMoment`, and after Fubini (`compensator_fubini`) the
derivative is exactly `⟪U + κ(T, X), s⟫`. So `κ` is bound to the DISTRIBUTION DERIVATIVE,
not only to its printed formula, and `representer_ift_binding` expresses the
certificate's derivative functional as `−∂_τΨ(P_τ; w₀) / ∂_wΨ(P; w₀)` with both partial
derivatives computed here. Only the implicit-function step itself is not proved. -/

section Distribution

variable {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω}
  {T Delta X : Ω → ℝ} {w0 : ℝ} {S0 S1 S2 : ℝ → ℝ} {κ : ℝ → ℝ → ℝ}

namespace CoxLaw

theorem integrable_tilt_integrand (h : CoxLaw P T Delta X w0 S0 S1 S2 κ)
    {s : Ω → ℝ} (hs : Measurable s) {M : ℝ}
    (hsM : ∀ᵐ ω ∂P, |s ω| ≤ M) (k : ℕ) (hk : k ≤ 2) (t : ℝ) :
    Integrable (fun ω => X ω ^ k * w0 ^ X ω * step (T ω - t) * s ω) P := by
  obtain ⟨ε, hε, hεw, hG⟩ := h.exists_env
  refine (hG.mul_const M).mono' ((h.moment_integrand_meas k w0 t).mul hs).aestronglyMeasurable ?_
  filter_upwards [hsM] with ω hsω
  show ‖X ω ^ k * w0 ^ X ω * step (T ω - t) * s ω‖ ≤ agEnv w0 ε (X ω) * M
  rw [Real.norm_eq_abs, abs_mul]
  exact mul_le_mul (abs_moment_integrand_le_env hεw hk (abs_sub_self_le w0 hε.le) _) hsω
    (abs_nonneg _) (agEnv_nonneg hεw hε.le _)

/-- The tilted moments are affine in `τ` (for `k ≤ 2`). -/
theorem tiltMoment_eq (h : CoxLaw P T Delta X w0 S0 S1 S2 κ)
    {s : Ω → ℝ} (hs : Measurable s) {M : ℝ} (hsM : ∀ᵐ ω ∂P, |s ω| ≤ M) (k : ℕ) (hk : k ≤ 2)
    (t τ : ℝ) :
    tiltMoment P T X s w0 k t τ = riskMoment P T X k w0 t + τ * tiltDeriv P T X s w0 k t := by
  obtain ⟨ε, hε, hεw, hG⟩ := h.exists_env
  have e : (fun ω => X ω ^ k * w0 ^ X ω * step (T ω - t) * (1 + τ * s ω))
      = fun ω => X ω ^ k * w0 ^ X ω * step (T ω - t)
        + τ * (X ω ^ k * w0 ^ X ω * step (T ω - t) * s ω) := by
    funext ω; ring
  unfold tiltMoment riskMoment tiltDeriv
  rw [e, integral_add (h.integrable_moment hεw hG k hk (abs_sub_self_le w0 hε.le) t)
    ((h.integrable_tilt_integrand hs hsM k hk t).const_mul τ), integral_const_mul]

/-- **The risk-set nuisance derivatives**:
`∂_τ E_{P_τ}[X^k w₀^X 1{T ≥ t}] = E_P[X^k w₀^X 1{T ≥ t} s]`, at every `τ₀` (`k ≤ 2`). -/
theorem hasDerivAt_tiltMoment (h : CoxLaw P T Delta X w0 S0 S1 S2 κ) [IsProbabilityMeasure P]
    {s : Ω → ℝ} (hs : Measurable s) (hsb : ∃ M, ∀ᵐ ω ∂P, |s ω| ≤ M) (k : ℕ) (hk : k ≤ 2)
    (t τ₀ : ℝ) :
    HasDerivAt (fun τ => tiltMoment P T X s w0 k t τ)
      (∫ ω, X ω ^ k * w0 ^ X ω * step (T ω - t) * s ω ∂P) τ₀ := by
  obtain ⟨M, hsM⟩ := hsb
  have e : (fun τ => tiltMoment P T X s w0 k t τ)
      = fun τ => riskMoment P T X k w0 t + τ * tiltDeriv P T X s w0 k t :=
    funext fun τ => h.tiltMoment_eq hs hsM k hk t τ
  rw [e]
  exact (hasDerivAt_mul_const (tiltDeriv P T X s w0 k t)).const_add _

theorem measurable_tiltDeriv (h : CoxLaw P T Delta X w0 S0 S1 S2 κ) [IsProbabilityMeasure P]
    {s : Ω → ℝ} (hs : Measurable s) (k : ℕ) :
    Measurable (fun t => tiltDeriv P T X s w0 k t) := by
  have hmeas : Measurable fun p : ℝ × Ω =>
      X p.2 ^ k * w0 ^ X p.2 * step (T p.2 - p.1) * s p.2 :=
    ((((h.X_meas.comp measurable_snd).pow_const k).mul
      (measurable_const.pow (h.X_meas.comp measurable_snd))).mul
      (measurable_step.comp ((h.T_meas.comp measurable_snd).sub measurable_fst))).mul
      (hs.comp measurable_snd)
  have hm : StronglyMeasurable
      (Function.uncurry fun (t : ℝ) (ω : Ω) => X ω ^ k * w0 ^ X ω * step (T ω - t) * s ω) :=
    hmeas.stronglyMeasurable
  exact (hm.integral_prod_right (ν := P)).measurable

theorem measurable_tiltMoment (h : CoxLaw P T Delta X w0 S0 S1 S2 κ) [IsProbabilityMeasure P]
    {s : Ω → ℝ} (hs : Measurable s) (k : ℕ) (τ : ℝ) :
    Measurable (fun t => tiltMoment P T X s w0 k t τ) := by
  have hmeas : Measurable fun p : ℝ × Ω =>
      X p.2 ^ k * w0 ^ X p.2 * step (T p.2 - p.1) * (1 + τ * s p.2) :=
    ((((h.X_meas.comp measurable_snd).pow_const k).mul
      (measurable_const.pow (h.X_meas.comp measurable_snd))).mul
      (measurable_step.comp ((h.T_meas.comp measurable_snd).sub measurable_fst))).mul
      (measurable_const.add (measurable_const.mul (hs.comp measurable_snd)))
  have hm : StronglyMeasurable
      (Function.uncurry fun (t : ℝ) (ω : Ω) =>
        X ω ^ k * w0 ^ X ω * step (T ω - t) * (1 + τ * s ω)) :=
    hmeas.stronglyMeasurable
  exact (hm.integral_prod_right (ν := P)).measurable

/-- `|E_P[w₀^X 1{T ≥ t} s]| ≤ M S₀(t)`. -/
theorem abs_tiltDeriv_zero_le (h : CoxLaw P T Delta X w0 S0 S1 S2 κ) {s : Ω → ℝ} {M : ℝ}
    (hsM : ∀ᵐ ω ∂P, |s ω| ≤ M) (t : ℝ) :
    |tiltDeriv P T X s w0 0 t| ≤ M * S0 t := by
  obtain ⟨ε, hε, hεw, hG⟩ := h.exists_env
  rw [h.S0_eq]
  have hg : Integrable (fun ω => M * (X ω ^ 0 * w0 ^ X ω * step (T ω - t))) P :=
    (h.integrable_moment hεw hG 0 (by norm_num) (abs_sub_self_le w0 hε.le) t).const_mul _
  have key := norm_integral_le_of_norm_le
    (f := fun ω => X ω ^ 0 * w0 ^ X ω * step (T ω - t) * s ω) hg (by
      filter_upwards [hsM] with ω hsω
      show ‖X ω ^ 0 * w0 ^ X ω * step (T ω - t) * s ω‖ ≤ M * (X ω ^ 0 * w0 ^ X ω * step (T ω - t))
      have hws : 0 ≤ X ω ^ 0 * w0 ^ X ω * step (T ω - t) := by
        rw [pow_zero, one_mul]
        exact mul_nonneg (Real.rpow_pos_of_pos h.w0_pos _).le (step_nonneg _)
      rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg hws, mul_comm M]
      exact mul_le_mul_of_nonneg_left hsω hws)
  rw [Real.norm_eq_abs, integral_const_mul] at key
  exact key

/-- On `|τ| M ≤ 1/2` the tilted risk set stays above `S₀/2` and the tilted first moment
stays below `3K/2`, where `|S₁| ≤ K` and `|E[X w₀^X 1{T ≥ t} s]| ≤ M K`. -/
theorem tiltMoment_bounds (h : CoxLaw P T Delta X w0 S0 S1 S2 κ)
    {s : Ω → ℝ} (hs : Measurable s) {K M : ℝ} (hK : ∀ t, |S1 t| ≤ K)
    (hD1 : ∀ t, |tiltDeriv P T X s w0 1 t| ≤ M * K) (hsM : ∀ᵐ ω ∂P, |s ω| ≤ M) {τ : ℝ}
    (hτ : |τ| * M ≤ 1 / 2) (t : ℝ) :
    S0 t / 2 ≤ tiltMoment P T X s w0 0 t τ ∧ |tiltMoment P T X s w0 1 t τ| ≤ 3 * K / 2 := by
  have hS0 := h.S0_nonneg t
  have hd0 := h.abs_tiltDeriv_zero_le hsM t
  have hd1 := hD1 t
  have hK0 : 0 ≤ K := le_trans (abs_nonneg _) (hK t)
  rw [h.tiltMoment_eq hs hsM 0 (by norm_num) t τ, h.tiltMoment_eq hs hsM 1 (by norm_num) t τ,
    ← h.S0_eq, ← h.S1_eq]
  have e0 : |τ * tiltDeriv P T X s w0 0 t| ≤ S0 t / 2 := by
    rw [abs_mul]
    calc |τ| * |tiltDeriv P T X s w0 0 t| ≤ |τ| * (M * S0 t) :=
          mul_le_mul_of_nonneg_left hd0 (abs_nonneg _)
      _ = (|τ| * M) * S0 t := by ring
      _ ≤ (1 / 2) * S0 t := mul_le_mul_of_nonneg_right hτ hS0
      _ = S0 t / 2 := by ring
  have e1 : |τ * tiltDeriv P T X s w0 1 t| ≤ K / 2 := by
    rw [abs_mul]
    calc |τ| * |tiltDeriv P T X s w0 1 t| ≤ |τ| * (M * K) :=
          mul_le_mul_of_nonneg_left hd1 (abs_nonneg _)
      _ = (|τ| * M) * K := by ring
      _ ≤ (1 / 2) * K := mul_le_mul_of_nonneg_right hτ hK0
      _ = K / 2 := by ring
  have hlow : S0 t / 2 ≤ S0 t + τ * tiltDeriv P T X s w0 0 t := by
    have := neg_abs_le (τ * tiltDeriv P T X s w0 0 t); linarith
  refine ⟨hlow, ?_⟩
  calc |S1 t + τ * tiltDeriv P T X s w0 1 t|
      ≤ |S1 t| + |τ * tiltDeriv P T X s w0 1 t| := abs_add_le _ _
    _ ≤ K + K / 2 := add_le_add (hK t) e1
    _ = 3 * K / 2 := by ring

/-- **The compensator is the risk-set derivative, after Fubini**:
`E[κ(T, X) s] = −E[Δ (∂S₁[s] S₀ − S₁ ∂S₀[s])(T)/S₀(T)²]`, where `∂S_k[s](t)` is the
risk-set nuisance derivative `tiltDeriv`. -/
theorem compensator_fubini (h : CoxLaw P T Delta X w0 S0 S1 S2 κ) [IsProbabilityMeasure P]
    {s : Ω → ℝ} (hs : Measurable s) {M : ℝ} (hsM : ∀ᵐ ω ∂P, |s ω| ≤ M) :
    ∫ ω, κ (T ω) (X ω) * s ω ∂P
      = -∫ ω, Delta ω * ((tiltDeriv P T X s w0 1 (T ω) * S0 (T ω)
          - S1 (T ω) * tiltDeriv P T X s w0 0 (T ω)) / S0 (T ω) ^ 2) ∂P := by
  obtain ⟨K, -, hK⟩ := h.exists_S1_bound
  obtain ⟨c, hc, hlb⟩ := h.risk_lb
  have hS0 := h.measurable_S0
  have hS1 := h.measurable_S1
  have hst := measurable_step
  have hT := h.T_meas
  have hD := h.Delta_meas
  have hXm := h.X_meas
  have hgi : Integrable
      (fun ω => (K / c / c * w0 ^ X ω + 1 / c * (|X ω| * w0 ^ X ω)) * M) P :=
    ((h.integrable_rpow_X.const_mul _).add (h.integrable_abs_mul_rpow_X.const_mul _)).mul_const M
  have hint : Integrable (Function.uncurry fun ω' ω : Ω =>
      (-(Delta ω * X ω' * w0 ^ X ω' * step (T ω' - T ω) / S0 (T ω))
        + Delta ω * w0 ^ X ω' * S1 (T ω) * step (T ω' - T ω) / S0 (T ω) ^ 2) * s ω')
      (P.prod P) := by
    have hmeas : Measurable fun p : Ω × Ω =>
        (-(Delta p.2 * X p.1 * w0 ^ X p.1 * step (T p.1 - T p.2) / S0 (T p.2))
          + Delta p.2 * w0 ^ X p.1 * S1 (T p.2) * step (T p.1 - T p.2) / S0 (T p.2) ^ 2)
          * s p.1 := by
      fun_prop
    refine (hgi.comp_fst P).mono' hmeas.aestronglyMeasurable ?_
    have hs1 : ∀ᵐ p ∂(P.prod P), |s p.1| ≤ M := Measure.quasiMeasurePreserving_fst.ae hsM
    have hD2 : ∀ᵐ p ∂(P.prod P), |Delta p.2| ≤ 1 :=
      Measure.quasiMeasurePreserving_snd.ae h.abs_Delta_le
    have hL2 : ∀ᵐ p ∂(P.prod P), c ≤ S0 (T p.2) := Measure.quasiMeasurePreserving_snd.ae hlb
    filter_upwards [hs1, hD2, hL2] with p h2 h3 h4
    have hb := abs_comp_integrand_le (x := X p.1) h3 h.w0_pos hc h4 (hK (T p.2))
      (step_nonneg (T p.1 - T p.2)) (step_le_one (T p.1 - T p.2))
    have hb0 : 0 ≤ w0 ^ X p.1 * (K / c + |X p.1|) / c := le_trans (abs_nonneg _) hb
    have hbm := mul_le_mul hb h2 (abs_nonneg _) hb0
    rw [← abs_mul] at hbm
    rw [Real.norm_eq_abs]
    calc _ ≤ w0 ^ X p.1 * (K / c + |X p.1|) / c * M := hbm
      _ = (K / c / c * w0 ^ X p.1 + 1 / c * (|X p.1| * w0 ^ X p.1)) * M := by ring
  have h1 : ∫ ω', κ (T ω') (X ω') * s ω' ∂P
      = ∫ ω', ∫ ω, (-(Delta ω * X ω' * w0 ^ X ω' * step (T ω' - T ω) / S0 (T ω))
          + Delta ω * w0 ^ X ω' * S1 (T ω) * step (T ω' - T ω) / S0 (T ω) ^ 2) * s ω' ∂P ∂P := by
    refine integral_congr_ae (Filter.Eventually.of_forall fun ω' => ?_)
    show κ (T ω') (X ω') * s ω' = ∫ ω, (-(Delta ω * X ω' * w0 ^ X ω' * step (T ω' - T ω)
      / S0 (T ω)) + Delta ω * w0 ^ X ω' * S1 (T ω) * step (T ω' - T ω) / S0 (T ω) ^ 2)
      * s ω' ∂P
    rw [h.κ_def, integral_mul_const]
  rw [h1, integral_integral_swap hint, ← integral_neg]
  refine integral_congr_ae ?_
  filter_upwards [hlb] with ω hω
  have hne : S0 (T ω) ≠ 0 := (lt_of_lt_of_le hc hω).ne'
  show ∫ ω', (-(Delta ω * X ω' * w0 ^ X ω' * step (T ω' - T ω) / S0 (T ω))
      + Delta ω * w0 ^ X ω' * S1 (T ω) * step (T ω' - T ω) / S0 (T ω) ^ 2) * s ω' ∂P
    = -(Delta ω * ((tiltDeriv P T X s w0 1 (T ω) * S0 (T ω)
        - S1 (T ω) * tiltDeriv P T X s w0 0 (T ω)) / S0 (T ω) ^ 2))
  have hsplit : (fun ω' => (-(Delta ω * X ω' * w0 ^ X ω' * step (T ω' - T ω) / S0 (T ω))
      + Delta ω * w0 ^ X ω' * S1 (T ω) * step (T ω' - T ω) / S0 (T ω) ^ 2) * s ω')
      = fun ω' => (-(Delta ω / S0 (T ω))) * (X ω' ^ 1 * w0 ^ X ω' * step (T ω' - T ω) * s ω')
        + (Delta ω * S1 (T ω) / S0 (T ω) ^ 2)
          * (X ω' ^ 0 * w0 ^ X ω' * step (T ω' - T ω) * s ω') := by
    funext ω'; ring
  rw [hsplit, integral_add ((h.integrable_tilt_integrand hs hsM 1 (by norm_num) (T ω)).const_mul _)
    ((h.integrable_tilt_integrand hs hsM 0 (by norm_num) (T ω)).const_mul _), integral_const_mul,
    integral_const_mul]
  show -(Delta ω / S0 (T ω)) * tiltDeriv P T X s w0 1 (T ω)
      + Delta ω * S1 (T ω) / S0 (T ω) ^ 2 * tiltDeriv P T X s w0 0 (T ω)
    = -(Delta ω * ((tiltDeriv P T X s w0 1 (T ω) * S0 (T ω)
        - S1 (T ω) * tiltDeriv P T X s w0 0 (T ω)) / S0 (T ω) ^ 2))
  field_simp
  ring

/-- **THE DISTRIBUTION DERIVATIVE.** Differentiating the estimand's score functional at
the fixed `w₀` along `dP_τ = (1 + τ s) dP` -- through the outer expectation AND the risk
sets -- gives `⟪ρ, s⟫ = ⟪U + κ(T, X), s⟫`. Any bounded measurable `s`; no mean-zero
condition is needed for the derivative. Domination: `|Δ X| M` plus constants (`Δ X ∈ L¹`),
the tilted risk set staying above `S₀/2 ≥ c/2`. -/
theorem hasDerivAt_tiltScoreFun (h : CoxLaw P T Delta X w0 S0 S1 S2 κ) [IsProbabilityMeasure P]
    {s : Ω → ℝ} (hs : Measurable s) (hsb : ∃ M, ∀ᵐ ω ∂P, |s ω| ≤ M) :
    HasDerivAt (tiltScoreFun P T Delta X s w0) (∫ ω, rho S0 S1 κ T Delta X ω * s ω ∂P) 0 := by
  obtain ⟨ε, hε, hεw, hG⟩ := h.exists_env
  obtain ⟨c, hc, hlb⟩ := h.risk_lb
  obtain ⟨M0, hM0⟩ := hsb
  have hM : 0 < max M0 1 := lt_of_lt_of_le one_pos (le_max_right _ _)
  have hsM : ∀ᵐ ω ∂P, |s ω| ≤ max M0 1 := hM0.mono fun ω hω => le_trans hω (le_max_left _ _)
  obtain ⟨K, hK0, hK, hD1⟩ : ∃ K : ℝ, 0 ≤ K ∧ (∀ t, |S1 t| ≤ K)
      ∧ (∀ t, |tiltDeriv P T X s w0 1 t| ≤ max M0 1 * K) :=
    ⟨∫ ω, agEnv w0 ε (X ω) ∂P, integral_nonneg fun ω => agEnv_nonneg hεw hε.le _,
      fun t => h.abs_S1_le hε hεw hG t,
      fun t => abs_tiltDeriv_le_env T hε.le hεw hG hsM 1 (by norm_num) t⟩
  have hB : 0 ≤ K / c := div_nonneg hK0 hc.le
  -- `K ≤ (K/c) S₀(T)` at the observed times
  have hKS : ∀ᵐ ω ∂P, K ≤ K / c * S0 (T ω) := by
    filter_upwards [hlb] with ω hω
    rw [div_mul_eq_mul_div, le_div_iff₀ hc]
    exact mul_le_mul_of_nonneg_left hω hK0
  have hball : ∀ τ ∈ Metric.ball (0 : ℝ) (1 / (2 * max M0 1)), |τ| * max M0 1 ≤ 1 / 2 := by
    intro τ hτ
    rw [Metric.mem_ball, Real.dist_eq, sub_zero, lt_div_iff₀ (by positivity)] at hτ
    linarith
  have hFmeas : ∀ τ, Measurable (fun ω => Delta ω * (X ω - tiltMoment P T X s w0 1 (T ω) τ
      / tiltMoment P T X s w0 0 (T ω) τ) * (1 + τ * s ω)) := fun τ =>
    (h.Delta_meas.mul (h.X_meas.sub (((h.measurable_tiltMoment hs 1 τ).comp h.T_meas).div
      ((h.measurable_tiltMoment hs 0 τ).comp h.T_meas)))).mul
      (measurable_const.add (measurable_const.mul hs))
  have hF'meas : Measurable (fun ω => Delta ω * -((tiltDeriv P T X s w0 1 (T ω)
      * tiltMoment P T X s w0 0 (T ω) 0 - tiltMoment P T X s w0 1 (T ω) 0
      * tiltDeriv P T X s w0 0 (T ω)) / tiltMoment P T X s w0 0 (T ω) 0 ^ 2)
      * (1 + 0 * s ω) + Delta ω * (X ω - tiltMoment P T X s w0 1 (T ω) 0
      / tiltMoment P T X s w0 0 (T ω) 0) * s ω) := by
    have m0 := (h.measurable_tiltMoment hs 0 0).comp h.T_meas
    have m1 := (h.measurable_tiltMoment hs 1 0).comp h.T_meas
    have d0 := (h.measurable_tiltDeriv hs 0).comp h.T_meas
    have d1 := (h.measurable_tiltDeriv hs 1).comp h.T_meas
    have hD := h.Delta_meas
    have hXm := h.X_meas
    fun_prop
  have hXc : Integrable (fun ω => |Delta ω * X ω| + K / c) P :=
    h.integrable_DX.abs.add (integrable_const _)
  have hFint : Integrable (fun ω => Delta ω * (X ω - tiltMoment P T X s w0 1 (T ω) 0
      / tiltMoment P T X s w0 0 (T ω) 0) * (1 + 0 * s ω)) P := by
    refine hXc.mono' (hFmeas 0).aestronglyMeasurable ?_
    filter_upwards [hlb, h.abs_Delta_le] with ω hω hd
    rw [tiltMoment_zero, tiltMoment_zero, zero_mul, add_zero, mul_one, Real.norm_eq_abs,
      ← h.S0_eq, ← h.S1_eq]
    exact abs_mul_sub_le hd (abs_div_le_div (hK _) hc hω)
  have hbint : Integrable
      (fun ω => 12 * (K / c) * max M0 1 + (|Delta ω * X ω| + 3 * (K / c)) * max M0 1) P :=
    (integrable_const _).add ((h.integrable_DX.abs.add (integrable_const _)).mul_const _)
  have key := hasDerivAt_integral_of_dominated_loc_of_deriv_le
    (F := fun τ ω => Delta ω * (X ω - tiltMoment P T X s w0 1 (T ω) τ
      / tiltMoment P T X s w0 0 (T ω) τ) * (1 + τ * s ω))
    (F' := fun τ ω => Delta ω * -((tiltDeriv P T X s w0 1 (T ω)
      * tiltMoment P T X s w0 0 (T ω) τ - tiltMoment P T X s w0 1 (T ω) τ
      * tiltDeriv P T X s w0 0 (T ω)) / tiltMoment P T X s w0 0 (T ω) τ ^ 2)
      * (1 + τ * s ω) + Delta ω * (X ω - tiltMoment P T X s w0 1 (T ω) τ
      / tiltMoment P T X s w0 0 (T ω) τ) * s ω)
    (bound := fun ω => 12 * (K / c) * max M0 1 + (|Delta ω * X ω| + 3 * (K / c)) * max M0 1)
    (Metric.ball_mem_nhds (0 : ℝ) (by positivity : (0 : ℝ) < 1 / (2 * max M0 1)))
    (Filter.Eventually.of_forall fun τ => (hFmeas τ).aestronglyMeasurable)
    hFint hF'meas.aestronglyMeasurable
    (by
      filter_upwards [h.abs_Delta_le, hsM, hlb, hKS] with ω hd hsω hlω hKSω τ hτ
      have hτ' := hball τ hτ
      have hS0pos : 0 < S0 (T ω) := lt_of_lt_of_le hc hlω
      obtain ⟨ha, hb⟩ := h.tiltMoment_bounds hs hK hD1 hsM hτ' (T ω)
      have hd0 := h.abs_tiltDeriv_zero_le hsM (T ω)
      have hac : c / 2 ≤ tiltMoment P T X s w0 0 (T ω) τ := le_trans (by linarith) ha
      have hapos : 0 < tiltMoment P T X s w0 0 (T ω) τ := lt_of_lt_of_le (half_pos hc) hac
      have hKa : K / 2 ≤ K / c * tiltMoment P T X s w0 0 (T ω) τ := by
        rw [div_mul_eq_mul_div, le_div_iff₀ hc]
        have := mul_le_mul_of_nonneg_left hac hK0
        linarith
      have hb' : |tiltMoment P T X s w0 1 (T ω) τ|
          ≤ 3 * (K / c) * tiltMoment P T X s w0 0 (T ω) τ := by linarith
      have hd1' : |tiltDeriv P T X s w0 1 (T ω)| ≤ K / c * max M0 1 * S0 (T ω) :=
        calc |tiltDeriv P T X s w0 1 (T ω)| ≤ max M0 1 * K := hD1 _
          _ ≤ max M0 1 * (K / c * S0 (T ω)) := mul_le_mul_of_nonneg_left hKSω hM.le
          _ = K / c * max M0 1 * S0 (T ω) := by ring
      have hq := abs_tilt_quot_le hS0pos ha hb' hd0 hd1' hB hM.le
      have hw := (tilt_weight_bounds hsω hτ').2
      have hr : |Delta ω
          * (X ω - tiltMoment P T X s w0 1 (T ω) τ / tiltMoment P T X s w0 0 (T ω) τ)|
          ≤ |Delta ω * X ω| + 3 * (K / c) :=
        abs_mul_sub_le hd (abs_ratio_le (mul_nonneg (by norm_num : (0 : ℝ) ≤ 3) hB) hapos.le hb')
      rw [Real.norm_eq_abs]
      exact abs_tilt_deriv_bound hd hq hw hr hsω hB hM.le)
    hbint
    (by
      filter_upwards [hlb] with ω hlω τ hτ
      have hτ' := hball τ hτ
      have hS0pos : 0 < S0 (T ω) := lt_of_lt_of_le hc hlω
      obtain ⟨ha, -⟩ := h.tiltMoment_bounds hs hK hD1 hsM hτ' (T ω)
      have hne : tiltMoment P T X s w0 0 (T ω) τ ≠ 0 := (lt_of_lt_of_le (by linarith) ha).ne'
      have hd1 := h.hasDerivAt_tiltMoment hs ⟨_, hsM⟩ 1 (by norm_num) (T ω) τ
      have hd0 := h.hasDerivAt_tiltMoment hs ⟨_, hsM⟩ 0 (by norm_num) (T ω) τ
      exact (((hd1.fun_div hd0 hne).const_sub (X ω)).const_mul (Delta ω)).fun_mul
        ((hasDerivAt_mul_const (s ω)).const_add 1))
  refine key.2.congr_deriv ?_
  have hs2 : MemLp s 2 P := MemLp.of_bound hs.aestronglyMeasurable (max M0 1)
    (hsM.mono fun ω hω => by rwa [Real.norm_eq_abs])
  have hUs : Integrable (fun ω => scoreU S0 S1 T Delta X ω * s ω) P :=
    h.scoreU_memLp.integrable_mul hs2
  have hκs : Integrable (fun ω => κ (T ω) (X ω) * s ω) P := h.kappaAt_memLp.integrable_mul hs2
  have hqint : Integrable (fun ω => Delta ω * ((tiltDeriv P T X s w0 1 (T ω) * S0 (T ω)
      - S1 (T ω) * tiltDeriv P T X s w0 0 (T ω)) / S0 (T ω) ^ 2)) P := by
    have hmeas : Measurable (fun ω => Delta ω * ((tiltDeriv P T X s w0 1 (T ω) * S0 (T ω)
        - S1 (T ω) * tiltDeriv P T X s w0 0 (T ω)) / S0 (T ω) ^ 2)) := by
      have s0 := h.measurable_S0.comp h.T_meas
      have s1 := h.measurable_S1.comp h.T_meas
      have d0 := (h.measurable_tiltDeriv hs 0).comp h.T_meas
      have d1 := (h.measurable_tiltDeriv hs 1).comp h.T_meas
      exact h.Delta_meas.mul (((d1.mul s0).sub (s1.mul d0)).div (s0.pow_const 2))
    refine Integrable.of_bound hmeas.aestronglyMeasurable (8 * (K / c) * max M0 1) ?_
    filter_upwards [h.abs_Delta_le, hlb, hKS] with ω hd hlω hKSω
    have hS0pos : 0 < S0 (T ω) := lt_of_lt_of_le hc hlω
    have hd0 := h.abs_tiltDeriv_zero_le hsM (T ω)
    have hd1' : |tiltDeriv P T X s w0 1 (T ω)| ≤ K / c * max M0 1 * S0 (T ω) :=
      calc |tiltDeriv P T X s w0 1 (T ω)| ≤ max M0 1 * K := hD1 _
        _ ≤ max M0 1 * (K / c * S0 (T ω)) := mul_le_mul_of_nonneg_left hKSω hM.le
        _ = K / c * max M0 1 * S0 (T ω) := by ring
    have hS1 : |S1 (T ω)| ≤ 3 * (K / c) * S0 (T ω) := by
      have := hK (T ω)
      have := mul_nonneg hB hS0pos.le
      linarith
    have hq := abs_tilt_quot_le hS0pos (by linarith) hS1 hd0 hd1' hB hM.le
    rw [Real.norm_eq_abs, abs_mul]
    calc |Delta ω| * |(tiltDeriv P T X s w0 1 (T ω) * S0 (T ω)
          - S1 (T ω) * tiltDeriv P T X s w0 0 (T ω)) / S0 (T ω) ^ 2|
        ≤ 1 * (8 * (K / c) * max M0 1) := mul_le_mul hd hq (abs_nonneg _) zero_le_one
      _ = 8 * (K / c) * max M0 1 := one_mul _
  have e0 : ∀ ω, Delta ω * -((tiltDeriv P T X s w0 1 (T ω) * tiltMoment P T X s w0 0 (T ω) 0
      - tiltMoment P T X s w0 1 (T ω) 0 * tiltDeriv P T X s w0 0 (T ω))
      / tiltMoment P T X s w0 0 (T ω) 0 ^ 2) * (1 + 0 * s ω)
      + Delta ω * (X ω - tiltMoment P T X s w0 1 (T ω) 0 / tiltMoment P T X s w0 0 (T ω) 0)
        * s ω
      = -(Delta ω * ((tiltDeriv P T X s w0 1 (T ω) * S0 (T ω)
          - S1 (T ω) * tiltDeriv P T X s w0 0 (T ω)) / S0 (T ω) ^ 2))
        + scoreU S0 S1 T Delta X ω * s ω := by
    intro ω
    rw [tiltMoment_zero, tiltMoment_zero, ← h.S0_eq, ← h.S1_eq]
    simp only [scoreU]
    ring
  have hqneg : Integrable (fun ω => -(Delta ω * ((tiltDeriv P T X s w0 1 (T ω) * S0 (T ω)
      - S1 (T ω) * tiltDeriv P T X s w0 0 (T ω)) / S0 (T ω) ^ 2))) P := hqint.neg
  refine (integral_congr_ae (Filter.Eventually.of_forall e0)).trans ?_
  rw [integral_add hqneg hUs, integral_neg, ← h.compensator_fubini hs hsM,
    ← integral_add hκs hUs]
  refine integral_congr_ae (Filter.Eventually.of_forall fun ω => ?_)
  simp only [rho]
  ring

/-- **The same derivative, of the estimand's own score functional `scoreFun` evaluated at
the tilted LAW** `P_τ = tiltLaw P s τ` (the two agree on a neighbourhood of `τ = 0`). -/
theorem hasDerivAt_scoreFun_tiltLaw (h : CoxLaw P T Delta X w0 S0 S1 S2 κ)
    [IsProbabilityMeasure P] {s : Ω → ℝ} (hs : Measurable s)
    (hsb : ∃ M, ∀ᵐ ω ∂P, |s ω| ≤ M) :
    HasDerivAt (fun τ => scoreFun (tiltLaw P s τ) T Delta X w0)
      (∫ ω, rho S0 S1 κ T Delta X ω * s ω ∂P) 0 := by
  obtain ⟨M0, hM0⟩ := hsb
  have hM : 0 < max M0 1 := lt_of_lt_of_le one_pos (le_max_right _ _)
  have hsM : ∀ᵐ ω ∂P, |s ω| ≤ max M0 1 := hM0.mono fun ω hω => le_trans hω (le_max_left _ _)
  refine (h.hasDerivAt_tiltScoreFun hs ⟨M0, hM0⟩).congr_of_eventuallyEq ?_
  filter_upwards [Metric.ball_mem_nhds (0 : ℝ) (one_div_pos.mpr hM)] with τ hτ
  rw [Metric.mem_ball, Real.dist_eq, sub_zero, lt_div_iff₀ hM] at hτ
  have hτ' : |τ| * max M0 1 ≤ 1 := hτ.le
  exact (tiltScoreFun_eq_scoreFun_tiltLaw P T Delta X hs hsM hτ' w0).symm

/-- **The implicit-function formula, both partial derivatives computed by Lean.** For every
bounded measurable direction `s` (in particular every bounded score),
`⟪hRepr, s⟫ = −∂_τ Ψ(P_τ; w₀)|₀ / ∂_w Ψ(P; w)|_{w₀}`. Nothing is taken from the CAS;
only the implicit-function step (that this is the derivative of the root `w(P_τ)`) is not
proved. -/
theorem representer_ift_binding (h : CoxLaw P T Delta X w0 S0 S1 S2 κ)
    [IsProbabilityMeasure P] {s : Ω → ℝ} (hs : Measurable s)
    (hsb : ∃ M, ∀ᵐ ω ∂P, |s ω| ≤ M) :
    ∫ ω, hRepr P T Delta X S0 S1 κ w0 ω * s ω ∂P
      = -(deriv (tiltScoreFun P T Delta X s w0) 0) / deriv (scoreFun P T Delta X) w0 := by
  rw [(h.hasDerivAt_tiltScoreFun hs hsb).deriv]
  simp only [hRepr]
  rw [← integral_neg, ← integral_div]
  refine integral_congr_ae (Filter.Eventually.of_forall fun ω => ?_)
  dsimp only
  ring

/-- The same, with the numerator the derivative of `scoreFun` at the tilted law. -/
theorem representer_ift_binding_tiltLaw (h : CoxLaw P T Delta X w0 S0 S1 S2 κ)
    [IsProbabilityMeasure P] {s : Ω → ℝ} (hs : Measurable s)
    (hsb : ∃ M, ∀ᵐ ω ∂P, |s ω| ≤ M) :
    ∫ ω, hRepr P T Delta X S0 S1 κ w0 ω * s ω ∂P
      = -(deriv (fun τ => scoreFun (tiltLaw P s τ) T Delta X w0) 0)
          / deriv (scoreFun P T Delta X) w0 := by
  rw [(h.hasDerivAt_scoreFun_tiltLaw hs hsb).deriv, ← (h.hasDerivAt_tiltScoreFun hs hsb).deriv]
  exact h.representer_ift_binding hs hsb

/-- **The distribution derivative pins `ρ`.** Any integrable `ρ'` whose pairing with
every indicator direction is the derivative of the score functional along that tilt is
`ρ = U + κ(T, X)` almost surely. So a compensator other than `κ` (on a set of positive
probability) -- dropped (`κ' = 0`), built with the open boundary, or otherwise wrong --
is NOT the risk-set nuisances' contribution, at EVERY law of the model. -/
theorem rho_unique_distribution_derivative (h : CoxLaw P T Delta X w0 S0 S1 S2 κ)
    [IsProbabilityMeasure P] {ρ' : Ω → ℝ} (hρ' : Integrable ρ' P)
    (hder : ∀ A : Set Ω, MeasurableSet A →
      HasDerivAt (tiltScoreFun P T Delta X (A.indicator (fun _ => (1 : ℝ))) w0)
        (∫ ω, ρ' ω * A.indicator (fun _ => (1 : ℝ)) ω ∂P) 0) :
    ρ' =ᵐ[P] rho S0 S1 κ T Delta X := by
  have hρ := h.rho_memLp.integrable (by norm_num : (1 : ℝ≥0∞) ≤ 2)
  refine Integrable.ae_eq_of_forall_setIntegral_eq _ _ hρ' hρ (fun A hA _ => ?_)
  have hsA : Measurable (A.indicator (fun _ => (1 : ℝ))) := measurable_const.indicator hA
  have hbA : ∃ M, ∀ᵐ ω ∂P, |A.indicator (fun _ => (1 : ℝ)) ω| ≤ M :=
    ⟨1, Filter.Eventually.of_forall fun ω => by
      by_cases hω : ω ∈ A
      · simp only [Set.indicator_of_mem hω]; norm_num
      · simp only [Set.indicator_of_notMem hω]; norm_num⟩
  have e := (hder A hA).unique (h.hasDerivAt_tiltScoreFun hsA hbA)
  have key : ∀ g : Ω → ℝ,
      ∫ ω, g ω * A.indicator (fun _ => (1 : ℝ)) ω ∂P = ∫ ω in A, g ω ∂P := by
    intro g
    rw [← integral_indicator hA]
    refine integral_congr_ae (Filter.Eventually.of_forall fun ω => ?_)
    by_cases hω : ω ∈ A
    · simp only [Set.indicator_of_mem hω, mul_one]
    · simp only [Set.indicator_of_notMem hω, mul_zero]
  rw [← key ρ', ← key (rho S0 S1 κ T Delta X)]
  exact e

end CoxLaw

end Distribution

/-! ## §6 The StatLean adapter (as in `TransportedMediation.lean`) -/

section Certificate

variable {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P]
  {T Delta X : Ω → ℝ} {w0 : ℝ} {S0 S1 S2 : ℝ → ℝ} {κ : ℝ → ℝ → ℝ}

/-- The candidate as a StatLean `CandidateIF` (no centring constant: `E[hRepr] = 0`). -/
noncomputable def candidate (h : CoxLaw P T Delta X w0 S0 S1 S2 κ) : CandidateIF P where
  raw := hRepr P T Delta X S0 S1 κ w0
  memLp2 := h.hRepr_memLp
  mean_zero := h.hRepr_integral

/-- **The pathwise derivative** `dw(g) = ⟪hRepr, g⟫`, from the compiled representer. -/
noncomputable def derivCLM (h : CoxLaw P T Delta X w0 S0 S1 S2 κ)
    (Tg : Submodule ℝ ↥(L2ZeroMean P)) : ↥Tg →L[ℝ] ℝ :=
  (innerSL ℝ (h.hRepr_memLp.toLp (hRepr P T Delta X S0 S1 κ w0))).comp
    ((L2ZeroMean P).subtypeL.comp Tg.subtypeL)

theorem candidate_coe (h : CoxLaw P T Delta X w0 S0 S1 S2 κ) :
    ((candidate h).toL2ZeroMean : Lp ℝ 2 P)
      = h.hRepr_memLp.toLp (hRepr P T Delta X S0 S1 κ w0)
        - (∫ ω, hRepr P T Delta X S0 S1 κ w0 ω ∂P) • oneL2 P := by
  rw [h.hRepr_integral, zero_smul, sub_zero]
  rfl

theorem eif_clause (h : CoxLaw P T Delta X w0 S0 S1 S2 κ) :
    Pathwise.IsEfficientInfluenceFunction P (⊤ : Submodule ℝ ↥(L2ZeroMean P))
      (derivCLM h (⊤ : Submodule ℝ ↥(L2ZeroMean P)))
      (candidate h).toL2ZeroMean := by
  refine EIF.candidate_isEIF_of_full_tangent rfl ?_
  intro g
  have hg : integralL2 P ((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P) = 0 := by
    have hmem := (g : ↥(L2ZeroMean P)).property
    simpa [L2ZeroMean, LinearMap.mem_ker] using hmem
  have hcoe := candidate_coe h
  show inner ℝ ((candidate h).toL2ZeroMean) ((g : ↥(L2ZeroMean P))) = _
  rw [show (inner ℝ ((candidate h).toL2ZeroMean) ((g : ↥(L2ZeroMean P))) : ℝ)
        = inner ℝ (((candidate h).toL2ZeroMean : Lp ℝ 2 P))
            (((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P)) from rfl]
  rw [hcoe, inner_sub_left, real_inner_smul_left]
  simp only [derivCLM, ContinuousLinearMap.coe_comp', Function.comp_apply,
    Submodule.coe_subtypeL', Submodule.coe_subtype, innerSL_apply_apply]
  rw [show (inner ℝ (oneL2 P) (((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P)) : ℝ)
        = integralL2 P (((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P)) from rfl]
  rw [hg]
  ring

/-- **Headline.** For a law with a.s. binary `Δ`, the Andersen–Gill moment condition near
the root (`ag_moments`), `E[Δ X²] < ∞` and `E[(1 + X²) w₀^{2X}] < ∞`, risk
sets bounded away from zero at the observed times, a root `w₀ > 0` of the population
partial-likelihood score and nonsingular information, with the registered symbols
`S₀, S₁, S₂, κ` their definitions, the candidate `−ρ/Ψ'(w₀)` is the efficient
influence function of `⟪hRepr, ·⟫` on the full nonparametric tangent space. -/
theorem cox_score_root_isEIF (h : CoxLaw P T Delta X w0 S0 S1 S2 κ) :
    Pathwise.IsEfficientInfluenceFunction P (⊤ : Submodule ℝ ↥(L2ZeroMean P))
      (derivCLM h (⊤ : Submodule ℝ ↥(L2ZeroMean P)))
      (candidate h).toL2ZeroMean :=
  eif_clause h

end Certificate

#print axioms of_bounded_covariate
#print axioms DX_L2_of_X_L2
#print axioms ag_moments_of_sq
#print axioms abs_sub_le_of_deriv
#print axioms CoxLaw.exists_nbhd
#print axioms CoxLaw.riskMoment_zero_ge
#print axioms CoxLaw.hasDerivAt_riskMoment
#print axioms CoxLaw.hasDerivAt_scoreFun
#print axioms CoxLaw.deriv_scoreFun
#print axioms CoxLaw.jacobian_eq_neg_information_div
#print axioms CoxLaw.jacobian_ne_zero
#print axioms CoxLaw.jacobian_unique
#print axioms CoxLaw.wrong_sign_not_derivative
#print axioms CoxLaw.scoreFun_root
#print axioms CoxLaw.scoreU_memLp
#print axioms CoxLaw.kappa_integral
#print axioms CoxLaw.kappaAt_memLp
#print axioms CoxLaw.rho_integral
#print axioms CoxLaw.rho_memLp
#print axioms CoxLaw.hRepr_eq
#print axioms CoxLaw.hRepr_eq_w_mul_beta
#print axioms CoxLaw.hRepr_memLp
#print axioms CoxLaw.hRepr_integral
#print axioms CoxLaw.centring_constant_unique
#print axioms CoxLaw.representation
#print axioms CoxLaw.printed_fraction_ae_eq
#print axioms tiltLaw_integral
#print axioms tiltLaw_isProbabilityMeasure
#print axioms tiltScoreFun_eq_scoreFun_tiltLaw
#print axioms CoxLaw.hasDerivAt_tiltMoment
#print axioms CoxLaw.compensator_fubini
#print axioms CoxLaw.hasDerivAt_tiltScoreFun
#print axioms CoxLaw.hasDerivAt_scoreFun_tiltLaw
#print axioms CoxLaw.representer_ift_binding
#print axioms CoxLaw.representer_ift_binding_tiltLaw
#print axioms CoxLaw.rho_unique_distribution_derivative
#print axioms candidate_coe
#print axioms cox_score_root_isEIF

end

end AutoEIF.CoxScoreRoot
/-!
# Strictness: `DX_L2` admits laws with `E[X²] = ∞`

`CoxLaw` assumes `DX_L2 : MemLp (fun ω => Δ ω * X ω) 2 P`, i.e. `E[Δ X²] < ∞`, not
`X_L2 : MemLp X 2 P`, and the prelude's `DX_L2_of_X_L2` shows every law with `X_L2`
satisfies `DX_L2`. This file
proves the inclusion is STRICT: a concrete law on `ℕ` satisfies every field of `CoxLaw`
(the very structure the headline theorem quantifies over -- the prelude above is included
verbatim) while `E[X²] = ∞` (`coxLaw_strictly_weaker`), and the headline theorem applies
to it (`strict_isEIF`).

## The law (`w₀ = 1/2`, `ε = 1/4`)

* atoms `0`, `1`: events at `T = 1` with `X = 1`, `X = 0`, mass `1/4` each;
* atom `2`: censored at `T = 2` with `X = 1`, mass `1/4`;
* atoms `k + 3`: censored at `T = 1/2`, BEFORE the first event, with `X = 2^k`, mass
  `(1/8)(1/2)^k` (total `1/4`).

The heavy atoms carry `E[X²] = Σ (1/8) 2^k = ∞`, but `Δ = 0` there (so `Δ X ∈ {0, 1}`);
`w₀ ± ε = 1/4, 3/4 < 1` makes `(1 + X²)(w₀ ± ε)^X` and `(1 + X²) w₀^{2X}` bounded for
`X ≥ 0`; and `T = 1/2 < 1` keeps them out of every risk set at an event time, so the root
and the information are those of the core atoms: `S₀(1) = 1/2`, `S₁(1) = S₂(1) = 1/4`,
`S₁/S₀(1) = 1/2` = the mean of `X` over the events (`w₀ = 1/2` is the root),
`I_β = 1/8`; `S₀ ≥ 1/8` at every observed time (atom `2` is in every risk set).
-/

namespace AutoEIF.CoxScoreRootStrict

open MeasureTheory
open AutoEIF.CoxScoreRoot
open scoped ENNReal

noncomputable section

/-! ## The atoms -/

def psS : ℕ → ℝ
  | 0 => 1 / 4
  | 1 => 1 / 4
  | 2 => 1 / 4
  | k + 3 => 1 / 8 * (1 / 2) ^ k

def TS : ℕ → ℝ
  | 0 => 1
  | 1 => 1
  | 2 => 2
  | _ + 3 => 1 / 2

def DS : ℕ → ℝ
  | 0 => 1
  | 1 => 1
  | _ + 2 => 0

def XS : ℕ → ℝ
  | 0 => 1
  | 1 => 0
  | 2 => 1
  | k + 3 => 2 ^ k

theorem psS_nonneg (n : ℕ) : 0 ≤ psS n := by
  match n with
  | 0 => norm_num [psS]
  | 1 => norm_num [psS]
  | 2 => norm_num [psS]
  | k + 3 => simp only [psS]; positivity

theorem XS_nonneg (n : ℕ) : 0 ≤ XS n := by
  match n with
  | 0 => norm_num [XS]
  | 1 => norm_num [XS]
  | 2 => norm_num [XS]
  | k + 3 => simp only [XS]; positivity

theorem TS_le_two (n : ℕ) : TS n ≤ 2 := by
  match n with
  | 0 => norm_num [TS]
  | 1 => norm_num [TS]
  | 2 => norm_num [TS]
  | k + 3 => norm_num [TS]

theorem DS_bin (n : ℕ) : DS n = 0 ∨ DS n = 1 := by
  match n with
  | 0 => right; norm_num [DS]
  | 1 => right; norm_num [DS]
  | k + 2 => left; simp [DS]

theorem abs_DS_XS_le (n : ℕ) : |DS n * XS n| ≤ 1 := by
  match n with
  | 0 => norm_num [DS, XS]
  | 1 => norm_num [DS, XS]
  | k + 2 => simp [DS]

/-! ## The law -/

def PS : Measure ℕ := Measure.count.withDensity (fun n => ENNReal.ofReal (psS n))

theorem PS_singleton (n : ℕ) : PS {n} = ENNReal.ofReal (psS n) := by
  rw [PS, withDensity_apply _ (measurableSet_singleton n), lintegral_singleton,
    Measure.count_singleton, mul_one]

theorem PS_real_singleton (n : ℕ) : PS.real {n} = psS n := by
  rw [measureReal_def, PS_singleton, ENNReal.toReal_ofReal (psS_nonneg n)]

theorem summable_psS : Summable psS := by
  rw [← summable_nat_add_iff 3]
  exact (summable_geometric_two.mul_left (1 / 8)).congr fun k => rfl

theorem tsum_psS : ∑' n, psS n = 1 := by
  rw [← summable_psS.sum_add_tsum_nat_add 3]
  have e : (fun i => psS (i + 3)) = fun i => 1 / 8 * (1 / 2 : ℝ) ^ i := funext fun i => rfl
  rw [e, tsum_mul_left, tsum_geometric_two]
  norm_num [Finset.sum_range_succ, psS]

instance PS_isProb : IsProbabilityMeasure PS := by
  constructor
  rw [PS, withDensity_apply _ MeasurableSet.univ, Measure.restrict_univ, lintegral_count,
    ← ENNReal.ofReal_tsum_of_nonneg psS_nonneg summable_psS, tsum_psS, ENNReal.ofReal_one]

theorem integrable_of_bdd {f : ℕ → ℝ} (C : ℝ) (hf : ∀ n, |f n| ≤ C) : Integrable f PS :=
  Integrable.of_bound Measurable.of_discrete.aestronglyMeasurable C
    (Filter.Eventually.of_forall fun n => by rw [Real.norm_eq_abs]; exact hf n)

theorem integrable_PS_finite (f : ℕ → ℝ) (N : ℕ) (hf : ∀ n, N ≤ n → f n = 0) :
    Integrable f PS := by
  refine integrable_of_bdd (∑ i ∈ Finset.range N, |f i|) fun n => ?_
  by_cases hn : n < N
  · exact Finset.single_le_sum (f := fun i => |f i|) (fun i _ => abs_nonneg _)
      (Finset.mem_range.mpr hn)
  · rw [hf n (not_lt.mp hn), abs_zero]
    exact Finset.sum_nonneg fun i _ => abs_nonneg _

/-- A function vanishing beyond `N` integrates to the finite sum over the atoms `< N`. -/
theorem integral_PS_finite (f : ℕ → ℝ) (N : ℕ) (hf : ∀ n, N ≤ n → f n = 0) :
    ∫ n, f n ∂PS = ∑ n ∈ Finset.range N, psS n * f n := by
  rw [integral_countable (integrable_PS_finite f N hf),
    tsum_eq_sum (s := Finset.range N) (fun n hn => by
      rw [hf n (by simpa using hn), smul_zero])]
  refine Finset.sum_congr rfl fun n _ => ?_
  rw [PS_real_singleton, smul_eq_mul]

/-! ## The registered symbols, defined as the case declares them (`w₀ = 1/2`) -/

def S0S (t : ℝ) : ℝ := ∫ n, (1 / 2 : ℝ) ^ XS n * step (TS n - t) ∂PS

def S1S (t : ℝ) : ℝ := ∫ n, XS n * (1 / 2 : ℝ) ^ XS n * step (TS n - t) ∂PS

def S2S (t : ℝ) : ℝ := ∫ n, XS n ^ 2 * (1 / 2 : ℝ) ^ XS n * step (TS n - t) ∂PS

def κS (t x : ℝ) : ℝ :=
  ∫ n, (-(DS n * x * (1 / 2 : ℝ) ^ x * step (t - TS n) / S0S (TS n))
    + DS n * (1 / 2 : ℝ) ^ x * S1S (TS n) * step (t - TS n) / S0S (TS n) ^ 2) ∂PS

theorem step_heavy (k : ℕ) : step (TS (k + 3) - 1) = 0 := by
  simp only [TS]; norm_num [step]

theorem S0S_one : S0S 1 = 1 / 2 := by
  have h : ∀ n, 3 ≤ n → (1 / 2 : ℝ) ^ XS n * step (TS n - 1) = 0 := by
    intro n hn
    obtain ⟨k, rfl⟩ : ∃ k, n = k + 3 := ⟨n - 3, by omega⟩
    rw [step_heavy, mul_zero]
  rw [S0S, integral_PS_finite _ 3 h]
  norm_num [Finset.sum_range_succ, psS, XS, TS, step]

theorem S1S_one : S1S 1 = 1 / 4 := by
  have h : ∀ n, 3 ≤ n → XS n * (1 / 2 : ℝ) ^ XS n * step (TS n - 1) = 0 := by
    intro n hn
    obtain ⟨k, rfl⟩ : ∃ k, n = k + 3 := ⟨n - 3, by omega⟩
    rw [step_heavy, mul_zero]
  rw [S1S, integral_PS_finite _ 3 h]
  norm_num [Finset.sum_range_succ, psS, XS, TS, step]

theorem S2S_one : S2S 1 = 1 / 4 := by
  have h : ∀ n, 3 ≤ n → XS n ^ 2 * (1 / 2 : ℝ) ^ XS n * step (TS n - 1) = 0 := by
    intro n hn
    obtain ⟨k, rfl⟩ : ∃ k, n = k + 3 := ⟨n - 3, by omega⟩
    rw [step_heavy, mul_zero]
  rw [S2S, integral_PS_finite _ 3 h]
  norm_num [Finset.sum_range_succ, psS, XS, TS, step]

/-- The risk set at every observed time contains atom `2`: `S₀(t) ≥ 1/8` for `t ≤ 2`. -/
theorem S0S_ge {t : ℝ} (ht : t ≤ 2) : 1 / 8 ≤ S0S t := by
  have hnn : ∀ n, 0 ≤ (1 / 2 : ℝ) ^ XS n * step (TS n - t) := fun n =>
    mul_nonneg (Real.rpow_pos_of_pos (by norm_num) _).le (step_nonneg _)
  have hint : Integrable (fun n => (1 / 2 : ℝ) ^ XS n * step (TS n - t)) PS := by
    refine integrable_of_bdd 1 fun n => ?_
    have h1 : (1 / 2 : ℝ) ^ XS n ≤ 1 := Real.rpow_le_one (by norm_num) (by norm_num) (XS_nonneg n)
    rw [abs_of_nonneg (hnn n)]
    calc (1 / 2 : ℝ) ^ XS n * step (TS n - t) ≤ 1 * 1 :=
          mul_le_mul h1 (step_le_one _) (step_nonneg _) zero_le_one
      _ = 1 := one_mul _
  have hsub : ∀ n, 3 ≤ n
      → (if n = 2 then (1 / 2 : ℝ) ^ XS n * step (TS n - t) else 0) = 0 :=
    fun n hn => if_neg (by omega)
  have hle := integral_mono (integrable_PS_finite _ 3 hsub) hint (fun n => by
    dsimp only
    split_ifs
    · exact le_rfl
    · exact hnn n)
  rw [integral_PS_finite _ 3 hsub] at hle
  have e : step (2 - t) = 1 := by unfold step; rw [if_pos (by linarith)]
  rw [S0S]
  refine le_trans (le_of_eq ?_) hle
  norm_num [Finset.sum_range_succ, psS, XS, TS, e]

/-- `w₀ = 1/2` is EXACTLY a root of the closed-risk-set partial-likelihood score. -/
theorem rootS : ∫ n, DS n * (XS n - S1S (TS n) / S0S (TS n)) ∂PS = 0 := by
  have h : ∀ n, 2 ≤ n → DS n * (XS n - S1S (TS n) / S0S (TS n)) = 0 := by
    intro n hn
    obtain ⟨k, rfl⟩ : ∃ k, n = k + 2 := ⟨n - 2, by omega⟩
    simp [DS]
  rw [integral_PS_finite _ 2 h]
  norm_num [Finset.sum_range_succ, psS, DS, XS, TS, S0S_one, S1S_one]

/-- Nonsingular information: `I_β = 1/8`. -/
theorem infoS :
    ∫ n, DS n * (S2S (TS n) / S0S (TS n) - (S1S (TS n) / S0S (TS n)) ^ 2) ∂PS = 1 / 8 := by
  have h : ∀ n, 2 ≤ n
      → DS n * (S2S (TS n) / S0S (TS n) - (S1S (TS n) / S0S (TS n)) ^ 2) = 0 := by
    intro n hn
    obtain ⟨k, rfl⟩ : ∃ k, n = k + 2 := ⟨n - 2, by omega⟩
    simp [DS]
  rw [integral_PS_finite _ 2 h]
  norm_num [Finset.sum_range_succ, psS, DS, TS, S0S_one, S1S_one, S2S_one]

/-! ## The moment fields -/

/-- `(1 + y²) v^y ≤ 32` for `0 < v ≤ 3/4`, `y ≥ 0` (`log(3/4) ≤ −1/4` and
`e^{y/4} ≥ 1 + y/4 + y²/32`). -/
theorem bound_sq_rpow {v y : ℝ} (hv : 0 < v) (hv34 : v ≤ 3 / 4) (hy : 0 ≤ y) :
    (1 + y ^ 2) * v ^ y ≤ 32 := by
  have h1 : v ^ y ≤ (3 / 4 : ℝ) ^ y := Real.rpow_le_rpow hv.le hv34 hy
  have hlog : Real.log (3 / 4 : ℝ) ≤ -1 / 4 := by
    have := Real.log_le_sub_one_of_pos (by norm_num : (0 : ℝ) < 3 / 4); linarith
  have h2 : (3 / 4 : ℝ) ^ y ≤ Real.exp (-(y / 4)) := by
    rw [Real.rpow_def_of_pos (by norm_num)]
    apply Real.exp_le_exp.mpr
    nlinarith [mul_le_mul_of_nonneg_right hlog hy]
  have h3 : 1 + y / 4 + (y / 4) ^ 2 / 2 ≤ Real.exp (y / 4) :=
    Real.quadratic_le_exp_of_nonneg (by linarith)
  have h4 : Real.exp (y / 4) * Real.exp (-(y / 4)) = 1 := by
    rw [← Real.exp_add]; simp
  have hpos := Real.exp_pos (-(y / 4))
  calc (1 + y ^ 2) * v ^ y ≤ (1 + y ^ 2) * Real.exp (-(y / 4)) :=
        mul_le_mul_of_nonneg_left (h1.trans h2) (by positivity)
    _ ≤ (32 * Real.exp (y / 4)) * Real.exp (-(y / 4)) :=
        mul_le_mul_of_nonneg_right (by nlinarith [h3, sq_nonneg y]) hpos.le
    _ = 32 := by rw [mul_assoc, h4, mul_one]

/-! ## The witness of strictness -/

/-- **Every field of `CoxLaw`** holds at the heavy-tailed law. -/
theorem strict_coxLaw : CoxLaw PS TS DS XS (1 / 2) S0S S1S S2S κS where
  T_meas := Measurable.of_discrete
  Delta_meas := Measurable.of_discrete
  X_meas := Measurable.of_discrete
  Delta_bin := Filter.Eventually.of_forall DS_bin
  ag_moments := ⟨1 / 4, by norm_num, by norm_num, integrable_of_bdd 64 fun n => by
    have hx := XS_nonneg n
    have h1 := bound_sq_rpow (v := 1 / 2 - 1 / 4) (by norm_num) (by norm_num) hx
    have h2 := bound_sq_rpow (v := 1 / 2 + 1 / 4) (by norm_num) (by norm_num) hx
    have p1 := Real.rpow_pos_of_pos (by norm_num : (0 : ℝ) < 1 / 2 - 1 / 4) (XS n)
    have p2 := Real.rpow_pos_of_pos (by norm_num : (0 : ℝ) < 1 / 2 + 1 / 4) (XS n)
    rw [abs_of_nonneg (mul_nonneg (by positivity) (add_nonneg p1.le p2.le))]
    nlinarith⟩
  DX_L2 := MemLp.of_bound Measurable.of_discrete.aestronglyMeasurable 1
    (Filter.Eventually.of_forall fun n => by rw [Real.norm_eq_abs]; exact abs_DS_XS_le n)
  exp_L2 := integrable_of_bdd 32 fun n => by
    have hx := XS_nonneg n
    have h1 := bound_sq_rpow (v := 1 / 2) (by norm_num) (by norm_num)
      (by linarith : (0 : ℝ) ≤ 2 * XS n)
    have p := Real.rpow_pos_of_pos (by norm_num : (0 : ℝ) < 1 / 2) (2 * XS n)
    rw [abs_of_nonneg (mul_nonneg (by positivity) p.le)]
    have hm : (1 + XS n ^ 2) * (1 / 2 : ℝ) ^ (2 * XS n)
        ≤ (1 + (2 * XS n) ^ 2) * (1 / 2 : ℝ) ^ (2 * XS n) :=
      mul_le_mul_of_nonneg_right (by nlinarith) p.le
    linarith
  w0_pos := by norm_num
  S0_def := fun _ => rfl
  S1_def := fun _ => rfl
  S2_def := fun _ => rfl
  κ_def := fun _ _ => rfl
  risk_lb := ⟨1 / 8, by norm_num, Filter.Eventually.of_forall fun n => S0S_ge (TS_le_two n)⟩
  root := rootS
  info_ne := by rw [infoS]; norm_num

/-- The heavy atoms alone carry `Σ_{k < N} (1/8)(1/2)^k (2^k)² = Σ_{k < N} 2^k/8 ≥ N/8`. -/
theorem sum_sq_ge (N : ℕ) : (N : ℝ) / 8 ≤ ∑ n ∈ Finset.range (N + 3), psS n * XS n ^ 2 := by
  induction N with
  | zero =>
    simp only [Nat.cast_zero, zero_div]
    exact Finset.sum_nonneg fun n _ => mul_nonneg (psS_nonneg n) (sq_nonneg _)
  | succ N ih =>
    rw [show N + 1 + 3 = (N + 3) + 1 by omega, Finset.sum_range_succ]
    have hterm : 1 / 8 ≤ psS (N + 3) * XS (N + 3) ^ 2 := by
      simp only [psS, XS]
      have h1 : (1 / 2 : ℝ) ^ N * 2 ^ N = 1 := by rw [← mul_pow]; norm_num
      have e : (1 / 8 : ℝ) * (1 / 2) ^ N * ((2 : ℝ) ^ N) ^ 2 = 1 / 8 * 2 ^ N := by
        calc (1 / 8 : ℝ) * (1 / 2) ^ N * ((2 : ℝ) ^ N) ^ 2
            = 1 / 8 * ((1 / 2) ^ N * 2 ^ N) * 2 ^ N := by ring
          _ = 1 / 8 * 2 ^ N := by rw [h1, mul_one]
      rw [e]
      have : (1 : ℝ) ≤ 2 ^ N := one_le_pow₀ (by norm_num)
      linarith
    push_cast
    linarith

/-- **`E[X²] = ∞` at the heavy-tailed law**: `X ∉ L²(P)`. -/
theorem not_memLp_XS : ¬ MemLp XS 2 PS := by
  intro hX
  have hint := hX.integrable_sq
  obtain ⟨N, hN⟩ := exists_nat_gt (8 * ∫ n, XS n ^ 2 ∂PS)
  have htr : ∀ n, N + 3 ≤ n → (if n < N + 3 then XS n ^ 2 else 0) = 0 :=
    fun n hn => if_neg (by omega)
  have hle := integral_mono (integrable_PS_finite _ (N + 3) htr) hint (fun n => by
    dsimp only
    split_ifs
    · exact le_rfl
    · exact sq_nonneg _)
  rw [integral_PS_finite _ (N + 3) htr] at hle
  have e : ∑ n ∈ Finset.range (N + 3), psS n * (if n < N + 3 then XS n ^ 2 else 0)
      = ∑ n ∈ Finset.range (N + 3), psS n * XS n ^ 2 :=
    Finset.sum_congr rfl fun n hn => by rw [if_pos (Finset.mem_range.mp hn)]
  rw [e] at hle
  have := sum_sq_ge N
  linarith

/-- **The `DX_L2` version of `CoxLaw` is STRICTLY weaker than the `X_L2` version**: a law
satisfying every field of `CoxLaw` at which `E[X²] = ∞`. -/
theorem coxLaw_strictly_weaker :
    CoxLaw PS TS DS XS (1 / 2) S0S S1S S2S κS ∧ ¬ MemLp XS 2 PS :=
  ⟨strict_coxLaw, not_memLp_XS⟩

/-- The headline theorem applies at the heavy-tailed law. -/
theorem strict_isEIF :
    Pathwise.IsEfficientInfluenceFunction PS
      (⊤ : Submodule ℝ ↥(AsymptoticStatistics.Core.Hilbert.L2ZeroMean PS))
      (derivCLM strict_coxLaw
        (⊤ : Submodule ℝ ↥(AsymptoticStatistics.Core.Hilbert.L2ZeroMean PS)))
      (candidate strict_coxLaw).toL2ZeroMean :=
  cox_score_root_isEIF strict_coxLaw

end

#print axioms tsum_psS
#print axioms PS_isProb
#print axioms integral_PS_finite
#print axioms S0S_one
#print axioms S0S_ge
#print axioms rootS
#print axioms infoS
#print axioms bound_sq_rpow
#print axioms strict_coxLaw
#print axioms not_memLp_XS
#print axioms coxLaw_strictly_weaker
#print axioms strict_isEIF

end AutoEIF.CoxScoreRootStrict
