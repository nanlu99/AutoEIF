/-!
# Witness: the prelude's hypotheses are satisfiable, not degenerately; the audit mutants
  fail; and the held definitions, from which `ū = v̄` is derived, are load-bearing

WHY THIS SECTION EXISTS. A theorem whose hypotheses nothing satisfies compiles and
says nothing. `TransportLaw` is an interacting premise set -- two populations, a
selection model, the SOURCE outcome regression, the TARGET intermediate, mediator
and treatment laws, and Rudolph et al.'s held definitions of `u, ū, v, v̄` against the
two target-arm kernels -- and that they can hold at once, non-degenerately, is a
claim. This section proves it for the very `TransportLaw` that the headline
`transported_mediation_isEIF` quantifies over (the prelude above is embedded
verbatim, not restated), then shows that the nine audit mutants of
`tests/test_transported_mediation.py` (`_mutants()`) fail at the same law, and
that the held definitions are load-bearing: the prelude
DERIVES `v̄ = ū` from them (`TransportLaw.fubini`) instead of assuming it, and
without them it fails.

## The law (64 atoms)

`ω = (S, W, A, Z, M, V)`, all binary; `a' = 1`, `a* = 0`. `P(S = 1) = 1/2`,
`P(W = 1 | S) = 1/2`, `P(V = 1) = 1/2` (the outcome's noise),
`P(A = 1 | S, W) = gA`, `P(Z = 1 | S, A, W) = zq`, `P(M = 1 | S, A, Z) = pm` (tables
below), and `Y = f(S, A, Z, M, W) + sgn V` with
`f = 2Z + 3M + ZM + W + (1 − S)(1 + M) + A`. Every atom has positive mass.

* In the target, `Z` moves with `(A, W)` and `M` moves with `Z` in both arms, so
  `Z` and `M` are dependent (`q ≠ r`), and the mediator law given `Z` is not the
  marginal one (`u ≠ u_cond`, `v ≠ v_cond`).
* The two populations' covariate-treatment-mediator laws differ, so the selection
  model `c` is not constant and the transport odds `(1 − c)/c` is `9/4` at one cell
  and `1/4` at another.
* The two populations' outcome laws differ (`b ≠ b_S0`), and `Y` is genuinely
  random given `σ(S, A, Z, M, W)`.
* θ^T = `49/12`; ū = v̄ = `25/8` (W = 0) and `121/24` (W = 1).

## The named objects are kernel-checked, not trusted tables

Every object the candidate or a mutant reads is either DEFINED from the others
exactly as Rudolph et al. define it (`u`, `ū`, `v`, `v̄`, `u_cond`, `v_cond` as finite
sums; `b`, `b_S0` as the generating outcome mean) or PROVED to be the conditional
probability it names, by a conditional expectation at the law: `selection_c`,
`target_g`, `target_q`, `target_r`, `target_e`, `target_pM`, `target_M_given_Z`,
`reg_bW` (the source regression `b`), `target_bS0`. `TransportLaw` is instantiated
here with Boolean tables in the shape `transported_mediation_codegen.law_args` gives
(`c ω = c(1, a', Z, M, W)`,
`r ω = r(Z, a', M, W)`, `g ω = g(1, W)`, `e ω = e(1, M, W)`, `wY`, `wU`, `wV` built
from them, `B = b(a', Z, M, W)`, `U = u(Z, W)`, `Ub = ū(W)`, `V = v(M, W)`,
`Vbar = v̄(W)`, then the covariate `W`, the kernels and `b(a', ·, ·, ·)`, `u`, `ū`,
`v`, `v̄` on the real line); that the codegen's exact arguments are satisfied is proved
separately, after this namespace (`Generated.generated_law_inhabited`). The kernels are the target-arm conditional laws
`κZ(w) = P(Z ∈ · | S = 0, A = a', W = w)` and `κM(w) = P(M ∈ · | S = 0, A = a*,
W = w)`, two-point laws on `{0, 1}` (`target_q`, `target_pM` check their weights),
and the real-line heads are the held integrals against them (`heldW`).

## What is proved

* `witness_law` -- every field of `TransportLaw`, the held definitions included
  (`heldW`, `Ub_atW`, `Vbar_atW`); `fubini_derived` -- the prelude's derived `v̄ = ū`
  at the witness;
* `witness_isEIF` -- the headline applies at the witness;
* `theta_eq`, `candidate_not_ae_zero`, `named_eq_candidate` (the hand-written
  reference candidate IS the prelude's candidate at the witness);
* non-degeneracy: `transport_odds_values`, `q_ne_r`, `b_ne_bS0`,
  `Y_not_u2_measurable`;
* the nine mutants FAIL to represent the compiled derivative `⟪hRepr, ·⟫` on
  mean-zero `L²` scores (`*_fails`, by `mutant_fails_of_two_atoms`);
* `fubini_not_implied` -- with `V' = v(M, W) + 1`, `Vbar' = v̄(W) + 1`, `v' = v + 1`
  and `v̄' = v̄ + 1`, every field that mentions `V`, `Vbar`, `v` or `v̄` other than the
  held definition `v_def` holds (`V_L2`, `reg_v`, `Vbar_at`, `vbar_def`; the others do
  not mention them and are `witness_law`'s), while `v_def` and `v̄' = ū` fail;
  `fubini_needed` -- at that law the representer rendered by the codegen has mean
  `1 ≠ 0`. `v̄ = ū` is not an assumed field; these two theorems show it is not a
  consequence of the remaining fields and that the held definitions, which supply
  it, cannot be dropped.

## What it does not do

It certifies nothing beyond applying the prelude's headline at one law; it proves
nothing about AutoEIF's derivation.
-/

namespace AutoEIF.TransportedMediationWitness

open MeasureTheory
open AutoEIF.TransportedMediation
open AutoEIF.FiniteLawInfra
open scoped ENNReal

noncomputable section

/-! ## §W1 Atoms and the generating law -/

/-- An atom `(S, W, A, Z, M, V)`: population, covariate, treatment, intermediate
confounder, mediator, and the fair sign `V` of the outcome's noise. -/
abbrev ΩW := Bool × Bool × Bool × Bool × Bool × Bool

/-- `0/1` from a Boolean coordinate. -/
@[simp] def b2r (b : Bool) : ℝ := if b then 1 else 0

/-- `±1` from a Boolean coordinate. -/
@[simp] def sgn (b : Bool) : ℝ := if b then 1 else -1

/-- `P(X = x)` for a binary `X` with `P(X = 1) = q`. -/
@[simp] def bern (x : Bool) (q : ℝ) : ℝ := if x then q else 1 - q

/-- `P(A = 1 | S = s, W = w)`: `1/2` and `2/3` in the target, `1/2` in the source. -/
@[simp] def gA (s w : Bool) : ℝ := if s then 1 / 2 else if w then 2 / 3 else 1 / 2

/-- `P(Z = 1 | S = s, A = a, W = w)`: it moves with `A` and `W` in the target. -/
@[simp] def zq (s a w : Bool) : ℝ :=
  if s then 1 / 2 else if a then (if w then 1 / 2 else 1 / 4) else (if w then 3 / 4 else 1 / 2)

/-- `P(M = 1 | S = s, A = a, Z = z, W = w)`: in the target it moves with `Z` in both
arms; `1/2` in the source. -/
@[simp] def pm (s a z : Bool) : ℝ :=
  if s then 1 / 2 else if a then (if z then 3 / 4 else 1 / 4) else (if z then 2 / 3 else 1 / 3)

/-- The outcome mean `f(s, a, z, m, w) = 2z + 3m + zm + w + (1 − s)(1 + m) + a`: the
populations' outcome laws differ. -/
@[simp] def fY (s a z m w : Bool) : ℝ :=
  2 * b2r z + 3 * b2r m + b2r z * b2r m + b2r w + (1 - b2r s) * (1 + b2r m) + b2r a

/-- The atom weights: `P(S = s) = P(W = w | S) = P(V = v) = 1/2`, then `A`, `Z`, `M`
from `gA`, `zq`, `pm`. -/
@[simp] def pW (ω : ΩW) : ℝ :=
  1 / 8 * bern ω.2.2.1 (gA ω.1 ω.2.1) * bern ω.2.2.2.1 (zq ω.1 ω.2.2.1 ω.2.1)
    * bern ω.2.2.2.2.1 (pm ω.1 ω.2.2.1 ω.2.2.2.1)

/-! ## §W2 The named objects of Theorem 2 (`a' = 1`, `a* = 0`) -/

/-- `c(1, a', z, m, w) = P(S = 1 | A = a', Z = z, M = m, W = w)`, the selection model
(checked: `selection_c`). -/
@[simp] def cT (z m w : Bool) : ℝ :=
  if z then (if m then (if w then 1 / 3 else 4 / 7) else (if w then 3 / 5 else 4 / 5))
  else (if m then (if w then 3 / 5 else 4 / 7) else (if w then 1 / 3 else 4 / 13))

/-- `g(a' | w) = P(A = a' | W = w, S = 0)` (checked: `target_g`). -/
@[simp] def gT (w : Bool) : ℝ := if w then 2 / 3 else 1 / 2

/-- `q(z | a', w) = P(Z = z | A = a', W = w, S = 0)`, level first (checked:
`target_q`). -/
@[simp] def qT (z w : Bool) : ℝ := bern z (if w then 1 / 2 else 1 / 4)

/-- `r(z | a', m, w) = P(Z = z | A = a', M = m, W = w, S = 0)` (checked:
`target_r`). -/
@[simp] def rT (z m w : Bool) : ℝ :=
  bern z (if m then (if w then 3 / 4 else 1 / 2) else (if w then 1 / 4 else 1 / 10))

/-- `e(a' | m, w) = P(A = a' | M = m, W = w, S = 0)` (checked: `target_e`). -/
@[simp] def eT (m w : Bool) : ℝ :=
  if m then (if w then 12 / 19 else 3 / 7) else (if w then 12 / 17 else 5 / 9)

/-- `p(m | a, w) = P(M = m | A = a, W = w, S = 0)`, `Z` integrated out (checked:
`target_pM`). -/
@[simp] def pMT (m a w : Bool) : ℝ :=
  bern m (if a then (if w then 1 / 2 else 3 / 8) else (if w then 7 / 12 else 1 / 2))

/-- `b(a', z, m, w) = E[Y | S = 1, A = a', Z = z, M = m, W = w]`, the SOURCE
regression (checked: `reg_bW`). -/
@[simp] def bT (z m w : Bool) : ℝ := fY true true z m w

/-- `E[Y | S = 0, A = a', Z = z, M = m, W = w]`, the TARGET's regression, read by the
"outcome regression from the target" mutant (checked: `target_bS0`). -/
@[simp] def bS0T (z m w : Bool) : ℝ := fY false true z m w

/-- `u(z, w) = Σ_m b(a', z, m, w) p(m | a*, w)`: `z` HELD, the mediator drawn from the
target's `a*` arm (Rudolph et al.'s definition; a product measure). -/
@[simp] def uT (z w : Bool) : ℝ := bT z true w * pMT true false w + bT z false w * pMT false false w

/-- `ū(w) = Σ_z q(z | a', w) u(z, w)`. -/
@[simp] def ubarT (w : Bool) : ℝ := qT true w * uT true w + qT false w * uT false w

/-- `v(m, w) = Σ_z b(a', z, m, w) q(z | a', w)`: `m` HELD. -/
@[simp] def vT (m w : Bool) : ℝ := bT true m w * qT true w + bT false m w * qT false w

/-- `v̄(w) = Σ_m p(m | a*, w) v(m, w)`. -/
@[simp] def vbarT (w : Bool) : ℝ := pMT true false w * vT true w + pMT false false w * vT false w

/-- The WRONG `u` of the "conditional u for held u" mutant,
`E[b(a', z, M, w) | Z = z, S = 0, A = a*, W = w]
 = Σ_m b(a', z, m, w) P(M = m | Z = z, S = 0, A = a*, W = w)` (the conditional mediator
law is checked: `target_M_given_Z`). -/
@[simp] def ucondT (z w : Bool) : ℝ :=
  bT z true w * bern true (pm false false z) + bT z false w * bern false (pm false false z)

/-- The WRONG `v` of the "conditional v without h_Z" mutant,
`E[b(a', Z, m, w) | M = m, S = 0, A = a', W = w] = Σ_z b(a', z, m, w) r(z | a', m, w)`. -/
@[simp] def vcondT (m w : Bool) : ℝ := bT true m w * rT true m w + bT false m w * rT false m w

/-! ## §W3 The observation and the law's arguments, in the shape the codegen gives them -/

/-- `S`. -/
@[simp] def SW (ω : ΩW) : ℝ := b2r ω.1
/-- `A`. -/
@[simp] def AW (ω : ΩW) : ℝ := b2r ω.2.2.1
/-- `Z`. -/
@[simp] def ZW (ω : ΩW) : ℝ := b2r ω.2.2.2.1
/-- `M`. -/
@[simp] def MW (ω : ΩW) : ℝ := b2r ω.2.2.2.2.1
/-- `Y = f(S, A, Z, M, W) + sgn V`. -/
@[simp] def YW (ω : ΩW) : ℝ := fY ω.1 ω.2.2.1 ω.2.2.2.1 ω.2.2.2.2.1 ω.2.1 + sgn ω.2.2.2.2.2
/-- `1{A = a'}`. -/
@[simp] def IA1W (ω : ΩW) : ℝ := AW ω
/-- `1{A = a*}`. -/
@[simp] def IA0W (ω : ΩW) : ℝ := 1 - AW ω
/-- `t(1) = P(S = 1)` (`t_massW`). -/
@[simp] def t1W : ℝ := 1 / 2
/-- `c(1, a', Z, M, W)`. -/
@[simp] def cW (ω : ΩW) : ℝ := cT ω.2.2.2.1 ω.2.2.2.2.1 ω.2.1
/-- `r(Z, a', M, W)`. -/
@[simp] def rW (ω : ΩW) : ℝ := rT ω.2.2.2.1 ω.2.2.2.2.1 ω.2.1
/-- `g(1, W)`. -/
@[simp] def gW (ω : ΩW) : ℝ := gT ω.2.1
/-- `e(1, M, W)`. -/
@[simp] def eW (ω : ΩW) : ℝ := eT ω.2.2.2.2.1 ω.2.1
/-- `q(Z, a', W)`. -/
@[simp] def qW (ω : ΩW) : ℝ := qT ω.2.2.2.1 ω.2.1
/-- `w_Y = (1 − c)/c · (q/r)(g/(1 − g))((1 − e)/e) · (1 − t(1))⁻¹ · g⁻¹`: the transport odds
times Rudolph et al.'s `h_M`, over `P(S = 0) g(a' | W)` (the codegen's `wY`). -/
@[simp] def wYW (ω : ΩW) : ℝ :=
  (1 - cW ω) / cW ω * ((qW ω / rW ω) * (gW ω / (1 - gW ω)) * ((1 - eW ω) / eW ω))
    * (1 - t1W)⁻¹ * (gW ω)⁻¹
/-- `w_U = (1 − t(1))⁻¹ g⁻¹`. -/
@[simp] def wUW (ω : ΩW) : ℝ := (1 - t1W)⁻¹ * (gW ω)⁻¹
/-- `w_V = (1 − t(1))⁻¹ (1 − g)⁻¹`. -/
@[simp] def wVW (ω : ΩW) : ℝ := (1 - t1W)⁻¹ * (1 - gW ω)⁻¹
/-- `B = b(a', Z, M, W)`. -/
@[simp] def BW (ω : ΩW) : ℝ := bT ω.2.2.2.1 ω.2.2.2.2.1 ω.2.1
/-- `U = u(Z, W)`. -/
@[simp] def UW (ω : ΩW) : ℝ := uT ω.2.2.2.1 ω.2.1
/-- `Ub = ū(W)`. -/
@[simp] def UbW (ω : ΩW) : ℝ := ubarT ω.2.1
/-- `V = v(M, W)`. -/
@[simp] def VW (ω : ΩW) : ℝ := vT ω.2.2.2.2.1 ω.2.1
/-- `Vbar = v̄(W)`. -/
@[simp] def VbarW (ω : ΩW) : ℝ := vbarT ω.2.1

/-! ## §W4 The σ-algebras, as comaps of coordinate projections -/

/-- `(S, A, W)`. -/
def projSAW (ω : ΩW) : Bool × Bool × Bool := (ω.1, ω.2.2.1, ω.2.1)
/-- `(S, A, Z, M, W)`. -/
def projSAZMW (ω : ΩW) : Bool × Bool × Bool × Bool × Bool :=
  (ω.1, ω.2.2.1, ω.2.2.2.1, ω.2.2.2.2.1, ω.2.1)
/-- `(A, Z, M, W)`. -/
def projAZMW (ω : ΩW) : Bool × Bool × Bool × Bool := (ω.2.2.1, ω.2.2.2.1, ω.2.2.2.2.1, ω.2.1)
/-- `(S, W)`. -/
def projSW (ω : ΩW) : Bool × Bool := (ω.1, ω.2.1)
/-- `(S, A, M, W)`. -/
def projSAMW (ω : ΩW) : Bool × Bool × Bool × Bool := (ω.1, ω.2.2.1, ω.2.2.2.2.1, ω.2.1)
/-- `(S, M, W)`. -/
def projSMW (ω : ΩW) : Bool × Bool × Bool := (ω.1, ω.2.2.2.2.1, ω.2.1)
/-- `(S, A, Z, W)`. -/
def projSAZW (ω : ΩW) : Bool × Bool × Bool × Bool := (ω.1, ω.2.2.1, ω.2.2.2.1, ω.2.1)

/-- `u1 = σ(S, A, W)`. -/
@[reducible] def u1W : MeasurableSpace ΩW := MeasurableSpace.comap projSAW inferInstance
/-- `u2 = σ(S, A, Z, M, W)`. -/
@[reducible] def u2W : MeasurableSpace ΩW := MeasurableSpace.comap projSAZMW inferInstance
/-- `σ(A, Z, M, W)` (the selection model). -/
@[reducible] def ucW : MeasurableSpace ΩW := MeasurableSpace.comap projAZMW inferInstance
/-- `σ(S, W)` (the target treatment law). -/
@[reducible] def ugW : MeasurableSpace ΩW := MeasurableSpace.comap projSW inferInstance
/-- `σ(S, A, M, W)` (`r`). -/
@[reducible] def urW : MeasurableSpace ΩW := MeasurableSpace.comap projSAMW inferInstance
/-- `σ(S, M, W)` (`e`). -/
@[reducible] def ueW : MeasurableSpace ΩW := MeasurableSpace.comap projSMW inferInstance
/-- `σ(S, A, Z, W)` (the mediator law given `Z`). -/
@[reducible] def uzW : MeasurableSpace ΩW := MeasurableSpace.comap projSAZW inferInstance

/-! ## §W5 Fibre sums and measurability -/

theorem fib_SAW (l : Bool × Bool × Bool) (f : ΩW → ℝ) :
    ∑ ω, (if projSAW ω = l then f ω else 0)
      = ∑ z : Bool, ∑ m : Bool, ∑ v : Bool, f (l.1, l.2.2, l.2.1, z, m, v) := by
  obtain ⟨s, a, w⟩ := l
  cases s <;> cases a <;> cases w <;> simp [Fintype.sum_prod_type, projSAW]

theorem fib_SAZMW (l : Bool × Bool × Bool × Bool × Bool) (f : ΩW → ℝ) :
    ∑ ω, (if projSAZMW ω = l then f ω else 0)
      = ∑ v : Bool, f (l.1, l.2.2.2.2, l.2.1, l.2.2.1, l.2.2.2.1, v) := by
  obtain ⟨s, a, z, m, w⟩ := l
  cases s <;> cases a <;> cases z <;> cases m <;> cases w <;>
    simp [Fintype.sum_prod_type, projSAZMW]

theorem fib_AZMW (l : Bool × Bool × Bool × Bool) (f : ΩW → ℝ) :
    ∑ ω, (if projAZMW ω = l then f ω else 0)
      = ∑ s : Bool, ∑ v : Bool, f (s, l.2.2.2, l.1, l.2.1, l.2.2.1, v) := by
  obtain ⟨a, z, m, w⟩ := l
  cases a <;> cases z <;> cases m <;> cases w <;>
    simp [Fintype.sum_prod_type, projAZMW]

theorem fib_SW (l : Bool × Bool) (f : ΩW → ℝ) :
    ∑ ω, (if projSW ω = l then f ω else 0)
      = ∑ a : Bool, ∑ z : Bool, ∑ m : Bool, ∑ v : Bool, f (l.1, l.2, a, z, m, v) := by
  obtain ⟨s, w⟩ := l
  cases s <;> cases w <;> simp [Fintype.sum_prod_type, projSW]

theorem fib_SAMW (l : Bool × Bool × Bool × Bool) (f : ΩW → ℝ) :
    ∑ ω, (if projSAMW ω = l then f ω else 0)
      = ∑ z : Bool, ∑ v : Bool, f (l.1, l.2.2.2, l.2.1, z, l.2.2.1, v) := by
  obtain ⟨s, a, m, w⟩ := l
  cases s <;> cases a <;> cases m <;> cases w <;>
    simp [Fintype.sum_prod_type, projSAMW]

theorem fib_SMW (l : Bool × Bool × Bool) (f : ΩW → ℝ) :
    ∑ ω, (if projSMW ω = l then f ω else 0)
      = ∑ a : Bool, ∑ z : Bool, ∑ v : Bool, f (l.1, l.2.2, a, z, l.2.1, v) := by
  obtain ⟨s, m, w⟩ := l
  cases s <;> cases m <;> cases w <;> simp [Fintype.sum_prod_type, projSMW]

theorem fib_SAZW (l : Bool × Bool × Bool × Bool) (f : ΩW → ℝ) :
    ∑ ω, (if projSAZW ω = l then f ω else 0)
      = ∑ m : Bool, ∑ v : Bool, f (l.1, l.2.2.2, l.2.1, l.2.2.1, m, v) := by
  obtain ⟨s, a, z, w⟩ := l
  cases s <;> cases a <;> cases z <;> cases w <;>
    simp [Fintype.sum_prod_type, projSAZW]

/-- A representative atom of a `σ(S, A, W)` cell. -/
def embSAW (l : Bool × Bool × Bool) : ΩW := (l.1, l.2.2, l.2.1, false, false, false)

/-- A representative atom of a `σ(S, A, Z, M, W)` cell. -/
def embSAZMW (l : Bool × Bool × Bool × Bool × Bool) : ΩW :=
  (l.1, l.2.2.2.2, l.2.1, l.2.2.1, l.2.2.2.1, false)

theorem sm_u1 (f : ΩW → ℝ) (hf : ∀ ω, f ω = f (embSAW (projSAW ω))) :
    StronglyMeasurable[u1W] f :=
  (measurable_comap_of_factor projSAW f
    (fun ω ω' h => by rw [hf ω, hf ω', h])).stronglyMeasurable

theorem sm_u2 (f : ΩW → ℝ) (hf : ∀ ω, f ω = f (embSAZMW (projSAZMW ω))) :
    StronglyMeasurable[u2W] f :=
  (measurable_comap_of_factor projSAZMW f
    (fun ω ω' h => by rw [hf ω, hf ω', h])).stronglyMeasurable

/-- Every function on the finite sample space is bounded. -/
theorem bdd_fin (f : ΩW → ℝ) : ∃ C, ∀ ω, |f ω| ≤ C :=
  ⟨∑ ω, |f ω|, fun ω => Finset.single_le_sum (f := fun ω => |f ω|)
    (fun i _ => abs_nonneg (f i)) (Finset.mem_univ ω)⟩

/-! ## §W5b The held definitions on the real line

The certificate binds `TransportLaw`'s held-definition arguments on `ℝ`: the covariate
coordinate `W`, the two kernels, `(z, m, w) ↦ b(a', z, m, w)` and the heads `u, ubar, v,
vbar`. A real level `x` is read as the Boolean `x = 1` (`rb`), and the kernels are the
target-arm conditional laws, two-point laws on `{0, 1}`. -/

/-- A real level, read as a Boolean. -/
def rb (x : ℝ) : Bool := decide (x = 1)

@[simp] theorem rb_one : rb 1 = true := by norm_num [rb]
@[simp] theorem rb_zero : rb 0 = false := by norm_num [rb]

/-- The two-point law with mass `p` at `1` and `1 − p` at `0`. -/
def twoPt (p : ℝ) : Measure ℝ :=
  ENNReal.ofReal p • Measure.dirac (1 : ℝ) + ENNReal.ofReal (1 - p) • Measure.dirac (0 : ℝ)

theorem twoPt_prob {p : ℝ} (h0 : 0 ≤ p) (h1 : p ≤ 1) : IsProbabilityMeasure (twoPt p) := by
  constructor
  simp only [twoPt, Measure.add_apply, Measure.smul_apply, measure_univ, smul_eq_mul, mul_one]
  rw [← ENNReal.ofReal_add h0 (by linarith)]
  simp

/-- Integration against a two-point law. -/
theorem integral_twoPt (f : ℝ → ℝ) {p : ℝ} (h0 : 0 ≤ p) (h1 : p ≤ 1) :
    ∫ x, f x ∂(twoPt p) = p * f 1 + (1 - p) * f 0 := by
  have i1 : Integrable f (ENNReal.ofReal p • Measure.dirac (1 : ℝ)) :=
    (integrable_dirac enorm_lt_top).smul_measure ENNReal.ofReal_ne_top
  have i0 : Integrable f (ENNReal.ofReal (1 - p) • Measure.dirac (0 : ℝ)) :=
    (integrable_dirac enorm_lt_top).smul_measure ENNReal.ofReal_ne_top
  rw [twoPt, integral_add_measure i1 i0, integral_smul_measure, integral_smul_measure,
    integral_dirac, integral_dirac, ENNReal.toReal_ofReal h0,
    ENNReal.toReal_ofReal (by linarith), smul_eq_mul, smul_eq_mul]

/-- Every function is integrable on a product of two-point laws (four atoms). -/
theorem integrable_twoPt_prod (F : ℝ × ℝ → ℝ) (p q : ℝ) :
    Integrable F ((twoPt p).prod (twoPt q)) := by
  simp only [twoPt, Measure.add_prod, Measure.prod_add, Measure.prod_smul_left,
    Measure.prod_smul_right, Measure.dirac_prod_dirac]
  repeat' first
    | exact integrable_dirac enorm_lt_top
    | refine Integrable.add_measure ?_ ?_
    | refine Integrable.smul_measure ?_ ENNReal.ofReal_ne_top

/-- `P(Z = 1 | S = 0, A = a', W = w)` (`qT`), `w` real. -/
def qZ1 (w : ℝ) : ℝ := if rb w then 1 / 2 else 1 / 4

/-- `P(M = 1 | S = 0, A = a*, W = w)` (`pMT`), `w` real. -/
def pM1 (w : ℝ) : ℝ := if rb w then 7 / 12 else 1 / 2

theorem qZ1_mem (w : ℝ) : 0 ≤ qZ1 w ∧ qZ1 w ≤ 1 := by
  unfold qZ1; split_ifs <;> norm_num

theorem pM1_mem (w : ℝ) : 0 ≤ pM1 w ∧ pM1 w ≤ 1 := by
  unfold pM1; split_ifs <;> norm_num

/-- `κZ(w) = P(Z ∈ · | S = 0, A = a', W = w)`. -/
def κZW (w : ℝ) : Measure ℝ := twoPt (qZ1 w)

/-- `κM(w) = P(M ∈ · | S = 0, A = a*, W = w)`. -/
def κMW (w : ℝ) : Measure ℝ := twoPt (pM1 w)

/-- `b(a', z, m, w)` on the real line. -/
def bR (z x w : ℝ) : ℝ := bT (rb z) (rb x) (rb w)

/-- `u(z, w) = ∫ b(a', z, m, w) κM(w)(dm)`. -/
def uR (z w : ℝ) : ℝ := pM1 w * bR z 1 w + (1 - pM1 w) * bR z 0 w

/-- `ū(w) = ∫ u(z, w) κZ(w)(dz)`. -/
def ubarR (w : ℝ) : ℝ := qZ1 w * uR 1 w + (1 - qZ1 w) * uR 0 w

/-- `v(m, w) = ∫ b(a', z, m, w) κZ(w)(dz)`. -/
def vR (x w : ℝ) : ℝ := qZ1 w * bR 1 x w + (1 - qZ1 w) * bR 0 x w

/-- `v̄(w) = ∫ v(m, w) κM(w)(dm)`. -/
def vbarR (w : ℝ) : ℝ := pM1 w * vR 1 w + (1 - pM1 w) * vR 0 w

/-- The covariate coordinate `W`, on the real line. -/
def WW (ω : ΩW) : ℝ := b2r ω.2.1

/-- **Rudolph et al.'s held definitions hold at the witness**, against the target-arm
kernels, with Fubini's integrability condition. -/
theorem heldW : HeldDefinitions κZW κMW bR uR ubarR vR vbarR where
  kZ_prob := fun w => twoPt_prob (qZ1_mem w).1 (qZ1_mem w).2
  kM_prob := fun w => twoPt_prob (pM1_mem w).1 (pM1_mem w).2
  b_int := fun w => integrable_twoPt_prod _ (qZ1 w) (pM1 w)
  u_def := fun z w => (integral_twoPt (fun x => bR z x w) (pM1_mem w).1 (pM1_mem w).2).symm
  ubar_def := fun w => (integral_twoPt (fun z => uR z w) (qZ1_mem w).1 (qZ1_mem w).2).symm
  v_def := fun x w => (integral_twoPt (fun z => bR z x w) (qZ1_mem w).1 (qZ1_mem w).2).symm
  vbar_def := fun w => (integral_twoPt (fun x => vR x w) (pM1_mem w).1 (pM1_mem w).2).symm

/-! ## §W6 Evaluation at the witness -/

section Eval

theorem pW_pos (ω : ΩW) : 0 < pW ω := by
  obtain ⟨s, w, a, z, m, v⟩ := ω
  cases s <;> cases w <;> cases a <;> cases z <;> cases m <;> norm_num

theorem pW_nonneg (ω : ΩW) : 0 ≤ pW ω := (pW_pos ω).le

theorem pW_sum : ∑ ω, pW ω = 1 := by
  simp only [Fintype.sum_prod_type, Fintype.sum_bool]
  norm_num

instance : IsProbabilityMeasure (lawOf pW) := lawOf_isProbabilityMeasure pW_nonneg pW_sum

/-- The witness law. -/
abbrev PW : Measure ΩW := lawOf pW

/-! ### The fields of `TransportLaw` -/

/-- `E[1 − S] = 1 − t(1)` with `t(1) = 1/2`. -/
theorem t_massW : ∫ ω, (1 - SW ω) ∂PW = 1 - t1W := by
  rw [integral_lawOf pW_nonneg]
  simp only [Fintype.sum_prod_type, Fintype.sum_bool]
  norm_num

/-- **The source regression** `E[S 1{A=a'} Y | σ(S, A, Z, M, W)] = S 1{A=a'} b(a', Z, M, W)`:
the noise averages out. -/
theorem reg_bW : PW[fun ω => SW ω * IA1W ω * YW ω | u2W]
    =ᵐ[PW] fun ω => SW ω * IA1W ω * BW ω :=
  condExp_comap_of_fibre pW_nonneg projSAZMW (fun ω => SW ω * IA1W ω * YW ω)
    (fun l => b2r l.1 * b2r l.2.1 * bT l.2.2.1 l.2.2.2.1 l.2.2.2.2) fun l => by
      rw [fib_SAZMW]
      obtain ⟨s, a, z, m, w⟩ := l
      cases s <;> cases a <;> cases z <;> cases m <;> cases w <;> norm_num

/-- **`ū`'s definition** `E[(1 − S) 1{A=a'} u(Z, W) | σ(S, A, W)] = (1 − S) 1{A=a'} ū(W)`. -/
theorem reg_uW : PW[fun ω => (1 - SW ω) * IA1W ω * UW ω | u1W]
    =ᵐ[PW] fun ω => (1 - SW ω) * IA1W ω * UbW ω :=
  condExp_comap_of_fibre pW_nonneg projSAW (fun ω => (1 - SW ω) * IA1W ω * UW ω)
    (fun l => (1 - b2r l.1) * b2r l.2.1 * ubarT l.2.2) fun l => by
      rw [fib_SAW]
      obtain ⟨s, a, w⟩ := l
      cases s <;> cases a <;> cases w <;> norm_num

/-- **`v̄`'s definition** `E[(1 − S) 1{A=a*} v(M, W) | σ(S, A, W)] = (1 − S) 1{A=a*} v̄(W)`. -/
theorem reg_vW : PW[fun ω => (1 - SW ω) * IA0W ω * VW ω | u1W]
    =ᵐ[PW] fun ω => (1 - SW ω) * IA0W ω * VbarW ω :=
  condExp_comap_of_fibre pW_nonneg projSAW (fun ω => (1 - SW ω) * IA0W ω * VW ω)
    (fun l => (1 - b2r l.1) * (1 - b2r l.2.1) * vbarT l.2.2) fun l => by
      rw [fib_SAW]
      obtain ⟨s, a, w⟩ := l
      cases s <;> cases a <;> cases w <;> norm_num

/-- **Fubini at the witness**: `v̄(w) = ū(w)` (`25/8` and `121/24`), each computed from
its own definition. -/
theorem fubiniW : ∀ ω, VbarW ω = UbW ω := fun ω => by
  obtain ⟨s, w, rest⟩ := ω
  cases w <;> norm_num

/-- `Ub = ū(W)`: the Boolean table `ū` IS the real-line held definition at the
covariate. -/
theorem Ub_atW : ∀ ω, UbW ω = ubarR (WW ω) := fun ω => by
  obtain ⟨s, w, rest⟩ := ω
  cases w <;> norm_num [WW, ubarR, uR, bR, qZ1, pM1]

/-- `Vbar = v̄(W)`. -/
theorem Vbar_atW : ∀ ω, VbarW ω = vbarR (WW ω) := fun ω => by
  obtain ⟨s, w, rest⟩ := ω
  cases w <;> norm_num [WW, vbarR, vR, bR, qZ1, pM1]

/-- **The premise set of the prelude is inhabited.** Every field of `TransportLaw`
holds at the 64-atom law, with the arguments in the shape the codegen gives them (the
codegen's exact text: `Generated.generated_law_inhabited`). -/
theorem witness_law :
    TransportLaw PW u1W u2W t1W SW IA1W IA0W cW rW gW eW wYW YW BW wUW UW UbW wVW VW
      VbarW WW κZW κMW bR uR ubarR vR vbarR where
  le1 := comap_le_of_discrete projSAW
  le2 := comap_le_of_discrete projSAZMW
  S_binary := fun ω => by obtain ⟨s, rest⟩ := ω; cases s <;> norm_num
  IA1_binary := fun ω => by obtain ⟨s, w, a, rest⟩ := ω; cases a <;> norm_num
  IA0_binary := fun ω => by obtain ⟨s, w, a, rest⟩ := ω; cases a <;> norm_num
  S_meas1 := sm_u1 SW fun _ => rfl
  IA1_meas1 := sm_u1 IA1W fun _ => rfl
  IA0_meas1 := sm_u1 IA0W fun _ => rfl
  S_meas2 := sm_u2 SW fun _ => rfl
  IA1_meas2 := sm_u2 IA1W fun _ => rfl
  wY_meas := sm_u2 wYW fun _ => rfl
  wU_meas := sm_u1 wUW fun _ => rfl
  wV_meas := sm_u1 wVW fun _ => rfl
  B_meas := sm_u2 BW fun _ => rfl
  Ub_meas := sm_u1 UbW fun _ => rfl
  wY_bdd := bdd_fin wYW
  wU_bdd := bdd_fin wUW
  wV_bdd := bdd_fin wVW
  c_pos := fun ω => by
    obtain ⟨s, w, a, z, m, v⟩ := ω
    cases w <;> cases z <;> cases m <;> norm_num
  r_pos := fun ω => by
    obtain ⟨s, w, a, z, m, v⟩ := ω
    cases w <;> cases z <;> cases m <;> norm_num
  g_pos := fun ω => by
    obtain ⟨s, w, rest⟩ := ω
    cases w <;> norm_num
  e_pos := fun ω => by
    obtain ⟨s, w, a, z, m, v⟩ := ω
    cases w <;> cases m <;> norm_num
  t_pos := by norm_num
  t_mass := t_massW
  Y_L2 := MemLp.of_discrete
  U_L2 := MemLp.of_discrete
  V_L2 := MemLp.of_discrete
  Ub_L2 := MemLp.of_discrete
  reg_b := reg_bW
  reg_u := reg_uW
  reg_v := reg_vW
  Ub_at := Ub_atW
  Vbar_at := Vbar_atW
  held := heldW

/-- The prelude's DERIVED `v̄ = ū` at the witness (it agrees with `fubiniW`, computed
from the tables). -/
theorem fubini_derived : ∀ ω, VbarW ω = UbW ω := witness_law.fubini

/-- **The headline applies at the witness.** -/
theorem witness_isEIF :
    Pathwise.IsEfficientInfluenceFunction PW (⊤ : Submodule ℝ ↥(L2ZeroMean PW))
      (derivCLM witness_law (⊤ : Submodule ℝ ↥(L2ZeroMean PW)))
      (candidate witness_law).toL2ZeroMean :=
  transported_mediation_isEIF witness_law

/-- θ^T = `E[(1 − S) ū(W)] / E[1 − S] = 49/12` at the witness. -/
@[simp] theorem theta_eq : psi PW SW UbW = 49 / 12 := by
  rw [psi, integral_lawOf pW_nonneg, integral_lawOf pW_nonneg]
  simp only [Fintype.sum_prod_type, Fintype.sum_bool]
  norm_num

/-- The candidate is not the zero function: it is `−101/12` at the all-zero atom. -/
theorem candidate_not_ae_zero :
    ¬ (candidate witness_law).raw =ᵐ[PW] fun _ => (0 : ℝ) := by
  refine not_ae_zero_of_atom (false, false, false, false, false, false) (pW_pos _) ?_
  show hRepr PW t1W SW IA1W IA0W wYW YW BW wUW UW UbW wVW VW
    (false, false, false, false, false, false) ≠ 0
  norm_num [hRepr]

/-! ### The named objects are the conditional laws they name -/

/-- `c(1, a', Z, M, W) = P(S = 1 | A = a', Z, M, W)`: `E[1{A=a'} S | σ(A, Z, M, W)]
= 1{A=a'} c`. -/
theorem selection_c : PW[fun ω => AW ω * SW ω | ucW] =ᵐ[PW] fun ω => AW ω * cW ω :=
  condExp_comap_of_fibre pW_nonneg projAZMW (fun ω => AW ω * SW ω)
    (fun l => b2r l.1 * cT l.2.1 l.2.2.1 l.2.2.2) fun l => by
      rw [fib_AZMW]
      obtain ⟨a, z, m, w⟩ := l
      cases a <;> cases z <;> cases m <;> cases w <;> norm_num

/-- `g(a' | W) = P(A = a' | W, S = 0)`: `E[(1 − S) A | σ(S, W)] = (1 − S) g`. -/
theorem target_g : PW[fun ω => (1 - SW ω) * AW ω | ugW] =ᵐ[PW] fun ω => (1 - SW ω) * gW ω :=
  condExp_comap_of_fibre pW_nonneg projSW (fun ω => (1 - SW ω) * AW ω)
    (fun l => (1 - b2r l.1) * gT l.2) fun l => by
      rw [fib_SW]
      obtain ⟨s, w⟩ := l
      cases s <;> cases w <;> norm_num

/-- `q(1 | a', W) = P(Z = 1 | A = a', W, S = 0)`. -/
theorem target_q : PW[fun ω => (1 - SW ω) * AW ω * ZW ω | u1W]
    =ᵐ[PW] fun ω => (1 - SW ω) * AW ω * qT true ω.2.1 :=
  condExp_comap_of_fibre pW_nonneg projSAW (fun ω => (1 - SW ω) * AW ω * ZW ω)
    (fun l => (1 - b2r l.1) * b2r l.2.1 * qT true l.2.2) fun l => by
      rw [fib_SAW]
      obtain ⟨s, a, w⟩ := l
      cases s <;> cases a <;> cases w <;> norm_num

/-- `r(1 | a', M, W) = P(Z = 1 | A = a', M, W, S = 0)`. -/
theorem target_r : PW[fun ω => (1 - SW ω) * AW ω * ZW ω | urW]
    =ᵐ[PW] fun ω => (1 - SW ω) * AW ω * rT true ω.2.2.2.2.1 ω.2.1 :=
  condExp_comap_of_fibre pW_nonneg projSAMW (fun ω => (1 - SW ω) * AW ω * ZW ω)
    (fun l => (1 - b2r l.1) * b2r l.2.1 * rT true l.2.2.1 l.2.2.2) fun l => by
      rw [fib_SAMW]
      obtain ⟨s, a, m, w⟩ := l
      cases s <;> cases a <;> cases m <;> cases w <;> norm_num

/-- `e(a' | M, W) = P(A = a' | M, W, S = 0)`. -/
theorem target_e : PW[fun ω => (1 - SW ω) * AW ω | ueW] =ᵐ[PW] fun ω => (1 - SW ω) * eW ω :=
  condExp_comap_of_fibre pW_nonneg projSMW (fun ω => (1 - SW ω) * AW ω)
    (fun l => (1 - b2r l.1) * eT l.2.1 l.2.2) fun l => by
      rw [fib_SMW]
      obtain ⟨s, m, w⟩ := l
      cases s <;> cases m <;> cases w <;> norm_num

/-- `p(1 | A, W) = P(M = 1 | A, W, S = 0)`, `Z` integrated out. -/
theorem target_pM : PW[fun ω => (1 - SW ω) * MW ω | u1W]
    =ᵐ[PW] fun ω => (1 - SW ω) * pMT true ω.2.2.1 ω.2.1 :=
  condExp_comap_of_fibre pW_nonneg projSAW (fun ω => (1 - SW ω) * MW ω)
    (fun l => (1 - b2r l.1) * pMT true l.2.1 l.2.2) fun l => by
      rw [fib_SAW]
      obtain ⟨s, a, w⟩ := l
      cases s <;> cases a <;> cases w <;> norm_num

/-- `P(M = 1 | Z, A = a*, W, S = 0) = pm(0, a*, Z)`: the mediator law GIVEN `Z`, which the
"conditional u" mutant reads. -/
theorem target_M_given_Z : PW[fun ω => (1 - SW ω) * (1 - AW ω) * MW ω | uzW]
    =ᵐ[PW] fun ω => (1 - SW ω) * (1 - AW ω) * pm false false ω.2.2.2.1 :=
  condExp_comap_of_fibre pW_nonneg projSAZW (fun ω => (1 - SW ω) * (1 - AW ω) * MW ω)
    (fun l => (1 - b2r l.1) * (1 - b2r l.2.1) * pm false false l.2.2.1) fun l => by
      rw [fib_SAZW]
      obtain ⟨s, a, z, w⟩ := l
      cases s <;> cases a <;> cases z <;> cases w <;> norm_num

/-- `E[Y | S = 0, A = a', Z, M, W] = b_S0(Z, M, W)`, the TARGET's regression. -/
theorem target_bS0 : PW[fun ω => (1 - SW ω) * AW ω * YW ω | u2W]
    =ᵐ[PW] fun ω => (1 - SW ω) * AW ω * bS0T ω.2.2.2.1 ω.2.2.2.2.1 ω.2.1 :=
  condExp_comap_of_fibre pW_nonneg projSAZMW (fun ω => (1 - SW ω) * AW ω * YW ω)
    (fun l => (1 - b2r l.1) * b2r l.2.1 * bS0T l.2.2.1 l.2.2.2.1 l.2.2.2.2) fun l => by
      rw [fib_SAZMW]
      obtain ⟨s, a, z, m, w⟩ := l
      cases s <;> cases a <;> cases z <;> cases m <;> cases w <;> norm_num

/-! ### Non-degeneracy -/

/-- The transport odds `(1 − c)/c` is not trivial: `9/4` at `(Z, M, W) = (0, 0, 0)`, `1/4`
at `(1, 0, 0)`. -/
theorem transport_odds_values :
    (1 - cW (false, false, false, false, false, false))
        / cW (false, false, false, false, false, false) = 9 / 4
      ∧ (1 - cW (false, false, false, true, false, false))
        / cW (false, false, false, true, false, false) = 1 / 4 := by
  norm_num

/-- `Z` and `M` are dependent in the target: `q(0 | a', 0) = 3/4 ≠ 9/10 = r(0 | a', 0, 0)`. -/
theorem q_ne_r : qT false false ≠ rT false false false := by norm_num

/-- The populations' outcome regressions differ: `b(a', 0, 0, 0) = 1 ≠ 2 = b_S0(0, 0, 0)`. -/
theorem b_ne_bS0 : bT false false false ≠ bS0T false false false := by norm_num

/-- `Y` is not `σ(S, A, Z, M, W)`-measurable: the source regression is a genuine
average, not an identity. -/
theorem Y_not_u2_measurable : ¬ StronglyMeasurable[u2W] YW := by
  intro h
  obtain ⟨B, -, hB⟩ :=
    h.measurable (measurableSet_singleton (YW (true, false, true, false, false, true)))
  have h1 : (true, false, true, false, false, true) ∈ projSAZMW ⁻¹' B := by
    rw [hB]
    exact Set.mem_singleton _
  have h2 : (true, false, true, false, false, false) ∈ projSAZMW ⁻¹' B := h1
  rw [hB] at h2
  have h3 : YW (true, false, true, false, false, false)
      = YW (true, false, true, false, false, true) := h2
  norm_num at h3

/-! ### The audit mutants (`tests/test_transported_mediation.py`, `_mutants()`) -/

/-- The prelude's representer at the witness: the compiled derivative is `⟪KW, ·⟫`. -/
@[simp] def KW : ΩW → ℝ := hRepr PW t1W SW IA1W IA0W wYW YW BW wUW UW UbW wVW VW

/-- θ^T at the witness. -/
@[simp] def θW : ℝ := psi PW SW UbW

/-- `t(0) = P(S = 0) = 1 − t(1)`. -/
@[simp] def T0 : ℝ := 1 - t1W

/-- The three weighted residual blocks of Theorem 2 in the named objects at one
observation, every object passed explicitly (as `e04_named_reference` writes them):
`s a/(T g) · od · h_M · (y − b) + (1 − s) a/(T g) (u − ū) + (1 − s)(1 − a)/(T(1 − g)) (v − v̄)`,
`h_M = (q/r)(g/(1 − g))((1 − e)/e)`; each denominator is its own inverse factor, as the
codegen renders the weights. -/
@[simp] def blocks (T s a y g od q r e b u ub v vb : ℝ) : ℝ :=
  s * a * (T⁻¹ * g⁻¹) * od * ((q / r) * (g / (1 - g)) * ((1 - e) / e)) * (y - b)
    + (1 - s) * a * (T⁻¹ * g⁻¹) * (u - ub)
    + (1 - s) * (1 - a) * (T⁻¹ * (1 - g)⁻¹) * (v - vb)

/-- The transport odds `(1 − c)/c` at the observation. -/
@[simp] def oddsW (ω : ΩW) : ℝ := (1 - cW ω) / cW ω

/-- **The hand-written reference candidate** (`E04_NAMED_REFERENCE`,
`benchmarks/literature_eif/references/E_modern.py`): the blocks plus the
population-weighted centring `(1 − S)/t(0) (v̄ − θ^T)`. -/
def namedW (ω : ΩW) : ℝ :=
  blocks T0 (SW ω) (AW ω) (YW ω) (gW ω) (oddsW ω) (qW ω) (rW ω) (eW ω) (BW ω) (UW ω) (UbW ω)
      (VW ω) (VbarW ω)
    + (1 - SW ω) / T0 * (VbarW ω - θW)

/-- Mutant `bare_centring`: `(1 − S)/t(0) v̄ − θ^T` (a bare `−θ^T`). -/
@[simp] def bareCentringW (ω : ΩW) : ℝ :=
  blocks T0 (SW ω) (AW ω) (YW ω) (gW ω) (oddsW ω) (qW ω) (rW ω) (eW ω) (BW ω) (UW ω) (UbW ω)
      (VW ω) (VbarW ω)
    + ((1 - SW ω) / T0 * VbarW ω - θW)

/-- Mutant `no_transport_odds`: the odds `(1 − c)/c` replaced by `1`. -/
@[simp] def noTransportOddsW (ω : ΩW) : ℝ :=
  blocks T0 (SW ω) (AW ω) (YW ω) (gW ω) 1 (qW ω) (rW ω) (eW ω) (BW ω) (UW ω) (UbW ω)
      (VW ω) (VbarW ω)
    + (1 - SW ω) / T0 * (VbarW ω - θW)

/-- Mutant `marginal_for_conditional_r`: `r(z | a', m, w)` replaced by the marginal
`q(z | a', w)` (so `h_Z = 1`). -/
@[simp] def marginalForConditionalRW (ω : ΩW) : ℝ :=
  blocks T0 (SW ω) (AW ω) (YW ω) (gW ω) (oddsW ω) (qW ω) (qW ω) (eW ω) (BW ω) (UW ω) (UbW ω)
      (VW ω) (VbarW ω)
    + (1 - SW ω) / T0 * (VbarW ω - θW)

/-- Mutant `conditional_u_for_held_u`: `u` replaced by `u_cond` (`Z` conditioned on). -/
@[simp] def conditionalUW (ω : ΩW) : ℝ :=
  blocks T0 (SW ω) (AW ω) (YW ω) (gW ω) (oddsW ω) (qW ω) (rW ω) (eW ω) (BW ω)
      (ucondT ω.2.2.2.1 ω.2.1) (UbW ω) (VW ω) (VbarW ω)
    + (1 - SW ω) / T0 * (VbarW ω - θW)

/-- Mutant `conditional_v_without_hZ`: `v` replaced by `v_cond` (`M` conditioned on). -/
@[simp] def conditionalVW (ω : ΩW) : ℝ :=
  blocks T0 (SW ω) (AW ω) (YW ω) (gW ω) (oddsW ω) (qW ω) (rW ω) (eW ω) (BW ω) (UW ω) (UbW ω)
      (vcondT ω.2.2.2.2.1 ω.2.1) (VbarW ω)
    + (1 - SW ω) / T0 * (VbarW ω - θW)

/-- Mutant `outcome_regression_from_target`: `b` replaced by the target's regression. -/
@[simp] def targetRegressionW (ω : ΩW) : ℝ :=
  blocks T0 (SW ω) (AW ω) (YW ω) (gW ω) (oddsW ω) (qW ω) (rW ω) (eW ω)
      (bS0T ω.2.2.2.1 ω.2.2.2.2.1 ω.2.1) (UW ω) (UbW ω) (VW ω) (VbarW ω)
    + (1 - SW ω) / T0 * (VbarW ω - θW)

/-- Mutant `arm_swap`: the observation's `A` replaced by `1 − A`. -/
@[simp] def armSwapW (ω : ΩW) : ℝ :=
  blocks T0 (SW ω) (1 - AW ω) (YW ω) (gW ω) (oddsW ω) (qW ω) (rW ω) (eW ω) (BW ω) (UW ω)
      (UbW ω) (VW ω) (VbarW ω)
    + (1 - SW ω) / T0 * (VbarW ω - θW)

/-- Mutant `population_swap`: the observation's `S` replaced by `1 − S`. -/
@[simp] def populationSwapW (ω : ΩW) : ℝ :=
  blocks T0 (1 - SW ω) (AW ω) (YW ω) (gW ω) (oddsW ω) (qW ω) (rW ω) (eW ω) (BW ω) (UW ω)
      (UbW ω) (VW ω) (VbarW ω)
    + (1 - (1 - SW ω)) / T0 * (VbarW ω - θW)

/-- Mutant `t_dropped`: `t(0)` replaced by `1` everywhere. -/
@[simp] def tDroppedW (ω : ΩW) : ℝ :=
  blocks 1 (SW ω) (AW ω) (YW ω) (gW ω) (oddsW ω) (qW ω) (rW ω) (eW ω) (BW ω) (UW ω) (UbW ω)
      (VW ω) (VbarW ω)
    + (1 - SW ω) / 1 * (VbarW ω - θW)

/-- **Positive control**: the named reference IS the prelude's candidate at the witness
(the V block's `v̄` is `ū` by `fubini`). -/
theorem named_eq_candidate (ω : ΩW) :
    namedW ω = candidateRaw PW t1W SW IA1W IA0W wYW YW BW wUW UW UbW wVW VW ω := by
  have hf : VbarW ω = UbW ω := witness_law.fubini ω
  simp only [namedW, blocks, candidateRaw, hRepr, wYW, wUW, wVW, oddsW, θW, T0, IA1W, IA0W,
    hf]
  ring

/-- The prelude's representer, unfolded at a point (for `simp`). -/
@[simp] theorem hRepr_apply (Q : Measure ΩW) (t : ℝ) (S IA1 IA0 wY Y B wU U Ub wV V : ΩW → ℝ)
    (ω : ΩW) :
    hRepr Q t S IA1 IA0 wY Y B wU U Ub wV V ω
      = S ω * IA1 ω * wY ω * (Y ω - B ω) + (1 - S ω) * IA1 ω * wU ω * (U ω - Ub ω)
        + (1 - S ω) * IA0 ω * wV ω * (V ω - Ub ω) + (1 - S ω) / (1 - t) * (Ub ω - psi Q S Ub) :=
  rfl

/-- Mutant `bare_centring` fails: `K − φ = θ^T (1 − (1 − S)/t(0))` is `−49/12` on `S = 0` and `49/12` on `S = 1`. -/
theorem bare_centring_fails :
    ¬ ∀ s : ΩW → ℝ, MemLp s 2 PW → ∫ ω, s ω ∂PW = 0 →
      ∫ ω, bareCentringW ω * s ω ∂PW = ∫ ω, KW ω * s ω ∂PW :=
  mutant_fails_of_two_atoms (false, false, false, false, false, false)
    (true, false, false, false, false, false) (pW_pos _) (pW_pos _) (by norm_num)

/-- Mutant `no_transport_odds` fails: `K − φ` is `0` at the all-zero atom and `−10/3` at `(S, A) = (1, 1)`. -/
theorem no_transport_odds_fails :
    ¬ ∀ s : ΩW → ℝ, MemLp s 2 PW → ∫ ω, s ω ∂PW = 0 →
      ∫ ω, noTransportOddsW ω * s ω ∂PW = ∫ ω, KW ω * s ω ∂PW :=
  mutant_fails_of_two_atoms (false, false, false, false, false, false)
    (true, false, true, false, false, false) (pW_pos _) (pW_pos _) (by norm_num)

/-- Mutant `marginal_for_conditional_r` fails: `K − φ` is `0` at the all-zero atom and `6/5` at `(S, A) = (1, 1)`. -/
theorem marginal_for_conditional_r_fails :
    ¬ ∀ s : ΩW → ℝ, MemLp s 2 PW → ∫ ω, s ω ∂PW = 0 →
      ∫ ω, marginalForConditionalRW ω * s ω ∂PW = ∫ ω, KW ω * s ω ∂PW :=
  mutant_fails_of_two_atoms (false, false, false, false, false, false)
    (true, false, true, false, false, false) (pW_pos _) (pW_pos _) (by norm_num)

/-- Mutant `conditional_u_for_held_u` fails: `K − φ` is `0` at the all-zero atom and `2` at `A = 1`, `S = 0`. -/
theorem conditional_u_for_held_u_fails :
    ¬ ∀ s : ΩW → ℝ, MemLp s 2 PW → ∫ ω, s ω ∂PW = 0 →
      ∫ ω, conditionalUW ω * s ω ∂PW = ∫ ω, KW ω * s ω ∂PW :=
  mutant_fails_of_two_atoms (false, false, false, false, false, false)
    (false, false, true, false, false, false) (pW_pos _) (pW_pos _) (by norm_num)

/-- Mutant `conditional_v_without_hZ` fails: `K − φ` is `6/5` at the all-zero atom and `−3` at `M = 1`. -/
theorem conditional_v_without_hZ_fails :
    ¬ ∀ s : ΩW → ℝ, MemLp s 2 PW → ∫ ω, s ω ∂PW = 0 →
      ∫ ω, conditionalVW ω * s ω ∂PW = ∫ ω, KW ω * s ω ∂PW :=
  mutant_fails_of_two_atoms (false, false, false, false, false, false)
    (false, false, false, false, true, false) (pW_pos _) (pW_pos _) (by norm_num)

/-- Mutant `outcome_regression_from_target` fails: `K − φ` is `0` at the all-zero atom and `6` at `(S, A) = (1, 1)`. -/
theorem outcome_regression_from_target_fails :
    ¬ ∀ s : ΩW → ℝ, MemLp s 2 PW → ∫ ω, s ω ∂PW = 0 →
      ∫ ω, targetRegressionW ω * s ω ∂PW = ∫ ω, KW ω * s ω ∂PW :=
  mutant_fails_of_two_atoms (false, false, false, false, false, false)
    (true, false, true, false, false, false) (pW_pos _) (pW_pos _) (by norm_num)

/-- Mutant `arm_swap` fails: `K − φ` is `−4` at the all-zero atom and `9` at `M = 1`. -/
theorem arm_swap_fails :
    ¬ ∀ s : ΩW → ℝ, MemLp s 2 PW → ∫ ω, s ω ∂PW = 0 →
      ∫ ω, armSwapW ω * s ω ∂PW = ∫ ω, KW ω * s ω ∂PW :=
  mutant_fails_of_two_atoms (false, false, false, false, false, false)
    (false, false, false, false, true, false) (pW_pos _) (pW_pos _) (by norm_num)

/-- Mutant `population_swap` fails: `K − φ` is `−101/12` at the all-zero atom and `55/12` at `M = 1`. -/
theorem population_swap_fails :
    ¬ ∀ s : ΩW → ℝ, MemLp s 2 PW → ∫ ω, s ω ∂PW = 0 →
      ∫ ω, populationSwapW ω * s ω ∂PW = ∫ ω, KW ω * s ω ∂PW :=
  mutant_fails_of_two_atoms (false, false, false, false, false, false)
    (false, false, false, false, true, false) (pW_pos _) (pW_pos _) (by norm_num)

/-- Mutant `t_dropped` fails: `K − φ` takes different values at the all-zero atom and at `M = 1`. -/
theorem t_dropped_fails :
    ¬ ∀ s : ΩW → ℝ, MemLp s 2 PW → ∫ ω, s ω ∂PW = 0 →
      ∫ ω, tDroppedW ω * s ω ∂PW = ∫ ω, KW ω * s ω ∂PW :=
  mutant_fails_of_two_atoms (false, false, false, false, false, false)
    (false, false, false, false, true, false) (pW_pos _) (pW_pos _) (by norm_num)

/-! ### `ū = v̄` is not implied by the fields other than the held definitions, and
it is needed

`v̄ = ū` is not a field of `TransportLaw`; it is derived from the held
definitions. Perturb `v` and `v̄` by `+1`. Every field that
mentions `V`, `Vbar`, `v` or `v̄`, other than the held definition `v_def`, still holds;
`v_def` fails, and so does `v̄ = ū`; and the representer then has mean `1`. -/

/-- `V' = v(M, W) + 1`. -/
def VW' (ω : ΩW) : ℝ := VW ω + 1

/-- `Vbar' = v̄(W) + 1`. -/
def VbarW' (ω : ΩW) : ℝ := VbarW ω + 1

/-- `v' = v + 1` on the real line. -/
def vR' (x w : ℝ) : ℝ := vR x w + 1

/-- `v̄' = v̄ + 1` on the real line. -/
def vbarR' (w : ℝ) : ℝ := vbarR w + 1

theorem reg_vW' : PW[fun ω => (1 - SW ω) * IA0W ω * VW' ω | u1W]
    =ᵐ[PW] fun ω => (1 - SW ω) * IA0W ω * VbarW' ω :=
  condExp_comap_of_fibre pW_nonneg projSAW (fun ω => (1 - SW ω) * IA0W ω * VW' ω)
    (fun l => (1 - b2r l.1) * (1 - b2r l.2.1) * (vbarT l.2.2 + 1)) fun l => by
      rw [fib_SAW]
      obtain ⟨s, a, w⟩ := l
      cases s <;> cases a <;> cases w <;> norm_num [VW']

/-- **`v̄ = ū` is not a consequence of the fields other than the held definitions.**
With `V' = v + 1`, `Vbar' = v̄ + 1`, `v' = v + 1`, `v̄' = v̄ + 1`: the fields that mention
them, other than the held definition `v_def`, hold (`V_L2`, `reg_v`, `Vbar_at`,
`vbar_def`, in that order; every other field is `witness_law`'s own, untouched); `v_def`
fails; and `v̄' = ū` fails. -/
theorem fubini_not_implied :
    MemLp VW' 2 PW
      ∧ PW[fun ω => (1 - SW ω) * IA0W ω * VW' ω | u1W]
          =ᵐ[PW] (fun ω => (1 - SW ω) * IA0W ω * VbarW' ω)
      ∧ (∀ ω, VbarW' ω = vbarR' (WW ω))
      ∧ (∀ w, vbarR' w = ∫ x, vR' x w ∂(κMW w))
      ∧ ¬ (∀ x w, vR' x w = ∫ z, bR z x w ∂(κZW w))
      ∧ ¬ ∀ ω, VbarW' ω = UbW ω := by
  refine ⟨MemLp.of_discrete, reg_vW', fun ω => ?_, fun w => ?_, fun h => ?_, fun h => ?_⟩
  · simp only [VbarW', vbarR', Vbar_atW ω]
  · rw [κMW, integral_twoPt (fun x => vR' x w) (pM1_mem w).1 (pM1_mem w).2]
    simp only [vbarR', vbarR, vR']
    ring
  · have h0 := (h 0 0).trans (heldW.v_def 0 0).symm
    simp only [vR'] at h0
    linarith
  · have h0 := h (false, false, false, false, false, false)
    norm_num [VbarW'] at h0

/-- **`ū = v̄` is needed.** At the law of `fubini_not_implied` (every field but the held
definition `v_def`) the representer the codegen renders (with `ū` in the V block) has
mean `1`, not `0`: the headline's conclusion fails. -/
theorem fubini_needed :
    ∫ ω, hRepr PW t1W SW IA1W IA0W wYW YW BW wUW UW UbW wVW VW' ω ∂PW = 1 := by
  have hpt : ∀ ω, hRepr PW t1W SW IA1W IA0W wYW YW BW wUW UW UbW wVW VW' ω
      = hRepr PW t1W SW IA1W IA0W wYW YW BW wUW UW UbW wVW VW ω
        + (1 - SW ω) * IA0W ω * wVW ω := by
    intro ω
    simp only [hRepr, VW']
    ring
  rw [integral_congr_ae (Filter.Eventually.of_forall hpt),
    integral_add Integrable.of_finite Integrable.of_finite, hRepr_integral witness_law,
    zero_add, integral_lawOf pW_nonneg]
  simp only [Fintype.sum_prod_type, Fintype.sum_bool]
  norm_num

end Eval

end

#print axioms fib_SAZMW
#print axioms reg_bW
#print axioms reg_uW
#print axioms reg_vW
#print axioms fubiniW
#print axioms Ub_atW
#print axioms Vbar_atW
#print axioms heldW
#print axioms witness_law
#print axioms fubini_derived
#print axioms witness_isEIF
#print axioms theta_eq
#print axioms candidate_not_ae_zero
#print axioms named_eq_candidate
#print axioms selection_c
#print axioms target_g
#print axioms target_q
#print axioms target_r
#print axioms target_e
#print axioms target_pM
#print axioms target_M_given_Z
#print axioms target_bS0
#print axioms transport_odds_values
#print axioms q_ne_r
#print axioms b_ne_bS0
#print axioms Y_not_u2_measurable
#print axioms bare_centring_fails
#print axioms no_transport_odds_fails
#print axioms marginal_for_conditional_r_fails
#print axioms conditional_u_for_held_u_fails
#print axioms conditional_v_without_hZ_fails
#print axioms outcome_regression_from_target_fails
#print axioms arm_swap_fails
#print axioms population_swap_fails
#print axioms t_dropped_fails
#print axioms fubini_not_implied
#print axioms fubini_needed

end AutoEIF.TransportedMediationWitness
