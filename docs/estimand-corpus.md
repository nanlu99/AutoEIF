# Estimand corpus

A survey of estimands from the semiparametric-efficiency literature, each one
stated precisely, with its efficient influence function and an explicit verdict
on whether AutoEIF reaches it, and, if not, **which gap** stops it (see
[limits and planned work](ROADMAP.md)).

These are examples, and AutoEIF takes more than this page lists. Write a target of your own as a formula of means and
conditional means ([section 2](estimand-corpus.md#2-your-own-formula-expression-programs)), or type it on the
[web page](https://huggingface.co/spaces/nlu99/AutoEIF).

* A supported estimand names the test that exercises it.
* The influence functions written here are the published ones, in the form the
  reference gives. Where a test checks the derived candidate against the formula,
  it does so by symbolic subtraction.
* A blocked estimand is given a cause: "the density is not a first-class
  nuisance" is a cause; "hard" is not.
* Case identifiers such as `A16` or `C01` are those of the literature corpus in
  [`benchmarks/literature_eif/`](https://github.com/nanlu99/AutoEIF/tree/main/benchmarks/literature_eif).

Throughout, `O` is one observation, `P` the true law, `Ψ(P)` the estimand, and
`φ` its efficient influence function on the stated model. All influence
functions are written centred, so `E_P[φ] = 0`.

---

## 1. Examples with a built-in input kind

### 1.1 Moments and smooth functions of them

| Estimand | Ψ(P) | φ(O) | Input kind |
|---|---|---|---|
| Mean | `E[Y]` | `Y − Ψ` | `mean` |
| Raw moment | `E[Y^k]` | `Y^k − Ψ` | `moment` |
| Variance | `Var(Y)` | `(Y−E[Y])² − Ψ` | `variance` |
| Covariance | `Cov(Y,Z)` | `(Y−E[Y])(Z−E[Z]) − Ψ` | `covariance` |
| CDF at a point | `P(Y ≤ t)` | `1{Y ≤ t} − Ψ` | `cdf` |
| Polynomial in moments | `Σ_t c_t Π_j E[g_tj]` | `Σ_t c_t Σ_j (Π_{k≠j} E[g_tk])(g_tj − E[g_tj])` | `polynomial_moment` |

Reference for the general pattern: van der Vaart (1998), *Asymptotic
Statistics*, Ch. 25; Bickel, Klaassen, Ritov & Wellner (1993), *Efficient and
Adaptive Estimation for Semiparametric Models*.

All of these are FORMALLY_VERIFIED on a nonparametric model. Tests:
`tests/test_verification_pipeline.py`, `tests/test_cdf.py`,
`tests/test_example_gallery.py`.

### 1.2 Ratios — the smooth-function-of-moments family

`Ψ(P) = A(P)/B(P)` with `A`, `B` polynomials in moments, requiring `B(P) ≠ 0`.
The quotient rule on two pathwise-differentiable functionals gives, for
mean-zero `g`,

```
dΨ(g) = [ dA(g)·B − A·dB(g) ] / B²  =  ⟪ h , g ⟫
h     = (h_A·B − h_B·A) / B²        =  (h_A − Ψ·h_B) / B
φ     = h − E_P[h]
```

where `h_A`, `h_B` are the polynomial representers of the row above. Input kind
`ratio_of_polynomials` (a plain ratio of two means is also available as
`ratio_of_means`).

The certificate is generated over the **common denominator `B²`**, not as
`h_A/B − (A/B²)h_B`. The two agree whenever `B ≠ 0`, but only the first form
lets the proof close: relating `B⁻¹` to `B·B⁻²` needs `B·B⁻¹ = 1`, which is
false at `B = 0` and which `ring` therefore cannot use. `B ≠ 0` is bound inside
the generated theorem as `hden`, not merely listed in prose.

This one kind reaches several named estimands with no new mathematics:

| Name | Ψ(P) | Reference |
|---|---|---|
| Least-squares projection slope | `Cov(X,Y) / Var(X)` | Buja, Berk, Brown, George, Pitkin, Traskin, Zhang & Zhao (2019), "Models as approximations I", *Statistical Science* 34(4) |
| Wald / LATE ratio, binary instrument `W` | `Cov(Y,W) / Cov(X,W)` | Imbens & Angrist (1994), "Identification and estimation of local average treatment effects", *Econometrica* 62(2) |
| Squared coefficient of variation | `Var(Y) / E[Y]²` | — |
| Squared correlation | `Cov(X,Y)² / (Var(X)Var(Y))` | — |
| Regression through the origin | `E[XY] / E[X²]` | — |

Two clarifications that matter and are easy to get wrong:

* **The LATE ratio is the estimand, not the causal effect.** `Cov(Y,W)/Cov(X,W)`
  equals the local average treatment effect *under* instrument validity,
  exclusion, and monotonicity (Imbens & Angrist 1994). AutoEIF derives the
  influence function of the observed-data functional and says nothing about
  whether those conditions hold. They belong in `model.assumptions`.
* **The projection slope is well-defined without a linear model.** Buja et al.'s
  point is that `Cov(X,Y)/Var(X)` is a perfectly good functional of `P` even
  when `E[Y|X]` is not linear, and its influence function is the one below —
  *not* the one from the correctly-specified linear model, which is what
  classical OLS standard errors assume.

Test: `tests/test_ratio_of_polynomials.py`.

### 1.3 The AIPW / g-formula family

| Name | Ψ(P) | Input kind |
|---|---|---|
| MAR mean | `E_Z[E[Y \| R=1, Z]]` | `mar_mean` |
| Potential-outcome mean | `Ψ_a = E_Z[E[Y \| X=a, Z]]` | `potential_outcome_mean` |
| Average treatment effect | `Ψ_1 − Ψ_0` | `ate` |

With `π_a(Z) = P(X=a|Z)` and `m_a(Z) = E[Y|X=a,Z]`,

```
φ_a = 1{X=a}/π_a(Z) · (Y − m_a(Z)) + m_a(Z) − Ψ_a
φ_ATE = φ_1 − φ_0
```

References: Robins (1986) for the g-formula; Robins, Rotnitzky & Zhao (1994),
*JASA* 89(427) for the augmented IPW class; Hahn (1998), *Econometrica* 66(2)
for the efficiency bound — including the result that **knowing the propensity
score does not lower the bound for the ATE**, which is why the propensity is a
nuisance and not a shortcut; Scharfstein, Rotnitzky & Robins (1999), *JASA*
94(448) for the double-robustness reading.

All three are FORMALLY_VERIFIED. The `a=1` arm goes through StatLean's own
`marMean_isEIF`; the `a=0` arm and the ATE go through the generated
nuisance-representer route, which declares `π_a` and `m_a` as Lean binders and
carries the overlap condition `π_a(Z) ≠ 0` as a hypothesis. Tests:
`tests/test_ate.py`, `tests/test_verification_mar.py`,
`tests/cases/textbook/test_ex5_potential_outcome_mean.py`.

**What is NOT certified here** — and is stated in every report — is that `π_a`
and `m_a` are the true propensity and regression under `P`, and that the
observed-data functional equals a causal effect. The first is checked
numerically; the second is an identification assumption AutoEIF never
establishes.

### 1.4 Z-estimands — derived, numerically falsified, and certified only relative to the compiled derivative

`Ψ(P) = θ(P)` solving `E_P[U(O, θ)] = 0`, with `U` a polynomial in the
coordinates and `θ` times threshold indicators `1{coord ⋈ a·θ + b}`. The
influence function is the implicit-function-theorem form

```
φ = −U(O, θ) / ∂_θ E_P[U(O, θ)]
```

(van der Vaart 1998, Ch. 5 and Example 20.5; Huber 1964). Input kind
`estimating_equation`. One grammar, no per-estimand code:

| Estimand | U(O, θ) | φ(O) | Reference |
|---|---|---|---|
| Mean | `Y − θ` | `Y − θ` | — |
| τ-quantile | `1{Y ≤ θ} − τ` | `(τ − 1{Y ≤ θ}) / f_Y(θ)` | van der Vaart (1998) Ex. 20.5; Firpo (2007) |
| τ-expectile | `\|τ − 1{Y ≤ θ}\|(Y − θ)` | `\|τ − 1{Y ≤ θ}\|(Y − θ) / E\|τ − 1{Y ≤ θ}\|` | Newey & Powell (1987), *Econometrica* 55(4) |
| Huber location | `ψ_k(Y − θ)` | `ψ_k(Y − θ) / P(\|Y − θ\| ≤ k)` | Huber (1964), *Ann. Math. Statist.* 35(1) |
| Slope through the origin | `(Y − θX)X` | `(Y − θX)X / E[X²]` | — |
| Nonlinear method of moments | e.g. `(Y − θ)³ + (Y − θ)` | `−U / E[∂_θ U]` | — |

All checked against the published forms in `tests/test_estimating_equation.py`,
each with a *nearby perturbation* (renamed coordinates, an extra coordinate, the
mirrored order relation, an affine re-parametrisation of the threshold, a
rescaled score, a different Huber constant) that goes through the same code.

**Verdict.** Without Lean, every row ends `NUMERICALLY_VERIFIED_ONLY`. With
Lean, the τ-quantile (`U = c1·1{Y ≤ θ} + c0`) has the route
`scalar_estimating_equation_threshold` and a polynomial score with fixed
thresholds (mean as a Z-estimand, slope through the origin, method of moments)
has `scalar_estimating_equation_smooth`; both end `FORMALLY_VERIFIED`, but only
*relative to the compiled derivative*: the implicit-function step is not proved
(see [formal-verification.md](formal-verification.md) and the quantile entry in
[example-outputs.md](example-outputs.md)). The routes assume `∂_θ E_P[U] ≠ 0`
and, for a moving threshold, `f_Y(θ) > 0` as Lean hypotheses. A score outside
these two shapes has no route and stays `NUMERICALLY_VERIFIED_ONLY`. The quantile's density is a
measure-dependent IR node evaluated from the law; on a finitely supported law
there is none and the functional is not pathwise differentiable, so the exact
discrete layer reports itself inapplicable and the continuous layer stands
alone. Smooth scores keep both layers.

### 1.5 Interventions, mediation, Cox, fixed references and off-policy value — typed kinds with Lean routes

Each of these families has a
typed-input kind **and** a registered Lean proof route
([formal-verification.md](formal-verification.md#proof-routes)). The last column
is the measurement behind the claim: the literature corpus run with the Lean
layer on (the formal lane, `benchmarks/literature_eif/`; fixtures in
`tests/fixtures/baseline_inputs/formal-lane/`), which records for every case
the typed problem it reached and AutoEIF's verdict.

| Family | Typed kind(s) | Proof route(s) | Corpus cases certified |
|---|---|---|---|
| Cox partial-likelihood coefficient (`P`-dependent implicit equation) | `cox_score_root`, `cox_ph_score_operator` | `cox_score_root`, `cox_score_operator` | C01 **on the Cox coefficient β itself** (`scale: "log"`, β = log w, candidate φ_w / w, certified by composition with the hazard-ratio certificate, against the compiled derivative); C02 (relative to the **estimand template**, not the compiled derivative; this is the Cox coefficient β itself, in van der Vaart's model) |
| Modified treatment policies (one and two stages) | `modified_treatment_policy_mean`, `modified_treatment_policy_longitudinal` | the routes of the same names | E01, E02 |
| Incremental propensity-score interventions (one and two stages) | `incremental_propensity_mean`, `incremental_propensity_longitudinal` | the routes of the same names | D01, D02, D03 |
| Stochastic interventional and transported mediation | `stochastic_mediation_tilt`, `transported_mediation` | the routes of the same names | E03, E04 |
| Fixed external reference distributions | `fixed_reference_selected_mean` | `fixed_reference_selected_mean` | B01, B07 |
| Off-policy value (bandit, finite horizon, discounted) | `trajectory_policy_value` (models `nonparametric` or `nmdp` for one stage; `nmdp`, `mdp` for two or three), `discounted_policy_value` (a declared `factorized` model: Kallus and Uehara's M_3 or M_3b) | `trajectory_policy_value`, `discounted_policy_value` | F01–F05 |
| Continuous-treatment shift; stochastic dose response | `shifted_policy_mean`, `stochastic_dose_response` | the routes of the same names | — (no formal-lane run) |
| Optimal two-arm rule value | `optimal_rule_value` | `optimal_rule_value_strict` (under the declared `unique_argmax_almost_surely`) | — (no formal-lane run) |

All of these are `FORMALLY_VERIFIED` relative to the compiled derivative, with
the stated law hypotheses, except where the table says otherwise: the Cox
routes leave the implicit-function step unproved, and `cox_score_operator` is
stated against the estimand's template. **How the benchmark reached Lean.** The
corpus enters these cases through the Python DSL or the `autoeif.mdp` builders,
which have no Lean route of their own. In the formal lane each such estimand is
established, by structure, by its lowered functional and by its candidate, to be
the typed kind (`autoeif.lift`), and the typed pipeline's certificate is the one
recorded. A DSL or MDP estimand that does not lift stays
`NUMERICALLY_VERIFIED_ONLY`, as §3 says. The generated coverage table
([coverage.md](coverage.md), written by `scripts/coverage_table.py`) states this per family.

### 1.6 Restricted models: the mean under a known propensity (corpus case A16)

A restricted model shrinks the tangent space, so the nonparametric influence function
need not be the efficient one. In the factorised model `p(x) p(a | x) p(y | x, a)` whose block
`p(A | X)` is declared **known**, `T = T_X (+) T_{Y|X,A}` is a proper subspace of `L^2_0(P)`;
for `Psi(P) = E_P[Y]` the gradient `Y - E[Y]` is not in `T` (it has the component
`E[Y | X, A] - E[Y | X]` in the removed block), and the efficient influence function is its
projection onto `T`:

```
phi*(O) = (Y - E[Y | X, A]) + (E[Y | X] - E[Y])
```

| Estimand | Model | Typed kind | Default pipeline (projection on) | Projection off (diagnostic) |
|---|---|---|---|---|
| `E[Y]` (A16) | `factorized`, `p(A\|X)` known | `mean` + `factorized` | candidate is the projection; equals the published `phi*` (corpus row `PASS_REFERENCE_MATCH`, level A); certified in the formal lane through `retained_chain_projection_geometry` (`FORMALLY_VERIFIED`, tangent connection `DECLARED`, maximality not proved) | `Y - E[Y]` kept and refuted: `CANDIDATE_NOT_EFFICIENT_FOR_MODEL` |

A16 is a **positive** corpus case that *requires* the projection: with the projection bypassed it is
not certified (the projection-removal experiment in `experiments/projection_ablation/`: this case and the two-
and three-stage Markov off-policy values (corpus cases F02, F03) are `FORMALLY_VERIFIED` with the projection and `CANDIDATE_NOT_EFFICIENT_FOR_MODEL` without it). Both behaviours are tested separately
(`tests/test_a16_projection_diagnostic.py` for the projection-off control and the projection-on corpus row,
`tests/test_a16_public_certificate.py` for the certificate). Measured record: the A16 row of the corpus
baseline (`benchmarks/literature_eif/results/BASELINE`), the formal-lane run
`results/evidence/a16-projection-01/`, and `experiments/module_replacement/data/E_per_case.csv`. B04
(average density value) has a reference EIF (`2[f - psi]`) and no certificate: its point-mass route leaves
the model, and it is scored on the route (`scoring: route_outside_coverage`).

---

## 2. Your own formula: `expression` programs

The ATT (§2.1), the risk ratio (§2.3), the expected conditional covariance
(§2.4) and the partially linear coefficient (§2.5) need no new IR node and no typed
kind: each is written as an `expression`
program ([causal-examples.md](causal-examples.md) has runnable specs). They end in
`NUMERICALLY_VERIFIED_ONLY`, because no Lean route encodes these program shapes.
The ATT and the risk ratio compose conditional expectations (a conditional
mean evaluated at a fixed treatment level, then averaged or divided) and need every
coordinate, the outcome included, declared discrete; that page explains why. The value of a fixed treatment regime (§2.2) has not been run
through the grammar.

### 2.1 Average treatment effect on the treated (ATT)

```
Ψ = E[Y(1) − Y(0) | X = 1]
  = E[ X·(Y − m_0(Z)) ] / P(X = 1)

φ = ( X·(Y − m_0(Z)) − (1−X)·π_1(Z)/π_0(Z)·(Y − m_0(Z)) − X·Ψ ) / P(X=1)
```

Reference: Hahn (1998) for the efficiency bound. The functional is a ratio whose
numerator carries a nuisance. An `expression` program derives it with all
coordinates declared discrete: the printed candidate equals the finite-law
pathwise derivative, and the verdict is `NUMERICALLY_VERIFIED_ONLY`.

### 2.2 Value of a fixed treatment regime

```
Ψ(d) = E_Z[ m_{d(Z)}(Z) ]        for a KNOWN deterministic rule d : Z → {0,1}

φ = 1{X = d(Z)}/π_{d(Z)}(Z) · (Y − m_{d(Z)}(Z)) + m_{d(Z)}(Z) − Ψ
```

References: Murphy (2003), *JRSS-B* 65(2); Zhang, Tsiatis, Laber & Davidian
(2012), *Biometrics* 68(4).

This is `potential_outcome_mean` with the constant level `a` replaced by a
declared function of the covariate. **Only a known, fixed rule is in scope here.**
An *estimated* rule makes the estimand data-dependent. The value of the optimal
rule is the separate typed kind `optimal_rule_value`, pathwise differentiable
only where the arm regressions tie with probability zero.

### 2.3 Risk difference, risk ratio, odds ratio for a binary outcome

The risk difference is the ATE with binary `Y`. The risk ratio `Ψ_1/Ψ_0` and the
odds ratio are ratios of two AIPW arms. The risk ratio is reachable as an
`expression` program in the same way as the ATT, with all coordinates declared
discrete (`NUMERICALLY_VERIFIED_ONLY`).

### 2.4 Expected conditional covariance

```
Ψ = E[Cov(X, Y | Z)] = E[XY] − E[E[X|Z] E[Y|Z]]

φ = (X − E[X|Z])(Y − E[Y|Z]) − Ψ
```

References: Robinson (1988); Chernozhukov et al. (2018). An `expression` program
with two conditional-expectation definitions derives it on a nonparametric model;
the printed candidate equals the finite-law pathwise derivative and the verdict
is `NUMERICALLY_VERIFIED_ONLY`.

### 2.5 Partially linear coefficient

```
Ψ = E[Cov(X, Y | Z)] / E[Var(X | Z)]
  = E[X(Y − E[Y|Z])] / E[X(X − E[X|Z])]

φ = (X − E[X|Z])·{Y − E[Y|Z] − Ψ·(X − E[X|Z])} / E[(X − E[X|Z])²]
```

References: Robinson (1988); Chernozhukov et al. (2018). `Ψ` is the slope of `Y` on `X`
given `Z`, and it equals `θ` when `E[Y|X,Z] = θX + g(Z)`. An `expression` program in the
second form derives it on a nonparametric model
([runnable spec](causal-examples.md#partially-linear-coefficient)); the printed candidate equals
`φ` and the verdict is `NUMERICALLY_VERIFIED_ONLY`. Test:
`tests/test_partially_linear_coefficient.py`. For the partially linear model as a restriction on
`P`, see §3.

---

## 3. Blocked, with a named cause

| Estimand | Ψ(P) | Reference | Blocker |
|---|---|---|---|
| `θ` in the partially linear **model**: `P` restricted to `E[Y\|X,Z] = θX + g(Z)` | `θ` | Robinson (1988), *Econometrica* 56(4); Chamberlain (1992), *Econometrica* 60(3); Chernozhukov et al. (2018), *Econometrics Journal* 21(1) | No typed model kind imposes this restriction. Under it the efficient influence function has weights `1/Var(Y\|X,Z)`. As a functional on a nonparametric model, the coefficient is supported (§2.5) |
| Average derivative | `E[w(X,Z)·∂_x E[Y\|X,Z]]` | Powell, Stock & Stoker (1989), *Econometrica* 57(6) | Conditional-expectation atom and density as a nuisance: needs the integration-by-parts sift at the IR level |
| Quantile treatment effect; covariate-adjusted quantiles | quantile of `E_Z[F_{Y\|A=a,Z}(·)]` | Firpo (2007), *Econometrica* 75(1) | Conditional-expectation atom and implicit parameters with a nuisance inside the score: the counterfactual CDF is an AIPW functional of a conditional mean, and the score grammar does not carry a nuisance inside `U`. The *unconditional* quantile is supported as an `estimating_equation` (§1.4), certified relative to the compiled derivative |
| Integrated squared density | `∫ f²` | Bickel & Ritov (1988), *Sankhyā* A 50 | Density as a first-class nuisance |
| Entropy, KL divergence | `−∫ f log f` | — | Density as a first-class nuisance, and a `log` atom |
| LATE **with covariates** | conditional Wald | Imbens & Angrist (1994) | Conditional-expectation atom. The *unconditional* Wald ratio is supported (§1.2); the covariate-adjusted form is a ratio of conditional moments and is not |
| Survival `S(t)` under random censoring; RMST | `P(T > t)`; `∫₀^τ S` | — | No typed kind, and the at-risk threshold convention is unsettled; the DSL has random censoring (`tests/cases/test_case_random_censoring.py`) |

**A note on what "the DSL supports it" means.** Some rows say the estimand
works in the Python DSL but not through the typed input layer. That is a real
distinction and not a technicality: the typed layer is the trust boundary. A DSL
derivation has no canonical IR, no candidate hash, no independent numerical
falsification, and no proof route of its own — so it produces a *candidate*, not
a *verdict*. The one way across is `autoeif.lift`, which accepts a DSL estimand
only when it is, by structure and functional, a typed kind (§1.5). An un-lifted
DSL derivation is therefore not counted as supported.

---

## 4. Deliberately out of scope

* **Estimands requiring an estimated nuisance to be plugged into the estimand
  itself** (data-adaptive parameters, the value of an *estimated* rule). The
  target changes with the sample; pathwise differentiability at a fixed `P` is the
  wrong frame. The value of the *optimal* rule between two treatment levels,
  `E_Z[max_a m_a(Z)]`, is a fixed functional of `P` and is supported as
  `optimal_rule_value` (route `optimal_rule_value_strict`, under the declared
  hypothesis `unique_argmax_almost_surely`; without it AutoEIF states the
  exceptional-law obstruction).
* **Estimands defined only under a parametric model** where the model *is* the
  assumption. AutoEIF's tangent spaces are declared and checked; a functional
  that is only defined when a model holds needs that model in the declaration,
  and then it is in scope — but silently assuming it is not.

---

## 5. How to add one

1. Write the estimand and its published EIF here, with the reference.
2. Add the input kind to `autoeif/spec.py` (parse, describe, validate).
3. Wire the derivation in `autoeif/pipeline.py`.
4. Write the **independent** Ψ evaluator in `autoeif/numeric.py` — directly
   against the spec, sharing no code with the derivation. This is the layer that
   can disagree; if it reuses the derivation it cannot.
5. Encode the representer in `autoeif/formal/routes.py` if a proof route applies;
   otherwise let it refuse with a reason.
6. Add a test that checks the derived candidate against the published formula by
   symbolic subtraction, and mutation tests that must be refused.

Step 4 is the one people skip. Don't.
