You are given a statistical estimation problem in three parts: an English description, a typed specification of the same problem, and an alphabet. The task follows them.

# PART 1. PROBLEM (English)

**Observed data.** We observe $n$ independent and identically distributed copies of $O = (Y, \Delta, Z)$, drawn from an unknown distribution $P$. Here $Y = \min(T^*, C)$ and $\Delta = \mathbb{1}\{T^* \le C\}$, where $T^* \ge 0$ is a failure time and $C \ge 0$ a censoring time that are not observed separately, and $Z \in \mathbb{R}$ is a scalar covariate.

**Statistical model.** $P$ is the law of $O$ induced by a joint law of $(T^*, C, Z)$ satisfying all of the following, which together define the model:

1. $Z$ is bounded: $|Z| \le K$ almost surely for some finite $K$; the law of $Z$ is otherwise unrestricted.
2. Given $Z$, the variables $T^*$ and $C$ are independent.
3. Given $Z = z$, $T^*$ has a continuous Lebesgue density and hazard function $t \mapsto e^{\theta z}\lambda(t)$, $t \ge 0$, where $\theta \in \mathbb{R}$ is unknown and the baseline hazard $\lambda$ is an unknown, otherwise unrestricted function. Write $\Lambda(t) = \int_0^t \lambda(s)\,ds$.
4. The conditional law of $C$ given $Z$ is unrestricted except that there is a finite $\tau > 0$ with $P(C \ge \tau \mid Z) = P(C = \tau \mid Z) > 0$ almost surely.
5. $P(T^* > \tau) > 0$ and $\Lambda(\tau) > 0$.
6. For every measurable function $h$, $P\big(Z \ne h(Y)\big) > 0$.

**Target functional.** $\Psi(P) = \theta$, the coefficient in item 3 (under the model it is uniquely determined by the law $P$ of $O$).

# PART 2. TYPED SPECIFICATION (JSON)

{
  "estimand": {
    "kind": "cox_ph_score_operator",
    "time": "Y",
    "event": "Delta",
    "covariate": "Z",
    "parameter": "theta"
  },
  "model": {
    "kind": "cox_proportional_hazards",
    "observation": [
      "Y",
      "Delta",
      "Z"
    ]
  }
}

# PART 3. ALPHABET

Observed variables (the observation O is the tuple of these coordinates):
- Y_star — value of the coordinate Y (observed follow-up time) at the observation O where h is evaluated; plain `Y` inside Expectation/Integral = the variable averaged/integrated over
- Delta_star — value of the coordinate Delta (event indicator in {0,1} (1 = event observed)) at the observation O where h is evaluated; plain `Delta` inside Expectation/Integral = the variable averaged/integrated over
- Z_star — value of the coordinate Z (real-valued covariate) at the observation O where h is evaluated; plain `Z` inside Expectation/Integral = the variable averaged/integrated over

Nuisance functions:
- L0(t, theta) — E[1{Y >= t} exp(theta Z)] (risk-set average, time t)
- L1(t, theta) — E[Z 1{Y >= t} exp(theta Z)]
- L2(t, theta) — E[Z^2 1{Y >= t} exp(theta Z)]
- dLambda(t) — increment of the baseline cumulative hazard Lambda at time t; only as the integrator in Integral(..., (t, 0, oo)) with the integrand times dLambda(t)

Density heads:
- (none)

Constants:
- theta — the Cox regression coefficient at the true P (the target; a constant)

Notes for this case:
- time variable inside integrals: write it as _t

Syntax:
- h is ONE SymPy expression in Python syntax: integers, rationals such as 1/2, the operators + - * / **, parentheses, and ONLY the names listed in this alphabet (Part 3) plus the constructs below. '^' is read as power. Anything else is rejected at parsing.
- NAME_star (e.g. Y_star, X_star) is the value of that observed coordinate at the observation O at which h is evaluated. h is a function of O, so it normally contains such symbols.
- Expectation(body) is E_P[body], an expectation over a fresh observation. Expectation(body, c1, c2, ...) is a conditional expectation: each condition is either Eq(C, v) with v a number or C_star (given C = v), or a bare C_star (given C equal to its observed value). Inside Expectation(...) and Integral(...) the PLAIN name of a coordinate (Y, A, X, ...) is the variable averaged or integrated over, not the observed value; nuisance functions applied inside use plain names, outside use _star names or numeric levels.
- Integral(body, (V, -oo, oo)) integrates over the coordinate V (plain name); oo is infinity. Several variables: Integral(body, (V, -oo, oo), (U, -oo, oo)).
- KroneckerDelta(a, X_star) is the indicator 1{X = a}; Heaviside(c - Y_star, 1) is the indicator 1{Y <= c}; Eq(...) as above; exp(...) is the exponential.
- A nuisance function or density head may be applied only with the argument list shown in its signature (numbers for levels, coordinate symbols for coordinates). Constants listed under 'constants' may appear as plain symbols.
- f_<coordinate>(v) (for example f_Y(q)) is the marginal density (mass function) of that coordinate at v; it is registered for every coordinate.
- h may be centred or not: any function h with  d/dt Psi(P_t) = E[h(O) s(O)]  for every mean-zero direction s is a valid answer (the experiment subtracts E[h] itself when h is not centred).

# TASK

Return a function h of the observation O such that the pathwise derivative of Psi at P in any mean-zero direction s equals E[h(O) s(O)]. Any version is acceptable (centred or not). Use only the listed symbols. Answer with JSON {"h": "<SymPy expression>"} and nothing else after it; you may reason before it.
