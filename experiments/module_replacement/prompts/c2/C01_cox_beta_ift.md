You are given a statistical estimation problem in three parts: an English description, a typed specification of the same problem, and an alphabet. The task follows them.

# PART 1. PROBLEM (English)

**Observed data.** We observe $n$ independent and identically distributed copies of $O = (T, \Delta, X)$, drawn from an unknown distribution $P$. Here $T = \min(T^*, C)$ and $\Delta = \mathbb{1}\{T^* \le C\}$, where $T^* \ge 0$ is a failure time and $C \ge 0$ a censoring time that are not observed separately, and $X \in \mathbb{R}$ is a scalar covariate.

**Statistical model.** $P$ is the law of $O$ induced by a joint law of $(T^*, C, X)$ satisfying all of the following, which together define the model:

1. Given $X = x$, $T^*$ has hazard function $t \mapsto \lambda_0(t)\,e^{\beta x}$, $t \ge 0$, where $\beta \in \mathbb{R}$ is unknown and the baseline hazard $\lambda_0$ is an unknown, otherwise unrestricted function. Write $\Lambda_0(t) = \int_0^t \lambda_0(s)\,ds$.
2. Given $X$, the variables $T^*$ and $C$ are independent.
3. The law of $X$ and the conditional law of $C$ given $X$ are unrestricted, except that there is a finite $\tau > 0$ with $P(C \le \tau) = 1$ and $P(C = \tau \mid X) > 0$ almost surely (follow-up ends at $\tau$).
4. $0 < \Lambda_0(\tau) < \infty$ (equivalently, $P(T^* > \tau) > 0$ and events can occur before $\tau$), and $X$ is not almost surely constant.
5. For some $\varepsilon > 0$, $E\big[\sup_{|b - \beta| < \varepsilon} X^2 e^{bX}\big] < \infty$.

**Target functional.** $\Psi(P) = \beta$, the coefficient in item 1 (under the model it is uniquely determined by the law $P$ of $O$).

# PART 2. TYPED SPECIFICATION (JSON)

{
  "estimand": {
    "kind": "cox_score_root",
    "time": "T",
    "event": "Delta",
    "covariate": "X",
    "parameter": "w",
    "scale": "log"
  },
  "model": {
    "kind": "nonparametric",
    "observation": [
      "T",
      "Delta",
      "X"
    ]
  }
}

# PART 3. ALPHABET

Observed variables (the observation O is the tuple of these coordinates):
- T_star — value of the coordinate T (observed follow-up time min(T*, C) >= 0) at the observation O where h is evaluated; plain `T` inside Expectation/Integral = the variable averaged/integrated over
- Delta_star — value of the coordinate Delta (event indicator in {0,1} (1 = event observed)) at the observation O where h is evaluated; plain `Delta` inside Expectation/Integral = the variable averaged/integrated over
- X_star — value of the coordinate X (real-valued covariate) at the observation O where h is evaluated; plain `X` inside Expectation/Integral = the variable averaged/integrated over

Nuisance functions:
- S0(t) — E[exp(beta X) 1{T >= t}] at the true P, where beta is the true Cox coefficient (the target); time argument t
- S1(t) — E[X exp(beta X) 1{T >= t}]
- S2(t) — E[X^2 exp(beta X) 1{T >= t}]
- kappa(t, x) — E[Delta exp(beta x) 1{T <= t} (S1(T)/S0(T)^2 - x/S0(T))]; t a time, x a covariate value (use X_star for the observed one)

Density heads:
- (none)

Constants:
- (none)

Notes for this case:
- the target is beta itself (the log hazard ratio), not exp(beta); beta is not available as a symbol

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
