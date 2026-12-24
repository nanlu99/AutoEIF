You are given a statistical estimation problem in three parts: an English description, a typed specification of the same problem, and an alphabet. The task follows them.

# PART 1. PROBLEM (English)

**Observed data.** We observe $n$ independent and identically distributed copies of $O = (X, A, Y)$, drawn from an unknown distribution $P$. Here $X$ is a vector of covariates taking values in $\mathbb{R}^d$ (its distribution may be discrete, continuous or mixed), $A \in \{0, 1\}$ is a binary treatment, and $Y \in \mathbb{R}$ is an outcome. There is no missing data.

**Statistical model.** The law of $O$ is unrestricted (nonparametric), except for the condition $E_P[Y^2] < \infty$, which is part of the model. In particular, no overlap condition is imposed: $P(A = 1 \mid X)$ may equal $0$ or $1$ on sets of positive probability.

**Definitions.** Let $\pi(x) = P(A = 1 \mid X = x)$ and, for $a \in \{0, 1\}$, $\mu(x, a) = E_P[Y \mid X = x, A = a]$ (defined where $P(A = a \mid X = x) > 0$). Let $\delta \in (0, \infty)$ be a fixed, known constant (it is not a feature of $P$), and
$$q(x) = \frac{\delta\,\pi(x)}{\delta\,\pi(x) + 1 - \pi(x)},$$
the probability obtained from $\pi(x)$ by multiplying the odds of $A = 1$ by $\delta$.

**Target functional.**
$$\psi(P) = E_P\Big[\,q(X)\,\mu(X, 1) + \{1 - q(X)\}\,\mu(X, 0)\Big]
= E_P\Big[\frac{\delta\,\pi(X)\,\mu(X, 1) + \{1 - \pi(X)\}\,\mu(X, 0)}{\delta\,\pi(X) + 1 - \pi(X)}\Big],$$
with the convention that a product whose coefficient $q(X)$ or $1 - q(X)$ equals zero is zero (since $q(x) = 0$ exactly when $\pi(x) = 0$, and $1 - q(x) = 0$ exactly when $\pi(x) = 1$, the formula never needs an undefined $\mu$). Under standard causal assumptions $\psi(P)$ is the mean outcome when each unit's treatment is drawn with probability $q(X)$ instead of $\pi(X)$; the question concerns $\psi$ as a functional of the law of $O$.

# PART 2. TYPED SPECIFICATION (JSON)

{
  "estimand": {
    "kind": "incremental_propensity_mean",
    "outcome": "Y",
    "treatment": "A",
    "covariate": "X",
    "delta": "delta"
  },
  "model": {
    "kind": "nonparametric",
    "observation": [
      "Y",
      "A",
      "X"
    ]
  }
}

# PART 3. ALPHABET

Observed variables (the observation O is the tuple of these coordinates):
- Y_star — value of the coordinate Y (the outcome) at the observation O where h is evaluated; plain `Y` inside Expectation/Integral = the variable averaged/integrated over
- A_star — value of the coordinate A (binary treatment in {0,1}) at the observation O where h is evaluated; plain `A` inside Expectation/Integral = the variable averaged/integrated over
- X_star — value of the coordinate X (covariate) at the observation O where h is evaluated; plain `X` inside Expectation/Integral = the variable averaged/integrated over

Nuisance functions:
- pi(X_star) — P(A = 1 | X) evaluated at the observed X
- mu1(X_star) — E[Y | A = 1, X] evaluated at the observed X
- mu0(X_star) — E[Y | A = 0, X] evaluated at the observed X

Density heads:
- f_X(X_star) — marginal density of X at the observed X
- f_A_X(A_star, X_star) — joint density of (A, X)

Constants:
- delta — the incremental-propensity-score odds multiplier delta > 0 (a symbolic constant)
- psi_plug — the value Psi(P) of the target at the true P (an unknown constant, usable as a plug-in scalar)

Notes for this case:
- (none)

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
