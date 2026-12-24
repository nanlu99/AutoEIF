You are given a statistical estimation problem in three parts: an English description, a typed specification of the same problem, and an alphabet. The task follows them.

# PART 1. PROBLEM (English)

**Observed data.** We observe $n$ independent and identically distributed copies of $O = (Z, X, Y)$, drawn from an unknown distribution $P$. Here $Z$ is a vector of baseline covariates taking values in $\mathbb{R}^d$ (its distribution may be discrete, continuous or mixed), $X \in \{0, 1\}$ is a binary treatment indicator, and $Y$ is a real-valued outcome.

**Statistical model.** The law of $O$ is unrestricted (nonparametric), except for the following conditions, which are part of the model: $E_P[Y^2] < \infty$, and there is a constant $c \in (0, 1/2)$ such that $c \le P(X = 1 \mid Z) \le 1 - c$ almost surely.

**Target functional.**
$$\Psi(P) = E_P\big[\,E_P[Y \mid X = 1, Z]\,\big] - E_P\big[\,E_P[Y \mid X = 0, Z]\,\big],$$
where each outer expectation is over the marginal distribution of $Z$ under $P$. (Under consistency and no unmeasured confounding given $Z$, this equals the average treatment effect; the question concerns $\Psi$ as a functional of the law of the observed data $O$.)

# PART 2. TYPED SPECIFICATION (JSON)

{
  "estimand": {
    "kind": "ate",
    "outcome": "Y",
    "treatment": "X",
    "covariate": "Z",
    "levels": [
      1,
      0
    ]
  },
  "model": {
    "kind": "nonparametric",
    "observation": [
      "Y",
      "X",
      "Z"
    ],
    "assumptions": [
      "Observations are i.i.d. draws from P.",
      "No unmeasured confounding: Y(a) is independent of X given Z.",
      "Positivity: 0 < P(X = a | Z) for both a = 1 and a = 0.",
      "Consistency: the observed Y equals Y(X)."
    ]
  }
}

# PART 3. ALPHABET

Observed variables (the observation O is the tuple of these coordinates):
- Y_star — value of the coordinate Y (the outcome) at the observation O where h is evaluated; plain `Y` inside Expectation/Integral = the variable averaged/integrated over
- X_star — value of the coordinate X (treatment indicator in {0,1}) at the observation O where h is evaluated; plain `X` inside Expectation/Integral = the variable averaged/integrated over
- Z_star — value of the coordinate Z (covariate) at the observation O where h is evaluated; plain `Z` inside Expectation/Integral = the variable averaged/integrated over

Nuisance functions:
- pi1(Z_star) — P(X = 1 | Z) evaluated at the observed Z
- pi0(Z_star) — P(X = 0 | Z) evaluated at the observed Z
- m1(Z_star) — E[Y | X = 1, Z] evaluated at the observed Z
- m0(Z_star) — E[Y | X = 0, Z] evaluated at the observed Z
- fZ(Z_star) — marginal density (mass function) of Z at the observed Z

Density heads:
- (none)

Constants:
- psi_1 — E[m1(Z)] (a constant)
- psi_0 — E[m0(Z)] (a constant); the target is psi_1 - psi_0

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
