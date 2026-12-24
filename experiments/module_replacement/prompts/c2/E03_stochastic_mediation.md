You are given a statistical estimation problem in three parts: an English description, a typed specification of the same problem, and an alphabet. The task follows them.

# PART 1. PROBLEM (English)

**Observed data.** We observe $n$ independent and identically distributed copies of $O = (W, A, Z, Y)$ drawn from an unknown distribution $P$, in this time order. Here $W$ is a vector of baseline covariates; $A \in \{0, 1\}$ is a binary exposure; $Z$ is a mediator (possibly a vector) measured after $A$; and $Y$ is a real-valued outcome measured last. $W$ and $Z$ take values in general measurable spaces (their distributions may be discrete, continuous or mixed).

**Statistical model.** The law of $O$ is unrestricted (nonparametric), except for the following conditions, which are part of the model: $E_P[Y^2] < \infty$, and there is a constant $c > 0$ such that $P(A = a \mid W, Z) \ge c$ almost surely for $a = 0, 1$.

**Tilted exposure law.** Let $g_P(a \mid w) = P(A = a \mid W = w)$. Fix the known constant $\delta = \log 2$, so that $e^{\delta} = 2$, and define, for $a \in \{0, 1\}$,
$$G_P(a \mid w) = \frac{e^{\delta a}\, g_P(a \mid w)}{g_P(0 \mid w) + e^{\delta}\, g_P(1 \mid w)}, \qquad\text{so that}\qquad G_P(1 \mid w) = \frac{2\, g_P(1 \mid w)}{1 + g_P(1 \mid w)}.$$

**Target functional.** Let $Q_P(a, z, w) = E_P[Y \mid A = a, Z = z, W = w]$. The parameter of interest is
$$\theta(P) = \int \int \sum_{a \in \{0, 1\}} Q_P(a, z, w)\, G_P(a \mid w)\; P(dz \mid w)\; P(dw),$$
where $P(dw)$ is the marginal law of $W$ and $P(dz \mid w)$ is the conditional law of $Z$ given $W = w$ alone (not given $A$). Equivalently, $\theta(P) = E_P\big[\sum_{a} Q_P(a, Z, W)\, G_P(a \mid W)\big]$, with the expectation taken over the observed joint law of $(Z, W)$. (Under causal assumptions this is the mean outcome when the exposure is redrawn from $G_P(\cdot \mid W)$ while the mediator keeps its natural, pre-intervention value; the question concerns $\theta$ as a functional of the law of $O$.)

# PART 2. TYPED SPECIFICATION (JSON)

{
  "estimand": {
    "kind": "stochastic_mediation_tilt",
    "outcome": "Y",
    "treatment": "A",
    "mediator": "Z",
    "covariate": "W",
    "epsilon": "epsilon"
  },
  "model": {
    "kind": "nonparametric",
    "observation": [
      "Y",
      "A",
      "Z",
      "W"
    ]
  }
}

# PART 3. ALPHABET

Observed variables (the observation O is the tuple of these coordinates):
- Y_star — value of the coordinate Y (the outcome) at the observation O where h is evaluated; plain `Y` inside Expectation/Integral = the variable averaged/integrated over
- A_star — value of the coordinate A (binary exposure in {0,1}) at the observation O where h is evaluated; plain `A` inside Expectation/Integral = the variable averaged/integrated over
- Z_star — value of the coordinate Z (mediator) at the observation O where h is evaluated; plain `Z` inside Expectation/Integral = the variable averaged/integrated over
- W_star — value of the coordinate W (baseline covariates) at the observation O where h is evaluated; plain `W` inside Expectation/Integral = the variable averaged/integrated over

Nuisance functions:
- m(a, Z_star, W_star) — E[Y | A = a, Z, W]; a a level 0 or 1
- g(a, W_star) — P(A = a | W)
- e(a, Z_star, W_star) — P(A = a | Z, W)
- phi(a, W_star) — E[ m(a, Z, W) | W ] = sum_z m(a, z, W) P(Z = z | W)

Density heads:
- f_A(A_star) — marginal mass function of A
- f_A_W(...) — joint density of (A, W)
- f_A_Z_W(...) — joint density of (A, Z, W)

Constants:
- epsilon — exp(delta) > 0, the odds-ratio tilt of the stochastic intervention (a symbolic constant)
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
