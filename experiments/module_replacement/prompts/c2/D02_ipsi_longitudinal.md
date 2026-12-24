You are given a statistical estimation problem in three parts: an English description, a typed specification of the same problem, and an alphabet. The task follows them.

# PART 1. PROBLEM (English)

**Observed data.** We observe $n$ independent and identically distributed copies of $O = (X_1, A_1, X_2, A_2, Y)$, drawn from an unknown distribution $P$, recorded in this time order. Here $X_1$ and $X_2$ are covariate vectors taking values in $\mathbb{R}^{d_1}$ and $\mathbb{R}^{d_2}$ (their distributions may be discrete, continuous or mixed), $A_1, A_2 \in \{0, 1\}$ are binary treatments, and $Y \in \mathbb{R}$ is a final outcome. There is no missing data or dropout. Write $H_1 = X_1$ and $H_2 = (X_1, A_1, X_2)$ for the histories before each treatment.

**Statistical model.** The law of $O$ is unrestricted (nonparametric), except for the condition $E_P[Y^2] < \infty$, which is part of the model. In particular, no overlap condition is imposed: $P(A_t = 1 \mid H_t)$ may equal $0$ or $1$ on sets of positive probability, $t = 1, 2$.

**Definitions.** For $t = 1, 2$ let $\pi_t(h_t) = P(A_t = 1 \mid H_t = h_t)$, and let $\mu(h_2, a_2) = E_P[Y \mid H_2 = h_2, A_2 = a_2]$. Let $\delta \in (0, \infty)$ be a fixed, known constant (it is not a feature of $P$), and for $t = 1, 2$
$$q_t(1 \mid h_t) = \frac{\delta\,\pi_t(h_t)}{\delta\,\pi_t(h_t) + 1 - \pi_t(h_t)}, \qquad q_t(0 \mid h_t) = 1 - q_t(1 \mid h_t),$$
the treatment probabilities obtained from $\pi_t(h_t)$ by multiplying the odds of $A_t = 1$ by $\delta$.

**Target functional.**
$$\psi(P) = E_P\Bigg[\,\sum_{a_1 \in \{0,1\}} q_1(a_1 \mid X_1)\;
E_P\Big[\sum_{a_2 \in \{0,1\}} q_2\big(a_2 \mid X_1, a_1, X_2\big)\,\mu\big(X_1, a_1, X_2, a_2\big)\;\Big|\; X_1,\, A_1 = a_1\Big]\Bigg],$$
where the inner conditional expectation is over the conditional law of $X_2$ given $(X_1, A_1 = a_1)$. Equivalently,
$$\psi(P) = \int \sum_{a_1, a_2 \in \{0,1\}} \mu(x_1, a_1, x_2, a_2)\, q_2(a_2 \mid x_1, a_1, x_2)\, P(dx_2 \mid x_1, a_1)\, q_1(a_1 \mid x_1)\, P(dx_1).$$
Convention: any summand whose coefficient $q_1(a_1 \mid \cdot)$ or $q_2(a_2 \mid \cdot)$ equals zero is zero (a coefficient $q_t(a \mid h_t)$ is zero exactly when $P(A_t = a \mid H_t = h_t) = 0$, so the formula never needs an undefined conditional distribution or regression). Under standard causal assumptions $\psi(P)$ is the mean outcome when, at each time $t$, treatment is drawn with probability $q_t(1 \mid H_t)$ instead of $\pi_t(H_t)$; the question concerns $\psi$ as a functional of the law of $O$.

# PART 2. TYPED SPECIFICATION (JSON)

{
  "estimand": {
    "kind": "incremental_propensity_longitudinal",
    "outcome": "Y",
    "stages": [
      [
        "X1",
        "A1"
      ],
      [
        "X2",
        "A2"
      ]
    ],
    "delta": "delta"
  },
  "model": {
    "kind": "nonparametric",
    "observation": [
      "X1",
      "A1",
      "X2",
      "A2",
      "Y"
    ]
  }
}

# PART 3. ALPHABET

Observed variables (the observation O is the tuple of these coordinates):
- X1_star — value of the coordinate X1 (stage-1 covariate) at the observation O where h is evaluated; plain `X1` inside Expectation/Integral = the variable averaged/integrated over
- A1_star — value of the coordinate A1 (stage-1 binary treatment in {0,1}) at the observation O where h is evaluated; plain `A1` inside Expectation/Integral = the variable averaged/integrated over
- X2_star — value of the coordinate X2 (stage-2 covariate) at the observation O where h is evaluated; plain `X2` inside Expectation/Integral = the variable averaged/integrated over
- A2_star — value of the coordinate A2 (stage-2 binary treatment in {0,1}) at the observation O where h is evaluated; plain `A2` inside Expectation/Integral = the variable averaged/integrated over
- Y_star — value of the coordinate Y (the final outcome) at the observation O where h is evaluated; plain `Y` inside Expectation/Integral = the variable averaged/integrated over

Nuisance functions:
- pi1(X1_star) — P(A1 = 1 | X1)
- pi2(a1, X1_star, X2_star) — P(A2 = 1 | A1 = a1, X1, X2); arguments in the order (a1, X1, X2); a1 is a level 0 or 1
- mu(a1, a2, X1_star, X2_star) — E[Y | A1 = a1, A2 = a2, X1, X2]; arguments in the order (a1, a2, X1, X2); a1, a2 are levels 0 or 1
- m11(X1_star) — stage-1 pseudo-regression at A1 = 1: E[ (delta*pi2*mu(1,1,X1,X2) + (1-pi2)*mu(1,0,X1,X2)) / (delta*pi2 + 1 - pi2) | A1 = 1, X1 ] with pi2 = pi2(1, X1, X2)
- m10(X1_star) — the same pseudo-regression at A1 = 0 (all a1 = 1 replaced by 0)

Density heads:
- f_X1(X1_star) — marginal density of X1
- f_A1(A1_star) — marginal mass function of A1
- f_X1_A1(X1_star, A1_star) — joint density of (X1, A1)
- f_X1_A1_X2(...) — joint density of (X1, A1, X2)
- f_X1_A1_X2_A2(...) — joint density of (X1, A1, X2, A2)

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
