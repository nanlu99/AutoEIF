You are given a statistical estimation problem in three parts: an English description, a typed specification of the same problem, and an alphabet. The task follows them.

# PART 1. PROBLEM (English)

**Observed data.** We observe $n$ independent and identically distributed copies of $O = (S, W, A, Z, M, SY)$ drawn from an unknown distribution $P$, in this time order. Here $S \in \{0, 1\}$ indicates the population a unit comes from ($S = 1$: source population; $S = 0$: target population); $W$ is a vector of baseline covariates; $A$ is a treatment taking values in a finite set $\mathcal A$; $Z$ is a vector of intermediate variables measured after $A$; $M$ is a vector of mediators measured after $Z$; and $Y$ is a real-valued outcome that is recorded only for units with $S = 1$ ($SY$ equals $Y$ when $S = 1$ and $0$ when $S = 0$). $W$, $Z$ and $M$ take values in general measurable spaces (discrete, continuous or mixed). Two distinct treatment levels $a', a^\star \in \mathcal A$ are fixed and known.

**Statistical model.** The law of $O$ is unrestricted (nonparametric), except for the following conditions, which are part of the model:

1. $E_P[S\,Y^2] < \infty$ and $P(S = 0) > 0$.
2. There are constants $c > 0$ and $C < \infty$ such that $P(A = a \mid W, S = 0) \ge c$ almost surely on $\{S = 0\}$ for $a \in \{a', a^\star\}$, and $P(S = 1 \mid W, A = a', Z, M) \ge c$ almost surely on $\{A = a'\}$.
3. For $P(\cdot \mid S = 0)$-almost every $w$, the product measure $P(dz \mid A = a', W = w, S = 0) \otimes P(dm \mid A = a^\star, W = w, S = 0)$ is dominated by $C$ times the joint conditional law, i.e. $P(dz \mid A = a', W = w, S = 0) \otimes P(dm \mid A = a^\star, W = w, S = 0) \le C\, P(dz, dm \mid A = a', W = w, S = 0)$ as measures, with $C$ the constant of condition 2.

**Target functional.** Let $b_P(z, m, w) = E_P[Y \mid S = 1, A = a', Z = z, M = m, W = w]$, the outcome regression in the source population. The parameter of interest is
$$\theta(P) = \int \int \int b_P(z, m, w)\; P(dm \mid A = a^\star, W = w, S = 0)\; P(dz \mid A = a', W = w, S = 0)\; P(dw \mid S = 0),$$
where $P(dw \mid S = 0)$ is the law of $W$ in the target population, $P(dz \mid A = a', W = w, S = 0)$ is the conditional law of $Z$ given $(A = a', W = w)$ in the target population, and $P(dm \mid A = a^\star, W = w, S = 0)$ is the conditional law of $M$ given $(A = a^\star, W = w)$ in the target population (not conditioning on $Z$). (Under causal and transportability assumptions about the full data, which place no restriction on the law of $O$, $\theta$ is a mediation quantity for the target population; the question concerns $\theta$ as a functional of the law of $O$.)

# PART 2. TYPED SPECIFICATION (JSON)

{
  "estimand": {
    "kind": "transported_mediation",
    "population": "S",
    "covariate": "W",
    "treatment": "A",
    "intermediate": "Z",
    "mediator": "M",
    "outcome": "Y",
    "active": 1,
    "control": 0
  },
  "model": {
    "kind": "nonparametric",
    "observation": [
      "S",
      "W",
      "A",
      "Z",
      "M",
      "Y"
    ]
  }
}

# PART 3. ALPHABET

Observed variables (the observation O is the tuple of these coordinates):
- S_star — value of the coordinate S (population indicator in {0,1}) at the observation O where h is evaluated; plain `S` inside Expectation/Integral = the variable averaged/integrated over
- W_star — value of the coordinate W (baseline covariates) at the observation O where h is evaluated; plain `W` inside Expectation/Integral = the variable averaged/integrated over
- A_star — value of the coordinate A (treatment in {0,1}) at the observation O where h is evaluated; plain `A` inside Expectation/Integral = the variable averaged/integrated over
- Z_star — value of the coordinate Z (intermediate variable) at the observation O where h is evaluated; plain `Z` inside Expectation/Integral = the variable averaged/integrated over
- M_star — value of the coordinate M (mediator) at the observation O where h is evaluated; plain `M` inside Expectation/Integral = the variable averaged/integrated over
- Y_star — value of the coordinate Y (the outcome) at the observation O where h is evaluated; plain `Y` inside Expectation/Integral = the variable averaged/integrated over

Nuisance functions:
- b(a, Z_star, M_star, W_star) — E[Y | S = 1, A = a, Z, M, W]
- c(s, a, Z_star, M_star, W_star) — P(S = s | A = a, Z, M, W)
- t(s) — P(S = s)
- g(a, W_star) — P(A = a | S = 0, W)
- q(Z_star, a, W_star) — P(Z = z | S = 0, A = a, W), evaluated at z = Z; argument order (z, a, w)
- r(Z_star, a, M_star, W_star) — P(Z = z | S = 0, A = a, M, W); argument order (z, a, m, w)
- e(a, M_star, W_star) — P(A = a | S = 0, M, W)
- u(Z_star, W_star) — sum_m b(1, z, m, w) P(M = m | A = 0, W = w, S = 0), with the active level 1 and the control level 0
- ubar(W_star) — sum_z q(z, 1, w) u(z, w)
- v(M_star, W_star) — sum_z b(1, z, m, w) q(z, 1, w)
- vbar(W_star) — sum_m P(M = m | A = 0, W = w, S = 0) v(m, w)

Density heads:
- f_S_A(...) — joint mass function of (S, A)
- f_S_W_A(...) — joint density of (S, W, A)
- f_S_W_A_Z(...) — joint density of (S, W, A, Z)
- f_S_W_A_M(...) — joint density of (S, W, A, M)
- f_S_W_A_Z_M(...) — joint density of (S, W, A, Z, M)

Constants:
- psi_plug — the value Psi(P) of the target at the true P (an unknown constant, usable as a plug-in scalar)

Notes for this case:
- the active treatment level is 1 and the control level is 0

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
