You are given a statistical estimation problem in three parts: an English description, a typed specification of the same problem, and an alphabet. The task follows them.

# PART 1. PROBLEM (English)

**Observed data.** We observe $n$ i.i.d. copies of $O = (S, A, R)$ drawn from an unknown distribution $P$. Here $S$ is a context (state) taking values in a general measurable space $\mathcal S$; $A$ is an action taking values in a measurable space $\mathcal A$ equipped with a known $\sigma$-finite reference measure $\sigma_{\mathcal A}$; and $R$ is a real-valued reward. The action was chosen by an unknown logging (behaviour) policy after observing $S$, and the reward was received after the action.

**Statistical model.** $P$ has the form
$$P(ds, da, dr) = P_S(ds)\,\pi^b(a \mid s)\,\sigma_{\mathcal A}(da)\,P_R(dr \mid s, a),$$
that is, the conditional law of $A$ given $S = s$ has a density $\pi^b(\cdot \mid s)$ with respect to $\sigma_{\mathcal A}$. The marginal law $P_S$, the behaviour density $\pi^b$ and the conditional law $P_R$ of $R$ given $(S, A)$ are all unknown and otherwise unrestricted, subject to the following two conditions, which are part of the model:

1. Bounded rewards: $0 \le R \le R_{\max}$ almost surely, for a known constant $R_{\max} < \infty$.
2. Overlap: there is a constant $C < \infty$ such that $\pi^e(a \mid s) \le C\,\pi^b(a \mid s)$ for $P_S \otimes \sigma_{\mathcal A}$-almost every $(s, a)$, where $\pi^e$ is the evaluation policy defined below.

**Evaluation policy.** $\pi^e$ is a known, fixed Markov kernel: for every $s \in \mathcal S$, $\pi^e(\cdot \mid s)$ is a probability density on $\mathcal A$ with respect to $\sigma_{\mathcal A}$. It does not depend on $P$.

**Target functional.** Let $P^e$ be the distribution of $(S, A, R)$ obtained from $P$ by replacing the behaviour density by the evaluation policy and keeping every other factor unchanged:
$$P^e(ds, da, dr) = P_S(ds)\,\pi^e(a \mid s)\,\sigma_{\mathcal A}(da)\,P_R(dr \mid s, a).$$
The parameter of interest is the mean reward under the evaluation policy,
$$\psi(P) = E_{P^e}[R] = \int_{\mathcal S}\int_{\mathcal A}\int_{\mathbb R} r\,P_R(dr \mid s, a)\,\pi^e(a \mid s)\,\sigma_{\mathcal A}(da)\,P_S(ds),$$
viewed as a functional of the observed-data distribution $P$ on the model above.

# PART 2. TYPED SPECIFICATION (JSON)

{
  "estimand": {
    "kind": "trajectory_policy_value",
    "stages": [
      [
        "S0",
        "A0",
        "R"
      ]
    ],
    "policy": "pi_e",
    "state_measure": "lebesgue"
  },
  "model": {
    "kind": "nonparametric",
    "observation": [
      "S0",
      "A0",
      "R"
    ]
  }
}

# PART 3. ALPHABET

Observed variables (the observation O is the tuple of these coordinates):
- S0_star — value of the coordinate S0 (state (context)) at the observation O where h is evaluated; plain `S0` inside Expectation/Integral = the variable averaged/integrated over
- A0_star — value of the coordinate A0 (action) at the observation O where h is evaluated; plain `A0` inside Expectation/Integral = the variable averaged/integrated over
- R_star — value of the coordinate R (reward) at the observation O where h is evaluated; plain `R` inside Expectation/Integral = the variable averaged/integrated over

Nuisance functions:
- pi_e(a, s) — the known evaluation policy: probability (density) of action a in state s; the ACTION comes first, then the state, e.g. pi_e(A0_star, S0_star)

Density heads:
- f_S0(S0) — joint density (mass function) of (S0) at the given values
- f_S0_A0(S0, A0) — joint density (mass function) of (S0, A0) at the given values

Constants:
- (none)

Notes for this case:
- one-step bandit: the target is E[sum_a pi_e(a | S0) E[R | S0, A0 = a]]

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
