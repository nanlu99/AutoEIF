You are given a statistical estimation problem in three parts: an English description, a typed specification of the same problem, and an alphabet. The task follows them.

# PART 1. PROBLEM (English)

**Observed data.** We observe $n$ i.i.d. three-stage trajectories $O = (S_0, A_0, S_1, A_1, S_2, A_2, R)$ drawn from an unknown distribution $P$. The states $S_0, S_1, S_2$ take values in a general measurable space $\mathcal S$; the actions $A_0, A_1, A_2$ take values in a measurable space $\mathcal A$ equipped with a known $\sigma$-finite reference measure $\sigma_{\mathcal A}$; $R$ is a real-valued reward, received once, after the third action (there is no reward after the first two actions). Actions were chosen by an unknown behaviour policy.

**Statistical model (time-varying Markov decision process with a Markov behaviour policy).** $P$ has the form
$$P(ds_0, da_0, \dots, da_2, dr) = P_0(ds_0)\prod_{t=0}^{2}\Big[\pi^b_t(a_t \mid s_t)\,\sigma_{\mathcal A}(da_t)\Big]\;P_1(ds_1 \mid s_0, a_0)\,P_2(ds_2 \mid s_1, a_1)\,P_R(dr \mid s_2, a_2).$$
Equivalently: for $t = 1, 2$, $A_t$ is conditionally independent of the earlier history $(S_0, A_0, \dots, S_{t-1}, A_{t-1})$ given $S_t$; $S_2$ is conditionally independent of $(S_0, A_0)$ given $(S_1, A_1)$; and $R$ is conditionally independent of $(S_0, A_0, S_1, A_1)$ given $(S_2, A_2)$. The initial-state law $P_0$, the transition kernels $P_1, P_2$, the behaviour densities $\pi^b_0, \pi^b_1, \pi^b_2$ (with respect to $\sigma_{\mathcal A}$) and the reward kernel $P_R$ are all unknown and otherwise unrestricted, subject to the following conditions, which are part of the model:

1. Bounded rewards: $0 \le R \le R_{\max}$ almost surely, for a known constant $R_{\max} < \infty$.
2. Overlap: there is a constant $C < \infty$ such that $\pi^e_t(a \mid s) \le C\,\pi^b_t(a \mid s)$ for $t = 0, 1, 2$ and almost every $(s, a)$ (with respect to the law of $S_t$ times $\sigma_{\mathcal A}$), where $\pi^e$ is the evaluation policy defined below.

**Evaluation policy.** $\pi^e = (\pi^e_0, \pi^e_1, \pi^e_2)$ is known and fixed: for each $t$ and $s \in \mathcal S$, $\pi^e_t(\cdot \mid s)$ is a probability density on $\mathcal A$ with respect to $\sigma_{\mathcal A}$, depending on the current state only. It does not depend on $P$.

**Target functional.** Let $P^e$ be the distribution of $(S_0, A_0, S_1, A_1, S_2, A_2, R)$ obtained from the factorisation of $P$ above by replacing each behaviour density $\pi^b_t$ by $\pi^e_t$ and keeping every other factor unchanged:
$$P^e(ds_0, da_0, \dots, da_2, dr) = P_0(ds_0)\prod_{t=0}^{2}\Big[\pi^e_t(a_t \mid s_t)\,\sigma_{\mathcal A}(da_t)\Big]\;P_1(ds_1 \mid s_0, a_0)\,P_2(ds_2 \mid s_1, a_1)\,P_R(dr \mid s_2, a_2).$$
The parameter of interest is the expected reward under the evaluation policy,
$$\psi(P) = E_{P^e}[R],$$
viewed as a functional of the observed-data distribution $P$ on the model above.

# PART 2. TYPED SPECIFICATION (JSON)

{
  "estimand": {
    "kind": "trajectory_policy_value",
    "stages": [
      [
        "S0",
        "A0",
        null
      ],
      [
        "S1",
        "A1",
        null
      ],
      [
        "S2",
        "A2",
        "R"
      ]
    ],
    "policy": "pi_e",
    "state_measure": "lebesgue"
  },
  "model": {
    "kind": "mdp",
    "observation": [
      "S0",
      "A0",
      "S1",
      "A1",
      "S2",
      "A2",
      "R"
    ]
  }
}

# PART 3. ALPHABET

Observed variables (the observation O is the tuple of these coordinates):
- S0_star — value of the coordinate S0 (initial state) at the observation O where h is evaluated; plain `S0` inside Expectation/Integral = the variable averaged/integrated over
- A0_star — value of the coordinate A0 (first action) at the observation O where h is evaluated; plain `A0` inside Expectation/Integral = the variable averaged/integrated over
- S1_star — value of the coordinate S1 (second state) at the observation O where h is evaluated; plain `S1` inside Expectation/Integral = the variable averaged/integrated over
- A1_star — value of the coordinate A1 (second action) at the observation O where h is evaluated; plain `A1` inside Expectation/Integral = the variable averaged/integrated over
- S2_star — value of the coordinate S2 (third state) at the observation O where h is evaluated; plain `S2` inside Expectation/Integral = the variable averaged/integrated over
- A2_star — value of the coordinate A2 (third action) at the observation O where h is evaluated; plain `A2` inside Expectation/Integral = the variable averaged/integrated over
- R_star — value of the coordinate R (final reward) at the observation O where h is evaluated; plain `R` inside Expectation/Integral = the variable averaged/integrated over

Nuisance functions:
- pi_e(a, s) — the known evaluation policy: probability (density) of action a in state s; the ACTION comes first, then the state, e.g. pi_e(A0_star, S0_star)

Density heads:
- f_S0(S0) — joint density (mass function) of (S0) at the given values
- f_S0_A0(S0, A0) — joint density (mass function) of (S0, A0) at the given values
- f_S0_A0_S1(S0, A0, S1) — joint density (mass function) of (S0, A0, S1) at the given values
- f_S0_A0_S1_A1(S0, A0, S1, A1) — joint density (mass function) of (S0, A0, S1, A1) at the given values
- f_S0_A0_S1_A1_S2(S0, A0, S1, A1, S2) — joint density (mass function) of (S0, A0, S1, A1, S2) at the given values
- f_S0_A0_S1_A1_S2_A2(S0, A0, S1, A1, S2, A2) — joint density (mass function) of (S0, A0, S1, A1, S2, A2) at the given values

Constants:
- (none)

Notes for this case:
- three-step Markov decision process; the target is the expected final reward under the evaluation policy pi_e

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
