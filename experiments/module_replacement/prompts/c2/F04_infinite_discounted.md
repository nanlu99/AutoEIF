You are given a statistical estimation problem in three parts: an English description, a typed specification of the same problem, and an alphabet. The task follows them.

# PART 1. PROBLEM (English)

**Observed data.** We observe $n$ i.i.d. transitions $O = (S, A, R, S')$ drawn from an unknown distribution $P$. The state $S$ and the next state $S'$ take values in a general measurable space $\mathcal S$ equipped with a known $\sigma$-finite reference measure $\sigma_{\mathcal S}$; the action $A$ takes values in a measurable space $\mathcal A$ equipped with a known $\sigma$-finite reference measure $\sigma_{\mathcal A}$; $R$ is a real-valued reward. Each transition records a state, the action an unknown behaviour policy took there, the reward received, and the state that followed.

**Statistical model.** $P$ has the form
$$P(ds, da, dr, ds') = p(s)\,\sigma_{\mathcal S}(ds)\;\pi^b(a \mid s)\,\sigma_{\mathcal A}(da)\;P_R(dr \mid s, a)\;k(s' \mid s, a)\,\sigma_{\mathcal S}(ds'),$$
so that $R$ and $S'$ are conditionally independent given $(S, A)$. The state density $p$, the behaviour density $\pi^b$, the reward kernel $P_R$ and the transition density $k$ are all unknown and otherwise unrestricted; in particular, the law of $S$ is not required to be stationary or to have any relation to the initial distribution $\nu_0$ below. The following conditions are part of the model:

1. Positivity and base measure: $p(s) > 0$ for $\sigma_{\mathcal S}$-almost every $s$ (so $\sigma_{\mathcal S}$ is absolutely continuous with respect to the law of $S$), and $\pi^b(a \mid s) > 0$ for $\sigma_{\mathcal S} \otimes \sigma_{\mathcal A}$-almost every $(s, a)$.
2. Bounded rewards: $0 \le R \le R_{\max}$ almost surely, for a known constant $R_{\max} < \infty$.
3. Overlap: there is a constant $C < \infty$ such that $\pi^e(a \mid s) \le C\,\pi^b(a \mid s)$ for almost every $(s, a)$, and
$$(1-\gamma)\sum_{t \ge 0}\gamma^t\,\Pr\big(S^e_t \in B\big) \;\le\; C\,P(S \in B)\qquad\text{for every measurable } B \subseteq \mathcal S,$$
where $\pi^e$, $\gamma$ and the process $(S^e_t)$ are defined below.

**Evaluation policy, initial distribution, discount.** $\pi^e$ is a known, fixed, time-invariant Markov kernel: $\pi^e(\cdot \mid s)$ is a probability density on $\mathcal A$ with respect to $\sigma_{\mathcal A}$ for each $s$. $\nu_0$ is a known, fixed probability distribution on $\mathcal S$. The discount factor is $\gamma = 1/2$. None of these depends on $P$.

**Target functional.** Let $(S^e_t, A^e_t, R^e_t)_{t \ge 0}$ be the process that starts at $S^e_0 \sim \nu_0$ and, for every $t \ge 0$, draws $A^e_t \sim \pi^e(\cdot \mid S^e_t)$, then $R^e_t \sim P_R(\cdot \mid S^e_t, A^e_t)$ and $S^e_{t+1} \sim k(\cdot \mid S^e_t, A^e_t)\,\sigma_{\mathcal S}$, each draw conditionally independent of the rest of the past given the indicated arguments; the reward and transition laws are the same, time-invariant ones as in the data. The parameter of interest is the normalised discounted value of $\pi^e$,
$$\psi(P) = (1-\gamma)\,E\Big[\sum_{t=0}^{\infty}\gamma^t R^e_t\Big],$$
viewed as a functional of the observed-data distribution $P$ on the model above.

# PART 2. TYPED SPECIFICATION (JSON)

{
  "estimand": {
    "kind": "discounted_policy_value",
    "state": "S",
    "action": "A",
    "reward": "R",
    "next_state": "S_next",
    "policy": "pi_e",
    "initial_law": "nu0",
    "gamma": "1/2",
    "state_measure": "lebesgue"
  },
  "model": {
    "kind": "factorized",
    "observation": [
      "S",
      "A",
      "R",
      "S_next"
    ],
    "conditional_independence": "declared",
    "factors": [
      {
        "of": "S",
        "given": [],
        "status": "unrestricted"
      },
      {
        "of": "A",
        "given": [
          "S"
        ],
        "status": "unrestricted"
      },
      {
        "of": "R",
        "given": [
          "S",
          "A"
        ],
        "status": "unrestricted"
      },
      {
        "of": "S_next",
        "given": [
          "S",
          "A"
        ],
        "status": "unrestricted"
      }
    ]
  }
}

# PART 3. ALPHABET

Observed variables (the observation O is the tuple of these coordinates):
- S_star — value of the coordinate S (state) at the observation O where h is evaluated; plain `S` inside Expectation/Integral = the variable averaged/integrated over
- A_star — value of the coordinate A (action) at the observation O where h is evaluated; plain `A` inside Expectation/Integral = the variable averaged/integrated over
- R_star — value of the coordinate R (reward) at the observation O where h is evaluated; plain `R` inside Expectation/Integral = the variable averaged/integrated over
- S_next_star — value of the coordinate S_next (next state) at the observation O where h is evaluated; plain `S_next` inside Expectation/Integral = the variable averaged/integrated over

Nuisance functions:
- pi_e(a, s) — the known evaluation policy: probability (density) of action a in state s (action first)
- nu0(s) — the known initial state law
- q(S_star, A_star) — the state-action value of pi_e: q(s,a) = E[R | s,a] + gamma * E[v(S_next) | s,a]
- v(s) — the state value of pi_e: v(s) = sum_a pi_e(a | s) q(s, a); also used as v(S_next_star)
- d_S(s) — the discounted state-occupancy density of pi_e started from nu0
- d_e(S_star, A_star) — the discounted state-action occupancy density d_e(s, a) = d_S(s) pi_e(a | s)
- w(S_star) — the state density ratio d_S(s) / p_S(s) (occupancy over the observed state marginal)
- eta(S_star, A_star) — the policy ratio pi_e(a | s) / pi_b(a | s), pi_b the behaviour policy of the data

Density heads:
- f_S_A(S_star, A_star) — joint density of (S, A)

Constants:
- (none)

Notes for this case:
- discount factor gamma = 1/2; the target is the normalised discounted value rho = (1 - gamma) * sum_s nu0(s) v(s)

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
