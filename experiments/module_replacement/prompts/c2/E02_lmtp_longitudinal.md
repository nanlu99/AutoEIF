You are given a statistical estimation problem in three parts: an English description, a typed specification of the same problem, and an alphabet. The task follows them.

# PART 1. PROBLEM (English)

**Observed data.** We observe $n$ independent and identically distributed copies of $O = (L_1, A_1, L_2, A_2, Y)$, recorded in this time order and drawn from an unknown distribution $P$. For $t = 1, 2$, the time-$t$ covariates are $L_t = (B_t, X_t)$, where $B_t \in \{0, 1\}$ is a binary covariate and $X_t$ is a further covariate vector taking values in a general measurable space (discrete, continuous or mixed; it may be absent); $A_t \in \{0, 1\}$ is a binary exposure; and $Y$ is a real-valued final outcome. Write $H_1 = L_1$ and $H_2 = (L_1, A_1, L_2)$ for the history available just before $A_1$ and $A_2$, respectively.

**Statistical model.** The law of $O$ is unrestricted (nonparametric), except for the following conditions, which are part of the model:

1. $E_P[Y^2] < \infty$.
2. There is a constant $c > 0$ such that, for $t = 1, 2$, $P(A_t = 1 \mid H_t) \ge c$ almost surely on the event $\{B_t = 1\}$.

**Intervention rule.** For $t = 1, 2$, let
$$d_t(a, h_t) = \begin{cases} 1 & \text{if } b_t = 1,\\ a & \text{if } b_t = 0,\end{cases}$$
where $b_t$ is the $B_t$-component of the history $h_t$. Units with $B_t = 1$ are given exposure $1$; all others keep the exposure they would naturally take. The rule is fixed and known and does not depend on $P$.

**Target functional.** Define, recursively,
$$Q_2(a, h_2) = E_P[\,Y \mid A_2 = a,\ H_2 = h_2\,],$$
$$Q_1(a, h_1) = E_P\big[\, Q_2\big(d_2(A_2, H_2),\, H_2\big) \,\big|\, A_1 = a,\ H_1 = h_1 \big],$$
where inside the second conditional expectation $A_2$ and $H_2 = (L_1, A_1, L_2)$ are the observed variables. The parameter of interest is
$$\theta(P) = E_P\big[\, Q_1\big(d_1(A_1, H_1),\, H_1\big) \,\big].$$
(Under causal assumptions this is the mean outcome had the exposure at each time been changed by $d_t$ from the value it would naturally have taken; the question concerns $\theta$ as a functional of the law of $O$.)

# PART 2. TYPED SPECIFICATION (JSON)

{
  "estimand": {
    "kind": "modified_treatment_policy_longitudinal",
    "outcome": "Y",
    "stages": [
      [
        "L1",
        "A1"
      ],
      [
        "L2",
        "A2"
      ]
    ],
    "policy": [
      [
        [
          0,
          0,
          0
        ],
        [
          0,
          1,
          1
        ],
        [
          1,
          0,
          1
        ],
        [
          1,
          1,
          1
        ]
      ],
      [
        [
          0,
          0,
          0
        ],
        [
          0,
          1,
          1
        ],
        [
          1,
          0,
          1
        ],
        [
          1,
          1,
          1
        ]
      ]
    ]
  },
  "model": {
    "kind": "nonparametric",
    "observation": [
      "L1",
      "A1",
      "L2",
      "A2",
      "Y"
    ]
  }
}

# PART 3. ALPHABET

Observed variables (the observation O is the tuple of these coordinates):
- L1_star — value of the coordinate L1 (stage-1 covariate in {0,1}) at the observation O where h is evaluated; plain `L1` inside Expectation/Integral = the variable averaged/integrated over
- A1_star — value of the coordinate A1 (stage-1 treatment in {0,1}) at the observation O where h is evaluated; plain `A1` inside Expectation/Integral = the variable averaged/integrated over
- L2_star — value of the coordinate L2 (stage-2 covariate in {0,1}) at the observation O where h is evaluated; plain `L2` inside Expectation/Integral = the variable averaged/integrated over
- A2_star — value of the coordinate A2 (stage-2 treatment in {0,1}) at the observation O where h is evaluated; plain `A2` inside Expectation/Integral = the variable averaged/integrated over
- Y_star — value of the coordinate Y (the final outcome) at the observation O where h is evaluated; plain `Y` inside Expectation/Integral = the variable averaged/integrated over

Nuisance functions:
- g_1(a1, L1_star) — P(A1 = a1 | L1); a1 a level 0 or 1
- g_2(a2, L1_star, a1, L2_star) — P(A2 = a2 | L1, A1 = a1, L2); level a2 first, then history in the order (L1, A1, L2); a1, a2 levels written as numbers 0 or 1
- m_2(a2, L1_star, a1, L2_star) — E[Y | L1, A1 = a1, L2, A2 = a2]; same argument order as g_2
- m_1(a1, L1_star) — E[ m_2(d_2(A2, L2), L1, A1, L2) | A1 = a1, L1 ] with d_t the policy (d_t(a, l) = 1 if l = 1 else a): the stage-1 pseudo-regression

Density heads:
- f_L1(L1_star) — marginal mass function of L1
- f_L1_A1(...) — joint mass function of (L1, A1)
- f_L1_A1_L2(...) — joint mass function of (L1, A1, L2)
- f_L1_A1_L2_A2(...) — joint mass function of (L1, A1, L2, A2)

Constants:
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
