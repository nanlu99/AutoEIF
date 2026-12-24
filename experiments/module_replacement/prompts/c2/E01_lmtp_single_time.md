You are given a statistical estimation problem in three parts: an English description, a typed specification of the same problem, and an alphabet. The task follows them.

# PART 1. PROBLEM (English)

**Observed data.** We observe $n$ independent and identically distributed copies of $O = (L, A, Y)$ drawn from an unknown distribution $P$. Here $L$ is a vector of baseline covariates taking values in a general measurable space $\mathcal L$ (its distribution may be discrete, continuous or mixed); $A \in \{0, 1, 2\}$ is an ordered exposure with three levels; and $Y$ is a real-valued outcome. The time order is $L$, then $A$, then $Y$.

**Statistical model.** The law of $O$ is unrestricted (nonparametric), except for the following conditions, which are part of the model:

1. $E_P[Y^2] < \infty$.
2. Support condition: there is a constant $c > 0$ such that, for $P$-almost every $l$ and each $a \in \{0, 1\}$, if $P(A = a \mid L = l) > 0$ then $P(A = a + 1 \mid L = l) \ge c$.

**Intervention map.** Let $d : \{0, 1, 2\} \to \{0, 1, 2\}$ be the fixed, known map
$$d(0) = 1, \qquad d(1) = 2, \qquad d(2) = 2,$$
which raises the exposure by one level without exceeding the highest level. It does not depend on $P$.

**Target functional.** Let $m_P(a, l) = E_P[Y \mid A = a, L = l]$. The parameter of interest is
$$\theta(P) = E_P\big[\, m_P\big(d(A), L\big) \,\big],$$
where the expectation is over the joint law of $(A, L)$ under $P$: the regression is evaluated at the transformed value $d(A)$ of each unit's observed exposure, together with that unit's covariates. (Under causal assumptions this is the mean outcome had each unit's exposure been changed by $d$ from the value it would naturally have taken; the question concerns $\theta$ as a functional of the law of $O$.)

# PART 2. TYPED SPECIFICATION (JSON)

{
  "estimand": {
    "kind": "modified_treatment_policy_mean",
    "outcome": "Y",
    "treatment": "A",
    "covariate": "L",
    "levels": [
      0,
      1,
      2
    ],
    "covariate_levels": [
      0,
      1
    ],
    "policy": [
      [
        0,
        1
      ],
      [
        1,
        2
      ],
      [
        2,
        2
      ]
    ]
  },
  "model": {
    "kind": "nonparametric",
    "observation": [
      "Y",
      "A",
      "L"
    ]
  }
}

# PART 3. ALPHABET

Observed variables (the observation O is the tuple of these coordinates):
- Y_star — value of the coordinate Y (the outcome) at the observation O where h is evaluated; plain `Y` inside Expectation/Integral = the variable averaged/integrated over
- A_star — value of the coordinate A (treatment level in {0,1,2}) at the observation O where h is evaluated; plain `A` inside Expectation/Integral = the variable averaged/integrated over
- L_star — value of the coordinate L (covariate in {0,1}) at the observation O where h is evaluated; plain `L` inside Expectation/Integral = the variable averaged/integrated over

Nuisance functions:
- (none)

Density heads:
- f_A_L(a, l) — cell probability P(A = a, L = l); a and l are NUMBERS (levels), e.g. f_A_L(1, 0)

Constants:
- (none)

Notes for this case:
- no registered nuisance functions: use the cell probabilities f_A_L(a, l), conditional means Expectation(Y, Eq(A, a), Eq(L, l)) with numeric levels, and the indicators KroneckerDelta(l, L_star), KroneckerDelta(a, A_star)
- the policy maps treatment level 0 -> 1, 1 -> 2, 2 -> 2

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
