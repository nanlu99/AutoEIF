You are given a statistical estimation problem in three parts: an English description, a typed specification of the same problem, and an alphabet. The task follows them.

# PART 1. PROBLEM (English)

**Observed data.** We observe $n$ independent and identically distributed copies of a real-valued random variable $Y$, drawn from an unknown probability distribution $P$ on $\mathbb{R}$, with distribution function $F_P(y) = P(Y \le y)$.

**Statistical model.** Let $q_P = \inf\{y \in \mathbb{R} : F_P(y) \ge 1/3\}$. The model consists of all distributions $P$ on $\mathbb{R}$ such that, on some open interval containing $q_P$, $P$ has a Lebesgue density that is continuous at $q_P$ and strictly positive at $q_P$. This local condition is part of the model; away from that interval the distribution is unrestricted (it may, for example, have atoms there).

**Target functional.** The $1/3$-quantile of $Y$,
$$\Psi(P) = q_P = F_P^{-1}(1/3),$$
which under the model is the unique solution $q$ of $F_P(q) = 1/3$.

# PART 2. TYPED SPECIFICATION (JSON)

{
  "estimand": {
    "kind": "estimating_equation",
    "parameter": "q",
    "bracket": [
      -2,
      2
    ],
    "score": [
      {
        "indicators": [
          {
            "of": "Y",
            "op": "<=",
            "at": "parameter"
          }
        ]
      },
      {
        "coeff": "-1/3"
      }
    ]
  },
  "model": {
    "kind": "nonparametric",
    "observation": [
      "Y"
    ],
    "assumptions": [
      "The distribution of Y has a density that is continuous and strictly positive at its 1/3-quantile."
    ]
  }
}

# PART 3. ALPHABET

Observed variables (the observation O is the tuple of these coordinates):
- Y_star — value of the coordinate Y (the outcome (real valued)) at the observation O where h is evaluated; plain `Y` inside Expectation/Integral = the variable averaged/integrated over

Nuisance functions:
- (none)

Density heads:
- f_Y(y) — marginal density of Y at the point y (e.g. f_Y(q))

Constants:
- q — the true 1/3-quantile of Y under P (the value of the target; a constant)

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
