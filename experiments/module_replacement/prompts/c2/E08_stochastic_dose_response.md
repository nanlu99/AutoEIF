You are given a statistical estimation problem in three parts: an English description, a typed specification of the same problem, and an alphabet. The task follows them.

# PART 1. PROBLEM (English)

**Observed data.** We observe $n$ independent and identically distributed copies of $O = (L, A, Y)$ drawn from an unknown distribution $P$. Here $L$ is a vector of covariates taking values in a general measurable space $\mathcal L$ (discrete, continuous or mixed); $A$ is a continuous treatment (a dose) taking values in a known compact interval $\mathcal A = [a_{\min}, a_{\max}]$ with $a_{\min} < a_{\max}$; and $Y$ is a real-valued outcome.

**Statistical model.** The following conditions are part of the model:

1. $E_P[Y^2] < \infty$.
2. For $P$-almost every $l$, the conditional law of $A$ given $L = l$ has a density $p_P(a \mid l)$ with respect to Lebesgue measure on $\mathcal A$, and there is a constant $c > 0$ such that $c \le p_P(a \mid l) \le 1/c$ for all $a \in \mathcal A$ and $P$-almost every $l$.

Apart from these conditions the law of $O$ is unrestricted; no parametric or other finite-dimensional form is assumed for any part of it.

**Target functional.** Let $\mu_P(l, a) = E_P[Y \mid L = l, A = a]$, let $P_L$ be the marginal law of $L$ under $P$, and let $\varpi_P$ be the marginal density of $A$ under $P$ with respect to Lebesgue measure on $\mathcal A$. The parameter of interest is
$$\psi(P) = \int_{\mathcal A} \int_{\mathcal L} \mu_P(l, a)\, P_L(dl)\; \varpi_P(a)\, da.$$
Equivalently, $\psi(P) = E\big[\mu_P(L', A')\big]$, where $L'$ and $A'$ are independent, $L'$ has the marginal law of $L$ under $P$, and $A'$ has the marginal law of $A$ under $P$. (Under causal assumptions this is the mean outcome if the dose were assigned independently of $L$, drawn from its observed marginal distribution; the question concerns $\psi$ as a functional of the law of $O$.)

# PART 2. TYPED SPECIFICATION (JSON)

{
  "estimand": {
    "kind": "stochastic_dose_response",
    "outcome": "Y",
    "treatment": "A",
    "covariate": "L"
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
- A_star — value of the coordinate A (continuous treatment (dose)) at the observation O where h is evaluated; plain `A` inside Expectation/Integral = the variable averaged/integrated over
- L_star — value of the coordinate L (discrete covariate) at the observation O where h is evaluated; plain `L` inside Expectation/Integral = the variable averaged/integrated over

Nuisance functions:
- (none)

Density heads:
- f_A(a) — marginal density of A
- f_L(l) — marginal mass function of L
- f_A_L(a, l) — joint density of (A, L)

Constants:
- (none)

Notes for this case:
- no registered nuisance functions: use the densities f_A, f_L, f_A_L, conditional means Expectation(Y, Eq(A, a), Eq(L, l)) and integrals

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
