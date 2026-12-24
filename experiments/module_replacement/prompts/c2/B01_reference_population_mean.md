You are given a statistical estimation problem in three parts: an English description, a typed specification of the same problem, and an alphabet. The task follows them.

# PART 1. PROBLEM (English)

**Observed data.** We observe $n$ independent and identically distributed copies of $O = (X, R, RY)$, drawn from an unknown distribution $P$. Here $X \in \mathbb{R}^d$ is a baseline covariate measured on every unit; $R \in \{0, 1\}$ indicates whether the unit was selected into a second phase of measurement; and the real-valued outcome $Y$ is recorded only for selected units ($RY$ equals $Y$ when $R = 1$ and $0$ when $R = 0$).

**Statistical model.** Let $G_0$ be a fixed, known probability distribution on $\mathbb{R}^d$ (a reference population of covariate values). $G_0$ is the same for every $P$ in the model and does not vary with $P$. The model consists of all laws $P$ of $O$ satisfying the following conditions, which are part of the model; otherwise $P$ is unrestricted:

- the marginal distribution of $X$ under $P$ is absolutely continuous with respect to Lebesgue measure on $\mathbb{R}^d$;
- $G_0$ is dominated by the marginal distribution of $X$ under $P$, in the quantitative sense that $G_0(B) \le C\, P(X \in B)$ for every Borel set $B \subseteq \mathbb{R}^d$, for some constant $C < \infty$;
- there is a constant $c > 0$ such that $P(R = 1 \mid X = x) \ge c$ for $G_0$-almost every $x$;
- $E_P[R\,Y^2] < \infty$.

**Target functional.** The mean outcome among selected units, standardised to the reference covariate distribution:
$$\tau(P) = \int_{\mathbb{R}^d} E_P[Y \mid R = 1, X = x] \, dG_0(x).$$

# PART 2. TYPED SPECIFICATION (JSON)

{
  "estimand": {
    "kind": "fixed_reference_selected_mean",
    "outcome": "Y",
    "indicator": "R",
    "covariate": "X",
    "reference_density": "p_0",
    "regression": "y",
    "reference_measure": "lebesgue",
    "density_table_sha256": "069f22b1bee49d39d41f473b785b7d3e16c35b0da2f29be74f9caba978656c70"
  },
  "model": {
    "kind": "nonparametric",
    "observation": [
      "X",
      "R",
      "Y"
    ]
  }
}

# PART 3. ALPHABET

Observed variables (the observation O is the tuple of these coordinates):
- X_star — value of the coordinate X (covariate (continuous)) at the observation O where h is evaluated; plain `X` inside Expectation/Integral = the variable averaged/integrated over
- R_star — value of the coordinate R (indicator in {0,1}: Y is observed only when R = 1) at the observation O where h is evaluated; plain `R` inside Expectation/Integral = the variable averaged/integrated over
- Y_star — value of the coordinate Y (the outcome (observed only when R = 1)) at the observation O where h is evaluated; plain `Y` inside Expectation/Integral = the variable averaged/integrated over

Nuisance functions:
- p_0(X_star) — the known, fixed density of X in the reference population (not estimated; does not depend on P)
- y(X_star) — E[Y | R = 1, X] evaluated at the observed X

Density heads:
- f_X(X_star) — marginal density of X at the observed X
- f_X_R(X_star, 1) — joint density of (X, R) at (x, r); f_X_R(x, 1) is the density of (X = x, R = 1)

Constants:
- (none)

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
