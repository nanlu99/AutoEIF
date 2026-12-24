"""Family F reference formulas — Kallus & Uehara, off-policy evaluation.

Every expression here is transcribed by hand from the primary sources (JMLR 21(167):1-63, 2020 for the
finite-horizon results; Operations Research 70(6):3282-3302, 2022, read in the
arXiv v6 e-print of 1909.05850, for the infinite-horizon result).
Below, "Paper 1" is the JMLR paper (finite horizon) and "Paper 2" the Operations
Research paper (infinite horizon).

Two things about the numbering, because getting either wrong silently cites the
wrong theorem:

* **arXiv v3 of 1908.08526 and the published JMLR article number their theorems
  differently.** JMLR inserts a Theorem 2 (model M_1r) that arXiv v3 does not
  have, so the MDP result is arXiv Theorem 2 but **JMLR Theorem 3**. Everything
  below cites the *published JMLR* numbering.
* Paper 2's infinite-horizon EIF is **Theorem 3** (arXiv v6 p. 16, unnumbered display),
  not "Theorem 2.10"; Theorems 1 and 2 of that paper give bounds only and print
  no EIF at all.

Horizon convention, from JMLR §1.1: ``t = 0,…,T`` inclusive, so ``H = T+1``.
Paper 1 has **no discount and no (1-γ) normalisation**; Paper 2 has both, and in
Paper 2 the ``(1-γ)`` sits *inside* ``w``'s normalisation, not in front of the
EIF.

``λ_{-1}`` and ``μ_{-1}`` are **never defined in the published paper**. Three
internal consistency checks give ``λ_{-1} = μ_{-1} = 1``
(Remark 3, Eq. (2)'s leading ``var(v_0)``, and the DRL estimator's t=0
step). Every formula below that uses the convention is flagged ``[DERIVED]``.

The terminal-reward restriction
-------------------------------
AutoEIF's finite-horizon MDP surface carries a **single undiscounted terminal
reward** ``R``; the paper carries a per-step reward ``r_t`` for every
``t = 0,…,T``. These are not the same estimand. The comparison here is therefore
restricted to the submodel ``r_0 = … = r_{T-1} ≡ 0, r_T = R``, which is a
legitimate member of every one of the paper's models — and the specialisation is
recorded in each ``*_LATEX`` string rather than quietly assumed. Under it
``q_t`` and ``v_t`` become ``E[R | ·]``, the EIF's algebraic shape is unchanged,
and the bound's ``E[λ_t² var(r_t + v_{t+1} | ·)]`` terms lose their reward-noise
part for ``t < T``. Nothing in this corpus compares AutoEIF against the
per-step-reward estimand, because AutoEIF cannot state it.

Nothing in this module imports ``autoeif``.
"""
from __future__ import annotations

import sympy as sp

__all__ = [
    "Psi", "R", "eta0", "eta1", "eta2", "q0", "q1", "q2", "v0", "v1", "v2",
    "mu1", "mu2", "eta", "q", "v_next", "w_s", "gamma",
    "H1", "H1_LATEX", "H2_MDP", "H2_MDP_LATEX", "H2_NMDP", "H2_NMDP_LATEX",
    "H3_MDP", "H3_MDP_LATEX", "INF_MDP", "INF_MDP_LATEX", "CENTERED",
]

# --------------------------------------------------------------- alphabet
# One symbol per *statistical object*, named after the paper's own notation so
# a reader can hold the printed formula next to this file.
Psi = sp.Symbol("Psi")            # ρ^{π^e}, the target policy value
R = sp.Symbol("R")                # the realised terminal reward r_T

eta0, eta1, eta2 = sp.symbols("eta0 eta1 eta2")   # η_t = π^e_t/π^b_t
q0, q1, q2 = sp.symbols("q0 q1 q2")               # q_t(s_t, a_t)
v0, v1, v2 = sp.symbols("v0 v1 v2")               # v_t(s_t)
mu1, mu2 = sp.symbols("mu1 mu2")                  # μ_t = E[λ_t | s_t, a_t]

# Paper 2 (infinite horizon, one transition (s, a, r, s')).
eta = sp.Symbol("eta")            # η(s,a) = π^e(a|s)/π^b(a|s)
q = sp.Symbol("q")                # q(s,a)
v_next = sp.Symbol("v_next")      # v(s')
w_s = sp.Symbol("w_s")            # w(s) = p^{(∞)}_{π^e,γ}(s) / p^{(0)}_{π^b}(s)
gamma = sp.Rational(1, 2)         # the discount actually handed to AutoEIF

#: Every published formula in this family already has mean zero as printed.
#: Paper 1's EIFs carry an explicit ``-ρ^{π^e}``; Paper 2's Theorem 3 EIF is a
#: per-transition martingale difference and needs no centring term. Both are
#: ``centered = True`` — the flag records "the printed formula has mean zero",
#: not "the printed formula contains a minus rho".
CENTERED = True


# ------------------------------------------------------- H = 1 (T = 0)
# Specialisation of JMLR Theorem 3 (equivalently Theorem 1: at T=0 the NMDP and
# MDP efficient influence functions COINCIDE, because H_{a_0} = (s_0, a_0) and
# λ_0 = μ_0 = η_0, and Theorem 4's strictness needs some t with t-1 ≥ 0).
# DERIVED BY SUBSTITUTION — the paper prints no H=1 formula. At H=1 the
# terminal reward IS the per-step reward r_0, so no convention mismatch arises.
H1 = -Psi + eta0 * (R - q0) + v0

H1_LATEX = (
    r"\phi^{\mathcal M_2}_{\mathrm{eff}}\big|_{T=0}"
    r" = -\rho^{\pi^e} + \eta_0\,(r_0 - q_0(s_0,a_0)) + v_0(s_0)"
    r"\qquad[\text{specialisation of JMLR Thm.~3, Eq.~(3), by substitution:}"
    r"\ T=0,\ v_1=0,\ \mu_{-1}=1\ \text{[DERIVED]},\ \mu_0=\eta_0]"
)

# ------------------------------------------------------- H = 2 (T = 1), MDP
# JMLR Theorem 3, Eq. (3), p. 10: φ = -ρ + Σ_{t=0}^{T} ( μ_t (r_t - q_t) + μ_{t-1} v_t ),
# with v_{T+1} = 0 and μ_{-1} = 1 [DERIVED]. Substituting T = 1 and the
# terminal-reward restriction r_0 ≡ 0, r_1 = R:
#   t=0:  μ_0 (0 - q_0) + μ_{-1} v_0 = -η_0 q_0 + v_0
#   t=1:  μ_1 (R - q_1) + μ_0 v_1    =  μ_1 (R - q_1) + η_0 v_1
# The weight on the t=1 residual is μ_1 = η_1 · E[η_0 | s_1] — a CONDITIONAL
# AVERAGE of η_0, not the product η_0 η_1. That single difference is the whole
# content of the Markov restriction at H=2 (JMLR Remark 6 / Theorem 4).
H2_MDP = -Psi + v0 + eta0 * (v1 - q0) + mu1 * (R - q1)

H2_MDP_LATEX = (
    r"\phi^{\mathcal M_2}_{\mathrm{eff}}\big|_{T=1}"
    r" = -\rho^{\pi^e} + v_0(s_0) + \eta_0\bigl(r_0 + v_1(s_1) - q_0(s_0,a_0)\bigr)"
    r" + \mu_1(s_1,a_1)\bigl(r_1 - q_1(s_1,a_1)\bigr),\quad"
    r"\mu_1 = \eta_1(s_1,a_1)\,\mathrm E[\eta_0\mid s_1]"
    r"\qquad[\text{specialisation of JMLR Thm.~3, Eq.~(3), by substitution:}"
    r"\ T=1,\ v_2=0,\ \mu_{-1}=1\ \text{[DERIVED]},\ \mu_0=\eta_0;"
    r"\ \text{terminal-reward restriction } r_0\equiv0,\ r_1=R]"
)

# ------------------------------------------------------ H = 2 (T = 1), NMDP
# JMLR Theorem 1, Eq. (1), p. 9: φ = -ρ + Σ_{t=0}^{T} ( λ_t (r_t - q_t) + λ_{t-1} v_t ),
# λ_t = Π_{k=0}^{t} η_k (the published product index carries a typo — η_t for
# η_k, both in the definition on p. 4 and in Table 4 on p. 36 — corrected per
# Remark 8, p. 12: "= Π_{k=0}^{t} η_k(H_{a_k}) = λ_t(H_{a_t})"). Same
# substitution, but the t=1 weight is the PRODUCT λ_1 = η_0 η_1, and q_1, v_1
# are full-history functions q_1(H_{a_1}), v_1(H_{s_1}).
H2_NMDP = -Psi + v0 + eta0 * (v1 - q0) + eta0 * eta1 * (R - q1)

H2_NMDP_LATEX = (
    r"\phi^{\mathcal M_1}_{\mathrm{eff}}\big|_{T=1}"
    r" = -\rho^{\pi^e} + v_0(s_0) + \eta_0\bigl(r_0 + v_1(\mathcal H_{s_1}) - q_0(s_0,a_0)\bigr)"
    r" + \underbrace{\eta_0\eta_1}_{\lambda_1}\bigl(r_1 - q_1(\mathcal H_{a_1})\bigr)"
    r"\qquad[\text{specialisation of JMLR Thm.~1, Eq.~(1), by substitution:}"
    r"\ T=1,\ v_2=0,\ \lambda_{-1}=1\ \text{[DERIVED]},\ \lambda_0=\eta_0;"
    r"\ \text{terminal-reward restriction } r_0\equiv0,\ r_1=R]"
)

# ------------------------------------------------------- H = 3 (T = 2), MDP
#   t=0:  -η_0 q_0 + v_0
#   t=1:  -μ_1 q_1 + η_0 v_1
#   t=2:   μ_2 (R - q_2) + μ_1 v_2
# with μ_1 = η_1 E[η_0 | s_1] and μ_2 = η_2 E[η_0 η_1 | s_2] (Eq. (5), p. 20).
H3_MDP = -Psi + v0 + eta0 * (v1 - q0) + mu1 * (v2 - q1) + mu2 * (R - q2)

H3_MDP_LATEX = (
    r"\phi^{\mathcal M_2}_{\mathrm{eff}}\big|_{T=2}"
    r" = -\rho^{\pi^e} + v_0(s_0) + \eta_0\bigl(v_1(s_1) - q_0(s_0,a_0)\bigr)"
    r" + \mu_1\bigl(v_2(s_2) - q_1(s_1,a_1)\bigr) + \mu_2\bigl(r_2 - q_2(s_2,a_2)\bigr),\quad"
    r"\mu_1 = \eta_1\mathrm E[\eta_0\mid s_1],\ \mu_2 = \eta_2\mathrm E[\eta_0\eta_1\mid s_2]"
    r"\qquad[\text{specialisation of JMLR Thm.~3, Eq.~(3), by substitution:}"
    r"\ T=2,\ v_3=0,\ \mu_{-1}=1\ \text{[DERIVED]};"
    r"\ \text{terminal-reward restriction } r_0=r_1\equiv0,\ r_2=R]"
)

# ------------------------------------------- infinite horizon, discounted MDP
# Kallus & Uehara, Operations Research 70(6):3282-3302, 2022, **Theorem 3**
# (arXiv v6 of 1909.05850, p. 16; the EIF display is unnumbered -- Eq. (3) there
# is the efficiency bound), VERBATIM:
#     φ_eff(s, a, r, s') = w(s) η(s, a) ( r + γ v(s') - q(s, a) ).
# NOT centred by -ρ, and none is needed: it is a per-transition martingale
# difference (mean zero by the Bellman equation). Because Paper 2 assumes
# p^{(0)}_{π^e} known, its EIF carries no initial-state term; the piece
# (1-γ)E_{p^{(0)}_{π^e}}[v(s_0)] is ρ itself (unknown, not random). The (1-γ) normalisation
# lives inside w, whose numerator is the γ-discounted average visitation
# frequency; it does not multiply the EIF.
INF_MDP = w_s * eta * (R + gamma * v_next - q)

INF_MDP_LATEX = (
    r"\phi_{\mathrm{eff}}(s,a,r,s') = w(s)\,\eta(s,a)\bigl(r + \gamma v(s') - q(s,a)\bigr),"
    r"\quad w(s) = \frac{p^{(\infty)}_{\pi^e,\gamma}(s)}{p^{(0)}_{\pi^b}(s)},"
    r"\quad p^{(\infty)}_{\pi,\gamma}(s) = \lim_{T\to\infty}\frac{\sum_{t=0}^{T}\gamma^t p^{(t)}_\pi(s)}{\sum_{t=0}^{T}\gamma^t}"
    r"\qquad[\text{VERBATIM, Kallus \& Uehara (2022) Thm.~3, arXiv v6 p.~16 (unnumbered display)}]"
)
