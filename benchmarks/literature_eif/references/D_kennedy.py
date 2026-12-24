"""Family D — reference formulas from Kennedy (2019), IPSI.

Source of record
----------------
Edward H. Kennedy, "Nonparametric causal effects based on incremental
propensity score interventions", JASA 114(526):645-656, 2019; transcribed from
the arXiv LaTeX source of ``arXiv:1704.00211v3`` (``manuscript.tex``), which was
cross-checked against ``pdftotext`` of the compiled v3 PDF.

Structural fact worth stating once, because it shapes the whole family: the
paper is written **longitudinal-first**. The general T-timepoint EIF is
Theorem 2 (pp. 7-8); the single-time-point EIF is **Corollary 2** (p. 9),
obtained by specialising Theorem 2 to T = 1. There is no standalone
point-exposure theorem, so every single-time-point row here cites a corollary.

Centering
---------
Corollary 2 and Theorem 2 are both displayed **centred**: each ends in
``- psi(delta)``. (The paper separately defines an *uncentred* ``varphi`` in
Sec. 4.1 as "[the Theorem 2 display] + psi(delta)", and *separately again* calls
the building block ``phi_a`` an "uncentered efficient influence function" for
``E{mu(X,a)}``. Three conventions coexist within two pages; the one transcribed
below is the displayed, centred Corollary 2.)

Notation, as the paper defines it
---------------------------------
* ``pi(x)   = P(A = 1 | X = x)``           -- the observational propensity.
* ``pi(a|X)``                              -- the conditional *pmf* of A at the
  value ``a``; ``pi(1|X) = pi(X)``, ``pi(0|X) = 1 - pi(X)``. Used only inside
  ``phi_a``. It is a **different object** from ``pi(X)`` despite the shared
  letter, and this module keeps them apart.
* ``mu(x,a) = E(Y | X = x, A = a)``        -- one two-argument regression, not
  a pair ``mu_a(x)``.
* ``gamma(x) = mu(x,1) - mu(x,0)``         -- the CATE.
* ``delta in (0, infinity)``               -- the increment, an odds ratio.
* ``q(x) = delta*pi(x) / (delta*pi(x) + 1 - pi(x))`` -- the shifted propensity,
  Equation (1).

The canonical alphabet below writes these as ``pi_x``, ``mu1_x``, ``mu0_x``,
``delta``, with the observation coordinates ``Y`` and ``A``.

Why ``Psi`` is spelled out rather than kept as an opaque symbol
--------------------------------------------------------------
AutoEIF returns the ``- psi(delta)`` part of Corollary 2 *already expanded* into
three separate ``Expectation`` atoms (it has no reason to know the paper's name
for their combination). Keeping ``Psi`` opaque on the reference side would then
guarantee a mismatch that is purely about naming. So ``PSI`` here is Corollary
1's identifying expression, split by linearity of expectation into exactly those
three pieces:

    psi(delta) = E[ (delta*pi*mu1 + (1-pi)*mu0) / (delta*pi + 1 - pi) ]
               = delta*E[mu1*pi/D] + E[mu0/D] - E[mu0*pi/D],   D = delta*pi+1-pi

The step is linearity of E and nothing else; it is written out here so a reader
can check it rather than take it on trust. The numerical layer does **not** use
this decomposition: it recomputes psi by direct summation from Corollary 1.
"""
from __future__ import annotations

import sympy as sp

__all__ = [
    "Y", "A", "pi_x", "mu1_x", "mu0_x", "f_x", "delta",
    "E1", "E0a", "E0b", "PSI", "WEIGHTED_AVERAGE_TERM", "PROPENSITY_TERM",
    "COROLLARY_2", "COROLLARY_2_LATEX", "CENTERED",
    "E1_D1", "E0_D1", "E0b_D1", "PSI_D1", "COROLLARY_2_AT_DELTA_1",
    "COROLLARY_2_AT_DELTA_1_LATEX",
    "THEOREM_2_LATEX", "THEOREM_2_T2_LATEX",
    "THEOREM_2_T2", "PSI_T2", "X1_obs", "X2_obs", "Y_obs", "A1_obs", "A2_obs",
]

# --------------------------------------------------------- canonical alphabet

Y = sp.Symbol("Y", real=True)            # the outcome, at the observation
A = sp.Symbol("A", real=True)            # the binary treatment, at the observation
pi_x = sp.Symbol("pi_x", real=True)      # pi(X) = P(A=1 | X), at the observation
mu1_x = sp.Symbol("mu1_x", real=True)    # mu(X, 1)
mu0_x = sp.Symbol("mu0_x", real=True)    # mu(X, 0)
f_x = sp.Symbol("f_x", real=True)        # the marginal density/pmf of X at the observation
delta = sp.Symbol("delta", positive=True)

#: The three scalar functionals AutoEIF emits in place of ``psi(delta)``.
E1 = sp.Symbol("E_mu1_pi_over_D", real=True)   # E[ mu1(X) pi(X) / D ]
E0a = sp.Symbol("E_mu0_over_D", real=True)     # E[ mu0(X) / D ]
E0b = sp.Symbol("E_mu0_pi_over_D", real=True)  # E[ mu0(X) pi(X) / D ]

CENTERED = True

_D = delta * pi_x + 1 - pi_x                    # delta*pi(X) + {1 - pi(X)}

#: psi(delta), Corollary 1, split by linearity of expectation (see module docstring).
PSI = delta * E1 + E0a - E0b

# ------------------------------------------------------------- Corollary 2

# phi_a(Z) = 1(A = a)/pi(a|X) * {Y - mu(X,a)} + mu(X,a).
# For binary A, 1(A=1) = A and 1(A=0) = 1 - A; pi(1|X) = pi(X), pi(0|X) = 1-pi(X).
_phi1 = A / pi_x * (Y - mu1_x) + mu1_x
_phi0 = (1 - A) / (1 - pi_x) * (Y - mu0_x) + mu0_x

#: The FIRST summand of Corollary 2 — "a simple weighted average of the
#: influence functions for E(Y^1) and E(Y^0)". The paper states (p. 9) that this
#: term ALONE would be the EIF if the propensity scores were known.
WEIGHTED_AVERAGE_TERM = (delta * pi_x * _phi1 + (1 - pi_x) * _phi0) / _D

#: The SECOND summand — the contribution that exists *only* because the
#: intervention q(x; delta, pi) is a functional of the unknown pi. This is the
#: term family D exists to test for. gamma(X) = mu(X,1) - mu(X,0).
PROPENSITY_TERM = delta * (mu1_x - mu0_x) * (A - pi_x) / _D**2

#: Corollary 2, centred, exactly as displayed on p. 9.
COROLLARY_2 = WEIGHTED_AVERAGE_TERM + PROPENSITY_TERM - PSI

COROLLARY_2_LATEX = (
    r"\frac{ \delta \pi(\mathbf{X})  \phi_1(\mathbf{Z}) + \{1-\pi(\mathbf{X})\} "
    r"\phi_0(\mathbf{Z}) }{ \delta \pi(\mathbf{X}) + \{1 - \pi(\mathbf{X})\} } "
    r"+ \frac{ \delta \gamma(\mathbf{X}) \{ A - \pi(\mathbf{X})\} }"
    r"{ \{ \delta \pi(\mathbf{X}) + 1 - \pi(\mathbf{X}) \}^2 }  - \psi(\delta)"
    r"\qquad\text{where}\qquad "
    r"\gamma(\mathbf{x})=\mu(\mathbf{x},1)-\mu(\mathbf{x},0),\quad "
    r"\phi_a(\mathbf{Z})=\frac{\mathbb{1}(A=a)}{\pi(a \mid \mathbf{X})} "
    r"\{Y-\mu(\mathbf{X},a)\} + \mu(\mathbf{X},a)"
)

# -------------------------------------------------- Corollary 2 at delta = 1

# At delta = 1 the shift is the identity (q = pi), so psi(1) = E(Y) and
# Corollary 2 collapses: the second summand carries a factor delta*gamma*(A-pi)
# that does NOT vanish on its own, but the whole expression reduces to
# Y - psi(1) = Y - E(Y). AutoEIF, given delta = 1 as a literal, prints the
# three scalar atoms below instead of E(Y).
E1_D1 = sp.Symbol("E_mu1_pi", real=True)   # E[ mu1(X) pi(X) ]
E0_D1 = sp.Symbol("E_mu0", real=True)      # E[ mu0(X) ]
E0b_D1 = sp.Symbol("E_mu0_pi", real=True)  # E[ mu0(X) pi(X) ]

#: psi(1) = E[ pi*mu1 + (1-pi)*mu0 ] = E[mu1*pi] + E[mu0] - E[mu0*pi], which is
#: E(Y) by iterated expectation. The numerical layer checks that equality
#: independently, by computing psi as E_P[Y] straight off the law.
PSI_D1 = E1_D1 + E0_D1 - E0b_D1

#: Corollary 2 evaluated at delta = 1: the influence function of E(Y).
COROLLARY_2_AT_DELTA_1 = Y - PSI_D1

COROLLARY_2_AT_DELTA_1_LATEX = (
    r"\left.\left[\frac{ \delta \pi(\mathbf{X}) \phi_1(\mathbf{Z}) + "
    r"\{1-\pi(\mathbf{X})\} \phi_0(\mathbf{Z}) }{ \delta \pi(\mathbf{X}) + "
    r"\{1 - \pi(\mathbf{X})\} } + \frac{ \delta \gamma(\mathbf{X}) "
    r"\{ A - \pi(\mathbf{X})\} }{ \{ \delta \pi(\mathbf{X}) + 1 - "
    r"\pi(\mathbf{X}) \}^2 } - \psi(\delta)\right]\right|_{\delta=1} "
    r"\;=\; Y - \mathbb{E}(Y)"
)

# ------------------------------------------------------------- Theorem 2

#: Theorem 2, verbatim (pp. 7-8). The executable T = 2 form is
#: ``THEOREM_2_T2`` below.
#:
#: **The last product is the paper's typography, not its theorem.** The display
#: puts ``Y`` inside ``\prod_{t=1}^{T}``, which read literally is
#: ``Y^T \prod_t W_t``. The theorem multiplies ``Y`` ONCE. In ``manuscript.tex``
#: of arXiv:1704.00211v3, Theorem 2 is Lemma ``lem:eif_qknown`` plus the
#: contributions of Lemmas ``lem:contribution`` / ``lem:eif_contribution``. The
#: lemma's first line, ``\sum_{t=0}^{T}\{\int m_{t+1} dQ_{t+1} - m_t\}
#: \prod_{s\le t} dQ_s/dP_s`` with ``m_{T+1} = Y`` and ``dQ_{T+1} = 1``, has
#: ``Y \prod_s dQ_s/dP_s`` as its ``t = T`` summand; Algorithms 1 and 2 compute
#: ``\varphi = \widetilde{W}_T Y + \sum_t \widetilde{W}_t V_t R_t`` with
#: ``\widetilde{W}_T = \prod_{s\le T} W_s``; and the appendix R code multiplies
#: the cumulative weight by ``y`` once. (The same typography recurs in the IPW
#: estimator of Sec. 4.1.) ``Y^T`` cannot be an influence function: for a
#: constant ``Y \equiv c`` it gives ``\widetilde{W}_T (c^T - c) \ne 0``. This
#: string is kept verbatim because it IS the paper's display, and it is the
#: only form in this module with ``Y`` inside the product; every evaluated or
#: re-displayed form (``THEOREM_2_T2``, ``THEOREM_2_T2_LATEX``, the manifest)
#: uses ``Y \prod_t W_t``. Binary-``Y`` laws cannot tell the two apart
#: (``Y^2 = Y``); ``tests/test_longitudinal_incremental_propensity.py`` checks the difference
#: on a three-level ``Y``.
#:
#: The ``\delta/(1-\delta)`` in the DENOMINATOR of the first bracket looks like
#: a typo and is NOT one. It is printed that way in the compiled v3 PDF (p. 7),
#: repeated identically in Algorithm 2 (App. p. 3), and verified
#: symbolically: Theorem 2 at T=1 reduces to Corollary 2 identically (for
#: both A=1 and A=0). A deriver that "corrects" it to ``delta`` or
#: ``(delta-1)`` produces a wrong answer.
#:
#: As written it has a **removable singularity at delta = 1**: coded literally,
#: ``[...]/(delta/(1-delta))`` raises ZeroDivisionError there. The algebraically
#: identical multiplicative form ``[...] * (1-delta)/delta`` evaluates cleanly
#: and gives the correct limit (every augmentation summand vanishes, leaving
#: the IPW term, which at delta=1 is exactly Y). Any evaluation of Theorem 2 in
#: this corpus must use the multiplicative form.
THEOREM_2_LATEX = (
    r"\sum_{t=1}^T \left[ \frac{A_t \{1-\pi_t(\mathbf{H}_t)\} - (1-A_t) \delta "
    r"\pi_t(\mathbf{H}_t) }{ \delta/(1-\delta)} \right] \left[ \frac{ \delta "
    r"\pi_t(\mathbf{H}_t) m_t(\mathbf{H}_t,1) + \{1-\pi_t(\mathbf{H}_t)\} "
    r"m_t(\mathbf{H}_t,0) } { \delta \pi_t(\mathbf{H}_t) + 1 - \pi_t(\mathbf{H}_t) } "
    r"\right] \times \left\{ \prod_{s=1}^{t} \frac{ (\delta A_s + 1-A_s) }"
    r"{ \delta \pi_s(\mathbf{H}_s) + 1 - \pi_s(\mathbf{H}_s) } \right\} + "
    r"\prod_{t=1}^{T} \frac{ (\delta A_t + 1-A_t) Y }{ \delta \pi_t(\mathbf{H}_t) "
    r"+ 1 - \pi_t(\mathbf{H}_t) }  - \psi(\delta)"
)

#: Theorem 2 at T = 2, written out. Two departures from the verbatim display,
#: both stated: the first bracket in its multiplicative form, so it is finite
#: at delta = 1, and ``Y`` multiplied ONCE, outside the weight product (see
#: ``THEOREM_2_LATEX``). ``H_1 = X_1`` and
#: ``H_2 = (X_1, A_1, X_2)``; ``m_2 = mu`` and ``m_1`` is the Remark-2
#: recursion ``m_1(H_1,A_1) = E[ {delta*pi_2*m_2(H_2,1) + (1-pi_2)*m_2(H_2,0)}
#: / {delta*pi_2 + 1 - pi_2} | H_1, A_1 ]``.
THEOREM_2_T2_LATEX = (
    r"\sum_{t=1}^{2} \left[ \{A_t (1-\pi_t) - (1-A_t)\delta\pi_t\}\,"
    r"\frac{1-\delta}{\delta} \right]\left[\frac{\delta\pi_t m_t(\mathbf{H}_t,1) "
    r"+ (1-\pi_t) m_t(\mathbf{H}_t,0)}{\delta\pi_t + 1-\pi_t}\right]"
    r"\prod_{s=1}^{t}\frac{\delta A_s + 1 - A_s}{\delta\pi_s + 1-\pi_s} "
    r"\;+\; \left\{\prod_{t=1}^{2}\frac{\delta A_t + 1-A_t}{\delta\pi_t + 1-\pi_t}"
    r"\right\} Y \;-\; \psi(\delta)"
)

# ------------------------------------------------- Theorem 2 at T = 2, executable

#: The observation, spelled with AutoEIF's own point-mass symbols. D02's
#: comparison deliberately has NO notation map: renaming ``X1_star`` before
#: the closure would also rename it inside the conditional-mean atoms, where
#: it sits next to the bound coordinate ``X1``.
X1_obs = sp.Symbol("X1_star", real=True)
X2_obs = sp.Symbol("X2_star", real=True)
A1_obs = sp.Symbol("A1_star", real=True)
A2_obs = sp.Symbol("A2_star", real=True)
Y_obs = sp.Symbol("Y_star", real=True)

#: psi(delta) itself -- the estimand E[R_1] -- named, not split.
PSI_T2 = sp.Symbol("psi_delta", real=True)

#: The nuisances, named as D02 declares them, each at the observation. A call
#: binds the nuisance's conditioning coordinates SORTED BY NAME:
#: ``pi2(a1, x1, x2) = P(A_2 = 1 | A_1 = a1, X_1 = x1, X_2 = x2)``,
#: ``mu(a1, a2, x1, x2) = E(Y | A_1 = a1, A_2 = a2, X_1 = x1, X_2 = x2)`` and
#: ``m11(x1) = m_1(x1, 1)``, ``m10(x1) = m_1(x1, 0)`` (Remark 2's recursion).
_pi1, _pi2, _mu = sp.Function("pi1"), sp.Function("pi2"), sp.Function("mu")
_m1 = {1: sp.Function("m11"), 0: sp.Function("m10")}


def _theorem_2_t2_on(a1: int) -> sp.Expr:
    """Theorem 2 at T = 2 on the event ``A_1 = a1``, before centring.

    ``W_t = (delta A_t + 1 - A_t)/D_t``, ``V_t = {A_t(1-pi_t) - (1-A_t) delta
    pi_t} (1-delta)/delta``, ``R_t = {delta pi_t m_t(H_t,1) + (1-pi_t)
    m_t(H_t,0)}/D_t``, ``D_t = delta pi_t + 1 - pi_t``, and the IPW term is
    ``W_1 W_2 Y`` -- ``Y`` once (see ``THEOREM_2_LATEX``).
    """
    d, A2 = delta, A2_obs
    p1 = _pi1(X1_obs)
    D1 = d * p1 + 1 - p1
    W1 = (d * a1 + 1 - a1) / D1
    V1 = (a1 * (1 - p1) - (1 - a1) * d * p1) * (1 - d) / d
    R1 = (d * p1 * _m1[1](X1_obs) + (1 - p1) * _m1[0](X1_obs)) / D1
    p2 = _pi2(a1, X1_obs, X2_obs)
    D2 = d * p2 + 1 - p2
    W2 = (d * A2 + 1 - A2) / D2
    V2 = (A2 * (1 - p2) - (1 - A2) * d * p2) * (1 - d) / d
    R2 = (d * p2 * _mu(a1, 1, X1_obs, X2_obs) + (1 - p2) * _mu(a1, 0, X1_obs, X2_obs)) / D2
    return W1 * V1 * R1 + W1 * W2 * V2 * R2 + W1 * W2 * Y_obs


#: Theorem 2 at T = 2, centred. ``A_1`` is binary, so the history-indexed
#: ``pi_2(H_2)``, ``mu(H_2, a_2)`` are written on the two events ``A_1 = 1`` and
#: ``A_1 = 0`` -- ``f(A_1) = A_1 f(1) + (1 - A_1) f(0)`` -- which keeps every
#: denominator free of the observation's indicators.
THEOREM_2_T2 = (A1_obs * _theorem_2_t2_on(1) + (1 - A1_obs) * _theorem_2_t2_on(0)
                - PSI_T2)
