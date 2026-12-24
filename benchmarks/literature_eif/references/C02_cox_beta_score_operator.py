"""Reference efficient score / EIF for the Cox model — van der Vaart's hazard form.

Source and what was verified
----------------------------
The formula transcribed here is van der Vaart's Cox-model example (*Asymptotic
Statistics*, 1998, Chapter 25, Semiparametric Models). The text it was taken
from carries no page or section number.

The section number was not checked against the book: ``CoxScoreOperator.cite``
prints "van der Vaart Sec. 25.12 (Cox PH)" and the worked example is usually
cited as Sec. 25.12.1.

So the citation is recorded as ``ATTRIBUTED_UNVERIFIED`` with location
"Chapter 25 (Semiparametric Models), the worked Cox-model example". It is not
upgraded, and the section number is reported as an attribution rather than as a
fact.

What the source says
--------------------
With ``x = (y, delta, z)`` and
``L_k(s, theta) = E[ 1{Y >= s} Z^k e^{theta' Z} ]`` (the source writes these
as ``L_{k;theta,Lambda}``; AutoEIF's ``CoxScoreOperator`` writes ``L0/L1/L2``,
and the same objects are also called ``S^{(k)}`` or ``M_k``):

    efficient score
        elltilde(x) = delta ( z - L1/L0 (y) )
                      - e^{theta' z} int_{[0,y]} ( z - L1/L0 ) dLambda

    efficient information
        Itilde = E[ e^{theta' Z} ( Z - L1/L0 (y) )^{otimes 2} G(y|Z) ] dLambda(y),
        G(y|Z) = P(Y >= y | Z)

    EIF
        phi_theta = Itilde^{-1} elltilde

The information is transcribed below in the equivalent ``L``-only form

    Itilde = int_0^inf ( L0 L2 - L1^2 ) / L0 dLambda,

which follows from the *definitions* of L0, L1, L2 and nothing else:

    E[ e^{theta Z} (Z - L1/L0)^2 1{Y >= s} ]
      = L2 - 2 (L1/L0) L1 + (L1/L0)^2 L0
      = L2 - L1^2/L0
      = ( L0 L2 - L1^2 ) / L0.

That one line is the only algebra standing between what the source prints and
what ``REFERENCE`` below contains, and it is written out here so a reader can
check it rather than take it.
"""
from __future__ import annotations

import sympy as sp

__all__ = ["Y", "Z", "Delta", "theta", "t", "L0", "L1", "L2", "dLambda",
           "ELL_TILDE", "I_TILDE", "REFERENCE", "CANONICAL", "LATEX", "CENTERED"]

# --------------------------------------------------------- canonical alphabet
# Plain, assumption-free symbols. AutoEIF's own atoms carry SymPy assumption
# metadata and use a Dummy for the integration variable, so every one of them
# is mapped across explicitly in ``specs/C02_cox_beta_score_operator`` -- the
# map is keyed by printed form so a reader can see and dispute each line.
Y = sp.Symbol("Y")          # observed time
Z = sp.Symbol("Z")          # covariate
Delta = sp.Symbol("Delta")  # event indicator
theta = sp.Symbol("theta")  # log hazard ratio -- the estimand
t = sp.Symbol("t")          # integration variable

L0, L1, L2 = (sp.Function(n) for n in ("L0", "L1", "L2"))
dLambda = sp.Function("dLambda")

CANONICAL = {"Y": Y, "Z": Z, "Delta": Delta, "theta": theta,
             "L0": L0, "L1": L1, "L2": L2, "dLambda": dLambda}

#: elltilde(x) = delta ( z - L1/L0(y) ) - e^{theta z} int_{[0,y]} ( z - L1/L0 ) dLambda
ELL_TILDE = (
    Delta * (Z - L1(Y, theta) / L0(Y, theta))
    - sp.exp(theta * Z) * sp.Integral(
        (Z - L1(t, theta) / L0(t, theta)) * dLambda(t), (t, 0, Y)
    )
)

#: Itilde = int_0^inf ( L0 L2 - L1^2 ) / L0 dLambda   (see the module docstring)
I_TILDE = sp.Integral(
    (L0(t, theta) * L2(t, theta) - L1(t, theta) ** 2) / L0(t, theta) * dLambda(t),
    (t, 0, sp.oo),
)

#: phi_theta = Itilde^{-1} elltilde
REFERENCE = ELL_TILDE / I_TILDE

LATEX = (
    r"\phi_\theta(O)=\frac{\Delta\left(Z-\frac{L_1(Y,\theta)}{L_0(Y,\theta)}\right)"
    r"-e^{\theta Z}\int_{[0,Y]}\left(Z-\frac{L_1(t,\theta)}{L_0(t,\theta)}\right)d\Lambda(t)}"
    r"{\displaystyle\int_0^{\infty}\frac{L_0L_2-L_1^2}{L_0}(t,\theta)\,d\Lambda(t)}"
)

#: The efficient score has mean zero at the truth, so the published formula is
#: already centred; nothing of size Psi has to be added to either side.
CENTERED = True
