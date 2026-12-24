"""Reference influence functions for the classical calibration family.

These are not the scientific contribution of the corpus. They exist so that a
failure in families B-F is *interpretable*: if the mean and the variance do not
come out clean, nothing downstream should be believed.

Sources and honesty about them
------------------------------
Every entry carries a location precise enough to audit. Where the source is a
print-only textbook that could not be read directly, the manifest marks the
citation ``ATTRIBUTED_UNVERIFIED`` — the location is known from the literature,
but the page itself was not read. That flag is never silently upgraded, and the
report prints it next to every formula.

The general fact most of this family rests on is standard: for a linear
functional Ψ(P) = ∫ h dP on a locally nonparametric model, the efficient
influence function is the centred integrand h(O) − Ψ(P); and a smooth function
of such functionals inherits its influence function by the delta method. Both
statements are in van der Vaart (1998), Ch. 25.

Conventions
-----------
All formulas here are **centred** (mean zero). Where a source states an
uncentred influence *curve* instead, the manifest's ``centered: false`` flag
records that and the harness adds Ψ back, rather than the transcription quietly
choosing a convention.
"""
from __future__ import annotations

import sympy as sp

__all__ = [
    "Y", "Z", "X", "R", "E_Y", "E_Y2", "E_Y3", "E_Z", "E_YZ", "Psi",
    "CONSTANT", "MEAN", "SECOND_MOMENT", "THIRD_MOMENT", "VARIANCE",
    "COVARIANCE", "RATIO_OF_MEANS", "CDF_AT", "QUANTILE", "MAR_MEAN",
    "POTENTIAL_OUTCOME_MEAN", "ATE", "mu_XA", "mu_X", "FACTORIZED_KNOWN_PROPENSITY",
]

# ---------------------------------------------------------------- alphabet
# The observation coordinates, as seen at the point-mass observation.
Y = sp.Symbol("Y")
Z = sp.Symbol("Z")
X = sp.Symbol("X")
R = sp.Symbol("R")

# Population quantities. Named rather than written as E[...] so that the
# comparison alphabet is finite and an unmapped atom is unmistakable.
E_Y = sp.Symbol("E_Y")        # E_P[Y]
E_Y2 = sp.Symbol("E_Y2")      # E_P[Y^2]
E_Y3 = sp.Symbol("E_Y3")      # E_P[Y^3]
E_Z = sp.Symbol("E_Z")        # E_P[Z]
E_YZ = sp.Symbol("E_YZ")      # E_P[YZ]
Psi = sp.Symbol("Psi")        # the estimand's own value, where it appears

# Nuisances for the causal/missing-data members.
pi_Z = sp.Function("pi_Z")    # P(R=1 | Z) or P(X=1 | Z)
mu_Z = sp.Function("mu_Z")    # E[Y | R=1, Z] or E[Y | X=1, Z]
IND_R1 = sp.Symbol("IND_R1")  # 1{R = 1}
IND_X1 = sp.Symbol("IND_X1")  # 1{X = 1}
IND_X0 = sp.Symbol("IND_X0")  # 1{X = 0}
m1 = sp.Symbol("m1")          # E[Y | X=1, Z]
m0 = sp.Symbol("m0")          # E[Y | X=0, Z]
pi1 = sp.Symbol("pi1")        # P(X=1 | Z)
pi0 = sp.Symbol("pi0")        # P(X=0 | Z)
psi_1 = sp.Symbol("psi_1")
psi_0 = sp.Symbol("psi_0")
pi_ = sp.Symbol("pi_")        # P(R=1 | Z)
mu1 = sp.Symbol("mu1")        # E[Y | R=1, Z]
psi_plug = sp.Symbol("psi_plug")
mu_XA = sp.Symbol("mu_XA")    # E[Y | X, A]
mu_X = sp.Symbol("mu_X")      # E[Y | X]

IND_Yle = sp.Symbol("IND_Yle")   # 1{Y <= y0}
F_at = sp.Symbol("F_at")         # F(y0)
f_at_q = sp.Symbol("f_at_q")     # density at the quantile
tau = sp.Symbol("tau")           # the quantile level

# ------------------------------------------------------------- formulas

#: Ψ(P) = c. A constant functional does not vary with P, so its derivative —
#: and hence its influence function — is identically zero. Included because a
#: system that returns anything else here has a defect visible nowhere else.
CONSTANT = sp.Integer(0)

#: Ψ(P) = E_P[Y].
MEAN = Y - E_Y

#: Ψ(P) = E_P[Y^2]. Linear in P, so the same centred-integrand rule applies.
SECOND_MOMENT = Y**2 - E_Y2

#: Ψ(P) = E_P[Y^3].
THIRD_MOMENT = Y**3 - E_Y3

#: Ψ(P) = Var_P(Y). The textbook form is (Y − E[Y])² − Var(Y); written here in
#: terms of raw moments so the comparison alphabet stays finite.
VARIANCE = (Y - E_Y) ** 2 - (E_Y2 - E_Y**2)

#: Ψ(P) = Cov_P(Y, Z).
COVARIANCE = (Y - E_Y) * (Z - E_Z) - (E_YZ - E_Y * E_Z)

#: Ψ(P) = E_P[Y] / E_P[Z]. Delta method on the pair of means; needs E[Z] ≠ 0,
#: which is a condition on the LAW, not on the model — the harness's negative
#: sibling case exercises what happens when it fails.
RATIO_OF_MEANS = (Y - (E_Y / E_Z) * Z) / E_Z

#: Ψ(P) = P(Y ≤ y0) = F(y0). Linear in P; the integrand is the indicator.
CDF_AT = IND_Yle - F_at

#: Ψ(P) = F^{-1}(τ). NOT linear; the influence function carries 1/f(q) and
#: therefore exists only when the density at the quantile is positive and
#: continuous there. That proviso is the whole point of the quantile pair in
#: this family.
QUANTILE = -(IND_Yle - tau) / f_at_q

#: MAR / AIPW. O = (Z, R, RY), Ψ = E_Z[E[Y | R=1, Z]].
MAR_MEAN = IND_R1 / pi_ * (Y - mu1) + mu1 - psi_plug

#: Ψ_1 = E_Z[E[Y | X=1, Z]] under no-unmeasured-confounding and positivity.
POTENTIAL_OUTCOME_MEAN = IND_X1 / pi1 * (Y - m1) + m1 - psi_1

#: ATE as the contrast of the two arms. Note it carries TWO centring scalars,
#: one per arm: they are different numbers and collapsing them would be wrong.
ATE = (IND_X1 / pi1 * (Y - m1) + m1 - psi_1) - (IND_X0 / pi0 * (Y - m0) + m0 - psi_0)

#: Ψ(P) = E_P[Y] in the factorised model whose block p(A | X) is KNOWN, so the
#: tangent space is T = T_X (+) T_{Y|X,A}, a proper subspace of L^2_0(P). The
#: efficient influence function is the projection onto T of any gradient, in
#: particular of the nonparametric gradient Y - E[Y]:
#:   phi*(O) = (Y - E[Y | X, A]) + (E[Y | X] - E[Y]),
#: the sum of the T_{Y|X,A} and T_X components. The nonparametric gradient
#: Y - E[Y] is NOT in T (it has the nonzero component E[Y | X, A] - E[Y | X] in
#: the removed A-block), so it is not efficient for this model.
FACTORIZED_KNOWN_PROPENSITY = (Y - mu_XA) + (mu_X - E_Y)
