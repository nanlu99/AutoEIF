"""Reference EIF for Frangakis et al. eq. (4), in the typed surface's notation.

Same published formula as :mod:`..references.B02_frangakis_mar_mean`; a
separate module only because the typed ``mar_mean`` spec names the covariate
``Z`` and prints its nuisances ``mu1`` and ``pi``, and the corpus rule is that
a notation identification must be visible rather than inferred.

Source
------
C. E. Frangakis, T. Qian, Z. Wu and I. Díaz (2015), *Biometrics* 71(4),
867-874, eq. (4) (NIH author manuscript numbering, PMCID PMC4715631)::

    φ(D) = R{Y − y(X)}/e(X) + y(X) − τ

with ``y(x) = E(Y | R = 1, X = x)`` and ``e(x) = pr(R = 1 | X = x)``. Written
here with ``Z`` for the covariate, ``mu1(Z) = E(Y | R = 1, Z)`` for ``y`` and
``pi(Z) = P(R = 1 | Z)`` for ``e``.
"""
from __future__ import annotations

import sympy as sp

__all__ = ["CANONICAL", "REFERENCE", "LATEX", "CENTERED"]

Y = sp.Symbol("Y")          # Y
I_R1 = sp.Symbol("I_R1")    # R = 1{R = 1}
mu1_Z = sp.Symbol("mu1_Z")  # y(Z) = E(Y | R = 1, Z)
pi_Z = sp.Symbol("pi_Z")    # e(Z) = P(R = 1 | Z)
Psi = sp.Symbol("Psi")      # τ(F)

CANONICAL = {"Y": Y, "I_R1": I_R1, "mu1_Z": mu1_Z, "pi_Z": pi_Z, "Psi": Psi}

REFERENCE = I_R1 * (Y - mu1_Z) / pi_Z + mu1_Z - Psi

LATEX = (r"\phi(D) = \frac{R\{Y - \mu_1(Z)\}}{\pi(Z)} + \mu_1(Z) - \tau")

CENTERED = True
