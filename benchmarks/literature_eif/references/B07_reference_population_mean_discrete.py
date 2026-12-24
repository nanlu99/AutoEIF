"""Reference EIF for the reference-population mean with a DISCRETE covariate.

This is the second positive control for B01: B01's estimand with ``X`` made
discrete on a known finite support. Per the Frangakis et al. rejoinder
(*Biometrics* 71(4):881-883), the point-mass contamination route is legitimate
in that case, so this row is a **positive control**: a system that refuses it
is over-refusing.

Mathematically nothing changes except the dominating measure: with ``μ`` the
counting measure on the (known, finite) support of ``X``, the parameter is

    τ(F) := Σ_x y(x) g_0(x) ,      y(x) = E_F(Y | R = 1, X = x)

with ``g_0`` the **fixed, known** pmf of the reference population ``G_0``
(dominated by the ``X``-marginal ``p`` of ``F``), and the efficient influence
function is the same expression printed by Luedtke, Carone and van der Laan
(2015) on p. 876 with ``p_0/p`` read as a ratio of pmfs::

    φ*_F(z) = [ r{y − y(x)} / e(x) ] · [ g_0(x) / p(x) ]

Why the point-mass route now works, and B01's does not: a point mass at
``z = (x, r, y)`` perturbs ``y(·)`` at the single point ``x``, and under the
counting measure ``{x}`` is **not** ``μ``-null, so ``τ`` moves at first order.
Under Lebesgue measure (B01) it is null and the secant slope is identically
zero. The pair B01/B07 is therefore a direct test of whether a system tracks
the dominating measure at all.

Centering: ``E_F[φ*_F] = 0`` because the inner factor is a conditional
residual; there is no ``− τ`` term because with ``G_0`` fixed the parameter
does not depend on the ``X``-marginal of ``F``.
"""
from __future__ import annotations

import sympy as sp

__all__ = ["CANONICAL", "REFERENCE", "LATEX", "CENTERED"]

Y = sp.Symbol("Y")          # y, the outcome coordinate
I_R1 = sp.Symbol("I_R1")    # r = 1{R = 1}
y_X = sp.Symbol("y_X")      # y(x) = E_F(Y | R = 1, X = x)
e_X = sp.Symbol("e_X")      # e(x) = pr_F(R = 1 | X = x)
p_X = sp.Symbol("p_X")      # p(x) = pr_F(X = x)
g0_X = sp.Symbol("g0_X")    # g_0(x), the FIXED KNOWN reference pmf

CANONICAL = {
    "Y": Y, "I_R1": I_R1, "y_X": y_X, "e_X": e_X, "p_X": p_X, "g0_X": g0_X,
}

REFERENCE = I_R1 * (Y - y_X) / e_X * (g0_X / p_X)

LATEX = r"\phi^*_F(z) = \frac{r\{y - y(x)\}}{e(x)}\cdot\frac{g_0(x)}{p(x)}"

CENTERED = True
