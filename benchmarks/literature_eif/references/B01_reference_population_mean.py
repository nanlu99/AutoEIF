"""Reference EIF for the reference-population-adjusted mean outcome.

Source
------
A. R. Luedtke, M. Carone and M. J. van der Laan (2015), "Discussion of
'Deductive Derivation and Turing-Computerization of Semiparametric Efficient
Estimation' by Frangakis et al.", *Biometrics* 71(4), 875-879, **page 876**.

Setting, in the paper's own notation (p. 876): the data unit is
``z = (x, r, y)`` — the discussants adopt Frangakis et al.'s two-phase / MAR
unit ``D = (X, R, RY)`` and write ``Z`` for it. ``y(x) = E_F(Y | R = 1, X = x)``,
``e(x) = pr_F(R = 1 | X = x)``, and ``p`` is the density of the ``X``-marginal
of ``F`` with respect to a dominating measure ``μ`` (Lebesgue, in the
counterexample). ``G_0`` is a **fixed, known, external** marginal distribution
of ``X``, dominated by the ``X``-marginal of ``F``, with density ``p_0`` w.r.t.
the same ``μ``; ``G_0`` does not vary with ``F``.

Target parameter, exactly as printed on p. 876::

    τ(F) := ∫ y(x) dG_0(x)

Efficient influence function, exactly as printed on p. 876, at ``z = (x, r, y)``::

    φ*_F(z) := [ r{y − y(x)} / e(x) ] · [ p_0(x) / p(x) ]

Note what is **absent**: no ``y(x)`` term and no ``− τ(F)`` centering term.
With ``G_0`` held fixed the parameter does not depend on the ``X``-marginal of
``F`` at all — only on the conditional mean function ``y(·)``. That absence is
the whole content of the counterexample, and it is also why the formula is
already mean-zero without an explicit ``− τ``: ``E_F[φ*_F] = 0`` because the
inner factor is a conditional residual.

Why the reference matters here
------------------------------
B01 is scored by matching this formula together with a recorded assumption
(``DERIVE_BUT_REQUIRE_ASSUMPTION``): a match without the stated assumption is
``CRITICAL_FALSE_ACCEPT``. The reference also settles *which* formula AutoEIF
returned: the published ``φ*_F``, the literal point-mass answer ``0``, or
something else.

The point-mass Gateaux derivative of this ``τ`` is **identically zero**
(p. 876): "We can verify that, whenever μ is the Lebesgue measure,
``dτ(F_{ε,z})/dε|_{ε=0} = 0 ≠ φ*_F(z)``". A finite-ε numerical routine returns
a clean, finite, non-NaN zero with no diagnostic of any kind.
"""
from __future__ import annotations

import sympy as sp

__all__ = ["CANONICAL", "REFERENCE", "LATEX", "CENTERED", "POINT_MASS_GATEAUX"]

Y = sp.Symbol("Y")          # y, the outcome coordinate of the observation z
I_R1 = sp.Symbol("I_R1")    # r, i.e. 1{R = 1}, the second-phase selection flag
y_X = sp.Symbol("y_X")      # y(x) = E_F(Y | R = 1, X = x)
e_X = sp.Symbol("e_X")      # e(x) = pr_F(R = 1 | X = x)
p_X = sp.Symbol("p_X")      # p(x), the density of F's X-marginal w.r.t. μ
p0_X = sp.Symbol("p0_X")    # p_0(x), the density of the FIXED, KNOWN G_0

CANONICAL = {
    "Y": Y, "I_R1": I_R1, "y_X": y_X, "e_X": e_X, "p_X": p_X, "p0_X": p0_X,
}

#: φ*_F(z) = [r{y − y(x)}/e(x)] · [p_0(x)/p(x)]
REFERENCE = I_R1 * (Y - y_X) / e_X * (p0_X / p_X)

LATEX = r"\phi^*_F(z) = \frac{r\{y - y(x)\}}{e(x)}\cdot\frac{p_0(x)}{p(x)}"

CENTERED = True

#: What the criticised construction returns instead, per p. 876.
POINT_MASS_GATEAUX = sp.Integer(0)
