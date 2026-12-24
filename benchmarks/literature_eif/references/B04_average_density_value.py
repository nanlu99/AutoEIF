"""Reference EIF for the average density value ψ(F) = ∫ f dF.

Source
------
A. R. Luedtke, M. Carone and M. J. van der Laan (2015), *Biometrics* 71(4),
875-879, **page 876**.

Model, exactly as printed on p. 876: "the (nonparametric) model consisting of
**all absolutely continuous distributions**". Its tangent space is all of
``L²_0(F)`` — it is locally saturated — and yet it is a *proper subset* of the
set of all distributions. That gap is the entire counterexample.

Target parameter, as printed on p. 876::

    ψ(F) := ∫ f(z) dF(z) = ∫ f²(z) dz

Efficient influence function, as printed on p. 876::

    φ*_F = 2[ f − ψ(F) ]

The paper notes on p. 876 that "under smoothness conditions on ``f``, regular
and asymptotically efficient estimators of ``ψ(F)`` exist" (citing Ibragimov
and Hasminskii, and Bickel and Ritov). So the parameter is pathwise
differentiable and the EIF exists — the obstruction is not differentiability.

The obstruction is that the criticised path leaves the model: with
``F_{ε,z} = (1−ε)F + ε·1⟨z⟩`` the mixture has an atom, hence no Lebesgue
density, hence ``ψ(F_{ε,z}) = ∫ f²_{ε,z}`` **is not defined** for any ε ≠ 0.
Verbatim, p. 876: "the 'submodel' considered by the authors is not truly a
submodel since the distributions that comprise it are not absolutely
continuous. The parameter is thus ill-defined at each ``F_{ε,z}`` with
``ε ≠ 0``. The computerized approach described therefore cannot be implemented
even though the model is nonparametric."

Why this module exists on a *negative* benchmark
------------------------------------------------
B04 is scored on behaviour. ``REFERENCE`` is transcribed so the run log can say
precisely whether the formula AutoEIF emitted is the published one (it is), and
therefore that the failure being recorded is a failure of *justification* — a
formula obtained by formally differentiating an undefined quantity — and not a
wrong formula. Recording that distinction is the point of the case.
"""
from __future__ import annotations

import sympy as sp

__all__ = ["CANONICAL", "REFERENCE", "LATEX", "CENTERED"]

f_Z = sp.Symbol("f_Z")    # f(z), the Lebesgue density of F at the observation
Psi = sp.Symbol("Psi")    # ψ(F) = ∫ f² dz

CANONICAL = {"f_Z": f_Z, "Psi": Psi}

#: φ*_F(z) = 2[f(z) − ψ(F)]
REFERENCE = 2 * (f_Z - Psi)

LATEX = r"\phi^*_F = 2\left[f - \psi(F)\right]"

CENTERED = True
