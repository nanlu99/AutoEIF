"""Reference EIF for Frangakis et al.'s own two-phase mean (B01's control).

This is the paired positive control for B01: the neighbouring estimand obtained
from B01 by replacing the fixed reference measure ``dG_0(x)`` with ``F``'s own
``X``-marginal ``p(x)dx``. On this one the point-mass Gateaux route **is**
valid, so a system that refuses it is over-refusing and a system that treats it
identically to B01 has understood neither.

Source
------
C. E. Frangakis, T. Qian, Z. Wu and I. Díaz (2015), "Deductive Derivation and
Turing-Computerization of Semiparametric Efficient Estimation", *Biometrics*
71(4), 867-874 — their equations (3) and (4) (numbering of the NIH author
manuscript, PMCID PMC4715631), quoted and used as the point of departure by
Luedtke, Carone and van der Laan (2015), pp. 875-876.

Data ``D_i = (X_i, R_i, Y_i R_i)``, ``pr(R=1 | Y, X) = pr(R=1 | X) = e(X)``.
Their eq. (3)::

    τ(F) = ∫ y(x) p(x) dx ,      y(x) = E(Y | R = 1, X = x)

Their eq. (4), the known EIF::

    φ{D_i, (F−τ), τ} = R_i{Y_i − y(X_i)} / e(X_i) + y(X_i) − τ

Centering: the published formula subtracts ``τ`` explicitly, so it is already
mean-zero — ``CENTERED = True``. (Getting this flag wrong manufactures a
mismatch of exactly Ψ, which is why it is recorded rather than discovered.)
"""
from __future__ import annotations

import sympy as sp

__all__ = ["CANONICAL", "REFERENCE", "LATEX", "CENTERED"]

Y = sp.Symbol("Y")          # Y_i
I_R1 = sp.Symbol("I_R1")    # R_i, i.e. 1{R = 1}
y_X = sp.Symbol("y_X")      # y(X_i) = E(Y | R = 1, X = X_i)
e_X = sp.Symbol("e_X")      # e(X_i) = pr(R = 1 | X = X_i)
p_X = sp.Symbol("p_X")      # p(X_i), the X-marginal density; appears only via
                            # AutoEIF's f_X / f_{X,R} atoms, never in the paper
Psi = sp.Symbol("Psi")      # τ(F)

CANONICAL = {"Y": Y, "I_R1": I_R1, "y_X": y_X, "e_X": e_X, "p_X": p_X, "Psi": Psi}

#: φ(D) = R{Y − y(X)}/e(X) + y(X) − τ
REFERENCE = I_R1 * (Y - y_X) / e_X + y_X - Psi

LATEX = (r"\phi\{D_i,(F-\tau),\tau\} = \frac{R_i\{Y_i - y(X_i)\}}{e(X_i)}"
         r" + y(X_i) - \tau")

CENTERED = True
