"""Shared finite-law machinery for the missing-outcome cases (A10, B01-B03, B07).

Observation O = (X, R, RY): X a covariate on a finite support, R in {0,1}, the
outcome observed only when R = 1 (coded Y = 0 when R = 0).
"""
from __future__ import annotations

from ._common import law_family

X_SUPPORT = [0, 1, 2]
Y_SUPPORT = [0, 1, 2]


def mar_laws(xname: str = "X", seeds=(301, 302, 303)):
    return law_family([xname, "R", "Y"], {xname: X_SUPPORT, "R": [0, 1], "Y": Y_SUPPORT}, list(seeds),
                      exclude=lambda o: o["R"] == 0 and o["Y"] != 0)


def y_reg(L, x, xname="X"):
    """E[Y | R = 1, X = x]."""
    return L.cond_E(lambda o: o["Y"], R=1, **{xname: x})


def e_prop(L, x, xname="X"):
    """P(R = 1 | X = x)."""
    return L.cond_E(lambda o: o["R"], **{xname: x})


def p_x(L, x, xname="X"):
    return L.prob(**{xname: x})


def mar_mean(L, xname="X"):
    return sum(p_x(L, x, xname) * y_reg(L, x, xname) for x in L.values(xname))
