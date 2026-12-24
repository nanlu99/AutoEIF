"""Shared pieces of the incremental-propensity-score cases D01-D03 (Kennedy 2019)."""
from __future__ import annotations

import sympy as sp

from ._common import law_family

DELTA = 2.0


def q1(pi, delta):
    """Shifted propensity q = delta pi / (delta pi + 1 - pi)."""
    return delta * pi / (delta * pi + 1 - pi)


def single_laws(seeds=(701, 702, 703)):
    return law_family(["X", "A", "Y"], {"X": [0, 1, 2], "A": [0, 1], "Y": [0, 1, 2]}, list(seeds))


def single_parts(L, x):
    pi = L.cond_E(lambda o: o["A"], X=x)
    mu1 = L.cond_E(lambda o: o["Y"], X=x, A=1)
    mu0 = L.cond_E(lambda o: o["Y"], X=x, A=0)
    return pi, mu1, mu0


def single_psi(L, delta):
    tot = 0.0
    for x in L.values("X"):
        pi, mu1, mu0 = single_parts(L, x)
        tot += L.prob(X=x) * (delta * pi * mu1 + (1 - pi) * mu0) / (delta * pi + 1 - pi)
    return tot


def single_symbolic(Y, A, pi, mu1, mu0, delta, psi):
    """Corollary 2 (centred) and its two summands, in at-observation atoms."""
    D = delta * pi + 1 - pi
    phi1 = A / pi * (Y - mu1) + mu1
    phi0 = (1 - A) / (1 - pi) * (Y - mu0) + mu0
    weighted = (delta * pi * phi1 + (1 - pi) * phi0) / D
    pi_term = delta * (mu1 - mu0) * (A - pi) / D**2
    return weighted, pi_term, weighted + pi_term - psi, D
