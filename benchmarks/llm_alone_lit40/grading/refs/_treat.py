"""Finite laws for point-treatment cases: O = (Z, X, Y), X in {0,1} (A11, A12, A13)."""
from __future__ import annotations

from ._common import law_family


def treat_laws(seeds=(401, 402, 403), cov="Z", trt="X"):
    return law_family([cov, trt, "Y"], {cov: [0, 1, 2], trt: [0, 1], "Y": [0, 1, 2]}, list(seeds))


def m_a(L, z, a, cov="Z", trt="X"):
    return L.cond_E(lambda o: o["Y"], **{cov: z, trt: a})


def pi_a(L, z, a, cov="Z", trt="X"):
    return L.cond_E(lambda o: 1.0 if o[trt] == a else 0.0, **{cov: z})


def arm_mean(L, a, cov="Z", trt="X"):
    return sum(L.prob(**{cov: z}) * m_a(L, z, a, cov, trt) for z in L.values(cov))
