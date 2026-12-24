"""Shared pieces of the univariate classical cases (O = Y)."""
from __future__ import annotations

from ._common import law_family

Y_SUPPORT = [0, 1, 2, 3]


def uni_laws():
    return law_family(["Y"], {"Y": Y_SUPPORT}, [101, 102, 103])


def moment(L, k):
    return L.E(lambda o: float(o["Y"]) ** k)
