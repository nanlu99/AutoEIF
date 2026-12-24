"""Shared finite-law machinery for the off-policy-evaluation cases F01-F05."""
from __future__ import annotations

import itertools
import random
from typing import Dict, List, Sequence, Tuple

from ..finite_law import FiniteLaw


def pie(a: int, s: int, t: int = 0) -> float:
    """The known evaluation policy pi^e_t(a|s) (Markov, binary actions)."""
    p1 = [0.7, 0.25, 0.6][t % 3] if s == 1 else [0.35, 0.8, 0.45][t % 3]
    return p1 if a == 1 else 1.0 - p1


def factorized_law(spec: Sequence[Tuple[str, Sequence[str], Sequence]], seed: int) -> FiniteLaw:
    """Joint law prod_v P(v | parents(v)) with random strictly positive tables."""
    rng = random.Random(seed)
    tables: Dict[str, Dict[Tuple, Dict]] = {}
    for var, parents, sup in spec:
        tab = {}
        psup = [dict((p, s) for p, s in zip([x[0] for x in spec], [x[2] for x in spec]))[p] for p in parents]
        for key in itertools.product(*psup):
            w = [rng.uniform(1.0, 3.0) for _ in sup]
            tot = sum(w)
            tab[key] = {v: wi / tot for v, wi in zip(sup, w)}
        tables[var] = tab
    coords = [x[0] for x in spec]
    pmf = {}
    for pt in itertools.product(*[x[2] for x in spec]):
        o = dict(zip(coords, pt))
        p = 1.0
        for var, parents, _ in spec:
            p *= tables[var][tuple(o[q] for q in parents)][o[var]]
        pmf[pt] = p
    return FiniteLaw(coords, pmf)


def cond_prob(L: FiniteLaw, var: str, val, **given) -> float:
    return L.cond_E(lambda o: 1.0 if o[var] == val else 0.0, **given)


def markov_factors(names: List[Tuple[str, List[str]]]):
    return [([v], ps) for v, ps in names]
