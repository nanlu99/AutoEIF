"""Finite-table targets with independent rational oracles (40 registered cases).

Targets, directional derivatives and Gram representers are computed by direct
rational cell sums, not by an interpreter of the public AST. The oracle-only
tests import no AutoEIF implementation.
"""
from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass
from fractions import Fraction as F

import pytest
from _gate_access import checked_derivative_ir
from test_scalar_oracle_cases import (
    CENTER_ATOL,
    CONVERGENCE_ATOL,
    PAIR_RTOL,
    STEPS,
    CellLaw,
    avg,
    c,
    ce,
    coord,
    op,
    parameter,
    power,
    ref,
    root,
)

FAMILIES = tuple("ABCDEFGH")
POSITIVE_IDS = tuple(f"T{family}{i}" for family in FAMILIES for i in range(1, 5))
BOUNDARY_IDS = ("V_denominator", "V_nested", "V_degree", "V_fixed_conditional",
                "I_zero_divisor", "I_overlap", "I_zero_jacobian", "I_ambiguous")
CASE_IDS = POSITIVE_IDS + BOUNDARY_IDS
POINTS = tuple((F(x), F(y)) for x in (0, 2) for y in (1, 3, 5))
WEIGHTS = ((2, 5, 4, 7, 3, 9), (9, 2, 6, 3, 8, 5), (4, 9, 3, 5, 7, 2))
Q = {F(0): F(2, 5), F(2): F(3, 5)}
R = {F(1): F(1, 2), F(3): F(1, 3), F(5): F(1, 6)}
KERNELS = (((F(1, 2), F(1, 3), F(1, 6)), (F(1, 6), F(1, 2), F(1, 3))),
           ((F(1, 5), F(2, 5), F(2, 5)), (F(3, 5), F(1, 10), F(3, 10))),
           ((F(1, 4), F(1, 4), F(1, 2)), (F(1, 3), F(1, 2), F(1, 6))))
DIRECTIONS = tuple(tuple(F(int(j == i) - int(j == 5)) for j in range(6)) for i in range(5))
TRANSFORM_SOURCE = dict(zip(FAMILIES, (2, 2, 3, 1, 2, 2, 2, 2)))
PRECISION_POLICY = {"base_steps": [str(h) for h in STEPS], "absolute_levels": list(range(9)),
                    "step_rule": "base_steps / 2**level; first passing level wins",
                    "contraction": "fine+interval_uncertainty <= (2/5)*coarse+CONVERGENCE_ATOL",
                    "allowance": "<= PAIR_RTOL*(1+abs(Richardson))/10",
                    "gram": "all four directions at the same absolute level; propagate RHS allowances",
                    "refine_only": "finite-difference contraction/precision or Gram vector uncertainty",
                    "exhaustion": "unresolved precision skips the case; no invalid-domain/error retries"}
REASONS = {
    "V_denominator": ("parameter-dependent denominator",),
    "V_nested": ("nested roots inside root equations",),
    "V_degree": ("degree limit",),
    "V_fixed_conditional": ("conditional expectation law must be p",),
    "I_zero_divisor": ("zero", "undefined", "denominator", "division"),
    "I_overlap": ("overlap", "conditioning", "cell", "mass", "support"),
    "I_zero_jacobian": ("jacobian", "simple", "singular", "repeated", "multiplicity"),
    "I_ambiguous": ("unique", "multiple", "ambiguous", "interior roots"),
}


class OracleUncertain(Exception):
    """An unresolved numerical oracle, never evidence of a candidate error."""


@dataclass(frozen=True)
class Interval:
    """Rational enclosure, including candidate root-parameter uncertainty."""

    lo: F
    hi: F

    def __post_init__(self):
        assert self.lo <= self.hi

    def __add__(self, other):
        other = enclosure(other)
        return Interval(self.lo + other.lo, self.hi + other.hi)

    __radd__ = __add__

    def __neg__(self):
        return Interval(-self.hi, -self.lo)

    def __sub__(self, other):
        return self + -enclosure(other)

    def __rsub__(self, other):
        return enclosure(other) + -self

    def __mul__(self, other):
        other = enclosure(other)
        corners = (self.lo * other.lo, self.lo * other.hi,
                   self.hi * other.lo, self.hi * other.hi)
        return Interval(min(corners), max(corners))

    __rmul__ = __mul__

    def __truediv__(self, other):
        other = enclosure(other)
        if other.lo <= 0 <= other.hi:
            raise OracleUncertain("division enclosure contains zero")
        return self * Interval(1 / other.hi, 1 / other.lo)

    def __rtruediv__(self, other):
        return enclosure(other) / self

    def __pow__(self, exponent):
        if exponent < 0:
            return 1 / self ** -exponent
        if exponent == 0:
            return enclosure(F(1))
        if exponent % 2:
            return Interval(self.lo ** exponent, self.hi ** exponent)
        low = 0 if self.lo <= 0 <= self.hi else min(self.lo ** exponent, self.hi ** exponent)
        return Interval(F(low), max(self.lo ** exponent, self.hi ** exponent))

    @property
    def mid(self):
        return (self.lo + self.hi) / 2

    @property
    def radius(self):
        return (self.hi - self.lo) / 2


def enclosure(value):
    return value if isinstance(value, Interval) else Interval(F(value), F(value))


def _sum(values):
    return sum(values, F(0))


def _which(case_id):
    family, index = case_id[1], int(case_id[2])
    return family, TRANSFORM_SOURCE[family] if index == 4 else index


def _names(case_id):
    return ("U", "V") if case_id in {"TC4", "TF4"} else ("X", "Y")


def _push(case_id, point):
    x, y = point
    if case_id in {"TA4", "TG4"}:
        y = 2 * y + 1
    if case_id == "TD4":
        x = 3 * x - 1
    return (y, x) if case_id in {"TB4", "TH4"} else (x, y)


def frozen_laws(case_id):
    xn, yn = _names(case_id)
    coords = (yn, xn) if case_id in {"TB4", "TH4"} else (xn, yn)
    weights = tuple(tuple(Q[x] * kernel[int(x / 2)][j]
                          for x in Q for j in range(3)) for kernel in KERNELS)
    if not case_id.startswith("TF"):
        weights = tuple(tuple(F(w, sum(row)) for w in row) for row in WEIGHTS)
    if case_id == "I_zero_jacobian":
        weights = (tuple(Q[x] * p for x in Q for p in (F(1, 4), F(1, 2), F(1, 4))),)
    return tuple(CellLaw(coords, tuple(_push(case_id, point) for point in POINTS), row,
                         f"{case_id}-law-{i}") for i, row in enumerate(weights))


def _cells(case_id, law):
    xn, yn = _names(case_id)
    cells = []
    for point, p in zip(law.support, law.probs):
        x, y = point[law.coords.index(xn)], point[law.coords.index(yn)]
        if case_id in {"TA4", "TG4"}:
            y = (y - 1) / 2
        if case_id == "TD4":
            x = (x + 1) / 3
        cells.append((x, y, p))
    return cells


def frozen_input(case_id):
    """Test-only finite public syntax; identifiers never enter production dispatch."""
    assert case_id in CASE_IDS
    x, y = coord("X"), coord("Y")
    add = lambda *a: op("add", *a)
    sub = lambda a, b: op("sub", a, b)
    mul = lambda *a: op("mul", *a)
    div = lambda a, b: op("div", a, b)
    mx = lambda a: avg(a, "X")
    my = lambda a: avg(a, "Y")
    joint = lambda a: avg(a, "X", "Y")
    qx = lambda a: avg(a, "X", law="Q")
    ry = lambda a: avg(a, "Y", law="R")
    m, u, v, r, mu = (ref(n) for n in ("m", "u", "v", "r", "mu"))
    definitions = {"m": ce(y, "X"), "u": ce(power(y), "X"),
                   "v": sub(u, power(m)), "r": ce(x, "Y"), "mu": my(y),
                   "a": mx(div(v, add(c(1), m))),
                   "b": qx(div(m, add(c(1), u))),
                   "cvalue": div(mx(v), add(c(1), my(power(y))))}
    residual = sub(y, m)
    if case_id in POSITIVE_IDS:
        family, i = _which(case_id)
        targets = {
            "A": (ref("a"), mx(div(power(v), add(c(1), u))),
                  mx(div(power(sub(m, mu)), add(c(1), v)))),
            "B": (joint(mul(sub(m, y), sub(r, x))),
                  mx(my(mul(sub(m, y), sub(r, x)))),
                  joint(div(mul(add(c(1), m), add(c(1), r)), add(c(1), power(y), power(x))))),
            "C": (ref("b"), add(qx(div(power(sub(m, mu)), add(c(1), v))),
                                      div(c(1), add(c(1), my(power(r))))),
                  div(ry(div(power(add(c(1), r)), add(c(1), y))), add(c(1), qx(v)))),
            "D": (joint(mul(power(residual), my(power(residual)))),
                  div(mx(power(my(power(residual, 3)))), add(c(1), my(power(y)))),
                  add(joint(mul(y, my(y))), div(qx(v), add(c(1), ry(power(r)))))),
            "E": (div(power(joint(mul(sub(x, mx(x)), power(residual)))), add(c(1), mx(power(v)))),
                  div(joint(power(sub(power(residual), v))), add(c(1), power(mx(v)))),
                  sub(joint(power(residual, 3)), mx(mul(v, sub(m, mu))))),
            "F": (add(mx(x), mx(div(m, add(c(1), u)))),
                  add(mx(x), ref("a")),
                  add(mx(x), mx(div(power(v), power(add(c(1), u)))))),
        }
        if family in targets:
            body = targets[family][i - 1]
        else:
            theta = parameter("theta")
            if family == "G":
                coefficient = add(c(1), my(power(y))) if i == 3 else c(1)
                rhs = ref(("a", "b", "cvalue")[i - 1])
                equation = sub(add(mul(coefficient, theta), power(theta, 3)), rhs)
                definitions["selected"] = root("theta", equation, -1, 2)
                t = ref("selected")
                body = (div(t, add(c(1), mu)), add(power(t), ref("b")),
                        div(add(t, mx(x)), add(c(1), ref("b"))))[i - 1]
            else:
                h = (add(c(1), mx(v)), add(c(1), mx(my(power(residual)))),
                     add(c(1), div(qx(power(sub(m, mu))), add(c(1), my(power(y))))))[i - 1]
                definitions["selected"] = root("theta", sub(power(theta), h), 0, 6)
                t = ref("selected")
                body = (sub(t, qx(m)), div(t, add(c(1), mu)),
                        div(power(t, 3), add(c(1), ry(power(r)))))[i - 1]
        if case_id == "TE4":
            definitions.update(residual=residual, loss=power(ref("residual")),
                               calibrated=sub(ref("loss"), v))
            body = div(joint(power(ref("calibrated"))), add(c(1), power(mx(v))))
    elif case_id == "V_denominator":
        theta = parameter("theta")
        body = root("theta", sub(div(theta, add(c(1), theta)),
                                 div(mu, add(c(2), mul(c(2), mu)))), 0, 1)
    elif case_id == "V_nested":
        definitions["inner"] = root("alpha", sub(add(parameter("alpha"), power(parameter("alpha"), 3)),
                                                  ref("a")), -1, 2)
        body = root("beta", sub(power(parameter("beta")), add(c(1), power(ref("inner")))), 0, 6)
    elif case_id == "V_degree":
        theta = parameter("theta")
        body = root("theta", sub(add(theta, mul(power(theta, 8), theta)), ref("a")), -1, 2)
    elif case_id == "V_fixed_conditional":
        fixed_ce = {"op": "conditional_expectation", "body": y, "given": ["X"], "law": "QJ"}
        body = add(mx(power(fixed_ce)), div(mu, add(c(1), my(power(y)))))
    elif case_id == "I_zero_divisor":
        body = div(sub(mu, mu), sub(mu, mu))
    elif case_id == "I_overlap":
        body = ref("b")
    elif case_id == "I_zero_jacobian":
        body = root("theta", sub(power(parameter("theta"), 3), sub(mu, c(3))), -2, 2)
    else:
        body = root("theta", sub(power(parameter("theta")), add(c(1), mx(v))), -6, 6)

    def walk(node):
        yield node
        for value in node.values():
            if isinstance(value, dict):
                yield from walk(value)
            elif isinstance(value, list):
                for child in value:
                    if isinstance(child, dict):
                        yield from walk(child)

    needed = {n["name"] for n in walk(body) if n["op"] == "ref"}
    while True:
        expanded = needed | {n["name"] for name in needed for n in walk(definitions[name]) if n["op"] == "ref"}
        if expanded == needed:
            break
        needed = expanded
    definitions = {name: value for name, value in definitions.items() if name in needed}
    law_names = {n.get("law") for source in (body, *definitions.values()) for n in walk(source)} - {None, "P"}
    laws = {"Q": {"kind": "fixed_finite", "coordinates": ["X"],
                  "support": [[str(x)] for x in Q], "weights": [str(p) for p in Q.values()]},
            "R": {"kind": "fixed_finite", "coordinates": ["Y"],
                  "support": [[str(y)] for y in R], "weights": [str(p) for p in R.values()]},
            "QJ": {"kind": "fixed_finite", "coordinates": ["X", "Y"],
                   "support": [[str(x), str(y)] for x, y in POINTS],
                   "weights": [str(Q[x] * KERNELS[0][int(x / 2)][j]) for x in Q for j in range(3)]}}
    if case_id == "I_overlap":
        laws["Q"]["support"] = [["0"], ["3"]]
    laws = {name: value for name, value in laws.items() if name in law_names}
    xn, yn = _names(case_id)
    name_map = {"X": xn, "Y": yn}
    if case_id in {"TC4", "TF4"}:
        name_map.update({name: "d_" + name for name in definitions})
    if case_id == "TC4":
        name_map.update(Q="Design", R="Calibration")

    def transform(node):
        if node["op"] == "coord":
            leaf = coord(name_map[node["name"]])
            if node["name"] == "Y" and case_id in {"TA4", "TG4"}:
                return div(sub(leaf, c(1)), c(2))
            if node["name"] == "X" and case_id == "TD4":
                return div(add(leaf, c(1)), c(3))
            return leaf
        out = {}
        for key, value in node.items():
            if isinstance(value, dict):
                value = transform(value)
            elif isinstance(value, list):
                value = [transform(vv) if isinstance(vv, dict) else name_map.get(vv, vv) for vv in value]
            elif key in {"name", "law"}:
                value = name_map.get(value, value)
            out[key] = value
        return out

    transformed_laws = {}
    for name, law in laws.items():
        law = copy.deepcopy(law)
        if case_id == "TD4" and law["coordinates"] == ["X"]:
            law["support"] = [[str(3 * F(row[0]) - 1)] for row in law["support"]]
        law["coordinates"] = [name_map[n] for n in law["coordinates"]]
        transformed_laws[name_map.get(name, name)] = law
    program = {"version": 1, "definitions": {name_map.get(n, n): transform(vv) for n, vv in definitions.items()},
               "body": transform(body)}
    if transformed_laws:
        program["laws"] = transformed_laws
    model = {"kind": "factorized" if case_id.startswith("TF") else "nonparametric",
             "observation": [yn, xn] if case_id in {"TB4", "TH4"} else [xn, yn],
             "structured_assumptions": [{"kind": "iid"}, {"kind": "discrete", "of": xn},
                                        {"kind": "discrete", "of": yn}]}
    if case_id.startswith("TF"):
        model["factors"] = [{"of": xn, "given": [], "status": "known"},
                            {"of": yn, "given": [xn], "status": "unrestricted"}]
    return {"estimand": {"kind": "expression", "program": program}, "model": model}


def _moments(case_id, law):
    cells = _cells(case_id, law)
    px = {x: _sum(p for xx, _, p in cells if xx == x) for x in Q}
    py = {y: _sum(p for _, yy, p in cells if yy == y) for y in R}
    assert min((*px.values(), *py.values(), *law.probs)) > 0
    m = {x: _sum(p * y for xx, y, p in cells if xx == x) / px[x] for x in Q}
    u = {x: _sum(p * y*y for xx, y, p in cells if xx == x) / px[x] for x in Q}
    v = {x: u[x] - m[x]**2 for x in Q}
    r = {y: _sum(p * x for x, yy, p in cells if yy == y) / py[y] for y in R}
    mu = _sum(p*y for _, y, p in cells)
    ey2 = _sum(p*y*y for _, y, p in cells)
    ex = _sum(p*x for x, _, p in cells)
    assert all(1 < m[x] < 5 and v[x] > 0 for x in Q)
    return cells, px, py, m, u, v, r, mu, ey2, ex


def _bisect(function, lo, hi):
    lo, hi = F(lo), F(hi)
    assert function(lo) < 0 < function(hi)
    while hi - lo > F(1, 2**160):
        midpoint = (lo + hi) / 2
        value = function(midpoint)
        if value == 0:
            return Interval(midpoint, midpoint)
        if value < 0:
            lo = midpoint
        else:
            hi = midpoint
    return Interval(lo, hi)


def original_target_oracle(case_id, law, *, frozen_u=None, wrong_scope=False):
    """Direct finite sums, not an interpreter of the public AST or candidate."""
    family, i = _which(case_id)
    cells, px, py, m, u, v, r, mu, ey2, ex = _moments(case_id, law)
    mx = lambda fn: _sum(px[x] * fn(x) for x in Q)
    my = lambda fn: _sum(py[y] * fn(y) for y in R)
    qx = lambda fn: _sum(Q[x] * fn(x) for x in Q)
    ry = lambda fn: _sum(R[y] * fn(y) for y in R)
    joint = lambda fn: _sum(p * fn(x, y) for x, y, p in cells)
    independent = lambda fn: mx(lambda x: my(lambda y: fn(x, y)))
    a = mx(lambda x: v[x] / (1 + m[x]))
    b = qx(lambda x: m[x] / (1 + (frozen_u or u)[x]))
    cvalue = mx(lambda x: v[x]) / (1 + ey2)
    targets = {
        "A": lambda: (a, mx(lambda x: v[x]**2 / (1 + u[x])),
                      mx(lambda x: (m[x] - mu)**2 / (1 + v[x])))[i - 1],
        "B": lambda: (joint(lambda x, y: (m[x]-y)*(r[y]-x)),
                      independent(lambda x, y: (m[x]-y)*(r[y]-x)),
                      joint(lambda x, y: (1+m[x])*(1+r[y])/(1+y*y+x*x)))[i - 1],
        "C": lambda: (b, qx(lambda x: (m[x]-mu)**2/(1+v[x])) + 1/(1+my(lambda y: r[y]**2)),
                      ry(lambda y: (1+r[y])**2/(1+y))/(1+qx(lambda x: v[x])))[i - 1],
        "D": lambda: (joint(lambda x, y: (y-m[x])**2 * my(lambda yy: (yy-m[x])**2)),
                      mx(lambda x: my(lambda y: (y-m[x])**3)**2)/(1+ey2),
                      (mx(lambda x: m[x]**2) if wrong_scope else mu**2)
                      + qx(lambda x: v[x])/(1+ry(lambda y: r[y]**2)))[i - 1],
        "E": lambda: (joint(lambda x, y: (x-ex)*(y-m[x])**2)**2/(1+mx(lambda x: v[x]**2)),
                      joint(lambda x, y: ((y-m[x])**2-v[x])**2)/(1+mx(lambda x: v[x])**2),
                      joint(lambda x, y: (y-m[x])**3)-mx(lambda x: v[x]*(m[x]-mu)))[i - 1],
        "F": lambda: (ex+mx(lambda x: m[x]/(1+u[x])), ex+a,
                      ex+mx(lambda x: v[x]**2/(1+u[x])**2))[i - 1],
    }
    selected = None
    if family in targets:
        value = targets[family]()
    elif family == "G":
        rhs, coefficient = (a, b, cvalue)[i - 1], 1+ey2 if i == 3 else F(1)
        assert 0 < a < 2 and 0 < b <= F(1, 2) and 0 < cvalue < 2
        selected = _bisect(lambda t: coefficient*t+t**3-rhs, -1, 2)
        value = (selected/(1+mu), selected**2+b, (selected+ex)/(1+b))[i - 1]
    else:
        assert family == "H"
        h = (1+mx(lambda x: v[x]), 1+independent(lambda x, y: (y-m[x])**2),
             1+qx(lambda x: (m[x]-mu)**2)/(1+ey2))[i - 1]
        assert 1 < h <= 17
        selected = _bisect(lambda t: t*t-h, 0, 6)
        assert selected.lo > 1
        value = (selected-qx(lambda x: m[x]), selected/(1+mu),
                 selected**3/(1+ry(lambda y: r[y]**2)))[i - 1]
    return enclosure(value), selected


def legal_directions(case_id, law):
    if not case_id.startswith("TF"):
        return DIRECTIONS
    cells, px, _, _, _, _, _, _, _, _ = _moments(case_id, law)
    scores = []
    for x in Q:
        for y in (F(1), F(3)):
            conditional = _sum(p for xx, yy, p in cells if xx == x and yy == y) / px[x]
            scores.append(tuple(F(xx == x)*(F(yy == y)-conditional) for xx, yy, _ in cells))
    return tuple(tuple(p*s for p, s in zip(law.probs, score)) for score in scores)


def _perturb(case_id, law, direction, step):
    assert sum(direction) == 0
    probs = tuple(p+step*d for p, d in zip(law.probs, direction))
    assert sum(probs) == 1 and min(probs) > 0
    changed = CellLaw(law.coords, law.support, probs, law.label + "-path")
    if case_id.startswith("TF"):
        cells = _cells(case_id, changed)
        assert all(_sum(p for xx, _, p in cells if xx == x) == Q[x] for x in Q)
    _moments(case_id, changed)  # Recheck all positive cells and moment domains.
    return changed


def _oracle_at_level(case_id, law, direction, level, **options):
    """One oracle attempt; law/domain/programming exceptions propagate unchanged."""
    steps = tuple(h/2**level for h in STEPS)
    central = tuple((original_target_oracle(case_id, _perturb(case_id, law, direction, h), **options)[0]
                     - original_target_oracle(case_id, _perturb(case_id, law, direction, -h), **options)[0])/(2*h)
                    for h in steps)
    coarse = abs(central[1].mid-central[0].mid)
    fine = abs(central[2].mid-central[1].mid)
    uncertainty = sum(value.radius for value in central)
    value = (4*central[2]-central[1])/3
    # A conservative observed-error allowance, not a proved truncation bound.
    allowance = abs(central[2].mid-central[1].mid) + uncertainty
    reason = None
    if fine + uncertainty > F(2, 5)*coarse + CONVERGENCE_ATOL:
        reason = "finite-difference contraction"
    elif allowance > PAIR_RTOL*(1+abs(value.mid))/10:
        reason = "finite-difference uncertainty exceeds budget"
    diagnostic = {"level": level, "steps": steps, "central": central,
                  "richardson": value, "allowance": allowance, "reason": reason}
    return value, allowance, diagnostic


def _oracle_derivative(case_id, law, direction, **options):
    attempts = []
    for level in PRECISION_POLICY["absolute_levels"]:
        value, allowance, diagnostic = _oracle_at_level(case_id, law, direction, level, **options)
        attempts.append(diagnostic)
        if diagnostic["reason"] is None:
            return value, allowance, {"accepted_level": level, "steps": diagnostic["steps"], "attempts": attempts}
    raise OracleUncertain((case_id, "bounded finite-difference refinement exhausted", attempts))


def _gram_representer(case_id, law, *, diagnostics=None):
    directions = legal_directions(case_id, law)
    scores = tuple(tuple(d/p for d, p in zip(direction, law.probs)) for direction in directions)
    rows = [[_sum(p*s*t for p, s, t in zip(law.probs, a, b)) for b in scores] for a in scores]
    attempts = []
    for level in PRECISION_POLICY["absolute_levels"]:
        derivatives = [_oracle_at_level(case_id, law, direction, level) for direction in directions]
        attempt = {"level": level, "directions": [item[2] for item in derivatives], "vector": None}
        attempts.append(attempt)
        if any(item[2]["reason"] is not None for item in derivatives):
            attempt["reason"] = "one or more directional precision checks unresolved"
            continue
        # All four RHS values use the same absolute level; no candidate data
        # influences refinement. Preserve their allowances through the solve.
        rhs = [Interval(value.lo-allowance, value.hi+allowance)
               for value, allowance, _ in derivatives]
        augmented = [row + [value] for row, value in zip(rows, rhs)]
        for column in range(4):
            pivot = augmented[column][column]
            assert pivot > 0, "full-rank four-score Gram system required"
            augmented[column] = [value/pivot for value in augmented[column]]
            for j in range(4):
                if j != column:
                    multiplier = augmented[j][column]
                    augmented[j] = [a-multiplier*b for a, b in zip(augmented[j], augmented[column])]
        coefficients = [row[-1] for row in augmented]
        representer = tuple(_sum(coef*score[i] for coef, score in zip(coefficients, scores)) for i in range(6))
        attempt["vector"] = representer
        if any(value.radius > PAIR_RTOL*(1+abs(value.mid))/2 for value in representer):
            attempt["reason"] = "Gram vector uncertainty exceeds comparison budget"
            continue
        attempt["reason"] = None
        if diagnostics is not None:
            diagnostics.update(accepted_level=level, steps=derivatives[0][2]["steps"], attempts=attempts)
        return representer
    if diagnostics is not None:
        diagnostics.update(accepted_level=None, attempts=attempts)
    raise OracleUncertain((case_id, "bounded joint Gram refinement exhausted", attempts))


def _category(case_id):
    if case_id in POSITIVE_IDS:
        return "conditionally_supported" if case_id[1] in "FGH" else "common_supported"
    return "valid_deferred" if case_id.startswith("V_") else "invalid_domain"


def _route(case_id):
    program = frozen_input(case_id)["estimand"]["program"]
    fixed_nonroot = program.get("laws") and case_id[1:2] not in "FGH" and case_id in POSITIVE_IDS
    return "auto" if fixed_nonroot or case_id == "I_overlap" else "point_mass"


def full_manifest():
    return [{"id": case_id, "category": _category(case_id), "spec": frozen_input(case_id),
             "source_family": {"A": "conditional dispersion", "B": "bidirectional regression agreement",
                               "C": "fixed design recalibration", "D": "nested marginal redraw",
                               "E": "residual loss calibration", "F": "known-factor efficiency",
                               "G": "monotone cubic calibration", "H": "selected quadratic risk"}.get(case_id[1], "boundary"),
             "sampling_design": "iid jointly observed pair; counting measure explicitly declared",
             "path": "four conditional factor tilts with q_X fixed" if case_id.startswith("TF")
                     else "five joint-cell mass contrasts; all signed paths strictly positive",
             "laws": [{"coords": law.coords, "support": [[str(v) for v in row] for row in law.support],
                       "probs": [str(p) for p in law.probs]} for law in frozen_laws(case_id)],
             "directions": [[[str(v) for v in d] for d in legal_directions(case_id, law)]
                            for law in frozen_laws(case_id)] if case_id in POSITIVE_IDS else [],
             "route": _route(case_id), "transformation_source":
             f"T{case_id[1]}{TRANSFORM_SOURCE[case_id[1]]}" if case_id in POSITIVE_IDS and case_id.endswith("4") else None,
             "transformation": {"TA4": "Y'=2Y+1, inverse leaf substitution", "TB4": "reverse observation columns",
                                "TC4": "rename coordinates, definitions, Q/R", "TD4": "X'=3X-1, inverse leaves; Q pushed if used",
                                "TE4": "residual/loss/calibration reusable definitions", "TF4": "rename coordinates/definitions; retain chain order",
                                "TG4": "Y'=2Y+1, inverse leaves", "TH4": "reverse observation columns"}.get(case_id, "new composition/control"),
             "domain": "all positive P cell masses; fixed averaging overlap; positive scalar divisors; "
                       "G: cubic Jacobian >=1 and bracket(-1,2); H: positive root in(0,6), Jacobian>2; "
                       "F: q_X=(2/5,3/5) fixed, Y|X unrestricted; boundaries explicitly override these domains",
             "oracle": "direct rational cell sums; monotone rational root bisection; independent four-score Gram",
             "support_reason": REASONS.get(case_id, ("smooth finite scalar composition; positive divisors and overlap",)),
             "complexity": "two coordinates, six atoms, at most one positive-case scalar root; F tangent dimension four",
             "steps": [str(h) for h in STEPS],
             "precision_policy": PRECISION_POLICY,
             "tolerances": {"pair": str(PAIR_RTOL), "center": str(CENTER_ATOL),
                            "convergence": str(CONVERGENCE_ATOL), "root_width": str(F(1, 2**160))}}
            for case_id in CASE_IDS]


def test_case_registry_counts():
    manifest = full_manifest()
    categories = [row["category"] for row in manifest]
    assert len(manifest) == len(set(CASE_IDS)) == 40
    assert {name: categories.count(name) for name in set(categories)} == {
        "common_supported": 20, "conditionally_supported": 12, "valid_deferred": 4, "invalid_domain": 4}


def test_oracle_only():
    for case_id in POSITIVE_IDS:
        for law in frozen_laws(case_id):
            value, _ = original_target_oracle(case_id, law)
            assert value.radius < F(1, 10**30)
            for direction in legal_directions(case_id, law):
                _, _, diagnostic = _oracle_derivative(case_id, law, direction)
                for step in sorted(set((*STEPS, *diagnostic["steps"])), reverse=True):
                    for sign in (-1, 1):
                        _perturb(case_id, law, direction, sign*step)
            if case_id.startswith("TF"):
                diagnostic = {}
                values = _gram_representer(case_id, law, diagnostics=diagnostic)
                cells = _cells(case_id, law)
                assert all(abs(_sum(p*value.mid for (xx, _, p), value in zip(cells, values) if xx == x))
                           <= CENTER_ATOL for x in Q)
                known = tuple(F(x == 2)-F(3, 5) for x, _, _ in cells)
                assert _sum(p*k*k for p, k in zip(law.probs, known)) == F(6, 25)
                assert all(_sum(d*k for d, k in zip(direction, known)) == 0
                           for direction in legal_directions(case_id, law))
    for family in FAMILIES:
        transformed = f"T{family}4"
        source = f"T{family}{TRANSFORM_SOURCE[family]}"
        for new, old in zip(frozen_laws(transformed), frozen_laws(source)):
            for direction in legal_directions(source, old):
                _, _, old_diagnostic = _oracle_derivative(source, old, direction)
                _, _, new_diagnostic = _oracle_derivative(transformed, new, direction)
                steps = sorted(set((*STEPS, *old_diagnostic["steps"], *new_diagnostic["steps"])), reverse=True)
                for step in (F(0), *steps, *(-h for h in steps)):
                    a = original_target_oracle(transformed, _perturb(transformed, new, direction, step))[0]
                    b = original_target_oracle(source, _perturb(source, old, direction, step))[0]
                    assert a == b
    for law in frozen_laws("TD3"):
        good = original_target_oracle("TD3", law)[0]
        wrong = original_target_oracle("TD3", law, wrong_scope=True)[0]
        assert wrong.lo > good.hi, "held marginal mean versus conditioning must discriminate"
        derivative_gaps = []
        for direction in legal_directions("TD3", law):
            honest, honest_allowance, _ = _oracle_derivative("TD3", law, direction)
            altered, altered_allowance, _ = _oracle_derivative("TD3", law, direction, wrong_scope=True)
            gap = honest-altered
            lower_gap = abs(gap.mid)-gap.radius-honest_allowance-altered_allowance
            derivative_gaps.append(lower_gap/(1+abs(honest.mid)))
        assert max(derivative_gaps) > 100*PAIR_RTOL, "wrong-scope gradient must be distinguishable"
    for case_id in ("TB1", "TE2", "TH2"):
        for law in frozen_laws(case_id):
            sign_gaps = []
            for direction in legal_directions(case_id, law):
                value, allowance, _ = _oracle_derivative(case_id, law, direction)
                lower_gap = 2*(abs(value.mid)-value.radius-allowance)
                sign_gaps.append(lower_gap/(1+abs(value.mid)))
            assert max(sign_gaps) > 100*PAIR_RTOL, "sign/negative-branch mutation needs nonzero derivative"
    for law in frozen_laws("TC1"):
        direction = (F(-1), F(0), F(1), F(0), F(0), F(0))
        u = _moments("TC1", law)[4]
        honest = _oracle_derivative("TC1", law, direction)[0]
        wrong = _oracle_derivative("TC1", law, direction, frozen_u=u)[0]
        assert abs(honest.mid-wrong.mid) > 100*PAIR_RTOL
        for basis_direction in DIRECTIONS:
            _oracle_derivative("TC1", law, basis_direction, frozen_u=u)
    singular = frozen_laws("I_zero_jacobian")[0]
    assert _sum(p*y for _, y, p in _cells("I_zero_jacobian", singular)) == 3


def _production_law(law):
    from autoeif.numeric import DiscreteLaw

    return DiscreteLaw(law.coords, law.support, law.probs, law.label)


def test_interval_subject_smoke():
    """Synthetic subject compatibility only; no target interpreter or pipeline."""
    from autoeif.ir import Add, CondExp, Expectation, Obs, Pow, ScalarParam
    from autoeif.numeric import eval_ir

    law = CellLaw(("Y",), ((F(-1),), (F(1),)), (F(1, 3), F(2, 3)), "interval-smoke")
    theta = ScalarParam("theta")
    body = Add((Pow(Add((theta, Obs("Y"))), 2), Pow(theta, -1)))
    params = {"theta": Interval(F(1), F(2))}
    # At Y=-1: [0,1]^2+[1/2,1]=[1/2,2].
    # At Y= 1: [2,3]^2+[1/2,1]=[9/2,10].
    expected_average = Interval(F(19, 6), F(22, 3))
    subject = eval_ir(Expectation(body), {"Y": F(-1)}, _production_law(law), params=params)
    assert subject == expected_average
    conditional = eval_ir(CondExp(body, ("Y",)), {"Y": F(-1)}, _production_law(law), params=params)
    assert conditional == Interval(F(1, 2), F(2))


def _run(case_id, output, *, law_override=None, **options):
    from autoeif import pipeline
    from autoeif.spec import ProblemSpec

    spec = ProblemSpec.from_dict(frozen_input(case_id))
    laws = frozen_laws(case_id) if law_override is None else law_override
    return pipeline.run(spec, laws=[_production_law(law) for law in laws],
                        artifact_dir=output, skip_formal=True, skip_continuous=True,
                        derivation_path=_route(case_id), **options)


def _values(case_id, law, result, node):
    from autoeif.numeric import eval_ir

    target, selected = original_target_oracle(case_id, law)
    params = {result.spec.estimand.parameter_name: target}
    if selected is not None:
        params["theta"] = selected
    return tuple(enclosure(eval_ir(node, dict(zip(law.coords, point)), _production_law(law), params=params))
                 for point in law.support)


def _close(actual, expected, allowance=F(0)):
    actual, expected = enclosure(actual), enclosure(expected)
    tolerance = PAIR_RTOL*(1+abs(expected.mid))
    uncertainty = actual.radius + expected.radius + allowance
    if uncertainty > tolerance/2:
        raise OracleUncertain(("comparison enclosure too wide", uncertainty, tolerance))
    assert abs(actual.mid-expected.mid) <= tolerance+uncertainty, (actual, expected, allowance)


def _wrong_table_ir(case_id, law, **options):
    """Mutation only: interpolate a deliberately wrong finite-path gradient.

    Not a production derivation input or expected EIF. The altered source
    semantics omit moving u or replace a marginal redraw by conditioning.
    """
    from autoeif.ir import Add, Const, Mul, Obs

    derivatives = []
    for direction in DIRECTIONS:
        value, _, _ = _oracle_derivative(case_id, law, direction, **options)
        derivatives.append(value.mid)
    last = -_sum(p*d for p, d in zip(law.probs[:5], derivatives))
    values = [last+d for d in derivatives] + [last]
    factors = []
    for (x, y), value in zip(POINTS, values):
        terms = [Const(value)]
        for name, selected, levels in (("X", x, tuple(Q)), ("Y", y, tuple(R))):
            for other in levels:
                if other != selected:
                    terms.extend((Add((Obs(name), Const(-other))), Const(1/(selected-other))))
        factors.append(Mul(tuple(terms)))
    return Add(tuple(factors))


@pytest.mark.parametrize("case_id", POSITIVE_IDS, ids=POSITIVE_IDS)
def test_supported_case(case_id, tmp_path, record_property):
    from autoeif import pipeline
    from autoeif.ir import candidate_hash
    from autoeif.numeric import psi_evaluator
    from autoeif.target_eval import evaluate_target_result

    try:
        # Resolve independent oracle uncertainty before candidate execution.
        gram_controls = {}
        for law in frozen_laws(case_id):
            for direction in legal_directions(case_id, law):
                _oracle_derivative(case_id, law, direction)
            if case_id.startswith("TF"):
                diagnostic = {}
                vector = _gram_representer(case_id, law, diagnostics=diagnostic)
                gram_controls[law.label] = (vector, diagnostic)
        wrong_table = None
        if case_id in {"TC1", "TD3"}:
            law = frozen_laws(case_id)[0]
            options = {"frozen_u": _moments(case_id, law)[4]} if case_id == "TC1" else {"wrong_scope": True}
            wrong_table = _wrong_table_ir(case_id, law, **options)
        result = _run(case_id, tmp_path)
        assert result.candidate_node is not None and result.derivative_node is not None
        assert result.numerical is not None and result.numerical.status == "PASS"
        assert result.verdict == pipeline.Verdict.NUMERICALLY_VERIFIED_ONLY
        assert result.formal is None and result.proof_scope is None
        assert result.candidate_sha == candidate_hash(result.candidate_node)
        assert result.derivative_sha == candidate_hash(result.derivative_node)
        assert result.contract_binding["candidate_ir_sha256"] == result.candidate_sha
        derived_ir = result.projected_from_ir or result.candidate_ir
        derived_sha = hashlib.sha256(derived_ir.encode("utf-8")).hexdigest()
        assert result.contract_binding["derived_candidate_ir_sha256"] == derived_sha
        assert result.contract_binding["candidate_is_derived"] == (result.candidate_sha == derived_sha)
        assert result.contract_binding["projected"] == bool(result.projected_from_ir)
        program = result.spec.estimand.params["program"]
        canonical = json.dumps(program.to_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        assert result.dependency_contract["target"]["sha256"] == hashlib.sha256(canonical.encode()).hexdigest()
        nodes = [result.candidate_node, result.derivative_node]
        if result.raw_candidate_replay:
            assert not case_id.startswith("TF"), "restricted raw replay is an unresolved public contract gap"
            replay_spec, replay = pipeline.replay_raw_report(result.to_dict())
            assert replay_spec == result.spec and candidate_hash(replay) == result.candidate_sha
            nodes.append(replay)
            for field in ("source", "candidate"):
                tampered = copy.deepcopy(result.to_dict())
                if field == "source":
                    tampered["source_spec"]["estimand"]["program"]["body"] = c(0)
                else:
                    tampered["contract_binding"]["candidate_ir_sha256"] = "0"*64
                with pytest.raises(ValueError, match="source|hash|binding|candidate"):
                    pipeline.replay_raw_report(tampered)
        for law in frozen_laws(case_id):
            tables = [_values(case_id, law, result, node) for node in nodes]
            expected_value, selected = original_target_oracle(case_id, law)
            subject_value = evaluate_target_result(program, _production_law(law))
            _close(Interval(*subject_value.interval), expected_value)
            if selected is not None:
                assert len(subject_value.roots) == 1
                _close(Interval(*subject_value.roots[0].interval), selected)
            for table in tables:
                centered = _sum(p*v for p, v in zip(law.probs, table))
                assert abs(centered.mid)+centered.radius <= CENTER_ATOL
            for direction in legal_directions(case_id, law):
                expected, allowance, diagnostic = _oracle_derivative(case_id, law, direction)
                for table in tables:
                    _close(_sum(d*v for d, v in zip(direction, table)), expected, allowance)
                gram_steps = gram_controls[law.label][1]["steps"] if case_id.startswith("TF") else ()
                for step in sorted(set((*STEPS, *diagnostic["steps"], *gram_steps)), reverse=True):
                    for sign in (-1, 1):
                        changed = _perturb(case_id, law, direction, sign*step)
                        expected_value = original_target_oracle(case_id, changed)[0]
                        subject = evaluate_target_result(program, _production_law(changed))
                        _close(Interval(*subject.interval), expected_value)
            if case_id[1] not in "GH":
                _close(psi_evaluator(result.spec)(_production_law(law)), original_target_oracle(case_id, law)[0])
            if case_id.startswith("TF"):
                representer = gram_controls[law.label][0]
                for actual, expected in zip(tables[0], representer):
                    _close(actual, expected)
                cells = _cells(case_id, law)
                for x in Q:
                    conditional = _sum(p*v for (xx, _, p), v in zip(cells, tables[0]) if xx == x)/Q[x]
                    assert abs(conditional.mid)+conditional.radius <= CENTER_ATOL
                mutant = tuple(v+F(x == 2)-F(3, 5) for (x, _, _), v in zip(cells, tables[0]))
                assert all(_sum(d*(b-a) for d, a, b in zip(direction, tables[0], mutant)) == enclosure(0)
                           for direction in legal_directions(case_id, law))
                assert any(abs((_sum(p*v for (xx, _, p), v in zip(cells, mutant) if xx == x)/Q[x]).mid)
                           > F(1, 10) for x in Q)
        # Eight extra calls total; source/replay tampers above need no run.
        from autoeif.ir import Add, Const, Mul, Obs

        mutants = []
        if case_id in {"TB1", "TE2"}:
            mutants.extend((("sign", Mul((Const(F(-1)), result.candidate_node)), None),
                            ("centering", Add((result.candidate_node, Const(F(1)))), None)))
        if case_id in {"TC1", "TD3"}:
            law = frozen_laws(case_id)[0]
            mutants.append(("omitted_moving_u" if case_id == "TC1" else "conditioning_scope",
                            wrong_table, (law,)))
        if case_id == "TF2":
            known = Add((Mul((Const(F(1, 2)), Obs(_names(case_id)[0]))), Const(F(-3, 5))))
            mutants.append(("known_factor_membership", Add((result.candidate_node, known)), None))
        if case_id == "TH2":
            # For theta/(1+mu), the negative branch negates the whole target.
            mutants.append(("wrong_selected_branch", Mul((Const(F(-1)), result.candidate_node)), None))
        for label, mutant, laws in mutants:
            bad = _run(case_id, tmp_path/label, law_override=laws, candidate_override=mutant)
            if label == "known_factor_membership":
                assert bad.numerical is not None and bad.numerical.status == "PASS"
                assert bad.tangent is not None and bad.tangent.membership == "NOT_IN_TANGENT"
                assert bad.verdict == pipeline.Verdict.CANDIDATE_NOT_EFFICIENT_FOR_MODEL
            else:
                assert bad.numerical is not None and bad.numerical.status == "FAIL"
                assert bad.verdict == pipeline.Verdict.NUMERICAL_VERIFICATION_FAILED
            assert bad.derivative_sha == result.derivative_sha
            # The refuted mutant is withheld by the output gate (its derivative IR
            # with it); the retained derivative is unchanged.
            assert bad.candidate_withheld["status"] == "WITHHELD"
            assert checked_derivative_ir(bad) == result.derivative_ir
            assert bad.dependency_contract["target"]["sha256"] == result.dependency_contract["target"]["sha256"]
            assert bad.contract_binding["derived_candidate_ir_sha256"] == result.contract_binding["derived_candidate_ir_sha256"]
            if result.source_spec_sha256:
                assert bad.source_spec_sha256 == result.source_spec_sha256
            assert bad.candidate_sha != result.candidate_sha
            assert not bad.contract_binding["candidate_is_derived"]
    except OracleUncertain as exc:
        pytest.skip("oracle precision unresolved: " + str(exc))


@pytest.mark.parametrize("case_id", BOUNDARY_IDS, ids=BOUNDARY_IDS)
def test_boundary_case(case_id, tmp_path):
    from autoeif import pipeline
    from autoeif.spec import ProblemSpec, SpecError
    from autoeif.target import TargetError

    try:
        spec = ProblemSpec.from_dict(frozen_input(case_id))
        spec.validate()
    except (SpecError, TargetError) as exc:
        assert case_id.startswith("V_"), "domain controls must reach their law-specific domain check"
        reason = str(exc)
    else:
        result = _run(case_id, tmp_path)
        assert result.verdict not in {pipeline.Verdict.NUMERICALLY_VERIFIED_ONLY, pipeline.Verdict.FORMALLY_VERIFIED}
        assert result.numerical is None or result.numerical.status != "PASS"
        assert result.formal is None and result.proof_scope is None
        reason = str(result.error) + " " + (result.numerical.reason if result.numerical else "")
    assert any(keyword in reason.lower() for keyword in REASONS[case_id]), (case_id, reason)
