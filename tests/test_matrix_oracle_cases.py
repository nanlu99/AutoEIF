"""Matrix targets with rational oracles: 28 supported, 4 unsupported, 4 invalid, 4 mutation cases.

No derivation, oracle calculation, or production execution happens at collection.
Original-target oracles below use only Fraction sums and pivoted elimination.
Production eval_ir is used solely to observe the actual replayed candidates.
The two selected-root cases (U_root_square, U_root_cube) must pass numerically
and refute a sign-flipped candidate.
"""
from __future__ import annotations

import json
from fractions import Fraction as F

import pytest

POSITIVE_IDS = tuple(f"{family}{i:02d}" for family in "LSCF" for i in range(1, 8))
UNSUPPORTED_IDS = ("U_known_marginal", "U_known_conditional", "U_root_square", "U_root_cube")
INVALID_IDS = ("I_divzero", "I_singular", "I_shape", "I_overlap")
MUTATION_IDS = ("W_sign", "W_scale", "W_center", "W_component")
CASE_IDS = POSITIVE_IDS + UNSUPPORTED_IDS + INVALID_IDS + MUTATION_IDS
SUPPORT = ((-1, 1), (-1, 4), (2, 1), (2, 4))
WEIGHTS = ((2, 5, 3, 7), (7, 1, 6, 3))
QX = ((F(-1), F(2, 5)), (F(2), F(3, 5)))
QJOINT = (F(5, 17), F(2, 17), F(7, 17), F(3, 17))
STEPS = (200, 400, 800)
RTOL, ATOL = F(1, 10**7), F(1, 10**9)
CONTRAST = (2, -3, 1, 4)
TRANSFORMS = {
    "L": ("nonlinear integrands", "nonsymmetric transpose", "right fixed multiplication",
          "outer of moving means", "mean of unequal outer factors", "rational covariance square",
          "left rectangular projection"),
    "S": ("moving nonsymmetric 2D", "moving multiple RHS", "invertible zero leading pivot",
          "rectangular projection of solve", "3D nonsymmetric control", "solve then transpose",
          "nonlinear scalar composition of solve trace"),
    "C": ("conditional square and rational moment", "global centering inside conditional target",
          "outer of conditional and observed coordinates", "moving conditional solve",
          "conditional matrix then moving marginal", "conditional cubic composition",
          "difference of fourth-order conditional moments"),
    "F": ("fixed average of moving conditional moments", "fixed average of conditional solve",
          "fixed matrix with moving RHS", "moving matrix with fixed RHS",
          "mixed fixed and moving marginal averages", "fixed conditional outer product",
          "smooth ratio of fixed and moving functionals"),
}
BOUNDARIES = {
    "U_known_marginal": ("UNSUPPORTED", "nonparametric", "known X marginal restricts tangent geometry; matrix projection unavailable in this version"),
    "U_known_conditional": ("UNSUPPORTED", "nonparametric", "known Y given X restricts a different tangent block; matrix projection unavailable in this version"),
    "U_root_square": ("UNSUPPORTED", "inexact", "simple selected square root of 3+E Y is nonrational; exact-only matrix checker"),
    "U_root_cube": ("UNSUPPORTED", "inexact", "simple selected cube root of 2+E X^2 is nonrational; exact-only matrix checker"),
    "I_divzero": ("ERROR", "denominator", "undefined original off-diagonal operand"),
    "I_singular": ("ERROR", "singular", "equal rows in original moving solve"),
    "I_shape": ("REJECT", "linear_solve", "explicit RHS row count mismatches A"),
    "I_overlap": ("ERROR", "zero probability mass", "fixed Q averages a P-conditional at absent X=7"),
}


def _c(value):
    return {"op": "const", "value": str(value)}


def _x(name):
    return {"op": "coord", "name": name}


def _op(name, *args):
    return {"op": name, "args": list(args)}


def _pow(arg, k=2):
    return {"op": "pow", "base": arg, "power": k}


def _stack(*entries, shape=None):
    return {"op": "stack", "shape": list(shape or (len(entries), 1)), "args": list(entries)}


def _matrix(rows):
    return _stack(*(_c(v) for row in rows for v in row), shape=(len(rows), len(rows[0])))


def _avg(body, over=("X", "Y"), law="P"):
    return {"op": "expectation", "body": body, "over": list(over), "law": law}


def _conditional(body):
    return {"op": "conditional_expectation", "body": body, "given": ["X"], "law": "P"}


def _fixed_laws():
    return {"Qx": {"kind": "fixed_finite", "coordinates": ["X"],
                   "support": [[str(x)] for x, _ in QX],
                   "weights": [str(p) for _, p in QX]},
            "Qjoint": {"kind": "fixed_finite", "coordinates": ["X", "Y"],
                       "support": [[str(v) for v in row] for row in SUPPORT],
                       "weights": [str(v) for v in QJOINT]}}


def frozen_input(case_id):
    """Plain typed-language data; no reference candidates or scientific ID input."""
    base = {"W_sign": "L06", "W_scale": "S01", "W_center": "C01",
            "W_component": "F05", "U_known_marginal": "L03",
            "U_known_conditional": "S02"}.get(case_id, case_id)
    x, y = _x("X"), _x("Y")
    definitions = {}
    add, sub, mul, div = (lambda *a: _op("add", *a), lambda *a: _op("sub", *a),
                          lambda *a: _op("mul", *a), lambda *a: _op("div", *a))
    ex, ey, ex2, ey2, exy = (_avg(x), _avg(y), _avg(_pow(x)), _avg(_pow(y)),
                              _avg(mul(x, y)))
    m, v = _conditional(y), _conditional(_pow(y))
    # All ingredients are fresh combinations of operators. Both A and b move
    # unless explicitly Q.
    a = _stack(add(_c(6), ex2), sub(ey, _c(1)), add(ex, _c(2)),
               add(_c(7), exy), shape=(2, 2))
    b = _stack(add(exy, ey), sub(ey2, ex))
    bmulti = _stack(add(exy, ey), add(_c(1), ex2), sub(ey2, ex),
                    sub(exy, _c(2)), shape=(2, 2))
    solve = _op("linear_solve", a, b)
    ca = _stack(add(_c(5), _pow(m)), add(_c(1), x), _c(-2),
                add(_c(6), _pow(x)), shape=(2, 2))
    cb = _stack(add(v, x), sub(m, _pow(x)))
    cs = _op("linear_solve", ca, cb)
    if base.startswith("L"):
        targets = (
            _avg(_stack(add(x, y), mul(x, y), sub(_pow(x), y), add(_pow(y, 3), x), shape=(2, 2))),
            _op("transpose", _avg(_stack(add(_pow(x), mul(_c(2), y)), sub(mul(x, y), y),
                                          sub(_pow(y), x), add(x, mul(_c(3), y)), shape=(2, 2)))),
            _op("matmul", _avg(_stack(x, y, mul(x, y), add(_pow(x), _pow(y)), shape=(2, 2))),
                _matrix(((2, -1), (1, 3)))),
            _op("outer", _stack(ex2, ey), _stack(add(ex, ey), add(_c(1), exy))),
            _avg(_op("outer", _stack(add(x, _c(1)), sub(y, x)),
                     _stack(_pow(y), sub(x, y)))),
            _stack(div(ex2, add(_c(2), ey2)), _pow(sub(exy, mul(ex, ey)))),
            _op("matmul", _matrix(((2, -3),)),
                _avg(_stack(_pow(x), _pow(y), mul(x, y), add(x, y), shape=(2, 2)))))
        body = targets[int(base[1:]) - 1]
    elif base.startswith("S"):
        a3 = _stack(add(_c(8), ex2), _c(1), ex, _c(2), add(_c(9), ey), _c(1),
                    _c(1), _c(-1), add(_c(11), ex2), shape=(3, 3))
        b3 = _stack(add(ex, ey), sub(ey2, ex), add(_c(1), exy))
        zero = _stack(_c(0), add(_c(2), ey), add(_c(3), ex2), exy, shape=(2, 2))
        solved_multi = _op("linear_solve", a, bmulti)
        # Actual solve -> trace -> smooth scalar composition, then explicit stack.
        definitions_for_trace = {"solved": solved_multi,
                                 "summary": _op("trace", {"op": "ref", "name": "solved"})}
        first = {"op": "ref", "name": "summary"}
        targets = (solve, solved_multi, _op("linear_solve", zero, b),
                   _op("matmul", _matrix(((3, -2),)), solved_multi),
                   _op("linear_solve", a3, b3), _op("transpose", solved_multi),
                   _stack(_pow(first), div(add(_c(1), first), add(_c(2), _pow(first)))))
        body = targets[int(base[1:]) - 1]
        if base == "S07":
            definitions = definitions_for_trace
    elif base.startswith("C"):
        targets = (
            _avg(_stack(_pow(m), div(v, add(_c(3), _pow(m)))), ("X",)),
            _avg(_stack(_pow(sub(m, ey)), mul(m, v)), ("X",)),
            _avg(_op("outer", _stack(m, add(_c(2), x)), _stack(m, add(_c(2), x))), ("X",)),
            _avg(cs, ("X",)),
            _avg(_conditional(_stack(_pow(y), mul(x, y), y, add(_c(2), _pow(y, 3)), shape=(2, 2))), ("X",)),
            _avg(_stack(div(m, add(_c(3), v)), _pow(add(m, x), 3)), ("X",)),
            _stack(_avg(_pow(m), ("X",)),
                   sub(_avg(_pow(v), ("X",)), _avg(_pow(m, 4), ("X",)))))
        body = targets[int(base[1:]) - 1]
    elif base.startswith("F"):
        amatrix = _stack(add(_c(6), _pow(x)), sub(y, _c(1)), add(x, _c(2)),
                        add(_c(7), mul(x, y)), shape=(2, 2))
        bvector = _stack(add(mul(x, y), y), sub(_pow(y), x))
        fixed_m = _avg(m, ("X",), "Qx")
        fixed_square = _avg(_pow(m), ("X",), "Qx")
        targets = (
            _avg(_stack(_pow(m), div(v, add(_c(4), _pow(m)))), ("X",), "Qx"),
            _avg(cs, ("X",), "Qx"),
            _op("linear_solve", _avg(amatrix, law="Qjoint"), b),
            _op("linear_solve", a, _avg(bvector, law="Qjoint")),
            _stack(sub(fixed_m, ey), mul(fixed_square, _avg(_pow(m), ("X",)))),
            _avg(_op("outer", _stack(m, v), _stack(add(_c(1), m), x)), ("X",), "Qx"),
            _stack(div(fixed_square, add(_c(2), ey2)),
                   div(_avg(_pow(m), ("X",)), add(_c(3), _pow(fixed_m)))))
        body = targets[int(base[1:]) - 1]
    else:
        body = _stack(ex2, ey)
        if base in ("U_root_square", "U_root_cube"):
            square = base == "U_root_square"
            root = {"op": "root", "parameter": "alpha",
                    "equation": sub(_pow({"op": "parameter", "name": "alpha"}, 2 if square else 3),
                                    add(_c(3 if square else 2), ey if square else ex2)),
                    "bracket": ["2", "3"] if square else ["1", "3"], "law": "P"}
            body = _stack(root, exy)
        elif base == "I_divzero":
            body = _stack(ex, div(_c(1), _c(0)), ey, exy, shape=(2, 2))
        elif base == "I_singular":
            body = _op("linear_solve", _stack(ex2, ey, ex2, ey, shape=(2, 2)), b)
        elif base == "I_shape":
            body = _op("linear_solve", a, _stack(ex, ey, exy))
        elif base == "I_overlap":
            body = _avg(_stack(m, v), ("X",), "Qx")
    program = {"version": 2, "definitions": definitions, "body": body}
    if base.startswith("F") or base == "I_overlap":
        program["laws"] = _fixed_laws()
        if base == "I_overlap":
            program["laws"]["Qx"] = {"kind": "fixed_finite", "coordinates": ["X"],
                                      "support": [["7"]], "weights": ["1"]}
    model = {"kind": "nonparametric", "observation": ["X", "Y"],
             "structured_assumptions": [{"kind": "discrete", "of": n} for n in ("X", "Y")]}
    if case_id in ("U_known_marginal", "U_known_conditional"):
        model = {"kind": "factorized", "observation": ["X", "Y"],
                 "factors": [{"of": "X", "given": [], "status": "known" if case_id == "U_known_marginal" else "unrestricted"},
                             {"of": "Y", "given": ["X"], "status": "known" if case_id == "U_known_conditional" else "unrestricted"}],
                 "structured_assumptions": model["structured_assumptions"]}
    return {"estimand": {"kind": "expression", "program": program}, "model": model,
            "sampling_design": {"kind": "iid", "observation_unit": "record"},
            "inference_request": {"mode": "population_derivative"}}


def _law_records(case_id):
    return [{"coords": ["X", "Y"], "support": [[str(v) for v in row] for row in SUPPORT],
             "probs": [str(F(v, sum(weights))) for v in weights], "label": f"nonuniform-{i}"}
            for i, weights in enumerate(WEIGHTS)]


def frozen_laws(case_id):
    from autoeif.numeric import DiscreteLaw
    return tuple(DiscreteLaw(tuple(row["coords"]), tuple(tuple(map(F, p)) for p in row["support"]),
                             tuple(map(F, row["probs"])), row["label"])
                 for row in _law_records(case_id))


def _mm(a, b):
    return tuple(tuple(sum((a[i][k] * b[k][j] for k in range(len(b))), F(0))
                       for j in range(len(b[0]))) for i in range(len(a)))


def _solve(a, b):
    """Own exact pivoted Gauss-Jordan elimination of ORIGINAL A and RHS."""
    n, k = len(a), len(b[0])
    rows = [list(arow) + list(brow) for arow, brow in zip(a, b)]
    for col in range(n):
        pivot = next((r for r in range(col, n) if rows[r][col]), None)
        if pivot is None:
            raise ZeroDivisionError("singular oracle system")
        rows[col], rows[pivot] = rows[pivot], rows[col]
        scale = rows[col][col]
        rows[col] = [value / scale for value in rows[col]]
        for r in range(n):
            if r != col:
                coefficient = rows[r][col]
                rows[r] = [left - coefficient * right for left, right in zip(rows[r], rows[col])]
    return tuple(tuple(row[n:n + k]) for row in rows)


def _flat(rows):
    return tuple(value for row in rows for value in row)


def original_target(case_id, weights):
    """Independent original mathematical target; no AST evaluation/differentiation."""
    family, j = case_id[0], int(case_id[1:]) - 1
    def mean(fn, p=weights):
        return sum((prob * fn(F(x), F(y)) for prob, (x, y) in zip(p, SUPPORT)), F(0))
    ex, ey = mean(lambda x, y: x), mean(lambda x, y: y)
    ex2, ey2, exy = mean(lambda x, y: x*x), mean(lambda x, y: y*y), mean(lambda x, y: x*y)
    a = ((6+ex2, ey-1), (ex+2, 7+exy))
    b = ((exy+ey,), (ey2-ex,))
    bm = ((exy+ey, 1+ex2), (ey2-ex, exy-2))
    if family == "L":
        if j == 0:
            return tuple(mean(fn) for fn in (lambda x, y: x+y, lambda x, y: x*y,
                                             lambda x, y: x*x-y, lambda x, y: y**3+x))
        if j == 1:
            return tuple(mean(fn) for fn in (lambda x, y: x*x+2*y, lambda x, y: y*y-x,
                                             lambda x, y: x*y-y, lambda x, y: x+3*y))
        if j == 2:
            return _flat(_mm(((ex, ey), (exy, ex2+ey2)), ((F(2), F(-1)), (F(1), F(3)))))
        if j == 3:
            return (ex2*(ex+ey), ex2*(1+exy), ey*(ex+ey), ey*(1+exy))
        if j == 4:
            return tuple(mean(fn) for fn in (lambda x, y: (x+1)*y*y, lambda x, y: (x+1)*(x-y),
                                             lambda x, y: (y-x)*y*y, lambda x, y: -(y-x)**2))
        if j == 5:
            return (ex2/(2+ey2), (exy-ex*ey)**2)
        return (2*ex2-3*exy, 2*ey2-3*(ex+ey))
    if family == "S":
        if j == 0:
            return _flat(_solve(a, b))
        if j == 1:
            return _flat(_solve(a, bm))
        if j == 2:
            return _flat(_solve(((F(0), 2+ey), (3+ex2, exy)), b))
        if j == 3:
            return _flat(_mm(((F(3), F(-2)),), _solve(a, bm)))
        if j == 4:
            return _flat(_solve(((8+ex2, F(1), ex), (F(2), 9+ey, F(1)),
                                 (F(1), F(-1), 11+ex2)), ((ex+ey,), (ey2-ex,), (1+exy,))))
        if j == 5:
            q = _solve(a, bm)
            return (q[0][0], q[1][0], q[0][1], q[1][1])
        solved = _solve(a, bm)
        q = solved[0][0] + solved[1][1]
        return (q*q, (1+q)/(2+q*q))
    groups = []
    for x, qw in QX:
        mass = sum((p for p, row in zip(weights, SUPPORT) if row[0] == x), F(0))
        mu = sum((p*row[1] for p, row in zip(weights, SUPPORT) if row[0] == x), F(0))/mass
        second = sum((p*row[1]**2 for p, row in zip(weights, SUPPORT) if row[0] == x), F(0))/mass
        third = sum((p*row[1]**3 for p, row in zip(weights, SUPPORT) if row[0] == x), F(0))/mass
        groups.append((x, mass, qw, mu, second, third))
    def avg(fn, fixed=False):
        rows = [(qw if fixed else mass, tuple(fn(x, m, v, third)))
                for x, mass, qw, m, v, third in groups]
        return tuple(sum((p*row[k] for p, row in rows), F(0)) for k in range(len(rows[0][1])))
    def conditional_solve(x, m, v, third):
        return _flat(_solve(((5+m*m, 1+x), (F(-2), 6+x*x)), ((v+x,), (m-x*x,))))
    if family == "C":
        if j == 0:
            return avg(lambda x, m, v, t: (m*m, v/(3+m*m)))
        if j == 1:
            return avg(lambda x, m, v, t: ((m-ey)**2, m*v))
        if j == 2:
            return avg(lambda x, m, v, t: (m*m, m*(2+x), (2+x)*m, (2+x)**2))
        if j == 3:
            return avg(conditional_solve)
        if j == 4:
            return avg(lambda x, m, v, t: (v, x*m, m, 2+t))
        if j == 5:
            return avg(lambda x, m, v, t: (m/(3+v), (m+x)**3))
        return avg(lambda x, m, v, t: (m*m, v*v-m**4))
    if j == 0:
        return avg(lambda x, m, v, t: (m*m, v/(4+m*m)), True)
    if j == 1:
        return avg(conditional_solve, True)
    if j == 2:
        qa = ((6+mean(lambda x, y: x*x, QJOINT), mean(lambda x, y: y, QJOINT)-1),
              (mean(lambda x, y: x, QJOINT)+2, 7+mean(lambda x, y: x*y, QJOINT)))
        return _flat(_solve(qa, b))
    if j == 3:
        qb = ((mean(lambda x, y: x*y+y, QJOINT),), (mean(lambda x, y: y*y-x, QJOINT),))
        return _flat(_solve(a, qb))
    fm, fs = avg(lambda x, m, v, t: (m, m*m), True)
    moving_square = avg(lambda x, m, v, t: (m*m,))[0]
    if j == 4:
        return (fm-ey, fs*moving_square)
    if j == 5:
        return avg(lambda x, m, v, t: (m*(1+m), m*x, v*(1+m), v*x), True)
    return (fs/(2+ey2), moving_square/(3+fm*fm))


def _close(actual, expected):
    return abs(actual-expected) <= ATOL + RTOL*max(F(1), abs(expected))


def _oracle_basis(case_id, probabilities):
    """Own three-step symmetric differences + Richardson, on legal simplex paths."""
    base = original_target(case_id, probabilities)
    slopes = []
    for cell in range(1, len(probabilities)):
        central = []
        for denominator in STEPS:
            h = min(probabilities)/denominator
            plus = tuple(p+h*(int(i == cell)-int(i == 0)) for i, p in enumerate(probabilities))
            minus = tuple(p-h*(int(i == cell)-int(i == 0)) for i, p in enumerate(probabilities))
            assert min(plus) > 0 and min(minus) > 0 and sum(plus) == sum(minus) == 1
            high, low = original_target(case_id, plus), original_target(case_id, minus)
            central.append(tuple((a-b)/(2*h) for a, b in zip(high, low)))
        coarse = tuple((4*b-a)/3 for a, b in zip(central[0], central[1]))
        fine = tuple((4*b-a)/3 for a, b in zip(central[1], central[2]))
        assert all(_close(a, b) for a, b in zip(coarse, fine)), (case_id, cell, coarse, fine)
        slopes.append(fine)
    anchor = tuple(-sum((probabilities[j]*slopes[j-1][k] for j in range(1, len(probabilities))), F(0))
                   for k in range(len(base)))
    values = (anchor, *(tuple(anchor[k]+row[k] for k in range(len(base))) for row in slopes))
    covariance = tuple(tuple(sum((p*row[i]*row[j] for p, row in zip(probabilities, values)), F(0))
                             for j in range(len(base))) for i in range(len(base)))
    return base, tuple(slopes), values, covariance


def full_manifest():
    rows = []
    for case_id in CASE_IDS:
        positive = case_id in POSITIVE_IDS
        expected, reason = ("PASS", "ordinary bounded smooth finite nonparametric target") if positive else (
            ("FAIL", "deliberately wrong actual candidate; good control must PASS") if case_id in MUTATION_IDS
            else (BOUNDARIES[case_id][0], BOUNDARIES[case_id][2]))
        rows.append({"id": case_id,
                     "expected": expected, "why_common_or_boundary": reason,
                     "input": frozen_input(case_id), "laws": _law_records(case_id),
                     "transformation": (TRANSFORMS[case_id[0]][int(case_id[1:])-1] if positive else reason),
                     "oracle": "original Fraction sums/conditional quotients/pivoted elimination; own full positive-cell symmetric differences and Richardson; centering/covariance/contrast",
                     "assumptions": "finite positive nonuniform laws; full nonparametric tangent except two declared known-block models; local denominators/nonsingularity/conditional overlap; iid declared only",
                     "difference_denominators": list(STEPS),
                     "comparison_rtol": str(RTOL), "comparison_atol": str(ATOL),
                     "fixed_contrast_row_major_prefix": list(CONTRAST)})
    return rows


def _canonical():
    return json.dumps(full_manifest(), sort_keys=True, separators=(",", ":"), allow_nan=False)


def test_case_registry_counts():
    """The registry builds one JSON-serialisable row per case; no candidates are produced."""
    assert [row["id"] for row in json.loads(_canonical())] == list(CASE_IDS)
    assert len(CASE_IDS) == len(set(CASE_IDS)) == 40
    assert len(POSITIVE_IDS) == 28


def test_oracle_only():
    """Independent controls only; no compiler, target evaluator, or candidate calls."""
    assert _solve(((F(0), F(2)), (F(3), F(4))), ((F(6),), (F(15),))) == ((F(1),), (F(3),))
    assert _solve(((F(2), F(0), F(0)), (F(0), F(3), F(0)), (F(0), F(0), F(4))),
                  ((F(6),), (F(12),), (F(20),))) == ((F(3),), (F(4),), (F(5),))
    with pytest.raises(ZeroDivisionError):
        _solve(((F(1), F(2)), (F(2), F(4))), ((F(1),), (F(2),)))
    # Selected roots are legal/simple/interior, but not rational, on BOTH laws.
    # The two restricted cases differ in which entire tangent block is removed.
    from autoeif.spec import ProblemSpec
    for case_id in UNSUPPORTED_IDS:
        ProblemSpec.from_dict(frozen_input(case_id))
    for weights in WEIGHTS:
        p = tuple(F(value, 17) for value in weights)
        square = 3 + sum((q*row[1] for q, row in zip(p, SUPPORT)), F(0))
        cube = 2 + sum((q*row[0]**2 for q, row in zip(p, SUPPORT)), F(0))
        assert 4 < square < 9 and 1 < cube < 27
        assert not any(n*n == square.numerator for n in range(square.numerator+1))
        assert not any(n**3 == cube.numerator for n in range(cube.numerator+1))
    for case_id in POSITIVE_IDS:
        for row in _law_records(case_id):
            probs = tuple(map(F, row["probs"]))
            target, slopes, values, covariance = _oracle_basis(case_id, probs)
            assert len(slopes) == 3 and len(values) == 4
            assert any(value != 0 for slope in slopes for value in slope)
            assert all(sum((p*value[k] for p, value in zip(probs, values)), F(0)) == 0
                       for k in range(len(target)))
            assert any(covariance[k][k] > 0 for k in range(len(target)))
    # Two mathematically different averaging measures must remain discriminable.
    p = tuple(F(v, 17) for v in WEIGHTS[0])
    assert original_target("C04", p) != original_target("F02", p)
    assert original_target("S01", p) != original_target("F03", p)
    assert original_target("S01", p) != original_target("F04", p)
    # Concrete mutation sensitivity is checked without consulting candidates.
    for case_id in ("L06", "S01", "C01", "F05"):
        _, slopes, values, _ = _oracle_basis(case_id, p)
        assert any(abs(row[0]) > ATOL for row in slopes)
        assert any(abs(row[0]-row[1]) > ATOL for row in values)


def _check_supported(case_id, spec, laws, result):
    from autoeif.bundle import spec_record
    from autoeif.ir import candidate_hash
    from autoeif.matrix_pipeline import replay_matrix_report
    from autoeif.numeric import eval_ir
    report = result.to_dict()
    assert result.status == "PASS", report
    assert report["source_spec"] == spec_record(spec)
    assert report["ordered_indices"] == [[i, j] for i in range(result.shape[0]) for j in range(result.shape[1])]
    replay_spec, nodes = replay_matrix_report(json.loads(json.dumps(report)))
    # Named-law/definition objects are maps, not ordered mathematical inputs.
    # Canonical report serialization may reorder their immutable storage tuples;
    # compare every source field while preserving all array/value/type details.
    replay_source = json.dumps(spec_record(replay_spec), sort_keys=True,
                               separators=(",", ":"), allow_nan=False)
    original_source = json.dumps(spec_record(spec), sort_keys=True,
                                 separators=(",", ":"), allow_nan=False)
    assert replay_source == original_source and len(nodes) == len(result.components)
    joint = report["joint_numerical_verification"]
    assert joint["status"] == "PASS" and joint["n_directions"] == 3*len(laws)
    assert len(joint["laws"]) == len(laws)
    for law, row in zip(laws, joint["laws"]):
        target, slopes, expected, covariance = _oracle_basis(case_id, law.probs)
        assert tuple(map(F, row["target_values"])) == target
        assert len(row["directions"]) == len(law.probs)-1
        columns = []
        for k, (child, node) in enumerate(zip(result.components, nodes)):
            assert candidate_hash(node) == child.candidate_sha
            params = {name: F(value) for name, value in row["candidate_parameters"][k].items()}
            assert params[child.spec.estimand.parameter_name] == target[k]
            columns.append(tuple(eval_ir(node, dict(zip(law.coords, point)), law, params, cache={})
                                 for point in law.support))
        actual = tuple(zip(*columns))
        for k in range(len(target)):
            assert sum((p*values[k] for p, values in zip(law.probs, actual)), F(0)) == 0
            assert F(row["candidate_means"][k]) == 0
            assert all(_close(values[k], expected[i][k]) for i, values in enumerate(actual))
            assert all(_close(actual[j][k]-actual[0][k], slopes[j-1][k]) for j in range(1, 4))
        assert all(_close(F(row["covariance"][i][j]), covariance[i][j])
                   for i in range(len(target)) for j in range(len(target)))
        coefficients = tuple(F(v) for v in CONTRAST[:len(target)])
        contrast = row["contrast"]
        assert F(contrast["target_value"]) == sum((c*v for c, v in zip(coefficients, target)), F(0))
        assert F(contrast["candidate_mean"]) == 0
        expected_variance = sum((coefficients[i]*coefficients[j]*covariance[i][j]
                                 for i in range(len(target)) for j in range(len(target))), F(0))
        assert _close(F(contrast["variance"]), expected_variance)
    assert report["formal_verification"]["status"] == "UNSUPPORTED"
    assert report["verdict"] == "NUMERICALLY_VERIFIED_ONLY"
    for flag in ("matrix_efficiency_established", "clt_established", "confidence_interval_validity_established"):
        assert report[flag] is False
    assert report["sampling_design_scope"]["design_validity_established"] is False
    if case_id.startswith("S") or case_id in ("C04", "F02", "F03", "F04"):
        assert report.get("source_domain_requirements"), report


def _check_m2_root_migration(case_id, spec, laws, result, tmp_path):
    """Selected-root cases pass numerically and refute a sign-flipped candidate.

    Independently bisect the original scalar equation using Fraction arithmetic;
    neither target_eval nor the symbolic/candidate evaluator supplies the oracle.
    """
    from autoeif.bundle import spec_record
    from autoeif.ir import Const, Mul
    from autoeif.matrix_pipeline import replay_matrix_report, run_matrix

    degree, offset = (2, 3) if case_id == "U_root_square" else (3, 2)
    report = result.to_dict()
    assert result.status == "PASS", report
    assert report["source_spec"] == spec_record(spec)
    replay_spec, nodes = replay_matrix_report(json.loads(json.dumps(report)))
    assert spec_record(replay_spec) == spec_record(spec) and len(nodes) == 2
    joint = report["joint_numerical_verification"]
    assert joint["status"] == "PASS" and joint["n_directions"] == 3 * len(laws)
    assert len(joint["laws"]) == len(laws)
    assert joint["exact_arithmetic"] is False
    assert result.numerical.exact_arithmetic is False
    tolerance = F(1, 10**25)
    for law, row in zip(laws, joint["laws"]):
        assert len(row["directions"]) == len(law.probs) - 1
        kernel = tuple(point[1] if degree == 2 else point[0]**2 for point in law.support)
        mean = sum((p * value for p, value in zip(law.probs, kernel)), F(0))
        radicand = offset + mean
        lo, hi = (F(2), F(3)) if degree == 2 else (F(1), F(3))
        for _ in range(180):
            midpoint = (lo + hi) / 2
            if midpoint**degree < radicand:
                lo = midpoint
            else:
                hi = midpoint
        reference_root = (lo + hi) / 2
        root_record, = row["target_evaluation"]["roots"]
        left, right = map(F, root_record["interval"])
        # Check the claimed root enclosure and nonzero Jacobian directly from
        # the ORIGINAL equation, not merely the presence of an interval field.
        assert 0 < left < right and left**degree <= radicand <= right**degree
        assert degree * left**(degree - 1) > 0
        assert abs(F(row["target_values"][0]) - reference_root) < tolerance
        cross = tuple(point[0] * point[1] for point in law.support)
        cross_mean = sum((p * value for p, value in zip(law.probs, cross)), F(0))
        assert F(row["target_values"][1]) == cross_mean
        expected = tuple(((value - mean) / (degree * reference_root**(degree - 1)),
                          product - cross_mean) for value, product in zip(kernel, cross))
        for index in range(2):
            actual = tuple(F(value["value"]) for value in row["candidate_values"][index])
            assert len(actual) == len(law.support)
            assert all(abs(value - target[index]) < tolerance
                       for value, target in zip(actual, expected))
            assert abs(F(row["candidate_means"][index])) < tolerance
            for other in range(2):
                covariance = sum((p * value[index] * value[other]
                                  for p, value in zip(law.probs, expected)), F(0))
                assert abs(F(row["covariance"][index][other]) - covariance) < tolerance
        for direction in row["directions"]:
            scores = tuple(map(F, direction["scores"]))
            for index in range(2):
                action = sum((p * value[index] * score
                              for p, value, score in zip(law.probs, expected, scores)), F(0))
                assert abs(F(direction["score_pairings"][index]) - action) < tolerance
        assert any(step["plus"]["roots"][0]["value"] != root_record["value"]
                   for direction in row["directions"] for step in direction["target_evaluations"])
    assert report["formal_verification"]["status"] == "UNSUPPORTED"
    assert report["verdict"] == "NUMERICALLY_VERIFIED_ONLY"
    for flag in ("matrix_efficiency_established", "clt_established", "confidence_interval_validity_established"):
        assert report[flag] is False
    wrong = run_matrix(spec, laws=(laws[0],), artifact_dir=tmp_path / "wrong-root",
                       candidate_overrides=(Mul((Const(-1), result.components[0].candidate_node)), None))
    assert wrong.status == "FAIL", wrong.to_dict()
    assert wrong.joint_numerical_verification["status"] == "FAIL"


@pytest.mark.parametrize("case_id", CASE_IDS, ids=CASE_IDS)
def test_registered_case(case_id, tmp_path):
    """Each registered case is exercised once."""
    from autoeif.matrix_pipeline import run_matrix
    from autoeif.spec import ProblemSpec, SpecError
    from autoeif.target import TargetError
    if case_id == "I_shape":
        with pytest.raises((SpecError, TargetError), match="linear_solve"):
            ProblemSpec.from_dict(frozen_input(case_id))
        return
    spec = ProblemSpec.from_dict(frozen_input(case_id))
    laws = frozen_laws(case_id)
    if case_id in MUTATION_IDS:
        from autoeif.ir import Add, Const, Mul
        base = {"W_sign": "L06", "W_scale": "S01", "W_center": "C01", "W_component": "F05"}[case_id]
        size = len(original_target(base, laws[0].probs))
        good = run_matrix(spec, laws=laws, artifact_dir=tmp_path / "good", fixed_contrast=CONTRAST[:size])
        _check_supported(base, spec, laws, good)
        node = good.components[0].candidate_node
        mutation = {"W_sign": lambda: Mul((Const(-1), node)),
                    "W_scale": lambda: Mul((Const(2), node)),
                    "W_center": lambda: Add((node, Const(1))),
                    "W_component": lambda: good.components[1].candidate_node}[case_id]()
        bad = run_matrix(spec, laws=laws, artifact_dir=tmp_path / "wrong",
                         candidate_overrides=(mutation,) + (None,)*(size-1),
                         fixed_contrast=CONTRAST[:size])
        assert bad.status == "FAIL", bad.to_dict()
        assert bad.joint_numerical_verification["status"] == "FAIL", bad.to_dict()
        return
    size = len(original_target(case_id, laws[0].probs)) if case_id in POSITIVE_IDS else None
    result = run_matrix(spec, laws=laws, artifact_dir=tmp_path,
                        fixed_contrast=CONTRAST[:size] if size is not None else None)
    if case_id in ("U_root_square", "U_root_cube"):
        _check_m2_root_migration(case_id, spec, laws, result, tmp_path)
        return
    if case_id in POSITIVE_IDS:
        _check_supported(case_id, spec, laws, result)
    else:
        expected, fragment, _ = BOUNDARIES[case_id]
        assert result.status == expected, result.to_dict()
        assert result.components == (), result.to_dict()
        assert fragment in result.error, result.to_dict()
