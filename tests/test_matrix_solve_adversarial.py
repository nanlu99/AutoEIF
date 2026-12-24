"""Six matrix-solve controls on exact finite nonparametric laws.

X/Y explicitly discrete; design absent (NOT_DECLARED), population-only
scope. No RNG (seed NOT_APPLICABLE). No restricted-model, 3D, formal,
efficiency, sampling-validity, CLT or CI claim. Maximum eleven public
run_matrix calls, each with at most four output entries and two supplied laws.

Common support: (X,Y)=(0,1),(0,3),(1,1),(1,3). Laws use probabilities
(1,2,3,4)/10 and (4,3,2,1)/10, both strictly positive and nonuniform.
Let A(P)=[[2+E X,E Y],[E X-1,3+E XY]],
B(P)=[[1+E Y^2,E XY],[E X-2E Y,3+E X^2]], and Qjoint weights=(3,1,2,4)/10.
These A are nonsymmetric and nondiagonal; determinant is positive on the
declared laws and sufficiently small legal perturbations. Both operands move
under P except where a fixed ingredient is explicitly declared.

ID | original target / transformation | expected outcome / independent oracle
01 | solve(A(P),B(P)), contrast=(2,-1,3,1) | PASS; direct moments/exact2Dsolve
02 | solve(T A T^-1,T B), T=[[1,2],[-1,1]], simultaneous X/Y rename+reorder
   | PASS; T solve(A,B), direct transformed moments and tangent linear algebra
03 | solve(E_Qjoint[A integrands],B(P)) versus moving A | both PASS, distinct
   | fixed A derivative zero; B remains moving, direct finite sums
04 | A=[[0,E(Y+1)],[E(1+X),E Y]], b=[E Y^2,1+E XY]
   | PASS despite zero leading pivot; direct sums/exact2Dsolve, both move
05 | E_Qx or E_Px solve([[2+m_P(X),1],[-1,3]],[v_P(X),m_P(X)+X]),
   m=E_P[Y|X],v=E_P[Y^2|X], Qx=(1/4,3/4)
   | both PASS, distinct; conditional quotient rule, original-scope solve
06 | target01 with sign, coefficient2, or off-diagonal-transpose candidates
   | baseline PASS; all three mutations FAIL without formula/oracle changes

Reference values come only from explicit finite sums and a small test-only
two-row exact solver. Derivative oracles solve A*dq=dB-dA*q, with dA/dB from
independent finite sums/conditional quotient rules, not symbolic differentiation
or compiler components. Full positive-cell directions determine each centered
per-cell influence value; covariance and contrasts use those independent values.
All original target/child bindings and replay comparisons stay enabled.
"""
from __future__ import annotations

import json
from fractions import Fraction as F

from test_matrix_pipeline_adversarial import _c, _expect, _op, _pow, _stack, _x

from autoeif.bundle import spec_record
from autoeif.ir import Const, Mul, candidate_hash
from autoeif.matrix_pipeline import replay_matrix_report, run_matrix
from autoeif.numeric import DiscreteLaw, eval_ir
from autoeif.spec import ProblemSpec
from autoeif.target import FixedLaw, Node, TargetProgram


def _laws():
    support = tuple(tuple(F(v) for v in row) for row in ((0, 1), (0, 3), (1, 1), (1, 3)))
    return tuple(DiscreteLaw(("X", "Y"), support, tuple(F(v, 10) for v in weights), label)
                 for weights, label in (((1, 2, 3, 4), "ascending"), ((4, 3, 2, 1), "descending")))


def _matrix(rows):
    return _stack(*(_c(v) for row in rows for v in row), shape=(len(rows), len(rows[0])))


def _ref(name):
    return Node("ref", name=name)


def _spec(body, definitions, *, coords=("X", "Y"), laws=()):
    program = TargetProgram(2, tuple(definitions), body, tuple(laws))
    return ProblemSpec.from_dict({
        "estimand": {"kind": "expression", "program": program.to_dict()},
        "model": {"kind": "nonparametric", "observation": list(coords),
                  "structured_assumptions": [{"kind": "discrete", "of": name} for name in coords]}})


def _generic_spec(*, fixed=False, transformed=False, renamed=False, zero_pivot=False):
    xname, yname = ("K", "V") if renamed else ("X", "Y")
    coords = ("V", "K") if renamed else ("X", "Y")
    x, y = _x(xname), _x(yname)
    if zero_pivot:
        a_entries = (_c(0), _op("add", y, _c(1)), _op("add", _c(1), x), y)
        b_entries, b_shape = (_pow(y, 2), _op("add", _c(1), _op("mul", x, y))), (2, 1)
    else:
        a_entries = (_op("add", _c(2), x), y, _op("sub", x, _c(1)),
                     _op("add", _c(3), _op("mul", x, y)))
        b_entries = (_op("add", _c(1), _pow(y, 2)), _op("mul", x, y),
                     _op("sub", x, _op("mul", _c(2), y)), _op("add", _c(3), _pow(x, 2)))
        b_shape = (2, 2)
    a = _expect(_stack(*a_entries, shape=(2, 2)), coords, law="Qjoint" if fixed else "P")
    b = _expect(_stack(*b_entries, shape=b_shape), coords)
    definitions = [("A", a), ("B", b)]
    lhs, rhs = _ref("A"), _ref("B")
    if transformed:
        definitions.extend((
            ("T", _matrix(((1, 2), (-1, 1)))),
            ("Tinverse", _matrix(((F(1, 3), F(-2, 3)), (F(1, 3), F(1, 3))))),
            ("left", _op("matmul", _op("matmul", _ref("T"), lhs), _ref("Tinverse"))),
            ("right", _op("matmul", _ref("T"), rhs))))
        lhs, rhs = _ref("left"), _ref("right")
    fixed_laws = ()
    if fixed:
        support = tuple((point[1], point[0]) if renamed else point for point in _laws()[0].support)
        fixed_laws = (FixedLaw("Qjoint", coords, support,
                               tuple(F(v, 10) for v in (3, 1, 2, 4))),)
    return _spec(_op("linear_solve", lhs, rhs), definitions, coords=coords, laws=fixed_laws)


def _solve2(a, b):
    """Independent exact two-row elimination, deliberately not cofactors."""
    a, b = [list(row) for row in a], [list(row) for row in b]
    if a[0][0] == 0:
        a.reverse()
        b.reverse()
    if a[0][0] == 0:
        raise ZeroDivisionError("singular independent 2D system")
    ratio = a[1][0] / a[0][0]
    pivot = a[1][1] - ratio * a[0][1]
    if pivot == 0:
        raise ZeroDivisionError("singular independent 2D system")
    lower = tuple((b[1][j] - ratio * b[0][j]) / pivot for j in range(len(b[0])))
    upper = tuple((b[0][j] - a[0][1] * lower[j]) / a[0][0] for j in range(len(b[0])))
    return upper, lower


def _matmul(a, b):
    return tuple(tuple(sum((a[i][r] * b[r][j] for r in range(len(b))), F(0))
                       for j in range(len(b[0]))) for i in range(len(a)))


def _subtract(a, b):
    return tuple(tuple(left - right for left, right in zip(arow, brow)) for arow, brow in zip(a, b))


def _flat(matrix):
    return tuple(value for row in matrix for value in row)


def _moments(law, which, weights=None, *, xname="X", yname="Y", zero_pivot=False):
    weights = law.probs if weights is None else weights
    result = None
    for point, p in zip(law.support, weights):
        obs = dict(zip(law.coords, point))
        x, y = obs[xname], obs[yname]
        if zero_pivot:
            values = (F(0), y + 1, 1 + x, y) if which == "A" else (y ** 2, 1 + x * y)
        else:
            values = ((2 + x, y, x - 1, 3 + x * y) if which == "A" else
                      (1 + y ** 2, x * y, x - 2 * y, 3 + x ** 2))
        if result is None:
            result = [F(0)] * len(values)
        for k, value in enumerate(values):
            result[k] += p * value
    columns = len(result) // 2
    return tuple(tuple(result[i * columns + j] for j in range(columns)) for i in range(2))


def _ingredients(law, dp=None, *, fixed=False, transformed=False, renamed=False, zero_pivot=False):
    names = {"xname": "K", "yname": "V"} if renamed else {}
    if fixed:
        a = (_moments(DiscreteLaw(law.coords, law.support, tuple(F(v, 10) for v in (3, 1, 2, 4))),
                      "A", zero_pivot=zero_pivot, **names) if dp is None else
             ((F(0), F(0)), (F(0), F(0))))
    else:
        a = _moments(law, "A", dp, zero_pivot=zero_pivot, **names)
    b = _moments(law, "B", dp, zero_pivot=zero_pivot, **names)
    if transformed:
        t = ((F(1), F(2)), (F(-1), F(1)))
        inverse = ((F(1, 3), F(-2, 3)), (F(1, 3), F(1, 3)))
        a, b = _matmul(_matmul(t, a), inverse), _matmul(t, b)
    return a, b


def _oracle(**options):
    def evaluate(law, dp=None):
        a, b = _ingredients(law, **options)
        value = _solve2(a, b)
        if dp is None:
            return _flat(value)
        da, db = _ingredients(law, dp, **options)
        return _flat(_solve2(a, _subtract(db, _matmul(da, value))))
    return evaluate


def _conditional_spec(fixed):
    m = Node("conditional_expectation", args=(_x("Y"),), given=("X",))
    v = Node("conditional_expectation", args=(_pow(_x("Y"), 2),), given=("X",))
    a = _stack(_op("add", _c(2), _ref("m")), _c(1), _c(-1), _c(3), shape=(2, 2))
    b = _stack(_ref("v"), _op("add", _ref("m"), _x("X")))
    body = _expect(_op("linear_solve", _ref("A"), _ref("B")), ("X",),
                   law="Qx" if fixed else "P")
    q = FixedLaw("Qx", ("X",), ((F(0),), (F(1),)), (F(1, 4), F(3, 4)))
    return _spec(body, (("m", m), ("v", v), ("A", a), ("B", b)), laws=(q,) if fixed else ())


def _conditional_oracle(fixed):
    def evaluate(law, dp=None):
        total = [F(0), F(0)]
        for x, qweight in ((F(0), F(1, 4)), (F(1), F(3, 4))):
            group = [(point[1], p, F(0) if dp is None else dp[i])
                     for i, (point, p) in enumerate(zip(law.support, law.probs)) if point[0] == x]
            mass = sum((p for _, p, _ in group), F(0))
            dm = sum((d for _, _, d in group), F(0))
            numerator = tuple(sum((p * y ** power for y, p, _ in group), F(0)) for power in (1, 2))
            derivative = tuple(sum((d * y ** power for y, _, d in group), F(0)) for power in (1, 2))
            mu, second = tuple(n / mass for n in numerator)
            dmu, dsecond = tuple((dn * mass - n * dm) / mass ** 2
                                for n, dn in zip(numerator, derivative))
            a = ((2 + mu, F(1)), (F(-1), F(3)))
            value = _solve2(a, ((second,), (mu + x,)))
            slope = _solve2(a, _subtract(((dsecond,), (dmu,)),
                                        _matmul(((dmu, F(0)), (F(0), F(0))), value)))
            weight = qweight if fixed else mass
            for k in range(2):
                total[k] += (weight * value[k][0] if dp is None else
                             weight * slope[k][0] + (F(0) if fixed else dm * value[k][0]))
        return tuple(total)
    return evaluate


def _reference_values(law, oracle):
    slopes = []
    for j in range(1, len(law.support)):
        dp = tuple(F(int(i == j) - int(i == 0)) for i in range(len(law.support)))
        slopes.append(oracle(law, dp))
    anchor = tuple(-sum((law.probs[j] * slopes[j - 1][k]
                         for j in range(1, len(law.support))), F(0)) for k in range(len(slopes[0])))
    return (anchor, *(tuple(anchor[k] + slope[k] for k in range(len(anchor))) for slope in slopes))


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _check(result, laws, oracle):
    report = result.to_dict()
    assert result.status == "PASS", report
    assert report["joint_numerical_verification"]["status"] == "PASS"
    assert report["joint_numerical_verification"]["n_directions"] == sum(len(law.support) - 1 for law in laws)
    assert len(report["joint_numerical_verification"]["laws"]) == len(laws)
    assert report["source_domain_requirements"]
    restored, nodes = replay_matrix_report(json.loads(json.dumps(report, sort_keys=True)))
    assert _canonical(spec_record(restored)) == _canonical(spec_record(result.spec))
    assert len(nodes) == len(result.components) == len(oracle(laws[0]))
    for law, row in zip(laws, report["joint_numerical_verification"]["laws"]):
        target, expected = oracle(law), _reference_values(law, oracle)
        assert tuple(map(F, row["target_values"])) == target
        assert tuple(map(F, row["candidate_means"])) == (F(0),) * len(target)
        assert len(row["directions"]) == len(law.support) - 1
        assert len(row["candidate_parameters"]) == len(target)
        for k, (child, node, stored_params) in enumerate(zip(result.components, nodes, row["candidate_parameters"])):
            assert candidate_hash(node) == child.candidate_sha
            params = {name: F(value) for name, value in stored_params.items()}
            assert params[child.spec.estimand.parameter_name] == target[k]
            cache = {}
            assert tuple(eval_ir(node, dict(zip(law.coords, point)), law, params, cache=cache)
                         for point in law.support) == tuple(value[k] for value in expected)
        covariance = tuple(tuple(sum((p * value[i] * value[j] for p, value in zip(law.probs, expected)), F(0))
                                 for j in range(len(target))) for i in range(len(target)))
        assert tuple(tuple(map(F, line)) for line in row["covariance"]) == covariance
        if result.fixed_contrast is not None:
            c = result.fixed_contrast
            assert F(row["contrast"]["target_value"]) == sum((v * z for v, z in zip(c, target)), F(0))
            assert F(row["contrast"]["candidate_mean"]) == 0
            assert F(row["contrast"]["variance"]) == sum(
                (c[i] * covariance[i][j] * c[j] for i in range(len(c)) for j in range(len(c))), F(0))
    assert report["formal_verification"]["status"] == "UNSUPPORTED"
    assert not report["sampling_design_scope"]["design_validity_established"]
    assert not report["matrix_efficiency_established"]
    assert not report["clt_established"] and not report["confidence_interval_validity_established"]
    return report


def test_01_generic_nonsymmetric_multiple_rhs_and_contrast(tmp_path):
    laws = _laws()
    assert all(_ingredients(law)[0][0][1] != _ingredients(law)[0][1][0] for law in laws)
    assert _ingredients(laws[0])[0] != _ingredients(laws[1])[0]
    assert _ingredients(laws[0])[1] != _ingredients(laws[1])[1]
    result = run_matrix(_generic_spec(), laws=laws, fixed_contrast=(2, -1, 3, 1), artifact_dir=tmp_path)
    assert result.fixed_contrast == (F(2), F(-1), F(3), F(1))
    assert result.to_dict()["fixed_contrast"] == ["2", "-1", "3", "1"]
    _check(result, laws, _oracle())


def test_02_feature_basis_change_with_coordinate_relabel_and_reordering(tmp_path):
    laws = tuple(DiscreteLaw(("V", "K"), tuple((point[1], point[0]) for point in law.support),
                              law.probs, law.label + "-renamed-reordered") for law in _laws())
    reference = _oracle(transformed=True, renamed=True)
    t = ((F(1), F(2)), (F(-1), F(1)))
    for old, renamed in zip(_laws(), laws):
        a, b = _ingredients(old)
        assert reference(renamed) == _flat(_matmul(t, _solve2(a, b)))
    result = run_matrix(_generic_spec(transformed=True, renamed=True), laws=laws, artifact_dir=tmp_path)
    _check(result, laws, reference)


def test_03_fixed_matrix_ingredient_stays_fixed_while_rhs_moves(tmp_path):
    laws = _laws()
    answers = []
    for fixed in (False, True):
        result = run_matrix(_generic_spec(fixed=fixed), laws=laws,
                            artifact_dir=tmp_path / ("fixed" if fixed else "moving"))
        report = _check(result, laws, _oracle(fixed=fixed))
        answers.append(report["joint_numerical_verification"]["laws"][0]["target_values"])
    assert _ingredients(laws[0], fixed=True)[0] == _ingredients(laws[1], fixed=True)[0]
    assert _ingredients(laws[0], fixed=True)[1] != _ingredients(laws[1], fixed=True)[1]
    assert answers[0] != answers[1]


def test_04_public_solve_with_zero_leading_pivot_needs_no_minor_assumption(tmp_path):
    laws = _laws()
    assert all(_ingredients(law, zero_pivot=True)[0][0][0] == 0 for law in laws)
    result = run_matrix(_generic_spec(zero_pivot=True), laws=laws, artifact_dir=tmp_path)
    report = _check(result, laws, _oracle(zero_pivot=True))
    assert all(row["condition"] == "det(A) != 0" for row in report["source_domain_requirements"])


def test_05_solve_under_fixed_and_moving_averages_keeps_conditional_p(tmp_path):
    laws = _laws()
    answers = []
    for fixed in (False, True):
        result = run_matrix(_conditional_spec(fixed), laws=laws,
                            artifact_dir=tmp_path / ("fixed" if fixed else "moving"))
        report = _check(result, laws, _conditional_oracle(fixed))
        assert report["source_domain_requirements"][0]["scopes"][0]["law"] == ("Qx" if fixed else "P")
        answers.append(report["joint_numerical_verification"]["laws"][0]["target_values"])
    assert answers[0] != answers[1]
    assert _conditional_oracle(True)(laws[0]) != _conditional_oracle(True)(laws[1])


def test_06_sign_coefficient_and_component_transpose_mutations_fail(tmp_path):
    laws, spec = _laws(), _generic_spec()
    baseline = run_matrix(spec, laws=laws, artifact_dir=tmp_path / "baseline")
    _check(baseline, laws, _oracle())
    expected = _reference_values(laws[0], _oracle())
    assert any(row[0] != 0 for row in expected)  # Sign/scale controls can fail.
    assert any(row[1] != row[2] for row in expected)  # Transpose is not accidental symmetry.
    _, nodes = replay_matrix_report(baseline.to_dict())
    overrides = (
        (Mul((Const(-1), nodes[0])), None, None, None),
        (Mul((Const(2), nodes[0])), None, None, None),
        (nodes[0], nodes[2], nodes[1], nodes[3]),
    )
    for label, candidates in zip(("sign", "coefficient", "transpose"), overrides):
        result = run_matrix(spec, laws=laws, candidate_overrides=candidates, artifact_dir=tmp_path / label)
        assert result.status == "FAIL", result.to_dict()
        assert result.to_dict()["joint_numerical_verification"]["status"] == "FAIL"
