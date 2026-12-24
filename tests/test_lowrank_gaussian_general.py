"""Independent Gaussian log-density/path checks beyond the 2x2/rank-1 cases."""
from __future__ import annotations

import copy
from fractions import Fraction as F

import pytest
import sympy as sp

from autoeif import lowrank_gaussian as lg
from autoeif.ir import Add, Const, Mul, Obs
from autoeif.target import Node, TargetProgram


def _rows(matrix):
    return tuple(tuple(F(str(value)) for value in row) for row in matrix.tolist())


def _matrix(rows):
    return sp.Matrix([[sp.Rational(str(value)) for value in row] for row in rows])


def _fixture(m=3, n=4, rank=2, **changes):
    names = tuple(f"Y{i}{j}" for i in range(m) for j in range(n))
    left = sp.Matrix(m, rank, lambda i, j: int(i == j) if i < rank else i + j + 1)
    right = sp.Matrix(rank, n, lambda i, j: (2 if i == j else 1) if j < rank else i + j + 1)
    mean = left * right
    v = sp.Matrix([(-1) ** i * (i + 1) for i in range(m * n)])
    sigma = sp.eye(m * n) + v * v.T
    data = dict(shape=(m, n), rank=rank,
                entry_layout=tuple((name, divmod(k, n)) for k, name in enumerate(names)),
                known_covariance=_rows(sigma))
    model = lg.LowRankGaussianModel(**(data | changes))
    point = lg.LowRankGaussianPoint(_rows(mean))
    body = Node("expectation", args=(Node("stack", shape=(m, n), args=tuple(
        Node("coord", name=name) for name in names)),), over=names)
    return model, point, TargetProgram(2, (), body), mean, sigma


def _decode(nodes, names, mean):
    """Independent affine IR reader; does not use production moment helpers."""
    y = dict(zip(names, sp.symbols(" ".join(names), seq=True)))

    def expression(node):
        if isinstance(node, Const):
            return sp.Rational(node.value.numerator, node.value.denominator)
        if isinstance(node, Obs):
            return y[node.name]
        if isinstance(node, Add):
            return sum((expression(child) for child in node.args), sp.Integer(0))
        if isinstance(node, Mul):
            return sp.prod(expression(child) for child in node.args)
        raise AssertionError(f"Unexpected IR node {type(node)}")

    coefficients = []
    for node in nodes:
        value = sp.expand(expression(node))
        polynomial = sp.Poly(value, *y.values())
        assert polynomial.total_degree() <= 1
        assert value.subs(dict(zip(y.values(), list(mean)))) == 0
        coefficients.append([polynomial.coeff_monomial(symbol) for symbol in y.values()])
    return sp.Matrix(coefficients)


def _chart_paths(mean, rank, rows, cols):
    """Build literal rank-preserving source paths, independently of production B."""
    m, n = mean.shape
    permuted = mean.extract(rows, cols)
    a, right, bottom = permuted[:rank, :rank], permuted[:rank, rank:], permuted[rank:, :rank]
    t = sp.Symbol("t", real=True)
    indices = [(i, j) for i in range(rank) for j in range(rank)]
    indices += [(i, j) for i in range(rank) for j in range(rank, n)]
    indices += [(i, j) for i in range(rank, m) for j in range(rank)]
    paths = []
    for i, j in indices:
        at, rt, st = a.copy(), right.copy(), bottom.copy()
        if i < rank and j < rank:
            at[i, j] += t
        elif i < rank:
            rt[i, j - rank] += t
        else:
            st[i - rank, j] += t
        # This construction retains exact rank on its open pivot neighborhood.
        chart = at.row_join(rt).col_join(st.row_join(st * at.inv() * rt))
        path = sp.zeros(m, n)
        for u in range(m):
            for v in range(n):
                path[rows[u], cols[v]] = chart[u, v]
        assert path.subs(t, 0) == mean
        assert path.subs(t, sp.Rational(1, 13)).rank() == rank
        paths.append(path)
    return t, paths


def _source_value(program, mean, names):
    """Evaluate this test's original AST on each actual matrix-mean path.

    No compiler derivative, component lowering, candidate, or production target
    evaluator is consulted. The fixtures use only expectations of coordinates.
    """
    definitions = dict(program.definitions)
    coordinates = dict(zip(names, list(mean)))

    def visit(node):
        if node.op == "ref":
            return visit(definitions[node.name])
        if node.op == "const":
            return sp.Rational(str(node.value))
        if node.op == "coord":
            return coordinates[node.name]
        if node.op == "expectation":
            assert node.over == names and node.law == "P"
            return visit(node.args[0])
        args = [visit(arg) for arg in node.args]
        if node.op == "stack":
            return sp.Matrix(*node.shape, args)
        if node.op == "transpose":
            return args[0].T
        if node.op == "matmul":
            return args[0] * args[1]
        if node.op == "trace":
            return sp.trace(args[0])
        if node.op == "mul":
            return sp.prod(args)
        if node.op == "add":
            return sum(args)
        if node.op == "linear_solve":
            return args[0].inv() * args[1]
        if node.op == "outer":
            return args[0] * args[1].T
        raise AssertionError(node.op)

    return visit(program.body)


def _check_independently(program, model, point, mean, sigma):
    result = lg.derive_lowrank_gaussian(program, model, point)
    names = tuple(name for name, _ in model.entry_layout)
    actual = _decode(result.candidates, names, mean)
    retained = _decode(result.retained_derivatives, names, mean)
    t, paths = _chart_paths(mean, model.rank, model.row_permutation, model.column_permutation)
    y = sp.Matrix(sp.symbols(" ".join(names), seq=True))
    precision = sigma.inv()
    scores, derivatives, basis = [], [], []
    for path in paths:
        vector = sp.Matrix(list(path))
        # Normalization is independent of the mean because Sigma is fixed.
        log_density = -((y - vector).T * precision * (y - vector))[0] / 2
        score = sp.diff(log_density, t).subs(t, 0).expand()
        score_row = sp.Matrix([[score.diff(value) for value in y]])
        assert sp.expand(score.subs(dict(zip(y, list(mean))))) == 0
        scores.append(score_row)
        target = _source_value(program, path, names)
        target_vector = sp.Matrix(list(target)) if isinstance(target, sp.MatrixBase) else sp.Matrix([target])
        derivatives.append(target_vector.diff(t).subs(t, 0))
        basis.append(vector.diff(t).subs(t, 0))
    score_matrix = sp.Matrix.vstack(*scores)
    tangent = sp.Matrix.hstack(*basis)
    derivative = sp.Matrix.hstack(*derivatives)
    gram = score_matrix * sigma * score_matrix.T
    # Representation alone is insufficient: independently solve for score-span membership.
    expected = derivative * gram.inv() * score_matrix
    assert actual == expected
    assert actual * sigma * score_matrix.T == derivative
    assert retained * tangent == derivative
    assert _matrix(result.to_dict()["coefficient_contract"]["tangent_basis"]) == tangent
    assert _matrix(result.to_dict()["coefficient_contract"]["candidate_covariance"]) == actual * sigma * actual.T
    return result, actual, tangent, score_matrix


@pytest.mark.parametrize("m,n,rank", [(2, 3, 1), (3, 4, 2), (4, 3, 2), (3, 3, 3), (1, 4, 1), (4, 1, 1)])
def test_general_dimensions_and_rank_with_independent_gaussian_density(m, n, rank):
    model, point, program, mean, sigma = _fixture(m, n, rank)
    result, _, _, _ = _check_independently(program, model, point, mean, sigma)
    record = result.to_dict()
    assert result.status == "NUMERICALLY_VERIFIED_ONLY"
    assert record["chart"]["dimension"] == rank * (m + n - rank)
    assert record["formal_verification"]["status"] == "UNSUPPORTED"
    assert record["trusted_compilation"]["status"] == "TRUSTED_SYMBOLIC"
    assert all(record["checks"].values())
    assert lg.replay_lowrank_gaussian_report(record).to_dict() == record


def test_rectangular_composed_trace_product_has_original_target_derivative():
    model, point, mean_program, mean, sigma = _fixture()
    reference = Node("ref", name="M")
    gram = Node("matmul", args=(Node("transpose", args=(reference,)), reference))
    energy = Node("trace", args=(gram,))
    program = TargetProgram(2, (("M", mean_program.body),), Node("mul", args=(energy, energy)))
    result, _, _, _ = _check_independently(program, model, point, mean, sigma)
    assert result.to_dict()["target_value"] == [str(sp.trace(mean.T * mean) ** 2)]


def test_linear_contrasts_outer_and_full_rank_solve():
    model, point, mean_program, mean, sigma = _fixture(3, 3, 3)
    vector = Node("stack", shape=(3, 1), args=tuple(Node("const", value=F(v)) for v in (1, -2, 3)))
    solved = Node("linear_solve", args=(mean_program.body, vector))
    outer = TargetProgram(2, (), Node("outer", args=(solved, solved)))
    _check_independently(outer, model, point, mean, sigma)
    contrast = TargetProgram(2, (), Node("matmul", args=(Node("transpose", args=(vector,)), mean_program.body)))
    result, actual, _, _ = _check_independently(contrast, model, point, mean, sigma)
    retained = _decode(result.retained_derivatives, tuple(name for name, _ in model.entry_layout), mean)
    assert actual == retained  # Full rank: the tangent is the whole mean space.


def test_nonsingular_normal_equations_move_both_matrix_and_rhs():
    model, point, mean_program, mean, sigma = _fixture(3, 2, 2)
    reference = Node("ref", name="M")
    transpose = Node("transpose", args=(reference,))
    response = Node("stack", shape=(3, 1), args=tuple(Node("const", value=F(v)) for v in (1, -1, 2)))
    gram = Node("matmul", args=(transpose, reference))
    rhs = Node("matmul", args=(transpose, response))
    program = TargetProgram(2, (("M", mean_program.body),), Node("linear_solve", args=(gram, rhs)))
    _check_independently(program, model, point, mean, sigma)
    t = sp.Symbol("t", real=True)
    direction = sp.zeros(3, 2)
    direction[0, 0] = 1
    moving = mean + t * direction
    outcome = sp.Matrix([1, -1, 2])
    actual = (moving.T * moving).inv() * moving.T * outcome
    frozen_rhs = (moving.T * moving).inv() * mean.T * outcome
    assert actual.diff(t).subs(t, 0) != frozen_rhs.diff(t).subs(t, 0)


def test_nonisotropic_metric_control_would_accept_wrong_frobenius_if_only_derivative_checked():
    model, point, program, mean, sigma = _fixture()
    _, actual, basis, scores = _check_independently(program, model, point, mean, sigma)
    wrong = basis * (basis.T * basis).inv() * basis.T
    assert wrong * sigma * scores.T == basis  # Deliberate wrong candidate passes derivative pairing.
    assert wrong != actual
    null = basis.T.nullspace()
    assert any(wrong * sigma * normal != sp.zeros(mean.rows * mean.cols, 1) for normal in null)
    loss = (wrong - actual) * sigma * (wrong - actual).T
    assert wrong * sigma * wrong.T == actual * sigma * actual.T + loss
    assert any(loss[i, i] > 0 for i in range(loss.rows))


def test_rechart_changes_coordinates_without_changing_candidate():
    model, point, program, _, _ = _fixture()
    base = lg.derive_lowrank_gaussian(program, model, point)
    alternate, _, _, _, _ = _fixture(row_permutation=(2, 1, 0), column_permutation=(3, 0, 1, 2))
    other = lg.derive_lowrank_gaussian(program, alternate, point)
    assert base.candidates == other.candidates
    assert base.to_dict()["coefficient_contract"]["tangent_basis"] != other.to_dict()["coefficient_contract"]["tangent_basis"]


def test_observation_reordering_transforms_noise_and_mean_together():
    model, point, program, mean, sigma = _fixture()
    base = lg.derive_lowrank_gaussian(program, model, point)
    rows, cols = (2, 0, 1), (3, 1, 0, 2)
    order = [4 * i + j for i in rows for j in cols]
    reordered_mean = mean.extract(rows, cols)
    reordered_sigma = sigma.extract(order, order)
    reordered_model, _, reordered_program, _, _ = _fixture(known_covariance=_rows(reordered_sigma))
    other = lg.derive_lowrank_gaussian(reordered_program, reordered_model,
                                      lg.LowRankGaussianPoint(_rows(reordered_mean)))
    original_c = _matrix(base.to_dict()["coefficient_contract"]["candidate_coefficients"])
    transformed_c = _matrix(other.to_dict()["coefficient_contract"]["candidate_coefficients"])
    assert transformed_c == original_c.extract(order, order)


@pytest.mark.parametrize("field", ["candidate_coefficients", "retained_derivative_coefficients", "tangent_basis",
                                   "noise_covariance", "span_weights", "target_jacobian"])
def test_replay_rejects_mutated_coefficient_contract_even_after_rehash(field):
    model, point, program, _, _ = _fixture(2, 3, 1)
    record = copy.deepcopy(lg.derive_lowrank_gaussian(program, model, point).to_dict())
    record["coefficient_contract"][field][0][0] = "1234567"
    record["coefficient_contract_sha256"] = lg._digest(record["coefficient_contract"])
    record["record_sha256"] = lg._digest({k: v for k, v in record.items() if k != "record_sha256"})
    with pytest.raises(ValueError, match="binding mismatch"):
        lg.replay_lowrank_gaussian_report(record)


def test_actual_emitted_ir_mutant_is_rejected(monkeypatch):
    model, point, program, _, _ = _fixture(2, 3, 1)
    original = lg._affine_ir

    def wrong(row, names, mean):
        return Add((original(row, names, mean), Const(F(1))))

    monkeypatch.setattr(lg, "_affine_ir", wrong)
    with pytest.raises(ValueError, match="moment binding failed"):
        lg.derive_lowrank_gaussian(program, model, point)


@pytest.mark.parametrize("scheme", ["matrix_completion", "adaptive_entry", "unknown"])
def test_unsupported_observation_mechanisms_are_not_iid_gaussian(scheme):
    with pytest.raises(ValueError, match="fully_observed"):
        _fixture(observation_scheme=scheme)


@pytest.mark.parametrize("failure", ["rank_loss", "excess_rank", "bad_pivot", "wrong_shape", "float"])
def test_invalid_points_fail_before_any_verification_claim(failure):
    model, point, program, mean, _ = _fixture()
    if failure == "rank_loss":
        bad = sp.zeros(3, 4)
    elif failure == "excess_rank":
        bad = mean.copy()
        bad[2, 3] += 1
    elif failure == "bad_pivot":
        bad = mean.copy()
        bad[0, :] = sp.zeros(1, 4)
    elif failure == "wrong_shape":
        bad = mean[:2, :]
    else:
        with pytest.raises(ValueError, match="float"):
            lg.LowRankGaussianPoint(((1.0,),))
        return
    with pytest.raises(ValueError, match="rank|pivot|shape"):
        lg.derive_lowrank_gaussian(program, model, lg.LowRankGaussianPoint(_rows(bad)))


@pytest.mark.parametrize("kind", ["singular", "indefinite", "asymmetric", "wrong_size"])
def test_invalid_known_noise_fails(kind):
    sigma = sp.eye(12)
    if kind == "singular":
        sigma[0, 0] = 0
    elif kind == "indefinite":
        sigma[0, 0] = -1
    elif kind == "asymmetric":
        sigma[0, 1] = 1
    else:
        sigma = sp.eye(11)
    with pytest.raises(ValueError, match="SPD|covariance"):
        _fixture(known_covariance=_rows(sigma))


def test_no_silent_gaussian_second_moment_or_foreign_coordinate_semantics():
    model, point, _, _, _ = _fixture()
    names = tuple(name for name, _ in model.entry_layout)
    square = Node("pow", args=(Node("coord", name=names[0]),), power=2)
    with pytest.raises(ValueError, match="affine"):
        lg.derive_lowrank_gaussian(TargetProgram(2, (), Node("expectation", args=(square,), over=names)), model, point)
    foreign = Node("expectation", args=(Node("coord", name="foreign"),), over=names)
    with pytest.raises(ValueError, match="model coordinates"):
        lg.derive_lowrank_gaussian(TargetProgram(2, (), foreign), model, point)


def test_nonaffine_expectation_refuses_before_polynomial_expansion(monkeypatch):
    model, point, _, _, _ = _fixture()
    names = tuple(name for name, _ in model.entry_layout)
    total = Node("add", args=tuple(Node("coord", name=name) for name in names))
    nonlinear = Node("pow", args=(total,), power=8)
    program = TargetProgram(2, (), Node("expectation", args=(nonlinear,), over=names))

    def forbidden_expansion(*args, **kwargs):
        raise AssertionError("a rejected nonaffine expectation must not reach Poly expansion")

    monkeypatch.setattr(lg.sp, "Poly", forbidden_expansion)
    with pytest.raises(ValueError, match="structurally affine"):
        lg.derive_lowrank_gaussian(program, model, point)


def test_bounded_constructor_cancellation_preserves_affine_expectation():
    model, point, _, _, _ = _fixture()
    names = tuple(name for name, _ in model.entry_layout)
    coordinate = Node("coord", name=names[0])
    square = Node("pow", args=(coordinate,), power=2)
    body = Node("add", args=(Node("sub", args=(square, square)), coordinate))
    program = TargetProgram(2, (), Node("expectation", args=(body,), over=names))
    record = lg.derive_lowrank_gaussian(program, model, point).to_dict()
    assert record["target_value"] == [str(point.mean[0][0])]
    assert record["coefficient_contract"]["target_jacobian"] == [["1"] + ["0"] * 11]


def test_admitted_large_fraction_has_identical_string_and_python_roundtrip():
    model, _, program, _, _ = _fixture(1, 1, 1)
    value = F((1 << 900) + 1, (1 << 899) + 1)
    point = lg.LowRankGaussianPoint(((value,),))
    assert point == lg.LowRankGaussianPoint(((str(value),),))
    result = lg.derive_lowrank_gaussian(program, model, point)
    assert lg.replay_lowrank_gaussian_report(result.to_dict()).to_dict() == result.to_dict()
    with pytest.raises(ValueError, match="1024-bit"):
        lg.LowRankGaussianPoint(((1 << 1024,),))


def test_singular_domain_is_not_erased_by_trace_or_zero_multiplication():
    model, point, _, _, _ = _fixture()
    singular = Node("div", args=(Node("const", value=F(1)), Node("const", value=F(0))))
    matrix = Node("stack", shape=(2, 2), args=(Node("const"), singular, Node("const"), Node("const")))
    for body in (Node("trace", args=(matrix,)), Node("mul", args=(Node("const"), singular))):
        with pytest.raises(ValueError, match="denominator is zero"):
            lg.derive_lowrank_gaussian(TargetProgram(2, (), body), model, point)


def test_changed_evaluation_point_cannot_reuse_existing_record():
    model, point, program, _, _ = _fixture(2, 3, 1)
    record = lg.derive_lowrank_gaussian(program, model, point).to_dict()
    record["point"]["mean"] = [[str(2 * F(v)) for v in row] for row in record["point"]["mean"]]
    record["point_sha256"] = lg._digest(record["point"])
    record["record_sha256"] = lg._digest({k: v for k, v in record.items() if k != "record_sha256"})
    with pytest.raises(ValueError, match="binding mismatch"):
        lg.replay_lowrank_gaussian_report(record)
