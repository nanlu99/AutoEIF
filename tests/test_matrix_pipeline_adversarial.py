"""Twelve matrix-pipeline controls on exact finite probability tables.

All controls use exact finite
probability tables, no RNG (seed: NOT_APPLICABLE), and the unrestricted
nonparametric model unless a refusal is the purpose. Coordinates are explicitly
discrete; sampling design is absent except control 08's declared adaptive design
and population-derivative request. No design, efficiency, CLT or CI proof is
expected. Independent oracles below are direct finite sums/quotient rules on
the original target, never component expansion or a candidate derivative.

ID | target / parameters | transformation | expected support / exact oracle
01 | E stack(X,Y,XY,X^2), 2x2 | rename and reorder coordinates | PASS; sums
02 | A=E outer((X,Y),(X,Y)), B=[[1,2],[3,1]] | AB versus BA | PASS; matrix sums
03 | E stack(X,Y,XY,X^2+Y), 2x2 | nonsymmetric transpose | PASS; transposed sums
04 | E_P/E_Q stack(E_P[Y|X],E_P[Y^2|X]), Q(X)=(1/4,3/4)
   | moving versus fixed outer law | PASS; explicit conditional quotient rule
05 | E outer(z,z) versus outer(E z,E z), z=(X,Y)
   | moment versus product of means | PASS; different direct finite sums
06 | E stack(X,X^2), X=0..6, weights=(1,2,3,4,5,6,7)/28
   | all seven positive cells | PASS; six spanning directions, exact slopes
07 | E stack(X,2X+Y), contrast=(2,-3) | joint covariance/contrast
   | PASS; E[phi phi^T]-E[phi]E[phi]^T and exact quadratic form
08 | E stack(X,Y), adaptive/history + population_derivative declarations
   | mutate source/model/design/request/child order | replay REFUSES each
09 | E stack(X,Y) | negate, add constant, swap one component candidate
   | FAIL; exact full-support derivative/centering negative controls
10 | stack(X,1/0,Y,XY), 2x2 | eager undefined off-diagonal operand
   | NOT PASS; original source remains undefined before scalar projection
11 | scalar E[X] and incompatible matrix shapes | shape/domain boundaries
   | scalar UNSUPPORTED; invalid shape rejected by existing typed grammar
12 | E stack(X,Y) | factorized model and inexact scalar-root entry
   | UNSUPPORTED; finite nonparametric exact-only scope, no guarantee upgrade

Common four-cell law: (X,Y)=(0,0),(0,2),(1,0),(1,2), probabilities
(1,2,3,4)/10. Legal score directions span every positive cell using one anchor.
Only these 12 named controls are declared; mutation loops are subchecks, not
additional scientific cases.

Supported selected-root interval evaluation does not license unjustified
formal/model guarantees: control 12 keeps the restricted-model refusal and
checks the constant-sqrt(2) subcheck as a positive enclosure/zero-gradient/replay
control.
"""
from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from fractions import Fraction as F

import pytest

from autoeif.bundle import spec_record
from autoeif.ir import Add, Const, Mul, candidate_hash
from autoeif.matrix_pipeline import replay_matrix_report, run_matrix
from autoeif.numeric import DiscreteLaw, eval_ir, law_scalars
from autoeif.spec import ProblemSpec, SpecError
from autoeif.target import FixedLaw, Node, TargetError, TargetProgram


def _x(name):
    return Node("coord", name=name)


def _c(value):
    return Node("const", value=F(value))


def _op(op, *args):
    return Node(op, args=tuple(args))


def _pow(body, power):
    return Node("pow", args=(body,), power=power)


def _stack(*entries, shape=(2, 1)):
    return Node("stack", args=tuple(entries), shape=shape)


def _expect(body, over=("X", "Y"), law="P"):
    return Node("expectation", args=(body,), over=tuple(over), law=law)


def _spec(body, *, coords=("X", "Y"), fixed=(), design=None, request=None):
    source = {"estimand": {"kind": "expression", "program":
                           TargetProgram(2, (), body, tuple(fixed)).to_dict()},
              "model": {"kind": "nonparametric", "observation": list(coords),
                        "structured_assumptions": [{"kind": "discrete", "of": name}
                                                   for name in coords]}}
    if design is not None:
        source["sampling_design"] = design
    if request is not None:
        source["inference_request"] = request
    return ProblemSpec.from_dict(source)


def _law(coords=("X", "Y")):
    return DiscreteLaw(tuple(coords), tuple(tuple(F(v) for v in row) for row in
                                           ((0, 0), (0, 2), (1, 0), (1, 2))),
                       (F(1, 10), F(2, 10), F(3, 10), F(4, 10)), "four-positive-cells")


def _sum_features(law, features, dp=None):
    """Direct original integrand sums; dp supplies an exact probability slope."""
    weights = law.probs if dp is None else dp
    rows = [features(dict(zip(law.coords, point))) for point in law.support]
    return tuple(sum((p * row[k] for p, row in zip(weights, rows)), F(0))
                 for k in range(len(rows[0])))


def _linear(features):
    return lambda law, dp=None: _sum_features(law, features, dp)


def _decode(values):
    return tuple(F(value) for value in values)


def _check(result, law, oracle):
    """Compare public output and replayed actual candidates to a direct oracle.

    Direction j changes probability j by +t and anchor probability by -t.
    Full-support slopes and centering uniquely determine the finite-law IF;
    that oracle, not a compiler derivative, supplies the covariance reference.
    """
    report = result.to_dict()
    assert result.status == "PASS", report
    target = oracle(law)
    assert len(result.components) == len(target)
    assert report["source_spec"] == spec_record(result.spec)
    assert report["ordered_indices"] == [[i, j] for i in range(result.shape[0])
                                         for j in range(result.shape[1])]
    joint = report["joint_numerical_verification"]
    assert joint["status"] == "PASS"
    assert joint["n_directions"] == len(law.support) - 1
    assert len(joint["laws"]) == 1
    row = joint["laws"][0]
    assert _decode(row["target_values"]) == target
    assert _decode(row["candidate_means"]) == (F(0),) * len(target)
    slopes = []
    for j in range(1, len(law.support)):
        dp = tuple(F(int(i == j) - int(i == 0)) for i in range(len(law.support)))
        slopes.append(oracle(law, dp))
    anchor = tuple(-sum((law.probs[j] * slopes[j - 1][k]
                         for j in range(1, len(law.support))), F(0))
                   for k in range(len(target)))
    expected = (anchor, *(tuple(anchor[k] + slope[k] for k in range(len(target)))
                          for slope in slopes))
    replay_spec, nodes = replay_matrix_report(json.loads(json.dumps(report)))
    assert replay_spec == result.spec
    assert len(nodes) == len(target)
    observed_columns = []
    for k, (child, node) in enumerate(zip(result.components, nodes)):
        assert candidate_hash(node) == child.candidate_sha
        params = law_scalars(child.spec, law, target[k])
        cache = {}  # Never share a child parameter/cache binding with a sibling.
        observed_columns.append(tuple(eval_ir(node, dict(zip(law.coords, point)), law,
                                              params=params, cache=cache)
                                      for point in law.support))
    assert tuple(zip(*observed_columns)) == expected
    means = tuple(sum((p * row[k] for p, row in zip(law.probs, expected)), F(0))
                  for k in range(len(target)))
    covariance = tuple(tuple(sum((p * row[i] * row[j]
                                 for p, row in zip(law.probs, expected)), F(0))
                             - means[i] * means[j] for j in range(len(target)))
                       for i in range(len(target)))
    assert tuple(_decode(line) for line in row["covariance"]) == covariance
    assert report["formal_verification"]["status"] == "UNSUPPORTED"
    for flag in ("matrix_efficiency_established", "clt_established",
                 "confidence_interval_validity_established"):
        assert report[flag] is False
    return row, expected, covariance


def test_01_renamed_reordered_coordinates_preserve_row_major_oracle(tmp_path):
    law = _law()
    features = lambda o: (o["X"], o["Y"], o["X"] * o["Y"], o["X"] ** 2)
    body = _expect(_stack(_x("X"), _x("Y"), _op("mul", _x("X"), _x("Y")),
                          _pow(_x("X"), 2), shape=(2, 2)))
    original = run_matrix(_spec(body), laws=(law,), artifact_dir=tmp_path / "original")
    _check(original, law, _linear(features))
    # Reverse actual coordinate order, not merely its display label.
    renamed_law = DiscreteLaw(("V", "K"), tuple((p[1], p[0]) for p in law.support),
                              law.probs, "renamed-reordered")
    renamed = _expect(_stack(_x("K"), _x("V"), _op("mul", _x("K"), _x("V")),
                             _pow(_x("K"), 2), shape=(2, 2)), ("V", "K"))
    result = run_matrix(_spec(renamed, coords=("V", "K")), laws=(renamed_law,),
                        artifact_dir=tmp_path / "renamed")
    _check(result, renamed_law,
           _linear(lambda o: (o["K"], o["V"], o["K"] * o["V"], o["K"] ** 2)))


def test_02_matmul_does_not_commute_nonsymmetric_fixed_matrix(tmp_path):
    law = _law()
    z = _stack(_x("X"), _x("Y"))
    a = _expect(_op("outer", z, z))
    b = _stack(*(_c(k) for k in (1, 2, 3, 1)), shape=(2, 2))
    moment = _linear(lambda o: (o["X"] ** 2, o["X"] * o["Y"],
                                o["Y"] * o["X"], o["Y"] ** 2))

    def oracle(left):
        def values(law, dp=None):
            a, b, c, d = moment(law, dp)
            return ((a + 3 * b, 2 * a + b, c + 3 * d, 2 * c + d) if left else
                    (a + 2 * c, b + 2 * d, 3 * a + c, 3 * b + d))
        return values

    results = []
    for name, operands, reference in (("ab", (a, b), oracle(True)),
                                       ("ba", (b, a), oracle(False))):
        result = run_matrix(_spec(_op("matmul", *operands)), laws=(law,),
                            artifact_dir=tmp_path / name)
        _check(result, law, reference)
        results.append(reference(law))
    assert results[0] != results[1]


def test_03_nonsymmetric_transpose_preserves_operand_order(tmp_path):
    body = _expect(_stack(_x("X"), _x("Y"), _op("mul", _x("X"), _x("Y")),
                          _op("add", _pow(_x("X"), 2), _x("Y")), shape=(2, 2)))
    law = _law()
    result = run_matrix(_spec(_op("transpose", body)), laws=(law,), artifact_dir=tmp_path)
    _check(result, law, _linear(lambda o: (o["X"], o["X"] * o["Y"],
                                          o["Y"], o["X"] ** 2 + o["Y"])))


def _conditional_oracle(fixed):
    def values(law, dp=None):
        total = [F(0), F(0)]
        for x, q in ((F(0), F(1, 4)), (F(1), F(3, 4))):
            group = [(point, p, F(0) if dp is None else dp[i])
                     for i, (point, p) in enumerate(zip(law.support, law.probs))
                     if point[0] == x]
            mass = sum((p for _, p, _ in group), F(0))
            dm = sum((d for _, _, d in group), F(0))
            for k, power in enumerate((1, 2)):
                num = sum((p * point[1] ** power for point, p, _ in group), F(0))
                dn = sum((d * point[1] ** power for point, _, d in group), F(0))
                conditional = num / mass
                weight = q if fixed else mass
                total[k] += (weight * conditional if dp is None else
                             weight * (dn * mass - num * dm) / mass ** 2
                             + (F(0) if fixed else dm * conditional))
        return tuple(total)
    return values


def test_04_fixed_outer_average_does_not_freeze_inner_current_law(tmp_path):
    law = _law()
    entries = tuple(Node("conditional_expectation", args=(_pow(_x("Y"), power),),
                         given=("X",)) for power in (1, 2))
    q = FixedLaw("Q", ("X",), ((F(0),), (F(1),)), (F(1, 4), F(3, 4)))
    answers = []
    for fixed in (False, True):
        body = _expect(_stack(*entries), ("X",), law="Q" if fixed else "P")
        result = run_matrix(_spec(body, fixed=(q,) if fixed else ()), laws=(law,),
                            artifact_dir=tmp_path / ("fixed" if fixed else "moving"))
        _check(result, law, _conditional_oracle(fixed))
        answers.append(_conditional_oracle(fixed)(law))
    assert answers[0] != answers[1]


def test_05_moment_matrix_is_not_product_of_moving_means(tmp_path):
    law = _law()
    z = _stack(_x("X"), _x("Y"))
    mean = _expect(z)
    moment = _linear(lambda o: (o["X"] ** 2, o["X"] * o["Y"],
                                o["Y"] * o["X"], o["Y"] ** 2))

    def product(law, dp=None):
        mu = _sum_features(law, lambda o: (o["X"], o["Y"]))
        if dp is None:
            return tuple(mu[i] * mu[j] for i in range(2) for j in range(2))
        dm = _sum_features(law, lambda o: (o["X"], o["Y"]), dp)
        return tuple(dm[i] * mu[j] + mu[i] * dm[j] for i in range(2) for j in range(2))

    for name, body, reference in (("moment", _expect(_op("outer", z, z)), moment),
                                   ("product", _op("outer", mean, mean), product)):
        _check(run_matrix(_spec(body), laws=(law,), artifact_dir=tmp_path / name),
               law, reference)
    assert moment(law) != product(law)


def test_06_all_positive_cells_have_required_spanning_directions(tmp_path):
    law = DiscreteLaw(("X",), tuple((F(k),) for k in range(7)),
                       tuple(F(k, 28) for k in range(1, 8)), "seven-positive-cells")
    body = _expect(_stack(_x("X"), _pow(_x("X"), 2)), ("X",))
    result = run_matrix(_spec(body, coords=("X",)), laws=(law,), artifact_dir=tmp_path)
    _check(result, law, _linear(lambda o: (o["X"], o["X"] ** 2)))
    assert result.to_dict()["joint_numerical_verification"]["n_directions"] == 6


def test_07_off_diagonal_covariance_and_fixed_contrast(tmp_path):
    law = _law()
    body = _expect(_stack(_x("X"), _op("add", _op("mul", _c(2), _x("X")), _x("Y"))))
    result = run_matrix(_spec(body), laws=(law,), fixed_contrast=(F(2), "-3"),
                        artifact_dir=tmp_path)
    row, expected, covariance = _check(
        result, law, _linear(lambda o: (o["X"], 2 * o["X"] + o["Y"])))
    assert covariance[0][1] != 0
    c = (F(2), F(-3))
    variance = sum((c[i] * covariance[i][j] * c[j] for i in range(2) for j in range(2)), F(0))
    direct = sum((p * sum((c[k] * values[k] for k in range(2)), F(0)) ** 2
                  for p, values in zip(law.probs, expected)), F(0))
    assert variance == direct
    assert result.to_dict()["fixed_contrast"] == ["2", "-3"]
    target = _sum_features(law, lambda o: (o["X"], 2 * o["X"] + o["Y"]))
    assert F(row["contrast"]["target_value"]) == sum(
        (c[k] * target[k] for k in range(2)), F(0))
    assert F(row["contrast"]["candidate_mean"]) == 0
    assert F(row["contrast"]["variance"]) == variance


def _rehash(report):
    payload = {key: value for key, value in report.items() if key != "matrix_record_sha256"}
    report["matrix_record_sha256"] = hashlib.sha256(json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
        allow_nan=False).encode()).hexdigest()


def test_08_source_model_design_request_and_child_order_are_replay_bound(tmp_path):
    law = _law()
    spec = _spec(_expect(_stack(_x("X"), _x("Y"))),
                 design={"kind": "adaptive", "history": ["previous_Y"]},
                 request={"mode": "population_derivative"})
    result = run_matrix(spec, laws=(law,), artifact_dir=tmp_path)
    _check(result, law, _linear(lambda o: (o["X"], o["Y"])))
    original = result.to_dict()
    mutations = []
    changed = deepcopy(original)
    changed["source_spec"]["estimand"]["program"]["body"]["body"]["args"].reverse()
    mutations.append(changed)
    changed = deepcopy(original)
    changed["source_spec"]["model"]["observation"].reverse()
    mutations.append(changed)
    for section, replacement in (("sampling_design", {"kind": "iid"}),
                                  ("inference_request", {"mode": "anytime"})):
        changed = deepcopy(original)
        changed["source_spec"][section] = replacement
        mutations.append(changed)
    changed = deepcopy(original)
    changed["components"].reverse()
    mutations.append(changed)
    changed = deepcopy(original)
    changed["components"][0]["source_spec"]["sampling_design"] = {"kind": "iid"}
    mutations.append(changed)
    for tampered in mutations:
        # Update the original-source and outer checksums: internal consistency
        # with the ordered actual child specifications must still be checked.
        tampered["source_spec_sha256"] = hashlib.sha256(json.dumps(
            tampered["source_spec"], sort_keys=True, separators=(",", ":"),
            ensure_ascii=False, allow_nan=False).encode()).hexdigest()
        _rehash(tampered)
        with pytest.raises(ValueError):
            replay_matrix_report(tampered)
    assert original["sampling_design_scope"]["design_validity_established"] is False


def test_09_sign_centering_and_component_mutations_cannot_pass(tmp_path):
    law = _law()
    spec = _spec(_expect(_stack(_x("X"), _x("Y"))))
    baseline = run_matrix(spec, laws=(law,), artifact_dir=tmp_path / "baseline")
    _check(baseline, law, _linear(lambda o: (o["X"], o["Y"])))
    _, nodes = replay_matrix_report(baseline.to_dict())
    mutations = (Mul((Const(-1), nodes[0])), Add((nodes[0], Const(1))), nodes[1])
    for index, bad in enumerate(mutations):
        result = run_matrix(spec, laws=(law,), candidate_overrides=(bad, None),
                            artifact_dir=tmp_path / f"mutation-{index}")
        assert result.status == "FAIL", result.to_dict()
        assert result.to_dict()["joint_numerical_verification"]["status"] != "PASS"


def test_10_undefined_original_operand_is_not_discarded(tmp_path):
    body = _expect(_stack(_x("X"), _op("div", _c(1), _c(0)), _x("Y"),
                          _op("mul", _x("X"), _x("Y")), shape=(2, 2)))
    result = run_matrix(_spec(body), laws=(_law(),), artifact_dir=tmp_path)
    assert result.status == "ERROR", result.to_dict()
    assert result.to_dict()["joint_numerical_verification"]["status"] != "PASS"


def test_11_scalar_and_incompatible_shapes_are_honest_boundaries(tmp_path):
    result = run_matrix(_spec(_expect(_x("X"))), laws=(_law(),), artifact_dir=tmp_path)
    assert result.status == "UNSUPPORTED", result.to_dict()
    for build in (lambda: _op("add", _stack(_c(1), _c(2)), _c(1)),
                  lambda: _op("matmul", _stack(_c(1), _c(2)),
                               _stack(_c(3), _c(4))),
                  lambda: _stack(_c(1), shape=(5, 1))):
        with pytest.raises((TargetError, SpecError)):
            _spec(build())


def test_12_restricted_and_inexact_inputs_cannot_gain_matrix_guarantees(tmp_path):
    source = spec_record(_spec(_expect(_stack(_x("X"), _x("Y")))))
    source["model"].update({"kind": "factorized", "factors": [
        {"of": "X", "given": [], "status": "known"},
        {"of": "Y", "given": ["X"], "status": "unrestricted"}]})
    restricted = run_matrix(ProblemSpec.from_dict(source), laws=(_law(),),
                            artifact_dir=tmp_path / "restricted")
    assert restricted.status == "UNSUPPORTED", restricted.to_dict()
    root = Node("root", args=(_op("sub", _pow(Node("parameter", name="theta"), 2),
                                  _c(2)),), name="theta", bracket=(F(1), F(2)))
    inexact = run_matrix(_spec(_stack(root, _expect(_x("Y")))), laws=(_law(),),
                         artifact_dir=tmp_path / "inexact")
    report = inexact.to_dict()
    assert inexact.status == "PASS", report
    assert inexact.numerical.exact_arithmetic is False
    row = report["joint_numerical_verification"]["laws"][0]
    lower, upper = map(F, row["target_evaluation"]["intervals"][0])
    assert 0 < lower < upper and lower * lower <= 2 <= upper * upper
    assert F(row["candidate_means"][1]) == 0
    mean_record = row["candidate_mean_enclosures"][0]
    mean_midpoint = F(mean_record["value"])
    mean_lower, mean_upper = map(F, mean_record["interval"])
    assert mean_lower <= 0 <= mean_upper
    assert abs(mean_midpoint) + max(abs(mean_lower - mean_midpoint),
                                    abs(mean_upper - mean_midpoint)) <= F(1, 10**6)
    replay_spec, nodes = replay_matrix_report(json.loads(json.dumps(report)))
    assert replay_spec == inexact.spec
    law = _law()
    for index, (child, node) in enumerate(zip(inexact.components, nodes)):
        assert candidate_hash(node) == child.candidate_sha
        params = {name: F(value) for name, value in row["candidate_parameters"][index].items()}
        for point_index, point in enumerate(law.support):
            actual = eval_ir(node, dict(zip(law.coords, point)), law, params=params)
            if index == 0:
                # The true algebraic root gives exactly zero; its rational
                # midpoint can leave a tiny residual. Preserve the enclosure.
                record = row["candidate_values"][0][point_index]
                lo, hi = map(F, record["interval"])
                assert actual == F(record["value"])
                assert lo <= 0 <= hi
                assert abs(actual) + max(abs(lo - actual), abs(hi - actual)) <= F(1, 10**6)
            else:
                assert actual == point[law.coords.index("Y")] - F(6, 5)
    covariance = ((F(0), F(0)), (F(0), F(24, 25)))
    assert tuple(_decode(line) for line in row["covariance"]) == covariance
    for i, line in enumerate(row["covariance_enclosures"]):
        for j, record in enumerate(line):
            lo, hi = map(F, record["interval"])
            assert lo <= covariance[i][j] <= hi
    assert report["formal_verification"]["status"] == "UNSUPPORTED"
    for flag in ("matrix_efficiency_established", "clt_established",
                 "confidence_interval_validity_established"):
        assert report[flag] is False
