"""Generic normal-equation compositions, not a scientific-kind implementation.

Offline controls check A*q=b and A*phi=Z*(Y-Z^T*q) directly from finite sums.
Production must derive from the typed expression and independently perturb the
original solve target. No reference IF is supplied to production.
"""
from __future__ import annotations

import copy
import hashlib
import json
from fractions import Fraction as F

import pytest

from autoeif import pipeline
from autoeif.bundle import spec_record
from autoeif.matrix_pipeline import replay_matrix_report, run_matrix
from autoeif.numeric import DiscreteLaw, eval_ir
from autoeif.spec import ProblemSpec
from autoeif.target import Node, TargetProgram


def _coord(name):
    return Node("coord", name=name)


def _ref(name):
    return Node("ref", name=name)


def _problem(dimension, *, identity=False):
    observation = ("X", "W", "Y")
    z = Node("stack", shape=(dimension, 1), args=(
        Node("const", value=F(1)), *tuple(_coord(name) for name in ("X", "W")[:dimension - 1])))
    y = Node("stack", shape=(1, 1), args=(_coord("Y"),))
    a = Node("expectation", over=observation,
             args=(Node("outer", args=(_ref("z"), _ref("z"))),))
    b = Node("expectation", over=observation,
             args=(Node("outer", args=(_ref("z"), y)),))
    solve = Node("linear_solve", args=(_ref("A"), _ref("A") if identity else _ref("b")))
    body = Node("trace", args=(solve,)) if identity else solve
    program = TargetProgram(2, (("z", z), ("A", a), ("b", b)), body)
    spec = ProblemSpec.from_dict({"estimand": {"kind": "expression", "program": program.to_dict()},
                                 "model": {"kind": "nonparametric", "observation": list(observation),
                                           "structured_assumptions": [{"kind": "discrete", "of": name}
                                                                      for name in observation]}})
    support = tuple(tuple(F(v) for v in row) for row in
                    ((-1, 0, 2), (0, 1, 1), (1, -1, 3), (2, 1, 0), (1, 2, 5), (-2, -1, 1)))
    laws = tuple(DiscreteLaw(observation, support, tuple(F(v, 21) for v in weights), label)
                 for weights, label in ((range(1, 7), "weighted"), (range(6, 0, -1), "reversed")))
    return spec, laws


@pytest.mark.parametrize("dimension", [2, 3], ids=["two_dimensions", "three_dimensions"])
def test_public_composed_normal_equations_move_both_operands(dimension, tmp_path):
    spec, laws = _problem(dimension)
    contrast = tuple(F(v) for v in (2, -3, 1)[:dimension])
    result = run_matrix(spec, laws=laws, fixed_contrast=contrast, artifact_dir=tmp_path)
    report = result.to_dict()
    assert result.status == "PASS", report
    assert len(result.components) == dimension
    assert report["source_domain_requirements"]
    assert all(requirement["condition"] == "det(A) != 0"
               for requirement in report["source_domain_requirements"])
    assert "not proved by finite tests" in result.to_markdown()
    for law, row in zip(laws, report["joint_numerical_verification"]["laws"]):
        z = tuple((F(1), *point[:dimension - 1]) for point in law.support)
        a = tuple(tuple(sum((p * v[i] * v[j] for p, v in zip(law.probs, z)), F(0))
                        for j in range(dimension)) for i in range(dimension))
        b = tuple(sum((p * v[i] * point[2] for p, v, point in zip(law.probs, z, law.support)), F(0))
                  for i in range(dimension))
        q = tuple(map(F, row["target_values"]))
        assert tuple(sum((a[i][j] * q[j] for j in range(dimension)), F(0))
                     for i in range(dimension)) == b
        for point, zi in zip(law.support, z):
            phi = tuple(eval_ir(child.candidate_node, dict(zip(law.coords, point)), law,
                                {name: F(value) for name, value in parameters.items()})
                        for child, parameters in zip(result.components, row["candidate_parameters"]))
            residual = point[2] - sum((zi[j] * q[j] for j in range(dimension)), F(0))
            assert tuple(sum((a[i][j] * phi[j] for j in range(dimension)), F(0))
                         for i in range(dimension)) == tuple(v * residual for v in zi)
    restored_spec, nodes = replay_matrix_report(report)
    # Definitions are a named JSON object, not an ordered let-list. Replay
    # canonicalizes object keys; meaningful coordinate/argument arrays still
    # retain their exact order in this complete source comparison.
    assert json.dumps(spec_record(restored_spec), sort_keys=True, allow_nan=False) == json.dumps(
        spec_record(spec), sort_keys=True, allow_nan=False)
    assert len(nodes) == dimension
    tampered = copy.deepcopy(report)
    del tampered["source_domain_requirements"]
    body = {key: value for key, value in tampered.items() if key != "matrix_record_sha256"}
    tampered["matrix_record_sha256"] = hashlib.sha256(json.dumps(
        body, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
        allow_nan=False).encode()).hexdigest()
    with pytest.raises(ValueError, match="source domain requirements"):
        replay_matrix_report(tampered)


def test_scalar_cancellation_retains_source_solve_open_conditions(tmp_path):
    spec, laws = _problem(2, identity=True)
    result = pipeline.run(spec, laws=laws, refold=False, skip_formal=True,
                          skip_continuous=True, artifact_dir=tmp_path)
    report = result.to_dict()
    assert result.numerical is not None and result.numerical.status == "PASS", report
    assert report["source_domain_requirements"]
    assert report["dependency_contract"]["source_domain_requirements"] == report["source_domain_requirements"]
    conditions = report["dependency_contract"]["conditions"]
    assert any(condition["origin"] == "target_linear_solve"
               and condition["kind"] == "open_condition" and not condition["discharged"]
               for condition in conditions)
    assert any("det(A) != 0" in assumption for assumption in result.assumptions)
    pipeline.replay_raw_report(report)
    changed = copy.deepcopy(report)
    del changed["source_domain_requirements"]
    with pytest.raises(ValueError, match="source domain requirements"):
        pipeline.replay_raw_report(changed)
