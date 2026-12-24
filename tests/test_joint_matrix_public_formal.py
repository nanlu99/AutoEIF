"""Actual matrix-output public certificates and a same-route kernel control.

These tests invoke the real pinned Lean runner. A scalar trace or a synthetic
two-vector contract cannot substitute for the six coordinates of a 2-by-3 mean.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
from dataclasses import replace
from fractions import Fraction as F
from pathlib import Path

import pytest

from autoeif.cli import main
from autoeif.formal.config import DEFAULT_CONFIG
from autoeif.formal.finite_score_codegen import (
    FiniteScoreContract,
    finite_score_artifact,
    lowrank_score_artifact,
)
from autoeif.formal.runner import STANDARD_AXIOMS, check_artifact
from autoeif.ir import Add, Const, Mul, Obs, candidate_hash, raw_from_json, raw_to_json
from autoeif.lowrank_gaussian import LowRankGaussianModel, LowRankGaussianPoint
from autoeif.system_request import solve_request
from autoeif.target import Node, TargetProgram


def _require_lean():
    if not any(os.environ.get(name) == "1" for name in ("REQUIRE_LEAN", "AUTOEIF_REQUIRE_LEAN", "ENABLE_LEAN")):
        pytest.skip("opt-in real Lean gate; run with REQUIRE_LEAN=1")
    assert DEFAULT_CONFIG.available(), "required pinned Lean environment is unavailable"


def _hash(value):
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(text.encode()).hexdigest()


def _request(mean=((1, 2, 3), (2, 4, 6)), rank=1):
    m, n = len(mean), len(mean[0])
    size = m * n
    names = tuple(f"Y{i}{j}" for i in range(m) for j in range(n))
    model = LowRankGaussianModel(
        shape=(m, n), rank=rank,
        entry_layout=tuple((name, divmod(k, n)) for k, name in enumerate(names)),
        # I + 11ᵀ is SPD with genuine cross-coordinate covariance.
        known_covariance=tuple(tuple(F(int(i == j) + 1) for j in range(size)) for i in range(size)),
    )
    matrix = Node("expectation", args=(Node("stack", shape=(m, n), args=tuple(
        Node("coord", name=name) for name in names)),), over=names)
    program = TargetProgram(2, (("M", matrix),), Node("ref", name="M"))
    return {"version": 1, "family": "lowrank_gaussian", "program": program.to_dict(),
            "model": model.to_dict(), "point": LowRankGaussianPoint(mean).to_dict()}


def _eval_affine(node, values):
    """Independent evaluation of actual emitted affine IR, not saved coefficients."""
    if isinstance(node, Const):
        return node.value
    if isinstance(node, Obs):
        return values[node.name]
    if isinstance(node, Add):
        return sum((_eval_affine(arg, values) for arg in node.args), F(0))
    if isinstance(node, Mul):
        value = F(1)
        for arg in node.args:
            value *= _eval_affine(arg, values)
        return value
    raise AssertionError(f"unexpected nonaffine matrix-mean IR: {type(node).__name__}")


def _decode(rows, names, center):
    nodes = tuple(raw_from_json(json.dumps(row)) for row in rows)
    values = dict(zip(names, center))
    assert all(_eval_affine(node, values) == 0 for node in nodes)
    return [[_eval_affine(node, values | {name: values[name] + 1}) for name in names] for node in nodes]


def _transpose(matrix):
    return list(map(list, zip(*matrix)))


def _multiply(left, right):
    columns = _transpose(right)
    return [[sum((a * b for a, b in zip(row, col)), F(0)) for col in columns] for row in left]


def _assert_public_joint(report, request, basis):
    assert report["status"] == "CONDITIONAL_CERTIFICATE", json.dumps(report["formal"], indent=2)
    assert report["request"] == request and report["request_sha256"] == _hash(request)
    assert report["scope"]["tangent_connection"] == "DECLARED"
    assert report["scope"]["statistical_model_tangent_kernel_proved"] is False
    assert report["scope"]["ci_validity_established"] is False
    evidence, formal = report["evidence"], report["formal"]
    m, n = request["model"]["shape"]
    size = m * n
    center = [F(value) for row in request["point"]["mean"] for value in row]
    names = [item[0] for item in request["model"]["entry_layout"]]
    assert evidence["target_shape"] == [m, n]
    assert evidence["target_value"] == list(map(str, center))
    assert len(evidence["candidates"]) == len(evidence["retained_derivatives"]) == size
    for key, original in (("source_program", request["program"]), ("model", request["model"]),
                          ("point", request["point"])):
        assert evidence[key] == original and evidence[f"{key}_sha256"] == _hash(original)
    for rows, hashes in (("candidates", "candidate_sha256"), ("retained_derivatives", "retained_derivative_sha256")):
        assert evidence[hashes] == [candidate_hash(raw_from_json(json.dumps(row))) for row in evidence[rows]]

    # For the ORIGINAL target M, D[H]=H. This identity is independent of the
    # constrained candidate, the saved target Jacobian and the Gram solver.
    identity = [[F(i == j) for j in range(size)] for i in range(size)]
    retained = _decode(evidence["retained_derivatives"], names, center)
    actual = _decode(evidence["candidates"], names, center)
    assert retained == identity
    sigma = [[F(i == j) + 1 for j in range(size)] for i in range(size)]
    precision = [[F(i == j) - F(1, size + 1) for j in range(size)] for i in range(size)]
    scores = _multiply(_transpose(basis), precision)
    contract = evidence["coefficient_contract"]
    assert [[F(v) for v in row] for row in contract["score_coefficients"]] == scores
    assert _multiply(_multiply(actual, sigma), _transpose(scores)) == basis
    assert _multiply([[F(v) for v in row] for row in contract["span_weights"]], scores) == actual
    assert [[F(v) for v in row] for row in contract["candidate_covariance"]] == _multiply(
        _multiply(actual, sigma), _transpose(actual))

    assert formal["accepted"] is True and formal["status"] == "CONDITIONAL_CERTIFICATE"
    assert formal["checks"] == dict.fromkeys(("kernel_status", "statement_bound", "candidate_bound",
                                              "retained_derivative_bound", "contained", "allowed_axioms"), True)
    runner = formal["runner"]
    assert runner["status"] == "VERIFIED" and runner["returncode"] == 0
    assert runner["type_checked"] and runner["candidate_bound"] and runner["derivative_bound"] and runner["contained"]
    assert set(runner["axioms"]) <= STANDARD_AXIOMS
    assert formal["scope"]["candidate_representation"] == formal["scope"]["candidate_membership"] == "PROVED"
    assert formal["scope"]["tangent_connection"] == "DECLARED"
    assert formal["scope"]["axiom_audit"] == "PASS" and formal["scope"]["lean_typechecked"] is True
    assert formal["scope"]["functional_derivative_lean"] == "NONE"
    expected = formal["artifact_contract"]["expected_type"]
    assert f"∀ k : Fin {size}" in expected and f"∀ a : Fin {size} → ℝ" in expected
    assert expected.count("(P : Measure Ω)") == 1
    assert "hNE" not in expected and "hCoefficients" not in expected
    assert formal["artifact_contract"]["route"] == "finite_score_span_lift"
    assert formal["artifact_contract"]["prelude_pins"]
    for field in ("source_program_sha256", "model_sha256", "point_sha256"):
        assert any(evidence[field] in binding for binding in formal["artifact_contract"]["candidate_binding"])
    assert Path(runner["artifact_path"]).is_file()
    return actual, retained


def _contract(evidence):
    values = evidence["coefficient_contract"]
    return FiniteScoreContract(
        observation_order=tuple(values["observation_order"]), center=tuple(values["center"]),
        noise_covariance=values["noise_covariance"], score_coefficients=values["score_coefficients"],
        span_weights=values["span_weights"],
        candidates=tuple(raw_from_json(json.dumps(row)) for row in evidence["candidates"]),
        retained_derivatives=tuple(raw_from_json(json.dumps(row)) for row in evidence["retained_derivatives"]),
        source_sha256=evidence["source_program_sha256"], model_sha256=evidence["model_sha256"],
        point_sha256=evidence["point_sha256"],
    )


@pytest.mark.formal_resource
def test_public_2x3_matrix_joint_api_cli_and_same_route_candidate_control(tmp_path, capsys):
    _require_lean()
    request = _request()
    # Derivatives of [[a,b,c],[d,db/a,dc/a]] at (a,b,c,d)=(1,2,3,2).
    basis = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1], [-4, 2, 0, 2], [-6, 0, 2, 3]]
    report = solve_request(request, tmp_path / "api", skip_formal=False)
    actual, retained = _assert_public_joint(report, request, basis)
    assert actual != retained

    request_path, output_path = tmp_path / "request.json", tmp_path / "cli-report.json"
    request_path.write_text(json.dumps(request), encoding="utf-8")
    capsys.readouterr()
    code = main(["solve", "--request", str(request_path), "--out-dir", str(tmp_path / "cli"),
                 "--output", str(output_path)])
    printed = capsys.readouterr().out
    assert code == 12  # Explicit conditional scope, never global FORMALLY_VERIFIED/exit 0.
    cli_report = json.loads(output_path.read_text(encoding="utf-8"))
    assert json.loads(printed) == cli_report
    _assert_public_joint(cli_report, request, basis)
    assert cli_report["evidence"] == report["evidence"]
    assert cli_report["artifact_dir"] != report["artifact_dir"]

    # The positive ORIGINAL source/model/point passed before constructing a
    # different candidate. Negate one row and its span weights, preserving
    # membership; the independently retained D and statistical model stay fixed.
    original = _contract(report["evidence"])
    changed = replace(original,
                      candidates=(Mul((Const(F(-1)), original.candidates[0])),) + original.candidates[1:],
                      span_weights=(tuple(-v for v in original.span_weights[0]),) + original.span_weights[1:])
    assert changed.retained_derivatives == original.retained_derivatives
    assert changed.model_sha256 == original.model_sha256 and changed.point_sha256 == original.point_sha256
    assert changed.source_sha256 == original.source_sha256
    honest, mutant = finite_score_artifact(original), finite_score_artifact(changed)
    assert honest.candidate_binding[1] == mutant.candidate_binding[1]
    assert honest.candidate_binding[2:5] == mutant.candidate_binding[2:5]

    # A forged source-adapter report is a separate refusal, even after hashes
    # are recomputed. The kernel control below does not rely on that refusal.
    forged = copy.deepcopy(report["evidence"])
    forged["candidates"][0] = json.loads(raw_to_json(changed.candidates[0]))
    forged["candidate_sha256"][0] = candidate_hash(changed.candidates[0])
    forged["record_sha256"] = _hash({k: v for k, v in forged.items() if k != "record_sha256"})
    with pytest.raises(ValueError, match="binding mismatch"):
        lowrank_score_artifact(forged)

    result = check_artifact(
        mutant.source, mutant.theorem_name, tmp_path / "wrong_matrix_candidate.lean", timeout=1800,
        expected_type=mutant.expected_type, candidate_binding=mutant.candidate_binding,
        required_modules=("StatLean.AsymptoticStatistics.Core.EIF",),
        prelude_pins=mutant.prelude_pins, statement_names=mutant.statement_names,
    )
    receipt = {**result.to_dict(), "stdout": result.stdout, "stderr": result.stderr}
    (tmp_path / "wrong_matrix_candidate.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    diagnostic = json.dumps(receipt, indent=2, ensure_ascii=False)
    assert result.status == "PROOF_FAILED" and result.returncode != 0 and result.contained, diagnostic
    assert "unsolved goals" in diagnostic and "normal_equation" in diagnostic, diagnostic
    for invalid in ("unknown identifier", "failed to synthesize", "maximum number of heartbeats", "timeout"):
        assert invalid not in diagnostic.lower(), diagnostic


@pytest.mark.formal_resource
def test_public_2x2_full_rank_matrix_joint_changes_dimension_and_rank(tmp_path):
    _require_lean()
    request = _request(((1, 2), (3, 5)), rank=2)
    basis = [[int(i == j) for j in range(4)] for i in range(4)]
    report = solve_request(request, tmp_path / "full-rank-api", skip_formal=False)
    actual, retained = _assert_public_joint(report, request, basis)
    assert actual == retained == basis
