"""Finite shared-experiment lifting: actual IR, coefficients and kernel controls."""
from __future__ import annotations

import json
import os
from dataclasses import replace
from fractions import Fraction as F

import pytest

from autoeif.formal.config import DEFAULT_CONFIG
from autoeif.formal.finite_score_codegen import (
    FiniteScoreContract,
    finite_score_artifact,
    lowrank_score_artifact,
)
from autoeif.formal.runner import STANDARD_AXIOMS, check_artifact
from autoeif.ir import Add, Const, Mul, Obs
from autoeif.lowrank_gaussian import (
    LowRankGaussianModel,
    LowRankGaussianPoint,
    derive_lowrank_gaussian,
)
from autoeif.target import Node, TargetProgram


def _affine(row, center=(1, 2, 3), names=("X", "Y", "Z")):
    terms = tuple(Mul((Const(F(a)), Obs(name))) for a, name in zip(row, names) if a)
    return Add(terms + (Const(-sum((F(a) * F(b) for a, b in zip(row, center)), F(0))),))


def _contract(**changes):
    values = dict(
        observation_order=("X", "Y", "Z"), center=(1, 2, 3),
        noise_covariance=((2, 1, 0), (1, 3, 0), (0, 0, 1)),
        score_coefficients=((1, 0, 0), (0, 0, 1)),
        span_weights=((F(1, 2), 0), (F(3, 2), 1)),
        candidates=(_affine((F(1, 2), 0, 0)), _affine((F(3, 2), 0, 1))),
        retained_derivatives=(_affine((0, 1, 0)), _affine((1, 1, 1))),
        source_sha256="1" * 64, model_sha256="2" * 64, point_sha256="3" * 64,
    )
    return FiniteScoreContract(**(values | changes))


def _gaussian_report(point_rows=((1, 2, 3), (2, 4, 6)), rank=1):
    m, n = len(point_rows), len(point_rows[0])
    size = m * n
    names = tuple(f"Y{i}{j}" for i in range(m) for j in range(n))
    model = LowRankGaussianModel(
        shape=(m, n), rank=rank,
        entry_layout=tuple((name, divmod(k, n)) for k, name in enumerate(names)),
        known_covariance=tuple(tuple(F(int(i == j) + 1) for j in range(size)) for i in range(size)),
    )
    point = LowRankGaussianPoint(point_rows)
    matrix = Node("expectation", args=(Node("stack", shape=(m, n), args=tuple(
        Node("coord", name=name) for name in names)),), over=names)
    program = TargetProgram(2, (("M", matrix),), Node("trace", args=(Node("matmul", args=(
        Node("ref", name="M"), Node("transpose", args=(Node("ref", name="M"),)))),)))
    return derive_lowrank_gaussian(program, model, point).to_dict()


def test_contract_preserves_independent_derivative_and_pins_full_experiment():
    contract = _contract()
    artifact = finite_score_artifact(contract)
    assert contract.candidate_coefficients != contract.derivative_coefficients
    assert "concrete_normal_equations" in artifact.source
    assert "concrete_span_coefficients" in artifact.source
    assert "∀ a : Fin 2 → ℝ" in artifact.expected_type
    assert "hNE" not in artifact.expected_type and "hCoefficients" not in artifact.expected_type
    assert artifact.scope.tangent_connection == "DECLARED"
    assert artifact.scope.functional_derivative_lean == "NONE"
    assert {pin.source for pin in artifact.prelude_pins} == {
        "lean/proofs/Projection.lean", "lean/proofs/FiniteScoreLift.lean"}
    assert "candidate P z k" in artifact.candidate_binding[0]
    assert "retained P z k" in artifact.candidate_binding[1]
    assert any("modelBinding" in binding for binding in artifact.candidate_binding)
    assert any("observationNames" in binding for binding in artifact.candidate_binding)
    assert any("noiseCovariance" in binding for binding in artifact.candidate_binding)


def test_exact_normalization_refuses_wrong_center_and_missing_retained_ir():
    with pytest.raises(ValueError, match="not centered"):
        _contract(candidates=(Add((_affine((F(1, 2), 0, 0)), Const(F(1)))), _affine((F(3, 2), 0, 1))))
    with pytest.raises(ValueError, match="exactly 2"):
        _contract(retained_derivatives=())


def test_covariance_can_be_singular_but_not_inconsistent():
    singular = _contract(noise_covariance=((1, 0, 0), (0, 0, 0), (0, 0, 1)))
    assert singular.noise_covariance[1][1] == 0
    with pytest.raises(ValueError, match="semidefinite"):
        _contract(noise_covariance=((0, 1, 0), (1, 1, 0), (0, 0, 1)))


def test_lowrank_adapter_recomputes_and_binds_real_ir():
    report = _gaussian_report()
    artifact = lowrank_score_artifact(report)
    assert report["source_program_sha256"] in artifact.source
    assert report["model_sha256"] in artifact.source
    assert report["point_sha256"] in artifact.source
    report["coefficient_contract"]["candidate_coefficients"][0][0] = "123"
    with pytest.raises(ValueError, match="binding mismatch"):
        lowrank_score_artifact(report)


def _require_lean():
    requested = any(os.environ.get(name) == "1" for name in ("REQUIRE_LEAN", "AUTOEIF_REQUIRE_LEAN", "ENABLE_LEAN"))
    if not requested:
        pytest.skip("opt-in real Lean gate; run with REQUIRE_LEAN=1")
    assert DEFAULT_CONFIG.available(), "required pinned Lean environment is unavailable"


def _check(artifact, path):
    result = check_artifact(
        artifact.source, artifact.theorem_name, path, timeout=1800,
        expected_type=artifact.expected_type, candidate_binding=artifact.candidate_binding,
        required_modules=("StatLean.AsymptoticStatistics.Core.EIF",),
        prelude_pins=artifact.prelude_pins, statement_names=artifact.statement_names,
    )
    path.with_suffix(".json").write_text(json.dumps({**result.to_dict(), "stdout": result.stdout,
                                                  "stderr": result.stderr}, indent=2), encoding="utf-8")
    return result


def _diagnostic(result):
    return f"{result.to_dict()}\n{result.stdout}\n{result.stderr}"


@pytest.mark.formal_resource
def test_real_lean_finite_vector_and_every_contrast(tmp_path):
    _require_lean()
    result = _check(finite_score_artifact(_contract()), tmp_path / "finite_score_positive.lean")
    assert result.status == "VERIFIED", _diagnostic(result)
    assert result.type_checked and result.candidate_bound and result.derivative_bound
    assert result.contained
    assert set(result.axioms) <= STANDARD_AXIOMS


@pytest.mark.formal_resource
@pytest.mark.parametrize("mutation", ["candidate", "retained_derivative", "score", "covariance"])
def test_real_lean_rejects_wrong_coefficient_obligations(tmp_path, mutation):
    _require_lean()
    if mutation == "candidate":
        contract = _contract(candidates=(_affine((1, 0, 0)), _affine((F(3, 2), 0, 1))))
    elif mutation == "retained_derivative":
        contract = _contract(retained_derivatives=(_affine((1, 1, 0)), _affine((1, 1, 1))))
    elif mutation == "score":
        contract = _contract(score_coefficients=((0, 1, 0), (0, 0, 1)))
    else:
        contract = _contract(noise_covariance=((2, 0, 0), (0, 3, 0), (0, 0, 1)))
    result = _check(finite_score_artifact(contract), tmp_path / f"wrong_{mutation}.lean")
    diagnostic = _diagnostic(result)
    assert result.status == "PROOF_FAILED", diagnostic
    assert result.returncode != 0
    assert "unsolved goals" in diagnostic, diagnostic
    assert "concrete_normal_equations" in diagnostic or "concrete_span_coefficients" in diagnostic or "⊢" in diagnostic
    for invalid in ("unknown identifier", "failed to synthesize", "maximum number of heartbeats", "timeout"):
        assert invalid not in diagnostic.lower(), diagnostic


@pytest.mark.formal_resource
@pytest.mark.parametrize("field", ["modelBinding", "pointBinding", "sourceBinding", "contractBinding"])
def test_actual_kernel_rejects_rebound_model_or_hash(tmp_path, field):
    _require_lean()
    artifact = finite_score_artifact(_contract())
    old = next(line for line in artifact.source.splitlines() if line.startswith(f"def {field} : String :="))
    mutant_source = artifact.source.replace(old, f'def {field} : String := "' + "9" * 64 + '"')
    result = _check(replace(artifact, source=mutant_source), tmp_path / f"rebound_{field}.lean")
    assert result.status == "REJECTED", _diagnostic(result)
    assert "BINDS-ERROR" in result.reason, _diagnostic(result)
    assert not result.candidate_bound


@pytest.mark.formal_resource
def test_correct_alternative_geometry_cannot_rebind_original_model(tmp_path):
    _require_lean()
    honest = finite_score_artifact(_contract())
    changed = finite_score_artifact(_contract(
        score_coefficients=((0, 1, 0), (0, 0, 1)),
        span_weights=((1, 0), (F(4, 3), 1)),
        candidates=(_affine((0, 1, 0)), _affine((0, F(4, 3), 1))),
    ))
    control = _check(changed, tmp_path / "alternative_geometry_positive.lean")
    assert control.status == "VERIFIED", _diagnostic(control)
    bindings = list(changed.candidate_binding)
    bindings[2] = honest.candidate_binding[2]
    rejected = _check(replace(changed, candidate_binding=tuple(bindings)),
                      tmp_path / "alternative_geometry_wrong_binding.lean")
    assert rejected.status == "REJECTED", _diagnostic(rejected)
    assert "BINDS-ERROR" in rejected.reason, _diagnostic(rejected)


@pytest.mark.formal_resource
def test_well_typed_wrong_headline_is_kernel_rejected(tmp_path):
    _require_lean()
    artifact = finite_score_artifact(_contract())
    result = _check(replace(artifact, expected_type="True"), tmp_path / "wrong_headline.lean")
    assert result.status == "PROOF_FAILED", _diagnostic(result)
    diagnostic = _diagnostic(result)
    assert "type mismatch" in diagnostic.lower(), diagnostic
    assert "unknown identifier" not in diagnostic.lower(), diagnostic


@pytest.mark.formal_resource
def test_pinned_prelude_drift_is_refused_before_kernel(tmp_path):
    _require_lean()
    artifact = finite_score_artifact(_contract())
    original = "∑ i, ∑ j, a i * b j * sigma i j"
    assert artifact.source.count(original) == 1
    changed = artifact.source.replace(original, original + " + 1")
    result = _check(replace(artifact, source=changed), tmp_path / "drifted_prelude.lean")
    assert result.status == "REJECTED", _diagnostic(result)
    assert "prelude drift" in result.reason, _diagnostic(result)
    assert not result.candidate_bound


@pytest.mark.formal_resource
def test_rectangular_gaussian_actual_report_reaches_bound_conditional_kernel(tmp_path):
    _require_lean()
    result = _check(lowrank_score_artifact(_gaussian_report()), tmp_path / "gaussian_2x3_conditional.lean")
    assert result.status == "VERIFIED", _diagnostic(result)
    assert result.type_checked and result.candidate_bound and result.derivative_bound and result.contained
    assert set(result.axioms) <= STANDARD_AXIOMS


@pytest.mark.formal_resource
def test_3x4_rank2_gaussian_composition_reaches_bound_conditional_kernel(tmp_path):
    _require_lean()
    # A=I₂, R=((1,2),(3,4)), S=((2,3)); the last block is S A⁻¹ R.
    # The actual source is tr(E[Y] E[Y]ᵀ), with covariance I₁₂ + 11ᵀ.
    report = _gaussian_report(((1, 0, 1, 2), (0, 1, 3, 4), (2, 3, 11, 16)), rank=2)
    coefficients = report["coefficient_contract"]
    assert len(coefficients["score_coefficients"]) == 10
    assert len(coefficients["observation_order"]) == 12
    assert coefficients["candidate_coefficients"] != coefficients["retained_derivative_coefficients"]
    result = _check(lowrank_score_artifact(report), tmp_path / "gaussian_3x4_rank2_composition.lean")
    assert result.status == "VERIFIED", _diagnostic(result)
    assert result.type_checked and result.candidate_bound and result.derivative_bound and result.contained
    assert set(result.axioms) <= STANDARD_AXIOMS
