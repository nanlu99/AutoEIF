"""The opt-in G path selector and D source proof keep independent contracts when combined."""
import pytest
from test_compositional_auto_pipeline import _law as conditional_law
from test_compositional_auto_pipeline import _spec as conditional_spec
from test_joined_formal_integration import (
    _REQUIRE_D_LEAN,
    _capture_unavailable,
    _law,
    _record_runner,
    _spec,
)

from autoeif import pipeline
from autoeif.formal.config import DEFAULT_CONFIG
from autoeif.formal.runner import STANDARD_AXIOMS


def test_auto_selection_and_source_proof_keep_independent_contracts(monkeypatch, tmp_path):
    seen = _capture_unavailable(monkeypatch)
    result = pipeline.run(
        _spec(), laws=[_law()], artifact_dir=tmp_path,
        derivation_path="auto", prove_target_derivative=True,
        skip_continuous=True,
    )
    assert result.numerical.status == "PASS", result.to_dict()
    assert result.dependency_contract["path_semantics"]["selected_path"] == "point_mass"
    assert result.route == "expression_target_derivative_full_tangent"
    assert len(seen["candidate_binding"]) == 4
    assert "HasDerivAt" in seen["expected_type"]
    assert result.formal.status == "UNAVAILABLE"
    assert result.proof_scope.functional_derivative_lean == "NONE"
    assert not result.proof_scope.functional_derivative_statement_bound


def test_auto_raw_source_cannot_borrow_the_polynomial_certificate(monkeypatch, tmp_path):
    seen = _capture_unavailable(monkeypatch)
    result = pipeline.run(
        conditional_spec(), laws=[conditional_law()], artifact_dir=tmp_path,
        derivation_path="auto", prove_target_derivative=True,
        skip_continuous=True,
    )
    assert result.numerical.status == "PASS", result.to_dict()
    assert result.dependency_contract["path_semantics"]["selected_path"] == "compositional_dominated"
    assert not seen, "raw source reached an unrelated compact polynomial proof"
    assert result.formal is None and result.proof_scope is None
    assert "raw" in result.route_unsupported_reason.lower()
    assert result.verdict == pipeline.Verdict.NUMERICALLY_VERIFIED_ONLY


@_REQUIRE_D_LEAN
@pytest.mark.slow
def test_real_lean_auto_selected_source_proof(monkeypatch, tmp_path):
    assert DEFAULT_CONFIG.available(), "REQUIRE_LEAN=1 needs the pinned environment"
    _record_runner(monkeypatch, tmp_path / "evidence")
    result = pipeline.run(
        _spec(), laws=[_law()], artifact_dir=tmp_path,
        derivation_path="auto", prove_target_derivative=True,
        skip_continuous=True,
    )
    assert result.numerical.status == "PASS", result.to_dict()
    assert result.dependency_contract["path_semantics"]["selected_path"] == "point_mass"
    assert result.verdict == pipeline.Verdict.FORMALLY_VERIFIED, result.to_dict()
    assert result.formal.type_checked and result.formal.candidate_bound
    assert result.formal.derivative_bound
    assert set(result.formal.axioms) <= STANDARD_AXIOMS
    assert result.proof_scope.functional_derivative_lean == "PROVED_BOUNDED_SCORE_PATH_CLASS"
    assert result.proof_scope.functional_derivative_statement_bound
    assert result.proof_scope.symbolic_derivative == "TRUSTED_COMPILER"
