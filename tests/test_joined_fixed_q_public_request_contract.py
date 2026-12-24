"""The fixed-Q public request: emitted IR and the admitted bridge's external contract.

Reuses the conditional-square fixture of test_joined_conditional_integration.py. No
reference candidate, derivative substitution, or simulated formal result enters
either public call.
"""
from __future__ import annotations

import pytest
from test_joined_conditional_integration import _capture_unavailable, _law, _source

from autoeif import pipeline
from autoeif.formal import routes
from autoeif.ir import candidate_hash


@pytest.mark.parametrize("refold", (True, False), ids=("compact-request", "raw-request"))
def test_public_fixed_q_emitted_ir_contract(refold, tmp_path, monkeypatch):
    spec = _source(fixed_outer=True)
    seen = _capture_unavailable(monkeypatch)
    law = _law(spec)
    result = pipeline.run(
        spec, laws=[law], artifact_dir=tmp_path, prove_target_derivative=True,
        skip_continuous=True, refold=refold,
    )
    report = result.to_dict()
    derivative_ir = result.derivative_node.serialize() if result.derivative_node is not None else None

    assert result.numerical is not None and result.numerical.status == "PASS", report
    assert result.candidate_node is not None, report
    assert result.derivative_node is not None, report
    assert result.contract_binding.get("candidate_is_derived") is True, report
    assert candidate_hash(result.candidate_node) == result.candidate_sha, report
    assert candidate_hash(result.derivative_node) == result.derivative_sha, report
    assert report["compiled_derivative"]["canonical_ir"] == derivative_ir, report
    assert result.verdict != pipeline.Verdict.FORMALLY_VERIFIED, report
    if refold:
        # This compact source/IR pair is admitted. Capture the
        # unavailable checker, not a simulated proof, and require the complete
        # independently rebuilt source/retained-derivative/candidate contract.
        contract = routes.target_derivative_contract(
            spec, result.candidate_node, result.derivative_node)
        assert result.route == "expression_target_derivative_full_tangent", report
        assert not result.route_unsupported_reason, report
        assert result.formal is not None and result.formal.status == "UNAVAILABLE", report
        assert seen["expected_type"] == contract.expected_type
        assert seen["candidate_binding"] == contract.bindings and len(contract.bindings) == 4
        assert seen["statement_names"] == contract.statement_names == ("psiFun",)
    else:
        assert not seen and result.formal is None, report
        assert "raw" in result.route_unsupported_reason.lower(), report
    if result.proof_scope is not None:
        assert result.proof_scope.functional_derivative_lean == "NONE", report
        assert result.proof_scope.functional_derivative_statement_bound is False, report
