"""A16's projected public certificate, separate from its original negative row."""
from __future__ import annotations

import json
import os
from fractions import Fraction

import pytest
from test_model_compiler import KNOWN_A, factorized, law_xay

from autoeif import pipeline
from autoeif.formal import routes
from autoeif.formal.config import DEFAULT_CONFIG
from autoeif.formal.runner import STANDARD_AXIOMS, check_artifact
from autoeif.ir import Const, Mul

_LEAN = pytest.mark.skipif(os.environ.get("REQUIRE_LEAN") != "1",
                           reason="opt-in: set REQUIRE_LEAN=1 on a host with the pinned Lean environment")


def test_a16_public_route_is_retained_chain_and_declares_geometry(tmp_path):
    spec = factorized(KNOWN_A)
    result = pipeline.run(spec, laws=[law_xay()], artifact_dir=tmp_path,
                          skip_formal=True, skip_continuous=True)
    route = routes.select_route(spec, result.candidate_node)
    assert route is not None and route.name == "retained_chain_projection_geometry"
    assert result.derivative_node is not None
    artifact = route.generate_with_derivative(spec, result.candidate_node,
                                              result.derivative_node)
    assert artifact.scope.tangent_connection == "DECLARED"
    assert artifact.scope.candidate_membership == "PROVED"
    assert artifact.scope.candidate_representation == "PROVED"
    assert "known factors" in " ".join(artifact.assumptions)
    assert "model-score attainability" in " ".join(artifact.assumptions)
    assert result.numerical.status == "PASS"
    assert result.tangent.membership == "IN_TANGENT"


@_LEAN
@pytest.mark.slow
def test_a16_public_pipeline_certificate_and_mutations(tmp_path):
    assert DEFAULT_CONFIG.available(), "REQUIRE_LEAN=1 needs pinned Lean"
    spec = factorized(KNOWN_A)
    result = pipeline.run(spec, laws=[law_xay()], artifact_dir=tmp_path / "public",
                          skip_continuous=True)
    (tmp_path / "public_result.json").write_text(json.dumps(result.to_dict(), indent=2),
                                                   encoding="utf-8")
    assert result.route == "retained_chain_projection_geometry", result.to_dict()
    assert result.numerical.status == "PASS" and result.tangent.membership == "IN_TANGENT"
    assert result.formal.status == "VERIFIED" and result.formal.type_checked, result.to_dict()
    assert result.formal.candidate_bound and result.formal.derivative_bound
    assert set(result.formal.axioms) <= STANDARD_AXIOMS
    assert result.proof_scope.tangent_connection == "DECLARED"
    assert result.proof_scope.candidate_membership == "PROVED"
    assert result.proof_scope.candidate_representation == "PROVED"
    assert result.verdict == pipeline.Verdict.FORMALLY_VERIFIED

    route = routes.select_route(spec, result.candidate_node)
    assert route is not None and result.derivative_node is not None
    wrong_candidate = Mul((Const(Fraction(-1)), result.candidate_node))
    wrong = route.generate_with_derivative(spec, wrong_candidate, result.derivative_node)
    rejection = check_artifact(wrong.source, wrong.theorem_name,
                               tmp_path / "wrong_candidate.lean", timeout=3000,
                               expected_type=wrong.expected_type,
                               candidate_binding=wrong.candidate_binding,
                               prelude_pins=wrong.prelude_pins)
    (tmp_path / "wrong_candidate.json").write_text(json.dumps(rejection.to_dict(), indent=2),
                                                     encoding="utf-8")
    assert rejection.status == "PROOF_FAILED" and rejection.returncode != 0

    wrong_derivative = Mul((Const(Fraction(-1)), result.derivative_node))
    changed = route.generate_with_derivative(spec, result.candidate_node, wrong_derivative)
    rejection = check_artifact(changed.source, changed.theorem_name,
                               tmp_path / "wrong_derivative.lean", timeout=3000,
                               expected_type=changed.expected_type,
                               candidate_binding=changed.candidate_binding,
                               prelude_pins=changed.prelude_pins)
    (tmp_path / "wrong_derivative.json").write_text(json.dumps(rejection.to_dict(), indent=2),
                                                      encoding="utf-8")
    assert rejection.status == "PROOF_FAILED" and rejection.returncode != 0


def test_a16_model_mutation_cannot_reuse_restricted_route(tmp_path):
    all_free = {"X": "unrestricted", "A": "unrestricted", "Y": "unrestricted"}
    spec = factorized(all_free)
    result = pipeline.run(spec, artifact_dir=tmp_path, skip_formal=True,
                          skip_continuous=True)
    route = routes.select_route(spec, result.candidate_node)
    assert route is None or route.name != "retained_chain_projection_geometry"
