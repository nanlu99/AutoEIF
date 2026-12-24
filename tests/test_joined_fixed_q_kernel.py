"""Real fixed-reference certificates through the hardened runner.

These tests do not enable a public route. The source, candidate,
retained derivative and expected proposition are frozen independently before
checking the proposal. No unavailable or unfinished runner counts as success.
"""
import json
import os
from fractions import Fraction as F

import pytest
from _artifact_dir import create_artifact_dir
from test_joined_conditional_integration import _law, _source
from test_joined_formal_integration import _record_runner

from autoeif import pipeline
from autoeif.bundle import spec_record
from autoeif.formal import conditional_target_codegen as codegen
from autoeif.formal.config import DEFAULT_CONFIG
from autoeif.formal.runner import STANDARD_AXIOMS
from autoeif.ir import Add, Const, Mul, candidate_hash
from autoeif.numeric import DiscreteLaw
from autoeif.spec import ProblemSpec

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(os.environ.get("REQUIRE_LEAN") != "1",
                       reason="requires the pinned Lean environment"),
]


@pytest.mark.parametrize("variant", ["correct", "candidate-sign", "candidate-shift",
                                    "derivative-sign", "source-weight-binding"])
def test_real_fixed_q_source_candidate_certificate(monkeypatch, tmp_path, variant):
    assert DEFAULT_CONFIG.available(), "configured Lean unavailable; no proof established"
    spec = _source(fixed_outer=True)
    derived = pipeline.run(spec, laws=[_law(spec)], skip_formal=True,
                           skip_continuous=True, artifact_dir=tmp_path / "derive")
    assert derived.numerical is not None and derived.numerical.status == "PASS", derived.to_dict()
    candidate, derivative = derived.candidate_node, derived.derivative_node
    assert candidate is not None and derivative is not None
    if variant == "candidate-sign":
        candidate = Mul((Const(F(-1)), candidate))
    elif variant == "candidate-shift":
        candidate = Add((candidate, Const(F(1))))
    elif variant == "derivative-sign":
        derivative = Mul((Const(F(-1)), derivative))

    # Rebuild the checker contract from the frozen inputs, not proposed text.
    contract = codegen.fixed_q_conditional_contract(spec, candidate, derivative)
    artifact = codegen.generate_fixed_q_conditional_artifact(spec, candidate, derivative)
    assert artifact.expected_type == contract.expected_type
    assert artifact.candidate_binding == contract.bindings
    bindings = contract.bindings
    if variant == "source-weight-binding":
        record = spec_record(spec)
        record["estimand"]["program"]["laws"]["Q"]["weights"] = ["3/4", "1/4"]
        changed = codegen.fixed_q_conditional_contract(
            ProblemSpec.from_dict(record), candidate, derivative)
        assert changed.bindings[3] != bindings[3]
        bindings = (*bindings[:3], changed.bindings[3])

    evidence = create_artifact_dir(__file__, variant) or tmp_path / "evidence"
    check = _record_runner(monkeypatch, evidence)
    (evidence / "inputs.json").write_text(json.dumps({
        "variant": variant, "source": spec_record(spec),
        "candidate_sha": candidate_hash(candidate), "derivative_sha": candidate_hash(derivative),
        "candidate": candidate.serialize(), "derivative": derivative.serialize(),
        "scope": "certificate without a public route; bounded affine scores only",
    }, indent=2), encoding="utf-8")
    result = check(artifact.source, artifact.theorem_name, tmp_path / "fixedq.lean",
                   expected_type=contract.expected_type, candidate_binding=bindings,
                   prelude_pins=artifact.prelude_pins, statement_names=contract.statement_names)
    if variant == "correct":
        assert result.status == "VERIFIED", result.to_dict()
        assert result.type_checked and result.candidate_bound and result.derivative_bound
        assert set(result.axioms) <= STANDARD_AXIOMS
    else:
        assert result.status in {"PROOF_FAILED", "REJECTED"}, result.to_dict()
        assert not (result.status == "VERIFIED" or result.candidate_bound)


@pytest.mark.parametrize("case", ["conditional", "mean"])
def test_real_certificates_retain_their_context(monkeypatch, tmp_path, case):
    """Persist real proof/binding evidence, not just an asserted status."""
    assert DEFAULT_CONFIG.available(), "configured Lean unavailable; no proof established"
    spec = _source()
    if case == "mean":
        spec = ProblemSpec.from_dict({
            "estimand": {"kind": "mean", "of": "Y"},
            "model": {"kind": "nonparametric", "observation": ["Y"]},
        })
        law = DiscreteLaw(("Y",), ((F(0),), (F(3),)), (F(1, 3), F(2, 3)))
    else:
        law = _law(spec)
    evidence = create_artifact_dir(__file__, f"context-{case}") or tmp_path / "evidence"
    _record_runner(monkeypatch, evidence)
    result = pipeline.run(spec, laws=[law], artifact_dir=tmp_path / "derive",
                          skip_continuous=True, prove_target_derivative=case == "conditional")
    (evidence / "inputs.json").write_text(json.dumps({
        "case": case, "source": spec_record(spec),
        "candidate_sha": result.candidate_sha, "derivative_sha": result.derivative_sha,
        "candidate": result.candidate_node.serialize() if result.candidate_node else None,
        "derivative": result.derivative_node.serialize() if result.derivative_node else None,
    }, indent=2), encoding="utf-8")
    assert result.numerical is not None and result.numerical.status == "PASS", result.to_dict()
    assert result.verdict == pipeline.Verdict.FORMALLY_VERIFIED, result.to_dict()
    assert result.formal is not None
    assert result.formal.type_checked and result.formal.candidate_bound and result.formal.derivative_bound
    assert set(result.formal.axioms) <= STANDARD_AXIOMS
    if case == "conditional":
        assert result.proof_scope.functional_derivative_statement_bound
        assert result.proof_scope.functional_derivative_lean == "PROVED_NAMED_PATH_CLASS"
    else:
        assert result.route == "representer_full_tangent"
    # Mean carries the bounded-affine optional proof; its scope is not NONE.
    assert result.proof_scope.symbolic_derivative == "TRUSTED_COMPILER"


def test_real_f04_pin_context_capture(monkeypatch, tmp_path):
    """Retain the real audit of the F04 pin context."""
    import test_prelude_pinning_lean as pin_tests

    assert DEFAULT_CONFIG.available(), "configured Lean unavailable; no proof established"
    evidence = create_artifact_dir(__file__, "f04-context") or tmp_path / "evidence"
    check = _record_runner(monkeypatch, evidence)
    monkeypatch.setattr(pin_tests, "check_artifact", check)
    # Keep every assertion of the original certificate test. The wrapper saves
    # source, reference, result and audit even when this exact assertion fails.
    pin_tests._honest("F04", tmp_path)
