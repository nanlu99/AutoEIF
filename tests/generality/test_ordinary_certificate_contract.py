"""Request reconstruction controls; no benchmark or expected EIF dispatch."""
import hashlib
import json
import os
from dataclasses import replace
from fractions import Fraction

import pytest

from autoeif import pipeline
from autoeif.formal.config import DEFAULT_CONFIG
from autoeif.formal.lean_codegen import lean_lambda
from autoeif.formal.ordinary_contract import ordinary_contract
from autoeif.formal.routes import (
    ExpressionTargetDerivativeFullTangent,
    RepresenterFullTangent,
    select_route,
)
from autoeif.ir import Const, Mul
from autoeif.numeric import DiscreteLaw
from autoeif.report import to_json
from autoeif.spec import ProblemSpec


def _coord(name):
    return {"op": "coord", "name": name}


def _mean(body, over):
    return {"op": "expectation", "body": body, "over": over, "law": "P"}


@pytest.fixture(params=["cubic_product", "cross_covariance"])
def example(request, tmp_path):
    if request.param == "cubic_product":
        obs = ["Alpha", "Beta", "Gamma"]
        body = {"op": "add", "args": [
            _mean({"op": "pow", "base": _coord("Alpha"), "power": 3}, obs),
            {"op": "mul", "args": [_mean(_coord("Beta"), obs),
                                    _mean(_coord("Gamma"), obs)]}]}
        points = ((-2, 1, 4), (1, -3, 2), (3, 5, -1), (4, 2, 3))
    else:
        obs = ["Rho", "Sigma"]
        body = {"op": "sub", "args": [
            _mean({"op": "mul", "args": [_coord("Rho"), _coord("Sigma")]}, obs),
            {"op": "mul", "args": [_mean(_coord("Rho"), obs),
                                    _mean(_coord("Sigma"), obs)]}]}
        points = ((-4, 3), (2, -1), (5, 7), (1, 2))
    spec = ProblemSpec.from_dict({
        "estimand": {"kind": "expression", "program": {
            "version": 1, "definitions": {}, "body": body}},
        "model": {"kind": "nonparametric", "observation": obs}})
    law = DiscreteLaw(tuple(obs), tuple(tuple(Fraction(x) for x in p) for p in points),
                      (Fraction(1, 10), Fraction(1, 5), Fraction(3, 10), Fraction(2, 5)))
    baseline = pipeline.run(spec, laws=[law], artifact_dir=tmp_path / "derive",
                            skip_formal=True, skip_continuous=True)
    assert baseline.numerical.status == "PASS", baseline.to_dict()
    route = select_route(spec, baseline.candidate_node)
    artifact = route.generate_with_derivative(spec, baseline.candidate_node,
                                               baseline.derivative_node)
    return baseline, route, artifact, law


def _contract(example):
    result, route, _, _ = example
    return ordinary_contract(result.spec, route, result.candidate_node, result.derivative_node)


def test_request_contract_does_not_call_the_proposer(example, monkeypatch):
    _, route, artifact, _ = example
    def forbidden(*args, **kwargs):
        raise AssertionError("request reconstruction called the generator")
    monkeypatch.setattr(type(route), "generate_with_derivative", forbidden)
    contract = _contract(example)
    assert contract is not None
    assert contract.artifact_error(replace(artifact,
        candidate_binding=list(artifact.candidate_binding),
        statement_names=list(artifact.statement_names))) == ""
    assert contract.artifact_error(artifact) == ""
    assert contract.expected_type == artifact.expected_type
    assert contract.bindings == artifact.candidate_binding
    assert contract.reporting_scope(artifact) is artifact.scope


@pytest.mark.parametrize("mutant", ["fake", "type", "candidate", "derivative", "scope", "malformed_scope", "malformed_candidate_binding", "malformed_statement_names"])
def test_pipeline_rejects_changed_ordinary_contract(example, tmp_path, monkeypatch, mutant):
    result, route, artifact, law = example
    changes = {}
    if mutant == "fake":
        changes = dict(source="theorem fake : True := by trivial\n#print axioms fake\n",
            theorem_name="fake", module_name="Fake", expected_type="True",
            candidate_binding=("True = True", "True = True"), prelude_pins=())
    elif mutant == "type":
        changes = dict(expected_type="True")
    elif mutant in ("candidate", "derivative"):
        wrong_candidate = (Mul((Const(Fraction(-1)), result.candidate_node))
                           if mutant == "candidate" else result.candidate_node)
        wrong_derivative = (Mul((Const(Fraction(-1)), result.derivative_node))
                            if mutant == "derivative" else result.derivative_node)
        different = ordinary_contract(result.spec, route, wrong_candidate, wrong_derivative)
        assert different.bindings != artifact.candidate_binding
        changes = dict(candidate_binding=different.bindings)
    elif mutant == "scope":
        changes = dict(scope=replace(artifact.scope,
                                    functional_derivative_lean="PROVED_DECLARED_MODEL"))
    elif mutant == "malformed_candidate_binding":
        changes = dict(candidate_binding=None)
    elif mutant == "malformed_statement_names":
        changes = dict(statement_names=None)
    else:
        changes = dict(scope=None)
    substituted = replace(artifact, **changes)
    monkeypatch.setattr(type(route), "generate_with_derivative", lambda *a, **k: substituted)
    # A metadata refusal must happen without invoking Lean at all.
    def no_checker(*args, **kwargs):
        raise AssertionError("invalid contract reached Lean")
    monkeypatch.setattr(pipeline, "check_artifact", no_checker)
    checked = pipeline.run(result.spec, laws=[law], artifact_dir=tmp_path / mutant,
                           skip_continuous=True)
    assert checked.formal.status == "REJECTED", checked.to_dict()
    assert "request contract" in checked.formal.reason
    assert checked.verdict != pipeline.Verdict.FORMALLY_VERIFIED
    assert not checked.proof_scope.certified_eif_relative_to_compiled_derivative


def test_named_contract_preserves_existing_equation_order(tmp_path):
    for kind, params, obs in [
        ("mean", {"of": "Renamed"}, ["Renamed"]),
        ("variance", {"of": "Renamed"}, ["Renamed"]),
        ("covariance", {"of": "Left", "other": "Right"}, ["Right", "Left"]),
    ]:
        spec = ProblemSpec.from_dict({"estimand": dict(kind=kind, **params),
            "model": {"kind": "nonparametric", "observation": obs}})
        result = pipeline.run(spec, artifact_dir=tmp_path / kind, skip_formal=True,
                              skip_continuous=True)
        route = select_route(spec, result.candidate_node)
        assert type(route) is RepresenterFullTangent
        artifact = route.generate(spec, result.candidate_node)
        contract = ordinary_contract(spec, route, result.candidate_node, result.derivative_node)
        assert contract.artifact_error(artifact) == ""
        assert contract.bindings == artifact.candidate_binding


def test_opt_in_subclass_is_explicitly_outside_this_renderer(example):
    result, _, _, _ = example
    assert ordinary_contract(result.spec, ExpressionTargetDerivativeFullTangent(),
                             result.candidate_node, result.derivative_node) is None


@pytest.fixture
def lean_ready():
    if os.environ.get("AUTOEIF_REQUIRE_LEAN") != "1":
        pytest.skip("opt-in: set AUTOEIF_REQUIRE_LEAN=1 (needs the pinned Lean environment)")
    assert DEFAULT_CONFIG.available()


def test_real_lean_positive_and_source_mutation(example, lean_ready, tmp_path, monkeypatch):
    result, route, artifact, law = example
    checked = pipeline.run(result.spec, laws=[law], artifact_dir=tmp_path / "positive",
                           skip_continuous=True)
    assert checked.verdict == pipeline.Verdict.FORMALLY_VERIFIED, checked.to_dict()
    assert checked.formal.candidate_bound and checked.formal.derivative_bound
    assert checked.candidate_sha == result.candidate_sha
    assert checked.derivative_sha == result.derivative_sha
    source_file = tmp_path / "positive" / f"{artifact.module_name}_{result.candidate_sha[:12]}.lean"
    # runner appends its independent witness; the generator's source itself is
    # preserved byte for byte and must occur as the exact prefix.
    assert source_file.read_text().startswith(artifact.source)
    (tmp_path / "positive.json").write_text(to_json(checked), encoding="utf-8")
    (tmp_path / "generated_source_sha256.json").write_text(json.dumps({
        "source_sha256": hashlib.sha256(artifact.source.encode()).hexdigest(),
        "candidate_sha256": checked.candidate_sha,
        "derivative_sha256": checked.derivative_sha}), encoding="utf-8")
    anchor = "\n  " + lean_lambda(result.derivative_node) + "\n"
    assert artifact.source.count(anchor) == 1
    substituted = replace(artifact, source=artifact.source.replace(
        anchor, "\n  fun _ => (0 : ℝ)\n", 1))
    monkeypatch.setattr(type(route), "generate_with_derivative", lambda *a, **k: substituted)
    bad = pipeline.run(result.spec, laws=[law], artifact_dir=tmp_path / "wrong_source",
                       skip_continuous=True)
    assert bad.formal.status in {"REJECTED", "COMPILE_FAILED", "PROOF_FAILED"}, bad.to_dict()
    assert bad.verdict != pipeline.Verdict.FORMALLY_VERIFIED
    assert not bad.proof_scope.certified_eif_relative_to_compiled_derivative
    (tmp_path / "source_mutation.json").write_text(to_json(bad), encoding="utf-8")


def test_assumption_prose_does_not_change_the_required_mathematical_hypotheses(
        example, tmp_path, monkeypatch):
    from autoeif.formal.runner import LeanResult
    result, route, artifact, law = example
    altered = replace(artifact, assumptions=(),
                      scope=replace(artifact.scope, notes=("Unauthenticated explanatory prose",)))
    contract = _contract(example)
    assert contract.artifact_error(altered) == ""
    monkeypatch.setattr(type(route), "generate_with_derivative", lambda *a, **k: altered)
    received = {}
    def capture(source, theorem, path, **kwargs):
        received.update(kwargs)
        return LeanResult(status="UNAVAILABLE", theorem=theorem,
                          expected_type=kwargs["expected_type"], reason="test capture")
    monkeypatch.setattr(pipeline, "check_artifact", capture)
    checked = pipeline.run(result.spec, laws=[law], artifact_dir=tmp_path / "prose",
                           skip_continuous=True)
    assert received["expected_type"] == contract.expected_type
    assert "[IsProbabilityMeasure P]" in received["expected_type"]
    assert "(hh : MemLp (hRepr P " in received["expected_type"]
    assert received["candidate_binding"] == contract.bindings
    assert checked.formal.expected_type == contract.expected_type
    assert checked.verdict != pipeline.Verdict.FORMALLY_VERIFIED


def test_named_contract_preserves_generator_coordinates_for_wrong_candidate(tmp_path):
    from autoeif.ir import Add, Obs
    spec = ProblemSpec.from_dict({"estimand": {"kind": "mean", "of": "Signal"},
        "model": {"kind": "nonparametric", "observation": ["Signal", "Ancillary"]}})
    result = pipeline.run(spec, artifact_dir=tmp_path / "derive_named", skip_formal=True,
                          skip_continuous=True)
    wrong = Add((result.candidate_node, Obs("Ancillary")))
    route = select_route(spec, wrong)
    artifact = route.generate(spec, wrong)
    contract = ordinary_contract(spec, route, wrong, result.derivative_node)
    # This proposal is mathematically wrong and still needs the kernel to reject
    # it; request authentication must reproduce existing generator coordinates.
    assert contract.artifact_error(artifact) == ""
    assert "Ancillary" in contract.bindings[0]
    assert "Ancillary" not in contract.bindings[1]


def test_unbound_stronger_headline_mode_remains_outside_ordinary_contract(
        tmp_path, monkeypatch):
    from autoeif.formal import routes
    spec = ProblemSpec.from_dict({"estimand": {"kind": "mean", "of": "Extra"},
        "model": {"kind": "nonparametric", "observation": ["Extra"]}})
    result = pipeline.run(spec, artifact_dir=tmp_path / "derive", skip_formal=True,
                          skip_continuous=True)
    monkeypatch.setattr(routes, "STRONG_BRIDGE_HEADLINE", True)
    assert ordinary_contract(spec, RepresenterFullTangent(), result.candidate_node,
                             result.derivative_node) is None
