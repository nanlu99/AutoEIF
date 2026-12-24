"""Scope-only corruption controls for authentic opt-in source certificates."""
import hashlib
import json
import os
from dataclasses import asdict, replace
from fractions import Fraction as F

import pytest

from autoeif import pipeline
from autoeif.formal.config import DEFAULT_CONFIG
from autoeif.formal.routes import (
    ExpressionRepresenterFullTangent,
    ExpressionTargetDerivativeFullTangent,
    SelectedCompositionCore,
)
from autoeif.formal.runner import LeanResult
from autoeif.formal.source_scope import source_scope_contract
from autoeif.numeric import DiscreteLaw
from autoeif.report import to_json
from autoeif.spec import ProblemSpec


def _moment(name, observation, power=1):
    body = {"op": "coord", "name": name}
    if power != 1:
        body = {"op": "pow", "base": body, "power": power}
    return {"op": "expectation", "body": body, "over": observation, "law": "P"}


def _example(case):
    if case == "cubic_plus_mean_square":
        obs = ["East", "North"]
        body = {"op": "add", "args": [
            {"op": "pow", "base": _moment("East", obs), "power": 2},
            {"op": "mul", "args": [{"op": "const", "value": "2/7"},
                                    _moment("North", obs, 3)]}]}
        points = ((-2, 4), (1, -1), (3, 2), (5, 6))
    else:
        obs = ["Ax", "By", "Cz"]
        body = {"op": "add", "args": [
            {"op": "mul", "args": [_moment(name, obs) for name in obs]},
            {"op": "mul", "args": [{"op": "const", "value": "7/5"},
                                    _moment("Ax", obs, 2)]}]}
        points = ((-1, 2, 4), (2, -3, 1), (4, 1, 3), (6, 5, -2))
    spec = ProblemSpec.from_dict({"estimand": {"kind": "expression", "program": {
        "version": 1, "definitions": {}, "body": body}},
        "model": {"kind": "nonparametric", "observation": obs}})
    law = DiscreteLaw(tuple(obs), tuple(tuple(map(F, p)) for p in points),
                      (F(1, 10), F(1, 5), F(3, 10), F(2, 5)))
    return spec, law


@pytest.mark.parametrize("case", ["cubic_plus_mean_square", "triple_product_plus_square"])
def test_real_source_scope_upgrade_is_rejected(case, tmp_path, monkeypatch):
    if os.environ.get("AUTOEIF_REQUIRE_LEAN") != "1":
        pytest.skip("opt-in: set AUTOEIF_REQUIRE_LEAN=1 (needs the pinned Lean environment)")
    assert DEFAULT_CONFIG.available()
    spec, law = _example(case)
    positive = pipeline.run(spec, laws=[law], artifact_dir=tmp_path / "positive",
                            skip_continuous=True, prove_target_derivative=True)
    (tmp_path / "positive.json").write_text(to_json(positive), encoding="utf-8")
    assert positive.verdict == pipeline.Verdict.FORMALLY_VERIFIED, positive.to_dict()
    assert positive.proof_scope.functional_derivative_lean == "PROVED_BOUNDED_SCORE_PATH_CLASS"
    assert positive.proof_scope.tangent_connection == "STRUCTURAL"
    original = ExpressionTargetDerivativeFullTangent.generate_with_derivative
    records = []
    def upgraded(self, *args, **kwargs):
        artifact = original(self, *args, **kwargs)
        altered = replace(artifact, scope=replace(artifact.scope,
            functional_derivative_lean="PROVED_DECLARED_MODEL", tangent_connection="PROVED"))
        assert artifact.source == altered.source
        assert artifact.expected_type == altered.expected_type
        assert artifact.candidate_binding == altered.candidate_binding
        assert artifact.statement_names == altered.statement_names
        records.append({"source_sha256": hashlib.sha256(artifact.source.encode()).hexdigest(),
            "expected_type": artifact.expected_type, "bindings": artifact.candidate_binding,
            "scope_before": asdict(artifact.scope), "scope_after": asdict(altered.scope)})
        return altered
    monkeypatch.setattr(ExpressionTargetDerivativeFullTangent, "generate_with_derivative", upgraded)
    checked = pipeline.run(spec, laws=[law], artifact_dir=tmp_path / "scope_mutant",
                           skip_continuous=True, prove_target_derivative=True)
    (tmp_path / "scope_mutant.json").write_text(to_json(checked), encoding="utf-8")
    (tmp_path / "scope_only_change.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    (tmp_path / "transcript.txt").write_text(
        "\n".join((checked.formal.stdout or "", checked.formal.stderr or "", checked.formal.reason)),
        encoding="utf-8")
    assert checked.formal.status == "REJECTED", checked.to_dict()
    assert checked.proof_scope.functional_derivative_lean != "PROVED_DECLARED_MODEL"
    assert checked.proof_scope.tangent_connection != "PROVED"


def test_semantic_scope_selector_uses_existing_constructors_without_generation(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("scope selection called a source proposer")
    for route in (ExpressionTargetDerivativeFullTangent(), SelectedCompositionCore()):
        monkeypatch.setattr(type(route), "generate_with_derivative", forbidden)
        contract = source_scope_contract(route)
        assert contract.expected.candidate_representation == "PROVED"
        assert contract.expected.tangent_connection == "STRUCTURAL"
        assert contract.expected.candidate_membership == "PROVED"
        wanted = ("NONE" if type(route) is SelectedCompositionCore
                  else "PROVED_NAMED_PATH_CLASS")
        assert contract.expected.functional_derivative_lean == wanted
        assert contract.reason(contract.expected) == ""
        assert contract.reason(replace(contract.expected,
            functional_derivative_lean="PROVED_DECLARED_MODEL"))
        assert contract.reason(replace(contract.expected, tangent_connection="PROVED"))
        assert contract.reason(None)
        assert contract.reason(replace(contract.expected, notes=("Different explanation",))) == ""
    assert source_scope_contract(ExpressionRepresenterFullTangent()) is None


@pytest.mark.parametrize("case", ["cubic_plus_mean_square", "triple_product_plus_square"])
@pytest.mark.parametrize("mutation", ["all_model", "tangent", "prechecked", "missing"])
@pytest.mark.parametrize("proof_task", [False, True])
def test_semantic_scope_mutants_refused_before_checker(case, mutation, proof_task,
                                                       tmp_path, monkeypatch):
    spec, law = _example(case)
    derived = pipeline.run(spec, laws=[law], artifact_dir=tmp_path / "derive",
                           skip_continuous=True, skip_formal=True)
    route = ExpressionTargetDerivativeFullTangent()
    artifact = route.generate_with_derivative(spec, derived.candidate_node, derived.derivative_node)
    scope = (None if mutation == "missing" else
             replace(artifact.scope, **{
                 "all_model": {"functional_derivative_lean": "PROVED_DECLARED_MODEL"},
                 "tangent": {"tangent_connection": "PROVED"},
                 "prechecked": {"lean_typechecked": True, "axiom_audit": "PASS"},
             }[mutation]))
    changed = replace(artifact, scope=scope)
    monkeypatch.setattr(type(route), "generate_with_derivative", lambda *a, **k: changed)
    def forbidden(*args, **kwargs):
        raise AssertionError("corrupted semantic scope reached Lean")
    monkeypatch.setattr(pipeline, "check_artifact", forbidden)
    checked = pipeline.run(spec, laws=[law], artifact_dir=tmp_path / "mutant",
                           skip_continuous=True, prove_target_derivative=True,
                           prepare_proof_task=proof_task)
    assert checked.formal.status == "REJECTED", checked.to_dict()
    assert "semantic proof scope" in checked.formal.reason
    assert checked.proof_task is None
    assert not checked.proof_scope.certified_eif_relative_to_compiled_derivative


def test_missing_infrastructure_remains_unavailable_for_authentic_scope(tmp_path, monkeypatch):
    spec, law = _example("cubic_plus_mean_square")
    def unavailable(source, theorem, path, **kwargs):
        return LeanResult(status="UNAVAILABLE", theorem=theorem, reason="test wiring only")
    monkeypatch.setattr(pipeline, "check_artifact", unavailable)
    checked = pipeline.run(spec, laws=[law], artifact_dir=tmp_path / "unavailable",
                           skip_continuous=True, prove_target_derivative=True)
    assert checked.formal.status == "UNAVAILABLE"
    assert checked.proof_scope.functional_derivative_lean == "NONE"
    assert not checked.proof_scope.certified_eif_relative_to_compiled_derivative
