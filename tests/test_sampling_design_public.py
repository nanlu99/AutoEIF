"""Public parsing, source binding and reporting of a sampling design do not certify it."""
from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import replace
from fractions import Fraction

import pytest

from autoeif.bundle import spec_record
from autoeif.ir import candidate_hash
from autoeif.numeric import DiscreteLaw
from autoeif.pipeline import PipelineResult, Verdict, replay_raw_report, run
from autoeif.report import to_json, to_markdown
from autoeif.sampling_design import InferenceRequest, OpaqueDefinition, SamplingDesign
from autoeif.spec import ProblemSpec, SpecError


def mean_input():
    return {"estimand": {"kind": "mean", "of": "Y"},
            "model": {"kind": "nonparametric", "observation": ["Y"]}}


def test_undeclared_source_record_remains_exactly_unchanged_and_is_not_iid_evidence():
    original = mean_input()
    spec = ProblemSpec.from_dict(original)
    assert spec_record(spec) == {
        "estimand": original["estimand"],
        "model": {**original["model"], "assumptions": []},
    }
    report = PipelineResult(spec, Verdict.DERIVATION_FAILED, error="not run")
    scope = report.to_dict()["sampling_design_scope"]
    assert scope["declarations"] == {}
    assert not scope["design_declared"] and not scope["iid_declared"]
    assert not scope["design_validity_established"]
    assert "NOT_DECLARED" in to_markdown(report)


def test_material_design_request_and_history_survive_source_roundtrip():
    original = mean_input()
    original["sampling_design"] = {
        "kind": "adaptive", "observation_unit": "round",
        "history": ["Y_previous", "A_previous"], "reveal_order": ["X", "A", "Y"],
        "policy": {"kind": "adaptive", "predictable": True,
                   "definition": {"source_id": "primitive-policy-v1", "law_id": "P"}},
        "propensity": {"knowledge": "known", "recorded": True},
        "horizon": {"kind": "fixed", "value": 3},
        "stopping": {"kind": "fixed_horizon"},
    }
    original["inference_request"] = {"mode": "anytime"}
    spec = ProblemSpec.from_dict(original)
    spec.validate()
    record = spec_record(spec)
    assert ProblemSpec.from_dict(json.loads(json.dumps(record))) == spec
    scope = PipelineResult(spec, Verdict.DERIVATION_FAILED).sampling_design_scope
    assert scope["unsupported_design"] and scope["unsupported_inference"]
    assert scope["declarations"]["sampling_design"]["history"] == ["Y_previous", "A_previous"]
    assert scope["declarations"]["inference_request"] == {"mode": "anytime"}
    assert not scope["confidence_interval_validity_established"]
    changed = deepcopy(original)
    changed["sampling_design"]["policy"]["definition"]["law_id"] = "Q"
    other = PipelineResult(ProblemSpec.from_dict(changed), Verdict.DERIVATION_FAILED)
    assert other.sampling_design_scope["source_spec_sha256"] != scope["source_spec_sha256"]


@pytest.mark.parametrize("section", ["sampling_design", "inference_request"])
@pytest.mark.parametrize("bad", [None, "iid", ["iid"]])
def test_explicit_invalid_sections_do_not_become_absence(section, bad):
    original = mean_input()
    original[section] = bad
    with pytest.raises(SpecError, match=section):
        ProblemSpec.from_dict(original)


def test_direct_typed_constructor_cannot_skip_declaration_validation():
    original = ProblemSpec.from_dict(mean_input())
    broken = replace(original, sampling_design=SamplingDesign(kind="not_a_supported_tag"))
    with pytest.raises(SpecError, match="sampling_design"):
        broken.validate()


@pytest.mark.parametrize("section,broken", [
    ("sampling_design", SamplingDesign(policy={"kind": "adaptive"})),
    ("sampling_design", SamplingDesign(provenance=OpaqueDefinition("not-json"))),
    ("inference_request", InferenceRequest(provenance=OpaqueDefinition("not-json"))),
    ("inference_request", InferenceRequest(provenance={"source": "invalid-type"})),
])
def test_invalid_nested_typed_declarations_raise_public_spec_error(section, broken):
    original = ProblemSpec.from_dict(mean_input())
    malformed = replace(original, **{section: broken})
    with pytest.raises(SpecError, match=section):
        malformed.validate()


def test_actual_population_pipeline_keeps_design_scope_separate():
    undeclared = run(ProblemSpec.from_dict(mean_input()), skip_formal=True, skip_continuous=True)
    original = mean_input()
    original["sampling_design"] = {"kind": "adaptive", "history": ["H_previous"],
                                   "propensity": {"knowledge": "known", "recorded": True}}
    original["inference_request"] = {"mode": "sequential_efficiency"}
    declared = run(ProblemSpec.from_dict(original), skip_formal=True, skip_continuous=True)
    assert declared.candidate_sha == undeclared.candidate_sha
    assert declared.verdict == undeclared.verdict
    assert declared.numerical is not None and declared.numerical.status == "PASS"
    scope = json.loads(to_json(declared))["sampling_design_scope"]
    assert scope["unsupported_design"] and scope["unsupported_inference"]
    assert not scope["design_validity_established"]
    assert not scope["sequential_efficiency_established"]
    assert "no iid fallback" in to_markdown(declared)


def test_explicit_design_and_inference_are_bound_in_actual_raw_replay(tmp_path):
    original = mean_input()
    original["estimand"] = {"kind": "expression", "program": {
        "version": 1, "definitions": {}, "body": {
            "op": "expectation", "body": {"op": "coord", "name": "Y"},
            "over": ["Y"], "law": "P"}}}
    original["model"]["structured_assumptions"] = [{"kind": "discrete", "of": "Y"}]
    original["sampling_design"] = {"kind": "adaptive", "history": ["past_Y"]}
    original["inference_request"] = {"mode": "population_derivative"}
    spec = ProblemSpec.from_dict(original)
    law = DiscreteLaw(("Y",), ((Fraction(0),), (Fraction(3),)),
                      (Fraction(1, 3), Fraction(2, 3)))
    result = run(spec, refold=False, laws=(law,), skip_formal=True,
                 skip_continuous=True, artifact_dir=tmp_path)
    assert result.raw_candidate_replay, result.to_dict()
    assert result.numerical is not None and result.numerical.status == "PASS"
    report = json.loads(to_json(result))
    restored_spec, restored_node = replay_raw_report(report)
    assert restored_spec == spec
    assert candidate_hash(restored_node) == result.candidate_sha
    assert restored_spec.sampling_record() == spec.sampling_record()
    for section, replacement in (
        ("sampling_design", {"kind": "iid"}),
        ("inference_request", {"mode": "anytime"}),
    ):
        tampered = deepcopy(report)
        tampered["source_spec"][section] = replacement
        with pytest.raises(ValueError, match="source specification hash mismatch"):
            replay_raw_report(tampered)
