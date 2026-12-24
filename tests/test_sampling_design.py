"""Sampling-design declarations and their scope; no adaptive experiment is executed here."""
from __future__ import annotations

import copy
import json
from dataclasses import FrozenInstanceError
from fractions import Fraction

import pytest

from autoeif.sampling_design import (
    SamplingDesignError,
    assess_design,
    parse_inference_request,
    parse_sampling_design,
)


def _assessment(design=None, request=None):
    return assess_design(parse_sampling_design(design),
                         parse_inference_request(request)).to_dict()


def _adaptive():
    return {
        "kind": "adaptive", "observation_unit": "round",
        "history": ["X_previous", "A_previous", "Y_previous"],
        "filtration": ["H_previous", "H_current"],
        "reveal_order": ["X", "A", "Y"],
        "policy": {"kind": "adaptive", "predictable": True,
                   "definition": {"source_id": "policy-v1", "law_id": "P",
                                  "table": [{"history": [0, 1], "probability": "1/4"}]}},
        "propensity": {"knowledge": "known", "recorded": True},
        "positivity": {"declared": True, "lower_bound": "1/4"},
        "stationarity": "stationary", "horizon": {"kind": "fixed", "value": 3},
        "stopping": {"kind": "fixed_horizon"},
        "provenance": {"source_id": "development-fixture", "law_ids": ["P", "Q"]},
    }


def test_absent_design_and_request_are_undeclared_not_iid():
    design = parse_sampling_design(None)
    assert design.kind == "not_declared"
    assert design.to_dict() == {"kind": "not_declared"}
    assert parse_inference_request(None).to_dict() == {"mode": "not_declared"}
    scope = _assessment()
    assert scope["scope"] == "population_only"
    assert not scope["design_declared"]
    assert not scope["iid_declared"]
    assert any("NOT_DECLARED" in message for message in scope["warnings"])


def test_explicit_iid_is_a_declaration_without_verification_upgrade():
    scope = _assessment({"kind": "iid", "observation_unit": "trajectory"},
                        {"mode": "population_derivative"})
    assert scope["design_declared"] and scope["iid_declared"]
    assert not scope["unsupported_design"] and not scope["unsupported_inference"]
    assert not scope["design_validity_established"]
    assert any("declared, not proved" in message for message in scope["warnings"])
    for key, value in scope.items():
        if key.endswith("_established") or key == "policy_semantics_validated":
            assert value is False


def test_adaptive_declaration_keeps_population_scope_and_refuses_sequential_claims():
    design = parse_sampling_design(_adaptive())
    scope = assess_design(design, parse_inference_request(
        {"mode": "sequential_efficiency"})).to_dict()
    assert scope["scope"] == "population_only"
    assert scope["unsupported_design"] and scope["unsupported_inference"]
    assert not scope["iid_declared"]
    assert not scope["conditional_centering_established"]
    assert not scope["sequential_efficiency_established"]
    assert design.positivity.lower_bound == Fraction(1, 4)
    assert design.policy.predictable is True  # declaration alone grants nothing


@pytest.mark.parametrize("mode", ["conditional_centering", "sequential_efficiency",
                                  "fixed_time", "anytime", "unsupported"])
def test_unsupported_inference_does_not_invalidate_applicable_population_scope(mode):
    scope = _assessment({"kind": "iid"}, {"mode": mode})
    assert scope["scope"] == "population_only"
    assert scope["unsupported_inference"]
    assert not scope["unsupported_design"]
    assert not scope["clt_established"]
    assert not scope["confidence_interval_validity_established"]


@pytest.mark.parametrize("patch", [
    {"horizon": {"kind": "random"}},
    {"stopping": {"kind": "optional", "definition": {"rule": "owner-specified"}}},
    {"stationarity": "nonstationary"},
    {"policy": {"kind": "unsupported", "definition": {"name": "opaque"}}},
])
def test_iid_label_cannot_hide_unsupported_design_material(patch):
    scope = _assessment({"kind": "iid", **patch})
    assert scope["iid_declared"] and scope["unsupported_design"]
    assert not scope["design_validity_established"]


def test_canonical_roundtrip_is_immutable_and_preserves_order_and_provenance():
    raw = _adaptive()
    original = copy.deepcopy(raw)
    parsed = parse_sampling_design(raw)
    raw["policy"]["definition"]["table"][0]["history"].append(99)
    assert parsed.to_dict() == original
    dumped = json.dumps(parsed.to_dict(), sort_keys=True)
    replayed = parse_sampling_design(json.loads(dumped))
    assert replayed == parsed
    assert hash(replayed) == hash(parsed)
    assert replayed.history == ("X_previous", "A_previous", "Y_previous")
    assert replayed.reveal_order == ("X", "A", "Y")
    with pytest.raises(FrozenInstanceError):
        parsed.kind = "iid"
    detached = replayed.to_dict()
    detached["policy"]["definition"]["source_id"] = "changed"
    assert replayed.to_dict() == original


@pytest.mark.parametrize("path", ["source_id", "law_id"])
def test_opaque_policy_source_and_law_changes_remain_material(path):
    raw = _adaptive()
    before = parse_sampling_design(raw)
    raw["policy"]["definition"][path] = "different"
    after = parse_sampling_design(raw)
    assert after != before
    assert after.to_dict() != before.to_dict()


def test_opaque_objects_canonicalize_keys_without_sorting_history_or_reveal_order():
    raw = _adaptive()
    before = parse_sampling_design(raw)
    definition = raw["policy"]["definition"]
    raw["policy"]["definition"] = dict(reversed(list(definition.items())))
    assert parse_sampling_design(raw) == before
    raw["reveal_order"] = ["Y", "A", "X"]
    assert parse_sampling_design(raw) != before


def test_request_roundtrip_retains_material_provenance():
    raw = {"mode": "anytime", "provenance": {"source_id": "request-v1"}}
    parsed = parse_inference_request(raw)
    assert parse_inference_request(json.loads(json.dumps(parsed.to_dict()))) == parsed
    assert parsed.to_dict() == raw


@pytest.mark.parametrize("knowledge,recorded", [("known", False), ("unknown", True),
                                                ("known", True), ("unknown", False)])
def test_propensity_knowledge_and_recording_are_distinct_declarations(knowledge, recorded):
    raw = _adaptive()
    raw["propensity"] = {"knowledge": knowledge, "recorded": recorded}
    parsed = parse_sampling_design(raw)
    assert parsed.propensity.knowledge == knowledge
    assert parsed.propensity.recorded is recorded
    assert _assessment(raw)["unsupported_design"]


@pytest.mark.parametrize("propensity", [
    {"knowledge": True}, {"knowledge": "known_and_unknown"},
    {"known": True, "unknown": True}, {"knowledge": "known", "recorded": 1},
])
def test_invalid_or_ambiguous_propensity_declarations_are_refused(propensity):
    with pytest.raises(SamplingDesignError, match="sampling_design.propensity"):
        parse_sampling_design({"kind": "adaptive", "propensity": propensity})


@pytest.mark.parametrize("bound", ["1/4", Fraction(1, 4), 1])
def test_positivity_uses_exact_declared_bounds(bound):
    parsed = parse_sampling_design({"kind": "iid", "positivity": {
        "declared": True, "lower_bound": bound}})
    assert parsed.positivity.lower_bound == Fraction(bound)
    assert parse_sampling_design(parsed.to_dict()) == parsed


@pytest.mark.parametrize("positivity", [
    {"declared": True, "lower_bound": 0.25},
    {"declared": True, "lower_bound": True},
    {"declared": True, "lower_bound": "0"},
    {"declared": True, "lower_bound": "5/4"},
    {"declared": True, "lower_bound": "1/0"},
    {"declared": False, "lower_bound": "1/4"},
    {"lower_bound": "1/4"}, {"declared": "true"},
])
def test_invalid_positivity_is_not_silently_repaired(positivity):
    with pytest.raises(SamplingDesignError, match="positivity"):
        parse_sampling_design({"kind": "iid", "positivity": positivity})


def test_declared_positivity_with_unknown_bound_stays_distinct_from_a_bound():
    unknown = parse_sampling_design({"kind": "iid", "positivity": {"declared": True}})
    assert unknown.positivity.lower_bound is None
    assert unknown.to_dict()["positivity"] == {"declared": True}
    assert unknown != parse_sampling_design({"kind": "iid", "positivity": {
        "declared": True, "lower_bound": "1/4"}})


@pytest.mark.parametrize("definition", ["lambda h: 0.5", lambda h: 0.5,
                                       {"p": float("nan")}, {"p": float("inf")},
                                       {"p": object()}, {1: "invalid-key"}])
@pytest.mark.parametrize("section", ["policy", "stopping"])
def test_policy_and_stopping_accept_only_opaque_plain_json_objects(definition, section):
    with pytest.raises(SamplingDesignError, match=f"sampling_design.{section}.definition"):
        parse_sampling_design({"kind": "unsupported", section: {
            "kind": "unsupported", "definition": definition}})


@pytest.mark.parametrize("raw", [
    {}, {"kind": "ucb"}, {"kind": "iid", "reveall_order": ["Y"]},
    {"kind": "iid", "history": "H_previous"},
    {"kind": "iid", "horizon": {"kind": "fixed", "value": True}},
    {"kind": "iid", "horizon": {"kind": "fixed", "value": 0}},
    {"kind": "iid", "horizon": {"kind": "random", "value": 3}},
    {"kind": "iid", "stopping": {"kind": "fixed_horizon"}},
])
def test_malformed_designs_are_refused_with_paths(raw):
    with pytest.raises(SamplingDesignError, match="sampling_design"):
        parse_sampling_design(raw)


@pytest.mark.parametrize("raw", [{}, {"mode": "wald"}, {"mode": "fixed_time", "level": .95}])
def test_malformed_requests_are_refused_with_paths(raw):
    with pytest.raises(SamplingDesignError, match="inference_request"):
        parse_inference_request(raw)
