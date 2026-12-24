"""Translate-and-execute keeps the stated model information; replies here are transport
doubles, not LLM evidence."""
from __future__ import annotations

import copy
import json

import pytest

from autoeif import execution, nl
from autoeif.bundle import spec_record
from autoeif.runtime_providers import ProviderReply


def _composition():
    return {
        "estimand": {"kind": "expression", "program": {
            "version": 2, "definitions": {}, "body": {
                "op": "expectation", "body": {
                    "op": "pow", "base": {"op": "add", "args": [
                        {"op": "coord", "name": "U"},
                        {"op": "const", "value": "1"}]}, "power": 3},
                "over": ["U"], "law": "P"}}},
        "model": {"kind": "nonparametric", "observation": ["U"],
                  "assumptions": ["The required moments are finite."],
                  "structured_assumptions": [
                      {"kind": "iid"}, {"kind": "discrete", "of": "U"}]},
    }


class _ReplyProvider:
    def __init__(self, response):
        self.response = response
        self.prompts = []

    def request(self, prompt, **kwargs):
        self.prompts.append(prompt)
        return ProviderReply("test-double", "PROPOSAL_RETURNED",
                             json.dumps(self.response), requested_model="test-double")


def test_a_version_2_composition_round_trips_through_the_actual_parser():
    payload = _composition()
    translated = nl.parse_response(json.dumps({"status": "ok", "spec": payload}))
    spec = nl.spec_from_translation(translated)
    assert spec_record(spec) == payload
    assert spec.estimand.params["program"].version == 2
    assert spec.model.discrete_coordinates == ("U",)


@pytest.mark.parametrize("mutation", ["omit_iid", "omit_discrete", "invent_restriction",
                                      "invent_fixed_law", "old_program_version"])
def test_runtime_confirmation_rejects_lost_or_invented_model_information(monkeypatch, mutation):
    canonical = _composition()
    changed = copy.deepcopy(canonical)
    if mutation in {"omit_iid", "omit_discrete"}:
        kind = "iid" if mutation == "omit_iid" else "discrete"
        changed["model"]["structured_assumptions"] = [
            entry for entry in changed["model"]["structured_assumptions"]
            if entry["kind"] != kind]
    elif mutation == "invent_restriction":
        changed["model"]["assumptions"].append("The validation support is the model support.")
    elif mutation == "invent_fixed_law":
        changed["estimand"]["program"]["laws"] = {
            "Q": {"kind": "fixed_finite", "coordinates": ["U"],
                  "support": [[-3], [4]], "weights": ["1/2", "1/2"]}}
        changed["estimand"]["program"]["body"]["law"] = "Q"
    else:
        changed["estimand"]["program"]["version"] = 1

    def forbidden_execution(*args, **kwargs):
        raise AssertionError("a mismatched translation reached execution")

    monkeypatch.setattr(execution, "execute", forbidden_execution)
    provider = _ReplyProvider({"status": "ok", "spec": changed,
                               "notes": ["Everything agrees with the confirmed task."]})
    result = execution.translate_and_execute(
        "Independent identically distributed discrete U, nonparametric model; "
        "target E_P[(U+1)^3], required moments finite. Numerical validation on "
        "{-3,4} with equal masses is not a model restriction.",
        provider=provider, mode="deterministic-first", confirmed_spec=canonical)
    assert result["status"] == "TRANSLATION_MISMATCH"
    assert len(provider.prompts) == 1


def test_missing_information_still_asks_questions_without_inventing_a_spec(monkeypatch):
    def forbidden_execution(*args, **kwargs):
        raise AssertionError("an incomplete translation reached execution")

    monkeypatch.setattr(execution, "execute", forbidden_execution)
    provider = _ReplyProvider({"status": "needs_clarification", "partial": {},
                               "questions": ["What are the target and model?"]})
    result = execution.translate_and_execute(
        "Derive an efficient influence function; the target and model are unspecified.",
        provider=provider, mode="deterministic-first")
    assert result["status"] == "NEEDS_CLARIFICATION"
    assert result["translation"]["spec"] == {}
    assert result["translation"]["questions"] == ["What are the target and model?"]


def test_parser_does_not_invent_sampling_or_modality_declarations():
    payload = _composition()
    del payload["model"]["structured_assumptions"]
    translated = nl.parse_response(json.dumps({"status": "ok", "spec": payload}))
    spec = nl.spec_from_translation(translated)
    assert spec.model.structured_assumptions == ()
    assert spec.model.discrete_coordinates == ()
