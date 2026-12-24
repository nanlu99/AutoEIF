"""Source fidelity is separate from mathematical verification; no model calls."""
import copy
import json

import pytest

from autoeif.semantic_audit import DIMENSIONS, audit_source, normalized_spec
from autoeif.spec import ProblemSpec


def mean_spec():
    return ProblemSpec.from_dict({
        "estimand": {"kind": "mean", "of": "Y"},
        "model": {"kind": "nonparametric", "observation": ["Y"],
                  "structured_assumptions": [{"kind": "iid"}]},
    })


def reply(status="MATCH", findings=None, dimensions=None):
    return json.dumps({"status": status, "findings": findings or [],
                       "checked_dimensions": list(dimensions or DIMENSIONS)})


def test_swapped_levels_have_exact_grounded_source_and_parsed_field():
    source = "The ATE contrasts A = 1 versus A = 0. Observations are iid."
    spec = ProblemSpec.from_dict({
        "estimand": {"kind": "ate", "treatment": "A", "outcome": "Y",
                     "covariate": "X", "levels": [0, 1]},
        "model": {"kind": "nonparametric", "observation": ["X", "A", "Y"],
                  "structured_assumptions": [{"kind": "iid"}]},
    })
    result = audit_source(source, spec)
    assert result.status == "MISMATCH"
    f = result.findings[0]
    assert source[f["source_start"]:f["source_end"]] == f["source_quote"]
    assert f["field_path"] == "estimand.levels"
    assert f["spec_value"] == normalized_spec(spec)["estimand"]["levels"]


def test_dropped_iid_is_a_mismatch_not_a_math_verdict():
    spec = ProblemSpec.from_dict({"estimand": {"kind": "mean", "of": "Y"},
                                  "model": {"kind": "nonparametric",
                                            "observation": ["Y"]}})
    result = audit_source("Observations are iid; estimate the mean of Y.", spec)
    assert result.status == "MISMATCH"
    assert result.findings[0]["field_path"] == "model.structured_assumptions"
    assert "verdict" not in result.to_dict()


def test_match_requires_all_dimensions_and_fresh_source_only_request():
    prompts = []
    result = audit_source("Observations are iid. Estimate the mean of Y.", mean_spec(),
                          auditor=lambda p: prompts.append(p) or reply(),
                          model_identity="test/high-capability")
    assert result.status == "MATCH"
    assert set(result.checked_dimensions) == set(DIMENSIONS)
    assert len(prompts) == 1
    assert "Original source" in prompts[0] and "Normalized parsed specification" in prompts[0]
    assert "reference answer" not in prompts[0].lower()
    assert result.to_dict()["audit_model"] == "test/high-capability"
    assert result.to_dict()["prompt_sha256"]
    assert result.to_dict()["source_sha256"] != result.to_dict()["spec_sha256"]


@pytest.mark.parametrize("source", [
    "Estimate a root of the mean equation.",
    "Average the conditional mean over Q; perhaps Q is held fixed.",
    "Condition on X or on the full history?",
    'Do not use "A = 1 versus A = 0" as the target.',
    "The observations are not iid.",
])
def test_heuristics_never_claim_complete_match(source):
    result = audit_source(source, mean_spec())
    assert result.status in {"AMBIGUOUS", "AUDIT_UNAVAILABLE"}


@pytest.mark.parametrize("raw", ["", "not JSON", reply(dimensions=["roles"]),
                                     json.dumps({"status": "MATCH"})])
def test_invalid_auditor_output_fails_closed(raw):
    result = audit_source("Estimate the mean of Y.", mean_spec(),
                          auditor=lambda _: raw, model_identity="test/high-capability")
    assert result.status == "AUDIT_UNAVAILABLE"


@pytest.mark.parametrize("change", [
    {"source_quote": "invented"}, {"source_start": 1},
    {"field_path": "estimand.nonexistent"}, {"spec_value": "Z"},
])
def test_mismatch_auditor_grounding_is_validated(change):
    source = "Estimate the mean of Z."
    finding = {"dimension": "roles", "message": "Outcome changed",
               "source_quote": "Z", "source_start": source.index("Z"),
               "source_end": source.index("Z") + 1,
               "field_path": "estimand.of", "spec_value": "Y"}
    finding.update(change)
    result = audit_source(source, mean_spec(),
                          auditor=lambda _: reply("MISMATCH", [finding]),
                          model_identity="test/high-capability")
    assert result.status == "AUDIT_UNAVAILABLE"


def test_valid_grounded_mismatch_and_ambiguous_replies():
    source = "Estimate the mean of Z."
    f = {"dimension": "roles", "message": "Outcome changed", "source_quote": "Z",
         "source_start": 21, "source_end": 22,
         "field_path": "estimand.of", "spec_value": "Y"}
    assert source[21:22] == "Z"
    assert audit_source(source, mean_spec(), auditor=lambda _: reply("MISMATCH", [f]),
                        model_identity="test/high-capability").status == "MISMATCH"
    assert audit_source(source, mean_spec(), auditor=lambda _: reply("AMBIGUOUS"),
                        model_identity="test/high-capability").status == "AMBIGUOUS"


def test_no_source_is_not_fabricated_match():
    with pytest.raises(ValueError, match="source"):
        audit_source("", mean_spec())


def test_auditor_cannot_override_a_deterministic_contradiction():
    spec = ProblemSpec.from_dict({"estimand": {"kind": "mean", "of": "Y"},
                                  "model": {"kind": "nonparametric", "observation": ["Y"]}})
    called = []
    result = audit_source("Observations are iid. Estimate the mean of Y.", spec,
                          auditor=lambda p: called.append(p) or reply(),
                          model_identity="test/high-capability")
    assert result.status == "MISMATCH" and not called


def test_negated_or_quoted_contrast_is_not_a_deterministic_contradiction():
    spec = ProblemSpec.from_dict({
        "estimand": {"kind": "ate", "treatment": "A", "outcome": "Y",
                     "covariate": "X", "levels": [0, 1]},
        "model": {"kind": "nonparametric", "observation": ["X", "A", "Y"],
                  "structured_assumptions": [{"kind": "iid"}]},
    })
    for source in ['Do not estimate A = 1 versus A = 0.',
                   'An example says "A = 1 versus A = 0"; use a different contrast.']:
        assert audit_source(source, spec).status != "MISMATCH"


def test_offline_reply_requires_digest_binding_and_records_supplied_mode():
    source = "Estimate the mean of Y."
    spec = mean_spec()
    base = audit_source(source, spec)
    data = json.loads(reply())
    assert audit_source(source, spec, supplied_reply=json.dumps(data)).status == "AUDIT_UNAVAILABLE"
    data.update(source_sha256=base.source_sha256, spec_sha256=base.spec_sha256)
    result = audit_source(source, spec, supplied_reply=json.dumps(data))
    assert result.status == "MATCH" and result.to_dict()["audit_mode"] == "supplied"
    data["source_sha256"] = "0" * 64
    assert audit_source(source, spec, supplied_reply=json.dumps(data)).status == "AUDIT_UNAVAILABLE"


@pytest.mark.parametrize("source", [
    "Estimate the mean of Y. Is iid sampling appropriate?",
    "Assume Y is bounded. Discuss positivity; it is a research question.",
    "Do not assume positivity; observations are iid.",
    "Assume integrability. Would consistency be appropriate?",
])
def test_mentions_and_questions_are_not_positive_assumption_declarations(source):
    spec = ProblemSpec.from_dict({"estimand": {"kind": "mean", "of": "Y"},
                                  "model": {"kind": "nonparametric", "observation": ["Y"],
                                            "structured_assumptions": [{"kind": "iid"}]}})
    if "Is iid" in source:
        spec = ProblemSpec.from_dict({"estimand": {"kind": "mean", "of": "Y"},
                                      "model": {"kind": "nonparametric", "observation": ["Y"]}})
    assert audit_source(source, spec).status != "MISMATCH"


def test_coding_labels_do_not_determine_requested_contrast_direction():
    raw = {"estimand": {"kind": "ate", "treatment": "A", "outcome": "Y",
                        "covariate": "X", "levels": [0, 1]},
           "model": {"kind": "nonparametric", "observation": ["X", "A", "Y"],
                     "structured_assumptions": [{"kind": "iid"}]}}
    source = ("Treatment is coded 1 = treated and 0 = control. "
              "Estimate the average effect of control minus treatment.")
    assert audit_source(source, ProblemSpec.from_dict(raw)).status != "MISMATCH"
    assert audit_source("Estimate A = 1 versus A = 0.", ProblemSpec.from_dict(raw)).status == "MISMATCH"


def _primitive_expression(dimension):
    """Locally authored primitive contracts; no catalog/reference answers."""
    cond = {"op": "conditional_expectation", "body": {"op": "coord", "name": "Y"},
            "given": ["X"], "law": "P"}
    program = {"version": 1, "definitions": {"mu": cond}, "body": {
        "op": "expectation", "body": {"op": "ref", "name": "mu"},
        "over": ["X"], "law": "P"}, "laws": {
            "Q": {"kind": "fixed_finite", "coordinates": ["X"], "support": [[0], [1]],
                  "weights": ["1/4", "3/4"]}}}
    raw = {"estimand": {"kind": "expression", "program": program},
           "model": {"kind": "nonparametric", "observation": ["X", "Y"],
                     "structured_assumptions": [{"kind": "iid"}, {"kind": "discrete", "of": "X"}]}}
    if dimension == "conditioning":
        program["body"]["over"] = ["X", "Y"]
        source, quote = "Condition on Y before averaging.", "Y"
        path, value = "estimand.program.definitions.mu.given", ["X"]
        edited = copy.deepcopy(raw)
        edited["estimand"]["program"]["definitions"]["mu"]["given"] = ["Y"]
    elif dimension == "averaging_law":
        source, quote = "Average the conditional mean over fixed law Q.", "Q"
        path, value = "estimand.program.body.law", "P"
        edited = copy.deepcopy(raw)
        edited["estimand"]["program"]["body"]["law"] = "Q"
    elif dimension == "law_dependence":
        program["body"]["law"] = "Q"
        source, quote = "Hold the conditional mean fixed as P varies.", "fixed"
        path, value = "estimand.program.definitions.mu.law", "P"
        edited = copy.deepcopy(raw)
        edited["estimand"]["program"]["definitions"]["mu"] = {"op": "const", "value": 1}
    else:
        program["body"] = {"op": "root", "parameter": "theta", "equation": {
            "op": "sub", "args": [{"op": "parameter", "name": "theta"}, {
                "op": "expectation", "body": {"op": "coord", "name": "Y"},
                "over": ["Y"], "law": "P"}]}, "bracket": ["-2", "3/2"], "law": "P"}
        source, quote = "Select the unique root in (-3, 3).", "(-3, 3)"
        path, value = "estimand.program.body.bracket", ["-2", "3/2"]
        edited = copy.deepcopy(raw)
        edited["estimand"]["program"]["body"]["bracket"] = ["-3", "3"]
    return raw, source, quote, path, value, edited


@pytest.mark.parametrize("dimension", ["conditioning", "averaging_law", "law_dependence", "root_definition"])
def test_essential_semantic_dimensions_bind_real_normalized_primitive_fields(dimension):
    raw, source, quote, path, value, edited = _primitive_expression(dimension)
    spec, changed = ProblemSpec.from_dict(raw), ProblemSpec.from_dict(edited)
    spec.validate()
    changed.validate()
    f = {"dimension": dimension, "message": "Source and parsed declaration differ",
         "source_quote": quote, "source_start": source.index(quote),
         "source_end": source.index(quote) + len(quote), "field_path": path, "spec_value": value}
    result = audit_source(source, spec, auditor=lambda _: reply("MISMATCH", [f]),
                          model_identity="test/high-capability")
    assert result.status == "MISMATCH" and result.findings[0]["spec_value"] == value
    assert result.spec_sha256 != audit_source(source, changed).spec_sha256
    # Accepted control: the changed field is available to a fresh independent
    # request and a complete audit can match that reviewed interpretation.
    matching = audit_source(source, changed, auditor=lambda _: reply(),
                            model_identity="test/high-capability")
    assert matching.status == "MATCH" and matching.spec_sha256 != result.spec_sha256
    # The old grounded reply cannot be reused against the modified Spec.
    stale = audit_source(source, changed, auditor=lambda _: reply("MISMATCH", [f]),
                         model_identity="test/high-capability")
    assert stale.status == "AUDIT_UNAVAILABLE"


def test_embedded_sampling_question_does_not_assert_iid():
    source = "Investigate whether observations are iid. Estimate the mean of Y."
    spec = ProblemSpec.from_dict({"estimand": {"kind": "mean", "of": "Y"},
                                  "model": {"kind": "nonparametric", "observation": ["Y"]}})
    assert audit_source(source, spec).status == "AUDIT_UNAVAILABLE"
    assert audit_source("Observations are iid. Estimate the mean of Y.", spec).status == "MISMATCH"


def test_grounding_preserves_exact_json_types_boolean_is_not_integer():
    source = "Estimate the second raw moment of Y."
    spec = ProblemSpec.from_dict({"estimand": {"kind": "moment", "of": "Y", "power": 1},
                                  "model": {"kind": "nonparametric", "observation": ["Y"],
                                            "structured_assumptions": [{"kind": "iid"}]}})
    assert normalized_spec(spec)["estimand"]["power"] == 1
    quote = "second"
    f = {"dimension": "root_definition", "message": "Moment order differs", "source_quote": quote,
         "source_start": source.index(quote), "source_end": source.index(quote) + len(quote),
         "field_path": "estimand.power", "spec_value": True}
    assert audit_source(source, spec, auditor=lambda _: reply("MISMATCH", [f]),
                        model_identity="test/high-capability").status == "AUDIT_UNAVAILABLE"
    f["spec_value"] = 1
    assert audit_source(source, spec, auditor=lambda _: reply("MISMATCH", [f]),
                        model_identity="test/high-capability").status == "MISMATCH"
