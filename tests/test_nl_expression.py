"""The bounded expression input is public without trusting translator prose.

All replies are hand-written. The default prompt advertises the expression grammar and
the structured assumptions.
"""
from __future__ import annotations

import copy
import json

import pytest

from autoeif import nl
from autoeif.spec import ProblemSpec
from autoeif.target import TargetProgram


def _spec(body):
    return {
        "estimand": {"kind": "expression", "program": {
            "version": 1, "definitions": {}, "body": body}},
        "model": {"kind": "nonparametric", "observation": ["Y"],
                  "structured_assumptions": [{"kind": "iid"}]},
    }


def _mean(power=1):
    body = {"op": "coord", "name": "Y"}
    if power != 1:
        body = {"op": "pow", "base": body, "power": power}
    return {"op": "expectation", "body": body, "over": ["Y"], "law": "P"}


def test_expression_field_and_example_agree_with_the_parser():
    fields = nl.ESTIMAND_FIELDS["expression"]
    assert [(f.name, f.required) for f in fields] == [("program", True)]
    example = nl.EXAMPLE_SPECS["expression"]
    assert example["estimand"]["program"] == fields[0].example
    spec = ProblemSpec.from_dict(example)
    spec.validate()
    assert isinstance(spec.estimand.params["program"], TargetProgram)
    assert spec.estimand.params["program"].body.op == "expectation"
    # Extending the grammar must not change the public example's target.
    assert example == {
        "estimand": {"kind": "expression", "program": {
            "version": 1, "definitions": {}, "body": _mean()}},
        "model": {"kind": "nonparametric", "observation": ["Y"]},
    }


def test_expression_checklist_and_grammar_require_the_actual_program():
    text = nl.checklist("expression")
    assert "program:" in text
    assert "version" in text and "definitions" in text and "body" in text
    grammar = nl.grammar_reference()
    assert "expression" in grammar
    assert "MARGINAL" in grammar
    for op in ("const", "coord", "ref", "add", "sub", "mul", "div", "pow",
               "expectation", "conditional_expectation"):
        assert f'"op": "{op}"' in grammar
    assert '"law": "P"' in grammar
    assert "Conditional expectations" in grammar
    assert "root" in grammar


def test_the_default_prompt_carries_the_expression_grammar_and_structured_assumptions():
    prompt = nl.translation_prompt("the mean of Y", kind="expression")
    assert prompt == nl.translation_prompt("the mean of Y", kind="expression",
                                           version=nl.DEFAULT_PROMPT_VERSION)
    assert "EXPRESSION TARGET PROGRAM" in prompt
    assert nl.structured_assumptions_reference(include_discrete=True) in prompt
    assert "not a proof" in prompt


def test_the_grammar_advertises_explicit_fixed_finite_laws():
    grammar = nl.grammar_reference()
    assert "optional 'laws'" in grammar
    for field in ('"Q"', '"kind": "fixed_finite"', '"coordinates"',
                  '"support"', '"weights"', '"law": "Q"'):
        assert field in grammar
    assert "held fixed" in grammar
    assert "sum to exactly 1" in grammar
    assert "256 rows" in grammar


def test_the_grammar_advertises_scoped_polynomial_scalar_roots():
    grammar = nl.grammar_reference()
    for field in ('"op": "parameter"', '"op": "root"', '"parameter": "theta"',
                  '"equation"', '"bracket"'):
        assert field in grammar
    for obligation in ("lexical", "degree at most 8", "open interval",
                       "exactly one simple interior root", "nonzero Jacobian"):
        assert obligation in grammar
    assert "nested roots inside root equations" in grammar
    assert "parameter-dependent denominators" in grammar


def test_the_grammar_requires_explicit_discrete_conditioning_contract():
    grammar = nl.grammar_reference()
    assert '{"kind": "discrete", "of": "X"}' in grammar
    assert "counting measure" in grammar
    assert "finite test law" in grammar
    assert "positive P probability" in grammar
    assert "Conditional expectations" in grammar
    assert "recompute them whenever P changes" in grammar


def test_the_grammar_distinguishes_expression_support_from_formal_routes():
    grammar = nl.grammar_reference()
    assert "FORMAL_VERIFICATION_UNSUPPORTED" in grammar
    assert "arithmetic" in grammar and "have a formal route that certifies" in grammar
    assert "compiled derivative" in grammar
    assert "roots have no formal route" in grammar
    assert "the compiled derivative is the derivative of the target" in grammar
    assert "implicit roots," not in grammar
    assert "fixed external laws or restricted-model geometry" not in grammar


def test_handwritten_fixed_law_translation_preserves_current_conditional_body():
    conditional = {"op": "conditional_expectation", "body": {"op": "coord", "name": "Y"},
                   "given": ["X"], "law": "P"}
    payload = _spec({"op": "expectation", "body": {"op": "ref", "name": "mu"},
                     "over": ["X"], "law": "Q"})
    payload["model"]["observation"] = ["X", "Y"]
    payload["model"]["structured_assumptions"].append({"kind": "discrete", "of": "X"})
    program = payload["estimand"]["program"]
    program["definitions"] = {"mu": conditional}
    program["laws"] = {"Q": {"kind": "fixed_finite", "coordinates": ["X"],
                              "support": [[0], [1]], "weights": ["1/4", "3/4"]}}
    translated = nl.parse_response(json.dumps({"status": "ok", "spec": payload,
                                               "notes": ["Freeze mu too."]}))
    spec = nl.spec_from_translation(translated)
    actual = spec.estimand.params["program"]
    assert actual.to_dict()["definitions"]["mu"] == conditional
    assert actual.to_dict()["body"]["law"] == "Q"
    assert spec.model.discrete_coordinates == ("X",)
    assert "held fixed law Q" in nl.echo(spec)
    assert "mu := E_P[Y | X]" in nl.echo(spec)


def test_handwritten_selected_root_translation_preserves_equation_and_open_bracket():
    root = {"op": "root", "parameter": "theta", "equation": {
        "op": "sub", "args": [{"op": "parameter", "name": "theta"}, _mean()]},
        "bracket": ["-2", "3/2"], "law": "P"}
    payload = _spec(root)
    translated = nl.parse_response(json.dumps({"status": "ok", "spec": payload,
                                               "notes": ["This is already formally proved."]}))
    spec = nl.spec_from_translation(translated)
    assert spec.estimand.params["program"].to_dict()["body"] == root
    rendered = nl.echo(spec)
    assert "root theta in (-2, 3/2)" in rendered
    assert "unique interior root with nonzero Jacobian" in rendered
    assert "already formally proved" not in rendered


def test_translate_and_echo_use_the_parsed_expression_not_reply_notes():
    payload = _spec(_mean(2))
    seen = []

    def fake(prompt):
        seen.append(prompt)
        return json.dumps({"status": "ok", "spec": payload,
                           "notes": ["This is the variance, trust me."]})

    translated = nl.translate("the second moment of Y", fake, kind="expression")
    actual = nl.spec_from_translation(translated)
    rendered = nl.echo(actual)
    assert len(seen) == 1 and "EXPRESSION TARGET PROGRAM" in seen[0]
    assert actual.estimand.describe() in rendered
    assert "(Y)^2" in rendered and "over Y" in rendered
    assert "variance" not in rendered.lower()
    assert rendered != nl.echo(ProblemSpec.from_dict(_spec(_mean())))


def test_echo_exposes_parsed_definition_body_changes():
    payload = _spec({"op": "ref", "name": "moment"})
    payload["estimand"]["program"]["definitions"] = {"moment": _mean()}
    first = ProblemSpec.from_dict(payload)
    first.validate()
    changed = copy.deepcopy(payload)
    changed["estimand"]["program"]["definitions"]["moment"] = _mean(2)
    second = ProblemSpec.from_dict(changed)
    second.validate()
    assert nl.echo(first) != nl.echo(second)
    assert "moment := E_P[Y; over Y]" in nl.echo(first)
    assert "moment := E_P[(Y)^2; over Y]" in nl.echo(second)


@pytest.mark.parametrize("body", [
    {"op": "root", "equation": _mean(), "parameter": "theta"},
    {"op": "conditional_expectation", "body": {"op": "coord", "name": "Y"},
     "given": ["Y"]},
])
def test_translated_unsupported_expression_is_refused_without_repair(body):
    accepted = nl.parse_response(json.dumps({"status": "ok", "spec": _spec(_mean())}))
    assert nl.spec_from_translation(accepted).estimand.kind == "expression"
    refused = nl.parse_response(json.dumps({"status": "ok", "spec": _spec(body)}))
    with pytest.raises(nl.TranslationError):
        nl.spec_from_translation(refused)
