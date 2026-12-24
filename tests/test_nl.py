"""The natural-language front end, and the boundary it must not cross.

An LLM that writes specifications is a genuine usability win and a genuine
hazard, and the hazard is specific: a mis-translation does not produce an
error, it produces a *valid specification of a different question*, which the
pipeline then verifies correctly and the user believes.

So the tests here are about the boundary, not about translation quality:

* the advertised grammar matches the real parser, field by field, so the prompt
  cannot come to describe a format `spec.py` would reject;
* a malformed or invalid translation is REFUSED, never repaired;
* provenance is recorded without being able to affect anything;
* and the echo — the thing a user actually reads before accepting — is derived
  from the PARSED spec, so it shows what will be done rather than what the
  translator claimed.

Nothing here calls a model. Every fixture is hand-written, so the suite is
deterministic and runs with no API key.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from autoeif import nl
from autoeif.spec import (
    SUPPORTED_ESTIMANDS,
    SUPPORTED_MODELS,
    ProblemSpec,
    SpecError,
)

REPO = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# The advertised grammar is the real grammar
# ---------------------------------------------------------------------------
def test_every_supported_estimand_has_a_field_table():
    assert set(nl.ESTIMAND_FIELDS) == set(SUPPORTED_ESTIMANDS), (
        "the prompt's field table and spec.py disagree about which estimand "
        "kinds exist"
    )


def test_every_supported_model_has_a_field_table():
    assert set(nl.MODEL_FIELDS) == set(SUPPORTED_MODELS)


def test_every_kind_has_a_worked_example():
    assert set(nl.EXAMPLE_SPECS) == set(SUPPORTED_ESTIMANDS), (
        "a kind with no example is a kind the translator has never been shown"
    )


@pytest.mark.parametrize("kind", sorted(nl.EXAMPLE_SPECS))
def test_every_worked_example_parses_and_validates(kind):
    spec = ProblemSpec.from_dict(nl.EXAMPLE_SPECS[kind])
    spec.validate()
    assert spec.estimand.kind == kind


@pytest.mark.parametrize("kind", sorted(nl.EXAMPLE_SPECS))
def test_dropping_a_required_field_is_refused(kind):
    """The drift guard that matters.

    If the table marks a field required, the parser must actually require it;
    if it marks one optional, the parser must accept its absence. Either
    mismatch means the prompt is teaching a grammar the parser does not
    implement, and the user finds out only when their translation is rejected.
    """
    base = nl.EXAMPLE_SPECS[kind]
    ProblemSpec.from_dict(base).validate()   # accepted control: intact spec
    for f in nl.ESTIMAND_FIELDS[kind]:
        estimand = {k: v for k, v in base["estimand"].items() if k != f.name}
        payload = {"estimand": estimand, "model": base["model"]}
        if f.required:
            # `match=` on the field name, not merely on SpecError: a
            # required field whose absence was refused for some OTHER
            # reason (a sibling default, a model check) would leave the
            # requirement itself untested while the test stayed green.
            with pytest.raises(SpecError, match=re.escape(f.name)):
                ProblemSpec.from_dict(payload).validate()
        else:
            ProblemSpec.from_dict(payload).validate()  # must not raise


#: A field the parser accepts only next to another field's value, which the kind's worked
#: example does not have (its reference density is Lebesgue; a reference TABLE is counting).
_ACCOMPANIED_BY = {
    ("fixed_reference_selected_mean", "reference_law"): {"reference_measure": "counting"},
}


def test_the_field_table_names_no_field_the_parser_rejects():
    """Unknown fields are refused by `spec.py`, so an invented one fails here."""
    for kind, fields in nl.ESTIMAND_FIELDS.items():
        base = dict(nl.EXAMPLE_SPECS[kind]["estimand"])
        for f in fields:
            base.update(_ACCOMPANIED_BY.get((kind, f.name), {}))
            base.setdefault(f.name, f.example)
        ProblemSpec.from_dict(
            {"estimand": base, "model": nl.EXAMPLE_SPECS[kind]["model"]}
        )


# ---------------------------------------------------------------------------
# The checklist and the prompt
# ---------------------------------------------------------------------------
def test_the_checklist_names_the_model_requirement():
    """A user who states only an estimand has not asked an answerable question."""
    text = nl.checklist()
    assert "MODEL" in text
    assert "CHANGES" in text or "changes" in text


def test_the_checklist_says_identification_is_not_established():
    text = nl.checklist().lower()
    assert "establishes none of them" in text or "establishes no" in text


def test_the_prompt_carries_the_checklist_the_grammar_and_the_refusals():
    p = nl.translation_prompt("the mean of Y")
    for marker in ("WHAT AUTOEIF NEEDS TO KNOW", "THE TARGET FORMAT",
                   "KNOWN BUT OUT OF SCOPE", "YOUR OUTPUT",
                   "THE USER'S DESCRIPTION"):
        assert marker in p, marker
    assert "the mean of Y" in p


def test_the_prompt_advertises_exactly_the_supported_kinds():
    p = nl.translation_prompt("x")
    for kind in SUPPORTED_ESTIMANDS:
        assert kind in p, kind


def test_an_unknown_kind_hint_is_refused():
    with pytest.raises(nl.TranslationError, match="unknown estimand kind"):
        nl.checklist("no_such_estimand")


# ---------------------------------------------------------------------------
# Out-of-scope families are named, not shrugged at
# ---------------------------------------------------------------------------
def test_blocked_families_do_not_shadow_supported_kinds():
    names = {b.name for b in nl.BLOCKED_FAMILIES}
    assert not (names & set(SUPPORTED_ESTIMANDS)), (
        "a family listed as blocked is actually supported"
    )


def test_every_blocked_family_states_a_blocker():
    for b in nl.BLOCKED_FAMILIES:
        assert b.blocker.strip(), b.name
        assert b.what.strip(), b.name


def test_a_promised_symbolic_derivation_actually_exists():
    """`dsl=True` is a promise that a derivation exists. Check the file does."""
    for b in nl.BLOCKED_FAMILIES:
        if not b.dsl:
            continue
        assert b.test, f"{b.name} claims a DSL derivation but names no test"
        assert (REPO / b.test).is_file(), (
            f"{b.name} points at {b.test}, which does not exist"
        )


# ---------------------------------------------------------------------------
# Parsing a reply: strict, and refusing rather than repairing
# ---------------------------------------------------------------------------
def _ok_reply(spec=None):
    return json.dumps({
        "status": "ok",
        "spec": spec or nl.EXAMPLE_SPECS["variance"],
        "notes": ["read 'spread' as the variance"],
    })


def test_a_well_formed_reply_parses():
    t = nl.parse_response(_ok_reply(), source_text="spread of Y")
    assert t.ok
    assert t.notes == ["read 'spread' as the variance"]
    spec = nl.spec_from_translation(t)
    assert spec.estimand.kind == "variance"


def test_a_json_fence_is_tolerated():
    """Models add ```json reflexively and the content inside is unambiguous."""
    t = nl.parse_response("```json\n" + _ok_reply() + "\n```")
    assert t.ok


#: Each malformed reply, with the clause of the contract it breaks. Pairing
#: them is the point: twelve `pytest.raises(TranslationError)` with no `match=`
#: would all still pass if the parser collapsed to "refuse everything", or if
#: one broken reply started being refused for an unrelated reason — and the
#: rule it was there to cover would stop being tested without going red.
_BROKEN_REPLIES = [
    ("", "returned nothing"),
    ("   ", "returned nothing"),
    ("I think you want the variance of Y.", "is not JSON"),
    ("Here is the spec: {\"status\": \"ok\"}", "is not JSON"),   # prose around JSON
    ("[1, 2, 3]", "not a JSON object"),
    (json.dumps({"status": "maybe"}), "unknown status 'maybe'"),
    (json.dumps({"status": "ok"}), "requires a 'spec' object"),
    (json.dumps({"status": "needs_clarification"}),
     "requires at least one question"),
    (json.dumps({"status": "out_of_scope"}), "requires a 'why'"),
    (json.dumps({"status": "ok", "spec": "a string, not an object"}),
     "requires a 'spec' object"),
    (json.dumps({"status": "ok", "spec": {}, "notes": {"a": 1}}),
     "'notes' must be a list of strings"),
    (json.dumps({"status": "ok", "spec": {}, "notes": [1, 2]}),
     "'notes' must be a list of strings"),
]


@pytest.mark.parametrize("raw,expected", _BROKEN_REPLIES,
                         ids=[e for _r, e in _BROKEN_REPLIES])
def test_a_reply_that_broke_the_contract_is_refused(raw, expected):
    """Accepted control under identical configuration:
    `test_a_well_formed_reply_parses`, same parser, same call — so none of
    these can pass on a `parse_response` that refuses everything."""
    with pytest.raises(nl.TranslationError, match=re.escape(expected)):
        nl.parse_response(raw)


def test_a_bare_string_is_accepted_where_a_list_of_strings_was_asked_for():
    """A deliberate leniency, and the line it stops at.

    `notes` and `questions` are advisory prose. A single string where a list
    was requested is unambiguous, and normalising it changes nothing about the
    QUESTION being asked — which is the only thing "refuse rather than repair"
    is protecting. The leniency does not extend to `spec`, which must be an
    object, because that is the part that determines what gets verified.
    """
    t = nl.parse_response(json.dumps(
        {"status": "ok", "spec": nl.EXAMPLE_SPECS["mean"], "notes": "one note"}))
    assert t.notes == ["one note"]
    with pytest.raises(nl.TranslationError,
                       match="requires a 'spec' object"):
        nl.parse_response(json.dumps({"status": "ok", "spec": "not an object"}))


def test_no_attempt_is_made_to_extract_json_from_prose():
    """A reply that ignored the contract has not shown it followed the rest."""
    raw = 'Sure! Here you go:\n{"status": "ok", "spec": {"estimand": {}}}'
    with pytest.raises(nl.TranslationError, match="is not JSON"):
        nl.parse_response(raw)
    # Accepted control: the SAME object with the prose removed parses, so
    # the refusal is the surrounding text and not the payload.
    nl.parse_response(_ok_reply())


def test_clarification_is_not_a_specification():
    raw = json.dumps({"status": "needs_clarification",
                      "questions": ["Which coordinate is the treatment?"],
                      "partial": {"model": {"kind": "nonparametric",
                                            "observation": ["Y", "A"]}}})
    t = nl.parse_response(raw)
    assert not t.ok
    assert t.questions
    with pytest.raises(nl.TranslationError, match="clarification"):
        nl.spec_from_translation(t)


def test_out_of_scope_carries_a_reason():
    raw = json.dumps({
        "status": "out_of_scope",
        "family": "expected_conditional_covariance",
        "why": "This is E[(Y-E[Y|Z])(X-E[X|Z])]; no kind expresses a "
               "conditional expectation.",
        "questions": [],
    })
    t = nl.parse_response(raw)
    assert t.status == "out_of_scope"
    assert t.family == "expected_conditional_covariance"
    assert "conditional" in t.why
    with pytest.raises(nl.TranslationError,
                       match="rather than producing a specification"):
        nl.spec_from_translation(t)


def test_an_invalid_translation_is_refused_not_patched():
    """The boundary. A spec naming a coordinate the model does not declare is
    wrong, and nothing here quietly adds it to `observation`."""
    bad = {"estimand": {"kind": "mean", "of": "Q"},
           "model": {"kind": "nonparametric", "observation": ["Y"]}}
    t = nl.parse_response(_ok_reply(bad))
    with pytest.raises(nl.TranslationError, match="not valid"):
        nl.spec_from_translation(t)


def test_a_translation_inventing_a_kind_is_refused():
    bad = {"estimand": {"kind": "quantile", "of": "Y", "tau": "1/2"},
           "model": {"kind": "nonparametric", "observation": ["Y"]}}
    t = nl.parse_response(_ok_reply(bad))
    with pytest.raises(nl.TranslationError,
                       match="unsupported estimand kind 'quantile'"):
        nl.spec_from_translation(t)


# ---------------------------------------------------------------------------
# The echo is the only thing that catches a plausible mis-reading
# ---------------------------------------------------------------------------
def test_a_plausible_mistranslation_is_valid_and_the_echo_shows_it():
    """"The spread of Y" read as the second moment rather than the variance.

    Both specs are perfectly valid, the pipeline would certify either, and no
    amount of downstream verification distinguishes them — because they are
    different questions, each correctly answered. This is precisely why the
    echo exists and why `--yes` is documented as an assertion by the user.
    """
    wanted = ProblemSpec.from_dict(nl.EXAMPLE_SPECS["variance"])
    got = ProblemSpec.from_dict(
        {"estimand": {"kind": "moment", "of": "Y", "power": 2},
         "model": {"kind": "nonparametric", "observation": ["Y"]}})
    wanted.validate()
    got.validate()
    assert nl.echo(wanted) != nl.echo(got)
    assert "Var" in nl.echo(wanted)
    assert "Y^2" in nl.echo(got)


def test_the_echo_reports_assumptions_or_says_there_are_none():
    plain = ProblemSpec.from_dict(nl.EXAMPLE_SPECS["mean"])
    assert "none declared" in nl.echo(plain)
    causal = ProblemSpec.from_dict(nl.EXAMPLE_SPECS["ate"])
    text = nl.echo(causal)
    assert "confounding" in text
    assert "established by nothing" in text


# ---------------------------------------------------------------------------
# Provenance: recorded, and unable to change anything
# ---------------------------------------------------------------------------
def test_provenance_is_recorded_in_the_spec_file():
    out = nl.with_provenance(nl.EXAMPLE_SPECS["mean"],
                             source_text="the average of Y",
                             translator="test-translator")
    joined = "\n".join(out["_comment"])
    assert "TRANSCRIBED FROM NATURAL LANGUAGE" in joined
    assert "test-translator" in joined
    assert "the average of Y" in joined


def test_provenance_cannot_change_the_question():
    """`_comment` is data the parser ignores, so the annotated and bare specs
    must parse to the same thing — including the same candidate downstream."""
    bare = ProblemSpec.from_dict(nl.EXAMPLE_SPECS["ate"])
    annotated = ProblemSpec.from_dict(
        nl.with_provenance(nl.EXAMPLE_SPECS["ate"], source_text="x",
                           translator="t"))
    bare.validate()
    annotated.validate()
    assert bare == annotated


def test_provenance_keeps_an_existing_comment():
    src = dict(nl.EXAMPLE_SPECS["mean"], _comment="hand-written note")
    out = nl.with_provenance(src, source_text="x", translator="t")
    assert "hand-written note" in "\n".join(out["_comment"])
    ProblemSpec.from_dict(out).validate()


# ---------------------------------------------------------------------------
# The translator seam
# ---------------------------------------------------------------------------
def test_translate_uses_the_prompt_and_records_the_translator():
    seen = {}

    def fake(prompt: str) -> str:
        seen["prompt"] = prompt
        return _ok_reply()

    t = nl.translate("the spread of Y", fake, name="fake-1")
    assert "the spread of Y" in seen["prompt"]
    assert t.translator == "fake-1"
    assert t.source_text == "the spread of Y"
    assert t.ok


def test_a_translator_that_returns_nothing_is_an_error():
    with pytest.raises(nl.TranslationError,
                       match="the translator returned nothing"):
        nl.translate("x", lambda _p: "")
