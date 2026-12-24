"""Every statement of how many stages ``trajectory_policy_value`` takes agrees with the parser.

The parser accepts :data:`autoeif.spec.POLICY_VALUE_STAGES` and the models of
``POLICY_VALUE_ONE_STAGE_MODELS`` / ``POLICY_VALUE_SEVERAL_STAGE_MODELS``. The kind and
model descriptions, the field documentation, the out-of-scope table and the refusals are
written from those constants; this test reads the texts as a user (or a translator) would
and checks each stage count they state.
"""
from __future__ import annotations

import re

import pytest

from autoeif import cli, nl
from autoeif.spec import (
    POLICY_VALUE_MANY_STAGES_REFUSAL,
    POLICY_VALUE_ONE_STAGE_MODELS,
    POLICY_VALUE_SEVERAL_STAGE_MODELS,
    POLICY_VALUE_STAGES,
    POLICY_VALUE_TWO_STAGES_MODEL_REFUSAL,
    SUPPORTED_ESTIMANDS,
    SUPPORTED_MODELS,
    ProblemSpec,
    SpecError,
)

_WORDS = {w: i for i, w in enumerate(
    ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"))}
_NUM = "(?:" + "|".join(_WORDS) + ")"
#: "ONE stage", "TWO or THREE stages", "one, two and three stages", "four or more stages".
_CLAIM = re.compile(rf"\b({_NUM}(?:(?:,\s*|\s+(?:or|and)\s+){_NUM})*)(\s+or\s+more)?\s+stages?\b",
                    re.IGNORECASE)
REFUSED = max(POLICY_VALUE_STAGES) + 1


def _claims(text: str) -> list[tuple[set[int], bool]]:
    return [({_WORDS[w.lower()] for w in re.findall(_NUM, m.group(1), re.IGNORECASE)}, bool(m.group(2)))
            for m in _CLAIM.finditer(text)]


def _field(name: str) -> str:
    return next(f.description for f in nl.ESTIMAND_FIELDS["trajectory_policy_value"] if f.name == name)


def _blocked() -> str:
    b = next(b for b in nl.BLOCKED_FAMILIES if b.name == "mdp_off_policy_value")
    return b.what + " " + b.blocker


TEXTS = {
    "kind description": SUPPORTED_ESTIMANDS["trajectory_policy_value"],
    "stages field": _field("stages"),
    "mdp model": SUPPORTED_MODELS["mdp"],
    "out-of-scope table": _blocked(),
    "many-stages refusal": POLICY_VALUE_MANY_STAGES_REFUSAL,
    "two-stage refusal": POLICY_VALUE_TWO_STAGES_MODEL_REFUSAL,
}


def test_the_stages_are_consecutive_from_one():
    assert POLICY_VALUE_STAGES == tuple(range(1, len(POLICY_VALUE_STAGES) + 1))


@pytest.mark.parametrize("name", sorted(TEXTS))
def test_every_stage_count_a_text_states_is_the_parsers(name):
    claims = _claims(TEXTS[name])
    assert claims, name
    for numbers, or_more in claims:
        if or_more:
            assert numbers == {REFUSED}, (name, numbers)
        else:
            assert numbers <= set(POLICY_VALUE_STAGES), (name, numbers)


@pytest.mark.parametrize(("name", "expected"), [
    ("kind description", set(POLICY_VALUE_STAGES)),
    ("stages field", set(POLICY_VALUE_STAGES)),
    ("out-of-scope table", set(POLICY_VALUE_STAGES)),
    ("mdp model", set(POLICY_VALUE_STAGES[1:])),
])
def test_the_main_texts_name_every_accepted_count(name, expected):
    stated = set().union(*(numbers for numbers, or_more in _claims(TEXTS[name]) if not or_more))
    assert stated == expected, name


def test_the_texts_name_the_models_the_parser_accepts():
    for text in (TEXTS["kind description"], TEXTS["stages field"]):
        for model in (*POLICY_VALUE_ONE_STAGE_MODELS, *POLICY_VALUE_SEVERAL_STAGE_MODELS):
            assert f"'{model}'" in text, model


def test_the_grammar_and_the_prompt_carry_these_texts(capsys):
    prompt = nl.translation_prompt("")
    assert cli.main(["explain-input", "--grammar"]) == 0
    shown = capsys.readouterr().out
    for text in (TEXTS["kind description"], TEXTS["stages field"], TEXTS["mdp model"].splitlines()[0]):
        assert text in prompt
        assert text in shown
    assert _blocked().split(" -- ")[0][:60] in prompt


def _spec(n: int, model: str) -> dict:
    stages = [[f"S{t}", f"A{t}", "R" if t == n - 1 else None] for t in range(n)]
    observation = [c for st in stages for c in st if c is not None]
    return {"estimand": {"kind": "trajectory_policy_value", "stages": stages},
            "model": {"kind": model, "observation": observation}}


@pytest.mark.parametrize("n", sorted(set(POLICY_VALUE_STAGES) | {REFUSED}))
@pytest.mark.parametrize("model", sorted({"nonparametric", "nmdp", "mdp"}))
def test_the_parser_accepts_exactly_what_the_texts_state(n, model):
    allowed = (POLICY_VALUE_ONE_STAGE_MODELS if n == 1 else POLICY_VALUE_SEVERAL_STAGE_MODELS)
    accepted = n in POLICY_VALUE_STAGES and model in allowed
    try:
        ProblemSpec.from_dict(_spec(n, model)).validate()
    except SpecError:
        assert not accepted, (n, model)
    else:
        assert accepted, (n, model)
