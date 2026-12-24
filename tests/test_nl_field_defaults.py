"""The parser defaults the field tables print (``FieldSpec.default``) are the parser's.

The checklist (``autoeif explain-input``, the translation prompt) prints
"; default <value>" after an optional field the parser fills in when it is omitted.
These tests check, for every optional field of every estimand and model kind, that
omitting the field and writing its printed default give the same specification, and
that a field printed without a default is left absent (or empty) by the parser. No
network.
"""
from __future__ import annotations

import copy
from typing import Any, Dict, List, Tuple

import pytest

from autoeif import nl
from autoeif.spec import ProblemSpec


def _gaussian_spec() -> Dict[str, Any]:
    names = ["Y00", "Y01", "Y10", "Y11"]
    return {
        "estimand": {"kind": "expression", "program": {
            "version": 2, "definitions": {}, "body": {
                "op": "expectation", "law": "P", "over": names,
                "body": {"op": "stack", "shape": [2, 2],
                         "args": [{"op": "coord", "name": name} for name in names]}}}},
        "model": {"kind": "gaussian_fixed_rank", "version": 1,
                  "observation": names, "assumptions": [], "shape": [2, 2], "rank": 1,
                  "entry_layout": [[name, list(divmod(i, 2))] for i, name in enumerate(names)],
                  "known_covariance": [["2", "1", "0", "0"], ["1", "2", "0", "0"],
                                       ["0", "0", "1", "0"], ["0", "0", "0", "1"]]}}


def _chain_spec() -> Dict[str, Any]:
    """E[Y] on the full chain of the 'factors' example: valid without
    'conditional_independence', which only a DAG (a strict-subset factor) needs."""
    factors = next(f for f in nl.MODEL_FIELDS["factorized"] if f.name == "factors").example
    return {
        "estimand": {"kind": "expression", "program": {
            "version": 1, "definitions": {}, "body": {
                "op": "expectation", "law": "P", "over": ["Y"],
                "body": {"op": "coord", "name": "Y"}}}},
        "model": {"kind": "factorized", "observation": ["Z", "X", "Y"],
                  "factors": copy.deepcopy(factors)}}


def _cases() ->List[Tuple[str, str, Dict[str, Any], nl.FieldSpec]]:
    """(section, kind, a valid spec of that kind, optional field) for every optional field."""
    out = []
    for kind, fields in nl.ESTIMAND_FIELDS.items():
        for f in fields:
            if not f.required:
                out.append(("estimand", kind, nl.EXAMPLE_SPECS[kind], f))
    for kind, fields in nl.MODEL_FIELDS.items():
        for f in fields:
            if f.required:
                continue
            if kind == "gaussian_fixed_rank":
                spec = _gaussian_spec()
            elif kind == "factorized":
                spec = _chain_spec()
            else:
                spec = next(s for s in nl.EXAMPLE_SPECS.values() if s["model"]["kind"] == kind)
            out.append(("model", kind, spec, f))
    return out


CASES = _cases()


def _without(spec: Dict[str, Any], section: str, name: str) -> Dict[str, Any]:
    d = copy.deepcopy(spec)
    d[section].pop(name, None)
    return d


def _parse(d: Dict[str, Any]) -> ProblemSpec:
    spec = ProblemSpec.from_dict(d)
    spec.validate()
    return spec


def test_every_optional_field_is_covered():
    assert CASES
    assert {f.name for *_, f in CASES if f.default is not nl.NO_DEFAULT} >= {
        "at", "levels", "power", "value", "level", "policy", "initial_law", "state",
        "row_permutation", "column_permutation"}


@pytest.mark.parametrize(("section", "kind", "spec", "field"),
                         [c for c in CASES if c[3].default is not nl.NO_DEFAULT],
                         ids=[f"{c[1]}.{c[3].name}" for c in CASES if c[3].default is not nl.NO_DEFAULT])
def test_a_printed_default_is_what_the_parser_fills_in(section, kind, spec, field):
    omitted = _without(spec, section, field.name)
    stated = copy.deepcopy(omitted)
    stated[section][field.name] = copy.deepcopy(field.default)
    assert _parse(omitted) == _parse(stated)
    line = nl._field_line(field)
    assert f"; default {nl._default_text(field.default)}  (optional)" in line
    assert line in nl.checklist(kind if section == "estimand" else None)


@pytest.mark.parametrize(("section", "kind", "spec", "field"),
                         [c for c in CASES if c[3].default is nl.NO_DEFAULT],
                         ids=[f"{c[1]}.{c[3].name}" for c in CASES if c[3].default is nl.NO_DEFAULT])
def test_a_field_printed_without_a_default_is_left_absent(section, kind, spec, field):
    parsed = _parse(_without(spec, section, field.name))
    if section == "estimand":
        assert parsed.estimand.params.get(field.name) in (None, (), [], {})
    assert "; default " not in nl._field_line(field)


def test_the_cdf_threshold_says_the_event_includes_the_point():
    at = next(f for f in nl.ESTIMAND_FIELDS["cdf"] if f.name == "at")
    assert "which includes the point at" in at.description
    assert "closed on the left" not in nl.translation_prompt("")
    assert "if it names none, ask" in at.description


def test_the_prompt_says_a_default_never_replaces_a_stated_level_or_threshold():
    prompt = " ".join(nl.translation_prompt("").split())
    assert ("a level or threshold the description does not state is asked for, "
            "not left to the default") in prompt
    assert any("treatment level" in item for item in nl.NEVER_GUESS)
    assert any("threshold" in item for item in nl.NEVER_GUESS)
