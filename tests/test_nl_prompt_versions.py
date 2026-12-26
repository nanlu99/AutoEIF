"""Translation prompt versions, their recorded hashes, and the structured-assumptions section.

No network. Pins the SHA-256 of every prompt version in
src/autoeif/translation_prompts/translation_prompt_hashes.json: the recorded versions v1 (no structured
assumptions), v2 (adds the STRUCTURED ASSUMPTIONS section), v6 and v7, which
``nl.translation_prompt`` sends from their saved text, and the default v8, which it
generates from the tables. Also pins the section's content and the parsing of the cached
v2 replies (tests/fixtures/baseline_inputs/walkthrough_cache/llm_translation_g1a_v2.json).
"""
from __future__ import annotations

import hashlib
import json
import re
from fractions import Fraction
from pathlib import Path

import pytest

from autoeif import nl
from autoeif.assumption_checks import consistency_flags
from autoeif.spec import STRUCTURED_ASSUMPTION_KINDS, ProblemSpec

REPO = Path(__file__).resolve().parents[1]
PROMPTS = REPO / "src" / "autoeif" / "translation_prompts"
HASHES = json.loads((PROMPTS / "translation_prompt_hashes.json").read_text("utf-8"))
CACHE = REPO / "tests/fixtures/baseline_inputs/walkthrough_cache"
V2_CACHE = json.loads((CACHE / "llm_translation_g1a_v2.json").read_text("utf-8"))


def _sha(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def test_versions_and_default():
    assert nl.PROMPT_VERSIONS == ("v1", "v2", "v6", "v7", "v8")
    assert nl.RECORDED_PROMPT_VERSIONS == ("v1", "v2", "v6", "v7")
    assert nl.DEFAULT_PROMPT_VERSION == "v8" == HASHES["default_version"]
    assert set(HASHES["versions"]) == set(nl.PROMPT_VERSIONS)
    assert nl.translation_prompt("x") == nl.translation_prompt("x", version="v8")
    for unknown in ("v0", "v3", "v4", "v5"):
        with pytest.raises(nl.TranslationError, match="unknown prompt version"):
            nl.translation_prompt("x", version=unknown)


@pytest.mark.parametrize("version", ["v1", "v2", "v6", "v7", "v8"])
def test_the_recorded_prompt_is_the_prompt_the_code_sends(version):
    rec = HASHES["versions"][version]
    tmpl = nl.translation_prompt("", version=version)
    assert tmpl.encode("utf-8") == (REPO / rec["template_file"]).read_bytes()
    assert _sha(tmpl) == rec["template_sha256"] == nl.prompt_sha256("", version=version)
    assert len(tmpl) == rec["template_chars"]
    # the description follows the template, stripped
    assert nl.translation_prompt("  the mean of Y \n", version=version) == tmpl + "the mean of Y"


def _descriptions():
    data = json.loads((CACHE / "llm_translation.json").read_text("utf-8"))
    return {r["description_key"]: r["description"]
            for r in data["fresh_llama_run"]["records"]}


@pytest.mark.parametrize("version", ["v1", "v2", "v6", "v7", "v8"])
def test_per_description_hashes(version):
    descs = _descriptions()
    rec = HASHES["versions"][version]["descriptions"]
    assert set(rec) == set(descs)
    for key, text in descs.items():
        assert nl.prompt_sha256(text, version=version) == rec[key]


def test_v1_is_the_walkthrough_prompt_byte_for_byte():
    """The v1 prompt is reproducible: it hashes to what the recorded Llama
    translation run (``llm_translation.json``, ``fresh_llama_run``) logged for the prompt it sent."""
    data = json.loads((CACHE / "llm_translation.json").read_text("utf-8"))
    for r in data["fresh_llama_run"]["records"]:
        assert nl.prompt_sha256(r["description"], version="v1") == r["prompt_sha256"]


def test_v2_is_v1_plus_the_structured_section_only():
    v1, v2 = (nl.translation_prompt("the mean of Y", version=v) for v in ("v1", "v2"))
    section = nl.structured_assumptions_reference()
    assert section not in v1 and "structured_assumptions" not in v1
    assert v2.replace(section + "\n\n", "", 1) == v1
    # placed after the grammar, before the out-of-scope table and the contract
    assert v2.index("THE TARGET FORMAT") < v2.index(section) < v2.index("YOUR OUTPUT")


def test_the_section_asks_for_every_kind_and_only_parser_fields():
    section = nl.structured_assumptions_reference(include_discrete=True)
    assert "model.structured_assumptions" in section
    for kind, table in STRUCTURED_ASSUMPTION_KINDS.items():
        line = next(ln for ln in section.splitlines()
                    if ln.strip().startswith(f"{kind} "))
        assert f'"kind": "{kind}"' in line
        for name, (_, required) in table.items():
            assert f'"{name}"{"" if required else "?"}:' in line
    assert "Record only assumptions the description states" in section
    assert '{"kind": "iid"}' in section and '"kind": "other"' in section


def test_the_section_example_parses():
    d = {"estimand": nl.EXAMPLE_SPECS["ate"]["estimand"],
         "model": nl.STRUCTURED_EXAMPLE}
    spec = ProblemSpec.from_dict(d)
    spec.validate()
    assert [a.kind for a in spec.model.structured_assumptions] == [
        "unconfoundedness", "positivity"]
    assert nl.STRUCTURED_EXAMPLE["assumptions"] == \
        nl.EXAMPLE_SPECS["ate"]["model"]["assumptions"]


def test_translate_sends_the_requested_version():
    seen = {}

    def fake(prompt: str) -> str:
        seen["p"] = prompt
        return json.dumps({"status": "needs_clarification", "questions": ["?"]})

    nl.translate("the mean of Y", fake)
    assert nl.structured_assumptions_reference(include_discrete=True) in seen["p"]
    nl.translate("the mean of Y", fake, version="v1")
    assert seen["p"] == nl.translation_prompt("the mean of Y", version="v1")


# ---------------------------------------------------------------------------
# Recorded versions are sent from their saved text
# ---------------------------------------------------------------------------
def _copy_prompts(tmp_path: Path) -> Path:
    for f in PROMPTS.iterdir():
        (tmp_path / f.name).write_bytes(f.read_bytes())
    return tmp_path


def test_a_recorded_version_is_its_saved_text_checked_against_the_hash(monkeypatch, tmp_path):
    root = _copy_prompts(tmp_path)
    monkeypatch.setattr(nl, "_RECORDED_PROMPT_DIRS", (root,))
    nl._recorded_template.cache_clear()
    try:
        assert nl.translation_prompt("", version="v6") == (PROMPTS / "translation_prompt_v6.txt").read_text("utf-8")
        nl._recorded_template.cache_clear()
        path = root / "translation_prompt_v6.txt"
        path.write_bytes(path.read_bytes().replace(b"KNOWN BUT OUT OF SCOPE", b"KNOWN BUT OUT-OF-SCOPE"))
        with pytest.raises(nl.TranslationError, match="does not match its SHA-256"):
            nl.translation_prompt("", version="v6")
        assert nl.translation_prompt("") == nl.translation_prompt("", version="v8")  # generated
    finally:
        nl._recorded_template.cache_clear()


def test_a_recorded_version_without_its_text_is_refused_by_name(monkeypatch, tmp_path):
    monkeypatch.setattr(nl, "_RECORDED_PROMPT_DIRS", (tmp_path / "absent",))
    nl._recorded_template.cache_clear()
    try:
        with pytest.raises(nl.TranslationError, match="translation_prompt_v2.txt.*use prompt version v8"):
            nl.translation_prompt("x", version="v2")
        assert "KNOWN BUT OUT OF SCOPE" in nl.translation_prompt("x")
    finally:
        nl._recorded_template.cache_clear()


def _estimand_list(prompt: str) -> str:
    return prompt.split(nl._ESTIMANDS_HEADING, 1)[1].split(nl._MODELS_HEADING, 1)[0]


@pytest.mark.parametrize("kind", sorted(nl.ESTIMAND_FIELDS))
def test_cutting_the_estimand_list_to_one_kind_is_the_generated_prompt_for_it(kind):
    """The cut a recorded version uses for ``kind`` reproduces, on the generated default,
    exactly what the generator writes for ``kind``."""
    full = nl.translation_prompt("")
    assert nl._recorded_for_kind(full, kind, "v8") == nl.translation_prompt("", kind=kind)


@pytest.mark.parametrize("version", ["v1", "v2", "v6", "v7"])
def test_a_recorded_prompt_for_one_kind_lists_that_kind_alone(version):
    full = nl.translation_prompt("", version=version)
    kinds = [ln.strip() for ln in _estimand_list(full).split("\n")
             if ln.startswith("  ") and not ln.startswith("   ")]
    assert "mean" in kinds and "ate" in kinds
    for kind in kinds:
        one = nl.translation_prompt("the mean of Y", kind=kind, version=version)
        listed = _estimand_list(one)
        assert listed.split("\n")[0] == "  " + kind and listed in _estimand_list(full)
        assert one.replace(listed, _estimand_list(full), 1) == full + "the mean of Y"
    with pytest.raises(nl.TranslationError, match="unknown estimand kind"):
        nl.translation_prompt("x", kind="no_such_estimand", version=version)


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_the_expression_kind_is_not_in_the_first_recorded_versions(version):
    assert "EXPRESSION TARGET PROGRAM" not in nl.translation_prompt("", version=version)
    with pytest.raises(nl.TranslationError, match="'expression' is not in prompt version"):
        nl.translation_prompt("the mean of Y", kind="expression", version=version)


def test_the_default_prompt_carries_no_development_vocabulary():
    prompt = nl.translation_prompt("")
    for word in ("milestone", "ROADMAP", "add-on", "adversarial", "since M1", " legacy"):
        assert word not in prompt, word
    assert not re.search(r"(?<![A-Za-z0-9])[A-Z][0-9]{2}[a-z]?(?![A-Za-z0-9])", prompt)


# ---------------------------------------------------------------------------
# The optional interface fields (FieldSpec.since = 5)
# ---------------------------------------------------------------------------
#: field name -> its table, for every field marked ``since=5``.
OPTIONAL_INTERFACE_FIELDS = {
    "conditional_independence": nl.MODEL_FIELDS["factorized"],
    "reference_law": nl.ESTIMAND_FIELDS["fixed_reference_selected_mean"],
    "treatment_levels": nl.ESTIMAND_FIELDS["ate"],
    "indicator_levels": nl.ESTIMAND_FIELDS["mar_mean"],
}


def test_the_fields_marked_since_5_are_the_optional_interface_fields():
    marked = {f.name for table in (*nl.ESTIMAND_FIELDS.values(), *nl.MODEL_FIELDS.values())
              for f in table if f.since == 5}
    assert marked == set(OPTIONAL_INTERFACE_FIELDS)


@pytest.mark.parametrize("name", sorted(OPTIONAL_INTERFACE_FIELDS))
def test_the_default_prompt_lists_each_optional_field_with_a_one_line_meaning(name):
    prompt = nl.translation_prompt("")
    field = next(f for f in OPTIONAL_INTERFACE_FIELDS[name] if f.name == name)
    line = next(ln for ln in prompt.splitlines() if ln.strip().startswith(f"- {name}:"))
    assert field.description in line and "(optional)" in line
    assert "\n" not in field.description
    assert f"{name}?" in prompt            # in the one-line grammar summary


def test_the_rewrite_prompt_keeps_its_grammar_bytes():
    """`runtime_rewrite_v1` embeds the translation grammar; listing more fields in a later
    translation prompt must not change a labelled prompt that was recorded before."""
    from autoeif import rewrite

    prompt = rewrite.rewrite_prompt({"schema": "x"})
    assert nl._grammar_reference(include_expression=True) in prompt   # the v3/v4 grammar
    assert nl.grammar_reference() not in prompt                       # not the current one
    for name in ("reference_law", "treatment_levels", "indicator_levels"):
        assert name not in prompt, name


def test_the_conditional_independence_field_is_what_the_parser_requires():
    """`discounted_policy_value` is valid only with the declaration the prompt
    advertises: without it the parser refuses the spec."""
    from autoeif.spec import SpecError

    spec = nl.EXAMPLE_SPECS["discounted_policy_value"]
    example = next(f.example for f in nl.MODEL_FIELDS["factorized"]
                   if f.name == "conditional_independence")
    assert spec["model"]["conditional_independence"] == example == "declared"
    ProblemSpec.from_dict(spec).validate()
    undeclared = {**spec, "model": {k: v for k, v in spec["model"].items()
                                    if k != "conditional_independence"}}
    with pytest.raises(SpecError):
        ProblemSpec.from_dict(undeclared).validate()


def test_the_reference_law_field_is_what_the_parser_accepts():
    """`fixed_reference_selected_mean` with a discrete covariate needs `reference_law` with
    the counting measure; the example the prompt shows is accepted as written."""
    from autoeif.spec import SpecError

    field = next(f for f in nl.ESTIMAND_FIELDS["fixed_reference_selected_mean"]
                 if f.name == "reference_law")
    base = {"kind": "fixed_reference_selected_mean", "outcome": "Y", "indicator": "R",
            "covariate": "X", "reference_measure": "counting"}
    model = {"kind": "nonparametric", "observation": ["X", "R", "Y"]}
    spec = ProblemSpec.from_dict({"estimand": {**base, "reference_law": field.example},
                                  "model": model})
    spec.validate()
    assert dict(spec.estimand.params["reference_law"]) == {
        Fraction(0): Fraction(1, 2), Fraction(1): Fraction(1, 4), Fraction(2): Fraction(1, 4)}
    with pytest.raises(SpecError, match="counting"):    # the prompt says it needs counting
        ProblemSpec.from_dict({"estimand": {**base, "reference_measure": "lebesgue",
                                            "reference_law": field.example}, "model": model})


# ---------------------------------------------------------------------------
# Cached v2 replies (no network)
# ---------------------------------------------------------------------------
V2 = [(r["slot"], r["description"], r["raw_reply"], blk)
      for blk in ("llama", "haiku") for r in V2_CACHE[blk]["records"]]


def test_cached_v2_replies_cover_all_eight_slots():
    assert len(V2) == 8 and len({s for s, *_ in V2}) == 8
    for blk in ("llama", "haiku"):
        for r in V2_CACHE[blk]["records"]:
            assert r["prompt_version"] == "v2"
            assert r["prompt_sha256"] == nl.prompt_sha256(r["description"], version="v2")


@pytest.mark.parametrize("slot, text, raw, blk", V2, ids=[v[0] for v in V2])
def test_cached_v2_replies_parse_with_structured_entries(slot, text, raw, blk):
    spec = nl.spec_from_translation(nl.parse_response(raw, source_text=text))
    kinds = [a.kind for a in spec.model.structured_assumptions]
    assert {"unconfoundedness", "positivity", "consistency"} <= set(kinds)
    for a in spec.model.structured_assumptions:
        assert a.get("treatment") in (None, "X")
    consistency_flags(spec, text)
