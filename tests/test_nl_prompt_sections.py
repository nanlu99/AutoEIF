"""The translation prompt's sections generated from the parser's own tables.

The default prompt (v8) carries sections generated from ``autoeif.spec`` (which fields each
nested object accepts, where ``discrete`` and the declared-support fields are accepted or
refused) and from ``nl``'s tables (kind choice, the estimands reached through
``expression``, the out-of-scope table). Every statement the sections make is checked here
against the parser. The recorded v6 and v7 prompts have the same sections and are pinned by hash.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import pytest

from autoeif import cli, nl
from autoeif.spec import (
    DECLARED_SUPPORT_KINDS,
    DISCRETE_IGNORED_KINDS,
    NESTED_OBJECT_FIELDS,
    SUPPORTED_ESTIMANDS,
    ProblemSpec,
    SpecError,
)

REPO = Path(__file__).resolve().parents[1]
HASHES = json.loads((REPO / "src" / "autoeif" / "translation_prompts" / "translation_prompt_hashes.json").read_text("utf-8"))

#: The golden hashes of the prompts for an empty description. A change to the text of a
#: prompt changes its hash; a prompt change is a new version, never an edit.
V6_TEMPLATE_SHA256 = "3507bdea002028919e7c1a46dd09a2c9042a8fd46182246e6eb2cae18518f473"
V7_TEMPLATE_SHA256 = "621d7ec84f26a5060c9ddcb25c776dcb9cd78e4fd3e227977120def4b62845df"
V8_TEMPLATE_SHA256 = "021b8c1503be27de200893a39b55871e59164fa8be61b1b4a2a6e40d05a22a07"


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def test_v8_is_the_default_and_the_recorded_versions_stay_selectable():
    assert nl.DEFAULT_PROMPT_VERSION == "v8" == nl.PROMPT_VERSIONS[-1]
    assert nl.translation_prompt("x") == nl.translation_prompt("x", version="v8")
    for version in nl.RECORDED_PROMPT_VERSIONS:
        assert nl.translation_prompt("x", version=version) != nl.translation_prompt("x")


@pytest.mark.parametrize(("version", "golden"), [("v6", V6_TEMPLATE_SHA256), ("v7", V7_TEMPLATE_SHA256),
                                                 ("v8", V8_TEMPLATE_SHA256)])
def test_the_golden_hash_is_the_recorded_one(version, golden):
    template = nl.translation_prompt("", version=version)
    assert _sha(template) == golden == nl.prompt_sha256("", version=version)
    record = HASHES["versions"][version]
    assert record["template_sha256"] == golden and record["template_chars"] == len(template)
    assert (REPO / record["template_file"]).read_text("utf-8") == template
    for key, text in _descriptions().items():
        assert nl.prompt_sha256(text, version=version) == record["descriptions"][key]


def _descriptions():
    cache = REPO / "tests/fixtures/baseline_inputs/walkthrough_cache"
    data = json.loads((cache / "llm_translation.json").read_text("utf-8"))
    return {r["description_key"]: r["description"] for r in data["fresh_llama_run"]["records"]}


def test_the_prompt_is_deterministic():
    assert nl.translation_prompt("the mean of Y") == nl.translation_prompt("the mean of Y")
    assert nl._generated_sections() == nl._generated_sections()


def test_the_default_prompt_carries_the_generated_sections_and_the_out_of_scope_table():
    prompt = nl.translation_prompt("the mean of Y")
    sections = "\n".join(nl._generated_sections()) + "\n"
    assert sections in prompt and nl.blocked_reference() in prompt
    # after the structured-assumptions section, before the out-of-scope table and the contract
    assert prompt.index("STRUCTURED ASSUMPTIONS") < prompt.index("WHICH ESTIMAND KIND TO CHOOSE") < prompt.index(
        "KNOWN BUT OUT OF SCOPE") < prompt.index("YOUR OUTPUT")
    # Room for a 3 KB description under 65536 bytes, the max_prompt_bytes default of a
    # proposal request, which a provider file may also set for translation (the
    # translation default, runtime_providers.TRANSLATION_MAX_PROMPT_BYTES, is larger).
    assert len(prompt.encode()) + 3072 < 65536


def test_v6_v7_and_v8_have_the_same_sections_in_the_same_order():
    """v6 and v7 differ in the text of some descriptions and of the out-of-scope table; v8
    moves the partially linear coefficient from that table to the expression programs.

    The recorded v6 underlines two headings one character short; v7 and v8 underline every
    heading at its full length."""
    def headings(prompt, slack):
        lines = prompt.splitlines()
        return [a for a, b in zip(lines, lines[1:])
                if a and set(b) in ({"-"}, {"="}) and 0 <= len(a) - len(b) <= slack]
    v6, v7 = (nl.translation_prompt("", version=v) for v in ("v6", "v7"))
    assert headings(v6, 1) == headings(v7, 0) and "KNOWN BUT OUT OF SCOPE" in headings(v7, 0)
    assert headings(v7, 0) == headings(v7, 1) == headings(nl.translation_prompt("", version="v8"), 0)
    kind_guidance = nl._generated_sections()[0]
    title = kind_guidance.splitlines()[0]
    assert kind_guidance.replace("-" * len(title), "-" * (len(title) - 1), 1) in v6  # the same kind guidance


# The generated parts match the parser's tables -------------------------------------------------

def test_the_field_names_section_prints_exactly_the_parsers_tables():
    section = nl._field_names_reference()
    for path, names in NESTED_OBJECT_FIELDS.items():
        line = next(ln for ln in section.splitlines() if ln.strip().startswith(path + " "))
        assert line.split(None, 1)[1] == ", ".join(names)


def test_the_parser_reads_the_same_tables_the_prompt_prints():
    base = {"estimand": {"kind": "mean", "of": "Y"},
            "model": {"kind": "nonparametric", "observation": ["Y"]}}
    factors = {"estimand": {"kind": "mean", "of": "Y"},
               "model": {"kind": "factorized", "observation": ["Y"],
                         "factors": [{"of": "Y", "coordinate": "Y", "status": "unrestricted"}]}}
    terms = {"estimand": {"kind": "polynomial_moment", "terms": [{"coeff": 1, "moment": [{"Y": 1}]}]},
             "model": base["model"]}
    score = {"estimand": {"kind": "estimating_equation", "parameter": "t", "bracket": [-1, 1],
                          "score": [{"coeff": 1, "power": 1}]}, "model": base["model"]}
    for spec in (factors, terms, score):
        with pytest.raises(SpecError, match="unknown fields in"):
            ProblemSpec.from_dict(spec)
    # ... and the names of the tables are accepted
    good = copy.deepcopy(terms)
    good["estimand"]["terms"] = [{"coeff": 1, "moments": [{"Y": 1}]}]
    ProblemSpec.from_dict(good).validate()


def test_the_discrete_rules_in_the_prompt_are_the_parsers():
    section = nl._declarations_reference()
    assert ", ".join(sorted(DISCRETE_IGNORED_KINDS)) in section
    for field_name, kinds in DECLARED_SUPPORT_KINDS.items():
        assert f"{field_name}: allowed only with kind {' or '.join(kinds)}" in section
    for kind, example in nl.EXAMPLE_SPECS.items():
        spec = copy.deepcopy(example)
        observation = spec["model"]["observation"]
        # a coordinate that is not the Cox operator's time coordinate
        coordinate = next((c for c in observation if c not in ("Y", "T")), observation[0])
        spec["model"].setdefault("structured_assumptions", []).append({"kind": "discrete", "of": coordinate})
        try:
            parsed = ProblemSpec.from_dict(spec)
            parsed.validate()
        except SpecError as exc:
            outcome = "refused" if "explicit discrete coordinate declarations" in str(exc) else "other"
        else:
            outcome = "ignored" if parsed.ignored_declarations else "consumed"
        if kind == "expression":
            assert outcome == "consumed", kind
        elif kind in DISCRETE_IGNORED_KINDS:
            assert outcome == "ignored", (kind, outcome)
        elif kind in ("mean", "variance", "moment", "covariance", "cdf", "iterated_mean",
                      "expected_conditional_variance", "ratio_of_means", "polynomial_moment",
                      "ratio_of_polynomials", "constant"):
            assert outcome == "refused", (kind, outcome)


def test_the_declared_support_fields_are_refused_outside_their_kinds():
    for field_name, kinds in DECLARED_SUPPORT_KINDS.items():
        for kind, example in nl.EXAMPLE_SPECS.items():
            spec = copy.deepcopy(example)
            spec["estimand"][field_name] = [0, 1]
            try:
                ProblemSpec.from_dict(spec)
            except SpecError as exc:
                assert kind not in kinds, (field_name, kind, str(exc))
                if "belongs to" in str(exc):
                    assert field_name in str(exc)
            else:
                assert kind in kinds, (field_name, kind)


def test_every_kind_the_prompt_recommends_exists_and_the_order_prefers_the_specific_kind():
    named = [kind for kinds, _ in nl._KIND_CHOICE for kind in kinds]
    assert set(named) <= set(nl.ESTIMAND_FIELDS) and set(named) <= set(SUPPORTED_ESTIMANDS)
    assert named.index("polynomial_moment") < named.index("ratio_of_polynomials") < named.index("expression")
    assert named[-1] == "expression" and len(named) == len(set(named))
    guidance = nl._kind_guidance()
    assert "Never use 'expression' for a target that rows 1 to 4 express" in guidance
    assert "UNCONDITIONAL moments" in guidance


@pytest.mark.parametrize("name", sorted(nl.EXPRESSION_RECIPES))
def test_every_expression_recipe_is_a_valid_specification(name):
    recipe = nl.EXPRESSION_RECIPES[name]
    spec = ProblemSpec.from_dict(copy.deepcopy(recipe["spec"]))
    spec.validate()
    assert spec.estimand.kind == "expression"
    declared = {a.get("of") for a in spec.model.structured_assumptions if a.kind == "discrete"}
    assert declared == set(recipe["discrete"]) and declared <= set(spec.model.observation)
    section = nl._recipes_reference()
    assert name in section and json.dumps(recipe["spec"], separators=(",", ":")) in section


def test_the_outcome_is_declared_discrete_in_the_conditional_compositions():
    for name in ("att", "risk_ratio"):
        assert nl.EXPRESSION_RECIPES[name]["discrete"] == ("Y", "A", "Z")
    for name in ("expected_conditional_covariance", "partially_linear_coefficient"):
        assert nl.EXPRESSION_RECIPES[name]["discrete"] == ()
    prompt = nl.translation_prompt("")
    assert "the outcome included, is declared discrete" in prompt
    assert "never answer out_of_scope for them" in prompt


# The out-of-scope table --------------------------------------------------------------------------

def test_the_table_follows_the_corpus():
    corpus = (REPO / "docs" / "estimand-corpus.md").read_text("utf-8")
    names = {b.name for b in nl.BLOCKED_FAMILIES}
    # reachable through `expression` (corpus section 2) or typed (section 1.5): not blocked
    assert not names & {"expected_conditional_covariance", "partially_linear_coefficient", "att", "risk_ratio",
                        "cox_partial_likelihood"}
    assert "### 2.4 Expected conditional covariance" in corpus and "### 2.1 Average treatment effect on the treated" in corpus
    assert "### 2.5 Partially linear coefficient" in corpus
    # the partially linear MODEL, a restriction on P, is what stays out of scope (corpus section 3)
    assert "partially_linear_model" in names and "average_derivative" in names
    assert not names & set(SUPPORTED_ESTIMANDS)
    text = nl.blocked_reference()
    assert "the IR has no conditional-expectation atom" not in text
    assert "On a nonparametric model it IS supported -- see partially_linear_coefficient" in text


def test_a_blocked_family_is_explained_by_the_command(monkeypatch, capsys):
    reply = json.dumps({"status": "out_of_scope", "family": "partially_linear_model",
                        "why": "the model restricts E[Y|X,Z]"})
    monkeypatch.setattr(nl, "make_translator", lambda provider, **kw: (lambda prompt: reply))
    assert cli.main(["translate", "--text", "theta in the model E[Y|X,Z] = theta X + g(Z)", "--yes"]) == 2
    err = capsys.readouterr().err
    assert "family    partially_linear_model" in err and "no model kind imposes this" in err
    assert "On a nonparametric model it IS supported" in err


# The command options ----------------------------------------------------------------------------

def test_print_prompt_uses_the_default_and_a_selected_version(capsys):
    assert cli.main(["translate", "--text", "the mean of Y", "--print-prompt"]) == 0
    assert capsys.readouterr().out.rstrip("\n") == nl.translation_prompt("the mean of Y")
    assert cli.main(["translate", "--text", "the mean of Y", "--print-prompt", "--prompt-version", "v2"]) == 0
    assert capsys.readouterr().out.rstrip("\n") == nl.translation_prompt("the mean of Y", version="v2")
    with pytest.raises(SystemExit):
        cli.main(["translate", "--text", "x", "--print-prompt", "--prompt-version", "v9"])
    capsys.readouterr()


def test_translate_and_ask_send_the_default_prompt(monkeypatch, tmp_path):
    seen = []

    def translator(prompt):
        seen.append(prompt)
        return json.dumps({"status": "needs_clarification", "questions": ["?"]})
    monkeypatch.setattr(nl, "make_translator", lambda provider, **kw: translator)
    cli.main(["translate", "--text", "the mean of Y"])
    cli.main(["derive-report", "--ask", "the mean of Y", "--out-dir", str(tmp_path)])
    assert seen == [nl.translation_prompt("the mean of Y", version="v8")] * 2
