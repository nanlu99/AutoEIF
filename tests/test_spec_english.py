"""The deterministic plain-English rendering of a typed specification.

``autoeif.spec_english.render_spec`` is shown at the confirmation step of the
natural-language path and exposed as ``autoeif explain-spec``. These tests pin
four properties.

* Golden: the wording on the six ``examples/bundles`` example specs, four more
  examples and eight literature-kind specs is a stored fixture. A deliberate
  wording change regenerates them with ``AUTOEIF_REGEN_SPEC_ENGLISH=1``.
* Accounting: every field of every example, literature and benchmark
  specification under the repository is shown literally, shown through the Ψ
  formula, or listed under "Fields not rendered". Nothing is silently dropped.
* Determinism and purity: the same input gives the same bytes (also across
  hash seeds), and the input is not modified.
* Inertness: the rendering touches no verdict, certificate or report. Default
  outputs of the six example specs are byte-identical with and without it.
"""
from __future__ import annotations

import copy
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from autoeif import spec_english
from autoeif.cli import main
from autoeif.spec import ProblemSpec, SpecError, decode_spec_json
from autoeif.spec_english import render_spec, render_spec_report

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures" / "spec_english"
GOLDEN = FIXTURES / "golden"

#: The six example specs whose default outputs are pinned byte-for-byte elsewhere
#: in the project (the ``examples/bundles`` set).
SIX = ("constant_functional", "covariance", "mar_mean_aipw", "nonparametric_mean",
       "second_moment", "variance")
MORE_EXAMPLES = ("ate_aipw", "factorized_known_propensity", "quantile_estimating_equation",
                 "fixed_reference_selected_mean_discrete")
LITERATURE = tuple(sorted(p.stem for p in (FIXTURES / "specs").glob("lit_*.json")))


def _spec_path(name: str) -> Path:
    return (FIXTURES / "specs" / f"{name}.json") if name.startswith("lit_") \
        else ROOT / "examples" / "specs" / f"{name}.json"


def _load(name: str) -> dict:
    return decode_spec_json(_spec_path(name).read_text(encoding="utf-8"))


def test_the_literature_set_covers_different_kinds():
    assert len(LITERATURE) >= 8
    kinds = {_load(n)["estimand"]["kind"] for n in LITERATURE}
    models = {_load(n)["model"].get("kind", "nonparametric") for n in LITERATURE}
    assert len(kinds) >= 7 and {"mdp", "factorized", "nonparametric"} <= models


# -- golden renderings --------------------------------------------------------


@pytest.mark.parametrize("name", SIX + MORE_EXAMPLES + LITERATURE)
def test_golden_rendering(name):
    text = render_spec(_load(name))
    golden = GOLDEN / f"{name}.txt"
    if os.environ.get("AUTOEIF_REGEN_SPEC_ENGLISH") == "1":
        golden.write_text(text, encoding="utf-8")
    assert golden.read_text(encoding="utf-8") == text


def test_every_golden_has_a_spec():
    names = {p.stem for p in GOLDEN.glob("*.txt")}
    assert names == set(SIX + MORE_EXAMPLES + LITERATURE)


# -- every field is rendered or listed ------------------------------------------


def _json_spec_files() -> list[tuple[str, dict]]:
    """Every typed specification found in the repository's example and benchmark data."""
    found: list[tuple[str, dict]] = []

    def walk(node, where):
        if isinstance(node, dict):
            if isinstance(node.get("estimand"), dict) and isinstance(node.get("model"), dict) \
                    and "kind" in node["estimand"]:
                found.append((where, node))
            else:
                for k, v in node.items():
                    walk(v, f"{where}/{k}")
        elif isinstance(node, list):
            for i, v in enumerate(node):
                walk(v, f"{where}[{i}]")

    patterns = (
        "examples/specs/*.json", "tests/fixtures/spec_english/specs/*.json",
        "examples/bundles/*/spec.json", "benchmarks/generalisation/dev/specs/*.json",
        "benchmarks/literature_eif/specs/json/*.json",
        "tests/fixtures/rewrite/*.json",
        "tests/fixtures/baseline_inputs/formal-lane/*.json",
    )
    for pattern in patterns:
        for path in sorted(ROOT.glob(pattern)):
            walk(json.loads(path.read_text(encoding="utf-8")), str(path.relative_to(ROOT)))
    return found


def _valid_specs() -> list[tuple[str, dict]]:
    out = []
    for where, spec in _json_spec_files():
        try:
            ProblemSpec.from_dict(spec).validate()
        except SpecError:
            continue  # a deliberately refused spec has no meaning to render
        out.append((where, spec))
    return out


def _leaves(node, path=()):
    if isinstance(node, dict):
        for k, v in node.items():
            if k != "_comment":
                yield from _leaves(v, path + (str(k),))
    elif isinstance(node, list):
        for i, v in enumerate(node):
            yield from _leaves(v, path + (str(i),))
    else:
        yield path, node


def _split(pointer: str) -> tuple[str, ...]:
    return tuple(pointer.strip("/").split("/")) if pointer.strip("/") else ()


def _covered(path, prefixes) -> bool:
    return any(path[:len(p)] == p for p in prefixes)


def test_the_repository_has_many_specs_to_check():
    specs = _valid_specs()
    assert len(specs) >= 50
    assert len({s["estimand"]["kind"] for _, s in specs}) >= 15


def test_every_field_is_rendered_or_listed():
    """The property: no field of any specification in the repository is dropped."""
    for where, spec in _valid_specs():
        report = render_spec_report(spec)
        literal = [_split(p) for p in report.literal]
        formula = [_split(p) for p in report.rephrased]
        listed = [_split(p) for p, _ in report.not_rendered]
        for path, value in _leaves(spec):
            assert _covered(path, literal + formula + listed), (where, path)
            shown = value if isinstance(value, str) else json.dumps(value)
            if _covered(path, literal):
                assert shown in report.text, (where, path, value)
            if path[:2] == ("model", "structured_assumptions") and path[-1] != "kind":
                # A typed assumption is rephrased as a sentence; its names and levels stay.
                assert str(value) in report.text, (where, path, value)
        for path, verbatim in report.not_rendered:
            assert f"{path}: {verbatim}" in report.text


def test_an_unknown_field_is_listed_verbatim_never_dropped(monkeypatch):
    # The parser accepts `reference_law`; a renderer that did not know the field must say so.
    monkeypatch.setattr(spec_english, "_ESTIMAND_FIELDS",
                        tuple(f for f in spec_english._ESTIMAND_FIELDS if f != "reference_law"))
    spec = _load("fixed_reference_selected_mean_discrete")
    report = render_spec_report(spec)
    verbatim = '{"points": [0, 1, 2], "weights": ["1/2", "1/4", "1/4"]}'
    assert report.not_rendered == (("/estimand/reference_law", verbatim),)
    assert f"/estimand/reference_law: {verbatim}" in report.text
    assert "5. Fields not rendered\n   The renderer does not understand" in report.text
    monkeypatch.undo()
    clean = render_spec(spec)
    assert "5. Fields not rendered\n   (none)" in clean


def test_comments_are_counted_not_rendered():
    spec = _load("mar_mean_aipw")
    spec["_comment"] = "secret words"
    spec["model"]["_comment"] = ["more", "words"]
    text = render_spec(spec)
    assert "secret words" not in text and "more" not in text.replace("moreover", "")
    assert "Comments (_comment) in the file: 2" in text


def test_the_rendering_states_the_required_content():
    text = render_spec(_load("ate_aipw"))
    for needle in (
        "O = (Y, X, Z)",                                   # observed data
        "Model class: nonparametric",                      # model
        "No unmeasured confounding",                       # model assumptions, verbatim
        "Positivity: 0 < P(X = a | Z)",
        "Ψ(P) = E_Z[E_P[Y | X=1, Z]] − E_Z[E_P[Y | X=0, Z]]",  # target written out
        "taken as given",                                   # what AutoEIF assumes
    ):
        assert needle in text
    structured = render_spec(_load("lit_dag_adjustment_expression"))
    assert "Conditional independence: Y ⊥ Z | A." in structured
    assert "Declared discrete (counting measure): Z, A, Y." in structured
    assert "Positivity: P(A = x | Z) > 0" in structured
    factorized = render_spec(_load("factorized_known_propensity"))
    assert "p(A | X): known exactly (not estimated)" in factorized
    fixed = render_spec(_load("fixed_reference_selected_mean_discrete"))
    assert "mass 1/2 on 0, 1/4 on 1, 1/4 on 2" in fixed


def test_defaults_applied_by_the_parser_are_shown():
    spec = {"estimand": {"kind": "moment", "of": "Y"},
            "model": {"observation": ["Y"]}}
    text = render_spec(spec)
    assert "Defaults the parser fills in for omitted fields:\n   - power = 2" in text
    assert "Model class: nonparametric (the default; 'model.kind' was omitted)" in text


def test_an_invalid_specification_is_refused_not_described():
    with pytest.raises(SpecError):
        render_spec({"estimand": {"kind": "mean", "of": "W"},
                     "model": {"kind": "nonparametric", "observation": ["Y"]}})
    with pytest.raises(SpecError):
        render_spec({"estimand": {"kind": "no_such_kind"}, "model": {"observation": ["Y"]}})


# -- determinism and purity ------------------------------------------------------


@pytest.mark.parametrize("name", SIX + LITERATURE)
def test_same_output_twice_and_input_untouched(name):
    spec = _load(name)
    before = copy.deepcopy(spec)
    assert render_spec(spec) == render_spec(spec)
    assert spec == before
    assert render_spec_report(spec) == render_spec_report(copy.deepcopy(spec))


def test_same_bytes_across_hash_seeds(tmp_path):
    outs = []
    for seed in ("1", "2"):
        env = {**os.environ, "PYTHONHASHSEED": seed, "PYTHONPATH": str(ROOT / "src")}
        proc = subprocess.run(
            [sys.executable, "-m", "autoeif.cli", "explain-spec",
             str(_spec_path("lit_dag_adjustment_expression"))],
            capture_output=True, env=env, check=True, cwd=tmp_path)
        outs.append(proc.stdout)
    assert outs[0] == outs[1] and outs[0].decode("utf-8") == \
        render_spec(_load("lit_dag_adjustment_expression"))


# -- the CLI ------------------------------------------------------------------------


def test_explain_spec_cli_prints_the_rendering(capsys):
    path = _spec_path("variance")
    assert main(["explain-spec", str(path)]) == 0
    out = capsys.readouterr().out
    assert out == render_spec(_load("variance"))
    assert main(["explain-spec", "--spec", str(path)]) == 0
    assert capsys.readouterr().out == out
    assert main(["explain-spec", "--spec-json", path.read_text(encoding="utf-8")]) == 0
    assert capsys.readouterr().out == out


def test_explain_spec_cli_errors_exit_2(tmp_path, capsys):
    assert main(["explain-spec"]) == 2
    assert "error:" in capsys.readouterr().err
    bad = tmp_path / "bad.json"
    bad.write_text('{"estimand": {"kind": "no_such_kind"}, "model": {"observation": ["Y"]}}')
    assert main(["explain-spec", str(bad)]) == 2
    assert "unsupported estimand kind" in capsys.readouterr().err
    assert main(["explain-spec", str(tmp_path / "missing.json")]) == 2
    dup = tmp_path / "dup.json"
    dup.write_text('{"estimand": {"kind": "mean", "of": "Y", "of": "Z"}, "model": {}}')
    assert main(["explain-spec", str(dup)]) == 2
    assert "duplicate JSON field" in capsys.readouterr().err


def test_confirmation_step_shows_the_reading_next_to_the_json(capsys):
    from autoeif.cli import _confirm
    from autoeif.nl import with_provenance

    spec_dict = with_provenance(_load("variance"), source_text="the spread of Y",
                                translator="test-double")
    spec = ProblemSpec.from_dict(spec_dict)
    accepted = _confirm(spec, "the spread of Y", "test-double", True, spec_dict=spec_dict,
                        accept_semantic_risk=True)
    out = capsys.readouterr().out
    assert "This is the question AutoEIF will answer:" in out
    assert "PLAIN-ENGLISH READING OF THE SPECIFICATION" in out
    assert "Ψ(P) = Var_P(Y)" in out
    assert "The typed specification (JSON) that this reading was generated from:" in out
    assert '"kind": "variance"' in out and "TRANSCRIBED" not in out.split(
        "The typed specification (JSON)")[1]
    assert isinstance(accepted, bool)
    # Without a raw spec nothing extra is printed.
    _confirm(spec, "the spread of Y", "test-double", True, accept_semantic_risk=True)
    assert "PLAIN-ENGLISH READING" not in capsys.readouterr().out


# -- it changes nothing ----------------------------------------------------------------


def _hashes(directory: Path) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in sorted(directory.iterdir())}


@pytest.mark.parametrize("name", SIX)
def test_default_outputs_are_byte_identical_with_the_rendering(name, tmp_path, capsys):
    """Run the default pipeline, render, run again: the artifacts are the same bytes."""
    spec_path = _spec_path(name)
    assert main(["derive-report", "--spec", str(spec_path), "--no-formal",
                 "--out-dir", str(tmp_path / "before")]) in (0, 10)
    stdout_before = capsys.readouterr().out.replace(str(tmp_path / "before"), "OUT")
    assert main(["explain-spec", str(spec_path)]) == 0
    capsys.readouterr()
    assert main(["derive-report", "--spec", str(spec_path), "--no-formal",
                 "--out-dir", str(tmp_path / "after")]) in (0, 10)
    stdout_after = capsys.readouterr().out.replace(str(tmp_path / "after"), "OUT")
    before, after = _hashes(tmp_path / "before"), _hashes(tmp_path / "after")
    assert before and before == after
    assert stdout_before == stdout_after
    for blob in list(before.values()) + [stdout_before.encode()]:
        assert b"PLAIN-ENGLISH READING" not in blob and b"Fields not rendered" not in blob


def test_no_pipeline_module_imports_the_renderer():
    """The renderer is display only: only the CLI and the web page may reach it."""
    users = {p.relative_to(ROOT / "src" / "autoeif").as_posix()
             for p in (ROOT / "src" / "autoeif").rglob("*.py")
             if re.search(r"\bspec_english\b", p.read_text(encoding="utf-8"))}
    assert users == {"cli.py", "webui.py"}
