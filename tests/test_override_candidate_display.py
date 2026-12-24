"""Single candidate identity under ``candidate_override`` (ARCHITECTURE.md invariant 5).

With an override, the result's ``candidate_ir`` / ``candidate_sha`` are the
override's. The displayed SymPy/LaTeX (``to_dict()``, ``report.md`` and the
bundle ``candidate.json``) and the open conditions collected on the checked
candidate must describe that same node, never the derived expression that was
replaced. A rendering failure shows no formula rather than the derived one.
"""
from __future__ import annotations

import json
from pathlib import Path

import sympy as sp

from autoeif import pipeline
from autoeif.adjudication import expression_open_conditions
from autoeif.bundle import write_bundle
from autoeif.ir import Add, Const, Expectation, Mul, Obs, Pow, candidate_hash, serialize, to_sympy
from autoeif.pipeline import run
from autoeif.report import to_markdown
from autoeif.spec import ProblemSpec

ROOT = Path(__file__).resolve().parents[1]


def _variance():
    return ProblemSpec.from_dict(json.loads(
        (ROOT / "examples" / "specs" / "variance.json").read_text(encoding="utf-8")))


def _centered_square() -> Add:
    """The variance EIF written unexpanded: ``(Y - E[Y])^2 - E[(Y - E[Y])^2]``.

    The same function as the derived (expanded) candidate, a different node."""
    centered = Add((Obs("Y"), Mul((Const(-1), Expectation(Obs("Y"))))))
    centered_bound = Add((Obs("Y"), Mul((Const(-1), Expectation(Obs("Y"))))))
    return Add((Pow(centered, 2),
                Mul((Const(-1), Expectation(Pow(centered_bound, 2))))))


def test_override_displays_its_own_formula_everywhere(tmp_path):
    spec = _variance()
    baseline = run(spec, skip_formal=True, artifact_dir=tmp_path / "base")
    override = _centered_square()
    result = run(spec, skip_formal=True, artifact_dir=tmp_path / "ovr",
                 candidate_override=override)

    expected_expr = to_sympy(override)
    expected = {"sympy": str(expected_expr), "latex": sp.latex(expected_expr),
                "canonical_ir": serialize(override), "sha256": candidate_hash(override)}
    derived = baseline.to_dict()["candidate"]
    assert expected["sha256"] != derived["sha256"]
    assert expected["sympy"] != derived["sympy"]
    assert expected["latex"] != derived["latex"]
    assert result.to_dict()["contract_binding"]["candidate_is_derived"] is False

    record = result.to_dict()["candidate"]
    assert {key: record[key] for key in expected} == expected

    markdown = to_markdown(result)
    assert expected["sympy"] in markdown
    assert expected["latex"] in markdown
    assert derived["sympy"] not in markdown
    assert derived["latex"] not in markdown

    write_bundle(result, tmp_path / "bundle", pdf=False)
    candidate_json = json.loads((tmp_path / "bundle" / "candidate.json").read_text(encoding="utf-8"))
    assert {key: candidate_json[key] for key in expected} == expected


def test_open_conditions_are_collected_on_the_overridden_candidate(tmp_path):
    spec = _variance()
    baseline = run(spec, skip_formal=True, artifact_dir=tmp_path / "base")
    phi = baseline.candidate_node
    # (phi * c + phi) / (c + 1) with c = E[Y^2], kept unreduced: the same
    # function as phi, but the checked candidate has a denominator that the
    # derived candidate does not.
    c = Expectation(Pow(Obs("Y"), 2))
    override = Mul((Add((Mul((phi, c)), phi)), Pow(Add((c, Const(1))), -1)))
    result = run(spec, skip_formal=True, artifact_dir=tmp_path / "ovr",
                 candidate_override=override)

    def checked(res):
        return {c["statement"] for c in res.open_conditions if c.get("origin") == "checked_candidate"}

    expected = {c["statement"] for c in expression_open_conditions(
        to_sympy(override), origin="checked_candidate")}
    assert expected, "the override must carry a denominator condition"
    assert checked(result) == expected
    assert checked(baseline) == set()


def test_unrenderable_override_shows_no_formula_and_never_the_derived_one(tmp_path, monkeypatch):
    spec = _variance()
    override = _centered_square()
    rendered = run(spec, skip_formal=True, artifact_dir=tmp_path / "ok",
                   candidate_override=override)

    def refuse(node):
        raise RuntimeError("no rendering")

    monkeypatch.setattr(pipeline, "to_sympy", refuse)
    result = run(spec, skip_formal=True, artifact_dir=tmp_path / "ovr",
                 candidate_override=override)
    record = result.to_dict()["candidate"]
    assert record["sympy"] is None
    assert record["latex"] == ""
    assert record["sha256"] == candidate_hash(override)
    assert record["canonical_ir"] == serialize(override)
    assert any("could not be rendered" in w for w in result.warnings)
    assert any(c.get("kind") == "collection_incomplete" and c.get("origin") == "checked_candidate"
               for c in result.open_conditions)
    # Display only: the verdict is the one the rendered override receives.
    assert result.verdict == rendered.verdict
