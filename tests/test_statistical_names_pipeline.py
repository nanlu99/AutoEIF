"""Optional statistical display names on public expression results."""

import json
from fractions import Fraction as F
from itertools import product

import pytest
import sympy as sp

from autoeif import pipeline
from autoeif.ir import candidate_hash
from autoeif.numeric import DiscreteLaw
from autoeif.report import to_json
from autoeif.spec import ProblemSpec


def coord(name):
    return {"op": "coord", "name": name}


def expectation(body, over, law="P"):
    return {"op": "expectation", "body": body, "over": over, "law": law}


def specification(body, *, definitions=None, laws=None):
    program = {"version": 1, "definitions": definitions or {}, "body": body}
    if laws is not None:
        program["laws"] = laws
    return ProblemSpec.from_dict({
        "estimand": {"kind": "expression", "program": program},
        "model": {"kind": "nonparametric", "observation": ["X", "A", "Y"],
                  "structured_assumptions": [{"kind": "iid"}, *[
                      {"kind": "discrete", "of": name} for name in ("X", "A", "Y")]]},
    })


def finite_law():
    support = tuple(tuple(map(F, row)) for row in product((0, 1), (0, 1), (0, 3)))
    return DiscreteLaw(("X", "A", "Y"), support,
                       tuple(F(w, 20) for w in (1, 2, 3, 4, 5, 2, 1, 2)))


def conditional_square():
    conditional = {"op": "conditional_expectation", "law": "P",
                   "body": coord("Y"), "given": ["X"]}
    body = expectation({"op": "pow", "base": {"op": "ref", "name": "m"},
                        "power": 2}, ["X"])
    return specification(body, definitions={"m": conditional})


def treatment_contrast():
    conditional = {"op": "conditional_expectation", "law": "P",
                   "body": coord("Y"), "given": ["A", "X"]}
    arms = {f"Q{arm}": {"kind": "fixed_finite", "coordinates": ["A"],
                       "support": [[arm]], "weights": [1]} for arm in (0, 1)}
    body = expectation({"op": "sub", "args": [
        expectation(conditional, ["A"], "Q1"),
        expectation(conditional, ["A"], "Q0")]}, ["X"])
    return specification(body, laws=arms)


@pytest.mark.parametrize("build,kind", [
    (conditional_square, "conditional_mean"),
    (treatment_contrast, "event_probability"),
], ids=["conditional-mean-square", "fixed-treatment-contrast"])
def test_public_expression_naming_preserves_checked_candidate(build, kind, tmp_path):
    spec = build()
    law = finite_law()
    named = pipeline.run(spec, laws=[law], skip_formal=True,
                         skip_continuous=True, artifact_dir=tmp_path / "named")
    plain = pipeline.run(spec, laws=[law], skip_formal=True,
                         skip_continuous=True, statistical_naming=False,
                         artifact_dir=tmp_path / "plain")
    display = named.to_dict()["statistical_presentation"]
    assert plain.to_dict()["statistical_presentation"]["enabled"] is False
    assert display["enabled"] is True
    assert display["status"] == "NAMED", display
    assert display["checked_candidate_sha256"] == named.candidate_sha
    assert display["sympy"] != named.to_dict()["candidate"]["sympy"]
    definitions = display["definitions"]
    assert any(row["definition"]["op"] == kind for row in definitions)
    assert all(row["name"] in display["sympy"] for row in definitions)
    for row in definitions:
        meaning = row["definition"]
        assert meaning["law"] == "P" and meaning["depends_on_p"]
        assert "body" in meaning and "free_args" in meaning
        assert "fixed_laws" in meaning and "given" in meaning
        assert len(row["semantic_sha256"]) == 64
    assert named.candidate_sha == plain.candidate_sha
    assert named.candidate_ir == plain.candidate_ir
    assert named.derivative_sha == plain.derivative_sha
    assert named.contract_binding == plain.contract_binding
    assert named.raw_candidate_replay == plain.raw_candidate_replay
    assert named.verdict == plain.verdict
    assert named.numerical.status == "PASS"
    assert named.numerical.to_dict() == plain.numerical.to_dict()
    if build is treatment_contrast:
        assert named.representation_fallback and plain.representation_fallback
        assert named.to_dict()["candidate"]["representation"] == "raw"
        recovered_spec, recovered_node = pipeline.replay_raw_report(named.to_dict())
        assert recovered_spec == named.spec
        assert candidate_hash(recovered_node) == named.candidate_sha
    assert json.loads(to_json(named))["statistical_presentation"] == display


@pytest.mark.parametrize("build", [conditional_square, treatment_contrast],
                         ids=["conditional-square", "fixed-treatment-contrast"])
def test_raw_mode_never_invokes_optional_statistical_refolder(build, monkeypatch, tmp_path):
    import autoeif.statistical_names as names

    def forbidden(*args, **kwargs):
        raise AssertionError("raw mode invoked optional statistical naming")

    monkeypatch.setattr(names, "discover_statistical_definitions", forbidden)
    monkeypatch.setattr(names, "name_statistical_quantities", forbidden)
    raw = pipeline.run(build(), laws=[finite_law()], refold=False,
                       skip_formal=True, skip_continuous=True, artifact_dir=tmp_path)
    assert raw.numerical is not None and raw.numerical.status == "PASS", raw.to_dict()
    display = raw.to_dict()["statistical_presentation"]
    assert display["enabled"] is False
    assert "raw" in display["reason"].lower()
    assert display["definitions"] == []
    assert raw.to_dict()["candidate"]["representation"] == "raw"
    recovered_spec, recovered_node = pipeline.replay_raw_report(raw.to_dict())
    assert recovered_spec == raw.spec
    assert candidate_hash(recovered_node) == raw.candidate_sha


def test_unmatched_presentation_does_not_lower_numerical_status(tmp_path):
    spec = specification(expectation(coord("Y"), ["Y"]))
    result = pipeline.run(spec, laws=[finite_law()], skip_formal=True,
                          skip_continuous=True, artifact_dir=tmp_path)
    assert result.numerical is not None and result.numerical.status == "PASS", result.to_dict()
    display = result.to_dict()["statistical_presentation"]
    assert display["enabled"] is True
    assert display["status"] == "REFOLDING_INCOMPLETE"
    assert display["reason"]
    assert display["definitions"] == []
    assert display["checked_candidate_sha256"] == result.candidate_sha


def test_unavailable_optional_discovery_preserves_checked_result(monkeypatch, tmp_path):
    import autoeif.statistical_names as names

    def unavailable(*args, **kwargs):
        raise ValueError("display matcher unavailable")

    monkeypatch.setattr(names, "discover_statistical_definitions", unavailable)
    result = pipeline.run(conditional_square(), laws=[finite_law()],
                          skip_formal=True, skip_continuous=True,
                          artifact_dir=tmp_path)
    assert result.numerical is not None and result.numerical.status == "PASS", result.to_dict()
    display = result.to_dict()["statistical_presentation"]
    assert display["status"] == "REFOLDING_INCOMPLETE"
    assert "display matcher unavailable" in display["reason"]
    assert display["checked_candidate_sha256"] == result.candidate_sha


@pytest.mark.parametrize("build", [conditional_square, treatment_contrast],
                         ids=["conditional-square", "fixed-treatment-contrast"])
@pytest.mark.parametrize("payload", ["text", "symbol"])
def test_optional_failure_never_renders_fallback_again(build, payload, monkeypatch, tmp_path):
    import autoeif.statistical_names as names

    spec, law = build(), finite_law()
    plain = pipeline.run(spec, laws=[law], statistical_naming=False,
                         skip_formal=True, skip_continuous=True,
                         artifact_dir=tmp_path / "plain")
    with monkeypatch.context() as display_patch:
        def forbidden_renderer(*args, **kwargs):
            raise RuntimeError("fallback renderer must not run")

        def unavailable(*args, **kwargs):
            # Install only after adjudication: primary derivation, candidate
            # rendering and all checks must still run normally.
            display_patch.setattr(sp.Basic, "__str__", forbidden_renderer)
            display_patch.setattr(sp, "sstr", forbidden_renderer)
            display_patch.setattr(sp, "latex", forbidden_renderer)
            raise ValueError("optional discovery unavailable" if payload == "text"
                             else sp.Symbol("unrenderable_exception_payload"))

        display_patch.setattr(names, "discover_statistical_definitions", unavailable)
        result = pipeline.run(spec, laws=[law], skip_formal=True,
                              skip_continuous=True, artifact_dir=tmp_path / "named")
    assert result.candidate_ir == plain.candidate_ir
    assert result.candidate_sha == plain.candidate_sha
    assert result.derivative_sha == plain.derivative_sha
    assert result.contract_binding == plain.contract_binding
    assert result.raw_candidate_replay == plain.raw_candidate_replay
    assert result.verdict == plain.verdict
    assert result.numerical.status == "PASS"
    assert result.numerical.to_dict() == plain.numerical.to_dict()
    display = result.statistical_presentation
    assert display["status"] == "REFOLDING_INCOMPLETE"
    assert "ValueError" in display["reason"]
    assert ("optional discovery unavailable" if payload == "text"
            else "exception detail unavailable") in display["reason"]
    assert display["sympy"] == "" and display["latex"] == result.candidate_latex
    assert display["checked_candidate_sha256"] == result.candidate_sha


@pytest.mark.parametrize("failure_point", ["discovery", "matcher", "renderer"])
@pytest.mark.parametrize("build", [conditional_square, treatment_contrast],
                         ids=["conditional-square", "fixed-treatment-contrast"])
def test_optional_presentation_exception_preserves_checked_result(
        monkeypatch, tmp_path, failure_point, build):
    import autoeif.statistical_names as names

    marker = f"{failure_point} display failure"

    def fail(*args, **kwargs):
        raise RuntimeError(marker)

    if failure_point == "discovery":
        monkeypatch.setattr(names, "discover_statistical_definitions", fail)
    elif failure_point == "matcher":
        monkeypatch.setattr(names, "name_statistical_quantities", fail)
    else:
        display_symbol = sp.Symbol("display_only_marker")
        monkeypatch.setattr(
            names, "name_statistical_quantities",
            lambda *args, **kwargs: names.NamingResult(display_symbol, (), "NAMED"))
        original_latex = sp.latex

        def fail_display_only(expression, *args, **kwargs):
            if expression == display_symbol:
                raise RuntimeError(marker)
            return original_latex(expression, *args, **kwargs)

        monkeypatch.setattr(pipeline.sp, "latex", fail_display_only)

    spec, law = build(), finite_law()
    plain = pipeline.run(spec, laws=[law], statistical_naming=False,
                         skip_formal=True, skip_continuous=True,
                         artifact_dir=tmp_path / "plain")
    result = pipeline.run(spec, laws=[law], skip_formal=True,
                          skip_continuous=True, artifact_dir=tmp_path / "named")
    assert result.candidate_sha == plain.candidate_sha
    assert result.candidate_ir == plain.candidate_ir
    assert result.derivative_sha == plain.derivative_sha
    assert result.contract_binding == plain.contract_binding
    assert result.raw_candidate_replay == plain.raw_candidate_replay
    assert result.verdict == plain.verdict
    assert result.numerical.status == "PASS"
    assert result.numerical.to_dict() == plain.numerical.to_dict()
    display = result.to_dict()["statistical_presentation"]
    assert display["enabled"] is True
    assert display["status"] == "REFOLDING_INCOMPLETE"
    assert marker in display["reason"]
    assert display["definitions"] == []
    assert display["checked_candidate_sha256"] == result.candidate_sha
