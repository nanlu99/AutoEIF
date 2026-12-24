"""Public admission refuses unrepresentable nuisance equations before derivation.

There is no operator-defined nuisance constructor in the current public schema.
These are attempted encodings, not additions to that schema. The public schema keeps its
closed-vocabulary diagnostics; no solver and no nonidentification verdict is
produced for these inputs.
"""
from __future__ import annotations

import json
from copy import deepcopy

import pytest

from autoeif import RV, E, Nuisance
from autoeif.cli import main
from autoeif.pipeline import run
from autoeif.spec import ProblemSpec, SpecError
from autoeif.system_request import solve_request


def _coord(name):
    return {"op": "coord", "name": name}


def _conditional(body):
    return {"op": "conditional_expectation", "body": body,
            "given": ["Z"], "law": "P"}


# E_P[b(W) | Z] = E_P[Y | Z]: b is law-dependent, not the regression E[Y|Z].
BRIDGE_EQUATION = {
    "left": _conditional({"op": "apply", "name": "b", "args": [_coord("W")]}),
    "right": _conditional(_coord("Y")),
}
# Integral K_P(z,w) u_P(w) dP_W(w) = g_P(z), with both operator and rhs moving.
FREDHOLM_EQUATION = {
    "left": {"op": "integral", "over": ["W"], "law": "P",
             "body": {"op": "mul", "args": [
                 {"op": "apply", "name": "K_P", "args": [_coord("Z"), _coord("W")]},
                 {"op": "apply", "name": "u", "args": [_coord("W")]},
             ]}},
    "right": {"op": "apply", "name": "g_P", "args": [_coord("Z")]},
}


def _problem(definition):
    return {"estimand": {"kind": "expression", "program": {
        "version": 1, "definitions": {"b": definition},
        "body": {"op": "expectation", "law": "P", "over": ["W"],
                 "body": {"op": "ref", "name": "b"}}}},
        "model": {"kind": "nonparametric", "observation": ["Y", "W", "Z"]}}


def _attempts():
    bridge = _problem({"op": "operator_defined_nuisance", "name": "b", "law": "P",
                       "equation": BRIDGE_EQUATION})
    fredholm = _problem({"op": "integral_equation", "name": "u", "law": "P",
                         "equation": FREDHOLM_EQUATION})
    attached = _problem({**_conditional(_coord("Y")), "equation": BRIDGE_EQUATION})
    ordinary = {"estimand": {"kind": "mean", "of": "Y"},
                "model": {"kind": "nonparametric", "observation": ["Y", "W", "Z"]},
                "nuisances": [{"name": "b", "expr": _conditional(_coord("Y")),
                               "equation": BRIDGE_EQUATION}]}
    return [
        pytest.param(bridge, "unsupported target operator 'operator_defined_nuisance'", id="conditional-bridge"),
        pytest.param(fredholm, "unsupported target operator 'integral_equation'", id="fredholm"),
        pytest.param(attached, "conditional expectation requires exactly these fields", id="attached-definition"),
        pytest.param(ordinary, "unknown top-level fields: ['nuisances']", id="ordinary-nuisance-with-equation"),
    ]


@pytest.mark.parametrize("problem,reason", _attempts())
def test_typed_admission_stops_before_derive_and_certify(problem, reason, tmp_path):
    # Compose the real public parser and derive/certify pipeline. Admission must
    # raise, so run cannot emit a candidate or reach a certificate route.
    with pytest.raises(SpecError) as refused:
        run(ProblemSpec.from_dict(deepcopy(problem)), artifact_dir=tmp_path / "artifacts")
    assert reason in str(refused.value)
    assert not list(tmp_path.rglob("*"))


@pytest.mark.parametrize("problem,reason", _attempts())
@pytest.mark.parametrize("input_flag", ["--spec", "--spec-json"])
def test_cli_refuses_without_candidate_or_artifacts(problem, reason, input_flag, tmp_path, capsys):
    payload = json.dumps(problem)
    if input_flag == "--spec":
        source = tmp_path / "problem.json"
        source.write_text(payload, encoding="utf-8")
        payload = str(source)
    out = tmp_path / "out"
    # Do not use --no-formal: public validation must stop even when certification
    # is requested. No mock of the parser, pipeline or Lean runner is used.
    assert main(["derive-report", input_flag, payload, "--format", "json",
                 "--out-dir", str(out)]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert reason in captured.err and captured.err.startswith("error: ")
    assert "Traceback" not in captured.err
    assert "NOT_IDENTIFIED" not in captured.err
    assert not out.exists()


@pytest.mark.parametrize("problem,reason", _attempts())
@pytest.mark.parametrize("skip_formal", [False, True])
def test_public_request_reports_unsupported_without_evidence(problem, reason, skip_formal, tmp_path):
    request = {"version": 1, "family": "scalar", "problem": deepcopy(problem)}
    report = solve_request(request, tmp_path, skip_formal=skip_formal)
    assert report["status"] == "UNSUPPORTED"
    assert reason in report["reason"]
    assert report["request"] == request  # the equation is retained, never erased
    assert report["evidence"] is None
    assert report["formal"] == {"status": "NOT_RUN", "accepted": False}
    assert report["scope"] == {}
    assert not list(tmp_path.rglob("*.lean"))
    assert not list(tmp_path.rglob("*.olean"))
    assert not list(tmp_path.rglob("*_certified*"))


@pytest.mark.parametrize("equation", [BRIDGE_EQUATION, FREDHOLM_EQUATION],
                         ids=["conditional-bridge", "fredholm"])
def test_dsl_has_no_silent_equation_attachment(equation):
    outcome = RV("Y")
    coordinate = RV("Z")
    # Nuisance represents an explicit functional. It has no equation keyword;
    # Python's public constructor refuses rather than ignoring an attachment.
    with pytest.raises(TypeError, match="unexpected keyword argument 'equation'"):
        Nuisance("b", E(outcome | coordinate.symbol()), equation=deepcopy(equation))
