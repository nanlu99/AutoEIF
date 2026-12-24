"""Public derive-report consumes primitive JSON and reports evidence honestly.

These calls use the real parser, compiler, numerical checks and report writers;
there are no pipeline or verifier substitutes. Mathematical oracle coverage is
kept in the independent target evaluator and root pipeline tests.
"""
from __future__ import annotations

import json

import pytest

from autoeif import cli

MEAN = {"op": "expectation", "law": "P", "over": ["Y"],
        "body": {"op": "coord", "name": "Y"}}
ARITHMETIC = {"op": "add", "args": [
    {"op": "pow", "base": MEAN, "power": 2},
    {"op": "expectation", "law": "P", "over": ["Y"],
     "body": {"op": "pow", "base": {"op": "coord", "name": "Y"}, "power": 2}},
]}
# Exact rational roots on all three default finite laws. The positive bracket
# selects +E_P[Y] from the two roots of theta^2 - E_P[Y]^2.
RATIONAL_ROOT = {"op": "root", "parameter": "theta", "law": "P",
                 "bracket": [0, 4], "equation": {"op": "sub", "args": [
                     {"op": "pow", "base": {"op": "parameter", "name": "theta"},
                      "power": 2},
                     {"op": "pow", "base": MEAN, "power": 2},
                 ]}}
FIXED_MEAN = {"op": "expectation", "law": "Q", "over": ["Y"],
              "body": {"op": "coord", "name": "Y"}}
FIXED_LAWS = {"Q": {"kind": "fixed_finite", "coordinates": ["Y"],
                    "support": [["0"], ["2"]], "weights": ["1/4", "3/4"]}}


def _spec(body, laws=None):
    program = {"version": 1, "definitions": {}, "body": body}
    if laws is not None:
        program["laws"] = laws
    return {"estimand": {"kind": "expression", "program": program},
            "model": {"kind": "nonparametric", "observation": ["Y"]}}


def _reports(out_dir, captured):
    payload = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
    markdown = (out_dir / "report.md").read_text(encoding="utf-8")
    assert json.loads(captured.out) == payload
    assert "[written:" in captured.err
    assert "Traceback" not in captured.err
    assert payload["verdict"] == "NUMERICALLY_VERIFIED_ONLY"
    assert payload["numerical_verification"]["status"] == "PASS"
    assert payload["candidate"]["sympy"] is not None
    assert payload["candidate"]["canonical_ir"]
    assert len(payload["candidate"]["sha256"]) == 64
    assert "## Derived candidate EIF" in markdown
    assert payload["candidate"]["sympy"] in markdown
    assert "NUMERICALLY_VERIFIED_ONLY" in markdown
    assert "NOT formally proved" in markdown
    assert "FORMALLY_VERIFIED" not in markdown
    assert payload["formal_verification"] is None
    assert payload["proof_scope"] is None
    assert payload["estimand"] in markdown
    return payload, markdown


@pytest.mark.parametrize("body,laws,input_flag,echo", [
    (ARITHMETIC, None, "--spec", "(E_P[Y; over Y])^2"),
    (RATIONAL_ROOT, None, "--spec-json", "root theta in (0, 4)"),
    (FIXED_MEAN, FIXED_LAWS, "--spec-json", "held fixed law Q"),
], ids=["arithmetic-file", "selected-rational-root-inline", "fixed-law-constant-inline"])
def test_derive_report_expression_numerical_evidence(body, laws, input_flag, echo,
                                                    tmp_path, capsys):
    specification = json.dumps(_spec(body, laws))
    if input_flag == "--spec":
        spec_path = tmp_path / "expression.json"
        spec_path.write_text(specification, encoding="utf-8")
        argument = str(spec_path)
    else:
        argument = specification
    out_dir = tmp_path / "out"
    code = cli.main(["derive-report", input_flag, argument, "--no-formal",
                     "--format", "json", "--out-dir", str(out_dir)])
    assert code == 10, "numerical evidence alone must not exit as a certificate"
    payload, _ = _reports(out_dir, capsys.readouterr())
    assert echo in payload["estimand"]
    assert payload["formal_unsupported_reason"] == "formal verification skipped by caller"
    if laws is not None:
        # The fixed-Q target is a constant functional, so its zero derivative
        # can fit the arithmetic formal route. This numerical-only invocation
        # must still retain the complete declared law in the target record.
        target = payload["dependency_contract"]["target"]
        assert target["kind"] == "TargetProgram"
        assert json.loads(target["expression"]) == _spec(body, laws)["estimand"]["program"]


def test_derive_report_root_unsupported_formal_route(tmp_path, capsys):
    out_dir = tmp_path / "out"
    # Deliberately omit --no-formal: the actual route admission must decline
    # root selection and its regularity obligations before any Lean invocation.
    code = cli.main(["derive-report", "--spec-json", json.dumps(_spec(RATIONAL_ROOT)),
                     "--format", "json", "--out-dir", str(out_dir)])
    assert code == 10
    payload, markdown = _reports(out_dir, capsys.readouterr())
    assert "unique interior root with nonzero Jacobian" in payload["estimand"]
    assert "root" in payload["formal_unsupported_reason"].lower()
    assert payload["formal_unsupported_reason"] in markdown
    assert payload["proof_route"] == ""
