"""Opt-in trace bookkeeping must not evaluate closed statistical integrals.

These are identity/encoding controls, not proofs of a statistical derivative.
With the default (structural_order=None) a fingerprint is the srepr digest; canonical candidate IR is a separate hash.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import subprocess
import sys
from fractions import Fraction as F
from pathlib import Path
from types import SimpleNamespace

import pytest
import sympy as sp
from test_raw_ring_normalisation import (
    _closed_diagnostic_coefficient,
    _forbid_diagnostic_ordering_or_evaluation,
)

from autoeif import pipeline
from autoeif.numeric import DiscreteLaw
from autoeif.result import (
    STRUCTURAL_STAGE_ENCODING,
    EIFResult,
    _canonical_srepr,
    _fingerprint,
)
from autoeif.spec import ProblemSpec
from autoeif.target import Node, TargetProgram


def _expression():
    coefficient = _closed_diagnostic_coefficient()
    return sp.Add(coefficient, sp.Mul(sp.Rational(-3, 2), coefficient, evaluate=False),
                  sp.Rational(2, 3), evaluate=False)


def test_opted_stage_printer_never_orders_or_evaluates_integrals(monkeypatch):
    expression = _expression()
    expected = _fingerprint(expression, structural_order="none")
    with monkeypatch.context() as guards:
        _forbid_diagnostic_ordering_or_evaluation(guards)
        assert _fingerprint(expression, structural_order="none") == expected
        assert len(expected) == 64
        # The guard rejects the ordered default printer.
        with pytest.raises(AssertionError, match="ordered or evaluated"):
            _canonical_srepr(expression)


def test_default_digest_is_the_srepr_digest_with_normalized_dummies():
    def srepr_digest(expression):
        dummies = tuple(dict.fromkeys(node for node in sp.preorder_traversal(expression)
                                      if isinstance(node, sp.Dummy)))
        normalized = expression.xreplace({
            dummy: sp.Symbol(f"_bound{i}_{dummy.name}", **dummy.assumptions0)
            for i, dummy in enumerate(dummies)})
        return hashlib.sha256(sp.srepr(normalized).encode()).hexdigest()

    for _ in range(2):
        dummy = sp.Dummy("u", real=True)
        expression = sp.Integral(dummy**2, (dummy, 0, 1)) + sp.Symbol("q")
        assert _fingerprint(expression) == srepr_digest(expression)
        assert _fingerprint(expression, structural_order="none") != srepr_digest(expression)


def test_typed_source_bypasses_discarded_dsl_display_and_binds_encoding(monkeypatch):
    class DoNotPrint:
        def __str__(self):
            raise AssertionError("discarded DSL target was printed")

    expression = _expression()
    result = EIFResult(expression, SimpleNamespace(expr=DoNotPrint()), [],
                       lowered=expression, derivative=expression,
                       target_program=TargetProgram(1, (), Node("const", value=F(1))))
    with monkeypatch.context() as guards:
        _forbid_diagnostic_ordering_or_evaluation(guards)
        contract = result.dependency_contract(structural_order="none")
    assert "identity_error" not in contract
    assert contract["target"]["kind"] == "TargetProgram"
    assert contract["stage_fingerprint_encoding"] == STRUCTURAL_STAGE_ENCODING
    expected = contract.pop("contract_sha256")
    assert expected == hashlib.sha256(json.dumps(contract, sort_keys=True,
                                                default=str).encode()).hexdigest()
    contract["stage_fingerprint_encoding"] += "/changed"
    assert expected != hashlib.sha256(json.dumps(contract, sort_keys=True,
                                                default=str).encode()).hexdigest()


@pytest.mark.parametrize("order", ["lex", "", True, 0])
def test_unrecognized_stage_encoding_is_not_silently_accepted(order):
    with pytest.raises(ValueError, match="structural_order"):
        _fingerprint(sp.Symbol("x"), structural_order=order)


def _spec():
    return ProblemSpec.from_dict({"estimand": {"kind": "expression", "program": {
        "version": 1, "definitions": {}, "body": {"op": "expectation", "law": "P",
            "over": ["u"], "body": {"op": "coord", "name": "u"}}}},
        "model": {"kind": "nonparametric", "observation": ["u"],
                  "structured_assumptions": [{"kind": "discrete", "of": "u"}]}})


def test_opt_in_preserves_source_candidate_and_replay_but_versions_contract(tmp_path):
    law = DiscreteLaw(("u",), ((F(0),), (F(2),), (F(5),)),
                      (F(1, 6), F(1, 3), F(1, 2)), "nonuniform")
    options = dict(laws=(law,), refold=False, skip_formal=True, skip_continuous=True)
    default = pipeline.run(_spec(), artifact_dir=tmp_path / "default", **options)
    structural = pipeline.run(_spec(), artifact_dir=tmp_path / "structural",
                              structural_fingerprints=True, **options)
    assert default.verdict == structural.verdict == pipeline.Verdict.NUMERICALLY_VERIFIED_ONLY
    assert default.candidate_sha == structural.candidate_sha
    assert default.derivative_sha == structural.derivative_sha
    assert default.source_spec_sha256 == structural.source_spec_sha256
    assert default.dependency_contract["target"] == structural.dependency_contract["target"]
    assert "stage_fingerprint_encoding" not in default.dependency_contract
    assert default.dependency_contract["contract_sha256"] != structural.dependency_contract["contract_sha256"]
    assert pipeline.replay_raw_report(structural.to_dict())[1] == structural.candidate_node
    tampered = copy.deepcopy(structural.to_dict())
    contract = tampered["dependency_contract"]
    contract["stage_fingerprint_encoding"] = "unrecognized-format"
    contract["contract_sha256"] = hashlib.sha256(json.dumps(
        {key: value for key, value in contract.items() if key != "contract_sha256"},
        sort_keys=True, default=str).encode()).hexdigest()
    tampered["contract_binding"]["contract_sha256"] = contract["contract_sha256"]
    with pytest.raises(ValueError, match="fingerprint encoding"):
        pipeline.replay_raw_report(tampered)


def test_structural_stage_identity_is_stable_in_fresh_processes():
    source = Path(__file__).resolve().parents[1] / "src"
    script = """
import json
import sympy as sp
from autoeif.result import _fingerprint
u = sp.Dummy('u', real=True)
v = sp.Dummy('v', real=True)
expression = sp.Integral(sp.Function('f')(u,v), (u,0,1), (v,0,2)) + sp.Symbol('q')
print(json.dumps(_fingerprint(expression, structural_order='none')))
"""
    values = []
    for seed in ("0", "871"):
        env = dict(os.environ, PYTHONHASHSEED=seed, PYTHONPATH=str(source))
        result = subprocess.run([sys.executable, "-c", script], env=env,
                                capture_output=True, text=True, timeout=60)
        assert result.returncode == 0, result.stderr
        values.append(json.loads(result.stdout))
    assert values[0] == values[1] and len(values[0]) == 64
