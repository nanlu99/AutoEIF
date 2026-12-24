"""Public RAW display guards, separate from statistical acceptance controls."""
from fractions import Fraction as F
from types import SimpleNamespace

import pytest
import sympy as sp
from test_raw_ring_normalisation import (
    _closed_diagnostic_coefficient,
    _forbid_diagnostic_ordering_or_evaluation,
)

from autoeif import RV, pipeline
from autoeif.density_binding import raw_binding_scope, raw_context
from autoeif.ir import candidate_hash, raw_from_json
from autoeif.spec import ProblemSpec
from autoeif.symbols import get_star, reset_registry


@pytest.fixture(autouse=True)
def clean_registry():
    reset_registry()
    yield
    reset_registry()


def _spec():
    return ProblemSpec.from_dict({"estimand": {"kind": "expression", "program": {
        "version": 1, "definitions": {}, "body": {"op": "expectation", "law": "P",
            "over": ["u"], "body": {"op": "coord", "name": "u"}}}},
        "model": {"kind": "nonparametric", "observation": ["u", "v"],
            "structured_assumptions": [{"kind": "iid"}, {"kind": "discrete", "of": "u"},
                                       {"kind": "discrete", "of": "v"}]}})


def _mock_derivation(monkeypatch, *, nested=True, compositional=False):
    """Mock ONLY derivation: conversion, reporting and verifiers remain real.

    This deliberately synthetic candidate has no available compiler dependency
    certificate; none of these unit fixtures assert statistical verification.
    """
    u, v = (RV(name, continuous=False).symbol() for name in ("u", "v"))
    coefficient = _closed_diagnostic_coefficient()
    outer = coefficient.limits[0][0]
    inner = next(iter(coefficient.function.atoms(sp.Integral))).limits[0][0]
    coefficient = coefficient.xreplace({outer: u, inner: v})
    assert not coefficient.free_symbols and coefficient.is_number is True
    raw = (sp.Add(sp.Mul(sp.Rational(-3, 2), coefficient, get_star(u), evaluate=False),
                  get_star(v), sp.Rational(2, 3), coefficient, evaluate=False)
           if nested else get_star(u) + 1)
    with raw_binding_scope():
        context = raw_context()
    contract = {"available": False, "reason": "synthetic display-unit derivation; not compiler evidence"}
    result = SimpleNamespace(raw_context=context, density_bindings={}, compiled_derivative=raw,
        conditions=(), assumptions=(), root_stages=(), target_obstruction=None,
        path_assessment=(SimpleNamespace(selected_path="compositional_dominated") if compositional else None),
        dependency_contract=lambda: dict(contract))
    monkeypatch.setattr(pipeline, "_build_and_derive", lambda *args, **kwargs: (raw, set(), set(), result))
    # The synthetic candidate is never statistically verified (see above), so the
    # output gate would withhold it and leave no display to examine. These fixtures
    # test the DISPLAY machinery only; release is tested in
    # tests/test_candidate_output_gate.py and tests/test_output_gate_retention.py.
    monkeypatch.setattr(pipeline, "_gate_reasons", lambda out, spec: [])
    # ...and the end-of-run backstop for candidates that were never established.
    monkeypatch.setattr(pipeline, "_guard_unreleased_candidate", lambda out: None)
    return raw


def _run(spec, tmp_path, **options):
    return pipeline.run(spec, artifact_dir=tmp_path, skip_formal=True, skip_continuous=True,
                        project_onto_tangent=False, statistical_naming=False, **options)


def _formatting_guards(monkeypatch):
    _forbid_diagnostic_ordering_or_evaluation(monkeypatch)
    # Add/Mul inherit AssocOp.doit rather than Expr.doit. Extend the shared
    # guards at those actual dispatch sites, retaining exact-literal allowance.
    def literal_only(original):
        def checked(expression, *args, **kwargs):
            if isinstance(expression, sp.Rational):
                return original(expression, *args, **kwargs)
            raise AssertionError("raw diagnostic formatting ordered or evaluated an expression")
        return checked
    for cls in (sp.Expr, sp.Add, sp.Mul):
        monkeypatch.setattr(cls, "doit", literal_only(cls.doit))


@pytest.mark.parametrize("mode", ["unrefolded", "partial", "compositional"])
def test_actual_raw_run_and_report_do_not_order_or_evaluate_display(monkeypatch, tmp_path, mode):
    raw = _mock_derivation(monkeypatch, compositional=mode == "compositional")
    options = ({"refold": False} if mode == "unrefolded" else
               {"partial_candidate": True} if mode == "partial" else {"derivation_path": "auto"})
    spec = _spec()
    baseline = _run(spec, tmp_path, **options)
    assert baseline.candidate_node is not None and baseline.derivative_node is not None
    assert baseline.raw_candidate_replay
    baseline_report = baseline.to_dict()
    original_latex = sp.latex
    calls = []
    def guarded_latex(expression, **kwargs):
        calls.append(kwargs)
        with monkeypatch.context() as guards:
            _formatting_guards(guards)
            return original_latex(expression, **kwargs)
    monkeypatch.setattr(pipeline.sp, "latex", guarded_latex)
    checked = _run(spec, tmp_path, **options)
    assert calls == [{"order": "none"}]
    with monkeypatch.context() as guards:
        _formatting_guards(guards)
        report = checked.to_dict()
    assert report == baseline_report
    assert report["candidate"]["sympy"] == sp.sstr(raw, order="none")
    assert checked.candidate_sha == candidate_hash(checked.candidate_node) == baseline.candidate_sha
    assert checked.derivative_sha == candidate_hash(checked.derivative_node) == baseline.derivative_sha
    assert candidate_hash(raw_from_json(checked.raw_candidate_replay)) == checked.candidate_sha
    assert checked.source_spec_sha256 == baseline.source_spec_sha256
    assert checked.contract_binding == baseline.contract_binding
    assert checked.dependency_contract == baseline.dependency_contract
    assert checked.verdict == baseline.verdict
    assert checked.formal is None and checked.proof_scope is None


def test_non_raw_run_and_report_keep_default_printer_calls(monkeypatch, tmp_path):
    raw = _mock_derivation(monkeypatch, nested=False)
    expected_latex, expected_text = sp.latex(raw), str(raw)
    original_latex = sp.latex
    calls = []
    def observed(expression, **kwargs):
        calls.append(kwargs)
        return original_latex(expression, **kwargs)
    monkeypatch.setattr(pipeline.sp, "latex", observed)
    result = _run(_spec(), tmp_path)
    assert calls == [{}]
    assert not result.raw_candidate_replay
    assert result.candidate_latex == expected_latex
    assert result.to_dict()["candidate"]["sympy"] == expected_text


def test_actual_non_raw_run_default_latex_can_fail_the_guard(monkeypatch, tmp_path):
    _mock_derivation(monkeypatch, nested=False)
    original_latex = sp.latex
    def guarded(expression, **kwargs):
        assert kwargs == {}
        with monkeypatch.context() as guards:
            _formatting_guards(guards)
            return original_latex(expression, **kwargs)
    monkeypatch.setattr(pipeline.sp, "latex", guarded)
    with pytest.raises(AssertionError, match="ordered or evaluated"):
        _run(_spec(), tmp_path)


def test_non_raw_report_default_text_can_fail_the_same_guard(monkeypatch):
    result = pipeline.PipelineResult(spec=_spec(), verdict=pipeline.Verdict.DERIVATION_FAILED,
        candidate_sympy=_closed_diagnostic_coefficient())
    _formatting_guards(monkeypatch)
    with pytest.raises(AssertionError, match="ordered or evaluated"):
        result.to_dict()


@pytest.mark.parametrize("operation", ["composite_doit", "integral_doit", "integral_evalf"])
def test_public_display_guards_still_reject_nonliteral_evaluation(monkeypatch, operation):
    coefficient = _closed_diagnostic_coefficient()
    composite = sp.Add(coefficient, sp.Symbol("held"), evaluate=False)
    assert coefficient.is_number is True and not coefficient.free_symbols
    _formatting_guards(monkeypatch)
    assert sp.Rational(3, 2).evalf(2).is_Float
    with pytest.raises(AssertionError, match="ordered or evaluated"):
        if operation == "composite_doit":
            composite.doit()
        elif operation == "integral_doit":
            coefficient.doit()
        else:
            coefficient.evalf(2)


def test_real_small_raw_public_control_retains_bindings_and_honest_verdict(tmp_path):
    # No derivation mocks/guards: the existing public mean expression remains
    # a separate real end-to-end control, not a statistical claim from fixtures.
    from autoeif.numeric import DiscreteLaw
    law = DiscreteLaw(("u", "v"), ((F(0), F(0)), (F(1), F(1))), (F(1, 4), F(3, 4)))
    result = _run(_spec(), tmp_path, refold=False, laws=[law])
    assert result.verdict == pipeline.Verdict.NUMERICALLY_VERIFIED_ONLY, result.to_dict()
    assert result.numerical.status == "PASS" and result.formal is None
    spec, replayed = pipeline.replay_raw_report(result.to_dict())
    assert spec == _spec()
    assert candidate_hash(replayed) == result.candidate_sha == result.derivative_sha
