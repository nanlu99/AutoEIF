"""A symbolic comparison of a submitted candidate is bounded: it refuses, it never hangs.

A WRONG two-stage incremental-propensity derivative makes the derivative-template
comparison (``retained_template_bridge.compare``, SymPy ``expand``/``cancel``/``simplify``)
expensive. The comparison runs under :mod:`autoeif.bounded_symbolic`: a deterministic size
gate and a wall-clock limit enforced on a forked worker. Past either, the binding is REFUSED
with a reason code (``TEMPLATE_COMPARISON_TIMEOUT`` / ``TEMPLATE_COMPARISON_TOO_LARGE``),
recorded on the binding, in the report (``formal_unsupported_code``) and in the refusal
record. A correct candidate binds exactly as it does without the bound.

The reproducer is ``fixtures/bounded_comparison_reproducer.json`` (the control
``D02_pi_term_t2_only``); no Lean is started.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import sympy as sp

from autoeif import bounded_symbolic as bs
from autoeif import refusal as refusals
from autoeif.formal import retained_template_bridge as bridge
from autoeif.formal.runner import LeanResult
from autoeif.ir import from_sympy
from autoeif.pipeline import Verdict, run
from autoeif.spec import ProblemSpec
from autoeif.symbols import Expectation

REPO = Path(__file__).resolve().parents[1]
REPRO = json.loads((Path(__file__).parent / "fixtures" / "bounded_comparison_reproducer.json").read_text())
ROUTE = SimpleNamespace(name="incremental_propensity_longitudinal", takes_compiled_derivative=False)


def _spec() -> ProblemSpec:
    spec = ProblemSpec.from_dict(json.loads(json.dumps(REPRO["spec"])))
    spec.validate()
    return spec


def _node(key: str):
    expr = eval(REPRO[key], {**sp.__dict__, "Expectation": Expectation})  # fixture written by the benchmark harness
    return from_sympy(expr, nuisance_names=tuple(REPRO["nuisances"]),
                      param_names=tuple(REPRO["params"]))


# ---------------------------------------------------------------------------
# the D02 reproducer
# ---------------------------------------------------------------------------
def test_the_d02_reproducer_is_refused_within_the_bound(monkeypatch):
    monkeypatch.setenv(bs.TIMEOUT_ENV, "5")
    started = time.perf_counter()
    binding = bridge.bind_retained_derivative(_spec(), ROUTE, _node("wrong"))
    elapsed = time.perf_counter() - started
    assert elapsed < 60, f"the comparison was not bounded ({elapsed:.0f} s)"
    assert binding.status == "REFUSED" and not binding.bound
    assert binding.reason_code == bridge.TEMPLATE_COMPARISON_TIMEOUT == "TEMPLATE_COMPARISON_TIMEOUT"
    assert "[TEMPLATE_COMPARISON_TIMEOUT]" in binding.reason
    record = binding.to_dict()
    assert record["reason_code"] == "TEMPLATE_COMPARISON_TIMEOUT"
    assert record["bound"] is False and record["trusted_symbolic_step"] is False


def test_a_correct_candidate_of_the_same_family_still_binds():
    binding = bridge.bind_retained_derivative(_spec(), ROUTE, _node("correct"))
    assert binding.status == "EQUAL_MOD_CONSTANT_ON_SUPPORT" and binding.bound
    assert binding.reason_code == "" and "reason_code" not in binding.to_dict()


def test_the_size_gate_is_deterministic(monkeypatch):
    monkeypatch.setattr(bs, "MAX_INPUT_OPS", 10)
    binding = bridge.bind_retained_derivative(_spec(), ROUTE, _node("correct"))
    assert binding.status == "REFUSED"
    assert binding.reason_code == bridge.TEMPLATE_COMPARISON_TOO_LARGE


def test_compare_raises_the_bound_for_direct_callers(monkeypatch):
    monkeypatch.setenv(bs.TIMEOUT_ENV, "3")
    template = bridge._renderer(bridge.TEMPLATE_RENDERERS[ROUTE.name][0])(_spec())
    with pytest.raises(bs.SymbolicBoundExceeded) as info:
        bridge.compare(_node("wrong"), template)
    assert info.value.code == "TEMPLATE_COMPARISON_TIMEOUT"


# ---------------------------------------------------------------------------
# the report and the refusal record
# ---------------------------------------------------------------------------
@pytest.fixture
def lean_stub(monkeypatch):
    def stub(source, theorem, path, **kwargs):
        return LeanResult(status="UNAVAILABLE", theorem=theorem, reason="stub: Lean not invoked")

    monkeypatch.setattr("autoeif.pipeline.check_artifact", stub)


def test_a_bounded_comparison_is_an_ordinary_refusal_verdict(monkeypatch, lean_stub, tmp_path):
    def stopped(*args, **kwargs):
        raise bs.SymbolicBoundExceeded(bridge.TEMPLATE_COMPARISON_TIMEOUT,
                                       "derivative-template comparison: stopped by the bound")

    monkeypatch.setattr(bridge, "compare", stopped)
    spec = ProblemSpec.from_dict(json.loads((REPO / "examples" / "specs" / "nonparametric_mean.json").read_text()))
    res = run(spec, artifact_dir=tmp_path)
    assert res.verdict != Verdict.FORMALLY_VERIFIED
    report = res.to_dict()
    assert report["retained_derivative_binding"]["status"] == "REFUSED"
    assert report["retained_derivative_binding"]["reason_code"] == "TEMPLATE_COMPARISON_TIMEOUT"
    assert report["formal_unsupported_code"] == "TEMPLATE_COMPARISON_TIMEOUT"
    record = refusals.from_result(res)
    assert record is not None and record["module"] == "M4"
    assert record["reason_code"] == "TEMPLATE_COMPARISON_TIMEOUT"


def test_the_refusal_record_prefers_the_bound_code_over_a_lean_failure():
    report = {"verdict": "FORMAL_PROOF_FAILED", "formal_verification": {"status": "PROOF_FAILED", "reason": "x"},
              "retained_derivative_binding": {"status": "REFUSED", "reason": "stopped",
                                              "reason_code": "TEMPLATE_COMPARISON_TIMEOUT"}}
    assert refusals.from_report(report)["reason_code"] == "TEMPLATE_COMPARISON_TIMEOUT"
    del report["retained_derivative_binding"]["reason_code"]
    assert refusals.from_report(report)["reason_code"] == "LEAN_PROOF_FAILED"


# ---------------------------------------------------------------------------
# the mechanism
# ---------------------------------------------------------------------------
def _sleepy():
    time.sleep(60)


def test_run_bounded_returns_the_result_unchanged():
    x = sp.Symbol("x")
    out = bs.run_bounded(lambda: sp.cancel((x**2 - 1) / (x - 1)), size=3, what="t",
                         timeout_code="T", size_code="S")
    assert out == x + 1


def test_run_bounded_kills_a_runaway_step():
    started = time.perf_counter()
    with pytest.raises(bs.SymbolicBoundExceeded) as info:
        bs.run_bounded(_sleepy, size=1, what="t", timeout_code="T_TIMEOUT", size_code="S", seconds=0.5)
    assert time.perf_counter() - started < 20
    assert info.value.code == "T_TIMEOUT"


def test_run_bounded_reports_an_error_in_the_step():
    def boom():
        raise NotImplementedError("outside the fragment")

    with pytest.raises(bs.SymbolicWorkerError, match="NotImplementedError: outside the fragment"):
        bs.run_bounded(boom, size=1, what="t", timeout_code="T", size_code="S")


def test_run_bounded_without_fork_uses_a_thread(monkeypatch):
    def no_fork(method=None):
        raise ValueError("cannot find context for 'fork'")

    monkeypatch.setattr(bs.multiprocessing, "get_context", no_fork)
    assert bs.run_bounded(lambda: 7, size=1, what="t", timeout_code="T", size_code="S") == 7
    with pytest.raises(bs.SymbolicBoundExceeded):
        bs.run_bounded(_sleepy, size=1, what="t", timeout_code="T", size_code="S", seconds=0.3)


def test_the_timeout_environment_override_is_validated(monkeypatch):
    monkeypatch.setenv(bs.TIMEOUT_ENV, "nonsense")
    assert bs.timeout_seconds() == bs.TIMEOUT_SECONDS
    monkeypatch.setenv(bs.TIMEOUT_ENV, "-3")
    assert bs.timeout_seconds() == bs.TIMEOUT_SECONDS
    monkeypatch.setenv(bs.TIMEOUT_ENV, "2.5")
    assert bs.timeout_seconds() == 2.5
