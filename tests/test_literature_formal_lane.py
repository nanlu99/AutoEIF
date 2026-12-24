"""The benchmark runner's formal mode runs Lean and records what happened.

These tests pin the wiring without needing Lean:

* the flag reaches the typed derivation (``skip_formal=False``) and every
  spawned worker;
* each Lean outcome keeps its own status -- certified, rejected, interrupted,
  environment missing, unsupported -- and none of the failures reads as a pass;
* formal rows live apart from ordinary rows, and the corpus accounting refuses
  an ordinary row, an interrupted run, or a crashed worker in a formal run.

The real end-to-end certificate is in ``test_formal_lane_fails_closed.py``,
gated on the pinned environment like every other Lean-backed test.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[1]
for entry in (REPO, REPO / "scripts"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

import run_literature_eif_benchmarks as script  # noqa: E402

from autoeif.pipeline import Verdict  # noqa: E402
from benchmarks.literature_eif.harness import runner as harness  # noqa: E402
from benchmarks.literature_eif.harness.case import CaseDefinition  # noqa: E402
from benchmarks.literature_eif.harness.status import (  # noqa: E402
    EntrySurface,
    FormalStatus,
)


class FakeLean:
    def __init__(self, status, reason="", candidate_bound=True, derivative_bound=True):
        self.status = status
        self.reason = reason
        self.candidate_bound = candidate_bound
        self.derivative_bound = derivative_bound

    def to_dict(self):
        return {"status": self.status, "reason": self.reason,
                "candidate_bound": self.candidate_bound,
                "derivative_bound": self.derivative_bound}


class FakeScope:
    def __init__(self, certified):
        self.certified_eif_relative_to_compiled_derivative = certified

    def to_dict(self):
        return {"certified_eif_relative_to_compiled_derivative":
                self.certified_eif_relative_to_compiled_derivative}


RETAINED_BOUND = {"status": "EQUAL", "bound": True}


def pipeline(verdict, route="representer_full_tangent", lean=None, scope=None,
             unsupported="", not_completed="", retained=RETAINED_BOUND):
    return SimpleNamespace(
        verdict=verdict, route=route, route_unsupported_reason=unsupported,
        formal_not_completed_reason=not_completed, candidate_sha="abc123",
        formal=lean, proof_scope=scope, retained_derivative_binding=retained)


def classify(pres, surface=EntrySurface.TYPED_SPEC, requested=True):
    return harness.formal_layer({"pipeline_result": pres}, surface, requested)


# ------------------------------------------------------------ classification

def test_an_ordinary_run_records_nothing():
    assert classify(pipeline(Verdict.FORMALLY_VERIFIED), requested=False) == (
        FormalStatus.NOT_ATTEMPTED, {})


@pytest.mark.parametrize("surface", [EntrySurface.DSL, EntrySurface.MDP,
                                     EntrySurface.NONE])
def test_surfaces_without_a_route_are_unsupported_with_a_reason(surface):
    status, evidence = harness.formal_layer({}, surface, True)
    assert status is FormalStatus.FORMAL_VERIFICATION_UNSUPPORTED
    assert surface.value in evidence["reason"]


def test_a_typed_case_with_no_route_says_why():
    status, evidence = classify(pipeline(
        Verdict.NUMERICALLY_VERIFIED_ONLY, route="",
        unsupported="no proof route for estimand kind 'quantile'"))
    assert status is FormalStatus.FORMAL_VERIFICATION_UNSUPPORTED
    assert "quantile" in evidence["reason"]


def test_a_certified_bound_run_is_formally_verified_with_its_bindings():
    status, evidence = classify(pipeline(
        Verdict.FORMALLY_VERIFIED, lean=FakeLean("VERIFIED"), scope=FakeScope(True)))
    assert status is FormalStatus.FORMALLY_VERIFIED
    assert evidence["certified_eif_relative_to_compiled_derivative"] is True
    assert evidence["candidate_bound"] is True
    assert evidence["derivative_bound"] is True
    assert evidence["bound_certificate"] is True
    assert evidence["candidate_sha"] == "abc123"


@pytest.mark.parametrize("lean,scope", [
    (FakeLean("VERIFIED", candidate_bound=False), FakeScope(True)),
    (FakeLean("VERIFIED", derivative_bound=False), FakeScope(True)),
    (FakeLean("VERIFIED"), FakeScope(False)),
])
def test_a_kernel_pass_without_bindings_is_not_a_bound_certificate(lean, scope):
    status, evidence = classify(pipeline(Verdict.FORMALLY_VERIFIED, lean=lean, scope=scope))
    assert status is FormalStatus.FORMALLY_VERIFIED  # the public verdict, recorded as is
    assert evidence["bound_certificate"] is False


@pytest.mark.parametrize("retained", [
    {"status": "REFUSED", "bound": False}, {}, None])
def test_a_kernel_pass_without_the_retained_derivative_is_not_a_bound_certificate(retained):
    # The route's own flags can all be true while its hRepr is an estimand
    # template that was never tied to the derivative AutoEIF compiled.
    status, evidence = classify(pipeline(
        Verdict.FORMALLY_VERIFIED, lean=FakeLean("VERIFIED"), scope=FakeScope(True),
        retained=retained))
    assert status is FormalStatus.FORMALLY_VERIFIED
    assert evidence["candidate_bound"] and evidence["derivative_bound"]
    assert evidence["retained_derivative_bound"] is False
    assert evidence["bound_certificate"] is False


def test_the_pipelines_own_numerical_verdicts_are_recorded():
    pres = pipeline(Verdict.FORMALLY_VERIFIED, lean=FakeLean("VERIFIED"), scope=FakeScope(True))
    pres.numerical = SimpleNamespace(status="UNSUPPORTED")
    pres.numerical_continuous = SimpleNamespace(status="PASS")
    _, evidence = classify(pres)
    assert evidence["pipeline_numerical"] == {"finite": "UNSUPPORTED", "continuous": "PASS"}


def test_a_kernel_rejection_is_refuted():
    status, _ = classify(pipeline(
        Verdict.FORMAL_PROOF_FAILED, lean=FakeLean("PROOF_FAILED", "Lean reported errors")))
    assert status is FormalStatus.REFUTED


def test_a_kernel_rejection_of_an_established_inefficient_candidate_is_refuted():
    # The pipeline already says the unprojected candidate is not efficient
    # for the factorized model, and the kernel rejects it too. Agreement, not an
    # infrastructure error that would invalidate the whole formal corpus run.
    status, evidence = classify(pipeline(
        Verdict.CANDIDATE_NOT_EFFICIENT_FOR_MODEL,
        route="retained_chain_projection_geometry",
        lean=FakeLean("PROOF_FAILED", "Lean reported errors")))
    assert status is FormalStatus.REFUTED
    assert "agreeing with the established objection" in evidence["reason"]
    assert evidence["bound_certificate"] is False


def test_a_kernel_pass_on_an_established_inefficient_candidate_is_an_error():
    status, evidence = classify(pipeline(
        Verdict.CANDIDATE_NOT_EFFICIENT_FOR_MODEL,
        route="retained_chain_projection_geometry",
        lean=FakeLean("VERIFIED"), scope=FakeScope(True)))
    assert status is FormalStatus.ERROR
    assert Verdict.CANDIDATE_NOT_EFFICIENT_FOR_MODEL in evidence["reason"]


def test_an_interrupted_run_is_not_completed_not_refuted():
    status, evidence = classify(pipeline(
        Verdict.FORMAL_VERIFICATION_NOT_COMPLETED,
        lean=FakeLean("UNAVAILABLE", "compile timed out"),
        not_completed="compile_timeout"))
    assert status is FormalStatus.NOT_COMPLETED
    assert evidence["not_completed_reason"] == "compile_timeout"


def test_a_missing_dependency_is_unavailable_not_a_numerical_pass():
    status, _ = classify(pipeline(
        Verdict.NUMERICALLY_VERIFIED_ONLY,
        lean=FakeLean("UNAVAILABLE", "module StatLean.X not found")))
    assert status is FormalStatus.UNAVAILABLE


def test_a_kernel_pass_with_a_contrary_public_verdict_is_never_a_pass():
    status, evidence = classify(pipeline(
        Verdict.INCONSISTENT_VERIFICATION_RESULTS, lean=FakeLean("VERIFIED"),
        scope=FakeScope(True)))
    assert status is FormalStatus.ERROR
    assert Verdict.INCONSISTENT_VERIFICATION_RESULTS in evidence["reason"]


def test_a_failed_derivation_did_not_attempt_lean():
    status, _ = classify(pipeline(Verdict.DERIVATION_FAILED, route=""))
    assert status is FormalStatus.NOT_ATTEMPTED


# ------------------------------------------------------ the flag reaches Lean

@pytest.mark.parametrize("formal,expected_skip", [(False, True), (True, False)])
def test_formal_mode_reaches_the_typed_derivation(monkeypatch, formal, expected_skip):
    seen = {}

    def fake_typed(case_def, repo_root, skip_formal=True):
        seen["skip_formal"] = skip_formal
        return {}

    monkeypatch.setattr(harness, "_derive_typed_spec", fake_typed)
    case_def = CaseDefinition(benchmark_id="X", surface=EntrySurface.TYPED_SPEC,
                              spec_path="unused.json")
    harness._derive(case_def, REPO, formal=formal)
    assert seen == {"skip_formal": expected_skip}


# ------------------------------------------- workers: flag, outputs, crashes

def _fake_subprocess(on_case):
    """A stand-in for the module's `subprocess`, intercepting only workers."""
    calls = []

    def run(cmd, **kwargs):
        if "--only" in cmd:
            calls.append(list(cmd))
            return on_case(cmd)
        raise OSError("no other subprocess in this test")

    return SimpleNamespace(run=run, TimeoutExpired=subprocess.TimeoutExpired,
                           SubprocessError=subprocess.SubprocessError), calls


def test_a_formal_worker_gets_the_flag_and_its_own_directory(monkeypatch, tmp_path):
    def finish(cmd):
        out = Path(cmd[cmd.index("--shard-out") + 1])
        out.write_text(json.dumps({"benchmark_id": "A02_mean", "lane": "formal"}))
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    fake, calls = _fake_subprocess(finish)
    monkeypatch.setattr(script, "subprocess", fake)
    assert script.spawn("A02_mean", 5, tmp_path, formal=True)["ok"]
    assert "--formal" in calls[0]
    assert calls[0][calls[0].index("--shard-out") + 1] == str(tmp_path / "A02_mean.json")


def test_a_timed_out_worker_leaves_an_error_row_not_a_gap(monkeypatch, tmp_path):
    def hang(cmd):
        raise subprocess.TimeoutExpired(cmd, 5)

    fake, _ = _fake_subprocess(hang)
    monkeypatch.setattr(script, "subprocess", fake)
    assert not script.spawn("A02_mean", 5, tmp_path, formal=True)["ok"]
    row = json.loads((tmp_path / "A02_mean.json").read_text())
    assert row["severity"] == "HARNESS_ERROR"
    assert row["lane"] == "formal"
    assert "TIMEOUT" in row["error"]


def test_a_stale_row_is_replaced_when_the_worker_crashes(monkeypatch, tmp_path):
    stale = tmp_path / "A02_mean.json"
    stale.write_text(json.dumps({"benchmark_id": "A02_mean",
                                 "severity": "PASS_REFERENCE_MATCH"}))
    os.utime(stale, (1, 1))  # written long before this spawn began

    fake, _ = _fake_subprocess(
        lambda cmd: SimpleNamespace(returncode=1, stdout="", stderr="boom"))
    monkeypatch.setattr(script, "subprocess", fake)
    assert not script.spawn("A02_mean", 5, tmp_path)["ok"]
    row = json.loads(stale.read_text())
    assert row["severity"] == "HARNESS_ERROR"
    assert "boom" in row["error"]


def test_formal_and_ordinary_rows_default_to_different_directories():
    assert script.default_shard_dir(True) != script.default_shard_dir(False)


# ------------------------------------------------------- formal accounting

def _row(**kw):
    row = {"severity": "PASS_REFERENCE_MATCH", "run_id": "r1", "lane": "formal",
           "expected_behavior": "DERIVE_AND_MATCH",
           "formal_status": "FORMALLY_VERIFIED",
           "formal": {"bound_certificate": True}}
    row.update(kw)
    return row


def test_all_certified_positives_pass_the_formal_gate():
    out = script.CorpusOutcome(["A", "B"], {
        "A": _row(),
        "B": _row(expected_behavior="REFUSE_OUTSIDE_MODEL_COVERAGE",
                  severity="PASS_CORRECT_REFUSAL",
                  formal_status="FORMAL_VERIFICATION_UNSUPPORTED")}, formal=True)
    assert out.exit_code(gate=True) == script.EXIT_OK


def test_an_ordinary_row_in_a_formal_run_is_infrastructure():
    out = script.CorpusOutcome(["A"], {"A": _row(lane="ordinary",
                                                 formal_status="NOT_ATTEMPTED")},
                               formal=True)
    assert out.wrong_lane == ["A"]
    assert out.exit_code(gate=False) == script.EXIT_INFRASTRUCTURE


@pytest.mark.parametrize("status", ["UNAVAILABLE", "NOT_COMPLETED", "ERROR"])
def test_lean_not_performed_is_infrastructure_in_both_modes(status):
    out = script.CorpusOutcome(["A"], {"A": _row(formal_status=status)}, formal=True)
    assert out.formal_infrastructure == ["A"]
    assert out.exit_code(gate=False) == script.EXIT_INFRASTRUCTURE


@pytest.mark.parametrize("status", ["REFUTED", "FORMAL_VERIFICATION_UNSUPPORTED"])
def test_an_uncertified_positive_gates_only_under_gate(status):
    out = script.CorpusOutcome(["A"], {"A": _row(formal_status=status)}, formal=True)
    assert out.formal_uncertified == ["A"]
    assert out.exit_code(gate=False) == script.EXIT_OK
    assert out.exit_code(gate=True) == script.EXIT_SCIENTIFIC
    assert "without a certificate" in out.report(gate=True)


def test_ordinary_accounting_ignores_formal_fields():
    out = script.CorpusOutcome(["A"], {"A": _row(lane="ordinary",
                                                 formal_status="NOT_ATTEMPTED")})
    assert out.exit_code(gate=True) == script.EXIT_OK


def test_an_unbound_kernel_pass_does_not_satisfy_the_formal_gate():
    """Measured shape: the MAR/ATE routes report FORMALLY_VERIFIED without the
    candidate and derivative bindings. The corpus gate must not count it."""
    out = script.CorpusOutcome(["A"], {"A": _row(formal={"bound_certificate": False})},
                               formal=True)
    assert out.formal_uncertified == ["A"]
    assert out.exit_code(gate=True) == script.EXIT_SCIENTIFIC


def _lane_rows(tmp_path, lane):
    d = tmp_path / lane
    d.mkdir()
    for cid in ("A", "B"):
        (d / f"{cid}.json").write_text(json.dumps(_row(lane=lane)))
    return d


class _Man:
    rows = [SimpleNamespace(benchmark_id="A"), SimpleNamespace(benchmark_id="B")]


@pytest.mark.parametrize("rows_lane,formal", [("ordinary", True), ("formal", False)])
def test_a_merge_refuses_rows_from_the_other_mode_before_writing(monkeypatch, tmp_path,
                                                                 rows_lane, formal):
    shard_dir = _lane_rows(tmp_path, rows_lane)
    monkeypatch.setattr(script, "load_manifest", lambda: _Man())
    monkeypatch.setattr(script, "RESULTS_DIR", tmp_path / "out")
    monkeypatch.setattr(script._provenance, "identity_problems", lambda *a, **k: [])
    with pytest.raises(SystemExit, match="not measured in the"):
        script.merge(shard_dir=shard_dir, formal=formal)
    assert not (tmp_path / "out").exists()


def test_merging_finished_formal_rows_needs_no_compiler(monkeypatch, tmp_path):
    """Accounting runs anywhere; only measuring requires the pinned Lean inputs."""
    calls = []
    monkeypatch.setattr(script, "formal_preflight",
                        lambda: calls.append(1) or (script.FORMAL_LANE_UNAVAILABLE, {}, "x"))
    monkeypatch.setattr(script, "merge", lambda **k: tmp_path)
    monkeypatch.setattr(script, "corpus_outcome",
                        lambda *a, **k: script.CorpusOutcome([], {}, formal=True))
    monkeypatch.setattr(sys, "argv", ["run", "--formal", "--merge",
                                      "--shard-dir", str(tmp_path)])
    assert script.main() == script.EXIT_OK
    assert calls == []


# ------------------------------------------------- template-defined interpretation

def _real_scope(binding):
    from autoeif.formal.scope import ProofScope

    return ProofScope(
        candidate_representation="PROVED", tangent_connection="PROVED",
        candidate_membership="PROVED", axiom_audit="PASS", lean_typechecked=True,
        retained_derivative_binding=binding)


TEMPLATE_RETAINED = {"status": "ESTIMAND_TEMPLATE_BY_DESIGN", "bound": False,
                     "template_contract": "tamper-checked"}


def test_a_template_run_is_a_template_certificate_never_a_bound_one():
    status, evidence = classify(pipeline(
        Verdict.FORMALLY_VERIFIED, route="cox_score_operator", lean=FakeLean("VERIFIED"),
        scope=_real_scope("ESTIMAND_TEMPLATE_BY_DESIGN"), retained=TEMPLATE_RETAINED))
    assert status is FormalStatus.FORMALLY_VERIFIED
    assert evidence["certified_eif_relative_to_compiled_derivative"] is False
    assert evidence["bound_certificate"] is False
    assert evidence["certified_eif_relative_to_estimand_template"] is True
    assert evidence["certification_basis"] == "ESTIMAND_TEMPLATE"
    assert evidence["template_certificate"] is True


@pytest.mark.parametrize("lean", [FakeLean("VERIFIED", candidate_bound=False),
                                  FakeLean("VERIFIED", derivative_bound=False)])
def test_a_template_run_without_kernel_bindings_is_no_certificate(lean):
    _, evidence = classify(pipeline(
        Verdict.FORMALLY_VERIFIED, route="cox_score_operator", lean=lean,
        scope=_real_scope("ESTIMAND_TEMPLATE_BY_DESIGN"), retained=TEMPLATE_RETAINED))
    assert evidence["template_certificate"] is False
    assert evidence["bound_certificate"] is False


@pytest.mark.parametrize("binding", ["NOT_RECORDED", "REFUSED"])
def test_an_unbound_scope_is_neither_certificate(binding):
    _, evidence = classify(pipeline(
        Verdict.FORMALLY_VERIFIED, lean=FakeLean("VERIFIED"), scope=_real_scope(binding),
        retained={"status": binding, "bound": False}))
    assert evidence["bound_certificate"] is False
    assert evidence["template_certificate"] is False
    assert evidence["certification_basis"] == "NONE"


def test_a_scope_object_without_the_template_property_certifies_nothing():
    # FakeScope has no template property: fail-closed defaults.
    _, evidence = classify(pipeline(
        Verdict.FORMALLY_VERIFIED, lean=FakeLean("VERIFIED"), scope=FakeScope(True)))
    assert evidence["certified_eif_relative_to_estimand_template"] is False
    assert evidence["certification_basis"] == "NONE"
    assert evidence["template_certificate"] is False


def test_the_corpus_counts_compiled_and_template_certificates_separately():
    out = script.CorpusOutcome(["A", "B", "C"], {
        "A": _row(),
        "B": _row(formal={"bound_certificate": False, "template_certificate": True}),
        "C": _row(formal={"bound_certificate": False, "template_certificate": False}),
    }, formal=True)
    assert out.formal_compiled_bound == ["A"]
    assert out.formal_template_certified == ["B"]
    assert out.formal_uncertified == ["C"]
    assert out.exit_code(gate=True) == script.EXIT_SCIENTIFIC
    report = out.report(gate=True)
    assert "compiled-derivative-bound certificates: 1" in report
    assert "template-defined certificates       : 1 (B)" in report
