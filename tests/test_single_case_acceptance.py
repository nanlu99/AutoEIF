"""One case through `--only` must be judged by the same rules as the corpus.

`run_one` must not return an exit status from the formula-comparison severity
alone. In proof mode that would ignore the proof status and the certificate
binding, so `--only A02_mean --formal --gate` could exit 0 for a rejected,
unbound or interrupted proof that the full-corpus path (``CorpusOutcome``)
refuses. These tests drive the real ``main`` -> ``run_one`` -> acceptance path;
only the expensive derivation (``run_case``) and the Lean preflight are
replaced. Every scenario asserts its explicit exit code AND agreement with
``CorpusOutcome`` applied to the shard that was written.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
for entry in (REPO, REPO / "scripts"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

import run_literature_eif_benchmarks as script  # noqa: E402

from benchmarks.literature_eif.harness import runner as harness  # noqa: E402
from benchmarks.literature_eif.harness.status import (  # noqa: E402
    ComparisonStatus,
    EquivalenceLevel,
    FormalStatus,
    NumericalStatus,
    Severity,
)

OK, SCI, INFRA = script.EXIT_OK, script.EXIT_SCIENTIFIC, script.EXIT_INFRASTRUCTURE
BOUND = {"bound_certificate": True, "certified_eif_relative_to_compiled_derivative": True,
         "candidate_bound": True, "derivative_bound": True}
UNBOUND = {"bound_certificate": False, "certified_eif_relative_to_compiled_derivative": False,
           "candidate_bound": False, "derivative_bound": False}


def _result(case, severity, formal_status, formal=None):
    return harness.CaseResult(
        benchmark_id=case, severity=severity,
        equivalence_level=(EquivalenceLevel.A if severity is Severity.PASS_REFERENCE_MATCH
                           else EquivalenceLevel.E),
        comparison_status=ComparisonStatus.EXACT_REFERENCE_FORM,
        numerical_status=NumericalStatus.PASS, formal_status=formal_status,
        entry_surface="typed_spec", formal=dict(formal or {}))


def _run(monkeypatch, tmp_path, case, result, *, formal, gate):
    monkeypatch.setattr(harness, "run_case", lambda row, root, formal=False: result)
    monkeypatch.setattr(script, "formal_preflight",
                        lambda: (script.FORMAL_LANE_READY, {}, ""))
    shard = tmp_path / f"{case}.json"
    argv = ["run", "--only", case, "--shard-out", str(shard)]
    argv += ["--formal"] if formal else []
    argv += ["--gate"] if gate else []
    monkeypatch.setattr(sys, "argv", argv)
    code = script.main()
    assert shard.is_file(), "every measured case must leave its evidence"
    row = json.loads(shard.read_text())
    corpus = script.CorpusOutcome([case], {case: row}, formal=formal).exit_code(gate)
    assert code == corpus, "the single-case path must agree with the corpus path"
    return code, row


PASS = Severity.PASS_REFERENCE_MATCH
SCENARIOS = [
    # id, case, severity, formal status, formal evidence, (exit without gate, exit with gate)
    ("bound certificate", "A02_mean", PASS, FormalStatus.FORMALLY_VERIFIED, BOUND, (OK, OK)),
    ("unbound certificate", "A02_mean", PASS, FormalStatus.FORMALLY_VERIFIED, UNBOUND, (OK, SCI)),
    ("certificate fields missing", "A02_mean", PASS, FormalStatus.FORMALLY_VERIFIED, {}, (OK, SCI)),
    ("rejected proof", "A02_mean", PASS, FormalStatus.REFUTED, UNBOUND, (OK, SCI)),
    ("unsupported route", "A02_mean", PASS,
     FormalStatus.FORMAL_VERIFICATION_UNSUPPORTED, {}, (OK, SCI)),
    ("not attempted", "A02_mean", PASS, FormalStatus.NOT_ATTEMPTED, {}, (OK, SCI)),
    ("interrupted run", "A02_mean", PASS, FormalStatus.NOT_COMPLETED, UNBOUND, (INFRA, INFRA)),
    ("environment unavailable", "A02_mean", PASS, FormalStatus.UNAVAILABLE, UNBOUND, (INFRA, INFRA)),
    ("proof execution error", "A02_mean", PASS, FormalStatus.ERROR, UNBOUND, (INFRA, INFRA)),
    ("correct scoped refusal", "B05_optimal_rule_value_exceptional",
     Severity.PASS_CORRECT_REFUSAL, FormalStatus.FORMAL_VERIFICATION_UNSUPPORTED, {}, (OK, OK)),
    ("formula mismatch with a bound proof", "A02_mean", Severity.REFERENCE_MISMATCH,
     FormalStatus.FORMALLY_VERIFIED, BOUND, (OK, SCI)),
    ("harness error", "A02_mean", Severity.HARNESS_ERROR,
     FormalStatus.FORMALLY_VERIFIED, BOUND, (INFRA, INFRA)),
]


@pytest.mark.parametrize("gate", [False, True], ids=["no-gate", "gate"])
@pytest.mark.parametrize("name,case,severity,status,evidence,expected",
                         SCENARIOS, ids=[s[0] for s in SCENARIOS])
def test_formal_single_case_uses_the_corpus_rules(monkeypatch, tmp_path, gate, name,
                                                  case, severity, status, evidence,
                                                  expected):
    code, row = _run(monkeypatch, tmp_path, case,
                     _result(case, severity, status, evidence), formal=True, gate=gate)
    assert code == expected[gate], name
    assert row["lane"] == "formal"
    assert row["formal_status"] == status.value


ORDINARY = [
    ("pass", PASS, (OK, OK)),
    ("scientific failure", Severity.REFERENCE_MISMATCH, (OK, SCI)),
    ("false accept", Severity.CRITICAL_FALSE_ACCEPT, (OK, SCI)),
    ("harness error", Severity.HARNESS_ERROR, (INFRA, INFRA)),
]


@pytest.mark.parametrize("gate", [False, True], ids=["no-gate", "gate"])
@pytest.mark.parametrize("name,severity,expected", ORDINARY, ids=[o[0] for o in ORDINARY])
def test_ordinary_single_case_keeps_its_behaviour(monkeypatch, tmp_path, gate, name,
                                                  severity, expected):
    """Proof fields are ignored outside proof mode."""
    code, row = _run(monkeypatch, tmp_path, "A02_mean",
                     _result("A02_mean", severity, FormalStatus.NOT_ATTEMPTED),
                     formal=False, gate=gate)
    assert code == expected[gate], name
    assert code == script.single_case_exit_code(severity.value, gate)
    assert row["lane"] == "ordinary"
