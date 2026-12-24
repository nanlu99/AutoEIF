"""Audit timing is measurement only; shared walks must retain every offender."""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

from autoeif.formal import runner
from autoeif.formal.config import DEFAULT_CONFIG


def _build_module(tmp_path, source):
    """Compile a module directly so source lint cannot mask audit controls."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    path = tmp_path / "AutoEIFCert.lean"
    path.write_text(source, encoding="utf-8")
    env = dict(os.environ)
    env["LEAN_PATH"] = DEFAULT_CONFIG.lean_path() + os.pathsep + str(tmp_path)
    env["PATH"] = str(Path(DEFAULT_CONFIG.lean_exe).parent) + os.pathsep + env.get("PATH", "")
    result = subprocess.run(
        [str(DEFAULT_CONFIG.lean_exe), "-o", str(tmp_path / "AutoEIFCert.olean"), str(path)],
        capture_output=True, text=True, env=env, cwd=tmp_path, timeout=2400)
    assert result.returncode == 0, (result.stdout + result.stderr)[-2000:]
    return tmp_path


def test_phase_measurements_do_not_change_serialized_certificate(tmp_path):
    result = runner.LeanResult(status="VERIFIED", theorem="cert")
    before = result.to_dict()
    result.phase_seconds = runner._PhaseLog(tmp_path / "cert.lean")
    result.phase_seconds["lean_certificate_compile"] = 1.25
    result.phase_seconds.update(runner.audit_stage_seconds(
        "AUDITTIME start 1000\nREPLAY ok\nAUDITTIME replay_kernel 2250\n"
        "AUDITTIME axioms 2500\n"))
    assert result.to_dict() == before
    assert json.loads((tmp_path / "cert.lean.phases.json").read_text()) == {
        "lean_certificate_compile": 1.25,
        "audit_replay_kernel": 1.25,
        "audit_axioms": 0.25,
    }
    assert runner.audit_stage_seconds("REPLAY ok\nAXIOMS cert\n") == {}


@pytest.mark.skipif(not DEFAULT_CONFIG.available(), reason="pinned Lean required")
@pytest.mark.slow
@pytest.mark.parametrize("helper,offender", [
    ("theorem helper : True := True.intro", None),
    ("theorem helper : True := by sorry", "sorryAx"),
    ("axiom hidden : True\ntheorem helper : True := hidden", "hidden"),
])
def test_shared_walk_matches_independent_walks_including_unused_helpers(
        tmp_path, helper, offender):
    # Bypass source lint deliberately, so this tests the kernel-side audit.
    # The headline is clean and does NOT depend on either helper. The shared
    # walk must still visit them, including repeated and diamond dependencies.
    source = (
        helper + "\ntheorem left : True := helper\n"
        "theorem right : True := helper\n"
        "theorem diamond : True ∧ True := ⟨left, right⟩\n"
        "theorem cert : 1 + 1 = 2 := rfl\n#print axioms cert\n"
    )
    work = _build_module(tmp_path / "module", source)
    timings = {}
    shared = runner.audit_built_module(work, ["cert"], timings=timings)
    assert shared is not None and shared["cert"] == []
    assert {"helper", "left", "right", "diamond", "cert"} <= shared.keys()
    # Asking for ALL names makes the driver run its unchanged, independent
    # Lean CollectAxioms walk on each declaration: a separate oracle.
    independent = runner.audit_built_module(work, sorted(shared))
    assert independent is not None
    union = {a for values in shared.values() for a in values}
    assert union == {a for values in independent.values() for a in values}
    if offender:
        assert offender in union and offender not in runner.STANDARD_AXIOMS
        assert offender in independent["helper"]
        assert offender in independent["diamond"]
    else:
        assert union <= runner.STANDARD_AXIOMS
    assert "audit_axioms" in timings and "audit_replay_kernel" in timings


@pytest.mark.skipif(not DEFAULT_CONFIG.available(), reason="pinned Lean required")
@pytest.mark.slow
def test_unprinted_nonstandard_sidecar_is_rejected_by_trusted_audit(tmp_path):
    source = (
        "theorem helper : (2 : Nat) + 2 = 4 := by native_decide\n"
        "theorem aliasHelper : (2 : Nat) + 2 = 4 := helper\n"
        "theorem cert : True := True.intro\n#print axioms cert\n"
    )
    assert runner._scan_source(source) is None
    result = runner.check_artifact(source, "cert", tmp_path / "bad.lean",
                                   expected_type="True")
    assert result.status == "REJECTED", result.to_dict()
    assert "trusted audit found non-standard axioms" in result.reason
    assert set(result.axioms) - runner.STANDARD_AXIOMS
    assert result.contained


@pytest.mark.skipif(not DEFAULT_CONFIG.available(), reason="pinned Lean required")
@pytest.mark.slow
def test_sorry_sidecar_is_rejected_even_if_source_lint_misses_it(tmp_path, monkeypatch):
    source = (
        "theorem helper : True := by sorry\n"
        "theorem cert : True := True.intro\n#print axioms cert\n"
    )
    assert runner._scan_source(source) is not None
    monkeypatch.setattr(runner, "_scan_source", lambda *_args, **_kwargs: None)
    result = runner.check_artifact(source, "cert", tmp_path / "sorry.lean",
                                   expected_type="True")
    assert result.status == "REJECTED", result.to_dict()
    assert "trusted audit found non-standard axioms" in result.reason
    assert "sorryAx" in result.axioms
    assert result.contained
SPECIMENS = [
    ('pair', 'def candidate (p : Nat × Nat) : Nat × Nat := (p.2, p.1)\n'
     'theorem left (p : Nat × Nat) : candidate (candidate p) = p := by cases p; rfl\n'
     'theorem right (p : Nat × Nat) : candidate (candidate p) = p := left p\n'
     'theorem cert : ∀ p : Nat × Nat, candidate (candidate p) = p := right\n',
     '∀ p : Nat × Nat, candidate (candidate p) = p',
     'candidate = fun p : Nat × Nat => (p.2, p.1)',
     'candidate = fun p : Nat × Nat => p'),
    ('option', 'def candidate (x : Option (Nat × Bool)) : Option (Nat × Bool) := x\n'
     'theorem left (x : Option (Nat × Bool)) : candidate x = x := rfl\n'
     'theorem right (x : Option (Nat × Bool)) : candidate (candidate x) = x := left x\n'
     'theorem cert : ∀ x : Option (Nat × Bool), candidate (candidate x) = x := right\n',
     '∀ x : Option (Nat × Bool), candidate (candidate x) = x',
     'candidate = fun x : Option (Nat × Bool) => x',
     'candidate = fun _ : Option (Nat × Bool) => none'),
]

@pytest.mark.skipif(not DEFAULT_CONFIG.available(), reason="pinned Lean required")
@pytest.mark.slow
@pytest.mark.parametrize('label,body,expected,binding,wrong', SPECIMENS)
def test_structured_checker_bindings_and_isolation(tmp_path, label, body, expected, binding, wrong):
    source = body + '#print axioms cert\n'
    good = runner.check_artifact(source, 'cert', tmp_path / 'good.lean', expected_type=expected, candidate_binding=(binding,), statement_names=('candidate',))
    assert good.status == 'VERIFIED' and good.contained and good.type_checked and good.candidate_bound, good.to_dict()
    assert set(good.axioms) <= runner.STANDARD_AXIOMS
    assert 'audit_axioms' in good.phase_seconds
    saved = good.to_dict()
    good.phase_seconds['audit_axioms'] = 999
    assert good.to_dict() == saved
    bad = runner.check_artifact(source, 'cert', tmp_path / 'bad-binding.lean', expected_type=expected, candidate_binding=(wrong,), statement_names=('candidate',))
    assert bad.status in {'PROOF_FAILED', 'REJECTED'} and not bad.candidate_bound, bad.to_dict()
    assert 'BINDS-ERROR Tactic `rfl` failed' in bad.reason, bad.to_dict()
    # Same theorem/module names across calls; an unused native axiom must not
    # inherit the previous clean module's audit state.
    poisoned = source + 'theorem unreferenced : (3 : Nat) = 3 := by native_decide\n'
    bad = runner.check_artifact(poisoned, 'cert', tmp_path / 'poisoned.lean', expected_type=expected, candidate_binding=(binding,), statement_names=('candidate',))
    assert bad.status == 'REJECTED' and 'trusted audit found non-standard axioms' in bad.reason, bad.to_dict()
    assert set(bad.axioms) - runner.STANDARD_AXIOMS
