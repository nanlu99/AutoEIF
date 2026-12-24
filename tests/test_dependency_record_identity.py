"""The dependency record names what was differentiated and fingerprints each stage.

The record identifies the target, carries input/record hashes and links to the
raw derivative and the candidate, as a lightweight trace of the real
invocation. Version 2 of ``EIFResult.dependency_contract`` carries that,
read from the objects the derivation actually built:

* the estimand (target) and its fingerprint;
* the lowered integral form, the sifted derivative BEFORE refolding, and the
  returned expression, as an ordered trace of fingerprints;
* the integration variables and free symbols of the lowered form, and any
  held arguments;
* a fingerprint of the whole record.

The typed pipeline adds a separate binding from that record to the canonical
candidate the verifiers and Lean actually checked, and refuses to attempt a
certificate when no record exists. Existing controls already pin that the
record is not inferred from the candidate (``test_contract_integrity.py``);
these tests do not repeat them.
"""
from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

from autoeif import RV, E, Estimand, derive, pipeline
from autoeif.result import EIFResult
from autoeif.spec import ProblemSpec

STAGES = ["lowered_input", "sifted_derivative_before_refold", "returned_expression"]


def _dsl(power=1):
    Y = RV("Y", continuous=True)
    return derive(Estimand(E(Y.symbol() ** power))).dependency_contract()


def _typed(spec, **kw):
    with tempfile.TemporaryDirectory() as d:
        return pipeline.run(ProblemSpec.from_dict(spec), artifact_dir=Path(d), **kw)


MEAN = {"estimand": {"kind": "mean", "of": "Y"},
        "model": {"kind": "nonparametric", "observation": ["Y"]}}
VARIANCE = {"estimand": {"kind": "variance", "of": "Y"},
            "model": {"kind": "nonparametric", "observation": ["Y"]}}


def test_the_record_names_its_target_and_traces_three_stages():
    c = _dsl()
    assert c["schema"] == EIFResult.CONTRACT_SCHEMA == 2
    assert c["target"]["kind"] == "Estimand"
    assert len(c["target"]["sha256"]) == 64
    assert [s["stage"] for s in c["trace"]] == STAGES
    assert all(len(s["sha256"]) == 64 for s in c["trace"])
    assert len(c["contract_sha256"]) == 64


def test_the_lowered_form_reports_what_was_integrated():
    c = _dsl()
    assert c["integration_variables"], c
    assert c["held_arguments"] == []


def test_fingerprints_do_not_depend_on_dummy_counters():
    """Lowering creates fresh dummy variables each time; two derivations of the
    same target must still fingerprint identically, or no baseline could be
    compared with a later commit."""
    assert _dsl() == _dsl()


def test_every_stage_distinguishes_different_targets():
    a, b = _dsl(1), _dsl(2)
    assert a["target"]["sha256"] != b["target"]["sha256"]
    for sa, sb in zip(a["trace"], b["trace"]):
        assert sa["sha256"] != sb["sha256"], sa["stage"]
    assert a["contract_sha256"] != b["contract_sha256"]


def test_the_record_fingerprint_covers_its_content():
    """Altering any recorded field and re-hashing must change the fingerprint;
    the stored value must equal a recomputation."""
    import hashlib
    import json

    c = _dsl()
    stored = c.pop("contract_sha256")
    def h(rec):
        return hashlib.sha256(json.dumps(rec, sort_keys=True, default=str)
                              .encode("utf-8")).hexdigest()
    assert h(c) == stored
    c["integration_variables"] = c["integration_variables"] + ["Z"]
    assert h(c) != stored


def test_a_route_without_the_ordinary_sequence_says_so():
    """No raw derivative is invented for routes that do not produce one."""
    import sympy as sp

    empty = EIFResult(raw=sp.Symbol("x"), estimand=None, nuisances=[])
    stage = empty.dependency_contract()["trace"][1]
    assert stage["sha256"] is None
    assert "reason" in stage


# ---------------------------------------------- typed pipeline: binding

def test_the_typed_pipeline_binds_the_checked_candidate_to_the_record():
    out = _typed(MEAN, skip_formal=True)
    binding = out.contract_binding
    assert binding["contract_sha256"] == out.dependency_contract["contract_sha256"]
    assert binding["candidate_ir_sha256"] == out.candidate_sha
    assert binding["derived_candidate_ir_sha256"] == out.candidate_sha
    assert binding["returned_expression_sha256"] == \
        out.dependency_contract["trace"][-1]["sha256"]
    assert binding["candidate_is_derived"] is True
    assert out.to_dict()["contract_binding"] == binding


def test_an_injected_candidate_is_visible_in_the_binding_not_the_record():
    derived = _typed(MEAN, skip_formal=True)
    other = _typed(VARIANCE, skip_formal=True)
    injected = _typed(MEAN, skip_formal=True, candidate_override=other.candidate_node)
    assert injected.dependency_contract == derived.dependency_contract
    assert injected.contract_binding["candidate_is_derived"] is False
    assert injected.contract_binding["candidate_ir_sha256"] == other.candidate_sha
    assert injected.contract_binding["derived_candidate_ir_sha256"] == \
        derived.candidate_sha


def test_no_certificate_is_attempted_without_a_dependency_record(monkeypatch):
    """Fail closed: a derivation with no record of what varied with P does not
    reach Lean, whatever route would otherwise apply."""
    monkeypatch.setattr(
        EIFResult, "dependency_contract",
        lambda self: {"available": False, "reason": "test: no record"})
    out = _typed(MEAN, skip_formal=False)
    assert out.route == ""
    assert out.formal is None
    assert "no dependency record" in out.route_unsupported_reason
    assert "test: no record" in out.route_unsupported_reason
    assert out.verdict != pipeline.Verdict.FORMALLY_VERIFIED


@pytest.mark.parametrize("spec", [MEAN, VARIANCE])
def test_typed_and_dsl_surfaces_report_the_same_record_shape(spec):
    """Both public surfaces expose the same versioned fields."""
    typed = _typed(spec, skip_formal=True).dependency_contract
    assert set(typed) == set(_dsl())
    assert typed["schema"] == EIFResult.CONTRACT_SCHEMA


_CROSS_PROCESS = r"""
import json
import sympy as sp
from autoeif import RV, E, Estimand, Nuisance, Prob, derive
Y = RV("Y", continuous=True); R = RV("R", continuous=False); Z = RV("Z", continuous=True)
mean = derive(Estimand(E(Y))).dependency_contract()
mar = derive(Estimand(E(E(Y | (sp.Eq(R.symbol(), 1), Z.symbol())), over=(Z,))),
             nuisances=[Nuisance("mu1", E(Y | (sp.Eq(R.symbol(), 1), Z.symbol()))),
                        Nuisance("pi", Prob(sp.Eq(R.symbol(), 1), given=(Z.symbol(),)))]
             ).dependency_contract()
print(json.dumps([mean["contract_sha256"], mar["contract_sha256"],
                  bool(mar["density_bindings"])]))
"""


def test_the_record_fingerprint_is_identical_across_processes_and_hash_seeds():
    """Within one process two derivations agree (above); a stored baseline is
    compared with a record produced by another process, under another hash
    seed. Dummy counters, set ordering or object addresses leaking into the
    record would show up here, including through density-binding text."""
    import json
    import os
    import subprocess
    import sys

    src = Path(__file__).resolve().parents[1] / "src"
    out = []
    for seed in ("1", "42"):
        env = dict(os.environ, PYTHONHASHSEED=seed,
                   PYTHONPATH=str(src) + os.pathsep + os.environ.get("PYTHONPATH", ""))
        run = subprocess.run([sys.executable, "-c", _CROSS_PROCESS], env=env,
                             capture_output=True, text=True, timeout=600)
        assert run.returncode == 0, run.stderr[-2000:]
        out.append(json.loads(run.stdout.strip().splitlines()[-1]))
    assert out[0] == out[1]
    assert out[0][2] is True, "the MAR control must exercise density bindings"
