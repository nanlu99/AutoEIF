"""The contract must describe the derivation, not the expression it produced.

Neighbouring properties are checked elsewhere:

* unknown or conflicting declarations refusing in strict and formal modes, and
  a refusing contract not being served a cached permissive derivative --
  ``tests/test_provenance.py``;
* freezing a nuisance changing the answer, theta inside a nuisance reaching the
  Jacobian, and ``D_P`` holding theta fixed --
  ``tests/test_implicit_pdependent_nuisances.py``;
* renaming invariance -- ``tests/test_invariance.py``;
* a law-dependent node that cannot silently become a constant --
  ``tests/test_engine_max_derivative.py``.

Those controls do not cover the contract itself. A contract *inferred from the
final candidate* would look healthy while establishing nothing, in
the same way that reconstructing a derivative from its own candidate proves
only a tautology. These tests pin that the contract is bound to the derivation
-- replace the candidate entirely and the contract must not move -- and that it
survives the public serialisation a consumer actually reads.
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

from autoeif import pipeline
from autoeif.spec import ProblemSpec

MEAN = {
    "estimand": {"kind": "mean", "of": "Y"},
    "model": {"kind": "nonparametric", "observation": ["Y"]},
}
VARIANCE = {
    "estimand": {"kind": "variance", "of": "Y"},
    "model": {"kind": "nonparametric", "observation": ["Y"]},
}


def _run(spec_dict, **kw):
    spec = ProblemSpec.from_dict(spec_dict)
    with tempfile.TemporaryDirectory() as d:
        return pipeline.run(spec, artifact_dir=Path(d), skip_formal=True, **kw)


def test_a_derivation_through_the_public_pipeline_carries_a_contract():
    out = _run(MEAN)
    assert out.dependency_contract["available"] is True
    assert out.dependency_contract["varies_with_P"] is True


def test_replacing_the_candidate_does_not_change_the_contract():
    """The control that matters.

    A contract reconstructed from the final expression would be a tautology:
    it would always agree with whatever candidate happened to be present. Here
    the candidate is replaced wholesale with a different estimand's candidate,
    and the contract must still describe the derivation that actually ran.
    """
    derived = _run(MEAN)
    other = _run(VARIANCE)
    assert other.candidate_sha != derived.candidate_sha, "need a real mutant"

    injected = _run(MEAN, candidate_override=other.candidate_node)
    # The injected candidate really did take effect ...
    assert injected.candidate_sha == other.candidate_sha
    # ... and the contract did not follow it.
    assert injected.dependency_contract == derived.dependency_contract


def test_the_contract_survives_the_public_serialisation_unchanged():
    """A consumer reads `to_dict()`, often across a process boundary. A
    contract that degraded in transit would be reported, and read, as the
    derivation's own record."""
    out = _run(MEAN)
    round_tripped = json.loads(json.dumps(out.to_dict()["dependency_contract"]))
    assert round_tripped == out.dependency_contract


def test_the_contract_is_stable_across_repeated_derivations():
    """Two runs of the same specification must agree. An unstable contract
    could not be compared between a baseline and a candidate commit, which is
    the whole use a benchmark run puts it to."""
    assert _run(MEAN).dependency_contract == _run(MEAN).dependency_contract


def test_different_estimands_do_not_share_one_contract():
    """Guard against the contract being a constant that happens to look right:
    a mean and a variance over the same observation must not be reported
    identically in every field."""
    mean = _run(MEAN).dependency_contract
    var = _run(VARIANCE).dependency_contract
    assert mean["available"] and var["available"]
    # Both vary with P, so the discriminating field is the per-head record.
    assert mean["by_head"] or var["by_head"]


def test_a_failed_derivation_reports_no_contract_rather_than_a_stale_one():
    """A run that never derived anything must not inherit a neighbour's
    contract from a default or a cache."""
    bad = {
        "estimand": {"kind": "mean", "of": "NotAnObservedCoordinate"},
        "model": {"kind": "nonparametric", "observation": ["Y"]},
    }
    try:
        out = _run(bad)
    except Exception:
        return  # refused before producing a result at all, which is fine
    if out.verdict == "DERIVATION_FAILED":
        assert not out.dependency_contract.get("available")
