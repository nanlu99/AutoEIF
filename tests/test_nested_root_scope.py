"""Explicit raw-route runs of the nested-root finite-table cases.

Only the public representation option changes: the case test of
``test_finite_table_oracle_cases.py`` runs unchanged, with its inputs, laws,
independent oracle, tolerances and mutation assertions. A passing run shows the
raw route handles these cases.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
import sympy as sp
import test_finite_table_oracle_cases as cases
from _gate_access import checked_derivative

from autoeif import pipeline
from autoeif.bundle import spec_record
from autoeif.dsl import RV
from autoeif.ir import candidate_hash, from_sympy
from autoeif.symbols import Expectation, get_star, reset_registry


@pytest.mark.parametrize("middle", [False, True])
def test_supported_pinned_nested_condition_keeps_compact_representation(middle):
    reset_registry()
    x, y = RV("U").symbol(), RV("V").symbol()
    inner = Expectation(y, sp.Eq(x, get_star(x)))
    if middle:
        inner = Expectation(inner, x)
    source = Expectation(inner, sp.Eq(x, get_star(x)))
    assert from_sympy(source)
    assert pipeline._compact_raw_limitation(source, {}) == ""


def test_unpinned_nested_condition_requires_source_relowering():
    reset_registry()
    x, y = RV("U").symbol(), RV("V").symbol()
    source = Expectation(Expectation(y, sp.Eq(x, get_star(x))))
    assert pipeline._compact_raw_limitation(source, {}) == (
        "nested compact conditioning requires explicit observation scopes")


@pytest.mark.parametrize("case_id", ("TH2", "TH4"))
def test_explicit_raw_nested_root_passes_the_case_checks(
        case_id, monkeypatch, tmp_path, record_property):
    original_run = cases._run
    results = []

    def run_raw(selected_case, output, **options):
        # Keep the case helper's source, law conversion and point-mass
        # route. Neither derivation nor verification is replaced or reordered.
        assert selected_case == case_id
        assert "refold" not in options
        result = original_run(selected_case, output, refold=False, **options)
        results.append(result)
        return result

    record_property("case_test_sha256", hashlib.sha256(
        Path(cases.__file__).read_bytes()).hexdigest())
    record_property("requested_representation", "refold=False")
    monkeypatch.setattr(cases, "_run", run_raw)

    # The case test checks all original laws and legal directions,
    # centering, candidate/derivative/source bindings and replay tampering.
    # TH2 additionally keeps its wrong-selected-branch public mutation run.
    cases.test_supported_case(case_id, tmp_path, record_property)

    assert len(results) == (2 if case_id == "TH2" else 1)
    for result in results:
        # TH2's wrong-branch mutation is refuted and so withheld by the output
        # gate: its raw replay and derivative are then the CHECKED (private) ones.
        payload = getattr(result, "_withheld_check_payload", None)
        replay = result.raw_candidate_replay or (payload[1] if payload else "")
        assert replay
        assert bool(result.candidate_withheld) == (result.verdict
                                                   == pipeline.Verdict.NUMERICAL_VERIFICATION_FAILED)
        assert not result.representation_fallback, "explicit raw must not retry compact"
        assert result.source_spec == spec_record(result.spec)
        assert result.contract_binding["source_spec_sha256"] == result.source_spec_sha256
        assert result.contract_binding["candidate_ir_sha256"] == result.candidate_sha
        assert candidate_hash(checked_derivative(result)) == result.derivative_sha
        assert result.to_dict()["compiled_derivative"]["sha256"] == result.derivative_sha
