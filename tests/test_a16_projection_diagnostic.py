"""A16 has two behaviours, each tested on its own.

(a) Projection OFF is a NEGATIVE CONTROL (a diagnostic, not a corpus row): the
    unprojected gradient ``Y - E[Y]`` is not in the tangent space of the model
    whose ``p(A | X)`` block is known, so the pipeline refutes it with
    ``CANDIDATE_NOT_EFFICIENT_FOR_MODEL`` and the harness scores that as a
    correct refusal. Executed record: ``experiments/projection_ablation`` (with the
    projection bypassed A16 is not certified: ``data/M3_off_per_case.csv``).

(b) Projection ON (the default pipeline) is the corpus row: the candidate is the
    projection, it equals the published efficient influence function
    ``Y - E[Y|X,A] + E[Y|X] - E[Y]`` and the certificate is ``FORMALLY_VERIFIED``
    through ``retained_chain_projection_geometry`` (Lean-gated test in
    ``tests/test_a16_public_certificate.py``; executed record:
    ``experiments/module_replacement/data/E_per_case.csv`` and the A16 row of
    ``benchmarks/literature_eif/results/BASELINE``).
"""

from __future__ import annotations

import csv
import dataclasses
import json
from pathlib import Path

import pytest

from autoeif.pipeline import Verdict, run
from autoeif.spec import ProblemSpec
from benchmarks.literature_eif.harness.runner import run_case
from benchmarks.literature_eif.harness.schema import Manifest
from benchmarks.literature_eif.harness.status import (
    EquivalenceLevel,
    ExpectedBehavior,
    NumericalStatus,
    Severity,
)

REPO = Path(__file__).resolve().parents[1]
CASE_ID = "A16_factorized_known_propensity"
CONTROL_MODULE = "benchmarks.literature_eif.specs.A16_projection_off_control"


def _row():
    manifest = Manifest.load(REPO / "benchmarks/literature_eif/manifest.yaml")
    return next(row for row in manifest.rows if row.benchmark_id == CASE_ID)


def _spec():
    spec_path = REPO / "examples/specs/factorized_known_propensity.json"
    return ProblemSpec.from_dict(json.loads(spec_path.read_text(encoding="utf-8")))


# --------------------------------------------------------- (a) negative control
def test_control_projection_off_is_refuted_as_not_efficient_for_the_model():
    """NEGATIVE CONTROL: with ``project_onto_tangent=False`` the diagnostic holds.

    Not a corpus row. The control declares the refusing expectation itself (the
    manifest row is the positive case) and runs the same typed spec with the
    projection switched off.
    """
    control_row = dataclasses.replace(
        _row(), expected_behavior=ExpectedBehavior.REFUSE_OUTSIDE_MODEL_COVERAGE,
        case_module=CONTROL_MODULE)

    result = run_case(control_row, REPO, with_profile=False)

    # Output gate: a candidate refuted as not efficient for the model keeps its
    # verdict but its formula (Y_star - Expectation(Y)) is not published, so
    # the harness records no raw output for it.
    assert result.raw_output == ""
    assert result.autoeif_verdict == Verdict.CANDIDATE_NOT_EFFICIENT_FOR_MODEL
    assert "'membership': 'NOT_IN_TANGENT'" in result.tangent_status
    assert result.severity is Severity.PASS_CORRECT_REFUSAL


def test_control_projection_off_pipeline_keeps_the_unprojected_gradient(tmp_path):
    result = run(_spec(), artifact_dir=tmp_path, skip_formal=True, skip_continuous=True,
                 project_onto_tangent=False)

    assert not result.projected_from_ir
    assert result.tangent.membership == "NOT_IN_TANGENT"
    assert result.verdict == Verdict.CANDIDATE_NOT_EFFICIENT_FOR_MODEL


@pytest.mark.skipif(not (REPO / "experiments").is_dir(),
                    reason="experiments/ is not part of the source distribution")
def test_the_executed_m3_off_record_has_a16_not_certified_without_projection():
    """The recorded experiment this control refers to (``experiments/projection_ablation``)."""
    path = REPO / "experiments/projection_ablation/data/M3_off_per_case.csv"
    with path.open(encoding="utf-8") as fh:
        row = next(r for r in csv.DictReader(fh) if r["case"] == CASE_ID)
    assert row["m3_on_verdict"] == "FORMALLY_VERIFIED"
    assert row["m3_on_route"] == "retained_chain_projection_geometry"
    assert row["m3_off_certified"] == "False"
    assert row["m3_off_verdict"] == "CANDIDATE_NOT_EFFICIENT_FOR_MODEL"


# ------------------------------------------------- (b) projection on (default)
def test_public_pipeline_still_projects_by_default(tmp_path):
    result = run(_spec(), artifact_dir=tmp_path, skip_formal=True, skip_continuous=True)

    assert result.projection is not None and result.projection.ok
    assert result.projected_from_ir
    assert result.tangent.membership == "IN_TANGENT"
    assert result.verdict == Verdict.NUMERICALLY_VERIFIED_ONLY


def test_a16_corpus_row_is_a_positive_case_with_a_reference_eif():
    row = _row()

    assert row.expected_behavior is ExpectedBehavior.DERIVE_AND_MATCH
    assert not row.is_negative
    assert row.has_reference_eif and row.scoring == "formula_match"
    assert "retained_chain_projection_geometry" in row.proof_scope


def test_a16_corpus_row_matches_the_published_eif_with_the_projection_on():
    """The corpus run uses the default pipeline: the projection IS the candidate."""
    result = run_case(_row(), REPO, with_profile=False)

    assert result.error == ""
    assert result.autoeif_verdict == Verdict.NUMERICALLY_VERIFIED_ONLY  # no Lean here
    assert result.numerical_status is NumericalStatus.PASS
    assert result.reference_selfcheck == "PASS"
    assert result.severity is Severity.PASS_REFERENCE_MATCH
    assert result.equivalence_level is EquivalenceLevel.A
    assert "THE REPORTED EIF IS A PROJECTION" in " ".join(result.warnings)
