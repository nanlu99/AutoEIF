"""Measured gallery section for the projected example `factorized_known_propensity`, with formal verification enabled."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from autoeif import pipeline
from autoeif.formal.config import DEFAULT_CONFIG, LeanConfig
from autoeif.formal.runner import STANDARD_AXIOMS
from scripts import _provenance, example_gallery

REPO = Path(__file__).resolve().parents[1]
SPEC = REPO / "examples" / "specs" / "factorized_known_propensity.json"
PROJECTED_SHA = "493ea4b13e654d31f3cb9a61e9dad774495db2d36394ffaf7441c5a15679656d"


@pytest.mark.slow
def test_projected_gallery_section_is_measured_with_bound_lean(tmp_path, monkeypatch):
    """Exercise real gallery rendering with formal enabled, for this case only.

    The recorded sidecars identify the actual source tree. An available Lean
    installation alone is not a certificate or authentication of its compiled
    dependencies. The supported projection route must complete the real checker
    and retain its declared-tangent, compiled-derivative scope.
    """
    if not DEFAULT_CONFIG.available():
        pytest.skip("pinned Lean configuration is unavailable on this host")
    lean_environment = DEFAULT_CONFIG.describe()
    assert lean_environment["statlean_source_status"] == "matches_requested", (
        "the configured StatLean source is not the clean requested revision")

    real_run = example_gallery.run
    results = []
    checker_calls = []
    checker_results = []
    dependency_lookups = []

    def recorded_run(*args, **kwargs):
        assert kwargs.get("skip_formal") is False
        # Keep the actual certificate after the renderer removes its temporary
        # directory, so the measured report has inspectable proof evidence.
        result = real_run(*args, **{**kwargs, "artifact_dir": tmp_path / "certificate"})
        results.append(result)
        return result

    real_checker = pipeline.check_artifact

    def recorded_checker(*args, **kwargs):
        checker_calls.append((args, kwargs))
        result = real_checker(*args, **kwargs)
        checker_results.append(result)
        return result

    original_lean_path_entries = LeanConfig.lean_path_entries

    def recorded_lean_path_entries(self):
        dependency_lookups.append(self)
        return original_lean_path_entries(self)

    monkeypatch.setattr(example_gallery, "run", recorded_run)
    monkeypatch.setattr(pipeline, "check_artifact", recorded_checker)
    monkeypatch.setattr(LeanConfig, "lean_path_entries", recorded_lean_path_entries)

    section = example_gallery.render(SPEC, skip_formal=False)
    assert len(results) == 1, "gallery did not use exactly one real pipeline result"
    result = results[0]

    # Preserve the prospective section and full pipeline report even when an
    # assertion below fails. This never edits the maintained gallery or any
    # pre-existing measured record.
    section_path = tmp_path / "factorized_known_propensity.md"
    report_path = tmp_path / "factorized_known_propensity.json"
    section_path.write_text(section, encoding="utf-8")
    report_path.write_text(json.dumps({
        "source_identity": _provenance.source_identity(REPO),
        "lean_environment": lean_environment,
        "formal_checker_calls": len(checker_calls),
        "lean_path_lookups_during_render": len(dependency_lookups),
        "compiled_dependency_authentication": "not attempted; external dependency bytes are not authenticated",
        "formal_checker_reports": [
            {**checked.to_dict(), "stdout": checked.stdout, "stderr": checked.stderr}
            for checked in checker_results
        ],
        "pipeline_result": result.to_dict(),
    }, indent=2), encoding="utf-8")
    section_sidecar = _provenance.write_sidecar(section_path, REPO)
    report_sidecar = _provenance.write_sidecar(report_path, REPO)
    assert section_sidecar.is_file() and report_sidecar.is_file()

    assert len(checker_calls) == len(checker_results) == 1
    assert dependency_lookups, "the real checker did not resolve its pinned dependencies"
    assert result.candidate_sha == PROJECTED_SHA
    assert result.numerical is not None and result.numerical.status == "PASS"
    assert result.formal is checker_results[0]
    assert result.formal.status == "VERIFIED" and result.formal.returncode == 0
    assert result.formal.type_checked and result.formal.candidate_bound
    assert result.formal.derivative_bound and result.formal.contained
    assert set(result.formal.axioms) <= STANDARD_AXIOMS
    assert "sorryAx" not in result.formal.axioms
    assert Path(result.formal.artifact_path).is_file()
    assert result.route == "retained_chain_projection_geometry"
    assert result.proof_scope is not None
    assert result.proof_scope.tangent_connection == "DECLARED"
    assert result.proof_scope.certification_basis == "COMPILED_DERIVATIVE"
    assert result.proof_scope.candidate_membership == "PROVED"
    assert result.verdict == pipeline.Verdict.FORMALLY_VERIFIED
    assert f"candidate sha256   {PROJECTED_SHA}" in section
    assert "numeric discrete   PASS" in section
    assert "formal             VERIFIED" in section
    assert "route            retained_chain_projection_geometry" in section
    assert "sorryAx          no" in section
    assert "candidate_bound" in section
