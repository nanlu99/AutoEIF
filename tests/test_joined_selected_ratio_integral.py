"""Exact generic L1 outer-ratio contract on an arbitrary measure.

This is trusted-source component evidence, not the hardened production
certificate audit, replay, MAR source bridge or candidate/EIF acceptance.
The compile/receipt utilities are reused from test_joined_condexp_integrable_path.py.
"""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import pytest
from _artifact_dir import artifact_dir
from test_joined_condexp_integrable_path import _compile, _digest, _save

from autoeif.formal import containment
from autoeif.formal.config import DEFAULT_CONFIG
from autoeif.formal.runner import STANDARD_AXIOMS, parse_axioms

_REPO = Path(__file__).resolve().parents[1]
_THEOREM = "AutoEIF.SelectedRatioIntegral.hasDerivAt_integral_weighted_ratio"
_WITNESS = "AutoEIF.SelectedRatioIntegralContract.exact_contract"

_CONTRACT = r"""import AutoEIF.SelectedRatioIntegral

open MeasureTheory
open scoped ENNReal

namespace AutoEIF.SelectedRatioIntegralContract

variable {Ω : Type*} {m₀ : MeasurableSpace Ω}

-- Independent full proposition: no finite/probability measure, bounded Y,
-- assumed final derivative, or candidate premise.
theorem exact_contract
    (P : Measure[m₀] Ω) (A B D C V H : Ω → ℝ)
    (hA : AEStronglyMeasurable A P)
    (hB : AEStronglyMeasurable B P)
    (hD : AEStronglyMeasurable D P)
    (hC : AEStronglyMeasurable C P)
    (hV : AEStronglyMeasurable V P)
    (hH : Integrable H P)
    {ε M : ℝ} (hε : 0 < ε) (hM : 0 < M)
    (hb : ∀ᵐ ω ∂P,
      ε ≤ D ω ∧ |A ω| ≤ H ω ∧ |B ω| ≤ M * H ω ∧
      |C ω| ≤ M * D ω ∧ |V ω| ≤ M) :
    HasDerivAt
      (fun t : ℝ => ∫ ω,
        (1 + t * V ω) * ((A ω + t * B ω) / (D ω + t * C ω)) ∂P)
      (∫ ω, V ω * A ω / D ω + B ω / D ω
        - A ω * C ω / (D ω)^2 ∂P) 0 := by
  exact AutoEIF.SelectedRatioIntegral.hasDerivAt_integral_weighted_ratio
    P A B D C V H hA hB hD hC hV hH hε hM hb

end AutoEIF.SelectedRatioIntegralContract
"""

_AUDIT = f"""import SelectedRatioIntegralContract

#print axioms {_THEOREM}
#print axioms {_WITNESS}
"""


@pytest.fixture
def retained_ratio_scratch(tmp_path, request):
    """Retain only named evidence; compile in fresh node-local pytest scratch."""
    root = tmp_path.resolve()
    _save(root, {"phase": "SETUP", "complete": False, "stages": {}})
    configured = artifact_dir(__file__)
    if configured:
        destination = Path(configured)
        assert destination.is_absolute() and ".." not in destination.parts
        assert destination != Path("/") and destination.parent.is_dir()
        for path in (destination, *destination.parents):
            assert not path.is_symlink(), f"symlinked retention path: {path}"
        destination.mkdir()  # Exclusive; fail on an earlier task/restart receipt.

        def retain():
            files = ["receipt.json", "AutoEIF/CondExpPath.lean",
                     "AutoEIF/SelectedRatioIntegral.lean", "SelectedRatioIntegralContract.lean",
                     "SelectedRatioIntegralAudit.lean"]
            files += [f"{stage}.{stream}.txt"
                      for stage in ("dependency", "companion", "contract", "audit")
                      for stream in ("stdout", "stderr")]
            retention = {"status": "COPYING", "scratch": str(root), "files": {}}
            manifest = destination / "retention.json"
            manifest.write_text(json.dumps(retention, indent=2) + "\n", encoding="utf-8")
            for relative in files:
                source = root / relative
                assert not source.is_symlink(), f"symlinked evidence source: {source}"
                if not source.is_file():
                    continue
                target = destination / relative
                target.parent.mkdir(exist_ok=True)
                shutil.copyfile(source, target)
                retention["files"][relative] = _digest(target)
            retention["status"] = "RETAINED"
            manifest.write_text(json.dumps(retention, indent=2) + "\n", encoding="utf-8")

        # A teardown error reports retention failure without hiding Lean failure.
        request.addfinalizer(retain)
    return root


@pytest.mark.skipif(os.environ.get("REQUIRE_LEAN") != "1",
                    reason="explicit REQUIRE_LEAN=1 frozen outer-ratio acceptance only")
@pytest.mark.slow
def test_real_lean_selected_ratio_integral_contract(retained_ratio_scratch):
    assert DEFAULT_CONFIG.available(), "REQUIRE_LEAN=1 requires pinned Lean dependencies"
    root = retained_ratio_scratch
    package = root / "AutoEIF"
    package.mkdir()
    dependency = package / "CondExpPath.lean"
    dependency.write_bytes((_REPO / "lean/proofs/CondExpPath.lean").read_bytes())
    helper_source = _REPO / "lean/proofs/SelectedRatioIntegral.lean"
    companion = package / "SelectedRatioIntegral.lean"
    if helper_source.is_file():
        companion.write_bytes(helper_source.read_bytes())
    witness = root / "SelectedRatioIntegralContract.lean"
    witness.write_text(_CONTRACT, encoding="utf-8")
    audit = root / "SelectedRatioIntegralAudit.lean"
    audit.write_text(_AUDIT, encoding="utf-8")
    external_path = DEFAULT_CONFIG.lean_path()
    lean_path = str(root) + os.pathsep + external_path
    boundary = containment.probe(containment.lean_ro_paths(
        DEFAULT_CONFIG.lean_exe, external_path))
    report = {
        "scope": "L1_WEIGHTED_RATIO_OUTER_INTEGRAL_HELPER_ONLY",
        "audit_qualification": "DIRECT_TRUSTED_SOURCE_AXIOM_LISTING_ONLY",
        "complete": False, "phase": "ENVIRONMENT",
        "theorem": _THEOREM, "witness": _WITNESS,
        "dependency_source_sha256": _digest(dependency),
        "companion_source_sha256": _digest(companion) if companion.is_file() else None,
        "compile_utilities_sha256": _digest(_REPO / "tests/test_joined_condexp_integrable_path.py"),
        "witness_source_sha256": _digest(witness), "audit_source_sha256": _digest(audit),
        "lean_executable": str(DEFAULT_CONFIG.lean_exe), "lean_path": lean_path,
        "contained": boundary.available, "containment": boundary.mechanism,
        "containment_reason": boundary.reason,
        "compiled_external_dependencies_authenticated": False, "stages": {},
    }
    _save(root, report)
    assert boundary.available or boundary.allowed_uncontained, (
        f"Lean containment unavailable: {boundary.reason}; no implicit opt-out")
    for entry in DEFAULT_CONFIG.lean_path_entries():
        cached = entry / "AutoEIF/SelectedRatioIntegral.olean"
        assert not cached.exists(), f"unexpected external selected-ratio cache: {cached}"
    options = {"lean_path": lean_path, "boundary": boundary, "report": report}
    _compile(root, dependency, label="dependency", timeout=1200, **options)
    if companion.is_file():
        _compile(root, companion, label="companion", timeout=900, **options)
    # A missing helper surfaces here as the actual Lean import failure.
    _compile(root, witness, label="contract", timeout=300, **options)
    assert companion.is_file(), "an accepted helper must have frozen companion source"
    audited = _compile(root, audit, label="audit", timeout=300, **options)
    transcript = audited.stdout + "\n" + audited.stderr
    report["axioms"] = {}
    for theorem in (_THEOREM, _WITNESS):
        axioms = parse_axioms(transcript, theorem)
        report["axioms"][theorem] = axioms
        _save(root, report)
        assert axioms is not None, f"missing or ambiguous elaborated axiom audit: {theorem}"
        assert set(axioms) <= STANDARD_AXIOMS, (theorem, axioms)
    report.update(complete=True, phase="COMPLETE")
    _save(root, report)
