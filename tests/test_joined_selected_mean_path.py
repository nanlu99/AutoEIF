"""Selected conditional-moment source along the actual moving affine law.

This exact component contract is not public MAR admission, a candidate/EIF
bridge, hardened production auditing or binary replay. Dependency sources are
freshly compiled locally; the importing axiom listing is trusted-source-only.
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
_DEPENDENCIES = ("CondExpPath", "CondExpIntegrablePath", "SelectedRatioIntegral")
_THEOREM = "AutoEIF.SelectedMeanPath.hasDerivAt_selectedMean_affine"
_WITNESS = "AutoEIF.SelectedMeanPathContract.exact_contract"

_CONTRACT = r"""import AutoEIF.SelectedMeanPath

open MeasureTheory
open scoped ENNReal
open AutoEIF.CondExpPath

namespace AutoEIF.SelectedMeanPathContract

variable {Ω : Type*} {m₀ : MeasurableSpace Ω}

-- Only the selected outcome I*g is L1; no bound or L1 premise on g,
-- no final derivative premise and no candidate/representer assumption.
theorem exact_contract {m : MeasurableSpace Ω} (hm : m ≤ m₀)
    (P : Measure[m₀] Ω) [IsProbabilityMeasure P] (I g s : Ω → ℝ)
    (hI : Measurable[m₀] I) (hIb : ∀ ω, 0 ≤ I ω ∧ I ω ≤ 1)
    (hIg : Integrable (fun ω => I ω * g ω) P)
    {ε M : ℝ} (hε : 0 < ε) (hM : 0 < M)
    (hD : ∀ᵐ ω ∂P, ε ≤ (P[I | m]) ω)
    (hs : Measurable[m₀] s) (hsb : ∀ ω, |s ω| ≤ M)
    (hsmean : ∫ ω, s ω ∂P = 0) :
    let A := P[fun ω => I ω * g ω | m]
    let B := P[fun ω => I ω * g ω * s ω | m]
    let D := P[I | m]
    let C := P[fun ω => I ω * s ω | m]
    HasDerivAt
      (fun t : ℝ => ∫ ω,
        (((affinePath P s t)[fun x => I x * g x | m]) ω)
          / (((affinePath P s t)[I | m]) ω) ∂(affinePath P s t))
      (∫ ω, s ω * A ω / D ω + B ω / D ω
        - A ω * C ω / (D ω)^2 ∂P) 0 := by
  exact AutoEIF.SelectedMeanPath.hasDerivAt_selectedMean_affine
    hm P I g s hI hIb hIg hε hM hD hs hsb hsmean

end AutoEIF.SelectedMeanPathContract
"""

_AUDIT = f"""import SelectedMeanPathContract

#print axioms {_THEOREM}
#print axioms {_WITNESS}
"""


@pytest.fixture
def retained_selected_mean_scratch(tmp_path, request):
    """Compilation is node-local; only named text evidence may be retained."""
    root = tmp_path.resolve()
    _save(root, {"phase": "SETUP", "complete": False, "stages": {}})
    configured = artifact_dir(__file__)
    if configured:
        destination = Path(configured)
        assert destination.is_absolute() and ".." not in destination.parts
        assert destination != Path("/") and destination.parent.is_dir()
        for path in (destination, *destination.parents):
            assert not path.is_symlink(), f"symlinked retention path: {path}"
        destination.mkdir()  # Exclusive task/restart leaf, never overwrite evidence.

        def retain():
            files = ["receipt.json", "AutoEIF/SelectedMeanPath.lean",
                     "SelectedMeanPathContract.lean", "SelectedMeanPathAudit.lean"]
            files += [f"AutoEIF/{name}.lean" for name in _DEPENDENCIES]
            stages = (*_DEPENDENCIES, "companion", "contract", "audit")
            files += [f"{stage}.{stream}.txt" for stage in stages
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

        # Retention errors fail teardown alongside the original compile failure.
        request.addfinalizer(retain)
    return root


@pytest.mark.skipif(os.environ.get("REQUIRE_LEAN") != "1",
                    reason="explicit REQUIRE_LEAN=1 frozen selected-source acceptance only")
@pytest.mark.slow
def test_real_lean_selected_mean_affine_source_contract(retained_selected_mean_scratch):
    assert DEFAULT_CONFIG.available(), "REQUIRE_LEAN=1 requires pinned Lean dependencies"
    root = retained_selected_mean_scratch
    package = root / "AutoEIF"
    package.mkdir()
    dependencies = []
    for name in _DEPENDENCIES:
        dependency = package / f"{name}.lean"
        dependency.write_bytes((_REPO / "lean/proofs" / f"{name}.lean").read_bytes())
        dependencies.append(dependency)
    helper_source = _REPO / "lean/proofs/SelectedMeanPath.lean"
    companion = package / "SelectedMeanPath.lean"
    if helper_source.is_file():
        companion.write_bytes(helper_source.read_bytes())
    witness = root / "SelectedMeanPathContract.lean"
    witness.write_text(_CONTRACT, encoding="utf-8")
    audit = root / "SelectedMeanPathAudit.lean"
    audit.write_text(_AUDIT, encoding="utf-8")
    external_path = DEFAULT_CONFIG.lean_path()
    lean_path = str(root) + os.pathsep + external_path
    boundary = containment.probe(containment.lean_ro_paths(
        DEFAULT_CONFIG.lean_exe, external_path))
    report = {
        "scope": "SELECTED_CONDITIONAL_MOMENT_MOVING_SOURCE_ONLY",
        "audit_qualification": "DIRECT_TRUSTED_SOURCE_AXIOM_LISTING_ONLY",
        "complete": False, "phase": "ENVIRONMENT",
        "theorem": _THEOREM, "witness": _WITNESS,
        "dependency_sources": {path.name: _digest(path) for path in dependencies},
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
        cached = entry / "AutoEIF/SelectedMeanPath.olean"
        assert not cached.exists(), f"unexpected external selected-mean cache: {cached}"
    options = {"lean_path": lean_path, "boundary": boundary, "report": report}
    for dependency in dependencies:
        _compile(root, dependency, label=dependency.stem, timeout=1200, **options)
    if companion.is_file():
        _compile(root, companion, label="companion", timeout=900, **options)
    # The check must fail inside Lean (missing module or theorem) after the dependencies.
    _compile(root, witness, label="contract", timeout=300, **options)
    assert companion.is_file(), "an accepted source helper needs frozen companion source"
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
