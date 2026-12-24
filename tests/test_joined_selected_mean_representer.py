"""Exact L1 selected-source score/mean contracts, not public EIF acceptance."""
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
_THEOREMS = (
    "AutoEIF.SelectedMeanRepresenter.selectedMean_representer_integrable_mean",
    "AutoEIF.SelectedMeanRepresenter.selectedMean_rate_eq_score",
    "AutoEIF.SelectedMeanRepresenterContract.mean_contract",
    "AutoEIF.SelectedMeanRepresenterContract.score_contract",
)

_CONTRACT = r"""import AutoEIF.SelectedMeanRepresenter

open MeasureTheory
open scoped ENNReal
namespace AutoEIF.SelectedMeanRepresenterContract
variable {Ω : Type*} {m₀ : MeasurableSpace Ω}

theorem mean_contract {m : MeasurableSpace Ω} (hm : m ≤ m₀)
    (P : Measure[m₀] Ω) [IsProbabilityMeasure P] (I g : Ω → ℝ)
    (hI : Measurable[m₀] I) (hIb : ∀ ω, 0 ≤ I ω ∧ I ω ≤ 1)
    (hIg : Integrable (fun ω => I ω * g ω) P)
    {ε : ℝ} (hε : 0 < ε) (hD : ∀ᵐ ω ∂P, ε ≤ (P[I | m]) ω) :
    let A := P[fun ω => I ω * g ω | m]
    let D := P[I | m]
    let r := fun ω => I ω * g ω / D ω - I ω * A ω / (D ω)^2 + A ω / D ω
    Integrable r P ∧ (∫ ω, r ω ∂P) = ∫ ω, A ω / D ω ∂P := by
  exact AutoEIF.SelectedMeanRepresenter.selectedMean_representer_integrable_mean
    hm P I g hI hIb hIg hε hD

theorem score_contract {m : MeasurableSpace Ω} (hm : m ≤ m₀)
    (P : Measure[m₀] Ω) [IsProbabilityMeasure P] (I g s : Ω → ℝ)
    (hI : Measurable[m₀] I) (hIb : ∀ ω, 0 ≤ I ω ∧ I ω ≤ 1)
    (hIg : Integrable (fun ω => I ω * g ω) P)
    {ε M : ℝ} (hε : 0 < ε) (hM : 0 < M)
    (hD : ∀ᵐ ω ∂P, ε ≤ (P[I | m]) ω)
    (hs : Measurable[m₀] s) (hsb : ∀ ω, |s ω| ≤ M) :
    let A := P[fun ω => I ω * g ω | m]
    let B := P[fun ω => I ω * g ω * s ω | m]
    let D := P[I | m]
    let C := P[fun ω => I ω * s ω | m]
    let r := fun ω => I ω * g ω / D ω - I ω * A ω / (D ω)^2 + A ω / D ω
    (∫ ω, s ω * A ω / D ω + B ω / D ω - A ω * C ω / (D ω)^2 ∂P)
      = ∫ ω, r ω * s ω ∂P := by
  exact AutoEIF.SelectedMeanRepresenter.selectedMean_rate_eq_score
    hm P I g s hI hIb hIg hε hM hD hs hsb
end AutoEIF.SelectedMeanRepresenterContract
"""
_AUDIT = "import SelectedMeanRepresenterContract\n\n" + "\n".join(
    f"#print axioms {name}" for name in _THEOREMS) + "\n"


@pytest.fixture
def retained_selected_representer(tmp_path, request):
    """Keep named text only; no cached libraries or binary replay claim."""
    root = tmp_path.resolve()
    _save(root, {"phase": "SETUP", "complete": False, "stages": {}})
    configured = artifact_dir(__file__)
    if configured:
        destination = Path(configured)
        assert destination.is_absolute() and ".." not in destination.parts
        assert destination != Path("/") and destination.parent.is_dir()
        assert all(not path.is_symlink() for path in (destination, *destination.parents))
        destination.mkdir()

        def retain():
            names = ["receipt.json", "AutoEIF/CondExpPath.lean",
                     "AutoEIF/SelectedMeanRepresenter.lean",
                     "SelectedMeanRepresenterContract.lean", "SelectedMeanRepresenterAudit.lean"]
            names += [f"{stage}.{stream}.txt" for stage in
                      ("dependency", "companion", "contract", "audit")
                      for stream in ("stdout", "stderr")]
            manifest = {"status": "COPYING", "files": {}}
            record = destination / "retention.json"
            record.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            for relative in names:
                source = root / relative
                assert not source.is_symlink()
                if source.is_file():
                    target = destination / relative
                    target.parent.mkdir(exist_ok=True)
                    shutil.copyfile(source, target)
                    manifest["files"][relative] = _digest(target)
            manifest["status"] = "RETAINED"
            record.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

        request.addfinalizer(retain)
    return root


@pytest.mark.skipif(os.environ.get("REQUIRE_LEAN") != "1",
                    reason="explicit REQUIRE_LEAN=1 frozen selected representer acceptance only")
@pytest.mark.slow
def test_real_lean_selected_mean_score_and_mean_contracts(retained_selected_representer):
    assert DEFAULT_CONFIG.available(), "REQUIRE_LEAN=1 requires pinned Lean dependencies"
    root = retained_selected_representer
    package = root / "AutoEIF"
    package.mkdir()
    dependency = package / "CondExpPath.lean"
    dependency.write_bytes((_REPO / "lean/proofs/CondExpPath.lean").read_bytes())
    companion = package / "SelectedMeanRepresenter.lean"
    helper = _REPO / "lean/proofs/SelectedMeanRepresenter.lean"
    if helper.is_file():
        companion.write_bytes(helper.read_bytes())
    witness, audit = root / "SelectedMeanRepresenterContract.lean", root / "SelectedMeanRepresenterAudit.lean"
    witness.write_text(_CONTRACT, encoding="utf-8")
    audit.write_text(_AUDIT, encoding="utf-8")
    external_path = DEFAULT_CONFIG.lean_path()
    boundary = containment.probe(containment.lean_ro_paths(DEFAULT_CONFIG.lean_exe, external_path))
    report = {
        "scope": "SELECTED_SOURCE_L1_REPRESENTER_MEAN_AND_SCORE_ONLY",
        "audit_qualification": "DIRECT_TRUSTED_SOURCE_AXIOM_LISTING_ONLY",
        "compiled_external_dependencies_authenticated": False,
        "complete": False, "phase": "ENVIRONMENT", "stages": {},
        "contained": boundary.available, "containment": boundary.mechanism,
        "containment_reason": boundary.reason, "dependency_source_sha256": _digest(dependency),
        "companion_source_sha256": _digest(companion) if companion.is_file() else None,
        "witness_source_sha256": _digest(witness), "audit_source_sha256": _digest(audit),
    }
    _save(root, report)
    assert boundary.available or boundary.allowed_uncontained, boundary.reason
    for entry in DEFAULT_CONFIG.lean_path_entries():
        assert not (entry / "AutoEIF/SelectedMeanRepresenter.olean").exists()
    options = {"lean_path": str(root) + os.pathsep + external_path,
               "boundary": boundary, "report": report}
    _compile(root, dependency, label="dependency", timeout=1200, **options)
    if companion.is_file():
        _compile(root, companion, label="companion", timeout=1200, **options)
    _compile(root, witness, label="contract", timeout=300, **options)
    assert companion.is_file(), "no cached helper may substitute for frozen source"
    result = _compile(root, audit, label="audit", timeout=300, **options)
    report["axioms"] = {}
    for name in _THEOREMS:
        axioms = parse_axioms(result.stdout + "\n" + result.stderr, name)
        report["axioms"][name] = axioms
        _save(root, report)
        assert axioms is not None and set(axioms) <= STANDARD_AXIOMS, (name, axioms)
    report.update(complete=True, phase="COMPLETE")
    _save(root, report)
