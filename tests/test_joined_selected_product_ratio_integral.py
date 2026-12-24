"""Fixed-coefficient two-normalizer integral calculus, not a source-case bridge.

Execution needs the pinned Lean environment. The literal proposition and nonzero witness are
component contracts; this is not the production certificate/reference audit,
acceptance of the original binary-branch sources, or compiled-dependency authentication.
"""
from __future__ import annotations

import json
import os
import shutil
from fractions import Fraction
from pathlib import Path

import pytest
from _artifact_dir import artifact_dir
from test_joined_condexp_integrable_path import _compile, _digest, _save

from autoeif.formal import containment
from autoeif.formal.config import DEFAULT_CONFIG
from autoeif.formal.runner import STANDARD_AXIOMS, parse_axioms

_REPO = Path(__file__).resolve().parents[1]
_THEOREM = (
    "AutoEIF.SelectedProductRatioIntegral.hasDerivAt_integral_product_ratio"
)
_WITNESS = "AutoEIF.SelectedProductRatioIntegralContract.exact_contract"
_NONZERO_THEOREM = "AutoEIF.SelectedProductRatioIntegralNonzero.nonzero_derivative"

_CONTRACT = r"""import AutoEIF.SelectedProductRatioIntegral

open MeasureTheory

namespace AutoEIF.SelectedProductRatioIntegralContract

variable {Ω : Type*} {m₀ : MeasurableSpace Ω}

-- Literal proposition, separately specified from the implementation.
-- No assumed derivative, candidate premise, probability law or bounded outcome.
theorem exact_contract
    (P : Measure[m₀] Ω) (A D₁ D₂ C₁ C₂ V₀ V₁ V₂ H : Ω → ℝ)
    (hA : AEStronglyMeasurable A P)
    (hD₁ : AEStronglyMeasurable D₁ P) (hD₂ : AEStronglyMeasurable D₂ P)
    (hC₁ : AEStronglyMeasurable C₁ P) (hC₂ : AEStronglyMeasurable C₂ P)
    (hV₀ : AEStronglyMeasurable V₀ P) (hV₁ : AEStronglyMeasurable V₁ P)
    (hV₂ : AEStronglyMeasurable V₂ P) (hH : Integrable H P)
    {ε₁ ε₂ M : ℝ} (hε₁ : 0 < ε₁) (hε₂ : 0 < ε₂) (hM : 0 < M)
    (hb : ∀ᵐ ω ∂P, ε₁ ≤ D₁ ω ∧ ε₂ ≤ D₂ ω ∧ |A ω| ≤ H ω ∧
      |C₁ ω| ≤ M * D₁ ω ∧ |C₂ ω| ≤ M * D₂ ω ∧
      |V₀ ω| ≤ M ∧ |V₁ ω| ≤ M ∧ |V₂ ω| ≤ M) :
    HasDerivAt
      (fun t : ℝ => ∫ ω,
        A ω * (1 + t * V₀ ω) * (1 + t * V₁ ω) * (1 + t * V₂ ω) /
          ((D₁ ω + t * C₁ ω) * (D₂ ω + t * C₂ ω)) ∂P)
      (∫ ω, A ω / (D₁ ω * D₂ ω) *
        (V₀ ω + V₁ ω + V₂ ω - C₁ ω / D₁ ω - C₂ ω / D₂ ω) ∂P) 0 := by
  exact AutoEIF.SelectedProductRatioIntegral.hasDerivAt_integral_product_ratio
    P A D₁ D₂ C₁ C₂ V₀ V₁ V₂ H
    hA hD₁ hD₂ hC₁ hC₂ hV₀ hV₁ hV₂ hH hε₁ hε₂ hM hb

end AutoEIF.SelectedProductRatioIntegralContract
"""

_NONZERO = r"""import SelectedProductRatioIntegralContract

open MeasureTheory

namespace AutoEIF.SelectedProductRatioIntegralNonzero

-- Both normalizers move; all premises are explicitly discharged.
-- This analytic example is not claimed to be a statistical probability path.
theorem nonzero_derivative :
    HasDerivAt
      (fun t : ℝ => 2 * (1 + t * 1) * (1 + t * 2) * (1 + t * (-1)) /
        ((2 + t * 1) * (3 + t * (-1)))) (11 / 18 : ℝ) 0 := by
  have h := AutoEIF.SelectedProductRatioIntegralContract.exact_contract
    (ε₁ := 1) (ε₂ := 1) (M := 2)
    (Measure.dirac (0 : ℝ))
    (fun _ => 2) (fun _ => 2) (fun _ => 3)
    (fun _ => 1) (fun _ => -1)
    (fun _ => 1) (fun _ => 2) (fun _ => -1) (fun _ => 2)
    aestronglyMeasurable_const aestronglyMeasurable_const
    aestronglyMeasurable_const aestronglyMeasurable_const
    aestronglyMeasurable_const aestronglyMeasurable_const
    aestronglyMeasurable_const aestronglyMeasurable_const
    (integrable_const 2) (by norm_num) (by norm_num) (by norm_num)
    (Filter.Eventually.of_forall (fun _ => by norm_num))
  norm_num at h ⊢
  exact h

theorem rate_ne_zero : (11 / 18 : ℝ) ≠ 0 := by norm_num

end AutoEIF.SelectedProductRatioIntegralNonzero
"""

_AUDITED = (
    _THEOREM, _WITNESS, _NONZERO_THEOREM,
    "AutoEIF.SelectedProductRatioIntegralNonzero.rate_ne_zero",
)
_AUDIT = (
    "import SelectedProductRatioIntegralNonzero\n\n"
    + "\n".join(f"#print axioms {name}" for name in _AUDITED)
    + "\n"
)


def test_two_moving_normalizers_nonzero_algebra_control():
    """Independent quotient-rule arithmetic for the actual Lean witness."""
    a, d1, d2, c1, c2 = map(Fraction, (2, 2, 3, 1, -1))
    v0, v1, v2 = map(Fraction, (1, 2, -1))
    # Numerator and denominator constant/linear polynomial coefficients.
    n0, n1 = a, a * (v0 + v1 + v2)
    q0, q1 = d1 * d2, c1 * d2 + d1 * c2
    quotient_rule = (n1 * q0 - n0 * q1) / q0**2
    literal_rate = a / (d1 * d2) * (
        v0 + v1 + v2 - c1 / d1 - c2 / d2
    )
    assert quotient_rule == literal_rate == Fraction(11, 18)
    assert literal_rate != 0
    assert a / q0 * (v0 + v1 + v2 - c1 / d1) != literal_rate
    assert a / q0 * (v0 + v1 + v2 - c2 / d2) != literal_rate
    assert a / q0 * (v0 + v1 + v2) != literal_rate
    assert -literal_rate != literal_rate


@pytest.fixture
def retained_product_ratio_scratch(tmp_path, request):
    root = tmp_path.resolve()
    _save(root, {"phase": "SETUP", "complete": False, "stages": {}})
    configured = artifact_dir(__file__)
    if configured:
        destination = Path(configured)
        assert destination.is_absolute() and ".." not in destination.parts
        assert destination != Path("/") and destination.parent.is_dir()
        for path in (destination, *destination.parents):
            assert not path.is_symlink(), f"symlinked retention path: {path}"
        destination.mkdir()

        def retain():
            record = {"status": "COPYING", "scratch": str(root), "files": {}}
            manifest = destination / "retention.json"
            manifest.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
            for source in sorted(root.rglob("*")):
                if source.suffix not in (".lean", ".txt", ".json"):
                    continue
                assert not source.is_symlink(), f"symlinked evidence source: {source}"
                if source.is_file():
                    relative = source.relative_to(root)
                    target = destination / relative
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(source, target)
                    record["files"][str(relative)] = _digest(target)
            record["status"] = "RETAINED"
            manifest.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")

        request.addfinalizer(retain)
    return root


@pytest.mark.skipif(
    os.environ.get("REQUIRE_LEAN") != "1",
    reason="explicit REQUIRE_LEAN=1 frozen two-normalizer component gate only",
)
@pytest.mark.slow
def test_real_lean_selected_product_ratio_contract(retained_product_ratio_scratch):
    assert DEFAULT_CONFIG.available(), "REQUIRE_LEAN=1 requires pinned Lean dependencies"
    root = retained_product_ratio_scratch
    package = root / "AutoEIF"
    package.mkdir()
    sources = {}
    for label, module in (
        ("dependency", "CondExpPath"),
        ("ratio_dependency", "SelectedRatioIntegral"),
        ("companion", "SelectedProductRatioIntegral"),
    ):
        source = _REPO / "lean/proofs" / f"{module}.lean"
        target = package / f"{module}.lean"
        if source.is_file():
            target.write_bytes(source.read_bytes())
        sources[label] = target
    witness = root / "SelectedProductRatioIntegralContract.lean"
    witness.write_text(_CONTRACT, encoding="utf-8")
    nonzero = root / "SelectedProductRatioIntegralNonzero.lean"
    nonzero.write_text(_NONZERO, encoding="utf-8")
    audit = root / "SelectedProductRatioIntegralAudit.lean"
    audit.write_text(_AUDIT, encoding="utf-8")
    external_path = DEFAULT_CONFIG.lean_path()
    lean_path = str(root) + os.pathsep + external_path
    boundary = containment.probe(containment.lean_ro_paths(
        DEFAULT_CONFIG.lean_exe, external_path))
    report = {
        "scope": "FIXED_COEFFICIENT_TWO_NORMALIZER_INTEGRAL_HELPER_ONLY",
        "original_source_cases_accepted": [],
        "nested_conditional_source_identity_proved": False,
        "audit_qualification": "DIRECT_TRUSTED_SOURCE_AXIOM_LISTING_ONLY",
        "complete": False, "phase": "ENVIRONMENT",
        "theorem": _THEOREM, "witness": _WITNESS,
        "source_sha256": {
            label: _digest(source) if source.is_file() else None
            for label, source in sources.items()
        },
        "compile_utilities_sha256": _digest(_REPO / "tests/test_joined_condexp_integrable_path.py"),
        "test_source_sha256": _digest(Path(__file__).resolve()),
        "witness_source_sha256": _digest(witness),
        "nonzero_source_sha256": _digest(nonzero),
        "audit_source_sha256": _digest(audit),
        "lean_executable": str(DEFAULT_CONFIG.lean_exe), "lean_path": lean_path,
        "contained": boundary.available, "containment": boundary.mechanism,
        "containment_reason": boundary.reason,
        "compiled_external_dependencies_authenticated": False, "stages": {},
    }
    _save(root, report)
    assert boundary.available or boundary.allowed_uncontained, (
        f"Lean containment unavailable: {boundary.reason}; no implicit opt-out")
    for entry in DEFAULT_CONFIG.lean_path_entries():
        for module in ("SelectedRatioIntegral", "SelectedProductRatioIntegral"):
            cached = entry / "AutoEIF" / f"{module}.olean"
            assert not cached.exists(), f"unexpected external component cache: {cached}"
    options = {"lean_path": lean_path, "boundary": boundary, "report": report}
    for label, source in sources.items():
        if label != "companion" or source.is_file():
            _compile(root, source, label=label, timeout=1200, **options)
    # The check must fail inside Lean (missing helper import) after both dependency
    # compilations; it is not an absent-Python-file assertion.
    _compile(root, witness, label="contract", timeout=300, **options)
    assert sources["companion"].is_file(), "helper source must accompany acceptance"
    _compile(root, nonzero, label="nonzero", timeout=300, **options)
    audited = _compile(root, audit, label="audit", timeout=300, **options)
    transcript = audited.stdout + "\n" + audited.stderr
    report["axioms"] = {}
    for theorem in _AUDITED:
        axioms = parse_axioms(transcript, theorem)
        report["axioms"][theorem] = axioms
        _save(root, report)
        assert axioms is not None, f"missing or ambiguous elaborated axiom audit: {theorem}"
        assert set(axioms) <= STANDARD_AXIOMS, (theorem, axioms)
    report.update(complete=True, phase="COMPLETE")
    _save(root, report)
