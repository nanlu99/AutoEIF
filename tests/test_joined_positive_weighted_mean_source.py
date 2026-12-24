"""Independent positive fixed-weight source component tests.

This is not identification of the original binary-branch inputs, a moving-inner-child
proof, a candidate/efficiency certificate, or compiled-dependency authentication.
The exact finite oracle is deliberately independent of AutoEIF's compiler.
"""

from __future__ import annotations

import copy
import json
import os
import shutil
from fractions import Fraction as F
from pathlib import Path

import pytest
from _artifact_dir import artifact_dir
from test_joined_condexp_integrable_path import _compile, _digest, _save

from autoeif.formal import containment
from autoeif.formal.config import DEFAULT_CONFIG
from autoeif.formal.runner import STANDARD_AXIOMS, parse_axioms

_REPO = Path(__file__).resolve().parents[1]
_DEPENDENCIES = (
    "CondExpPath", "CondExpIntegrablePath", "SelectedRatioIntegral", "SelectedMeanPath",
)
_HELPER = "PositiveWeightedMeanSource"
_EXPECTED_HELPER_SHA256 = "dde7452af30a92d60544ab005ae891e9c10f0dac013c91cf3fbd127aa2b08688"
_NAMESPACE = "AutoEIF.PositiveWeightedMeanSourceContract"
_THEOREMS = (
    "AutoEIF.PositiveWeightedMeanSource.hasDerivAt_positiveWeightedMean_affine",
    "AutoEIF.PositiveWeightedMeanSource.integral_condExp_ratio_rescale",
    f"{_NAMESPACE}.exact_source_contract",
    f"{_NAMESPACE}.every_measure_rescale_contract",
)

_CONTRACT = r"""import AutoEIF.PositiveWeightedMeanSource

open MeasureTheory
open scoped ENNReal
open AutoEIF.CondExpPath

namespace AutoEIF.PositiveWeightedMeanSourceContract

variable {Ω : Type*} {m₀ : MeasurableSpace Ω}

-- Literal original source and expanded baseline moments, not implementation lets.
-- Only w*g is assumed integrable. No assumed derivative, denominator-overlap,
-- bounded-g, candidate correctness or original D-branch equality premise.
theorem exact_source_contract {m : MeasurableSpace Ω} (hm : m ≤ m₀)
    (P : Measure[m₀] Ω) [IsProbabilityMeasure P]
    (w g s : Ω → ℝ) (hw : Measurable[m₀] w)
    {l K M : ℝ} (hl : 0 < l) (hK : 0 < K)
    (hwb : ∀ ω, l ≤ w ω ∧ w ω ≤ K)
    (hwg : Integrable (fun ω => w ω * g ω) P)
    (hM : 0 < M) (hs : Measurable[m₀] s)
    (hsb : ∀ ω, |s ω| ≤ M) (hsmean : ∫ ω, s ω ∂P = 0) :
    HasDerivAt
      (fun t : ℝ => ∫ ω,
        ((affinePath P s t)[fun u => w u * g u | m]) ω /
          ((affinePath P s t)[w | m]) ω ∂(affinePath P s t))
      (∫ ω, s ω * (P[fun u => w u * g u | m]) ω / (P[w | m]) ω +
        (P[fun u => w u * g u * s u | m]) ω / (P[w | m]) ω -
        (P[fun u => w u * g u | m]) ω *
          (P[fun u => w u * s u | m]) ω / ((P[w | m]) ω)^2 ∂P) 0 := by
  exact AutoEIF.PositiveWeightedMeanSource.hasDerivAt_positiveWeightedMean_affine
    hm P w g s hw hl hK hwb hwg hM hs hsb hsmean

-- The source identity is for EACH Q, with no probability, positivity,
-- integrability, common-null-set, or final source-equality assumption.
theorem every_measure_rescale_contract (Q : Measure[m₀] Ω)
    (m : MeasurableSpace Ω) (w g : Ω → ℝ) {K : ℝ} (hKzero : K ≠ 0) :
    (∫ ω, (Q[fun u => (w u / K) * g u | m]) ω /
      (Q[fun u => w u / K | m]) ω ∂Q) =
    ∫ ω, (Q[fun u => w u * g u | m]) ω / (Q[w | m]) ω ∂Q := by
  exact AutoEIF.PositiveWeightedMeanSource.integral_condExp_ratio_rescale Q m w g hKzero

end AutoEIF.PositiveWeightedMeanSourceContract
"""

_AUDIT = "import PositiveWeightedMeanSourceContract\n\n" + "\n".join(
    f"#print axioms {theorem}" for theorem in _THEOREMS) + "\n"
_MUTATIONS = {
    "frozen_conditional_weight": (
        "((affinePath P s t)[w | m]) ω ∂(affinePath P s t)",
        "(P[w | m]) ω ∂(affinePath P s t)",
    ),
    "frozen_outer_law": (
        "((affinePath P s t)[w | m]) ω ∂(affinePath P s t)",
        "((affinePath P s t)[w | m]) ω ∂P",
    ),
    "missing_denominator_correction": (
        "(P[fun u => w u * s u | m]) ω / ((P[w | m]) ω)^2",
        "(0 : ℝ) / ((P[w | m]) ω)^2",
    ),
    "wrong_denominator_power": (
        "/ ((P[w | m]) ω)^2 ∂P", "/ (P[w | m]) ω ∂P",
    ),
    "wrong_correction_sign": (
        "(P[fun u => w u * g u * s u | m]) ω / (P[w | m]) ω -",
        "(P[fun u => w u * g u * s u | m]) ω / (P[w | m]) ω +",
    ),
    "wrong_numerator_coefficient": (
        "(P[fun u => w u * g u * s u | m]) ω / (P[w | m]) ω -",
        "2 * (P[fun u => w u * g u * s u | m]) ω / (P[w | m]) ω -",
    ),
    "weakened_weight_lower_bound": (
        "(hwb : ∀ ω, l ≤ w ω ∧ w ω ≤ K)",
        "(hwb : ∀ ω, 0 ≤ w ω ∧ w ω ≤ K)",
    ),
    "rescale_allows_zero": ("(hKzero : K ≠ 0)", "(hKzero : 0 ≤ K)"),
}


def _mutated_contract(name):
    before, after = _MUTATIONS[name]
    assert _CONTRACT.count(before) == 1, (name, before)
    return _CONTRACT.replace(before, after).replace(
        _NAMESPACE, f"AutoEIF.PositiveWeightedMeanSourceMutation_{name}")


# Four observations, two conditioning fibers. Both outer masses and inner
# weighted moments vary. The weights are fixed in t, strictly positive, and >1.
_CELLS = (0, 0, 1, 1)
_P = (F(1, 8), F(3, 8), F(1, 4), F(1, 4))
_W = tuple(map(F, (2, 5, 3, 7)))
_G = tuple(map(F, (-1, 3, 2, 6)))
_S = tuple(map(F, (-3, -1, 1, 2)))


def _cell_moments(probabilities, weights):
    return tuple(tuple(sum((
        p * value for z, p, value in zip(_CELLS, probabilities, values) if z == cell
    ), F(0)) for values in (
        (F(1),) * 4, weights,
        tuple(w * g for w, g in zip(weights, _G)),
    )) for cell in (0, 1))


def _source(t, weights=_W):
    law = tuple(p * (1 + t * s) for p, s in zip(_P, _S))
    assert all(p > 0 for p in law) and sum(law) == 1
    moments = _cell_moments(law, weights)
    return sum((mass * numerator / denominator
                for mass, denominator, numerator in moments), F(0))


def _literal_source(t):
    # Independent hand-reduced functional; no conditional-expectation helper.
    return ((F(1, 2) - F(3, 4) * t) * (43 - 39 * t) / (17 - 21 * t)
            + (F(1, 2) + F(3, 4) * t) * (48 + 90 * t) / (10 + 17 * t))


def _product_ratio_rate(m0, m1, a0, a1, d0, d1):
    # Independent polynomial coefficient differentiation of m(t)*a(t)/d(t).
    numerator0 = m0 * a0
    numerator1 = m1 * a0 + m0 * a1
    return (numerator1 * d0 - numerator0 * d1) / d0**2


def test_positive_weighted_source_exact_finite_oracle():
    assert sum(_P) == 1 and sum((p * s for p, s in zip(_P, _S)), F(0)) == 0
    assert min(_W) == 2 and max(_W) == 7 and max(map(abs, _S)) == 3
    assert _source(F(0)) == F(623, 170)
    for t in (F(-1, 8), F(-1, 16), F(0), F(1, 16), F(1, 8)):
        assert abs(t) < F(1, 3)
        assert _source(t) == _literal_source(t)
        for bound in (F(7), F(14)):
            assert _source(t, tuple(w / bound for w in _W)) == _source(t)

    # Derivative of the independently reduced rational functional.
    direct = (_product_ratio_rate(F(1, 2), F(-3, 4), F(43), F(-39), F(17), F(-21))
              + _product_ratio_rate(F(1, 2), F(3, 4), F(48), F(90), F(10), F(17)))
    # Independently evaluate the literal theorem's conditional moments atomwise.
    moments = _cell_moments(_P, _W)
    outer = numerator_term = correction = wrong_power = F(0)
    for cell, (mass, raw_d, raw_a) in enumerate(moments):
        a, d = raw_a / mass, raw_d / mass
        b = sum((p * w * g * s for z, p, w, g, s in
                 zip(_CELLS, _P, _W, _G, _S) if z == cell), F(0)) / mass
        c = sum((p * w * s for z, p, w, s in
                 zip(_CELLS, _P, _W, _S) if z == cell), F(0)) / mass
        outer += sum((p * s * a / d for z, p, s in
                      zip(_CELLS, _P, _S) if z == cell), F(0))
        numerator_term += mass * b / d
        correction += mass * a * c / d**2
        wrong_power += mass * a * c / d
        assert c != 0 and b * d - a * c != 0
    expected = outer + numerator_term - correction
    assert direct == expected == F(73353, 28900) != 0
    assert outer == F(579, 340) != 0
    assert numerator_term - correction == F(12069, 14450) != 0
    mutants = {
        "frozen_conditional_weight": numerator_term,
        "frozen_conditional_moments": outer,
        "frozen_outer_law": numerator_term - correction,
        "missing_denominator_correction": outer + numerator_term,
        "wrong_denominator_power": outer + numerator_term - wrong_power,
        "wrong_correction_sign": outer + numerator_term + correction,
        "wrong_numerator_coefficient": outer + 2 * numerator_term - correction,
        "wrong_total_sign": -expected,
    }
    for name, rate in mutants.items():
        assert rate != expected, (name, rate)


@pytest.fixture(scope="module")
def weighted_kernel(tmp_path_factory, request):
    """Compile the positive once; every mutation depends on this actual result."""
    root = tmp_path_factory.mktemp("positive_weighted_source").resolve()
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
                assert not source.is_symlink(), f"symlinked evidence source: {source}"
                if not source.is_file() or source.suffix not in (".lean", ".txt", ".json"):
                    continue
                relative = source.relative_to(root)
                target = destination / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, target)
                record["files"][str(relative)] = _digest(target)
            record["status"] = "RETAINED"
            manifest.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")

        request.addfinalizer(retain)
    report, boundary, lean_path = _check_positive(root)
    shutil.copyfile(root / "receipt.json", root / "positive_receipt.json")
    return root, report, boundary, lean_path


def _check_positive(root):
    assert DEFAULT_CONFIG.available(), "REQUIRE_LEAN=1 requires pinned Lean dependencies"
    package = root / "AutoEIF"
    package.mkdir()
    sources = []
    for name in (*_DEPENDENCIES, _HELPER):
        source = _REPO / "lean/proofs" / f"{name}.lean"
        target = package / f"{name}.lean"
        target.write_bytes(source.read_bytes())
        sources.append(target)
    assert _digest(sources[-1]) == _EXPECTED_HELPER_SHA256, "weighted helper source drift"
    witness = root / "PositiveWeightedMeanSourceContract.lean"
    witness.write_text(_CONTRACT, encoding="utf-8")
    audit = root / "PositiveWeightedMeanSourceAudit.lean"
    audit.write_text(_AUDIT, encoding="utf-8")
    external_path = DEFAULT_CONFIG.lean_path()
    lean_path = str(root) + os.pathsep + external_path
    boundary = containment.probe(containment.lean_ro_paths(
        DEFAULT_CONFIG.lean_exe, external_path))
    report = {
        "scope": "POSITIVE_FIXED_WEIGHT_MOVING_CONDITIONAL_RATIO_SOURCE_COMPONENT_ONLY",
        "original_source_cases_accepted": [],
        "original_D01_D03_branch_identity_proved": False,
        "moving_inner_child_D02_proved": False,
        "all_QMD_or_EIF_claim": False,
        "audit_qualification": "DIRECT_TRUSTED_SOURCE_AXIOM_LISTING_ONLY",
        "complete": False, "phase": "ENVIRONMENT", "theorems": _THEOREMS,
        "source_sha256": {path.name: _digest(path) for path in sources},
        "test_source_sha256": _digest(Path(__file__).resolve()),
        "compile_utilities_sha256": _digest(_REPO / "tests/test_joined_condexp_integrable_path.py"),
        "witness_source_sha256": _digest(witness), "audit_source_sha256": _digest(audit),
        "lean_executable": str(DEFAULT_CONFIG.lean_exe), "lean_path": lean_path,
        "contained": boundary.available, "containment": boundary.mechanism,
        "containment_reason": boundary.reason,
        "compiled_external_dependencies_authenticated": False, "stages": {},
    }
    _save(root, report)
    assert boundary.available or boundary.allowed_uncontained, boundary.reason
    # No external AutoEIF module may silently shadow the five fresh sources.
    for entry in DEFAULT_CONFIG.lean_path_entries():
        for name in (*_DEPENDENCIES, _HELPER):
            cached = entry / "AutoEIF" / f"{name}.olean"
            assert not cached.exists(), f"unexpected external source-component cache: {cached}"
    options = {"lean_path": lean_path, "boundary": boundary, "report": report}
    for source in sources:
        _compile(root, source, label=source.stem, timeout=1200, **options)
    _compile(root, witness, label="contract", timeout=300, **options)
    audited = _compile(root, audit, label="audit", timeout=300, **options)
    transcript = audited.stdout + "\n" + audited.stderr
    report["axioms"] = {}
    for theorem in _THEOREMS:
        axioms = parse_axioms(transcript, theorem)
        report["axioms"][theorem] = axioms
        _save(root, report)
        assert axioms is not None, f"missing or ambiguous elaborated axiom audit: {theorem}"
        assert set(axioms) <= STANDARD_AXIOMS, (theorem, axioms)
    report.update(complete=True, phase="COMPLETE", positive_passed=True)
    _save(root, report)
    return report, boundary, lean_path


@pytest.mark.skipif(os.environ.get("REQUIRE_LEAN") != "1",
                    reason="explicit REQUIRE_LEAN=1 positive fixed-weight source gate")
@pytest.mark.slow
def test_real_lean_positive_weighted_mean_source_contract(weighted_kernel):
    _, report, _, _ = weighted_kernel
    assert report["complete"] and report["positive_passed"]


@pytest.mark.skipif(os.environ.get("REQUIRE_LEAN") != "1",
                    reason="explicit REQUIRE_LEAN=1 positive-first wrong-source gate")
@pytest.mark.slow
@pytest.mark.parametrize("mutation", tuple(_MUTATIONS))
def test_real_lean_positive_weighted_mean_source_wrong_contract(weighted_kernel, mutation):
    root, positive, boundary, lean_path = weighted_kernel
    assert positive["complete"] and positive["positive_passed"]
    report = copy.deepcopy(positive)
    source = root / f"PositiveWeightedMeanSourceMutation_{mutation}.lean"
    source.write_text(_mutated_contract(mutation), encoding="utf-8")
    label = f"mutation_{mutation}"
    report.update(complete=False, phase="MUTATION", mutation=mutation,
                  mutation_source_sha256=_digest(source))
    _save(root, report)
    try:
        with pytest.raises(AssertionError, match=f"{label}: Lean exit 1"):
            _compile(root, source, label=label, timeout=300, lean_path=lean_path,
                     boundary=boundary, report=report)
        stage = report["stages"][label]
        assert stage["status"] == "COMPILE_FAILED" and stage["returncode"] == 1
        assert stage["olean_sha256"] is None
        transcript = (root / f"{label}.stdout.txt").read_text(encoding="utf-8") + "\n"
        transcript += (root / f"{label}.stderr.txt").read_text(encoding="utf-8")
        assert "type mismatch" in transcript.lower(), transcript
        for setup_failure in ("does not exist", "unknown identifier", "unknown module",
                              "unexpected token", "unsolved goals", "sorryAx"):
            assert setup_failure.lower() not in transcript.lower(), transcript
        report.update(complete=True, phase="EXPECTED_MUTATION_REJECTION",
                      mutation_status="REJECTED_TYPE_MISMATCH")
        _save(root, report)
    finally:
        shutil.copyfile(root / "receipt.json", root / f"{label}.receipt.json")
