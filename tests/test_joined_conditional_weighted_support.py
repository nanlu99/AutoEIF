"""Independent conditional support component tests.

No source identity or derivative of the original binary-branch inputs, no
moving-inner-child result, no candidate correctness, efficiency, or compiled-dependency authentication is established here. Total
real division is an algebraic convention after zero support, never permission
to define an otherwise undefined statistical target. No g-L1/L2 or overlap
premise is introduced. The finite oracle shares no AutoEIF compiler code.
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
_HELPER = "ConditionalWeightedSupport"
_EXPECTED_HELPER_SHA256 = "f8771171bc62cade858e742380fa3593659d6de5e0589b8ee2f839597329e0d4"
_NAMESPACE = "AutoEIF.ConditionalWeightedSupportContract"
_THEOREMS = (
    "AutoEIF.ConditionalWeightedSupport.condExp_mul_eq_zero_on_condExp_zero",
    "AutoEIF.ConditionalWeightedSupport.condExp_mul_eq_condExp_mul_div",
    f"{_NAMESPACE}.zero_support_contract",
    f"{_NAMESPACE}.safe_cancellation_contract",
)

# Independent expanded propositions, with actual weight/product integrability
# and nonnegativity premises. Neither source equality nor a conclusion is assumed.
_CONTRACT = r"""import AutoEIF.ConditionalWeightedSupport

open MeasureTheory

namespace AutoEIF.ConditionalWeightedSupportContract

variable {Ω : Type*} {m₀ : MeasurableSpace Ω}

theorem zero_support_contract {m : MeasurableSpace Ω} (hm : m ≤ m₀)
    (Q : Measure[m₀] Ω) [IsFiniteMeasure Q]
    (I g : Ω → ℝ) (hI : Integrable I Q)
    (hInonneg : ∀ᵐ ω ∂Q, 0 ≤ I ω)
    (hIg : Integrable (fun ω => I ω * g ω) Q) :
    ∀ᵐ ω ∂Q, (Q[I | m]) ω = 0 →
      (Q[fun x => I x * g x | m]) ω = 0 := by
  exact AutoEIF.ConditionalWeightedSupport.condExp_mul_eq_zero_on_condExp_zero
    hm Q I g hI hInonneg hIg

theorem safe_cancellation_contract {m : MeasurableSpace Ω} (hm : m ≤ m₀)
    (Q : Measure[m₀] Ω) [IsFiniteMeasure Q]
    (I g : Ω → ℝ) (hI : Integrable I Q)
    (hInonneg : ∀ᵐ ω ∂Q, 0 ≤ I ω)
    (hIg : Integrable (fun ω => I ω * g ω) Q) :
    Q[fun x => I x * g x | m] =ᵐ[Q]
      fun ω => (Q[I | m]) ω *
        ((Q[fun x => I x * g x | m]) ω / (Q[I | m]) ω) := by
  exact AutoEIF.ConditionalWeightedSupport.condExp_mul_eq_condExp_mul_div
    hm Q I g hI hInonneg hIg

end AutoEIF.ConditionalWeightedSupportContract
"""

_AUDIT = "import ConditionalWeightedSupportContract\n\n" + "\n".join(
    f"#print axioms {theorem}" for theorem in _THEOREMS) + "\n"
_MUTATIONS = {
    "signed_weights_allowed": (
        "(hInonneg : ∀ᵐ ω ∂Q, 0 ≤ I ω)",
        "(hInonneg : ∀ᵐ ω ∂Q, I ω ≤ 1)", 2,
    ),
    "outcome_L1_replaces_weight_L1": (
        "(hI : Integrable I Q)", "(hI : Integrable g Q)", 2,
    ),
    "unweighted_zero_support": (
        "(Q[fun x => I x * g x | m]) ω = 0 := by",
        "(Q[g | m]) ω = 0 := by", 1,
    ),
    "reversed_zero_support": (
        "∀ᵐ ω ∂Q, (Q[I | m]) ω = 0 →\n"
        "      (Q[fun x => I x * g x | m]) ω = 0 := by",
        "∀ᵐ ω ∂Q, (Q[fun x => I x * g x | m]) ω = 0 →\n"
        "      (Q[I | m]) ω = 0 := by", 1,
    ),
    "missing_cancellation_multiplier": (
        "fun ω => (Q[I | m]) ω *\n"
        "        ((Q[fun x => I x * g x | m]) ω / (Q[I | m]) ω) := by",
        "fun ω =>\n"
        "        ((Q[fun x => I x * g x | m]) ω / (Q[I | m]) ω) := by", 1,
    ),
    "wrong_cancellation_divisor": (
        "/ (Q[I | m]) ω) := by", "/ (1 + (Q[I | m]) ω)) := by", 1,
    ),
}


def _mutated_contract(name):
    before, after, count = _MUTATIONS[name]
    assert _CONTRACT.count(before) == count, (name, before)
    return _CONTRACT.replace(before, after).replace(
        _NAMESPACE, f"AutoEIF.ConditionalWeightedSupportMutation_{name}")


def _conditional(law, cells, values):
    """Exact finite conditional means on cells of strictly positive mass."""
    assert len(law) == len(cells) == len(values)
    assert all(p > 0 for p in law)
    return tuple(
        sum((p * v for p, z, v in zip(law, cells, values) if z == cell), F(0))
        / sum((p for p, z in zip(law, cells) if z == cell), F(0))
        for cell in cells
    )


def _total_divide(numerator, denominator):
    # An algebraic convention, not a statistical target definition.
    return numerator / denominator if denominator else F(0)


@pytest.mark.parametrize("total_mass", (F(1), F(3)))
def test_exact_finite_zero_support_and_safe_cancellation(total_mass):
    # Zero-weight cell0, nonzero selected mean on cell1, and signed-outcome
    # cancellation on cell2. Nonunit mass tests the finite-Q scope as well.
    cells = (0, 0, 1, 1, 2, 2)
    law = tuple(total_mass * p for p in (F(1, 8),) * 4 + (F(1, 4),) * 2)
    weights = tuple(map(F, (0, 0, 1, 3, 2, 2)))
    outcomes = tuple(map(F, (-5, 9, -3, 5, -7, 7)))
    assert sum(law) == total_mass and min(weights) == 0
    assert min(outcomes) < 0 < max(outcomes)
    denominator = _conditional(law, cells, weights)
    numerator = _conditional(law, cells, tuple(
        w * g for w, g in zip(weights, outcomes)))
    unweighted = _conditional(law, cells, outcomes)
    assert denominator == tuple(map(F, (0, 0, 2, 2, 2, 2)))
    assert numerator == tuple(map(F, (0, 0, 6, 6, 0, 0)))
    assert unweighted[0] == 2 != numerator[0]
    assert numerator[-1] == 0 and denominator[-1] != 0
    assert all(d != 0 or n == 0 for d, n in zip(denominator, numerator))
    quotient = tuple(_total_divide(n, d) for n, d in zip(numerator, denominator))
    assert quotient == tuple(map(F, (0, 0, 3, 3, 0, 0)))
    assert tuple(d * q for d, q in zip(denominator, quotient)) == numerator
    assert quotient != numerator
    assert tuple(d * _total_divide(n, 1 + d)
                 for n, d in zip(numerator, denominator)) != numerator


def test_signed_weight_counterexample_requires_nonnegativity():
    # Fair two atoms, trivial conditioning: E[I]=0 but E[I*g]=1.
    # Everything is integrable and I<=1 holds; nonnegativity fails.
    law, cells = (F(1, 2), F(1, 2)), (0, 0)
    weights = outcomes = (F(1), F(-1))
    assert all(w <= 1 for w in weights) and not all(w >= 0 for w in weights)
    denominator = _conditional(law, cells, weights)
    numerator = _conditional(law, cells, tuple(
        w * g for w, g in zip(weights, outcomes)))
    assert denominator == (F(0), F(0)) and numerator == (F(1), F(1))
    assert tuple(d * _total_divide(n, d)
                 for n, d in zip(numerator, denominator)) != numerator


@pytest.fixture(scope="module")
def support_kernel(tmp_path_factory, request):
    """All mutations depend on the same fresh positive and axiom audit."""
    root = tmp_path_factory.mktemp("conditional_weighted_support").resolve()
    _save(root, {"phase": "SETUP", "complete": False, "stages": {}})
    configured = artifact_dir(__file__)
    if configured:
        destination = Path(configured)
        assert destination.is_absolute() and ".." not in destination.parts
        assert destination != Path("/") and destination.parent.is_dir()
        for path in (destination, *destination.parents):
            assert not path.is_symlink(), f"symlinked retention path: {path}"
        destination.mkdir()  # Exclusive: never overwrite retained evidence.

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
    source = _REPO / "lean/proofs" / f"{_HELPER}.lean"
    helper = package / f"{_HELPER}.lean"
    helper.write_bytes(source.read_bytes())
    assert _digest(helper) == _EXPECTED_HELPER_SHA256, "conditional support helper source drift"
    witness = root / "ConditionalWeightedSupportContract.lean"
    witness.write_text(_CONTRACT, encoding="utf-8")
    audit = root / "ConditionalWeightedSupportAudit.lean"
    audit.write_text(_AUDIT, encoding="utf-8")
    external_path = DEFAULT_CONFIG.lean_path()
    lean_path = str(root) + os.pathsep + external_path
    boundary = containment.probe(containment.lean_ro_paths(
        DEFAULT_CONFIG.lean_exe, external_path))
    report = {
        "scope": "NONNEGATIVE_WEIGHT_CONDITIONAL_ZERO_SUPPORT_COMPONENT_ONLY",
        "original_source_cases_accepted": [],
        "original_D01_D03_branch_identity_proved": False,
        "original_D01_D03_derivative_proved": False,
        "moving_inner_child_D02_proved": False,
        "candidate_or_efficiency_claim": False,
        "totalized_quotient_defines_statistical_target": False,
        "audit_qualification": "DIRECT_TRUSTED_SOURCE_AXIOM_LISTING_ONLY",
        "complete": False, "phase": "ENVIRONMENT", "theorems": _THEOREMS,
        "source_sha256": {helper.name: _digest(helper)},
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
    for entry in DEFAULT_CONFIG.lean_path_entries():
        cached = entry / "AutoEIF" / f"{_HELPER}.olean"
        assert not cached.exists(), f"unexpected external support helper cache: {cached}"
    options = {"lean_path": lean_path, "boundary": boundary, "report": report}
    _compile(root, helper, label="helper", timeout=1200, **options)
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
                    reason="explicit REQUIRE_LEAN=1 frozen conditional support gate")
@pytest.mark.slow
def test_real_lean_conditional_weighted_support_contract(support_kernel):
    _, report, _, _ = support_kernel
    assert report["complete"] and report["positive_passed"]


@pytest.mark.skipif(os.environ.get("REQUIRE_LEAN") != "1",
                    reason="explicit REQUIRE_LEAN=1 positive-first support mutations")
@pytest.mark.slow
@pytest.mark.parametrize("mutation", tuple(_MUTATIONS))
def test_real_lean_conditional_weighted_support_wrong_contract(support_kernel, mutation):
    root, positive, boundary, lean_path = support_kernel
    assert positive["complete"] and positive["positive_passed"]
    report = copy.deepcopy(positive)
    source = root / f"ConditionalWeightedSupportMutation_{mutation}.lean"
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
        for failure in ("does not exist", "unknown identifier", "unknown module",
                        "unexpected token", "unsolved goals", "sorryAx"):
            assert failure.lower() not in transcript.lower(), transcript
        report.update(complete=True, phase="EXPECTED_MUTATION_REJECTION",
                      mutation_status="REJECTED_TYPE_MISMATCH")
        _save(root, report)
    finally:
        shutil.copyfile(root / "receipt.json", root / f"{label}.receipt.json")
