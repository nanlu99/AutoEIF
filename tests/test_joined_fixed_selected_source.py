"""Fixed external-law selected source: independent component contract first.

The original B07 numerical target is reused unchanged. A continuous covariate is not represented
by a finite grid. The Lean witness states a fixed external observation-space
measure absolutely continuous with respect to P; its coordinate/source bridge
is a separate obligation. This is not public route or candidate acceptance.
"""
from __future__ import annotations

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
_DEPENDENCIES = ("CondExpPath", "CondExpIntegrablePath", "SelectedRatioIntegral")
_THEOREM = "AutoEIF.FixedSelectedMeanPath.hasDerivAt_fixedSelectedMean_affine"
_WITNESS = "AutoEIF.FixedSelectedMeanContract.exact_contract"

_CONTRACT = r"""import AutoEIF.FixedSelectedMeanPath

open MeasureTheory
open scoped ENNReal
open AutoEIF.CondExpPath

namespace AutoEIF.FixedSelectedMeanContract

variable {Ω : Type*} {m₀ : MeasurableSpace Ω}

-- Q is fixed, including when t varies inside both conditional expectations.
-- Only the selected outcome is L1(P). The Q-envelope and overlap are explicit.
-- There is no derivative, source-target identity, candidate or L2 premise.
theorem exact_contract {m : MeasurableSpace Ω} (hm : m ≤ m₀)
    (P Q : Measure[m₀] Ω) [IsProbabilityMeasure P]
    (hQP : Q ≪ P) (I g s : Ω → ℝ)
    (hI : Measurable[m₀] I) (hIb : ∀ ω, 0 ≤ I ω ∧ I ω ≤ 1)
    (hIg : Integrable (fun ω => I ω * g ω) P)
    (hH : Integrable (P[fun ω => |I ω * g ω| | m]) Q)
    {ε M : ℝ} (hε : 0 < ε) (hM : 0 < M)
    (hD : ∀ᵐ ω ∂Q, ε ≤ (P[I | m]) ω)
    (hs : Measurable[m₀] s) (hsb : ∀ ω, |s ω| ≤ M)
    (hsmean : ∫ ω, s ω ∂P = 0) :
    let A := P[fun ω => I ω * g ω | m]
    let B := P[fun ω => I ω * g ω * s ω | m]
    let D := P[I | m]
    let C := P[fun ω => I ω * s ω | m]
    HasDerivAt
      (fun t : ℝ => ∫ ω,
        (((affinePath P s t)[fun x => I x * g x | m]) ω)
          / (((affinePath P s t)[I | m]) ω) ∂Q)
      (∫ ω, B ω / D ω - A ω * C ω / (D ω)^2 ∂Q) 0 := by
  exact AutoEIF.FixedSelectedMeanPath.hasDerivAt_fixedSelectedMean_affine
    hm P Q hQP I g s hI hIb hIg hH hε hM hD hs hsb hsmean

end AutoEIF.FixedSelectedMeanContract
"""

_AUDIT = f"""import FixedSelectedMeanContract

#print axioms {_THEOREM}
#print axioms {_WITNESS}
"""

# These alter the independently stated proposition, never the helper's text or
# its proof. Each attempts to apply the unchanged, freshly compiled theorem.
_MUTATION_REPLACEMENTS = {
    "moving_outer_term": ((
        "(∫ ω, B ω / D ω - A ω * C ω / (D ω)^2 ∂Q) 0 := by",
        "(∫ ω, s ω * A ω / D ω + B ω / D ω - A ω * C ω / (D ω)^2 ∂Q) 0 := by",
    ),),
    "omit_denominator_derivative": ((
        "(∫ ω, B ω / D ω - A ω * C ω / (D ω)^2 ∂Q) 0 := by",
        "(∫ ω, B ω / D ω ∂Q) 0 := by",
    ),),
    "wrong_selected_event": (
        ("(affinePath P s t)[fun x => I x * g x | m]",
         "(affinePath P s t)[fun x => (1 - I x) * g x | m]"),
        ("(affinePath P s t)[I | m]",
         "(affinePath P s t)[fun x => 1 - I x | m]"),
    ),
}


def _mutation_contract(mutation):
    source = _CONTRACT
    for before, after in _MUTATION_REPLACEMENTS[mutation]:
        assert source.count(before) == 1, (mutation, before)
        source = source.replace(before, after)
    assert source != _CONTRACT
    return source.replace("AutoEIF.FixedSelectedMeanContract",
                          "AutoEIF.FixedSelectedMeanMutation")


@pytest.fixture
def retained_fixed_selected_scratch(tmp_path, request):
    root = tmp_path.resolve()
    _save(root, {"phase": "SETUP", "complete": False, "stages": {}})
    configured = artifact_dir(__file__)
    if configured:
        destination = Path(configured)
        if hasattr(request.node, "callspec"):
            mutation = request.node.callspec.params["mutation"]
            assert mutation in _MUTATION_REPLACEMENTS
            destination = destination.with_name(f"{destination.name}-{mutation}")
        assert destination.is_absolute() and ".." not in destination.parts
        assert destination != Path("/") and destination.parent.is_dir()
        for path in (destination, *destination.parents):
            assert not path.is_symlink(), f"symlinked retention path: {path}"
        destination.mkdir()

        def retain():
            files = ["receipt.json", "AutoEIF/FixedSelectedMeanPath.lean",
                     "FixedSelectedMeanContract.lean", "FixedSelectedMeanAudit.lean",
                     "positive_receipt.json", "FixedSelectedMeanMutation.lean"]
            files += [f"AutoEIF/{name}.lean" for name in _DEPENDENCIES]
            files += [f"{stage}.{stream}.txt"
                      for stage in (*_DEPENDENCIES, "companion", "contract", "audit", "mutation")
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

        request.addfinalizer(retain)
    return root


def _check_fixed_selected_source_contract(root):
    """Compile the positive and audit before a mutation can count as evidence."""
    assert DEFAULT_CONFIG.available(), "REQUIRE_LEAN=1 needs pinned Lean dependencies"
    package = root / "AutoEIF"
    package.mkdir()
    dependencies = []
    for name in _DEPENDENCIES:
        path = package / f"{name}.lean"
        path.write_bytes((_REPO / "lean/proofs" / f"{name}.lean").read_bytes())
        dependencies.append(path)
    companion = package / "FixedSelectedMeanPath.lean"
    source = _REPO / "lean/proofs/FixedSelectedMeanPath.lean"
    if source.is_file():
        companion.write_bytes(source.read_bytes())
    witness = root / "FixedSelectedMeanContract.lean"
    witness.write_text(_CONTRACT, encoding="utf-8")
    audit = root / "FixedSelectedMeanAudit.lean"
    audit.write_text(_AUDIT, encoding="utf-8")
    external_path = DEFAULT_CONFIG.lean_path()
    lean_path = str(root) + os.pathsep + external_path
    boundary = containment.probe(containment.lean_ro_paths(
        DEFAULT_CONFIG.lean_exe, external_path))
    report = {
        "scope": "FIXED_EXTERNAL_MEASURE_SELECTED_CONDITIONAL_SOURCE_HELPER_ONLY",
        "audit_qualification": "DIRECT_TRUSTED_SOURCE_AXIOM_LISTING_ONLY",
        "complete": False, "phase": "ENVIRONMENT", "theorem": _THEOREM,
        "witness": _WITNESS,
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
    assert boundary.available or boundary.allowed_uncontained, boundary.reason
    for entry in DEFAULT_CONFIG.lean_path_entries():
        cached = entry / "AutoEIF/FixedSelectedMeanPath.olean"
        assert not cached.exists(), f"unexpected external helper cache: {cached}"
    options = {"lean_path": lean_path, "boundary": boundary, "report": report}
    for dependency in dependencies:
        _compile(root, dependency, label=dependency.stem, timeout=1200, **options)
    if companion.is_file():
        _compile(root, companion, label="companion", timeout=900, **options)
    # The contract must fail inside Lean, after the dependencies compile.
    _compile(root, witness, label="contract", timeout=300, **options)
    assert companion.is_file()
    audited = _compile(root, audit, label="audit", timeout=300, **options)
    transcript = audited.stdout + "\n" + audited.stderr
    report["axioms"] = {}
    for theorem in (_THEOREM, _WITNESS):
        axioms = parse_axioms(transcript, theorem)
        report["axioms"][theorem] = axioms
        _save(root, report)
        assert axioms is not None, f"missing or ambiguous axiom listing: {theorem}"
        assert set(axioms) <= STANDARD_AXIOMS, (theorem, axioms)
    report.update(complete=True, phase="COMPLETE")
    _save(root, report)
    return report, boundary, lean_path


@pytest.mark.skipif(os.environ.get("REQUIRE_LEAN") != "1",
                    reason="explicit REQUIRE_LEAN=1 fixed selected-source component gate")
@pytest.mark.slow
def test_real_lean_fixed_selected_source_contract(retained_fixed_selected_scratch):
    _check_fixed_selected_source_contract(retained_fixed_selected_scratch)


@pytest.mark.skipif(os.environ.get("REQUIRE_LEAN") != "1",
                    reason="explicit REQUIRE_LEAN=1 fixed selected-source mutation gate")
@pytest.mark.slow
@pytest.mark.parametrize("mutation", tuple(_MUTATION_REPLACEMENTS))
def test_real_lean_fixed_selected_wrong_contract(retained_fixed_selected_scratch, mutation):
    root = retained_fixed_selected_scratch
    report, boundary, lean_path = _check_fixed_selected_source_contract(root)
    shutil.copyfile(root / "receipt.json", root / "positive_receipt.json")
    source = root / "FixedSelectedMeanMutation.lean"
    source.write_text(_mutation_contract(mutation), encoding="utf-8")
    report.update(complete=False, phase="MUTATION", mutation=mutation,
                  positive_passed=True, mutation_source_sha256=_digest(source))
    _save(root, report)
    with pytest.raises(AssertionError, match="mutation: Lean exit 1"):
        _compile(root, source, label="mutation", timeout=300, lean_path=lean_path,
                 boundary=boundary, report=report)
    stage = report["stages"]["mutation"]
    assert stage["status"] == "COMPILE_FAILED" and stage["returncode"] == 1
    assert stage["olean_sha256"] is None
    transcript = (root / "mutation.stdout.txt").read_text(encoding="utf-8") + "\n"
    transcript += (root / "mutation.stderr.txt").read_text(encoding="utf-8")
    assert "type mismatch" in transcript.lower(), transcript
    assert "hasDerivAt_fixedSelectedMean_affine" in transcript, transcript
    for setup_failure in ("does not exist", "unknown identifier", "unknown module",
                          "unexpected token", "unsolved goals", "sorryAx"):
        assert setup_failure.lower() not in transcript.lower(), transcript
    report.update(complete=True, phase="EXPECTED_MUTATION_REJECTION",
                  mutation_status="REJECTED_TYPE_MISMATCH")
    _save(root, report)


def test_original_b07_target_fixed_law_and_selected_event_controls():
    """Exact source oracle, using the untouched benchmark's actual target."""
    from benchmarks.literature_eif.specs import B07_reference_population_mean_discrete as original

    plan = original._numeric()
    for law in plan.laws:
        def parts(event):
            return {
                x: (law.marginal_prob({"X": x}),
                    law.marginal_prob({"X": x, "R": event}),
                    law.expect(lambda o: o["Y"] * (o["X"] == x and o["R"] == event)))
                for x in law.values("X")
            }

        selected = parts(1)
        fixed = sum((original.G0[x] * n / d for x, (_, d, n) in selected.items()), F(0))
        actual_dsl_value = sum((p * (original.G0[x] / p) * n / d
                                for x, (p, d, n) in selected.items()), F(0))
        assert plan.psi(law) == fixed == actual_dsl_value
        assert all(p > 0 and d > 0 for p, d, _ in selected.values())

    # Controls on an explicit law avoid relying on random differences.
    # X=0,1; R=0,1; each cell is one outcome, weights sum to one.
    points = ((0, 0, 0), (0, 1, 2), (1, 0, 3), (1, 1, 8))
    weights = (F(1, 8), F(3, 8), F(1, 4), F(1, 4))
    q = {0: F(3, 4), 1: F(1, 4)}
    fixed = sum(q[x] * y for x, r, y in points if r == 1)
    wrong_event = sum(q[x] * y for x, r, y in points if r == 0)
    moving = sum(sum(p for (xx, _, _), p in zip(points, weights) if xx == x) * y
                 for x, r, y in points if r == 1)
    assert fixed == F(7, 2)
    assert wrong_event != fixed and moving != fixed


def test_original_b07_exact_derivative_separates_contract_mutations():
    """Exact cell quotient rule, independent of the helper and compiled EIF.

    Each X/R cell has two outcomes. Thus the selected conditional mean really
    moves. Q is the ORIGINAL B07 table, and the complete path target is checked
    against the original NumericPlan.psi at two legal nonzero path times.
    Those checks are exact identities, not a finite-difference derivative.
    """
    from benchmarks.literature_eif.harness.dgp import FiniteLaw
    from benchmarks.literature_eif.specs import B07_reference_population_mean_discrete as original

    atoms = tuple((F(x), F(r), F(x + 2 * r + 2 * k))
                  for x in range(3) for r in range(2) for k in range(2))
    law = FiniteLaw(("X", "R", "Y"), atoms, (F(1, 12),) * 12,
                    "fixed-Q selected-source mutation discriminator")

    def score(o):
        x, r, y = o["X"], o["R"], o["Y"]
        return x - 1 + x * (r - F(1, 2)) + r * (y - x - 2 * r - 1)

    assert law.expect(score) == 0
    assert max(abs(score(o)) for o, _ in law.support()) == 3

    def coefficients(event):
        cells = {}
        for x in law.values("X"):
            cell = [(o, p) for o, p in law.support() if o["X"] == x]
            selected = [(o, p) for o, p in cell if o["R"] == event]
            d = sum((p for _, p in selected), F(0))
            n = sum((p * o["Y"] for o, p in selected), F(0))
            c = sum((p * score(o) for o, p in selected), F(0))
            b = sum((p * o["Y"] * score(o) for o, p in selected), F(0))
            mass = sum((p for _, p in cell), F(0))
            mass_slope = sum((p * score(o) for o, p in cell), F(0))
            assert mass > 0 and d / mass == F(1, 2)
            cells[x] = (d, n, c, b, mass, mass_slope)
        return cells

    selected = coefficients(1)

    def rate(cells):
        return sum((original.G0[x] * (b * d - n * c) / d ** 2
                    for x, (d, n, c, b, _, _) in cells.items()), F(0))

    correct = rate(selected)
    added_outer = sum((original.G0[x] * (mass_slope / mass) * n / d
                       for x, (d, n, _, _, mass, mass_slope) in selected.items()), F(0))
    missing_denominator = sum((original.G0[x] * b / d
                              for x, (d, _, _, b, _, _) in selected.items()), F(0))
    wrong_event = rate(coefficients(0))
    assert correct == 1
    assert correct + added_outer == F(3, 4)
    assert missing_denominator == F(5, 2)
    assert wrong_event == 0
    assert len({correct, correct + added_outer, missing_denominator, wrong_event}) == 4

    plan = original._numeric()
    assert plan.psi(law) == F(15, 4)
    for t in (F(-1, 12), F(1, 12)):
        tilted = law.tilt(score, t)
        exact_path = sum((original.G0[x] * (n + t * b) / (d + t * c)
                          for x, (d, n, c, b, _, _) in selected.items()), F(0))
        assert all(d + t * c > 0 for d, _, c, _, _, _ in selected.values())
        assert plan.psi(tilted) == exact_path
