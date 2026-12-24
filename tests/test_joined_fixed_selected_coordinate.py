"""Independent fixed-coordinate source identities; no derivative/EIF claim.

Execute only with the pinned Lean environment. The explicit
propositions retain the moving argument law, fixed external coordinate law,
fixed baseline lift, original coordinate fibers, and zero-reference-mass OTHER.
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
_DEPENDENCIES = (
    "CondExpPath", "PsiDeriv", "CondExpFixedWeight", "FiniteFixedLawLift",
    "FiniteConditionalFixedLaw", "FiniteReferenceCells",
)
_HELPER = "FixedSelectedCoordinatePath"
_NAMESPACE = "AutoEIF.FixedSelectedCoordinateContract"
_THEOREMS = (
    "AutoEIF.FixedSelectedCoordinatePath.selected_source_equalities_affine",
    "AutoEIF.FixedSelectedCoordinatePath.coordinateSelectedMean_literal_source",
    "AutoEIF.FiniteReferenceCells.literalLaw_mass_none",
    "AutoEIF.FiniteReferenceCells.observationWeight_other",
    *tuple(f"{_NAMESPACE}.{name}" for name in (
        "weighted_to_coordinate", "coordinate_to_conditional",
        "literal_original_fibers", "other_zero_mass", "other_zero_weight")),
)

_CONTRACT = r"""import AutoEIF.FixedSelectedCoordinatePath

open MeasureTheory
open scoped ENNReal BigOperators
open AutoEIF.CondExpPath AutoEIF.FiniteFixedLawLift
open AutoEIF.FixedSelectedCoordinatePath AutoEIF.FiniteReferenceCells

namespace AutoEIF.FixedSelectedCoordinateContract

variable {Ω C : Type*} [MeasurableSpace Ω] [MeasurableSpace C]
  [Fintype C] [MeasurableSingletonClass C]

-- The weight's marginal, both selected-cell moments and outer measure use P_t.
theorem weighted_to_coordinate (P : Measure Ω) (Q : Measure C)
    [IsProbabilityMeasure P] [IsProbabilityMeasure Q]
    {X : Ω → C} (hX : Measurable X)
    (hoverlap : ∀ c, 0 < Q {c} → 0 < (P.map X) {c})
    (I g s : Ω → ℝ) (hI : Measurable I)
    (hIb : ∀ ω, 0 ≤ I ω ∧ I ω ≤ 1)
    (hIg : Integrable (fun ω => I ω * g ω) P)
    {M : ℝ} (hM : 0 < M) (hs : Measurable s) (hsb : ∀ ω, |s ω| ≤ M)
    (hsmean : ∫ ω, s ω ∂P = 0) {t : ℝ} (ht : |t| < 1 / M) :
    (∫ ω, ((Q {X ω}).toReal /
        (((affinePath P s t).map X) {X ω}).toReal) *
      ((∫ u in X ⁻¹' {X ω}, I u * g u ∂(affinePath P s t)) /
        (∫ u in X ⁻¹' {X ω}, I u ∂(affinePath P s t)))
      ∂(affinePath P s t)) =
    ∫ c, ((∫ u in X ⁻¹' {c}, I u * g u ∂(affinePath P s t)) /
      (∫ u in X ⁻¹' {c}, I u ∂(affinePath P s t))) ∂Q := by
  simpa only [densityRatioSelectedMean, coordinateSelectedMean,
    selectedCellMean, observationWeight, coordinateWeight] using
    (selected_source_equalities_affine P Q hX hoverlap I g s hI hIb hIg
      hM hs hsb hsmean ht).1

-- Same baseline lift for every t. Qother and W are independent wrong objects.
-- No source equality, final derivative, candidate or selected positivity premise.
theorem coordinate_to_conditional (P : Measure Ω) (Q Qother : Measure C)
    [IsProbabilityMeasure P] [IsProbabilityMeasure Q]
    [IsProbabilityMeasure Qother] (W : Ω → C)
    {X : Ω → C} (hX : Measurable X)
    (hoverlap : ∀ c, 0 < Q {c} → 0 < (P.map X) {c})
    (I g s : Ω → ℝ) (hI : Measurable I)
    (hIb : ∀ ω, 0 ≤ I ω ∧ I ω ≤ 1)
    (hIg : Integrable (fun ω => I ω * g ω) P)
    {M : ℝ} (hM : 0 < M) (hs : Measurable s) (hsb : ∀ ω, |s ω| ≤ M)
    (hsmean : ∫ ω, s ω ∂P = 0) {t : ℝ} (ht : |t| < 1 / M) :
    (∫ c, ((∫ u in X ⁻¹' {c}, I u * g u ∂(affinePath P s t)) /
      (∫ u in X ⁻¹' {c}, I u ∂(affinePath P s t))) ∂Q) =
    ∫ ω, ((affinePath P s t)[fun u => I u * g u |
        MeasurableSpace.comap X inferInstance]) ω /
      ((affinePath P s t)[I | MeasurableSpace.comap X inferInstance]) ω
      ∂(liftedLaw P Q X) := by
  simpa only [coordinateSelectedMean, selectedCellMean] using
    (selected_source_equalities_affine P Q hX hoverlap I g s hI hIb hIg
      hM hs hsb hsmean ht).2

-- Original X fibers, no finite-range or equality-of-sigma-algebras premise.
theorem literal_original_fibers (μ : Measure Ω) {n : ℕ}
    {q : Fin n → ℝ} (hq : ∀ i, 0 ≤ q i) (hsum : ∑ i, q i = 1)
    {level : Fin n → ℝ} (hlevel : Function.Injective level) (X I g : Ω → ℝ) :
    (∫ c, ((∫ ω in (classifier level X) ⁻¹' {c}, I ω * g ω ∂μ) /
      (∫ ω in (classifier level X) ⁻¹' {c}, I ω ∂μ)) ∂literalLaw q) =
    ∑ i, q i * ((∫ ω in X ⁻¹' {level i}, I ω * g ω ∂μ) /
      (∫ ω in X ⁻¹' {level i}, I ω ∂μ)) := by
  simpa only [coordinateSelectedMean, selectedCellMean] using
    coordinateSelectedMean_literal_source μ hq hsum hlevel X I g

theorem other_zero_mass {n : ℕ} (q : Fin n → ℝ) :
    literalLaw q {none} = 0 := by
  exact literalLaw_mass_none q

theorem other_zero_weight (P : Measure Ω) {n : ℕ}
    (q : Fin n → ℝ) (level : Fin n → ℝ) (X : Ω → ℝ) (ω : Ω)
    (hother : ∀ i, X ω ≠ level i) :
    observationWeight P (literalLaw q) (classifier level X) ω = 0 := by
  exact observationWeight_other P q level X ω hother

end AutoEIF.FixedSelectedCoordinateContract
"""

_AUDIT = "import FixedSelectedCoordinateContract\n\n" + "\n".join(
    f"#print axioms {theorem}" for theorem in _THEOREMS) + "\n"
_MUTATIONS = {
    "wrong_external_reference": (
        ("∂(liftedLaw P Q X) := by", "∂(liftedLaw P Qother X) := by"),
    ),
    "wrong_selected_event": (
        ("[fun u => I u * g u |", "[fun u => (1 - I u) * g u |"),
        ("[I | MeasurableSpace.comap X inferInstance]",
         "[fun u => 1 - I u | MeasurableSpace.comap X inferInstance]"),
    ),
    "wrong_conditioning": (
        ("MeasurableSpace.comap X inferInstance", "MeasurableSpace.comap W inferInstance"),
    ),
}


def _mutation_contract(mutation):
    source = _CONTRACT
    for before, after in _MUTATIONS[mutation]:
        expected = 2 if mutation == "wrong_conditioning" else 1
        assert source.count(before) == expected, (mutation, before)
        source = source.replace(before, after)
    assert source != _CONTRACT
    return source.replace(_NAMESPACE, "AutoEIF.FixedSelectedCoordinateMutation")


@pytest.fixture
def retained_coordinate_scratch(tmp_path, request):
    root = tmp_path.resolve()
    _save(root, {"phase": "SETUP", "complete": False, "stages": {}})
    configured = artifact_dir(__file__)
    if configured:
        destination = Path(configured)
        if hasattr(request.node, "callspec"):
            mutation = request.node.callspec.params["mutation"]
            assert mutation in _MUTATIONS
            destination = destination.with_name(f"{destination.name}-{mutation}")
        assert destination.is_absolute() and ".." not in destination.parts
        assert destination != Path("/") and destination.parent.is_dir()
        for path in (destination, *destination.parents):
            assert not path.is_symlink(), f"symlinked retention path: {path}"
        destination.mkdir()

        def retain():
            files = ["receipt.json", "positive_receipt.json",
                     "FixedSelectedCoordinateContract.lean", "FixedSelectedCoordinateAudit.lean",
                     "FixedSelectedCoordinateMutation.lean"]
            files += [f"AutoEIF/{name}.lean" for name in (*_DEPENDENCIES, _HELPER)]
            files += [f"{stage}.{stream}.txt"
                      for stage in (*_DEPENDENCIES, "companion", "contract", "audit", "mutation")
                      for stream in ("stdout", "stderr")]
            record = {"status": "COPYING", "scratch": str(root), "files": {}}
            manifest = destination / "retention.json"
            manifest.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
            for relative in files:
                source = root / relative
                assert not source.is_symlink(), f"symlinked evidence source: {source}"
                if source.is_file():
                    target = destination / relative
                    target.parent.mkdir(exist_ok=True)
                    shutil.copyfile(source, target)
                    record["files"][relative] = _digest(target)
            record["status"] = "RETAINED"
            manifest.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")

        request.addfinalizer(retain)
    return root


def _check_coordinate_contract(root):
    assert DEFAULT_CONFIG.available(), "REQUIRE_LEAN=1 needs pinned Lean dependencies"
    package = root / "AutoEIF"
    package.mkdir()
    dependencies = []
    for name in _DEPENDENCIES:
        target = package / f"{name}.lean"
        target.write_bytes((_REPO / "lean/proofs" / f"{name}.lean").read_bytes())
        dependencies.append(target)
    companion = package / f"{_HELPER}.lean"
    original = _REPO / "lean/proofs" / f"{_HELPER}.lean"
    if original.is_file():
        companion.write_bytes(original.read_bytes())
    witness = root / "FixedSelectedCoordinateContract.lean"
    witness.write_text(_CONTRACT, encoding="utf-8")
    audit = root / "FixedSelectedCoordinateAudit.lean"
    audit.write_text(_AUDIT, encoding="utf-8")
    external_path = DEFAULT_CONFIG.lean_path()
    lean_path = str(root) + os.pathsep + external_path
    boundary = containment.probe(containment.lean_ro_paths(
        DEFAULT_CONFIG.lean_exe, external_path))
    report = {
        "scope": "FIXED_FINITE_COORDINATE_SELECTED_SOURCE_IDENTITIES_ONLY",
        "audit_qualification": "DIRECT_TRUSTED_SOURCE_AXIOM_LISTING_ONLY",
        "complete": False, "phase": "ENVIRONMENT", "theorems": _THEOREMS,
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
        cached = entry / f"AutoEIF/{_HELPER}.olean"
        assert not cached.exists(), f"unexpected external helper cache: {cached}"
    options = {"lean_path": lean_path, "boundary": boundary, "report": report}
    for dependency in dependencies:
        _compile(root, dependency, label=dependency.stem, timeout=1200, **options)
    if companion.is_file():
        _compile(root, companion, label="companion", timeout=900, **options)
    _compile(root, witness, label="contract", timeout=300, **options)
    assert companion.is_file(), "positive requires frozen helper source"
    audited = _compile(root, audit, label="audit", timeout=300, **options)
    transcript = audited.stdout + "\n" + audited.stderr
    report["axioms"] = {}
    for theorem in _THEOREMS:
        axioms = parse_axioms(transcript, theorem)
        report["axioms"][theorem] = axioms
        _save(root, report)
        assert axioms is not None, f"missing or ambiguous axiom listing: {theorem}"
        assert set(axioms) <= STANDARD_AXIOMS, (theorem, axioms)
    report.update(complete=True, phase="COMPLETE")
    _save(root, report)
    return report, boundary, lean_path


@pytest.mark.skipif(os.environ.get("REQUIRE_LEAN") != "1",
                    reason="explicit REQUIRE_LEAN=1 fixed-coordinate selected-source gate")
@pytest.mark.slow
def test_real_lean_fixed_selected_coordinate_contract(retained_coordinate_scratch):
    _check_coordinate_contract(retained_coordinate_scratch)


@pytest.mark.skipif(os.environ.get("REQUIRE_LEAN") != "1",
                    reason="explicit REQUIRE_LEAN=1 fixed-coordinate wrong-contract gate")
@pytest.mark.slow
@pytest.mark.parametrize("mutation", tuple(_MUTATIONS))
def test_real_lean_fixed_selected_coordinate_wrong_contract(retained_coordinate_scratch, mutation):
    root = retained_coordinate_scratch
    report, boundary, lean_path = _check_coordinate_contract(root)
    shutil.copyfile(root / "receipt.json", root / "positive_receipt.json")
    source = root / "FixedSelectedCoordinateMutation.lean"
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
    for setup_failure in ("does not exist", "unknown identifier", "unknown module",
                          "unexpected token", "unsolved goals", "sorryAx"):
        assert setup_failure.lower() not in transcript.lower(), transcript
    report.update(complete=True, phase="EXPECTED_MUTATION_REJECTION",
                  mutation_status="REJECTED_TYPE_MISMATCH")
    _save(root, report)


def test_original_b07_source_value_and_literal_other_fiber_discriminators():
    """Exact finite tables; independent of helper, candidate and derivatives."""
    from benchmarks.literature_eif.specs import B07_reference_population_mean_discrete as original

    reference = original.G0
    plan = original._numeric()
    for law in plan.laws:
        direct = sum((q * law.cond_expect(lambda o: o["Y"],
                      lambda o, x=x: o["X"] == x and o["R"] == 1)
                      for x, q in reference.items()), F(0))
        assert direct == plan.psi(law)

    # Positive original-X mass at both 7 and 9 disproves a finite-range
    # assumption and separates sigma(X) from sigma(classifier). Q(OTHER)=0.
    points = tuple((F(x), F(r), F(x + 2 * r + 2 * k), F(k))
                   for x in (0, 1, 2, 7, 9) for r in (0, 1) for k in (0, 1))
    baseline = (F(1, 20),) * len(points)
    scores = tuple(x - F(19, 5) + r - F(1, 2) + (2 * k - 1) * (r + 1)
                   for x, r, _, k in points)
    assert sum((p * s for p, s in zip(baseline, scores)), F(0)) == 0
    assert all(abs(s) <= 8 for s in scores)

    def cells(weights, event):
        return {x: (
            sum((p for (xx, _, _, _), p in zip(points, weights) if xx == x), F(0)),
            sum((p for (xx, r, _, _), p in zip(points, weights)
                 if xx == x and r == event), F(0)),
            sum((p * y for (xx, r, y, _), p in zip(points, weights)
                 if xx == x and r == event), F(0)),
        ) for x in (F(0), F(1), F(2), F(7), F(9))}

    base = cells(baseline, 1)
    for t in (F(-1, 16), F(0), F(1, 16)):
        weights = tuple(p * (1 + t * s) for p, s in zip(baseline, scores))
        assert all(p > 0 for p in weights) and sum(weights) == 1
        selected = cells(weights, 1)
        coordinate = sum((q * selected[x][2] / selected[x][1]
                          for x, q in reference.items()), F(0))
        weighted_source = sum((p * reference.get(x, F(0)) / selected[x][0]
                               * selected[x][2] / selected[x][1]
                               for (x, _, _, _), p in zip(points, weights)), F(0))
        fixed_lift = sum((p * reference.get(x, F(0)) / base[x][0]
                         * ((selected[x][2] / selected[x][0])
                            / (selected[x][1] / selected[x][0]))
                         for (x, _, _, _), p in zip(points, baseline)), F(0))
        assert weighted_source == coordinate == fixed_lift
        # A moving lift with the SAME fixed X margin is valid for an
        # X-measurable integrand and must not be a required rejection.
        moving_lift = sum((p * reference.get(x, F(0)) / selected[x][0]
                          * selected[x][2] / selected[x][1]
                          for (x, _, _, _), p in zip(points, weights)), F(0))
        assert moving_lift == coordinate
        assert all(reference.get(x, F(0)) == 0 and base[x][0] > 0
                   for x in (F(7), F(9)))

    assert sum((q * base[x][2] / base[x][1]
                for x, q in reference.items()), F(0)) == F(15, 4)
    wrong_q = {F(0): F(1, 4), F(1): F(1, 4), F(2): F(1, 2)}
    assert sum((q * base[x][2] / base[x][1]
                for x, q in wrong_q.items()), F(0)) == F(17, 4)
    unselected = cells(baseline, 0)
    assert sum((q * unselected[x][2] / unselected[x][1]
                for x, q in reference.items()), F(0)) == F(7, 4)
    coarse = sum((n for _, _, n in base.values()), F(0)) / sum(
        (d for _, d, _ in base.values()), F(0))
    assert coarse == F(34, 5) and coarse != F(15, 4)
    other_ratio = (base[F(7)][2] + base[F(9)][2]) / (base[F(7)][1] + base[F(9)][1])
    assert other_ratio != base[F(7)][2] / base[F(7)][1]
    assert other_ratio != base[F(9)][2] / base[F(9)][1]
