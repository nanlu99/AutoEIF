"""Actual marginal-law policy curves, with no derivative/candidate certificate.

The finite oracle evaluates a saturated
longitudinal source by summing its law and conditional probabilities directly.
The two-stage tilt is not claimed to preserve a Markov submodel. These tests do
not identify the relative-RN helper with the coordinate reference densities of the
longitudinal-policy examples.
"""
from __future__ import annotations

import json
import os
import shutil
from fractions import Fraction
from itertools import product
from pathlib import Path

import pytest
from _artifact_dir import artifact_dir
from test_joined_condexp_integrable_path import _compile, _digest, _save

from autoeif.formal import containment
from autoeif.formal.config import DEFAULT_CONFIG
from autoeif.formal.runner import STANDARD_AXIOMS, parse_axioms

_REPO = Path(__file__).resolve().parents[1]
_PUBLIC_NAMES = (
    "trim_affinePath_eq_withDensity", "marginalDensity_affinePath",
    "updatedWeight_affinePath", "oneStepSource_affinePath",
    "twoStepSource_affinePath",
)
_WITNESS_NAMES = (
    "actual_trim_contract", "actual_rn_contract", "actual_weight_contract",
    "actual_h1_contract", "actual_h2_contract",
)
_AUDITED = tuple(
    f"AutoEIF.FinitePolicySourcePath.{name}" for name in _PUBLIC_NAMES
) + tuple(
    f"AutoEIF.FinitePolicySourcePathContract.{name}" for name in _WITNESS_NAMES
)

# Conclusions deliberately expand ALL source-side definitions, including the
# path measure. An opaque source alias could otherwise hide a frozen marginal.
_CONTRACT = r"""import AutoEIF.FinitePolicySourcePath

open MeasureTheory
open scoped ENNReal

namespace AutoEIF.FinitePolicySourcePathContract

variable {Ω : Type*} {m₀ : MeasurableSpace Ω}

theorem actual_trim_contract {m : MeasurableSpace Ω} (hm : m ≤ m₀)
    (P : Measure[m₀] Ω) [IsProbabilityMeasure P] (s : Ω → ℝ)
    {M : ℝ} (hM : 0 < M) (hs : Measurable[m₀] s)
    (hsb : ∀ ω, |s ω| ≤ M) {t : ℝ} (ht : |t| < 1 / M) :
    (P.withDensity (fun ω => ENNReal.ofReal (1 + t * s ω))).trim hm =
      (P.trim hm).withDensity
        (fun ω => ENNReal.ofReal (1 + t * (P[s | m]) ω)) := by
  simpa only [AutoEIF.CondExpPath.affinePath] using
    AutoEIF.FinitePolicySourcePath.trim_affinePath_eq_withDensity
      hm P s hM hs hsb ht

theorem actual_rn_contract {m : MeasurableSpace Ω} (hm : m ≤ m₀)
    (P : Measure[m₀] Ω) [IsProbabilityMeasure P] (s : Ω → ℝ)
    {M : ℝ} (hM : 0 < M) (hs : Measurable[m₀] s)
    (hsb : ∀ ω, |s ω| ≤ M) {t : ℝ} (ht : |t| < 1 / M) :
    (fun ω => (((P.withDensity
      (fun x => ENNReal.ofReal (1 + t * s x))).trim hm).rnDeriv
        (P.trim hm) ω).toReal) =ᵐ[P]
      (fun ω => 1 + t * (P[s | m]) ω) := by
  simpa only [AutoEIF.FinitePolicySourcePath.marginalDensity,
    AutoEIF.CondExpPath.affinePath] using
    AutoEIF.FinitePolicySourcePath.marginalDensity_affinePath
      hm P s hM hs hsb ht

theorem actual_weight_contract {mB mA : MeasurableSpace Ω}
    (hmB : mB ≤ m₀) (hmA : mA ≤ m₀)
    (P : Measure[m₀] Ω) [IsProbabilityMeasure P] (W s : Ω → ℝ)
    {M : ℝ} (hM : 0 < M) (hs : Measurable[m₀] s)
    (hsb : ∀ ω, |s ω| ≤ M) {t : ℝ} (ht : |t| < 1 / M) :
    (fun ω => W ω *
      ((((P.withDensity (fun x => ENNReal.ofReal (1 + t * s x))).trim hmB).rnDeriv
        (P.trim hmB) ω).toReal) /
      ((((P.withDensity (fun x => ENNReal.ofReal (1 + t * s x))).trim hmA).rnDeriv
        (P.trim hmA) ω).toReal)) =ᵐ[P]
      (fun ω => W ω * (1 + t * (P[s | mB]) ω) /
        (1 + t * (P[s | mA]) ω)) := by
  simpa only [AutoEIF.FinitePolicySourcePath.updatedWeight,
    AutoEIF.FinitePolicySourcePath.marginalDensity,
    AutoEIF.CondExpPath.affinePath] using
    AutoEIF.FinitePolicySourcePath.updatedWeight_affinePath
      hmB hmA P W s hM hs hsb ht

theorem actual_h1_contract {mB mA : MeasurableSpace Ω}
    (hmB : mB ≤ m₀) (hmA : mA ≤ m₀)
    (P : Measure[m₀] Ω) [IsProbabilityMeasure P] (W R s : Ω → ℝ)
    {M : ℝ} (hM : 0 < M) (hs : Measurable[m₀] s)
    (hsb : ∀ ω, |s ω| ≤ M) {t : ℝ} (ht : |t| < 1 / M) :
    (∫ ω, R ω * (W ω *
      ((((P.withDensity (fun x => ENNReal.ofReal (1 + t * s x))).trim hmB).rnDeriv
        (P.trim hmB) ω).toReal) /
      ((((P.withDensity (fun x => ENNReal.ofReal (1 + t * s x))).trim hmA).rnDeriv
        (P.trim hmA) ω).toReal))
      ∂(P.withDensity (fun x => ENNReal.ofReal (1 + t * s x)))) =
    ∫ ω, (1 + t * s ω) * (R ω *
      (W ω * (1 + t * (P[s | mB]) ω) /
        (1 + t * (P[s | mA]) ω))) ∂P := by
  simpa only [AutoEIF.FinitePolicySourcePath.oneStepSource,
    AutoEIF.FinitePolicySourcePath.updatedWeight,
    AutoEIF.FinitePolicySourcePath.marginalDensity,
    AutoEIF.CondExpPath.affinePath] using
    AutoEIF.FinitePolicySourcePath.oneStepSource_affinePath
      hmB hmA P W R s hM hs hsb ht

theorem actual_h2_contract {mB₀ mA₀ mB₁ mA₁ : MeasurableSpace Ω}
    (hmB₀ : mB₀ ≤ m₀) (hmA₀ : mA₀ ≤ m₀)
    (hmB₁ : mB₁ ≤ m₀) (hmA₁ : mA₁ ≤ m₀)
    (P : Measure[m₀] Ω) [IsProbabilityMeasure P] (W₀ W₁ R s : Ω → ℝ)
    {M : ℝ} (hM : 0 < M) (hs : Measurable[m₀] s)
    (hsb : ∀ ω, |s ω| ≤ M) {t : ℝ} (ht : |t| < 1 / M) :
    (∫ ω, R ω * (W₀ ω *
      ((((P.withDensity (fun x => ENNReal.ofReal (1 + t * s x))).trim hmB₀).rnDeriv
        (P.trim hmB₀) ω).toReal) /
      ((((P.withDensity (fun x => ENNReal.ofReal (1 + t * s x))).trim hmA₀).rnDeriv
        (P.trim hmA₀) ω).toReal)) * (W₁ ω *
      ((((P.withDensity (fun x => ENNReal.ofReal (1 + t * s x))).trim hmB₁).rnDeriv
        (P.trim hmB₁) ω).toReal) /
      ((((P.withDensity (fun x => ENNReal.ofReal (1 + t * s x))).trim hmA₁).rnDeriv
        (P.trim hmA₁) ω).toReal))
      ∂(P.withDensity (fun x => ENNReal.ofReal (1 + t * s x)))) =
    ∫ ω, (1 + t * s ω) * (R ω *
      (W₀ ω * (1 + t * (P[s | mB₀]) ω) /
        (1 + t * (P[s | mA₀]) ω)) *
      (W₁ ω * (1 + t * (P[s | mB₁]) ω) /
        (1 + t * (P[s | mA₁]) ω))) ∂P := by
  simpa only [AutoEIF.FinitePolicySourcePath.twoStepSource,
    AutoEIF.FinitePolicySourcePath.updatedWeight,
    AutoEIF.FinitePolicySourcePath.marginalDensity,
    AutoEIF.CondExpPath.affinePath] using
    AutoEIF.FinitePolicySourcePath.twoStepSource_affinePath
      hmB₀ hmA₀ hmB₁ hmA₁ P W₀ W₁ R s hM hs hsb ht

end AutoEIF.FinitePolicySourcePathContract
"""

_AUDIT = "import FinitePolicySourcePathContract\n\n" + "\n".join(
    f"#print axioms {name}" for name in _AUDITED
) + "\n"


def _mass(law, atom, width):
    """Actual marginal probability of this prefix, recomputed from atoms."""
    return sum((p for x, p in law.items() if x[:width] == atom[:width]), Fraction())


def _policy(state, action):
    probability_one = Fraction(1 + state, 3)
    return probability_one if action else 1 - probability_one


def _reward(atom):
    return Fraction(1 + atom[-2] + 2 * atom[-1], 6)


def _source_from_conditionals(law, baseline, horizon, *, frozen_behavior=(),
                              frozen_initial=False):
    """Original finite source: initial law, state kernels, fixed action policy."""
    value = Fraction()
    for atom in law:
        initial_law = baseline if frozen_initial else law
        probability = _mass(initial_law, atom, 1)
        for stage in range(horizon):
            before, after = 2 * stage + 1, 2 * stage + 2
            if stage:
                # Actual next-state conditional, including its whole past.
                probability *= _mass(law, atom, before) / _mass(law, atom, before - 1)
            policy = _policy(atom[2 * stage], atom[2 * stage + 1])
            if stage in frozen_behavior:
                # Replacing pi/b_Q by pi/b_P leaves the extra b_Q/b_P.
                moving = _mass(law, atom, after) / _mass(law, atom, before)
                fixed = _mass(baseline, atom, after) / _mass(baseline, atom, before)
                policy *= moving / fixed
            probability *= policy
        value += probability * _reward(atom)
    return value


def _source_from_relative_marginals(law, baseline, horizon):
    value = Fraction()
    for atom, probability in law.items():
        weight = Fraction(1)
        for stage in range(horizon):
            before, after = 2 * stage + 1, 2 * stage + 2
            behavior_p = _mass(baseline, atom, after) / _mass(baseline, atom, before)
            fixed_weight = _policy(atom[2 * stage], atom[2 * stage + 1]) / behavior_p
            rn_before = _mass(law, atom, before) / _mass(baseline, atom, before)
            rn_after = _mass(law, atom, after) / _mass(baseline, atom, after)
            weight *= fixed_weight * rn_before / rn_after
        value += probability * _reward(atom) * weight
    return value


def _source_from_conditional_scores(baseline, scores, horizon, t):
    """Separate RHS calculation from baseline conditional score averages."""
    value = Fraction()
    for atom, probability in baseline.items():
        weight = Fraction(1)
        for stage in range(horizon):
            before, after = 2 * stage + 1, 2 * stage + 2
            conditional_scores = []
            for width in (before, after):
                moment = sum((p * scores[x] for x, p in baseline.items()
                              if x[:width] == atom[:width]), Fraction())
                conditional_scores.append(moment / _mass(baseline, atom, width))
            baseline_behavior = _mass(baseline, atom, after) / _mass(baseline, atom, before)
            weight *= (_policy(atom[2 * stage], atom[2 * stage + 1]) /
                       baseline_behavior * (1 + t * conditional_scores[0]) /
                       (1 + t * conditional_scores[1]))
        value += probability * (1 + t * scores[atom]) * _reward(atom) * weight
    return value


@pytest.mark.parametrize("horizon", (1, 2), ids=("H1-four-atoms", "H2-sixteen-atoms"))
@pytest.mark.parametrize("t", (Fraction(-1, 8), Fraction(1, 8)), ids=("minus", "plus"))
def test_actual_policy_source_finite_atom_oracle(horizon, t):
    atoms = tuple(product((0, 1), repeat=2 * horizon))
    baseline = {atom: Fraction(1, len(atoms)) for atom in atoms}
    # For H1 this is exactly (2S-1)+(2A-1); H2 uses its stagewise sum.
    scores = {atom: sum(2 * coordinate - 1 for coordinate in atom) for atom in atoms}
    assert sum((baseline[x] * scores[x] for x in atoms), Fraction()) == 0
    law = {atom: p * (1 + t * scores[atom]) for atom, p in baseline.items()}
    assert all(p > 0 for p in law.values())
    assert sum(law.values(), Fraction()) == 1
    direct = _source_from_conditionals(law, baseline, horizon)
    relative_rn = _source_from_relative_marginals(law, baseline, horizon)
    conditional_scores = _source_from_conditional_scores(baseline, scores, horizon, t)
    assert direct == relative_rn == conditional_scores
    if horizon == 1:
        # Direct four-atom arithmetic, not an EIF or derivative oracle.
        expected = Fraction(115, 288) if t < 0 else Fraction(125, 288)
        assert direct == expected
        assert all(_policy(x[0], x[1]) / Fraction(1, 2) ==
                   2 * _policy(x[0], x[1]) for x in atoms)
    initial_frozen = _source_from_conditionals(
        law, baseline, horizon, frozen_initial=True)
    assert initial_frozen != direct, "initial-law mutation must discriminate"
    for stage in range(horizon):
        behavior_frozen = _source_from_conditionals(
            law, baseline, horizon, frozen_behavior=(stage,))
        assert behavior_frozen != direct, f"behavior stage {stage} must discriminate"


@pytest.fixture
def retained_finite_policy_scratch(tmp_path, request):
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
    reason="explicit REQUIRE_LEAN=1 frozen relative-marginal source component only",
)
@pytest.mark.slow
def test_real_lean_finite_policy_source_expanded_contract(retained_finite_policy_scratch):
    assert DEFAULT_CONFIG.available(), "REQUIRE_LEAN=1 requires pinned Lean dependencies"
    root = retained_finite_policy_scratch
    package = root / "AutoEIF"
    package.mkdir()
    sources = {}
    for label, module in (("dependency", "CondExpPath"),
                          ("companion", "FinitePolicySourcePath")):
        source = _REPO / "lean/proofs" / f"{module}.lean"
        target = package / f"{module}.lean"
        if source.is_file():
            target.write_bytes(source.read_bytes())
        sources[label] = target
    witness = root / "FinitePolicySourcePathContract.lean"
    witness.write_text(_CONTRACT, encoding="utf-8")
    audit = root / "FinitePolicySourcePathAudit.lean"
    audit.write_text(_AUDIT, encoding="utf-8")
    external_path = DEFAULT_CONFIG.lean_path()
    lean_path = str(root) + os.pathsep + external_path
    boundary = containment.probe(containment.lean_ro_paths(
        DEFAULT_CONFIG.lean_exe, external_path))
    report = {
        "scope": "ACTUAL_RN_RELATIVE_MARGINAL_FINITE_POLICY_SOURCE_COMPONENT_ONLY",
        "original_source_cases_accepted": [],
        "coordinate_density_correspondence_proved": False,
        "source_derivative_proved": False, "candidate_binding_proved": False,
        "markov_model_path_legality_proved": False,
        "audit_qualification": "DIRECT_TRUSTED_SOURCE_AXIOM_LISTING_ONLY",
        "complete": False, "phase": "ENVIRONMENT", "audited": list(_AUDITED),
        "source_sha256": {
            label: _digest(source) if source.is_file() else None
            for label, source in sources.items()
        },
        "compile_utilities_sha256": _digest(_REPO / "tests/test_joined_condexp_integrable_path.py"),
        "test_source_sha256": _digest(Path(__file__).resolve()),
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
        cached = entry / "AutoEIF/FinitePolicySourcePath.olean"
        assert not cached.exists(), f"unexpected external component cache: {cached}"
    options = {"lean_path": lean_path, "boundary": boundary, "report": report}
    _compile(root, sources["dependency"], label="dependency", timeout=1200, **options)
    if sources["companion"].is_file():
        _compile(root, sources["companion"], label="companion", timeout=1200, **options)
    # Missing helper source must reach Lean's actual importer, not a Python skip.
    _compile(root, witness, label="contract", timeout=300, **options)
    assert sources["companion"].is_file(), "accepted helper needs frozen source"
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
