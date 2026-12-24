"""Static literal/classifier source identity only; needs the pinned Lean environment."""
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
from test_joined_fixed_selected_coordinate import _DEPENDENCIES

from autoeif.formal import containment
from autoeif.formal.config import DEFAULT_CONFIG
from autoeif.formal.runner import STANDARD_AXIOMS, parse_axioms

_REPO = Path(__file__).resolve().parents[1]
_H = "LiteralFixedReferenceSource"
_N = "AutoEIF.LiteralReferenceContract"
_PIN = "c4dbc5f9aa508edee25b32b32fa3018c5c9276ec478d3ac19ce510830700b187"
_MODULES = (*_DEPENDENCIES, "FixedSelectedCoordinatePath", _H)
_LEFT = r"""(∫ ω, (referenceDensity n q level (X ω) /
    (μ (X ⁻¹' {X ω})).toReal) *
  ((∫ ξ in X ⁻¹' {X ω}, I ξ * g ξ ∂μ) /
    (∫ ξ in X ⁻¹' {X ω}, I ξ ∂μ)) ∂μ)"""
_RIGHT = r"""(∫ ω, (((literalLaw q) {classifier level X ω}).toReal /
    ((μ.map (classifier level X)) {classifier level X ω}).toReal) *
  ((∫ ξ in (classifier level X) ⁻¹' {classifier level X ω}, I ξ * g ξ ∂μ) /
    (∫ ξ in (classifier level X) ⁻¹' {classifier level X ω}, I ξ ∂μ)) ∂μ)"""
_CONTRACT = r"""import AutoEIF.LiteralFixedReferenceSource
open MeasureTheory
open AutoEIF.LiteralFixedReferenceSource AutoEIF.FixedSelectedCoordinatePath
open AutoEIF.FiniteReferenceCells AutoEIF.FiniteFixedLawLift
namespace AutoEIF.LiteralReferenceContract
variable {Ω : Type*} [MeasurableSpace Ω] {n : ℕ}
theorem listed (q level : Fin n → ℝ) (hl : Function.Injective level)
    (i : Fin n) (e : Equiv.Perm (Fin n)) :
    referenceDensity n q level (level i) = q i := by
  exact referenceDensity_at_level n q level hl i
theorem other (q level : Fin n → ℝ) (x : ℝ) (hx : ∀ i, x ≠ level i) :
    referenceDensity n q level x = 0 := by
  exact referenceDensity_off_levels n q level x hx
theorem source (μ ν : Measure Ω) {q level : Fin n → ℝ}
    (hq : ∀ i, 0 ≤ q i) (hl : Function.Injective level)
    {X : Ω → ℝ} (hX : Measurable X) (I g : Ω → ℝ)
    (e : Equiv.Perm (Fin n)) :
""" + _LEFT + " =\n" + _RIGHT + r""" := by
  simpa only [literalDensityRatioSource, densityRatioSelectedMean,
    observationWeight, coordinateWeight, selectedCellMean] using
    literalDensityRatioSource_eq_classifier μ hq hl hX I g
end AutoEIF.LiteralReferenceContract
"""
_THEOREMS = tuple(f"AutoEIF.{_H}.{x}" for x in (
    "referenceDensity_at_level", "referenceDensity_off_levels",
    "literalDensityRatioSource_eq_classifier",
)) + tuple(f"{_N}.{x}" for x in ("listed", "other", "source"))
_AUDIT = "import LiteralReferenceContract\n" + "\n".join(
    f"#print axioms {x}" for x in _THEOREMS) + "\n"
_MUTATIONS = {
    "wrong_weight_association": ("= q i := by", "= q (e i) := by"),
    "nonzero_off_support": ("level x = 0 := by", "level x = 1 := by"),
    "wrong_argument_law": (_RIGHT, _RIGHT.replace("μ", "ν")),
    "wrong_level_association": (
        "referenceDensity n q level (X ω)",
        "referenceDensity n q (fun i => level (e i)) (X ω)"),
}
_OBS = ((5, 1, -1), (5, 1, 3), (5, 0, 99), (-2, 1, 4),
        (-2, 0, -8), (7, 1, -5), (9, 1, 8), (11, 0, 12))
_TABLE = ((5, 2), (-2, 3), (11, 0))


def _div(a, b):
    return a / b if b else F(0)


def _literal(law, table, fallback=0):
    value = F(0)
    for p, (x, _, _) in zip(law, _OBS):
        rows = [(a, r, y) for a, (xx, r, y) in zip(law, _OBS) if xx == x]
        mass = sum((a for a, _, _ in rows), F(0))
        selected = sum((a * r for a, r, _ in rows), F(0))
        moment = sum((a * r * y for a, r, y in rows), F(0))
        ref = next((F(q) for z, q in table if z == x), F(fallback))
        value += p * _div(ref, mass) * _div(moment, selected)
    return value


def _classifier(law, table):
    labels = tuple(next((i for i, (z, _) in enumerate(table) if z == x), None)
                   for x, _, _ in _OBS)
    value = F(0)
    for cell in set(labels):
        rows = [(a, r, y) for a, c, (_, r, y) in zip(law, labels, _OBS)
                if c == cell]
        mass = sum((a for a, _, _ in rows), F(0))
        selected = sum((a * r for a, r, _ in rows), F(0))
        moment = sum((a * r * y for a, r, y in rows), F(0))
        ref = F(0) if cell is None else F(table[cell][1])
        value += mass * _div(ref, mass) * _div(moment, selected)
    return value


def test_exact_literal_table_discriminators():
    p = (F(1, 8),) * 8
    nu = tuple(F(a, 12) for a in (1, 3, 2, 1, 1, 2, 1, 1))
    assert sum(p) == sum(nu) == 1
    assert sum(q for _, q in _TABLE) == 5  # Normalization is not a premise.
    for law, expected in ((p, F(14)), (nu, F(16))):
        assert _literal(law, _TABLE) == _classifier(law, _TABLE) == expected
        assert _literal(law, _TABLE[::-1]) == expected
    assert _literal(p, ((5, 3), (-2, 2), (11, 0))) == 11
    assert _literal(p, ((-2, 2), (5, 3), (11, 0))) == 11
    assert _literal(p, _TABLE, fallback=1) == 17
    # OTHER contains distinct original means -5 and 8; its pooled mean is 3/2.
    assert F(3, 2) not in (F(-5), F(8))
    # Listed level11 has zero reference weight and zero selected mass.
    assert _TABLE[-1] == (11, 0) and _OBS[-1][1] == 0


@pytest.fixture(scope="module")
def literal_kernel(tmp_path_factory, request):
    root = tmp_path_factory.mktemp("literal_reference").resolve()
    report = {"scope": "STATIC_COUNTING_TABLE_SOURCE_IDENTITY_ONLY",
              "original_source_cases_accepted": [], "complete": False,
              "compiled_external_dependencies_authenticated": False, "stages": {}}
    _save(root, report)
    configured = artifact_dir(__file__)
    if configured:
        dest = Path(configured)
        assert dest.is_absolute() and ".." not in dest.parts
        assert dest != Path("/") and dest.parent.is_dir()
        assert all(not p.is_symlink() for p in (dest, *dest.parents))
        dest.mkdir()

        def retain():
            files = {}
            for source in sorted(root.rglob("*")):
                assert not source.is_symlink()
                if source.is_file() and source.suffix in (".lean", ".json", ".txt"):
                    rel = source.relative_to(root)
                    target = dest / rel
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(source, target)
                    files[str(rel)] = _digest(target)
            (dest / "retention.json").write_text(json.dumps(files, indent=2) + "\n")
        request.addfinalizer(retain)
    assert DEFAULT_CONFIG.available(), "REQUIRE_LEAN=1 needs pinned dependencies"
    (root / "AutoEIF").mkdir()
    sources = []
    for name in _MODULES:
        target = root / "AutoEIF" / f"{name}.lean"
        target.write_bytes((_REPO / "lean/proofs" / target.name).read_bytes())
        sources.append(target)
    assert _digest(sources[-1]) == _PIN
    contract = root / "LiteralReferenceContract.lean"
    contract.write_text(_CONTRACT, encoding="utf-8")
    audit = root / "LiteralReferenceAudit.lean"
    audit.write_text(_AUDIT, encoding="utf-8")
    external = DEFAULT_CONFIG.lean_path()
    path = str(root) + os.pathsep + external
    boundary = containment.probe(containment.lean_ro_paths(DEFAULT_CONFIG.lean_exe, external))
    report.update(source_sha256={p.name: _digest(p) for p in sources},
                  test_source_sha256=_digest(Path(__file__).resolve()),
                  lean_path=path, lean_executable=str(DEFAULT_CONFIG.lean_exe),
                  contained=boundary.available, containment=boundary.mechanism,
                  containment_reason=boundary.reason)
    _save(root, report)
    assert boundary.available or boundary.allowed_uncontained, boundary.reason
    for entry in DEFAULT_CONFIG.lean_path_entries():
        assert not (entry / "AutoEIF" / f"{_H}.olean").exists()
    opts = {"lean_path": path, "boundary": boundary, "report": report}
    for source in sources:
        _compile(root, source, label=source.stem, timeout=1200, **opts)
    _compile(root, contract, label="contract", timeout=300, **opts)
    audited = _compile(root, audit, label="audit", timeout=300, **opts)
    report["axioms"] = {}
    for theorem in _THEOREMS:
        axioms = parse_axioms(audited.stdout + "\n" + audited.stderr, theorem)
        report["axioms"][theorem] = axioms
        _save(root, report)
        assert axioms is not None and set(axioms) <= STANDARD_AXIOMS
    report.update(complete=True, positive_passed=True)
    _save(root, report)
    shutil.copyfile(root / "receipt.json", root / "positive_receipt.json")
    return root, report, opts


@pytest.mark.slow
@pytest.mark.skipif(os.environ.get("REQUIRE_LEAN") != "1", reason="REQUIRE_LEAN=1 not set: the kernel check compiles Lean modules and needs the pinned Lean environment")
@pytest.mark.parametrize("mutation", (None, *_MUTATIONS))
def test_real_lean_literal_reference_contract(literal_kernel, mutation):
    root, positive, original_opts = literal_kernel
    assert positive["complete"] and positive["positive_passed"]
    if mutation is None:
        return
    before, after = _MUTATIONS[mutation]
    assert _CONTRACT.count(before) == 1
    text = _CONTRACT.replace(before, after).replace(_N, f"{_N}_{mutation}")
    source = root / f"LiteralReferenceMutation_{mutation}.lean"
    source.write_text(text, encoding="utf-8")
    report = copy.deepcopy(positive)
    opts = {**original_opts, "report": report}
    label = f"mutation_{mutation}"
    report.update(complete=False, mutation=mutation)
    try:
        with pytest.raises(AssertionError, match=f"{label}: Lean exit 1"):
            _compile(root, source, label=label, timeout=300, **opts)
        stage = report["stages"][label]
        assert stage["returncode"] == 1 and stage["olean_sha256"] is None
        transcript = "".join((root / f"{label}.{s}.txt").read_text()
                             for s in ("stdout", "stderr")).lower()
        assert "type mismatch" in transcript
        assert not any(s in transcript for s in (
            "unknown identifier", "unknown module", "does not exist",
            "unexpected token", "unsolved goals", "sorryax"))
        report.update(complete=True, mutation_status="REJECTED_TYPE_MISMATCH")
        _save(root, report)
    finally:
        shutil.copyfile(root / "receipt.json", root / f"{label}.receipt.json")
