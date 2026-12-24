"""Restricted-law vs coordinate-pushforward density bridge; needs the pinned Lean environment."""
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
_H = "CoordinateDensityBridge"
_N = "AutoEIF.CoordinateBridgeContract"
_PIN = "076401e6e8cd7f21fdcd33c6d134b351f197e6e294d29a4522cddf0c591be720"
#: `CondExpPath` imports only Mathlib, so it precedes the module under test.
_MODULES = ("CondExpPath", _H)

_STATEMENT = """(Q.trim (comap_le hX)).rnDeriv (P.trim (comap_le hX))
      =ᵐ[P.trim (comap_le hX)]
        fun ω => ((Q.map X).rnDeriv (P.map X)) (X ω)"""

_CONTRACT = r"""import AutoEIF.CoordinateDensityBridge

open MeasureTheory
open scoped ENNReal
open AutoEIF.CoordinateDensityBridge

namespace AutoEIF.CoordinateBridgeContract

variable {Ω C : Type*} {m₀ : MeasurableSpace Ω} [mC : MeasurableSpace C]

/-- Independent restatement of the bridge, spelled out rather than referring to
the proof file's own phrasing. -/
theorem bridge {X : Ω → C} (hX : Measurable[m₀] X) (P Q : Measure[m₀] Ω)
    (R : Measure[m₀] Ω) (Y : Ω → C) (hY : Measurable[m₀] Y)
    [SFinite (Q.map X)] [SigmaFinite (P.map X)] [SigmaFinite (P.trim (comap_le hX))]
    (hQP : Q.map X ≪ P.map X) :
    @@STATEMENT@@ := by
  exact trim_rnDeriv_eq_map_rnDeriv_comp hX P Q hQP

/-- The restricted law really is the weighted restricted baseline. -/
theorem weighting {X : Ω → C} (hX : Measurable[m₀] X) (P Q : Measure[m₀] Ω)
    (R : Measure[m₀] Ω) (Y : Ω → C) (hY : Measurable[m₀] Y)
    [SFinite (Q.map X)] [SigmaFinite (P.map X)]
    (hQP : Q.map X ≪ P.map X) :
    Q.trim (comap_le hX) =
      (P.trim (comap_le hX)).withDensity
        (fun z => ((Q.map X).rnDeriv (P.map X)) (X z)) := by
  exact trim_eq_withDensity_map_rnDeriv hX P Q hQP

/-- Pushforward absolute continuity is derived, not assumed separately. -/
theorem pushforward_ac {X : Ω → C} (hX : Measurable[m₀] X)
    {P Q : Measure[m₀] Ω} (R : Measure[m₀] Ω) (hQP : Q ≪ P) :
    Q.map X ≪ P.map X := by
  exact map_absolutelyContinuous hX hQP

/-- The real-valued form a relative-marginal source consumes. -/
theorem real_form {X : Ω → C} (hX : Measurable[m₀] X) (P Q : Measure[m₀] Ω)
    (R : Measure[m₀] Ω) (Y : Ω → C) (hY : Measurable[m₀] Y)
    [SFinite (Q.map X)] [SigmaFinite (P.map X)] [SigmaFinite (P.trim (comap_le hX))]
    (hQP : Q ≪ P) :
    (fun a => ((Q.trim (comap_le hX)).rnDeriv
        (P.trim (comap_le hX)) a).toReal)
      =ᵐ[P.trim (comap_le hX)]
        fun a => (((Q.map X).rnDeriv (P.map X)) (X a)).toReal := by
  exact trim_rnDeriv_toReal_eq hX P Q hQP

end AutoEIF.CoordinateBridgeContract
""".replace("@@STATEMENT@@", _STATEMENT)

_THEOREMS = tuple(f"AutoEIF.{_H}.{x}" for x in (
    "comap_le",
    "measurable_comp_comap",
    "trim_eq_withDensity_map_rnDeriv",
    "trim_rnDeriv_eq_map_rnDeriv_comp",
    "map_absolutelyContinuous",
    "trim_rnDeriv_toReal_eq",
)) + tuple(f"{_N}.{x}" for x in
           ("bridge", "weighting", "pushforward_ac", "real_form"))

_AUDIT = "import CoordinateBridgeContract\n" + "\n".join(
    f"#print axioms {x}" for x in _THEOREMS) + "\n"

#: Each mutation changes the intended MECHANISM and stays well formed, so the
#: kernel must reject it on a type mismatch rather than a name or parse error.
#: `R` and `Y` are carried unused in the positive statements exactly so that
#: the substituted law and the substituted coordinate both elaborate.
_MUTATIONS = {
    "wrong_pushforward_coordinate": (
        "((Q.map X).rnDeriv (P.map X)) (X ω)",
        "((Q.map Y).rnDeriv (P.map Y)) (X ω)"),
    "wrong_read_coordinate": (
        "((Q.map X).rnDeriv (P.map X)) (X ω)",
        "((Q.map X).rnDeriv (P.map X)) (Y ω)"),
    "swapped_density_direction": (
        "((Q.map X).rnDeriv (P.map X)) (X ω)",
        "((P.map X).rnDeriv (Q.map X)) (X ω)"),
    "frozen_restricted_law": (
        "(Q.trim (comap_le hX)).rnDeriv (P.trim (comap_le hX))\n      =ᵐ",
        "(R.trim (comap_le hX)).rnDeriv (P.trim (comap_le hX))\n      =ᵐ"),
    "wrong_weighting_baseline": (
        """      (P.trim (comap_le hX)).withDensity
        (fun z => ((Q.map X).rnDeriv (P.map X)) (X z)) := by""",
        """      (R.trim (comap_le hX)).withDensity
        (fun z => ((Q.map X).rnDeriv (P.map X)) (X z)) := by"""),
    "dropped_pushforward_ac": (
        "    Q.map X ≪ P.map X := by\n  exact map_absolutelyContinuous hX hQP",
        "    Q.map X ≪ R.map X := by\n  exact map_absolutelyContinuous hX hQP"),
}

# ---------------------------------------------------------------------------
# Independent finite oracle. Exact rationals, no AutoEIF code, no floats.
# On a finite space both densities are explicit mass ratios, so the
# factorisation can be checked outright rather than approximated.
# ---------------------------------------------------------------------------

#: atom -> (coordinate value under X, coordinate value under a DIFFERENT Y)
_ATOMS = (("a", 0, 1), ("b", 0, 2), ("c", 1, 1), ("d", 1, 2), ("e", 2, 0))
_P = (F(1, 5), F(1, 5), F(1, 5), F(1, 5), F(1, 5))
#: Q is absolutely continuous with respect to P and genuinely different.
_Q = (F(1, 10), F(3, 10), F(1, 5), F(2, 5), F(0))


def _div(a, b):
    return a / b if b else F(0)


def _pushforward(law, coord):
    out = {}
    for (_name, x, y), w in zip(_ATOMS, law):
        key = x if coord == "X" else y
        out[key] = out.get(key, F(0)) + w
    return out


def _map_density(coord):
    """d(Q.map coord)/d(P.map coord), as an explicit mass ratio."""
    p, q = _pushforward(_P, coord), _pushforward(_Q, coord)
    return {c: _div(q.get(c, F(0)), p.get(c, F(0))) for c in p}


def _trim_density(coord):
    """d(Q.trim sigma(coord))/d(P.trim sigma(coord)), per atom."""
    dens = _map_density(coord)
    return [dens[(x if coord == "X" else y)] for (_n, x, y) in _ATOMS]


def test_exact_coordinate_density_factorisation():
    assert sum(_P) == 1
    assert sum(_Q) == 1
    # Q is absolutely continuous with respect to P: no atom carries Q mass
    # where P has none. The converse fails, which is the asymmetry the
    # swapped-direction mutant attacks.
    assert all(p != 0 for p in _P)
    assert any(q == 0 for q in _Q)
    # The factorisation holds atom by atom.
    dens = _map_density("X")
    for (_n, x, _y), trimmed in zip(_ATOMS, _trim_density("X")):
        assert trimmed == dens[x]
    # It is NOT a tautology: the coordinate genuinely coarsens, so two atoms
    # with the same coordinate share a density while their Q/P ratios differ.
    assert _ATOMS[0][1] == _ATOMS[1][1]
    assert _div(_Q[0], _P[0]) != _div(_Q[1], _P[1])
    assert _trim_density("X")[0] == _trim_density("X")[1]
    # Discriminator: reading the density at a DIFFERENT coordinate moves it.
    assert _trim_density("X") != _trim_density("Y")
    # Discriminator: the reversed direction is a different function, and is
    # not even defined where Q has no mass.
    rev = {c: _div(v, F(1)) for c, v in _pushforward(_P, "X").items()}
    qx = _pushforward(_Q, "X")
    assert any(qx.get(c, F(0)) == 0 for c in rev)
    # Exact expected values, so a silent change of law is caught.
    assert dens == {0: F(1), 1: F(3, 2), 2: F(0)}
    assert _map_density("Y") == {1: F(3, 4), 2: F(7, 4), 0: F(0)}


@pytest.fixture(scope="module")
def bridge_kernel(tmp_path_factory, request):
    root = tmp_path_factory.mktemp("coordinate_bridge").resolve()
    report = {"scope": "RESTRICTED_LAW_PUSHFORWARD_DENSITY_IDENTITY_ONLY",
              "original_source_cases_accepted": [], "complete": False,
              "compiled_external_dependencies_authenticated": False,
              "stages": {}}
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
            (dest / "retention.json").write_text(
                json.dumps(files, indent=2) + "\n")

        request.addfinalizer(retain)
    assert DEFAULT_CONFIG.available(), "REQUIRE_LEAN=1 needs pinned dependencies"
    (root / "AutoEIF").mkdir()
    sources = []
    for name in _MODULES:
        target = root / "AutoEIF" / f"{name}.lean"
        target.write_bytes((_REPO / "lean/proofs" / target.name).read_bytes())
        sources.append(target)
    assert _digest(sources[-1]) == _PIN, "coordinate bridge source drift"
    contract = root / "CoordinateBridgeContract.lean"
    contract.write_text(_CONTRACT, encoding="utf-8")
    audit = root / "CoordinateBridgeAudit.lean"
    audit.write_text(_AUDIT, encoding="utf-8")
    external = DEFAULT_CONFIG.lean_path()
    path = str(root) + os.pathsep + external
    boundary = containment.probe(
        containment.lean_ro_paths(DEFAULT_CONFIG.lean_exe, external))
    report.update(source_sha256={p.name: _digest(p) for p in sources},
                  test_source_sha256=_digest(Path(__file__).resolve()),
                  lean_path=path,
                  lean_executable=str(DEFAULT_CONFIG.lean_exe),
                  contained=boundary.available,
                  containment=boundary.mechanism,
                  containment_reason=boundary.reason)
    _save(root, report)
    assert boundary.available or boundary.allowed_uncontained, boundary.reason
    for entry in DEFAULT_CONFIG.lean_path_entries():
        assert not (entry / "AutoEIF" / f"{_H}.olean").exists()
    opts = {"lean_path": path, "boundary": boundary, "report": report}
    for source in sources:
        _compile(root, source, label=source.stem, timeout=1200, **opts)
    _compile(root, contract, label="contract", timeout=600, **opts)
    audited = _compile(root, audit, label="audit", timeout=600, **opts)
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
@pytest.mark.skipif(os.environ.get("REQUIRE_LEAN") != "1",
                    reason="REQUIRE_LEAN=1 not set: the kernel check compiles Lean modules and needs the pinned Lean environment")
@pytest.mark.parametrize("mutation", (None, *_MUTATIONS))
def test_real_lean_coordinate_bridge_contract(bridge_kernel, mutation):
    root, positive, original_opts = bridge_kernel
    assert positive["complete"] and positive["positive_passed"]
    if mutation is None:
        return
    before, after = _MUTATIONS[mutation]
    assert _CONTRACT.count(before) == 1
    assert after != before
    text = _CONTRACT.replace(before, after).replace(_N, f"{_N}_{mutation}")
    source = root / f"CoordinateBridgeMutation_{mutation}.lean"
    source.write_text(text, encoding="utf-8")
    report = copy.deepcopy(positive)
    opts = {**original_opts, "report": report}
    label = f"mutation_{mutation}"
    report.update(complete=False, mutation=mutation)
    try:
        with pytest.raises(AssertionError, match=f"{label}: Lean exit 1"):
            _compile(root, source, label=label, timeout=600, **opts)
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
