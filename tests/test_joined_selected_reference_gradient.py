"""Fixed-weight selected source derivative only; needs the pinned Lean environment."""
from __future__ import annotations

import copy
import hashlib
import json
import os
import shutil
from fractions import Fraction as F
from pathlib import Path

import pytest
from _artifact_dir import artifact_dir, olean_cache_dir
from test_joined_condexp_integrable_path import _compile, _digest, _save
from test_joined_fixed_selected_coordinate import _DEPENDENCIES

from autoeif.formal import containment
from autoeif.formal.config import DEFAULT_CONFIG
from autoeif.formal.runner import STANDARD_AXIOMS, parse_axioms

_REPO = Path(__file__).resolve().parents[1]
_H = "SelectedReferenceGradient"
_N = "AutoEIF.SelectedReferenceContract"
_PIN = "e3706723e2ae69801382bd75c352c24aa9e036da89d4304278376104ed2af916"
_LITERAL = "c4dbc5f9aa508edee25b32b32fa3018c5c9276ec478d3ac19ce510830700b187"
_MODULES = (*_DEPENDENCIES, "FixedSelectedCoordinatePath",
            "LiteralFixedReferenceSource", _H)

# The functional and the representer are spelled out here, independently of the
# proof file's definitions, so a mutation of either text must be rejected by the
# kernel rather than absorbed by a definition.
_FUN = """∑ i, q i *
        ((∫ ω in X ⁻¹' {level i}, I ω * g ω ∂(affinePath P s t)) /
          (∫ ω in X ⁻¹' {level i}, I ω ∂(affinePath P s t)))"""

_REP = """∑ i, (q i / (∫ ξ in X ⁻¹' {level i}, I ξ ∂P)) *
        (X ⁻¹' {level i}).indicator
          (fun x => I x * (g x -
            (∫ ξ in X ⁻¹' {level i}, I ξ * g ξ ∂P) /
              (∫ ξ in X ⁻¹' {level i}, I ξ ∂P))) ω"""

_RESID = """(g x -
            (∫ ξ in X ⁻¹' {level i}, I ξ * g ξ ∂P) /
              (∫ ξ in X ⁻¹' {level i}, I ξ ∂P))"""

_CONTRACT = r"""import AutoEIF.SelectedReferenceGradient

open MeasureTheory
open AutoEIF.CondExpPath
open AutoEIF.FiniteReferenceCells
open AutoEIF.FixedSelectedCoordinatePath
open AutoEIF.LiteralFixedReferenceSource
open AutoEIF.SelectedReferenceGradient

namespace AutoEIF.SelectedReferenceContract

variable {Ω : Type*} [MeasurableSpace Ω] {n : ℕ}

/-- Independent statement of the original source derivative. -/
theorem derivative (P ν : Measure Ω) [IsProbabilityMeasure P]
    (e : Equiv.Perm (Fin n)) (q level : Fin n → ℝ) (X I g s : Ω → ℝ) (M : ℝ)
    (hq : ∀ i, 0 ≤ q i) (hX : Measurable X) (hI : Measurable I)
    (hIb : ∀ ω, 0 ≤ I ω ∧ I ω ≤ 1)
    (hIg : Integrable (fun ω => I ω * g ω) P)
    (hpos : ∀ i, 0 < q i → (∫ ω in X ⁻¹' {level i}, I ω ∂P) ≠ 0)
    (hM : 0 < M) (hs : Measurable s) (hsb : ∀ ω, |s ω| ≤ M) :
    HasDerivAt
      (fun t => @@FUN@@)
      (∫ ω, (@@REP@@) * s ω ∂P) 0 := by
  have h := hasDerivAt_selectedReferenceMean P hq hX hI hIb hIg hpos hM hs hsb
  simp only [selectedReferenceMean, weightedSelectedSetMean,
    selectedEventGradient, selectedSetGradient, selectedSetMean,
    coordinateFiber] at h
  exact h

/-- Independent statement of representer centering. -/
theorem centering (P ν : Measure Ω) [IsProbabilityMeasure P]
    (e : Equiv.Perm (Fin n)) (q level : Fin n → ℝ) (X I g : Ω → ℝ)
    (hq : ∀ i, 0 ≤ q i) (hX : Measurable X) (hI : Measurable I)
    (hIb : ∀ ω, 0 ≤ I ω ∧ I ω ≤ 1)
    (hIg : Integrable (fun ω => I ω * g ω) P)
    (hpos : ∀ i, 0 < q i → (∫ ω in X ⁻¹' {level i}, I ω ∂P) ≠ 0) :
    (∫ a, (∑ k, (q k / (∫ ζ in X ⁻¹' {level k}, I ζ ∂P)) *
      (X ⁻¹' {level k}).indicator
        (fun u => I u * (g u -
          (∫ ζ in X ⁻¹' {level k}, I ζ * g ζ ∂P) /
            (∫ ζ in X ⁻¹' {level k}, I ζ ∂P))) a) ∂P) = 0 := by
  have h := integral_selectedEventGradient_eq_zero P hq hX hI hIb hIg hpos
  simp only [selectedEventGradient, selectedSetGradient, selectedSetMean,
    coordinateFiber] at h
  exact h

/-- Independent statement of the printed pointwise form on a listed fiber. -/
theorem printed (P ν : Measure Ω) (e : Equiv.Perm (Fin n))
    (q level : Fin n → ℝ) (hlevel : Function.Injective level)
    (X I g : Ω → ℝ) (ω : Ω) (i : Fin n) (hi : X ω = level i) :
    (∑ j, (q j / (∫ η in X ⁻¹' {level j}, I η ∂P)) *
      (X ⁻¹' {level j}).indicator
        (fun v => I v * (g v -
          (∫ η in X ⁻¹' {level j}, I η * g η ∂P) /
            (∫ η in X ⁻¹' {level j}, I η ∂P))) ω) =
      (q i / (∫ η in X ⁻¹' {level i}, I η ∂P)) *
        (I ω * (g ω -
          (∫ η in X ⁻¹' {level i}, I η * g η ∂P) /
            (∫ η in X ⁻¹' {level i}, I η ∂P))) := by
  have h := selectedEventGradient_on_level P q hlevel X I g ω i hi
  simp only [selectedEventGradient, selectedSetGradient, selectedSetMean,
    coordinateFiber] at h
  exact h

/-- Independent statement binding the literal density-ratio source term, not
merely a finite sum, to the original selected finite-table functional. -/
theorem source (μ ν : Measure Ω) [IsProbabilityMeasure μ]
    (e : Equiv.Perm (Fin n)) (q level : Fin n → ℝ) (X I g : Ω → ℝ)
    (hq : ∀ i, 0 ≤ q i) (hsum : ∑ i, q i = 1)
    (hlevel : Function.Injective level) (hX : Measurable X)
    (hoverlap : ∀ i, 0 < q i → 0 < μ (X ⁻¹' {level i})) :
    literalDensityRatioSource q level X I g μ =
      ∑ c, q c * ((∫ b in X ⁻¹' {level c}, I b * g b ∂μ) /
        (∫ b in X ⁻¹' {level c}, I b ∂μ)) := by
  have h := literalDensityRatioSource_eq_selectedReferenceMean μ hq hsum hlevel
    hX hoverlap I g
  simp only [selectedReferenceMean, weightedSelectedSetMean, selectedSetMean,
    coordinateFiber] at h
  exact h

end AutoEIF.SelectedReferenceContract
""".replace("@@FUN@@", _FUN).replace("@@REP@@", _REP)

_THEOREMS = tuple(f"AutoEIF.{_H}.{x}" for x in (
    "hasDerivAt_sum_affine_weight_ratio",
    "hasDerivAt_sum_affine_ratio",
    "setIntegral_affinePath_eq_add",
    "integral_selectedSetGradient_mul",
    "integral_selectedSetGradient_eq_zero",
    "hasDerivAt_weightedSelectedSetMean",
    "weightedSelectedSetMean_legal_bridge",
    "selectedSetGradient_memLp",
    "selectedEventGradient_on_level",
    "selectedEventGradient_off_levels",
    "literalDensityRatioSource_eq_selectedReferenceMean",
    "hasDerivAt_selectedReferenceMean",
    "integral_selectedEventGradient_eq_zero",
)) + tuple(f"{_N}.{x}" for x in ("derivative", "centering", "printed", "source"))

_AUDIT = "import SelectedReferenceContract\n" + "\n".join(
    f"#print axioms {x}" for x in _THEOREMS) + "\n"

# Each mutation changes the intended mechanism and stays well formed, so the
# kernel must reject it on a type mismatch rather than on a name or parse error.
_MUTATIONS = {
    "wrong_weight_association": (
        _REP, _REP.replace("(q i /", "(q (e i) /")),
    "wrong_fiber_association": (
        _REP, _REP.replace("(X ⁻¹' {level i}).indicator",
                           "(X ⁻¹' {level (e i)}).indicator")),
    "deleted_selected_residual": (_REP, _REP.replace(_RESID, "(g x)")),
    "sign_reversed_residual": (
        _REP, _REP.replace(_RESID, """((∫ ξ in X ⁻¹' {level i}, I ξ * g ξ ∂P) /
              (∫ ξ in X ⁻¹' {level i}, I ξ ∂P) - g x)""")),
    "unselected_residual_mean": (
        _REP, _REP.replace("I ξ * g ξ ∂P", "g ξ ∂P")),
    "frozen_selected_denominator": (
        _FUN, _FUN.replace("(∫ ω in X ⁻¹' {level i}, I ω ∂(affinePath P s t))",
                           "(∫ ω in X ⁻¹' {level i}, I ω ∂P)")),
    "wrong_argument_law": (
        _FUN, _FUN.replace("∂(affinePath P s t)) /", "∂(affinePath ν s t)) /")),
}

# ---------------------------------------------------------------------------
# Independent finite oracle. Exact rational arithmetic, no AutoEIF code, no
# floats, and no shared helper with the compiler or with the Lean proof.
# ---------------------------------------------------------------------------

#: (covariate, selector, outcome) per atom.
_OBS = ((5, 1, -1), (5, 1, 3), (5, 0, 99), (-2, 1, 4),
        (-2, 0, -8), (7, 1, -5), (9, 1, 8), (11, 0, 12))
#: A deliberately ASYMMETRIC fixed table. Level 11 is listed with zero weight
#: and has zero selected mass, exercising the totalized-division branch.
_TABLE = ((5, F(2, 3)), (-2, F(1, 3)), (11, F(0)))
#: Levels 7 and 9 carry positive mass but no reference weight.
#: The score must make at least one positively weighted fiber's ratio genuinely
#: NONCONSTANT, i.e. A*C != B*D on that fiber. With a score whose selected
#: s-weighted outcome mean coincides with the plain selected mean, the whole
#: functional is exactly affine in the path time and the secant is exact, so a
#: convergence assertion is vacuous. The control below pins the nondegeneracy
#: instead of assuming it.
_SCORE = (F(1), F(2), F(-3), F(-2), F(1), F(2), F(-2), F(1))


def _div(a, b):
    return a / b if b else F(0)


def _fiber(law, level, weight):
    """(A, B, D, C) for one listed level: the four baseline fiber integrals."""
    a = b = d = c = F(0)
    for (x, r, y), p, sc in zip(_OBS, law, _SCORE):
        if x != level:
            continue
        a += p * r * y
        b += p * r * y * sc
        d += p * r
        c += p * r * sc
    return a, b, d, c


def _target(law, table, t=F(0)):
    """The functional at the tilted law (1 + t*s)*law, written as it reads."""
    total = F(0)
    for level, weight in table:
        num = den = F(0)
        for (x, r, y), p, sc in zip(_OBS, law, _SCORE):
            if x == level:
                num += p * (1 + t * sc) * r * y
                den += p * (1 + t * sc) * r
        total += weight * _div(num, den)
    return total


def _representer(law, table, selected=True, weights=None):
    """Per-atom representer value; `selected=False` is the wrong mean."""
    means, masses = {}, {}
    for level, _w in table:
        if selected:
            a, _b, d, _c = _fiber(law, level, _w)
            means[level], masses[level] = _div(a, d), d
        else:
            num = den = F(0)
            for (x, _r, y), p in zip(_OBS, law):
                if x == level:
                    num += p * y
                    den += p
            means[level] = _div(num, den)
            _a, _b, d, _c = _fiber(law, level, _w)
            masses[level] = d
    table_w = dict(weights if weights is not None else table)
    out = []
    for (x, r, y) in _OBS:
        out.append(_div(table_w.get(x, F(0)), masses[x]) * r * (y - means[x])
                   if x in means else F(0))
    return out


def _quotient_rule(law, table):
    """The rate by the per-fiber quotient rule."""
    return sum((w * _div(b * d - a * c, d * d)
                for w, (a, b, d, c) in
                ((w, _fiber(law, lv, w)) for lv, w in table)), F(0))


def _pairing(law, phi):
    return sum((p * f * sc for p, f, sc in zip(law, phi, _SCORE)), F(0))


def test_exact_selected_derivative_discriminators():
    p = (F(1, 8),) * 8
    nu = tuple(F(a, 12) for a in (1, 3, 2, 1, 1, 2, 1, 1))
    assert sum(p) == sum(nu) == 1
    assert sum(w for _lv, w in _TABLE) == 1
    # The score is mean zero under p but NOT under nu. Mean zero is needed for
    # probability-path legality, not for the derivative identity, so the
    # identity must hold for both.
    assert sum(a * b for a, b in zip(p, _SCORE)) == 0
    assert sum(a * b for a, b in zip(nu, _SCORE)) != 0
    for law in (p, nu):
        phi = _representer(law, _TABLE)
        rate = _quotient_rule(law, _TABLE)
        # Nondegeneracy: the first listed fiber is genuinely nonlinear in t.
        a0, b0, d0, c0 = _fiber(law, _TABLE[0][0], _TABLE[0][1])
        assert a0 * c0 != b0 * d0
        # The two independent routes to the rate agree exactly.
        assert _pairing(law, phi) == rate
        # The representer is centered.
        assert sum((q * f for q, f in zip(law, phi)), F(0)) == 0
        # It vanishes off the listed levels and where the selector is zero.
        for (x, r, _y), f in zip(_OBS, phi):
            if x in (7, 9) or r == 0:
                assert f == 0
        # The exact secant converges to the rate at first order.
        errs = []
        for k in (1, 2, 3, 4, 5):
            h = F(1, 10 ** k)
            errs.append(abs(_div(_target(law, _TABLE, h) - _target(law, _TABLE), h)
                            - rate))
        assert all(errs[j + 1] < errs[j] for j in range(len(errs) - 1))
        assert errs[-1] * 10 ** 3 < errs[0]
        # Discriminators: the unselected mean and a permuted table both move it.
        assert _pairing(law, _representer(law, _TABLE, selected=False)) != rate
        swapped = ((5, F(1, 3)), (-2, F(2, 3)), (11, F(0)))
        assert _pairing(law, _representer(law, _TABLE, weights=swapped)) != rate
    # The two laws give genuinely different values, so a wrong-law mutation is
    # discriminated rather than silently accepted.
    assert _target(p, _TABLE) == F(2)
    assert _quotient_rule(p, _TABLE) == F(2, 3)
    assert _target(nu, _TABLE) != _target(p, _TABLE)
    assert _quotient_rule(nu, _TABLE) != _quotient_rule(p, _TABLE)
    # Level 11 is listed, weightless and selected-massless at once.
    assert _TABLE[-1] == (11, F(0)) and _OBS[-1][0] == 11 and _OBS[-1][1] == 0


def _cache_key(source: Path, lean_exe: str, external: str) -> str:
    """Identity of a compiled dependency: its bytes plus the toolchain it was
    compiled by. An olean produced by a different toolchain or against a
    different external library path is NOT interchangeable, so both enter the
    key. Returns a filename, not a claim about provenance."""
    h = hashlib.sha256()
    h.update(source.read_bytes())
    h.update(b"\x00")
    h.update(lean_exe.encode("utf-8"))
    h.update(b"\x00")
    h.update(external.encode("utf-8"))
    return h.hexdigest()


def _serve_dependency_oleans(root: Path, sources: list, lean_exe: str,
                             external: str, report: dict) -> set:
    """Opt-in reuse of previously compiled DEPENDENCY oleans, for iteration
    speed only.

    This is NEVER evidence. A warm cache or import success is not
    cold recovery and not binary authentication, so the receipt records exactly
    which modules were served warm and whether the run was cold. An acceptance
    run must leave AUTOEIF_TEST_ARTIFACT_DIR unset, which restores the original
    behaviour byte for byte.

    The module under test is the last entry of `sources` and is ALWAYS compiled
    fresh; only its dependencies are eligible. A changed dependency changes its
    key and so cannot be served stale.
    """
    configured = olean_cache_dir()
    report["olean_cache_configured"] = bool(configured)
    report["olean_cache_served"] = []
    report["cold_compile"] = not configured
    if not configured:
        return set()
    cache = Path(configured)
    assert cache.is_absolute() and ".." not in cache.parts
    cache.mkdir(parents=True, exist_ok=True)
    served = set()
    for source in sources[:-1]:
        key = _cache_key(source, lean_exe, external)
        stored = cache / f"{source.stem}-{key}.olean"
        target = source.with_suffix(".olean")
        if stored.is_file() and not stored.is_symlink():
            shutil.copyfile(stored, target)
            served.add(source.stem)
    report["olean_cache_served"] = sorted(served)
    # A configured-but-empty cache still produced a fully cold compile; say so
    # rather than implying warmth the run did not have.
    report["cold_compile"] = not served
    return served


def _store_dependency_oleans(sources: list, lean_exe: str, external: str,
                             served: set) -> None:
    """Populate the cache with dependency oleans this run compiled itself."""
    configured = olean_cache_dir()
    if not configured:
        return
    cache = Path(configured)
    for source in sources[:-1]:
        if source.stem in served:
            continue
        produced = source.with_suffix(".olean")
        if not produced.is_file():
            continue
        stored = cache / f"{source.stem}-{_cache_key(source, lean_exe, external)}.olean"
        if not stored.exists():
            shutil.copyfile(produced, stored)


@pytest.fixture(scope="module")
def selected_reference_kernel(tmp_path_factory, request):
    root = tmp_path_factory.mktemp("selected_reference").resolve()
    report = {"scope": "FIXED_WEIGHT_SELECTED_SOURCE_DERIVATIVE_ONLY",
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
    assert _digest(sources[-1]) == _PIN, "selected reference helper source drift"
    assert _digest(sources[-2]) == _LITERAL, "reused literal helper source drift"
    contract = root / "SelectedReferenceContract.lean"
    contract.write_text(_CONTRACT, encoding="utf-8")
    audit = root / "SelectedReferenceAudit.lean"
    audit.write_text(_AUDIT, encoding="utf-8")
    external = DEFAULT_CONFIG.lean_path()
    path = str(root) + os.pathsep + external
    boundary = containment.probe(
        containment.lean_ro_paths(DEFAULT_CONFIG.lean_exe, external))
    report.update(source_sha256={p.name: _digest(p) for p in sources},
                  test_source_sha256=_digest(Path(__file__).resolve()),
                  compile_utilities_sha256=_digest(
                      _REPO / "tests/test_joined_condexp_integrable_path.py"),
                  lean_path=path,
                  lean_executable=str(DEFAULT_CONFIG.lean_exe),
                  contained=boundary.available,
                  containment=boundary.mechanism,
                  containment_reason=boundary.reason)
    _save(root, report)
    assert boundary.available or boundary.allowed_uncontained, boundary.reason
    for entry in DEFAULT_CONFIG.lean_path_entries():
        # The module under test must never be shadowed by an external olean,
        # and is never served from the dependency cache either.
        assert not (entry / "AutoEIF" / f"{_H}.olean").exists()
    opts = {"lean_path": path, "boundary": boundary, "report": report}
    served = _serve_dependency_oleans(root, sources, str(DEFAULT_CONFIG.lean_exe),
                                      external, report)
    _save(root, report)
    for source in sources:
        if source.stem in served and source is not sources[-1]:
            report["stages"][source.stem] = {"status": "SERVED_FROM_CACHE",
                                             "elapsed_seconds": 0.0}
            _save(root, report)
            continue
        _compile(root, source, label=source.stem, timeout=1200, **opts)
    _store_dependency_oleans(sources, str(DEFAULT_CONFIG.lean_exe), external, served)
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
def test_real_lean_selected_reference_contract(selected_reference_kernel, mutation):
    root, positive, original_opts = selected_reference_kernel
    assert positive["complete"] and positive["positive_passed"]
    if mutation is None:
        return
    before, after = _MUTATIONS[mutation]
    assert _CONTRACT.count(before) == 1
    assert after != before
    text = _CONTRACT.replace(before, after).replace(_N, f"{_N}_{mutation}")
    source = root / f"SelectedReferenceMutation_{mutation}.lean"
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
