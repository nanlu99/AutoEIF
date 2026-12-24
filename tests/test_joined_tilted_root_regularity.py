"""Joint regularity of a tilted scalar estimating equation only; needs the pinned Lean environment.

The sibling-test imports below resolve from the tests/ directory.
"""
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

from autoeif.formal import containment
from autoeif.formal.config import DEFAULT_CONFIG
from autoeif.formal.runner import STANDARD_AXIOMS, parse_axioms

_REPO = Path(__file__).resolve().parents[1]
_H = "TiltedRootRegularity"
_N = "AutoEIF.TiltedRootRegularityContract"
#: Digest of the frozen source.
_PIN = "182827ad0b58f55cd6a98cd75c95e945939f619f1eaa8d75170188f232c98bdd"
_MODULES = ("PsiDeriv", "ImplicitScalarSourcePath", _H)

# Every mechanism-bearing expression is written out here, independently of the
# proof file's definitions, so a mutation must be rejected by the kernel on a
# type mismatch rather than absorbed by `tiltedDeriv` or by
# `StrictRemainderBound`.

#: The joint equation of a law-dependent estimating equation along an affine
#: tilt. Affine in the path time; that is an identity, not an assumption.
_FJOINT = "fun p : ℝ × ℝ => G p.2 + p.1 * H p.2"

#: The joint derivative, with `tiltedDeriv` unfolded: time partial `H θ₀`,
#: parameter partial `a`.
_DERIV = """(H θ₀) • (ContinuousLinearMap.fst ℝ ℝ ℝ)
        + a • (ContinuousLinearMap.snd ℝ ℝ ℝ)"""

#: The baseline. It is the UNTILTED law. At a nonzero baseline time the proof
#: would need `H` differentiable rather than merely Lipschitz.
_BASE = "((0 : ℝ), θ₀)"

#: The rate the accepted adapter returns at this derivative.
_RATE = "-(H θ₀) / a"

#: The selected branch solves the moving-law equation on a genuine
#: neighbourhood -- not at one point, and not by a numerical solve.
_ROOT = "∀ᶠ t in nhds (0 : ℝ), G (q t) + t * H (q t) = 0"

#: The measure-theoretic bridge: the baseline equation plus `t` times its
#: score-weighted sibling.
_BRIDGE = "(∫ ω, U θ ω ∂P) + t * ∫ ω, U θ ω * s ω ∂P"

#: Strict differentiability of the baseline equation, spelled out.
_SRB = """∀ c : ℝ, 0 < c → ∀ᶠ p : ℝ × ℝ in nhds (β, β),
      |Γ p.1 - Γ p.2 - α * (p.1 - p.2)| ≤ c * |p.1 - p.2|"""

_CONTRACT = r"""import AutoEIF.TiltedRootRegularity

open MeasureTheory

namespace AutoEIF.TiltedRootRegularityContract

/-- Independent statement of the joint strict Frechet derivative of the tilted
estimating equation. `H` is assumed only Lipschitz near the root: the hypothesis
is written out so that a reader can see no differentiability of the tilt is
being used. -/
theorem strict_joint (G H : ℝ → ℝ) (θ₀ a K ε : ℝ)
    (hG : ∀ c : ℝ, 0 < c → ∀ᶠ p : ℝ × ℝ in nhds (θ₀, θ₀),
      |G p.1 - G p.2 - a * (p.1 - p.2)| ≤ c * |p.1 - p.2|)
    (hε : 0 < ε) (hK : 0 ≤ K)
    (hH : ∀ u v : ℝ, |u - θ₀| < ε → |v - θ₀| < ε → |H u - H v| ≤ K * |u - v|) :
    HasStrictFDerivAt (@@FJOINT@@) (@@DERIV@@) @@BASE@@ := by
  have h := AutoEIF.TiltedRootRegularity.hasStrictFDerivAt_tiltedEquation
    hG hε hK hH
  exact h

/-- Independent statement of the selected root's derivative at the untilted law.
Continuity of the branch and its baseline value are explicit: they identify
WHICH root germ is differentiated and may not be dropped. -/
theorem root_derivative (G H : ℝ → ℝ) (θ₀ a K ε : ℝ)
    (hG : ∀ c : ℝ, 0 < c → ∀ᶠ p : ℝ × ℝ in nhds (θ₀, θ₀),
      |G p.1 - G p.2 - a * (p.1 - p.2)| ≤ c * |p.1 - p.2|)
    (ha : a ≠ 0) (hε : 0 < ε) (hK : 0 ≤ K)
    (hH : ∀ u v : ℝ, |u - θ₀| < ε → |v - θ₀| < ε → |H u - H v| ≤ K * |u - v|)
    (hzero : G θ₀ = 0)
    (q : ℝ → ℝ) (hq : ContinuousAt q 0) (hq₀ : q 0 = θ₀)
    (hroot : @@ROOT@@) :
    HasDerivAt q (@@RATE@@) 0 := by
  have h := AutoEIF.TiltedRootRegularity.hasDerivAt_selectedRoot_of_tilt
    hG ha hε hK hH hzero q hq hq₀ hroot
  exact h

/-- Independent statement of the measure-theoretic bridge: the moving-law
estimating equation is EXACTLY affine in the path time, with the score-weighted
equation as its time slope. `U` is an arbitrary estimating function. -/
theorem tilt_identity {Ω : Type*} [MeasurableSpace Ω]
    (P : Measure Ω) [IsProbabilityMeasure P]
    (U : ℝ → Ω → ℝ) (s : Ω → ℝ) (M : ℝ) (hM : 0 < M)
    (hb : ∀ ω, |s ω| ≤ M) (hs : Measurable s)
    (hU : ∀ θ, Integrable (U θ) P)
    (hUs : ∀ θ, Integrable (fun ω => U θ ω * s ω) P)
    (t : ℝ) (ht : |t| < 1 / M) (θ : ℝ) :
    (∫ ω, U θ ω ∂(AutoEIF.PsiDeriv.affinePath P s t)) = @@BRIDGE@@ := by
  have h := AutoEIF.TiltedRootRegularity.integral_affinePath_eq_tilt P U s hM hb
    hs hU hUs ht θ
  exact h

/-- Independent statement that the spelled-out hypothesis really is Mathlib's
strict differentiability, so nothing was weakened by writing it out. -/
theorem strict_from_mathlib (Γ : ℝ → ℝ) (α β : ℝ)
    (hΓ : HasStrictDerivAt Γ α β) :
    @@SRB@@ := by
  have h := AutoEIF.TiltedRootRegularity.strictRemainderBound_of_hasStrictDerivAt
    hΓ
  exact h

end AutoEIF.TiltedRootRegularityContract
""".replace("@@FJOINT@@", _FJOINT).replace("@@DERIV@@", _DERIV) \
   .replace("@@BASE@@", _BASE).replace("@@ROOT@@", _ROOT) \
   .replace("@@RATE@@", _RATE).replace("@@BRIDGE@@", _BRIDGE) \
   .replace("@@SRB@@", _SRB)

_THEOREMS = tuple(f"AutoEIF.{_H}.{x}" for x in (
    "tiltedDeriv_apply",
    "tiltedDeriv_apply_sub",
    "tiltedDeriv_time",
    "tiltedDeriv_parameter",
    "strictRemainderBound_of_hasStrictDerivAt",
    "hasStrictFDerivAt_tiltedEquation",
    "hasDerivAt_selectedRoot_of_tilt",
    "integral_affinePath_eq_tilt",
)) + tuple(f"{_N}.{x}" for x in (
    "strict_joint", "root_derivative", "tilt_identity", "strict_from_mathlib"))

_AUDIT = "import TiltedRootRegularityContract\n" + "\n".join(
    f"#print axioms {x}" for x in _THEOREMS) + "\n"

# Each mutation changes the intended mechanism and stays well formed, so the
# kernel must reject it on a type mismatch rather than on a name or parse error.
_MUTATIONS = {
    # The two partials are exchanged: the time partial becomes the parameter
    # partial, which is exactly the confusion the adapter's `-L(1,0)/L(0,1)`
    # would hide.
    "swapped_partials": (
        _DERIV, """a • (ContinuousLinearMap.fst ℝ ℝ ℝ)
        + (H θ₀) • (ContinuousLinearMap.snd ℝ ℝ ℝ)"""),
    # The tilt is evaluated away from the baseline, so the rate is read off at
    # the wrong parameter value.
    "tilt_off_baseline": (
        _DERIV, _DERIV.replace("(H θ₀)", "(H (θ₀ + 1))")),
    # The tilt term is dropped: the equation stops depending on the law.
    "dropped_tilt_term": (_FJOINT, "fun p : ℝ × ℝ => G p.2"),
    # The baseline time is no longer the untilted law.
    "baseline_time_shifted": (_BASE, "((1 : ℝ), θ₀)"),
    # The rate loses its sign.
    "unsigned_rate": (_RATE, "(H θ₀) / a"),
    # Numerator and denominator are exchanged: the density weight is inverted.
    "inverted_rate": (_RATE, "-a / (H θ₀)"),
    # The selected branch is required to solve a FROZEN equation instead of the
    # moving one, so no implicit function is being differentiated.
    "frozen_parameter_in_root": (
        _ROOT, _ROOT.replace("t * H (q t)", "t * H θ₀")),
    # The time slope loses its score weight, so the bridge no longer identifies
    # the tilt direction.
    "unweighted_tilt_slope": (
        _BRIDGE, _BRIDGE.replace("U θ ω * s ω ∂P", "U θ ω ∂P")),
    # The spelled-out hypothesis is weakened to a one-sided (ordinary) limit,
    # which is NOT strict differentiability and is not what the adapter needs.
    "one_sided_remainder": (
        _SRB, _SRB.replace("nhds (β, β)", "nhds (β, β) ⊓ Filter.principal "
                           "{p : ℝ × ℝ | p.2 = β}")),
}

# ---------------------------------------------------------------------------
# Independent finite oracle. Exact rational arithmetic, no AutoEIF code, no
# floats, no scipy, and no shared helper with the compiler or the Lean proof.
#
# The instance is built so that BOTH nonlinearities are present: an exactly
# affine functional would make a convergence check vacuous; here `_GAMMA` makes the baseline equation
# nonlinear in the parameter and `_DELTA` makes the root curve nonlinear in the
# path time, and both are asserted to be nonzero below.
# ---------------------------------------------------------------------------

_GAMMA = F(7, 4)    # curvature of the baseline equation
_C0 = F(3, 2)       # the time slope at the root, i.e. H(theta_0)
_DELTA = F(5, 3)    # curvature of the selected root curve
_A = F(1)           # the parameter partial G'(theta_0)
_THETA0 = F(0)


def _g(theta):
    """The baseline estimating equation. G(theta_0) = 0 and G'(theta_0) = 1."""
    return theta + _GAMMA * theta ** 2


def _h(theta):
    """The score-weighted sibling. Lipschitz near the root; H(theta_0) = _C0."""
    return (1 + _GAMMA * theta) * (_C0 + _DELTA * theta)


def _f(t, theta):
    """The joint equation along the affine tilt."""
    return _g(theta) + t * _h(theta)


def _q(t):
    """The selected root branch, in closed rational form."""
    return -_C0 * t / (1 + _DELTA * t)


def _l_true(u, v):
    """The claimed joint derivative: time partial H(theta_0), parameter a."""
    return _C0 * u + _A * v


def _l_swapped(u, v):
    """The partials exchanged -- the mutation the contract must reject."""
    return _A * u + _C0 * v


def _sup_norm(u, v):
    return max(abs(u), abs(v))


def _remainder(bilinear, t, theta, t2, theta2):
    """The STRICT (two-point) remainder, which is what the adapter needs."""
    return _f(t, theta) - _f(t2, theta2) - bilinear(t - t2, theta - theta2)


def test_exact_tilted_root_discriminators():
    # Baseline facts the lemma's hypotheses assert.
    assert _g(_THETA0) == 0
    assert _h(_THETA0) == _C0
    assert _q(F(0)) == _THETA0
    assert _f(F(0), _THETA0) == 0
    # NONDEGENERACY. Every one of these would silently make a check below
    # vacuous if it were zero.
    assert _A != 0                      # parameter partial invertible
    assert _C0 != 0                     # the rate is not zero
    assert _GAMMA != 0                  # baseline equation NOT affine
    assert _DELTA != 0                  # root curve NOT affine in path time
    assert _A != _C0                    # swapping the partials is detectable
    # The root identity holds on a genuine neighbourhood, exactly, not at a
    # single point and not to a tolerance.
    for k in (1, 2, 3, 4, 5):
        for t in (F(1, 10 ** k), -F(1, 10 ** k), F(3, 10 ** k)):
            assert _f(t, _q(t)) == 0
    # The root curve is genuinely nonlinear in the path time, so the secant
    # check below has content: two different step sizes give two different
    # difference quotients.
    assert _q(F(1, 10)) / F(1, 10) != _q(F(1, 100)) / F(1, 100)
    # The compiled rate, and its convergence.
    rate = -_h(_THETA0) / _A
    assert rate == -F(3, 2)
    errs = []
    for k in (1, 2, 3, 4, 5):
        h = F(1, 10 ** k)
        errs.append(abs((_q(h) - _q(F(0))) / h - rate))
    assert all(e > 0 for e in errs)
    assert all(errs[j + 1] < errs[j] for j in range(len(errs) - 1))
    assert errs[-1] * 10 ** 3 < errs[0]
    # The STRICT two-point remainder. The pairs are chosen so that the time and
    # parameter increments DIFFER; with equal increments the swapped derivative
    # would agree with the true one and the discriminator would be vacuous.
    true_ratios, swapped_ratios = [], []
    for k in (1, 2, 3, 4, 5):
        h = F(1, 10 ** k)
        t, theta, t2, theta2 = h, 2 * h, -h, h
        assert (t - t2) != (theta - theta2)
        norm = _sup_norm(t - t2, theta - theta2)
        assert norm > 0
        rt = _remainder(_l_true, t, theta, t2, theta2)
        rs = _remainder(_l_swapped, t, theta, t2, theta2)
        # The true remainder is NOT identically zero, so the little-o claim is
        # about a real remainder rather than an algebraic coincidence.
        assert rt != 0
        true_ratios.append(abs(rt) / norm)
        swapped_ratios.append(abs(rs) / norm)
    assert all(true_ratios[j + 1] < true_ratios[j]
               for j in range(len(true_ratios) - 1))
    assert true_ratios[-1] * 10 ** 3 < true_ratios[0]
    # The swapped derivative's remainder does NOT vanish relative to the norm:
    # it is bounded away from zero at every scale.
    assert all(r >= F(1, 8) for r in swapped_ratios)
    # The inverted rate is a different number, so that mutation is discriminated
    # by the oracle as well as by the kernel.
    assert -_A / _h(_THETA0) != rate
    # The Lipschitz hypothesis is SATISFIABLE at this instance, so the lemma is
    # not vacuously applicable: on a ball of radius 1/4 around the root the
    # two-point slope of H is bounded by an explicit rational constant.
    grid = [F(n, 40) for n in range(-10, 11)]
    slopes = [abs(_h(u) - _h(v)) / abs(u - v)
              for u in grid for v in grid if u != v]
    assert max(slopes) <= F(6)
    # And H is genuinely NOT constant, so a Lipschitz bound of zero would be
    # false and the hypothesis is doing work.
    assert max(slopes) > 0


def _cache_key(source: Path, lean_exe: str, external: str) -> str:
    """Identity of a compiled dependency: its bytes plus the toolchain it was
    compiled by. Returns a filename, not a claim about provenance."""
    h = hashlib.sha256()
    h.update(source.read_bytes())
    h.update(b"\x00")
    h.update(lean_exe.encode("utf-8"))
    h.update(b"\x00")
    h.update(external.encode("utf-8"))
    return h.hexdigest()


def _serve_dependency_oleans(root: Path, sources: list, lean_exe: str,
                             external: str, report: dict) -> set:
    """Opt-in reuse of compiled DEPENDENCY oleans, for speed only.

    NEVER evidence: an acceptance run leaves AUTOEIF_TEST_ARTIFACT_DIR unset. The
    module under test is the last entry and is always compiled fresh."""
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
def tilted_root_kernel(tmp_path_factory, request):
    root = tmp_path_factory.mktemp("tilted_root").resolve()
    report = {"scope": "TILTED_SCALAR_ESTIMATING_EQUATION_REGULARITY_ONLY",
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
    assert _digest(sources[-1]) == _PIN, "tilted root regularity source drift"
    contract = root / "TiltedRootRegularityContract.lean"
    contract.write_text(_CONTRACT, encoding="utf-8")
    audit = root / "TiltedRootRegularityAudit.lean"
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
def test_real_lean_tilted_root_contract(tilted_root_kernel, mutation):
    root, positive, original_opts = tilted_root_kernel
    assert positive["complete"] and positive["positive_passed"]
    if mutation is None:
        return
    before, after = _MUTATIONS[mutation]
    assert _CONTRACT.count(before) == 1
    assert after != before
    text = _CONTRACT.replace(before, after).replace(_N, f"{_N}_{mutation}")
    source = root / f"TiltedRootMutation_{mutation}.lean"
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
