"""Independent implicit-root component contracts.

These tests do not identify an actual statistical source equation of an
implicit-estimand input, establish its model/path legality, or bind a retained derivative/candidate.
No external dependency rebuild or binary-authentication claim is made.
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
_HELPER = "ImplicitScalarSourcePath"
_EXPECTED_HELPER_SHA256 = "7ef80c6a4565d16527a9d4583d3091793612237fd1cfbbab073895712004da46"
_NAMESPACE = "AutoEIF.ImplicitScalarSourceContract"
_THEOREMS = (
    "AutoEIF.ImplicitScalarSourcePath.hasDerivAt_selectedRoot",
    f"{_NAMESPACE}.exact_contract",
    *tuple(f"AutoEIF.ImplicitScalarSourceWitness.{name}" for name in (
        "joint_strict", "selected_source_derivative", "other_root",
        "jump_root", "jump_anchor", "jump_difference_quotient",
        "one_sided_root", "one_sided_left_error", "singular_joint_strict",
        "singular_root", "singular_continuous", "singular_anchor",
        "singular_not_differentiable")),
)

_CONTRACT = r"""import AutoEIF.ImplicitScalarSourcePath

open Filter
open scoped Topology

namespace AutoEIF.ImplicitScalarSourceContract

-- Independently specified literal proposition. The joint strict derivative
-- belongs to F, never to the selected source q. No final derivative premise.
theorem exact_contract (F : ℝ × ℝ → ℝ) (L : (ℝ × ℝ) →L[ℝ] ℝ)
    (t₀ θ₀ : ℝ) (hF : HasStrictFDerivAt F L (t₀, θ₀))
    (hθ : L (0, 1) ≠ 0) (hzero : F (t₀, θ₀) = 0)
    (q : ℝ → ℝ) (hq : ContinuousAt q t₀) (hq₀ : q t₀ = θ₀)
    (hroot : ∀ᶠ t in 𝓝 t₀, F (t, q t) = 0) :
    HasDerivAt q (-L (1, 0) / L (0, 1)) t₀ := by
  exact AutoEIF.ImplicitScalarSourcePath.hasDerivAt_selectedRoot
    F L t₀ θ₀ hF hθ hzero q hq hq₀ hroot

end AutoEIF.ImplicitScalarSourceContract
"""

_WITNESS = r"""import ImplicitScalarSourceContract
import Mathlib.Analysis.Calculus.FDeriv.Mul
import Mathlib.Analysis.Calculus.Deriv.Abs
import Mathlib.Tactic.FunProp
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

open Filter
open scoped Topology

namespace AutoEIF.ImplicitScalarSourceWitness

noncomputable def sourceF (p : ℝ × ℝ) : ℝ :=
  (p.2 - 1 - 3 * p.1) * (p.2 + 1 + 2 * p.1)

noncomputable def sourceL : (ℝ × ℝ) →L[ℝ] ℝ :=
  (2 : ℝ) • (ContinuousLinearMap.snd ℝ ℝ ℝ -
    (3 : ℝ) • ContinuousLinearMap.fst ℝ ℝ ℝ)

-- Construct the actual joint strict derivative from coordinate/product rules.
theorem joint_strict : HasStrictFDerivAt sourceF sourceL (0, 1) := by
  have ht : HasStrictFDerivAt (fun p : ℝ × ℝ => p.1)
      (ContinuousLinearMap.fst ℝ ℝ ℝ) (0, 1) := hasStrictFDerivAt_fst
  have hq : HasStrictFDerivAt (fun p : ℝ × ℝ => p.2)
      (ContinuousLinearMap.snd ℝ ℝ ℝ) (0, 1) := hasStrictFDerivAt_snd
  have ha := (hq.sub_const (1 : ℝ)).sub (ht.const_smul (3 : ℝ))
  have hb := (hq.add_const (1 : ℝ)).add (ht.const_smul (2 : ℝ))
  have h := ha.mul hb
  change HasStrictFDerivAt sourceF _ (0, 1) at h
  apply h.congr_fderiv
  apply ContinuousLinearMap.ext
  intro p
  change ((1 : ℝ) - 1 - 3 * 0) * (p.2 + 2 * p.1) +
      ((1 : ℝ) + 1 + 2 * 0) * (p.2 - 3 * p.1) =
      2 * (p.2 - 3 * p.1)
  norm_num

-- All source-side premises, including the full neighbourhood root, are proved.
-- The selected source's derivative is obtained solely through the new helper.
theorem selected_source_derivative :
    HasDerivAt (fun t : ℝ => 1 + 3 * t) 3 0 := by
  have h := AutoEIF.ImplicitScalarSourceContract.exact_contract sourceF sourceL 0 1
    joint_strict (by norm_num [sourceL]) (by norm_num [sourceF])
    (fun t : ℝ => 1 + 3 * t) (by fun_prop) (by norm_num)
    (Filter.Eventually.of_forall (fun t => by dsimp [sourceF]; ring))
  have hrate : -sourceL (1, 0) / sourceL (0, 1) = (3 : ℝ) := by
    norm_num [sourceL]
  rw [hrate] at h
  exact h

-- Without the baseline anchor, the other continuous global root is available.
theorem other_root (t : ℝ) : sourceF (t, -1 - 2 * t) = 0 := by
  dsimp [sourceF]
  ring

noncomputable def jump (t : ℝ) : ℝ := by
  classical
  exact if t = 0 then 1 else -1 - 2 * t

-- Root selection and anchor hold, but the difference quotient has a pole.
-- This is an exact identity, not a sampled assertion of discontinuity.
theorem jump_root (t : ℝ) : sourceF (t, jump t) = 0 := by
  by_cases ht : t = 0
  · subst t
    norm_num [jump, sourceF]
  · simpa [jump, ht] using other_root t

theorem jump_anchor : jump 0 = 1 := by norm_num [jump]

theorem jump_difference_quotient (t : ℝ) (ht : t ≠ 0) :
    (jump t - jump 0) / t = -2 / t - 2 := by
  rw [jump_anchor]
  simp only [jump, if_neg ht]
  field_simp [ht] <;> ring

-- A continuous anchored curve can solve the equation only on the right.
-- The nonzero left error prevents silently promoting this to a full root germ.
theorem one_sided_root (t : ℝ) (ht : 0 ≤ t) :
    sourceF (t, 1 + t + 2 * |t|) = 0 := by
  simp only [sourceF, abs_of_nonneg ht]
  ring

theorem one_sided_left_error (t : ℝ) (ht : t < 0) :
    sourceF (t, 1 + t + 2 * |t|) = -4 * t * (2 + t) := by
  simp only [sourceF, abs_of_neg ht]
  ring

noncomputable def singularF (p : ℝ × ℝ) : ℝ := (p.2 - 1)^2 - p.1^2

theorem singular_joint_strict :
    HasStrictFDerivAt singularF (0 : (ℝ × ℝ) →L[ℝ] ℝ) (0, 1) := by
  have ht : HasStrictFDerivAt (fun p : ℝ × ℝ => p.1)
      (ContinuousLinearMap.fst ℝ ℝ ℝ) (0, 1) := hasStrictFDerivAt_fst
  have hq : HasStrictFDerivAt (fun p : ℝ × ℝ => p.2)
      (ContinuousLinearMap.snd ℝ ℝ ℝ) (0, 1) := hasStrictFDerivAt_snd
  have ha := hq.sub_const (1 : ℝ)
  have h := (ha.mul ha).sub (ht.mul ht)
  change HasStrictFDerivAt
    (fun p : ℝ × ℝ => (p.2 - 1) * (p.2 - 1) - p.1 * p.1) _ (0, 1) at h
  have hz := h.congr_fderiv (g' := (0 : (ℝ × ℝ) →L[ℝ] ℝ)) (by
    apply ContinuousLinearMap.ext
    intro p
    change ((1 : ℝ) - 1) * p.2 + ((1 : ℝ) - 1) * p.2 -
        ((0 : ℝ) * p.1 + (0 : ℝ) * p.1) = 0
    norm_num)
  have hfun : singularF = (fun p : ℝ × ℝ =>
      (p.2 - 1) * (p.2 - 1) - p.1 * p.1) := by
    funext p
    change (p.2 - 1)^2 - p.1^2 =
      (p.2 - 1) * (p.2 - 1) - p.1 * p.1
    simp only [pow_two]
  rw [hfun]
  exact hz

theorem singular_root (t : ℝ) : singularF (t, 1 + |t|) = 0 := by
  simp [singularF, sq_abs]

theorem singular_continuous : ContinuousAt (fun t : ℝ => 1 + |t|) 0 := by
  fun_prop

theorem singular_anchor : (1 + |(0 : ℝ)|) = 1 := by norm_num

-- Genuine kernel boundary: smooth equation + continuous anchored root do not
-- give a derivative when the right partial vanishes. No sorry/axiom is used.
theorem singular_not_differentiable :
    ¬ DifferentiableAt ℝ (fun t : ℝ => 1 + |t|) 0 := by
  intro h
  have heq : (fun t : ℝ => (1 + |t|) - 1) = abs := by
    funext t
    ring
  have ha := h.sub_const (1 : ℝ)
  rw [heq] at ha
  exact not_differentiableAt_abs_zero ha

end AutoEIF.ImplicitScalarSourceWitness
"""

_AUDIT = "import ImplicitScalarSourceWitness\n\n" + "\n".join(
    f"#print axioms {theorem}" for theorem in _THEOREMS) + "\n"
_MUTATIONS = {
    "wrong_sign": (
        "HasDerivAt q (-L (1, 0) / L (0, 1)) t₀",
        "HasDerivAt q (L (1, 0) / L (0, 1)) t₀",
    ),
    "inverted_partials": (
        "HasDerivAt q (-L (1, 0) / L (0, 1)) t₀",
        "HasDerivAt q (-L (0, 1) / L (1, 0)) t₀",
    ),
    "missing_denominator": (
        "HasDerivAt q (-L (1, 0) / L (0, 1)) t₀",
        "HasDerivAt q (-L (1, 0)) t₀",
    ),
    "wrong_zero_rate": (
        "HasDerivAt q (-L (1, 0) / L (0, 1)) t₀",
        "HasDerivAt q 0 t₀",
    ),
    "wrong_invertible_partial": (
        "(hθ : L (0, 1) ≠ 0)", "(hθ : L (1, 0) ≠ 0)",
    ),
    "weakened_anchor": (
        "(hq₀ : q t₀ = θ₀)", "(hq₀ : F (t₀, q t₀) = 0)",
    ),
    "one_sided_continuity": (
        "(hq : ContinuousAt q t₀)",
        "(hq : ContinuousWithinAt q (Set.Ici t₀) t₀)",
    ),
    "one_sided_root_neighborhood": (
        "(hroot : ∀ᶠ t in 𝓝 t₀, F (t, q t) = 0)",
        "(hroot : ∀ᶠ t in 𝓝[Set.Ici t₀] t₀, F (t, q t) = 0)",
    ),
}


def _mutated_contract(name):
    before, after = _MUTATIONS[name]
    assert _CONTRACT.count(before) == 1, (name, before)
    return _CONTRACT.replace(before, after).replace(
        _NAMESPACE, f"AutoEIF.ImplicitScalarSourceMutation_{name}")


def _equation(t, q):
    return (q - 1 - 3 * t) * (q + 1 + 2 * t)


def test_implicit_polynomial_source_exact_oracle():
    # Independent exact central coefficients of the polynomial, not the helper.
    for h in (F(1, 2), F(1, 4), F(1, 16)):
        dt = (_equation(h, F(1)) - _equation(-h, F(1))) / (2 * h)
        dq = (_equation(F(0), 1 + h) - _equation(F(0), 1 - h)) / (2 * h)
        assert dt == -6 and dq == 2
        assert -dt / dq == 3
        assert -dq / dt == F(1, 3) != 3
        for t in (-h, h):
            q = 1 + 3 * t
            assert _equation(t, q) == 0 and (q - 1) / t == 3
    assert _equation(F(0), F(1)) == 0
    for mutant in (F(-3), F(1, 3), F(-1, 3), F(6), F(0)):
        assert mutant != 3


def test_implicit_singular_partial_exact_boundary():
    # These quotient identities are also certified non-differentiable in Lean.
    for h in (F(1, 2), F(1, 4), F(1, 16)):
        assert (h**2 - (-h)**2) / (2 * h) == 0
        for t in (-h, h):
            q = 1 + abs(t)
            assert (q - 1)**2 - t**2 == 0
            assert (q - 1) / t == (1 if t > 0 else -1)


def test_implicit_anchor_continuity_and_neighborhood_boundaries():
    # Distinct semantic boundaries; these are not source theorem applications.
    for n in (2, 4, 8, 16):
        for t in (F(-1, n), F(1, n)):
            other = -1 - 2 * t
            assert _equation(t, other) == 0
            assert (other + 1) / t == -2
            jump = other  # jump(0)=1, but jump(t) is the other root for t != 0.
            assert (jump - 1) / t == -2 / t - 2
            # This selector follows the anchored linear branch on the right,
            # and the other exact root on the left: right continuity alone
            # cannot identify a two-sided root germ.
            right_continuous_jump = 1 + 3 * t if t >= 0 else other
            assert _equation(t, right_continuous_jump) == 0
            assert (right_continuous_jump - 1) / t == (
                3 if t > 0 else -2 / t - 2)
            right_only = 1 + t + 2 * abs(t)
            if t > 0:
                assert _equation(t, right_only) == 0
                assert (right_only - 1) / t == 3
            else:
                assert _equation(t, right_only) == -4 * t * (2 + t) != 0
                assert (right_only - 1) / t == -1
    assert -1 != 1  # The other continuous branch fails the declared anchor.


@pytest.fixture(scope="module")
def implicit_kernel(tmp_path_factory, request):
    root = tmp_path_factory.mktemp("implicit_scalar_source").resolve()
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
    companion = package / f"{_HELPER}.lean"
    companion.write_bytes((_REPO / "lean/proofs" / f"{_HELPER}.lean").read_bytes())
    assert _digest(companion) == _EXPECTED_HELPER_SHA256, "implicit helper source drift"
    contract = root / "ImplicitScalarSourceContract.lean"
    contract.write_text(_CONTRACT, encoding="utf-8")
    witness = root / "ImplicitScalarSourceWitness.lean"
    witness.write_text(_WITNESS, encoding="utf-8")
    audit = root / "ImplicitScalarSourceAudit.lean"
    audit.write_text(_AUDIT, encoding="utf-8")
    external_path = DEFAULT_CONFIG.lean_path()
    lean_path = str(root) + os.pathsep + external_path
    boundary = containment.probe(containment.lean_ro_paths(
        DEFAULT_CONFIG.lean_exe, external_path))
    report = {
        "scope": "JOINT_STRICT_SCALAR_IMPLICIT_SOURCE_COMPONENT_ONLY",
        "original_source_cases_accepted": [],
        "original_A09_C01_source_or_model_binding_proved": False,
        "all_QMD_or_EIF_claim": False,
        "audit_qualification": "DIRECT_TRUSTED_SOURCE_AXIOM_LISTING_ONLY",
        "complete": False, "phase": "ENVIRONMENT", "theorems": _THEOREMS,
        "companion_source_sha256": _digest(companion),
        "test_source_sha256": _digest(Path(__file__).resolve()),
        "compile_utilities_sha256": _digest(_REPO / "tests/test_joined_condexp_integrable_path.py"),
        "contract_source_sha256": _digest(contract),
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
        assert not cached.exists(), f"unexpected external implicit-component cache: {cached}"
    options = {"lean_path": lean_path, "boundary": boundary, "report": report}
    _compile(root, companion, label="companion", timeout=1200, **options)
    _compile(root, contract, label="contract", timeout=300, **options)
    _compile(root, witness, label="witness", timeout=600, **options)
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
                    reason="explicit REQUIRE_LEAN=1 implicit scalar source component gate")
@pytest.mark.slow
def test_real_lean_implicit_scalar_source_contract(implicit_kernel):
    _, report, _, _ = implicit_kernel
    assert report["complete"] and report["positive_passed"]


@pytest.mark.skipif(os.environ.get("REQUIRE_LEAN") != "1",
                    reason="explicit REQUIRE_LEAN=1 positive-first implicit-source mutations")
@pytest.mark.slow
@pytest.mark.parametrize("mutation", tuple(_MUTATIONS))
def test_real_lean_implicit_scalar_source_wrong_contract(implicit_kernel, mutation):
    root, positive, boundary, lean_path = implicit_kernel
    assert positive["complete"] and positive["positive_passed"]
    report = copy.deepcopy(positive)
    source = root / f"ImplicitScalarSourceMutation_{mutation}.lean"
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
