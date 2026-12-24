"""Score-span source on declared geometry, not model legality.

Helper contract with rational controls. No route, full-model EIF, or compiled-dependency
authentication claim is made.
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
from autoeif.ir import candidate_hash
from autoeif.numeric import DiscreteLaw, eval_ir
from autoeif.pipeline import run
from autoeif.spec import ProblemSpec

_REPO = Path(__file__).resolve().parents[1]
_THEOREM = "AutoEIF.ScoreSpanSourcePath.hasDerivAt_integral_restricted_affine"
_WITNESS = "AutoEIF.ScoreSpanSourceContract.exact_contract"

_CONTRACT = r"""import AutoEIF.ScoreSpanSourcePath
open MeasureTheory
open AsymptoticStatistics.Core
open AsymptoticStatistics.Core.Hilbert
open scoped ENNReal InnerProductSpace
namespace AutoEIF.ScoreSpanSourceContract

-- Independently specified source and restricted derivative. No premise asserts
-- a final derivative, candidate correctness, or statistical model membership.
theorem exact_contract {Ω : Type*} [MeasurableSpace Ω]
    (P : Measure Ω) [IsProbabilityMeasure P]
    (f : Ω → ℝ) (hf : MemLp f 2 P)
    (T : Submodule ℝ ↥(L2ZeroMean P)) (g : ↥T)
    (s : Ω → ℝ) {M : ℝ} (hM : 0 < M)
    (hb : ∀ ω, |s ω| ≤ M) (hs : Measurable s)
    (hrep : (((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P) : Ω → ℝ) =ᵐ[P] s) :
    HasDerivAt
      (fun t : ℝ => ∫ ω, f ω ∂(AutoEIF.PsiDeriv.affinePath P s t))
      (((_root_.innerSL ℝ (hf.toLp f)).comp
        ((L2ZeroMean P).subtypeL.comp T.subtypeL)) g) 0 ∧
    (∀ t : ℝ, |t| < 1 / M →
      IsProbabilityMeasure (AutoEIF.PsiDeriv.affinePath P s t)) := by
  exact AutoEIF.ScoreSpanSourcePath.hasDerivAt_integral_restricted_affine
    P f hf T g s hM hb hs hrep

-- Same bridge with a distinct kernel, without claiming candidate membership.
theorem second_moment_contract {Ω : Type*} [MeasurableSpace Ω]
    (P : Measure Ω) [IsProbabilityMeasure P]
    (Y : Ω → ℝ) (hY2 : MemLp (fun ω => Y ω ^ 2) 2 P)
    (T : Submodule ℝ ↥(L2ZeroMean P)) (g : ↥T)
    (s : Ω → ℝ) {M : ℝ} (hM : 0 < M)
    (hb : ∀ ω, |s ω| ≤ M) (hs : Measurable s)
    (hrep : (((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P) : Ω → ℝ) =ᵐ[P] s) :
    HasDerivAt
      (fun t : ℝ => ∫ ω, Y ω ^ 2 ∂(AutoEIF.PsiDeriv.affinePath P s t))
      (((_root_.innerSL ℝ (hY2.toLp (fun ω => Y ω ^ 2))).comp
        ((L2ZeroMean P).subtypeL.comp T.subtypeL)) g) 0 :=
  (exact_contract P (fun ω => Y ω ^ 2) hY2 T g s hM hb hs hrep).1
end AutoEIF.ScoreSpanSourceContract
"""

_NONZERO = r"""import ScoreSpanSourceContract
open MeasureTheory
open AsymptoticStatistics.Core
open AsymptoticStatistics.Core.Hilbert
open AutoEIF.PsiDeriv AutoEIF.PsiDeriv.Example
open scoped ENNReal InnerProductSpace
namespace AutoEIF.ScoreSpanSourceNonzero
noncomputable def score : CandidateIF coin where
  raw := sCoin
  memLp2 := MemLp.of_bound Measurable.of_discrete.aestronglyMeasurable 1
    (Filter.Eventually.of_forall (fun b => by
      simpa only [Real.norm_eq_abs] using sCoin_bounded b))
  mean_zero := sCoin_mean_zero

theorem actual_nonzero_derivative :
    HasDerivAt (fun t : ℝ => ∫ b, yCoin b ∂(affinePath coin sCoin t))
      ((1 : ℝ) / 2) 0 := by
  have hy : MemLp yCoin 2 coin := by
    apply MemLp.of_bound Measurable.of_discrete.aestronglyMeasurable 1
    exact Filter.Eventually.of_forall (fun b => by cases b <;> simp [yCoin])
  let T : Submodule ℝ ↥(L2ZeroMean coin) :=
    Submodule.span ℝ {score.toL2ZeroMean}
  let g : ↥T := ⟨score.toL2ZeroMean, Submodule.mem_span_singleton_self _⟩
  have hrep : (((g : ↥(L2ZeroMean coin)) : Lp ℝ 2 coin) : Bool → ℝ)
      =ᵐ[coin] sCoin := score.coeFn_toL2ZeroMean
  have h := (AutoEIF.ScoreSpanSourceContract.exact_contract
    coin yCoin hy T g sCoin one_pos sCoin_bounded Measurable.of_discrete hrep).1
  change HasDerivAt _
    (inner ℝ (hy.toLp yCoin) ((g : ↥(L2ZeroMean coin)) : Lp ℝ 2 coin)) 0 at h
  rw [inner_toLp_eq_integral hy _ hrep, yCoin_sCoin_integral] at h
  exact h
theorem actual_rate_nonzero : (1 : ℝ) / 2 ≠ 0 := by norm_num
end AutoEIF.ScoreSpanSourceNonzero
"""

_AUDITED = (_THEOREM, _WITNESS,
            "AutoEIF.ScoreSpanSourceContract.second_moment_contract",
            "AutoEIF.ScoreSpanSourceNonzero.actual_nonzero_derivative",
            "AutoEIF.ScoreSpanSourceNonzero.actual_rate_nonzero")


def _contract_mutations():
    """Change only the independent proposition; retain the helper application.

    Each negative is a well-formed attempted use of the successful helper,
    rejected at Lean's theorem-application type check. These are component
    contract controls, not hardened production certificate mutation tests.
    No statistical model is invented to manufacture a model-membership claim.
    """
    control = (_CONTRACT.split("-- Same bridge with a distinct kernel", 1)[0]
               + "end AutoEIF.ScoreSpanSourceContract\n")
    rate = ("(((_root_.innerSL ℝ (hf.toLp f)).comp\n"
            "        ((L2ZeroMean P).subtypeL.comp T.subtypeL)) g)")
    representative = (
        "(hrep : (((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P) : Ω → ℝ) =ᵐ[P] s)")
    replacements = {
        "derivative_sign": (rate, f"(-{rate})", 1),
        "derivative_scale": (rate, f"(2 * {rate})", 1),
        "source_kernel": ("∫ ω, f ω ∂", "∫ ω, (f ω) ^ 2 ∂", 1),
        "lost_representative": (representative, "(hrep : s =ᵐ[P] s)", 1),
        "noncentered_path": (
            "affinePath P s t", "affinePath P (fun ω => s ω + 1) t", 2),
        "wrong_direction": (rate, rate[:-2] + "(0 : ↥T))", 1),
        "global_probability": ("∀ t : ℝ, |t| < 1 / M →", "∀ t : ℝ,", 1),
    }
    mutations = {}
    for name, (old, new, count) in replacements.items():
        assert control.count(old) == count, (name, "mutation anchor drift")
        mutated = control.replace(old, new)
        assert mutated != control
        # The reference theorem and its argument application stay unchanged.
        assert mutated.split(" := by\n", 1)[1] == control.split(" := by\n", 1)[1]
        mutations[name] = mutated
    return control, mutations


def test_original_a15_same_input_candidate_and_retained_source(tmp_path):
    source = _REPO / "examples/specs/restricted_score_span_mean.json"
    spec = ProblemSpec.from_dict(json.loads(source.read_text(encoding="utf-8")))
    assert spec.estimand.kind == "mean" and spec.model.kind == "score_span"
    assert dict(spec.model.generator) == {"of": "Y"}
    ys, ps = (F(0), F(1), F(3)), (F(1, 6), F(1, 3), F(1, 2))
    law = DiscreteLaw(("Y",), tuple((y,) for y in ys), ps, "P3 nonzero law")
    result = run(spec, laws=[law], artifact_dir=tmp_path,
                 skip_formal=True, skip_continuous=True)
    assert result.numerical.status == "PASS", result.to_dict()
    assert result.derivative_node is not None
    assert result.candidate_sha == candidate_hash(result.candidate_node)
    assert result.derivative_sha == candidate_hash(result.derivative_node)
    candidate = tuple(eval_ir(result.candidate_node, {"Y": y}, law) for y in ys)
    retained = tuple(eval_ir(result.derivative_node, {"Y": y}, law) for y in ys)
    score = tuple(y - F(11, 6) for y in ys)
    assert candidate == score
    assert sum(p * h * s for p, h, s in zip(ps, retained, score)) == F(53, 36)
    assert sum(p * c for p, c in zip(ps, candidate)) == 0


def test_exact_nonzero_source_model_and_candidate_controls():
    ys, ps = (F(0), F(1), F(3)), (F(1, 6), F(1, 3), F(1, 2))

    def expectation(values):
        return sum(p * v for p, v in zip(ps, values))

    mean = expectation(ys)
    score = tuple(y - mean for y in ys)
    rate = expectation(tuple(y * s for y, s in zip(ys, score)))
    assert mean == F(11, 6) and rate == F(53, 36) and rate != 0
    assert expectation(score) == 0
    t = F(1, 10)
    tilted = tuple(p * (1 + t * s) for p, s in zip(ps, score))
    assert all(p > 0 for p in tilted) and sum(tilted) == 1
    assert sum(p * y for p, y in zip(tilted, ys)) == mean + t * rate
    # A probability tilt need not preserve a model constraint fixing P(Y=0).
    assert tilted[0] != ps[0]
    second = tuple(y * y for y in ys)
    second_rate = expectation(tuple(y2 * s for y2, s in zip(second, score)))
    assert second_rate == F(179, 36) and second_rate != rate
    wrong_generator = tuple(y2 - expectation(second) for y2 in second)
    assert wrong_generator[0] * score[1] != wrong_generator[1] * score[0]
    assert expectation(tuple(2 * s * s for s in score)) != rate
    # Wrong centering is invisible to mean-zero score action: check it itself.
    assert expectation(ys) != 0


@pytest.fixture
def retained_score_span_scratch(tmp_path, request):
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


@pytest.mark.skipif(os.environ.get("REQUIRE_LEAN") != "1",
                    reason="explicit REQUIRE_LEAN=1 frozen source contract only")
@pytest.mark.slow
def test_real_lean_score_span_source_contract(retained_score_span_scratch):
    assert DEFAULT_CONFIG.available(), "REQUIRE_LEAN=1 requires pinned Lean dependencies"
    root = retained_score_span_scratch
    package = root / "AutoEIF"
    package.mkdir()
    dependency = package / "PsiDeriv.lean"
    dependency.write_bytes((_REPO / "lean/proofs/PsiDeriv.lean").read_bytes())
    helper = _REPO / "lean/proofs/ScoreSpanSourcePath.lean"
    companion = package / helper.name
    if helper.is_file():
        companion.write_bytes(helper.read_bytes())
    witness = root / "ScoreSpanSourceContract.lean"
    witness.write_text(_CONTRACT, encoding="utf-8")
    nonzero = root / "ScoreSpanSourceNonzero.lean"
    nonzero.write_text(_NONZERO, encoding="utf-8")
    audit = root / "ScoreSpanSourceAudit.lean"
    audit.write_text("import ScoreSpanSourceNonzero\n" + "\n".join(
        f"#print axioms {name}" for name in _AUDITED) + "\n", encoding="utf-8")
    external = DEFAULT_CONFIG.lean_path()
    lean_path = str(root) + os.pathsep + external
    boundary = containment.probe(containment.lean_ro_paths(DEFAULT_CONFIG.lean_exe, external))
    report = {
        "scope": "BOUNDED_AFFINE_SOURCE_ON_DECLARED_SUBSPACE_ONLY",
        "model_path_connection": "MODEL_GEOMETRY_REQUIRED",
        "audit_qualification": "DIRECT_TRUSTED_SOURCE_AXIOM_LISTING_ONLY",
        "complete": False, "phase": "ENVIRONMENT", "theorem": _THEOREM,
        "witness": _WITNESS, "dependency_source_sha256": _digest(dependency),
        "companion_source_sha256": _digest(companion) if companion.is_file() else None,
        "witness_source_sha256": _digest(witness), "nonzero_source_sha256": _digest(nonzero),
        "audit_source_sha256": _digest(audit),
        "lean_executable": str(DEFAULT_CONFIG.lean_exe), "lean_path": lean_path,
        "contained": boundary.available, "containment": boundary.mechanism,
        "containment_reason": boundary.reason,
        "compiled_external_dependencies_authenticated": False, "stages": {},
    }
    _save(root, report)
    assert boundary.available or boundary.allowed_uncontained, boundary.reason
    for entry in DEFAULT_CONFIG.lean_path_entries():
        assert not (entry / "AutoEIF/ScoreSpanSourcePath.olean").exists()
    options = {"lean_path": lean_path, "boundary": boundary, "report": report}
    _compile(root, dependency, label="dependency", timeout=900, **options)
    if companion.is_file():
        _compile(root, companion, label="companion", timeout=600, **options)
    # The check must fail inside Lean (missing helper) after the fresh dependency compile.
    _compile(root, witness, label="contract", timeout=300, **options)
    assert companion.is_file(), "accepted source helper requires frozen source"
    _compile(root, nonzero, label="nonzero", timeout=300, **options)
    checked = _compile(root, audit, label="audit", timeout=300, **options)
    transcript = checked.stdout + "\n" + checked.stderr
    report["axioms"] = {}
    for theorem in _AUDITED:
        axioms = parse_axioms(transcript, theorem)
        report["axioms"][theorem] = axioms
        _save(root, report)
        assert axioms is not None, f"missing or ambiguous axiom audit: {theorem}"
        assert set(axioms) <= STANDARD_AXIOMS, (theorem, axioms)

    # No negative counts until all earlier positive kernel and axiom gates pass.
    report["positive_gates_complete"] = True
    report["mutation_scope"] = "HELPER_APPLICATION_TYPE_CHECK_ONLY"
    report["mutations"] = {}
    _save(root, report)
    control, mutations = _contract_mutations()
    control_path = root / "ScoreSpanMutationControl.lean"
    control_path.write_text(control, encoding="utf-8")
    _compile(root, control_path, label="mutation_control", timeout=300, **options)
    for name, source in mutations.items():
        mutant = root / f"ScoreSpanMutation_{name}.lean"
        mutant.write_text(source, encoding="utf-8")
        label = f"mutation_{name}"
        with pytest.raises(AssertionError, match=f"{label}: Lean exit 1;"):
            _compile(root, mutant, label=label, timeout=300, **options)
        stage = report["stages"][label]
        assert stage["status"] == "COMPILE_FAILED" and stage["returncode"] == 1
        assert not mutant.with_suffix(".olean").exists()
        diagnostic = ((root / f"{label}.stdout.txt").read_text(encoding="utf-8")
                      + (root / f"{label}.stderr.txt").read_text(encoding="utf-8"))
        assert "type mismatch" in diagnostic.lower(), (name, diagnostic)
        for forbidden in ("unknown identifier", "unknown module", "unexpected token",
                          "object file", "maximum recursion depth", "maximum heartbeats"):
            assert forbidden not in diagnostic.lower(), (name, diagnostic)
        report["mutations"][name] = {
            "status": "REJECTED_TYPE_MISMATCH",
            "source_sha256": _digest(mutant),
            "positive_control_sha256": _digest(control_path),
            "returncode": stage["returncode"],
        }
        _save(root, report)
    report.update(complete=True, phase="COMPLETE")
    _save(root, report)
