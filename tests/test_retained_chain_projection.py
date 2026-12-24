"""Retained chain blocks project onto their declared geometric span.

These are independent primitive controls, not a proof of model-score
attainability. Kernel checks compile repository preludes against the existing
read-only Lean configuration; they do not build or modify any dependency.
"""
from fractions import Fraction as F
from pathlib import Path

import pytest

from autoeif.formal.config import DEFAULT_CONFIG
from autoeif.formal.runner import (
    STANDARD_AXIOMS,
    _scan_source,
    check_artifact,
    parse_axioms,
)
from autoeif.model_compiler import Factor, compile_factorized
from autoeif.numeric import DiscreteLaw
from autoeif.projection import inner, project

PROOFS = Path(__file__).resolve().parents[1] / "lean" / "proofs"
NEW_PROOF = PROOFS / "RetainedBlockProjection.lean"
NAMESPACE = "AutoEIF.RetainedBlockProjection"
THEOREMS = (
    "blockCandidate_memBlock",
    "retainedCandidate_mem_span",
    "retained_projection_normal_equations",
    "retained_projection_residual_orthogonal",
    "retained_projection_isEIF",
)

# Unlike mutating a CandidateIF's raw field, this constructor retains valid
# L²/centering proofs. Its membership proof is separate from normal equations.
WRONG_SIGN_CONTROLS = r"""
namespace AutoEIF.RetainedBlockProjection.Control
open AsymptoticStatistics.Core
open AsymptoticStatistics.Core.Hilbert
open AutoEIF.Projection

variable {Ω : Type*} [m₀ : MeasurableSpace Ω]
variable {P : Measure Ω} [IsProbabilityMeasure P]

theorem wrong_sign_is_member
    (F : ℕ → MeasurableSpace Ω) (hmono : Monotone F) (hle : ∀ j, F j ≤ m₀)
    (S : Finset ℕ) (h : CandidateIF P) :
    (smulC (-1) (retainedCandidate F hmono hle S h)).toL2ZeroMean ∈
      Submodule.span ℝ (retainedGenerators (P := P) F S) := by
  rw [smulC_toL2]
  exact Submodule.smul_mem _ (-1 : ℝ) (retainedCandidate_mem_span F hmono hle S h)

theorem wrong_sign_cannot_represent
    (F : ℕ → MeasurableSpace Ω) (hmono : Monotone F) (hle : ∀ j, F j ≤ m₀)
    (n : ℕ) (hFn : F n = m₀) (hF0 : F 0 = ⊥)
    (S : Finset ℕ) (hS : S ⊆ Finset.range n)
    (h : CandidateIF P) (hMeas : StronglyMeasurable h.raw)
    (hne : (retainedCandidate F hmono hle S h).toL2ZeroMean ≠ 0) :
    ¬ (∀ s ∈ Submodule.span ℝ (retainedGenerators (P := P) F S),
      ⟪(smulC (-1) (retainedCandidate F hmono hle S h)).toL2ZeroMean, s⟫_ℝ =
        ⟪h.toL2ZeroMean, s⟫_ℝ) := by
  intro hwrong
  have hm := retainedCandidate_mem_span F hmono hle S h
  have hgood := retained_projection_normal_equations F hmono hle n hFn hF0 S hS h hMeas
    (retainedCandidate F hmono hle S h).toL2ZeroMean hm
  have hbad := hwrong (retainedCandidate F hmono hle S h).toL2ZeroMean hm
  have hneg :
      ⟪(smulC (-1) (retainedCandidate F hmono hle S h)).toL2ZeroMean,
        (retainedCandidate F hmono hle S h).toL2ZeroMean⟫_ℝ =
      (-1 : ℝ) * ⟪(retainedCandidate F hmono hle S h).toL2ZeroMean,
        (retainedCandidate F hmono hle S h).toL2ZeroMean⟫_ℝ :=
    inner_smulC_left (-1) (retainedCandidate F hmono hle S h)
      (retainedCandidate F hmono hle S h).toL2ZeroMean
  rw [hneg] at hbad
  have hz : ⟪(retainedCandidate F hmono hle S h).toL2ZeroMean,
      (retainedCandidate F hmono hle S h).toL2ZeroMean⟫_ℝ = 0 := by
    linarith
  exact hne ((inner_self_eq_zero (𝕜 := ℝ)).mp hz)

#print axioms wrong_sign_is_member
#print axioms wrong_sign_cannot_represent
end AutoEIF.RetainedBlockProjection.Control
"""

WRONG_SIGN_FALSE_CLAIM = r"""
namespace AutoEIF.RetainedBlockProjection.Control
open AsymptoticStatistics.Core
open AsymptoticStatistics.Core.Hilbert
open AutoEIF.Projection

variable {Ω : Type*} [m₀ : MeasurableSpace Ω]
variable {P : Measure Ω} [IsProbabilityMeasure P]

theorem wrong_sign_false_normal_equations
    (F : ℕ → MeasurableSpace Ω) (hmono : Monotone F) (hle : ∀ j, F j ≤ m₀)
    (n : ℕ) (hFn : F n = m₀) (hF0 : F 0 = ⊥)
    (S : Finset ℕ) (hS : S ⊆ Finset.range n)
    (h : CandidateIF P) (hMeas : StronglyMeasurable h.raw) :
    ∀ s ∈ Submodule.span ℝ (retainedGenerators (P := P) F S),
      ⟪(smulC (-1) (retainedCandidate F hmono hle S h)).toL2ZeroMean, s⟫_ℝ =
        ⟪h.toL2ZeroMean, s⟫_ℝ := by
  exact retained_projection_normal_equations F hmono hle n hFn hF0 S hS h hMeas

end AutoEIF.RetainedBlockProjection.Control
"""


def _source(new_source=None):
    """Hoist imports, retaining each prelude body verbatim and in order."""
    sources = [
        (PROOFS / "Projection.lean").read_text(encoding="utf-8"),
        (PROOFS / "FactorizedTangent.lean").read_text(encoding="utf-8"),
        NEW_PROOF.read_text(encoding="utf-8") if new_source is None else new_source,
    ]
    imports, bodies = [], []
    for source in sources:
        body = []
        for line in source.splitlines():
            if line.startswith("import "):
                if line not in imports:
                    imports.append(line)
            else:
                body.append(line)
        bodies.append("\n".join(body))
    return "\n".join(imports) + "\n\n" + "\n\n".join(bodies) + "\n"


def _kernel_diagnostic(result):
    # A mapping assertion is abbreviated by pytest and hid the first measured
    # compiler failure. Preserve the actual diagnostic, not only its status.
    return (f"{result.status}: {result.reason}\n"
            f"Lean stdout:\n{result.stdout or ''}\n"
            f"Lean stderr:\n{result.stderr or ''}")


def test_retained_projection_declares_and_audits_its_contract():
    source = NEW_PROOF.read_text(encoding="utf-8")
    assert _scan_source(_source()) is None
    for name in THEOREMS:
        assert f"theorem {name}" in source
        assert f"#print axioms {name}" in source
    # The construction must reuse the actual block and generic-span results.
    for dependency in (
        "block_projection_memBlockL2", "blocks_orthogonal",
        "block_sum_eq_centred", "inner_eq_on_span",
        "isEIF_of_normal_equations",
    ):
        assert dependency in source
    assert "SCORE ATTAINABILITY IS OPEN" in source
    assert "closed" in source.lower()


def _chain(first, second):
    return compile_factorized(("X", "Y"), [
        Factor(of="X", given=(), status=first),
        Factor(of="Y", given=("X",), status=second),
    ])


def test_primitive_correlated_control_is_not_vacuous():
    law = DiscreteLaw(
        ("X", "Y"), ((F(0), F(0)), (F(0), F(1)), (F(1), F(0)), (F(1), F(1))),
        (F(1, 10), F(2, 10), F(3, 10), F(4, 10)),
    )
    raw = [point[1] for point in law.support]
    centered = [value - F(3, 5) for value in raw]
    retained = [F(1, 15), F(1, 15), F(-1, 35), F(-1, 35)]
    tangent = _chain("unrestricted", "known")
    assert project(tangent, law, raw) == retained
    assert project(tangent, law, retained) == retained
    residual = [left - right for left, right in zip(centered, retained)]
    assert inner(law, residual, retained) == 0
    assert inner(law, retained, retained) > 0
    # A sign mutation fails normal equations despite remaining in the span.
    assert inner(law, [-v for v in retained], retained) != inner(law, centered, retained)
    # Keeping an excluded block fails membership, even though it represents the derivative.
    assert centered != retained
    assert project(tangent, law, centered) != centered
    assert project(_chain("known", "known"), law, raw) == [F(0)] * 4
    assert project(_chain("unrestricted", "unrestricted"), law, raw) == centered
    assert tangent.status == "TANGENT_UNVERIFIED"


lean_available = pytest.mark.skipif(
    not DEFAULT_CONFIG.available(),
    reason="Lean toolchain / prebuilt StatLean oleans not available here",
)


@lean_available
def test_retained_projection_real_lean_and_standard_axioms(tmp_path):
    result = check_artifact(
        _source() + WRONG_SIGN_CONTROLS, f"{NAMESPACE}.retained_projection_isEIF",
        tmp_path / "retained.lean", timeout=3000,
        required_modules=("StatLean.AsymptoticStatistics.Core.EIF",),
    )
    assert result.status == "VERIFIED", _kernel_diagnostic(result)
    output = (result.stdout or "") + "\n" + (result.stderr or "")
    for name in THEOREMS:
        axioms = parse_axioms(output, f"{NAMESPACE}.{name}")
        assert axioms is not None and set(axioms) <= STANDARD_AXIOMS, (name, axioms)
    for name in ("wrong_sign_is_member", "wrong_sign_cannot_represent"):
        axioms = parse_axioms(output, f"{NAMESPACE}.Control.{name}")
        assert axioms is not None and set(axioms) <= STANDARD_AXIOMS, (name, axioms)
    # A library theorem is not a generated target/derivative binding certificate.
    assert not result.type_checked
    assert not result.candidate_bound


@lean_available
def test_malformed_block_difference_is_kernel_rejected(tmp_path):
    old = "(P[h.raw | F (j + 1)]) - (P[h.raw | F j])"
    new = "(P[h.raw | F (j + 1)]) + (P[h.raw | F j])"
    source = NEW_PROOF.read_text(encoding="utf-8")
    assert source.count(old) == 1, "mutation must alter exactly its intended definition"
    mutant = _source(source.replace(old, new))
    assert _scan_source(mutant) is None, "the control must reach Lean, not a source ban"
    result = check_artifact(
        mutant, f"{NAMESPACE}.retained_projection_isEIF",
        tmp_path / "mutant.lean", timeout=3000,
        required_modules=("StatLean.AsymptoticStatistics.Core.EIF",),
    )
    assert result.status == "PROOF_FAILED", _kernel_diagnostic(result)
    assert result.returncode != 0


@lean_available
def test_well_typed_wrong_sign_normal_equations_are_kernel_rejected(tmp_path):
    # The positive test separately establishes this exact negative candidate's
    # well-typedness and membership, and proves failure when the projection is
    # nonzero. Here only the claimed normal equations are wrong.
    mutant = _source() + WRONG_SIGN_CONTROLS + WRONG_SIGN_FALSE_CLAIM
    assert _scan_source(mutant) is None
    result = check_artifact(
        mutant, f"{NAMESPACE}.Control.wrong_sign_false_normal_equations",
        tmp_path / "wrong_sign.lean", timeout=3000,
        required_modules=("StatLean.AsymptoticStatistics.Core.EIF",),
    )
    assert result.status == "PROOF_FAILED", _kernel_diagnostic(result)
    assert result.returncode != 0
