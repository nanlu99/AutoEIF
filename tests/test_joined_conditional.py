"""Complete conditional scalar derivatives and fixed/moving-law controls.

The finite-law controls are independent mathematical falsifiers, not formal
certificates. The real Lean test checks the reusable theorem, with every
declaration replayed and audited by the existing runner.
"""
import json
import re
from fractions import Fraction as F
from pathlib import Path

import pytest

from autoeif.formal.config import DEFAULT_CONFIG
from autoeif.formal.runner import STANDARD_AXIOMS, _scan_source, check_artifact, parse_axioms

PROOF = Path(__file__).resolve().parents[1] / "lean/proofs/CondExpPath.lean"
NAMESPACE = "AutoEIF.CondExpPath"
THEOREMS = (
    "affinePath_reverse_ac",
    "condExp_affinePath_baseline_ae",
    "hasDerivAt_integral_weighted_ratio_square",
    "hasDerivAt_condExp_square_affine",
    "hasDerivAt_condExp_square_fixed",
)
REPRESENTER_THEOREMS = (
    "condExp_square_rate_eq_integral",
    "condExp_square_gradient_memLp_zero",
    "hasDerivAt_condExp_square_centered",
)


def _mean_square(t, *, fixed_outer=False, freeze_inner=False):
    # Same baseline P and Q. The two curves differ only in whether the
    # OUTER measure moves; equality of baseline laws must not erase this.
    z, y, score = (0, 0, 1, 1), (0, 2, 1, 5), (-1, 0, 0, 1)
    weights = tuple((1 + t * s) / 4 for s in score)
    means = {}
    for level in (0, 1):
        indices = [i for i in range(4) if z[i] == level]
        inner = (F(1, 4),) * 4 if freeze_inner else weights
        means[level] = (sum(inner[i] * y[i] for i in indices)
                        / sum(inner[i] for i in indices))
    outer = (F(1, 4),) * 4 if fixed_outer else weights
    return sum(outer[i] * means[z[i]] ** 2 for i in range(4))


def _slope(**kwargs):
    epsilon = F(1, 100000)
    return (_mean_square(epsilon, **kwargs) - _mean_square(-epsilon, **kwargs)) / (2 * epsilon)


def test_complete_scalar_distinguishes_inner_and_outer_variation():
    assert _mean_square(F(0)) == _mean_square(F(0), fixed_outer=True) == 5
    moving, fixed, frozen = _slope(), _slope(fixed_outer=True), _slope(freeze_inner=True)
    assert abs(moving - F(11, 2)) < F(1, 10**8)
    assert abs(fixed - F(7, 2)) < F(1, 10**8)
    assert frozen == 2
    assert abs(moving - fixed) > 1  # omitted outer variation / wrong fixed law
    assert abs(moving - frozen) > 1  # frozen law-dependent conditional
    assert abs(moving + F(11, 2)) > 1  # sign reversal


def test_conditional_derivative_declares_complete_scalar_contract():
    source = PROOF.read_text(encoding="utf-8")
    assert _scan_source(source) is None
    for name in THEOREMS:
        assert f"theorem {name}" in source
        assert f"#print axioms {name}" in source
    assert "hasDerivAt_integral_of_dominated_loc_of_deriv_le" in source
    assert "withDensity_absolutelyContinuous'" in source


def test_conditional_centered_bridge_declares_regular_representer():
    source = PROOF.read_text(encoding="utf-8")
    for name in REPRESENTER_THEOREMS:
        assert f"theorem {name}" in source
        assert f"#print axioms {name}" in source


@pytest.mark.skipif(not DEFAULT_CONFIG.available(), reason="pinned Lean environment unavailable")
def test_complete_conditional_scalar_real_lean_and_axioms(tmp_path):
    source = PROOF.read_text(encoding="utf-8")
    result = check_artifact(
        source, f"{NAMESPACE}.hasDerivAt_condExp_square_affine",
        tmp_path / "conditional.lean", timeout=3000,
        required_modules=(),
    )
    assert result.status == "VERIFIED", (
        f"{result.status}: {result.reason}\n{result.stdout or ''}\n{result.stderr or ''}"
    )
    output = (result.stdout or "") + "\n" + (result.stderr or "")
    for name in THEOREMS + REPRESENTER_THEOREMS:
        axioms = parse_axioms(output, f"{NAMESPACE}.{name}")
        assert axioms is not None and set(axioms) <= STANDARD_AXIOMS, (name, axioms)
    # Reusable calculus theorems alone are not target/candidate-bound certificates.
    assert not result.type_checked
    assert not result.candidate_bound


@pytest.mark.skipif(not DEFAULT_CONFIG.available(), reason="pinned Lean environment unavailable")
@pytest.mark.parametrize("mutation", ("omit_outer", "freeze_conditional", "move_fixed_law"))
def test_conditional_scalar_math_mutations_are_kernel_rejected(tmp_path, mutation):
    source = PROOF.read_text(encoding="utf-8")
    if mutation == "omit_outer":
        old = "      (∫ ω, s ω * (P[g | m] ω) ^ 2 + 2 * (P[g | m] ω) *"
        new = "      (∫ ω, 2 * (P[g | m] ω) *"
    elif mutation == "freeze_conditional":
        old = "  (1 + t * v) * ((a + t * b) / (1 + t * c)) ^ 2\n"
        new = "  (1 + t * v) * a ^ 2\n"
    else:
        old = "HasDerivAt (fun t => ∫ ω, ((affinePath P s t)[g | m] ω) ^ 2 ∂Q)"
        new = ("HasDerivAt (fun t => ∫ ω, ((affinePath P s t)[g | m] ω) ^ 2 "
               "∂(affinePath P s t))")
    assert source.count(old) == 1, "mutation must alter precisely the intended mechanism"
    mutant = source.replace(old, new)
    assert _scan_source(mutant) is None, "mutation must reach the kernel"
    result = check_artifact(
        mutant, f"{NAMESPACE}.hasDerivAt_condExp_square_affine",
        tmp_path / f"{mutation}.lean", timeout=3000, required_modules=(),
    )
    assert result.status == "PROOF_FAILED", (
        f"{result.status}: {result.reason}\n{result.stdout or ''}\n{result.stderr or ''}"
    )
    assert result.returncode != 0


_SHIFTED_CENTERING_CONTROL = r"""
namespace AutoEIF.CondExpPath.CenteringControl
open MeasureTheory
variable {Ω : Type*} [m₀ : MeasurableSpace Ω] {m : MeasurableSpace Ω}

theorem shifted_pairing (hm : m ≤ m₀) (P : Measure[m₀] Ω) [IsProbabilityMeasure P]
    {g s : Ω → ℝ} {K : ℝ} (hK : 0 ≤ K)
    (hg : StronglyMeasurable[m₀] g) (hgb : ∀ ω, |g ω| ≤ K)
    (hs : MemLp s 2 P) (hmean : ∫ ω, s ω ∂P = 0) :
    (∫ ω, (condExpSquareGradient P m g ω + 1) * s ω ∂P) =
      ∫ ω, condExpSquareGradient P m g ω * s ω ∂P := by
  have hbase := condExp_square_gradient_memLp_zero hm P hK hg hgb
  have hprod : Integrable (fun ω => condExpSquareGradient P m g ω * s ω) P :=
    hbase.1.integrable_mul hs
  have hsi : Integrable s P := hs.integrable (by norm_num)
  calc
    _ = ∫ ω, condExpSquareGradient P m g ω * s ω + s ω ∂P :=
      integral_congr_ae (Filter.Eventually.of_forall fun ω => by ring)
    _ = _ := by rw [integral_add hprod hsi, hmean, add_zero]

theorem shifted_complete_derivative (hm : m ≤ m₀)
    (P : Measure[m₀] Ω) [IsProbabilityMeasure P] {g s : Ω → ℝ}
    {K M : ℝ} (hK : 0 ≤ K) (hM : 0 < M)
    (hs : Measurable[m₀] s) (hsb : ∀ ω, |s ω| ≤ M) (hmean : ∫ ω, s ω ∂P = 0)
    (hg : StronglyMeasurable[m₀] g) (hgb : ∀ ω, |g ω| ≤ K) :
    HasDerivAt (fun t => ∫ ω, ((affinePath P s t)[g | m] ω) ^ 2 ∂(affinePath P s t))
      (∫ ω, (condExpSquareGradient P m g ω + 1) * s ω ∂P) 0 := by
  have hsL2 : MemLp s 2 P := MemLp.of_bound hs.stronglyMeasurable.aestronglyMeasurable M
    (by simpa only [Real.norm_eq_abs] using Filter.Eventually.of_forall hsb)
  rw [shifted_pairing (m₀ := m₀) (m := m) hm P hK hg hgb hsL2 hmean]
  exact hasDerivAt_condExp_square_centered hm P hK hM hs hsb hmean hg hgb

theorem shifted_memLp (hm : m ≤ m₀) (P : Measure[m₀] Ω) [IsProbabilityMeasure P]
    {g : Ω → ℝ} {K : ℝ} (hK : 0 ≤ K)
    (hg : StronglyMeasurable[m₀] g) (hgb : ∀ ω, |g ω| ≤ K) :
    MemLp (fun ω => condExpSquareGradient P m g ω + 1) 2 P :=
  (condExp_square_gradient_memLp_zero hm P hK hg hgb).1.add (memLp_const (1 : ℝ))

#print axioms shifted_pairing
#print axioms shifted_complete_derivative
#print axioms shifted_memLp

theorem shifted_mean (hm : m ≤ m₀) (P : Measure[m₀] Ω) [IsProbabilityMeasure P]
    {g : Ω → ℝ} {K : ℝ} (hK : 0 ≤ K)
    (hg : StronglyMeasurable[m₀] g) (hgb : ∀ ω, |g ω| ≤ K) :
    (∫ ω, condExpSquareGradient P m g ω + 1 ∂P) = 1 := by
  have hbase := condExp_square_gradient_memLp_zero hm P hK hg hgb
  have hactual : (∫ ω, condExpSquareGradient P m g ω + 1 ∂P) = 1 := by
    rw [integral_add (hbase.1.integrable (by norm_num)) (integrable_const (1 : ℝ)), hbase.2]
    simp
  exact hactual

#print axioms shifted_mean
end AutoEIF.CondExpPath.CenteringControl
"""


def _check_centering_artifact(source, path):
    result = check_artifact(
        source, f"{NAMESPACE}.CenteringControl.shifted_mean", path,
        timeout=3000, required_modules=(),
    )
    path.with_suffix(".json").write_text(json.dumps(
        {**result.to_dict(), "stdout": result.stdout, "stderr": result.stderr},
        indent=2), encoding="utf-8")
    return result


@pytest.mark.skipif(not DEFAULT_CONFIG.available(), reason="pinned Lean environment unavailable")
def test_nonzero_constant_shift_fails_only_centering_gate(tmp_path):
    # +1 preserves L2 and every mean-zero-score pairing, hence the complete
    # target derivative. The negative control changes only its claimed mean.
    source = PROOF.read_text(encoding="utf-8") + _SHIFTED_CENTERING_CONTROL
    control = _check_centering_artifact(source, tmp_path / "shifted_control.lean")
    diagnostic = f"{control.to_dict()}\n{control.stdout}\n{control.stderr}"
    assert control.status == "VERIFIED", diagnostic
    names = ("shifted_pairing", "shifted_complete_derivative", "shifted_memLp", "shifted_mean")
    output = (control.stdout or "") + "\n" + (control.stderr or "")
    for name in names:
        axioms = parse_axioms(output, f"{NAMESPACE}.CenteringControl.{name}")
        assert axioms is not None and set(axioms) <= STANDARD_AXIOMS, (name, axioms)

    old = "    (∫ ω, condExpSquareGradient P m g ω + 1 ∂P) = 1 := by\n"
    new = "    (∫ ω, condExpSquareGradient P m g ω + 1 ∂P) = 0 := by\n"
    assert source.count(old) == 1, "mutate only the shifted mean claim"
    mutant = source.replace(old, new)
    assert _scan_source(mutant) is None, "the nonzero shift must reach the kernel"
    rejected = _check_centering_artifact(mutant, tmp_path / "shifted_zero_mean.lean")
    diagnostic = f"{rejected.to_dict()}\n{rejected.stdout}\n{rejected.stderr}"
    assert rejected.status == "PROOF_FAILED" and rejected.returncode != 0, diagnostic
    output = (rejected.stdout or "") + "\n" + (rejected.stderr or "")
    # Even in the rejected artifact, pairing, the target derivative, and L2
    # have checked without sorryAx. Rejection must occur at the centering gate.
    for name in names[:-1]:
        axioms = parse_axioms(output, f"{NAMESPACE}.CenteringControl.{name}")
        assert axioms is not None and set(axioms) <= STANDARD_AXIOMS, (name, axioms)
    mean_start = mutant[:mutant.index("theorem shifted_mean")].count("\n") + 1
    mean_end = mutant[:mutant.index("#print axioms shifted_mean")].count("\n") + 1
    error_lines = [int(line) for line in re.findall(r"AutoEIFCert\.lean:(\d+):\d+: error:", output)]
    assert error_lines and all(mean_start <= line < mean_end for line in error_lines), diagnostic
    assert "hactual" in output and "Type mismatch" in output, diagnostic
