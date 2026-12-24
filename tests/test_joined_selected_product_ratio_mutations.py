"""Wrong-contract controls for the two-normalizer integral component only.

Each control reruns the unchanged literal positive, nonzero 11/18 witness and
axiom audit in fresh scratch before expected-type rejection by Lean. These
controls do not establish a source bridge for the original binary-branch inputs. The Lean controls
run only with REQUIRE_LEAN=1; the arithmetic control runs everywhere.
"""
from __future__ import annotations

import json
import os
import shutil
from fractions import Fraction
from pathlib import Path

import pytest
import test_joined_selected_product_ratio_integral as positive
from _artifact_dir import ENV_VAR, artifact_dir
from test_joined_condexp_integrable_path import _compile, _digest, _save

from autoeif.formal import containment
from autoeif.formal.config import DEFAULT_CONFIG

_RATE = "V₀ ω + V₁ ω + V₂ ω - C₁ ω / D₁ ω - C₂ ω / D₂ ω"
_MUTATIONS = {
    "omit_first_denominator": (
        "V₀ ω + V₁ ω + V₂ ω - C₂ ω / D₂ ω", Fraction(7, 9)),
    "wrong_second_denominator_sign": (
        "V₀ ω + V₁ ω + V₂ ω - C₁ ω / D₁ ω + C₂ ω / D₂ ω", Fraction(7, 18)),
    "freeze_middle_numerator": (
        "V₀ ω + V₂ ω - C₁ ω / D₁ ω - C₂ ω / D₂ ω", Fraction(-1, 18)),
}


def test_exact_two_moving_normalizer_mutation_discriminator():
    """Independent quotient-rule coefficients; no production differentiator."""
    a, d1, d2, c1, c2 = map(Fraction, (2, 2, 3, 1, -1))
    v0, v1, v2 = map(Fraction, (1, 2, -1))
    n0, n1 = a, a * (v0 + v1 + v2)
    q0, q1 = d1 * d2, c1 * d2 + d1 * c2
    correct = (n1 * q0 - n0 * q1) / q0**2
    assert correct == Fraction(11, 18)
    rates = {
        "omit_first_denominator": a / q0 * (v0 + v1 + v2 - c2 / d2),
        "wrong_second_denominator_sign": a / q0 * (
            v0 + v1 + v2 - c1 / d1 + c2 / d2),
        "freeze_middle_numerator": a / q0 * (v0 + v2 - c1 / d1 - c2 / d2),
    }
    for mutation, (_, expected) in _MUTATIONS.items():
        assert rates[mutation] == expected != correct
    assert c1 != 0 and c2 != 0 and v1 != 0


@pytest.fixture
def retained_mutation_scratch(tmp_path, request, monkeypatch):
    """Reuse the positive retention guard, with an exclusive per-mutant base.

    The positive fixture keeps its artifacts in ``<base>/<its module name>``; each
    mutant gets its own fresh ``<base>`` so that no two mutants share a directory.
    """
    configured = artifact_dir(__file__, request.node.name)
    if configured:
        base = Path(configured)
        assert base.is_absolute() and ".." not in base.parts
        assert base != Path("/") and base.parent.is_dir()
        for path in (base, *base.parents):
            assert not path.is_symlink(), f"symlinked retention path: {path}"
        base.mkdir()  # Exclusive: never overwrite retained evidence.
        monkeypatch.setenv(ENV_VAR, str(base))
    return positive.retained_product_ratio_scratch.__wrapped__(tmp_path, request)


def _expect_type_rejection(root, source, *, label, boundary, report):
    with pytest.raises(AssertionError, match=rf"{label}: Lean exit 1"):
        _compile(root, source, label=label, timeout=300,
                 lean_path=report["lean_path"], boundary=boundary, report=report)
    stage = report["stages"][label]
    assert stage["status"] == "COMPILE_FAILED" and stage["returncode"] == 1
    assert stage["olean_sha256"] is None
    transcript = (root / f"{label}.stdout.txt").read_text(encoding="utf-8") + "\n"
    transcript += (root / f"{label}.stderr.txt").read_text(encoding="utf-8")
    assert "type mismatch" in transcript.lower(), transcript
    for setup_failure in ("does not exist", "unknown identifier", "unknown module",
                          "unexpected token", "unsolved goals", "sorryAx"):
        assert setup_failure.lower() not in transcript.lower(), transcript


@pytest.mark.skipif(
    os.environ.get("REQUIRE_LEAN") != "1",
    reason="explicit REQUIRE_LEAN=1 frozen two-normalizer mutation gate only",
)
@pytest.mark.slow
@pytest.mark.parametrize("mutation", tuple(_MUTATIONS))
def test_real_lean_selected_product_ratio_wrong_contract(retained_mutation_scratch, mutation):
    root = retained_mutation_scratch
    # The unchanged original includes cache checks, literal contract, nonzero
    # witness, containment and all four axiom audits, before any mutation.
    positive.test_real_lean_selected_product_ratio_contract(root)
    report = json.loads((root / "receipt.json").read_text(encoding="utf-8"))
    assert report["complete"] and report["phase"] == "COMPLETE"
    for label in ("dependency", "ratio_dependency", "companion", "contract", "nonzero", "audit"):
        assert report["stages"][label]["returncode"] == 0
    shutil.copyfile(root / "receipt.json", root / "positive_receipt.json")
    external_path = DEFAULT_CONFIG.lean_path()
    boundary = containment.probe(containment.lean_ro_paths(
        DEFAULT_CONFIG.lean_exe, external_path))
    assert boundary.available or boundary.allowed_uncontained, boundary.reason
    replacement, rate = _MUTATIONS[mutation]
    assert positive._CONTRACT.count(_RATE) == 1, "literal positive contract drift"
    generic = positive._CONTRACT.replace(_RATE, replacement).replace(
        "SelectedProductRatioIntegralContract", "SelectedProductRatioIntegralMutation")
    # Only the expected rate changes; curve, premises and helper application
    # remain those of the separately specified literal positive.
    assert positive._NONZERO.count("(11 / 18 : ℝ)") == 2, "nonzero witness drift"
    nonzero = positive._NONZERO.replace(
        "(11 / 18 : ℝ)", f"({rate.numerator} / {rate.denominator} : ℝ)"
    ).replace("SelectedProductRatioIntegralNonzero", "SelectedProductRatioIntegralMutationNonzero")
    report.update(
        complete=False, phase="MUTATION", mutation=mutation, positive_passed=True,
        mutation_scope="HELPER_APPLICATION_EXPECTED_TYPE_ONLY",
        mutation_test_source_sha256=_digest(Path(__file__).resolve()),
        positive_test_source_sha256=_digest(Path(positive.__file__).resolve()),
        wrong_witness_rate=str(rate), correct_witness_rate="11/18",
    )
    _save(root, report)
    for label, filename, text in (
        ("mutation_generic", "SelectedProductRatioIntegralMutation.lean", generic),
        ("mutation_nonzero", "SelectedProductRatioIntegralMutationNonzero.lean", nonzero),
    ):
        source = root / filename
        source.write_text(text, encoding="utf-8")
        _expect_type_rejection(root, source, label=label, boundary=boundary, report=report)
    report.update(complete=True, phase="EXPECTED_MUTATION_REJECTION",
                  mutation_status="GENERIC_AND_NONZERO_REJECTED_TYPE_MISMATCH")
    _save(root, report)
