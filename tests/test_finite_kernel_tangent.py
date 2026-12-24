"""Finite-kernel component only; no promotion of the declared DAG route."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from test_dag_conditional_certificate import _diagnostic, _require_lean

from autoeif.formal.runner import STANDARD_AXIOMS, check_artifact, parse_axioms

ROOT = Path(__file__).resolve().parents[1]
LIB = "AutoEIF.FiniteKernelTangent"
THEOREMS = (
    "tilt_normalized", "exists_bound", "tilt_positive", "tilt_derivative",
    "tilt_log_score", "isScore_of_mem_block", "mem_block_of_isScore",
    "isScore_iff", "closed_score_span",
    "isFamilyScore_of_mem", "mem_familyBlock_of_isFamilyScore", "product_log_score",
    "jointScores_eq", "closed_joint_score_span", "extendDensity_normalized",
    "extendDensity_positive", "extendDensity_tilt", "binaryContrast_isScore",
    "binaryContrast_nonzero",
    "bounded_of_positive_linear_tilt", "unbounded_score_has_no_positive_linear_tilt",
)


def _source():
    return (ROOT / "lean/proofs/FiniteKernelTangent.lean").read_text(encoding="utf-8")


def _check(source, theorem, path, *, timeout=1200):
    result = check_artifact(source, theorem, path, timeout=timeout)
    path.with_suffix(".json").write_text(json.dumps(
        {**result.to_dict(), "stdout": result.stdout, "stderr": result.stderr},
        indent=2, default=str), encoding="utf-8")
    return result


@pytest.mark.formal_resource
def test_finite_kernel_attainability_and_closure(tmp_path):
    _require_lean()
    result = _check(_source(), f"{LIB}.closed_score_span", tmp_path / "kernel.lean")
    assert result.status == "VERIFIED", _diagnostic(result)
    # This is a library compile/axiom audit, without a generated route's
    # external proposition binding. Do not call it a bound EIF certificate.
    assert result.contained and not result.type_checked
    for name in THEOREMS:
        axioms = parse_axioms(result.stdout or "", f"{LIB}.{name}")
        assert axioms is not None and set(axioms) <= STANDARD_AXIOMS, (name, axioms)


@pytest.mark.formal_resource
def test_noncentered_tilt_is_kernel_rejected(tmp_path):
    _require_lean()
    # Preserve all signatures and replace only the proposed path by a mass-changing
    # path. The failure must be mathematical, not missing imports or a timeout.
    source = _source()
    original = "p.prob a b * (1 + t * u a b)"
    assert source.count(original) == 1
    source = source.replace(original, "p.prob a b * (1 + t * (u a b + 1))")
    result = _check(source, f"{LIB}.closed_score_span", tmp_path / "noncentered.lean")
    assert result.status == "PROOF_FAILED", _diagnostic(result)
    output = result.stdout or ""
    # The earliest failure must be the normalized-mass identity, not an
    # unavailable dependency, parser problem, or resource limit.
    first_error = next(line for line in output.splitlines() if ": error" in line)
    assert "Tactic `rewrite` failed" in first_error, _diagnostic(result)
    assert "p.prob a x + ∑" in output, _diagnostic(result)
    for malformed in ("invalid occurrence", "Unknown identifier", "failed to synthesize",
                      "failed to compile definition",
                      "maximum recursion depth", "maximum number of heartbeats"):
        assert malformed not in output, _diagnostic(result)


@pytest.mark.formal_resource
def test_finite_dag_blocks_are_actual_model_qmd_scores(tmp_path):
    _require_lean()
    source = _dag_source()
    namespace = "AutoEIF.DAGScoreAttainability"
    result = _check(source, f"{namespace}.declared_span_le_model_tangent",
                    tmp_path / "dag_attainment.lean", timeout=3000)
    assert result.status == "VERIFIED", _diagnostic(result)
    assert result.contained and not result.type_checked
    for name in ("block_tilt_preserves_model", "finite_block_isModelScore",
                 "declared_span_le_model_tangent"):
        axioms = parse_axioms(result.stdout or "", f"{namespace}.{name}")
        assert axioms is not None and set(axioms) <= STANDARD_AXIOMS, (name, axioms)


def _dag_source():
    # Inline the unchanged source libraries, as the existing DAG/MDP routes do.
    # This checks attainment and a lower inclusion, not an equality certificate.
    imports, bodies = [], []
    for filename in ("Projection.lean", "FactorizedTangent.lean", "DAGTangent.lean",
                     "MDP2Value.lean", "FiniteKernelTangent.lean", "DAGScoreAttainability.lean"):
        body = []
        for line in (ROOT / "lean/proofs" / filename).read_text(encoding="utf-8").splitlines():
            if line.startswith("import AutoEIF."):
                continue
            if line.startswith("import "):
                if line not in imports:
                    imports.append(line)
            else:
                body.append(line)
        bodies.append("\n".join(body))
    return "\n".join(imports + bodies) + "\n"
