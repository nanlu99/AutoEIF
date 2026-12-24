"""Bound finite score-span certificates and contrasts on one shared experiment.

Actual affine candidate IR and separately retained derivative IR normalize to
coefficients of centered observation coordinates. This normalization is a compiler
step, not proved in Lean, and is checked exactly before generation. Lean proves the
concrete normal equations, score-span membership and every fixed linear contrast. Identification of the
declared span with a statistical model's full tangent remains conditional.
"""
from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from ..gaussian_fixed_rank import (
    _affine_coefficients,
    _digest,
    _sequence,
    _strings,
    _transpose,
)
from ..ir import IRNode, candidate_hash, raw_from_json
from ..lowrank_gaussian import _exact
from .prelude_pin import inline_prelude, pin_source, recording
from .routes import GeneratedArtifact
from .scope import ProofScope

__all__ = ["FiniteScoreContract", "finite_score_artifact", "lowrank_score_artifact"]

_NAMESPACE = "AutoEIF.GeneratedFiniteScore"
_FS = "AutoEIF.FiniteScoreLift"


def _rectangle(value: Any, rows: int, cols: int, label: str) -> tuple[tuple[Fraction, ...], ...]:
    return tuple(tuple(_exact(entry) for entry in _sequence(row, cols, label))
                 for row in _sequence(value, rows, label))


def _psd(covariance: Sequence[Sequence[Fraction]]) -> None:
    """Check by exact elimination that the declared covariance is symmetric positive
    semidefinite; singular covariances (e.g. of centred finite indicators) are admitted."""
    work = [list(row) for row in covariance]
    if work != _transpose(work):
        raise ValueError("declared covariance must be symmetric positive semidefinite")
    for k in range(len(work)):
        pivot = work[k][k]
        if pivot < 0 or (pivot == 0 and any(work[i][k] for i in range(k + 1, len(work)))):
            raise ValueError("declared covariance must be positive semidefinite")
        if pivot:
            for i in range(k + 1, len(work)):
                for j in range(k + 1, len(work)):
                    work[i][j] -= work[i][k] * work[k][j] / pivot


@dataclass(frozen=True)
class FiniteScoreContract:
    """One source/model/point and its exact emitted affine coordinate family.

    The observation residuals are centered L² random variables on the SAME P.
    ``score_coefficients`` defines the declared tangent, ``span_weights`` is a
    proposed solution, and the two IR tuples independently name candidate and
    retained derivative. Normal equations are never constructor assumptions.

    The three supplied hashes are caller declarations: this generic constructor
    validates their format, not the underlying source records or authenticity.
    A source adapter must establish that consistency; ``lowrank_score_artifact``
    does so by recomputing the complete original low-rank report.
    """

    observation_order: tuple[str, ...]
    center: tuple[Fraction, ...]
    noise_covariance: tuple[tuple[Fraction, ...], ...]
    score_coefficients: tuple[tuple[Fraction, ...], ...]
    span_weights: tuple[tuple[Fraction, ...], ...]
    candidates: tuple[IRNode, ...]
    retained_derivatives: tuple[IRNode, ...]
    source_sha256: str
    model_sha256: str
    point_sha256: str

    def __post_init__(self) -> None:
        n = len(self.observation_order)
        q, d = len(self.candidates), len(self.score_coefficients)
        if not (1 <= n <= 64 and 1 <= q <= 16 and 1 <= d <= 32 and n * n * q * d <= 200_000):
            raise ValueError("finite score certificate exceeds the size limit (1-64 coordinates, "
                             "1-16 candidates, 1-32 score rows, "
                             "coordinates²·candidates·score rows ≤ 200000)")
        if (len(set(self.observation_order)) != n or any(
                type(name) is not str or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,63}", name)
                for name in self.observation_order)):
            raise ValueError("observation order must contain unique coordinate names")
        object.__setattr__(self, "observation_order", tuple(self.observation_order))
        object.__setattr__(self, "center", tuple(_exact(v) for v in _sequence(self.center, n, "center")))
        for name, rows, cols in (("noise_covariance", n, n), ("score_coefficients", d, n),
                                 ("span_weights", q, d)):
            object.__setattr__(self, name, _rectangle(getattr(self, name), rows, cols, name))
        _psd(self.noise_covariance)
        for name in ("candidates", "retained_derivatives"):
            nodes = _sequence(getattr(self, name), q, name)
            for node in nodes:
                if not isinstance(node, IRNode):
                    raise ValueError(f"{name} requires actual retained IR nodes")
                row, offset = _affine_coefficients(node, self.observation_order)
                if sum((a * b for a, b in zip(row, self.center)), offset) != 0:
                    raise ValueError(f"{name} is not centered at the bound point")
            object.__setattr__(self, name, nodes)
        for name in ("source_sha256", "model_sha256", "point_sha256"):
            if not isinstance(getattr(self, name), str) or not re.fullmatch(r"[a-f0-9]{64}", getattr(self, name)):
                raise ValueError(f"{name} must have the format of a declared SHA-256 identity")

    @property
    def candidate_coefficients(self) -> tuple[tuple[Fraction, ...], ...]:
        return tuple(tuple(_affine_coefficients(node, self.observation_order)[0]) for node in self.candidates)

    @property
    def derivative_coefficients(self) -> tuple[tuple[Fraction, ...], ...]:
        return tuple(tuple(_affine_coefficients(node, self.observation_order)[0]) for node in self.retained_derivatives)

    def to_dict(self) -> dict[str, Any]:
        return {"version": 1, "observation_order": list(self.observation_order),
                "center": list(map(str, self.center)), "noise_covariance": _strings(self.noise_covariance),
                "score_coefficients": _strings(self.score_coefficients), "span_weights": _strings(self.span_weights),
                "candidate_coefficients": _strings(self.candidate_coefficients),
                "retained_derivative_coefficients": _strings(self.derivative_coefficients),
                "candidate_sha256": [candidate_hash(node) for node in self.candidates],
                "retained_derivative_sha256": [candidate_hash(node) for node in self.retained_derivatives],
                "source_sha256": self.source_sha256, "model_sha256": self.model_sha256,
                "point_sha256": self.point_sha256,
                "normalization": "TRUSTED_affine_IR_to_centered_observation_coefficients",
                "tangent_connection": "DECLARED"}


def _real(value: Fraction) -> str:
    return f"({value.numerator} : ℝ)" if value.denominator == 1 else f"({value.numerator} / {value.denominator} : ℝ)"


def _vector(values: Sequence[Fraction]) -> str:
    return "![" + ", ".join(_real(value) for value in values) + "]"


def _matrix(values: Sequence[Sequence[Fraction]]) -> str:
    return "![" + ", ".join(_vector(row) for row in values) + "]"


def _finite_dispatch(rows: int, cols: int, second: str, prefix: str) -> str:
    lines = [f"  intro k {second}", "  fin_cases k"]
    for k in range(rows):
        lines.append(f"  · fin_cases {second}")
        lines.extend(f"    · exact {prefix}_{k}_{j}" for j in range(cols))
    return "\n".join(lines)


def _fin_index(value: int, size: int) -> str:
    """Expose vector-cons recursion instead of an opaque OfNat Fin index."""
    term = f"(0 : Fin {size - value})"
    for _ in range(value):
        term = f"(Fin.succ {term})"
    return term


def _coefficient_obligations(n: int, q: int, d: int) -> str:
    """Bound each arithmetic proof separately without changing Lean options.

    One theorem per matrix entry keeps each proof within Lean's default
    200000-heartbeat budget; finite case dispatch assembles the original two
    universal obligations. Nothing is assumed or delegated to native code.
    """
    normal = "\n\n".join(f'''theorem normal_equation_{k}_{j} :
    {_FS}.covariancePairing noiseCovariance (candidateCoefficients {_fin_index(k, q)})
      (scoreCoefficients {_fin_index(j, d)}) =
    {_FS}.covariancePairing noiseCovariance (retainedCoefficients {_fin_index(k, q)})
      (scoreCoefficients {_fin_index(j, d)}) := by
  simp only [{_FS}.covariancePairing, noiseCovariance, candidateCoefficients,
    retainedCoefficients, scoreCoefficients, Fin.sum_univ_succ,
    Matrix.cons_val_zero, Matrix.cons_val_succ] <;> norm_num'''
        for k in range(q) for j in range(d))
    span = "\n\n".join(f'''theorem span_coefficient_{k}_{i} :
    candidateCoefficients {_fin_index(k, q)} {_fin_index(i, n)} =
      ∑ j, spanWeights {_fin_index(k, q)} j * scoreCoefficients j {_fin_index(i, n)} := by
  simp only [candidateCoefficients, spanWeights, scoreCoefficients, Fin.sum_univ_succ,
    Matrix.cons_val_zero, Matrix.cons_val_succ] <;> norm_num'''
        for k in range(q) for i in range(n))
    return f'''{normal}

theorem concrete_normal_equations : ∀ k : Fin {q}, ∀ j : Fin {d},
    {_FS}.covariancePairing noiseCovariance (candidateCoefficients k) (scoreCoefficients j) =
    {_FS}.covariancePairing noiseCovariance (retainedCoefficients k) (scoreCoefficients j) := by
{_finite_dispatch(q, d, "j", "normal_equation")}

{span}

theorem concrete_span_coefficients : ∀ k : Fin {q}, ∀ i : Fin {n},
    candidateCoefficients k i = ∑ j, spanWeights k j * scoreCoefficients j i := by
{_finite_dispatch(q, n, "i", "span_coefficient")}'''


def _expected_type(contract: FiniteScoreContract) -> str:
    """Independently specify the headline using literal source-bound coefficients.

    This renderer does not reuse the generated theorem's statement text or its
    candidate/derivative/geometry helper definitions.
    """
    n, q, d = len(contract.center), len(contract.candidates), len(contract.score_coefficients)
    noise = f"({_matrix(contract.noise_covariance)} : Fin {n} → Fin {n} → ℝ)"
    score = f"({_matrix(contract.score_coefficients)} : Fin {d} → Fin {n} → ℝ)"
    candidate = f"({_matrix(contract.candidate_coefficients)} : Fin {q} → Fin {n} → ℝ)"
    retained = f"({_matrix(contract.derivative_coefficients)} : Fin {q} → Fin {n} → ℝ)"
    tangent = f"({_FS}.tangent z {score})"
    c = f"(fun k : Fin {q} => {_FS}.combination ({candidate} k) z)"
    h = f"(fun k : Fin {q} => {_FS}.combination ({retained} k) z)"
    predicate = "_root_.AsymptoticStatistics.Core.Pathwise.IsEfficientInfluenceFunction"
    return (
        f"∀ {{Ω : Type*}} [MeasurableSpace Ω] (P : Measure Ω) [IsProbabilityMeasure P] "
        f"(z : Fin {n} → ↥(L2ZeroMean P)) "
        f"(hCov : ∀ i j, ⟪z i, z j⟫_ℝ = {noise} i j),\n"
        f"  (∀ k : Fin {q}, {predicate} P {tangent} "
        f"({_FS}.derivative {tangent} ({h} k)) ({c} k)) ∧\n"
        f"  (∀ a : Fin {q} → ℝ, {predicate} P {tangent} "
        f"({_FS}.derivative {tangent} ({_FS}.combination a {h})) "
        f"({_FS}.combination a {c}))"
    )


def _bindings(contract: FiniteScoreContract) -> tuple[str, ...]:
    n, q, d = len(contract.center), len(contract.candidates), len(contract.score_coefficients)
    universals = (f"∀ {{Ω : Type*}} [MeasurableSpace Ω] (P : Measure Ω) [IsProbabilityMeasure P] "
                  f"(z : Fin {n} → ↥(L2ZeroMean P))")
    bindings = [
        f"{universals} (k : Fin {q}), candidate P z k = {_FS}.combination "
        f"(({_matrix(contract.candidate_coefficients)} : Fin {q} → Fin {n} → ℝ) k) z",
        f"{universals} (k : Fin {q}), retained P z k = {_FS}.combination "
        f"(({_matrix(contract.derivative_coefficients)} : Fin {q} → Fin {n} → ℝ) k) z",
        f"{universals}, scoreSpan P z = {_FS}.tangent z "
        f"({_matrix(contract.score_coefficients)} : Fin {d} → Fin {n} → ℝ)",
        f"noiseCovariance = ({_matrix(contract.noise_covariance)} : Fin {n} → Fin {n} → ℝ)",
        f"scoreCoefficients = ({_matrix(contract.score_coefficients)} : Fin {d} → Fin {n} → ℝ)",
        f"candidateCoefficients = ({_matrix(contract.candidate_coefficients)} : Fin {q} → Fin {n} → ℝ)",
        f"retainedCoefficients = ({_matrix(contract.derivative_coefficients)} : Fin {q} → Fin {n} → ℝ)",
        f"spanWeights = ({_matrix(contract.span_weights)} : Fin {q} → Fin {d} → ℝ)",
        f"meanCenter = ({_vector(contract.center)} : Fin {n} → ℝ)",
        "observationNames = (![" + ", ".join(json.dumps(name) for name in contract.observation_order)
        + f"] : Fin {n} → String)",
    ]
    for name, value in (("sourceBinding", contract.source_sha256), ("modelBinding", contract.model_sha256),
                        ("pointBinding", contract.point_sha256), ("contractBinding", _digest(contract.to_dict()))):
        bindings.append(f"{name} = {json.dumps(value)}")
    return tuple(bindings)


def finite_score_artifact(contract: FiniteScoreContract) -> GeneratedArtifact:
    """Generate a pinned certificate; a generated artifact is not a passing verdict."""
    if not isinstance(contract, FiniteScoreContract):
        raise ValueError("expected a typed FiniteScoreContract with candidate and retained derivative IR")
    n, q, d = len(contract.center), len(contract.candidates), len(contract.score_coefficients)
    with recording() as record:
        projection = inline_prelude("Projection.lean", "projection")
        lift = inline_prelude("FiniteScoreLift.lean", "strip_imports_and_axiom_prints")
        source = f'''import StatLean.AsymptoticStatistics.Core.EIF
open MeasureTheory
open AsymptoticStatistics.Core
open AsymptoticStatistics.Core.Hilbert
open AsymptoticStatistics.Core.Pathwise
open scoped InnerProductSpace ENNReal BigOperators

{projection}
{lift}

namespace {_NAMESPACE}

noncomputable def noiseCovariance : Fin {n} → Fin {n} → ℝ := {_matrix(contract.noise_covariance)}
noncomputable def scoreCoefficients : Fin {d} → Fin {n} → ℝ := {_matrix(contract.score_coefficients)}
noncomputable def candidateCoefficients : Fin {q} → Fin {n} → ℝ := {_matrix(contract.candidate_coefficients)}
noncomputable def retainedCoefficients : Fin {q} → Fin {n} → ℝ := {_matrix(contract.derivative_coefficients)}
noncomputable def spanWeights : Fin {q} → Fin {d} → ℝ := {_matrix(contract.span_weights)}
noncomputable def meanCenter : Fin {n} → ℝ := {_vector(contract.center)}
def observationNames : Fin {n} → String := ![{", ".join(json.dumps(name) for name in contract.observation_order)}]
def sourceBinding : String := "{contract.source_sha256}"
def modelBinding : String := "{contract.model_sha256}"
def pointBinding : String := "{contract.point_sha256}"
def contractBinding : String := "{_digest(contract.to_dict())}"

variable {{Ω : Type*}} [MeasurableSpace Ω]

noncomputable def candidate (P : Measure Ω) [IsProbabilityMeasure P]
    (z : Fin {n} → ↥(L2ZeroMean P)) (k : Fin {q}) : ↥(L2ZeroMean P) :=
  {_FS}.combination (candidateCoefficients k) z

noncomputable def retained (P : Measure Ω) [IsProbabilityMeasure P]
    (z : Fin {n} → ↥(L2ZeroMean P)) (k : Fin {q}) : ↥(L2ZeroMean P) :=
  {_FS}.combination (retainedCoefficients k) z

noncomputable def scoreSpan (P : Measure Ω) [IsProbabilityMeasure P]
    (z : Fin {n} → ↥(L2ZeroMean P)) : Submodule ℝ ↥(L2ZeroMean P) :=
  {_FS}.tangent z scoreCoefficients

{_coefficient_obligations(n, q, d)}

/-- Relative to the bound retained derivative and the declared score tangent.
The normal equations and membership are proved above, not hypotheses here. -/
theorem autoeif_certificate (P : Measure Ω) [IsProbabilityMeasure P]
    (z : Fin {n} → ↥(L2ZeroMean P))
    (hCov : ∀ i j, ⟪z i, z j⟫_ℝ = noiseCovariance i j) :
    (∀ k : Fin {q}, IsEfficientInfluenceFunction P (scoreSpan P z)
      ({_FS}.derivative (scoreSpan P z) (retained P z k)) (candidate P z k)) ∧
    (∀ a : Fin {q} → ℝ, IsEfficientInfluenceFunction P (scoreSpan P z)
      ({_FS}.derivative (scoreSpan P z) ({_FS}.combination a (retained P z)))
      ({_FS}.combination a (candidate P z))) := by
  have hEach := {_FS}.isEIF_of_coefficients z noiseCovariance scoreCoefficients
    retainedCoefficients candidateCoefficients spanWeights hCov
    concrete_normal_equations concrete_span_coefficients
  refine ⟨hEach, ?_⟩
  intro a
  exact {_FS}.contrast_isEIF (scoreSpan P z) (retained P z) (candidate P z) hEach a

#print axioms concrete_normal_equations
#print axioms concrete_span_coefficients
#print axioms autoeif_certificate
end {_NAMESPACE}
'''
    return GeneratedArtifact(
        route="finite_score_span_lift", source=source,
        theorem_name=f"{_NAMESPACE}.autoeif_certificate", module_name="AutoEIFFiniteScoreLift",
        assumptions=(
            "The ordered observation residuals are centered L² variables on one common probability law P.",
            "Their actual inner products equal the bound covariance matrix; this may be singular.",
            "The tangent is DECLARED to be the span of the bound score combinations. Statistical-model "
            "attainability/QMD and identification with the full tangent are not kernel-proved.",
            "Source differentiation and normalization of the actual affine IR to centered coefficients "
            "are compiler operations, not proved in Lean. Source/model/point, candidate, retained derivative and "
            "coordinate order have separate external bindings. The generic constructor binds caller-"
            "declared identity strings; source-record consistency requires an independently replaying adapter.",
        ),
        candidate_sha=_digest([candidate_hash(node) for node in contract.candidates]),
        candidate_binding=_bindings(contract), expected_type=_expected_type(contract),
        prelude_pins=pin_source(source, record),
        scope=ProofScope(candidate_representation="PROVED", candidate_membership="PROVED",
                         tangent_connection="DECLARED", functional_derivative_lean="NONE",
                         notes=("Conditional finite score-span certificate for every component and every "
                                "fixed linear contrast on one shared experiment.",)),
    )


def lowrank_score_artifact(report: Mapping[str, Any]) -> GeneratedArtifact:
    """Bind the real low-rank report by complete recomputation before normalization."""
    from ..lowrank_gaussian import replay_lowrank_gaussian_report

    verified_record = replay_lowrank_gaussian_report(report).to_dict()
    coefficients = verified_record["coefficient_contract"]
    contract = FiniteScoreContract(
        observation_order=tuple(coefficients["observation_order"]),
        center=tuple(coefficients["center"]), noise_covariance=coefficients["noise_covariance"],
        score_coefficients=coefficients["score_coefficients"], span_weights=coefficients["span_weights"],
        candidates=tuple(raw_from_json(json.dumps(node)) for node in verified_record["candidates"]),
        retained_derivatives=tuple(raw_from_json(json.dumps(node)) for node in verified_record["retained_derivatives"]),
        source_sha256=verified_record["source_program_sha256"],
        model_sha256=verified_record["model_sha256"], point_sha256=verified_record["point_sha256"],
    )
    return finite_score_artifact(contract)
