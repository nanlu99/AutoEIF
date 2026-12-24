"""Strict public requests for scalar, Gaussian rank and predictable experiments.

Targets/models/designs remain distinct. Public requests never supply expected
candidates or derivative answers. Formal Gaussian/adaptive claims use the
pinned Lean runner and stay conditional on the declared common score span.
Hashes support replay consistency; they do not authenticate an old certificate.
"""
from __future__ import annotations

import hashlib
import json
import math
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import Any

from .formal.config import DEFAULT_CONFIG, LeanConfig
from .formal.routes import GeneratedArtifact
from .formal.runner import STANDARD_AXIOMS, check_artifact
from .lowrank_gaussian import LowRankGaussianModel, LowRankGaussianPoint, derive_lowrank_gaussian
from .numeric import DiscreteLaw, DiscreteLayerInapplicable
from .sampling_experiment import FiniteExperimentBudget
from .sampling_finite_contract import FiniteHistoryResourceLimit
from .sampling_predictable import (
    PredictableComponent,
    PredictableFunctional,
    evaluate_predictable_functional,
    predictable_score_artifact,
)
from .spec import ProblemSpec
from .target import parse_program


class SystemRequestError(ValueError):
    """A malformed/ambiguous public envelope, before scientific execution."""


_SCHEMA = "autoeif_system_request_report_v1"
_KEYS = {
    "scalar": {"version", "family", "problem"},
    "lowrank_gaussian": {"version", "family", "program", "model", "point"},
    "predictable_functional": {"version", "family", "components", "expression", "law", "budget"},
}


def _json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _hash(value: Any) -> str:
    return hashlib.sha256(_json(value).encode()).hexdigest()


def _plain(value: Any, *, max_bytes: int = 2_000_000) -> Any:
    visits = 0
    def visit(item: Any, depth: int) -> None:
        nonlocal visits
        visits += 1
        if depth > 48 or visits > 200_000:
            raise SystemRequestError("public JSON exceeds nesting/node limits")
        if type(item) is dict:
            if any(type(key) is not str for key in item):
                raise SystemRequestError("public JSON object keys must be strings")
            for child in item.values():
                visit(child, depth + 1)
        elif type(item) is list:
            for child in item:
                visit(child, depth + 1)
        elif type(item) not in (str, int, float, bool, type(None)):
            raise SystemRequestError("public requests require plain JSON; tuples/Fractions/objects are not JSON")
        elif type(item) is float and not math.isfinite(item):
            raise SystemRequestError("nonfinite public JSON numbers are forbidden")
    visit(value, 0)
    try:
        encoded = _json(value)
    except (ValueError, TypeError, RecursionError) as exc:
        raise SystemRequestError(f"invalid public JSON: {exc}") from exc
    if len(encoded.encode()) > max_bytes:
        raise SystemRequestError("public JSON exceeds the declared byte limit")
    return json.loads(encoded)


def _object(value: Any, required: set[str], optional: set[str], label: str) -> dict:
    if type(value) is not dict or not required <= set(value) or set(value) - required - optional:
        raise SystemRequestError(f"{label}: missing/unknown fields; required={sorted(required)}, optional={sorted(optional)}")
    return value


def validate_request(request: Any) -> dict[str, Any]:
    """Snapshot a closed JSON envelope without deriving or evaluating a target."""
    request = _plain(request)
    if type(request) is not dict or type(request.get("version")) is not int or request["version"] != 1:
        raise SystemRequestError("request requires integer version 1")
    family = request.get("family")
    if type(family) is not str or family not in _KEYS:
        raise SystemRequestError("family must be scalar, lowrank_gaussian or predictable_functional")
    _object(request, _KEYS[family], set(), "request")
    return request


def _gaussian(request: dict):
    record = _object(request["model"], {"kind", "version", "shape", "rank", "entry_layout", "known_covariance"},
                     {"row_permutation", "column_permutation", "observation_scheme"}, "Gaussian model")
    if record["kind"] != "lowrank_gaussian" or type(record["version"]) is not int or record["version"] != 1:
        raise SystemRequestError("Gaussian model requires kind lowrank_gaussian and integer version 1")
    point = _object(request["point"], {"mean"}, set(), "Gaussian point")
    model = LowRankGaussianModel(**{key: value for key, value in record.items() if key not in {"kind", "version"}})
    return derive_lowrank_gaussian(parse_program(request["program"]), model, LowRankGaussianPoint(point["mean"]))


def _predictable(request: dict):
    components = request["components"]
    if type(components) is not list or not 1 <= len(components) <= 16:
        raise SystemRequestError("predictable components must be a JSON array of length 1..16")
    parts = []
    for item in components:
        row = _object(item, {"name", "problem"}, set(), "predictable component")
        parts.append(PredictableComponent(row["name"], ProblemSpec.from_dict(row["problem"])))
    # Native reference syntax is parsed with inert placeholders, not answers.
    expression = parse_program({"version": 1, "definitions": {
        part.name: {"op": "const", "value": "0"} for part in parts}, "body": request["expression"]}).body
    law_record = _object(request["law"], {"coords", "support", "probs"}, {"label"}, "predictable law")
    from .target import _rational
    if (type(law_record["coords"]) is not list or type(law_record["support"]) is not list
            or type(law_record["probs"]) is not list or any(type(row) is not list for row in law_record["support"])):
        raise SystemRequestError("predictable law requires ordered JSON arrays")
    law = DiscreteLaw(tuple(law_record["coords"]), tuple(tuple(_rational(v) for v in row) for row in law_record["support"]),
                      tuple(_rational(v) for v in law_record["probs"]), law_record.get("label", "public predictable law"))
    budget = _object(request["budget"], {"max_leaves"}, {"max_basis", "max_gram_work"}, "predictable budget")
    return evaluate_predictable_functional(PredictableFunctional(tuple(parts), expression), law,
                                          budget=FiniteExperimentBudget(**budget))


def _conditional_formal(artifact: GeneratedArtifact, leaf: Path, config: LeanConfig) -> dict[str, Any]:
    """Use every external binding/pin/audit/containment gate of the Lean runner."""
    result = check_artifact(
        artifact.source, artifact.theorem_name, leaf / "conditional_score.lean", config=config,
        expected_type=artifact.expected_type, candidate_binding=artifact.candidate_binding,
        required_modules=("StatLean.AsymptoticStatistics.Core.EIF",),
        prelude_pins=artifact.prelude_pins, statement_names=artifact.statement_names)
    checks = {"kernel_status": result.status == "VERIFIED", "statement_bound": result.type_checked is True,
              "candidate_bound": result.candidate_bound is True, "retained_derivative_bound": result.derivative_bound is True,
              "contained": result.contained is True, "allowed_axioms": set(result.axioms) <= STANDARD_AXIOMS}
    accepted = all(checks.values())
    status = "CONDITIONAL_CERTIFICATE" if accepted else ("REJECTED_AUDIT_GATES" if result.status == "VERIFIED" else result.status)
    scope = artifact.scope.resolved(
        kernel_status=result.status, type_checked=result.type_checked is True, axioms=result.axioms,
        candidate_bound=result.candidate_bound is True, derivative_bound=result.derivative_bound is True,
        numeric_check="PASS")
    if accepted:
        # These native artifacts are constructed only after replaying the
        # original source/model/point. The runner separately bound their
        # retained derivative IR. Record that established link without
        # changing the DECLARED tangent or the conditional public verdict.
        scope = replace(scope, retained_derivative_binding="BOUND",
                        notes=tuple(scope.notes) + (
                            "The compiled-derivative-relative claim uses the independently retained native IR "
                            "and the DECLARED score tangent. It does not establish that this tangent is the "
                            "full statistical-model tangent.",))
    else:
        scope = replace(scope, candidate_representation="UNVERIFIED", candidate_membership="UNVERIFIED",
                        tangent_connection="UNVERIFIED", functional_derivative_lean="NONE",
                        notes=tuple(scope.notes) + ("Public certificate acceptance gates failed: "
                              + ", ".join(name for name, passed in checks.items() if not passed)
                              + ". Candidate-specific proof links are not established.",))
    return {"status": status,
            "accepted": accepted, "checks": checks, "runner": result.to_dict(),
            "scope": scope.to_dict(), "declared_artifact_scope": artifact.scope.to_dict(),
            "assumptions": list(artifact.assumptions),
            "compiled_dependencies_authenticated": False,
            "artifact_contract": {"route": artifact.route, "theorem": artifact.theorem_name,
                                  "source_sha256": hashlib.sha256(artifact.source.encode()).hexdigest(),
                                  "expected_type": artifact.expected_type, "candidate_binding": list(artifact.candidate_binding),
                                  "prelude_pins": [pin.to_dict() for pin in artifact.prelude_pins],
                                  "statement_names": list(artifact.statement_names)}}


def _scalar_evidence(report: dict) -> dict:
    # Formal outcomes/path receipts differ on re-execution. Retain all source,
    # IR, numerical, geometry, dependency and path-legality evidence.
    dynamic = {"verdict", "formal_verification", "proof_scope", "proof_route", "formal_unsupported_reason",
               "formal_unsupported_code", "formal_not_completed_reason", "formal_not_completed_detail", "warnings",
               "formal_normalization", "retained_derivative_binding"}
    return {key: value for key, value in report.items() if key not in dynamic}


def _finish(report: dict, leaf: Path) -> dict[str, Any]:
    report["record_sha256"] = _hash(report)
    (leaf / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    return report


def solve_request(request: Any, artifact_dir: Path | str, *, skip_formal: bool = False,
                  lean_config: LeanConfig | None = None) -> dict[str, Any]:
    """Solve one strict public envelope and retain an isolated execution leaf.

    Gaussian/adaptive certificates remain conditional on a DECLARED score span,
    with symbolic target differentiation (not proved in Lean: no end-to-end certificate) and separate retained derivative
    bindings. No covariance/model-attainability/asymptotic inference is invented.
    Unsupported mathematics is a report, malformed envelope syntax is an error.
    """
    source = validate_request(request)
    if type(skip_formal) is not bool:
        raise SystemRequestError("skip_formal must be a boolean")
    config = lean_config if lean_config is not None else DEFAULT_CONFIG
    if not isinstance(config, LeanConfig):
        raise SystemRequestError("lean_config must be an existing read-only LeanConfig")
    if not skip_formal:
        from .formal.requirement import require_lean

        require_lean(config)
    root = Path(artifact_dir)
    root.mkdir(parents=True, exist_ok=True)
    leaf = Path(tempfile.mkdtemp(prefix="request-" + _hash(source)[:12] + "-", dir=root)).resolve()
    (leaf / "request.json").write_text(json.dumps(source, indent=2, sort_keys=True), encoding="utf-8")
    report: dict[str, Any] = {
        "schema": _SCHEMA, "family": source["family"], "request": source, "request_sha256": _hash(source),
        "status": "UNSUPPORTED", "evidence": None, "formal": {"status": "NOT_RUN", "accepted": False},
        "scope": {}, "reason": "", "artifact_dir": str(leaf),
        "trust": {"symbolic_target_differentiation": "COMPILED_NOT_PROVED_IN_LEAN",
                  "hashes_authenticate_certificates": False,
                  "compiled_dependencies_authenticated": False},
    }
    family = source["family"]
    result: Any
    try:
        if family == "scalar":
            from . import pipeline
            result = pipeline.run(ProblemSpec.from_dict(source["problem"]), artifact_dir=leaf,
                                  skip_formal=skip_formal, lean_config=config)
            native = result.to_dict()
            scope = native.get("proof_scope")
            accepted = (result.verdict == "FORMALLY_VERIFIED" and isinstance(scope, dict)
                        and scope.get("certification_basis") in ("COMPILED_DERIVATIVE", "ESTIMAND_TEMPLATE"))
            report["status"] = result.verdict
            if result.verdict == "FORMALLY_VERIFIED" and not accepted:
                report["status"] = "UNVERIFIED_PROPOSAL"
                report["reason"] = "pipeline theorem lacks an approved EIF certification basis"
            if result.verdict in ("NOT_IDENTIFIED", "WITNESS_REPLAY_FAILED"):
                # Decided about the TARGET before any candidate.
                # The full record (witness, replay, bindings) is in the
                # evidence as `adjudication` and is recomputed on replay.
                adjudication = native.get("adjudication") or {}
                report["reason"] = str(adjudication.get("structural_reason") or result.verdict)
            report["evidence"] = _scalar_evidence(native)
            report["formal"] = {"status": native.get("formal_verification", {}).get("status", "SKIPPED")
                                if native.get("formal_verification") else "SKIPPED",
                                "accepted": accepted,
                                "runner": native.get("formal_verification"), "scope": native.get("proof_scope"),
                                "normalization": native.get("formal_normalization"),
                                "retained_derivative_binding": native.get("retained_derivative_binding"),
                                "pipeline_verdict": result.verdict,
                                "reason": native.get("formal_unsupported_reason") or native.get("formal_not_completed_reason") or ""}
            report["scope"] = {"kind": "scalar_pipeline", "sampling_design": native.get("sampling_design_scope"),
                               "proof_scope": native.get("proof_scope")}
        else:
            result = _gaussian(source) if family == "lowrank_gaussian" else _predictable(source)
            report["evidence"] = result.to_dict()
            numerical_ok = (report["evidence"]["status"] == "NUMERICALLY_VERIFIED_ONLY"
                            if family == "lowrank_gaussian" else result.ok and report["evidence"]["status"] == "PASS")
            report["status"] = "NUMERICALLY_VERIFIED_ONLY" if numerical_ok else "NUMERICAL_VERIFICATION_FAILED"
            report["scope"] = {"tangent_connection": "DECLARED", "statistical_model_tangent_kernel_proved": False,
                               "finite_horizon_experiment": family == "predictable_functional",
                               "sequential_asymptotic_efficiency_established": False, "clt_established": False,
                               "ci_validity_established": False}
            if not numerical_ok:
                report["formal"] = {"status": "NOT_RUN", "accepted": False, "reason": "source-bound numerical checks failed"}
            elif skip_formal:
                report["formal"] = {"status": "SKIPPED", "accepted": False, "reason": "skip_formal requested"}
            else:
                try:
                    if family == "lowrank_gaussian":
                        from .formal.finite_score_codegen import lowrank_score_artifact
                        artifact = lowrank_score_artifact(report["evidence"])
                    else:
                        artifact = predictable_score_artifact(result)
                    report["formal"] = _conditional_formal(artifact, leaf, config)
                    if report["formal"]["accepted"]:
                        report["status"] = "CONDITIONAL_CERTIFICATE"
                except FiniteHistoryResourceLimit as exc:
                    report["formal"] = {"status": "RESOURCE_LIMIT", "accepted": False, "reason": str(exc)}
                except ValueError as exc:
                    report["formal"] = {"status": "UNSUPPORTED", "accepted": False, "reason": str(exc)}
    except SystemRequestError:
        raise
    except FiniteHistoryResourceLimit as exc:
        report["status"], report["reason"] = "RESOURCE_LIMIT", str(exc)
    except (ValueError, TypeError, ZeroDivisionError, DiscreteLayerInapplicable) as exc:
        # DiscreteLayerInapplicable: the numeric layer's structural refusal
        # (no identity to test on this law class); reported as UNSUPPORTED.
        report["status"], report["reason"] = "UNSUPPORTED", str(exc)
    except (KeyError, IndexError) as exc:
        report["status"], report["reason"] = "INFRASTRUCTURE_FAILURE", f"internal adapter failure: {type(exc).__name__}: {exc}"
    return _finish(report, leaf)


def replay_request(report: Any, artifact_dir: Path | str, *, skip_formal: bool = False,
                   lean_config: LeanConfig | None = None) -> dict[str, Any]:
    """Rerun original input; never transfer a saved formal success by hashing.

    Candidate/derivative/geometry/numerical fields must match a fresh source
    execution. A new proof run receives its own receipt and artifact directory.
    skip_formal returns only fresh numerical scope even if the saved report
    claimed a certificate. Old dependency binaries/receipts are not authenticated.
    """
    saved = _plain(report, max_bytes=16_000_000)
    required = {"schema", "family", "request", "request_sha256", "status", "evidence", "formal", "scope",
                "reason", "artifact_dir", "trust", "record_sha256"}
    _object(saved, required, {"replay"}, "request report")
    if saved["schema"] != _SCHEMA:
        raise SystemRequestError("unsupported public report schema")
    payload = {key: value for key, value in saved.items() if key != "record_sha256"}
    if _hash(payload) != saved["record_sha256"] or _hash(saved["request"]) != saved["request_sha256"]:
        raise SystemRequestError("public report/source hash mismatch")
    fresh = solve_request(saved["request"], artifact_dir, skip_formal=skip_formal, lean_config=lean_config)
    if saved["family"] != fresh["family"] or _json(saved["evidence"]) != _json(fresh["evidence"]):
        raise SystemRequestError("saved source/candidate/derivative/geometry evidence disagrees with fresh replay")
    fresh.pop("record_sha256")
    fresh["replay"] = {"input_record_sha256": saved["record_sha256"], "source_evidence_recomputed": True,
                       "saved_formal_receipt_authenticated": False, "fresh_formal_requested": not skip_formal}
    return _finish(fresh, Path(fresh["artifact_dir"]))
