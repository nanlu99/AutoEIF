"""Declarative sampling metadata and population-only scope assessment.

Use ``parse_sampling_design`` / ``parse_inference_request`` on decoded input,
then ``assess_design``. These records are separate from targets and statistical
models. Their ``to_dict`` methods produce canonical, JSON-replayable material
for the problem/bundle binding; callers omit an absent input section
to preserve the identity of problems that declare none. In particular, absence never declares iid.

This module validates declaration syntax, not sampling assumptions. Policy and
stopping definitions are opaque JSON objects, never executable expressions or
validated policy semantics. No assessment upgrades a verification
verdict or establishes design validity, sequential efficiency, a CLT, or a CI.
The model.structured_assumptions vocabulary is independent of it;
declaring its iid/known_component assumptions does not validate this design.
"""
from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from typing import Any


class SamplingDesignError(ValueError):
    """Malformed design/request data; public spec parsers may wrap as SpecError."""


def _section(value: Any, allowed: set[str], path: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping) or any(not isinstance(k, str) for k in value):
        raise SamplingDesignError(f"{path}: expected an object with string keys")
    unknown = set(value) - allowed
    if unknown:
        raise SamplingDesignError(f"{path}: unknown fields {sorted(unknown)}")
    return value


def _choice(value: Any, choices: tuple[str, ...], path: str) -> str:
    if not isinstance(value, str) or value not in choices:
        raise SamplingDesignError(f"{path}: expected one of {choices}")
    return value


def _text(value: Any, path: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise SamplingDesignError(f"{path}: expected nonempty text")
    return value


def _names(value: Any, path: str) -> tuple[str, ...]:
    if not isinstance(value, (list, tuple)):
        raise SamplingDesignError(f"{path}: expected an ordered list of names")
    return tuple(_text(v, f"{path}[{i}]") for i, v in enumerate(value))


def _boolean(value: Any, path: str) -> bool | None:
    if value is not None and type(value) is not bool:
        raise SamplingDesignError(f"{path}: expected a boolean or null")
    return value


@dataclass(frozen=True)
class OpaqueDefinition:
    """Immutable canonical JSON, with no interpreted mathematical semantics."""

    canonical_json: str

    def to_dict(self) -> dict[str, Any]:
        return json.loads(self.canonical_json)


def _opaque(value: Any, path: str) -> OpaqueDefinition | None:
    if value is None:
        return None

    def check(v: Any, depth: int) -> None:
        if depth > 32:
            raise SamplingDesignError(f"{path}: JSON nesting exceeds 32")
        if type(v) is dict:
            if any(type(k) is not str for k in v):
                raise SamplingDesignError(f"{path}: JSON keys must be strings")
            for child in v.values():
                check(child, depth + 1)
        elif type(v) is list:
            for child in v:
                check(child, depth + 1)
        elif type(v) is float:
            if not math.isfinite(v):
                raise SamplingDesignError(f"{path}: nonfinite numbers are forbidden")
        elif v is not None and type(v) not in (str, int, bool):
            raise SamplingDesignError(f"{path}: expected plain JSON data")

    if type(value) is not dict:
        raise SamplingDesignError(f"{path}: expected an opaque JSON object, not code/text")
    check(value, 0)
    return OpaqueDefinition(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                      ensure_ascii=True, allow_nan=False))


@dataclass(frozen=True)
class PolicyDeclaration:
    kind: str = "not_declared"
    predictable: bool | None = None
    definition: OpaqueDefinition | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"kind": self.kind}
        if self.predictable is not None:
            out["predictable"] = self.predictable
        if self.definition is not None:
            out["definition"] = self.definition.to_dict()
        return out


@dataclass(frozen=True)
class PropensityDeclaration:
    knowledge: str = "not_declared"
    recorded: bool | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"knowledge": self.knowledge}
        if self.recorded is not None:
            out["recorded"] = self.recorded
        return out


@dataclass(frozen=True)
class PositivityDeclaration:
    declared: bool | None = None
    lower_bound: Fraction | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        if self.declared is not None:
            out["declared"] = self.declared
        if self.lower_bound is not None:
            out["lower_bound"] = str(self.lower_bound)
        return out


@dataclass(frozen=True)
class HorizonDeclaration:
    kind: str = "not_declared"
    value: int | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"kind": self.kind}
        if self.value is not None:
            out["value"] = self.value
        return out


@dataclass(frozen=True)
class StoppingDeclaration:
    kind: str = "not_declared"
    definition: OpaqueDefinition | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"kind": self.kind}
        if self.definition is not None:
            out["definition"] = self.definition.to_dict()
        return out


@dataclass(frozen=True)
class SamplingDesign:
    """Sampling declarations, not evidence that a declared design holds."""

    kind: str = "not_declared"
    observation_unit: str | None = None
    history: tuple[str, ...] = ()
    filtration: tuple[str, ...] = ()
    reveal_order: tuple[str, ...] = ()
    policy: PolicyDeclaration = PolicyDeclaration()
    propensity: PropensityDeclaration = PropensityDeclaration()
    positivity: PositivityDeclaration = PositivityDeclaration()
    stationarity: str = "not_declared"
    horizon: HorizonDeclaration = HorizonDeclaration()
    stopping: StoppingDeclaration = StoppingDeclaration()
    provenance: OpaqueDefinition | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"kind": self.kind}
        if self.observation_unit is not None:
            out["observation_unit"] = self.observation_unit
        for name in ("history", "filtration", "reveal_order"):
            if getattr(self, name):
                out[name] = list(getattr(self, name))
        for name, default in (("policy", PolicyDeclaration()),
                              ("propensity", PropensityDeclaration()),
                              ("positivity", PositivityDeclaration()),
                              ("horizon", HorizonDeclaration()),
                              ("stopping", StoppingDeclaration())):
            value = getattr(self, name)
            if value != default:
                out[name] = value.to_dict()
        if self.stationarity != "not_declared":
            out["stationarity"] = self.stationarity
        if self.provenance is not None:
            out["provenance"] = self.provenance.to_dict()
        return out


@dataclass(frozen=True)
class InferenceRequest:
    mode: str = "not_declared"
    provenance: OpaqueDefinition | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"mode": self.mode}
        if self.provenance is not None:
            out["provenance"] = self.provenance.to_dict()
        return out


def parse_sampling_design(value: Any) -> SamplingDesign:
    """Parse a decoded declaration; ``None`` means NOT_DECLARED, never iid.

    Closed fields reject misspellings. Unknown scientific policies/designs must
    use kind ``unsupported`` and put their original JSON in ``definition`` or
    ``provenance``; accepted opaque data are retained but not interpreted.
    """
    if value is None:
        return SamplingDesign()
    d = _section(value, {"kind", "observation_unit", "history", "filtration",
                         "reveal_order", "policy", "propensity", "positivity",
                         "stationarity", "horizon", "stopping", "provenance"},
                 "sampling_design")
    kind = _choice(d.get("kind"), ("not_declared", "iid", "adaptive", "unsupported"),
                   "sampling_design.kind")
    p = _section(d.get("policy", {}), {"kind", "predictable", "definition"},
                 "sampling_design.policy")
    policy = PolicyDeclaration(
        _choice(p.get("kind", "not_declared"),
                ("not_declared", "fixed", "adaptive", "unsupported"),
                "sampling_design.policy.kind"),
        _boolean(p.get("predictable"), "sampling_design.policy.predictable"),
        _opaque(p.get("definition"), "sampling_design.policy.definition"))
    p = _section(d.get("propensity", {}), {"knowledge", "recorded"},
                 "sampling_design.propensity")
    propensity = PropensityDeclaration(
        _choice(p.get("knowledge", "not_declared"),
                ("not_declared", "known", "unknown"), "sampling_design.propensity.knowledge"),
        _boolean(p.get("recorded"), "sampling_design.propensity.recorded"))
    p = _section(d.get("positivity", {}), {"declared", "lower_bound"},
                 "sampling_design.positivity")
    declared = _boolean(p.get("declared"), "sampling_design.positivity.declared")
    bound = p.get("lower_bound")
    if bound is not None:
        if (type(bound) not in (int, Fraction, str)
                or (isinstance(bound, str)
                    and not re.fullmatch(r"[+-]?[0-9]+(?:/[+-]?[0-9]+)?", bound))):
            raise SamplingDesignError("sampling_design.positivity.lower_bound: "
                                      "expected an exact integer, Fraction or rational string")
        try:
            bound = Fraction(bound)
        except (ValueError, ZeroDivisionError) as exc:
            raise SamplingDesignError("sampling_design.positivity.lower_bound: invalid rational") from exc
        if declared is not True or not 0 < bound <= 1:
            raise SamplingDesignError("sampling_design.positivity.lower_bound: "
                                      "requires declared=true and 0 < lower_bound <= 1")
    positivity = PositivityDeclaration(declared, bound)
    p = _section(d.get("horizon", {}), {"kind", "value"}, "sampling_design.horizon")
    horizon_kind = _choice(p.get("kind", "not_declared"),
                           ("not_declared", "fixed", "random"), "sampling_design.horizon.kind")
    horizon_value = p.get("value")
    if (horizon_kind == "fixed" and (type(horizon_value) is not int or horizon_value < 1)
            or horizon_kind != "fixed" and horizon_value is not None):
        raise SamplingDesignError("sampling_design.horizon.value: "
                                  "a fixed horizon requires a positive integer value; "
                                  "other horizon kinds take no value")
    horizon = HorizonDeclaration(horizon_kind, horizon_value)
    p = _section(d.get("stopping", {}), {"kind", "definition"}, "sampling_design.stopping")
    stopping = StoppingDeclaration(
        _choice(p.get("kind", "not_declared"),
                ("not_declared", "fixed_horizon", "optional", "unsupported"),
                "sampling_design.stopping.kind"),
        _opaque(p.get("definition"), "sampling_design.stopping.definition"))
    if stopping.kind == "fixed_horizon" and horizon.kind != "fixed":
        raise SamplingDesignError("sampling_design.stopping: fixed_horizon requires a fixed horizon")
    return SamplingDesign(
        kind=kind,
        observation_unit=(_text(d["observation_unit"], "sampling_design.observation_unit")
                          if "observation_unit" in d else None),
        history=_names(d.get("history", []), "sampling_design.history"),
        filtration=_names(d.get("filtration", []), "sampling_design.filtration"),
        reveal_order=_names(d.get("reveal_order", []), "sampling_design.reveal_order"),
        policy=policy, propensity=propensity, positivity=positivity,
        stationarity=_choice(d.get("stationarity", "not_declared"),
                             ("not_declared", "stationary", "nonstationary"),
                             "sampling_design.stationarity"),
        horizon=horizon, stopping=stopping,
        provenance=_opaque(d.get("provenance"), "sampling_design.provenance"))


def parse_inference_request(value: Any) -> InferenceRequest:
    """Parse inference intent; acceptance records a request, not its validity."""
    if value is None:
        return InferenceRequest()
    d = _section(value, {"mode", "provenance"}, "inference_request")
    return InferenceRequest(
        _choice(d.get("mode"), ("not_declared", "population_derivative",
                                "conditional_centering", "sequential_efficiency",
                                "fixed_time", "anytime", "unsupported"),
                "inference_request.mode"),
        _opaque(d.get("provenance"), "inference_request.provenance"))


@dataclass(frozen=True)
class DesignAssessment:
    """Scope metadata only; applicable population results keep their own gates."""

    design_declared: bool
    iid_declared: bool
    unsupported_design: bool
    unsupported_inference: bool
    warnings: tuple[str, ...]

    @property
    def scope(self) -> str:
        return "population_only"

    def to_dict(self) -> dict[str, Any]:
        return {
            "scope": self.scope,
            "design_declared": self.design_declared,
            "iid_declared": self.iid_declared,
            "unsupported_design": self.unsupported_design,
            "unsupported_inference": self.unsupported_inference,
            "design_validity_established": False,
            "policy_semantics_validated": False,
            "conditional_centering_established": False,
            "sequential_efficiency_established": False,
            "clt_established": False,
            "confidence_interval_validity_established": False,
            "warnings": list(self.warnings),
        }


def assess_design(design: SamplingDesign, request: InferenceRequest) -> DesignAssessment:
    """Keep population scope and explicitly flag unsupported collection/inference.

    No candidate, model, certificate, or numerical evidence is available here:
    consequently even an iid declaration cannot grant any verification claim.
    """
    unsupported = (
        design.kind in ("adaptive", "unsupported")
        or design.policy != PolicyDeclaration()
        or design.horizon.kind == "random"
        or design.stopping.kind in ("optional", "unsupported")
        or design.stopping.definition is not None
        or design.stationarity == "nonstationary")
    inference_unsupported = request.mode not in ("not_declared", "population_derivative")
    warnings = ["Sampling declarations are not proved. Applicable population claims "
                "remain relative to the target, model, and verification evidence."]
    if design.kind == "not_declared":
        warnings.append("Sampling design is NOT_DECLARED; no iid guarantee is established.")
    elif design.kind == "iid":
        warnings.append("IID sampling is declared, not proved.")
    if unsupported:
        warnings.append("UNSUPPORTED_SAMPLING_DESIGN: the design assessment does not validate adaptive policies, "
                        "policy definitions, nonstationarity, random horizons or optional stopping; "
                        "no iid fallback or design-valid claim is made.")
    if inference_unsupported:
        warnings.append(f"UNSUPPORTED_INFERENCE_REQUEST: {request.mode}; the design assessment establishes no "
                        "conditional-centering, sequential-efficiency, CLT or CI result.")
    return DesignAssessment(design.kind != "not_declared", design.kind == "iid",
                            unsupported, inference_unsupported, tuple(warnings))
