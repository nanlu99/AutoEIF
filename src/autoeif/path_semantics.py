"""Source-bound, bounded applicability analysis for explicit automatic solving.

An extension to atomic laws and transfer of its point-mass calculation to
model scores are separate questions. These rules are sufficient contracts,
not a decision procedure for all extensions or a Lean proof. In particular,
an unrecognized expression never acquires a transfer claim by default.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Literal

import sympy as sp

from . import provenance
from ._pipeline.compiler import lower
from .density_binding import RawContext, binding_scope, raw_binding_scope, raw_context
from .dsl_report import NONPARAMETRIC_JOINT, DSLModelDeclaration, model_record
from .result import _canonical_srepr

Extension = Literal["CANONICAL_EXTENSION_SUPPORTED",
                    "EXTENSION_REQUIRES_ADDITIONAL_CONDITIONS",
                    "NO_SUPPORTED_CANONICAL_EXTENSION", "EXTENSION_UNKNOWN"]
Transfer = Literal["TRANSFER_PROVED", "TRANSFER_CONDITIONAL", "TRANSFER_UNSUPPORTED",
                   "TRANSFER_REFUTED_BY_WITNESS", "TRANSFER_UNKNOWN"]


@dataclass(frozen=True)
class PathAssessment:
    extension: Extension
    transfer: Transfer
    selected_path: str | None
    source_sha256: str
    model_sha256: str
    semantic_context_sha256: str
    source_expression: str
    rules: tuple[str, ...]
    obligations: tuple[str, ...]
    limitation: str = ""

    def to_dict(self) -> dict:
        return {"schema": 1, **asdict(self), "transfer_path": "point_mass",
                "authority": "structural_rules_with_open_conditions",
                "functional_derivative_lean": "NONE"}


class AutomaticPathUnsupported(ValueError):
    """No supported justified automatic choice; not a nonregularity finding."""

    def __init__(self, assessment: PathAssessment):
        self.assessment = assessment
        super().__init__(assessment.limitation)


def _digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     default=str).encode()).hexdigest()


def _measure_linear(node: sp.Integral, context: RawContext) -> bool:
    """Recognize an actual registered probability weight, not its spelling.

    Flatten only adjacent integral binders. Nested integrals in the integrand
    are not commuted or mistaken for a fixed observation kernel.
    """
    limits = []
    body = node
    while isinstance(body, sp.Integral):
        limits.extend(body.limits)
        body = body.function
    variables = [limit[0] for limit in limits]
    coordinates = {symbol: (name, measure) for symbol, name, measure in context.coordinates}
    if len(set(variables)) != len(variables) or any(
            len(limit) != 3 or limit[1:] != (-sp.oo, sp.oo)
            or limit[0] not in coordinates for limit in limits):
        return False
    for head, binding in context.densities:
        if not binding.perturbed or len(binding.coordinates) != len(variables):
            continue
        by_name = {coordinates[v][0]: v for v in variables}
        if set(by_name) != set(binding.coordinates):
            continue
        arguments = tuple(by_name[name] for name in binding.coordinates)
        expected = tuple("continuous" if coordinates[v][1] == "Lebesgue" else "discrete"
                         for v in arguments)
        if binding.modality != expected:
            continue
        density = head(*arguments)
        if not body.has(density):
            continue
        kernel = sp.cancel(body / density)
        dependence = provenance.provenance_of(kernel)
        if (not dependence.varies_with_P and not dependence.unknown_names
                and not kernel.has(sp.Integral, sp.Derivative, sp.DiracDelta)):
            return True
    return False


def _rules(node: sp.Expr, context: RawContext) -> tuple[str | None, tuple[str, ...]]:
    """Bounded recursive rules over the lowered source and its binding context only."""
    if isinstance(node, sp.Integral):
        if _measure_linear(node, context):
            return "point_mass", ("moving_probability_integral_of_fixed_kernel",)
        from .smooth_path import DominatedPathUnsupported, _class_of

        try:
            variable, integrand, calls = _class_of(node)
        except DominatedPathUnsupported:
            return None, ("unresolved_integral_semantics",)
        # The unbound-density fallback substitutes the declared coordinate's marginal
        # for the scalar density slot. Admit it only when that substitution is
        # licensed by the creation-time binding, not by a head's printed name.
        if (len(context.coordinates) != 1 or integrand.has(sp.Derivative)
                or context.coordinates[0] != (variable, variable.name, "Lebesgue")):
            return None, ("unsupported_density_coordinate_or_spatial_derivative",)
        bindings = dict(context.densities)
        for call in calls:
            binding = bindings.get(call.func)
            if (binding is None or not binding.perturbed or binding.integrated_out
                    or binding.coordinates != (variable.name,)
                    or binding.modality != ("continuous",)):
                return None, ("incompatible_density_binding",)
        # This recognized class uses the ordinary SymPy partial
        # derivative of G(f,z). It is not a density-degree classifier for
        # arbitrary nested expressions, conditional laws, or all extensions.
        return "dominated", ("single_dominated_density_integral",)
    if node.is_Number or node.is_Symbol:
        return "point_mass", ("fixed_scalar",)
    if isinstance(node, (sp.Add, sp.Mul)) or (
            isinstance(node, sp.Pow) and node.exp.is_Integer):
        children = [_rules(arg, context) for arg in node.args]
        evidence = tuple(rule for _, rules in children for rule in rules)
        if all(route == "point_mass" for route, _ in children):
            return "point_mass", ("scalar_algebra", *evidence)
        return None, ("composed_dominated_fallback_not_yet_connected", *evidence)
    return None, ("unsupported_source_constructor",)


def assess(estimand, *, model=None, source_context: RawContext | None = None) -> PathAssessment:
    """Analyze the input independently of any proposed candidate or certificate.

    Automatic solving supports declared unrestricted geometry, closed moments and
    their scalar algebra, plus the single-density-integral fallback.
    A captured TargetProgram source/context can also select the bounded raw
    compositional adapter. Other fixed-law and restricted-model adapters remain
    explicit gaps. Analytic obligations stay open for positive constructions.
    """
    expression = getattr(estimand, "expr", None)
    if source_context is None:
        with binding_scope(), raw_binding_scope():
            lowered = lower(expression) if expression is not None else None
            context = raw_context()
    else:
        # The typed TargetProgram was already lowered in its own lexical
        # binding scope. Re-lowering would erase the fixed-law provenance and
        # the creation-time coordinate/density context needed by the adapter.
        lowered, context = expression, source_context
    source = _canonical_srepr(lowered) if lowered is not None else "missing explicit target"
    source_id = _digest({"input": repr(expression), "lowered": source})
    model_id = _digest(model_record(model) if isinstance(model, DSLModelDeclaration) else None)
    context_id = _digest(context.to_json())

    def result(extension: Extension, transfer: Transfer, route=None, *, rules=(),
               obligations=(), limitation=""):
        return PathAssessment(extension, transfer, route, source_id, model_id,
                              context_id, source, tuple(rules), tuple(obligations), limitation)

    if not isinstance(model, DSLModelDeclaration):
        return result("EXTENSION_UNKNOWN", "TRANSFER_UNKNOWN",
                      limitation="automatic solving requires an explicit structured model declaration")
    declared = {(v.name, "Lebesgue" if v.continuous else "counting")
                for v in model.observation}
    captured = {(name, measure) for _, name, measure in context.coordinates}
    if declared != captured:
        return result("EXTENSION_UNKNOWN", "TRANSFER_UNKNOWN",
                      limitation="model observation coordinates or reference measures disagree with source")
    if model.tangent != NONPARAMETRIC_JOINT:
        return result("EXTENSION_UNKNOWN", "TRANSFER_UNSUPPORTED",
                      limitation="automatic model-compatible path adapter for this model is unsupported")
    if lowered is None:
        return result("EXTENSION_UNKNOWN", "TRANSFER_UNKNOWN",
                      limitation="automatic solving requires an explicit scalar target")
    dependency = provenance.provenance_of(lowered)
    if dependency.unknown_names:
        return result("EXTENSION_UNKNOWN", "TRANSFER_UNKNOWN",
                      limitation="unknown or undeclared dependence: " + ", ".join(dependency.unknown_names))
    parameters = {p.name for p in model.scalar_parameters}
    if any(symbol.name not in parameters for symbol in lowered.free_symbols):
        return result("EXTENSION_UNKNOWN", "TRANSFER_UNKNOWN",
                      limitation="source has an unbound coordinate or undeclared scalar parameter")
    route, rules = _rules(lowered, context)
    obligations = (
        "The target and all intermediate expectations are finite on the stated local domain.",
        "Each quotient has nonzero denominator and each smooth composition satisfies its domain conditions.",
        "Differentiation and integration may be interchanged along bounded mean-zero model scores.",
        "The centered representer is square-integrable; no numerical or Lean proof is inferred here.",
    )
    if route == "point_mass":
        return result("CANONICAL_EXTENSION_SUPPORTED", "TRANSFER_CONDITIONAL", route,
                      rules=rules, obligations=obligations)
    if route == "dominated":
        return result("NO_SUPPORTED_CANONICAL_EXTENSION", "TRANSFER_UNSUPPORTED", route,
                      rules=rules, obligations=(*obligations,
                          "Use local bounded mean-zero affine density tilts, not an atomic density substitution."),
                      limitation="No supported canonical mixed-measure extension of this density integral; "
                                 "point-mass transfer is not used.")
    if source_context is not None:
        # This is a static capability check. It inspects the original source
        # and typed binding context, never a derived or overridden candidate.
        from .compositional_path import CompositionalPathUnsupported, _validate_source

        try:
            _validate_source(lowered, context)
        except CompositionalPathUnsupported as exc:
            limitation = f"compositional dominated source unsupported: {exc}"
        else:
            return result(
                "EXTENSION_REQUIRES_ADDITIONAL_CONDITIONS", "TRANSFER_UNSUPPORTED",
                "compositional_dominated", rules=(*rules, "validated_raw_source_context"),
                obligations=(*obligations,
                    "Use local bounded mean-zero affine density tilts, not point-mass transfer."),
                limitation="Source-bound compositional dominated calculation; analytic and model "
                           "conditions remain open.")
        return result("EXTENSION_REQUIRES_ADDITIONAL_CONDITIONS", "TRANSFER_UNSUPPORTED",
                      rules=rules, obligations=obligations, limitation=limitation)
    # A structural warning is not a proof of extension existence, nor a
    # witness refuting transfer. This unresolved state must never be turned into
    # approval of a zero point-mass derivative.
    return result("EXTENSION_REQUIRES_ADDITIONAL_CONDITIONS", "TRANSFER_UNSUPPORTED",
                  rules=rules, obligations=obligations,
                  limitation="fixed-law, conditional, or composed density target needs a supported "
                             "semantic/path adapter (including density coordinate/derivative semantics); "
                             "extension existence alone cannot justify transfer")
