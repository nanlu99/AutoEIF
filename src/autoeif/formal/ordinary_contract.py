"""Request-side contracts for the ordinary full-tangent routes.

Symbolic compilation is not proved by these contracts (docs/trust-model.md). These contracts
authenticate the proposition and its retained-IR equations, independently of
GeneratedArtifact metadata. Routes without an independent request renderer have no contract;
None is an explicit coverage boundary, never evidence of authentication.
"""
from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Optional, Tuple

from ..ir import IRNode, candidate_hash
from ..spec import ProblemSpec
from . import routes as _routes
from .functional_codegen import functional_block_for
from .routes import (
    ExpressionRepresenterFullTangent,
    GeneratedArtifact,
    RepresenterFullTangent,
    Route,
    TargetDerivativeContract,
    _representer_coordinates,
    representer_candidate_binding,
    representer_deriv_binding,
    representer_expected_type,
    representer_for,
    representer_hrepr_binding,
)
from .scope import ProofScope


@dataclass(frozen=True)
class OrdinaryContract(TargetDerivativeContract):
    """Checker inputs read from frozen request data before source generation."""

    expected_type: str
    bindings: Tuple[str, ...]
    statement_names: Tuple[str, ...]
    route: str
    candidate_sha: str
    scope: ProofScope

    def artifact_error(self, artifact: GeneratedArtifact) -> str:
        mismatches = []
        if artifact.route != self.route:
            mismatches.append("route")
        if artifact.candidate_sha != self.candidate_sha:
            mismatches.append("candidate hash")
        if artifact.theorem_name != "AutoEIF.Generated.autoeif_certificate":
            mismatches.append("theorem name")
        if artifact.expected_type != self.expected_type:
            mismatches.append("theorem type")
        if (not isinstance(artifact.candidate_binding, (tuple, list))
                or not all(isinstance(term, str) for term in artifact.candidate_binding)
                or tuple(artifact.candidate_binding) != self.bindings):
            mismatches.append("candidate/derivative equations")
        if (not isinstance(artifact.statement_names, (tuple, list))
                or not all(isinstance(name, str) for name in artifact.statement_names)
                or tuple(artifact.statement_names) != self.statement_names):
            mismatches.append("statement names")
        # Notes are explanatory text. Every field that can affect the actual
        # proof interpretation must equal the request-side route scope.
        if (not isinstance(artifact.scope, ProofScope)
                or any(getattr(artifact.scope, field.name) != getattr(self.scope, field.name)
                       for field in fields(ProofScope) if field.name != "notes")):
            mismatches.append("proof scope")
        if not mismatches:
            return ""
        return ("ordinary artifact changed its independently reconstructed request "
                "contract: " + ", ".join(mismatches))

    def reporting_scope(self, artifact: GeneratedArtifact) -> ProofScope:
        """Keep legitimate scope notes; malformed scope must still report refusal."""
        return artifact.scope if isinstance(artifact.scope, ProofScope) else self.scope


def ordinary_contract(spec: ProblemSpec, route: Route, candidate: IRNode,
                      derivative: Optional[IRNode]) -> Optional[OrdinaryContract]:
    """Cover the two ordinary centering routes, not their subclasses.

    The named route's representer remains tied to the retained compiler output
    by retained_template_bridge, a separately recorded symbolic step.
    The expression route renders the actual retained derivative directly.
    """
    compiled = type(route) is ExpressionRepresenterFullTangent
    if not compiled and type(route) is not RepresenterFullTangent:
        return None
    # The global stronger-headline mode (`routes.STRONG_BRIDGE_HEADLINE`) has no
    # externally rendered type; its interpretation stays unbound. The public
    # target-derivative route has its own independent contract in the pipeline.
    if not compiled and _routes.STRONG_BRIDGE_HEADLINE:
        return None
    representer = derivative if compiled else representer_for(spec)
    if representer is None:
        raise ValueError("ordinary request contract requires its independent representer")
    if compiled:
        expected_type = representer_expected_type(spec, candidate, representer=representer)
        candidate_equation = representer_candidate_binding(
            spec, candidate, representer=representer)
        representer_equation = representer_hrepr_binding(
            spec, representer=representer, candidate=candidate)
        derivative_equation = representer_deriv_binding(
            spec, candidate, representer=representer)
    else:
        # These are the named-route renderer calls, including
        # hRepr coordinates selected from the estimand alone. Extra coordinates
        # in a proposed candidate still belong in its own equation and type.
        expected_type = representer_expected_type(spec, candidate)
        candidate_equation = representer_candidate_binding(spec, candidate)
        representer_equation = representer_hrepr_binding(spec)
        derivative_equation = representer_deriv_binding(spec, candidate)
    # Route-specific equation ordering. The runner treats
    # position 1 as derivative-bearing; both named equations bind that chain.
    bindings = ((candidate_equation, derivative_equation, representer_equation)
                if compiled else
                (candidate_equation, representer_equation, derivative_equation))
    # The scope is the one `routes._generate_representer` builds, followed by the
    # `functional_block_for` scope selection. No stronger
    # theorem, source derivative or all-QMD claim is introduced here.
    scope = ProofScope(candidate_representation="PROVED", tangent_connection="STRUCTURAL",
                       candidate_membership="PROVED", functional_derivative_lean="NONE")
    if not compiled:
        block = functional_block_for(spec, _representer_coordinates(candidate, representer))
        if block is not None:
            scope = block.scope
    return OrdinaryContract(expected_type, bindings, (), route.name,
                            candidate_hash(candidate), scope)
