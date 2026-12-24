"""Request-side semantic scope for the stronger/source core routes.

The pipeline reconstructs these routes' mathematical propositions and
binding equations. This check prevents artifact metadata from claiming a
stronger scope than that theorem has. It neither proposes proofs nor infers scope
from kernel success. Explanatory notes remain outside this semantic contract.
"""
from __future__ import annotations

from dataclasses import dataclass, fields, replace
from typing import Optional

from ..spec import ProblemSpec
from .bounded_path_contract import SCOPE_VALUE as BOUNDED_SCORE_PATH_CLASS
from .bounded_path_contract import bounded_path_statement_violation
from .functional_codegen import LINEAR_SCOPE
from .routes import (
    ExpressionTargetDerivativeFullTangent,
    Route,
    SelectedCompositionCore,
    bounded_score_bridge_applies,
)
from .scope import ProofScope


@dataclass(frozen=True)
class SourceScopeContract:
    expected: ProofScope

    def reason(self, scope: object, expected_type: Optional[str] = None) -> str:
        if not isinstance(scope, ProofScope):
            return "source artifact changed its independently required semantic proof scope: malformed scope"
        changed = [field.name for field in fields(ProofScope)
                   if field.name != "notes"
                   and getattr(scope, field.name) != getattr(self.expected, field.name)]
        if changed:
            return ("source artifact changed its independently required semantic proof scope: "
                    + ", ".join(changed))
        if (expected_type is not None
                and self.expected.functional_derivative_lean == BOUNDED_SCORE_PATH_CLASS):
            # The bounded-score value is licensed by the SHAPE of the declared
            # statement: the path derivative must be a proved conclusion that
            # the final clause is derived from, never one of its hypotheses.
            violation = bounded_path_statement_violation(expected_type)
            if violation:
                return ("the declared statement does not license "
                        f"{BOUNDED_SCORE_PATH_CLASS}: {violation}")
        return ""

    def reporting_scope(self, scope: object) -> ProofScope:
        return scope if isinstance(scope, ProofScope) else self.expected


def source_scope_contract(route: Route,
                          spec: Optional[ProblemSpec] = None) -> Optional[SourceScopeContract]:
    """Freeze the route's scope before generation, for these exact classes.

    Every admitted stronger-source branch has LINEAR_SCOPE's semantic
    dimensions except the optional source row: generic/named functional blocks,
    selected/MAR/composition, fixed-reference selected, current-P conditional,
    fixed-Q conditional and one-stage trajectory. Their constructors differ
    only in explanatory notes. The core selected certificate explicitly omits
    the source derivative.

    The optional source row is decided HERE, from the specification, not by the
    proposer: the families whose headline ends in the bounded-score path-class
    clause (`routes.bounded_score_bridge_applies`) must declare
    `PROVED_BOUNDED_SCORE_PATH_CLASS`; the conditional-square families, whose
    headline does not, must keep `PROVED_NAMED_PATH_CLASS`. Without ``spec`` the
    named-path value is required, which is the weaker reading.
    """
    if type(route) is ExpressionTargetDerivativeFullTangent:
        if spec is not None and bounded_score_bridge_applies(spec):
            return SourceScopeContract(replace(
                LINEAR_SCOPE, functional_derivative_lean=BOUNDED_SCORE_PATH_CLASS))
        return SourceScopeContract(LINEAR_SCOPE)
    if type(route) is SelectedCompositionCore:
        # selected_certificate_codegen._selected_core_artifact's exact semantic
        # fields equal LINEAR_SCOPE with its optional source row set to NONE.
        return SourceScopeContract(replace(LINEAR_SCOPE,
                                          functional_derivative_lean="NONE", notes=()))
    return None
