"""Request-side contracts for the registered mathematical routes.

The compiler's symbolic steps are not proved here. This dispatcher freezes each
theorem declaration, retained equations, and semantic ProofScope before
proof generation. It never invokes a generator or inspects proof source. None
is an explicit coverage boundary, not a claim of contract authentication.
"""
from __future__ import annotations

from importlib import import_module
from typing import Optional, cast

from ..ir import IRNode, candidate_hash
from ..spec import ProblemSpec
from . import request_declarations as declarations
from . import routes as r
from .lean_names import naming_scope
from .ordinary_contract import OrdinaryContract, ordinary_contract

# Exact classes only: a subclass may declare a different theorem or stronger scope.
# These are the mathematical renderers, not proof-template factories.
_RENDERERS = {
    r.OptimalRuleValueStrict: "selected_maximum_codegen",
    r.IncrementalPropensityMean: "incremental_propensity_codegen",
    r.IncrementalPropensityLongitudinalRoute: "incremental_longitudinal_codegen",
    r.ModifiedTreatmentPolicyLongitudinalRoute: "mtp_longitudinal_codegen",
    r.StochasticMediationTiltRoute: "stochastic_mediation_codegen",
    r.TransportedMediationRoute: "transported_mediation_codegen",
    r.ModifiedTreatmentPolicyMeanRoute: "mtp_codegen",
    r.ShiftedPolicyMeanRoute: "shifted_policy_codegen",
    r.StochasticDoseResponseRoute: "stochastic_dose_codegen",
    r.CoxScoreRootRoute: "cox_codegen",
}


def _scope(spec: ProblemSpec, route: r.Route):
    """Select exactly the registered scope constructor."""
    return getattr(declarations, type(route).__name__ + "_scope")(spec, route)


def request_contract(spec: ProblemSpec, route: r.Route, candidate: IRNode,
                     derivative: Optional[IRNode]) -> Optional[OrdinaryContract]:
    """Reconstruct checker inputs from the frozen request, never an artifact.

    The names are spelled as the route's own certificate spells them
    (:func:`autoeif.formal.lean_names.lean_name`).
    """
    with naming_scope(route.name, candidate, derivative):
        return _request_contract(spec, route, candidate, derivative)


def _request_contract(spec: ProblemSpec, route: r.Route, candidate: IRNode,
                      derivative: Optional[IRNode]) -> Optional[OrdinaryContract]:
    """The body of :func:`request_contract`, in the route's naming scope.

    Selected-composition and opt-in source-derivative routes retain their
    independent pipeline contracts. Nuisance fallback freezes its definition
    equations from the request; derivative credit still requires their actual
    kernel checks and the separate retained-template binding.
    Unknown/custom classes receive None and must be reported as uncovered.
    """
    ordinary = ordinary_contract(spec, route, candidate, derivative)
    if ordinary is not None:
        return ordinary
    route_class = type(route)
    bindings: tuple[str, ...]
    if route_class in _RENDERERS:
        cg = import_module("." + _RENDERERS[route_class], __package__)
        expected = cg.expected_type(spec)
        bindings = (cg.candidate_binding(spec, candidate), cg.deriv_binding(spec),
                    cg.hrepr_binding(spec))
        if route_class is r.ModifiedTreatmentPolicyMeanRoute:
            bindings += (cg.policy_binding(spec),)
        scope = _scope(spec, route)
    elif route_class is r.ConstantFunctionalFullTangent:
        expected = r.constant_expected_type(spec)
        bindings = (r.constant_candidate_binding(candidate), r.constant_derivative_binding(spec))
        scope = _scope(spec, route)
    elif route_class is r.MARMeanLibraryAdapter:
        params = cast(r.MARMeanLibraryAdapter, route)._arm_params(spec)
        expected = r.mar_expected_type(spec)
        bindings = (r.mar_candidate_binding(spec, candidate, params),
                    r.mar_hrepr_binding(spec, params=params))
        scope = _scope(spec, route)
    elif route_class is r.NuisanceRepresenterFullTangent:
        expected = r.nuisance_expected_type(spec, candidate)
        bindings = r.nuisance_binding_equations(spec, candidate)
        scope = _scope(spec, route)
    elif route_class is r.RepresenterSpannedTangent:
        expected = r.spanned_expected_type(spec)
        bindings = r.spanned_bindings(spec, candidate)
        scope = _scope(spec, route)
    elif route_class is r.ProjectedSpannedTangent:
        from .span_codegen import span_bindings, span_expected_type
        pair = r._span_projection(spec)
        if pair is None:
            raise ValueError("no declared finite-span projection for this request")
        representer, projection = pair
        coords = sorted({n.name for n in r._obs_names(representer)} | set(projection.coords))
        expected = span_expected_type(spec, projection, coords)
        bindings = span_bindings(candidate, projection, representer, coords)
        scope = declarations.projected_span_scope(spec, coords)
    elif route_class is r.ContrastOfArms:
        expected = r.contrast_expected_type(spec)
        bindings = (r.contrast_candidate_binding(spec, candidate), r.contrast_hrepr_binding(spec),
                    r.contrast_deriv_binding(spec, 1), r.contrast_deriv_binding(spec, 0))
        scope = _scope(spec, route)
    elif route_class is r.FixedReferenceSelectedMean:
        expected = r.fixed_reference_expected_type(spec)
        bindings = (r.fixed_reference_candidate_binding(spec, candidate),
                    r.fixed_reference_hrepr_binding(spec), r.fixed_reference_deriv_binding(spec))
        bindings += r.fixed_reference_provenance_binding(spec)
        scope = _scope(spec, route)
    elif route_class is r.ScalarEstimatingEquationThreshold:
        expected = r.ee_expected_type(spec)
        bindings = (r.ee_candidate_binding(spec, candidate), r.ee_hrepr_binding(spec),
                    r.ee_deriv_binding(spec), r.ee_score_binding(spec))
        scope = _scope(spec, route)
    elif route_class is r.ScalarEstimatingEquationSmooth:
        expected = r.ee_smooth_expected_type(spec, candidate)
        bindings = r.ee_smooth_bindings(spec, candidate)
        scope = _scope(spec, route)
    elif route_class is r.CoxScoreOperatorRoute:
        from . import cox_score_operator_codegen as coc
        score, apply_ir = coc.estimand_objects(spec)
        expected = coc.expected_type(spec)
        bindings = coc.bindings(spec, candidate, score=score, apply_ir=apply_ir)
        scope = _scope(spec, route)
    elif route_class is r.PolicyValueRoute:
        policy = cast(r.PolicyValueRoute, route)
        cg = policy._codegen(spec)
        expected = cg.expected_type(spec)
        bindings = (cg.candidate_binding(spec, candidate), cg.deriv_binding(spec),
                    cg.hrepr_binding(spec))
        if policy._three_stage_markov(spec):
            scope = declarations.three_stage_markov_scope(spec, route)
        elif policy._two_stage(spec) and spec.model.kind == "mdp":
            scope = declarations.two_stage_markov_scope(spec, route)
        elif policy._two_stage(spec):
            scope = declarations.PolicyValueRoute_two_stage_scope(spec, route)
        else:
            scope = declarations.PolicyValueRoute_scope(spec, route)
    elif route_class is r.DiscountedPolicyValueRoute:
        from . import discounted_value_codegen as dvc
        if derivative is None:
            raise ValueError("discounted request contract requires the retained derivative")
        expected = dvc.expected_type(spec)
        bindings = (dvc.candidate_binding(spec, candidate), dvc.deriv_binding(spec),
                    dvc.hrepr_binding(spec, derivative))
        scope = _scope(spec, route)
    else:
        from .dag_projection_codegen import DAGBlockProjection
        from .retained_projection_codegen import RetainedChainProjection
        if route_class is RetainedChainProjection:
            from . import retained_projection_codegen as retained
            if derivative is None:
                raise ValueError("retained-chain request contract requires the retained derivative")
            expected = retained.expected_type(spec, derivative)
            bindings = retained.bindings(spec, candidate, derivative)
            scope = declarations.retained_projection_codegen_scope(spec, route)
        elif route_class is DAGBlockProjection:
            from . import dag_projection_codegen as dag
            if derivative is None:
                raise ValueError("DAG request contract requires the retained derivative")
            expected = dag.expected_type(spec, derivative)
            bindings = dag.bindings(spec, candidate, derivative)
            scope = declarations.dag_projection_codegen_scope(spec, route)
        else:
            return None
    return OrdinaryContract(expected, tuple(bindings), (), route.name,
                            candidate_hash(candidate), scope)
