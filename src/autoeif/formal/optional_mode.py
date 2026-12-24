"""The target-derivative classification (`functional_derivative_lean`) of every proof route.

The classification is published data about what Lean established, not a
test fixture; it lives here and the test suite imports it, so the assertion and
the thing it asserts about are not in the same file.

The invariant: **adding a route without classifying it
fails.** It is enforced twice, and neither enforcement is editable from the
test file:

* `require_all_classified` raises `UnclassifiedRouteError` naming every route
  that has no entry;
* this module calls it on `routes.ALL_ROUTES` at import time, so a route added
  without an entry breaks the import rather than defaulting to anything.

What the values mean lives in `docs/trust-model.md` and in the rationale
comments below, which record why each entry has its value.
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Mapping, Tuple, Type

from . import functional_codegen as _functional_codegen
from . import routes as R
from . import selected_certificate_codegen as _selected_certificate_codegen
from . import span_codegen as _span_codegen

__all__ = [
    "DELEGATES_SCOPE_TO",
    "STRONGEST_OPTIONAL_MODE",
    "UnclassifiedRouteError",
    "unclassified_routes",
    "require_all_classified",
]


#: Routes whose scope is built in a separate codegen module rather than in the
#: route class body. Scanning only the class would miss the declaration and
#: report a route as unclassifiable when it is simply factored.
DELEGATES_SCOPE_TO: Dict[type, Tuple[object, ...]] = {
    # The span route builds its certificate in `span_codegen`, which in turn
    # inherits the hosted functional block's target-derivative value, so both
    # modules have to be in scope for a source-level pin to see it.
    R.ProjectedSpannedTangent: (_span_codegen, _functional_codegen),
    R.RepresenterFullTangent: (_functional_codegen,),
    # This subclass uses the inherited generator for its statement and all
    # external bindings, while omitting the Ψ theorem.
    R.ExpressionRepresenterFullTangent: (
        R.RepresenterFullTangent._generate_representer,
    ),
    # The core selected route's artifact metadata (statement binding and the
    # NONE target-derivative value) is built by this one function, never by the
    # target-derivative route's branch in the same module.
    R.SelectedCompositionCore: (_selected_certificate_codegen._selected_core_artifact,),
}

#: The strongest `functional_derivative_lean` each route's sources may declare.
#:
#: This is the target-derivative row of `docs/trust-model.md`: whether Lean
#: also proved that the compiled derivative is the declared Ψ's. It is
#: never required and never blocks the core decision; it is pinned here because
#: `PROVED_DECLARED_MODEL` is the one state that licenses
#: the words "Lean verified the derivation from the input estimand", so a route
#: acquiring it silently would acquire that sentence silently.
#:
#: `RepresenterFullTangent` reaches
#: `PROVED_NAMED_PATH_CLASS` via the functional block it hosts (bounded affine
#: paths, one family rather than every model-valid path); its own class body
#: declares `NONE` for the families that have no block.
#:
#: `FixedReferenceSelectedMean` is classified `NONE`. The route's certificate
#: (the hypotheses `routes.FIXED_REFERENCE_HYPOTHESIS_KEYS`) establishes that the candidate is the EIF relative to the representer of the
#: COMPILED derivative on the full tangent space `T = L²₀(P)`, from seven
#: hypotheses about the law and the model alone — centring, L², representation
#: and tangent membership are conclusions of it, not premises. It establishes
#: nothing about Ψ → DΨ: Ψ is never defined in Lean for this family, the route
#: says so in its own `functional_derivative_lean="NONE"` (`docs/trust-model.md`). The
#: domination of the fixed reference measure by the covariate law (`G_0 ≪ P_X`)
#: stays a hypothesis inside the certificate. Its external witnesses are the
#: candidate hash, the `referenceMeasure` string and the density-table hash —
#: the latter two because the continuous- and discrete-covariate instances
#: share a candidate hash and their certificates differ only there.
STRONGEST_OPTIONAL_MODE: Dict[type, str] = {
    R.ConstantFunctionalFullTangent: "PROVED_DECLARED_MODEL",
    R.RepresenterFullTangent: "PROVED_NAMED_PATH_CLASS",
    # Expression certificates are relative to the separately retained compiler
    # derivative; no Lean proof of the target's derivative is claimed.
    R.ExpressionRepresenterFullTangent: "NONE",
    R.ProjectedSpannedTangent: "PROVED_NAMED_PATH_CLASS",
    R.MARMeanLibraryAdapter: "NONE",
    R.NuisanceRepresenterFullTangent: "NONE",
    R.RepresenterSpannedTangent: "NONE",
    R.ContrastOfArms: "NONE",
    # The core selected-composition certificate omits every source-path theorem
    # (the target-derivative route carries it); psiFun is an internal
    # centering name and is not part of its statement.
    R.SelectedCompositionCore: "NONE",
    R.FixedReferenceSelectedMean: "NONE",
    # Ψ is not defined in Lean for the optimal-rule value; the route is
    # relative to the compiled derivative, like the fixed-reference mean.
    R.OptimalRuleValueStrict: "NONE",
    # Ψ is not defined in Lean for the incremental propensity mean.
    R.IncrementalPropensityMean: "NONE",
    R.IncrementalPropensityLongitudinalRoute: "NONE",
    R.ModifiedTreatmentPolicyLongitudinalRoute: "NONE",
    R.StochasticMediationTiltRoute: "NONE",
    R.TransportedMediationRoute: "NONE",
    # the prelude takes the kernel as given; Ψ is not defined in Lean.
    R.ModifiedTreatmentPolicyMeanRoute: "NONE",
    # the prelude takes the compiled representer as given; the translated
    # target is defined in Lean, but its derivative is not formalised.
    R.ShiftedPolicyMeanRoute: "NONE",
    # the prelude takes the compiled representer as given; ψ, T_L and T_A are
    # defined in Lean, but the derivative of ψ (with ϖ moving along the path) is not
    # formalised.
    R.StochasticDoseResponseRoute: "NONE",
    # the score functional and the Jacobian are defined and differentiated in
    # Lean, but the root functional's derivative (the implicit-function step) is
    # not formalised, so this route yields no target-derivative certificate.
    R.CoxScoreRootRoute: "NONE",
    # the derivative of θ is the θ-coordinate SPECIFIED on the generators of the
    # model's tangent space (existence and uniqueness proved); θ is not defined as a
    # functional of P in Lean and its pathwise derivative is not formalised.
    R.CoxScoreOperatorRoute: "NONE",
    # the prelude takes the compiled representer as given; the policy value is
    # defined in Lean (`target`), but its derivative is not formalised.
    R.PolicyValueRoute: "NONE",
    # the prelude takes the compiled representer as given (rendered from the
    # derivation's derivative node); ρ is defined in Lean (`rho`), its derivative not.
    R.DiscountedPolicyValueRoute: "NONE",
    # Both scalar estimating-equation routes certify relative to the
    # compiled derivative -L/A; neither defines the root functional in Lean nor
    # proves the implicit-function step, so they yield no target-derivative certificate.
    R.ScalarEstimatingEquationThreshold: "NONE",
    R.ScalarEstimatingEquationSmooth: "NONE",
}


class UnclassifiedRouteError(RuntimeError):
    """A proof route has no entry in `STRONGEST_OPTIONAL_MODE`.

    Raised rather than defaulted, because every default here is a claim: the
    weakest value would silently exempt the route from the source-level pins,
    and the strongest would license wording nobody checked.
    """


def unclassified_routes(
    routes: Iterable[object] | None = None,
    table: Mapping[type, str] | None = None,
) -> List[Type[object]]:
    """Route classes in ``routes`` with no entry in ``table``, in order.

    ``routes`` defaults to the registered `routes.ALL_ROUTES`; ``table`` to
    `STRONGEST_OPTIONAL_MODE`. Both are parameters so the negative control can
    hand in a synthetic route without touching the real registry.
    """
    if routes is None:
        routes = R.ALL_ROUTES
    if table is None:
        table = STRONGEST_OPTIONAL_MODE
    missing: List[Type[object]] = []
    for route in routes:
        cls = type(route) if not isinstance(route, type) else route
        if cls not in table and cls not in missing:
            missing.append(cls)
    return missing


def require_all_classified(
    routes: Iterable[object] | None = None,
    table: Mapping[type, str] | None = None,
) -> None:
    """Raise `UnclassifiedRouteError` naming every unclassified route.

    The message names every route that has no entry.
    """
    missing = unclassified_routes(routes, table)
    if not missing:
        return
    named = ", ".join(
        f"{cls.__name__} (name={getattr(cls, 'name', '?')!r})" for cls in missing
    )
    raise UnclassifiedRouteError(
        f"unclassified route(s): {named}. Every route must appear in "
        f"`autoeif.formal.optional_mode.STRONGEST_OPTIONAL_MODE` with the "
        f"strongest `functional_derivative_lean` its sources may declare, and "
        f"with the rationale for that value written beside it. Pick `NONE` "
        f"only when the route's Lean does not prove the target's derivative, "
        f"and write the reason beside the entry."
    )


# Enforced at import, not only under pytest: a route added without a
# classification must fail somewhere that is not the file doing the checking.
require_all_classified()
