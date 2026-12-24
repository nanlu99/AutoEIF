"""autoeif: automatic Efficient Influence Function derivation."""
import sympy as sp

from . import density_binding as _density_binding
from . import provenance as _provenance
from ._pipeline import engine as _engine_mod
from ._pipeline.compiler import check_closed_target as _check_closed_target
from ._pipeline.compiler import lower as _lower
from ._pipeline.engine import gateaux_diff as _diff
from ._pipeline.refolder import (
    SimplificationWarning,
)
from ._pipeline.refolder import name_expectation_atoms as _name_expectation_atoms
from ._pipeline.refolder import (
    refold as _refold,
)
from ._pipeline.refolder import (
    warn_on_residual_density_integrals as _warn_residual_integrals,
)
from ._pipeline.sifter import sift as _sift
from ._printing_guard import (
    undefined_function_numbers_are_not_complex as _undefined_function_numbers_are_not_complex,
)
from .dsl import (
    RV,
    Conditioning,
    CountingProcessRV,
    Density,
    E,
    EfficientScoreEstimand,
    Estimand,
    Fixed,
    ImplicitEstimand,
    IncrementalPropensityShift,
    Nuisance,
    Prob,
)
from .dsl import Conditioning as _DSLConditioning
from .dsl import Expectation as _DSLExpectation
from .dsl_report import DSLModelDeclaration, DSLReport, DSLReproduction, DSLVariable, derive_report
from .fixed_point import DiscountedValueEstimand, FixedPointError
from .identities import ModelIdentity
from .identities import apply_identities as _apply_identities
from .identities.expectation_recognition import linearity as _linearity
from .identities.expectation_recognition import recognise_expectations as _recognise_expectations
from .identities.expectation_recognition import (
    recognise_expectations_peeling as _recognise_expectations_peeling,
)
from .implicit import derive_implicit as _derive_implicit
from .models import Model
from .path_admissibility import PathAdmissibilityError
from .result import EIFResult
from .symbols import Expectation, SymmetricFunction, all_nuisance_atoms, is_symmetric_function
from .tangent import (
    AdditiveTangent,
    ConditionalMomentTangent,
    CoxScoreOperator,
    IntersectionTangent,
    NonparametricConditionalTangent,
    ScoreOperator,
    StationaryDistributionOperator,
    SymmetricLocationTangent,
    TangentSpace,
    _derive_efficient_score,
    cond_expectation,
    ordinary_score,
)
from .tangent._score_operator_driver import _derive_via_score_operator
from .tangent._stationary_distribution_driver import _derive_via_stationary_operator


def _collect_nuisances_from(node, seen_names: set, out: list) -> None:
    """Walk a DSL/SymPy expression and append every referenced Nuisance.

    Walks both:
      - DSL containers (Expectation, Conditioning) which may carry a
        Nuisance as their ``target`` or inside ``given`` / ``over``.
      - SymPy expressions, scanning for call sites of any registered
        Nuisance atom Function class.

    ``seen_names`` deduplicates by Nuisance ``name`` so an explicit user
    list takes precedence over the auto-discovered set.
    """
    if isinstance(node, Nuisance):
        if node.name not in seen_names:
            seen_names.add(node.name)
            out.append(node)
        # Also walk node.expr in case the nuisance references other
        # nuisances inside its own expression.
        _collect_nuisances_from(node.expr, seen_names, out)
        return
    if isinstance(node, _DSLExpectation):
        _collect_nuisances_from(node.target, seen_names, out)
        for c in node.given:
            _collect_nuisances_from(c, seen_names, out)
        for v in node.over:
            _collect_nuisances_from(v, seen_names, out)
        return
    if isinstance(node, _DSLConditioning):
        _collect_nuisances_from(node.target, seen_names, out)
        for c in node.conditions:
            _collect_nuisances_from(c, seen_names, out)
        return
    if isinstance(node, sp.Basic):
        registry = all_nuisance_atoms()
        if not registry:
            return
        for sub in sp.preorder_traversal(node):
            if isinstance(sub, sp.Function) and type(sub) in registry:
                nuis = registry[type(sub)]
                if nuis.name not in seen_names:
                    seen_names.add(nuis.name)
                    out.append(nuis)
                    # Transitive: a nuisance mentioned only inside another's
                    # body (a stage regression that calls the next stage's) is
                    # as much a nuisance of this derivation as the one the
                    # target names, and the refolder needs it to name the
                    # output.
                    _collect_nuisances_from(nuis.expr, seen_names, out)


def _derive_impl(estimand, nuisances=None, identities=None, *, refold=True) -> EIFResult:
    """Derive the Efficient Influence Function for ``estimand``.

    Pipeline:
      - explicit Estimand: lower → gateaux_diff → sift → refold →
        unified identity loop (user identities + auto-recognise as a
        single fix-point) → EIFResult
      - ImplicitEstimand:  IFT path via ``implicit.derive_implicit`` →
        unified identity loop → EIFResult
      - EfficientScoreEstimand: tangent-space projection
        via ``tangent._derive_efficient_score`` → unified identity loop
        → EIFResult

    Parameters
    ----------
    estimand : Estimand or ImplicitEstimand or EfficientScoreEstimand
    nuisances : list[Nuisance], optional
        Names attached to user-supplied nuisance functions, used by the
        refolder for cosmetic substitution.
    identities : list[ModelIdentity], optional
        User-supplied model identities (Bartlett, Neyman orthogonality,
        Doob-Meyer, etc.) applied during canonical compaction. Their
        ``assumptions`` lists accumulate into ``EIFResult.assumptions``
        for audit. See :mod:`autoeif.identities`.
    """
    nuis = list(nuisances or [])
    # Single-declaration mode: walk the estimand expression for any
    # Nuisance objects (DSL targets) or registered Nuisance atom call sites
    # and append them to the nuisances list. Explicit user entries take
    # precedence: dedup is by ``name``.
    seen_names = {n.name for n in nuis}
    estimand_expr = getattr(estimand, "expr", None)
    if estimand_expr is None:
        estimand_expr = getattr(estimand, "equation", None)
    if estimand_expr is not None:
        _collect_nuisances_from(estimand_expr, seen_names, nuis)
    idents = list(identities or [])
    if not refold and (isinstance(estimand, (DiscountedValueEstimand,
                                           EfficientScoreEstimand)) or idents):
        raise NotImplementedError(
            "raw no-refold derivation requires an explicit or scalar implicit estimand "
            "without post-derivation identities")
    # The auto-recogniser is skipped on a raw (refold=False) derivation; the
    # fixed-point, stationary-operator and score-operator routes below also
    # skip it, because their output is already in closed form (running the
    # density-bearing recogniser would re-distribute its Stieltjes integrals).
    # User identities still apply.
    skip_auto_recognise = not refold
    implicit_notes: list = []
    derivative = None
    lowered = None
    fixed_point = None
    if isinstance(estimand, ImplicitEstimand):
        raw = (_derive_implicit(estimand, nuisances=nuis, notes=implicit_notes) if refold else
               _derive_implicit(estimand, nuisances=nuis, notes=implicit_notes, refold_result=False))
    elif isinstance(estimand, DiscountedValueEstimand):
        # the discounted policy value through its Bellman fixed point -- the
        # implicit-function and adjoint rules, then the ordinary engine, sifter and
        # recogniser on the Bellman operator (autoeif.fixed_point). The pass already
        # ran the recogniser on the derivative and returns the rewritten candidate.
        from .fixed_point import derive_discounted_value

        fixed_point = derive_discounted_value(estimand, nuisances=nuis)
        raw = fixed_point.candidate
        derivative = fixed_point.derivative
        lowered = fixed_point.lowered
        implicit_notes.extend(fixed_point.notes)
        skip_auto_recognise = True
    elif isinstance(estimand, EfficientScoreEstimand):
        # If a ScoreOperator is supplied, use the closed-form
        # ℓ̃ = ℓ − B(B*B)⁻¹B*ℓ derivation. The MDP stationary-distribution
        # operator uses the analogous IFT-driven closed-form derivation.
        # Otherwise use the TangentSpace-only projection driver.
        if getattr(estimand, "nuisance_stationary_operator", None) is not None:
            raw = _derive_via_stationary_operator(estimand, nuisances=nuis)
            skip_auto_recognise = True
        elif getattr(estimand, "nuisance_score_operator", None) is not None:
            raw = _derive_via_score_operator(estimand, nuisances=nuis)
            skip_auto_recognise = True
        else:
            raw = _derive_efficient_score(estimand, nuisances=nuis)
    else:
        lowered = _lower(estimand.expr)
        # A target with a coordinate that is neither integrated nor conditioned
        # on is not a functional of P; refuse it instead of differentiating it.
        _check_closed_target(lowered)
        # The point-mass path must stay inside the model. Where the target
        # integrates a power >= 2 of a continuous density at one point, the
        # contaminated value diverges and there is no derivative to compute;
        # refuse with the typed obstruction instead of sifting the deltas.
        from .path_admissibility import PathAdmissibilityError, point_mass_obstruction

        obstruction = point_mass_obstruction(lowered, target=str(estimand.expr))
        if obstruction is not None:
            raise PathAdmissibilityError(obstruction)
        derivative = _sift(_diff(lowered))
        raw = _refold(derivative, nuis) if refold else derivative
    # Unified canonicalisation loop: the expectation-recogniser pass is the
    # always-on auto-identity ``∫g·f → Expectation(g,…)`` and joins the user
    # identities in a single fix-point iteration, so patterns that need
    # identities-first-then-recognise (or vice versa) are both reached.
    if skip_auto_recognise:
        ident_chain = idents
    else:
        auto_recognise = ModelIdentity.custom(
            fn=_recognise_expectations,
            description="auto-recognise ∫g·f as Expectation atoms",
        )
        # Order matters: user identities run BEFORE auto-recognise per outer
        # iteration, so identities that target raw Integrals (e.g.
        # ``expectation_equals``, ``zero_in_expectation``,
        # ``linear_combination_zero``) fire on the un-recognised tree first. Identities that target Expectation atoms
        # (e.g. the Cox S^(k) renames) fire on the next outer iteration,
        # after auto-recognise has lifted the matching Integrals into
        # Expectation nodes. ``apply_identities`` iterates to a fixed point
        # (max 10 iterations).
        ident_chain = idents + [auto_recognise]
    # The model the estimand declares: model-scoped identities
    # are refused elsewhere, and projection-reserved heads may not be introduced.
    declared_model = str(getattr(estimand, "statistical_model", "") or "")
    with _linearity(isinstance(estimand, ImplicitEstimand)):
        raw = _apply_identities(raw, ident_chain, statistical_model=declared_model)
    if not skip_auto_recognise:
        # Second fixed point, now allowing the recogniser to take a product
        # measure one coordinate at a time. Kept separate so that every user
        # identity has had its chance at the whole integral first; what
        # reaches this stage is what nobody could name.
        peel = ModelIdentity.custom(
            fn=_recognise_expectations_peeling,
            description="auto-recognise with product-measure peeling",
        )
        with _linearity(isinstance(estimand, ImplicitEstimand)):
            raw = _apply_identities(raw, idents + [peel],
                                    statistical_model=declared_model)
        if isinstance(estimand, ImplicitEstimand):
            # Structured atoms in the user's own vocabulary: an atom that IS a
            # declared regression at some levels is written as that regression.
            # Scoped to the implicit route with the linearity pass, for the
            # same normal-form reason: a renamed atom is a different IR node.
            raw = _name_expectation_atoms(raw, nuis)
    # Diagnostic: emit ``SimplificationWarning`` if density-bearing
    # full-joint integrals survived all refolding + identity passes.
    # These are residuals the passes could not compact; the expression is
    # unchanged in value, and a ``ModelIdentity`` may compact it.
    if refold:
        _warn_residual_integrals(raw)
    assumptions = tuple(a for ident in idents for a in ident.assumptions)
    assumptions = assumptions + tuple(n for n in implicit_notes if n not in assumptions)
    # Does the returned expression actually live in L2(P)? A Dirac delta in a
    # continuous coordinate that survives to here makes it a distribution, not
    # an influence function. The report travels on the result and its
    # qualification is appended to the assumptions, so no public path hands
    # back the formula without it. See ``autoeif.regularity``.
    from . import regularity as _regularity

    reg = _regularity.analyse(raw)
    if reg.qualification and f"[unverified] {reg.qualification}" not in assumptions:
        assumptions = assumptions + (f"[unverified] {reg.qualification}",)
    for _ob in reg.obligations:
        entry = f"[unverified] {_ob}"
        if entry not in assumptions:
            assumptions = assumptions + (entry,)
    result = EIFResult(raw=raw, estimand=estimand, nuisances=nuis,
                       assumptions=assumptions, regularity=reg,
                       derivative=derivative, lowered=lowered)
    if fixed_point is not None:
        result.fixed_point_bindings = dict(fixed_point.bindings)
        result.compiled_derivative = fixed_point.compiled_derivative
    return result


def derive(estimand, nuisances=None, identities=None, *, mode=None,
           path="point_mass", model=None, refold=True, capture_raw_context=False) -> EIFResult:
    """Derive the EIF for ``estimand``; see :func:`_derive_impl` for the pipeline.

    ``mode`` selects the provenance contract for this derivation --
    ``"permissive"`` (default: an undeclared opaque head is treated as fixed
    and the assumption is recorded), ``"strict"``, ``"audit"`` or
    ``"formal"`` (refused). See :mod:`autoeif.provenance`.

    ``refold=False`` retains the sifted derivative and attaches
    ``result.raw_context`` for scoped raw IR conversion. Nuisance refolding and
    expectation recognition are disabled; provenance, path admissibility,
    regularity and model checks remain. Encoding grants no verification status.

    ``capture_raw_context=True`` also retains definition-backed raw semantics
    when refolding is enabled, for numerical encoding of partially refolded
    output. It does not change the default derivation or its hashes.

    This wrapper scopes the density-binding table to one derivation. The
    identity and refolder passes record what every generated density head
    (``f_X``, ``f_A_Z_W``, ...) MEANS while the integral that defines it is
    still in hand; a table that merely accumulated across derivations would let
    one derivation's aliases authorise another's atoms. ``with`` rather than
    manual enter/exit: a derivation that raises must not leave a half-filled
    table behind for the next one to pick up.

    ``model`` (optional): a :class:`autoeif.dsl_report.DSLModelDeclaration`.
    When given, the TARGET is first ADJUDICATED in that model before any
    candidate exists (:func:`autoeif.adjudication.adjudicate_dsl`): with a declared ``full_data`` model, a replayed identification witness
    raises :class:`autoeif.adjudication.AdjudicatedRefusal` (a subclass of
    :class:`autoeif.nonregular_target.NonregularTargetError`), a witness that
    does not replay raises :class:`autoeif.adjudication.AdjudicationReplayFailed`,
    and the record travels as ``result.adjudication``. Every derivation also
    records its quotient denominators and positivity conditions as
    ``result.open_condition_records`` (reporting only; nothing else changes). Then the
    TARGET is assessed in that model
    (:func:`autoeif.nonregular_target.assess`): a point-evaluation target
    shown not to be pathwise differentiable there raises
    :class:`autoeif.nonregular_target.NonregularTargetError` before anything
    is differentiated; a withheld assessment is attached as
    ``result.nonregularity_statement``. Without ``model`` nothing changes.

    ``path`` selects the one-dimensional submodels differentiated along.
    ``"point_mass"`` (default) is the contamination ``(1-t)F + t*delta``; it
    raises :class:`autoeif.path_admissibility.PathAdmissibilityError` when that
    path leaves the model (the target integrates a power >= 2 of a continuous
    density at one point, as in ``E(Density(Z))``). ``"dominated"`` uses
    ``f(1 + t s)`` and supports integral functionals of one continuous
    coordinate's density.

    ``"auto"`` is an opt-in, bounded semantic dispatcher. It requires a
    structured model, distinguishes measure extension from point-mass
    derivative transfer, and retains open analytic obligations. It does not
    change this function's default or grant a verification status.
    """
    # A trajectory estimand (autoeif.mdp) carries its coordinate record: the
    # derivation reads the joint density positionally against the registry, so the
    # contract is checked here, when the derivation runs.
    check_coordinates = getattr(estimand, "check_coordinates", None)
    if callable(check_coordinates):
        check_coordinates()
    from .adjudication import attach_open_conditions as _attach_open_conditions

    adjudication = None
    if model is not None:
        # Adjudication: decide what the declared model entitles the run to do
        # BEFORE any candidate exists. A model without full_data has no
        # candidate-route limitation.
        from .adjudication import (
            adjudicate_dsl,
            candidate_route_limitation,
            raise_for_stopping_verdict,
        )

        adjudication = adjudicate_dsl(estimand, model)
        raise_for_stopping_verdict(adjudication)
        limitation = candidate_route_limitation(adjudication, getattr(model, "full_data", None))
        if limitation:
            raise NotImplementedError(limitation)
    if path == "auto":
        from .path_semantics import AutomaticPathUnsupported
        from .path_semantics import assess as assess_path

        assessment = assess_path(estimand, model=model)
        if assessment.selected_path is None:
            raise AutomaticPathUnsupported(assessment)
        result = derive(estimand, nuisances=nuisances, identities=identities,
                        mode=mode, path=assessment.selected_path, model=model,
                        refold=refold, capture_raw_context=capture_raw_context)
        result.path_assessment = assessment
        additional = tuple(_engine_mod.DerivationCondition(
            origin="automatic_path_semantics", kind=_engine_mod.OPEN_CONDITION,
            statement=statement, target="source-to-model derivative transfer")
            for statement in assessment.obligations)
        result.conditions = tuple(result.conditions) + additional
        result.assumptions = tuple(result.assumptions) + tuple(c.tagged() for c in additional)
        return result
    nonregular = None
    if model is not None:
        from .nonregular_target import NonregularTargetError, assess

        nonregular = assess(estimand, model=model)
        if nonregular is not None and nonregular.established:
            raise NonregularTargetError(nonregular)
    if path == "dominated":
        if not refold or capture_raw_context:
            raise NotImplementedError("raw no-refold mode does not cover dominated-path derivation")
        # Differentiate along dominated density paths f(1 + t s) instead of
        # point-mass contamination; supported for integral functionals of one
        # continuous coordinate's density. See ``autoeif.smooth_path``.
        from .smooth_path import derive_dominated

        return _attach_open_conditions(
            _note_restricted_model(derive_dominated(estimand), model), adjudication)
    if path != "point_mass":
        raise ValueError(f"path must be 'point_mass', 'dominated' or 'auto', not {path!r}")

    key = _derivation_key(estimand)
    with _provenance.mode(mode or _provenance.current_mode()):
        with _density_binding.binding_scope() as bindings:
            with _provenance.assumption_scope() as exogeneity:
                # The differentiator's obligations (a Max/Min attained by a
                # unique branch a.s.) are scoped to this derivation and
                # memoised by the functional, so a CACHED derivative still
                # carries its own conditions. Losing a caveat is worse than
                # losing a result.
                with _engine_mod.obligation_scope() as scope:
                    if refold and not capture_raw_context:
                        result = _derive_impl(estimand, nuisances=nuisances, identities=identities)
                    else:
                        with _density_binding.raw_binding_scope():
                            result = _derive_impl(estimand, nuisances=nuisances,
                                                  identities=identities, refold=refold)
                            result.raw_context = _density_binding.raw_context()
                            if capture_raw_context:
                                result.raw_context = _density_binding.capture_raw_definitions(
                                    result.raw_context, nuisances=result.nuisances,
                                    density_bindings=bindings, expressions=(result.raw,))
                    collected = tuple(scope)
            result.density_bindings = dict(bindings)
    # A builder that DECLARES a restricted model on its estimand (the Markov model M2
    # of the MDP add-on) gets the efficient influence function OF THAT MODEL: the
    # projection of the derived one onto the model's tangent space, applied once,
    # after the identity loop, with its obligations recorded on the result. A
    # projection is never an identity (autoeif.identities.equality).
    _project = getattr(estimand, "project_onto_model", None)
    if callable(_project):
        result = _project(result)
    if collected:
        _engine_mod.remember_obligations(key, collected)
    else:
        collected = _engine_mod.recall_obligations(key)
    typed: list = list(collected)

    # What did this estimand actually depend on? Answered from the lowered
    # form, where nuisance atoms are unfolded and densities are explicit.
    expr = getattr(estimand, "expr", None)
    if expr is None:
        expr = getattr(estimand, "equation", None)
    if expr is not None:
        try:
            lowered = _lower(expr)
        except Exception:
            lowered = None
        if lowered is not None:
            # Record the lowering that was differentiated where there is one;
            # the implicit and efficient-score routes have no such object, and
            # their record names this provenance lowering instead.
            if result.lowered is None:
                result.lowered = lowered
            result.provenance = _provenance.analyse(lowered)
            weights = _fixed_measure_weights(lowered)
            if weights is not None:
                gap = _provenance.describe_fixed_measure_gap(weights.keys())
                if gap not in result.assumptions:
                    result.assumptions = tuple(result.assumptions) + (gap,)
                subjects = list(weights.items()) or [("Lebesgue", None)]
                for name, atom in subjects:
                    typed.append(_engine_mod.DerivationCondition(
                        origin="fixed_measure_provenance",
                        kind=_engine_mod.JUSTIFICATION_GAP,
                        statement=gap[len("[unverified] "):],
                        target=name,
                        target_expression=atom))

    for cond in collected:
        entry = cond.tagged()
        if entry not in result.assumptions:
            result.assumptions = tuple(result.assumptions) + (entry,)
    for note in exogeneity:
        if note not in result.assumptions:
            result.assumptions = tuple(result.assumptions) + (note,)
    # A builder's own statements about what it built (e.g. a known defect of the
    # construction, `autoeif.mdp` at three or more stages) travel on the estimand
    # object, so no public path returns the derivative without them.
    for note in getattr(estimand, "caveats", ()) or ():
        if note not in result.assumptions:
            result.assumptions = tuple(result.assumptions) + (note,)
    result.conditions = tuple(typed) + tuple(getattr(result, "conditions", ()) or ())
    # A SEPARATE AXIS (autoeif.exceptional_law): what the DSL's unrestricted
    # model entitles a report to say about the TARGET of a recognised selector
    # shape. Read off the estimand and its lowering, never off ``result.raw``;
    # it leaves ``eif_claim`` and ``assumptions`` alone.
    from .exceptional_law import assess as _assess_exceptional_law

    result.target_obstruction = _assess_exceptional_law(estimand)
    if model is not None:
        result.nonregularity_statement = nonregular
    result = _note_restricted_model(result, model)
    return _attach_open_conditions(result, adjudication)


def _note_restricted_model(result, model):
    """Record that a declared RESTRICTED tangent space was NOT applied.

    ``derive`` returns the nonparametric influence function; it never projects
    onto a declared restricted tangent space. Without this record, ``eif_claim``
    would read ``NO_OBSTRUCTION_FOUND`` for a candidate that differs from the
    restricted model's EIF (E[AW] under W independent of A: off by 1/2 at a product law).
    An open condition makes ``eif_claim`` ``CONDITIONAL_ON_UNDISCHARGED_ASSUMPTIONS``
    and travels with every rendering. The typed ``run`` path projects instead.
    """
    if model is None or getattr(model, "tangent", None) != "restricted":
        return result
    cond = _engine_mod.DerivationCondition(
        origin="declared_restricted_tangent_not_applied",
        kind=_engine_mod.OPEN_CONDITION,
        statement=("the model is declared tangent=\"restricted\" but this route "
                   "does not project onto the restricted tangent space: the "
                   "returned expression is the nonparametric influence function, "
                   "which is generally NOT the efficient influence function of "
                   "the declared model; the restricted-model EIF is not established"),
        target="declared restricted tangent space")
    if cond.statement in {c.statement for c in result.conditions}:
        return result
    result.conditions = tuple(result.conditions) + (cond,)
    result.assumptions = tuple(result.assumptions) + (cond.tagged(),)
    return result


def _derivation_key(estimand) -> str:
    """A stable identity for "this functional", used to bind its obligations.

    Structural, via ``srepr`` of the lowered expression where one exists, so two
    derivations of the same target share their conditions and two different
    targets never do. Falls back to the object's repr for the implicit/score
    routes, which expose no single expression.
    """
    expr = getattr(estimand, "expr", None)
    if expr is None:
        expr = getattr(estimand, "equation", None)
    if expr is None:
        return f"{type(estimand).__name__}:{id(estimand)}"
    try:
        lowered = _lower(expr)
        # Printer fast path only: the key text is unchanged.
        with _undefined_function_numbers_are_not_complex():
            return sp.srepr(lowered)
    except Exception:
        return f"{type(estimand).__name__}:{repr(expr)[:400]}"


def _fixed_measure_weights(lowered):
    """Fixed weights of any fixed-measure integral in ``lowered``.

    Returns ``None`` when the estimand contains no such integral, and otherwise
    a (possibly empty) mapping ``name -> applied fixed object`` -- empty meaning
    the measure is Lebesgue itself rather than a declared object. The applied
    object is the structural subject of the condition the derivation records:
    a grader compares it as data, never its display text.
    """
    from .symbols import is_continuous

    def _continuous(sym):
        try:
            return is_continuous(sym)
        except Exception:
            return False

    hits = _provenance.fixed_measure_integrals(lowered, _continuous)
    if not hits:
        return None
    weights: dict = {}
    for node in hits:
        for atom in sp.preorder_traversal(node.function):
            if not isinstance(atom, sp.Function) or not atom.args:
                continue
            for name in _provenance._head_source(atom.func).fixed_names:
                weights.setdefault(name, atom)
    return weights

def model() -> Model:
    """Return a fresh :class:`Model` context manager.

    Use as a ``with``-block to scope RV declarations so multiple estimands
    in one script don't share registry state::

        with autoeif.model() as m:
            Y = m.RV("Y"); A = m.RV("A", continuous=False); Z = m.RV("Z")
            psi = Estimand(...)
            res = derive(psi)

        with autoeif.model() as m2:    # entirely fresh — no leak from above
            ...

    The module-level ``RV(...)`` constructor also works; inside a ``with``
    block it registers into the scoped registry just like ``m.RV(...)``.
    """
    return Model()


from ._cache import session
from ._version import __version__
from .inference import (
    bootstrap_ci,
    confidence_interval,
    cross_fit,
    point_estimate,
)
from .mdp import (
    MDPModel,
    compact_dr_ope_eif,
    compact_dr_ope_eif_symbolic,
    cumulative_is_weight,
    mdp_dr_ope_model,
    td_residual,
)
from .mdp._identities import mdp_dr_ope_identities, mdp_dr_ope_textbook_form
from .mdp.average_reward import AverageRewardModel, average_reward_dr_ope_model
from .mdp.infinite_horizon import InfiniteHorizonModel, infinite_horizon_dr_ope_model
from .sequential import SequentialModel, SequentialOrderError, Stage, sequential_intervention_model
from .tangent.operators import MDPStationaryOperator

__all__ = [
    "__version__",
    "RV",
    "E",
    "Prob",
    "Conditioning",
    "CountingProcessRV",
    "Density",
    "Fixed",
    "IncrementalPropensityShift",
    "Nuisance",
    "Estimand",
    "ImplicitEstimand",
    "EfficientScoreEstimand",
    "DiscountedValueEstimand",
    "FixedPointError",
    "Expectation",
    "Model",
    "model",
    "ModelIdentity",
    "SimplificationWarning",
    "EIFResult",
    "provenance",
    "Stage",
    "SequentialModel",
    "SequentialOrderError",
    "sequential_intervention_model",
    "DSLVariable",
    "DSLModelDeclaration",
    "DSLReproduction",
    "DSLReport",
    "derive_report",
    "TangentSpace",
    "NonparametricConditionalTangent",
    "SymmetricLocationTangent",
    "ConditionalMomentTangent",
    "AdditiveTangent",
    "IntersectionTangent",
    "ScoreOperator",
    "CoxScoreOperator",
    "SymmetricFunction",
    "is_symmetric_function",
    "ordinary_score",
    "cond_expectation",
    "derive",
    "PathAdmissibilityError",
    "cross_fit",
    "point_estimate",
    "confidence_interval",
    "bootstrap_ci",
    "session",
    "MDPModel",
    "mdp_dr_ope_model",
    "mdp_dr_ope_identities",
    "mdp_dr_ope_textbook_form",
    "compact_dr_ope_eif",
    "compact_dr_ope_eif_symbolic",
    "cumulative_is_weight",
    "td_residual",
    "InfiniteHorizonModel",
    "infinite_horizon_dr_ope_model",
    "AverageRewardModel",
    "average_reward_dr_ope_model",
    "MDPStationaryOperator",
    "StationaryDistributionOperator",
]
