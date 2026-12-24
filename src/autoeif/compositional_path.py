"""Source-bound compositional calculation along bounded affine density paths.

This is an opt-in symbolic component, not a point-mass derivative-transfer
theorem or a public EIF route. It reuses the symbolic compiler's unsifted
product/quotient/integral expression, treats each validated density perturbation
as a formal slot, and supplies that slot's dominated jet from its actual typed
definition. No sifted candidate, nuisance refold, or reference EIF is an input.

This component supports scalar raw density/integral arithmetic with explicit
coordinate bindings. Continuous point-level score lifts, spatial derivatives,
ambiguous score scopes, and unnamed density semantics refuse. All analytic and
model conditions remain OPEN. In particular, ambient affine probability paths
do not establish membership in a restricted model or all-QMD differentiability.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

import sympy as sp

from ._pipeline.engine import OPEN_CONDITION, DerivationCondition
from .density_binding import JOINT, DensityBinding, RawContext
from .ir import (
    Const,
    IRNode,
    RawDensity,
    UnsupportedConstruct,
    candidate_hash,
    from_sympy,
    raw_to_json,
)
from .score_calculus._algebra import (
    MEASURE_THEORETIC,
    PURE_ALGEBRA,
    RAW_STRUCTURAL_ENCODING,
    Trace,
    raw_srepr,
)
from .score_calculus.score_action import (
    ContaminationKernel,
    NotReducible,
    ScoreAction,
    reduce_dominated_jet,
)

ORIGIN = "compositional_dominated_path"


class CompositionalPathUnsupported(ValueError):
    """The source or its captured semantics exceed this calculation's scope."""


@dataclass(frozen=True)
class DominatedCalculation:
    """Separate source, jet, representer, centering and replayable IR stages.

    Identity and rewrite records expose what was computed; they prove neither
    input-to-lowered semantics nor the derivative of the original functional.
    No transfer/certification/EIF status is assigned by this record.
    """

    source: sp.Expr
    context: RawContext
    unsifted_derivative: sp.Expr
    density_slots: tuple[ContaminationKernel, ...]
    dominated_jet: sp.Expr
    score_action: ScoreAction
    representer: sp.Expr
    representer_mean: sp.Expr
    centered_candidate: sp.Expr
    source_node: IRNode
    representer_node: IRNode
    candidate_node: IRNode
    conditions: tuple[DerivationCondition, ...]
    trace: tuple

    @property
    def centered_representer(self) -> sp.Expr:
        """Independently retained derivative stage, never read from a candidate."""
        return self.score_action.representer_at_stars - self.representer_mean

    def derivative_stages(self) -> dict:
        """Durable raw/centered identities and the source-derived centering step."""
        centered_node = from_sympy(self.centered_representer, raw_context=self.context)
        return {
            "score_action": self.score_action.to_json(),
            "raw_representer": {
                "sha256": candidate_hash(self.representer_node),
                "raw_replay": raw_to_json(self.representer_node, version="auto"),
            },
            "centering": {
                "baseline_mean_srepr": raw_srepr(self.representer_mean),
                "baseline_mean_encoding": RAW_STRUCTURAL_ENCODING,
                "rule": "r - E_P[r]; score action unchanged for E_P[s]=0",
                "obligation": "the baseline representer is integrable",
                "constructed_from_candidate": False,
            },
            "centered_derivative": {
                "sha256": candidate_hash(centered_node),
                "raw_replay": raw_to_json(centered_node, version="auto"),
            },
        }


def _definition(binding, joint_head, rvs):
    """Rebuild structured density semantics; serialized text is only compared."""
    body = joint_head(*rvs)
    limits = tuple((v, -sp.oo, sp.oo) for v in rvs if v.name in binding.integrated_out)
    return sp.Integral(body, *limits) if limits else body


def _nuisance_heads():
    from .symbols import all_nuisance_atoms

    return set(all_nuisance_atoms())


def _validate_source(source, context, *, allow_fixed=False, ir=True):
    from .symbols import JOINT_DENSITY, all_rvs, get_star, is_continuous, perturbed_atoms

    if not isinstance(source, sp.Expr) or not isinstance(context, RawContext):
        raise CompositionalPathUnsupported("source requires an expression and creation-time RawContext")
    rvs = tuple(all_rvs())
    if not rvs or tuple(name for _, name in context.observations) != tuple(v.name for v in rvs):
        raise CompositionalPathUnsupported("stale registry disagrees with the source context observation order")
    stars = {v.name: get_star(v) for v in rvs}
    if context.observations != tuple((stars[v.name], v.name) for v in rvs):
        raise CompositionalPathUnsupported("source context has mismatched observation bindings")
    coordinates = {symbol: (name, measure) for symbol, name, measure in context.coordinates}
    if len(coordinates) != len(context.coordinates):
        raise CompositionalPathUnsupported("duplicate source coordinate binding")
    modalities = {v.name: "continuous" if is_continuous(v) else "discrete" for v in rvs}
    measures = {name: "Lebesgue" if modality == "continuous" else "counting"
                for name, modality in modalities.items()}
    if any(name not in measures or measure != measures[name]
           for name, measure in coordinates.values()):
        raise CompositionalPathUnsupported("source context modality disagrees with the current registry")
    if any(coordinates.get(v) != (v.name, measures[v.name]) for v in rvs):
        raise CompositionalPathUnsupported("source context omits a registered coordinate binding")
    densities = dict(context.densities)
    if not densities or len(densities) != len(context.densities):
        raise CompositionalPathUnsupported("missing or duplicate density binding in source context")
    if any(not isinstance(binding, DensityBinding) for binding in densities.values()):
        raise CompositionalPathUnsupported("source density metadata requires typed bindings")
    joints = [(head, binding) for head, binding in context.densities if binding.role == JOINT]
    if len(joints) != 1 or joints[0][0] != JOINT_DENSITY:
        raise CompositionalPathUnsupported("source context lacks the actual unique compiler joint binding")
    joint_head, joint = joints[0]
    registry = perturbed_atoms()
    for head, binding in context.densities:
        if binding.name != head.__name__ or head not in registry:
            raise CompositionalPathUnsupported("density binding has no matching current perturbation registry head")
        if binding.perturbed is not True:
            raise CompositionalPathUnsupported("a source density alias must move with its declared current law")
        if binding.coordinates != tuple(v.name for v in rvs if v.name in binding.coordinates):
            raise CompositionalPathUnsupported("density coordinate order disagrees with its source binding")
        if binding.modality != tuple(modalities[name] for name in binding.coordinates):
            raise CompositionalPathUnsupported("density modalities disagree with source coordinate bindings")
        # The IR validator checks source/base roles, complements and
        # measures even for a captured alias not occurring in this expression.
        try:
            RawDensity(binding, joint, tuple(Const(Fraction(0)) for _ in binding.coordinates))
        except (ValueError, TypeError) as exc:
            raise CompositionalPathUnsupported(f"invalid density binding: {exc}") from exc
        definition = _definition(binding, joint_head, rvs)
        if sp.srepr(definition) != binding.definition_srepr:
            raise CompositionalPathUnsupported("density binding disagrees with its structured definition")
    if source.free_symbols:
        raise CompositionalPathUnsupported("the source must be scalar, without free conditioning coordinates")
    if source.has(sp.Derivative, sp.DiracDelta, sp.Max, sp.Min, sp.Abs):
        raise CompositionalPathUnsupported("spatial derivatives, point masses and nonsmooth selectors are unsupported")
    for integral in source.atoms(sp.Integral):
        for limit in integral.limits:
            if (len(limit) != 3 or limit[1] != -sp.oo or limit[2] != sp.oo
                    or limit[0] not in coordinates):
                raise CompositionalPathUnsupported("an integral lacks a supported full-domain coordinate binding")
    from . import provenance

    calls = []
    for call in sorted(source.atoms(sp.Function), key=sp.default_sort_key):
        binding = densities.get(call.func)
        if (binding is None and allow_fixed and provenance.is_fixed_atom(call.func)
                and call.func not in perturbed_atoms()
                and call.func not in _nuisance_heads()):
            # A DECLARED externally fixed object (e.g. a reference population's
            # density p_0). The provenance registry refuses to fix any perturbed
            # atom or registered nuisance, so it does not move with P: it is a
            # coefficient, never a density slot. Admitted only on the SymPy-only
            # legal-path entry; raw IR still refuses non-density functions.
            meta = provenance.fixed_atoms()[call.func]
            if len(call.args) != meta.arity:
                raise CompositionalPathUnsupported("fixed object call arity disagrees with its declaration")
            for argument in call.args:
                if isinstance(argument, sp.Symbol):
                    if argument not in coordinates:
                        raise CompositionalPathUnsupported(
                            "a fixed object's argument must be a bound source coordinate")
                elif not isinstance(argument, sp.Rational):
                    raise CompositionalPathUnsupported(
                        "a fixed object's argument must be a coordinate or an exact level")
            continue
        if binding is None:
            raise CompositionalPathUnsupported("a function has no captured density definition")
        if len(call.args) != len(binding.coordinates):
            raise CompositionalPathUnsupported("density call arity disagrees with its captured binding")
        for argument, name in zip(call.args, binding.coordinates):
            if isinstance(argument, sp.Symbol):
                if coordinates.get(argument) != (name, measures[name]):
                    raise CompositionalPathUnsupported("density argument is bound to the wrong coordinate or scope")
            elif not isinstance(argument, sp.Rational):
                raise CompositionalPathUnsupported("a density argument must be its own coordinate or an exact level")
        calls.append(call)
    source_node = None
    if ir:
        try:
            source_node = from_sympy(source, raw_context=context)
        except (UnsupportedConstruct, ValueError) as exc:
            raise CompositionalPathUnsupported(f"unsupported raw source binding: {exc}") from exc
    # Check actual registered leaf rules, rather than trusting a density name.
    # Do this only after all source/scope validation, before engine entry.
    for call in calls:
        binding = densities[call.func]
        expected = (-call + sp.Mul(*(sp.DiracDelta(argument - stars[name])
                                     for argument, name in zip(call.args, binding.coordinates))))
        if registry[call.func](*call.args) != expected:
            raise CompositionalPathUnsupported("registered density rule disagrees with its source-bound formal slot")
    return rvs, stars, densities, joint_head, source_node, tuple(calls)


def _dominated_action(source: sp.Expr, context: RawContext, *, allow_fixed: bool = False,
                      ir: bool = True):
    """The legal affine-density jet of ``source`` and its reduced score action."""
    from ._pipeline import engine
    from .symbols import is_continuous

    rvs, stars, densities, joint_head, source_node, calls = _validate_source(
        source, context, allow_fixed=allow_fixed, ir=ir)
    # The derivative cache is keyed by expression, not by the current
    # perturbation rules. A restored valid registry must not reuse a derivative
    # (or its obligations) computed under a different rule for the same head.
    # Invalidate only at this opt-in entry, after source/context validation.
    engine.gateaux_diff.cache_clear()  # type: ignore[attr-defined]
    score = sp.Function("s")
    trace = Trace(structural_order="none")
    with engine.obligation_scope() as inherited:
        unsifted = engine.gateaux_diff(source)
    trace.record(
        "source_to_unsifted_density_slots", PURE_ALGEBRA,
        "the symbolic compiler composes formal density slots by arithmetic and "
        "integral rules; no point-mass sifting or derivative transfer is used",
        source, unsifted)
    jet = unsifted
    slots = []
    for call in calls:
        binding = densities[call.func]
        kernel = -call + sp.Mul(*(sp.DiracDelta(argument - stars[name])
                                 for argument, name in zip(call.args, binding.coordinates)))
        slots.append(ContaminationKernel(
            head=binding.name, args=tuple(call.args), modality=binding.modality,
            frozen=tuple((name, argument) for name, argument in zip(binding.coordinates, call.args)
                         if not argument.free_symbols), kernel_srepr=sp.srepr(kernel)))
        moving = joint_head(*rvs) * score(*rvs)
        limits = tuple((v, -sp.oo, sp.oo) for v in rvs if v.name in binding.integrated_out)
        replacement = sp.Integral(moving, *limits) if limits else moving
        arguments = {v: argument for name, argument in zip(binding.coordinates, call.args)
                     for v in rvs if v.name == name}
        replacement = replacement.subs(arguments, simultaneous=True)
        jet = trace.record(
            f"affine_density_slot[{binding.name}]", MEASURE_THEORETIC,
            "the captured joint or marginal definition has affine jet f*s or "
            "the integral of f*s over its recorded complementary coordinates",
            jet, jet.xreplace({kernel: replacement}),
            obligation="differentiation under each marginal integral is valid "
            "on the specified local bounded affine path")
    if jet.has(sp.DiracDelta):
        raise CompositionalPathUnsupported("an unmatched formal density slot remains in the dominated jet")
    try:
        action = reduce_dominated_jet(jet, rvs=rvs, stars=stars,
                                     is_continuous=is_continuous, score=score)
    except (NotReducible, UnsupportedConstruct, ValueError) as exc:
        raise CompositionalPathUnsupported(f"raw dominated score reduction unsupported: {exc}") from exc
    return rvs, stars, joint_head, source_node, score, trace, slots, inherited, action, unsifted, jet


def legal_path_representer(source: sp.Expr, *, context: RawContext) -> sp.Expr:
    """The representer of ``source``'s derivative along LEGAL affine density paths.

    Same jet and reduction as :func:`derive_compositional_dominated` (no
    point-mass sifting, no refolding), but in SymPy only: no raw IR is built,
    and declared externally fixed objects are admitted as P-independent
    coefficients. Used to check that a derivative obtained on a point-mass path
    agrees with the derivative along legal paths (`autoeif.legal_path_agreement`).
    """
    return legal_path_action(source, context=context)[0]


def legal_path_action(source: sp.Expr, *, context: RawContext):
    """``(representer, obligations)`` along legal affine density paths.

    The obligations are the engine's own (differentiation under integrals,
    envelopes, the score reduction's steps); the caller records them.
    """
    out = _dominated_action(source, context, allow_fixed=True, ir=False)
    trace, inherited, action = out[5], out[7], out[8]
    obligations = tuple(dict.fromkeys(str(o) for o in (
        *trace.obligations, *action.obligations,
        *(getattr(c, "statement", c) for c in inherited))))
    return action.representer_at_stars, obligations


def derive_compositional_dominated(source: sp.Expr, *, context: RawContext) -> DominatedCalculation:
    """Compute from the unsifted source, keeping every analytic condition open.

    Call while the actual lowering registry still matches ``context``. The
    resulting source/representer/candidate raw IR is self-contained and can be
    replayed after that registry is discarded. This function has no candidate
    override and never calls the point-mass sifter or the nuisance refolder.
    """
    (rvs, stars, joint_head, source_node, score, trace, slots, inherited, action,
     unsifted, jet) = _dominated_action(source, context)
    try:
        representer = action.representer
        limits = tuple((v, -sp.oo, sp.oo) for v in rvs)
        mean = sp.Integral(representer * joint_head(*rvs), *limits)
        centered = action.representer_at_stars - mean
        representer_node = from_sympy(action.representer_at_stars, raw_context=context)
        candidate_node = from_sympy(centered, raw_context=context)
    except (NotReducible, UnsupportedConstruct, ValueError) as exc:
        raise CompositionalPathUnsupported(f"raw dominated score reduction unsupported: {exc}") from exc
    second_moment = sp.Integral(representer**2 * joint_head(*rvs), *limits)
    conditions = [
        DerivationCondition(
            ORIGIN, OPEN_CONDITION,
            "under an unrestricted dominated law use f_t=f*(1+t*s), E_P[s]=0, "
            "|s|<=M with M>0 and |t|<1/(2*M); these are ambient probability paths, "
            "not a claim of restricted-model membership or all-QMD differentiability",
            target="bounded affine probability path", target_expression=score(*rvs)),
        DerivationCondition(
            ORIGIN, OPEN_CONDITION,
            "the source target is finite; differentiation under its integrals "
            "and every Fubini/linearity step are valid with integrable local envelopes",
            target="source derivative and integral interchanges", target_expression=source),
        DerivationCondition(
            ORIGIN, OPEN_CONDITION,
            "each fixed averaging law is absolutely continuous with respect to "
            "the relevant current conditioning marginal or discrete slice, with "
            "a specified conditional version there; positive fixed-level mass "
            "and local denominator conditions are not inferred from finite testing",
            target="fixed-law version and overlap", target_expression=source),
        DerivationCondition(
            ORIGIN, OPEN_CONDITION,
            "the displayed representer's second moment under P is finite, so "
            "centering is defined and the candidate belongs to L2(P)",
            target="representer second moment", target_expression=second_moment),
    ]
    for inverse in sorted((node for node in source.atoms(sp.Pow) if node.exp.is_negative),
                          key=sp.default_sort_key):
        conditions.append(DerivationCondition(
            ORIGIN, OPEN_CONDITION,
            "this denominator is nonzero on a fixed local path neighborhood; "
            "a conditioning-density denominator must be positive on the relevant "
            "averaging/version domain", target="local denominator domain",
            target_expression=inverse.base))
    for condition in inherited:
        conditions.append(condition)
    centering_trace = Trace(structural_order="none")
    centering_trace.record(
        "center_raw_representer", MEASURE_THEORETIC,
        "subtract the representer's P mean; its pairing with mean-zero scores "
        "is unchanged, subject to the recorded integrability conditions",
        action.representer_at_stars, centered,
        obligation="the representer is integrable under the baseline probability law")
    for obligation in (*trace.obligations, *action.obligations, *centering_trace.obligations):
        conditions.append(DerivationCondition(ORIGIN, OPEN_CONDITION, obligation,
                                             target="recorded score rewrite", target_expression=source))
    return DominatedCalculation(
        source=source, context=context, unsifted_derivative=unsifted, density_slots=tuple(slots),
        dominated_jet=jet, score_action=action, representer=representer, representer_mean=mean,
        centered_candidate=centered, source_node=source_node,
        representer_node=representer_node, candidate_node=candidate_node,
        conditions=tuple(conditions), trace=(*trace.steps, *action.trace, *centering_trace.steps))
