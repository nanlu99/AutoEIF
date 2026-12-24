"""Lift a DSL estimand onto the typed ``ProblemSpec`` surface — by semantics.

The typed surface is the only one that reaches the numerical falsifier and the
Lean layer. A DSL estimand that IS one of the typed kinds should reach them
too, but "is" has to be established, not read off a name or a printed formula.
A lift is therefore accepted only when every one of these holds:

1. **Structure.** The DSL object has exactly the shape of the typed kind,
   checked on the DSL's own objects (the `Expectation`, the registered
   `Nuisance` and its definition, the discreteness of the indicator), never on
   strings. Anything extra -- a weight, a second covariate, a different event,
   a nuisance evaluated somewhere other than the covariate -- is not lifted.
2. **Functional.** AutoEIF's own ``compiler.lower`` maps the DSL estimand and
   the typed kind's estimand to the same functional of ``P``, up to the names of
   bound integration variables. Equal lowered functionals have the same
   derivative, so the typed derivation and its certificate are about the DSL
   estimand.
3. **Candidate** (:func:`align_candidates`, after both derivations ran). The
   typed candidate, with each refolded nuisance replaced by what DEFINES it in
   the DSL derivation's own atoms, minus the DSL candidate, cancels to exactly
   0. The density identity used for the propensity is checked against the
   DSL derivation's recorded density bindings, not assumed from their names.

Check 3 uses SymPy cancellation, which is evidence, not proof; checks 1--2 are
what make the typed certificate apply, and the report says which check carried
what. Every DSL estimand that is not one of the recognised typed kinds returns
``None`` with the reason, and keeps its existing (unsupported) formal status.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Tuple

import sympy as sp

__all__ = ["DslLift", "LiftRefused", "lift_dsl_estimand", "align_candidates",
           "run_lifted"]


class LiftRefused(ValueError):
    """The DSL estimand is not (provably) a typed kind; the reason says why."""


@dataclass(frozen=True)
class DslLift:
    """A DSL estimand established to be a typed kind."""

    spec_dict: Dict[str, Any]
    outcome: str
    indicator: str
    covariate: str
    nuisance: str                      # the DSL's own name for E[Y | R=1, X]
    checks: Tuple[str, ...] = field(default_factory=tuple)
    kind: str = "mar_mean"
    #: Kind-specific names (incremental propensity: the DSL's own names for
    #: π, μ₁, μ₀ and δ), as sorted (key, value) pairs.
    extra: Tuple[Tuple[str, str], ...] = field(default_factory=tuple)

    def spec(self):
        from .spec import ProblemSpec

        s = ProblemSpec.from_dict(self.spec_dict)
        s.validate()
        return s


def _alpha_normal(expr: sp.Basic) -> sp.Basic:
    """``expr`` with every bound integration variable renamed by position.

    Two lowerings of the same functional may name a bound variable differently
    (a nuisance unfolded at a call site is lowered separately); that is not a
    difference in the functional. Free symbols are untouched.
    """
    counter = [0]

    def rec(e):
        if isinstance(e, sp.Integral):
            body = e.function
            limits = []
            ren = {}
            for lim in e.limits:
                v = lim[0]
                new = sp.Symbol(f"_b{counter[0]}", **v.assumptions0)
                counter[0] += 1
                ren[v] = new
                rest = tuple(rec(x.xreplace(ren)) for x in lim[1:])
                limits.append((new,) + rest)
            return sp.Integral(rec(body.xreplace(ren)), *limits)
        if not e.args:
            return e
        return e.func(*[rec(a) for a in e.args])

    return rec(expr)


def density_table_digest(density_bindings) -> str:
    """The sealed table digest of ``density_bindings`` (``density_binding.seal``)."""
    from .density_binding import seal

    return seal(dict(density_bindings))["table_sha256"]


def check_density_table_binding(lift: "DslLift", density_bindings) -> str:
    """Refuse a fixed-reference lift whose bound digest is not the table's.

    Returns the recomputed digest when ``lift`` carries exactly it; raises
    :class:`LiftRefused` when the lift carries no digest (an empty
    ``densityTableSha`` would be pinned vacuously), a malformed one, or one that
    differs from the digest recomputed from ``density_bindings``. Kinds without a
    fixed reference measure bind no table and are returned unchecked as ``""``.
    """
    if lift.kind != "fixed_reference_selected_mean":
        return ""
    bound = (lift.spec_dict.get("estimand") or {}).get("density_table_sha256")
    if not isinstance(bound, str) or not bound:
        raise LiftRefused("the fixed-reference lift binds no density-table digest "
                          "(densityTableSha would be empty)")
    if not density_bindings:
        raise LiftRefused("no density bindings to recompute the table digest from")
    actual = density_table_digest(density_bindings)
    if bound != actual:
        raise LiftRefused(f"the bound density-table digest {bound} differs from the "
                          f"recomputed sealed-table digest {actual}")
    return actual


def lift_dsl_estimand(estimand, *, density_bindings=None) -> DslLift:
    """The typed problem a DSL estimand is, or :class:`LiftRefused`.

    Tries each recognised typed kind in turn (the order of the table below) and
    returns the first lift established; a refusal lists every kind's reason. Each
    recogniser is strict; ``mar_mean`` and ``fixed_reference_selected_mean``, for
    instance, are disjoint (the second carries a fixed reference density and a
    marginal-density denominator).
    """
    reasons = []
    for name, fn in (("mar_mean", _lift_mar),
                     ("fixed_reference_selected_mean", _lift_fixed_reference),
                     ("incremental_propensity_mean", _lift_ipsi),
                     ("incremental_propensity_longitudinal", _lift_ipsi_longitudinal),
                     ("modified_treatment_policy_longitudinal", _lift_mtp_longitudinal),
                     ("modified_treatment_policy_mean", _lift_mtp),
                     ("stochastic_mediation_tilt", _lift_stochastic_mediation),
                     ("transported_mediation", _lift_transported_mediation),
                     ("shifted_policy_mean", _lift_shifted_policy),
                     ("stochastic_dose_response", _lift_stochastic_dose),
                     ("cox_score_root", _lift_cox_score_root),
                     ("cox_ph_score_operator", _lift_cox_ph_score_operator),
                     ("trajectory_policy_value", _lift_policy_value),
                     ("discounted_policy_value", _lift_discounted_value)):
        try:
            return (fn(estimand, density_bindings=density_bindings)
                    if fn is _lift_fixed_reference else fn(estimand))
        except LiftRefused as exc:
            reasons.append(f"not {name} ({exc})")
        except Exception as exc:  # noqa: BLE001 -- a recogniser bug must not sink the case
            # A recogniser that cannot READ an estimand of another shape has not
            # established anything about it; the next recogniser still gets its
            # turn, and the failure is named, not hidden.
            reasons.append(f"not {name} (the recogniser raised "
                           f"{type(exc).__name__}: {exc})")
    raise LiftRefused("; ".join(reasons)) from None


def _selected_regression(nuisance, Xs):
    """``(Y, Rs)`` if ``nuisance`` is ``E[Y | R = 1, X]`` with R discrete."""
    from .dsl import RV, Expectation
    from .symbols import is_continuous

    inner = nuisance.expr
    if not isinstance(inner, Expectation) or inner.over or not isinstance(inner.target, RV):
        raise LiftRefused("the nuisance is not a conditional expectation of a variable")
    given = tuple(inner.given)
    if len(given) != 2 or Xs not in given:
        raise LiftRefused("the conditioning is not (event, covariate)")
    event = next(g for g in given if g is not Xs and g != Xs)
    if not (isinstance(event, sp.Eq) and event.rhs == 1 and isinstance(event.lhs, sp.Symbol)):
        raise LiftRefused("the conditioning event is not {R = 1}")
    if is_continuous(event.lhs):
        raise LiftRefused("the indicator is not declared discrete")
    return inner.target, event.lhs


def _arm_regression(nuisance, Xs):
    """``(Y, A, level)`` if ``nuisance`` is ``E[Y | A = level, X]``, A discrete."""
    from .dsl import RV, Expectation
    from .symbols import is_continuous

    inner = nuisance.expr
    if not isinstance(inner, Expectation) or inner.over or not isinstance(inner.target, RV):
        return None
    given = tuple(inner.given)
    if len(given) != 2 or Xs not in given:
        return None
    event = next(g for g in given if g is not Xs and g != Xs)
    if not (isinstance(event, sp.Eq) and isinstance(event.lhs, sp.Symbol)
            and event.rhs in (0, 1)) or is_continuous(event.lhs):
        return None
    return inner.target, event.lhs, int(event.rhs)


def _lift_ipsi(estimand) -> DslLift:
    """``E_X[μ₁ q₁ + μ₀ q₀]`` with Kennedy's odds-ratio shift.

    Structure: the integrand is linear in two arm regressions
    ``E[Y | A = a, X]`` (A discrete) whose coefficients are the shifted
    propensities of ONE propensity nuisance ``π = E[A | X]``; δ is read off as
    ``(c₁/c₀)·(1 − π)/π`` and must be a positive constant or a positive
    symbol. Functional: the lowering equals that of the integrand rebuilt with
    the public ``IncrementalPropensityShift`` sugar and the same atoms.
    """
    from ._pipeline.compiler import lower
    from .dsl import RV, E, Estimand, Expectation, IncrementalPropensityShift
    from .symbols import all_nuisance_atoms, all_rvs, is_continuous

    if not isinstance(estimand, Estimand) or not isinstance(estimand.expr, Expectation):
        raise LiftRefused("not an explicit Estimand(E(...))")
    outer = estimand.expr
    if outer.given or len(outer.over) != 1 or not isinstance(outer.over[0], RV):
        raise LiftRefused("the outer expectation is not over exactly one variable")
    X = outer.over[0]
    Xs = X.symbol()
    target = outer.target
    if not isinstance(target, sp.Basic):
        raise LiftRefused("the integrand is not an expression")
    atoms = {type(f): f for f in target.atoms(sp.Function) if type(f) in all_nuisance_atoms()}
    arms, props = {}, []
    for cls, call in atoms.items():
        nuis = all_nuisance_atoms()[cls]
        if tuple(call.args) != (Xs,) or tuple(getattr(nuis, "params", ()) or ()):
            raise LiftRefused("a nuisance is not evaluated at the outer variable alone")
        reg = _arm_regression(nuis, Xs)
        if reg is not None:
            arms[reg[2]] = (call, nuis, reg)
            continue
        inner = nuis.expr
        if (isinstance(inner, Expectation) and not inner.over and isinstance(inner.target, RV)
                and tuple(inner.given) == (Xs,) and not is_continuous(inner.target.symbol())):
            props.append((call, nuis, inner.target))
            continue
        raise LiftRefused(f"nuisance {nuis.name} is neither an arm regression nor E[A | X]")
    if sorted(arms) != [0, 1] or len(props) != 1:
        raise LiftRefused("the integrand is not two arm regressions and one propensity")
    (m1, n1, (Y, A1, _)), (m0, n0, (Y0, A0, _)) = arms[1], arms[0]
    pcall, pn, A = props[0]
    if not (Y == Y0 and A1 == A0 == A.symbol()):
        raise LiftRefused("the arms do not share one outcome and the propensity's treatment")
    c1 = sp.cancel(sp.diff(target, m1))
    c0 = sp.cancel(sp.diff(target, m0))
    if sp.cancel(target - c1 * m1 - c0 * m0) != 0:
        raise LiftRefused("the integrand is not linear in the two arm regressions")
    delta = sp.cancel(c1 * (1 - pcall) / (c0 * pcall))
    if Xs in delta.free_symbols or delta.has(pcall):
        raise LiftRefused("the arm weights are not an odds-ratio shift of the propensity")
    if delta.is_Number:
        if not delta > 0:
            raise LiftRefused("δ is not positive")
        delta_spec: Any = str(delta)
    elif isinstance(delta, sp.Symbol) and delta.is_positive:
        delta_spec = delta.name
    else:
        raise LiftRefused("δ is neither a positive number nor a positive symbol")
    names = {Xs.name, A.symbol().name, Y.name}
    registered = [r.name for r in all_rvs()]
    if len(names) != 3 or set(registered) != names:
        raise LiftRefused(f"the problem registers {registered}; the typed kind observes "
                          f"exactly (outcome, treatment, covariate)")
    checks = ["structure: E_X[μ₁(X)·q₁ + μ₀(X)·q₀], μ_a := E[Y | A=a, X], π := E[A | X], "
              f"A discrete; δ = (c₁/c₀)(1−π)/π = {delta}"]
    rebuilt = E(m1 * IncrementalPropensityShift(propensity=pcall, delta=delta, level=1)
                + m0 * IncrementalPropensityShift(propensity=pcall, delta=delta, level=0),
                over=(X,))
    if _alpha_normal(lower(outer)) != _alpha_normal(lower(rebuilt)):
        raise LiftRefused("the DSL estimand and the incremental-propensity mean lower to "
                          "different functionals")
    checks.append("functional: compiler.lower(DSL) == compiler.lower(the odds-ratio "
                  "shift rebuilt with the public sugar) up to bound-variable names")
    est = {"kind": "incremental_propensity_mean", "outcome": Y.name,
           "treatment": A.symbol().name, "covariate": Xs.name, "delta": delta_spec}
    return DslLift(spec_dict={"estimand": est,
                              "model": {"kind": "nonparametric", "observation": registered}},
                   outcome=Y.name, indicator=A.symbol().name, covariate=Xs.name,
                   nuisance=n1.name, checks=tuple(checks),
                   kind="incremental_propensity_mean",
                   extra=tuple(sorted({"pi": pn.name, "mu1": n1.name, "mu0": n0.name,
                                       "delta": str(delta)}.items())))


def _lift_ipsi_longitudinal(estimand) -> DslLift:
    """The two-stage incremental propensity intervention.

    Structure: :func:`autoeif.policy_targets.parse_two_stage_ipsi` reads the
    stage coordinates off the registered nuisances' definitions (the stage-one
    propensity ``E[A₁ | X₁]`` in the integrand; the stage-two propensity and the
    outcome regression inside the pseudo-regressions) and δ off the free
    parameter. Functional: the production builder, given those, must lower to
    the same functional. Nothing is read by name.
    """
    from ._pipeline.compiler import lower
    from .dsl import Estimand
    from .policy_targets import parse_two_stage_ipsi, two_stage_ipsi_target
    from .symbols import all_rvs

    if not isinstance(estimand, Estimand):
        raise LiftRefused("not an explicit Estimand")
    try:
        Y, ((X1, A1), (X2, A2)), delta = parse_two_stage_ipsi(estimand)
    except ValueError as exc:
        raise LiftRefused(str(exc)) from None
    if not (isinstance(delta, sp.Symbol) and delta.is_positive):
        raise LiftRefused("δ is not a positive symbol")
    names = [X1.name, A1.name, X2.name, A2.name, Y.name]
    registered = [r.name for r in all_rvs()]
    if len(set(names)) != 5 or set(registered) != set(names):
        raise LiftRefused(f"the problem registers {registered}; the typed kind observes "
                          f"exactly the two stages and the outcome")
    checks = [f"structure: H₁ = {X1.name}, H₂ = ({X1.name}, {A1.name}, {X2.name}); "
              f"π₁ = E[{A1.name} | H₁] in the integrand; π₂ = E[{A2.name} | H₂] and "
              f"μ = E[{Y.name} | H₂, {A2.name}] inside the pseudo-regressions; δ = {delta}"]
    try:
        rebuilt, _nuis = two_stage_ipsi_target(Y, ((X1, A1), (X2, A2)), delta)
    except ValueError as exc:      # a registered nuisance name means something else
        raise LiftRefused(f"the production target cannot be built here: {exc}") from None
    if _alpha_normal(lower(estimand.expr)) != _alpha_normal(lower(rebuilt.expr)):
        raise LiftRefused("the DSL estimand and the two-stage incremental-propensity "
                          "mean lower to different functionals")
    checks.append("functional: compiler.lower(DSL) == compiler.lower(the production "
                  "two-stage target) up to bound-variable names")
    est = {"kind": "incremental_propensity_longitudinal", "outcome": Y.name,
           "stages": [[X1.name, A1.name], [X2.name, A2.name]], "delta": delta.name}
    return DslLift(spec_dict={"estimand": est,
                              "model": {"kind": "nonparametric", "observation": registered}},
                   outcome=Y.name, indicator=A1.name, covariate=X1.name,
                   nuisance="m11", checks=tuple(checks),
                   kind="incremental_propensity_longitudinal",
                   extra=tuple(sorted({"stages": f"{X1.name},{A1.name},{X2.name},{A2.name}",
                                       "delta": delta.name}.items())))


def _poly_normal(expr: sp.Basic) -> sp.Basic:
    """``_alpha_normal`` with every integrand EXPANDED: two spellings of one
    multilinear policy (``l + (1 − l)a`` and ``l + a − al``) are one functional."""
    def rec(e):
        if isinstance(e, sp.Integral):
            return sp.Integral(sp.expand(rec(e.function)), *e.limits)
        if not e.args:
            return e
        return e.func(*[rec(a) for a in e.args])
    return sp.expand(rec(_alpha_normal(expr)))


def _lift_mtp_longitudinal(estimand) -> DslLift:
    """The two-stage modified treatment policy.

    Structure: :func:`autoeif.policy_targets.parse_two_stage_mtp` reads the
    stages off the registered regressions' definitions and each stage's policy
    TABLE off the weight ``1{d_t(A_t, L_t) = 1}`` on the regression at level 1.
    Functional: the production builder (``sequential_intervention_model`` under
    separate names) must lower to the same functional, up to bound-variable
    names and expansion of the policy polynomial.
    """
    from ._pipeline.compiler import lower
    from .dsl import Estimand
    from .policy_targets import parse_two_stage_mtp, two_stage_mtp_heads, two_stage_mtp_target
    from .symbols import all_rvs

    if not isinstance(estimand, Estimand):
        raise LiftRefused("not an explicit Estimand")
    try:
        Y, ((L1, A1), (L2, A2)), tables = parse_two_stage_mtp(estimand)
        heads = two_stage_mtp_heads(estimand)
    except ValueError as exc:
        raise LiftRefused(str(exc)) from None
    names = [L1.name, A1.name, L2.name, A2.name, Y.name]
    registered = [r.name for r in all_rvs()]
    if len(set(names)) != 5 or set(registered) != set(names):
        raise LiftRefused(f"the problem registers {registered}; the typed kind observes "
                          f"exactly the two stages and the outcome")
    checks = [f"structure: H₁ = {L1.name}, H₂ = ({L1.name}, {A1.name}, {L2.name}); "
              f"stage regressions read off the registered definitions; policy tables "
              f"{[dict(t) for t in tables]} read off the weights at level 1",
              "binary support: every stage coordinate declared discrete, and each "
              "stage weight is a combination of the regression at levels 0 and 1 only",
              f"heads: {', '.join(f'{k} = {v}' for k, v in sorted(heads.items()))} "
              f"(found structurally, not by name)"]
    try:
        rebuilt, _nuis = two_stage_mtp_target(Y, ((L1, A1), (L2, A2)),
                                              [dict(t) for t in tables],
                                              name="lift_m", mechanism_name="lift_g")
    except ValueError as exc:
        raise LiftRefused(f"the production target cannot be built here: {exc}") from None
    if _poly_normal(lower(estimand.expr)) != _poly_normal(lower(rebuilt.expr)):
        raise LiftRefused("the DSL estimand and the two-stage modified treatment policy "
                          "lower to different functionals")
    checks.append("functional: compiler.lower(DSL) == compiler.lower(the production "
                  "two-stage policy target) up to bound-variable names and expansion")
    est = {"kind": "modified_treatment_policy_longitudinal", "outcome": Y.name,
           "stages": [[L1.name, A1.name], [L2.name, A2.name]],
           "policy": [[[int(a), int(lv), int(img)] for (a, lv), img in t] for t in tables]}
    return DslLift(spec_dict={"estimand": est,
                              "model": {"kind": "nonparametric", "observation": registered}},
                   outcome=Y.name, indicator=A1.name, covariate=L1.name,
                   nuisance="m_1", checks=tuple(checks),
                   kind="modified_treatment_policy_longitudinal",
                   extra=tuple(sorted({"stages": f"{L1.name},{A1.name},{L2.name},{A2.name}",
                                       "heads": ",".join(f"{k}={v}" for k, v in
                                                         sorted(heads.items()))}
                                      .items())))


def _lift_stochastic_mediation(estimand) -> DslLift:
    """The stochastic mediation target under an exponential tilt.

    Structure: four registered coordinates, ONE continuous (the outcome) and
    three discrete; one free positive scalar (ε). Functional: of the six ways
    to cast the discrete coordinates as exposure, mediator and covariate, the
    production builder (:func:`autoeif.mediation_targets
    .stochastic_mediation_target`) must lower to the DSL estimand's functional
    for EXACTLY one, up to bound-variable names and expansion.
    """
    import itertools

    from ._pipeline.compiler import lower
    from .dsl import Estimand
    from .mediation_targets import stochastic_mediation_target
    from .symbols import all_rvs, is_continuous

    if not isinstance(estimand, Estimand) or not isinstance(estimand.expr, sp.Integral):
        raise LiftRefused("not an explicit Estimand written on the joint density")
    rvs = list(all_rvs())
    cont = [r for r in rvs if is_continuous(r)]
    disc = [r for r in rvs if not is_continuous(r)]
    if len(rvs) != 4 or len(cont) != 1 or len(disc) != 3:
        raise LiftRefused(f"the problem registers {[r.name for r in rvs]}; the kind has one "
                          f"continuous outcome and three discrete coordinates")
    eps = [s for s in estimand.expr.free_symbols if s not in rvs and s.is_positive]
    if len(eps) != 1:
        raise LiftRefused("not exactly one free positive scalar (the tilt's ε)")
    target = _poly_normal(lower(estimand.expr))
    hits = []
    for A, Z, W in itertools.permutations(disc):
        try:
            built = stochastic_mediation_target(cont[0], A, Z, W, eps[0], order=rvs)
        except ValueError:
            continue
        if _poly_normal(lower(built.expr)) == target:
            hits.append((A, Z, W))
    if len(hits) != 1:
        raise LiftRefused(f"{len(hits)} role assignments lower to the DSL functional; "
                          f"exactly one is required")
    (A, Z, W), Y = hits[0], cont[0]
    checks = (f"structure: outcome {Y.name} (continuous); exposure {A.name}, mediator "
              f"{Z.name}, covariate {W.name} (discrete); ε = {eps[0].name}",
              "functional: compiler.lower(DSL) == compiler.lower(the production "
              "stochastic-mediation target) for exactly one of six role assignments, "
              "up to bound-variable names and expansion")
    est = {"kind": "stochastic_mediation_tilt", "outcome": Y.name, "treatment": A.name,
           "mediator": Z.name, "covariate": W.name, "epsilon": eps[0].name}
    return DslLift(spec_dict={"estimand": est,
                              "model": {"kind": "nonparametric",
                                        "observation": [r.name for r in rvs]}},
                   outcome=Y.name, indicator=A.name, covariate=W.name, nuisance="m",
                   checks=checks, kind="stochastic_mediation_tilt",
                   extra=(("mediator", Z.name), ("epsilon", eps[0].name)))


def _lift_transported_mediation(estimand) -> DslLift:
    """The transported interventional mediation target.

    Structure: six registered coordinates, ONE continuous (the outcome) and five
    discrete; no free scalar. The population and the treatment are the two
    discrete coordinates the joint density carries at FIXED levels somewhere in
    the functional (read off the density's argument positions, never off
    names). Functional: of the 2 x 6 x 2 ways to cast those two as (population,
    treatment), the other three as (covariate, intermediate, mediator), and the
    arms as (a', a*), the production builder (:func:`autoeif.mediation_targets
    .transported_mediation_target`) must lower to the DSL estimand's functional
    for EXACTLY one, up to bound-variable names and expansion.
    """
    import itertools

    from ._pipeline.compiler import lower
    from .dsl import Estimand
    from .mediation_targets import transported_mediation_target
    from .symbols import JOINT_DENSITY, all_rvs, is_continuous

    if not isinstance(estimand, Estimand) or not isinstance(estimand.expr, sp.Integral):
        raise LiftRefused("not an explicit Estimand written on the joint density")
    rvs = list(all_rvs())
    cont = [r for r in rvs if is_continuous(r)]
    disc = [r for r in rvs if not is_continuous(r)]
    if len(rvs) != 6 or len(cont) != 1 or len(disc) != 5:
        raise LiftRefused(f"the problem registers {[r.name for r in rvs]}; the kind has one "
                          f"continuous outcome and five discrete coordinates")
    if estimand.expr.free_symbols - set(rvs):
        raise LiftRefused("the functional has a free scalar; this kind has none")
    fixed_pos = {i for f in estimand.expr.atoms(sp.Function) if f.func == JOINT_DENSITY
                 for i, x in enumerate(f.args) if x.is_number}
    fixed = [rvs[i] for i in sorted(fixed_pos) if i < len(rvs)]
    if len(fixed) != 2 or any(r not in disc for r in fixed):
        raise LiftRefused("not exactly two discrete coordinates held at fixed levels "
                          "(population and treatment)")
    rest = [r for r in disc if r not in fixed]
    target = _poly_normal(lower(estimand.expr))
    hits = []
    for S, A in itertools.permutations(fixed):
        for W, Z, M in itertools.permutations(rest):
            for a1, a0 in ((1, 0), (0, 1)):
                try:
                    built = transported_mediation_target(S, W, A, Z, M, cont[0], a1, a0,
                                                         order=rvs)
                except ValueError:
                    continue
                if _poly_normal(lower(built.expr)) == target:
                    hits.append((S, W, A, Z, M, a1, a0))
    if len(hits) != 1:
        raise LiftRefused(f"{len(hits)} role assignments lower to the DSL functional; "
                          f"exactly one is required")
    (S, W, A, Z, M, a1, a0), Y = hits[0], cont[0]
    checks = (f"structure: outcome {Y.name} (continuous); population {S.name}, treatment "
              f"{A.name} (the two coordinates held at fixed levels); covariate {W.name}, "
              f"intermediate {Z.name}, mediator {M.name} (discrete); a' = {a1}, a* = {a0}",
              "functional: compiler.lower(DSL) == compiler.lower(the production "
              "transported-mediation target) for exactly one of 24 role and arm "
              "assignments, up to bound-variable names and expansion")
    est = {"kind": "transported_mediation", "population": S.name, "covariate": W.name,
           "treatment": A.name, "intermediate": Z.name, "mediator": M.name,
           "outcome": Y.name, "active": a1, "control": a0}
    return DslLift(spec_dict={"estimand": est,
                              "model": {"kind": "nonparametric",
                                        "observation": [r.name for r in rvs]}},
                   outcome=Y.name, indicator=A.name, covariate=W.name, nuisance="b",
                   checks=checks, kind="transported_mediation",
                   extra=(("population", S.name), ("intermediate", Z.name),
                          ("mediator", M.name), ("active", str(a1)), ("control", str(a0))))


def _lift_shifted_policy(estimand) -> DslLift:
    """``∫_L ∫_A m(A) f_{A,L}(A − δ, L) dA dL`` -- the continuous shift.

    Structure: three registered coordinates -- two continuous (outcome and
    treatment) and one discrete covariate -- and ONE free scalar δ, declared
    positive. δ may enter only ONE coordinate slot of the joint density, and
    there only as a TRANSLATION ``v − δ`` of an integration variable ``v``
    (unit coefficient: Jacobian one); that slot is the treatment (read off the
    density's argument positions, never off names). A capped shift, a scale
    shift, or a shift that depends on the observation is refused here, with the
    reason. Functional: the production builder
    (:func:`autoeif.policy_targets.continuous_shift_target`) at that δ must lower
    to the DSL functional up to bound-variable names.
    """
    from ._pipeline.compiler import lower
    from .dsl import Estimand
    from .policy_targets import continuous_shift_target
    from .symbols import JOINT_DENSITY, all_rvs, is_continuous

    if not isinstance(estimand, Estimand) or not isinstance(estimand.expr, sp.Integral):
        raise LiftRefused("not an explicit Estimand written as an integral")
    expr = estimand.expr
    regs = list(all_rvs())
    cont = [r for r in regs if is_continuous(r)]
    disc = [r for r in regs if not is_continuous(r)]
    if len(regs) != 3 or len(cont) != 2 or len(disc) != 1:
        raise LiftRefused(f"the problem registers {[r.name for r in regs]}; the kind has a "
                          f"continuous outcome and treatment and one discrete covariate")
    free = expr.free_symbols - set(regs)
    if len(free) != 1:
        raise LiftRefused(f"the functional has free scalar(s) {sorted(map(str, free))}; the "
                          f"kind has exactly one, the shift δ")
    (delta,) = free
    if not delta.is_positive:
        raise LiftRefused(f"the shift {delta} is not declared positive (a symbolic δ of this "
                          f"kind is a positive scalar; a rational of either sign is accepted "
                          f"on the typed surface)")
    bound = {lim[0] for itg in expr.atoms(sp.Integral) for lim in itg.limits}
    slots: Dict[int, set] = {}
    for f in expr.atoms(sp.Function):
        if f.func != JOINT_DENSITY:
            continue
        for i, x in enumerate(f.args):
            if x.has(delta):
                slots.setdefault(i, set()).add(x)
    if len(slots) != 1:
        raise LiftRefused("δ does not enter exactly one coordinate slot of the joint density")
    ((pos, args),) = slots.items()
    if pos >= len(regs) or regs[pos] not in cont:
        raise LiftRefused("the shifted slot is not a continuous coordinate")
    for x in args:
        v = sp.expand(x + delta)
        if not (isinstance(v, sp.Symbol) and v in bound):
            raise LiftRefused(f"{x} is not a translation v − δ of an integration variable "
                              f"(a cap, a scale shift, or a shift depending on the observation "
                              f"is not this kind)")
    hidden = sp.Dummy("shifted_density")
    rest = expr.replace(lambda e: isinstance(e, sp.Function) and e.func == JOINT_DENSITY
                        and e.has(delta), lambda e: hidden)
    if rest.has(delta):
        raise LiftRefused("δ also enters the functional outside the shifted density")
    A = regs[pos]
    Y = next(r for r in cont if r != A)
    L = disc[0]
    rebuilt = continuous_shift_target(Y, A, L, delta)
    if _alpha_normal(lower(expr)) != _alpha_normal(lower(rebuilt)):
        raise LiftRefused("the DSL estimand and the rebuilt shifted-policy mean lower to "
                          "different functionals")
    checks = (f"structure: outcome {Y.name} and treatment {A.name} continuous, covariate "
              f"{L.name} discrete; the one free scalar {delta} (positive) enters only the "
              f"treatment slot of the joint density, as a translation v − {delta} of an "
              f"integration variable (Jacobian one)",
              "functional: compiler.lower(DSL) == compiler.lower(the production continuous-"
              "shift target) up to bound-variable names")
    est = {"kind": "shifted_policy_mean", "outcome": Y.name, "treatment": A.name,
           "covariate": L.name, "delta": delta.name}
    return DslLift(spec_dict={"estimand": est,
                              "model": {"kind": "nonparametric",
                                        "observation": [r.name for r in regs]}},
                   outcome=Y.name, indicator=A.name, covariate=L.name, nuisance="",
                   checks=checks, kind="shifted_policy_mean",
                   extra=(("delta", delta.name),))


def _lift_stochastic_dose(estimand) -> DslLift:
    """``∫_L ∫_A μ(a, l) ϖ(a) p(l) da dl`` -- the stochastic dose response.

    Structure: three registered coordinates -- two continuous (outcome and
    treatment) and one discrete covariate -- no free scalar, and no object other
    than the joint density. In particular a ``Fixed`` declaration is refused, with
    the reason: an intervention density that does not move with P is the frozen-ϖ
    estimand, a different functional (its influence function has no ``T_A`` block
    and is centred at ψ, not 2ψ). Functional: of the two ways to cast the
    continuous coordinates as (outcome, treatment), the production builder
    (:func:`autoeif.policy_targets.stochastic_dose_target`) must lower to the DSL
    functional for EXACTLY one, up to bound-variable names.
    """
    import itertools

    from ._pipeline.compiler import lower
    from .dsl import Estimand
    from .policy_targets import stochastic_dose_target
    from .provenance import is_fixed_atom
    from .spec import DOSE_BUILDER_NAMES
    from .symbols import JOINT_DENSITY, all_rvs, is_continuous

    if not isinstance(estimand, Estimand) or not isinstance(estimand.expr, sp.Integral):
        raise LiftRefused("not an explicit Estimand written as an integral")
    expr = estimand.expr
    regs = list(all_rvs())
    cont = [r for r in regs if is_continuous(r)]
    disc = [r for r in regs if not is_continuous(r)]
    if len(regs) != 3 or len(cont) != 2 or len(disc) != 1:
        raise LiftRefused(f"the problem registers {[r.name for r in regs]}; the kind has a "
                          f"continuous outcome and treatment and one discrete covariate")
    heads = {f for f in expr.atoms(sp.Function)}
    fixed = sorted({type(f).__name__ for f in heads if is_fixed_atom(f.func)})
    if fixed:
        raise LiftRefused(f"the functional carries the fixed object(s) {fixed}: an "
                          f"intervention density that does not move with P is the frozen-ϖ "
                          f"estimand, a different functional (no T_A block in its influence "
                          f"function, centred at ψ rather than 2ψ), not this kind")
    others = sorted({type(f).__name__ for f in heads if f.func != JOINT_DENSITY})
    if others:
        raise LiftRefused(f"the functional is built from {others} besides the joint density; "
                          f"this kind's intervention density is the treatment's own marginal "
                          f"of that density")
    free = expr.free_symbols - set(regs)
    if free:
        raise LiftRefused(f"the functional has free scalar(s) {sorted(map(str, free))}; the "
                          f"kind has none")
    if {r.name for r in regs} & DOSE_BUILDER_NAMES:
        raise LiftRefused(f"a coordinate is named like the builder's integration variables "
                          f"{sorted(DOSE_BUILDER_NAMES)}")
    target = _alpha_normal(lower(expr))
    L = disc[0]
    hits = []
    for Y, A in itertools.permutations(cont):
        try:
            lowered = _alpha_normal(lower(stochastic_dose_target(Y, A, L)))
        except Exception:  # noqa: BLE001 -- a role assignment the builder refuses
            continue
        if lowered == target:
            hits.append((Y, A))
    if len(hits) != 1:
        raise LiftRefused(f"{len(hits)} role assignments lower to the DSL functional; "
                          f"exactly one is required")
    (Y, A), = hits
    checks = (f"structure: outcome {Y.name} and treatment {A.name} continuous, covariate "
              f"{L.name} discrete; no free scalar and no object besides the joint density "
              f"(no Fixed intervention density: ϖ is the treatment's own marginal)",
              "functional: compiler.lower(DSL) == compiler.lower(the production stochastic "
              "dose-response target) for exactly one of two role assignments, up to "
              "bound-variable names")
    est = {"kind": "stochastic_dose_response", "outcome": Y.name, "treatment": A.name,
           "covariate": L.name}
    return DslLift(spec_dict={"estimand": est,
                              "model": {"kind": "nonparametric",
                                        "observation": [r.name for r in regs]}},
                   outcome=Y.name, indicator=A.name, covariate=L.name, nuisance="",
                   checks=checks, kind="stochastic_dose_response")


def _align_stochastic_dose(lift, dsl_raw, dsl_bindings, typed_raw, out):
    """The DSL candidate, its structured atoms written as the integrals they denote by
    the SAME function the typed pipeline used
    (:func:`autoeif.policy_targets.stochastic_dose_integral_spellings`) with the DSL's
    own density bindings, minus the typed candidate, cancels to exactly 0."""
    from .policy_targets import stochastic_dose_integral_spellings

    est = lift.spec_dict["estimand"]
    try:
        respelled, rules = stochastic_dose_integral_spellings(
            dsl_raw, dsl_bindings, est["outcome"], est["treatment"], est["covariate"])
    except ValueError as exc:
        out["reason"] = f"the integral spellings do not apply to the DSL candidate: {exc}"
        return out
    out["identities"] += [f"integral spelling {r}" for r in rules]
    diff = sp.cancel(sp.together(typed_raw - respelled))
    out["difference"] = str(diff)
    out["aligned"] = diff == 0
    if not out["aligned"]:
        out["reason"] = "the typed and DSL candidates differ after the integral spellings"
    return out


def _lift_policy_value(estimand) -> DslLift:
    """``E_P[R · π^e(A|S) f_S(S)/f_{S,A}(S, A)]`` -- the one-stage policy value.

    Structure: an explicit Estimand written as an integral built from the joint
    density and exactly ONE other head, the evaluation policy: a declared
    :class:`~autoeif.dsl.Fixed` object of arity two (Kallus and Uehara's ``π^e`` is
    fixed and known). A policy that is a registered ``Nuisance`` moves with ``P`` and
    is a different functional; a head with no declared provenance is not established
    to be fixed: both are refused with the reason. No free scalar. Stages are read off
    the registered coordinates: three are one stage (state, action, reward); five are
    two stages (:func:`_lift_two_stage_policy_value`); seven are three stages in the
    Markov model (:func:`_lift_three_stage_policy_value`); nine or more are refused
    (the typed kind has no derivation for four or more stages). Functional: of the six ways to
    cast the three coordinates as (state, action, reward) -- the action declared
    discrete, the reward continuous -- the production builder
    (:func:`autoeif.policy_targets.trajectory_policy_value_target`) must lower to the
    DSL functional for EXACTLY one, up to bound-variable names, with the registry
    laying the joint density out in that trajectory order.
    """
    import itertools

    from ._pipeline.compiler import lower
    from .dsl import RV, Estimand
    from .mdp._coordinates import CoordinateContractError, TrajectoryCoordinates
    from .policy_targets import trajectory_policy_value_target
    from .provenance import fixed_atoms, is_fixed_atom
    from .spec import POLICY_VALUE_MANY_STAGES_REFUSAL
    from .symbols import JOINT_DENSITY, all_nuisance_atoms, all_rvs, is_continuous

    if not isinstance(estimand, Estimand) or not isinstance(estimand.expr, sp.Integral):
        raise LiftRefused("not an explicit Estimand written as an integral")
    expr = estimand.expr
    regs = list(all_rvs())
    heads = {f.func for f in expr.atoms(sp.Function) if f.func != JOINT_DENSITY}
    if len(heads) != 1:
        raise LiftRefused(f"the functional is built from {sorted(h.__name__ for h in heads)} "
                          f"besides the joint density; the kind has exactly one other "
                          f"object, the evaluation policy")
    (head,) = heads
    name = head.__name__
    if any(getattr(n, "__name__", None) == name for n in all_nuisance_atoms()):
        raise LiftRefused(f"the evaluation policy {name!r} is a registered Nuisance, a "
                          f"functional of P: a policy that moves with P is a different "
                          f"functional (its derivative carries a policy term), not this kind")
    if not is_fixed_atom(head):
        raise LiftRefused(f"the evaluation policy {name!r} has no declared provenance: "
                          f"Kallus and Uehara's π^e is fixed and known, which must be "
                          f"declared (Fixed), not assumed")
    if fixed_atoms()[head].arity != 2 or any(len(f.args) != 2 for f in expr.atoms(sp.Function)
                                             if f.func == head):
        raise LiftRefused(f"the fixed head {name!r} is not a policy of (action, state)")
    if expr.free_symbols - set(regs):
        raise LiftRefused(f"the functional has free scalar(s) "
                          f"{sorted(map(str, expr.free_symbols - set(regs)))}; the kind has "
                          f"none")
    if len(regs) == 5:
        return _lift_two_stage_policy_value(estimand, regs, head)
    if len(regs) == 7:
        return _lift_three_stage_policy_value(estimand, regs, head)
    if len(regs) >= 9 and len(regs) % 2 == 1:
        raise LiftRefused(POLICY_VALUE_MANY_STAGES_REFUSAL.format(n=(len(regs) - 1) // 2))
    if len(regs) != 3:
        raise LiftRefused(f"the problem registers {[r.name for r in regs]}; one stage has "
                          f"a state, an action and a reward")
    target = _alpha_normal(lower(expr))
    hits = []
    for Ssym, Asym, Rsym in itertools.permutations(regs):
        if is_continuous(Asym) or not is_continuous(Rsym):
            continue
        rv = {x: RV(x.name, continuous=is_continuous(x)) for x in (Ssym, Asym, Rsym)}
        try:
            TrajectoryCoordinates.from_lists([rv[Ssym]], [rv[Asym]], rv[Rsym]).check_registry(
                [r.name for r in regs])
            built = trajectory_policy_value_target(((rv[Ssym], rv[Asym]),), rv[Rsym], head)
            lowered = _alpha_normal(lower(built))
        except (CoordinateContractError, ValueError):
            continue
        if lowered == target:
            hits.append((Ssym, Asym, Rsym))
    if len(hits) != 1:
        raise LiftRefused(f"{len(hits)} role assignments lower to the DSL functional with "
                          f"the registry in trajectory order (the action discrete, the reward "
                          f"continuous); exactly one is required")
    (Ssym, Asym, Rsym), = hits
    measure = "lebesgue" if is_continuous(Ssym) else "counting"
    checks = (f"structure: one stage, state {Ssym.name} ({measure} reference measure), "
              f"action {Asym.name} (discrete), reward {Rsym.name}; besides the joint density "
              f"only the declared-Fixed evaluation policy {name}(action, state); no free "
              f"scalar; the registry lays the joint density out in trajectory order",
              "functional: compiler.lower(DSL) == compiler.lower(the production policy-value "
              "target) for exactly one of six role assignments, up to bound-variable names")
    est = {"kind": "trajectory_policy_value",
           "stages": [[Ssym.name, Asym.name, Rsym.name]], "policy": name,
           "state_measure": measure}
    return DslLift(spec_dict={"estimand": est,
                              "model": {"kind": "nonparametric",
                                        "observation": [r.name for r in regs]}},
                   outcome=Rsym.name, indicator=Asym.name, covariate=Ssym.name, nuisance="",
                   checks=checks, kind="trajectory_policy_value",
                   extra=(("policy", name),))


#: Why a two-stage problem that declares no model is not lifted.
TWO_STAGE_UNDECLARED_MODEL_REFUSAL = (
    "a two-stage trajectory value lifts to 'trajectory_policy_value' only when its "
    "builder DECLARES its statistical model: Kallus and Uehara's non-Markov model M1 "
    "(model 'nmdp'; autoeif.mdp.mdp_dr_ope_model(history='full')) or their Markov "
    "model M2 (model 'mdp'; mdp_dr_ope_model(history='markov'), whose efficient "
    "influence function is the projection onto M2's tangent space); this problem "
    "declares neither")

#: The typed model each declared statistical model lifts to.
_TWO_STAGE_MODELS = {"M1": "nmdp", "M2": "mdp"}


def _lift_two_stage_policy_value(estimand, regs, head) -> DslLift:
    """Two stages: ``E_P[R · η_0 η_1]`` in Kallus and Uehara's NON-Markov model M1.

    Model: the estimand must DECLARE M1 (``statistical_model == "M1"``, set by the
    MDP builder's ``history="full"``; :class:`autoeif.mdp._types.ModelDeclaringEstimand`).
    The two-stage builder writes the same functional for the Markov model, so the
    declaration -- never a name -- is what keeps the two-stage Markov claim out of this kind.
    Roles: the registry lays the joint density out positionally, so the only candidate
    assignment is the registration order ``(S_0, A_0, S_1, A_1, R)`` (checked by
    :meth:`TrajectoryCoordinates.check_registry`); the actions must be declared
    discrete, the reward continuous, the two states of one kind. Functional: the
    production builder (:func:`autoeif.policy_targets.trajectory_policy_value_target`,
    the MDP add-on's own two-stage construction) must lower to the DSL functional, up
    to bound-variable names.
    """
    from ._pipeline.compiler import lower
    from .dsl import RV
    from .mdp._coordinates import CoordinateContractError, TrajectoryCoordinates
    from .policy_targets import trajectory_policy_value_target
    from .symbols import is_continuous

    declared = getattr(estimand, "statistical_model", "")
    if declared not in _TWO_STAGE_MODELS:
        raise LiftRefused(TWO_STAGE_UNDECLARED_MODEL_REFUSAL)
    model_kind = _TWO_STAGE_MODELS[declared]
    S0, A0, S1, A1, Rs = regs
    if declared == "M2":
        # The Markov model's factorisation is generated from the stage record the
        # estimand carries; the lift must read the same trajectory the registry lays
        # out, or the typed model would be a different one.
        record = getattr(estimand, "trajectory", None)
        if record is None or tuple(record.joint_order) != tuple(r.name for r in regs):
            raise LiftRefused(
                "the estimand declares the Markov model M2 without a stage record in the "
                "registration order (" + ", ".join(r.name for r in regs) + "); M2's "
                "factorisation, and so its tangent space, is generated from that record")
    if is_continuous(A0) or is_continuous(A1) or not is_continuous(Rs):
        raise LiftRefused(f"the registration order ({', '.join(r.name for r in regs)}) is "
                          f"not (state, action, state, action, reward) with discrete actions "
                          f"and a continuous reward")
    if is_continuous(S0) != is_continuous(S1):
        raise LiftRefused(f"the states {S0.name} and {S1.name} have different reference "
                          f"measures; the kind takes one state measure")
    rv = {x: RV(x.name, continuous=is_continuous(x)) for x in regs}
    try:
        TrajectoryCoordinates.from_lists([rv[S0], rv[S1]], [rv[A0], rv[A1]], rv[Rs]) \
            .check_registry([r.name for r in regs])
        built = trajectory_policy_value_target(((rv[S0], rv[A0]), (rv[S1], rv[A1])), rv[Rs],
                                               head)
    except (CoordinateContractError, ValueError) as exc:
        raise LiftRefused(f"the production two-stage builder does not apply: {exc}") from exc
    if _alpha_normal(lower(built)) != _alpha_normal(lower(estimand.expr)):
        raise LiftRefused("compiler.lower(DSL) differs from compiler.lower(the production "
                          "two-stage policy-value target) in the registration order")
    name = head.__name__
    measure = "lebesgue" if is_continuous(S0) else "counting"
    model_check = (
        "model: the estimand declares Kallus and Uehara's non-Markov model M1 "
        "(statistical_model = 'M1', the MDP builder's history='full')" if declared == "M1"
        else "model: the estimand declares Kallus and Uehara's Markov model M2 "
             "(statistical_model = 'M2', the MDP builder's history='markov') with its stage "
             "record in the registration order; the typed model 'mdp' generates M2's "
             "factorisation from that order")
    checks = (model_check,
              f"structure: two stages, states {S0.name}, {S1.name} ({measure} reference "
              f"measure), actions {A0.name}, {A1.name} (discrete), terminal reward "
              f"{Rs.name}; besides the joint density only the declared-Fixed evaluation "
              f"policy {name}(action, state); no free scalar; the registry lays the joint "
              f"density out in trajectory order",
              "functional: compiler.lower(DSL) == compiler.lower(the production two-stage "
              "policy-value target), up to bound-variable names")
    est = {"kind": "trajectory_policy_value",
           "stages": [[S0.name, A0.name, None], [S1.name, A1.name, Rs.name]],
           "policy": name, "state_measure": measure}
    return DslLift(spec_dict={"estimand": est,
                              "model": {"kind": model_kind,
                                        "observation": [r.name for r in regs]}},
                   outcome=Rs.name, indicator=A0.name, covariate=S0.name, nuisance="",
                   checks=checks, kind="trajectory_policy_value",
                   extra=(("policy", name),))


#: Why a three-stage problem is lifted only from the Markov model.
THREE_STAGE_MODEL_REFUSAL = (
    "a three-stage trajectory value lifts to 'trajectory_policy_value' only when its "
    "builder DECLARES Kallus and Uehara's Markov model M2 (model 'mdp'; "
    "mdp_dr_ope_model(horizon=3), whose efficient influence function is the "
    "per-stage projection onto M2's tangent space) with its stage record; a three-stage "
    "problem in the non-Markov model M1 is accepted by the typed kind directly (model "
    "'nmdp') but has no lift alignment, so it is not lifted")


def _lift_three_stage_policy_value(estimand, regs, head) -> DslLift:
    """Three stages: ``E_P[R · η_0 η_1 η_2]`` in Kallus and Uehara's MARKOV model M2.

    Model: the estimand must DECLARE M2 (``statistical_model == "M2"``, set by the MDP
    builder's default ``history="markov"``) with its stage record in the registration
    order: M2's factorisation, and so the typed model's tangent space, is generated from
    that record. Roles: the registration order ``(S_0, A_0, S_1, A_1, S_2, A_2, R)``
    (checked by :meth:`TrajectoryCoordinates.check_registry`); the actions discrete, the
    reward continuous, the three states of one kind. Functional: the production builder
    (:func:`autoeif.policy_targets.trajectory_policy_value_target`) must lower to the
    DSL functional, up to bound-variable names.
    """
    from ._pipeline.compiler import lower
    from .dsl import RV
    from .mdp._coordinates import CoordinateContractError, TrajectoryCoordinates
    from .policy_targets import trajectory_policy_value_target
    from .symbols import is_continuous

    if getattr(estimand, "statistical_model", "") != "M2":
        raise LiftRefused(THREE_STAGE_MODEL_REFUSAL)
    record = getattr(estimand, "trajectory", None)
    if record is None or tuple(record.joint_order) != tuple(r.name for r in regs):
        raise LiftRefused(
            "the estimand declares the Markov model M2 without a stage record in the "
            "registration order (" + ", ".join(r.name for r in regs) + "); M2's "
            "factorisation, and so its tangent space, is generated from that record")
    S0, A0, S1, A1, S2, A2, Rs = regs
    if any(is_continuous(a) for a in (A0, A1, A2)) or not is_continuous(Rs):
        raise LiftRefused(f"the registration order ({', '.join(r.name for r in regs)}) is "
                          f"not (state, action, state, action, state, action, reward) with "
                          f"discrete actions and a continuous reward")
    if len({is_continuous(x) for x in (S0, S1, S2)}) != 1:
        raise LiftRefused(f"the states {S0.name}, {S1.name}, {S2.name} have different "
                          f"reference measures; the kind takes one state measure")
    rv = {x: RV(x.name, continuous=is_continuous(x)) for x in regs}
    try:
        TrajectoryCoordinates.from_lists([rv[S0], rv[S1], rv[S2]], [rv[A0], rv[A1], rv[A2]],
                                         rv[Rs]).check_registry([r.name for r in regs])
        built = trajectory_policy_value_target(
            ((rv[S0], rv[A0]), (rv[S1], rv[A1]), (rv[S2], rv[A2])), rv[Rs], head)
    except (CoordinateContractError, ValueError) as exc:
        raise LiftRefused(f"the production three-stage builder does not apply: {exc}") \
            from exc
    if _alpha_normal(lower(built)) != _alpha_normal(lower(estimand.expr)):
        raise LiftRefused("compiler.lower(DSL) differs from compiler.lower(the production "
                          "three-stage policy-value target) in the registration order")
    name = head.__name__
    measure = "lebesgue" if is_continuous(S0) else "counting"
    checks = ("model: the estimand declares Kallus and Uehara's Markov model M2 "
              "(statistical_model = 'M2', the MDP builder's history='markov') with its stage "
              "record in the registration order; the typed model 'mdp' generates M2's "
              "factorisation from that order",
              f"structure: three stages, states {S0.name}, {S1.name}, {S2.name} ({measure} "
              f"reference measure), actions {A0.name}, {A1.name}, {A2.name} (discrete), "
              f"terminal reward {Rs.name}; besides the joint density only the "
              f"declared-Fixed evaluation policy {name}(action, state); no free scalar; the "
              f"registry lays the joint density out in trajectory order",
              "functional: compiler.lower(DSL) == compiler.lower(the production three-stage "
              "policy-value target), up to bound-variable names")
    est = {"kind": "trajectory_policy_value",
           "stages": [[S0.name, A0.name, None], [S1.name, A1.name, None],
                      [S2.name, A2.name, Rs.name]],
           "policy": name, "state_measure": measure}
    return DslLift(spec_dict={"estimand": est,
                              "model": {"kind": "mdp",
                                        "observation": [r.name for r in regs]}},
                   outcome=Rs.name, indicator=A0.name, covariate=S0.name, nuisance="",
                   checks=checks, kind="trajectory_policy_value",
                   extra=(("policy", name),))


def _lift_discounted_value(estimand) -> DslLift:
    """``(1 − γ) ∫ ν0 Σ_a π_e q_P``, ``q_P = T_P(q_P)`` -- the discounted value.

    Structure: a :class:`~autoeif.fixed_point.DiscountedValueEstimand` whose reward is
    a COORDINATE (Kallus and Uehara's observed reward r), whose policy and initial law
    are declared :class:`~autoeif.dsl.Fixed` objects of arity two and one, with the
    Kallus and Uehara's normalisation ``1 − γ``, γ an exact rational in ``[0, 1)`` or a declared
    symbol, the derivation's default names, and exactly the four registered
    coordinates (state, action, reward, next state) in that order -- the joint
    density's argument order. Its declared model (``M3`` or ``M3b``) becomes the typed
    model, Kallus and Uehara's Definition 3 factors with declared parents and declared conditional
    independence. Functional: the typed kind's builder (the same class, built from the
    lifted spec's fields in this registry) lowers to the same target and the same
    Bellman operator, up to bound-variable names.
    """
    from ._pipeline.compiler import lower
    from .dsl import RV
    from .fixed_point import (
        DEFAULT_HEADS,
        ONE_MINUS_GAMMA,
        DiscountedValueEstimand,
        _head_of,
        lowered_bellman,
    )
    from .provenance import fixed_atoms, is_fixed_atom
    from .symbols import all_nuisance_atoms, all_rvs, is_continuous

    if not isinstance(estimand, DiscountedValueEstimand):
        raise LiftRefused("not a DiscountedValueEstimand (the discounted value through its "
                          "Bellman fixed point)")
    regs = list(all_rvs())
    S, A, Sn = (estimand.state.symbol(), estimand.action.symbol(),
                estimand.next_state.symbol())
    R = sp.sympify(estimand.reward)
    if not (isinstance(R, sp.Symbol) and R in regs):
        raise LiftRefused(f"the reward {R} is not a coordinate: the typed kind's reward is "
                          f"the observed reward r of the transition")
    if [x.name for x in regs] != [S.name, A.name, R.name, Sn.name]:
        raise LiftRefused(f"the problem registers {[x.name for x in regs]}; the typed kind "
                          f"observes exactly the transition ({S}, {A}, {R}, {Sn}), registered "
                          f"in that order")
    if is_continuous(A) or not is_continuous(R) or is_continuous(S) != is_continuous(Sn):
        raise LiftRefused("the action must be discrete, the reward continuous and the two "
                          "states of one modality")
    pe, nu0 = _head_of(estimand.policy), _head_of(estimand.initial_law)
    nuis = {getattr(n, "__name__", None) for n in all_nuisance_atoms()}
    for head, arity, role in ((pe, 2, "evaluation policy"), (nu0, 1, "initial law")):
        if head.__name__ in nuis or not is_fixed_atom(head) \
                or fixed_atoms()[head].arity != arity:
            raise LiftRefused(f"the {role} {head.__name__!r} is not a declared Fixed object of "
                              f"arity {arity}: in Kallus and Uehara's model the {role} is known")
    if estimand.normalisation != ONE_MINUS_GAMMA:
        raise LiftRefused(f"the normalisation {estimand.normalisation} is not Kallus and "
                          f"Uehara's normalisation 1 − γ; the typed kind is the normalised "
                          f"value")
    if dict(estimand.heads) != dict(DEFAULT_HEADS):
        raise LiftRefused("the estimand renames the derivation's objects; the typed kind uses "
                          "the default names")
    g = sp.sympify(estimand.gamma)
    if g.is_Number:
        if not (g.is_Rational and 0 <= g < 1):
            raise LiftRefused(f"γ = {g} is not a rational in [0, 1)")
        gamma_field: Any = f"{g.p}/{g.q}" if g.q != 1 else str(g.p)
    elif isinstance(g, sp.Symbol) and estimand.gamma_declared_in_unit_interval:
        gamma_field = g.name
    else:
        raise LiftRefused(f"γ = {g} is neither a rational in [0, 1) nor a symbol declared there")
    built = DiscountedValueEstimand(
        state=RV(S.name, continuous=is_continuous(S)), action=RV(A.name, continuous=False),
        next_state=RV(Sn.name, continuous=is_continuous(Sn)), reward=R, policy=pe,
        initial_law=nu0, gamma=g,
        gamma_declared_in_unit_interval=estimand.gamma_declared_in_unit_interval,
        model=estimand.model)
    if _alpha_normal(lower(built.expr)) != _alpha_normal(lower(estimand.expr)):
        raise LiftRefused("the typed kind's target does not lower to this estimand's")
    if _alpha_normal(lowered_bellman(built)) != _alpha_normal(lowered_bellman(estimand)):
        raise LiftRefused("the typed kind's Bellman operator does not lower to this "
                          "estimand's")
    measure = "lebesgue" if is_continuous(S) else "counting"
    known = "known" if estimand.model == "M3b" else "unrestricted"
    obs = [S.name, A.name, R.name, Sn.name]
    checks = (
        f"structure: the discounted value of the declared-Fixed policy {pe.__name__}(action, "
        f"state) from the declared-Fixed initial law {nu0.__name__}, reward the coordinate "
        f"{R}, γ = {gamma_field}, Kallus and Uehara's normalisation 1 − γ; the registry is the "
        f"transition ({', '.join(obs)}) in order ({measure} state reference measure); "
        f"model {estimand.model} as declared by the estimand",
        "functional: compiler.lower(target) and the lowered Bellman operator (v held) of "
        "the typed kind's estimand equal this estimand's, up to bound-variable names")
    est = {"kind": "discounted_policy_value", "state": S.name, "action": A.name,
           "reward": R.name, "next_state": Sn.name, "policy": pe.__name__,
           "initial_law": nu0.__name__, "gamma": gamma_field, "state_measure": measure}
    model = {"kind": "factorized", "observation": obs, "conditional_independence": "declared",
             "factors": [{"of": obs[0], "given": [], "status": known},
                         {"of": obs[1], "given": [obs[0]], "status": known},
                         {"of": obs[2], "given": obs[:2], "status": "unrestricted"},
                         {"of": obs[3], "given": obs[:2], "status": "unrestricted"}]}
    return DslLift(spec_dict={"estimand": est, "model": model}, outcome=R.name,
                   indicator=A.name, covariate=S.name, nuisance="", checks=checks,
                   kind="discounted_policy_value",
                   extra=(("initial_law", nu0.__name__), ("policy", pe.__name__)))


def _canon_conditioning(e: sp.Expr) -> sp.Expr:
    """Every ``Expectation`` with its conditioning arguments in one canonical order (the
    order of conditioning carries no meaning)."""
    from .symbols import Expectation as SymE

    def rw(n):
        return SymE(n.args[0], *sorted(n.args[1:], key=sp.default_sort_key))
    return e.replace(lambda n: isinstance(n, SymE) and len(n.args) > 2, rw)


def _align_two_stage_policy_value(lift, dsl_raw, dsl_bindings, typed_raw, out):
    """The DSL candidate -- the full-history two-stage REFOLDED output -- with each name the full-history
    stage rules introduced replaced by its definition (the definitions those rules state
    as their assumptions), minus the typed candidate, cancels to exactly 0.

    * ``ρ_0(a, s) = π^e(a, s)·f_0(s)/f_01(s, a)``, ``ρ_1(a1, s0, a0, s1) = π^e(a1, s1)·
      f_012(s0, a0, s1)/f_0123(s0, a0, s1, a1)``: ``π^e/π^b_t``, the heads found by the
      DSL derivation's density bindings (history-prefix marginals of one perturbed joint
      density);
    * ``Q_1(h) = E[R | H_a1 = h]``;
    * ``V_1(h) = E[R·ρ_1 | H_s1 = h] = f_012(h)·E[R·π^e(A1, s1)/f_0123(h, A1) | H_s1 = h]``;
    * ``Q_0(s0, a0) = E[V_1(s0, a0, S1) | S0 = s0, A0 = a0]``;
    * ``U(s0) = E[ρ_0·V_1 | S0 = s0]``;
    * ``psi = Ψ(P) = E[R·ρ_0·ρ_1]``: the typed derivation's centring atom, checked to be
      that expectation.
    """
    from .symbols import Expectation as SymE

    est = lift.spec_dict["estimand"]
    (s0, a0, _n), (s1, a1, r) = est["stages"]
    pol = est["policy"]
    order = [s0, a0, s1, a1, r]
    heads = {}
    for k in (1, 2, 3, 4):
        hits = [b for b in dsl_bindings.values()
                if tuple(b.coordinates) == tuple(order[:k])
                and tuple(b.integrated_out) == tuple(order[k:]) and b.base == "f"
                and b.perturbed]
        if len(hits) != 1:
            out["reason"] = (f"the DSL derivation's density bindings do not record exactly "
                             f"one marginal of the perturbed joint density over "
                             f"({', '.join(order[:k])})")
            return out
        heads[k] = sp.Function(hits[0].name)
    f0, f01, f012, f0123 = heads[1], heads[2], heads[3], heads[4]
    S0, A0, S1, A1, R = (sp.Symbol(n, real=True) for n in order)
    pe = sp.Function(pol)
    names = {n: sp.Function(n) for n in ("rho_0", "rho_1", "Q_1", "V_1", "Q_0", "U")}
    psi = sp.Symbol("psi")
    cents = [e for e in typed_raw.atoms(SymE) if len(e.args) == 1]
    flat = R * pe(A0, S0) * pe(A1, S1) * f0(S0) * f012(S0, A0, S1) / (f01(S0, A0)
                                                                      * f0123(S0, A0, S1, A1))
    if len(cents) != 1 or sp.cancel(cents[0].args[0] - flat) != 0:
        out["reason"] = (f"the typed candidate's centring atom is not E[{r}·ρ_0·ρ_1] "
                         f"(found {cents})")
        return out
    theta = cents[0]

    def g1(x0, y0, x1):
        """``E[R·π^e(A1, s1)/f_0123(s0, a0, s1, A1) | H_s1 = (s0, a0, s1)]``, each history
        coordinate pinned (a value) or free (the coordinate itself)."""
        cond = [c if v == c else sp.Eq(c, v) for c, v in ((S0, x0), (A0, y0), (S1, x1))]
        return SymE(R * pe(A1, x1) / f0123(x0, y0, x1, A1), *cond)

    def is_n(n, key, k):
        return isinstance(n, sp.Function) and n.func == names[key] and len(n.args) == k

    def unfold(e):
        e = e.replace(lambda n: is_n(n, "rho_0", 2),
                      lambda n: pe(n.args[0], n.args[1]) * f0(n.args[1])
                      / f01(n.args[1], n.args[0]))
        e = e.replace(lambda n: is_n(n, "rho_1", 4),
                      lambda n: pe(n.args[0], n.args[3]) * f012(*n.args[1:])
                      / f0123(*n.args[1:], n.args[0]))
        e = e.replace(lambda n: is_n(n, "Q_1", 4),
                      lambda n: SymE(R, *[sp.Eq(c, v) for c, v in zip((S0, A0, S1, A1),
                                                                       n.args)]))
        e = e.replace(lambda n: is_n(n, "V_1", 3),
                      lambda n: f012(*n.args) * g1(*n.args))
        e = e.replace(lambda n: is_n(n, "Q_0", 2),
                      lambda n: SymE(f012(n.args[0], n.args[1], S1) * g1(n.args[0], n.args[1], S1),
                                     sp.Eq(S0, n.args[0]), sp.Eq(A0, n.args[1])))
        e = e.replace(lambda n: is_n(n, "U", 1),
                      lambda n: f0(n.args[0]) * SymE(
                          f012(n.args[0], A0, S1) * pe(A0, n.args[0]) * g1(n.args[0], A0, S1)
                          / f01(n.args[0], A0), sp.Eq(S0, n.args[0])))
        return e.xreplace({psi: theta})

    out["identities"] += [
        f"ρ_0(a, s) = {pol}(a, s)·{f0.__name__}(s)/{f01.__name__}(s, a) and ρ_1(a1, s0, a0, "
        f"s1) = {pol}(a1, s1)·{f012.__name__}(s0, a0, s1)/{f0123.__name__}(s0, a0, s1, a1): "
        f"π^e/π^b_t, the heads verified against the DSL derivation's density bindings "
        f"(history-prefix marginals of one perturbed joint density)",
        f"Q_1(h) = E[{r} | {s0}, {a0}, {s1}, {a1} = h] (definition)",
        f"V_1(h) = E[{r}·ρ_1 | {s0}, {a0}, {s1} = h] = {f012.__name__}(h)·E[{r}·{pol}({a1}, "
        f"{s1})/{f0123.__name__}(h, {a1}) | h] (definition; linearity at the pinned history)",
        f"Q_0(s0, a0) = E[V_1({s0}, {a0}, {s1}) | {s0}, {a0} = (s0, a0)] (definition)",
        f"U(s0) = E[ρ_0·V_1 | {s0} = s0] (definition, sequential form)",
        f"psi = Ψ(P) = E[{r}·ρ_0·ρ_1] = the typed candidate's centring atom (checked)"]
    diff = sp.cancel(sp.together(_canon_conditioning(typed_raw)
                                 - _canon_conditioning(unfold(dsl_raw))))
    out["difference"] = str(diff)
    out["aligned"] = diff == 0
    if not out["aligned"]:
        out["reason"] = "the typed and DSL candidates differ under the definitions"
    return out


def _align_markov_two_stage(lift, dsl_raw, dsl_bindings, typed_raw, out):
    """The DSL candidate -- the Markov model's PROJECTED output -- with each
    name replaced by its definition, minus the typed candidate (the derived one
    projected by :mod:`autoeif.policy_projection`), cancels to exactly 0.

    The definitions are those of the full-history alignment (:func:`_align_two_stage_policy_value`)
    plus the Markov model's own statements, each an assumption string the DSL output
    carries: M2's almost-sure identities read at the observation's own history
    (``Q_1(s1, a1) = E[R | H_a1 = (S0*, A0*, s1, a1)]``, ``V_1(s1) = f_012·g1`` at
    ``(S0*, A0*, s1)``: the Markov reading equals the full-history one almost surely in
    M2, and the typed candidate keeps the full-history objects), and the projection's
    ``μ_1(s1, a1) = E[ρ_0·ρ_1 | S1 = s1, A1 = a1]`` (Kallus and Uehara, Table 4) with ``ρ_t`` the full-history
    density ratios (the typed ``μ_1`` node). The equality is therefore one of the
    candidates the Markov model identifies -- the typed certificate proves its claim
    about the typed candidate, which this alignment ties to the DSL derivation's output under
    those stated readings.
    """
    from .symbols import Expectation as SymE

    est = lift.spec_dict["estimand"]
    (s0, a0, _n), (s1, a1, r) = est["stages"]
    pol = est["policy"]
    order = [s0, a0, s1, a1, r]
    heads = {}
    for k in (1, 2, 3, 4):
        hits = [b for b in dsl_bindings.values()
                if tuple(b.coordinates) == tuple(order[:k])
                and tuple(b.integrated_out) == tuple(order[k:]) and b.base == "f"
                and b.perturbed]
        if len(hits) != 1:
            out["reason"] = (f"the DSL derivation's density bindings do not record exactly "
                             f"one marginal of the perturbed joint density over "
                             f"({', '.join(order[:k])})")
            return out
        heads[k] = sp.Function(hits[0].name)
    f0, f01, f012, f0123 = heads[1], heads[2], heads[3], heads[4]
    S0, A0, S1, A1, R = (sp.Symbol(n, real=True) for n in order)
    S0s, A0s = (sp.Symbol(f"{n}_star", real=True) for n in (s0, a0))
    pe = sp.Function(pol)
    names = {n: sp.Function(n) for n in ("rho_0", "mu_1", "Q_1", "V_1", "Q_0", "U")}
    psi = sp.Symbol("psi")
    typed = typed_raw
    cents = [e for e in typed.atoms(SymE) if len(e.args) == 1]
    flat = R * pe(A0, S0) * pe(A1, S1) * f0(S0) * f012(S0, A0, S1) / (f01(S0, A0)
                                                                      * f0123(S0, A0, S1, A1))
    if len(cents) != 1 or sp.cancel(cents[0].args[0] - flat) != 0:
        out["reason"] = (f"the typed candidate's centring atom is not E[{r}·ρ_0·ρ_1] "
                         f"(found {cents})")
        return out
    theta = cents[0]
    lam1 = (pe(A0, S0) * f0(S0) / f01(S0, A0)) * (pe(A1, S1) * f012(S0, A0, S1)
                                                  / f0123(S0, A0, S1, A1))

    def g1(x0, y0, x1):
        cond = [c if v == c else sp.Eq(c, v) for c, v in ((S0, x0), (A0, y0), (S1, x1))]
        return SymE(R * pe(A1, x1) / f0123(x0, y0, x1, A1), *cond)

    def is_n(n, key, k):
        return isinstance(n, sp.Function) and n.func == names[key] and len(n.args) == k

    def unfold(e):
        e = e.replace(lambda n: is_n(n, "rho_0", 2),
                      lambda n: pe(n.args[0], n.args[1]) * f0(n.args[1])
                      / f01(n.args[1], n.args[0]))
        e = e.replace(lambda n: is_n(n, "mu_1", 2),
                      lambda n: SymE(lam1, sp.Eq(S1, n.args[0]), sp.Eq(A1, n.args[1])))
        e = e.replace(lambda n: is_n(n, "Q_1", 2),
                      lambda n: SymE(R, sp.Eq(S0, S0s), sp.Eq(A0, A0s),
                                     sp.Eq(S1, n.args[0]), sp.Eq(A1, n.args[1])))
        e = e.replace(lambda n: is_n(n, "V_1", 1),
                      lambda n: f012(S0s, A0s, n.args[0]) * g1(S0s, A0s, n.args[0]))
        e = e.replace(lambda n: is_n(n, "Q_0", 2),
                      lambda n: SymE(f012(n.args[0], n.args[1], S1) * g1(n.args[0], n.args[1], S1),
                                     sp.Eq(S0, n.args[0]), sp.Eq(A0, n.args[1])))
        e = e.replace(lambda n: is_n(n, "U", 1),
                      lambda n: f0(n.args[0]) * SymE(
                          f012(n.args[0], A0, S1) * pe(A0, n.args[0]) * g1(n.args[0], A0, S1)
                          / f01(n.args[0], A0), sp.Eq(S0, n.args[0])))
        return e.xreplace({psi: theta})

    out["identities"] += [
        f"ρ_0(a, s) = {pol}(a, s)·{f0.__name__}(s)/{f01.__name__}(s, a): π^e/π^b_0, the heads "
        f"verified against the DSL derivation's density bindings",
        f"μ_1(s1, a1) = E[ρ_0·ρ_1 | {s1} = s1, {a1} = a1] with ρ_1 = {pol}({a1}, {s1})·"
        f"{f012.__name__}/{f0123.__name__} the FULL-HISTORY ratio. The projection's "
        f"definition (Kallus and Uehara's μ_t = E[λ_t | s_t, a_t]) is stated with the DSL output's "
        f"Markov ratio ρ_1({a1}, {s1}); the two ratios agree almost surely only through "
        f"M2's policy clause (π^b_1 reads {s1} alone -- the DSL output's own "
        f"almost-sure identity); without that clause only the ratio lemma (the two "
        f"cumulative ratios have the same conditional mean given ({s1}, {a1})) would "
        f"equate the two μ_1, and it is not formalised. The alignment rests on the "
        f"policy clause; it does not check it",
        f"Q_1(s1, a1) = E[{r} | {s0}, {a0}, {s1}, {a1} = ({s0}*, {a0}*, s1, a1)] (M2's "
        f"almost-sure identity, the DSL output's own assumption, read at the observation's "
        f"history)",
        f"V_1(s1) = {f012.__name__}·E[{r}·{pol}({a1}, {s1})/{f0123.__name__} | "
        f"{s0}, {a0}, {s1} = ({s0}*, {a0}*, s1)] (M2's almost-sure identity, as above)",
        f"Q_0(s0, a0) = E[V_1 | {s0}, {a0} = (s0, a0)] and U(s0) = E[ρ_0·V_1 | {s0} = s0] "
        f"(definitions, full-history V_1 inside the averages)",
        f"psi = Ψ(P) = E[{r}·ρ_0·ρ_1] = the typed candidate's centring atom (checked)"]
    # The typed candidate is the canonical IR's rendering (the projection is built on
    # the IR); the unfolded DSL output is brought into the same rendering through the
    # same translation the pipeline applies (from_sympy, then to_sympy), so the two are
    # compared in one canonical spelling of every conditional expectation.
    from .ir import from_sympy, to_sympy

    try:
        dsl_typed = to_sympy(from_sympy(
            unfold(dsl_raw), nuisance_names={pol}, param_names=(),
            density_names={f"f_{n}": n for n in order}, density_bindings=dsl_bindings))
    except Exception as exc:  # noqa: BLE001 -- an untranslatable unfolding is not aligned
        out["reason"] = (f"the unfolded DSL candidate has no canonical-IR form "
                         f"({type(exc).__name__}: {exc})")
        return out
    diff = sp.cancel(sp.together(_canon_conditioning(typed) - _canon_conditioning(dsl_typed)))
    out["difference"] = str(diff)
    out["aligned"] = diff == 0
    if not out["aligned"]:
        out["reason"] = "the typed and DSL candidates differ under the definitions"
    return out


def _align_markov_three_stage(lift, dsl_raw, dsl_bindings, typed_raw, out):
    """The DSL candidate -- the Markov model's PROJECTED output at three
    stages -- with each name replaced by its definition, minus the typed candidate (the
    derived one projected by :func:`autoeif.policy_projection.project_three_stage_markov`),
    cancels to exactly 0.

    The definitions are the assumption strings the DSL output carries: the stage-generic
    rules' definitions (the importance-weighted spellings where the derivation averages
    two stages back in one step: ``Q_0(s0, a0) = E[R·ρ_1·ρ_2 | S0, A0]``, ``U(s0) =
    E[R·ρ_0·ρ_1·ρ_2 | S0]``), M2's almost-sure identities read at the observation's own
    history (``Q_2(s2, a2) = E[R | H_a2 = (S0*, A0*, S1*, A1*, s2, a2)]``, ``V_2``,
    ``Q_1``, ``V_1`` likewise: the Markov reading equals the full-history one almost
    surely in M2, and the typed candidate keeps the full-history objects), and the
    projection's ``μ_t(s_t, a_t) = E[ρ_0⋯ρ_t | S_t = s_t, A_t = a_t]`` (Kallus and Uehara, Table 4)
    with ``ρ_t`` the full-history density ratios (the typed ``μ_t`` nodes). As at two stages,
    the equality rests on those stated readings; it does not check M2's clauses.
    """
    from .symbols import Expectation as SymE

    est = lift.spec_dict["estimand"]
    (s0, a0, _n0), (s1, a1, _n1), (s2, a2, r) = est["stages"]
    pol = est["policy"]
    order = [s0, a0, s1, a1, s2, a2, r]
    heads = {}
    for k in range(1, 7):
        hits = [b for b in dsl_bindings.values()
                if tuple(b.coordinates) == tuple(order[:k])
                and tuple(b.integrated_out) == tuple(order[k:]) and b.base == "f"
                and b.perturbed]
        if len(hits) != 1:
            out["reason"] = (f"the DSL derivation's density bindings do not record exactly "
                             f"one marginal of the perturbed joint density over "
                             f"({', '.join(order[:k])})")
            return out
        heads[k] = sp.Function(hits[0].name)
    f0, f01, f012, f0123, f01234, f012345 = (heads[k] for k in range(1, 7))
    S0, A0, S1, A1, S2, A2, R = (sp.Symbol(n, real=True) for n in order)
    S0s, A0s, S1s, A1s = (sp.Symbol(f"{n}_star", real=True) for n in (s0, a0, s1, a1))
    pe = sp.Function(pol)
    names = {n: sp.Function(n) for n in ("rho_0", "mu_1", "mu_2", "Q_2", "V_2", "Q_1",
                                         "V_1", "Q_0", "U")}
    psi = sp.Symbol("psi")
    eta0 = pe(A0, S0) * f0(S0) / f01(S0, A0)
    eta1 = pe(A1, S1) * f012(S0, A0, S1) / f0123(S0, A0, S1, A1)
    eta2 = pe(A2, S2) * f01234(S0, A0, S1, A1, S2) / f012345(S0, A0, S1, A1, S2, A2)
    cents = [e for e in typed_raw.atoms(SymE) if len(e.args) == 1]
    if len(cents) != 1 or sp.cancel(cents[0].args[0] - R * eta0 * eta1 * eta2) != 0:
        out["reason"] = (f"the typed candidate's centring atom is not E[{r}·ρ_0·ρ_1·ρ_2] "
                         f"(found {cents})")
        return out
    theta = cents[0]
    lam1, lam2 = eta0 * eta1, eta0 * eta1 * eta2

    def cond(pairs):
        return [c if v == c else sp.Eq(c, v) for c, v in pairs]

    def g2(x0, y0, x1, y1, x2):
        return SymE(R * pe(A2, x2) / f012345(x0, y0, x1, y1, x2, A2),
                    *cond(((S0, x0), (A0, y0), (S1, x1), (A1, y1), (S2, x2))))

    def g1(x0, y0, x1):
        return SymE(g2(x0, y0, x1, A1, S2) * f01234(x0, y0, x1, A1, S2) * pe(A1, x1)
                    / f0123(x0, y0, x1, A1), *cond(((S0, x0), (A0, y0), (S1, x1))))

    def is_n(n, key, k):
        return isinstance(n, sp.Function) and n.func == names[key] and len(n.args) == k

    def unfold(e):
        e = e.replace(lambda n: is_n(n, "rho_0", 2),
                      lambda n: pe(n.args[0], n.args[1]) * f0(n.args[1])
                      / f01(n.args[1], n.args[0]))
        e = e.replace(lambda n: is_n(n, "mu_1", 2),
                      lambda n: SymE(lam1, sp.Eq(S1, n.args[0]), sp.Eq(A1, n.args[1])))
        e = e.replace(lambda n: is_n(n, "mu_2", 2),
                      lambda n: SymE(lam2, sp.Eq(S2, n.args[0]), sp.Eq(A2, n.args[1])))
        e = e.replace(lambda n: is_n(n, "Q_2", 2),
                      lambda n: SymE(R, sp.Eq(S0, S0s), sp.Eq(A0, A0s), sp.Eq(S1, S1s),
                                     sp.Eq(A1, A1s), sp.Eq(S2, n.args[0]),
                                     sp.Eq(A2, n.args[1])))
        e = e.replace(lambda n: is_n(n, "V_2", 1),
                      lambda n: f01234(S0s, A0s, S1s, A1s, n.args[0])
                      * g2(S0s, A0s, S1s, A1s, n.args[0]))
        e = e.replace(lambda n: is_n(n, "Q_1", 2),
                      lambda n: SymE(f01234(S0s, A0s, n.args[0], n.args[1], S2)
                                     * g2(S0s, A0s, n.args[0], n.args[1], S2),
                                     sp.Eq(S0, S0s), sp.Eq(A0, A0s), sp.Eq(S1, n.args[0]),
                                     sp.Eq(A1, n.args[1])))
        e = e.replace(lambda n: is_n(n, "V_1", 1),
                      lambda n: f012(S0s, A0s, n.args[0]) * g1(S0s, A0s, n.args[0]))
        e = e.replace(lambda n: is_n(n, "Q_0", 2),
                      lambda n: SymE((R * eta1 * eta2).xreplace({S0: n.args[0], A0: n.args[1]}),
                                     sp.Eq(S0, n.args[0]), sp.Eq(A0, n.args[1])))
        e = e.replace(lambda n: is_n(n, "U", 1),
                      lambda n: f0(n.args[0]) * SymE(
                          (R * lam2 / f0(S0)).xreplace({S0: n.args[0]}),
                          sp.Eq(S0, n.args[0])))
        return e.xreplace({psi: theta})

    out["identities"] += [
        f"ρ_0(a, s) = {pol}(a, s)·{f0.__name__}(s)/{f01.__name__}(s, a): π^e/π^b_0, the heads "
        f"verified against the DSL derivation's density bindings",
        f"μ_t(s_t, a_t) = E[ρ_0⋯ρ_t | S_t = s_t, A_t = a_t] (t = 1, 2) with ρ_1, ρ_2 the "
        f"FULL-HISTORY ratios {pol}·{f012.__name__}/{f0123.__name__} and "
        f"{pol}·{f01234.__name__}/{f012345.__name__}. The projection's definition (Kallus and "
        f"Uehara's μ_t = E[λ_t | s_t, a_t]) is stated with the DSL output's Markov ratios ρ_t(a_t, "
        f"s_t); the two agree almost surely only through M2's policy clauses (π^b_t reads "
        f"s_t alone -- the DSL output's own almost-sure identities). The alignment "
        f"rests on those clauses; it does not check them",
        f"Q_2(s2, a2) = E[{r} | H_a2 = ({s0}*, {a0}*, {s1}*, {a1}*, s2, a2)], V_2(s2) = "
        f"{f01234.__name__}·E[{r}·{pol}({a2}, s2)/{f012345.__name__} | H_s2 = ({s0}*, {a0}*, "
        f"{s1}*, {a1}*, s2)], Q_1(s1, a1) = E[V_2 | H_a1 = ({s0}*, {a0}*, s1, a1)], V_1(s1) = "
        f"E[ρ_1·V_2 | H_s1 = ({s0}*, {a0}*, s1)] (M2's almost-sure identities, the DSL "
        f"output's own assumptions, read at the observation's history)",
        f"Q_0(s0, a0) = E[{r}·ρ_1·ρ_2 | {s0}, {a0} = (s0, a0)] and U(s0) = E[{r}·ρ_0·ρ_1·ρ_2 "
        f"| {s0} = s0] (the stage rules' importance-weighted spellings, stated with them; "
        f"the tower property)",
        f"psi = Ψ(P) = E[{r}·ρ_0·ρ_1·ρ_2] = the typed candidate's centring atom (checked)"]
    from .ir import from_sympy, to_sympy

    try:
        dsl_typed = to_sympy(from_sympy(
            unfold(dsl_raw), nuisance_names={pol}, param_names=(),
            density_names={f"f_{n}": n for n in order}, density_bindings=dsl_bindings))
    except Exception as exc:  # noqa: BLE001 -- an untranslatable unfolding is not aligned
        out["reason"] = (f"the unfolded DSL candidate has no canonical-IR form "
                         f"({type(exc).__name__}: {exc})")
        return out
    diff = sp.cancel(sp.together(_canon_conditioning(typed_raw)
                                 - _canon_conditioning(dsl_typed)))
    out["difference"] = str(diff)
    out["aligned"] = diff == 0
    if not out["aligned"]:
        out["reason"] = "the typed and DSL candidates differ under the definitions"
    return out


def _align_policy_value(lift, dsl_raw, dsl_bindings, typed_raw, out):
    """The DSL candidate -- the one-stage REFOLDED output -- with each name the stage-generic
    rules introduced replaced by its definition (the definitions those rules state as
    their assumptions), minus the typed candidate, cancels to exactly 0.

    * ``ρ_0(a, s) = π^e(a, s)·f_S(s)/f_{S,A}(s, a)``: ``π^e/π^b`` with ``π^b`` the
      ratio of the two marginals, the heads found by the DSL derivation's own density
      bindings (the (state, action) and state marginals of one perturbed joint density);
    * ``Q(s, a) = E[R | S = s, A = a]``;
    * ``U(s) = E[R·ρ_0(A, s) | S = s] = f_S(s)·E[R·π^e(A, s)/f_{S,A}(s, A) | S = s]``
      (linearity at the pinned state);
    * ``psi = Ψ(P) = E[R·ρ_0]``: the typed derivation's centring atom, checked to be
      that expectation by the tower property and pulling out the state's own factor.
    """
    from .symbols import Expectation as SymE

    est = lift.spec_dict["estimand"]
    if len(est["stages"]) == 3 and lift.spec_dict["model"]["kind"] == "mdp":
        return _align_markov_three_stage(lift, dsl_raw, dsl_bindings, typed_raw, out)
    if len(est["stages"]) == 2 and lift.spec_dict["model"]["kind"] == "mdp":
        return _align_markov_two_stage(lift, dsl_raw, dsl_bindings, typed_raw, out)
    if len(est["stages"]) == 2:
        return _align_two_stage_policy_value(lift, dsl_raw, dsl_bindings, typed_raw, out)
    (s, a, r), = est["stages"]
    pol = est["policy"]
    b_sa = [b for b in dsl_bindings.values()
            if tuple(b.coordinates) == (s, a) and set(b.integrated_out) == {r}
            and b.base == "f" and b.perturbed]
    b_s = [b for b in dsl_bindings.values()
           if tuple(b.coordinates) == (s,) and set(b.integrated_out) == {a, r}
           and b.base == "f" and b.perturbed]
    if len(b_sa) != 1 or len(b_s) != 1:
        out["reason"] = (f"the DSL derivation's density bindings do not record exactly one "
                         f"({s}, {a}) and one {s} marginal of the perturbed joint density")
        return out
    fSA, fS = sp.Function(b_sa[0].name), sp.Function(b_s[0].name)
    S, A, R = (sp.Symbol(n, real=True) for n in (s, a, r))
    pe = sp.Function(pol)
    rho0, Q, U, psi = sp.Function("rho_0"), sp.Function("Q"), sp.Function("U"), sp.Symbol("psi")
    cents = [e for e in typed_raw.atoms(SymE) if len(e.args) == 1]
    if len(cents) != 1:
        out["reason"] = "the typed candidate does not carry exactly one centring expectation"
        return out
    theta = cents[0]
    body = theta.args[0]
    inner = [f for f in sp.Mul.make_args(body) if isinstance(f, SymE)]
    rest = sp.Mul(*[f for f in sp.Mul.make_args(body) if not isinstance(f, SymE)])
    flat = R * pe(A, S) * fS(S) / fSA(S, A)
    if not (len(inner) == 1 and inner[0].args[1:] == (S,)
            and rest.free_symbols <= {S} and not rest.has(SymE)
            and sp.cancel(inner[0].args[0] * rest - flat) == 0):
        out["reason"] = (f"the typed candidate's centring atom {theta} is not E[{r}·ρ_0] by "
                         f"the tower property")
        return out

    def unfold(e):
        e = e.replace(lambda n: isinstance(n, sp.Function) and n.func == rho0 and len(n.args) == 2,
                      lambda n: pe(n.args[0], n.args[1]) * fS(n.args[1]) / fSA(n.args[1], n.args[0]))
        e = e.replace(lambda n: isinstance(n, sp.Function) and n.func == Q and len(n.args) == 2,
                      lambda n: SymE(R, sp.Eq(S, n.args[0]), sp.Eq(A, n.args[1])))
        e = e.replace(lambda n: isinstance(n, sp.Function) and n.func == U and len(n.args) == 1,
                      lambda n: fS(n.args[0]) * SymE(R * pe(A, n.args[0]) / fSA(n.args[0], A),
                                                     sp.Eq(S, n.args[0])))
        return e.xreplace({psi: theta})

    out["identities"] += [
        f"ρ_0(a, s) = {pol}(a, s)·{fS.__name__}(s)/{fSA.__name__}(s, a): π^e/π^b with π^b = "
        f"{fSA.__name__}/{fS.__name__}, the heads verified against the DSL derivation's density "
        f"bindings (the ({s}, {a}) and {s} marginals of one perturbed joint density)",
        f"Q(s, a) = E[{r} | {s} = s, {a} = a] (definition)",
        f"U(s) = E[{r}·ρ_0({a}, s) | {s} = s] = {fS.__name__}(s)·E[{r}·{pol}({a}, s)/"
        f"{fSA.__name__}(s, {a}) | {s} = s] (definition; linearity at the pinned state)",
        f"psi = Ψ(P) = E[{r}·ρ_0] = the typed candidate's centring atom {theta} (tower "
        f"property and pull-out of the state's own factor, checked)"]
    diff = sp.cancel(sp.together(typed_raw - unfold(dsl_raw)))
    out["difference"] = str(diff)
    out["aligned"] = diff == 0
    if not out["aligned"]:
        out["reason"] = "the typed and DSL candidates differ under the definitions"
    return out


def _lift_cox_score_root(estimand) -> DslLift:
    """``w`` solving ``E[Δ (X − S1(T; w)/S0(T; w))] = 0`` -- the Cox score root.

    Structure: an ``ImplicitEstimand`` over three registered DISCRETE coordinates
    whose parameter is a POSITIVE scalar (the hazard ratio ``w = e^β``) that is
    not a coordinate. Functional: of the six ways to cast the coordinates as
    (time, event, covariate), the production builder
    (:func:`autoeif.survival_targets.cox_score_root_target`) must lower to the DSL
    equation for EXACTLY one, up to bound-variable names. The builder's nuisances
    are registered inside a registry snapshot, so the caller's problem is
    untouched; a role assignment whose ``S0``/``S1`` differ from the DSL problem's own
    registered ones is refused by the registry itself.
    """
    import itertools

    from . import symbols
    from ._pipeline.compiler import lower
    from .dsl import ImplicitEstimand
    from .survival_targets import cox_score_root_target
    from .symbols import all_rvs, is_continuous

    if not isinstance(estimand, ImplicitEstimand):
        raise LiftRefused("not an ImplicitEstimand (an estimating-equation root)")
    w = estimand.parameter
    if not (isinstance(w, sp.Symbol) and w.is_positive):
        raise LiftRefused("the parameter is not a declared positive scalar (the hazard "
                          "ratio w = e^β)")
    regs = list(all_rvs())
    if len(regs) != 3 or any(is_continuous(r) for r in regs) or w in set(regs):
        raise LiftRefused(f"the problem registers {[r.name for r in regs]}; the kind has "
                          f"three discrete coordinates (time, event, covariate)")
    try:
        target = _alpha_normal(lower(estimand.equation))
    except Exception as exc:  # noqa: BLE001 -- an equation that does not lower is not ours
        raise LiftRefused(f"the equation does not lower: {exc}") from None
    hits = []
    for T, D, X in itertools.permutations(regs):
        snap = symbols._snapshot_state()
        try:
            built, _ = cox_score_root_target(T, D, X, w)
            lowered = _alpha_normal(lower(built.equation))
        except Exception:  # noqa: BLE001 -- a role assignment the registry refuses
            continue
        finally:
            symbols._restore_state(snap)
        if lowered == target:
            hits.append((T, D, X))
    if len(hits) != 1:
        raise LiftRefused(f"{len(hits)} role assignments lower to the DSL equation; "
                          f"exactly one is required")
    (T, D, X), = hits
    checks = (f"structure: an ImplicitEstimand over discrete time {T.name}, event "
              f"{D.name} and covariate {X.name}; parameter {w} positive (w = e^β)",
              "functional: compiler.lower(DSL equation) == compiler.lower(the production "
              "Cox score) for exactly one of six role assignments, up to bound-variable "
              "names")
    est = {"kind": "cox_score_root", "time": T.name, "event": D.name,
           "covariate": X.name, "parameter": w.name}
    return DslLift(spec_dict={"estimand": est,
                              "model": {"kind": "nonparametric",
                                        "observation": [r.name for r in regs]}},
                   outcome=D.name, indicator=X.name, covariate=T.name, nuisance="",
                   checks=checks, kind="cox_score_root",
                   extra=tuple(sorted({"time": T.name, "event": D.name,
                                       "covariate": X.name,
                                       "parameter": w.name}.items())))


def _align_cox_score_root(lift, dsl_raw, typed_raw, out):
    """The DSL candidate closed by the SAME function the typed pipeline used
    (:func:`autoeif.survival_targets.close_cox_score_root`), with the DSL problem's own
    registered ``S0``/``S1``, minus the typed candidate, cancels to exactly 0."""
    from .survival_targets import close_cox_score_root
    from .symbols import all_nuisance_atoms, all_rvs

    ex = dict(lift.extra)
    regs = {r.name: r for r in all_rvs()}
    w = next((s for s in dsl_raw.free_symbols if s.name == ex["parameter"]), None)
    if w is None or not {ex["time"], ex["event"], ex["covariate"]} <= set(regs):
        out["reason"] = "the DSL candidate does not carry the lifted coordinates"
        return out
    nuis = [n for n in all_nuisance_atoms().values() if n.name in ("S0", "S1")]
    try:
        closed = close_cox_score_root(dsl_raw, regs[ex["time"]], regs[ex["event"]],
                                      regs[ex["covariate"]], w, nuis)
    except ValueError as exc:
        out["reason"] = f"the DSL candidate does not close: {exc}"
        return out
    diff = sp.cancel(sp.together(_by_name(closed) - _by_name(typed_raw)))
    out["difference"] = str(diff)
    out["aligned"] = diff == 0
    out["identities"].append("the risk-set compensator and S2 named by their definitions "
                             "(held_family) -- the same closure on both sides")
    if not out["aligned"]:
        out["reason"] = "the typed and DSL candidates differ under the closure"
    return out


def _cox_operator_signature(score, op) -> Tuple[sp.Expr, ...]:
    """What a Cox score operator DOES, as comparable expressions: the θ-score, B a for a
    generic direction, the adjoint of the score, the information inverse of a generic
    function, the efficient score and the efficient information -- each with its
    integration variables renamed by position and its free symbols by name only."""
    a, g = sp.Function("a_dir"), sp.Function("g_dir")
    eff = op.efficient_score(score)
    parts = (score, op.apply(a(op.s)), op.adjoint_apply(score), op.info_inv_apply(g(op.s)),
             eff, op.efficient_information(eff))
    return tuple(_by_name(_alpha_normal(sp.sympify(x))) for x in parts)


def _lift_cox_ph_score_operator(estimand) -> DslLift:
    """θ of van der Vaart's Cox model through the score operator.

    Structure: an ``EfficientScoreEstimand`` whose ``nuisance_score_operator`` is
    exactly :class:`~autoeif.tangent.operators.cox.CoxScoreOperator` (no subclass:
    a subclass may change what the operator does), with the default names of the
    cumulative hazard and the risk-set moments, whose parameter is the operator's
    ``θ``, over three registered coordinates (a continuous time and a discrete event
    among them), and whose declared tangent space is the operator's own range.
    Operator: of the six ways to cast the coordinates as (time, event, covariate),
    the production builder (:func:`autoeif.survival_targets.cox_score_operator_target`)
    must declare the same θ-score and an operator that does the same thing -- B a,
    B*ℓ̇, (B*B)⁻¹, the efficient score and information, compared as expressions up to
    bound-variable names -- for EXACTLY one. There is no lowered functional to
    compare: this route composes declared operator equations and differentiates
    nothing, so the declarations themselves are what is compared.
    """
    import itertools

    from . import symbols
    from .dsl import EfficientScoreEstimand
    from .spec import COX_OPERATOR_BUILDER_NAMES
    from .survival_targets import cox_score_operator_target
    from .symbols import all_rvs, is_continuous
    from .tangent.operators.cox import CoxScoreOperator

    if not isinstance(estimand, EfficientScoreEstimand):
        raise LiftRefused("not an EfficientScoreEstimand (a score with a nuisance tangent "
                          "space)")
    op = estimand.nuisance_score_operator
    if type(op) is not CoxScoreOperator:
        raise LiftRefused("its nuisance score operator is not exactly the Cox model's "
                          "CoxScoreOperator")
    if getattr(estimand, "nuisance_stationary_operator", None) is not None:
        raise LiftRefused("it also declares a stationary-distribution operator")
    th = estimand.parameter
    if not isinstance(th, sp.Symbol) or op.theta != th:
        raise LiftRefused("its parameter is not the score operator's own scalar θ")
    if op.Lambda_name != "Lambda" or op.L_name_prefix != "L":
        raise LiftRefused(f"the operator names the cumulative hazard {op.Lambda_name!r} and "
                          f"the risk-set moments {op.L_name_prefix!r}0..2; the typed kind's "
                          f"are 'Lambda' and L0, L1, L2")
    if estimand.score_expr is None:
        raise LiftRefused("no declared θ-score (score_expr)")
    regs = list(all_rvs())
    if len(regs) != 3 or th in set(regs) or th.name in {r.name for r in regs}:
        raise LiftRefused(f"the problem registers {[r.name for r in regs]}; the kind has "
                          f"three coordinates (time, event, covariate) besides θ")
    taken = sorted(({r.name for r in regs} | {th.name}) & COX_OPERATOR_BUILDER_NAMES)
    if taken:
        raise LiftRefused(f"{taken} are the score operator's own symbols")
    ts = estimand.tangent_space
    project = getattr(ts, "project", None)
    if project is None or _by_name(_alpha_normal(sp.sympify(project(estimand.score_expr)))) \
            != _by_name(_alpha_normal(sp.sympify(
                op.apply(op.info_inv_apply(op.adjoint_apply(estimand.score_expr)))))):
        raise LiftRefused("the declared tangent space is not the score operator's own range "
                          "(its projection is not B(B*B)⁻¹B*)")
    target = _cox_operator_signature(estimand.score_expr, op)
    hits = []
    for T, D, X in itertools.permutations(regs):
        snap = symbols._snapshot_state()
        try:
            symbols.reset_registry()
            cm, _registered = cox_score_operator_target(T.name, D.name, X.name, th.name)
            built = _cox_operator_signature(cm.score_expr, cm.score_operator)
        except Exception:  # noqa: BLE001 -- a role assignment the builder refuses
            continue
        finally:
            symbols._restore_state(snap)
        if built == target:
            hits.append((T, D, X))
    if len(hits) != 1:
        raise LiftRefused(f"{len(hits)} role assignments declare the same θ-score and score "
                          f"operator as the production builder; exactly one is required")
    (T, D, X), = hits
    if not is_continuous(T) or is_continuous(D):
        raise LiftRefused(f"the time {T.name} must be continuous and the event {D.name} a "
                          f"discrete indicator")
    checks = (f"structure: an EfficientScoreEstimand whose nuisance score operator is exactly "
              f"CoxScoreOperator (Lambda; L0, L1, L2), parameter {th} its θ, over the "
              f"continuous time {T.name}, the event indicator {D.name} and the covariate "
              f"{X.name}",
              "operator: the declared θ-score, B a, B*ℓ̇, (B*B)⁻¹, the efficient score and "
              "the efficient information equal the production builder's "
              "(cox_score_operator_target) for exactly one of six role assignments, up to "
              "bound-variable names",
              "model: the declared tangent space is the score operator's range (baseline "
              "hazard); the statistical model is van der Vaart's Cox model, "
              "whose tangent space -- derived in Lean -- adds the "
              "covariate and censoring scores, orthogonal to the efficient score "
              "(effScore_cov, effScore_censRef), so the candidate is the same")
    est = {"kind": "cox_ph_score_operator", "time": T.name, "event": D.name,
           "covariate": X.name, "parameter": th.name}
    return DslLift(spec_dict={"estimand": est,
                              "model": {"kind": "cox_proportional_hazards",
                                        "observation": [r.name for r in regs]}},
                   outcome=D.name, indicator=X.name, covariate=T.name, nuisance="",
                   checks=checks, kind="cox_ph_score_operator",
                   extra=tuple(sorted({"time": T.name, "event": D.name,
                                       "covariate": X.name,
                                       "parameter": th.name}.items())))


def _align_cox_ph_score_operator(lift, dsl_raw, typed_raw, out):
    """The DSL candidate with the observation's coordinates read as the typed pipeline
    reads them -- the RV symbols starred, since the score operator's output is a
    function of the observation -- minus the typed candidate, cancels to exactly 0 up
    to the names of the integration variables. No identity and no definition is
    used: both derivations compose the same operator equations."""
    from .symbols import all_rvs, get_star

    ex = dict(lift.extra)
    regs = {r.name: r for r in all_rvs()}
    roles = (ex["time"], ex["event"], ex["covariate"])
    if not set(roles) <= set(regs):
        out["reason"] = "the DSL candidate's problem does not register the lifted coordinates"
        return out
    starred = sp.sympify(dsl_raw).xreplace({regs[r]: get_star(regs[r]) for r in roles})
    diff = sp.cancel(sp.together(_by_name(_alpha_normal(starred))
                                 - _by_name(_alpha_normal(sp.sympify(typed_raw)))))
    out["difference"] = str(diff)
    out["aligned"] = diff == 0
    out["identities"].append("none: the observation's coordinates starred and the "
                             "integration variables renamed by position")
    if not out["aligned"]:
        out["reason"] = "the typed and DSL candidates differ"
    return out


def _lift_mtp(estimand) -> DslLift:
    """``Σ_{s,l} m(d(s), l) f_{A,L}(s, l)`` -- the single-time g-formula.

    Structure: :func:`autoeif.policy_targets.parse_single_time_mtp` reads the
    supports and the policy TABLE off the cells (strictly: every cell once, a
    policy independent of the covariate and mapping the support into itself).
    The joint density's argument positions are the registry's; the outcome
    must be the integrated first coordinate and the other two discrete.
    Functional: the production builder, given the parsed table, must lower to
    the same functional.
    """
    from ._pipeline.compiler import lower
    from .dsl import Estimand
    from .policy_targets import parse_single_time_mtp, single_time_mtp_target
    from .symbols import all_rvs, is_continuous

    if not isinstance(estimand, Estimand) or not isinstance(estimand.expr, sp.Basic):
        raise LiftRefused("not an explicit Estimand over an expression")
    regs = list(all_rvs())          # the registry's SYMBOLS, in registration order
    if len(regs) != 3:
        raise LiftRefused("the problem does not register exactly (outcome, treatment, covariate)")
    Y, A, L = regs
    if is_continuous(A) or is_continuous(L):
        raise LiftRefused("the treatment and the covariate must be discrete")
    try:
        levels, cov, policy = parse_single_time_mtp(estimand.expr)
    except ValueError as exc:
        raise LiftRefused(f"not a single-time policy g-formula: {exc}") from None
    rebuilt = single_time_mtp_target(Y, A, L, levels, cov, lambda s: policy[s])
    if _alpha_normal(lower(estimand.expr)) != _alpha_normal(lower(rebuilt)):
        raise LiftRefused("the DSL estimand and the rebuilt policy mean lower to different "
                          "functionals")
    checks = ("structure: Σ_{s,l} m(d(s), l) f_{A,L}(s, l) over every cell of "
              f"{list(levels)} × {list(cov)}; policy table {dict(policy)}",
              "functional: compiler.lower(DSL) == compiler.lower(the production builder "
              "on the parsed table) up to bound-variable names")

    def _j(v):
        return int(v) if v == int(v) else str(v)
    est = {"kind": "modified_treatment_policy_mean", "outcome": Y.name,
           "treatment": A.name, "covariate": L.name,
           "levels": [_j(v) for v in levels], "covariate_levels": [_j(v) for v in cov],
           "policy": [[_j(a), _j(policy[a])] for a in levels]}
    return DslLift(spec_dict={"estimand": est,
                              "model": {"kind": "nonparametric",
                                        "observation": [r.name for r in regs]}},
                   outcome=Y.name, indicator=A.name, covariate=L.name, nuisance="",
                   checks=checks, kind="modified_treatment_policy_mean")


def _lift_fixed_reference(estimand, *, density_bindings=None) -> DslLift:
    """``E_X[p_0(X)/f_X(X) · y(X)]``, ``p_0`` a declared Fixed object."""
    from ._pipeline.compiler import lower
    from .dsl import RV, Density, E, Estimand, Expectation
    from .provenance import fixed_atoms, fixed_law
    from .reference_normalization import (
        ReferenceNormalizationRefused,
        normalize_fixed_reference_expectation,
    )
    from .symbols import (
        MARGINAL_DENSITY,
        all_nuisance_atoms,
        all_rvs,
        is_continuous,
    )

    if not isinstance(estimand, Estimand) or not isinstance(estimand.expr, Expectation):
        raise LiftRefused("not an explicit Estimand(E(...))")
    outer = estimand.expr
    if outer.given or len(outer.over) != 1 or not isinstance(outer.over[0], RV):
        raise LiftRefused("the outer expectation is not over exactly one variable")
    X = outer.over[0]
    Xs = X.symbol()
    if not isinstance(outer.target, sp.Basic):
        raise LiftRefused("the integrand is not an expression")
    marg = MARGINAL_DENSITY.get(Xs)
    marginal_binding = ((density_bindings or {}).get(marg.__name__)
                        if marg is not None else None)
    if density_bindings is not None and marginal_binding is None:
        raise LiftRefused("the current marginal has no captured density binding")
    try:
        normalized = normalize_fixed_reference_expectation(
            outer, fixed_heads=fixed_atoms(), marginal_head=marg,
            binding=marginal_binding)
    except ReferenceNormalizationRefused as exc:
        raise LiftRefused(str(exc)) from exc
    ycall = normalized.integrand
    if (not isinstance(ycall, sp.Function) or type(ycall) not in all_nuisance_atoms()
            or ycall.args != (Xs,)):
        raise LiftRefused("the normalized integrand is not a selected regression at X")
    p0 = next(f for f in sp.Mul.make_args(outer.target)
              if isinstance(f, sp.Function) and f.func.__name__ == normalized.reference_head)
    nuisance = all_nuisance_atoms()[type(ycall)]
    if tuple(getattr(nuisance, "params", ()) or ()):
        raise LiftRefused("the regression is a parametrised nuisance")
    Y, Rs = _selected_regression(nuisance, Xs)
    names = {Xs.name, Rs.name, Y.name}
    registered = [s.name for s in all_rvs()]
    if len(names) != 3 or set(registered) != names:
        raise LiftRefused(
            f"the problem registers {registered}; the typed kind observes exactly "
            f"(outcome, indicator, covariate)")
    measure = "lebesgue" if is_continuous(Xs) else "counting"
    checks = ["structure: E_X[p_0(X) · y(X) / f_X(X)] with p_0 a declared fixed "
              "object, y := E[Y | R = 1, X], R discrete, observation exactly (X, R, Y); "
              f"reference measure {measure} from the covariate's declared type"]
    checks.append("semantic normalization: " + normalized.to_dict()["identity"]
                  + "; required premises: " + "; ".join(normalized.assumptions)
                  + f"; source SHA256 {normalized.source_sha256}"
                  + f"; marginal binding SHA256 {normalized.density_binding_sha256 or 'not supplied'}")

    # The typed pipeline's own construction: the registered regression atom
    # (already checked above to be E[Y | R = 1, X]), the fixed head, Density.
    typed = E(p0.func(Xs) * nuisance(Xs) / Density(X).at(Xs), over=(X,))
    if _alpha_normal(lower(outer)) != _alpha_normal(lower(typed)):
        raise LiftRefused("the DSL estimand and the fixed-reference mean lower to "
                          "different functionals")
    checks.append("functional: compiler.lower(DSL) == compiler.lower(fixed-reference "
                  "mean) up to bound-variable names")
    est = {"kind": "fixed_reference_selected_mean", "outcome": Y.name,
           "indicator": Rs.name, "covariate": Xs.name,
           "reference_density": type(p0).__name__, "regression": nuisance.name,
           "reference_measure": measure}
    # PROVENANCE BINDING. A Lebesgue and a counting-measure instance share
    # one candidate hash; the sealed density-binding table is what tells their
    # certificates apart. The digest is RECOMPUTED here from the bindings the
    # derivation actually produced (``density_binding.seal``), never read from a
    # declaration or a fixture, and is carried to the Lean ``densityTableSha``.
    # Without bindings (a lift not tied to a derivation) nothing is invented.
    if density_bindings:
        est["density_table_sha256"] = density_table_digest(density_bindings)
        checks.append("provenance: density_table_sha256 recomputed from the "
                      "derivation's sealed density-binding table, to be bound "
                      "in the certificate as densityTableSha")
    law = fixed_law(type(p0))
    if law and measure == "counting":
        est["reference_law"] = {"points": [str(x) for x, _w in law],
                                "weights": [str(w) for _x, w in law]}
        checks.append("reference law: the declared Fixed table, carried verbatim")
    return DslLift(spec_dict={"estimand": est,
                              "model": {"kind": "nonparametric", "observation": registered}},
                   outcome=Y.name, indicator=Rs.name, covariate=Xs.name,
                   nuisance=nuisance.name, checks=tuple(checks),
                   kind="fixed_reference_selected_mean")


def _lift_mar(estimand) -> DslLift:
    """The ``mar_mean`` recogniser.

    Call with the DSL objects of the problem still registered (straight after
    building it): recognition reads the nuisance registry.
    """
    from ._pipeline.compiler import lower
    from .dsl import RV, E, Estimand, Expectation
    from .symbols import all_nuisance_atoms, all_rvs, is_continuous

    if not isinstance(estimand, Estimand) or not isinstance(estimand.expr, Expectation):
        raise LiftRefused("not an explicit Estimand(E(...))")
    outer = estimand.expr
    if outer.given or len(outer.over) != 1 or not isinstance(outer.over[0], RV):
        raise LiftRefused("the outer expectation is not over exactly one variable")
    X = outer.over[0]
    Xs = X.symbol()
    target = outer.target
    nuisance = all_nuisance_atoms().get(type(target)) if isinstance(target, sp.Basic) else None
    if nuisance is None:
        raise LiftRefused("the outer integrand is not a registered nuisance call")
    if (tuple(getattr(target, "args", ())) != (Xs,)
            or tuple(getattr(nuisance, "params", ()) or ())):
        raise LiftRefused("the nuisance is not evaluated at the outer variable alone")
    inner = nuisance.expr
    if not isinstance(inner, Expectation) or inner.over or not isinstance(inner.target, RV):
        raise LiftRefused("the nuisance is not a conditional expectation of a variable")
    Y = inner.target
    given = tuple(inner.given)
    if len(given) != 2 or Xs not in given:
        raise LiftRefused("the conditioning is not (event, covariate)")
    event = next(g for g in given if g is not Xs and g != Xs)
    if not (isinstance(event, sp.Eq) and event.rhs == 1 and isinstance(event.lhs, sp.Symbol)):
        raise LiftRefused("the conditioning event is not {R = 1}")
    Rs = event.lhs
    names = {Xs.name, Rs.name, Y.name}
    if len(names) != 3:
        raise LiftRefused("outcome, indicator and covariate are not distinct")
    if is_continuous(Rs):
        raise LiftRefused("the indicator is not declared discrete")
    registered = [s.name for s in all_rvs()]
    if set(registered) != names:
        raise LiftRefused(
            f"the problem registers {registered}; the typed kind observes exactly "
            f"(outcome, indicator, covariate)")
    checks = ["structure: E_X[y(X)] with y := E[Y | R = 1, X], R discrete, "
              "observation exactly (X, R, Y)"]

    typed_expr = E(E(Y | (sp.Eq(Rs, 1), Xs)), over=(X,))
    a, b = _alpha_normal(lower(outer)), _alpha_normal(lower(typed_expr))
    if a != b:
        raise LiftRefused("the DSL estimand and mar_mean lower to different functionals")
    checks.append("functional: compiler.lower(DSL) == compiler.lower(mar_mean) "
                  "up to bound-variable names")

    spec_dict = {
        "estimand": {"kind": "mar_mean", "outcome": Y.name,
                     "indicator": Rs.name, "covariate": Xs.name},
        # Registration order: the joint density's argument order follows it.
        "model": {"kind": "nonparametric", "observation": registered},
    }
    return DslLift(spec_dict=spec_dict, outcome=Y.name, indicator=Rs.name,
                   covariate=Xs.name, nuisance=nuisance.name, checks=tuple(checks))


def _head(expr: sp.Basic, name: str):
    for a in expr.atoms(sp.Function):
        if type(a).__name__ == name:
            return a.func
    return None


def align_candidates(lift: DslLift, dsl_raw: sp.Expr, dsl_bindings: dict,
                     typed_raw: sp.Expr) -> Dict[str, Any]:
    """Check 3: the typed candidate IS the DSL candidate, under the definitions.

    ``typed_raw`` is the typed pipeline's candidate (``mu1``, ``pi``,
    ``psi_plug``); ``dsl_raw`` the DSL derivation's (the DSL nuisance, the
    density heads ``f_<X>``/``f_<X>_<R>``, the ``Expectation`` of the nuisance).
    For ``mar_mean`` the identities applied, each a definition rather than an
    assumption, are:

    * ``mu1(x) = y(x)``: both are E[Y | R=1, X=x] (check 1 compared the
      registered definitions);
    * ``pi(x) = f_{X,R}(x, 1) / f_X(x)``: P(R=1 | X=x), with the two heads
      verified against the DSL derivation's density bindings;
    * ``psi_plug = E[y(X)]``: both are the estimand's value at P.

    Every other kind dispatches to its own alignment.
    """
    X, R, Y = lift.covariate, lift.indicator, lift.outcome
    out: Dict[str, Any] = {"aligned": False, "identities": []}
    if lift.kind == "incremental_propensity_mean":
        return _align_ipsi(lift, dsl_raw, dsl_bindings, typed_raw, out)
    if lift.kind == "incremental_propensity_longitudinal":
        return _align_ipsi_longitudinal(lift, dsl_raw, dsl_bindings, typed_raw, out)
    if lift.kind == "modified_treatment_policy_longitudinal":
        return _align_mtp_longitudinal(lift, dsl_raw, dsl_bindings, typed_raw, out)
    if lift.kind == "stochastic_mediation_tilt":
        return _align_stochastic_mediation(lift, dsl_raw, dsl_bindings, typed_raw, out)
    if lift.kind == "transported_mediation":
        return _align_transported_mediation(lift, dsl_raw, dsl_bindings, typed_raw, out)
    if lift.kind == "cox_score_root":
        return _align_cox_score_root(lift, dsl_raw, typed_raw, out)
    if lift.kind == "cox_ph_score_operator":
        return _align_cox_ph_score_operator(lift, dsl_raw, typed_raw, out)
    if lift.kind == "stochastic_dose_response":
        return _align_stochastic_dose(lift, dsl_raw, dsl_bindings, typed_raw, out)
    if lift.kind == "trajectory_policy_value":
        return _align_policy_value(lift, dsl_raw, dsl_bindings, typed_raw, out)
    if lift.kind == "discounted_policy_value":
        # Both derivations print the same named objects (w, eta, q, v, the reward at
        # the observation; each name's binding was checked against the spec by the
        # typed pipeline): equal outright, symbols compared by name (the typed γ is
        # real, the DSL's may carry other assumptions).
        diff = sp.cancel(sp.together(_by_name(typed_raw) - _by_name(dsl_raw)))
        out["difference"] = str(diff)
        out["aligned"] = diff == 0
        out["identities"].append("none needed: both derivations print the same names")
        if not out["aligned"]:
            out["reason"] = "the typed and DSL candidates differ"
        return out
    if lift.kind in ("fixed_reference_selected_mean", "modified_treatment_policy_mean",
                     "shifted_policy_mean"):
        # Same atoms on both sides (p_0, y, f_X_R; or f_A_L, the fixed-event
        # regressions and the indicators; or f_A_L, the regressions at A and
        # A + δ and the translated-law integral): the candidates must be equal
        # outright, with no identity applied.
        diff = sp.cancel(sp.together(typed_raw - dsl_raw))
        out["difference"] = str(diff)
        out["aligned"] = diff == 0
        out["identities"].append("none needed: both derivations use the same atoms")
        if not out["aligned"]:
            out["reason"] = "the typed and DSL candidates differ"
        return out
    fxr, fx = f"f_{X}_{R}", f"f_{X}"
    bxr, bx = dsl_bindings.get(fxr), dsl_bindings.get(fx)
    others = {Y, R}
    if bxr is None or bx is None:
        out["reason"] = f"density bindings for {fxr}/{fx} missing"
        return out
    if not (tuple(bxr.coordinates) == (X, R) and set(bxr.integrated_out) == {Y}
            and tuple(bx.coordinates) == (X,) and set(bx.integrated_out) == others
            and bxr.base == bx.base and bxr.perturbed and bx.perturbed):
        out["reason"] = (f"{fxr}/{fx} are not the (X,R) and X marginals of one "
                         "perturbed joint density")
        return out
    out["identities"].append(
        f"pi({X}) = {fxr}({X}, 1)/{fx}({X}): bindings are the ({X},{R}) and {X} "
        f"marginals of {bxr.base}, both perturbed")

    H_xr, H_x = _head(dsl_raw, fxr), _head(dsl_raw, fx)
    H_y = _head(dsl_raw, lift.nuisance)
    psi = [a for a in dsl_raw.atoms(sp.Function)
           if type(a).__name__ == "Expectation" and a.has(sp.Function(lift.nuisance))]
    if H_xr is None or H_x is None or H_y is None or len(psi) != 1:
        out["reason"] = "the DSL candidate does not carry the expected atoms"
        return out
    out["identities"] += [f"mu1 = {lift.nuisance} (same registered definition)",
                          f"psi_plug = {psi[0]} (the estimand's value)"]

    def sub(e):
        e = e.replace(lambda n: isinstance(n, sp.Function) and type(n).__name__ == "mu1",
                      lambda n: H_y(*n.args))
        e = e.replace(lambda n: isinstance(n, sp.Function) and type(n).__name__ == "pi",
                      lambda n: H_xr(n.args[0], 1) / H_x(n.args[0]))
        return e.xreplace({sp.Symbol("psi_plug", real=True): psi[0]})

    diff = sp.cancel(sp.together(sub(typed_raw) - dsl_raw))
    out["difference"] = str(diff)
    out["aligned"] = diff == 0
    if not out["aligned"]:
        out["reason"] = "the typed and DSL candidates differ under the identities"
    return out


def _by_name(e: sp.Expr) -> sp.Expr:
    """Every free symbol replaced by an assumption-free one of the same name:
    the IR renders a parameter ``real``, the DSL declared it ``positive``, and
    within one problem a name is one object."""
    return e.xreplace({s: sp.Symbol(s.name) for s in e.free_symbols})


def _align_ipsi_longitudinal(lift, dsl_raw, dsl_bindings, typed_raw, out):
    """The typed candidate IS the DSL candidate, closed by the SAME function the
    typed pipeline used (:func:`autoeif.pipeline.close_incremental_two_stage`),
    applied to the DSL derivation with the DSL's own registered nuisances and
    density bindings. The target integrand is the production builder's, whose
    lowering the lift already proved equal to the DSL's."""
    from .dsl import RV
    from .pipeline import close_incremental_two_stage
    from .policy_targets import two_stage_ipsi_target
    from .symbols import all_nuisance_atoms, is_continuous

    names = dict(lift.extra)
    x1, a1, x2, a2 = names["stages"].split(",")
    rv = {n: RV(n, continuous=is_continuous(sp.Symbol(n, real=True)))
          for n in (x1, a1, x2, a2, lift.outcome)}
    delta = sp.Symbol(names["delta"], positive=True)
    try:
        est, _nuis = two_stage_ipsi_target(rv[lift.outcome], ((rv[x1], rv[a1]), (rv[x2], rv[a2])),
                                           delta)
        regs = [n for n in all_nuisance_atoms().values()
                if n.name in ("pi1", "pi2", "mu", "m11", "m10")]
        closed, cr = close_incremental_two_stage(dsl_raw, dsl_bindings, est, regs, (a1, a2))
    except ValueError as exc:
        out["reason"] = f"the closure does not apply to the DSL candidate: {exc}"
        return out
    out["identities"] += [f"closure rule {r}: {why}" for r, why in
                          zip(cr.rules, cr.assumptions)]
    out["identities"].append("binary split over the stage-one treatment: "
                             "f(A₁) = A₁ f(1) + (1 − A₁) f(0) for A₁ ∈ {0, 1}")
    diff = sp.cancel(sp.together(_by_name(typed_raw) - _by_name(closed)))
    out["difference"] = str(diff)
    out["aligned"] = diff == 0
    if not out["aligned"]:
        out["reason"] = "the typed and DSL candidates differ after the closure"
    return out


def _align_mtp_longitudinal(lift, dsl_raw, dsl_bindings, typed_raw, out):
    """The typed candidate IS the DSL candidate, both closed by the SAME
    function (:func:`autoeif.pipeline.close_sequential`) against the DSL's own
    registered nuisances and density bindings. The target integrand is the
    production builder's, in the DSL's names, whose lowering the lift already
    proved equal to the DSL input's. The DSL's heads are the ones the lift
    found structurally (whatever they are called); only after the closure are
    they spelled with the typed kind's names, for the comparison."""
    from .conditional_closure import definitions_from_nuisances
    from .dsl import RV, E, Estimand
    from .pipeline import close_sequential
    from .policy_targets import two_stage_mtp_target
    from .symbols import all_nuisance_atoms, is_continuous

    est = lift.spec_dict["estimand"]
    (l1, a1), (l2, a2) = est["stages"]
    rv = {n: RV(n, continuous=is_continuous(sp.Symbol(n, real=True)))
          for n in (l1, a1, l2, a2, est["outcome"])}
    tables = [{(a, lv): img for a, lv, img in t} for t in est["policy"]]
    built, _ = two_stage_mtp_target(rv[est["outcome"]], ((rv[l1], rv[a1]), (rv[l2], rv[a2])),
                                    tables, name="lift_m", mechanism_name="lift_g")
    hmap = dict(kv.split("=", 1) for kv in dict(lift.extra)["heads"].split(","))
    missing = sorted({"m_1", "m_2", "g_1", "g_2"} - set(hmap))
    if missing:
        out["reason"] = (f"the DSL problem declares no {missing}: the closure needs every "
                         f"stage regression and mechanism by its definition")
        return out
    m1 = sp.Function(hmap["m_1"])
    target = built.expr.target.xreplace({f: m1(*f.args)
                                         for f in built.expr.target.atoms(sp.Function)
                                         if type(f).__name__ == "lift_m_1"})
    heads = [n for n in all_nuisance_atoms().values() if n.name in set(hmap.values())]
    try:
        closed, cr = close_sequential(dsl_raw, dsl_bindings, Estimand(E(target)), heads,
                                      binary=(l1, a1, l2, a2), split=(a1, a2),
                                      linear_heads=(hmap["m_1"], hmap["m_2"]))
    except ValueError as exc:
        out["reason"] = f"the closure does not apply to the DSL candidate: {exc}"
        return out
    # Spell each DSL head with the typed kind's name AND argument order: the
    # level(s), then the history in the order (L₁) or (L₁, A₁, L₂), whatever
    # order the DSL's own definition lists it in.
    back = {dsl: canon for canon, dsl in hmap.items()}
    canon_hist = {"m_1": (l1,), "g_1": (l1,), "m_2": (l1, a1, l2), "g_2": (l1, a1, l2)}
    defs = {d.name: d for d in definitions_from_nuisances(heads)}
    bad = sorted(n for n in back if n not in defs
                 or sorted(v.name for v in defs[n].free) != sorted(canon_hist[back[n]]))
    if bad:
        out["reason"] = f"the DSL heads {bad} do not condition on their stage's history"
        return out

    def respell(f):
        d = defs[type(f).__name__]
        k = len(d.params)
        hist = dict(zip((v.name for v in d.free), f.args[k:]))
        canon = back[type(f).__name__]
        return sp.Function(canon)(*f.args[:k], *(hist[c] for c in canon_hist[canon]))
    closed = closed.replace(
        lambda f: isinstance(f, sp.Function) and type(f).__name__ in back, respell)
    out["identities"] += [f"closure rule {r}: {why}" for r, why in
                          zip(cr.rules, cr.assumptions)]
    out["identities"].append("binary normal form over the two treatments")
    diff = sp.cancel(sp.together(_by_name(typed_raw) - _by_name(closed)))
    out["difference"] = str(diff)
    out["aligned"] = diff == 0
    if not out["aligned"]:
        out["reason"] = "the typed and DSL candidates differ after the closure"
    return out


def _align_stochastic_mediation(lift, dsl_raw, dsl_bindings, typed_raw, out):
    """The typed candidate IS the DSL candidate, both closed by the SAME
    function (:func:`autoeif.pipeline.close_stochastic_mediation`) with the
    source's definitions over the DSL's own coordinates."""
    from .pipeline import close_stochastic_mediation

    est = lift.spec_dict["estimand"]
    Y, A, Z, W = (sp.Symbol(est[k], real=True)
                  for k in ("outcome", "treatment", "mediator", "covariate"))
    eps = sp.Symbol(est["epsilon"], positive=True)
    try:
        closed, cr = close_stochastic_mediation(dsl_raw, dsl_bindings, Y, A, Z, W, eps)
    except ValueError as exc:
        out["reason"] = f"the closure does not apply to the DSL candidate: {exc}"
        return out
    out["identities"] += [f"closure rule {r}: {why}" for r, why in
                          zip(cr.rules, cr.assumptions)]
    out["identities"].append("binary normal form over the exposure")
    diff = sp.cancel(sp.together(_by_name(typed_raw) - _by_name(closed)))
    out["difference"] = str(diff)
    out["aligned"] = diff == 0
    if not out["aligned"]:
        out["reason"] = "the typed and DSL candidates differ after the closure"
    return out


def _align_transported_mediation(lift, dsl_raw, dsl_bindings, typed_raw, out):
    """The typed candidate IS the DSL candidate, both closed by the SAME
    function (:func:`autoeif.pipeline.close_transported_mediation`) with the
    source's definitions over the DSL's own coordinates."""
    from .pipeline import close_transported_mediation

    est = lift.spec_dict["estimand"]
    S, W, A, Z, M, Y = (sp.Symbol(est[k], real=True)
                        for k in ("population", "covariate", "treatment", "intermediate",
                                  "mediator", "outcome"))
    try:
        closed, cr = close_transported_mediation(dsl_raw, dsl_bindings, S, W, A, Z, M, Y,
                                                 est["active"], est["control"])
    except ValueError as exc:
        out["reason"] = f"the closure does not apply to the DSL candidate: {exc}"
        return out
    out["identities"] += [f"closure rule {r}: {why}" for r, why in
                          zip(cr.rules, cr.assumptions)]
    out["identities"].append("binary normal form over the population and the treatment")
    diff = sp.cancel(sp.together(_by_name(typed_raw) - _by_name(closed)))
    out["difference"] = str(diff)
    out["aligned"] = diff == 0
    if not out["aligned"]:
        out["reason"] = "the typed and DSL candidates differ after the closure"
    return out


def _align_ipsi(lift, dsl_raw, dsl_bindings, typed_raw, out):
    """The typed candidate IS the DSL candidate, under the binary-treatment
    identities -- applied to the DSL candidate with the DSL's OWN heads and
    density bindings, by the same functions the typed pipeline used."""
    from .pipeline import binary_treatment_identities, incremental_plug_in

    names = dict(lift.extra)
    heads = {k: _head(dsl_raw, names[k]) for k in ("pi", "mu1", "mu0")}
    if any(h is None for h in heads.values()):
        out["reason"] = "the DSL candidate does not carry the π, μ₁, μ₀ atoms"
        return out
    xs = next((s for s in dsl_raw.free_symbols if s.name == lift.covariate), None)
    if xs is None:
        xs = sp.Symbol(lift.covariate, real=True)
        cands = [b for a in dsl_raw.atoms(sp.Function) if type(a).__name__ == "Expectation"
                 for b in a.args[0].free_symbols if b.name == lift.covariate]
        xs = cands[0] if cands else xs
    d = sp.sympify(names["delta"], locals={names["delta"]: sp.Symbol(names["delta"], positive=True)})
    try:
        dsl_t = binary_treatment_identities(dsl_raw, dsl_bindings, lift.indicator,
                                            lift.covariate, heads["pi"])
        dsl_t = incremental_plug_in(dsl_t, d, heads["pi"], heads["mu1"], heads["mu0"], xs)
    except ValueError as exc:
        out["reason"] = f"the identities do not apply to the DSL candidate: {exc}"
        return out
    out["identities"] += [
        "f_{A,X}(a, x) = P(A=a | X=x) f_X(x), P(A=1 | X) = E[A | X] = "
        f"{names['pi']}(X): binary treatment; heads found by their density bindings",
        "1{A* = 1} = A*, 1{A* = 0} = 1 − A*: binary treatment",
        "psi_plug = the plug-in expectations, checked to be k·E[m_δ]",
        f"typed π, μ₁, μ₀ = DSL {names['pi']}, {names['mu1']}, {names['mu0']} "
        f"(same registered definitions)"]

    def sub(e):
        for k in ("pi", "mu1", "mu0"):
            e = e.replace(lambda n, k=k: isinstance(n, sp.Function) and type(n).__name__ == k,
                          lambda n, k=k: heads[k](*n.args))
        return e

    diff = sp.cancel(sp.together(sub(typed_raw) - dsl_t))
    out["difference"] = str(diff)
    out["aligned"] = diff == 0
    if not out["aligned"]:
        out["reason"] = "the typed and DSL candidates differ under the identities"
    return out


def run_lifted(lift: DslLift, **kwargs):
    """``pipeline.run`` on the lifted spec, leaving the caller's DSL problem intact.

    The typed pipeline resets the symbol registry before it builds its own
    problem; the DSL problem being lifted is still in use by the caller, so the
    run is scoped by the registry snapshot.
    """
    from . import symbols
    from .pipeline import run

    snap = symbols._snapshot_state()
    try:
        return run(lift.spec(), **kwargs)
    finally:
        symbols._restore_state(snap)
