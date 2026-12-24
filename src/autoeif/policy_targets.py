"""Production builders for policy-intervention targets.

The single-time modified-treatment-policy mean is built here, so an installed
wheel (which ships ``src/autoeif`` only) can construct it; every caller uses
this builder.

``θ = E[m(d(A), L)] = Σ_{s, lv} m(d(s), lv) · f_{A,L}(s, lv)`` for a finite
treatment support, a finite covariate support and a policy table ``d`` (any
map of the support into itself; non-injective allowed). Both discrete
coordinates are ENUMERATED over their declared supports rather than integrated
against a dominating measure -- the faithful encoding of a discrete coordinate
(Díaz et al. 2023, Theorem 2 case (i)).

The two-stage incremental propensity score intervention lives here too:
Kennedy's (2019) Theorem 1 with the Remark-2 recursion, the pseudo-regressions declared literally as conditional means of the stage-two
pseudo-outcome. :func:`two_stage_ipsi_target` builds it; the typed kind
``incremental_propensity_longitudinal`` calls it, and the DSL lift compares
a DSL input against it by lowering.

The continuous shifted-policy mean -- the translation
``d(a, l) = a + δ`` of a continuous treatment -- is :func:`continuous_shift_target`;
the typed kind ``shifted_policy_mean`` calls it, and the lift compares a DSL
input against it by lowering.

The stochastic dose-response surrogate -- the treatment
redrawn from its OWN marginal density -- is :func:`stochastic_dose_target`; the
typed kind ``stochastic_dose_response`` calls it, and the lift compares a DSL
input against it by lowering. :func:`stochastic_dose_integral_spellings` writes the
three structured atoms its derivation returns back as the integrals they denote,
which is the spelling the canonical IR encodes.

The value of a FIXED, KNOWN evaluation policy over a trajectory (Kallus and
Uehara 2020) is :func:`trajectory_policy_value_target`: the
importance-weighted integral exactly as the MDP add-on writes it (one builder,
:func:`autoeif.mdp._estimand.build_policy_value_estimand`, serves both surfaces);
the typed kind ``trajectory_policy_value`` calls it, and the lift compares a DSL
input against it by lowering.
"""
from __future__ import annotations

from typing import Callable, Dict, List, Sequence, Tuple

import sympy as sp

__all__ = ["single_time_mtp_target", "parse_single_time_mtp",
           "two_stage_ipsi_target", "parse_two_stage_ipsi",
           "two_stage_mtp_target", "parse_two_stage_mtp", "two_stage_mtp_heads",
           "table_polynomial", "continuous_shift_target", "stochastic_dose_target",
           "stochastic_dose_integral_spellings", "trajectory_policy_value_target"]


def continuous_shift_target(outcome, treatment, covariate, delta) -> sp.Expr:
    """``∫_L ∫_A m(a, l) f_{A,L}(a − δ, l) da dl`` -- the continuous shifted-policy mean.

    The continuous shifted-policy mean ``θ = E[m(A + δ, L)]`` for the
    TRANSLATION ``d(a, l) = a + δ`` of a continuous treatment (Díaz et al. 2023,
    Theorem 2 case (ii), one piece, ``|b'| = 1``), in Díaz et al.'s density-ratio
    form: the post-intervention density ``g(a − δ | l)`` multiplies the
    regression at the natural exposure, the change of variables Assumption 4
    licenses. Built from the public DSL's joint density atom; the atom's argument positions are the REGISTRY's
    (outcome, treatment and covariate are placed by name, never by position).
    """
    from .symbols import JOINT_DENSITY, all_rvs

    def _sym(v):
        return v.symbol() if hasattr(v, "symbol") else v
    yv, av, lv = _sym(outcome), _sym(treatment), _sym(covariate)
    order = list(all_rvs())
    if len(order) != 3 or set(order) != {yv, av, lv}:
        raise ValueError("the registry must hold exactly the outcome, the treatment "
                         "and the covariate")
    f = JOINT_DENSITY
    yp = sp.Symbol("Yprime", real=True)

    def joint(y, a):
        at = {yv: y, av: a, lv: lv}
        return f(*[at[r] for r in order])

    def f_al(a):
        return sp.Integral(joint(yp, a), (yp, -sp.oo, sp.oo))

    def m(a):
        return sp.Integral(yv * joint(yv, a), (yv, -sp.oo, sp.oo)) / f_al(a)

    return sp.Integral(sp.Integral(m(av) * f_al(av - delta), (av, -sp.oo, sp.oo)),
                       (lv, -sp.oo, sp.oo))


def stochastic_dose_target(outcome, treatment, covariate) -> sp.Expr:
    """``∫_L ∫_A μ(a, l) ϖ(a) p(l) da dl`` -- the stochastic dose-response
    surrogate.

    Kennedy, Ma, McHugh & Small (2017), Theorem 1: the average outcome when the
    treatment is redrawn from its own MARGINAL density ``ϖ(a) = ∫ f_{A,L}(a, l) dl``
    -- a functional of the same law, not a fixed intervention density -- with
    ``p(l) = ∫ f_{A,L}(a, l) da`` the covariate's law and ``μ(a, l) = E[Y | A = a,
    L = l]``. Built from the public DSL's joint density atom; the atom's argument positions are the REGISTRY's (the
    three roles are placed by name, never by position). The integration variables
    ``Yprime``, ``Aprime``, ``Lprime`` are this builder's own; the spec refuses a coordinate
    with one of those names (``spec.DOSE_BUILDER_NAMES``).
    """
    from .symbols import JOINT_DENSITY, all_rvs

    def _sym(v):
        return v.symbol() if hasattr(v, "symbol") else v
    yv, av, lv = _sym(outcome), _sym(treatment), _sym(covariate)
    order = list(all_rvs())
    if len(order) != 3 or set(order) != {yv, av, lv}:
        raise ValueError("the registry must hold exactly the outcome, the treatment "
                         "and the covariate")
    f = JOINT_DENSITY
    yp = sp.Symbol("Yprime", real=True)
    ap = sp.Symbol("Aprime", real=True)
    lp = sp.Symbol("Lprime", real=True)

    def joint(y, a, lvl):
        at = {yv: y, av: a, lv: lvl}
        return f(*[at[r] for r in order])

    def f_al(a, lvl):
        return sp.Integral(joint(yp, a, lvl), (yp, -sp.oo, sp.oo))

    def mu(a, lvl):
        return sp.Integral(yv * joint(yv, a, lvl), (yv, -sp.oo, sp.oo)) / f_al(a, lvl)

    p_l = sp.Integral(f_al(ap, lv), (ap, -sp.oo, sp.oo))          # p(l)
    varpi = sp.Integral(f_al(av, lp), (lp, -sp.oo, sp.oo))        # ϖ(a)
    return sp.Integral(sp.Integral(mu(av, lv) * varpi * p_l, (av, -sp.oo, sp.oo)),
                       (lv, -sp.oo, sp.oo))


def _is_star_pair(arg, coord: sp.Symbol) -> bool:
    """``Eq(C, C_star)`` in either order: ``C`` held at the current observation."""
    if not isinstance(arg, sp.Eq):
        return False
    return set(arg.args) == {coord, sp.Symbol(f"{coord.name}_star", real=True)}


def _is_regression(e, y: sp.Symbol, cond) -> bool:
    """``e`` is ``Expectation(y, *args)`` whose conditioning arguments are matched one
    to one, in any order, by the predicates ``cond``."""
    if type(e).__name__ != "Expectation" or len(e.args) != 1 + len(cond) or e.args[0] != y:
        return False
    rest = list(e.args[1:])
    for pred in cond:
        hit = next((a for a in rest if pred(a)), None)
        if hit is None:
            return False
        rest.remove(hit)
    return not rest


def stochastic_dose_integral_spellings(raw: sp.Expr, bindings, outcome: str,
                                       treatment: str, covariate: str
                                       ) -> Tuple[sp.Expr, Tuple[str, ...]]:
    """The stochastic dose-response derivation, its three structured atoms written
    as the integrals they denote -- the spelling the canonical IR encodes.

    The recogniser writes an average under ONE marginal law as an expectation:
    ``∫ g(a) ϖ(a) da`` is ``E_P[g(A)]`` when ``g`` reads the integrated observation
    only through ``A`` (``ϖ`` is the law of ``A``), and ``Held(C)`` keeps ``C`` at the
    enclosing value while the other coordinate is averaged under its own marginal
    (``symbols.Held``). The stochastic dose-response candidate carries three such
    atoms:

    * ``T_L``: ``Expectation(Expectation(Y, A, Eq(L, L*)))`` is ``∫ f_A(a) E[Y | A = a,
      L = L*] da`` -- A redrawn from its marginal, L held;
    * ``T_A``: ``Expectation(Expectation(Y, L, Eq(A, A*)))`` is ``∫ f_L(l) E[Y | A = A*,
      L = l] dν(l)`` -- L redrawn from its marginal, A held;
    * ``ψ``: ``Expectation(Expectation(E[Y | A, L], Held(C)))``, for ``C`` either
      coordinate, is ``∫∫ E[Y | A = a, L = l] f_A(a) f_L(l) da dν(l)``: the inner
      average redraws the coordinate not held, the outer one the held coordinate,
      each from its own marginal -- an integral against the PRODUCT of the two
      marginals. Which coordinate the recogniser holds depends on the registry;
      the measure does not.

    The canonical IR refuses the structured spellings (a current-observation value
    inside an average over the observation has no node) and encodes the integrals
    as :class:`autoeif.ir.ModifiedMeasureIntegral`. This is a renaming by the atoms'
    definitions, not algebra: the target's notation map sends both spellings to one
    reference object. It is licensed only when the density bindings say ``f_A`` and
    ``f_L`` ARE the treatment and covariate marginals of the one perturbed joint
    density the derivation differentiated, so ϖ moved with P; anything else -- in
    particular an unperturbed, frozen ϖ, which is a different estimand -- raises
    ``ValueError``. Each of the three atoms must be found, or ``ValueError``: a
    derivation that does not have this structure is reported, never respelled into
    it.

    Returns the respelled expression and the rewrites applied, in words.
    """
    table = dict(bindings or {})
    a_name, l_name = treatment, covariate

    def binding(name):
        b = table.get(name)
        if b is None:
            raise ValueError(f"no density binding records what {name!r} denotes")
        return b

    ba, bl = binding(f"f_{a_name}"), binding(f"f_{l_name}")
    jname = next((n for n in (f"f_{a_name}_{l_name}", f"f_{l_name}_{a_name}") if n in table),
                 None)
    if jname is None:
        raise ValueError(f"no density binding for the joint head of ({a_name}, {l_name})")
    bj = table[jname]
    if (set(bj.coordinates) != {a_name, l_name} or bj.role != "partial_marginal_of_joint"
            or not bj.perturbed or tuple(bj.integrated_out) != (outcome,)):
        raise ValueError(f"{jname!r} is not the ({a_name}, {l_name}) marginal of a perturbed "
                         f"joint density of ({outcome}, {a_name}, {l_name})")

    def check(b, coord, modality):
        if not (tuple(b.coordinates) == (coord,) and tuple(b.modality) == (modality,)
                and b.role == "rv_marginal_of_joint" and bool(b.perturbed)
                and b.base == bj.base):
            raise ValueError(
                f"{b.name!r} is not the {coord}-marginal of the perturbed joint density "
                f"{bj.base!r} (binding: coordinates {tuple(b.coordinates)}, modality "
                f"{tuple(b.modality)}, role {b.role}, perturbed {b.perturbed}, base "
                f"{b.base!r}); an intervention density that does not move with P is the "
                f"frozen-ϖ estimand, not this one")
    check(ba, a_name, "continuous")
    check(bl, l_name, "discrete")

    Y, A, L = (sp.Symbol(n, real=True) for n in (outcome, a_name, l_name))
    f_a, f_l = sp.Function(f"f_{a_name}"), sp.Function(f"f_{l_name}")

    def bare(c):
        return lambda x: x == c

    def star(c):
        return lambda x: _is_star_pair(x, c)

    def held(x):
        return (type(x).__name__ == "Held" and x.args[0] in (A, L)
                and all(arg == x.args[0] for arg in x.args))

    found = {"T_L": 0, "T_A": 0, "psi": 0}

    def rewrite(e):
        if type(e).__name__ != "Expectation" or len(e.args) != 1:
            return None
        inner = e.args[0]
        if _is_regression(inner, Y, [bare(A), star(L)]):
            found["T_L"] += 1
            return sp.Integral(f_a(A) * inner, (A, -sp.oo, sp.oo))
        if _is_regression(inner, Y, [bare(L), star(A)]):
            found["T_A"] += 1
            return sp.Integral(f_l(L) * inner, (L, -sp.oo, sp.oo))
        if (type(inner).__name__ == "Expectation" and len(inner.args) == 2
                and held(inner.args[1])
                and _is_regression(inner.args[0], Y, [bare(A), bare(L)])):
            found["psi"] += 1
            return sp.Integral(inner.args[0] * f_a(A) * f_l(L),
                               (A, -sp.oo, sp.oo), (L, -sp.oo, sp.oo))
        return None

    def walk(e):
        new = rewrite(e)
        if new is not None:
            return new
        if not e.args or isinstance(e, sp.Integral):
            return e
        return e.func(*[walk(x) for x in e.args])

    out = walk(sp.sympify(raw))
    missing = sorted(k for k, n in found.items() if n == 0)
    if missing:
        raise ValueError("the derivation does not carry the stochastic dose-response "
                         f"structured atom(s) {missing}; nothing is respelled into them")
    rules: List[str] = [
        f"T_L: E_P[E[{outcome} | {a_name}, {l_name} = {l_name}*]] = ∫ f_{a_name}(a) "
        f"E[{outcome} | {a_name} = a, {l_name} = {l_name}*] da, f_{a_name} the "
        f"{a_name}-marginal of the perturbed {bj.base!r}",
        f"T_A: E_P[E[{outcome} | {l_name}, {a_name} = {a_name}*]] = ∫ f_{l_name}(l) "
        f"E[{outcome} | {a_name} = {a_name}*, {l_name} = l] dν(l), f_{l_name} the "
        f"{l_name}-marginal of the perturbed {bj.base!r}",
        f"psi: E_P[E_P[E[{outcome} | {a_name}, {l_name}] | Held]] = ∫∫ E[{outcome} | "
        f"{a_name} = a, {l_name} = l] f_{a_name}(a) f_{l_name}(l) da dν(l), an integral "
        f"against the product of the two marginals",
    ]
    return out, tuple(rules)


def single_time_mtp_target(outcome, treatment, covariate, levels: Sequence,
                           covariate_levels: Sequence, policy: Callable) -> sp.Expr:
    """``Σ_{s ∈ levels, lv ∈ covariate_levels} m(d(s), lv) f_{A,L}(s, lv)``.

    ``outcome``/``treatment``/``covariate`` are registered RVs; ``policy`` maps
    a treatment level to a treatment level. Uses only the public DSL's joint
    density atom.
    """
    from .symbols import JOINT_DENSITY

    f = JOINT_DENSITY
    # An RV (the DSL) or its registry symbol (the lift) -- the same coordinate.
    yv = outcome.symbol() if hasattr(outcome, "symbol") else outcome
    yp = sp.Symbol("Yprime", real=True)
    del treatment, covariate        # their positions are fixed by the registry

    def f_al(a, lv):
        return sp.Integral(f(yp, a, lv), (yp, -sp.oo, sp.oo))

    def m(a, lv):
        return sp.Integral(yv * f(yv, a, lv), (yv, -sp.oo, sp.oo)) / f_al(a, lv)

    return sum(m(policy(s), lv) * f_al(s, lv) for s in levels for lv in covariate_levels)


def parse_single_time_mtp(expr: sp.Expr) -> Tuple[Tuple, Tuple, Dict]:
    """``(levels, covariate_levels, policy)`` if ``expr`` has the shape above.

    Strict: every term must be ``m(a', lv) · f_{A,L}(s, lv)`` with the two
    integrals of ``m`` at the SAME cell ``(a', lv)`` and the mass at ``(s, lv)``;
    the map ``s ↦ a'`` must not depend on ``lv``, and every ``(s, lv)`` must occur
    exactly once. Raises ``ValueError`` otherwise.
    """
    from .symbols import JOINT_DENSITY

    def cell(integral):
        """``(kind, a, lv)`` for ``∫ f(y,a,lv) dy`` ('mass') or ``∫ y f(y,a,lv) dy``."""
        if not isinstance(integral, sp.Integral) or len(integral.limits) != 1:
            raise ValueError("not a one-variable integral")
        (v, lo, hi), body = integral.limits[0], integral.function
        if (lo, hi) != (-sp.oo, sp.oo):
            raise ValueError("not over the real line")
        fs = [a for a in sp.Mul.make_args(body) if getattr(a, "func", None) == JOINT_DENSITY]
        rest = [a for a in sp.Mul.make_args(body) if getattr(a, "func", None) != JOINT_DENSITY]
        if len(fs) != 1 or len(fs[0].args) != 3 or fs[0].args[0] != v:
            raise ValueError("not an integral of the joint density over its first coordinate")
        a, lv = fs[0].args[1], fs[0].args[2]
        if not (a.is_number and lv.is_number):
            raise ValueError("the integral is not at a fixed cell")
        if not rest:
            return "mass", a, lv
        if rest == [v]:
            return "moment", a, lv
        raise ValueError("the integrand is not f or y·f")

    seen: Dict[Tuple, object] = {}
    policy: Dict = {}
    for term in sp.Add.make_args(expr):
        factors = sp.Mul.make_args(term)
        kinds: Dict[str, list] = {}
        for fac in factors:
            if isinstance(fac, sp.Pow) and fac.exp == -1:
                k = cell(fac.base)
                if k[0] != "mass":
                    raise ValueError("a denominator is not a cell mass")
                kinds.setdefault("den", []).append(k)
            else:
                k = cell(fac)
                kinds.setdefault(k[0], []).append(k)
        if any(len(v) != 1 for v in kinds.values()):
            raise ValueError("a term is not m(a', lv) · f(s, lv)")
        if sorted(kinds) == ["moment"]:
            # A FIXED POINT d(s) = s: m(s, lv)·f(s, lv) = ∫ y f(y, s, lv) dy, the
            # mass having cancelled against the regression's denominator.
            (_, a1, l1) = kinds["moment"][0]
            s, lv = a1, l1
        elif sorted(kinds) == ["den", "mass", "moment"]:
            (_, a1, l1), (_, a2, l2), (_, s, lv) = (kinds["moment"][0], kinds["den"][0],
                                                   kinds["mass"][0])
            if (a1, l1) != (a2, l2) or l1 != lv:
                raise ValueError("the regression and the mass are not at matching cells")
        else:
            raise ValueError("a term is not m(a', lv) · f(s, lv)")
        if (s, lv) in seen:
            raise ValueError(f"cell ({s}, {lv}) occurs twice")
        seen[(s, lv)] = a1
        if policy.setdefault(s, a1) != a1:
            raise ValueError("the policy depends on the covariate")
    levels = tuple(sorted({s for s, _ in seen}))
    cov = tuple(sorted({lv for _, lv in seen}))
    if len(seen) != len(levels) * len(cov):
        raise ValueError("the cells do not cover the product of the supports")
    if any(policy[s] not in levels for s in levels):
        raise ValueError("the policy leaves the treatment support")
    return levels, cov, policy


def _sorted_call(nuisance, values: Dict) -> sp.Expr:
    """Call an unparameterised nuisance: the compiler rebinds positional
    arguments onto its conditioning coordinates SORTED BY NAME
    (:func:`autoeif._pipeline.compiler._unfold_nuisance_atoms`), so the call is
    built in that order rather than trusted to the caller."""
    return nuisance(*[values[k] for k in sorted(values, key=lambda s: s.name)])


def two_stage_ipsi_target(outcome, stages: Sequence, delta):
    """``(estimand, nuisances)`` for ``ψ_δ = E_{X₁}[m₁₁ q₁ + m₁₀ q₀]`` (Kennedy 2019).

    ``stages = ((X₁, A₁), (X₂, A₂))`` are registered RVs (covariate, binary
    treatment) and ``outcome`` the registered outcome RV, so ``H₁ = X₁`` and
    ``H₂ = (X₁, A₁, X₂)``; ``delta`` is a positive SymPy number or symbol.

    * ``pi1 = E[A₁ | X₁]``, ``pi2 = E[A₂ | X₁, A₁, X₂]``, ``mu = E[Y | H₂, A₂]``;
    * ``m1a = E[ μ(H₂, 1)·q₁(π₂) + μ(H₂, 0)·q₀(π₂) | A₁ = a, X₁ ]`` -- the
      pseudo-regression, declared literally (it depends on δ and on π₂);
    * the shifted propensities are the public ``IncrementalPropensityShift``.
    """
    from .dsl import E, Estimand, IncrementalPropensityShift, Nuisance

    (X1, A1), (X2, A2) = stages
    x1, a1, x2, a2 = (v.symbol() for v in (X1, A1, X2, A2))
    pi1 = Nuisance("pi1", E(A1 | x1))
    pi2 = Nuisance("pi2", E(A2 | (x1, a1, x2)))
    mu = Nuisance("mu", E(outcome | (x1, a1, x2, a2)))

    def stage_two(a1val):
        p2 = _sorted_call(pi2, {a1: a1val, x1: x1, x2: x2})
        q1 = IncrementalPropensityShift(propensity=p2, delta=delta, level=1)
        q0 = IncrementalPropensityShift(propensity=p2, delta=delta, level=0)
        return (_sorted_call(mu, {a1: a1val, a2: 1, x1: x1, x2: x2}) * q1
                + _sorted_call(mu, {a1: a1val, a2: 0, x1: x1, x2: x2}) * q0)

    m11 = Nuisance("m11", E(stage_two(1), given=(sp.Eq(a1, 1), x1)))
    m10 = Nuisance("m10", E(stage_two(0), given=(sp.Eq(a1, 0), x1)))
    p1 = pi1(x1)
    outer = (m11(x1) * IncrementalPropensityShift(propensity=p1, delta=delta, level=1)
             + m10(x1) * IncrementalPropensityShift(propensity=p1, delta=delta, level=0))
    return Estimand(E(outer, over=(X1,))), [pi1, pi2, mu, m11, m10]


def parse_two_stage_ipsi(estimand):
    """``(outcome, ((X₁, A₁), (X₂, A₂)), delta)`` read off an estimand of the
    shape :func:`two_stage_ipsi_target` builds; ``ValueError`` otherwise.

    Only the coordinates and δ are read here. Whether the estimand IS that
    target is decided by the caller, which rebuilds it and compares lowerings.
    """
    from .dsl import RV, Estimand, Expectation
    from .symbols import all_nuisance_atoms, all_rvs, is_continuous

    if not isinstance(estimand, Estimand) or not isinstance(estimand.expr, Expectation):
        raise ValueError("not an explicit Estimand(E(...))")
    outer = estimand.expr
    if outer.given or len(outer.over) != 1 or not isinstance(outer.over[0], RV):
        raise ValueError("the outer expectation is not over exactly one variable")
    X1 = outer.over[0]
    target = outer.target
    if not isinstance(target, sp.Basic):
        raise ValueError("the integrand is not an expression")
    reg = all_nuisance_atoms()
    calls = [f for f in target.atoms(sp.Function) if type(f) in reg]
    stage1 = []
    for f in calls:
        n = reg[type(f)]
        e = n.expr
        if isinstance(e, Expectation) and isinstance(e.target, RV) and tuple(e.given) == (
                X1.symbol(),):
            stage1.append((f, n))
    if len(stage1) != 1:
        raise ValueError("no unique stage-one propensity E[A₁ | X₁] in the integrand")
    A1 = stage1[0][1].expr.target
    if is_continuous(A1.symbol()):
        raise ValueError("the stage-one treatment is not discrete")
    inner_defs = [reg[type(f)] for f in calls if f is not stage1[0][0]]
    found = {}
    for n in inner_defs:
        e = n.expr
        if not isinstance(e, Expectation) or not isinstance(e.target, sp.Basic):
            continue
        for g in e.target.atoms(sp.Function):
            if type(g) not in reg:
                continue
            ge = reg[type(g)].expr
            if isinstance(ge, Expectation) and isinstance(ge.target, RV):
                found[reg[type(g)].name] = ge
    rvs = {r.name: r for r in all_rvs()}
    a2 = [ge for ge in found.values()
          if not is_continuous(ge.target.symbol()) and ge.target.symbol() != A1.symbol()]
    ys = [ge for ge in found.values() if is_continuous(ge.target.symbol())]
    if len(a2) != 1 or len(ys) != 1:
        raise ValueError("the pseudo-regressions do not read one stage-two propensity "
                         "and one outcome regression")
    A2s = a2[0].target.symbol()
    cond2 = {c.symbol() if hasattr(c, "symbol") else c for c in a2[0].given}
    x2 = cond2 - {X1.symbol(), A1.symbol()}
    if len(x2) != 1:
        raise ValueError("the stage-two history is not (X₁, A₁, X₂)")
    X2s = next(iter(x2))
    Ys = ys[0].target.symbol()
    free = target.free_symbols - set(all_rvs())
    for n in inner_defs:
        if isinstance(n.expr, Expectation) and isinstance(n.expr.target, sp.Basic):
            free |= n.expr.target.free_symbols - set(all_rvs())
    if len(free) == 1:
        delta = next(iter(free))
    elif not free:
        raise ValueError("δ is numeric; the reader recovers only a symbolic δ, and the "
                         "rebuilt target is compared by lowering in any case")
    else:
        raise ValueError(f"more than one free parameter {sorted(map(str, free))}")
    def as_rv(sym):
        return RV(sym.name, continuous=is_continuous(sym))
    for sym in (X2s, A2s, Ys):
        if sym.name not in rvs:
            raise ValueError(f"{sym} is not a registered coordinate")
    return (as_rv(Ys), ((X1, A1), (as_rv(X2s), as_rv(A2s))), delta)


def table_polynomial(table, a, lv) -> sp.Expr:
    """The policy TABLE ``{(a', l'): d(a', l')}`` on {0,1}² as its multilinear
    interpolant in ``a`` and ``l``: ``Σ d(a', l')·1{a = a'}·1{l = l'}`` with
    ``1{x = 1} = x`` and ``1{x = 0} = 1 − x``."""
    def ind(x, v):
        return x if v == 1 else 1 - x
    return sp.Add(*[sp.Integer(int(img)) * ind(a, int(ka)) * ind(lv, int(kl))
                    for (ka, kl), img in dict(table).items()])


def two_stage_mtp_target(outcome, stages: Sequence, tables: Sequence, *,
                         name: str = "m", mechanism_name: str = "g"):
    """``(estimand, nuisances)`` for the two-stage modified treatment policy
    (Díaz et al. 2023, Theorem 1), through the package's own
    :func:`autoeif.sequential_intervention_model`.

    ``stages = ((L₁, A₁), (L₂, A₂))`` are registered binary RVs, ``tables`` one
    policy table per stage ``{(a, l): d(a, l)}``; ``d_t`` reads the stage's
    current covariate.
    """
    from .sequential import Stage, sequential_intervention_model

    def make(t):
        L = stages[t][0]
        tab = dict(tables[t])
        return lambda a, h: table_polynomial(tab, a, h[L.name])

    model = sequential_intervention_model(
        stages=[Stage(covariates=(stages[t][0],), action=stages[t][1], intervention=make(t))
                for t in range(2)],
        outcome=outcome, name=name, mechanism_name=mechanism_name)
    return model.estimand, model.nuisances


def parse_two_stage_mtp(estimand):
    """``(outcome, ((L₁, A₁), (L₂, A₂)), (table₁, table₂))`` read off an estimand
    of the shape :func:`two_stage_mtp_target` builds; ``ValueError`` otherwise.

    The stages come from the registered regressions' definitions; each table
    from the weight on the regression at level 1 -- the indicator
    ``1{d_t(A_t, L_t) = 1}`` -- evaluated on the four cells. Every stage
    coordinate must be declared discrete: the class is the binary-support one,
    and a continuous coordinate is a different model, not this one restated.
    Whether the estimand IS that target is decided by the caller, by lowering.
    """
    return _parse_two_stage_mtp(estimand)[:3]


def two_stage_mtp_heads(estimand) -> Dict[str, str]:
    """The DSL's OWN names for the two regressions and, where declared, the two
    treatment mechanisms, keyed by the typed kind's names ``m_1, m_2, g_1,
    g_2``. Found structurally -- the regressions from the estimand, each
    mechanism as the registered pmf of ``A_t`` given exactly ``H_t`` -- never by
    name."""
    return _parse_two_stage_mtp(estimand)[3]


def _parse_two_stage_mtp(estimand):
    from .dsl import RV, Estimand, Expectation, Prob
    from .symbols import all_nuisance_atoms, is_continuous

    if not isinstance(estimand, Estimand) or not isinstance(estimand.expr, Expectation):
        raise ValueError("not an explicit Estimand(E(...))")
    outer = estimand.expr
    if outer.given or outer.over or not isinstance(outer.target, sp.Basic):
        raise ValueError("the outer expectation is not an unconditional average")
    reg = all_nuisance_atoms()

    def regression_in(expr):
        calls = [f for f in expr.atoms(sp.Function) if type(f) in reg
                 and getattr(reg[type(f)], "params", ()) and len(f.args) == 1]
        heads = {type(f) for f in calls}
        if len(heads) != 1:
            raise ValueError("not a combination of ONE stage regression at levels")
        head = next(iter(heads))
        return head, reg[head]

    def stage_of(n):
        e = n.expr
        if not isinstance(e, Expectation) or len(n.params) != 1:
            raise ValueError(f"{n.name} is not a level-indexed conditional mean")
        fixed = [c for c in e.given if isinstance(c, sp.Eq)]
        free = [c.symbol() if hasattr(c, "symbol") else c for c in e.given
                if not isinstance(c, sp.Eq)]
        if len(fixed) != 1 or fixed[0].rhs != n.params[0]:
            raise ValueError(f"{n.name} does not fix its treatment at its level")
        return fixed[0].lhs, free, e.target

    def table_from(expr, head, A, L):
        c1 = sp.expand(sp.diff(expr, head(1)))
        tab = {}
        for a in (0, 1):
            for lv in (0, 1):
                v = c1.xreplace({A: a, L: lv})
                if not (v.is_number and v in (0, 1)):
                    raise ValueError("the stage weight is not a {0,1} indicator of a policy")
                tab[(a, lv)] = int(v)
        if sp.expand(expr - c1 * head(1) - (1 - c1) * head(0)) != 0:
            raise ValueError("the weights are not 1{d = 1} and 1{d = 0}")
        return tab

    head1, n1 = regression_in(outer.target)
    A1, free1, target1 = stage_of(n1)
    if len(free1) != 1:
        raise ValueError("the stage-one history is not one covariate")
    L1 = free1[0]
    head2, n2 = regression_in(target1)
    A2, free2, Y = stage_of(n2)
    rest = [v for v in free2 if v not in (L1, A1)]
    if len(rest) != 1 or set(free2) != {L1, A1, rest[0]}:
        raise ValueError("the stage-two history is not (L₁, A₁, L₂)")
    L2 = rest[0]
    tab1 = table_from(outer.target, head1, A1, L1)
    tab2 = table_from(target1, head2, A2, L2)
    Ys = Y.symbol() if hasattr(Y, "symbol") else Y
    if not isinstance(Ys, sp.Symbol):
        raise ValueError("the terminal regression is not of one outcome")

    continuous = [v.name for v in (L1, A1, L2, A2) if is_continuous(v)]
    if continuous:
        raise ValueError(f"stage coordinate(s) {continuous} are declared continuous; the "
                         f"two-stage policy class has binary covariates and treatments")

    def mechanism(A, history):
        found = [n.name for n in reg.values()
                 if isinstance(n.expr, Prob) and len(n.params) == 1
                 and isinstance(n.expr.event, sp.Eq) and n.expr.event.lhs == A
                 and n.expr.event.rhs == n.params[0]
                 and {c.symbol() if hasattr(c, "symbol") else c
                      for c in n.expr.given} == set(history)
                 and len(n.expr.given) == len(history)]
        return found[0] if len(found) == 1 else None
    heads = {"m_1": n1.name, "m_2": n2.name}
    for key, A, hist in (("g_1", A1, (L1,)), ("g_2", A2, (L1, A1, L2))):
        name = mechanism(A, hist)
        if name is not None:
            heads[key] = name

    def as_rv(sym):
        return RV(sym.name, continuous=is_continuous(sym))
    return (as_rv(Ys), ((as_rv(L1), as_rv(A1)), (as_rv(L2), as_rv(A2))),
            (tuple(sorted(tab1.items())), tuple(sorted(tab2.items()))), heads)


def trajectory_policy_value_target(stages: Sequence, reward, policy) -> sp.Expr:
    """``E_P[R · Π_t π^e(A_t | S_t)/π^b_t(A_t | H_t)]`` -- the policy value.

    ``stages`` are ``(state, action)`` :class:`~autoeif.dsl.RV` pairs in time order,
    ``reward`` the terminal reward RV and ``policy`` the evaluation policy's SymPy
    head, called ``policy(a_t, s_t)``. Each behaviour policy ``π^b_t`` is the ratio of
    two marginals of the one joint density, so it is a functional of ``P``; the
    evaluation policy is whatever head the caller passes (declared ``Fixed`` by the
    typed kind). Built by the MDP add-on's own construction, so the two surfaces
    state one functional; the joint density's arguments are in trajectory order,
    which must also be the coordinates' registration order (the caller registers
    them so).
    """
    from .mdp._estimand import (
        build_policy_value_estimand,
        build_two_stage_policy_value_estimand,
    )

    S_list = [s for s, _a in stages]
    A_list = [a for _s, a in stages]
    if len(stages) == 2:
        # Two stages: the construction the MDP add-on's two-stage builder
        # uses, so the typed kind and the MDP surface state ONE
        # functional with one lowered form and one compiled derivative.
        _pi_b, psi_expr = build_two_stage_policy_value_estimand(S_list, A_list, reward,
                                                                policy)
        return psi_expr
    _pi_b, psi_expr = build_policy_value_estimand(S_list, A_list, reward, policy)
    return psi_expr
