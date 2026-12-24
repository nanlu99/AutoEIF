"""Auto-recognise integrals against density atoms as ``Expectation`` nodes.

This pass turns::

    ∫ g · f(arg_1, …, arg_n) d(integrate_out)

into::

    Expectation(g_subbed, *cond_rvs, *eq_conditions)
        · partial_density(*surviving_args)

where ``f`` is a recognised density Function (``JOINT_DENSITY`` or any
per-RV ``MARGINAL_DENSITY[r]``). For each argument position ``i`` of the
density, ``arg_i`` falls into one of three buckets:

- **bound**     — ``arg_i`` is a registered RV symbol that appears in
                  the integral's bound vars. The recogniser integrates
                  over this position.
- **free-RV**   — ``arg_i`` is a registered RV symbol NOT in the bound
                  vars. The position becomes a conditioning argument of
                  the resulting ``Expectation`` and a free argument of
                  the residual partial density.
- **constant**  — ``arg_i`` is anything else: a star symbol (point-mass
                  observation), a user-supplied constant (e.g. ``x`` in
                  ``E[Y | X = x]``), or any non-RV expression. The
                  recogniser substitutes ``rv_i ↦ arg_i`` into ``g`` and
                  attaches ``Eq(rv_i, arg_i)`` as a structured
                  conditioning argument of the ``Expectation``.

Design rationale:

The recogniser reads the density's argument list as the conditioning
structure, so partial applications like ``f(Y, x_const)`` or
``f(T_star, Δ_star, Z)`` are recognised, and every density-factor flavour
gets a uniform ``Expectation × partial-density`` decomposition.

The pass runs *after* the refolder + user identities and is idempotent:
applying it twice yields the same result as once. Integrals whose body
does NOT factor cleanly as ``g · density_call`` are left untouched.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Mapping, NamedTuple

import sympy as sp

from .. import density_binding
from ..symbols import (
    JOINT_DENSITY,
    MARGINAL_DENSITY,
    Expectation,
    Held,
    all_rvs,
    get_star,
    perturbed_atoms,
    same_head,
)
from ..symbols import (
    is_continuous as _is_continuous,
)
from ..target import TargetProgram


class _DensityInfo(NamedTuple):
    """Per-position classification of a density Function call's args."""
    density_func: sp.Function
    all_args: tuple                      # the actual call args
    rv_at_position: tuple                # canonical RV symbol per position
    bound: dict                          # arg index -> RV symbol (in bound)
    free_rv: dict                        # arg index -> RV symbol (not bound)
    const: dict
    #: arg index -> expression that mentions a coordinate or an integration
    #: variable (``A - delta``): the call is a weight at this position, and
    #: no fold may condition on it.
    weight: dict = {}                          # arg index -> constant Expr


def _classify_density_call(
    call: sp.Expr, bound_vars: "frozenset[sp.Symbol]"
) -> "_DensityInfo | None":
    """Classify a density Function call's arguments by position.

    Returns ``None`` if ``call`` is not a recognised density. Recognised
    densities:

    - ``JOINT_DENSITY(arg_1, …, arg_n)`` — n positions, mapped 1:1 to
      ``all_rvs()`` in registration order.
    - ``MARGINAL_DENSITY[r](arg)`` — 1 position, mapped to ``r``.

    The arity must match the registry; otherwise the call is treated as
    a point-mass evaluation, not a density factor.
    """
    if not isinstance(call, sp.Function):
        return None

    if same_head(call.func, JOINT_DENSITY):
        rvs = all_rvs()
        if len(call.args) != len(rvs):
            return None
        rv_at = tuple(rvs)
    else:
        # Per-RV marginal — exactly one arg, function class is the
        # registered marginal Function for some RV.
        marg_rv = None
        for rv_sym, marg_func in MARGINAL_DENSITY.items():
            if same_head(call.func, marg_func):
                marg_rv = rv_sym
                break
        if marg_rv is not None and len(call.args) == 1:
            rv_at = (marg_rv,)
        else:
            # A partial marginal this derivation generated for itself
            # (``f_A_Z_W``, ``f_S_W_A_M``, …). Its meaning -- which
            # coordinates, in which order -- is read from the binding table
            # the pass that created it recorded, never from the name, so it
            # is as much a density as the joint it was integrated from and
            # a further integration against it is the same rule again.
            binding = density_binding.active_bindings().get(type(call).__name__)
            if binding is None or not binding.perturbed \
                    or len(call.args) != len(binding.coordinates):
                return None
            by_name = {rv.name: rv for rv in all_rvs()}
            if any(c not in by_name for c in binding.coordinates):
                return None
            rv_at = tuple(by_name[c] for c in binding.coordinates)

    bound = {}
    free_rv = {}
    const = {}
    weight = {}
    for i, arg in enumerate(call.args):
        rv = rv_at[i]
        if arg == rv and rv in bound_vars:
            bound[i] = rv
        elif arg == rv:
            # The RV symbol itself appears in this position but is not
            # being integrated out.
            free_rv[i] = rv
        elif isinstance(arg, sp.Symbol) and arg in bound_vars:
            # Dummy-variable case: the engine's intermediate forms use
            # placeholder symbols (e.g. ``Yp``, ``Mp``) for positions that
            # would otherwise be the registered RV ``Y``, ``M``. When such
            # a dummy appears at a position whose canonical RV is the one
            # being marginalised, treat the position as bound — the
            # partial-density factor is still named after the registered
            # RV at that position.
            bound[i] = rv
        else:
            # Any other expression: a star, a constant symbol, a Function
            # call, etc. It is a LEVEL the density is evaluated at -- and the
            # fold will condition on ``rv = arg`` -- only if it is genuinely
            # fixed from the point of view of this integral: free of every
            # registered coordinate and of every integration variable. A
            # shifted or tilted argument such as ``A - delta`` mentions the
            # coordinate itself; conditioning ``A`` on ``A - delta`` is not a
            # level (SymPy reduces it to ``False`` when ``delta`` is signed),
            # and the call is a *weight* the integrand carries, not the law's
            # measure. Such a call is not a density candidate at all: it stays
            # an ordinary factor, which is how the recogniser treats every
            # density factor that is not a level.
            fixed_here = not (arg.free_symbols & (set(all_rvs()) | set(bound_vars)))
            if fixed_here:
                const[i] = arg
            else:
                weight[i] = arg

    return _DensityInfo(
        density_func=call.func,
        all_args=tuple(call.args),
        rv_at_position=rv_at,
        bound=bound,
        free_rv=free_rv,
        const=const,
        weight=weight,
    )


def _split_factors(body: sp.Expr) -> tuple:
    """Return ``body`` flattened into a tuple of multiplicative factors."""
    return body.args if isinstance(body, sp.Mul) else (body,)


def _partial_density_factor(info: _DensityInfo) -> sp.Expr:
    """Build the residual partial-density factor for a partial integration.

    ``info`` carries the per-position classification of the original
    density-call args. The residual factor is the partial marginal of
    ``f`` over the bound positions, evaluated at the surviving args:

        f(arg_1, …, arg_n) integrated over bound positions
            = f_{<surviving rv names>}(<surviving args>)

    Naming convention:

    - When the joint density is integrated to a single-RV marginal, we
      reuse the existing ``MARGINAL_DENSITY[r]`` Function so SymPy's
      structural equality lets cancellations happen automatically.
    - For multi-RV partial marginals we synthesise a new Function whose
      name is canonical: ``f_<sorted-rv-names>``.

    Returns ``sp.S.One`` when no positions survive (i.e. the integral
    binds every position).
    """
    surviving = [
        i for i in range(len(info.all_args))
        if i not in info.bound
    ]
    if not surviving:
        return sp.S.One

    surviving_rvs = [info.rv_at_position[i] for i in surviving]
    surviving_args = [info.all_args[i] for i in surviving]

    # Whatever name this factor ends up with, record what that name MEANS
    # while the defining integral is still in hand: which coordinates survive,
    # in which order, which were integrated out, and against which base
    # density. Downstream verification receives a binding table rather than a
    # list of names it is asked to trust. See ``autoeif.density_binding``.
    # The definition is written at the GENERIC coordinates, not at the args
    # this particular call happened to carry. ``f_R`` is the function
    # ``r -> integral f(r, Y) dY``; recording it as the integral at ``R = 0``
    # would make the same head mean two different things in one derivation the
    # moment both arms appear, which is a naming artefact rather than an
    # ambiguity in the mathematics.
    bound_rvs = tuple(info.rv_at_position[i] for i in sorted(info.bound))
    definition = sp.Integral(
        info.density_func(*info.rv_at_position),
        *[(info.rv_at_position[i], -sp.oo, sp.oo) for i in sorted(info.bound)],
    )
    base_name = info.density_func.__name__
    source = density_binding.active_bindings().get(base_name)
    if source is not None and info.density_func != JOINT_DENSITY \
            and info.density_func not in MARGINAL_DENSITY.values():
        # Integrating a GENERATED partial marginal further. The new head's
        # meaning is written against the base density the source was
        # marginalised from, with every integrated-out coordinate listed in
        # registration order, so that ``∫ f_S_W_A_Z dZ`` and
        # ``∫∫∫ f dZ dM dY`` -- the same function reached by two routes --
        # bind the name ``f_S_W_A`` to ONE definition rather than two
        # spellings of it.
        by_name = {rv.name: rv for rv in all_rvs()}
        gone = set(source.integrated_out) | {rv.name for rv in bound_rvs}
        bound_rvs = tuple(rv for rv in all_rvs() if rv.name in gone)
        base_head = JOINT_DENSITY if source.base == JOINT_DENSITY.__name__ \
            else sp.Function(source.base)
        base_name = source.base
        definition = sp.Integral(
            base_head(*all_rvs()) if base_head == JOINT_DENSITY
            else base_head(*[by_name[c] for c in source.coordinates]),
            *[(rv, -sp.oo, sp.oo) for rv in bound_rvs],
        )

    # Single-RV survivor → reuse the registered MARGINAL_DENSITY[r] so
    # downstream refolders / identities see the canonical name.
    if len(surviving_rvs) == 1 and surviving_rvs[0] in MARGINAL_DENSITY:
        head = MARGINAL_DENSITY[surviving_rvs[0]]
        density_binding.record(
            head.__name__, coordinates=(surviving_rvs[0],),
            integrated_out=bound_rvs, role=density_binding.RV_MARGINAL,
            base=base_name, perturbed=True,
            definition=definition,
        )
        return head(*surviving_args)

    # Multi-RV partial marginal — synthesise a canonical name. Order by
    # RV registration so ``f_T_Delta`` and ``f_Delta_T`` produce the
    # same Function (avoids redundant non-canonical names).
    rvs_in_reg_order = all_rvs()
    ordered = [rv for rv in rvs_in_reg_order if rv in surviving_rvs]
    name = "f_" + "_".join(rv.name for rv in ordered)
    fn = sp.Function(name)
    density_binding.record(
        name, coordinates=tuple(ordered), integrated_out=bound_rvs,
        role=density_binding.PARTIAL_MARGINAL,
        base=base_name, perturbed=True,
        definition=definition,
    )
    # Reorder args to match the canonical RV ordering above.
    arg_map = dict(zip(surviving_rvs, surviving_args))
    ordered_args = [arg_map[rv] for rv in ordered]
    return fn(*ordered_args)


def _rewrite_one(integral: sp.Integral) -> sp.Expr:
    """Try to rewrite a single Integral as ``Expectation × partial-density``.

    Pre-conditions for firing:

    - body factors as ``g · density_call`` with exactly one density factor;
    - every integration variable appears as a *bound* position of the
      density (i.e. the density's argument-set covers ``bound_vars``).

    Special cases:

    - ``g == 1`` AND no constants among the density positions: this is
      just a partial-marginal density (e.g. ``∫f(Y,X)dY = f_X(X)``);
      defer to :func:`_partial_density_factor` directly.
    - ``g == 1`` AND there ARE constants among the density positions:
      this is a point-mass-evaluated marginal (e.g. ``∫f(Y,x_const)dY =
      f_X(x_const)``) — emit the partial-density factor evaluated at
      the constant. *Important*: we still skip when there are NO bound
      positions (the integral isn't really a density-marginal then).
    """
    if any(len(lim) != 3 or tuple(lim[1:]) != (-sp.oo, sp.oo)
           for lim in integral.limits):
        return integral
    bound_vars = frozenset(lim[0] for lim in integral.limits)
    if len(bound_vars) != len(integral.limits):
        return integral
    factors = _split_factors(integral.function)
    classified = []
    for f in factors:
        info = _classify_density_call(f, bound_vars)
        if info is not None:
            classified.append((f, info))
    if not classified:
        return integral

    # The MEASURE of the integral is a density call whose bound positions
    # are exactly the integration variables. Any other density call in the
    # integrand is an ordinary function of the bound and free coordinates
    # (a propensity written as a ratio of marginals, a tilted weight, a
    # partial marginal at the same coordinate): ``∫ g·ρ_2·ρ dv = E_ρ[g·ρ_2]``
    # is the same rule with ``ρ_2`` inside the integrand, and demanding a
    # single density factor left every integral of that kind unrecognised.
    # When several calls cover the variables the one with the most
    # coordinates is taken, ties broken canonically; every choice is a valid
    # factorisation, this one is merely the most readable.
    covering = []
    for f, info in classified:
        # Soundness: every bound integration variable must be a position of
        # the density that's being integrated *out*. We compare against the
        # actual *args* at the bound positions (which may be dummies like
        # ``Yp`` rather than the registered RV symbols), so this works for
        # both ``Integral(f(Y,X,Z), (Y, …))`` and the engine-internal
        # dummy-variable form ``Integral(f(Yp,X,Z), (Yp, …))``.
        bound_pos_args = {info.all_args[i] for i in info.bound}
        if bound_pos_args == set(bound_vars) and len(info.bound) == len(bound_vars):
            covering.append((f, info))
    if not covering:
        # No single density carries every integration variable. That is not a
        # failure of the rule; it is a PRODUCT measure. A cross-world
        # functional integrates against one population's law in one coordinate
        # and another's in a second --
        #
        #     int int g(z, m, w) f_{Z|W}(z|w) f_{M|W}(m|w) dz dm
        #
        # -- and no joint density of (Z, M) appears anywhere, because the
        # object is deliberately not built from one. Fubini lets the
        # coordinates be taken one measure at a time, and each step is then
        # the ordinary rule again. The result is the nested form the papers
        # write, with the coordinate that is still outstanding held.
        if not _PEEL_ENABLED:
            # Peeling is the LAST resort, not the first: a user identity that
            # names this product-measure integral (a Markov transition, an
            # importance-weighted value) should get to see it whole. The
            # derivation runs the identity loop to a fixed point without
            # peeling and only then, on whatever nobody could name, with it.
            return integral
        return _peel_partial_measure(integral, classified, factors, bound_vars)
    covering.sort(key=lambda fi: (-len(fi[1].all_args), sp.srepr(fi[0])))
    rho, info = covering[0]

    others = [f for f in factors if f is not rho]
    g = sp.Mul(*others) if others else sp.S.One

    # An ``Expectation`` atom binds a coordinate by its registered symbol. When
    # the measure binds a coordinate through a renamed dummy (the compiler's
    # capture-avoiding rename of a parameterised nuisance) while the registered
    # symbol of that same coordinate occurs FREE in the integrand -- the
    # nuisance's own argument, the observation's time inside a risk set --
    # the atom needs two variables for one coordinate: the fresh copy it
    # integrates and the enclosing value it holds. It gets them by ALIASING:
    # the free occurrences are renamed to a private symbol that the atom
    # records as ``Held(alias, coordinate)``, and the dummy becomes the
    # coordinate's own symbol, which is what the atom integrates.
    aliases = []
    renames = {}
    for i in info.bound:
        arg, canonical = info.all_args[i], info.rv_at_position[i]
        if arg == canonical:
            continue
        # A canonical name can itself be another position's integration
        # variable (including a cycle). It is then owned by this integral,
        # and must participate in the simultaneous rename, not become Held.
        if canonical not in bound_vars and _occurs_free(g, canonical):
            alias = sp.Dummy(f"{canonical.name}_held", real=True)
            g = _replace_free(g, canonical, alias)
            aliases.append(Held(alias, canonical))
        renames[arg] = canonical
    if renames:
        g = _substitute_levels(g, renames)

    # Scope safety. The new ``Expectation`` node binds every RV symbol of
    # its body that it does not list as a conditioning argument, so a
    # coordinate that is HELD at this level -- bound by an enclosing
    # integral, or a genuinely free parameter of ``g`` -- must be listed,
    # and the only coordinates the measure lets us list are its free-RV
    # positions. A held coordinate the measure does not carry (an inner
    # ``E[Y | M, Z]`` integrated against ``f(Z | W)`` with ``M`` held, the
    # cross-world product of a mediation functional) has no honest
    # spelling in this atom set, so the integral is left as it is.
    # Event conditions ``Eq(rv, level)`` of inner atoms fix a level and hold
    # nothing free; they never block.
    # A coordinate the measure binds through a renamed dummy is integrated
    # here under its own symbol after the rename above, so it is listed by
    # that symbol -- otherwise it would count as held as well as bound.
    listed = set(bound_vars) | set(info.free_rv.values()) | set(renames.values())
    held = _free_rvs_outside_expectations(g, set(all_rvs()))
    for atom in g.atoms(sp.Function):
        if not isinstance(atom, Expectation):
            continue
        for cond in atom.args[1:]:
            if isinstance(cond, Held):
                held |= {x for x in cond.coordinate.free_symbols if x in all_rvs()}
            elif isinstance(cond, sp.Symbol) and cond in all_rvs():
                held.add(cond)
    # Coordinates that are neither integrated here nor carried by the measure
    # are PARAMETERS of the new atom. The identity is
    #
    #     int g(v, m) f_{V,C}(v, c) dv  =  f_C(c) * E[ g(V, m) | C = c ]
    #
    # for each fixed m, so the fold is sound for held m exactly as it is for
    # none -- what it needs is a way to SAY that m is held, which is what
    # ``Held`` is for. Listing m among the conditions would claim a different
    # (and wrong) conditional law, which is why ``Held`` is used.
    parameters = tuple(sorted(held - listed, key=lambda x: x.name))
    # Holding a coordinate is the honest spelling when NO measure carries it.
    # If some other factor of this very integrand is a density call in that
    # coordinate, then a measure for it is present and this fold is simply
    # premature: firing now would bury that density inside the new atom's
    # body, where nothing can use it as a measure again, and the coordinate
    # would be integrated at an outer level against nothing at all. Leaving
    # the integral alone costs one pass; folding it wrongly cannot be undone.
    if parameters and any(
            _is_density_shaped(n) and any(n.has(p) for p in parameters)
            for f in factors if f is not rho
            for n in f.atoms(sp.Function)):
        return integral

    partial = _partial_density_factor(info)

    # Case g == 1: pure density manipulation — the result is just the
    # partial density factor (possibly evaluated at constants).
    if g == sp.S.One:
        return partial
    if info.weight:
        # Building the atom would condition ``rv`` on an expression that
        # mentions a coordinate -- ``A = A - delta`` -- which is not an event.
        # Integrating this call's BOUND positions out was fine (that is the
        # branch above); folding the rest against it is not. The integral
        # stays as written, with the shifted density as the weight it is.
        return integral

    # Build the Expectation node:
    #   - free-RV positions go in as plain conditioning RV args;
    #   - constant positions are substituted into g, AND attached as
    #     Eq(rv, value) conditioning args so the printer renders
    #     ``\\mathbb{E}[g | X = x_const]`` faithfully.
    cond_args = []
    g_subs = {}
    free_rvs = sorted(info.free_rv.values(), key=lambda s: s.name)
    cond_args.extend(free_rvs)
    # Constants in registration order (stable, deterministic):
    rvs_in_reg_order = all_rvs()
    for rv in rvs_in_reg_order:
        for i, arg in info.const.items():
            if info.rv_at_position[i] is rv:
                cond_args.append(sp.Eq(rv, arg))
                g_subs[rv] = arg
    # A condition that SymPy has already decided -- ``Eq(A, A - delta)`` is
    # ``False`` for signed ``delta`` -- is not a conditioning event, and an
    # atom carrying it has no meaning. No fold is better than a wrong one.
    if any(isinstance(c, sp.logic.boolalg.BooleanAtom) for c in cond_args):
        return integral
    cond_args.extend(Held(p) for p in parameters)
    cond_args.extend(aliases)
    g_eff = _substitute_levels(g, g_subs) if g_subs else g
    expectation = Expectation(g_eff, *cond_args)
    return expectation * partial


def _is_density_shaped(expr) -> bool:
    """Is ``expr`` an applied density of the law?

    Three ways to be one, all read from the registries rather than from a
    spelling: a registered perturbed atom (the joint, a per-RV marginal), a
    generated head this derivation has already bound, or a head whose name is
    ``f_`` followed by registered coordinate names -- a partial marginal some
    pass is about to bind. The third case is the one that matters here: a
    generated head is created before it is bound, and during that window it is
    still a density, whatever the binding table says yet.
    """
    if not isinstance(expr, sp.Function):
        return False
    head = type(expr)
    if head in perturbed_atoms():
        return True
    name = getattr(head, "__name__", "")
    if name in density_binding.active_bindings():
        return True
    if not name.startswith("f_"):
        return False
    parts = name[2:].split("_")
    known = {rv.name for rv in all_rvs()}
    return bool(parts) and all(p in known for p in parts)


def _peel_partial_measure(integral, classified, factors, bound_vars):
    """Integrate first the coordinates one measure claims exclusively.

    No single density carries every integration variable, which is what a
    PRODUCT measure looks like: a cross-world functional integrates against
    one population's law in one coordinate and another's in a second, and no
    joint density of the two appears anywhere because the object is
    deliberately not built from one::

        int int int b(z, m, w) f_{S,W,A,M}(0,w,0,m) f_{S,W,A,Z}(0,w,1,z)
                    / f_{S,W,A}(0,w,0)  dm dw dz

    Fubini lets the coordinates be taken one measure at a time, and each step
    is then the ordinary covering rule again. Which coordinates go first is
    decided structurally: a coordinate that appears as a bound position of
    exactly ONE density factor can only be measured by that factor, so that
    factor's exclusive coordinates are the innermost integral. Above, ``m``
    belongs only to the first density and ``z`` only to the second, while
    ``w`` is claimed by both -- so ``m`` (or ``z``) is peeled and ``w`` is
    left for the measure that still needs it.

    Taking the largest set a factor covers instead would pull ``w`` inside
    with ``m`` and strand the second density's own coordinate outside, which
    is not a different grouping of the same integral but a different integral.

    The leftover marginal the inner fold produces (``f_{S,W,A}(0,w,0)`` here)
    is exactly the denominator standing outside, and the two cancel, which is
    how the conditional density of the paper's notation reappears without
    anything having to recognise a ratio as one.
    """
    claims: "dict[sp.Symbol, int]" = {}
    per_factor = []
    for f, info in classified:
        covered = {info.all_args[i] for i in info.bound} & set(bound_vars)
        if info.weight:
            # This call cannot be conditioned on (see ``_rewrite_one``), so the
            # only fold it can take part in is integrating out a coordinate
            # that nothing else mentions: ``int f(y', a - d, l) dy'`` is
            # ``f_{A,L}(a - d, l)`` and needs no conditioning at all.
            covered = {v for v in covered
                       if not any(f2.has(v) for f2 in factors if f2 is not f)}
        per_factor.append((f, covered))
        for v in covered:
            claims[v] = claims.get(v, 0) + 1

    best = None
    for f, covered in per_factor:
        exclusive = {v for v in covered if claims.get(v) == 1}
        candidate = exclusive or covered
        if not candidate or candidate == set(bound_vars):
            continue
        outer = set(bound_vars) - candidate
        # A peel may not bury another coordinate's measure. Any OTHER density
        # that depends on a peeled coordinate travels inside with it, and if
        # that density is also the measure of a coordinate left outside, the
        # outer integral loses the measure it was to be taken against -- the
        # integral is still equal to itself, but nothing downstream can
        # recognise it any more. So such a candidate is not peeled.
        buries = False
        for f2, info2 in classified:
            if f2 is f or not any(f2.has(v) for v in candidate):
                continue
            if {info2.all_args[i] for i in info2.bound} & outer:
                buries = True
                break
        if buries:
            continue
        key = (0 if exclusive else 1, len(candidate), sp.srepr(f))
        if best is None or key < best[0]:
            best = (key, candidate)
    if best is None:
        return integral
    peeled = best[1]

    limits = {lim[0]: lim for lim in integral.limits}
    inner_limits = [limits[v] for v in integral.variables if v in peeled]
    outer_limits = [limits[v] for v in integral.variables if v not in peeled]
    if not inner_limits or not outer_limits:
        return integral

    # Only the factors that actually depend on the peeled coordinates move
    # inside; the rest are constants of that integration and belong outside
    # it, where they can meet the marginal the fold leaves behind.
    inside, outside = [], []
    for f in factors:
        (inside if any(f.has(v) for v in peeled) else outside).append(f)
    if not inside:
        return integral

    inner = sp.Integral(sp.Mul(*inside), *inner_limits)
    folded = _rewrite_one(inner)
    if folded == inner:
        # The inner integral did not fold either, so nesting it has bought
        # nothing and would only be flattened again.
        return integral
    body = sp.Mul(*outside) * folded if outside else folded
    return sp.Integral(body, *outer_limits)


def _occurs_free(expr, sym) -> bool:
    """Does ``sym`` occur free under the same scopes used by substitution?"""
    return sym in _level_free_symbols(expr)


def _replace_free(expr, sym, new):
    """Replace free occurrences with the shared capture-avoiding walk."""
    return _substitute_levels(expr, {sym: new})


def _level_free_symbols(expr) -> set:
    """Free symbols with the recogniser's implicit expectation binders.

    SymPy treats Expectation as an ordinary Function, so its free_symbols
    includes redrawn coordinates and local Held aliases. Conditions' levels
    and Held coordinates, however, are evaluated in the enclosing scope.
    """
    if isinstance(expr, Expectation):
        local = _expectation_body_bound_symbols(expr)
        free = _level_free_symbols(expr.args[0]) - local
        for c in expr.args[1:]:
            free |= _level_free_symbols(
                c.coordinate if isinstance(c, Held) else c.rhs if isinstance(c, sp.Eq) else c)
        return free
    if isinstance(expr, sp.Integral):
        free = _level_free_symbols(expr.function)
        # SymPy limits are ordered innermost first. A variable binds the
        # integrand and inner limits, but not its own external endpoints.
        for limit in expr.limits:
            free.discard(limit[0])
            for endpoint in limit[1:]:
                free |= _level_free_symbols(endpoint)
        return free
    if isinstance(expr, sp.Symbol):
        return {expr}
    return set().union(*(_level_free_symbols(a) for a in expr.args)) if expr.args else set()


def _substitute_levels(g: sp.Expr, subs: dict) -> sp.Expr:
    """Simultaneously substitute free levels without capturing bound occurrences.

    Expectation redraws every unlisted registered coordinate; explicit-event
    LHSs and Held aliases are local to its body too. Sigma conditions and held
    parameters remain functions of their enclosing values. Integral binders
    follow ordinary lexical scope, including the scope of nested endpoints.
    """
    subs = {k: sp.sympify(v) for k, v in subs.items() if k != v}
    if not subs:
        return g
    if isinstance(g, sp.Integral):
        variable, *endpoints = g.limits[-1]
        body = (sp.Integral(g.function, *g.limits[:-1])
                if len(g.limits) > 1 else g.function)
        inner = {k: v for k, v in subs.items() if k != variable}
        free = _level_free_symbols(body)
        if any(variable in _level_free_symbols(v) for k, v in inner.items() if k in free):
            # Rename only the occurrences this particular binder owns. In
            # particular, do not rename an inner expectation's fresh redraw.
            alias = sp.Dummy(variable.name, **variable.assumptions0)
            body = _substitute_levels(body, {variable: alias})
            variable = alias
        return sp.Integral(_substitute_levels(body, inner),
                           (variable, *(_substitute_levels(e, subs) for e in endpoints)))
    if isinstance(g, Expectation):
        body, conds = g.args[0], g.args[1:]
        bound = _bound_coordinates_of(g) | {c.lhs for c in conds if isinstance(c, sp.Eq)}
        aliases = {c.alias for c in conds if isinstance(c, Held) and c.alias != c.coordinate}
        inner = {k: v for k, v in subs.items() if k not in bound | aliases}
        new_conds = []
        for c in conds:
            if isinstance(c, Held):
                alias = c.alias
                coord = _substitute_levels(c.coordinate, subs)
                if isinstance(c.coordinate, sp.Symbol) and c.coordinate in subs:
                    # Realise the local alias at its enclosing level, using
                    # the same scoped walk as all other body substitutions.
                    inner[alias] = coord
                else:
                    new_conds.append(Held(alias, coord) if len(c.args) == 2 else Held(alias))
            elif isinstance(c, sp.Symbol) and c in inner:
                new_conds.append(sp.Eq(c, inner[c], evaluate=False))
            elif isinstance(c, sp.Eq):
                new_conds.append(sp.Eq(c.lhs, _substitute_levels(c.rhs, subs),
                                       evaluate=False))
            else:
                new_conds.append(c)
        # Realising a Held parameter introduces another replacement. Check all
        # such replacements before alpha-renaming any surviving local alias.
        free = _level_free_symbols(body)
        inserted = set().union(*(_level_free_symbols(v) for k, v in inner.items()
                                 if k in free))
        remaining_aliases = {c.alias for c in new_conds
                             if isinstance(c, Held) and c.alias != c.coordinate}
        renames = {a: sp.Dummy(a.name, **a.assumptions0)
                   for a in remaining_aliases & inserted}
        if renames:
            body = _substitute_levels(body, renames)
            new_conds = [Held(renames.get(c.alias, c.alias), c.coordinate)
                         if isinstance(c, Held) and len(c.args) == 2 else c
                         for c in new_conds]
        # An Expectation's redrawn coordinates are implicit, registry-bound
        # names: renaming A to an arbitrary dummy would change its law. Instead
        # name any inserted OUTER A by a fresh Held alias, retaining the redraw
        # of A and recording exactly where the free value comes from.
        free = _level_free_symbols(body)
        result_scope = Expectation(body, *new_conds)
        result_bound = _bound_coordinates_of(result_scope) | {
            c.lhs for c in new_conds if isinstance(c, sp.Eq)
        }
        conflicts = result_bound & set().union(*(
            _level_free_symbols(v) for k, v in inner.items() if k in free))
        external = {a: sp.Dummy(a.name, **a.assumptions0)
                    for a in sorted(conflicts, key=sp.default_sort_key)}
        if external:
            inner = {k: _substitute_levels(v, external) for k, v in inner.items()}
            new_conds.extend(Held(alias, coord) for coord, alias in external.items())
        return Expectation(_substitute_levels(body, inner), *new_conds)
    if isinstance(g, sp.Symbol):
        return subs.get(g, g)
    if not g.args:
        return g
    new_args = tuple(_substitute_levels(a, subs) for a in g.args)
    if new_args == g.args:
        return g
    return g.func(*new_args)


def _distribute_over_add(integral: sp.Integral) -> sp.Expr:
    """Distribute ``Integral(A + B, *limits) → Integral(A, *limits) + Integral(B, *limits)``.

    The recogniser expects the integrand body to be a single ``Mul``
    factoring as ``g · density_call``. When the body is an ``Add``
    (e.g. an IFT denominator that has been algebraically combined into
    a single fraction), the recogniser cannot see the density factor
    inside any of the addends. Distributing the outer Integral over
    the Add exposes each term's density factor.

    Guard: only distribute when at least one term contains a recognised
    density call. Otherwise the integral is a non-density measure
    (e.g. ``∫ g · dΛ`` for a Cox cumulative-hazard integral) and
    distributing would just split a canonically-merged form for no
    downstream benefit.
    """
    body = integral.function
    if not isinstance(body, sp.Add):
        return integral
    if not _add_has_density_term(body):
        return integral
    return sp.Add(*[sp.Integral(term, *integral.limits) for term in body.args])


def _add_has_density_term(add_expr: sp.Add) -> bool:
    """Return True if any addend in ``add_expr`` references a density call.

    Used to guard :func:`_distribute_over_add` against splitting
    non-density integrals (e.g. Stieltjes ``∫ g · dΛ``).
    """
    density_funcs = {JOINT_DENSITY} | set(MARGINAL_DENSITY.values())
    for term in add_expr.args:
        for sub in sp.preorder_traversal(term):
            if isinstance(sub, sp.Function) and type(sub) in density_funcs:
                return True
    return False


def _flatten_nested(integral: sp.Integral) -> sp.Expr:
    """Combine ``Integral(A · Integral(B, (V,)), (W,))`` → ``Integral(A·B, (V,W))``
    when ``A`` does not depend on ``V``.

    This exposes nested partial-marginal integrands as a single flat
    integral whose body factors as ``g · density_atom`` — the shape
    :func:`_rewrite_one` recognises.
    """
    body = integral.function
    factors = _split_factors(body)
    inner_ints = [f for f in factors if isinstance(f, sp.Integral)]
    if len(inner_ints) != 1:
        return integral
    inner = inner_ints[0]
    other_factors = [f for f in factors if f is not inner]
    A = sp.Mul(*other_factors) if other_factors else sp.S.One
    inner_bound = {lim[0] for lim in inner.limits}
    if A.free_symbols & inner_bound:
        return integral
    new_body = A * inner.function
    new_limits = tuple(inner.limits) + tuple(integral.limits)
    return sp.Integral(new_body, *new_limits)


def _expansion_terms(expr: sp.Basic, limit: int) -> int:
    """Saturating estimate of distributive expansion, without expanding.

    Add sums term counts, Mul multiplies them, and a positive integer
    power raises the count. Other nodes remain generators, but their
    children are checked too: SymPy's expansion descends into functions
    and integrals. Counts deliberately ignore cancellations. The local
    memo uses immutable expression keys, never registry or process state.
    This is a work estimate, not a bound on every SymPy algorithm's cost.
    """
    cap = limit + 1
    memo: dict[sp.Basic, int] = {}

    def count(node: sp.Basic) -> int:
        if node in memo:
            return memo[node]
        children = [count(arg) for arg in node.args]
        if any(n > limit for n in children):
            result = cap
        elif isinstance(node, sp.Add):
            result = min(cap, sum(children))
        elif isinstance(node, sp.Mul):
            result = 1
            for n in children:
                result = min(cap, result * n)
        elif isinstance(node, sp.Pow) and node.exp.is_Integer and node.exp > 0:
            base = children[0]
            # Avoid constructing a giant integer just to compare with cap.
            if base > 1 and node.exp >= cap.bit_length():
                result = cap
            else:
                result = min(cap, base ** int(node.exp))
        else:
            result = 1
        memo[node] = result
        return result

    return count(expr)


# This counts uncollected distributive terms, not the much smaller final
# polynomial. A deliberately generous budget preserves the established normal
# form where cancellation is tractable; overly aggressive deferral can move
# work into downstream equivalence checks. It is not a time/acceptance limit.
_CANCEL_EXPANSION_LIMIT = 2**23


def _cancel_commutative_parts(expr: sp.Expr) -> sp.Expr:
    """Cancel with a call-local memo and early noncommutative decomposition.

    SymPy's polynomial conversion expands its input *before* rejecting
    noncommutative expressions. Its fallback then splits Add/Mul arguments
    and repeats that work recursively. Conditional expectation handles can
    acquire noncommutative status from Boolean event arguments, even though
    their scalar interpretation does not authorize changing that status here.

    Use the same signsimp/factor_terms and ordered Add/Mul decomposition
    directly for such nodes. Every commutative part and every other node
    still goes through ordinary cancel. This is exact distributive algebra,
    not a commutativity assumption: noncommuting factor order is retained.
    No global SymPy callable/cache or registry state is modified. Immutable
    expression keys include arguments, assumptions and binding scopes.
    """
    memo: dict[sp.Expr, sp.Expr] = {}

    def cancel(node: sp.Expr) -> sp.Expr:
        if node in memo:
            return memo[node]
        if node.is_commutative is False and (node.is_Add or node.is_Mul):
            factored = sp.factor_terms(sp.signsimp(node), radical=True)
            if factored.is_commutative is False and (factored.is_Add or factored.is_Mul):
                commutative, other = [], []
                for arg in factored.args:
                    if arg.is_commutative is True and not arg.has(sp.Piecewise):
                        commutative.append(arg)
                    else:
                        other.append(arg)
                result = factored.func(
                    cancel(factored.func(*commutative)),
                    *(cancel(arg) for arg in other),
                )
            else:
                result = sp.cancel(node)
        else:
            result = sp.cancel(node)
        memo[node] = result
        return result

    return cancel(expr)


def _simplify_partial_density_ratios(expr: sp.Expr) -> sp.Expr:
    """Cancel matching partial-density factors in numerator/denominator.

    The recogniser emits structured partial-density Function calls
    (``f_X(x_const)``, ``f_T_Delta(T_star, Δ_star)``, etc.) as the
    surviving sub-density factor. When the same factor appears in both
    the numerator and denominator of a ratio (typical of conditional-
    expectation EIFs like the Ex6 form), they cancel under SymPy's
    ``together`` + ``cancel``. Preserve that normal form for modest
    expansions. For larger products of sums, global polynomial conversion
    can dwarf the actual derivation; this cosmetic pass instead retains
    the exact input, including all denominators and binding scopes. No
    approximation, new assumption, or mathematical acceptance is involved.
    The deterministic work decision is logged without printing the target.
    """
    combined = sp.together(expr)
    numerator, denominator = combined.as_numer_denom()
    if any(_expansion_terms(part, _CANCEL_EXPANSION_LIMIT) > _CANCEL_EXPANSION_LIMIT
           for part in (numerator, denominator)):
        logging.getLogger(__name__).info(
            "rational cancellation deferred: expansion estimate exceeds %d terms; "
            "retaining exact factored input", _CANCEL_EXPANSION_LIMIT,
        )
        return expr
    return _cancel_commutative_parts(combined)


def _free_rvs_outside_expectations(
    expr: sp.Expr, rvs: "set[sp.Symbol]"
) -> "set[sp.Symbol]":
    """Return the registered RV symbols of ``expr`` that are NOT bound
    by an enclosing :class:`Expectation` node.

    SymPy's ``free_symbols`` doesn't treat ``Expectation``'s first
    argument as a binding scope — but mathematically, the RVs inside
    ``Expectation(g)`` are dummies of integration. This helper walks
    the AST and collects RV symbols only when they appear *outside*
    every ``Expectation`` envelope.
    """
    if isinstance(expr, Expectation):
        # The body's RV symbols are bound by the atom, and an ``Eq(rv, level)``
        # event fixes ``rv``. A SIGMA-conditioning argument, however, is a
        # coordinate the atom is a function OF -- ``E[Y | M, ...]`` varies
        # with ``M`` -- so it is free at the enclosing level, as is any RV
        # symbol inside an event's level expression. Returning an empty set
        # here let the scalar-collapse pass treat ``E[E[Y | M, S=1] | S=0]``
        # as a scalar and drop the outer averaging over ``M``.
        out = set()
        for cond in expr.args[1:]:
            if isinstance(cond, Held):
                # A held coordinate is a PARAMETER of the atom, so it is as
                # free at the enclosing level as a sigma-conditioning one --
                # more so, in fact: the atom is a function of it and nothing
                # here binds it. What is free is the COORDINATE whose value is
                # held, not the alias the body spells it with.
                out |= {s for s in cond.coordinate.free_symbols if s in rvs}
            elif isinstance(cond, sp.Symbol):
                if cond in rvs:
                    out.add(cond)
            elif isinstance(cond, sp.Eq):
                out |= {s for s in cond.rhs.free_symbols if s in rvs}
        return out
    if isinstance(expr, sp.Symbol):
        return {expr} if expr in rvs else set()
    if isinstance(expr, sp.Atom):
        return set()
    out = set()
    for arg in expr.args:
        out |= _free_rvs_outside_expectations(arg, rvs)
    return out


def _bound_coordinates_of(node) -> "set[sp.Symbol]":
    """The registered coordinates an Expectation atom integrates over."""
    rvs = set(all_rvs())
    listed = set()
    for cond in node.args[1:]:
        if isinstance(cond, Held):
            # ``Held(M)`` holds M itself, so M is not integrated. ``Held(t, T)``
            # holds T's enclosing value under the name t, and the atom DOES
            # integrate its own copy of T.
            if len(cond.args) == 1 or cond.alias == cond.coordinate:
                listed |= {s for s in cond.coordinate.free_symbols if s in rvs}
        elif isinstance(cond, sp.Symbol):
            listed.add(cond)
        elif isinstance(cond, sp.Eq):
            if isinstance(cond.lhs, sp.Symbol):
                listed.add(cond.lhs)
            elif isinstance(cond.rhs, sp.Symbol):
                listed.add(cond.rhs)
    return rvs - listed


def _expectation_body_bound_symbols(node) -> set:
    """Names owned by this atom's body, including fixed-event coordinates."""
    return _bound_coordinates_of(node) | {
        c.lhs for c in node.args[1:] if isinstance(c, sp.Eq)
    } | {
        c.alias for c in node.args[1:]
        if isinstance(c, Held) and c.alias != c.coordinate
    }


def _apply_linearity(expr: sp.Expr) -> sp.Expr:
    """``E[k g | c] = k E[g | c]`` for a factor ``k`` the atom does not integrate.

    ``k`` is any non-numeric factor with no coordinate the atom integrates
    over: a star symbol, a parameter, a density at the observation, a nuisance
    at a conditioning coordinate. Linearity of the integral is the only fact
    used, so the rewrite is exact; what it buys is that a propagated nuisance
    term such as ``E[-A Y* / f(X*) | X = X*]`` becomes
    ``-(Y*/f(X*)) E[A | X = X*]``, which a declared regression can then be
    named from.

    Two deliberate limits, both about NORMAL FORM rather than mathematics.
    The atom is not distributed over a sum: the canonical IR is structural,
    certified candidates are pinned by their hash, and ``E[-3Y^2 + 6 Y theta
    - 1]`` and ``-3E[Y^2] + 6 theta E[Y] - 1`` are the same number but not the
    same certificate. And the pass runs only where it is needed -- the
    implicit-function route -- so every other output keeps the form its
    certificate pins.
    """
    def _apply(node):
        if not isinstance(node, Expectation):
            return node
        body, conds = node.args[0], node.args[1:]
        if not isinstance(body, sp.Mul):
            return node
        # Event coordinates and Held aliases are local body names as well as
        # redraws. A factor using one cannot be moved outside its owning atom.
        bound = _expectation_body_bound_symbols(node)
        inside, outside = [], []
        for factor in body.args:
            free = _level_free_symbols(factor) & bound
            (inside if free else outside).append(factor)
        if outside and inside:
            return sp.Mul(*outside) * Expectation(sp.Mul(*inside), *conds)
        return node

    prev = None
    cur = expr
    for _ in range(8):
        if cur == prev:
            break
        prev = cur
        cur = cur.replace(lambda x: isinstance(x, Expectation), _apply)
    return cur


@dataclass(frozen=True)
class ConditionalDensityPullout:
    """One P-a.e pullout, including both bodies needing integrability."""

    binding: density_binding.DensityBinding
    density_call: sp.Expr
    original_body: sp.Expr
    rewritten_body: sp.Expr
    given: tuple[sp.Expr, ...]


def normalise_conditional_density_ratios(
    expr: sp.Expr, *, bindings: Mapping[str, density_binding.DensityBinding],
    source_program: TargetProgram,
) -> tuple[sp.Expr, tuple[ConditionalDensityPullout, ...]]:
    """Pull a bound conditioning marginal out of a conditional expectation.

    The identity ``E[h / f_C(C) | C] = E[h | C] / f_C(C)`` holds where
    ``0 < f_C(C) < ∞`` P_C-almost everywhere, with both conditional bodies
    integrable.  This opt-in pass returns every changed body's original and
    rewritten form so its caller can retain those OPEN obligations.  It does not
    interpret a density from its printed name or from a finite test law.

    Only a version-1 current-P target, all-plain or exact own-observation
    conditioning coordinates, and a marginal with the registered joint-density
    definition are admitted. Other event, held, redrawn and fixed-law scopes
    are left unchanged.
    """
    if (not isinstance(expr, sp.Expr)
            or not isinstance(source_program, TargetProgram)
            or source_program.version != 1 or source_program.laws):
        return expr, ()
    sources = (source_program.body, *(node for _, node in source_program.definitions))
    stack = list(sources)
    while stack:
        source = stack.pop()
        if source.op in {"expectation", "conditional_expectation"}:
            if source.law != "P":
                return expr, ()
        stack.extend(source.args)

    definitions = dict(source_program.definitions)
    conditional_scopes: set[frozenset[str]] = set()

    def _source_scopes(source, ancestors: tuple[frozenset[str], ...],
                       active_refs: frozenset[str]) -> bool:
        if source.op == "ref":
            if source.name in active_refs or source.name not in definitions:
                return False
            return _source_scopes(definitions[source.name], ancestors,
                                  active_refs | {source.name})
        if source.op == "expectation":
            ancestors = (*ancestors, frozenset(source.over))
        elif source.op == "conditional_expectation":
            given = frozenset(source.given)
            # A sequence of separate P marginals can reach cells null under
            # joint P.  P_given-a.e equality may be used only when every
            # enclosing averaging law carries all given coordinates together.
            if not ancestors or any(not given.issubset(over) for over in ancestors):
                return False
            conditional_scopes.add(given)
        return all(_source_scopes(child, ancestors, active_refs)
                   for child in source.args)

    if not _source_scopes(source_program.body, (), frozenset()) or not conditional_scopes:
        return expr, ()
    for atom in expr.atoms(Expectation):
        for condition in atom.args[1:]:
            if isinstance(condition, Held):
                return expr, ()
            if (isinstance(condition, sp.Equality)
                    and (not isinstance(condition.lhs, sp.Symbol)
                         or condition.rhs != get_star(condition.lhs))):
                return expr, ()
            if not isinstance(condition, (sp.Symbol, sp.Equality)):
                return expr, ()
    registered = tuple(all_rvs())
    by_name = {rv.name: rv for rv in registered}
    pullouts: list[ConditionalDensityPullout] = []
    lifted_calls: set[sp.Expr] = set()

    def _bound_marginal(factor: sp.Expr, points: Mapping[sp.Symbol, sp.Expr]):
        if not (isinstance(factor, sp.Pow) and factor.exp.is_Integer
                and factor.exp < 0 and isinstance(factor.base, sp.Function)):
            return None
        call = factor.base
        name = call.func.__name__
        binding = bindings.get(name)
        if binding is None or binding.name != name or not binding.perturbed:
            return None
        if binding.role not in (density_binding.RV_MARGINAL,
                                density_binding.PARTIAL_MARGINAL):
            return None
        if binding.base != JOINT_DENSITY.__name__:
            return None
        coords = tuple(by_name.get(name) for name in binding.coordinates)
        if (not coords or any(rv is None for rv in coords)
                or len(set(coords)) != len(coords)
                or any(rv not in points for rv in coords)
                or tuple(call.args) != tuple(points[rv] for rv in coords)):
            return None
        if binding.coordinates != tuple(rv.name for rv in registered if rv in coords):
            return None
        expected_role = (density_binding.RV_MARGINAL if len(coords) == 1
                         else density_binding.PARTIAL_MARGINAL)
        if binding.role != expected_role:
            return None
        if binding.integrated_out != tuple(rv.name for rv in registered
                                            if rv not in coords):
            return None
        expected_definition = sp.Integral(
            JOINT_DENSITY(*registered),
            *((rv, -sp.oo, sp.oo) for rv in registered if rv not in coords),
        ) if len(coords) < len(registered) else JOINT_DENSITY(*registered)
        if binding.definition_srepr != sp.srepr(expected_definition):
            return None
        if binding.modality != tuple(
            "continuous" if _is_continuous(rv) else "discrete" for rv in coords
        ):
            return None
        if len(coords) == 1:
            if not same_head(call.func, MARGINAL_DENSITY[coords[0]]):
                return None
        elif not same_head(call.func, sp.Function(binding.name)):
            return None
        return binding

    def _pull(node: sp.Expr) -> sp.Expr:
        if not isinstance(node, Expectation) or not isinstance(node.args[0], sp.Mul):
            return node
        conditions = node.args[1:]
        if not conditions:
            return node
        if all(isinstance(c, sp.Symbol) and c in registered for c in conditions):
            points = {c: c for c in conditions}
        elif all(isinstance(c, sp.Equality) and isinstance(c.lhs, sp.Symbol)
                 and c.lhs in registered and c.rhs == get_star(c.lhs)
                 for c in conditions):
            points = {c.lhs: c.rhs for c in conditions}
        else:
            return node
        if (len(points) != len(conditions)
                or frozenset(rv.name for rv in points) not in conditional_scopes):
            return node
        outside = []
        inside = []
        changed = []
        for factor in node.args[0].args:
            binding = _bound_marginal(factor, points)
            if binding is None:
                inside.append(factor)
            else:
                outside.append(factor)
                changed.append((binding, factor.base))
                lifted_calls.add(factor.base)
        if not outside:
            return node
        rewritten_body = sp.Mul(*inside) if inside else sp.S.One
        for binding, density_call in changed:
            record = ConditionalDensityPullout(
                binding, density_call, node.args[0], rewritten_body,
                tuple(conditions))
            if record not in pullouts:
                pullouts.append(record)
        remainder = Expectation(rewritten_body, *conditions) if inside else sp.S.One
        return sp.Mul(*outside) * remainder

    out = expr.replace(lambda node: isinstance(node, Expectation), _pull)
    if pullouts:
        # Simplify only products carrying one of the lifted marginals.  In
        # particular, do not cancel other denominators or expand unrelated
        # top-level sums and expectations.

        def _only_lifted_inverses(node):
            inverses = tuple(power for power in node.atoms(sp.Pow)
                             if power.exp.is_Integer and power.exp < 0)
            return bool(inverses) and all(power.base in lifted_calls
                                          for power in inverses)

        out = out.replace(
            lambda node: isinstance(node, sp.Mul) and _only_lifted_inverses(node)
            and sp.count_ops(node) <= 512,
            lambda node: sp.cancel(sp.together(node)),
        )
    return out, tuple(pullouts)


def _collapse_scalar_expectations(expr: sp.Expr) -> sp.Expr:
    """An integrand constant in this atom's redraw is its own expectation.

    This catches ``Expectation(Expectation(A)/Expectation(B))`` — the
    inner ratio's RV symbols are bound by the inner ``Expectation``
    nodes, so the outer integrand is a scalar. An ordinary ``Held(Y)`` also
    keeps Y outside this atom's redraw: ``Expectation(Y, Held(Y))`` is Y,
    although Y remains free in the enclosing scope. Holding is not conditioning.

    Keep live two-name aliases wrapped. Removing their envelope would require
    substituting the enclosing coordinate into the body, which may be captured
    by an inner binder for that same coordinate.
    """
    def _apply(node):
        if not isinstance(node, Expectation):
            return node
        g = node.args[0]
        if any(isinstance(cond, Held) and cond.alias != cond.coordinate
               for cond in node.args[1:]):
            return node
        # Event-fixed coordinates still name LOCAL values in the body. Removing
        # their envelope would expose the enclosing coordinate instead. Sigma
        # conditions and ordinary Held parameters remain enclosing values.
        free_rvs_in_g = _level_free_symbols(g) & _expectation_body_bound_symbols(node)
        if not free_rvs_in_g:
            return g
        return node

    prev = None
    cur = expr
    for _ in range(8):
        if cur == prev:
            break
        prev = cur
        cur = cur.replace(lambda x: isinstance(x, Expectation), _apply)
    return cur


def _collapse_nested_expectations(expr: sp.Expr) -> sp.Expr:
    """Tower-property simplification: ``Expectation(Expectation(g, A, B))``
    collapses to ``Expectation(g)`` when the OUTER expectation is
    unconditional (or, more generally, when its conditioning set is a
    subset of the inner's conditioning set so the outer integration
    fully covers the inner's RV symbols).

    The IFT pathway routinely emits nested expectations because the
    score itself contains expectations: ``∂_β E[U(β)]`` where
    ``U = (X − 𝓔(t;β))·dN(s)`` and ``𝓔 = S_1/S_0`` is itself a ratio
    of expectations. Without this simplification the LaTeX output
    reads as ``E[E[X·exp(βX)|Δ,T]/E[exp(βX)|Δ,T]]`` instead of the
    textbook ``E[𝓔(t;β)]`` (a single scalar).

    Iterates to a fixed point so deeply-nested cases collapse.
    """
    def _apply(node):
        if not isinstance(node, Expectation):
            return node
        outer_g = node.args[0]
        # Look for a single inner Expectation occupying the entire g.
        # This catches ``Expectation(Expectation(...))`` exactly.
        if isinstance(outer_g, Expectation):
            inner = outer_g
            if any(isinstance(a, Held) for a in inner.args[1:]):
                # The inner atom is a function of a coordinate it HOLDS, and
                # the outer averages that coordinate under the full law while
                # the inner averaged its own under a conditional one. That is
                # a cross-world integral, not a tower: E[ E[g(V,m) | C]|_m ]
                # is not E[g(V,M)], and the two differ exactly when V and M
                # are dependent given C -- which is the case the mediation
                # and transport functionals are about.
                return node
            inner_conds = set(inner.args[1:])
            inner_syms = {a for a in inner_conds if isinstance(a, sp.Symbol)}
            # Tower: E[E[g | G] | H] = E[g | H] needs H ⊆ G as sigma-algebras,
            # and the conditions are compared as the OBJECTS they are, not
            # by the coordinate names they mention: an outer event
            # ``Eq(S, 0)`` is contained in the inner conditioning only if the
            # inner carries the SAME event. ``E[E[Y | S = 1, Z] | S = 0]`` is
            # a partial evaluation of the S = 1 slice averaged over the
            # S = 0 slice -- a cross-world object the mediation and
            # transport functionals are made of -- and collapsing it to
            # ``E[Y | S = 0]`` because both mention ``S`` is a wrong answer.
            # An outer sigma-condition on ``c`` is contained only in an inner
            # sigma-condition on ``c`` (an inner event ``c = l`` fixes ``c``
            # and does not make the inner atom ``sigma(c)``-measurable).
            contained = all(
                (a in inner_syms) if isinstance(a, sp.Symbol) else (a in inner_conds)
                for a in node.args[1:]
            )
            # And the converse for EVENTS: an inner event ``L = l*`` restricts
            # the inner atom to a slice of the law, so ``E[E[Y | A, L = l*]]``
            # averages a function of ``A`` alone over the marginal of ``A`` and
            # is not ``E[Y]``. The tower property applies only when the outer
            # atom lives on the same slice, i.e. carries the same event.
            inner_events = {a for a in inner_conds if isinstance(a, sp.Eq)}
            outer_conds = set(node.args[1:])
            if contained and inner_events <= outer_conds:
                return Expectation(inner.args[0], *node.args[1:])
        return node

    prev = None
    cur = expr
    for _ in range(8):
        if cur == prev:
            break
        prev = cur
        cur = cur.replace(lambda x: isinstance(x, Expectation), _apply)
    return cur


def _drop_stale_held(expr: sp.Expr) -> sp.Expr:
    """Drop a held parameter that no longer occurs free in the atom's body.

    Folds happen in whatever order the traversal reaches them, so an outer atom
    can be built while a coordinate is still free in its body and keep the
    ``Held`` marker after an inner fold has since bound that coordinate. The
    marker is then stale: the atom is not a function of that coordinate any
    more, and saying it is leaves a free coordinate at the top level of an
    influence function, which no evaluator can give a value to.
    """
    rvs = set(all_rvs())

    def _apply(node):
        if not isinstance(node, Expectation):
            return node
        if not any(isinstance(a, Held) for a in node.args[1:]):
            return node
        free = _free_rvs_outside_expectations(node.args[0], rvs)
        body_syms = node.args[0].free_symbols

        def _live(a):
            if len(a.args) == 2 and a.alias != a.coordinate:
                return a.alias in body_syms
            return bool(set(a.coordinate.free_symbols) & free)

        keep = [a for a in node.args[1:] if not isinstance(a, Held) or _live(a)]
        if len(keep) == len(node.args) - 1:
            return node
        return Expectation(node.args[0], *keep)

    prev = None
    cur = expr
    for _ in range(8):
        if cur == prev:
            break
        prev = cur
        cur = cur.replace(lambda x: isinstance(x, Expectation), _apply)
    return cur


_PEEL_ENABLED = False
_LINEARITY_ENABLED = False


class linearity:
    """Context: let :func:`recognise_expectations` pull constants out of atoms."""

    def __init__(self, enabled: bool = True):
        self.enabled = enabled

    def __enter__(self):
        global _LINEARITY_ENABLED
        self._previous = _LINEARITY_ENABLED
        _LINEARITY_ENABLED = self.enabled
        return self

    def __exit__(self, *exc):
        global _LINEARITY_ENABLED
        _LINEARITY_ENABLED = self._previous
        return False



class peeling:
    """Context: let :func:`recognise_expectations` peel product measures."""

    def __init__(self, enabled: bool = True):
        self.enabled = enabled

    def __enter__(self):
        global _PEEL_ENABLED
        self._previous = _PEEL_ENABLED
        _PEEL_ENABLED = self.enabled
        return self

    def __exit__(self, *exc):
        global _PEEL_ENABLED
        _PEEL_ENABLED = self._previous
        return False


def recognise_expectations_peeling(expr: sp.Expr) -> sp.Expr:
    """:func:`recognise_expectations` with product-measure peeling enabled."""
    with peeling(True):
        return recognise_expectations(expr)


def recognise_expectations(expr: sp.Expr) -> sp.Expr:
    """Rewrite every ``g · density_call`` Integral in ``expr`` as an
    ``Expectation × partial-density`` factorisation, iterated to fixed
    point and then cosmetically simplified for ratio cancellations.

    Idempotent: applying twice equals once. Safe on expressions with no
    Integral nodes (returns input unchanged).
    """
    if not isinstance(expr, sp.Expr):
        return expr
    prev = None
    cur = expr
    for _ in range(8):
        if cur == prev:
            break
        prev = cur
        cur = cur.replace(
            lambda x: isinstance(x, sp.Integral),
            _distribute_over_add,
        )
        cur = cur.replace(
            lambda x: isinstance(x, sp.Integral),
            _flatten_nested,
        )
        cur = cur.replace(
            lambda x: isinstance(x, sp.Integral),
            _rewrite_one,
        )
    # Cosmetic post-passes:
    #   (a) tower-property collapse on nested Expectations,
    #   (b) cancel matching partial-density factors (``f_X(x)`` style)
    #       in numerator/denominator of conditional-expectation EIFs.
    cur = _drop_stale_held(cur)
    cur = _collapse_nested_expectations(cur)
    if _LINEARITY_ENABLED:
        cur = _apply_linearity(cur)
    cur = _collapse_scalar_expectations(cur)
    cur = _simplify_partial_density_ratios(cur)
    return cur


def _density_head(coords):
    """The density head the recogniser names for ``coords`` (registration order).

    A single registered coordinate reuses ``MARGINAL_DENSITY[c]``; several get
    the canonical ``f_<names>`` head of :func:`_partial_density_factor`.
    """
    if len(coords) == 1 and coords[0] in MARGINAL_DENSITY:
        return MARGINAL_DENSITY[coords[0]]
    return sp.Function("f_" + "_".join(c.name for c in coords))


def unfold_expectations(expr: sp.Expr) -> sp.Expr:
    """Inverse of :func:`recognise_expectations`.

    Replaces every ``Expectation(g, *cond)`` node by its integral form against
    the joint density::

        E[g | C = c]  =  ∫ g(v, c) ρ(v, c) dv / f_C(c)

    with ``V`` every registered coordinate not conditioned on and ``f_C`` the
    marginal density of the conditioning coordinates, named as the recogniser
    names it (``MARGINAL_DENSITY[c]`` for one coordinate, ``f_<names>`` in
    registration order for several). A bare coordinate ``C`` in ``cond``
    conditions at its own value; ``Eq(C, c)`` conditions at ``c`` and
    substitutes ``C ↦ c`` in ``g``. An unconditional ``E[g]`` has no ``f_C``
    factor. So ``E[g | T] · f_T(T)``, the recogniser's output for
    ``∫ g ρ(T, ·) d(·)``, unfolds back to that integral.

    An atom with any other conditioning argument (a ``Held`` coordinate, or an
    argument that is not a registered coordinate) is left as it is.

    Useful for numerical pipelines that already know how to substitute
    analytic moments into raw ``Integral`` nodes.
    """
    rvs = all_rvs()
    if not rvs:
        return expr
    rvset = set(rvs)

    def _expand(node: sp.Function) -> sp.Expr:
        if not isinstance(node, Expectation):
            return node
        g = node.args[0]
        cond_rvs = set()
        eq_subs = {}
        for cond in node.args[1:]:
            if isinstance(cond, sp.Symbol) and cond in rvset:
                cond_rvs.add(cond)
            elif (isinstance(cond, sp.Eq) and isinstance(cond.lhs, sp.Symbol)
                    and cond.lhs in rvset):
                eq_subs[cond.lhs] = cond.rhs
            elif (isinstance(cond, sp.Eq) and isinstance(cond.rhs, sp.Symbol)
                    and cond.rhs in rvset):
                eq_subs[cond.rhs] = cond.lhs
            else:
                return node
        # Density args: each registered RV either kept (as RV symbol if
        # in cond_rvs, as substituted constant if in eq_subs) or
        # marginalised away.
        density_args = []
        marginalise = []
        conditioned = []
        for v in rvs:
            if v in eq_subs:
                density_args.append(eq_subs[v])
                conditioned.append(v)
            elif v in cond_rvs:
                density_args.append(v)
                conditioned.append(v)
            else:
                density_args.append(v)
                marginalise.append(v)
        body = (g.xreplace(eq_subs) if eq_subs else g) * JOINT_DENSITY(*density_args)
        for v in marginalise:
            body = sp.Integral(body, (v, -sp.oo, sp.oo))
        if conditioned:
            body = body / _density_head(conditioned)(
                *[eq_subs.get(v, v) for v in conditioned])
        return body

    return expr.replace(lambda x: isinstance(x, Expectation), _expand)


def unfold_iterated_expectations(expr: sp.Expr) -> sp.Expr:
    """Write the ITERATED expectation atoms of ``expr`` as integrals against
    marginal densities, leaving leaf conditional means alone.

    The product-measure peel spells ``∫∫ m(a, l) f_A(a) f_L(l) da dl`` as
    ``E[ E[ m(A, L) ; L held ] ]`` -- one coordinate at a time, the outstanding
    one held. Both are closed forms of the same number; the papers write the
    first. This is the definitional inverse for such atoms::

        E[ g | C = c ; M held ]  =  ∫ g(v, c, m) f_{V,C}(v, c) dv / f_C(c)

    with ``V`` the registered coordinates ``g`` mentions that are neither
    conditioned on nor held, the densities named canonically (``f_A``,
    ``f_A_L`` in registration order) exactly as the recogniser names them, and
    nested results flattened into one integral with its limits in registration
    order. Only atoms whose BODY contains an expectation or a density call are
    unfolded: those are the iterated forms; a leaf ``E[Y | A, L]`` is the
    vocabulary the literature is written in and is kept.

    Two-argument ``Held(alias, coordinate)`` atoms (a body that spells the
    enclosing value of a coordinate under an alias while integrating its own
    copy) are left as they are: their integral form needs a renamed copy of
    the coordinate, and no comparison relies on it.
    """
    rvs = list(all_rvs())
    if not rvs:
        return expr
    order = {rv: i for i, rv in enumerate(rvs)}
    rvset = set(order)

    def _free_coords(node) -> "set[sp.Symbol]":
        if isinstance(node, Expectation):
            return _free_rvs_outside_expectations(node, rvset)
        if isinstance(node, sp.Integral):
            bound = {lim[0] for lim in node.limits}
            inner = _free_coords(node.function)
            for lim in node.limits:
                for x in lim[1:]:
                    inner |= _free_coords(x)
            return inner - bound
        if isinstance(node, sp.Symbol):
            return {node} if node in rvset else set()
        out: "set[sp.Symbol]" = set()
        for a in getattr(node, "args", ()):
            out |= _free_coords(a)
        return out

    def _iterated(node) -> bool:
        body = node.args[0]
        return any(isinstance(a, Expectation) or _is_density_shaped(a)
                   for a in body.atoms(sp.Function))

    def _expand(node):
        if not isinstance(node, Expectation) or not _iterated(node):
            return node
        g = node.args[0]
        cond, levels, held = [], {}, set()
        for c in node.args[1:]:
            if isinstance(c, Held):
                if len(c.args) == 2 and c.args[0] != c.args[1]:
                    return node
                held.add(c.coordinate)
            elif isinstance(c, sp.Symbol):
                cond.append(c)
            elif isinstance(c, sp.Eq) and isinstance(c.lhs, sp.Symbol):
                cond.append(c.lhs)
                levels[c.lhs] = c.rhs
            else:
                return node
        # the body's own coordinates are bound by the leaf atoms inside it, and
        # an integral this pass already produced binds its variables too;
        # what is free at this level is what the body is a function OF
        free = _free_coords(g)
        integrate = sorted(free - set(cond) - held, key=order.get)
        if not integrate:
            return g.xreplace(levels) if levels else g
        num_coords = sorted(set(integrate) | set(cond), key=order.get)
        num = _density_head(num_coords)(*[levels.get(c, c) for c in num_coords])
        body = g * num
        if cond:
            den_coords = sorted(set(cond), key=order.get)
            body = body / _density_head(den_coords)(*[levels.get(c, c) for c in den_coords])
        if levels:
            body = body.xreplace(levels)
        return sp.Integral(body, *[(v, -sp.oo, sp.oo) for v in integrate])

    out = expr.replace(lambda x: isinstance(x, Expectation), _expand)

    def _flatten(integral):
        inner = integral.function
        limits = list(integral.limits)
        while isinstance(inner, sp.Integral):
            limits = list(inner.limits) + limits
            inner = inner.function
        if isinstance(inner, sp.Mul):
            # an integral that is a FACTOR of the body: pull it out too
            ints = [a for a in inner.args if isinstance(a, sp.Integral)]
            rest = [a for a in inner.args if not isinstance(a, sp.Integral)]
            if (len(ints) == 1 and not
                    (sp.Mul(*rest).free_symbols & set(ints[0].variables))):
                limits = list(ints[0].limits) + limits
                inner = sp.Mul(*rest) * ints[0].function
        # A repeated binder denotes another integration, not a duplicate
        # declaration. Dropping it changes the measure. Dependent limits also
        # cannot be reordered under the full-support Fubini convention.
        if len({lim[0] for lim in limits}) != len(limits):
            return integral
        if all(len(lim) == 3 and tuple(lim[1:]) == (-sp.oo, sp.oo)
               for lim in limits):
            limits.sort(key=lambda lim: order.get(lim[0], 10**6))
        return sp.Integral(inner, *limits)

    return out.replace(lambda x: isinstance(x, sp.Integral), _flatten)


def classify_centring_integral(
    integral: sp.Integral,
    parameter: sp.Symbol | None = None,
) -> str:
    """Classify a centring (no-star) Integral by its likely role in an
    IFT-derived EIF.

    Returns one of:
      - ``'fisher_information'`` — integrand contains ``∂²/∂θ² log p`` or
        ``Derivative(...,(θ,2))``, i.e. the Bartlett 2 / Fisher-info shape.
      - ``'score_centring'``    — integrand contains a *first-order*
        derivative of a density/score function but no second-order term;
        Bartlett 1 (E[score]=0) is expected to collapse it to zero.
      - ``'unknown'``            — the integrand has no derivative.

    The classification reads only the highest derivative order in the
    integrand, whatever variable is differentiated; ``parameter`` is accepted
    for the caller's record and is not used. A first-order derivative in a
    data coordinate therefore classifies as ``'score_centring'`` too, and a
    Fisher information written as a product of first derivatives
    (``(η'/η)²``) is not recognised as one.

    Examples
    --------
    >>> import sympy as sp
    >>> from autoeif.identities.expectation_recognition import classify_centring_integral
    >>> theta = sp.Symbol("theta", real=True)
    >>> Z = sp.Symbol("Z", real=True)
    >>> eta = sp.Function("eta")
    >>> f = sp.Function("f")
    >>> # Score-centring: ∫ -(η'/η)·f
    >>> score = sp.Integral(-sp.diff(eta(Z - theta), Z) / eta(Z - theta) * f(Z), (Z, -sp.oo, sp.oo))
    >>> classify_centring_integral(score, parameter=theta)
    'score_centring'
    >>> # Fisher: ∫ ∂_θ score · f  =  -∫ (η'/η)' · f
    >>> fisher = sp.Integral(sp.diff(score.function, theta), (Z, -sp.oo, sp.oo))
    >>> classify_centring_integral(fisher, parameter=theta) in ('fisher_information', 'unknown')
    True
    """
    body = integral.function
    # Walk the expression tree (including under Subs/Derivative wrappers)
    # to find every Derivative node and compute its highest order.
    derivs: list[sp.Derivative] = []
    for sub in sp.preorder_traversal(body):
        if isinstance(sub, sp.Derivative):
            derivs.append(sub)
    if not derivs:
        return "unknown"

    def _max_order(d: sp.Derivative) -> int:
        order = 0
        for vc in d.variable_count:
            # vc may be a Python tuple (var, n) or SymPy Tuple, or a bare
            # symbol (implicit n=1).
            if hasattr(vc, "__len__") and len(vc) == 2:
                _, n = vc
                order = max(order, int(n))
            else:
                order = max(order, 1)
        return order

    max_order = max(_max_order(d) for d in derivs)
    # Fisher information ≡ Bartlett-2: integrand contains either
    #   (i) a single second-or-higher-order derivative (e.g. η''/η), or
    #  (ii) a *product* of two first-order derivatives ((η'/η)²)
    # depending on how the user wrote the score. Only (i) is detected;
    # (ii) falls through to ``score_centring``.
    if max_order >= 2:
        return "fisher_information"
    return "score_centring"


__all__ = [
    "recognise_expectations",
    "unfold_expectations",
    "unfold_iterated_expectations",
    "classify_centring_integral",
]
