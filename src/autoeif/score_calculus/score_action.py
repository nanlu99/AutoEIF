"""From the stored compiled derivative to its action on a dominated score.

What this module is for
-----------------------
``gateaux_diff`` leaves behind a formal expression: nested ``Integral`` nodes
over generic joint densities, with each perturbed density ``D`` replaced in
place by a *contamination kernel*

    -D(a) + prod_i delta(a_i - a_i^*)

which is ``d/dt`` of the point-mass submodel ``D_t = (1-t)D + t*delta_{O^*}``.
That expression is not a statement about arbitrary score directions. It is the
directional derivative along one very particular, and generally
inadequate, path.

The semiparametric argument needs the other object: the action of the *same*
compiled derivative on an arbitrary dominated score ``s`` in ``L^2_0(P)``,
i.e. along ``f_t = f*(1 + t*s) + o(t)``. This module performs and records that
transformation, and then reduces the result -- by named rewrites only -- to the
canonical pairing form

    DPsi[s] = integral K(o) * s(o) * f(o) do

from which the **derivative representer** ``K`` is read off.

Why this is not circular
------------------------
``K`` is constructed from (i) the stored compiled derivative, verbatim, (ii)
the sealed density-binding table, and (iii) the nuisance registry. No candidate
is consulted, imported, pattern-matched or substituted anywhere in this file.
Running this module on a derivation whose candidate had been corrupted, or
deleted entirely, produces exactly the same ``K``.

That is the whole point. Defining the derivative as "the inner product with the
candidate" would make every candidate a representer of it; here the two objects
are built by disjoint code from disjoint inputs, they carry separate hashes,
and their agreement is a checkable claim rather than a construction.

Trust boundary
--------------
``Psi -> DPsi`` is the compiler's formal symbolic calculation (``docs/trust-model.md``):
checked numerically and by the Lean representer certificate, and proved in Lean
where an end-to-end certificate is obtained;
this module does not re-derive it and does not check it. It transforms the
*recorded output* of that component into a different, equivalent semantic
reading, and every step of that transformation is named, hashed and carries its
analytic side condition as a recorded obligation.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from functools import partial

import sympy as sp

from ..symbols import same_head
from ._algebra import (
    MEASURE_THEORETIC,
    PURE_ALGEBRA,
    RAW_STRUCTURAL_ENCODING,
    Trace,
    _validate_structural_order,
    apply_rule,
    fixpoint,
    normalise_integrands,
    pull_out_constants,
    raw_ring_normalise,
    raw_sha,
    sha,
    split_integral_sums,
)

#: The compiler's generic joint-density head.
JOINT = "f"

#: Name of the abstract score direction introduced by this module. It is a free
#: function symbol: no law, no smoothness and no boundedness is assumed of it
#: here. What it must satisfy is stated in the theorem, not in the algebra.
SCORE = "s"


class NotReducible(Exception):
    """The compiled derivative could not be reduced by the recorded rules.

    Raised rather than patched. A derivative this route cannot reduce is
    ``FORMAL_VERIFICATION_UNSUPPORTED`` with a reason, never a hand-written
    expected form.
    """


# --------------------------------------------------------------------------
# 1. recognising the contamination kernels that are actually there
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class ContaminationKernel:
    """One ``-D(a) + prod delta(a_i - a_i^*)`` occurrence in the derivative.

    ``head`` is the density whose perturbation this kernel stands for, ``args``
    the coordinates it is evaluated at (a coordinate frozen to a level, as in
    ``f(X, 1, Y)``, appears as that level), and ``modality`` records, per
    coordinate of the *joint*, whether the registry declared it continuous or
    discrete.

    The delta factors are used only to *identify* which density's perturbation
    the kernel stands for and at which point. The replacement built for it is
    measure-agnostic and does not inherit the point-mass reading; in particular
    nothing here depends on ``DiracDelta`` being the right object on the
    discrete coordinate, which it is not.
    """

    head: str
    args: tuple
    modality: tuple
    frozen: tuple            # ((coordinate name, level), ...)
    kernel_srepr: str

    def to_json(self) -> dict:
        return {"head": self.head, "args": [str(a) for a in self.args],
                "modality": list(self.modality),
                "frozen": [[n, str(v)] for n, v in self.frozen],
                "kernel_srepr": self.kernel_srepr,
                "kernel_sha256": hashlib.sha256(
                    self.kernel_srepr.encode("utf-8")).hexdigest()}


def _delta_product(args, stars):
    """The delta product the compiler emits for a contamination at ``args``."""
    return sp.Mul(*(sp.DiracDelta(a - star) for a, star in zip(args, stars)))


def recognise_kernels(derivative, *, rvs, stars, bindings, is_continuous):
    """Find every contamination kernel in the stored derivative.

    A node qualifies only if it is a two-term ``Add`` whose terms are exactly
    ``-D(a)`` and the delta product the compiler would emit for a contamination
    of ``D`` at ``a``. Anything delta-bearing that does not match is a shape
    this route has not encoded, and raises rather than being skipped: a kernel
    left unsubstituted would silently leave a point-mass reading inside an
    expression this module is about to call a score action.
    """
    heads = {JOINT: tuple(rvs)}
    for name, binding in bindings.items():
        if binding.base == JOINT:
            heads[name] = tuple(sp.Symbol(c, real=True) for c in binding.coordinates)

    found, seen = [], set()
    for node in sp.preorder_traversal(derivative):
        if not (isinstance(node, sp.Add) and node.has(sp.DiracDelta)):
            continue
        if sha(node) in seen:
            continue
        terms = node.args
        negative = [t for t in terms if not t.has(sp.DiracDelta)]
        positive = [t for t in terms if t.has(sp.DiracDelta)]
        # Sums that merely *contain* kernels deeper down are containers, not
        # kernels; the traversal reaches the kernels themselves separately, and
        # the post-substitution check below refuses to let any delta survive.
        if len(terms) != 2 or len(negative) != 1 or len(positive) != 1:
            continue
        base = -negative[0]
        if not (isinstance(base, sp.Function) and not base.is_Atom
                and base.func.__name__ in heads):
            if not isinstance(positive[0], sp.Mul) or not all(
                    isinstance(a, sp.DiracDelta) for a in sp.Mul.make_args(positive[0])):
                continue
            raise NotReducible(
                f"contamination kernel for an unbound density head: {node}; a "
                f"head with no recorded binding must not be interpreted")
        head = base.func.__name__
        args = tuple(base.args)
        coords = heads[head]
        if len(args) != len(coords):
            raise NotReducible(
                f"{head} applied to {len(args)} arguments but its binding "
                f"declares {len(coords)} coordinates")
        # The delta product is over the coordinates of the JOINT, because the
        # contamination happens in the observation space whatever density is
        # being perturbed. For a marginal alias only its own coordinates appear.
        expected = _delta_product(args, [stars[c.name] for c in coords])
        if sp.expand(positive[0] - expected) != 0:
            raise NotReducible(
                f"delta product {positive[0]} is not the contamination of "
                f"{head} at {args}; expected {expected}")
        frozen = tuple((c.name, a) for c, a in zip(coords, args)
                       if not a.free_symbols)
        found.append(ContaminationKernel(
            head=head, args=args,
            modality=tuple("continuous" if is_continuous(c) else "discrete"
                           for c in coords),
            frozen=frozen, kernel_srepr=sp.srepr(node)))
        seen.add(sha(node))
    if not found:
        raise NotReducible("the stored derivative carries no contamination "
                           "kernel; there is nothing to reinterpret")
    return tuple(found)


# --------------------------------------------------------------------------
# 2. the dominated replacement, built from the recorded binding
# --------------------------------------------------------------------------

def _binding_definition(binding, rvs):
    """Rebuild a binding's defining integral from its STRUCTURED fields.

    The recorded ``definition_srepr`` is then compared against the rebuilt
    object. That direction matters: the serialised text is never evaluated (it
    is caller-facing data), so it is used as a cross-check on a structure this
    module built itself from ``coordinates``/``integrated_out``/``base``.
    """
    joint = sp.Function(binding.base)
    integrand = joint(*rvs)
    limits = [(v, -sp.oo, sp.oo) for v in rvs if v.name in binding.integrated_out]
    if len(limits) != len(binding.integrated_out):
        raise NotReducible(
            f"binding {binding.name!r} integrates out {binding.integrated_out} "
            f"but those are not all observation coordinates")
    rebuilt = sp.Integral(integrand, *limits)
    if sp.srepr(rebuilt) != binding.definition_srepr:
        raise NotReducible(
            f"binding {binding.name!r} does not agree with its own recorded "
            f"definition; rebuilt {sp.srepr(rebuilt)} vs recorded "
            f"{binding.definition_srepr}")
    return rebuilt


def dominated_replacement(kernel, *, rvs, bindings, score):
    """What ``d/dt D_t`` is along ``f_t = f*(1 + t*s) + o(t)``.

    For the joint itself this is ``f*s``, by definition of the submodel. For a
    recorded marginal alias ``D(c) = int f d(integrated out)`` it is
    ``int f*s d(integrated out)``, by differentiating under the integral sign.

    Both come from the binding table, not from a list of expected forms. The
    interchange of derivative and integral is returned as an obligation.
    """
    joint = sp.Function(JOINT)
    if kernel.head == JOINT:
        return (joint(*kernel.args) * score(*kernel.args),
                "joint_dominated_perturbation", PURE_ALGEBRA,
                "along the dominated submodel f_t = f*(1 + t*s) + o(t), the "
                "t-derivative of the joint density at a point is f*s at that "
                "point; this is the definition of the submodel, not a limit "
                "interchange",
                None)
    binding = bindings[kernel.head]
    definition = _binding_definition(binding, rvs)
    coords = [sp.Symbol(c, real=True) for c in binding.coordinates]
    substitution = dict(zip(coords, kernel.args))
    perturbed = sp.Integral(
        definition.function * score(*definition.function.args), *definition.limits)
    return (perturbed.subs(substitution, simultaneous=True),
            f"marginal_dominated_perturbation[{binding.name}]", MEASURE_THEORETIC,
            f"the sealed table binds {binding.name}(" +
            ", ".join(binding.coordinates) + f") = {binding.definition_str}; "
            f"differentiating that definition along f_t = f*(1 + t*s) + o(t) "
            f"and interchanging derivative and integral gives the integral of "
            f"f*s over " + ", ".join(binding.integrated_out),
            f"differentiation under the integral sign is valid for "
            f"{binding.name} along dominated score directions (an integrable "
            f"envelope dominates d/dt of the integrand near t = 0)")


# --------------------------------------------------------------------------
# 3. folding rules derived from the binding table and nuisance registry
# --------------------------------------------------------------------------

def _match_alias_integral(node, binding, rvs, *, score=None):
    """If ``node`` is this binding's defining integral, return its free args.

    With ``score`` supplied, matches the *perturbed* form ``int f*s`` instead.
    Every coordinate position is checked: the integrated-out positions must
    carry their own bound variable, and the retained positions supply the
    arguments. A name is never enough.
    """
    if not isinstance(node, sp.Integral):
        return None
    if not all(len(lim) == 3 and lim[1] == -sp.oo and lim[2] == sp.oo
               for lim in node.limits):
        return None
    if {lim[0].name for lim in node.limits} != set(binding.integrated_out):
        return None
    factors = sp.Mul.make_args(node.function)
    joint = sp.Function(binding.base)
    applied = [a for a in factors
               if isinstance(a, sp.Function) and same_head(a.func, joint)]
    if len(applied) != 1:
        return None
    args = tuple(applied[0].args)
    if len(args) != len(rvs):
        return None
    rest = [a for a in factors if a is not applied[0]]
    if score is None:
        if rest:
            return None
    else:
        if len(rest) != 1 or not (isinstance(rest[0], sp.Function)
                                  and same_head(rest[0].func, score)):
            return None
        if tuple(rest[0].args) != args:
            return None
    free = []
    for coordinate, arg in zip(rvs, args):
        if coordinate.name in binding.integrated_out:
            if arg != coordinate:
                return None
        else:
            free.append(arg)
    if [c for c in binding.coordinates] != [
            c.name for c in rvs if c.name not in binding.integrated_out]:
        raise NotReducible(
            f"binding {binding.name!r} declares coordinate order "
            f"{binding.coordinates}, which is not the registry order of its "
            f"retained coordinates; the order is part of its meaning")
    return tuple(free)


def _alias_folds(bindings, rvs, score, dot):
    """Two rewrite rules per binding: fold the plain integral and the perturbed one."""
    rules = []
    for name, binding in sorted(bindings.items()):
        if binding.base != JOINT:
            continue
        alias = sp.Function(name)

        def plain(node, binding=binding, alias=alias):
            free = _match_alias_integral(node, binding, rvs)
            return None if free is None else alias(*free)

        def perturbed(node, binding=binding, name=name):
            free = _match_alias_integral(node, binding, rvs, score=score)
            return None if free is None else dot[name](*free)

        rules.append((f"fold_density_alias[{name}]", plain, MEASURE_THEORETIC,
                      f"the sealed table binds {name}(" +
                      ", ".join(binding.coordinates) + f") = "
                      f"{binding.definition_str}; the integral is replaced by "
                      f"the alias it is recorded to define, with every "
                      f"coordinate position checked",
                      None))
        rules.append((f"fold_perturbed_alias[{name}]", perturbed, PURE_ALGEBRA,
                      f"name the perturbation of {name} produced by the "
                      f"dominated substitution, so that the joint and marginal "
                      f"contamination terms become the SAME atom and cancel by "
                      f"ring algebra rather than by an appeal to consistency",
                      None))
    return rules


def _nuisance_fold(nuisance_defs, bindings, rvs, trace):
    """Derive one rewrite per registered nuisance, by lowering its definition.

    ``y(x) = E[Y | R = 1, X = x]`` lowers to ``int Y*f(X,1,Y) dY / f_X_R(X,1)``
    after the alias fold. Solving that recorded identity for its numerator
    yields the rewrite ``int Y*f(X,1,Y) dY -> y(X) * f_X_R(X,1)``.

    The rule is therefore *derived by the same compiler* from the user's own
    nuisance declaration. It is not a transcription of what the answer should
    look like.
    """
    from .._pipeline.compiler import lower
    from .._pipeline.engine import obligation_scope

    rules = []
    for atom, nuisance in sorted(nuisance_defs.items(), key=lambda kv: kv[1].name):
        with obligation_scope():
            lowered = lower(nuisance.expr)
        local = Trace()
        for binding in bindings.values():
            if binding.base != JOINT:
                continue
            lowered = apply_rule(
                lowered, local, name="fold", kind=MEASURE_THEORETIC,
                justification="alias fold", transform=(
                    lambda node, b=binding: (
                        None if (free := _match_alias_integral(node, b, rvs)) is None
                        else sp.Function(b.name)(*free))))
        lowered = pull_out_constants(lowered, local)
        integrals = [a for a in sp.Mul.make_args(lowered)
                     if isinstance(a, sp.Integral)]
        if len(integrals) != 1:
            raise NotReducible(
                f"nuisance {nuisance.name!r} lowered to {lowered}, which this "
                f"route cannot turn into a single folding rewrite")
        numerator = integrals[0]
        rest = sp.Mul(*(a for a in sp.Mul.make_args(lowered) if a is not numerator))
        head = sp.Function(nuisance.name)
        free = tuple(sorted(numerator.free_symbols - {lim[0] for lim in numerator.limits},
                            key=lambda s: [r.name for r in rvs].index(s.name)
                            if s.name in [r.name for r in rvs] else 99))
        free = tuple(v for v in free if v in set(rvs))
        target = head(*free) / rest

        def fold(node, numerator=numerator, target=target):
            return target if node == numerator else None

        rules.append((f"fold_nuisance[{nuisance.name}]", fold, MEASURE_THEORETIC,
                      f"the registry declares {nuisance.name} = "
                      f"{nuisance.expr}, which this same compiler lowers to "
                      f"{lowered}; solving that identity for its numerator "
                      f"gives the rewrite applied here",
                      None))
    return rules


# --------------------------------------------------------------------------
# 4. canonicalising a reduced term into the pairing form
# --------------------------------------------------------------------------

def _collect(term, score):
    """Flatten a nest of integrals into (limits innermost-first, integrand)."""
    if isinstance(term, sp.Integral):
        inner_limits, integrand = _collect(term.function, score)
        return inner_limits + list(term.limits), integrand
    integrals = [a for a in sp.Mul.make_args(term) if isinstance(a, sp.Integral)]
    if len(integrals) == 1:
        target = integrals[0]
        rest = sp.Mul(*(a for a in sp.Mul.make_args(term) if a is not target))
        bound = {lim[0] for lim in target.limits}
        if rest.free_symbols & bound or rest.has(*bound):
            raise NotReducible(
                f"cannot push {rest} inside an integral it depends on")
        inner_limits, integrand = _collect(target.function, score)
        return inner_limits + list(target.limits), rest * integrand
    if integrals:
        raise NotReducible(f"term has {len(integrals)} sibling integrals: {term}")
    return [], term


def canonical_coefficient(term, *, rvs, stars, score, is_continuous, trace):
    """Reduce one reduced term to its coefficient in ``int K*f*s``.

    The term is required to be exactly linear in ``s``, to carry the joint
    density at the same point ``s`` is evaluated at, and to integrate over
    every observation coordinate -- with one exception, handled explicitly: a
    coordinate frozen to a level (``f(X, 1, Y)``) is lifted back to a full
    integration against an indicator on that level. That lift is counting
    measure and is licensed only for a discrete coordinate; it is refused for a
    continuous one, where it would be false.
    """
    joint = sp.Function(JOINT)
    limits, integrand = _collect(term, score)
    applied = {a for a in sp.preorder_traversal(integrand)
               if isinstance(a, sp.Function) and same_head(a.func, score)}
    if len(applied) != 1:
        raise NotReducible(
            f"term is not linear in a single score evaluation: {term}")
    s_at = applied.pop()
    point = tuple(s_at.args)
    density = joint(*point)
    coefficient = sp.cancel(sp.together(integrand / (density * s_at)))
    residual = sp.expand(sp.together(coefficient * density * s_at - integrand))
    if sp.cancel(residual) != 0:
        raise NotReducible(
            f"term does not factor as coefficient * f * s: leftover {residual}")
    if coefficient.has(score) or coefficient.has(joint):
        raise NotReducible(
            f"coefficient still depends on the score or the joint density: "
            f"{coefficient}")

    integrated = {lim[0].name for lim in limits}
    for coordinate, arg in zip(rvs, point):
        if coordinate.name in integrated:
            if arg != coordinate:
                raise NotReducible(
                    f"coordinate {coordinate} is integrated but the score is "
                    f"evaluated at {arg}")
            continue
        if arg.free_symbols:
            raise NotReducible(
                f"coordinate {coordinate} is neither integrated nor frozen to "
                f"a level; it is evaluated at {arg}")
        if is_continuous(coordinate):
            raise NotReducible(
                f"the derivative freezes the CONTINUOUS coordinate "
                f"{coordinate} at the level {arg}; lifting that back to an "
                f"integration would require a point mass under Lebesgue "
                f"measure, which is not available")
        coefficient = coefficient * sp.KroneckerDelta(coordinate, arg)
        point = tuple(coordinate if c is coordinate else p
                      for c, p in zip(rvs, point))
        limits = limits + [(coordinate, -sp.oo, sp.oo)]
        trace.record(
            f"lift_discrete_level[{coordinate.name}={arg}]", MEASURE_THEORETIC,
            f"{coordinate} is declared discrete, so its integral is a sum "
            f"against counting measure; for any g, the integral of "
            f"1{{{coordinate} = {arg}}}*g over {coordinate} equals g at "
            f"{coordinate} = {arg}. The slice is therefore lifted to a full "
            f"integration with an indicator, putting every term over the same "
            f"observation domain",
            term, coefficient,
            obligation=f"the level {arg} lies in the support of {coordinate} "
                       f"under P (otherwise both sides are zero and the "
                       f"identity is vacuous rather than useful)")
    if tuple(point) != tuple(rvs):
        raise NotReducible(f"score point {point} is not the full observation")
    order = [c.name for c in rvs]
    limits = sorted(limits, key=lambda lim: order.index(lim[0].name))
    return coefficient, tuple(limits)


# --------------------------------------------------------------------------
# 5. the whole transformation
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class ScoreAction:
    """The recorded transformation of one compiled derivative.

    ``representer`` is built from ``compiled_derivative`` and the bindings
    alone. No candidate was read to produce it.
    """

    compiled_derivative: sp.Expr
    kernels: tuple
    substituted: sp.Expr
    reduced: sp.Expr
    canonical: sp.Expr
    representer: sp.Expr
    representer_at_stars: sp.Expr
    trace: tuple
    obligations: tuple
    coordinates: tuple
    modality: tuple
    #: None keeps the default hashes and JSON; raw diagnostics opt in explicitly.
    structural_order: str | None = None

    def __post_init__(self):
        _validate_structural_order(self.structural_order)

    def _structural_sha(self, expr) -> str:
        return raw_sha(expr) if self.structural_order == "none" else sha(expr)

    def _text(self, expr) -> str:
        return sp.sstr(expr, order="none") if self.structural_order == "none" else str(expr)

    @property
    def derivative_sha256(self) -> str:
        return self._structural_sha(self.compiled_derivative)

    @property
    def representer_sha256(self) -> str:
        return self._structural_sha(self.representer_at_stars)

    def to_json(self) -> dict:
        record = {
            "schema": "autoeif.score_calculus.score_action.v1",
            "compiled_derivative": {"text": self._text(self.compiled_derivative),
                                    "sha256": self.derivative_sha256},
            "kernels": [k.to_json() for k in self.kernels],
            "score_substituted": {"text": self._text(self.substituted),
                                  "sha256": self._structural_sha(self.substituted)},
            "reduced": {"text": self._text(self.reduced), "sha256": self._structural_sha(self.reduced)},
            "canonical_pairing": {"text": self._text(self.canonical),
                                  "sha256": self._structural_sha(self.canonical)},
            "derivative_representer": {
                "text": self._text(self.representer_at_stars),
                "latex": (sp.latex(self.representer_at_stars, order="none")
                          if self.structural_order == "none" else sp.latex(self.representer_at_stars)),
                "sha256": self.representer_sha256},
            "coordinates": list(self.coordinates),
            "modality": list(self.modality),
            "rewrite_trace": [s.to_json() for s in self.trace],
            "obligations": list(self.obligations),
            "constructed_from_candidate": False,
            "certified": False,
        }
        if self.structural_order == "none":
            record["structural_encoding"] = RAW_STRUCTURAL_ENCODING
        return record

    def digest(self) -> str:
        return hashlib.sha256(json.dumps(self.to_json(), sort_keys=True).encode()).hexdigest()


def score_action(compiled_derivative, *, bindings, nuisance_defs, rvs, stars,
                 is_continuous) -> ScoreAction:
    """Transform a stored compiled derivative into its dominated-score action.

    Parameters
    ----------
    compiled_derivative
        The expression ``gateaux_diff`` actually produced, verbatim.
    bindings
        The sealed density-binding table for the same derivation.
    nuisance_defs
        ``symbols.all_nuisance_atoms()`` for the same derivation.

    Raises
    ------
    NotReducible
        If any kernel, alias or term has a shape this route has not encoded.
        Refusing is the correct outcome; substituting an expected form is not.
    """
    score = sp.Function(SCORE)
    dot = {name: sp.Function("Ddot_" + name) for name in bindings}
    trace = Trace()

    kernels = recognise_kernels(compiled_derivative, rvs=rvs, stars=stars,
                                bindings=bindings, is_continuous=is_continuous)

    # --- substitution: every kernel, replaced by its dominated perturbation ---
    expr = compiled_derivative
    for kernel in kernels:
        replacement, name, kind, why, obligation = dominated_replacement(
            kernel, rvs=rvs, bindings=bindings, score=score)
        # Rebuild the kernel structurally rather than by evaluating its srepr:
        # the recorded serialisation is caller-facing data and is never eval'd.
        coords = (tuple(rvs) if kernel.head == JOINT
                  else tuple(sp.Symbol(c, real=True)
                             for c in bindings[kernel.head].coordinates))
        kernel_expr = (-sp.Function(kernel.head)(*kernel.args)
                       + _delta_product(kernel.args, [stars[c.name] for c in coords]))
        expr = trace.record(name, kind, why, expr,
                            expr.xreplace({kernel_expr: replacement}),
                            obligation=obligation)
    if expr.has(sp.DiracDelta):
        raise NotReducible(
            "a DiracDelta survived the dominated substitution; the expression "
            "still carries a point-mass reading and must not be called a "
            "score action")
    substituted = expr

    # --- reduction: named rewrites only, to a fixpoint ---
    fold_rules = _alias_folds(bindings, rvs, score, dot)
    expr = fixpoint(expr, trace, [
        lambda e, t: _apply_all(e, t, fold_rules),
        normalise_integrands,
    ])
    nuisance_rules = _nuisance_fold(nuisance_defs, bindings, rvs, trace)
    expr = fixpoint(expr, trace, [
        split_integral_sums,
        pull_out_constants,
        lambda e, t: _apply_all(e, t, fold_rules + nuisance_rules),
        normalise_integrands,
    ])
    # --- unfold the named perturbations, now that they have cancelled ---
    unfold = []
    for name, binding in sorted(bindings.items()):
        if binding.base != JOINT:
            continue
        definition = _binding_definition(binding, rvs)
        coords = tuple(sp.Symbol(c, real=True)
                       for c in binding.coordinates)

        def back(node, definition=definition, coords=coords, name=name):
            if isinstance(node, sp.Function) and same_head(node.func, dot[name]):
                perturbed = sp.Integral(
                    definition.function * score(*definition.function.args),
                    *definition.limits)
                return perturbed.subs(dict(zip(coords, node.args)),
                                      simultaneous=True)
            return None

        unfold.append((f"unfold_perturbed_alias[{name}]", back, PURE_ALGEBRA,
                       f"restore the definition of the perturbation of {name}; "
                       f"the naming step has served its purpose", None))
    expr = _apply_all(expr, trace, unfold)
    expr = fixpoint(expr, trace, [split_integral_sums, pull_out_constants,
                                  normalise_integrands])
    reduced = expr

    # --- canonical pairing form, term by term ---
    terms = sp.Add.make_args(reduced)
    coefficient, limits = sp.Integer(0), None
    for term in terms:
        piece, term_limits = canonical_coefficient(
            term, rvs=rvs, stars=stars, score=score,
            is_continuous=is_continuous, trace=trace)
        if limits is not None and term_limits != limits:
            raise NotReducible("terms do not share one observation domain")
        limits, coefficient = term_limits, coefficient + piece
    if limits is None:
        raise NotReducible("the reduced derivative has no terms")
    representer = sp.cancel(sp.together(coefficient))
    joint = sp.Function(JOINT)
    canonical = sp.Integral(representer * joint(*rvs) * score(*rvs), *limits)
    trace.record(
        "collect_pairing", MEASURE_THEORETIC,
        "with every term over the same observation domain, additivity collects "
        "them into a single integral of K*f*s; K is read off as the "
        "derivative representer",
        reduced, canonical,
        obligation="Fubini-Tonelli applies to each term, so the iterated "
                   "integrals produced by the compiler may be written over the "
                   "product domain in the registry's coordinate order")

    return ScoreAction(
        compiled_derivative=compiled_derivative, kernels=kernels,
        substituted=substituted, reduced=reduced, canonical=canonical,
        representer=representer,
        representer_at_stars=representer.xreplace(
            {c: stars[c.name] for c in rvs}),
        trace=trace.steps, obligations=trace.obligations,
        coordinates=tuple(c.name for c in rvs),
        modality=tuple("continuous" if is_continuous(c) else "discrete"
                       for c in rvs))


def _pull_out_lexical_constants(expr, trace):
    """Raw mode only: an inner integral's bound names are not free variables.

    The default reducer keeps its rewrite order and hashes.
    This pass differs only in using lexical free symbols when a coefficient
    itself contains a baseline integral, rather than interpreting every printed
    occurrence of the outer binder as a dependency.
    """
    def walk(node):
        if isinstance(node, sp.Integral):
            body = walk(node.function)
            bound = {limit[0] for limit in node.limits}
            outside, inside = [], []
            for factor in sp.Mul.make_args(body):
                (inside if factor.free_symbols & bound else outside).append(factor)
            if outside:
                return sp.Mul(*outside) * sp.Integral(sp.Mul(*inside), *node.limits)
            return sp.Integral(body, *node.limits)
        if node.args:
            return node.func(*(walk(arg) for arg in node.args))
        return node

    return trace.record(
        "pull_out_lexical_constants", MEASURE_THEORETIC,
        "integral homogeneity for factors with no free occurrence of the bound "
        "coordinates; a baseline integral retains its own lexical binders",
        expr, walk(expr), obligation="the retained integrands and extracted "
        "products are integrable on their declared reference domains")


def _collect_score_branch(term, score):
    """Flatten only the unique score-bearing integral branch, preserving K.

    Baseline integrals are allowed in the coefficient. Multiple score-bearing
    sibling integrals, nonlinear score dependence, and a coefficient that would
    be captured by a moved binder are not silently normalized into a pairing.
    """
    if isinstance(term, sp.Integral):
        inner_limits, integrand = _collect_score_branch(term.function, score)
        return inner_limits + list(term.limits), integrand
    integrals = [factor for factor in sp.Mul.make_args(term)
                 if isinstance(factor, sp.Integral) and factor.has(score)]
    if len(integrals) > 1:
        raise NotReducible("multiple score-bearing sibling integrals are not a linear score action")
    if integrals:
        target = integrals[0]
        rest = sp.Mul(*(factor for factor in sp.Mul.make_args(term) if factor is not target))
        limits, integrand = _collect_score_branch(target.function, score)
        limits += list(target.limits)
        if rest.free_symbols & {limit[0] for limit in limits}:
            raise NotReducible("collecting the score branch would capture a free coefficient coordinate")
        return limits, rest * integrand
    return [], term


def _raw_score_coefficient(term, *, rvs, score, is_continuous, trace):
    limits, integrand = _collect_score_branch(term, score)
    if any(len(limit) != 3 or limit[1] != -sp.oo or limit[2] != sp.oo for limit in limits):
        raise NotReducible("raw score pairing requires the full declared reference domain")
    bound = tuple(limit[0] for limit in limits)
    if len(set(bound)) != len(bound) or any(variable not in rvs for variable in bound):
        raise NotReducible("ambiguous or alpha-renamed score integration scope is not supported")
    applied = {node for node in sp.preorder_traversal(integrand)
               if isinstance(node, sp.Function) and same_head(node.func, score)}
    if len(applied) != 1:
        raise NotReducible("raw term must contain exactly one score evaluation")
    s_at = applied.pop()
    if len(s_at.args) != len(rvs):
        raise NotReducible("score arity disagrees with the source observation")
    density = sp.Function(JOINT)(*s_at.args)
    coefficient = raw_ring_normalise(integrand / (density * s_at))
    if coefficient.has(score):
        raise NotReducible("raw coefficient is nonlinear in or still depends on the score")
    if raw_ring_normalise(coefficient * density * s_at - integrand) != 0:
        raise NotReducible("raw term does not factor as K*f*s")
    # Density occurrences inside K are baseline quantities, not extra scores.
    # Their actual heads, argument coordinates and raw IR are validated by the
    # source-bound caller; they are not admitted by a nuisance-name whitelist.
    for coordinate, point in zip(rvs, s_at.args):
        if coordinate in bound:
            if point != coordinate:
                raise NotReducible("integrated score coordinate is evaluated at another point")
        elif point.free_symbols:
            raise NotReducible("a score coordinate is neither integrated nor a fixed level")
        elif is_continuous(coordinate):
            raise NotReducible("a continuous point-level score cannot be lifted with a counting indicator")
        else:
            before = coefficient
            coefficient *= sp.KroneckerDelta(coordinate, point)
            limits.append((coordinate, -sp.oo, sp.oo))
            trace.record(
                f"lift_discrete_level[{coordinate.name}={point}]", MEASURE_THEORETIC,
                "a counting-measure slice is the full reference integral with "
                "the indicator of its specified coordinate level", before, coefficient,
                obligation="all conditional inverses at this fixed counting "
                "level are defined and the score-pairing summands are integrable")
    if coefficient.free_symbols - set(rvs):
        raise NotReducible("raw coefficient retains an unbound coordinate or parameter")
    return coefficient, tuple((coordinate, -sp.oo, sp.oo) for coordinate in rvs)


def _expand_score_linear_sums(expression, score):
    """Distribute only score-bearing finite sums through products/integrals.

    Rational normalization can recombine two linear score integrals inside a
    common baseline factor. Expanding only the outer expression treats that
    whole integral as opaque and misses its linear branches. Baseline-only
    subtrees stay exact atoms here; no density, scope or law is reinterpreted.
    Nonlinear score products/powers are left for the refusal checks.
    """
    if not expression.has(score):
        return expression
    if isinstance(expression, sp.Integral):
        body = _expand_score_linear_sums(expression.function, score)
        if isinstance(body, sp.Add):
            return sp.Add(*(sp.Integral(term, *expression.limits) for term in body.args))
        return sp.Integral(body, *expression.limits)
    if isinstance(expression, sp.Add):
        return sp.Add(*(_expand_score_linear_sums(arg, score) for arg in expression.args))
    if isinstance(expression, sp.Mul):
        factors = tuple(_expand_score_linear_sums(arg, score) for arg in expression.args)
        branches = [factor for factor in factors if factor.has(score)]
        if len(branches) == 1 and isinstance(branches[0], sp.Add):
            branch = branches[0]
            coefficient = sp.Mul(*(factor for factor in factors if factor is not branch))
            return sp.Add(*(coefficient * term for term in branch.args))
        return sp.Mul(*factors)
    return expression


def reduce_dominated_jet(dominated_jet, *, rvs, stars, is_continuous, score) -> ScoreAction:
    """Read a representer from an explicit dominated jet, without refolding.

    This opt-in entry point starts AFTER source-bound density-slot substitution.
    It neither reinterprets a sifted point-mass result nor claims a transfer
    theorem. The caller must validate source/context bindings before supplying
    the jet and validate the output in the same raw IR afterward. ``score_action``
    and its serialized traces are unaffected by this entry point.
    """
    if dominated_jet.has(sp.DiracDelta, sp.Derivative):
        raise NotReducible("a dominated jet cannot retain a delta or spatial derivative")
    trace = Trace(structural_order="none")
    reduced = fixpoint(dominated_jet, trace, [
        split_integral_sums, _pull_out_lexical_constants,
        partial(normalise_integrands, sign_preprocessing=False),
    ])
    reduced = trace.record(
        "expand_nested_score_linear_sums", MEASURE_THEORETIC,
        "finite-sum additivity and multiplication by score-independent baseline "
        "coefficients expose each linear score-integral branch in its original scope",
        reduced, _expand_score_linear_sums(reduced, score),
        obligation="each split summand and its retained baseline products are "
        "integrable over their original declared reference domains")
    reduced = trace.record(
        "expand_linear_score_sum", PURE_ALGEBRA,
        "distribute finite products over sums with baseline integrals as atoms "
        "before selecting each term's unique score-bearing branch",
        reduced, raw_ring_normalise(reduced, expand_only=True))
    coefficient = sp.S.Zero
    if reduced != 0:
        for term in sp.Add.make_args(reduced):
            piece, _ = _raw_score_coefficient(
                term, rvs=rvs, score=score, is_continuous=is_continuous, trace=trace)
            coefficient += piece
    representer = raw_ring_normalise(coefficient)
    limits = tuple((coordinate, -sp.oo, sp.oo) for coordinate in rvs)
    canonical = sp.Integral(representer * sp.Function(JOINT)(*rvs) * score(*rvs), *limits)
    trace.record(
        "collect_raw_pairing", MEASURE_THEORETIC,
        "collect linear score terms over the same reference domain; baseline "
        "raw integrals remain part of the coefficient, with lexical scope intact",
        reduced, canonical, obligation="absolute integrability licenses all "
        "Fubini reorderings and finite-sum linearity in the raw score pairing")
    return ScoreAction(
        compiled_derivative=dominated_jet, kernels=(), substituted=dominated_jet,
        reduced=reduced, canonical=canonical, representer=representer,
        # subs, unlike xreplace, does not replace a baseline integral's bound
        # coordinate merely because it has the same symbol as the observation.
        representer_at_stars=representer.subs(
            {coordinate: stars[coordinate.name] for coordinate in rvs}, simultaneous=True),
        trace=trace.steps, obligations=trace.obligations,
        coordinates=tuple(coordinate.name for coordinate in rvs),
        modality=tuple("continuous" if is_continuous(coordinate) else "discrete"
                       for coordinate in rvs), structural_order="none")


def _apply_all(expr, trace, rules):
    for name, transform, kind, why, obligation in rules:
        expr = apply_rule(expr, trace, name=name, kind=kind, justification=why,
                          transform=transform, obligation=obligation)
    return expr
