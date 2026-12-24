"""Stage-generic rewriting rules for the MDP DR-OPE refold.

Every rule is written ONCE for a general stage ``t`` and generated for
``t = 0, …, H−1`` from the model's explicit coordinate record
(:class:`autoeif.mdp._coordinates.TrajectoryCoordinates`) -- the stagewise generator
pattern. No rule reads a horizon, and no rule finds an object by a
literal name: the density heads are found by the derivation's own record of what each
generated head DENOTES (:mod:`autoeif.density_binding`), and the conditional-mean atoms
by their conditioning set and integrand, read off the coordinate record.

The rules, for the full-history reading of the trajectory (at stage ``0`` the history
is the initial state alone, so for one stage every reading coincides):

* :func:`stage_pi_b_alias` -- ``f(H_a(t)) = π^b_t(a_t | H_s(t)) · f(H_s(t))``: the
  behaviour policy as the ratio of the joint density's two marginals;
* :func:`stage_rho_collapse` -- ``π^b_t(a_t | h) = π^e(a_t | s_t) / ρ_t(a_t, h)``: the
  density ratio ``η_t``, one substitution per stage;
* :func:`terminal_regression_alias` -- ``E[R | H_a(H−1) = h] = Q(h)``;
* :func:`stage_value_alias` -- ``E[k · R · Π_{j≥t} ρ_j | H_s(t) = h] = k · V_t(h)`` for
  ``k`` free of the integrated coordinates (the root value ``t = 0`` is named ``U``);
* :func:`intermediate_regression_alias` -- ``Q_t(h_a) := E[V_{t+1} | H_a(t) =
  h_a]`` for ``t < T`` (also matched in its importance-weighted spelling
  ``E[R · Π_{j>t} ρ_j | H_a(t)]``, one line of conditioning);
* :func:`sequential_value_alias` -- ``V_t(h_s) := E[ρ_t · V_{t+1} | H_s(t) =
  h_s]`` for ``t < T`` (the value in sequential form; the root is ``U``);
* :func:`psi_centring` -- ``E[R · Π_t ρ_t] = Ψ``.

Each is a definition or one line of conditioning, and each carries that statement
as its assumption string. A rule
whose pattern does not match leaves the expression exactly as it was; it never renames
a near miss. A conditional-mean atom may condition on a history coordinate either
PINNED (``Eq(S_0, S0*)``) or FREE (``S_1``: the regression read at the enclosing
average's ``S_1``); the rules read either, and name the result at the atom's own
values.

Which processes use them: :func:`stagewise_bundle` is the identity bundle of a
ONE-stage process, of the FULL-HISTORY two-stage process (Kallus and Uehara's
non-Markov model M1; ``mdp_dr_ope_model(horizon=2, history="full")``) and of every
process with THREE OR MORE stages (the rules generated at ``t = 0, …, H−1``). From
two stages on, the Markov model (the default) gets these rules followed by its
almost-sure Markov readings (:mod:`.markov`); its efficient influence function is the
tangent-space projection of the result, never a renaming -- the builder's estimand
says so (:func:`autoeif.mdp.mdp_dr_ope_model`).
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Dict, List, Optional, Sequence

import sympy as sp

from ...identities._core import ModelIdentity
from ...symbols import Expectation

if TYPE_CHECKING:
    from .._coordinates import TrajectoryCoordinates

__all__ = ["stage_pi_b_alias", "stage_rho_collapse", "terminal_regression_alias",
           "stage_value_alias", "intermediate_regression_alias", "sequential_value_alias",
           "psi_centring", "stagewise_bundle", "stagewise_bellman_rules",
           "stagewise_textbook_form", "value_name",
           "regression_name", "checked_coordinates"]


def checked_coordinates(model) -> "TrajectoryCoordinates":
    """The model's stage record, after the contracts the rules rely on.

    For every process the generic rules serve -- one stage, the full-history two-stage
    model M1, the Markov two-stage model M2 and every process with three
    or more stages -- the registry must lay the joint density out positionally as
    the record says (:meth:`TrajectoryCoordinates.check_registry`; a
    :class:`~autoeif.mdp._coordinates.CoordinateContractError` names both orders
    otherwise). The builder registers its coordinates in trajectory order
    (:func:`autoeif.mdp._estimand._trajectory_rvs`); this check keeps the registry
    and the record in agreement.
    """
    from ...symbols import all_rvs

    coords = model.trajectory_coordinates()
    registered = [r.name for r in all_rvs()]
    coords.check_registry(registered)
    return coords


def _names(rvs) -> str:
    return ", ".join(rv.name for rv in rvs)


def _pins(atom) -> Optional[Dict[sp.Symbol, sp.Expr]]:
    """``{coordinate: pinned value}`` for an atom conditioned only on pinned
    coordinates, or ``None`` (a free or held conditioning argument)."""
    out: Dict[sp.Symbol, sp.Expr] = {}
    for c in atom.args[1:]:
        if not isinstance(c, sp.Equality):
            return None
        out[c.lhs] = c.rhs
    return out


def _conditioning(atom) -> Optional[Dict[sp.Symbol, sp.Expr]]:
    """``{coordinate: value}`` for an atom conditioned on coordinates each either
    PINNED at the observation (an exact star pair ``Eq(X, X_star)``, either order: the
    value is ``X_star``) or FREE (the bare coordinate ``X``: the regression read at the
    enclosing scope's ``X``, so the value is ``X`` itself), or ``None`` for anything
    else -- a held parameter, a bare starred symbol, or an EVENT at a fixed or shifted
    level (``Eq(S_0, 1)``, ``Eq(S_0, S0* + 1)``): conditioning on an event is a
    different object, with a positivity obligation (the IR's ``EventCondExp``), and no
    stage rule renames it. The star-pair test is the canonical
    IR's own (:func:`autoeif.ir._star_pair_coordinate`)."""
    from ...ir import _star_pair_coordinate

    out: Dict[sp.Symbol, sp.Expr] = {}
    for c in atom.args[1:]:
        if isinstance(c, sp.Equality):
            name = _star_pair_coordinate(c)
            if name is None:
                return None
            coord, star = ((c.lhs, c.rhs) if getattr(c.lhs, "name", None) == name
                           else (c.rhs, c.lhs))
            out[coord] = star
        elif isinstance(c, sp.Symbol) and not c.name.endswith("_star"):
            out[c] = c
        else:
            return None
    return out


def _free_factor(body: sp.Expr, factors, cond: Dict[sp.Symbol, sp.Expr],
                 coordinates, forbidden=()) -> Optional[sp.Expr]:
    """``k`` with ``body = k · Π factors`` and ``k`` free of every INTEGRATED coordinate
    of an atom conditioned as ``cond``, or ``None``.

    Every factor must occur in ``body``. Inside the average every conditioned
    coordinate EQUALS its value, so ``k`` leaves the average with the values
    substituted (a free coordinate stays itself). A ``k`` that still mentions a
    coordinate the atom integrates, contains a nested average (whose coordinates are
    its own bound variables) or one of the ``forbidden`` heads is not a factor the
    average leaves untouched.
    """
    if not all(body.has(f) for f in factors):
        return None
    k = sp.cancel(body / sp.Mul(*factors))
    if k.has(Expectation):
        return None
    k = k.xreplace(cond)
    free = {c for c, v in cond.items() if v == c}
    if (k.free_symbols & set(coordinates)) - free or any(k.has(h) for h in forbidden):
        return None
    return k


def value_name(t: int) -> str:
    """The stage value's name: ``U`` at the root, ``V_t`` after it."""
    return "U" if t == 0 else f"V_{t}"


def regression_name(coords: "TrajectoryCoordinates", t: int) -> str:
    """The stage regression's name: ``Q`` when the trajectory has ONE regression (one
    stage), ``Q_t`` otherwise."""
    return "Q" if coords.horizon == 1 else f"Q_{t}"


# ---------------------------------------------------------------------------
# the behaviour policy, by the density bindings
# ---------------------------------------------------------------------------
def stage_pi_b_alias(coords: "TrajectoryCoordinates", t: int, *,
                     description: Optional[str] = None,
                     assumption: Optional[str] = None) -> ModelIdentity:
    """``f(H_a(t)) = π^b_t(a_t | H_s(t)) · f(H_s(t))``, then ``cancel``.

    The heads of ``f(H_a(t))`` and ``f(H_s(t))`` are the ones whose recorded binding
    (``density_binding.active_bindings()``, read when the rule fires) has EXACTLY that
    coordinate set, is a marginal of the base joint density ``f`` and moves with
    ``P``; exactly one each, or the rule does not fire. Arguments are matched by the
    binding's own coordinate order, never by position in a name.
    """
    from ...density_binding import active_bindings

    pib = sp.Function(f"pi_b_{t}")
    hsa = tuple(rv.name for rv in coords.action_history(t))
    hs = tuple(rv.name for rv in coords.state_history(t))
    a_name = coords.action(t).name

    def _binding_for(names):
        hits = [b for b in active_bindings().values()
                if len(b.coordinates) == len(names) and set(b.coordinates) == set(names)
                and b.base == "f" and b.perturbed]
        return hits[0] if len(hits) == 1 else None

    def _apply(expr: sp.Expr) -> sp.Expr:
        bsa, bs = _binding_for(hsa), _binding_for(hs)
        if bsa is None or bs is None:
            return expr
        head_s = sp.Function(bs.name)

        def is_t(n):
            return (isinstance(n, sp.Function) and type(n).__name__ == bsa.name
                    and len(n.args) == len(bsa.coordinates))

        def rw(n):
            val = dict(zip(bsa.coordinates, n.args))
            return (pib(val[a_name], *[val[c] for c in hs])
                    * head_s(*[val[c] for c in bs.coordinates]))

        # Always ``cancel``: the factor ``f(H_s(t))`` must meet its partner in the
        # denominator.
        return sp.cancel(expr.replace(is_t, rw))

    a, h = coords.action(t).name, _names(coords.state_history(t))
    return ModelIdentity.custom(
        fn=_apply,
        description=description or (
            f"alias π^b_{t}({a} | {h}) := f({h}, {a}) / f({h})  (heads found by their "
            f"density bindings) + cancel"),
        assumptions=(assumption or (
            f"definition: π^b_{t}({a} | {h}) = f({h}, {a}) / f({h})  (the behaviour "
            f"policy: the ratio of two marginals of the joint density)"),),
    )


# ---------------------------------------------------------------------------
# the density ratio
# ---------------------------------------------------------------------------
def stage_rho_collapse(coords: "TrajectoryCoordinates", pi_e) -> ModelIdentity:
    """``π^b_t(a, h) = π^e(a | s_t) / ρ_t(a, h)`` for every stage, then ``cancel``.

    Full-history arguments ``ρ_t(a_t, s_0, a_0, …, s_t)``; at stage ``0`` that is
    ``ρ_0(a_0, s_0)``. The cross-stage ``π^e`` factors cancel and the leading term
    emerges as ``R · Π_t ρ_t``.
    """
    stages = []
    for t in range(coords.horizon):
        stages.append((sp.Function(f"pi_b_{t}"), sp.Function(f"rho_{t}"),
                       len(coords.state_history(t))))

    def _apply(expr: sp.Expr) -> sp.Expr:
        new = expr
        for pib, rho, n_hist in stages:
            def is_t(n, pib=pib, n_hist=n_hist):
                return (isinstance(n, sp.Function) and type(n).__name__ == pib.__name__
                        and len(n.args) == 1 + n_hist)

            def rw(n, rho=rho):
                a, hist = n.args[0], n.args[1:]
                return pi_e(a, hist[-1]) / rho(a, *hist)

            new = new.replace(is_t, rw)
        return sp.cancel(new) if new != expr else expr

    assumptions = []
    for t in range(coords.horizon):
        a, h, s = (coords.action(t).name, _names(coords.state_history(t)),
                   coords.state(t).name)
        assumptions.append(
            f"definition: ρ_{t}({a}, {h}) = π^e({a} | {s}) / π^b_{t}({a} | {h})  (the "
            f"density ratio η_{t}; π^e fixed and known)")
    return ModelIdentity.custom(
        fn=_apply,
        description="collapse ρ_t := π^e/π^b_t for every stage (rewrite π^b → π^e/ρ + cancel)",
        assumptions=tuple(assumptions),
    )


# ---------------------------------------------------------------------------
# the reward regression
# ---------------------------------------------------------------------------
def terminal_regression_alias(coords: "TrajectoryCoordinates",
                              name: Optional[str] = None) -> ModelIdentity:
    """``E[R | H_a(H−1) = h] = Q(h)`` at the observation's pinned history (named
    :func:`regression_name`: ``Q`` at one stage, ``Q_{H−1}`` otherwise)."""
    T = coords.horizon - 1
    name = name or regression_name(coords, T)
    hist = coords.action_history(T)
    R = coords.reward.symbol()
    want = {rv.symbol(): rv.star() for rv in hist}
    head = sp.Function(name)
    at = tuple(rv.star() for rv in hist)

    def is_t(n):
        return isinstance(n, Expectation) and n.args[0] == R and _pins(n) == want

    def _apply(expr: sp.Expr) -> sp.Expr:
        return expr.replace(is_t, lambda n: head(*at))

    h = _names(hist)
    return ModelIdentity.custom(
        fn=_apply,
        description=f"{name} := E[{coords.reward.name} | {h}]  (terminal reward regression)",
        assumptions=(f"definition: {name}({h}) = E_P[{coords.reward.name} | {h}]  (the "
                     f"reward regression q_{T})",),
    )


# ---------------------------------------------------------------------------
# the stage values
# ---------------------------------------------------------------------------
def _rho_args(coords: "TrajectoryCoordinates", k: int, pinned) -> tuple:
    """``ρ_k``'s arguments inside an atom pinned at ``pinned``: each coordinate at
    its pinned value if pinned, else the coordinate itself."""
    rvs = (coords.action(k),) + coords.state_history(k)
    return tuple(pinned.get(rv.symbol(), rv.symbol()) for rv in rvs)


def _value_args(coords: "TrajectoryCoordinates", t: int, cond) -> tuple:
    """``V_t``'s arguments ``H_s(t)`` inside an atom conditioned as ``cond``: each
    coordinate at its value there if conditioned, else the coordinate itself."""
    return tuple(cond.get(rv.symbol(), rv.symbol()) for rv in coords.state_history(t))


def _history_conditioning(n, hist) -> Optional[Dict[sp.Symbol, sp.Expr]]:
    """The atom's conditioning map when it conditions on EXACTLY the coordinates of
    ``hist`` (each pinned or free), else ``None``."""
    if not isinstance(n, Expectation):
        return None
    cond = _conditioning(n)
    if cond is None or set(cond) != {rv.symbol() for rv in hist}:
        return None
    return cond


def stage_value_alias(coords: "TrajectoryCoordinates", t: int,
                      name: Optional[str] = None) -> ModelIdentity:
    """``E[k · R · Π_{j≥t} ρ_j | H_s(t) = h] = k(h) · V_t(h)``, ``k`` free of every
    integrated coordinate.

    The atom must be conditioned on exactly the history ``H_s(t)``, each coordinate
    either pinned (``Eq(S_0, S0*)``) or free (``S_1``: the value read at the
    enclosing scope's ``S_1``); its integrand must be ``R`` (once) times each
    later density ratio once, read at the atom's own arguments, times a factor ``k`` the
    average does not touch. Inside the average every conditioned coordinate EQUALS its
    value, so ``k`` leaves the average with those values substituted
    (``E[S_0 · R ρ_0 | S_0 = s*] = s* · U(s*)``, never ``S_0 · U(s*)``). A ``k`` that
    still mentions an integrated coordinate after that, or contains a nested average
    (whose coordinates are its own bound variables), is not rewritten. ``V_t`` is read
    at the atom's own values. Anything else is left as it is.
    """
    name = name or value_name(t)
    head = sp.Function(name)
    hist = coords.state_history(t)
    R = coords.reward.symbol()
    coordinates = {rv.symbol() for rv in coords.all_coordinates()}
    rho_heads = [sp.Function(f"rho_{j}") for j in range(t, coords.horizon)]

    def _k(n):
        cond = _history_conditioning(n, hist)
        if cond is None:
            return None
        factors = [R] + [rho(*_rho_args(coords, j, cond))
                         for j, rho in zip(range(t, coords.horizon), rho_heads)]
        k = _free_factor(n.args[0], factors, cond, coordinates, forbidden=rho_heads)
        return None if k is None else (k, cond)

    def _apply(expr: sp.Expr) -> sp.Expr:
        def rw(n):
            k, cond = _k(n)
            return k * head(*_value_args(coords, t, cond))
        return expr.replace(lambda n: _k(n) is not None, rw)

    h = _names(hist)
    rho_text = " · ".join(f"ρ_{j}" for j in range(t, coords.horizon))
    actions = ", ".join(coords.action(j).name for j in range(t, coords.horizon))
    return ModelIdentity.custom(
        fn=_apply,
        description=f"{name} := E[{coords.reward.name} · {rho_text} | {h}]  (stage-{t} value)",
        assumptions=(f"definition: {name}({h}) = E_P[{coords.reward.name} · {rho_text} | "
                     f"{h}] = E_{{π^e}}[{coords.reward.name} | {h}]  (the value v_{t}: "
                     f"importance weighting over {actions} under overlap)",),
    )


# ---------------------------------------------------------------------------
# the intermediate regressions
# ---------------------------------------------------------------------------
def intermediate_regression_alias(coords: "TrajectoryCoordinates", t: int,
                                  name: Optional[str] = None) -> ModelIdentity:
    """``E[k · V_{t+1}(H_s(t+1)) | H_a(t) = h] = k(h) · Q_t(h)`` for ``t < T`` -- and
    the same regression in importance-weighted form,
    ``E[k · R · Π_{j>t} ρ_j | H_a(t) = h] = k(h) · Q_t(h)``.

    ``Q_t(h_a) := E[V_{t+1} | H_a(t) = h_a]`` is Kallus and Uehara's ``q_t`` (p. 4:
    ``q_t(H_{a_t}) = E_π[Σ_{k≥t} r_k | H_{a_t}]``; with the terminal reward only,
    ``q_t = E[v_{t+1} | H_{a_t}]``). The second spelling is the same regression by one
    line of conditioning: ``V_{t+1} = E[R · Π_{j>t} ρ_j | H_s(t+1)]`` and ``H_a(t) ⊂
    H_s(t+1)`` (tower property). Conditioning on exactly ``H_a(t)`` (pinned or free),
    ``k`` free of every integrated coordinate, as for the stage values; anything else
    is left as it is.
    """
    if not 0 <= t < coords.horizon - 1:
        raise ValueError(f"an intermediate regression is a stage before the last; got "
                         f"stage {t} of {coords.horizon}")
    name = name or regression_name(coords, t)
    head = sp.Function(name)
    hist = coords.action_history(t)
    R = coords.reward.symbol()
    coordinates = {rv.symbol() for rv in coords.all_coordinates()}
    v_next = sp.Function(value_name(t + 1))
    rho_heads = [sp.Function(f"rho_{j}") for j in range(t + 1, coords.horizon)]

    def _k(n):
        cond = _history_conditioning(n, hist)
        if cond is None:
            return None
        spellings = (
            [v_next(*_value_args(coords, t + 1, cond))],
            [R] + [rho(*_rho_args(coords, j, cond))
                   for j, rho in zip(range(t + 1, coords.horizon), rho_heads)],
        )
        for factors in spellings:
            k = _free_factor(n.args[0], factors, cond, coordinates,
                             forbidden=rho_heads + [v_next])
            if k is not None:
                return k, cond
        return None

    def _apply(expr: sp.Expr) -> sp.Expr:
        def rw(n):
            k, cond = _k(n)
            return k * head(*(cond[rv.symbol()] for rv in hist))
        return expr.replace(lambda n: _k(n) is not None, rw)

    h = _names(hist)
    hn = _names(coords.state_history(t + 1))
    rho_text = " · ".join(f"ρ_{j}" for j in range(t + 1, coords.horizon))
    return ModelIdentity.custom(
        fn=_apply,
        description=f"{name} := E[{v_next.__name__} | {h}]  (stage-{t} regression)",
        assumptions=(f"definition: {name}({h}) = E_P[{v_next.__name__}({hn}) | {h}] = "
                     f"E_P[{coords.reward.name} · {rho_text} | {h}]  (the regression q_{t}; "
                     f"the second form by the tower property, {h} ⊂ {hn})",),
    )


# ---------------------------------------------------------------------------
# the sequential values
# ---------------------------------------------------------------------------
def sequential_value_alias(coords: "TrajectoryCoordinates", t: int,
                           name: Optional[str] = None) -> ModelIdentity:
    """``E[k · ρ_t · V_{t+1}(H_s(t+1)) | H_s(t) = h] = k(h) · V_t(h)`` for ``t < T``.

    ``V_t(h_s) := E[ρ_t · V_{t+1} | H_s(t) = h_s]`` is Kallus and Uehara's ``v_t`` in its
    sequential (Bellman) form: ``v_t(H_{s_t}) = E_π[q_t(H_{a_t}) | H_{s_t}]`` (p. 4),
    and ``E[ρ_t g(A_t) | H_s(t)] = Σ_a π^e(a | s_t) g(a)`` under overlap (importance
    weighting over ``A_t``), with ``q_t = E[V_{t+1} | H_a(t)]``. The root is named
    ``U``. Conditioning on exactly ``H_s(t)`` (pinned or free), ``ρ_t`` and
    ``V_{t+1}`` read at the atom's own values, ``k`` free of every integrated
    coordinate; anything else is left as it is.
    """
    if not 0 <= t < coords.horizon - 1:
        raise ValueError(f"a sequential value is a stage before the last; got stage {t} "
                         f"of {coords.horizon}")
    name = name or value_name(t)
    head = sp.Function(name)
    hist = coords.state_history(t)
    coordinates = {rv.symbol() for rv in coords.all_coordinates()}
    rho = sp.Function(f"rho_{t}")
    v_next = sp.Function(value_name(t + 1))

    def _k(n):
        cond = _history_conditioning(n, hist)
        if cond is None:
            return None
        factors = [rho(*_rho_args(coords, t, cond)),
                   v_next(*_value_args(coords, t + 1, cond))]
        k = _free_factor(n.args[0], factors, cond, coordinates, forbidden=[rho, v_next])
        return None if k is None else (k, cond)

    def _apply(expr: sp.Expr) -> sp.Expr:
        def rw(n):
            k, cond = _k(n)
            return k * head(*_value_args(coords, t, cond))
        return expr.replace(lambda n: _k(n) is not None, rw)

    h = _names(hist)
    hn = _names(coords.state_history(t + 1))
    a = coords.action(t).name
    return ModelIdentity.custom(
        fn=_apply,
        description=f"{name} := E[ρ_{t} · {v_next.__name__} | {h}]  (stage-{t} value, "
                    f"sequential form)",
        assumptions=(f"definition: {name}({h}) = E_P[ρ_{t} · {v_next.__name__}({hn}) | {h}] "
                     f"= E_{{π^e}}[{regression_name(coords, t)}({h}, {a}) | {h}]  (the value "
                     f"v_{t} in sequential form: importance weighting over {a} under "
                     f"overlap)",),
    )


# ---------------------------------------------------------------------------
# the centring
# ---------------------------------------------------------------------------
def psi_centring(coords: "TrajectoryCoordinates") -> ModelIdentity:
    """``E[R · Π_t ρ_t] = Ψ``: the target, named as the centring constant."""
    R = coords.reward.symbol()
    integrand = R * sp.Mul(*[sp.Function(f"rho_{t}")(*_rho_args(coords, t, {}))
                             for t in range(coords.horizon)])
    psi = sp.Symbol("psi")

    def is_t(n):
        return isinstance(n, Expectation) and len(n.args) == 1 and n.args[0] == integrand

    def _apply(expr: sp.Expr) -> sp.Expr:
        return expr.replace(is_t, lambda n: psi)

    rho_text = " · ".join(f"ρ_{t}" for t in range(coords.horizon))
    return ModelIdentity.custom(
        fn=_apply,
        description=f"Ψ := E_P[{rho_text} · {coords.reward.name}]  (policy value / centring constant)",
        assumptions=(f"definition: Ψ(P) = E_P[{rho_text} · {coords.reward.name}]  "
                     f"(target estimand)",),
    )


# ---------------------------------------------------------------------------
# the bundles
# ---------------------------------------------------------------------------
def stagewise_bellman_rules(coords: "TrajectoryCoordinates") -> List[ModelIdentity]:
    """The regression and value rules of every stage, from the last back to the root:
    the terminal regression ``Q_T := E[R | H_a(T)]`` and the last stage's value
    ``V_T := E[R · ρ_T | H_s(T)]``; then, for every earlier stage ``t``, the
    intermediate regression ``Q_t := E[V_{t+1} | H_a(t)]`` and the sequential value
    ``V_t := E[ρ_t · V_{t+1} | H_s(t)]`` -- and, for a stage with at least TWO later
    stages (``t ≤ T − 2``), the same value in its importance-weighted spelling
    ``V_t = E[R · ρ_t ⋯ ρ_T | H_s(t)]`` (equal to the sequential one by the tower
    property and the rules at the later stages). The derivation presents a value whose
    later stages it averages over in ONE step in that flat spelling (e.g. the root
    ``E[R ρ_0 ρ_1 ρ_2 | S_0]`` at three stages); one stage before the last it presents
    the sequential one, and the importance-weighted rule there is not generated.
    Every rule is generated from the coordinate record; none reads a name."""
    T = coords.horizon - 1
    out: List[ModelIdentity] = [terminal_regression_alias(coords), stage_value_alias(coords, T)]
    for t in reversed(range(T)):
        out.append(intermediate_regression_alias(coords, t))
        out.append(sequential_value_alias(coords, t))
        if t <= T - 2:
            out.append(stage_value_alias(coords, t))
    return out


def stagewise_bundle(coords: "TrajectoryCoordinates", pi_e) -> List[ModelIdentity]:
    """The full-history refold rules for every stage, in order: π^b_t and ρ_t for
    every stage; then the regressions and values of
    :func:`stagewise_bellman_rules` -- the terminal regression and the last stage's
    value, and, for every earlier stage from the last back to the root, the
    intermediate regression ``Q_t := E[V_{t+1} | H_a(t)]`` and the sequential value
    ``V_t := E[ρ_t · V_{t+1} | H_s(t)]``, with the value's importance-weighted
    spelling where the stage has two or more later stages. The centring is
    :func:`stagewise_textbook_form`. One stage: ``[π^b_0, ρ, Q, U]``. No rule here carries a Markov statement: every regression and value
    reads the whole history (Kallus and Uehara's M1)."""
    out: List[ModelIdentity] = [stage_pi_b_alias(coords, t) for t in range(coords.horizon)]
    out.append(stage_rho_collapse(coords, pi_e))
    out += stagewise_bellman_rules(coords)
    return out


def stagewise_textbook_form(coords: "TrajectoryCoordinates") -> Sequence[ModelIdentity]:
    return [psi_centring(coords)]
