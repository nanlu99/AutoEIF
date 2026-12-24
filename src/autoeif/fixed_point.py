"""The discounted policy value, derived through an affine fixed point.

The functional
--------------
Kallus and Uehara, *Efficiently breaking the curse of horizon in off-policy
evaluation with double reinforcement learning*, Operations Research 70(6),
3282-3302 (2022; arXiv:1909.05850v6), p. 5: for a FIXED, KNOWN evaluation policy
``π_e``, a FIXED, KNOWN initial law ``ν0 = p^{(0)}_{π_e}`` and a discount
``γ ∈ [0, 1)``,

    ρ(P) = c · ∫ ν0(s) ∫ π_e(a | s) q_P(s, a) dμ_A(a) dν(s),        c = 1 − γ,

where ``q_P`` is the unique bounded solution of the Bellman equation

    q(s, a) = T_P(q)(s, a) = E_P[U + γ v(S') | S = s, A = a],
    v(s)    = ∫ π_e(a | s) q(s, a) dμ_A(a),

``U`` the per-step reward (a function of the transition ``(S, A, R, S')``,
normally ``R``) and the conditional law the one of the declared transition given
its parents ``(S, A)`` (Definition 3: ``p(r | s, a)`` and ``p(s' | s, a)``).
Nothing in ``ρ`` is a finite composition of integrals of the density, so the
ordinary lower/differentiate/sift pipeline cannot reach it on its own. This module
supplies the two operator rules it lacks and otherwise reuses that pipeline:

1. **Premises** (:func:`_premises`): ``γ`` an exact rational in ``[0, 1)`` or a
   symbol DECLARED in ``[0, 1)``; ``γ = 1`` (average reward, the Poisson equation)
   and anything outside ``[0, 1)`` are refused with the reason. ``π_e`` and ``ν0``
   must be declared :class:`~autoeif.dsl.Fixed`: an initial law or a policy that
   moves with ``P`` has its own influence term (Remark 4: ``(1 − γ)(v(s_0) − E v)``
   when ``s_0`` is sampled with the data), a different design, and is refused --
   never silently treated as known. The reward must not move with ``P``.
2. **Lowering** of the Bellman operator ``T_P(q)`` by the ordinary compiler, with
   the policy average ``v`` HELD (:func:`autoeif.provenance.holding`).
3. **Implicit-function rule for an affine fixed point**: ``q_P = T_P(q_P)``,
   ``T_P(q) = b_P + γ K_P q`` with ``K_P`` a Markov operator and ``0 ≤ γ < 1``, so
   ``I − γ K_P`` is invertible on bounded functions (Neumann series) and

       D_P q = (I − γ K_P)^{-1} [D_P T_P(q)]_{q = q_P held}.

   The bracket is computed by the ordinary Gâteaux engine on the lowered ``T_P``.
4. **Adjoint rule** (Lemma 1, Eq. (11), p. 32 -- with ``ν0``; the p. 23 display
   with ``p^{(0)}_{π_b}`` is a typo):

       ⟨c ν0 ⊗ π_e, (I − γ K)^{-1} h⟩ = (c/(1 − γ)) ⟨d_e, h⟩,
       d_e = (1 − γ) Σ_k γ^k (K*)^k (ν0 ⊗ π_e),

   the normalised discounted state-action occupancy (p. 5). So
   ``D_P ρ = (c/(1−γ)) ∫∫ d_e(s, a) [D_P T_P(q)](s, a)``, which the Dirac sifter
   evaluates at the point mass: the COMPILED DERIVATIVE (representer)

       (c/(1−γ)) d_e(S, A)/f_{S,A}(S, A) · (U + γ v(S') − E_P[U + γ v(S') | S, A]).

   The observed reward ``U`` is in it; no initial state appears (``ν0`` is known).
   At ``γ = 0`` the resolvent is the identity and ``d_e = ν0 ⊗ π_e`` exactly.
5. **Definitional rewriting only** (:func:`_rewrite`): the fixed point's defining
   relation ``E_P[U + γ v(S') | S, A] = q(S, A)``, applied only after the compiled
   derivative is checked to equal the weighted Bellman residual, so the term it
   replaces is exactly that conditional expectation; the occupancy factorisation ``d_e = d_S ⊗ π_e`` (``ν0 ⊗
   π_e`` and every ``K*``-image have that form); ``w = d_S/f_S``; ``η = π_e f_S /
   f_{S,A}``. The result is Theorem 3's printed ``w(S) η(S, A)(R + γ v(S') −
   q(S, A))`` -- centred by construction, with no ``−ψ``.

Every name the rewriting introduces is recorded with its definition in a
:class:`FixedPointBinding` table, carried on the result like the density
bindings, so a consumer (the typed pipeline, a Lean route) admits a name only
after checking what it denotes against what the estimand declared.

What is not claimed: that this pass proves anything. It is a symbolic compiler
step, not proved in Lean (``docs/trust-model.md``); the independent falsifier
(:mod:`autoeif.numeric_discounted`) and the Lean route check its output.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import sympy as sp

__all__ = [
    "DiscountedValueEstimand",
    "DiscountedDerivation",
    "FixedPointBinding",
    "FixedPointError",
    "ONE_MINUS_GAMMA",
    "DEFAULT_HEADS",
    "GAMMA_ONE_REFUSAL",
    "derive_discounted_value",
    "lowered_bellman",
]

#: Kallus and Uehara's normalisation ``c = 1 − γ`` (p. 5: ``c_T(γ) = (Σ γ^t)^{-1}``).
ONE_MINUS_GAMMA = "one_minus_gamma"

#: Default names of the objects the derivation introduces (Kallus and Uehara's
#: own letters, p. 6): the value fixed point, its policy average, the state-action
#: and state occupancy densities, the occupancy ratio and the action ratio.
DEFAULT_HEADS: Tuple[Tuple[str, str], ...] = (
    ("q", "q"), ("v", "v"), ("d_e", "d_e"), ("d_S", "d_S"), ("w", "w"), ("eta", "eta"))

GAMMA_ONE_REFUSAL = (
    "γ = 1 is the average-reward problem: the Bellman operator is not a contraction, "
    "the value is defined through the Poisson equation and the stationary law, and "
    "that theory is a separate scope (autoeif.average_reward_dr_ope_model); the "
    "discounted derivation is not extended to it")


class FixedPointError(ValueError):
    """The estimand is outside the class this pass derives; the reason says why."""


@dataclass(frozen=True)
class FixedPointBinding:
    """What one name introduced by the fixed-point derivation denotes.

    ``role`` is one of ``value_q``, ``value_v``, ``occupancy_sa``,
    ``occupancy_state``, ``occupancy_ratio``, ``action_ratio``; ``arguments`` the
    coordinate names it is a function of, in order; ``record`` the declared
    objects it was built from (discount, policy, initial law, reward, the three
    coordinates, normalisation, the joint-marginal head), as sorted pairs of
    strings. ``definition`` is for humans only.
    """

    name: str
    role: str
    arguments: Tuple[str, ...]
    definition: str
    record: Tuple[Tuple[str, str], ...] = ()

    def get(self, key: str) -> Optional[str]:
        return dict(self.record).get(key)

    def to_json(self) -> dict:
        return {"name": self.name, "role": self.role, "arguments": list(self.arguments),
                "definition": self.definition, "record": dict(self.record)}


def _head_of(obj):
    """The SymPy head of a ``Fixed``, a ``Nuisance``, a head or an applied call."""
    from .dsl import Fixed, Nuisance

    if isinstance(obj, Fixed):
        return obj._atom_func  # type: ignore[attr-defined]
    if isinstance(obj, Nuisance):
        return type(obj.atom())
    if isinstance(obj, sp.FunctionClass):
        return obj
    if isinstance(obj, sp.Function):
        return obj.func
    if isinstance(obj, str):
        return sp.Function(obj)
    raise FixedPointError(f"{obj!r} is not a function head")


def _refuse_generic_engine(*args):
    """The value head's Gateaux "rule": a refusal, with a reason, at every arity.

    The value head is registered for the life of the problem's registry, like an
    RV or a Nuisance (``autoeif.symbols.reset_registry`` clears it), so a later
    estimand in the same process that uses the same name (``E[q(Y)]``) reaches
    this rule. A zero-argument call is the refolder's arity probe for a scalar
    nuisance and is skipped as a ``TypeError``; every other call is refused by
    name, saying why and how to free the name."""
    from ._pipeline.engine import UnsupportedNode

    if not args:
        raise TypeError("the discounted value head is not a scalar nuisance")
    why = ("the discounted value q_P is the fixed point of a Bellman equation, not a "
           "finite composition of integrals of the density: it is differentiated by "
           "autoeif.fixed_point (implicit-function and adjoint rules), never by the "
           "generic Gateaux engine, which has no rule for it")
    if len(args) != 2:
        raise UnsupportedNode(
            f"this head is the value head q(s, a) of a DiscountedValueEstimand declared "
            f"in this registry, and is called here with {len(args)} argument(s): {why}. "
            f"To use the name for another function, call "
            f"autoeif.symbols.reset_registry() first, or give the estimand's value head "
            f"another name (heads=(('q', '<name>'),))")
    raise UnsupportedNode(why)


@dataclass(frozen=True, eq=False)
class DiscountedValueEstimand:
    """``ρ(P) = c ∫ ν0(s) ∫ π_e(a | s) q_P(s, a) dμ_A(a) dν(s)``, ``q_P = T_P(q_P)``.

    ``state``, ``action`` and ``next_state`` are the transition's coordinates
    (:class:`~autoeif.dsl.RV`; the action discrete, the next state with the
    state's reference measure); ``reward`` the per-step reward, a SymPy expression
    in the registered coordinates (normally the reward coordinate itself);
    ``policy`` (``π_e(a | s)``, called ``policy(a, s)``) and ``initial_law``
    (``ν0(s)``) are declared :class:`~autoeif.dsl.Fixed` objects; ``gamma`` an
    exact rational in ``[0, 1)`` or a symbol the caller DECLARES in ``[0, 1)``
    (``gamma_declared_in_unit_interval=True``); ``normalisation`` the constant ``c``
    (``ONE_MINUS_GAMMA``, Kallus and Uehara's, or a fixed expression such as ``1``).
    ``heads`` renames the introduced objects (pairs ``(role-key, name)``).
    """

    state: Any
    action: Any
    next_state: Any
    reward: Any
    policy: Any
    initial_law: Any
    gamma: Any
    gamma_declared_in_unit_interval: bool = False
    normalisation: Any = ONE_MINUS_GAMMA
    heads: Tuple[Tuple[str, str], ...] = DEFAULT_HEADS
    #: Kallus and Uehara's model the value is posed in: ``"M3"`` (Definition 3, the
    #: default) or ``"M3b"`` (the data's state law and behaviour policy known). The
    #: influence function is the same in both (it lies in T₃ ⊕ T₄); the declaration
    #: travels to the typed surface (the lift), where the tangent space is derived
    #: from it and the certificate is stated in it.
    model: str = "M3"
    caveats: Tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self):
        if self.model not in ("M3", "M3b"):
            raise FixedPointError(f"model {self.model!r} is not Kallus and Uehara's M3 or "
                                  f"M3b (Definition 3)")
        self.value_head()          # register (and clash-check) the value head early

    # -- names ------------------------------------------------------------
    def head_names(self) -> Dict[str, str]:
        names = dict(DEFAULT_HEADS)
        names.update(dict(self.heads))
        return names

    def value_head(self):
        """``q``'s head, registered as a perturbed atom whose rule REFUSES: it is a
        functional of ``P`` (so provenance records the law) that only this pass
        differentiates."""
        from .provenance import is_fixed_atom
        from .symbols import all_nuisance_atoms, perturbed_atoms, register_perturbed_atom

        head = sp.Function(self.head_names()["q"])
        if is_fixed_atom(head) or any(getattr(n, "__name__", None) == head.__name__
                                      for n in all_nuisance_atoms()):
            raise FixedPointError(
                f"the value head {head.__name__!r} is already declared Fixed or as a "
                f"Nuisance; the fixed point needs a name of its own")
        if perturbed_atoms().get(head) is not _refuse_generic_engine:
            register_perturbed_atom(head, _refuse_generic_engine)
        return head

    # -- the target, for provenance and the derivation key ----------------
    @property
    def expr(self) -> sp.Expr:
        """``c ∫ ν0(s) ∫ π_e(a, s) q(s, a) da ds`` with the bound coordinates as
        dummies: the TARGET functional, read by ``derive()`` for provenance."""
        S, A = self.state.symbol(), self.action.symbol()
        pe, nu0, q = _head_of(self.policy), _head_of(self.initial_law), self.value_head()
        g = sp.sympify(self.gamma)
        c = (1 - g) if self.normalisation == ONE_MINUS_GAMMA else sp.sympify(self.normalisation)
        return c * sp.Integral(nu0(S) * sp.Integral(pe(A, S) * q(S, A), (A, -sp.oo, sp.oo)),
                               (S, -sp.oo, sp.oo))


@dataclass
class DiscountedDerivation:
    """What :func:`derive_discounted_value` produced, stage by stage."""

    candidate: sp.Expr                    # after the definitional rewriting
    derivative: sp.Expr                   # the sifted derivative, before refolding
    compiled_derivative: sp.Expr          # refolded and recognised: the representer
    lowered: sp.Expr                      # T_P(q) with v held: what was differentiated
    bindings: Dict[str, FixedPointBinding]
    notes: List[str]
    weight_coefficient: sp.Expr = sp.S.One


# ---------------------------------------------------------------------------
# premises
# ---------------------------------------------------------------------------
def _gamma(est: DiscountedValueEstimand) -> sp.Expr:
    g = sp.sympify(est.gamma)
    if g.is_Number:
        if not g.is_Rational:
            raise FixedPointError(
                f"γ = {g} is not an exact rational: the discount is a declared constant and "
                f"a binary float would make every exact check approximate")
        if g == 1:
            raise FixedPointError(GAMMA_ONE_REFUSAL)
        if not (0 <= g < 1):
            raise FixedPointError(
                f"γ = {g} is outside the discounted domain [0, 1) (Kallus and Uehara p. 5: "
                f"\"a given discount factor γ ∈ [0, 1)\"): the Bellman operator is then not "
                f"a contraction and the normalised value is not defined")
        return g
    if isinstance(g, sp.Symbol):
        if not est.gamma_declared_in_unit_interval:
            raise FixedPointError(
                f"the discount {g} is symbolic but not declared in [0, 1); the implicit-"
                f"function rule needs 0 ≤ γ < 1 (I − γK invertible by the Neumann series), "
                f"so the domain must be declared, not assumed")
        return g
    raise FixedPointError(f"γ = {g} is neither an exact rational nor a declared symbol")


def _reward_expr(reward) -> sp.Expr:
    """The reward as a SymPy expression, refusing a functional of P up front."""
    from .dsl import Expectation as DSLExpectation
    from .dsl import Nuisance
    from .symbols import Expectation

    if isinstance(reward, Nuisance):
        reward = reward.atom()
    if isinstance(reward, DSLExpectation):
        raise FixedPointError(
            f"the reward must not move with P: {reward!r} is an expectation under P; the "
            f"Bellman equation's reward is a fixed function of the observation")
    try:
        U = sp.sympify(reward)
    except (sp.SympifyError, TypeError) as exc:
        raise FixedPointError(
            f"the reward must not move with P: {reward!r} is not a function of the "
            f"observation ({type(exc).__name__})") from exc
    if not isinstance(U, sp.Basic):
        raise FixedPointError(f"the reward {reward!r} is not a SymPy expression")
    if isinstance(U, Expectation) or U.has(Expectation):
        raise FixedPointError(
            f"the reward must not move with P: {U} contains an expectation under P; the "
            f"Bellman equation's reward is a fixed function of the observation")
    return U


def _fixed(obj, arity: int, role: str, why_known: str):
    from .provenance import fixed_atoms, is_fixed_atom
    from .symbols import all_nuisance_atoms, perturbed_atoms

    head = _head_of(obj)
    name = head.__name__
    if head in perturbed_atoms() or any(getattr(n, "__name__", None) == name
                                        for n in all_nuisance_atoms()):
        raise FixedPointError(
            f"the {role} {name!r} is a functional of P (a registered Nuisance or perturbed "
            f"atom): {why_known}")
    if not is_fixed_atom(head):
        raise FixedPointError(
            f"the {role} {name!r} has no declared provenance; Kallus and Uehara take it "
            f"known (p. 5), which must be declared (Fixed), not assumed")
    if fixed_atoms()[head].arity != arity:
        raise FixedPointError(f"the {role} {name!r} is declared with arity "
                              f"{fixed_atoms()[head].arity}, not {arity}")
    return head


def _premises(est: DiscountedValueEstimand):
    from .dsl import RV
    from .provenance import provenance_of
    from .symbols import all_rvs, is_continuous

    g = _gamma(est)
    for role, rv in (("state", est.state), ("action", est.action),
                     ("next state", est.next_state)):
        if not isinstance(rv, RV):
            raise FixedPointError(f"the {role} must be a registered RV, not {rv!r}")
    S, A, Sn = est.state.symbol(), est.action.symbol(), est.next_state.symbol()
    regs = set(all_rvs())
    missing = [x.name for x in (S, A, Sn) if x not in regs]
    if missing:
        raise FixedPointError(f"coordinate(s) {missing} are not registered")
    if len({S, A, Sn}) != 3:
        raise FixedPointError("the state, the action and the next state must be three "
                              "distinct coordinates")
    if is_continuous(A):
        raise FixedPointError(f"the action {A} must be discrete (Kallus and Uehara's "
                              f"density ratio η = π_e/π_b over a finite action set)")
    if is_continuous(S) != is_continuous(Sn):
        raise FixedPointError(
            f"the next state {Sn} and the state {S} must share one state space (one "
            f"reference measure): the value v is evaluated at both")
    U = _reward_expr(est.reward)
    if not (U.free_symbols <= regs):
        raise FixedPointError(f"the reward {U} mentions {sorted(map(str, U.free_symbols - regs))}"
                              f", which are not coordinates of the transition")
    # A zero-argument applied head (a Nuisance atom ``mu_r()``) has no args, so
    # ``provenance_of`` reads it as a constant; its head is what moves with P.
    from .provenance import _head_source
    moving = sorted({type(f).__name__ for f in U.atoms(sp.Function)
                     if not isinstance(f, sp.Integral)
                     and _head_source(type(f)).varies_with_P})
    if moving:
        raise FixedPointError(
            f"the reward must not move with P: {U} mentions {moving}, functional(s) of P "
            f"(a registered Nuisance or perturbed atom); the Bellman equation's reward "
            f"is a fixed function of the observation (Kallus and Uehara, p. 5)")
    prov_U = provenance_of(U)
    if prov_U.varies_with_P or prov_U.unknown_names:
        raise FixedPointError(
            f"the reward {U} is not a fixed function of the transition (it depends on "
            f"{sorted(map(str, prov_U.sources))}); the Bellman equation's reward is a "
            f"function of the observation")
    names = est.head_names()
    for f in U.atoms(sp.Function):
        if f.func.__name__ in names.values():
            raise FixedPointError(f"the reward mentions {f.func.__name__!r}, a name of the "
                                  f"fixed-point derivation")
    pe = _fixed(est.policy, 2, "evaluation policy",
                "a policy that moves with P is a different functional (its derivative "
                "carries a policy term), not the known π_e of Kallus and Uehara (p. 5)")
    nu0 = _fixed(est.initial_law, 1, "initial law",
                 "an initial law that moves with P -- estimated, or sampled with the data "
                 "as in Remark 4 (p. 17) -- has its own influence term (1 − γ)(v(s_0) − "
                 "E v) and is a different design; it is refused, never treated as "
                 "known")
    if est.normalisation == ONE_MINUS_GAMMA:
        c = 1 - g
    else:
        c = sp.sympify(est.normalisation)
        if c.atoms(sp.Function) or not (c.free_symbols <= ({g} if isinstance(g, sp.Symbol)
                                                            else set())):
            raise FixedPointError(f"the normalisation {c} must be a constant (in γ at most)")
        if c == 0:
            raise FixedPointError("the normalisation is 0: the target is identically zero")
    clash = sorted({x.name for x in regs} & set(names.values())
                   | ({pe.__name__, nu0.__name__} & set(names.values())))
    if clash:
        raise FixedPointError(f"{clash} name both a declared object and an object the "
                              f"fixed-point derivation introduces; rename one")
    return g, c, S, A, Sn, U, pe, nu0


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _stars(expr: sp.Expr) -> sp.Expr:
    from .symbols import all_rvs, get_star

    return expr.xreplace({x: get_star(x) for x in all_rvs()})


def _linear_expectations(expr: sp.Expr) -> sp.Expr:
    """Every ``Expectation(body, *cond)`` split over the summands of its body, with
    factors free of the coordinates pulled out: the normal form both sides of the
    defining-relation check are compared in. Pure linearity of the conditional
    expectation; nothing else is assumed."""
    from .symbols import Expectation, all_rvs

    rvs = set(all_rvs())

    def split(e):
        body, conds = e.args[0], e.args[1:]
        out = sp.S.Zero
        for term in sp.Add.make_args(sp.expand(body)):
            coeff = sp.Mul(*[f for f in sp.Mul.make_args(term) if not (f.free_symbols & rvs)])
            rest = sp.Mul(*[f for f in sp.Mul.make_args(term) if f.free_symbols & rvs])
            out += coeff * (Expectation(rest, *conds) if rest != 1 else 1)
        return out

    return expr.replace(lambda n: isinstance(n, Expectation), split)


def _recognise(expr: sp.Expr, nuis) -> sp.Expr:
    """The ordinary refold + expectation recognition, as ``derive()`` runs them."""
    from ._pipeline.refolder import refold
    from .identities import ModelIdentity, apply_identities
    from .identities.expectation_recognition import (
        linearity,
        recognise_expectations,
        recognise_expectations_peeling,
    )

    out = refold(expr, list(nuis or ()))
    auto = ModelIdentity.custom(fn=recognise_expectations,
                                description="auto-recognise ∫g·f as Expectation atoms")
    peel = ModelIdentity.custom(fn=recognise_expectations_peeling,
                                description="auto-recognise with product-measure peeling")
    with linearity(False):
        out = apply_identities(out, [auto])
        out = apply_identities(out, [peel])
    return out


def _joint_marginal_head(S: sp.Symbol, A: sp.Symbol):
    """The generated head of the (state, action) marginal of the perturbed joint
    density, read off THIS derivation's density-binding table."""
    from .density_binding import PARTIAL_MARGINAL, active_bindings
    from .symbols import all_rvs

    others = tuple(x.name for x in all_rvs() if x not in (S, A))
    hits = [b for b in active_bindings().values()
            if tuple(b.coordinates) == (S.name, A.name) and set(b.integrated_out) == set(others)
            and b.role == PARTIAL_MARGINAL and b.base == "f" and b.perturbed]
    if len(hits) != 1:
        raise FixedPointError(
            f"the derivation recorded {len(hits)} bindings for the ({S}, {A}) marginal of "
            f"the perturbed joint density; exactly one is required to name the weight")
    return sp.Function(hits[0].name)


def lowered_bellman(est: DiscountedValueEstimand) -> sp.Expr:
    """The Bellman operator ``T_P(q) = E_P[U + γ v(S') | S, A]`` as the compiler
    lowers it, with ``v`` held: what the derivation differentiates (and what the lift
    compares between two estimands)."""
    from . import provenance as prov
    from ._pipeline.compiler import lower
    from .dsl import E

    g, _c, _S, _A, Sn, U, _pe, _nu0 = _premises(est)
    v = sp.Function(est.head_names()["v"])
    with prov.holding({v: "the policy average of the fixed point, held"}):
        return lower(E(U + g * v(Sn), given=(est.state, est.action)))


# ---------------------------------------------------------------------------
# the derivation
# ---------------------------------------------------------------------------
def derive_discounted_value(est: DiscountedValueEstimand, nuisances=None) -> DiscountedDerivation:
    """Derive the influence function of ``est`` (see the module docstring)."""
    from . import provenance as prov
    from ._pipeline.compiler import lower
    from ._pipeline.engine import gateaux_diff
    from ._pipeline.sifter import sift
    from .dsl import E
    from .symbols import MARGINAL_DENSITY, get_star

    g, c, S, A, Sn, U, pe, nu0 = _premises(est)
    names = est.head_names()
    q = est.value_head()
    v, d_e = sp.Function(names["v"]), sp.Function(names["d_e"])
    d_S, w, eta = sp.Function(names["d_S"]), sp.Function(names["w"]), sp.Function(names["eta"])
    gamma_zero = (g == 0)
    notes: List[str] = []

    held = {v: (f"the policy average {names['v']}(s) = ∫ {pe.__name__}(a, s) "
                f"{names['q']}(s, a) dμ_A(a) of the fixed point, held at its value for "
                f"the implicit-function rule's partial derivative D_P T_P({names['q']})")}
    # 2.-3. lower T_P(q) with v held, and take its partial derivative in P.
    with prov.holding(held):
        T = lower(E(U + g * v(Sn), given=(est.state, est.action)))
        if not prov.provenance_of(T).varies_with_P:
            raise FixedPointError("the Bellman operator does not depend on P")
        h = gateaux_diff(T)
        # 4. adjoint rule: ⟨c ν0 ⊗ π_e, (I − γK)^{-1} h⟩ = (c/(1−γ)) ⟨d_e, h⟩;
        # at γ = 0 the resolvent is the identity and d_e = ν0 ⊗ π_e exactly.
        coef = sp.simplify(c / (1 - g))
        weight = nu0(S) * pe(A, S) if gamma_zero else d_e(S, A)
        pair = coef * sp.Integral(sp.Integral(weight * h, (S, -sp.oo, sp.oo)),
                                  (A, -sp.oo, sp.oo))
        derivative = sift(pair)
        compiled = _recognise(derivative, nuisances)
        # The defining relation's other side: T_P(q) at the observation, lowered and
        # recognised by the same passes.
        Ss, As = get_star(S), get_star(A)
        bellman_at_obs = _recognise(lower(E(U + g * v(Sn), given=(sp.Eq(S, Ss), sp.Eq(A, As)))),
                                    nuisances)
    fSA = _joint_marginal_head(S, A)
    fS = MARGINAL_DENSITY[S]
    W = coef * (nu0(Ss) * pe(As, Ss) if gamma_zero else d_e(Ss, As)) / fSA(Ss, As)
    Ustar, vnext = _stars(U), v(get_star(Sn))
    expected = W * (Ustar + g * vnext - bellman_at_obs)
    if sp.expand(_linear_expectations(compiled) - _linear_expectations(expected)) != 0:
        raise FixedPointError(
            "the compiled derivative is not the weighted Bellman residual "
            f"W·(U + γ v(S') − E[U + γ v(S') | S, A]): got {compiled}")

    record = (("action", A.name), ("gamma", str(g)), ("initial_law", nu0.__name__),
              ("joint_marginal", fSA.__name__), ("next_state", Sn.name),
              ("normalisation", str(c)), ("policy", pe.__name__),
              ("reward", sp.srepr(U)), ("state", S.name))
    bindings: Dict[str, FixedPointBinding] = {}

    def bind(name, role, args, definition):
        bindings[name] = FixedPointBinding(name, role, tuple(args), definition, record)

    pol = f"{pe.__name__}"
    if gamma_zero:
        # 5. at γ = 0 there is no fixed point to name: q = E[U | S, A].
        weight_new = coef * nu0(Ss) / fS(Ss) * eta(Ss, As)
        candidate = weight_new * (Ustar - bellman_at_obs)
        notes.append(
            f"[structural] γ = 0: the resolvent (I − γK)^{{-1}} is the identity, so the "
            f"occupancy is the known initial law itself, d_e = {nu0.__name__} ⊗ {pol}, and "
            f"the influence function is the known-initial-law bandit form "
            f"({nu0.__name__}(S)/f_{S}(S))·η(S, A)·(U − E[U | S, A]) (Kallus and Uehara's "
            f"Theorem 3 at γ = 0; not the unknown-initial-law form of the one-stage value)")
    else:
        candidate = coef * w(Ss) * eta(Ss, As) * (Ustar + g * vnext - q(Ss, As))
        bind(names["q"], "value_q", (S.name, A.name),
             f"{names['q']}(s, a) is the unique bounded solution of {names['q']}(s, a) = "
             f"E_P[{U} + {g}·{names['v']}({Sn}) | {S} = s, {A} = a] (Kallus and Uehara p. 6); "
             f"the Lean certificate builds {names['q']} and {names['v']} from the clipped "
             f"mean reward max(0, min(R_max, E[R | S, A])), equal to E[R | S, A] almost "
             f"everywhere under the data law of ({S}, {A}) (rclip_ae_eq), so its "
             f"{names['q']} is a version of this one")
        bind(names["v"], "value_v", (S.name,),
             f"{names['v']}(s) = ∫ {pol}(a, s) {names['q']}(s, a) dμ_A(a)")
        bind(names["d_e"], "occupancy_sa", (S.name, A.name),
             f"{names['d_e']}(s, a) is the density w.r.t. ν ⊗ μ_A of the normalised "
             f"discounted occupancy (1 − γ) Σ_k γ^k (K*)^k ({nu0.__name__} ⊗ {pol}) (p. 5)")
        bind(names["d_S"], "occupancy_state", (S.name,),
             f"{names['d_S']}(s) = ∫ {names['d_e']}(s, a) dμ_A(a), the state occupancy "
             f"p^(∞)_{{π_e,γ}}; {names['d_e']} = {names['d_S']} ⊗ {pol}")
        bind(names["w"], "occupancy_ratio", (S.name,),
             f"{names['w']}(s) = {names['d_S']}(s)/f_{S}(s) (p. 6: the γ-discounted "
             f"visitation frequency over the data's state marginal)")
        notes.append(
            f"[structural] implicit-function rule for the affine fixed point "
            f"{names['q']} = T_P({names['q']}), T_P({names['q']}) = E_P[{U} + γ "
            f"{names['v']}({Sn}) | {S}, {A}]: D_P {names['q']} = (I − γK)^(-1) D_P T_P"
            f"({names['q']}) with {names['q']} held; premises 0 ≤ γ < 1 (γ = {g}), K a "
            f"Markov operator, {pol} and {nu0.__name__} fixed")
        notes.append(
            f"[structural] adjoint rule (Kallus and Uehara, Lemma 1, Eq. (11), p. 32, with "
            f"the initial law {nu0.__name__} -- the p. 23 display with p^(0)_{{π_b}} is a "
            f"typo): ⟨c {nu0.__name__} ⊗ {pol}, (I − γK)^(-1) h⟩ = (c/(1 − γ)) "
            f"⟨{names['d_e']}, h⟩, {names['d_e']} the normalised occupancy")
        notes.append(
            f"[structural] the fixed point's defining relation E_P[{U} + γ {names['v']}"
            f"({Sn}) | {S}, {A}] = {names['q']}({S}, {A}) was applied to the compiled "
            f"derivative's centring term, after checking that term is exactly that "
            f"conditional expectation")
        notes.append(
            f"[structural] occupancy factorisation {names['d_e']}(s, a) = "
            f"{names['d_S']}(s)·{pol}(a, s): {nu0.__name__} ⊗ {pol} and every K*-image "
            f"(K*m)(s', a') = {pol}(a', s')∫ m(s, a) P(s' | s, a) have that form")
    bind(names["eta"], "action_ratio", (S.name, A.name),
         f"{names['eta']}(s, a) = {pol}(a, s)·f_{S}(s)/{fSA.__name__}(s, a) = π_e(a | s)/"
         f"π_b(a | s), π_b = {fSA.__name__}/f_{S}")
    # The renaming is definitional: check it symbolically before trusting it.
    Ss_ = sp.Dummy("s", real=True)
    As_ = sp.Dummy("a", real=True)
    defs = {eta(Ss_, As_): pe(As_, Ss_) * fS(Ss_) / fSA(Ss_, As_)}
    lhs = (nu0(Ss_) * pe(As_, Ss_) if gamma_zero else d_S(Ss_) * pe(As_, Ss_)) / fSA(Ss_, As_)
    rhs = ((nu0(Ss_) / fS(Ss_)) if gamma_zero else (d_S(Ss_) / fS(Ss_))) * eta(Ss_, As_)
    if sp.cancel(sp.together(lhs - rhs.xreplace(defs))) != 0:
        raise FixedPointError("the weight renaming is not definitional")  # pragma: no cover
    notes.append(
        f"[definition] {names['eta']}(s, a) = {pol}(a, s)·f_{S}(s)/{fSA.__name__}(s, a) "
        f"(the action ratio π_e/π_b)")
    if not gamma_zero:
        notes.append(f"[definition] {names['w']}(s) = {names['d_S']}(s)/f_{S}(s) (the "
                     f"occupancy ratio); {names['q']}, {names['v']}: the fixed point and "
                     f"its policy average")
    if coef != 1:
        notes.append(f"[structural] the normalisation c = {c} differs from Kallus and Uehara's "
                     f"1 − γ: the influence function carries the factor c/(1 − γ) = {coef}")
    notes.append(f"[fixed] the evaluation policy {pol} and the initial law "
                 f"{nu0.__name__} are fixed and known (declared Fixed; Kallus and Uehara "
                 f"p. 5); γ = {g} in [0, 1)")
    return DiscountedDerivation(candidate=candidate, derivative=derivative,
                                compiled_derivative=compiled, lowered=T,
                                bindings=bindings, notes=notes, weight_coefficient=coef)
