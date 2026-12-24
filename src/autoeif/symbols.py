"""Canonical SymPy symbols and the RV registry.

The whole pipeline assumes:
- ONE undefined function ``JOINT_DENSITY = Function('f')`` representing
  the joint density over the registered random variables.
- A side registry ``_PERTURBED_ATOMS`` mapping each SymPy ``Function``
  that participates in the Gateaux perturbation to its
  ``δ-piece minus self-piece`` rule. ``JOINT_DENSITY`` is one entry;
  per-RV marginal densities (``MARGINAL_DENSITY[rv]``) are added on RV
  registration so ``Density(rv)`` estimands can be expressed.
- ONE perturbation scalar ``PERTURB_T = Symbol('t')``.
- An insertion-ordered registry mapping each RV name to its
  observation symbol (``Y -> Y_star``).
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable

import sympy as sp

if TYPE_CHECKING:  # pragma: no cover - `dsl` imports this module
    from .dsl import Nuisance

JOINT_DENSITY = sp.Function("f")
PERTURB_T = sp.Symbol("t", real=True)


# ---------------------------------------------------------------------------
# Output atom: structured Expectation E[g | cond]
# ---------------------------------------------------------------------------
# This is an *output* node — emitted by the expectation recogniser
# (autoeif.identities.expectation_recognition) on every Integral that factors as
# ``g · density_atom``. The recogniser converts ``∫ g · f(*RVs) d(integrate_out)``
# directly into ``Expectation(g, *cond_rvs)`` (with the surrounding
# marginal density attached as a separate factor when ``cond_rvs`` is
# non-empty), eliminating the need for hand-rolled ``expectation_equals``
# identities for every leftover integral. ``Expectation`` does NOT
# participate in Gâteaux perturbation; it never appears inside an
# Estimand's lowered form.
class Held(sp.Function):
    """A coordinate an :class:`Expectation` holds as a PARAMETER.

    Three things an expectation atom can do with a coordinate::

        Expectation(g, C)            integrate C out?  no -- condition on it
        Expectation(g, Eq(C, c))     ... at a fixed level
        Expectation(g, Held(M))      neither: M is a free parameter of the atom

    ``Held(M)`` says the averaging is under the conditional law given the
    *other* arguments only, while the integrand is evaluated at the outer
    value of ``M``. That is not the same object as conditioning on ``M``::

        E[g(V, m) | C = c]    averages V under  P(V | C = c),     m a parameter
        E[g(V, M) | C = c, M] averages V under  P(V | C = c, M)

    and the two differ whenever ``V`` and ``M`` are dependent given ``C``. The
    first is what a cross-world functional is made of -- a mediation or
    transport parameter integrates an outcome regression evaluated at one
    world's mediator against another world's law -- and without this atom
    it has no spelling, so the recogniser would have to leave those integrals
    unfolded. Read ``Held`` as the vertical bar of ``g(v, m)|_{m}``, not as a
    conditioning event.
    """

    nargs = (1, 2)

    @classmethod
    def eval(cls, *args):
        return None

    @property
    def alias(self):
        """The symbol the body uses for the held value."""
        return self.args[0]

    @property
    def coordinate(self):
        """The enclosing-scope coordinate whose value is held.

        ``Held(M)`` holds coordinate ``M`` under its own name. ``Held(t, T)``
        holds the enclosing scope's ``T`` under the name ``t`` -- which is what
        lets the atom integrate a fresh copy of ``T`` at the same time: a risk
        set ``E[X e^{bX} 1{T >= t}]|_{t = T}`` integrates the copy and holds the
        observation's time, and the two must not share a symbol.
        """
        return self.args[1] if len(self.args) == 2 else self.args[0]

    def _latex(self, printer, exp=None):
        if len(self.args) == 2 and self.args[0] != self.args[1]:
            return f"{printer.doprint(self.args[0])} = {printer.doprint(self.args[1])}"
        return printer.doprint(self.args[0])


def condition_args(atom) -> tuple:
    """The genuine conditioning arguments of an Expectation atom."""
    return tuple(a for a in atom.args[1:] if not isinstance(a, Held))


def held_args(atom) -> tuple:
    """The symbols the atom holds as parameters (aliases), unwrapped."""
    return tuple(a.alias for a in atom.args[1:] if isinstance(a, Held))


def held_pairs(atom) -> tuple:
    """``(alias, coordinate)`` for every held parameter of the atom."""
    return tuple((a.alias, a.coordinate) for a in atom.args[1:] if isinstance(a, Held))


class Expectation(sp.Function):
    """Symbolic ``E[g | cond_rvs]`` node.

    First argument is the integrand ``g`` (a SymPy expression in
    registered RV symbols). Remaining arguments, if any, are the
    conditioning RV symbols, or :class:`Held` wrappers naming coordinates
    the atom carries as parameters rather than integrating or conditioning
    on (see :class:`Held`).

    The class never auto-evaluates; it is purely a structured handle
    for downstream consumers (LaTeX, Python code generation, the identity
    machinery).
    """

    @classmethod
    def eval(cls, *args):
        # Never auto-evaluate — Expectation is a notational atom, not a
        # function with a closed form (the user/identity machinery
        # supplies meaning).
        return None

    def _latex(self, printer, exp=None):
        g = printer.doprint(self.args[0])
        conds = condition_args(self)
        held = held_args(self)
        if not conds:
            base = rf"\mathbb{{E}}\!\left[{g}\right]"
        else:
            # Conditioning args may be plain RV symbols (`X`) or
            # `sp.Eq(X, x_const)` for constant-position conditioning.
            # Render each appropriately.
            parts = []
            for a in conds:
                if isinstance(a, sp.Eq):
                    parts.append(
                        f"{printer.doprint(a.lhs)} = {printer.doprint(a.rhs)}"
                    )
                else:
                    parts.append(printer.doprint(a))
            cond = ",\\,".join(parts)
            base = rf"\mathbb{{E}}\!\left[{g} \;\middle|\; {cond}\right]"
        if held:
            # The held coordinates are parameters of the atom, so they are
            # written where a parameter goes -- outside the bracket -- and not
            # inside it where a reader would take them for conditioning.
            names = ",\\,".join(printer.doprint(h) for h in held)
            base = rf"{base}\bigg|_{{{names}}}"
        if exp is not None:
            return rf"\left({base}\right)^{{{exp}}}"
        return base


# ---------------------------------------------------------------------------
# Symmetric-function registry
# ---------------------------------------------------------------------------
# Used by ``autoeif.tangent.SymmetricLocationTangent`` to recognise that
# a user-declared nuisance density ``η`` satisfies ``η(-z) = η(z)``. Functions
# created via ``SymmetricFunction("name")`` are added here; the tangent space
# consults this registry when validating that a score follows the textbook
# location-score adaptivity pattern.
_SYMMETRIC_FUNCTIONS: "set[sp.Function]" = set()


def SymmetricFunction(name: str) -> sp.Function:
    """Factory: create a SymPy ``UndefinedFunction`` and mark it symmetric.

    The returned class behaves exactly like ``sp.Function(name)`` for
    construction, differentiation, and substitution; the marker is consulted
    only by ``SymmetricLocationTangent`` and the symmetry-aware refolders.

    Examples
    --------
    >>> from autoeif.symbols import SymmetricFunction, is_symmetric_function
    >>> eta = SymmetricFunction("eta")
    >>> is_symmetric_function(eta)
    True
    """
    cls = sp.Function(name)
    _SYMMETRIC_FUNCTIONS.add(cls)
    return cls


def is_symmetric_function(func_or_call) -> bool:
    """Return True if ``func_or_call`` was created via :func:`SymmetricFunction`.

    Accepts either the class (e.g. ``eta``) or an instance / call expression
    (e.g. ``eta(x - theta)``).
    """
    if isinstance(func_or_call, type):
        return func_or_call in _SYMMETRIC_FUNCTIONS
    if isinstance(func_or_call, sp.Function):
        return type(func_or_call) in _SYMMETRIC_FUNCTIONS
    return False

# ---------------------------------------------------------------------------
# Perturbed-atom registry
# ---------------------------------------------------------------------------
# Each entry maps a SymPy ``Function`` (e.g. ``JOINT_DENSITY``,
# ``MARGINAL_DENSITY[Y]``) to a callable that takes the function's
# call-site args and returns the Gateaux derivative
# ``∂_t atom_t(args)|_{t=0} = δ-piece(args) − atom(args)``.
_PERTURBED_ATOMS: "dict[sp.Function, Callable[..., sp.Expr]]" = {}


def register_perturbed_atom(func: sp.Function, rule: Callable[..., sp.Expr]) -> None:
    """Register a Gateaux rule for a SymPy ``Function`` atom.

    ``rule(*args) -> sp.Expr`` must return the ``δ-piece − self-piece``
    expression for that atom evaluated at ``args``.

    Two distinct ``sp.Function`` instances with the same printed name
    are accepted only if they are referentially identical (re-registering
    the same callable is a no-op). Otherwise the call raises
    ``ValueError`` to prevent silent rule shadowing — e.g. a user-defined
    ``ScalarNuisance("f_Y", …)`` colliding with the per-RV marginal
    density ``MARGINAL_DENSITY[Y]`` would corrupt every estimand
    referencing either.
    """
    if func in _PERTURBED_ATOMS and _PERTURBED_ATOMS[func] is rule:
        return  # idempotent re-registration
    for existing_func in _PERTURBED_ATOMS:
        # `is`, and NOT `same_head` here -- this is the one
        # place in the codebase where identity is the right test.
        #
        # The guard exists to catch a DIFFERENT function that happens to share
        # a printed name, so that one rule cannot silently shadow another.
        # Two such functions are `==` (same name, same assumptions), so
        # `same_head` would skip exactly the collision this is here to find;
        # `tests/test_perturbed_atoms.py::test_perturbed_atom_name_collision_raises`
        # manufactures one with `type(f)("f_Y")` and checks that the collision is refused.
        #
        # The cache-eviction hazard that motivates `same_head` elsewhere is
        # already handled above: dict membership and lookup are by `==`/hash,
        # which survive an eviction, so a re-created identical
        # function with the same rule returns early and never reaches here.
        if existing_func is func:
            continue
        if getattr(existing_func, "__name__", None) == getattr(func, "__name__", None):
            raise ValueError(
                f"perturbed-atom name collision: a different Function with "
                f"name {func.__name__!r} is already registered."
            )
    _PERTURBED_ATOMS[func] = rule
    # An expression differentiated before this registration may have been
    # cached as fixed (zero). Rule replacement also changes cached derivatives
    # and their obligations. The initial joint registration happens before
    # cache-control functions are defined, when no derivative cache exists.
    if "_clear_pipeline_caches" in globals():
        _clear_pipeline_caches()


def perturbed_atoms() -> "dict[sp.Function, Callable[..., sp.Expr]]":
    """Read-only handle to the registry (engine.py consults this)."""
    return _PERTURBED_ATOMS


def _joint_delta_minus_self(*args: sp.Expr) -> sp.Expr:
    """The joint-density rule: ``∂_t f_t(args) = δ_prod(args) − f(args)``."""
    rvs = all_rvs()
    if len(args) != len(rvs):
        raise AssertionError(
            f"JOINT_DENSITY arity {len(args)} != registered RVs {len(rvs)}; "
            f"got args={args}, rvs={rvs}"
        )
    return sp.Mul(*[sp.DiracDelta(a - get_star(v)) for a, v in zip(args, rvs)]) - JOINT_DENSITY(*args)


register_perturbed_atom(JOINT_DENSITY, _joint_delta_minus_self)


# Per-RV marginal density ``f_{rv}(z)`` — populated lazily on RV registration
# so each RV gets a unique SymPy ``Function``. Look-up is by RV symbol.
MARGINAL_DENSITY: "dict[sp.Symbol, sp.Function]" = {}


def _marginal_density_rule_for(rv_symbol: sp.Symbol) -> Callable[..., sp.Expr]:
    def rule(z_arg: sp.Expr) -> sp.Expr:
        return sp.DiracDelta(z_arg - get_star(rv_symbol)) - MARGINAL_DENSITY[rv_symbol](z_arg)
    return rule


def _evaluate_at_stars(expr: sp.Expr) -> sp.Expr:
    """Substitute every registered RV symbol with its star counterpart.

    Used by ScalarNuisance / ConditionalExpectation rules to express the
    point-mass evaluation ``g(O*)`` of a SymPy expression ``g`` written in
    RV symbols.
    """
    subs = {meta.symbol: meta.star for meta in _REGISTRY.values()}
    return expr.xreplace(subs)


def register_scalar_nuisance(name: str, g_expr: sp.Expr) -> sp.Function:
    """Register a 0-arg perturbed atom representing ``E_P[g(O)]``.

    Gateaux rule: ``∂_t E_t[g] = g(O*) − E_P[g]``.

    Parameters
    ----------
    name : str
        Printed name of the SymPy ``Function`` (e.g. ``"EY"`` for ``E[Y]``).
        Must not collide with any existing perturbed atom.
    g_expr : sp.Expr
        The SymPy expression ``g(O)`` written in registered RV symbols
        (e.g. ``Y.symbol()``).

    Returns
    -------
    sp.Function
        The registered atom. Call it as ``ScalarNuisance()`` (no args)
        wherever the scalar ``E[g]`` should appear in an estimand.
    """
    EG = sp.Function(name)
    g_at_stars = _evaluate_at_stars(g_expr)

    def rule() -> sp.Expr:
        return g_at_stars - EG()

    register_perturbed_atom(EG, rule)
    return EG


def register_conditional_expectation(
    name: str, g_expr: sp.Expr, cond_rvs: tuple
) -> sp.Function:
    """Register a perturbed atom representing ``E_P[g(O) | cond_rvs]``.

    Gateaux rule (the quotient rule applied to ``E[g | cond](z) =
    ∫ g p(o, z) do / p(z)`` along the point-mass contamination
    ``P_t = (1 − t) P + t δ_{O*}``):

        ∂_t E_t[g | cond](z) =
            δ_match(z, cond*) / p(z) · ( g(O*) − E[g | cond](z) )

    where ``δ_match`` is a product of DiracDelta (continuous cond RVs)
    and KroneckerDelta (discrete) and ``p(z) = f_{cond_rvs}(z)`` is the
    joint marginal density of the conditioning variables, expressed
    in terms of MARGINAL_DENSITY when ``len(cond_rvs) == 1``.

    Parameters
    ----------
    name : str
        Printed name (e.g. ``"mu1"`` for ``E[Y | A=1, X]``).
    g_expr : sp.Expr
        ``g(O)`` in RV symbols.
    cond_rvs : tuple of RV
        Conditioning random variables. The atom is called as
        ``CondExp(z1, z2, ...)`` where the z_i match cond_rvs in order.
    """
    if not cond_rvs:
        raise ValueError("cond_rvs must be non-empty; use register_scalar_nuisance for E[g]")
    if len(cond_rvs) > 1:
        raise NotImplementedError(
            "register_conditional_expectation supports a single "
            "conditioning RV."
        )
    cond_rv = cond_rvs[0]
    cond_sym = cond_rv.symbol()
    cond_star = get_star(cond_sym)
    cond_continuous = is_continuous(cond_sym)

    CE = sp.Function(name)
    g_at_stars = _evaluate_at_stars(g_expr)
    p_cond = MARGINAL_DENSITY[cond_sym]

    def rule(z_arg: sp.Expr) -> sp.Expr:
        delta_match = (
            sp.DiracDelta(z_arg - cond_star) if cond_continuous
            else sp.KroneckerDelta(z_arg, cond_star)
        )
        return delta_match / p_cond(z_arg) * (g_at_stars - CE(z_arg))

    register_perturbed_atom(CE, rule)
    return CE


def register_counting_process(
    time_rv: sp.Symbol, cens_rv: sp.Symbol
) -> tuple[sp.Function, sp.Function]:
    """Register the counting-process atoms ``dN(s)`` and ``Y(s)`` for a
    survival triplet ``(T, Δ, Z)``.

    Returns ``(dN, Y)`` — two SymPy ``Function`` instances whose Gâteaux
    rules are wired into the perturbed-atom registry:

    - ``dN_T(s)``: counting-process increment at time ``s``. Its
      perturbation rule is ``δ(s − T*)·Δ* − dN(s)``, encoding that a
      point-mass observation ``(T*, Δ*, …)`` contributes a δ-jump at the
      observed event time scaled by the censoring indicator.
    - ``Y_T(s)``: at-risk indicator ``1{T ≥ s}``. Perturbation rule
      ``Heaviside(T* − s, 1) − Y(s)`` — the point-mass contribution is the
      closed step ``1{T* ≥ s}`` at the observed event time (value 1 at
      ``s = T*``, matching the at-risk indicator's definition).

    These atoms are the SymPy-level surface that ``CountingProcessRV``
    lowers to. They give the Doob-Meyer ``measure_decomposition``
    identity a place to bite without forcing the engine to track
    counting-process measures natively.
    """
    if not isinstance(time_rv, sp.Symbol) or not isinstance(cens_rv, sp.Symbol):
        raise TypeError(
            f"register_counting_process expects sp.Symbol args; got "
            f"{type(time_rv).__name__}, {type(cens_rv).__name__}"
        )
    Ts = get_star(time_rv)
    Ds = get_star(cens_rv)

    dN = sp.Function(f"dN_{time_rv.name}")
    Y = sp.Function(f"Y_{time_rv.name}")

    def dN_rule(s_arg: sp.Expr) -> sp.Expr:
        return sp.DiracDelta(s_arg - Ts) * Ds - dN(s_arg)

    def Y_rule(s_arg: sp.Expr) -> sp.Expr:
        return sp.Heaviside(Ts - s_arg, 1) - Y(s_arg)   # 1{T* >= s}: closed

    register_perturbed_atom(dN, dN_rule)
    register_perturbed_atom(Y, Y_rule)
    return dN, Y


@dataclass(frozen=True)
class RVMeta:
    symbol: sp.Symbol
    star: sp.Symbol
    continuous: bool


_REGISTRY: "OrderedDict[str, RVMeta]" = OrderedDict()


# ---------------------------------------------------------------------------
# Nuisance atom registry
# ---------------------------------------------------------------------------
# Maps the unique ``sp.Function`` placeholder of a registered ``Nuisance`` to
# the Nuisance instance itself, so the compiler can unfold every call site of
# that placeholder to the lowered form of ``nuisance.expr`` before the
# Gateaux engine runs. Also tracks ``name -> Nuisance`` to detect a second
# Nuisance reusing an existing name with a *different* ``expr`` (a likely
# user bug — silently shadowing would give different EIF output for the same
# call site depending on which Nuisance was constructed last).
_NUISANCE_ATOMS: "dict[type, Nuisance]" = {}
_NUISANCES_BY_NAME: "dict[str, Nuisance]" = {}


def register_nuisance_atom(nuisance) -> type:
    """Register a Nuisance and return (or reuse) its SymPy ``Function`` class.

    Two Nuisance instances built with the same ``name`` AND the same ``expr``
    share the same atom class (so ``mu1.atom() == mu1_again.atom()`` even
    when constructed twice). A second Nuisance reusing an existing name with
    a *different* ``expr`` raises ``ValueError`` to surface the collision.

    A name already declared :class:`~autoeif.dsl.Fixed` is refused with
    :class:`~autoeif.provenance.FixedObjectError` -- the mirror of
    ``register_fixed_atom`` refusing a registered Nuisance's name. One name, one
    object: a head cannot be both a known external object (derivative zero) and a
    functional of ``P``, and since provenance consults the fixed registry first, a
    Nuisance under a fixed name would silently be recorded as fixed.
    """
    name = nuisance.name
    from .provenance import FixedObjectError, fixed_atoms

    if any(meta.name == name for meta in fixed_atoms().values()):
        raise FixedObjectError(
            f"{name!r} is declared Fixed (a known external object), so it cannot "
            f"also be registered as a Nuisance, whose definition is a functional of "
            f"P; one name, one object.")
    existing = _NUISANCES_BY_NAME.get(name)
    if existing is not None:
        if existing.expr == nuisance.expr and \
                tuple(getattr(existing, "params", ())) == tuple(getattr(nuisance, "params", ())):
            return existing._atom_func
        raise ValueError(
            f"Nuisance name {name!r} already registered with a different "
            f"expr; choose a different name or reuse the existing Nuisance."
        )
    func_cls = sp.Function(name)
    _NUISANCES_BY_NAME[name] = nuisance
    _NUISANCE_ATOMS[func_cls] = nuisance
    return func_cls


def all_nuisance_atoms() -> "dict[type, Nuisance]":
    """Read-only handle to the nuisance-atom registry (compiler consults this)."""
    return _NUISANCE_ATOMS


def reset_registry() -> None:
    _REGISTRY.clear()
    _NUISANCE_ATOMS.clear()
    _NUISANCES_BY_NAME.clear()
    # Declared exogenous objects belong to the problem being posed, not to the
    # process; a `Fixed("p_0")` left standing would keep a later derivation's
    # same-named head from being differentiated. See `autoeif.provenance`.
    try:
        from .provenance import clear_fixed_atoms

        clear_fixed_atoms()
    except ImportError:  # pragma: no cover - import order only
        pass
    # Drop user-registered symmetric functions; sympy caches function classes
    # by name, so a registration on "eta" persists across tests until the
    # name is re-bound by a fresh `SymmetricFunction(name)` call.
    _SYMMETRIC_FUNCTIONS.clear()
    # Drop the per-RV marginal-density entries from the perturbed-atom
    # registry alongside their MARGINAL_DENSITY[sym] handles. The
    # JOINT_DENSITY rule stays put.
    for sym in list(MARGINAL_DENSITY.keys()):
        _PERTURBED_ATOMS.pop(MARGINAL_DENSITY[sym], None)
    MARGINAL_DENSITY.clear()
    # Drop user-registered ScalarNuisance / ConditionalExpectation atoms,
    # which were keyed off prior RV stars and would otherwise produce
    # cross-test contamination via stale star symbols.
    for func in list(_PERTURBED_ATOMS.keys()):
        # `same_head`, not `is`: with `is`, a cache eviction makes this test
        # false for JOINT_DENSITY itself, and the reset then DELETES the joint
        # density's Gateaux rule that this branch exists to preserve.
        if same_head(func, JOINT_DENSITY):
            continue
        del _PERTURBED_ATOMS[func]
    # The engine and sifter both memoise on expression identity. If we
    # reset the RV registry without clearing those caches, a subsequent
    # derivation can pick up a stale result whose star-symbols come from
    # the previous registry (e.g. ``R_star`` instead of ``X_star``).
    _clear_pipeline_caches()


def _clear_pipeline_caches() -> None:
    """Clear engine + sifter memoisation. Best-effort across import order."""
    try:  # avoid a circular import at module-load time
        from ._pipeline.engine import gateaux_diff
        from ._pipeline.sifter import sift

        # The ignores below: the hook is attached to the function object at
        # import time in _pipeline/{engine,sifter}.py and is invisible to
        # the checker there too.
        gateaux_diff.cache_clear()  # type: ignore[attr-defined]
        sift.cache_clear()  # type: ignore[attr-defined]
        # The obligation memo has exactly the lifetime of the memoised
        # derivatives it describes: clearing the derivative cache means the next
        # derivation recomputes and re-records, so the two must be dropped
        # together or a cached derivative could come back with its conditions
        # silently missing. Losing a caveat is worse than losing a result.
        # gateaux_diff.cache_clear drops the derivative cache AND both
        # obligation memos together, so they cannot disagree.
    except ImportError:
        pass


# ---------------------------------------------------------------------------
# Snapshot / restore for ``Model`` context-manager scoping.
# ---------------------------------------------------------------------------
# The contract: every module-level mutable that ``reset_registry()`` touches
# must be snapshotted by ``_snapshot_state`` and restored byte-identically by
# ``_restore_state``. After ``_restore_state(_snapshot_state())``, the package
# is observationally indistinguishable from its pre-snapshot state.
#
# State captured:
#   1. ``_REGISTRY``                — RV name → RVMeta
#   2. ``_SYMMETRIC_FUNCTIONS``     — set of SymPy Function classes flagged symmetric
#   3. ``MARGINAL_DENSITY``         — RV symbol → per-RV marginal density Function
#   4. ``_PERTURBED_ATOMS``         — Function → Gateaux rule callable
#   5. ``_NUISANCE_ATOMS`` / ``_NUISANCES_BY_NAME`` — registered Nuisance atoms.
#      ``reset_registry()`` clears both; both are part of the snapshot, so
#      a scope that resets the registry (a typed derivation run on a lifted DSL
#      problem) does not leave the enclosing problem's nuisance atoms unregistered.
#   6. ``provenance.fixed_atoms()`` / ``provenance.fixed_laws()`` — declared fixed
#      (known) atoms and fixed finite laws.
#
# The engine + sifter expression caches (``gateaux_diff``, ``sift``) are
# *cleared* on entry/exit rather than snapshotted: their entries are keyed by
# expression identity, and once a registry is restored the prior cache values
# would still be valid — but to keep the contract simple ("byte-identical")
# they are cleared on restore. This matches what
# ``reset_registry()`` already does on test boundaries.
#
# The sympy ``Function`` class cache (interning by name) is intentionally NOT
# snapshotted: ``sp.Function("Y")`` is referentially identical across calls,
# so re-creating ``MARGINAL_DENSITY[Y]`` after restore returns the same class
# the snapshot captured. This is the same reason ``reset_registry()`` doesn't
# touch it.
def _snapshot_state() -> dict:
    """Capture all autoeif module-level mutable state for context restoration."""
    return {
        "registry": OrderedDict(_REGISTRY),
        "symmetric_functions": set(_SYMMETRIC_FUNCTIONS),
        "marginal_density": dict(MARGINAL_DENSITY),
        "perturbed_atoms": dict(_PERTURBED_ATOMS),
        "fixed_atoms": _fixed_atoms_snapshot(),
        "fixed_laws": _fixed_laws_snapshot(),
        "nuisance_atoms": dict(_NUISANCE_ATOMS),
        "nuisances_by_name": dict(_NUISANCES_BY_NAME),
    }


def _fixed_atoms_snapshot() -> dict:
    from .provenance import fixed_atoms

    return dict(fixed_atoms())


def _fixed_laws_snapshot() -> dict:
    from .provenance import fixed_laws

    return dict(fixed_laws())


def _restore_state(snap: dict) -> None:
    """Restore module-level mutable state from a previous snapshot.

    Mirrors every mutable that :func:`reset_registry` touches. Also clears
    the engine + sifter expression caches so that any derivations inside the
    snapshotted scope do not leak memoised entries to the restored scope.
    """
    _REGISTRY.clear()
    _REGISTRY.update(snap["registry"])
    _SYMMETRIC_FUNCTIONS.clear()
    _SYMMETRIC_FUNCTIONS.update(snap["symmetric_functions"])
    MARGINAL_DENSITY.clear()
    MARGINAL_DENSITY.update(snap["marginal_density"])
    _PERTURBED_ATOMS.clear()
    _PERTURBED_ATOMS.update(snap["perturbed_atoms"])
    _NUISANCE_ATOMS.clear()
    _NUISANCE_ATOMS.update(snap.get("nuisance_atoms", {}))
    _NUISANCES_BY_NAME.clear()
    _NUISANCES_BY_NAME.update(snap.get("nuisances_by_name", {}))
    from .provenance import fixed_atoms

    fixed_atoms().clear()
    fixed_atoms().update(snap.get("fixed_atoms", {}))
    from .provenance import fixed_laws

    fixed_laws().clear()
    fixed_laws().update(snap.get("fixed_laws", {}))
    _clear_pipeline_caches()



def same_head(a: object, b: object) -> bool:
    """Do two SymPy function heads denote the same function?

    Use this instead of `is` for anything built with `sp.Function(name)`.

    SymPy interns `UndefinedFunction` classes in a cache of bounded size. When
    that cache evicts -- which ordinary load does; nothing has to call
    `clear_cache()` -- a later `sp.Function("f")` returns a NEW class object.
    It is `==` to the old one and hashes the same, but it is not `is` it. Any
    `node.func is captured_class` check then silently goes false, the rewrite
    guarded by it never fires, and the caller sees an unreduced expression
    rather than an error.

    `==` is correct rather than merely convenient:

    * it survives eviction, where `is` does not;
    * it keeps distinct heads distinct -- `Function("g")` and
      `Function("g", real=True)` compare unequal, so assumptions still
      separate two functions that share a name;
    * comparing `__name__` would NOT do that, and would merge them.

    Class-keyed dictionaries (`_PERTURBED_ATOMS`, keyed by the function class)
    are unaffected: `hash` agrees with `==` across an eviction, so lookups keep
    working. Only explicit `is` comparisons are affected.
    """
    return a == b

def register_rv(name: str, continuous: bool) -> sp.Symbol:
    if name.endswith("_star"):
        raise ValueError(
            f"RV name {name!r} ends in '_star', which is reserved for point-mass observation symbols."
        )
    if name in _REGISTRY:
        return _REGISTRY[name].symbol
    sym = sp.Symbol(name, real=True)
    star = sp.Symbol(f"{name}_star", real=True)
    _REGISTRY[name] = RVMeta(symbol=sym, star=star, continuous=continuous)
    # Create a unique SymPy Function for f_{name} and register its
    # Gateaux rule. Used by the ``Density(rv)`` DSL atom.
    marg = sp.Function(f"f_{name}")
    MARGINAL_DENSITY[sym] = marg
    register_perturbed_atom(marg, _marginal_density_rule_for(sym))
    return sym


def get_star(sym: sp.Symbol) -> sp.Symbol:
    return _REGISTRY[sym.name].star


def is_continuous(sym: sp.Symbol) -> bool:
    return _REGISTRY[sym.name].continuous


def all_rvs() -> tuple[sp.Symbol, ...]:
    return tuple(meta.symbol for meta in _REGISTRY.values())


def all_stars() -> tuple[sp.Symbol, ...]:
    return tuple(meta.star for meta in _REGISTRY.values())
