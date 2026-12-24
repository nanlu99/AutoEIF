"""User-facing DSL: RV, Conditioning, Prob, E, Nuisance, Estimand, ImplicitEstimand.

These are pure data containers. Lowering to integrals happens in
``autoeif._pipeline.compiler``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar, Tuple

import sympy as sp

from .symbols import get_star, register_nuisance_atom, register_rv


def _normalise_conditions(conds) -> Tuple:
    if conds is None:
        return ()
    if isinstance(conds, (tuple, list)):
        return tuple(conds)
    return (conds,)


@dataclass(frozen=True)
class RV:
    name: str
    continuous: bool = True

    def __post_init__(self):
        register_rv(self.name, self.continuous)

    def symbol(self) -> sp.Symbol:
        return sp.Symbol(self.name, real=True)

    def star(self) -> sp.Symbol:
        return get_star(self.symbol())

    def __or__(self, conds) -> "Conditioning":
        return Conditioning(target=self, conditions=_normalise_conditions(conds))


@dataclass(frozen=True)
class Conditioning:
    target: object
    conditions: Tuple


@dataclass(frozen=True)
class Expectation:
    target: object  # may be an RV, sp.Expr, Conditioning, or another Expectation
    given: Tuple = ()
    over: Tuple["RV", ...] = ()


def E(*args, given=None, over=None) -> Expectation:
    """Smart constructor accepting both ``E(Y | (R==1, Z))`` and ``E(Y, given=..., over=...)``."""
    if not args:
        raise TypeError("E() requires at least one positional argument")
    head = args[0]
    if isinstance(head, Conditioning):
        target = head.target
        conds = tuple(head.conditions) + tuple(args[1:])
        extra_given = _normalise_conditions(given)
        return Expectation(
            target=target,
            given=conds + extra_given,
            over=tuple(over or ()),
        )
    if len(args) > 1:
        return Expectation(
            target=head,
            given=tuple(args[1:]) + _normalise_conditions(given),
            over=tuple(over or ()),
        )
    return Expectation(
        target=head,
        given=_normalise_conditions(given),
        over=tuple(over or ()),
    )


@dataclass(frozen=True)
class Prob:
    event: object
    given: Tuple = ()

    def __new__(cls, arg=None, *, event=None, given=None):
        obj = object.__new__(cls)
        if isinstance(arg, Conditioning):
            target = arg.target
            ev = target.symbol() if isinstance(target, RV) else target
            object.__setattr__(obj, "event", ev)
            object.__setattr__(obj, "given", tuple(arg.conditions))
        elif arg is not None:
            object.__setattr__(obj, "event", arg)
            object.__setattr__(obj, "given", _normalise_conditions(given))
        else:
            object.__setattr__(obj, "event", event)
            object.__setattr__(obj, "given", _normalise_conditions(given))
        return obj


@dataclass(frozen=True)
class Density:
    """DSL atom representing the marginal density ``f_{rv}(rv)`` of an RV.

    Lowers to ``MARGINAL_DENSITY[rv.symbol()](rv.symbol())``, a perturbed
    SymPy ``Function`` whose Gateaux rule is registered in
    ``autoeif.symbols``. Lets users express estimands like
    ``E[f(Y)] = ∫ f²(y) dy`` and ``Ψ(P) = f(y)`` directly.
    """
    rv: RV

    def at(self, value):
        """Density evaluated at a fixed scalar ``value``: ``Ψ = f_{rv}(value)``.

        Returns a SymPy ``Function`` invocation ``f_{rv}(value)`` whose
        Gateaux rule (registered in ``autoeif.symbols``) produces the
        canonical EIF ``φ = δ(rv* − value) − f_{rv}(value)``.
        """
        from .symbols import MARGINAL_DENSITY  # local to avoid circular import
        marg = MARGINAL_DENSITY[self.rv.symbol()]
        return marg(value)


@dataclass(frozen=True)
class Fixed:
    """An externally supplied object that does NOT vary with the law ``P``.

    A known reference density, a fixed evaluation policy, a design weight the
    investigator chose: objects an estimand mentions but a path through the
    model does not move. Declaring one makes ``D_P Fixed = 0`` a *derived*
    consequence of the ordinary differentiation rules rather than the
    differentiator's default for a head it does not recognise::

        p_0 = Fixed("p_0")                    # a known reference density
        psi = Estimand(E(p_0(X.symbol()) * mu(X.symbol()) / Density(X)))

    The declaration is by name and arity, never from an expression: an object assembled out of P-dependent parts is a functional of
    ``P`` however it is labelled, so there is no way to spell one here. A name
    that already carries a perturbation rule, or belongs to a ``Nuisance``, is
    refused for the same reason -- see :mod:`autoeif.provenance`.

    Examples
    --------
    >>> from autoeif import Fixed
    >>> g0 = Fixed("g0")
    >>> g0(1).func.__name__
    'g0'
    """

    name: str
    arity: int = 1
    description: str = ""
    #: Optional KNOWN values, for a unary object on a finite support: a
    #: probability table ``((x, weight), …)`` or a mapping ``{x: weight}``
    #: Used only to EVALUATE an estimand numerically; differentiation
    #: and the dependency record are unchanged by it. Weights must be
    #: non-negative rationals summing to 1.
    law: object = ()

    def __post_init__(self):
        from fractions import Fraction

        from .provenance import register_fixed_atom, register_fixed_law

        head = register_fixed_atom(self.name, self.arity, self.description)
        object.__setattr__(self, "_atom_func", head)
        if self.law:
            items = self.law.items() if isinstance(self.law, dict) else self.law
            table = tuple((Fraction(x), Fraction(w)) for x, w in items)
            if self.arity != 1:
                raise ValueError(f"{self.name}: a law table needs arity 1")
            if (len({x for x, _w in table}) != len(table)
                    or any(w < 0 for _x, w in table) or sum(w for _x, w in table) != 1):
                raise ValueError(
                    f"{self.name}: a law table needs distinct points and "
                    f"non-negative weights summing to exactly 1")
            object.__setattr__(self, "law", table)
            register_fixed_law(head, table)

    def __call__(self, *args):
        """The applied atom ``name(args)`` as a SymPy expression."""
        if self.arity is not None and len(args) != self.arity:
            raise ValueError(
                f"{self.name} was declared with arity {self.arity}; called with "
                f"{len(args)} argument(s)"
            )
        return self._atom_func(*args)

    def atom(self):
        """The bare SymPy head, for an arity-0 constant."""
        return self._atom_func() if self.arity == 0 else self._atom_func


def IncrementalPropensityShift(*, propensity, delta, level=1):
    """Kennedy 2019 odds-ratio shifted propensity ``g_P(level | given) =
    δ·π / (δ·π + 1 − π)`` (level=1) or ``(1 − π) / (δ·π + 1 − π)``
    (level=0), where ``π`` is a SymPy expression for the original
    propensity P(treatment=1 | given).

    This is *syntactic sugar* — ``g_P`` is built from the DSL primitives
    and the engine's chain-rule ``Mul``/``Pow`` Gateaux rules handle the
    perturbation through π automatically; the same estimand can be built by
    hand from those primitives.

    Parameters
    ----------
    propensity : sp.Expr
        SymPy expression for the original propensity ``π(given)``,
        typically built by
        ``autoeif._pipeline.compiler.lower(Prob(rv == 1, given=...))``.
    delta : sp.Expr
        Odds-ratio shift parameter (``δ > 0``); ``δ = 1`` leaves the
        propensity unchanged, so an estimand built from it is the one under
        the observed treatment mechanism.
    level : int, default 1
        Treatment level to evaluate the shifted propensity at.

    Returns
    -------
    sp.Expr  — the shifted propensity ``g_P(level | given)``.
    """
    if level == 1:
        return delta * propensity / (delta * propensity + 1 - propensity)
    if level == 0:
        return (1 - propensity) / (delta * propensity + 1 - propensity)
    raise ValueError(f"level must be 0 or 1, got {level}")


@dataclass(frozen=True)
class CountingProcessRV:
    """Survival-analysis triplet ``(T, Δ, …)`` exposed as counting-
    process atoms ``dN(s)``, ``Y(s)``, and (optionally) ``dΛ_0(s)``.

    Cox-style estimands are conventionally written in counting-process
    notation rather than raw densities. Wiring this DSL atom into a
    derivation gives the user direct access to:

    - ``rv.dN(s)`` — the counting-process increment at time ``s``,
      with Gâteaux perturbation ``δ(s − T*)·Δ* − dN(s)``.
    - ``rv.Y(s)`` — the at-risk indicator ``1{T ≥ s}``, with
      perturbation ``Heaviside(T* − s, 1) − Y(s)``.
    - ``rv.baseline_hazard(s)`` — a placeholder ``dΛ_0(s)`` symbol the
      user composes against the Doob-Meyer
      :class:`autoeif.identities.ModelIdentity.measure_decomposition`
      identity.

    The atoms are produced lazily on first access so the user can
    register the underlying ``time_rv`` / ``censoring_rv`` ``RV`` objects in
    any order without forcing a particular construction sequence.
    """
    time_rv: RV
    censoring_rv: RV
    baseline_hazard_name: str = "Lambda0"

    def _atoms(self):
        from .symbols import register_counting_process
        return register_counting_process(
            self.time_rv.symbol(), self.censoring_rv.symbol()
        )

    def dN(self, s: sp.Expr) -> sp.Expr:
        dN_fn, _ = self._atoms()
        return dN_fn(s)

    def Y(self, s: sp.Expr) -> sp.Expr:
        _, Y_fn = self._atoms()
        return Y_fn(s)

    def baseline_hazard(self, s: sp.Expr) -> sp.Expr:
        return sp.Function(self.baseline_hazard_name)(s)


@dataclass(frozen=True)
class Nuisance:
    """Named handle for a user-recognised nuisance functional.

    A :class:`Nuisance` carries a printed ``name`` (used by the refolder
    for cosmetic substitution in the final EIF) plus the ``expr`` it
    stands for (typically an :class:`Expectation` or :class:`Prob` over
    registered RVs). The refolder rewrites matching subexpressions of
    the raw EIF into the nuisance's ``name`` so the output reads like a
    textbook formula rather than a fraction of marginal densities.

    Single-declaration mode
    -----------------------
    A Nuisance is ALSO a callable SymPy atom — its ``atom()`` method (or
    direct ``__call__`` with explicit arguments) returns a unique SymPy
    ``Function`` instance keyed by the Nuisance's ``name``. Referenced
    inside an estimand expression, the atom is substituted for
    ``lower(self.expr)`` at the very top of the compiler's lowering pass,
    so the user does not have to type the same ``E(...)`` twice (once
    inside the estimand and once in ``Nuisance(name, expr=...)`` for
    refolder cosmetics)::

        mu1 = Nuisance("mu1", E(Y | (Eq(A, 1), Z)))
        psi = Estimand(E(mu1, over=Z))                # ← references atom
        res = derive(psi)                             # ← auto-collected

    The "type it twice" pattern (``Nuisance(...)`` on the side, full
    ``E(...)`` inside the estimand, explicit ``derive(psi, nuisances=[mu1])``)
    is equivalent — the unfold pass in the compiler
    produces the same AST either way.

    Examples
    --------
    >>> from autoeif import RV, E, Nuisance
    >>> Y, Z = RV("Y"), RV("Z")
    >>> mu = Nuisance("mu", expr=E(Y | Z.symbol()))
    """
    name: str
    expr: object
    #: Free parameters of the nuisance, in call order. A nuisance declared with
    #: ``params=(t,)`` is a FAMILY of functionals indexed by ``t`` -- a risk
    #: set ``S(t) = E[e^{beta X} 1{T >= t}]`` is the canonical case -- and a call
    #: site ``S(T)`` evaluates it at the observation's own coordinate. The
    #: compiler substitutes the arguments for the parameters positionally and
    #: renames any integration variable of the lowered body that the argument
    #: would otherwise be captured by: ``t -> T`` inside ``int ... dT`` is not a
    #: substitution, it is a different integral. See
    #: :func:`autoeif._pipeline.compiler._unfold_nuisance_atoms`.
    params: Tuple = ()

    #: Installed by ``__post_init__`` through ``object.__setattr__`` (the
    #: dataclass is frozen and this is derived state, not a constructor
    #: argument): the unique ``sp.Function`` subclass standing for this
    #: nuisance inside a lowered expression. Annotated ``ClassVar`` so
    #: ``dataclass`` does NOT turn it into a field — the declaration is
    #: here to document the attribute and to let a type checker see it,
    #: and it changes nothing at runtime.
    _atom_func: ClassVar[type]

    def __post_init__(self):
        params = tuple(self.params or ())
        for prm in params:
            if not isinstance(prm, sp.Symbol):
                raise TypeError(
                    f"Nuisance {self.name!r}: params must be SymPy Symbols, got {prm!r}")
        object.__setattr__(self, "params", params)
        # Bind a unique SymPy Function class to this Nuisance and register
        # it in the global registry so the compiler's unfold pass can find
        # call sites of this atom anywhere in the lowered expression. The
        # registry rejects two distinct Nuisances sharing a name.
        func_cls = register_nuisance_atom(self)
        object.__setattr__(self, "_atom_func", func_cls)

    def atom(self) -> sp.Expr:
        """Return the canonical SymPy atom for this Nuisance.

        The atom is the 0-ary call ``Function(name)()``, suitable for use
        inside an estimand expression (``E(mu1, over=Z)`` or as a factor
        in a SymPy expression). The compiler's unfold pass replaces this
        atom with ``lower(self.expr)`` before the Gateaux engine runs.
        """
        return self._atom_func()

    def __call__(self, *args) -> sp.Expr:
        """Build a call site of this Nuisance's atom with explicit args.

        With ``params`` declared, the arguments ARE the parameter values and
        the arity must match. Without them, the arguments rebind the
        conditioning coordinates positionally (``mu1(Z)``). The unfold pass substitutes every call site either way.
        """
        if self.params and len(args) != len(self.params):
            raise ValueError(
                f"Nuisance {self.name!r} takes {len(self.params)} parameter(s) "
                f"{tuple(str(x) for x in self.params)}; called with {len(args)}")
        return self._atom_func(*args)


@dataclass(frozen=True)
class Estimand:
    expr: object


@dataclass(frozen=True)
class ImplicitEstimand:
    """Estimand defined implicitly by a moment equation ``E[U(β, O, P)] = 0``.

    The parameter of interest ``β`` is the (assumed unique) solution to a
    moment equation in which ``U`` is a known score-style function of
    ``β``, the data ``O``, and possibly other functionals of the
    distribution ``P``. The EIF is recovered via the Implicit Function
    Theorem path::

        EIF_β = − [ ∂_β E[U] ]^{-1} · EIF_{E[U]}

    where ``EIF_{E[U]}`` is the standard Gâteaux pipeline applied to the
    moment functional ``E[U]``. See :mod:`autoeif.implicit`.

    Examples
    --------
    Cox-style partial-likelihood score (sketch)::

        beta = sp.Symbol("beta")
        T, Delta, Z = RV("T"), RV("Delta", continuous=False), RV("Z")
        risk_num = E(Z.symbol() * sp.exp(beta * Z.symbol()) | (T.symbol() >= s,))
        risk_den = E(sp.exp(beta * Z.symbol()) | (T.symbol() >= s,))
        score = E(Delta.symbol() * (Z.symbol() - risk_num / risk_den))
        psi = ImplicitEstimand(parameter=beta, equation=score)

    Notes
    -----
    The constructor validates that ``parameter`` (when an
    :class:`sympy.Symbol`) actually appears in ``equation.free_symbols``
    — a common typo otherwise produces a divide-by-zero deep inside the
    IFT path.
    """
    parameter: sp.Symbol
    equation: object  # Expectation that should equal zero

    def __post_init__(self):
        # Defensive validator: the parameter must actually appear in the
        # equation, otherwise ∂_β E[U] is identically zero and the IFT
        # path divides by zero. This is enforced only for plain sp.Symbol
        # parameters; exotic equation containers (Expectation nodes,
        # Estimand wrappers) that don't expose .free_symbols are silently
        # accepted to keep the construction path open for valid inputs.
        param = self.parameter
        if not isinstance(param, sp.Symbol):
            return
        try:
            eq_sym = sp.sympify(self.equation)
            free = eq_sym.free_symbols
        except (TypeError, AttributeError, sp.SympifyError):
            return
        if param not in free:
            raise ValueError(
                f"ImplicitEstimand parameter {param!r} does not appear in "
                f"equation.free_symbols"
            )


@dataclass(frozen=True)
class EfficientScoreEstimand:
    """Semiparametric estimand specified via score + tangent space.

    Used when the parameter θ lives in a structured semiparametric model
    (the restricted-model construction): the EIF is computed by L_2(P)-orthogonal
    projection of the ordinary θ-score onto the orthocomplement of the
    nuisance tangent set ``tangent_space``. See :mod:`autoeif.tangent`
    for the projection framework.

    The user must supply *exactly one* of:

    - ``score_expr``: a SymPy expression for the ordinary θ-score
      ``∂_θ log p_θ(O)`` written in registered RV symbols, or
    - ``log_density``: the full log-density ``log p_θ(O)``, from which
      the engine derives the score via
      :func:`autoeif.tangent.ordinary_score`.

    Supplying both (or neither) is rejected by ``__post_init__``. This
    constraint reflects the constrained-tangent-space use case: the
    projection routine needs *one* canonical score, not two potentially
    conflicting representations.
    """
    parameter: object              # sp.Symbol or iterable of sp.Symbol
    tangent_space: object          # autoeif.tangent.TangentSpace
    score_expr: object = None      # ordinary θ-score in RV symbols
    log_density: object = None     # full log-density, if score_expr is None
    nuisance_score_operator: object = None  # autoeif.tangent.ScoreOperator (optional)
    nuisance_stationary_operator: object = None  # StationaryDistributionOperator (opt-in MDP path)

    def __post_init__(self):
        if (self.score_expr is None) == (self.log_density is None):
            raise ValueError(
                "EfficientScoreEstimand requires exactly one of "
                "score_expr or log_density"
            )
