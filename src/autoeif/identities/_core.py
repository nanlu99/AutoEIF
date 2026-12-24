"""User-supplied model identities for canonical compaction of EIFs.

The IFT pathway (`derive_implicit`) and many AIPW-style derivations emit
algebraically-correct but bulky symbolic EIFs. The textbook form is
shorter because the user *knows* model-specific identities the engine
doesn't:

  - Cox: ``E[dN(s)] = S^(0)(s,β_0) · dΛ_0(s)`` (the mean of the counting increment under the model);
  - PLR: ``E[V|X] = 0`` (the model's conditional-mean restriction);
  - QTE: ``π_a(X) = f(a,X)/f_X(X)`` (derived-functional perturbation);
  - expected conditional covariance: residual-orthogonality identities.

This module exposes a thin declarative API for plugging such
identities into the refolder. Each :class:`ModelIdentity` is one rewrite
rule plus an ``assumptions`` audit list. ``derive(..., identities=[...])``
applies them to a fixed point during canonical compaction.

Seven identity kinds are provided:

============================== =========================================================
Factory                        Mathematical shape
============================== =========================================================
``expectation_equals``         ``E_P[g(O)] = h(P_symbols)``
``zero_in_expectation``        ``E_P[g(O)] = 0`` (specialisation of the above with h=0)
``linear_combination_zero``    ``E_P[g(O)] = 0`` on the expanded ``Σ_k a_k ∫ g_k f`` shape
``conditional_moment_zero``    ``E_P[r(O) | X] = 0`` ⟹ ``∫ r·u(X)·f = 0`` for any ``u(X)``
``substitute``                 ``X := h(other_symbols)`` (definitional aliasing)
``measure_decomposition``      ``dν(s) = w(s)·dμ(s)`` for one Integral re-keying
``custom``                     escape hatch: an arbitrary ``Expr -> Expr`` callable
============================== =========================================================

Usage
-----

    from autoeif import ModelIdentity, derive

    cox_idents = [
        # Bartlett: E_P[U(β_true)] = 0 (the unbiased-score property)
        ModelIdentity.zero_in_expectation(
            integrand=score_expr,
            assumptions=("β = β_true",),
        ),
    ]
    res = derive(estimand, identities=cox_idents)
    print(res.assumptions)   # tuple of all collected assumptions
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping, Tuple

import sympy as sp

from ..symbols import JOINT_DENSITY, all_rvs


def _matches_limits(integral: sp.Integral, expected: frozenset) -> bool:
    """Whole-law scope equality, preserving integration multiplicity."""
    return (len(integral.limits) == len(expected)
            and frozenset(tuple(lim) for lim in integral.limits) == expected)


@dataclass(frozen=True)
class ModelIdentity:
    """A single declarative rewrite rule applied during canonical compaction.

    Construct via the factory classmethods below rather than directly.
    The contract:

    * ``apply(expr) -> sp.Expr`` is a pure rewrite; identities should be
      idempotent (applying twice gives the same result as once).
    * ``description`` is a free-text label for debugging / printing.
    * ``assumptions`` is a tuple of strings naming the model assumptions
      the identity requires (e.g. ``"proportional hazards"``,
      ``"P is the true data law"``). They surface on ``EIFResult.assumptions``.
    """

    apply: Callable[[sp.Expr], sp.Expr]
    description: str = ""
    assumptions: Tuple[str, ...] = ()
    #: The kind of equality the rewrite asserts (:class:`autoeif.identities.equality
    #: .EqualityKind` value; ``""`` = undeclared). The
    #: identity loop refuses every declared kind that does not preserve the
    #: observation-level function: an influence function may be rewritten
    #: only by definitional, algebraic or almost-sure equalities.
    equality: str = ""
    #: The statistical model the rewrite is valid in (``""`` = every model). An
    #: almost-sure equality is almost sure only in ITS model: the identity loop
    #: refuses a scoped identity on an estimand that does not declare that model
    #: (e.g. the Markov readings, ``model="M2"``, on an estimand whose declared model is M1).
    model: str = ""

    # ------------------------------------------------------------------
    # Factories
    # ------------------------------------------------------------------
    @classmethod
    def expectation_equals(
        cls,
        *,
        integrand: sp.Expr,
        equals: sp.Expr,
        description: str = "",
        assumptions: Tuple[str, ...] = (),
    ) -> "ModelIdentity":
        """``E_P[g(O)] = h(P)`` — replace ``∫ g · f(*all_rvs) d(*all_rvs) → h``.

        Parameters
        ----------
        integrand : sp.Expr
            The expression ``g(O)`` written in registered RV symbols.
        equals : sp.Expr
            The right-hand side ``h(P)`` (typically a scalar or a SymPy
            symbol opaque to the engine, e.g. ``sp.Symbol("E_V_squared")``).
        description : str
        assumptions : tuple[str, ...]
        """
        rvs = all_rvs()
        target_limits = frozenset((v, -sp.oo, sp.oo) for v in rvs)
        target_integrand = sp.expand(sp.sympify(integrand) * JOINT_DENSITY(*rvs))

        def _matches(it: sp.Integral) -> bool:
            if not _matches_limits(it, target_limits):
                return False
            return sp.expand(it.function) == target_integrand

        rhs = sp.sympify(equals)

        def _apply(expr: sp.Expr) -> sp.Expr:
            return expr.replace(
                lambda x: isinstance(x, sp.Integral) and _matches(x),
                lambda _: rhs,
            )

        return cls(
            apply=_apply,
            description=description or f"E[{integrand}] = {equals}",
            assumptions=tuple(assumptions),
        )

    @classmethod
    def zero_in_expectation(
        cls,
        *,
        integrand: sp.Expr,
        description: str = "",
        assumptions: Tuple[str, ...] = (),
    ) -> "ModelIdentity":
        """``E_P[g(O)] = 0`` — specialisation of :meth:`expectation_equals`.

        Any user who knows that an expectation vanishes (Bartlett identities,
        Neyman orthogonality residuals, etc.) can declare it here.
        """
        return cls.expectation_equals(
            integrand=integrand,
            equals=sp.S.Zero,
            description=description or f"E[{integrand}] = 0",
            assumptions=tuple(assumptions),
        )

    @classmethod
    def substitute(
        cls,
        mapping: Mapping[sp.Expr, sp.Expr],
        *,
        description: str = "",
        assumptions: Tuple[str, ...] = (),
    ) -> "ModelIdentity":
        """Plain SymPy ``xreplace`` substitution.

        Useful for definitional identities — e.g.
        ``𝓔(s,β) := S^(1)(s,β) / S^(0)(s,β)`` — and for naming opaque
        scalar nuisances (``E[V²] := E_V_squared``).
        """
        subs = dict(mapping)

        def _apply(expr: sp.Expr) -> sp.Expr:
            return expr.xreplace(subs)

        return cls(
            apply=_apply,
            description=description or f"substitute {len(subs)} symbol(s)",
            assumptions=tuple(assumptions),
        )

    @classmethod
    def measure_decomposition(
        cls,
        *,
        target_integrand: sp.Expr,
        target_var: sp.Symbol,
        replacement_integrand: sp.Expr,
        description: str = "",
        assumptions: Tuple[str, ...] = (),
    ) -> "ModelIdentity":
        """Re-key an Integral via a measure decomposition.

        Replaces ``Integral(target_integrand, (target_var, ...))`` with
        ``Integral(replacement_integrand, (target_var, ...))`` everywhere
        the limits match. Useful for swapping ``dN(s) → S^(0)·dΛ_0(s)``
        and similar measure-change identities.
        """

        def _apply(expr: sp.Expr) -> sp.Expr:
            def _swap(it: sp.Integral) -> sp.Expr:
                if not any(lim[0] == target_var for lim in it.limits):
                    return it
                if sp.expand(it.function - target_integrand) != 0:
                    return it
                return sp.Integral(replacement_integrand, *it.limits)

            return expr.replace(lambda x: isinstance(x, sp.Integral), _swap)

        return cls(
            apply=_apply,
            description=description or "measure decomposition",
            assumptions=tuple(assumptions),
        )

    @classmethod
    def linear_combination_zero(
        cls,
        *,
        integrand: sp.Expr,
        description: str = "",
        assumptions: Tuple[str, ...] = (),
    ) -> "ModelIdentity":
        """``E_P[g(O)] = 0`` for the *post-engine-expand* shape:

        ``Σ_k a_k · ∫ g_k · f(*all_rvs) d(*all_rvs)``

        where ``Σ_k a_k · g_k = g``. This is the same identity as
        :meth:`zero_in_expectation` but operating on an ``Add`` whose
        addends each carry a single Integral over the joint density —
        which is what the Gâteaux engine produces after applying the
        product/chain/quotient rules to a moment-equation-defined
        estimand. The single-Integral matcher misses every one of those
        terms because the integrand has been split.

        This factory:

        - walks every ``Add`` node in ``expr``;
        - among its addends, collects those that are an ``Integral``
          whose limits are exactly the full-RV joint integration limits
          (or a scalar coefficient × such an Integral);
        - sums their integrands and tests whether the sum equals
          ``g · f(*all_rvs)`` (modulo ``expand`` + ``simplify``);
        - if so, replaces the matched sub-Add by ``0``, leaving any
          non-integral siblings (like point-mass evaluations ``g(O*)``)
          intact.

        Use cases:

        - Cox: Bartlett identity ``E_P[Δ·(Z − 𝓔(T;β_0))] = 0`` after
          the engine has expanded the integrand into multiple integrals.
        - Robinson PLR: ``E_P[U·V] = 0`` after the centring residuals
          ``(D − E[D|X])(Y − E[Y|X])`` have been algebraically expanded.
        - Generic moment-equation EIFs: any ``E_P[m(O;θ_0)] = 0``
          identity whose integrand expansion produces an Add of
          Integrals.
        """
        rvs = all_rvs()
        f_call = JOINT_DENSITY(*rvs)
        target_integrand = sp.expand(sp.sympify(integrand) * f_call)
        target_limits = frozenset((v, -sp.oo, sp.oo) for v in rvs)

        def _try_add(add_expr: sp.Expr):
            if not isinstance(add_expr, sp.Add):
                return None
            ints, others = [], []
            for term in add_expr.args:
                if isinstance(term, sp.Integral) and _matches_limits(term, target_limits):
                    ints.append(term)
                elif isinstance(term, sp.Mul):
                    int_factors = [a for a in term.args if isinstance(a, sp.Integral)]
                    scalar_factors = [a for a in term.args if not isinstance(a, sp.Integral)]
                    if (len(int_factors) == 1 and
                            _matches_limits(int_factors[0], target_limits)
                            and not sp.Mul(*scalar_factors).free_symbols.intersection(rvs)):
                        coeff = sp.Mul(*scalar_factors) if scalar_factors else sp.S.One
                        folded = sp.Integral(coeff * int_factors[0].function,
                                             *int_factors[0].limits)
                        ints.append(folded)
                    else:
                        others.append(term)
                else:
                    others.append(term)
            if not ints:
                return None
            summed = sp.expand(sp.Add(*[it.function for it in ints]))
            if sp.simplify(summed - target_integrand) == 0:
                return sp.Add(*others) if others else sp.S.Zero
            return None

        def _apply(expr: sp.Expr) -> sp.Expr:
            def _rewrite(x):
                replaced = _try_add(x)
                return replaced if replaced is not None else x
            return expr.replace(lambda x: isinstance(x, sp.Add), _rewrite)

        return cls(
            apply=_apply,
            description=description or f"E[{integrand}] = 0 (linear-combination form)",
            assumptions=tuple(assumptions),
        )

    @classmethod
    def conditional_moment_zero(
        cls,
        *,
        residual: sp.Expr,
        conditioner: sp.Expr,
        description: str = "",
        assumptions: Tuple[str, ...] = (),
    ) -> "ModelIdentity":
        """``E_P[r(O) | X] = 0`` ⟹ ``∫ r·u(X)·f(*all_rvs) d(*all_rvs) = 0``
        for any ``u`` depending only on ``conditioner``.

        Generalises :meth:`zero_in_expectation` (which fixes the integrand
        ahead of time) and :meth:`linear_combination_zero` (which fixes a
        full ``g(O)``) to the much larger family of integrals whose
        vanishing follows from a *conditional* moment constraint
        ``E[r | X] = 0``. The factory walks the AST and matches:

        - any ``Integral`` over the full joint whose integrand is
          ``residual_factor * cofactor_in_conditioner * f(*all_rvs)``,
          where ``residual_factor`` equals ``residual`` (modulo
          ``expand``) and ``cofactor_in_conditioner`` only depends on
          ``conditioner`` (no other RV symbols);
        - any ``Add`` whose addends are the post-``expand`` shards of
          such an integral — i.e. each addend is a coefficient times an
          ``Integral`` over the full joint, and the *sum* of integrands
          factors as ``residual * u(conditioner) * f(*all_rvs)``.

        Parameters
        ----------
        residual : sp.Expr
            ``r(O)`` written in registered RV symbols. Typically
            ``Y - g(X)`` for a regression model with ``E[Y - g | X] = 0``,
            ``A - π(X)`` for a propensity-score model, etc.
        conditioner : sp.Expr
            The conditioning RV symbol (or any expression involving only
            conditioning variables). The cofactor in the integrand must
            depend on ``conditioner``'s free symbols *only*.
        """
        rvs = all_rvs()
        f_call = JOINT_DENSITY(*rvs)
        target_limits = frozenset((v, -sp.oo, sp.oo) for v in rvs)
        residual_expanded = sp.expand(sp.sympify(residual))
        conditioner_parts = (tuple(conditioner) if isinstance(conditioner, (tuple, list, set, frozenset))
                             else (conditioner,))
        for part in conditioner_parts:
            part = sp.sympify(part)
            if not (isinstance(part, sp.Symbol) or not part.free_symbols):
                raise ValueError(
                    f"conditioner {part} is an expression of coordinates; "
                    "E[r | g(X)] = 0 does not imply E[r u(X)] = 0 for u not a "
                    "function of g(X). Declare the conditioning coordinate "
                    "symbols themselves")
        cond_syms = frozenset(sp.sympify(conditioner_parts).free_symbols)
        rv_set = frozenset(rvs)
        non_cond_rvs = rv_set - cond_syms

        def _factor_residual(integrand: sp.Expr) -> "sp.Expr | None":
            """Return ``cofactor`` such that integrand == residual·cofactor·f,
            with cofactor depending only on conditioner symbols. ``None``
            if no such factorisation is found."""
            # The integrand should contain the joint-density factor plus
            # everything else. Pull out the f(*rvs) factor first.
            if isinstance(integrand, sp.Mul):
                factors = list(integrand.args)
            else:
                factors = [integrand]
            f_factors = [g for g in factors if g == f_call]
            if not f_factors:
                return None
            other = [g for g in factors if g != f_call]
            non_f = sp.Mul(*other) if other else sp.S.One
            if residual_expanded == sp.S.Zero:
                return None
            # Try symbolic division: cofactor = non_f / residual.
            quotient = sp.simplify(non_f / residual_expanded)
            # Verify the quotient is free of every non-conditioner RV.
            if any(s in quotient.free_symbols for s in non_cond_rvs):
                return None
            # Verify reconstruction matches.
            recon = sp.expand(quotient * residual_expanded - non_f)
            if recon != 0:
                return None
            return quotient

        def _try_integral(it: sp.Integral) -> "sp.Expr | None":
            if not _matches_limits(it, target_limits):
                return None
            cof = _factor_residual(sp.expand(it.function))
            if cof is None:
                return None
            return sp.S.Zero

        def _try_add(add_expr: sp.Expr) -> "sp.Expr | None":
            if not isinstance(add_expr, sp.Add):
                return None
            ints, others = [], []
            for term in add_expr.args:
                if isinstance(term, sp.Integral) and _matches_limits(term, target_limits):
                    ints.append(term)
                elif isinstance(term, sp.Mul):
                    int_factors = [a for a in term.args if isinstance(a, sp.Integral)]
                    scalar_factors = [a for a in term.args if not isinstance(a, sp.Integral)]
                    if (len(int_factors) == 1 and
                            _matches_limits(int_factors[0], target_limits)
                            and not sp.Mul(*scalar_factors).free_symbols.intersection(rvs)):
                        coeff = sp.Mul(*scalar_factors) if scalar_factors else sp.S.One
                        folded = sp.Integral(coeff * int_factors[0].function,
                                             *int_factors[0].limits)
                        ints.append(folded)
                    else:
                        others.append(term)
                else:
                    others.append(term)
            if not ints:
                return None
            summed = sp.expand(sp.Add(*[it.function for it in ints]))
            cof = _factor_residual(summed)
            if cof is None:
                return None
            return sp.Add(*others) if others else sp.S.Zero

        def _apply(expr: sp.Expr) -> sp.Expr:
            # Single-Integral pass.
            cur = expr.replace(
                lambda x: isinstance(x, sp.Integral),
                lambda it: _try_integral(it) if _try_integral(it) is not None else it,
            )
            # Add-of-Integrals pass.
            cur = cur.replace(
                lambda x: isinstance(x, sp.Add),
                lambda a: _try_add(a) if _try_add(a) is not None else a,
            )
            return cur

        return cls(
            apply=_apply,
            description=description or
                f"E[{residual} | {conditioner}] = 0 ⟹ ∫ {residual}·u({conditioner})·f = 0",
            assumptions=tuple(assumptions),
        )

    @classmethod
    def custom(
        cls,
        fn: Callable[[sp.Expr], sp.Expr],
        *,
        description: str = "",
        assumptions: Tuple[str, ...] = (),
        equality: str = "",
        model: str = "",
    ) -> "ModelIdentity":
        """Escape hatch: an arbitrary ``Expr -> Expr`` rewrite callable.

        For identities the pre-defined factories don't capture. The
        callable should be idempotent and side-effect-free. ``equality``
        declares the kind of equality it asserts (see :attr:`equality`);
        ``model`` the statistical model it holds in (see :attr:`model`).
        """
        return cls(
            apply=fn,
            description=description or fn.__name__ or "custom identity",
            assumptions=tuple(assumptions),
            equality=str(getattr(equality, "value", equality) or ""),
            model=str(model or ""),
        )


def apply_identities(
    expr: sp.Expr,
    identities: "list[ModelIdentity] | tuple[ModelIdentity, ...]",
    *,
    max_iter: int = 10,
    statistical_model: str = "",
) -> sp.Expr:
    """Apply each identity in turn, repeating until a fixed point.

    Identities are commutative when their patterns don't overlap; when
    they do, repeated application is needed for confluence. The
    ``max_iter`` cap prevents pathological non-convergence (the user
    sees the partially-simplified result rather than a hung process).

    ``statistical_model`` is the model the estimand DECLARES (``""``: none). A
    model-scoped identity is refused unless it matches; and on an estimand that
    declares a model, a rewrite that introduces a projection-reserved head
    (``mu_t``) is refused as it happens (:func:`.equality.check_no_projection_heads`).
    """
    if not identities:
        return expr
    # The single gate: a rewrite that does not preserve the observation-level
    # function -- an equality only under an integral or in expectation, or a
    # tangent-space projection -- is refused before anything is rewritten.
    from .equality import check_no_projection_heads, check_rewrite_kind, check_rewrite_model

    for ident in identities:
        check_rewrite_kind(getattr(ident, "equality", ""), getattr(ident, "description", ""))
        check_rewrite_model(getattr(ident, "model", ""), statistical_model,
                            getattr(ident, "description", ""))
    prev = None
    cur = expr
    for _ in range(max_iter):
        if cur == prev:
            return cur
        prev = cur
        for ident in identities:
            before = cur
            cur = ident.apply(cur)
            if statistical_model and cur is not before:
                check_no_projection_heads(before, cur, statistical_model,
                                          getattr(ident, "description", ""))
    return cur


__all__ = ["ModelIdentity", "apply_identities"]
