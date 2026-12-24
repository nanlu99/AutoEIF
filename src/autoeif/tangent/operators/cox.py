"""Cox proportional-hazards score operator.

Concrete subclass of :class:`autoeif.tangent.score_operator.ScoreOperator`
that implements the four operator equations of van der Vaart,
*Asymptotic Statistics* (1998), §25.12, in closed form:

    score for θ:    ℓ̇_{θ,Λ}(x) = δ z − z e^{θᵀ z} Λ(y)
    score op B:     B a(x)      = δ a(y) − e^{θᵀ z} ∫_{[0,y]} a dΛ
    info  B*B:      (B*B) a(s)  = L_0(s,θ) · a(s)        (multiplication operator)
    inverse:        (B*B)⁻¹ a(s)= a(s) / L_0(s,θ)
    adjoint of ℓ̇:  B* ℓ̇(s)     = L_1(s,θ)

with ``L_k(s,θ) = E[1{Y≥s}·Z^k·exp(θᵀ Z)]``. Composing the four operators
(``ℓ̃ = ℓ̇ − B(B*B)⁻¹B*ℓ̇``) lands directly at the canonical efficient
score

    ℓ̃(x) = δ(z − L₁/L₀(y)) − e^{θᵀ z} ∫_{[0,y]} (z − L₁/L₀) dΛ.

A subsequent linearity-and-Stieltjes simplification step combines
``z·Λ(y)`` with ``∫_{[0,y]} L₁/L₀ dΛ`` so the output reads in the
textbook form without algebraic slack.

Other survival models (AFT, frailty, transformation) can subclass
``ScoreOperator`` analogously.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import sympy as sp

from ...dsl import RV
from ...symbols import Expectation
from ..score_operator import ScoreOperator


@dataclass
class CoxScoreOperator(ScoreOperator):
    """Score operator for the baseline-hazard nuisance Λ in the Cox model.

    Parameters
    ----------
    theta : sp.Symbol
        Finite-dimensional regression parameter (scalar). Vector
        extension is straightforward but not implemented.
    Y : RV
        Observed event time ``Y = T ∧ C``.
    Delta : RV
        Event indicator ``Δ = 1{T ≤ C}``.
    Z : RV
        Covariate. (Single-covariate scalar form, as in van der Vaart §25.12.)
    Lambda_name : str, default "Lambda"
        Name of the cumulative-hazard SymPy ``Function``. Exposed as
        ``self.Lambda`` for users assembling the ordinary score.
    L_name_prefix : str, default "L"
        Naming convention for the risk-set moments. ``L0(s,θ)``,
        ``L1(s,θ)``, ``L2(s,θ)`` are exposed as ``self.L0``,
        ``self.L1``, ``self.L2``.
    s : sp.Symbol, optional
        The integration / parameterising variable for the L²(Λ) domain.
        Defaults to a freshly-named ``s`` symbol.
    """

    theta: Optional[sp.Symbol] = None
    Y: Optional[RV] = None
    Delta: Optional[RV] = None
    Z: Optional[RV] = None
    Lambda_name: str = "Lambda"
    L_name_prefix: str = "L"
    s: Optional[sp.Symbol] = None

    # populated in __post_init__
    Lambda: sp.Function = field(init=False, default=None)
    dLambda: sp.Function = field(init=False, default=None)
    L0: sp.Function = field(init=False, default=None)
    L1: sp.Function = field(init=False, default=None)
    L2: sp.Function = field(init=False, default=None)

    def __post_init__(self):
        if self.theta is None or self.Y is None or self.Delta is None or self.Z is None:
            raise ValueError(
                "CoxScoreOperator requires theta, Y, Delta, Z to be supplied"
            )
        if self.s is None:
            self.s = sp.Symbol("s", positive=True)
        self.Lambda = sp.Function(self.Lambda_name)
        # ``dLambda(t)`` denotes dΛ(t) — the Stieltjes measure increment.
        # All ``∫_0^Y a dΛ`` integrals carry it as the integrand factor.
        self.dLambda = sp.Function(f"d{self.Lambda_name}")
        self.L0 = sp.Function(f"{self.L_name_prefix}0")
        self.L1 = sp.Function(f"{self.L_name_prefix}1")
        self.L2 = sp.Function(f"{self.L_name_prefix}2")
        # Citation for the audit trail
        try:
            self.cite = "van der Vaart §25.12 (Cox PH)"
        except Exception:
            pass  # frozen dataclass — silently skip

    # ------------------------------------------------------------------
    # Convenience accessors for the data symbols
    # ------------------------------------------------------------------
    def _Z(self) -> sp.Symbol:
        assert self.Z is not None, "CoxScoreOperator needs Z"
        return self.Z.symbol()

    def _Y(self) -> sp.Symbol:
        assert self.Y is not None, "CoxScoreOperator needs Y"
        return self.Y.symbol()

    def _Delta(self) -> sp.Symbol:
        assert self.Delta is not None, "CoxScoreOperator needs Delta"
        return self.Delta.symbol()

    # ------------------------------------------------------------------
    # The four operator equations
    # ------------------------------------------------------------------
    def apply(self, a: sp.Expr) -> sp.Expr:
        """``B·a(x) = δ·a(Y) − e^{θ Z}·∫_0^Y a(t)·dΛ(t)``.

        ``a`` is a SymPy expression that may depend on ``self.s``.
        The ``δ``-coefficient evaluates ``a`` at ``Y`` (substitute
        ``s → Y``); the integral substitutes ``s → t`` for the
        integration dummy.
        """
        Z, Y, Delta = self._Z(), self._Y(), self._Delta()
        theta = self.theta
        s = self.s
        t = sp.Dummy("t", positive=True)
        a_at_Y = a.subs(s, Y) if a.has(s) else a
        a_at_t = a.subs(s, t) if a.has(s) else a
        integral = sp.Integral(a_at_t * self.dLambda(t), (t, 0, Y))
        return Delta * a_at_Y - sp.exp(theta * Z) * integral

    def adjoint_apply(self, g: sp.Expr) -> sp.Expr:
        """``B*g(s) = E[1{Y≥s}·g_δ(s, Z)·e^{θ Z}]``.

        ``g_δ(y, z)`` is the coefficient of ``Δ`` in ``g`` (the rest of
        ``g`` is the ``Λ``-integrated piece, which the Cox model's
        Doob–Meyer/Bartlett structure absorbs into the ``1{Y≥s}`` factor;
        van der Vaart §25.12). ``g_δ`` is evaluated at ``Y → s`` and
        emitted as a structured :class:`Expectation` atom.

        Special cases (recognised explicitly so the output reads in
        textbook ``L_k`` notation):

        - ``g_δ ≡ 1``    → ``L_0(s, θ)``
        - ``g_δ ≡ Z``    → ``L_1(s, θ)``
        - ``g_δ ≡ Z²``   → ``L_2(s, θ)``
        """
        Z, Y, Delta = self._Z(), self._Y(), self._Delta()
        theta = self.theta
        s = self.s

        g_expanded = sp.expand(g)
        g_delta_coeff = g_expanded.coeff(Delta)
        g_at_s = g_delta_coeff.subs(Y, s) if g_delta_coeff != 0 else sp.Integer(0)
        g_at_s = sp.expand(g_at_s)

        # Match L_k templates so the canonical form surfaces directly.
        if g_at_s == 1:
            return self.L0(s, theta)
        if sp.simplify(g_at_s - Z) == 0:
            return self.L1(s, theta)
        if sp.simplify(g_at_s - Z ** 2) == 0:
            return self.L2(s, theta)

        # Generic: emit a structured Expectation atom. Downstream
        # identity-loop renames (e.g. ``Expectation(... · Z^k ·
        # exp(θZ)) → L_k(s,θ)``) can collapse it further.
        return Expectation(sp.Heaviside(Y - s) * g_at_s * sp.exp(theta * Z))

    def info_apply(self, a: sp.Expr) -> sp.Expr:
        """``(B*B)·a(s) = L_0(s, θ)·a(s)``  (multiplication operator)."""
        return self.L0(self.s, self.theta) * a

    def info_inv_apply(self, a: sp.Expr) -> sp.Expr:
        """``(B*B)⁻¹·a(s) = a(s) / L_0(s, θ)``."""
        return a / self.L0(self.s, self.theta)

    # ------------------------------------------------------------------
    # Closed-form Fisher information override
    # ------------------------------------------------------------------
    def efficient_information(self, eff_score: sp.Expr) -> sp.Expr:
        """``Ĩ_θ = ∫ L_0(s,θ)·(L_2/L_0 − (L_1/L_0)²)(s,θ) dΛ(s)``.

        Equivalent forms (van der Vaart §25.12 and standard partial-likelihood
        identities)::

            Ĩ_θ = ∫ (L_0 L_2 − L_1²) / L_0  dΛ
                = E[(Z − L_1/L_0(Y))² · e^{θZ} · G(Y|Z) · dΛ(Y)]

        The first form is emitted because it reads cleanly with the named
        ``L_k`` atoms already in scope.
        """
        theta = self.theta
        t = sp.Dummy("t", positive=True)
        L0, L1, L2 = (
            self.L0(t, theta),
            self.L1(t, theta),
            self.L2(t, theta),
        )
        return sp.Integral((L0 * L2 - L1 ** 2) / L0 * self.dLambda(t), (t, 0, sp.oo))

    # ------------------------------------------------------------------
    # Override default efficient_score with a Stieltjes-aware combiner
    # ------------------------------------------------------------------
    def efficient_score(self, ordinary_score: sp.Expr) -> sp.Expr:
        """Compute ``ℓ̃ = ℓ − B(B*B)⁻¹B*ℓ`` and combine in textbook form.

        The default base-class composition produces

            ℓ̃ = δ·(Z − L₁/L₀(Y)) − e^{θZ} (Z·Λ(Y) − ∫_0^Y L₁/L₀ dΛ)

        but the textbook form combines the two parenthesised terms into
        a single integral via the Stieltjes identity ``Z·Λ(Y) =
        ∫_0^Y Z dΛ``. We apply that rewrite and merge the integrals so
        the result reads as

            ℓ̃ = δ·(Z − L₁/L₀(Y)) − e^{θZ}·∫_0^Y (Z − L₁/L₀) dΛ.
        """
        raw = super().efficient_score(ordinary_score)
        return self._combine_lambda_terms(raw)

    def _combine_lambda_terms(self, expr: sp.Expr) -> sp.Expr:
        """Stieltjes identity: ``X · Λ(Y) → ∫_0^Y X · dΛ`` then merge.

        Strategy:
        1. Replace ``Λ(Y)`` with ``∫_0^Y dΛ(t) dt`` so any coefficient
           absorbs into the integral.
        2. Push constant-in-t coefficients inside the matching
           ``∫_0^Y . dΛ`` integrals.
        3. Merge integrals over ``(t, 0, Y)`` by linearity, grouping
           by the data-side coefficient that wraps each one.
        """
        Y = self._Y()
        t_outer = sp.Dummy("t", positive=True)
        expr = expr.replace(
            self.Lambda(Y),
            sp.Integral(self.dLambda(t_outer), (t_outer, 0, Y)),
        )
        expr = sp.expand(expr)
        return self._merge_dlambda_integrals(expr, Y)

    def _merge_dlambda_integrals(self, expr: sp.Expr, upper: sp.Expr) -> sp.Expr:
        """Combine ``Σ_i c_i · ∫_0^Y h_i(t) dΛ(t) → ∫_0^Y (Σ_i c_i h_i) dΛ``.

        Pushes every term's ``t``-independent coefficient inside its
        matching ``∫_0^Y . dΛ`` integral, then sums all such integrals
        into a single one, finally factoring common data-side factors
        back out via :func:`sympy.collect`.
        """
        if not isinstance(expr, sp.Add):
            expr = sp.Add(expr)

        merged_dummy = sp.Dummy("t", positive=True)
        merged_integrand = sp.Integer(0)
        leftover: list[sp.Expr] = []

        for term in sp.Add.make_args(expr):
            decomp = self._extract_dlambda_integral(term, upper)
            if decomp is None:
                leftover.append(term)
                continue
            coeff, body, var = decomp
            body_in_t = body.subs(var, merged_dummy)
            merged_integrand = merged_integrand + coeff * body_in_t

        out = sp.Integer(0)
        if merged_integrand != 0:
            integrand = sp.simplify(merged_integrand) * self.dLambda(merged_dummy)
            out = out + sp.Integral(integrand, (merged_dummy, 0, upper))
        for term in leftover:
            out = out + term
        return out

    def _extract_dlambda_integral(
        self, term: sp.Expr, upper: sp.Expr
    ) -> tuple[sp.Expr, sp.Expr, sp.Symbol] | None:
        """Decompose ``term = c · ∫_0^upper h(var) · dΛ(var) dvar``.

        Returns ``(c, h(var), var)`` or ``None`` if the term doesn't
        match. Handles ``term`` shaped as a bare ``Integral`` or a
        ``Mul`` of constants times an ``Integral``.
        """
        coeff_factors: list[sp.Expr] = []
        integral: sp.Integral | None = None
        if isinstance(term, sp.Integral):
            integral = term
        elif isinstance(term, sp.Mul):
            for f in term.args:
                if isinstance(f, sp.Integral) and integral is None:
                    integral = f
                else:
                    coeff_factors.append(f)
        else:
            return None
        if integral is None or len(integral.limits) != 1:
            return None
        var, lo, hi = integral.limits[0]
        if lo != 0 or hi != upper:
            return None
        body = sp.expand(integral.function)
        # Strip a single dLambda(var) factor.
        h = self._strip_dlambda(body, var)
        if h is None:
            return None
        coeff = sp.Mul(*coeff_factors) if coeff_factors else sp.Integer(1)
        return coeff, h, var

    def _strip_dlambda(self, body: sp.Expr, var: sp.Symbol) -> sp.Expr | None:
        """Return ``body / dΛ(var)`` if exactly one such factor is present."""
        target = self.dLambda(var)
        if body == target:
            return sp.Integer(1)
        if isinstance(body, sp.Mul):
            others = []
            stripped = False
            for f in body.args:
                if not stripped and f == target:
                    stripped = True
                    continue
                others.append(f)
            if stripped:
                return sp.Mul(*others) if others else sp.Integer(1)
        return None


@dataclass
class CoxModel:
    """Bundle of (RVs, parameter, score, score operator, estimand) for Cox PH.

    Convenience container: ``cox_ph_model(...)`` returns one of these so
    the user gets a single handle to all the pieces needed by the
    score-operator route. ``CoxModel.estimand`` is ready to feed into
    :func:`autoeif.derive` — it has both the score expression and the
    nuisance score operator wired so the engine dispatches to the
    score-operator driver.
    """

    Y: RV
    Delta: RV
    Z: RV
    theta: sp.Symbol
    score_operator: CoxScoreOperator
    score_expr: sp.Expr
    estimand: object  # EfficientScoreEstimand


def cox_ph_model(
    *,
    name_T: str = "Y",
    name_Delta: str = "Delta",
    name_Z: str = "Z",
    theta: Optional[sp.Symbol] = None,
    Lambda_name: str = "Lambda",
    L_name_prefix: str = "L",
) -> CoxModel:
    """Assemble the Cox proportional-hazards model in one call.

    Returns a :class:`CoxModel` whose ``.estimand`` field is an
    :class:`~autoeif.dsl.EfficientScoreEstimand` with both ``score_expr``
    and ``nuisance_score_operator`` populated. Pass it to
    :func:`autoeif.derive` to obtain the canonical efficient influence
    function in textbook form.

    Parameters
    ----------
    name_T : str
        Name for the observed event-time RV (default ``"Y"``).
    name_Delta : str
        Name for the event indicator RV (default ``"Delta"``).
    name_Z : str
        Name for the covariate RV (default ``"Z"``).
    theta : sp.Symbol, optional
        Regression parameter; if ``None``, a fresh ``θ`` symbol is
        created.
    Lambda_name : str
        Name of the cumulative-hazard SymPy Function.
    L_name_prefix : str
        Naming convention for the risk-set moments ``L_k(s, θ)``.

    Examples
    --------
    >>> import autoeif
    >>> cm = autoeif.tangent.operators.cox.cox_ph_model()
    >>> res = autoeif.derive(cm.estimand)
    >>> res.raw  # doctest: +SKIP
    Delta·(Z − L₁/L₀(Y)) − exp(θ Z)·∫_0^Y (Z − L₁/L₀)dΛ  divided by Ĩ
    """
    from ...dsl import EfficientScoreEstimand

    if theta is None:
        theta = sp.Symbol("theta", real=True)

    Y = RV(name_T, continuous=True)
    Delta = RV(name_Delta, continuous=False)
    Z = RV(name_Z, continuous=True)

    op = CoxScoreOperator(
        theta=theta,
        Y=Y,
        Delta=Delta,
        Z=Z,
        Lambda_name=Lambda_name,
        L_name_prefix=L_name_prefix,
    )

    Zsym, Ysym, Dsym = Z.symbol(), Y.symbol(), Delta.symbol()
    score_expr = Dsym * Zsym - Zsym * sp.exp(theta * Zsym) * op.Lambda(Ysym)

    estimand = EfficientScoreEstimand(
        parameter=theta,
        tangent_space=op.to_tangent_space(),
        score_expr=score_expr,
        nuisance_score_operator=op,
    )

    return CoxModel(
        Y=Y,
        Delta=Delta,
        Z=Z,
        theta=theta,
        score_operator=op,
        score_expr=score_expr,
        estimand=estimand,
    )


__all__ = ["CoxScoreOperator", "CoxModel", "cox_ph_model"]
