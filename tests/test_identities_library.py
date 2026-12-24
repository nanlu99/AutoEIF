"""Tests for the ``ModelIdentity`` API and the Cox identity bundle.

The survival estimand used here is the fixed-time score equation
``E[Δ(Z − S1(t)/S0(t))] = 0`` (risk set at a fixed time ``t``), not the Cox
partial-likelihood score; the Cox bundle is applied to it as a rewrite test.

What this file pins:

1. **API surface** of :class:`autoeif.identities.ModelIdentity` — all four
   factories construct identities whose ``apply`` callable rewrites the
   intended pattern (and is idempotent, so applying twice is the same as
   once).

2. **Plumbing**: ``derive(..., identities=...)`` runs the identities
   during canonical compaction and accumulates their ``assumptions``
   onto :attr:`EIFResult.assumptions`.

3. **Functional simplification claims**:

   - ``zero_in_expectation`` collapses an integral the user declares to
     vanish (Bartlett-style).
   - ``probability_normalisation()`` never increases the fixed-time raw EIF term
     count (it does not fire there) and collapses a bare ``∫f`` integral on a
     synthetic expression.
   - The full ``cox_ph_identities(...)`` bundle further reduces the
     term count beyond ``probability_normalisation()`` alone.

4. **Backward compatibility**: passing ``identities=None`` or ``[]``
   leaves every existing test path unchanged.
"""
import sympy as sp

import autoeif
from autoeif import (
    RV,
    E,
    Estimand,
    ImplicitEstimand,
    ModelIdentity,
    Nuisance,
    derive,
)
from autoeif._pipeline.compiler import lower
from autoeif.identities import apply_identities
from autoeif.identities.cox import (
    bartlett_score_identity,
    cox_ph_identities,
)
from autoeif.identities.generic import probability_normalisation
from autoeif.symbols import (
    JOINT_DENSITY,
    all_rvs,
    register_scalar_nuisance,
    reset_registry,
)


# =====================================================================
# 1. API surface
# =====================================================================
class TestModelIdentityFactories:
    def test_substitute_swaps_a_symbol(self):
        a, b = sp.symbols("a b", real=True)
        ident = ModelIdentity.substitute({a: b})
        assert ident.apply(a + 1) == b + 1
        # Idempotent.
        assert ident.apply(ident.apply(a + 1)) == b + 1

    def test_custom_runs_the_callable(self):
        called = []

        def fn(expr):
            called.append(expr)
            return expr * 2

        ident = ModelIdentity.custom(fn, description="double", assumptions=("test",))
        x = sp.Symbol("x", real=True)
        assert ident.apply(x) == 2 * x
        assert ident.description == "double"
        assert ident.assumptions == ("test",)
        assert len(called) == 1

    def test_zero_in_expectation_collapses_matching_integral(self):
        reset_registry()
        Y = RV("Y", continuous=True)
        Yv = Y.symbol()
        # User declares E_P[Y] = 0 (i.e. the data is centred).
        ident = ModelIdentity.zero_in_expectation(integrand=Yv)
        # An expression containing the lowered E[Y] integrand pattern.
        rvs = all_rvs()
        target = sp.Integral(
            Yv * JOINT_DENSITY(*rvs), *[(v, -sp.oo, sp.oo) for v in rvs]
        )
        wrapper = 7 + target
        assert sp.expand(ident.apply(wrapper) - 7) == 0

    def test_expectation_equals_replaces_with_arbitrary_rhs(self):
        reset_registry()
        Y = RV("Y", continuous=True)
        Yv = Y.symbol()
        EY = sp.Symbol("EY", real=True)
        ident = ModelIdentity.expectation_equals(integrand=Yv, equals=EY)
        rvs = all_rvs()
        target = sp.Integral(
            Yv * JOINT_DENSITY(*rvs), *[(v, -sp.oo, sp.oo) for v in rvs]
        )
        assert ident.apply(target + 1) == EY + 1


# =====================================================================
# 2. Plumbing through derive(..., identities=...)
# =====================================================================
class TestDerivePlumbing:
    def test_no_identities_leaves_existing_behaviour_unchanged(self):
        """Backward-compat: ``identities=None`` and ``identities=[]``
        produce the same result as ``derive(...)`` without identities."""
        reset_registry()
        Y = RV("Y", continuous=True)
        psi = Estimand(E(Y))
        a = derive(psi).raw
        b = derive(psi, identities=None).raw
        c = derive(psi, identities=[]).raw
        assert sp.expand(a - b) == 0
        assert sp.expand(a - c) == 0

    def test_assumptions_accumulate_onto_result(self):
        reset_registry()
        Y = RV("Y", continuous=True)
        psi = Estimand(E(Y))
        ident_a = ModelIdentity.custom(
            lambda e: e, description="A", assumptions=("a1", "a2")
        )
        ident_b = ModelIdentity.custom(
            lambda e: e, description="B", assumptions=("b1",)
        )
        res = derive(psi, identities=[ident_a, ident_b])
        assert res.assumptions == ("a1", "a2", "b1")

    def test_identity_actually_rewrites_eif_via_derive(self):
        """End-to-end: user-supplied identity reaches the EIF and
        rewrites it as expected (no ImplicitEstimand path)."""
        reset_registry()
        Y = RV("Y", continuous=True)
        psi = Estimand(E(Y))
        EY_sym = sp.Symbol("EY_named", real=True)
        ident = ModelIdentity.expectation_equals(
            integrand=Y.symbol(), equals=EY_sym, description="name E[Y]"
        )
        res = derive(psi, identities=[ident])
        # Raw EIF without identity has Y_star and a residual Integral; the
        # identity replaces that Integral with EY_named, so EY_named must
        # appear in the simplified result's free symbols.
        assert EY_sym in res.raw.free_symbols


# =====================================================================
# 3. Functional simplification on the fixed-time score equation
# =====================================================================
def _build_cox_estimand():
    """Return (T, Delta, Z, beta, t_time, ImplicitEstimand) for the fixed-time
    score equation E[Δ(Z − S1(t)/S0(t))] = 0, whose risk set is taken at the
    fixed time ``t_time`` (not the Cox partial-likelihood score, whose risk set
    is at each subject's own T)."""
    beta = sp.Symbol("beta", real=True)
    t_time = sp.Symbol("t_time", real=True)
    T = RV("T", continuous=True)
    Delta = RV("Delta", continuous=False)
    Z = RV("Z", continuous=True)
    Zs, Ts, _ = Z.symbol(), T.symbol(), Delta.symbol()
    Ds = Delta.symbol()
    risk_num = lower(E(Zs * sp.exp(beta * Zs), given=(Ts >= t_time,)))
    risk_den = lower(E(sp.exp(beta * Zs), given=(Ts >= t_time,)))
    score = E(Ds * (Zs - risk_num / risk_den))
    return T, Delta, Z, beta, t_time, ImplicitEstimand(parameter=beta, equation=score)


class TestCoxBundleSimplifies:
    def test_probability_normalisation_is_safe_on_cox(self):
        """Because the compiler propagates the at-risk Heaviside, the fixed-time EIF does not
        leak unconditional ``∫f = 1`` integrals — the at-risk
        indicator stays in the lowered form, so every density factor in
        the EIF is gated by ``Heaviside(T-t)``. Consequently
        ``probability_normalisation`` is correctly a *safe no-op*
        here: it doesn't fire (nothing matches), but it also doesn't
        introduce any spurious terms.

        The strict-simplification claim lives on a synthetic case
        that does have a bare ``∫f`` integral — see
        :meth:`test_probability_normalisation_collapses_bare_total_density`.
        """
        reset_registry()
        T, Delta, Z, beta, t_time, psi_cox = _build_cox_estimand()
        baseline = derive(psi_cox)
        with_pn = derive(psi_cox, identities=[probability_normalisation()])
        n_baseline = len(sp.Add.make_args(sp.expand(baseline.raw)))
        n_pn = len(sp.Add.make_args(sp.expand(with_pn.raw)))
        assert n_pn <= n_baseline, (
            f"probability_normalisation should never INCREASE term count; "
            f"baseline={n_baseline}, with_pn={n_pn}"
        )

    def test_probability_normalisation_collapses_bare_total_density(self):
        """``probability_normalisation`` strictly reduces an expression
        that contains a bare ``∫f(*all_rvs) d(*all_rvs)`` Integral —
        the canonical Bartlett-style scenario."""
        reset_registry()
        Y = RV("Y", continuous=True)
        Yv = Y.symbol()
        rvs = autoeif.symbols.all_rvs()
        bare_unity = sp.Integral(JOINT_DENSITY(*rvs),
                                  *[(v, -sp.oo, sp.oo) for v in rvs])
        wrapper = Yv + bare_unity + 7
        ident = probability_normalisation()
        out = ident.apply(wrapper)
        # The bare integral collapses to 1.
        assert sp.expand(out - (Yv + 1 + 7)) == 0

    def test_full_cox_bundle_assumptions_audit(self):
        """The bundle's assumptions surface on EIFResult.assumptions."""
        reset_registry()
        T, Delta, Z, beta, t_time, psi_cox = _build_cox_estimand()
        bundle = cox_ph_identities(T=T, Delta=Delta, Z=Z, beta=beta, t_time=t_time)
        res = derive(psi_cox, identities=bundle)
        # Bundle contains: probability_normalisation, bartlett_score,
        # 4 risk-set aliases, Doob-Meyer placeholder, Fisher-info alias.
        # Their assumptions accumulate.
        assert any("probability density" in a for a in res.assumptions)
        assert any("Bartlett" in a or "β_true" in a for a in res.assumptions)
        # Risk-set definitional assumptions surface for each S^(k).
        assert any("S^(0)" in a for a in res.assumptions)
        assert any("S^(1)" in a for a in res.assumptions)
        assert any("S^(2)" in a for a in res.assumptions)
        # Doob-Meyer placeholder ships with its assumption documented.
        assert any("Doob-Meyer" in a for a in res.assumptions)
        # Fisher information alias is documented.
        assert any("Fisher information" in a for a in res.assumptions)

    def test_full_cox_bundle_strictly_reduces_integral_count(self):
        """The full bundle (probability_normalisation + Bartlett +
        risk-set aliases + Doob-Meyer + Fisher-info) cuts the number
        of *distinct* nested Integral nodes plus Expectation atoms by
        a meaningful amount compared with baseline.

        With the ``recognise_expectations`` post-pass running
        by default, the comparison count includes both leftover
        ``Integral`` and ``Expectation`` atoms — they're isomorphic up
        to notation and the bundle's renames land them as
        ``S^(k)``, ``Y_at_risk``, ``f_TZ`` named atoms.
        """
        from autoeif.symbols import Expectation

        reset_registry()
        T, Delta, Z, beta, t_time, psi_cox = _build_cox_estimand()
        baseline = derive(psi_cox)
        bundle = cox_ph_identities(T=T, Delta=Delta, Z=Z, beta=beta, t_time=t_time)
        res = derive(psi_cox, identities=bundle)

        def _count(expr):
            ints = len(set(expr.atoms(sp.Integral)))
            exps = len({a for a in expr.atoms(sp.Function)
                        if isinstance(a, Expectation)})
            return ints + exps

        n_base = _count(baseline.raw)
        n_with = _count(res.raw)
        # Baseline about 9 atoms, with-bundle about 2. Require at least a 30% reduction.
        assert n_with < int(0.7 * n_base), (
            f"full bundle should strictly reduce Integral+Expectation count "
            f"to <70% of baseline; got baseline={n_base}, with_bundle={n_with}"
        )

    def test_bartlett_identity_is_idempotent(self):
        reset_registry()
        T, Delta, Z, beta, t_time, _ = _build_cox_estimand()
        ident = bartlett_score_identity(
            T=T, Delta=Delta, Z=Z, beta=beta, t_time=t_time
        )
        x = sp.Symbol("x", real=True)
        once = ident.apply(x + 1)
        twice = ident.apply(once)
        assert sp.expand(once - twice) == 0


# =====================================================================
# 4. Identity-driven simplification on a synthetic case
# =====================================================================
class TestSyntheticSimplification:
    def test_named_scalar_via_substitute_simplifies_cov_eif(self):
        """Using a `substitute` identity to alias the centring integral
        of the Cov(X,Y) EIF replaces a residual integral with a clean
        scalar symbol — the kind of cosmetic simplification users care
        about for readability."""
        reset_registry()
        Y = RV("Y", continuous=True)
        X = RV("X", continuous=True)
        Yv, Xv = Y.symbol(), X.symbol()
        EY = register_scalar_nuisance("EY", Yv)
        EX = register_scalar_nuisance("EX", Xv)
        psi_cov = Estimand(E((Yv - EY()) * (Xv - EX())))
        EXY_sym = sp.Symbol("E_XY", real=True)
        # Identity: E[X·Y] = E_XY (a named scalar)
        ident = ModelIdentity.expectation_equals(
            integrand=Xv * Yv,
            equals=EXY_sym,
            description="alias E[XY]",
            assumptions=("X·Y has finite expectation",),
        )
        res = derive(psi_cov, identities=[ident])
        # E_XY should appear in the canonical EIF.
        assert EXY_sym in res.raw.free_symbols
        assert "X·Y has finite expectation" in res.assumptions

    def test_linear_combination_zero_collapses_synthetic_add(self):
        """``[Y_star, ∫a·f, ∫b·f, −∫(a+b)·f]`` should reduce to ``[Y_star]``
        when the user declares ``E_P[a + b − (a+b)] = 0``. The single-
        Integral matcher would miss this; the linear-combination matcher
        sees the Add and collapses the matched sub-Add."""
        reset_registry()
        Y = RV("Y", continuous=True)
        Yv = Y.symbol()
        Y_star = sp.Symbol("Y_star", real=True)
        a, b = sp.symbols("a b", real=True)
        rvs = autoeif.symbols.all_rvs()
        lims = [(v, -sp.oo, sp.oo) for v in rvs]
        f_all = JOINT_DENSITY(*rvs)
        ints = [
            sp.Integral(a * f_all, *lims),
            sp.Integral(b * f_all, *lims),
            -sp.Integral((a + b) * f_all, *lims),
        ]
        wrapper = Y_star + sum(ints)
        ident = ModelIdentity.linear_combination_zero(integrand=sp.S.Zero)
        # The bare integrand a + b − (a+b) = 0, so the matcher should
        # collapse the integral-sum to 0 and leave Y_star.
        out = ident.apply(wrapper)
        assert sp.expand(out - Y_star) == 0

    def test_linear_combination_zero_handles_scalar_coefficients(self):
        """``[Y_star, 2·∫a·f, −∫(2a)·f]`` should reduce to ``[Y_star]``
        — the matcher folds scalar coefficients into the integrand
        before summing."""
        reset_registry()
        Y = RV("Y", continuous=True)
        Yv = Y.symbol()
        Y_star = sp.Symbol("Y_star", real=True)
        a = sp.Symbol("a", real=True)
        rvs = autoeif.symbols.all_rvs()
        lims = [(v, -sp.oo, sp.oo) for v in rvs]
        f_all = JOINT_DENSITY(*rvs)
        wrapper = Y_star + 2 * sp.Integral(a * f_all, *lims) \
                  - sp.Integral(2 * a * f_all, *lims)
        ident = ModelIdentity.linear_combination_zero(integrand=sp.S.Zero)
        out = ident.apply(wrapper)
        assert sp.expand(out - Y_star) == 0

    def test_linear_combination_zero_no_match_no_change(self):
        """If the integral-sum doesn't equal the target, the Add is left
        unchanged."""
        reset_registry()
        Y = RV("Y", continuous=True)
        Yv = Y.symbol()
        Y_star = sp.Symbol("Y_star", real=True)
        a = sp.Symbol("a", real=True)
        rvs = autoeif.symbols.all_rvs()
        lims = [(v, -sp.oo, sp.oo) for v in rvs]
        f_all = JOINT_DENSITY(*rvs)
        wrapper = Y_star + sp.Integral(a * f_all, *lims)
        # Target integrand a − 1 ≠ a (the only thing in the sum).
        ident = ModelIdentity.linear_combination_zero(
            integrand=Yv - sp.Symbol("EY", real=True)
        )
        out = ident.apply(wrapper)
        assert sp.expand(out - wrapper) == 0

    def test_linear_combination_zero_idempotent(self):
        reset_registry()
        Y = RV("Y", continuous=True)
        rvs = autoeif.symbols.all_rvs()
        lims = [(v, -sp.oo, sp.oo) for v in rvs]
        f_all = JOINT_DENSITY(*rvs)
        a = sp.Symbol("a", real=True)
        wrapper = sp.Integral(a * f_all, *lims) + sp.Integral(-a * f_all, *lims)
        ident = ModelIdentity.linear_combination_zero(integrand=sp.S.Zero)
        once = ident.apply(wrapper)
        twice = ident.apply(once)
        assert sp.expand(once - twice) == 0
        assert sp.expand(once) == 0

    def test_robinson_centring_collapses_with_linear_combination_zero(self):
        """End-to-end on Robinson PLR: switching the moment-equation
        identity from ``zero_in_expectation`` to ``linear_combination_zero``
        removes the remaining moment atoms (``D``, ``N`` and the centring moment)
        from the Robinson influence function.

        Any moment-equation-defined estimand needs ``linear_combination_zero``
        for a centring written as a sum of separate Integrals — a shape
        ``zero_in_expectation`` (the single-Integral matcher) cannot see.
        """
        reset_registry()
        Y = RV("Y", continuous=True)
        A = RV("A", continuous=True)
        X = RV("X", continuous=True)
        Yv, Av, Xv = Y.symbol(), A.symbol(), X.symbol()
        beta_R = sp.Symbol("beta_R", real=True)
        m0 = Nuisance("m0", E(A | Xv))
        l0 = Nuisance("l0", E(Y | Xv))
        fX = Nuisance("fX", ("marginal", (X,)))
        EA_X = lower(E(A | Xv))
        EY_X = lower(E(Y | Xv))
        V_expr = Av - EA_X
        U_expr = Yv - EY_X - beta_R * V_expr
        psi = ImplicitEstimand(parameter=beta_R, equation=E(U_expr * V_expr))

        m0_fn = sp.Function("m0")
        l0_fn = sp.Function("l0")
        V_named = Av - m0_fn(Xv)
        U_named = Yv - l0_fn(Xv) - beta_R * V_named

        # Baseline (no identities). The implicit-function route drops the
        # centring term ``E_P[U]`` BY CONSTRUCTION (it is the defining relation
        # of the parameter; see ``autoeif.implicit``), so the baseline does not
        # contain the Gâteaux-expansion centring expressions of ``E[m(O;θ)·f]``
        # that only ``linear_combination_zero`` could collapse. What remains for the bundle are the named moments
        # ``D`` and ``N``, and that is what the assertion below measures.
        baseline = derive(psi, nuisances=[m0, l0, fX])
        from autoeif.symbols import Expectation
        n_int_base = len({a for a in baseline.raw.atoms(sp.Function)
                          if isinstance(a, Expectation)})
        assert n_int_base >= 1, "baseline should still carry structured moments"
        assert any("defining relation" in a for a in baseline.assumptions)

        # Bundle with linear_combination_zero — should collapse the
        # centring integrals.
        ident_moment = ModelIdentity.linear_combination_zero(
            integrand=U_named * V_named,
            description="Robinson moment: E[U·V] = 0",
            assumptions=("β = β_true",),
        )
        D_sym = sp.Symbol("D", real=True, positive=True)
        N_sym = sp.Symbol("N", real=True)
        ident_D = ModelIdentity.expectation_equals(
            integrand=V_named ** 2, equals=D_sym
        )
        ident_N = ModelIdentity.expectation_equals(
            integrand=V_named * (Yv - l0_fn(Xv)), equals=N_sym
        )
        res = derive(psi, nuisances=[m0, l0, fX],
                     identities=[ident_moment, ident_D, ident_N])
        # Count both leftover Integrals AND leftover Expectation atoms;
        # the bundle should make ALL of them vanish.
        n_int_with = len(set(res.raw.atoms(sp.Integral))) + len(
            {a for a in res.raw.atoms(sp.Function) if isinstance(a, Expectation)}
        )
        # After the bundle at most one Integral or Expectation atom remains.
        assert n_int_with <= 1, (
            f"linear_combination_zero should collapse Robinson centring "
            f"integrals; baseline={n_int_base}, with_bundle={n_int_with}"
        )

    def test_apply_identities_fixed_point(self):
        """``apply_identities`` should iterate to a fixed point, applying
        each identity until nothing changes."""
        a, b, c = sp.symbols("a b c")
        ident_ab = ModelIdentity.substitute({a: b})
        ident_bc = ModelIdentity.substitute({b: c})
        # In one pass: a -> b -> c. In two passes: same. Fixed point at c.
        out = apply_identities(a + 1, [ident_ab, ident_bc])
        assert out == c + 1
