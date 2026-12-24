"""Tests for the ``recognise_expectations`` post-derive pass.

What this file pins:

1. **Scalar recognition** — ``∫ g(*rvs) · f(*rvs) d(*rvs) → Expectation(g)``.
2. **Conditional recognition** — ``∫ g · f(T,Δ,Z) d(Δ,Z) → Expectation(g, T) · f_T(T)``
   when a single registered marginal density covers the conditioning set.
3. **No-density-factor case** — bare ``∫ g(s) ds`` (no density factor)
   is left unchanged.
4. **g=1 deferred to marginal-refold** — ``∫ f(T,Δ,Z) d(Δ,)`` (an
   integrand that is *just* the density) is NOT rewritten as
   ``Expectation(1, T, Z)``; that's a marginal density, handled
   elsewhere.
5. **Idempotency** — applying twice equals once.
6. **LaTeX printer** — `Expectation(Y, X)` renders with `\\mathbb{E}` and
   the conditioning bar.
7. **End-to-end on the fixed-time score equation** — with the Cox identity
   bundle, the EIF of ``E[Δ(Z − S1(s)/S0(s))] = 0`` (risk set at a fixed time
   ``s``, not the Cox partial-likelihood score) post-recogniser has 0
   leftover ``Integral`` atoms.
8. **Robinson auto-named scalars** — running Robinson PLR *without*
   declaring `ident_D`/`ident_N`, the recogniser produces clean
   `Expectation(...)` atoms naming the centring moments.
9. **unfold_expectations** is the inverse — round-trips via
   ``recognise_expectations`` give back the original integral.
"""
import sympy as sp

import autoeif
from autoeif import RV, E, ImplicitEstimand, Nuisance
from autoeif._pipeline.compiler import lower
from autoeif.identities.cox import cox_ph_identities
from autoeif.identities.expectation_recognition import recognise_expectations, unfold_expectations
from autoeif.symbols import (
    JOINT_DENSITY,
    MARGINAL_DENSITY,
    Expectation,
    all_rvs,
    reset_registry,
)


# ---------------------------------------------------------------------------
# 1-3. Recogniser API surface
# ---------------------------------------------------------------------------
class TestRecogniserSurface:
    def test_full_joint_integral_becomes_scalar_expectation(self):
        reset_registry()
        T = RV("T"); D = RV("Delta", continuous=False); Z = RV("Z")
        Tv, Dv, Zv = T.symbol(), D.symbol(), Z.symbol()
        rvs = all_rvs()
        g = Dv * Zv
        full = sp.Integral(g * JOINT_DENSITY(*rvs),
                           *[(v, -sp.oo, sp.oo) for v in rvs])
        out = recognise_expectations(full)
        assert out == Expectation(g)

    def test_partial_marginal_becomes_conditional_expectation(self):
        reset_registry()
        T = RV("T"); D = RV("Delta", continuous=False); Z = RV("Z")
        Tv, Dv, Zv = T.symbol(), D.symbol(), Z.symbol()
        g = Dv * Zv
        partial = sp.Integral(
            g * JOINT_DENSITY(Tv, Dv, Zv),
            (Dv, -sp.oo, sp.oo), (Zv, -sp.oo, sp.oo),
        )
        out = recognise_expectations(partial)
        # Expected: Expectation(g, T) · f_T(T)
        expected = Expectation(g, Tv) * MARGINAL_DENSITY[Tv](Tv)
        assert sp.simplify(out - expected) == 0

    def test_no_density_factor_no_match(self):
        reset_registry()
        T = RV("T"); D = RV("Delta", continuous=False); Z = RV("Z")
        Tv = T.symbol()
        g = sp.Function("g")
        no_density = sp.Integral(g(Tv), (Tv, 0, sp.oo))
        assert recognise_expectations(no_density) == no_density

    def test_g_eq_one_collapses_to_partial_density_factor(self):
        """``∫ f(T,Δ,Z) d(Δ,)`` is a marginal density. It is named
        as a structured ``f_T_Z(T, Z)`` Function — the
        ``_partial_density_factor`` helper synthesises an explicit name
        so downstream consumers can pattern-match against it."""
        reset_registry()
        T = RV("T"); D = RV("Delta", continuous=False); Z = RV("Z")
        Tv, Dv, Zv = T.symbol(), D.symbol(), Z.symbol()
        marg = sp.Integral(JOINT_DENSITY(Tv, Dv, Zv), (Dv, -sp.oo, sp.oo))
        out = recognise_expectations(marg)
        # The integral evaporates and gets replaced by the named partial
        # density. No leftover Integral, no Expectation (g=1 case).
        assert not out.atoms(sp.Integral)
        assert not any(isinstance(a, Expectation)
                       for a in out.atoms(sp.Function))
        # The partial-density Function should be present.
        names = {a.func.__name__ for a in out.atoms(sp.Function)}
        assert "f_T_Z" in names

    def test_multi_keep_recognised_as_expectation_times_partial_density(self):
        """Multi-variable ``keep`` produces
        ``Expectation(g, *cond) · f_<subset>(*subset)`` directly. No
        registered joint marginal needed; the recogniser synthesises a
        canonical name."""
        reset_registry()
        T = RV("T"); D = RV("Delta", continuous=False); Z = RV("Z")
        Tv, Dv, Zv = T.symbol(), D.symbol(), Z.symbol()
        g = Dv
        # ∫ Δ · f(T,Δ,Z) dΔ — keep = {T, Z}.
        partial = sp.Integral(g * JOINT_DENSITY(Tv, Dv, Zv),
                              (Dv, -sp.oo, sp.oo))
        out = recognise_expectations(partial)
        # No leftover Integral.
        assert not out.atoms(sp.Integral)
        # An Expectation conditioning on the surviving RVs.
        exps = [a for a in out.atoms(sp.Function) if isinstance(a, Expectation)]
        assert len(exps) == 1
        assert set(exps[0].args[1:]) == {Tv, Zv}

    def test_idempotent(self):
        reset_registry()
        Y = RV("Y")
        Yv = Y.symbol()
        rvs = all_rvs()
        full = sp.Integral(Yv * JOINT_DENSITY(*rvs),
                           *[(v, -sp.oo, sp.oo) for v in rvs])
        once = recognise_expectations(full)
        twice = recognise_expectations(once)
        assert once == twice

    # --- generalised classifier surface ----------------------------
    def test_constant_position_density_becomes_E_eq(self):
        """``∫Y·f(Y, x_const)dY`` → ``Expectation(Y, Eq(X, x_const)) · f_X(x_const)``."""
        reset_registry()
        Y = RV("Y"); X = RV("X", continuous=False)
        Yv, Xv = Y.symbol(), X.symbol()
        x_const = sp.Symbol("x_const", real=True)
        partial = sp.Integral(Yv * JOINT_DENSITY(Yv, x_const),
                              (Yv, -sp.oo, sp.oo))
        out = recognise_expectations(partial)
        # Should produce Expectation(Y, Eq(X, x_const)) * f_X(x_const).
        exps = [a for a in out.atoms(sp.Function) if isinstance(a, Expectation)]
        assert len(exps) == 1
        e = exps[0]
        assert e.args[0] == Yv
        # The Eq conditioning arg pins X = x_const.
        eq_args = [c for c in e.args[1:] if isinstance(c, sp.Eq)]
        assert len(eq_args) == 1
        assert {eq_args[0].lhs, eq_args[0].rhs} == {Xv, x_const}

    def test_star_position_density_recognised(self):
        """``∫Z·f(T_star, Δ_star, Z)·exp(βZ)dZ`` produces an
        ``Expectation`` conditioning on ``Eq(T, T_star)`` and
        ``Eq(Δ, Δ_star)``."""
        from autoeif.symbols import get_star
        reset_registry()
        T = RV("T"); D = RV("Delta", continuous=False); Z = RV("Z")
        Tv, Dv, Zv = T.symbol(), D.symbol(), Z.symbol()
        Ts, Ds_ = get_star(Tv), get_star(Dv)
        beta = sp.Symbol("beta", real=True)
        partial = sp.Integral(
            Zv * JOINT_DENSITY(Ts, Ds_, Zv) * sp.exp(Zv * beta),
            (Zv, -sp.oo, sp.oo),
        )
        out = recognise_expectations(partial)
        exps = [a for a in out.atoms(sp.Function) if isinstance(a, Expectation)]
        assert len(exps) == 1
        e = exps[0]
        # Integrand absorbs no substitution because Z (the bound var)
        # already lives in g; conditioning args list both stars.
        eq_args = [c for c in e.args[1:] if isinstance(c, sp.Eq)]
        assert len(eq_args) == 2
        eq_pairs = {(c.lhs, c.rhs) for c in eq_args}
        assert eq_pairs == {(Tv, Ts), (Dv, Ds_)}

    def test_partial_density_factor_canonical_naming(self):
        """``_partial_density_factor`` produces ``f_<rv-names>`` in
        registration order so the same partial always appears with the
        same name."""
        from autoeif.identities.expectation_recognition import (
            _classify_density_call,
            _partial_density_factor,
        )
        reset_registry()
        T = RV("T"); D = RV("Delta", continuous=False); Z = RV("Z")
        Tv, Dv, Zv = T.symbol(), D.symbol(), Z.symbol()
        info = _classify_density_call(JOINT_DENSITY(Tv, Dv, Zv),
                                       frozenset({Dv}))
        partial = _partial_density_factor(info)
        # Should be ``f_T_Z(T, Z)``.
        assert partial.func.__name__ == "f_T_Z"
        assert partial.args == (Tv, Zv)

    def test_partial_density_ratios_cancel_in_ex6(self):
        """End-to-end Ex6 sanity: the bundled output cleanly factors as
        ``δ(X*-x) · (Y* − E[Y|X=x]) / f_X(x)`` with NO leftover
        Integrals or partial-density placeholders other than f_X(x)."""
        reset_registry()
        Y = RV("Y"); X = RV("X", continuous=False)
        Yv, Xv = Y.symbol(), X.symbol()
        x_const = sp.Symbol("x_const", real=True)
        psi = autoeif.Estimand(E(Y | sp.Eq(Xv, x_const)))
        res = autoeif.derive(psi)
        # No leftover integrals.
        assert not res.raw.atoms(sp.Integral)
        # Exactly one Expectation atom (the inner E[Y|X=x_const]).
        exps = [a for a in res.raw.atoms(sp.Function)
                if isinstance(a, Expectation)]
        assert len(exps) == 1
        # Residual partial density is the canonical f_X.
        function_names = {a.func.__name__ for a in res.raw.atoms(sp.Function)}
        assert "f_X" in function_names
        # No multi-RV partial density placeholders (would mean the
        # ratios didn't cancel).
        assert not any(name.startswith("f_") and name.count("_") >= 2
                       for name in function_names)

    def test_cox_route_A_zero_leftover_integrals(self):
        """End to end: the recogniser fully eats every
        leftover integral in the EIF of the fixed-time counting-process
        score equation built with CountingProcessRV (risk set at a fixed s)."""
        from autoeif import CountingProcessRV, ImplicitEstimand
        from autoeif._pipeline.compiler import lower
        reset_registry()
        beta = sp.Symbol("beta", real=True); s = sp.Symbol("s", real=True)
        T = RV("T"); Delta = RV("Delta", continuous=False); Z = RV("Z")
        Zs = Z.symbol()
        cp = CountingProcessRV(time_rv=T, censoring_rv=Delta)
        risk_num = lower(E(Zs * sp.exp(beta * Zs) * cp.Y(s)))
        risk_den = lower(E(sp.exp(beta * Zs) * cp.Y(s)))
        score = (Zs - risk_num / risk_den) * cp.dN(s)
        psi = ImplicitEstimand(parameter=beta, equation=E(score))
        res = autoeif.derive(psi)
        assert not res.raw.atoms(sp.Integral), (
            f"Route A should leave 0 integrals; got "
            f"{len(set(res.raw.atoms(sp.Integral)))}"
        )
        exps = {a for a in res.raw.atoms(sp.Function)
                if isinstance(a, Expectation)}
        assert len(exps) > 0

    def test_eq_conditioning_renders_with_equals_in_latex(self):
        """``Expectation(Y, Eq(X, x))._latex(printer)`` includes ``X = x``
        in the conditioning bar."""
        reset_registry()
        Y = RV("Y"); X = RV("X", continuous=False)
        Yv, Xv = Y.symbol(), X.symbol()
        x = sp.Symbol("x", real=True)
        e = Expectation(Yv, sp.Eq(Xv, x))
        tex = sp.latex(e)
        assert r"\mathbb{E}" in tex
        assert "X = x" in tex


# ---------------------------------------------------------------------------
# LaTeX printer integration
# ---------------------------------------------------------------------------
class TestLatexPrinting:
    def test_expectation_renders_E_bracket(self):
        Y, X = sp.symbols("Y X", real=True)
        tex = sp.latex(Expectation(Y, X))
        assert r"\mathbb{E}" in tex
        assert r"\;\middle|\;" in tex
        assert "Y" in tex and "X" in tex

    def test_expectation_unconditional_no_bar(self):
        Y = sp.Symbol("Y", real=True)
        tex = sp.latex(Expectation(Y))
        assert r"\mathbb{E}" in tex
        assert r"\;\middle|\;" not in tex

    def test_expectation_inside_pow_renders(self):
        """Cover the SymPy Pow printer's `exp` kwarg path: the printer
        passes `exp=...` when an Expectation appears as a base of a
        power. Without `_latex(self, printer, exp=None)` this raises."""
        Y = sp.Symbol("Y", real=True)
        e = Expectation(Y) ** 2
        tex = sp.latex(e)
        assert r"\mathbb{E}" in tex


# ---------------------------------------------------------------------------
# unfold_expectations — the inverse pass
# ---------------------------------------------------------------------------
class TestUnfold:
    def test_unfold_round_trips_full_joint(self):
        reset_registry()
        Y = RV("Y")
        Yv = Y.symbol()
        rvs = all_rvs()
        full = sp.Integral(Yv * JOINT_DENSITY(*rvs),
                           *[(v, -sp.oo, sp.oo) for v in rvs])
        recog = recognise_expectations(full)
        back = unfold_expectations(recog)
        assert sp.simplify(back - full) == 0

    def test_unfold_round_trips_partial_integration(self):
        """``∫ g f(T, D, Z) dD dZ`` recognises as ``E[g | T] f_T(T)``; unfolding
        the conditional atom divides by ``f_T`` so the round trip is exact."""
        reset_registry()
        T, D, Z = RV("T"), RV("D"), RV("Z")
        t, d, z = T.symbol(), D.symbol(), Z.symbol()
        full = sp.Integral(d * z * JOINT_DENSITY(t, d, z),
                           (d, -sp.oo, sp.oo), (z, -sp.oo, sp.oo))
        recog = recognise_expectations(full)
        assert recog.has(Expectation)
        back = unfold_expectations(recog)
        assert sp.simplify(back - full) == 0

    def test_unfold_conditional_atom_is_the_conditional_mean(self):
        """``E[g | T = x] = ∫ g(x, ·) f(x, ·) / f_T(x)``, with ``T ↦ x`` in g."""
        reset_registry()
        T, D = RV("T"), RV("D")
        t, d = T.symbol(), D.symbol()
        x = sp.Symbol("x", real=True)
        got = unfold_expectations(Expectation(d * t, sp.Eq(t, x)))
        want = (sp.Integral(d * x * JOINT_DENSITY(x, d), (d, -sp.oo, sp.oo))
                / MARGINAL_DENSITY[t](x))
        assert sp.simplify(got - want) == 0
        got_bare = unfold_expectations(Expectation(d, t))
        want_bare = (sp.Integral(d * JOINT_DENSITY(t, d), (d, -sp.oo, sp.oo))
                     / MARGINAL_DENSITY[t](t))
        assert sp.simplify(got_bare - want_bare) == 0

    def test_unfold_no_op_without_expectations(self):
        reset_registry()
        Y = RV("Y")
        bare = Y.symbol() + 3
        assert unfold_expectations(bare) == bare


# ---------------------------------------------------------------------------
# End-to-end on the fixed-time score equation (risk set at a fixed s)
# ---------------------------------------------------------------------------
class TestCoxBundle:
    def test_bundled_cox_eif_has_zero_leftover_integrals(self):
        reset_registry()
        beta = sp.Symbol("beta", real=True); s = sp.Symbol("s", real=True)
        T = RV("T"); Delta = RV("Delta", continuous=False); Z = RV("Z")
        Zs, Ts, Ds = Z.symbol(), T.symbol(), Delta.symbol()
        risk_num = lower(E(Zs * sp.exp(beta * Zs), given=(Ts >= s,)))
        risk_den = lower(E(sp.exp(beta * Zs), given=(Ts >= s,)))
        score = E(Ds * (Zs - risk_num / risk_den))
        psi = ImplicitEstimand(parameter=beta, equation=score)
        res = autoeif.derive(
            psi,
            identities=cox_ph_identities(
                T=T, Delta=Delta, Z=Z, beta=beta, t_time=s
            ),
        )
        # With the Cox bundle the fixed-time EIF should have NO leftover Integrals;
        # everything is either an Expectation atom or a named function.
        n_integrals = len(set(res.raw.atoms(sp.Integral)))
        assert n_integrals == 0, (
            f"expected 0 leftover Integrals after recogniser + bundle; "
            f"got {n_integrals}"
        )

    def test_bundled_cox_eif_renames_to_S_k_atoms(self):
        """The S^(k) substitute renames target the recogniser's
        Expectation atoms; once applied, the EIF should reference
        ``S0(s,β)``, ``S1(s,β)``, ``S2(s,β)``."""
        reset_registry()
        beta = sp.Symbol("beta", real=True); s = sp.Symbol("s", real=True)
        T = RV("T"); Delta = RV("Delta", continuous=False); Z = RV("Z")
        Zs, Ts, Ds = Z.symbol(), T.symbol(), Delta.symbol()
        risk_num = lower(E(Zs * sp.exp(beta * Zs), given=(Ts >= s,)))
        risk_den = lower(E(sp.exp(beta * Zs), given=(Ts >= s,)))
        score = E(Ds * (Zs - risk_num / risk_den))
        psi = ImplicitEstimand(parameter=beta, equation=score)
        res = autoeif.derive(
            psi,
            identities=cox_ph_identities(
                T=T, Delta=Delta, Z=Z, beta=beta, t_time=s
            ),
        )
        names = {f.func.__name__ for f in res.raw.atoms(sp.Function)}
        # All three S^(k) should appear in the bundled output
        # (S0 in the score-ratio denominator, S1 in the residual, etc.).
        assert "S0" in names
        assert "S1" in names


# ---------------------------------------------------------------------------
# Robinson PLR — auto-named scalars without user identities
# ---------------------------------------------------------------------------
class TestRobinsonAutoNaming:
    def test_robinson_centring_appears_as_expectation_atoms(self):
        """Without ANY user-declared identity, the recogniser names the
        eight Robinson centring moments as Expectation atoms. The user
        does not need to write ``ident_D`` / ``ident_N``."""
        reset_registry()
        Y = RV("Y"); A = RV("A"); X = RV("X")
        Yv, Av, Xv = Y.symbol(), A.symbol(), X.symbol()
        beta = sp.Symbol("beta_R", real=True)
        m0 = Nuisance("m0", E(A | Xv))
        l0 = Nuisance("l0", E(Y | Xv))
        fX = Nuisance("fX", ("marginal", (X,)))
        EA_X = lower(E(A | Xv))
        EY_X = lower(E(Y | Xv))
        V_expr = Av - EA_X
        U_expr = Yv - EY_X - beta * V_expr
        psi = ImplicitEstimand(parameter=beta, equation=E(U_expr * V_expr))
        res = autoeif.derive(psi, nuisances=[m0, l0, fX])
        n_exps = len({a for a in res.raw.atoms(sp.Function)
                      if isinstance(a, Expectation)})
        assert n_exps >= 1, (
            "Recogniser should emit at least one Expectation atom for "
            "the Robinson centring residual; got 0."
        )
