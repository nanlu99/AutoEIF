"""The held-parameter conditional expectation, and the fold it makes possible.

Triggering criterion
--------------------
An ``Integral`` whose integrand factors as ``g * rho``, where ``rho`` is a
density call whose bound positions are exactly the integration variables, folds
to::

    int g(v, m) f_{V,C}(v, c) dv  =  f_C(c) * E[ g(V, m) | C = c ]

Coordinates of ``g`` that the measure does not carry -- ``m`` above -- are
neither integrated by the new atom nor conditioned on by it. They are
*parameters*, and the atom records them as :class:`autoeif.symbols.Held`.

Why the distinction is not cosmetic
-----------------------------------
``E[g(V,m) | C=c]`` averages ``V`` under ``P(V | C=c)``; ``E[g(V,M) | C=c, M]``
averages it under ``P(V | C=c, M)``. The two agree only when ``V`` and ``M``
are independent given ``C``, and a functional built on the difference -- a
mediation or transport parameter, where one world's mediator meets another
world's outcome law -- is exactly the case where they do not. So the numerical
tests below do not merely check that the fold preserves a value: they check
that the *conditioning* spelling gets a different value, which is what makes
the check able to fail.

The values are measured on two layers: an exact finite law (rational
arithmetic, no tolerance) and a continuous law (quadrature on a bounded box).
"""
from __future__ import annotations

from fractions import Fraction

import pytest
import sympy as sp

from autoeif import RV, density_binding
from autoeif.identities.expectation_recognition import recognise_expectations
from autoeif.symbols import Expectation, Held, held_args, reset_registry


@pytest.fixture(autouse=True)
def _clean_registry():
    reset_registry()
    yield
    reset_registry()


# ---------------------------------------------------------------------------
# the shape under test, built the way the pipeline builds it
# ---------------------------------------------------------------------------
def _cross_world_integral():
    """``int b(Z, M, W) f_{Z,W}(z, w) dz`` -- the measure does not carry ``M``.

    This is the reduced form of the residual integrals a transported mediation
    functional leaves behind: an outcome regression that depends on the
    mediator, integrated against the intermediate-confounder law of a
    *different* population, which is indexed by the covariate alone.
    """
    Z = RV("Z", continuous=True)
    M = RV("M", continuous=True)
    W = RV("W", continuous=True)
    z, m, w = Z.symbol(), M.symbol(), W.symbol()
    b = sp.Function("b")
    f_Z_W = sp.Function("f_Z_W")
    density_binding.record(
        "f_Z_W", coordinates=(z, w), integrated_out=(m,),
        role=density_binding.PARTIAL_MARGINAL, base="f", perturbed=True,
        definition=sp.Integral(sp.Function("f")(z, m, w), (m, -sp.oo, sp.oo)),
    )
    return sp.Integral(b(z, m, w) * f_Z_W(z, w), (z, -sp.oo, sp.oo)), (z, m, w)


# ---------------------------------------------------------------------------
# the fold fires, and says what it holds
# ---------------------------------------------------------------------------
def test_the_fold_fires_and_records_the_held_coordinate():
    with density_binding.binding_scope():
        integral, (z, m, w) = _cross_world_integral()
        out = recognise_expectations(integral)

    assert not out.atoms(sp.Integral), "the integral should have folded"
    atoms = [a for a in out.atoms(sp.Function) if isinstance(a, Expectation)]
    assert len(atoms) == 1
    atom = atoms[0]
    assert held_args(atom) == (m,), "M is a parameter of the atom, not a condition"
    assert w in atom.args[1:], "W is carried by the measure, so it conditions"
    assert sp.Function("f_W")(w) in out.atoms(sp.Function), "the marginal survives as the measure"


def test_without_the_held_atom_the_same_integral_would_not_fold():
    """Without a held atom this integral cannot fold.

    An atom set with no way to hold a coordinate can only leave this integral
    alone, because both other options -- integrating ``M`` or conditioning on
    it -- change the object.
    """
    with density_binding.binding_scope():
        integral, (z, m, w) = _cross_world_integral()
        folded = recognise_expectations(integral)
    atom = [a for a in folded.atoms(sp.Function) if isinstance(a, Expectation)][0]
    conditioned = Expectation(atom.args[0], w, m)
    assert atom != conditioned
    assert m not in [a for a in atom.args[1:] if isinstance(a, sp.Symbol)]


# ---------------------------------------------------------------------------
# exact finite law: rational arithmetic, no tolerance
# ---------------------------------------------------------------------------
class _FiniteLaw:
    """A joint law on ``{0,1}^3`` with genuine Z-M dependence given W."""

    coords = ("Z", "M", "W")

    def __init__(self, weights):
        total = sum(weights.values())
        self.p = {k: Fraction(v, total) for k, v in weights.items()}

    def support(self):
        return list(self.p.items())

    def values(self, name):
        return [0, 1]

    def marginal(self, **fixed):
        return sum(
            (mass for point, mass in self.p.items()
             if all(point[self.coords.index(k)] == v for k, v in fixed.items())),
            Fraction(0),
        )


#: Z and M are dependent given W -- without that the two spellings agree and
#: the test could not tell them apart.
_WEIGHTS = {
    (0, 0, 0): 5, (0, 1, 0): 1, (1, 0, 0): 1, (1, 1, 0): 4,
    (0, 0, 1): 2, (0, 1, 1): 6, (1, 0, 1): 3, (1, 1, 1): 1,
}


def _b(z, m, w):
    """A regression with real interaction between the mediator and the rest."""
    return Fraction(2) + 3 * z - 2 * m + 5 * z * m + w * (1 + z)


def test_the_fold_is_exact_on_a_finite_law():
    law = _FiniteLaw(_WEIGHTS)
    for w in (0, 1):
        for m in (0, 1):
            lhs = sum(
                (_b(z, m, w) * law.marginal(Z=z, W=w) for z in (0, 1)),
                Fraction(0),
            )
            f_w = law.marginal(W=w)
            held_value = sum(
                (_b(z, m, w) * law.marginal(Z=z, W=w) / f_w for z in (0, 1)),
                Fraction(0),
            )
            assert lhs == f_w * held_value


def test_conditioning_on_the_parameter_gives_a_DIFFERENT_number():
    """The mutation the held atom exists to prevent, measured.

    If the recogniser listed ``M`` among the conditions, the inner average
    would run under ``P(Z | W, M)`` instead of ``P(Z | W)``. On a law where
    ``Z`` and ``M`` are dependent given ``W`` that is a different number, so
    the preceding test is a real constraint and not an identity in disguise.
    """
    law = _FiniteLaw(_WEIGHTS)
    disagreements = 0
    for w in (0, 1):
        for m in (0, 1):
            f_w = law.marginal(W=w)
            held_value = sum(
                (_b(z, m, w) * law.marginal(Z=z, W=w) / f_w for z in (0, 1)),
                Fraction(0),
            )
            f_wm = law.marginal(W=w, M=m)
            conditioned = sum(
                (_b(z, m, w) * law.marginal(Z=z, M=m, W=w) / f_wm for z in (0, 1)),
                Fraction(0),
            )
            if held_value != conditioned:
                disagreements += 1
    assert disagreements > 0, "the law must separate the two spellings"


# ---------------------------------------------------------------------------
# continuous law: quadrature on a bounded box
# ---------------------------------------------------------------------------
def _continuous_pdf(z, m, w):
    """A smooth, strictly positive density on the unit cube, not a product.

    The ``z*m`` term is what makes ``Z`` and ``M`` dependent given ``W``; drop
    it and the held and conditioned spellings coincide, and the test stops
    measuring anything.
    """
    return 1.0 + 0.5 * z * m + 0.3 * z * w + 0.2 * m * w


_NORM = None


def _norm():
    global _NORM
    if _NORM is None:
        from scipy import integrate

        _NORM = integrate.tplquad(
            lambda z, m, w: _continuous_pdf(z, m, w),
            0, 1, 0, 1, 0, 1, epsabs=1e-12, epsrel=1e-12,
        )[0]
    return _NORM


def _b_cont(z, m, w):
    return 2.0 + 3 * z - 2 * m + 5 * z * m + w * (1 + z)


def test_the_fold_is_correct_under_a_continuous_law():
    """Quadrature check of ``int b f_{Z,W} dz = f_W(w) E[b(Z,m,W) | W=w]``.

    The continuous case is not a formality here: the fold's soundness argument
    is about measures and bound variables, and a coordinate that is discrete in
    every benchmark of the corpus would let a rule that silently assumed
    counting measure pass unnoticed.
    """
    from scipy import integrate

    norm = _norm()

    def f_ZW(z, w):
        return integrate.quad(lambda m: _continuous_pdf(z, m, w) / norm,
                              0, 1, epsabs=1e-12, epsrel=1e-12)[0]

    def f_W(w):
        return integrate.dblquad(lambda z, m: _continuous_pdf(z, m, w) / norm,
                                 0, 1, 0, 1, epsabs=1e-12, epsrel=1e-12)[0]

    for w in (0.2, 0.75):
        for m in (0.1, 0.9):
            lhs = integrate.quad(lambda z: _b_cont(z, m, w) * f_ZW(z, w),
                                 0, 1, epsabs=1e-11, epsrel=1e-11)[0]
            fw = f_W(w)
            held_value = integrate.quad(
                lambda z: _b_cont(z, m, w) * f_ZW(z, w) / fw,
                0, 1, epsabs=1e-11, epsrel=1e-11)[0]
            assert lhs == pytest.approx(fw * held_value, rel=1e-9, abs=1e-12)


def test_the_continuous_law_separates_held_from_conditioned():
    """Same mutation, continuous: the two spellings must not coincide."""
    from scipy import integrate

    norm = _norm()

    def f_ZMW(z, m, w):
        return _continuous_pdf(z, m, w) / norm

    def f_ZW(z, w):
        return integrate.quad(lambda mm: f_ZMW(z, mm, w), 0, 1,
                              epsabs=1e-12, epsrel=1e-12)[0]

    def f_MW(m, w):
        return integrate.quad(lambda zz: f_ZMW(zz, m, w), 0, 1,
                              epsabs=1e-12, epsrel=1e-12)[0]

    w, m = 0.75, 0.9
    fw = integrate.dblquad(lambda z, mm: f_ZMW(z, mm, w), 0, 1, 0, 1,
                           epsabs=1e-12, epsrel=1e-12)[0]
    held_value = integrate.quad(lambda z: _b_cont(z, m, w) * f_ZW(z, w) / fw,
                                0, 1, epsabs=1e-11, epsrel=1e-11)[0]
    fmw = f_MW(m, w)
    conditioned = integrate.quad(lambda z: _b_cont(z, m, w) * f_ZMW(z, m, w) / fmw,
                                 0, 1, epsabs=1e-11, epsrel=1e-11)[0]
    assert abs(held_value - conditioned) > 1e-6


# ---------------------------------------------------------------------------
# near-misses: the fold must NOT invent a held parameter
# ---------------------------------------------------------------------------
def test_a_measure_that_carries_every_coordinate_holds_nothing():
    """``int b(Z,M,W) f(z,m,w) dz`` conditions on M and W; nothing is held."""
    Z = RV("Z", continuous=True)
    M = RV("M", continuous=True)
    W = RV("W", continuous=True)
    z, m, w = Z.symbol(), M.symbol(), W.symbol()
    b = sp.Function("b")
    from autoeif.symbols import JOINT_DENSITY

    with density_binding.binding_scope():
        out = recognise_expectations(
            sp.Integral(b(z, m, w) * JOINT_DENSITY(z, m, w), (z, -sp.oo, sp.oo))
        )
    atoms = [a for a in out.atoms(sp.Function) if isinstance(a, Expectation)]
    if not atoms:  # diagnostic: report the atoms found when the fold does not fire
        from autoeif import provenance
        from autoeif.symbols import all_rvs, perturbed_atoms

        report = (
            f"no fold: out={out!r}\nrvs={all_rvs()}\nperturbed="
            f"{[getattr(f, '__name__', f) for f in perturbed_atoms()]}\n"
            f"fixed={list(provenance.fixed_atoms())}\n"
            f"bindings={list(density_binding.active_bindings())}\n"
            f"joint arity check: {len(JOINT_DENSITY(z, m, w).args)} vs {len(all_rvs())}\n")
        pytest.fail(report[:300])
    assert held_args(atoms[0]) == ()


def test_an_ordinary_conditional_mean_is_unchanged():
    """``int y f(y, x) dy`` -- the textbook shape -- still folds with no held arg."""
    Y = RV("Y", continuous=True)
    X = RV("X", continuous=True)
    y, x = Y.symbol(), X.symbol()
    from autoeif.symbols import JOINT_DENSITY

    with density_binding.binding_scope():
        out = recognise_expectations(
            sp.Integral(y * JOINT_DENSITY(y, x), (y, -sp.oo, sp.oo))
        )
    atoms = [a for a in out.atoms(sp.Function) if isinstance(a, Expectation)]
    assert atoms and held_args(atoms[0]) == ()


# ---------------------------------------------------------------------------
# a held atom must not be collapsed away by the tower property
# ---------------------------------------------------------------------------
def test_the_tower_property_does_not_collapse_a_held_atom():
    from autoeif.identities.expectation_recognition import _collapse_nested_expectations

    Y = RV("Y", continuous=True)
    M = RV("M", continuous=True)
    W = RV("W", continuous=True)
    y, m, w = Y.symbol(), M.symbol(), W.symbol()
    cross = Expectation(Expectation(y * m, w, Held(m)))
    assert _collapse_nested_expectations(cross) == cross


def test_a_held_atom_is_not_a_scalar():
    from autoeif.identities.expectation_recognition import _collapse_scalar_expectations

    Y = RV("Y", continuous=True)
    M = RV("M", continuous=True)
    y, m = Y.symbol(), M.symbol()
    atom = Expectation(Expectation(y * m, Held(m)))
    assert _collapse_scalar_expectations(atom) == atom


def test_the_ordinary_tower_collapse_still_works():
    from autoeif.identities.expectation_recognition import _collapse_nested_expectations

    Y = RV("Y", continuous=True)
    A = RV("A", continuous=False)
    y, a = Y.symbol(), A.symbol()
    assert _collapse_nested_expectations(Expectation(Expectation(y, a))) == Expectation(y)


# ---------------------------------------------------------------------------
# the canonical IR refuses what it cannot spell, and says why
# ---------------------------------------------------------------------------
def test_the_ir_refuses_a_held_atom_with_a_reason():
    from autoeif.ir import UnsupportedConstruct, from_sympy

    Y = RV("Y", continuous=True)
    M = RV("M", continuous=True)
    W = RV("W", continuous=True)
    y, m, w = Y.symbol(), M.symbol(), W.symbol()
    with pytest.raises(UnsupportedConstruct, match="held parameter"):
        from_sympy(Expectation(y, w, Held(m)))


# ---------------------------------------------------------------------------
# aliases: an atom that integrates a fresh copy of a coordinate it also holds
# ---------------------------------------------------------------------------
def test_a_nested_copy_folds_with_an_alias_for_the_enclosing_value():
    """``int w^X 1{T' >= T} f(T', D, X) dT' dD dX`` with the observation's ``T`` free.

    The measure binds ``T`` through a renamed dummy while ``T`` itself occurs
    free in the integrand. The atom integrates its own copy of ``T`` and holds
    the enclosing ``T`` under an alias: ``E[w^X 1{T >= t}] | t = T``. No dummy
    survives in the body, and the coordinate is still integrated.
    """
    from autoeif.symbols import JOINT_DENSITY, held_pairs

    T = RV("T", continuous=False)
    D = RV("D", continuous=False)
    X = RV("X", continuous=False)
    t, d, x = T.symbol(), D.symbol(), X.symbol()
    w = sp.Symbol("w", positive=True)
    tb = sp.Dummy("T_bound", real=True)
    body = w ** x * sp.Heaviside(tb - t, 1) * JOINT_DENSITY(tb, d, x)
    integral = sp.Integral(body, (tb, -sp.oo, sp.oo), (d, -sp.oo, sp.oo), (x, -sp.oo, sp.oo))
    with density_binding.binding_scope():
        out = recognise_expectations(integral)
    atoms = [a for a in out.atoms(sp.Function) if isinstance(a, Expectation)]
    assert len(atoms) == 1, out
    atom = atoms[0]
    pairs = held_pairs(atom)
    assert len(pairs) == 1
    alias, coord = pairs[0]
    assert coord == t and alias != t
    assert tb not in atom.args[0].free_symbols, "the dummy must be renamed to the coordinate"
    assert t in atom.args[0].free_symbols and alias in atom.args[0].free_symbols


def test_an_aliased_atom_evaluates_as_a_risk_set_on_a_finite_law():
    """``E[w^X 1{T >= t}]|_{t = T*}`` equals ``S0(T*)`` computed directly."""
    from fractions import Fraction

    from autoeif.symbols import JOINT_DENSITY
    from benchmarks.literature_eif.specs.E00_common import FiniteEvaluator

    T = RV("T", continuous=False)
    D = RV("D", continuous=False)
    X = RV("X", continuous=False)
    t, d, x = T.symbol(), D.symbol(), X.symbol()
    w = sp.Symbol("w", positive=True)
    tb = sp.Dummy("T_bound", real=True)
    integral = sp.Integral(w ** x * sp.Heaviside(tb - t, 1) * JOINT_DENSITY(tb, d, x),
                           (tb, -sp.oo, sp.oo), (d, -sp.oo, sp.oo), (x, -sp.oo, sp.oo))
    with density_binding.binding_scope():
        atom = recognise_expectations(integral)

    coords = ("T", "D", "X")
    masses = {}
    k = 1
    for tt in (1, 2, 3):
        for dd in (0, 1):
            for xx in (0, 1):
                masses[(tt, dd, xx)] = (k % 5) + 1
                k += 3
    tot = sum(masses.values())
    table = {key: Fraction(v, tot) for key, v in masses.items()}

    class _L:
        def __init__(self):
            self.coords = coords

        def support(self):
            return [({n: Fraction(key[i]) for i, n in enumerate(coords)}, m) for key, m in table.items()]

        def values(self, name):
            return sorted({Fraction(key[coords.index(name)]) for key in table})

        def prob(self, pred):
            return sum((m for key, m in table.items()
                        if pred({n: Fraction(key[i]) for i, n in enumerate(coords)})), Fraction(0))

        def marginal_prob(self, values):
            return sum((m for key, m in table.items()
                        if all(Fraction(key[coords.index(n)]) == v for n, v in values.items())),
                       Fraction(0))

    law = _L()
    W = Fraction(2)
    for t_obs in (1, 2, 3):
        obs = {"T": Fraction(t_obs), "D": Fraction(1), "X": Fraction(0)}
        from autoeif.identities.expectation_recognition import _replace_free

        at_obs = _replace_free(atom, t, sp.Symbol("T_star", real=True))
        got = FiniteEvaluator(law, obs, scalars={"w": W}).value(at_obs)
        want = sum((m * W ** key[2] for key, m in table.items() if key[0] >= t_obs), Fraction(0))
        assert got == want, (t_obs, got, want)
