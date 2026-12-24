"""the dominated-path check positive control: ψ = ∫ f² along dominated paths, checked independently.

AutoEIF's dominated-path route returns φ(z) = 2[f(z) − ψ(F)]. This file checks
that answer WITHOUT AutoEIF's calculus: densities are concrete scipy objects,
paths are ``f_t = f(1 + t s)`` with bounded mean-zero scores, and every value
is an adaptive quadrature. The settings are fixed before any comparison:

* laws: Beta(2, 5) on [0, 1]; the mixture 0.3 N(−1, 0.5²) + 0.7 N(1.5, 1);
  Gamma(3, 1) -- three structurally different, nonconstant densities;
* scores: tanh(z) and cos(3z) recentred under each law, each used with both
  signs, plus their sum;
* step sizes t ∈ {±0.02, ±0.01, ±0.005}; ψ(F_t) is quadratic in t, so the
  central difference is exact and only quadrature error remains;
* tolerance: 1e-8 absolute plus 1e-7 relative (quadrature at epsabs=1e-13,
  epsrel=1e-12, an accuracy margin of five orders);
* mutations that must be rejected: 2f − ψ, f − ψ, 2(f − ψ) + 0.1, 2(f + ψ).

A separate control shows why the point-mass path is refused: replacing δ_z by
a bump of width λ gives a secant slope that grows like 1/λ as λ → 0.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
import sympy as sp
from scipy import integrate, stats

from autoeif import RV, Density, E, Estimand, derive
from autoeif.symbols import reset_registry

EPSABS, EPSREL = 1e-13, 1e-12
TOL_ABS, TOL_REL = 1e-8, 1e-7
STEPS = (0.02, 0.01, 0.005)

LAWS = {
    "beta(2,5)": (stats.beta(2, 5).pdf, 0.0, 1.0),
    "normal mixture": (lambda z: 0.3 * stats.norm(-1, 0.5).pdf(z)
                       + 0.7 * stats.norm(1.5, 1.0).pdf(z), -12.0, 14.0),
    "gamma(3,1)": (stats.gamma(3).pdf, 0.0, 60.0),
}


def _int(g, lo, hi):
    value, _err = integrate.quad(g, lo, hi, epsabs=EPSABS, epsrel=EPSREL, limit=400)
    return value


def _centred(raw, f, lo, hi):
    mean = _int(lambda z: raw(z) * f(z), lo, hi)
    return lambda z: raw(z) - mean


def _scores(f, lo, hi):
    a = _centred(np.tanh, f, lo, hi)
    b = _centred(lambda z: np.cos(3 * z), f, lo, hi)
    return {"tanh": a, "-tanh": lambda z: -a(z), "cos3": b, "-cos3": lambda z: -b(z),
            "tanh+cos3": lambda z: a(z) + b(z)}


def _psi_along(f, s, t, lo, hi):
    """ψ(F_t) for f_t = f(1 + t s), by quadrature."""
    return _int(lambda z: (f(z) * (1 + t * s(z))) ** 2, lo, hi)


def _autoeif_phi():
    """AutoEIF's dominated-path candidate as a numeric function of (f, ψ)."""
    reset_registry()
    Z = RV("Z", continuous=True)
    out = derive(Estimand(E(Density(Z))), path="dominated")
    from autoeif.symbols import MARGINAL_DENSITY, Expectation

    fz = MARGINAL_DENSITY[Z.symbol()]
    fstar, psi = sp.Symbol("fstar"), sp.Symbol("psi")
    expr = out.raw.replace(lambda e: isinstance(e, Expectation), lambda e: psi)
    expr = expr.xreplace({fz(sp.Symbol("Z_star", real=True)): fstar})
    expr = sp.simplify(expr / 2) * 2
    return out, sp.lambdify((fstar, psi), expr, "numpy")


@pytest.fixture(scope="module")
def phi_fn():
    out, fn = _autoeif_phi()
    return fn


def test_the_route_returns_the_published_form():
    out, fn = _autoeif_phi()
    # Two values pin a linear form a*f + b*psi; the published one is 2f - 2psi.
    assert fn(1.0, 0.0) == pytest.approx(2.0)
    assert fn(0.0, 1.0) == pytest.approx(-2.0)
    kinds = {c.kind for c in out.conditions}
    assert kinds == {"open_condition"}
    assert any("L2(F)" in c.statement for c in out.conditions)


@pytest.mark.parametrize("law", sorted(LAWS))
def test_the_derivative_along_dominated_paths_is_represented(law, phi_fn):
    f, lo, hi = LAWS[law]
    assert _int(f, lo, hi) == pytest.approx(1.0, abs=1e-9)
    psi = _int(lambda z: f(z) ** 2, lo, hi)
    phi = lambda z: phi_fn(f(z), psi)  # noqa: E731
    assert abs(_int(lambda z: phi(z) * f(z), lo, hi)) < TOL_ABS        # mean zero
    second = _int(lambda z: phi(z) ** 2 * f(z), lo, hi)
    third = _int(lambda z: f(z) ** 3, lo, hi)
    assert math.isfinite(second) and second == pytest.approx(4 * (third - psi ** 2), rel=1e-6)
    for name, s in _scores(f, lo, hi).items():
        assert abs(_int(lambda z: s(z) * f(z), lo, hi)) < TOL_ABS       # score is mean zero
        target = _int(lambda z: phi(z) * s(z) * f(z), lo, hi)          # <phi, s>
        analytic = 2 * _int(lambda z: f(z) ** 2 * s(z), lo, hi)        # 2 ∫ f² s
        assert target == pytest.approx(analytic, abs=TOL_ABS, rel=TOL_REL), name
        for t in STEPS:
            slope = (_psi_along(f, s, t, lo, hi) - _psi_along(f, s, -t, lo, hi)) / (2 * t)
            assert slope == pytest.approx(target, abs=TOL_ABS, rel=TOL_REL), (name, t)


MUTANTS = {
    "2f - psi": lambda fz, psi: 2 * fz - psi,
    "f - psi": lambda fz, psi: fz - psi,
    "2(f - psi) + 0.1": lambda fz, psi: 2 * (fz - psi) + 0.1,
    "2(f + psi)": lambda fz, psi: 2 * (fz + psi),
}


@pytest.mark.parametrize("mutant", sorted(MUTANTS))
def test_wrong_candidates_are_rejected(mutant):
    f, lo, hi = LAWS["normal mixture"]
    psi = _int(lambda z: f(z) ** 2, lo, hi)
    m = MUTANTS[mutant]
    mean = _int(lambda z: m(f(z), psi) * f(z), lo, hi)
    failures = 0 if abs(mean) < TOL_ABS else 1
    for s in _scores(f, lo, hi).values():
        slope = (_psi_along(f, s, 0.01, lo, hi) - _psi_along(f, s, -0.01, lo, hi)) / 0.02
        pair = _int(lambda z: m(f(z), psi) * s(z) * f(z), lo, hi)
        failures += abs(slope - pair) > TOL_ABS + TOL_REL * abs(slope)
    assert failures > 0, f"mutant {mutant} was not rejected"


def test_the_point_mass_path_diverges_while_the_dominated_one_does_not():
    """Smooth δ_z by a Gaussian bump b_λ of width λ. Then exactly

        [ψ((1−ε)F + ε b_λ) − ψ(F)]/ε = 2(1−ε)∫ f b_λ − (2−ε)ψ + ε ∫ b_λ²,

    and ∫ b_λ² = 1/(2√π λ). The excess over the influence-function value
    2(f(z0) − ψ) therefore grows like ε/(2√π λ) as λ → 0 (for a uniform bump the corresponding
    rate is ε/(2λ)): along the point-mass path itself (λ = 0) the
    secant is infinite, while along dominated paths it converges (above)."""
    f, lo, hi = LAWS["normal mixture"]
    psi = _int(lambda z: f(z) ** 2, lo, hi)
    z0, eps = 0.3, 1e-3
    excess = []
    for lam in (1e-2, 1e-3, 1e-4):
        bump = stats.norm(z0, lam).pdf
        pts = [z0 - 10 * lam, z0, z0 + 10 * lam]
        val, _ = integrate.quad(lambda z: ((1 - eps) * f(z) + eps * bump(z)) ** 2, lo, hi,
                                points=pts, epsabs=1e-14, epsrel=1e-12, limit=2000)
        slope = (val - psi) / eps
        excess.append(slope - 2 * (f(z0) - psi))
        assert excess[-1] == pytest.approx(eps / (2 * math.sqrt(math.pi) * lam), rel=0.1), lam
    assert excess[1] > 9 * excess[0] and excess[2] > 9 * excess[1]
