"""The stochastic interventional mediation target under an exponential tilt.

Díaz & Hejazi (2020), Theorem 1 with the tilt of Lemma 2 / Example 2: for
``O = (W, A, Z, Y)`` with a binary exposure ``A``,

    θ(δ) = ∫ Σ_a m(a, z, w) g_δ(a | w) p(z, w) dν(z, w),
    g_δ(1 | w) = ε g(1 | w) / (ε g(1 | w) + g(0 | w)),   ε = exp(δ),

with ``m(a, z, w) = E[Y | A = a, Z = z, W = w]`` and ``g(a | w) = P(A = a | W = w)``.
The tilt is written THROUGH ``g``, so a path that fluctuates ``g`` fluctuates
``g_δ`` too -- the P-dependence that gives Lemma 2's treatment-law block.

Three things live here, each used by the typed kind
``stochastic_mediation_tilt``, by its DSL lift and by the benchmark:

* :func:`stochastic_mediation_target` -- the PRODUCTION builder: the functional
  written on the generic joint density, arguments in the registry's order;
* :func:`mediation_definitions` -- the source's named objects ``m, g, e, phi``
  as :class:`autoeif.conditional_closure.NuisanceDefinition`, stated from
  Díaz & Hejazi (2020) (``e(a, z, w) = P(A = a | Z, W)``, ``phi(a, w) = E[m(a, Z, W) | W]``);
* :func:`mediation_target_integrand` -- Theorem 1's integrand, the target the
  closure recognises ``θ`` by.
"""
from __future__ import annotations

from typing import List, Optional, Sequence

import sympy as sp

__all__ = ["stochastic_mediation_target", "mediation_definitions",
           "mediation_target_integrand", "MEDIATION_NUISANCES",
           "transported_mediation_definitions", "TRANSPORT_NUISANCES",
           "transported_mediation_target"]

#: The four named objects, in the order the typed kind reports them.
MEDIATION_NUISANCES = ("m", "g", "e", "phi")


def _sym(v):
    return v.symbol() if hasattr(v, "symbol") else v


def stochastic_mediation_target(Y, A, Z, W, eps, order: Optional[Sequence] = None):
    """``Estimand(θ(δ))`` on the generic joint density ``f``.

    ``order`` is the registry's coordinate order (the joint density's argument
    order); by default the registry is read. ``eps`` is ``ε = exp δ`` (a positive
    number or a positive symbol).
    """
    from .dsl import Estimand
    from .symbols import JOINT_DENSITY, all_rvs

    f = JOINT_DENSITY
    Ys, As, Zs, Ws = (_sym(v) for v in (Y, A, Z, W))
    names = [s.name for s in (order or all_rvs())]
    if sorted(names) != sorted(s.name for s in (Ys, As, Zs, Ws)):
        raise ValueError(f"the registry holds {names}; the target needs exactly "
                         f"{[s.name for s in (Ys, As, Zs, Ws)]}")
    Yp = sp.Symbol(f"{Ys.name}prime", real=True)
    Zp = sp.Symbol(f"{Zs.name}prime", real=True)

    def dens(**vals):
        return f(*[vals[n] for n in names])

    def p_azw(a):
        return sp.Integral(dens(**{Ys.name: Yp, As.name: a, Zs.name: Zs, Ws.name: Ws}),
                           (Yp, -sp.oo, sp.oo))

    def m(a):
        return sp.Integral(Ys * dens(**{Ys.name: Ys, As.name: a, Zs.name: Zs, Ws.name: Ws}),
                           (Ys, -sp.oo, sp.oo)) / p_azw(a)

    def p_aw(a):
        return sp.Integral(sp.Integral(dens(**{Ys.name: Yp, As.name: a, Zs.name: Zp,
                                               Ws.name: Ws}), (Yp, -sp.oo, sp.oo)),
                           (Zp, -sp.oo, sp.oo))

    p_zw = p_azw(0) + p_azw(1)
    p_w = p_aw(0) + p_aw(1)
    g1, g0 = p_aw(1) / p_w, p_aw(0) / p_w
    gd1 = eps * g1 / (eps * g1 + g0)
    gd0 = g0 / (eps * g1 + g0)
    psi = sp.Integral(sp.Integral((m(0) * gd0 + m(1) * gd1) * p_zw, (Zs, -sp.oo, sp.oo)),
                      (Ws, -sp.oo, sp.oo))
    return Estimand(psi)


def mediation_definitions(Y, A, Z, W) -> List:
    """The source's ``m, g, e, phi`` as definitions over these coordinates
    (level first, then the history in the order written here)."""
    from .conditional_closure import NuisanceDefinition

    Ys, As, Zs, Ws = (_sym(v) for v in (Y, A, Z, W))
    lv = {n: sp.Symbol(f"{n}_level", real=True) for n in MEDIATION_NUISANCES}
    return [NuisanceDefinition("m", Ys, (Zs, Ws), ((As, lv["m"]),), (lv["m"],)),
            NuisanceDefinition("g", As, (Ws,), (), (lv["g"],), "pmf"),
            NuisanceDefinition("e", As, (Zs, Ws), (), (lv["e"],), "pmf"),
            NuisanceDefinition("phi", sp.Function("m")(lv["phi"]), (Ws,), (), (lv["phi"],))]


def mediation_target_integrand(Z, W, eps) -> sp.Expr:
    """Theorem 1's integrand ``Σ_a m(a, Z, W) g_δ(a | W)``."""
    Zs, Ws = _sym(Z), _sym(W)
    g, m = sp.Function("g"), sp.Function("m")
    den = eps * g(1, Ws) + g(0, Ws)
    return (m(1, Zs, Ws) * eps * g(1, Ws) + m(0, Zs, Ws) * g(0, Ws)) / den


#: Rudolph, Williams & Díaz (2024)'s named objects for the transported
#: interventional effect, in the order the typed kind reports them.
TRANSPORT_NUISANCES = ("b", "c", "t", "g", "q", "r", "e", "u", "ubar", "v", "vbar")


def transported_mediation_definitions(S, W, A, Z, M, Y, a1=1, a0=0, *, target_level=0,
                                      source_level=1, theta="theta_T") -> List:
    """The source's named objects as definitions over these coordinates.

    The population is always a FIXED level, never a parameter and never
    dropped: ``b`` is the SOURCE population's outcome regression (``S = 1``);
    ``g, q, r, e`` and every pseudo-outcome live in the TARGET population
    (``S = 0``); the selection model ``c`` and ``t = P(S)`` are pooled. ``u``
    and ``v`` hold one coordinate (a parameter of the definition, read off the
    matched call) while averaging the other under its own law -- the product
    measure of Rudolph, Williams & Díaz's cross-world integrand::

        u(z, w)  = E[b(a', z, M, w) | S=0, A=a*, W=w]      z held
        ubar(w)  = E[u(Z, W) | S=0, A=a', W=w]
        v(m, w)  = E[b(a', Z, m, w) | S=0, A=a', W=w]      m held
        vbar(w)  = E[v(M, W) | S=0, A=a*, W=w]
        theta_T  = E[ubar(W) | S=0]                        (= E[vbar(W) | S=0], Fubini)

    ``P(A = a | S = 0)`` is registered as AUXILIARY: it is Bayes' rule's
    denominator for an atom conditioning on the arm, not one of the source's objects, and
    it must cancel. The pmf of ``M`` given ``(A, W, S = 0)`` is NOT
    registered: it and ``e`` would both factor the head ``f_{S,W,A,M}``.
    """
    from .conditional_closure import NuisanceDefinition as ND

    Ss, Ws, As, Zs, Ms, Ys = (_sym(v) for v in (S, W, A, Z, M, Y))
    lv = {n: sp.Symbol(f"{n}_level", real=True)
          for n in ("b", "c", "t", "g", "q", "r", "e", "u", "v", "g_pop")}
    s0, s1 = sp.Integer(target_level), sp.Integer(source_level)
    a1, a0 = sp.Integer(a1), sp.Integer(a0)
    b, u, v = sp.Function("b"), sp.Function("u"), sp.Function("v")
    return [
        ND("b", Ys, (Zs, Ms, Ws), ((Ss, s1), (As, lv["b"])), (lv["b"],)),
        ND("c", Ss, (As, Zs, Ms, Ws), (), (lv["c"],), "pmf"),
        ND("t", Ss, (), (), (lv["t"],), "pmf"),
        ND("g", As, (Ws,), ((Ss, s0),), (lv["g"],), "pmf"),
        ND("q", Zs, (As, Ws), ((Ss, s0),), (lv["q"],), "pmf"),
        ND("r", Zs, (As, Ms, Ws), ((Ss, s0),), (lv["r"],), "pmf"),
        ND("e", As, (Ms, Ws), ((Ss, s0),), (lv["e"],), "pmf"),
        ND("u", b(a1, lv["u"], Ms, Ws), (Ws,), ((Ss, s0), (As, a0)), (lv["u"],)),
        ND("ubar", u(Zs, Ws), (Ws,), ((Ss, s0), (As, a1))),
        ND("v", b(a1, Zs, lv["v"], Ws), (Ws,), ((Ss, s0), (As, a1)), (lv["v"],)),
        ND("vbar", v(Ms, Ws), (Ws,), ((Ss, s0), (As, a0))),
        ND(theta, sp.Function("ubar")(Ws), (), ((Ss, s0),)),
        ND("g_pop", As, (), ((Ss, s0),), (lv["g_pop"],), "pmf", auxiliary=True),
    ]


def transported_mediation_target(S, W, A, Z, M, Y, a1=1, a0=0,
                                 order: Optional[Sequence] = None):
    """``Estimand(θ^T)`` on the generic joint density ``f``: Rudolph, Williams &
    Díaz (2024), Theorem 2's functional,

        θ^T = ∫ b(a', z, m, w) q(z | a', w, S=0) p(m | a*, w, S=0) p(w | S=0) dν,

    with ``b`` the SOURCE population's regression (``S = 1``) and every other
    factor the TARGET population's (``S = 0``). ``p(w | S = 0)`` divides by
    ``P(S = 0)`` -- θ^T is a parameter of the law GIVEN ``S = 0``; without the
    division the functional is ``P(S = 0) θ^T``. ``order`` is the registry's
    coordinate order (the joint density's argument order); by default the
    registry is read. Bound variables are ``<name>prime``.
    """
    from .dsl import Estimand
    from .symbols import JOINT_DENSITY, all_rvs

    f = JOINT_DENSITY
    Ss, Ws, As, Zs, Ms, Ys = (_sym(v) for v in (S, W, A, Z, M, Y))
    names = [x.name for x in (order or all_rvs())]
    want = [x.name for x in (Ss, Ws, As, Zs, Ms, Ys)]
    if sorted(names) != sorted(want):
        raise ValueError(f"the registry holds {names}; the target needs exactly {want}")
    if {int(a1), int(a0)} != {0, 1}:
        raise ValueError("the two arms a' and a* must be the two levels 0 and 1")
    a1, a0 = sp.Integer(a1), sp.Integer(a0)
    Yp, Zp, Mp = (sp.Symbol(f"{x.name}prime", real=True) for x in (Ys, Zs, Ms))
    oo = sp.oo

    def dens(**vals):
        return f(*[vals[n] for n in names])

    def p5(s, a, z, m):
        """the density of (S = s, W, A = a, Z = z, M = m)."""
        return sp.Integral(dens(**{Ss.name: s, Ws.name: Ws, As.name: a, Zs.name: z,
                                   Ms.name: m, Ys.name: Yp}), (Yp, -oo, oo))

    b = (sp.Integral(Ys * dens(**{Ss.name: 1, Ws.name: Ws, As.name: a1, Zs.name: Zs,
                                  Ms.name: Ms, Ys.name: Ys}), (Ys, -oo, oo))
         / p5(1, a1, Zs, Ms))
    p_w_a1 = sp.Integral(sp.Integral(p5(0, a1, Zp, Mp), (Zp, -oo, oo)), (Mp, -oo, oo))
    p_w_a0 = sp.Integral(sp.Integral(p5(0, a0, Zp, Mp), (Zp, -oo, oo)), (Mp, -oo, oo))
    q_z = sp.Integral(p5(0, a1, Zs, Mp), (Mp, -oo, oo)) / p_w_a1
    p_m = sp.Integral(p5(0, a0, Zp, Ms), (Zp, -oo, oo)) / p_w_a0
    t_s0 = sp.Integral(p_w_a1 + p_w_a0, (Ws, -oo, oo))
    p_w0 = (p_w_a1 + p_w_a0) / t_s0
    psi = sp.Integral(sp.Integral(sp.Integral(b * q_z * p_m * p_w0, (Zs, -oo, oo)),
                                  (Ms, -oo, oo)), (Ws, -oo, oo))
    return Estimand(psi)
