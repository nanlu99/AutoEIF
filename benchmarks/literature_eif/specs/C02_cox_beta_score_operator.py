"""C02 — Cox beta via the score-operator / efficient-score route.

The contrast case for C01. Same target, different public surface, and it is
the surface that can actually express the problem: instead of handing AutoEIF a
moment equation and asking it to differentiate through a ratio of expectations,
this route hands it the four operator equations of the textbook derivation

    B a(x)          = delta a(y) - e^{theta z} int_{[0,y]} a dLambda      (score operator)
    B* elldot(s)    = L1(s, theta)                                        (adjoint)
    (B*B)^{-1} a(s) = a(s)/L0(s, theta)                                   (information inverse)
    elltilde        = elldot - B (B*B)^{-1} B* elldot                     (projection)

and lets it compose them. ``autoeif.tangent.operators.cox_ph_model()`` builds
exactly that; ``autoeif.derive`` dispatches to the score-operator path because
the estimand carries a non-``None`` ``nuisance_score_operator``.

Entry surface
-------------
``dsl``. ``CoxScoreOperator`` is exported from ``autoeif`` itself;
``cox_ph_model`` lives in ``autoeif.tangent.operators``, a module with no
leading underscore that names it in its own ``__all__``. Nothing private is
touched. (C01 is also stated on the public surface; see
``specs/C01_cox_beta_ift``.)

The numerical half, and the one thing that had to be pinned
-----------------------------------------------------------
Psi(P) = beta is defined implicitly, as the root of the population
partial-likelihood score U(beta; P) = E_P[Delta (X - scriptE(T;beta))] = 0, and
``E_P[phi] = 0`` holds **only** at that root. On a finite law with exact
rational masses the root is in general an algebraic irrational, so the
harness's exactness guarantee (``E_P[phi]`` must be exactly ``0``, and
``max_abs_difference`` must be exactly ``0``) would be unreachable by accident.

How that was handled, stated plainly because it limits what this case shows:

* the laws are **constructed** so that ``w = e^{beta_true} = 2`` exactly. With
  ``X in {0,1}`` every ingredient of phi is a rational function of ``w``, so at
  ``w = 2`` the whole formula is exactly rational and ``E_P[phi] = 0`` holds
  exactly. The construction is a single linear solve: fix the ``(T, X)`` joint
  freely, then choose ``P(Delta=1 | X=1)`` relative to ``P(Delta=1 | X=0)`` so
  that ``U(2) = 0``. ``_build_law`` asserts the root afterwards rather than
  trusting it.
* ``beta_true = log 2`` is irrational, so ``psi`` is *not* exact: it solves
  ``U(w) = 0`` by bisection in 60-digit ``Decimal`` and returns
  ``Fraction(log w)``. That is only ever used inside the von Mises difference
  quotients, whose smallest step is ``1e-5``; a 1e-50 error in psi contributes
  1e-45 to a quotient whose truncation error is 1e-5, so it cannot manufacture
  or hide a pass. ``phi_ref``, by contrast, is computed at the exact ``w = 2``
  and is exactly rational.
* the root always exists and is unique on these laws: ``U(w)`` is continuous and
  strictly decreasing with ``U(0+) = P(Delta=1, X=1) > 0`` and
  ``U(+inf) = -P(Delta=1, X=0) < 0``, and every atom keeps positive mass under a
  point-mass mixture of the sizes used. So the perturbed laws in the von Mises
  path never fall off a cliff.

What a pass here does and does not establish
--------------------------------------------
``Psi`` is the partial-likelihood Z-functional, which is defined at *every* law
on this support, not only at proportional-hazards laws, and agrees with the Cox
coefficient on the latter. That is deliberate: it makes the point-mass path
legal, and it is the standard way the Cox EIF is checked, since the
partial-likelihood estimator's influence function *is* the efficient influence
function under PH. But the four laws below are generic finite laws and are not
in general proportional-hazards laws, so what the numerical layer certifies is
"phi is the influence function of this Z-functional", not "phi is efficient in
the PH model". ``approximation_note`` says so, and the manifest repeats it.

Stated more sharply:

* this is **C01's contract on the θ scale**. On a law with atoms the Cox model's
  information operator carries a ``(1 − ΔΛ)`` correction, so the C02 formula read
  with Breslow increments is the influence function of the partial-likelihood
  root -- C01's target -- and not the efficient influence function of the
  (continuous-time) Cox model;
* it **shares its formula with C01's numerics**: C01's ``phi_ref`` is
  ``W_TRUE * C02._phi_ref`` on these same laws, so C01 and C02 agreeing here is
  one formula checked twice, never an independent cross-check;
* the check of C02's actual claim -- efficiency in van der Vaart's model -- is
  elsewhere: the typed kind ``cox_ph_score_operator`` (reached from this module's
  input through ``autoeif.lift`` on the formal lane) runs
  ``autoeif.numeric_cox`` at continuous-time laws of the model (``E[φ ℓ̇] = 1``,
  ``E[φ s] = 0`` for the baseline-hazard, covariate and censoring scores,
  membership in their span), and its Lean certificate proves it.

Change of representation
------------------------
Two, both documented and both checkable:

* ``int_0^Y ... dLambda(t)`` and ``int_0^inf ... dLambda(t)`` are formal
  Lebesgue-Stieltjes integrals. On the finite law they become sums over
  ``t in {1,2,3}`` against the Breslow increment
  ``dLambda_0(t) = P(Delta=1, T=t)/S0(t)``. ``atom_values`` performs exactly
  that substitution, one line per integral, keyed by the integral's printed
  form so a reader can check which integral got which sum.
* the efficient information is transcribed as ``(L0 L2 - L1^2)/L0`` rather than
  as the source's ``E[e^{theta Z}(Z - L1/L0)^2 1{Y>=s}]``; the one-line
  expansion is written out in ``references/C02_cox_beta_score_operator``.
"""
from __future__ import annotations

import random
from decimal import Decimal, getcontext
from fractions import Fraction
from typing import Dict, Tuple

import sympy as sp

from ..harness.case import DslBundle, NumericPlan, SymbolicPlan, case
from ..harness.dgp import FiniteLaw, centred
from ..references import C02_cox_beta_score_operator as ref

getcontext().prec = 60

TIMES: Tuple[int, ...] = (1, 2, 3)
COORDS = ("T", "Delta", "X")
#: e^{beta_true}. Chosen rational and != 1 so the exponential link is actually
#: exercised; beta_true = 0 would collapse every e^{beta X} to 1 and hide a
#: whole class of error.
W_TRUE = Fraction(2)


# ------------------------------------------------------------------- surface
def _build() -> DslBundle:
    from autoeif.tangent.operators import cox_ph_model

    return DslBundle(estimand=cox_ph_model().estimand)


# ------------------------------------------------------------------- layer 1
# Every one of AutoEIF's atoms is named. Three kinds appear and each is mapped
# for a different, stated reason:
#   * ``Delta``/``Z`` and ``L0(Y, theta)``/``L1(Y, theta)`` carry SymPy
#     assumption metadata and belong to AutoEIF's own ``Function`` classes, so a
#     freshly built ``Symbol("Delta")`` or ``sp.Function("L0")`` compares
#     unequal to them even though they denote the same object;
#   * the two ``Integral`` atoms additionally bind a ``Dummy`` named ``_t``, and
#     AutoEIF makes a *different* ``Dummy`` for each integral, so the two
#     integrals do not even share a bound variable. The map replaces both with
#     the single plain ``Symbol("t")`` the reference uses.
# Nothing else changes: the integrands on the right are character-for-character
# the integrands on the left. This is renaming, not algebra.
_COMPENSATOR_KEY = (
    "Integral((-Z*L0(_t, theta) + L1(_t, theta))*dLambda(_t)*exp(Z*theta)"
    "/L0(_t, theta), (_t, 0, Y))"
)
_INFORMATION_KEY = (
    "Integral((L0(_t, theta)*L2(_t, theta) - L1(_t, theta)**2)*dLambda(_t)"
    "/L0(_t, theta), (_t, 0, oo))"
)

_t, _Y, _Z, _th = ref.t, ref.Y, ref.Z, ref.theta
_L0, _L1, _L2, _dL = ref.L0, ref.L1, ref.L2, ref.dLambda

_COMPENSATOR_CANON = sp.Integral(
    (-_Z * _L0(_t, _th) + _L1(_t, _th)) * _dL(_t) * sp.exp(_Z * _th) / _L0(_t, _th),
    (_t, 0, _Y),
)
_INFORMATION_CANON = sp.Integral(
    (_L0(_t, _th) * _L2(_t, _th) - _L1(_t, _th) ** 2) * _dL(_t) / _L0(_t, _th),
    (_t, 0, sp.oo),
)

_REPRESENTATION_CHANGE = (
    "The published formula is a Lebesgue-Stieltjes integral against the baseline "
    "cumulative hazard dLambda_0; the benchmark's law is discrete on T in {1,2,3}, "
    "so both integrals are read as finite sums against the Breslow increment "
    "dLambda_0(t) = P(Delta=1, T=t)/S0(t): "
    "int_0^Y (L1/L0 - Z) e^{theta Z} dLambda -> e^{beta X} sum_{t <= T} "
    "(scriptE(t) - X) dLambda_0(t), and int_0^inf (L0 L2 - L1^2)/L0 dLambda -> "
    "sum_t P(Delta=1, T=t) (S2(t)/S0(t) - scriptE(t)^2) = I_beta. The second "
    "identity uses only the definitions of L0, L1, L2 (expanded in "
    "references/C02_cox_beta_score_operator). Both substitutions are applied in "
    "atom_values, one line per integral, keyed by that integral's printed form."
)


def _symbolic() -> SymbolicPlan:
    return SymbolicPlan(
        reference=ref.REFERENCE,
        notation_map={
            "Delta": ref.Delta,   # plain Symbol('Delta'), no assumptions
            "Z": _Z,
            "L0(Y, theta)": _L0(_Y, _th),
            "L1(Y, theta)": _L1(_Y, _th),
            _COMPENSATOR_KEY: _COMPENSATOR_CANON,
            _INFORMATION_KEY: _INFORMATION_CANON,
        },
        alphabet=[ref.Delta, _Z, _Y, _th, _L0(_Y, _th), _L1(_Y, _th),
                  _COMPENSATOR_CANON, _INFORMATION_CANON],
        reference_centered=ref.CENTERED,
        representation_change=_REPRESENTATION_CHANGE,
    )


# ------------------------------------------------------------- the finite law
def _build_law(qs: Dict[Tuple[int, int], Fraction], pi0: Fraction,
               name: str) -> FiniteLaw:
    """A law on {1,2,3} x {0,1} x {0,1} whose partial-likelihood root is w = 2.

    ``qs[(t, x)] = P(T = t, X = x)`` is free. The censoring pattern is then
    pinned: with ``P(Delta=1 | X=x) = pi_x`` constant in t,

        U(w) = pi_1 sum_t q_{t1} (1 - scriptE_t) - pi_0 sum_t q_{t0} scriptE_t,

    because scriptE depends on the (T, X) marginal only. Setting that to zero is
    one linear equation, so ``pi_1`` is determined by ``pi_0``.
    """
    c = {t: sum((qs[(s, 1)] for s in TIMES if s >= t), Fraction(0)) for t in TIMES}
    d = {t: sum((qs[(s, 0)] for s in TIMES if s >= t), Fraction(0)) for t in TIMES}
    cE = {t: W_TRUE * c[t] / (d[t] + W_TRUE * c[t]) for t in TIMES}
    A = sum((qs[(t, 0)] * cE[t] for t in TIMES), Fraction(0))
    B = sum((qs[(t, 1)] * (1 - cE[t]) for t in TIMES), Fraction(0))
    pi1 = pi0 * A / B
    if not 0 < pi1 < 1:
        raise ValueError(f"pi1 = {pi1} outside (0,1); lower pi0")
    mapping = {}
    for t in TIMES:
        for x in (0, 1):
            pi = pi1 if x == 1 else pi0
            mapping[(Fraction(t), Fraction(1), Fraction(x))] = qs[(t, x)] * pi
            mapping[(Fraction(t), Fraction(0), Fraction(x))] = qs[(t, x)] * (1 - pi)
    law = FiniteLaw.from_mapping(COORDS, mapping, name)
    if _score_U(law, W_TRUE) != 0:
        raise ValueError(f"{name}: U(2) = {_score_U(law, W_TRUE)}, expected exactly 0")
    return law


def _laws(n: int = 3, seed: int = 20260918):
    rng = random.Random(seed)
    out = []
    while len(out) < n:
        raw = {(t, x): Fraction(rng.randint(3, 40)) for t in TIMES for x in (0, 1)}
        tot = sum(raw.values(), Fraction(0))
        try:
            out.append(_build_law({k: v / tot for k, v in raw.items()},
                                  Fraction(1, 3), f"survC{len(out)}"))
        except ValueError:
            continue
    return out


# ------------------------------------------- population quantities, by summing
def _Sk(law: FiniteLaw, t: int, w: Fraction, k: int) -> Fraction:
    """S_k(t) = E[ X^k w^X 1{T >= t} ], w = e^beta."""
    return law.expect(lambda o: (o["X"] ** k) * (w ** int(o["X"]))
                      * (1 if o["T"] >= t else 0))


def _score_U(law: FiniteLaw, w: Fraction) -> Fraction:
    """U = E[ Delta (X - scriptE(T)) ] — zero exactly at the truth."""
    S0 = {t: _Sk(law, t, w, 0) for t in TIMES}
    S1 = {t: _Sk(law, t, w, 1) for t in TIMES}
    cE = {t: S1[t] / S0[t] for t in TIMES}
    return law.expect(lambda o: o["Delta"] * (o["X"] - cE[int(o["T"])]))


def _pieces(law: FiniteLaw):
    """(scriptE, dLambda_0, I_beta) at the exact w = W_TRUE. All rational."""
    w = W_TRUE
    S0 = {t: _Sk(law, t, w, 0) for t in TIMES}
    S1 = {t: _Sk(law, t, w, 1) for t in TIMES}
    S2 = {t: _Sk(law, t, w, 2) for t in TIMES}
    cE = {t: S1[t] / S0[t] for t in TIMES}
    dN = {t: law.expect(lambda o, t=t: o["Delta"] * (1 if o["T"] == t else 0))
          for t in TIMES}
    dL0 = {t: dN[t] / S0[t] for t in TIMES}
    I = sum((dN[t] * (S2[t] / S0[t] - cE[t] ** 2) for t in TIMES), Fraction(0))
    return S0, S1, S2, cE, dL0, I


# ------------------------------------------------------------------- Psi and phi
_ROOT_CACHE: Dict[object, Decimal] = {}


def _w_root_decimal(law: FiniteLaw) -> Decimal:
    """Root of U(w) = 0, by bisection in 60-digit Decimal.

    U is continuous and strictly decreasing in w with U(0+) > 0 > U(inf), so
    bisection on [1e-6, 1e6] is unconditionally safe here.
    """
    key = (law.coords, law.atoms, law.masses)
    hit = _ROOT_CACHE.get(key)
    if hit is not None:
        return hit
    pts = [({k: v for k, v in o.items()},
            Decimal(m.numerator) / Decimal(m.denominator))
           for o, m in law.positive_support()]

    def U(w: Decimal) -> Decimal:
        cE = {}
        for t in TIMES:
            s0 = Decimal(0)
            s1 = Decimal(0)
            for o, md in pts:
                if o["T"] >= t:
                    e = w if o["X"] == 1 else Decimal(1)
                    s0 += md * e
                    s1 += md * Decimal(int(o["X"])) * e
            cE[t] = s1 / s0
        tot = Decimal(0)
        for o, md in pts:
            tot += md * Decimal(int(o["Delta"])) * (Decimal(int(o["X"])) - cE[int(o["T"])])
        return tot

    lo, hi = Decimal(1) / Decimal(10 ** 6), Decimal(10 ** 6)
    for _ in range(190):
        mid = (lo + hi) / 2
        if U(mid) > 0:
            lo = mid
        else:
            hi = mid
    root = (lo + hi) / 2
    _ROOT_CACHE[key] = root
    return root


def _psi(law: FiniteLaw) -> Fraction:
    """Psi(P) = beta = log w(P), the root of the partial-likelihood score."""
    return Fraction(_w_root_decimal(law).ln())


def _phi_ref(law: FiniteLaw, o) -> Fraction:
    """I_beta^{-1} sum_t ( X - scriptE(t) ) dM(t), at the exact w = W_TRUE.

    The published formula, evaluated directly. No AutoEIF anywhere in here.
    """
    _, _, _, cE, dL0, I = _pieces(law)
    tt, dd, xx = int(o["T"]), int(o["Delta"]), int(o["X"])
    ex = W_TRUE ** xx
    tot = Fraction(0)
    for t in TIMES:
        dN = Fraction(dd) if tt == t else Fraction(0)     # dN(t) = Delta 1{T=t}
        Yt = Fraction(1) if tt >= t else Fraction(0)      # Y(t)  = 1{T >= t}
        tot += (Fraction(xx) - cE[t]) * (dN - Yt * ex * dL0[t])
    return tot / I


def _atom_values(law: FiniteLaw, o) -> Dict[str, Fraction]:
    """Layer-4 bridge: AutoEIF's printed atoms -> their value under this law.

    The two ``Integral`` entries are where the documented change of
    representation happens, and they are the only two lines in this file that
    are not a direct transcription.
    """
    S0, S1, _, cE, dL0, I = _pieces(law)
    tt, dd, xx = int(o["T"]), int(o["Delta"]), int(o["X"])
    ex = W_TRUE ** xx
    compensator = sum(((cE[t] - Fraction(xx)) * ex * dL0[t]
                       for t in TIMES if t <= tt), Fraction(0))
    return {
        "Delta": Fraction(dd),
        "Z": Fraction(xx),
        "L0(Y, theta)": S0[tt],
        "L1(Y, theta)": S1[tt],
        _COMPENSATOR_KEY: compensator,
        _INFORMATION_KEY: I,
    }


def _tangent_scores(law: FiniteLaw):
    """The Z-functional is defined on a neighbourhood in the full nonparametric
    model, so any bounded centred function is a legal direction. Two are enough
    to be informative; ``centred`` refuses anything that is not a score."""
    return [
        centred(law, lambda o: Fraction(o["X"])),
        centred(law, lambda o: Fraction(o["T"]) * Fraction(o["Delta"])),
    ]


def _numeric() -> NumericPlan:
    return NumericPlan(
        laws=_laws(),
        psi=_psi,
        phi_ref=_phi_ref,
        atom_values=_atom_values,
        tangent_scores=_tangent_scores,
        point_mass_path_legal=True,
        approximation_note=(
            "Psi is the partial-likelihood Z-functional, which is defined at every "
            "law on this support and coincides with the Cox coefficient at a "
            "proportional-hazards law; that is what makes the point-mass path legal. "
            "The three laws are generic finite laws and are not in general "
            "proportional-hazards laws, so a pass certifies 'phi is the influence "
            "function of this functional', which equals the EIF under PH, rather "
            "than directly certifying efficiency in the PH model. Time is discrete "
            "({1,2,3}) and the baseline hazard is the Breslow increment, so the "
            "integrals of the published formula are read as finite sums. This is "
            "C01's contract on the theta scale (on a law with atoms the PH model's "
            "information operator carries a (1 - dLambda) correction, so the formula "
            "is the partial-likelihood root's influence function, not the PH-model "
            "EIF), and it shares its formula with C01's numerics (C01.phi_ref = "
            "W_TRUE * C02._phi_ref on the same laws): agreement between the two cases "
            "here is not an independent cross-check. Efficiency in van der Vaart's "
            "model is checked by the typed kind's continuous layer "
            "(autoeif.numeric_cox) and proved by its Lean certificate."
        ),
    )


CASE = case(
    benchmark_id="C02_cox_beta_score_operator",
    surface="dsl",
    build=_build,
    symbolic_factory=_symbolic,
    numeric_factory=_numeric,
)
