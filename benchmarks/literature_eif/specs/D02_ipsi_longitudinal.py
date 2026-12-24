"""D02 — Kennedy (2019) Theorem 2: the LONGITUDINAL IPSI efficient influence function, T = 2.

Why T = 2 and not "longitudinal in general"
-------------------------------------------
Theorem 2 is stated for arbitrary T, but a benchmark has to hand AutoEIF a
concrete model. T = 2 is the smallest horizon at which the two things that make
the longitudinal result hard both appear: the cumulative weight
``prod_{s<=t} (delta*A_s + 1 - A_s)/(delta*pi_s + 1 - pi_s)`` has more than one
factor, and ``m_1`` is a genuine pseudo-regression rather than ``mu``. At T = 1
the theorem collapses to Corollary 2, which D01 already covers.

What was attempted, and what happened
-------------------------------------
The estimand IS expressible on the public DSL surface. Writing the Theorem-1
g-formula at T = 2 as nested ``E(...)`` over ``Nuisance`` atoms — ``pi_1``,
``pi_2``, ``mu``, and the two pseudo-regressions ``m_1(.,1)``, ``m_1(.,0)``
declared as Nuisances in their own right (Remark 2's recursion) — and shifting
both time points with ``IncrementalPropensityShift`` produces an estimand
``autoeif.derive`` accepts. So this row is NOT ``INPUT_UNSUPPORTED``; the
surface reaches it.

What comes back is a ~144,000-character rational function of
39 distinct top-level conditional-mean atoms -- ``pi_2`` and ``mu`` at the
observation and under the averages that bind ``X1``/``X2``, pieces of the two
pseudo-regressions, pieces of psi -- and the generated density heads.

How layers 1-3 are attempted
----------------------------------
``SymbolicPlan.notation_map`` is keyed by an atom's **printed form**, and that
is not expressive enough for this output: ``Expectation(A2, X1, X2, Eq(A1, 0))``
denotes ``pi_2`` evaluated at whatever ``X1, X2`` the enclosing average binds,
and the same printed form occurs under different binders. A flat map would be
the "silent rename" the corpus forbids, so D02 declares NO notation map.

Instead the comparison declares one generic identity,
``compare.declared_conditional_means``: it reads every atom against the
problem's OWN registered definitions (``pi1``, ``pi2``, ``mu``, ``m11``,
``m10`` and the estimand's integrand), keeps each atom's free conditioning
coordinates bound where they are, and applies only equalities of random
variables -- the definitions, the binary-treatment factorisation of the density
heads (found by their recorded meaning), the tower property with Bayes' rule,
and linearity (see ``autoeif.conditional_closure``). The reference is
Theorem 2 at T = 2 in those named atoms (``references.D_kennedy.THEOREM_2_T2``,
``Y`` multiplied ONCE -- see that module on the paper's display). An atom the
identity cannot name stays in place, so a partial closure cannot pass.

The delta/(1-delta) trap
------------------------
Theorem 2 prints the first bracket divided by ``delta/(1-delta)``. That is
correct as printed (it is repeated in Algorithm
2, and verified by reducing T=1 to Corollary 2 identically), but it has a
removable singularity at delta = 1 — coded literally it raises
ZeroDivisionError. ``_phi_theorem_2`` below uses the algebraically identical
multiplicative form ``[...] * (1-delta)/delta``, and the law grid pins delta
away from 1 as well, so the transcription is never asked to divide by zero.
"""
from __future__ import annotations

import itertools
from fractions import Fraction as F
from typing import Dict, Tuple

import sympy as sp

from ..harness.case import DslBundle, NumericPlan, SymbolicPlan, case
from ..harness.dgp import FiniteLaw, centred
from ..references import D_kennedy as ref

COORDS: Tuple[str, ...] = ("X1", "A1", "X2", "A2", "Y")

#: One delta per law. Both are bounded away from 0 and from infinity, as
#: Theorem 1 requires (delta in [delta_l, delta_u], 0 < delta_l <= delta_u < inf).
#: Two laws rather than four: every observation costs a full evaluation of a
#: ~144k-character expression, and layer 5 multiplies that by the step ladder.
DELTAS = {"law0": F(7, 4), "law1": F(1, 2)}


# --------------------------------------------------------------- the estimand

def build() -> DslBundle:
    """Theorem 1's T=2 g-formula, stated through the public DSL.

    The Remark-2 recursion is declared literally: ``m1_a1`` is the conditional
    expectation, given ``(H_1, A_1 = a_1)``, of the delta-weighted average of
    ``mu(H_2, 1)`` and ``mu(H_2, 0)``. Kennedy is explicit that these
    pseudo-regressions are NOT ordinary sequential regressions of Y — they
    depend on delta and on pi_2 — and declaring them this way is the only
    faithful encoding.
    """
    from autoeif import RV, E, Estimand, IncrementalPropensityShift, Nuisance

    X1 = RV("X1", continuous=True)
    A1 = RV("A1", continuous=False)
    X2 = RV("X2", continuous=True)
    A2 = RV("A2", continuous=False)
    Y = RV("Y", continuous=True)
    x1, a1, x2, a2, y = (v.symbol() for v in (X1, A1, X2, A2, Y))

    d = sp.Symbol("delta", positive=True)

    pi1 = Nuisance("pi1", E(A1 | x1))
    pi2 = Nuisance("pi2", E(A2 | (x1, a1, x2)))
    mu = Nuisance("mu", E(Y | (x1, a1, x2, a2)))

    def stage_two(a1val):
        # The compiler rebinds a nuisance call's positional args onto the
        # nuisance's own conditioning RVs SORTED BY NAME, so pi2 -> (A1, X1, X2)
        # and mu -> (A1, A2, X1, X2). Written out because getting it wrong is
        # silent.
        p2 = pi2(a1val, x1, x2)
        q1 = IncrementalPropensityShift(propensity=p2, delta=d, level=1)
        q0 = IncrementalPropensityShift(propensity=p2, delta=d, level=0)
        return mu(a1val, 1, x1, x2) * q1 + mu(a1val, 0, x1, x2) * q0

    m1_1 = Nuisance("m11", E(stage_two(1), given=(sp.Eq(a1, 1), x1)))
    m1_0 = Nuisance("m10", E(stage_two(0), given=(sp.Eq(a1, 0), x1)))

    p1 = pi1(x1)
    outer = (m1_1(x1) * IncrementalPropensityShift(propensity=p1, delta=d, level=1)
             + m1_0(x1) * IncrementalPropensityShift(propensity=p1, delta=d, level=0))
    return DslBundle(estimand=Estimand(E(outer, over=(X1,))),
                     nuisances=[pi1, pi2, mu, m1_1, m1_0])


def _symbolic() -> SymbolicPlan:
    from ..harness.compare import declared_conditional_means

    # No notation map and no alphabet: atoms are interpreted by the declared
    # identity against the problem's own definitions (module docstring), and an
    # atom it cannot name is left in place rather than listed as "mapped".
    return SymbolicPlan(
        reference=ref.THEOREM_2_T2,
        notation_map={},
        alphabet=[],
        reference_centered=ref.CENTERED,
        psi_symbol=ref.PSI_T2,
        extra_identities=[declared_conditional_means(binary=("A1", "A2"),
                                                     psi=ref.PSI_T2)],
    )


# ------------------------------------------------- the law and Theorem 1 / 2

def _delta_of(law) -> F:
    return DELTAS[law.name.split("+")[0].split("·")[0]]


def _laws():
    """Two laws on the 32-point binary grid, with SMALL-denominator masses.

    All five coordinates binary — the shape on which Theorem 2 can be
    checked exactly. Every cell has positive mass, so ``pi_1`` and
    ``pi_2`` are bounded away from 0 and 1 and every conditional the formulas
    need is defined.

    Why the masses are hand-built instead of drawn by ``random_laws``, stated
    plainly because it is a choice made around a defect rather than a
    mathematical requirement: the harness's layer 4 runs ``sp.nsimplify`` on the
    substituted value before reducing it, and ``nsimplify`` will happily turn an
    EXACT rational into an irrational closed form — e.g.
    ``sp.nsimplify(sp.Rational(12230214231, 32097322250))`` returns
    ``7*5**(149/510)*6**(38/51)*7**(25/102)/180``. ``sp.Rational`` then raises
    and the runner records NumericalStatus.ERROR for a value that was exactly
    right. The risk grows with the denominator, and ``random_laws`` (masses over
    720 with a 1/200 floor) produces EIF values on this 32-point support large
    enough to hit it on roughly one point in ten. It is a harness
    limitation, not patched, and ``harness/`` is untouched.

    So the two weight vectors below were chosen for small denominators (sums of
    204 and 161) and screened so that no support point's exact value is mangled.
    They were also screened for the opposite failure — a weight pattern whose
    period lines up with the fast-varying coordinates makes ``pi_1`` and
    ``pi_2`` CONSTANT, which would leave the benchmark blind to any error that
    depends on the propensity varying. The two kept here give ``pi_1`` two
    distinct values and ``pi_2`` three and eight respectively (eight = all
    histories distinct), so the weights the theorem puts on each time point are
    genuinely exercised.
    """
    atoms = tuple(tuple(F(v) for v in combo)
                  for combo in itertools.product([0, 1], repeat=len(COORDS)))
    out = []
    for j, (mult, off, span) in enumerate(((5, 1, 12), (11, 2, 9))):
        weights = [1 + ((i * mult + off) % span) for i in range(len(atoms))]
        total = sum(weights)
        out.append(FiniteLaw(COORDS, atoms,
                             tuple(F(w, total) for w in weights), name=f"law{j}"))
    return out


#: Memo for the nuisances, keyed by the ``FiniteLaw`` ITSELF — it is a frozen
#: dataclass of tuples, so it hashes by value. Keying by ``id`` would be unsound:
#: layer 5 builds and discards hundreds of perturbed laws and CPython recycles
#: ids. Every entry is a pure function of (law, arguments), so this changes
#: timing and nothing else — which matters, because the von Mises ladder asks for
#: these thousands of times and the corpus runner caps a case at one hour.
_MEMO: Dict[tuple, F] = {}


def _memo(key, compute) -> F:
    if key not in _MEMO:
        _MEMO[key] = compute()
    return _MEMO[key]


def _pi1(law, x1) -> F:
    return _memo(("pi1", law, x1), lambda: law.cond_expect(
        lambda o: o["A1"], lambda o: o["X1"] == x1))


def _pi2(law, x1, a1, x2) -> F:
    return _memo(("pi2", law, x1, a1, x2), lambda: law.cond_expect(
        lambda o: o["A2"],
        lambda o: o["X1"] == x1 and o["A1"] == a1 and o["X2"] == x2))


def _mu(law, x1, a1, x2, a2) -> F:
    return _memo(("mu", law, x1, a1, x2, a2), lambda: law.cond_expect(
        lambda o: o["Y"],
        lambda o: o["X1"] == x1 and o["A1"] == a1 and o["X2"] == x2
        and o["A2"] == a2))


def _r2(law, x1, a1, x2, d) -> F:
    """The bracket {delta pi_2 m_2(H_2,1) + (1-pi_2) m_2(H_2,0)} / {delta pi_2 + 1 - pi_2}."""
    p = _pi2(law, x1, a1, x2)
    return (d * p * _mu(law, x1, a1, x2, 1) + (1 - p) * _mu(law, x1, a1, x2, 0)) \
        / (d * p + 1 - p)


def _m1(law, x1, a1, d) -> F:
    """Remark 2's recursion: m_1(H_1, A_1) = E[ that bracket | H_1, A_1 ]."""
    return _memo(("m1", law, x1, a1, d), lambda: law.cond_expect(
        lambda o: _r2(law, x1, a1, o["X2"], d),
        lambda o: o["X1"] == x1 and o["A1"] == a1))


def _psi(law, d=None) -> F:
    """Theorem 1 at T = 2, by direct summation. AutoEIF is not involved."""
    d = _delta_of(law) if d is None else d
    return _memo(("psi", law, d), lambda: _psi_uncached(law, d))


def _psi_uncached(law, d) -> F:
    total = F(0)
    for x1 in law.values("X1"):
        fx = law.marginal_prob({"X1": x1})
        if fx == 0:
            continue
        p = _pi1(law, x1)
        total += fx * (d * p * _m1(law, x1, 1, d) + (1 - p) * _m1(law, x1, 0, d)) \
            / (d * p + 1 - p)
    return total


def _phi_theorem_2(law, o, d=None) -> F:
    """Theorem 2 at T = 2, centred, in the multiplicative form of the first bracket.

    Laid out as Algorithm 2 lays out its (uncentred) phi (App. p. 3), which is
    the paper's own executable statement of Theorem 2, then centred as the
    Theorem 2 display is:
        phi = W~_T Y + sum_t W~_t V_t R_t  -  psi(delta).
    """
    d = _delta_of(law) if d is None else d
    x1, a1, x2, a2, y = (F(o[c]) for c in COORDS)
    p1 = _pi1(law, x1)
    p2 = _pi2(law, x1, a1, x2)

    W1 = (d * a1 + 1 - a1) / (d * p1 + 1 - p1)
    W2 = (d * a2 + 1 - a2) / (d * p2 + 1 - p2)
    # [A_t (1-pi_t) - (1-A_t) delta pi_t] / (delta/(1-delta)), rewritten as a
    # product so it is finite at delta = 1. See the module docstring.
    V1 = (a1 * (1 - p1) - (1 - a1) * d * p1) * (1 - d) / d
    V2 = (a2 * (1 - p2) - (1 - a2) * d * p2) * (1 - d) / d
    R1 = (d * p1 * _m1(law, x1, 1, d) + (1 - p1) * _m1(law, x1, 0, d)) \
        / (d * p1 + 1 - p1)
    R2 = _r2(law, x1, a1, x2, d)

    return W1 * V1 * R1 + W1 * W2 * V2 * R2 + W1 * W2 * y - _psi(law, d)


# ------------------------------------------------------------------ layer 4

_NUISANCE_ATOMS = {
    "pi1": lambda law, args: _pi1(law, args[0]),
}


def _density_coords(name: str):
    """``f`` -> the full joint; ``f_X1_A1`` -> ('X1', 'A1').

    AutoEIF names a marginal density by the RVs it keeps, in the order the RVs
    were registered, and passes its arguments in that same order.
    """
    if name == "f":
        return list(COORDS)
    if not name.startswith("f_"):
        raise ValueError(name)
    return name[2:].split("_")


def _evaluate(e, law, obs, env: Dict[str, F], d: F) -> F:
    """Evaluate one AutoEIF sub-expression under a finite law. Exact arithmetic.

    Interprets AutoEIF's output *syntax* only. Two conventions, both stated so
    they can be disagreed with:

    * an ``Integral(g, (v, -oo, oo))`` is evaluated as ``sum_v g`` over v's
      finite support. The density appears explicitly as an ``f(...)`` factor in
      AutoEIF's lowered form, so replacing the Lebesgue integral by a sum and
      the density by the pmf is exact, not an approximation.
    * ``Expectation(g, c1, ..., ck)`` is ``E[g | conditions]``, where a bare RV
      symbol among the conditions means "given that RV at its currently bound
      value" and ``Eq(RV, v)`` means "given RV = v".
    """
    if e.is_Number:
        return F(sp.Rational(e))
    if isinstance(e, sp.Symbol):
        name = e.name
        if name == "delta":
            return F(d)
        if name.endswith("_star"):
            return F(obs[name[: -len("_star")]])
        if name in env:
            return F(env[name])
        raise ValueError(f"unbound symbol {name!r}")
    if isinstance(e, sp.Add):
        return sum((_evaluate(a, law, obs, env, d) for a in e.args), F(0))
    if isinstance(e, sp.Mul):
        out = F(1)
        for a in e.args:
            out *= _evaluate(a, law, obs, env, d)
        return out
    if isinstance(e, sp.Pow):
        base = _evaluate(e.base, law, obs, env, d)
        power = _evaluate(e.exp, law, obs, env, d)
        if power.denominator != 1:
            raise ValueError(f"non-integer power {power}")
        return base ** int(power)
    if isinstance(e, sp.Integral):
        names = [str(lim[0]) for lim in e.limits]
        total = F(0)
        for combo in itertools.product(*[law.values(v) for v in names]):
            env2 = dict(env)
            env2.update(dict(zip(names, combo)))
            total += _evaluate(e.function, law, obs, env2, d)
        return total
    if isinstance(e, sp.Function):
        name = e.func.__name__
        if name == "KroneckerDelta":
            lhs, rhs = (_evaluate(a, law, obs, env, d) for a in e.args)
            return F(1) if lhs == rhs else F(0)
        if name == "DiracDelta":
            # Under the convention above (integral -> sum over the finite
            # support), the sifting property int g(v) delta(v - v*) dv = g(v*)
            # is reproduced exactly by sum_v g(v) * 1{v = v*}. So a Dirac factor
            # is an indicator here, carrying no extra weight.
            return F(1) if _evaluate(e.args[0], law, obs, env, d) == 0 else F(0)
        if name == "Expectation":
            target, conds = e.args[0], e.args[1:]
            fixed: Dict[str, F] = {}
            for c in conds:
                if isinstance(c, sp.Symbol):
                    fixed[c.name] = F(env[c.name])
                elif getattr(c, "lhs", None) is not None:
                    # The right-hand side is not always a literal: AutoEIF also
                    # emits conditions like ``Eq(X1, X1_star)``, pinning an RV to
                    # the point-mass observation. Evaluate it rather than
                    # assuming a number.
                    fixed[str(c.lhs)] = _evaluate(c.rhs, law, obs, env, d)
                else:
                    raise ValueError(f"unreadable condition {c}")

            def at(o):
                # Outer bindings stay visible; the integration point overrides
                # only the coordinates it names.
                env2 = dict(env)
                env2.update(o)
                return _evaluate(target, law, obs, env2, d)

            if not fixed:
                return law.expect(at)
            return law.cond_expect(
                at, lambda o: all(o[k] == v for k, v in fixed.items()))
        if name == "f" or name.startswith("f_"):
            values = [_evaluate(a, law, obs, env, d) for a in e.args]
            return law.marginal_prob(dict(zip(_density_coords(name), values)))
        if name in _NUISANCE_ATOMS:
            args = [_evaluate(a, law, obs, env, d) for a in e.args]
            return _NUISANCE_ATOMS[name](law, args)
    raise ValueError(f"no declared meaning for {type(e).__name__}: {str(e)[:120]}")


def _atom_values(law, obs, atoms) -> Dict[str, F]:
    """Printed atom -> value, memoised per (law, observation).

    The runner asks for these repeatedly at the same point — once for layer 4
    and again for every rung of the von Mises ladder — so the memo is what keeps
    the case inside the runner's per-case time budget.
    """
    d = _delta_of(law)
    key = (law, tuple(sorted((k, v) for k, v in obs.items())))
    cached = _atom_values.cache.get(key)
    if cached is not None:
        return cached
    out: Dict[str, F] = {}
    for atom in atoms:
        try:
            out[str(atom)] = _evaluate(atom, law, obs, {}, d)
        except (ValueError, TypeError, KeyError, ZeroDivisionError):
            continue
    _atom_values.cache[key] = out
    return out


_atom_values.cache = {}


def _numeric() -> NumericPlan:
    def tangent_scores(law):
        return [
            centred(law, lambda o: F(o["Y"])),
            centred(law, lambda o: F(o["A1"]) * F(o["A2"])),
            centred(law, lambda o: F(o["X1"]) * F(o["X2"])),
        ]

    return NumericPlan(
        laws=_laws(), psi=_psi, phi_ref=_phi_theorem_2,
        atom_values=_atom_values, tangent_scores=tangent_scores,
        point_mass_path_legal=True,
        approximation_note=(
            "The RVs are declared continuous to AutoEIF and the checking law is "
            "finite, so AutoEIF's Lebesgue integrals are evaluated as sums over "
            "the finite support and its density atoms as pmf values. The lowered "
            "expression carries its densities explicitly, so this substitution is "
            "exact rather than a discretisation."
        ),
    )


CASE = case(
    benchmark_id="D02_ipsi_longitudinal",
    surface="dsl",
    build=build,
    symbolic_factory=_symbolic,
    numeric_factory=_numeric,
)
