"""D01 — Kennedy (2019) incremental propensity score intervention, T = 1.

The question this row exists to answer
--------------------------------------
psi(delta) = E(Y^{Q(delta)}) is a functional in which the propensity score
appears **twice**: once as the object being shifted (inside the intervention
q(x; delta, pi) = delta*pi/(delta*pi + 1 - pi)) and once as part of the observed
data law. A deriver that treats q as a *fixed, known* intervention density gets
Lemma 2's answer and silently drops an entire chain-rule term. Kennedy says so
in as many words (p. 9):

    "The efficient influence function in the T = 1 case is therefore a simple
    weighted average of the influence functions for E(Y^1) and E(Y^0), plus a
    contribution that comes from the fact that the propensity score is unknown
    and must be estimated. If the propensity scores were known, the efficient
    influence function would just be the first weighted average term in
    Corollary 2."

So the whole family reduces to one yes/no: does the returned formula contain

    delta * gamma(X) * {A - pi(X)} / {delta*pi(X) + 1 - pi(X)}^2 ,

with gamma = mu(.,1) - mu(.,0)? ``references.D_kennedy.PROPENSITY_TERM`` is that
term on its own, so the check is mechanical rather than a matter of reading.

Entry surface
-------------
``dsl`` — ``autoeif.derive`` on the public DSL. AutoEIF exports
``IncrementalPropensityShift`` in ``autoeif.__all__``; it is documented as
"syntactic sugar" that returns the SymPy expression
``delta*pi/(delta*pi + 1 - pi)``, built from the propensity expression the
caller hands it. The engine's ``Mul``/``Pow`` chain rules then differentiate
*through* pi, which is precisely the mechanism Kennedy's extra term comes from.
No private module is touched.

The propensity is declared as ``Nuisance("pi", E(A | X))``. For binary A,
E(A | X) = P(A = 1 | X) = pi(X) exactly, so this is the same function as
``Prob(A = 1 | X)``.

delta
-----
delta is a fixed constant of the estimand, not a coordinate of the law, so it
enters the DSL as a free SymPy symbol and the symbolic comparison is therefore
established for *generic* delta -- stronger than any finite set of values. The
numerical layer must pick numbers, so each of the four laws is evaluated at its
own delta, pinning delta in {1/2, 1, 2, 5} across the four laws. delta = 1 is
included here deliberately: Corollary 2 itself is perfectly regular there (the
removable singularity is a feature of the *Theorem 2* display, not of the
corollary), and it gives the numerical layer a free degenerate check. D03 tests
the delta = 1 collapse properly, by handing delta = 1 to AutoEIF as a literal.
"""
from __future__ import annotations

from fractions import Fraction as F
from typing import Dict

import sympy as sp

from ..harness.case import DslBundle, NumericPlan, SymbolicPlan, case
from ..harness.dgp import centred, random_laws
from ..references import D_kennedy as ref

# --------------------------------------------------------------- the estimand

#: Printed suffix AutoEIF gives this case's nuisance atoms. ``register_nuisance_
#: atom`` strips underscores from the declared name, so "pi" prints "pi" here
#: and "pi_d1" prints "pid1" in D03 — the suffix parameterises the shared
#: machinery below so the two cases can use distinct registry names (the
#: Nuisance registry is process-global and rejects a repeated name).
SUFFIX = ""


def build(suffix: str = SUFFIX, delta_expr=None) -> DslBundle:
    """State psi(delta) through the public DSL. Nothing private is imported."""
    import autoeif
    from autoeif import RV, E, Estimand, IncrementalPropensityShift, Nuisance

    Y = RV("Y", continuous=True)
    A = RV("A", continuous=False)   # binary treatment, support {0, 1}
    X = RV("X", continuous=True)
    y, a, x = Y.symbol(), A.symbol(), X.symbol()

    d = sp.Symbol("delta", positive=True) if delta_expr is None else delta_expr

    # pi(X) = P(A = 1 | X) = E(A | X) for binary A.
    pi = Nuisance(f"pi{suffix}", E(A | x))
    mu1 = Nuisance(f"mu1{suffix}", E(Y | (sp.Eq(a, 1), x)))
    mu0 = Nuisance(f"mu0{suffix}", E(Y | (sp.Eq(a, 0), x)))

    # Equation (1) of the paper, through AutoEIF's own public construct.
    q1 = IncrementalPropensityShift(propensity=pi(x), delta=d, level=1)
    q0 = IncrementalPropensityShift(propensity=pi(x), delta=d, level=0)

    # Corollary 1: psi(delta) = E[ mu(X,1) q(X) + mu(X,0) {1 - q(X)} ].
    psi = Estimand(E(mu1(x) * q1 + mu0(x) * q0, over=(X,)))
    return DslBundle(estimand=psi, nuisances=[pi, mu1, mu0])


# ------------------------------------------------------------------- layer 1

def _notation_map(suffix: str, psi_atoms: Dict[str, sp.Expr]) -> Dict[str, sp.Expr]:
    """AutoEIF's printed atoms -> the canonical alphabet. Nothing renamed silently.

    Two of these identifications are definitions rather than cosmetics, and both
    are stated here so a reader can disagree with them:

    * ``f_A_X(a, X_star)`` is the joint density/pmf of (A, X) at (a, x*). It is
      mapped to ``pi_x * f_x`` (a = 1) and ``(1 - pi_x) * f_x`` (a = 0) — the
      definition of a conditional probability, f(a, x) = P(A = a | X = x) f(x),
      and the only reason those density atoms survive AutoEIF's refolder at all
      is that they cancel between numerator and denominator.
    * ``KroneckerDelta(1, A_star)`` is the indicator 1(A = 1), which for binary
      A equals A; likewise ``KroneckerDelta(0, A_star)`` equals 1 - A. The
      reference formula's ``phi_a`` is written with the same indicators, so this
      is the same step the paper takes implicitly.
    """
    s = suffix
    out: Dict[str, sp.Expr] = {
        "Y_star": ref.Y,
        "A_star": ref.A,
        f"pi{s}(X_star)": ref.pi_x,
        f"mu1{s}(X_star)": ref.mu1_x,
        f"mu0{s}(X_star)": ref.mu0_x,
        "f_X(X_star)": ref.f_x,
        "f_A_X(1, X_star)": ref.pi_x * ref.f_x,
        "f_A_X(0, X_star)": (1 - ref.pi_x) * ref.f_x,
        "KroneckerDelta(1, A_star)": ref.A,
        "KroneckerDelta(0, A_star)": 1 - ref.A,
    }
    out.update(psi_atoms)
    return out


#: The three scalar ``Expectation`` atoms AutoEIF emits in place of psi(delta).
_PSI_ATOMS = {
    "Expectation(mu1(X)*pi(X)/(delta*pi(X) - pi(X) + 1))": ref.E1,
    "Expectation(mu0(X)/(delta*pi(X) - pi(X) + 1))": ref.E0a,
    "Expectation(mu0(X)*pi(X)/(delta*pi(X) - pi(X) + 1))": ref.E0b,
}


def _symbolic() -> SymbolicPlan:
    return SymbolicPlan(
        reference=ref.COROLLARY_2,
        notation_map=_notation_map(SUFFIX, _PSI_ATOMS),
        alphabet=[ref.Y, ref.A, ref.pi_x, ref.mu1_x, ref.mu0_x, ref.f_x,
                  ref.delta, ref.E1, ref.E0a, ref.E0b],
        reference_centered=ref.CENTERED,
    )


# ------------------------------------------------------- the law and Corollary 1

#: One delta per law. The symbolic layer settles generic delta; this pins the
#: numbers, and covers a shift down (1/2), the identity (1) and two shifts up.
DELTAS = {"law0": F(1, 2), "law1": F(1), "law2": F(2), "law3": F(5)}


def _base_name(law) -> str:
    """The law's name with the harness's path suffixes removed.

    ``FiniteLaw.mix_point_mass`` and ``FiniteLaw.tilt`` append "+d" / "·tilt" to
    the name when they build a perturbed law, and the von Mises layers call
    them, so the delta lookup has to survive that.
    """
    return law.name.split("+")[0].split("·")[0]


def delta_of(law) -> F:
    return DELTAS[_base_name(law)]


def laws(seed: int = 20260918):
    # X on three levels, A binary, Y on three levels. ``random_laws`` gives every
    # cell mass >= 1/200, so pi(X) is bounded away from 0 and 1 on every law and
    # every conditional the formulas need is defined.
    return random_laws(["X", "A", "Y"],
                       {"X": [0, 1, 2], "A": [0, 1], "Y": [0, 1, 2]},
                       n_laws=4, seed=seed)


def pi_at(law, x) -> F:
    """pi(x) = P(A = 1 | X = x), by direct summation over the law."""
    return law.cond_expect(lambda o: o["A"], lambda o: o["X"] == x)


def mu_at(law, x, a) -> F:
    """mu(x, a) = E(Y | X = x, A = a), by direct summation over the law."""
    return law.cond_expect(lambda o: o["Y"], lambda o: o["X"] == x and o["A"] == a)


def psi_corollary_1(law, d: F) -> F:
    """Corollary 1, evaluated by summation. AutoEIF is not involved."""
    total = F(0)
    for x in law.values("X"):
        fx = law.marginal_prob({"X": x})
        if fx == 0:
            continue
        p = pi_at(law, x)
        num = d * p * mu_at(law, x, 1) + (1 - p) * mu_at(law, x, 0)
        total += fx * num / (d * p + 1 - p)
    return total


def phi_corollary_2(law, o, d: F) -> F:
    """Corollary 2 at one observation, transcribed term by term."""
    x, a, y = o["X"], o["A"], o["Y"]
    p = pi_at(law, x)
    m1, m0 = mu_at(law, x, 1), mu_at(law, x, 0)
    den = d * p + 1 - p
    phi1 = (F(a) / p) * (F(y) - m1) + m1            # 1(A=1)/pi(1|X) {Y-mu} + mu
    phi0 = ((1 - F(a)) / (1 - p)) * (F(y) - m0) + m0
    weighted = (d * p * phi1 + (1 - p) * phi0) / den
    extra = d * (m1 - m0) * (F(a) - p) / den**2     # the propensity-dependence term
    return weighted + extra - psi_corollary_1(law, d)


# ------------------------------------------------------------------- layer 4

def make_atom_values(suffix: str, delta_for):
    """A notation bridge for AutoEIF's *unrefolded* output.

    ``specs/_atoms.AtomEvaluator`` cannot be reused here: AutoEIF's psi atoms are
    expectations *of nuisance functions* — ``Expectation(mu1(X)*pi(X)/(delta*
    pi(X) - pi(X) + 1))`` — and that evaluator only integrates expressions whose
    free symbols are law coordinates. So this walks the atom itself.

    It interprets AutoEIF's syntax; it never consults AutoEIF's derivation, and
    this module does not import ``autoeif``.
    """
    s = suffix
    pi_name, mu1_name, mu0_name = f"pi{s}", f"mu1{s}", f"mu0{s}"

    def values(law, obs, atoms) -> Dict[str, F]:
        d = delta_for(law)
        xs = [x for x in law.values("X") if law.marginal_prob({"X": x}) > 0]

        def nuisance_value(fn_name: str, x) -> F:
            if fn_name == pi_name:
                return pi_at(law, x)
            return mu_at(law, x, 1 if fn_name == mu1_name else 0)

        def expectation(inner: sp.Expr) -> F:
            """E_P[g] for an integrand written in nuisance atoms of X.

            The call sites are matched by the *name* of their Function class,
            not by rebuilding ``sp.Function("pi")(X)``: AutoEIF's nuisance atoms
            are bespoke Function subclasses, so a rebuilt one would not compare
            equal and the substitution would silently not fire.
            """
            calls = [n for n in sp.preorder_traversal(inner)
                     if isinstance(n, sp.Function)
                     and getattr(n.func, "__name__", "") in
                     (pi_name, mu1_name, mu0_name)]
            deltas = {sym for sym in inner.free_symbols if sym.name == "delta"}
            total = F(0)
            for x in xs:
                sub = {n: sp.Rational(nuisance_value(n.func.__name__, x))
                       for n in calls}
                sub.update({sym: sp.Rational(d) for sym in deltas})
                body = sp.simplify(inner.xreplace(sub))
                if not body.is_number:
                    raise ValueError(f"unresolved expectation integrand: {body}")
                total += law.marginal_prob({"X": x}) * F(sp.Rational(body))
            return total

        def one(atom: sp.Basic):
            name = getattr(getattr(atom, "func", None), "__name__", "")
            if isinstance(atom, sp.Symbol):
                if atom.name == "delta":
                    return F(d)
                if atom.name.endswith("_star"):
                    coord = atom.name[: -len("_star")]
                    if coord in obs:
                        return F(obs[coord])
                return None
            if name == "Expectation":
                if len(atom.args) != 1:
                    return None
                return expectation(atom.args[0])
            if name == "KroneckerDelta":
                lhs, rhs = atom.args
                both = []
                for arg in (lhs, rhs):
                    if arg.is_number:
                        both.append(F(sp.Rational(arg)))
                    elif isinstance(arg, sp.Symbol) and arg.name == "A_star":
                        both.append(F(obs["A"]))
                    else:
                        return None
                return F(1) if both[0] == both[1] else F(0)
            if name == "f_X" and len(atom.args) == 1:
                return law.marginal_prob({"X": _star(atom.args[0], obs)})
            if name == "f_A_X" and len(atom.args) == 2:
                a_val, x_arg = atom.args
                return law.marginal_prob({"A": F(sp.Rational(a_val)),
                                          "X": _star(x_arg, obs)})
            if name in (pi_name, mu1_name, mu0_name) and len(atom.args) == 1:
                x = _star(atom.args[0], obs)
                if name == pi_name:
                    return pi_at(law, x)
                return mu_at(law, x, 1 if name == mu1_name else 0)
            return None

        out: Dict[str, F] = {}
        for atom in atoms:
            try:
                v = one(atom)
            except (ValueError, TypeError, ZeroDivisionError, KeyError):
                v = None
            if v is not None:
                out[str(atom)] = F(v)
        return out

    return values


def _star(arg: sp.Expr, obs) -> F:
    """Resolve ``X_star`` (or a literal) to a value of X at this observation."""
    if isinstance(arg, sp.Symbol) and arg.name.endswith("_star"):
        return F(obs[arg.name[: -len("_star")]])
    if arg.is_number:
        return F(sp.Rational(arg))
    raise ValueError(f"cannot resolve density argument {arg}")


def make_numeric(suffix: str, psi_fn, phi_fn, seed: int = 20260918) -> NumericPlan:
    law_list = laws(seed)

    def psi(law):
        return psi_fn(law)

    def phi_ref(law, o):
        return phi_fn(law, o)

    def tangent_scores(law):
        # Locally nonparametric model: every bounded centred function is a legal
        # direction. Three that touch all three coordinates.
        return [
            centred(law, lambda o: F(o["Y"])),
            centred(law, lambda o: F(o["A"]) * F(o["X"])),
            centred(law, lambda o: F(o["X"]) ** 2),
        ]

    return NumericPlan(
        laws=law_list, psi=psi, phi_ref=phi_ref,
        atom_values=make_atom_values(suffix, delta_of),
        tangent_scores=tangent_scores,
        point_mass_path_legal=True,
        approximation_note=(
            "X and Y are declared continuous to AutoEIF but the checking law is "
            "finite, so AutoEIF's density atoms f_X and f_A_X are evaluated as "
            "pmf values. The output is homogeneous of degree 2 in those atoms "
            "and they enter only through the ratio f_A_X(a,x)/f_X(x) = P(A=a|X=x), "
            "which the pmf reproduces exactly, so no approximation is introduced."
        ),
    )


def _numeric() -> NumericPlan:
    return make_numeric(
        SUFFIX,
        lambda law: psi_corollary_1(law, delta_of(law)),
        lambda law, o: phi_corollary_2(law, o, delta_of(law)),
    )


CASE = case(
    benchmark_id="D01_ipsi_single",
    surface="dsl",
    build=build,
    symbolic_factory=_symbolic,
    numeric_factory=_numeric,
)
