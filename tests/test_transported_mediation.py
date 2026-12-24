"""E04 -- transported interventional mediation.

Rudolph, Williams & Díaz (2024), Theorem 2: the effect of a' = 1 versus a* = 0
through the mediator M, identified in the TARGET population (S = 0) from an
outcome regression fitted in the SOURCE population (S = 1).

The source's estimand and its named objects -- b, the selection
model c, the target treatment, mediator and intermediate laws, the held
pseudo-outcomes u and v and their target-population averages -- written as a
reference independently of AutoEIF, then checked against the case's existing
primitive transcription (E04_REFERENCE through the case's own ``phi_ref``).
Audits: dependent laws with a mediator mechanism that moves with (A, W),
populations whose outcome laws differ, a three-valued law, the source's
regression forms of u and v against the held forms, and mutants that each
break exactly one named object -- not only the literal E04 expression.
"""
from __future__ import annotations

import itertools
from fractions import Fraction
from functools import lru_cache

import pytest
import sympy as sp

COORDS = ("S", "W", "A", "Z", "M", "Y")
A1, A0 = 1, 0                                    # a', a*
STAR = {n: sp.Symbol(f"{n}_star", real=True) for n in COORDS}


class _Named:
    """Every named object of the source from one finite law, straight from its
    DEFINITION. Shares no helper with the case module or with AutoEIF: only
    ``law.marginal_prob`` and ``law.values`` are used."""

    def __init__(self, law):
        self.law = law
        self.vals = {c: law.values(c) for c in COORDS}
        self.p = lru_cache(maxsize=None)(self._p)

    def _p(self, **kv) -> Fraction:
        return self.law.marginal_prob({k: Fraction(v) for k, v in kv.items()})

    def b(self, a, z, m, w, s=1):
        """E[Y | S=s, A=a, Z=z, M=m, W=w] -- the source's b uses s = 1."""
        num = sum((Fraction(y) * self.p(S=s, A=a, Z=z, M=m, W=w, Y=y)
                   for y in self.vals["Y"]), Fraction(0))
        return num / self.p(S=s, A=a, Z=z, M=m, W=w)

    def b_S0(self, a, z, m, w):
        return self.b(a, z, m, w, s=0)

    def c(self, s, a, z, m, w):
        return self.p(S=s, A=a, Z=z, M=m, W=w) / self.p(A=a, Z=z, M=m, W=w)

    def t(self, s):
        return self.p(S=s)

    def g(self, a, w):
        return self.p(S=0, A=a, W=w) / self.p(S=0, W=w)

    def q(self, z, a, w):
        return self.p(S=0, A=a, W=w, Z=z) / self.p(S=0, A=a, W=w)

    def r(self, z, a, m, w):
        return self.p(S=0, A=a, M=m, W=w, Z=z) / self.p(S=0, A=a, M=m, W=w)

    def e(self, a, m, w):
        return self.p(S=0, A=a, M=m, W=w) / self.p(S=0, M=m, W=w)

    def pM(self, m, a, w):
        """P(M=m | A=a, W=w, S=0): in theta's definition, not in the EIF."""
        return self.p(S=0, A=a, W=w, M=m) / self.p(S=0, A=a, W=w)

    # held (product-measure) pseudo-outcomes
    def u(self, z, w):
        return sum((self.b(A1, z, m, w) * self.pM(m, A0, w) for m in self.vals["M"]),
                   Fraction(0))

    def ubar(self, w):
        return sum((self.q(z, A1, w) * self.u(z, w) for z in self.vals["Z"]), Fraction(0))

    def v(self, m, w):
        return sum((self.b(A1, z, m, w) * self.q(z, A1, w) for z in self.vals["Z"]),
                   Fraction(0))

    def vbar(self, w):
        return sum((self.pM(m, A0, w) * self.v(m, w) for m in self.vals["M"]), Fraction(0))

    def theta(self):
        return sum((self.p(S=0, W=w) / self.t(0) * self.vbar(w) for w in self.vals["W"]),
                   Fraction(0))

    # the WRONG objects the mutants use
    def u_cond(self, z, w):
        """Z CONDITIONED ON instead of held: E[b(a',Z,M,W) | Z=z, S=0, A=a*, W=w]."""
        den = self.p(S=0, A=A0, W=w, Z=z)
        return sum((self.b(A1, z, m, w) * self.p(S=0, A=A0, W=w, Z=z, M=m) / den
                    for m in self.vals["M"]), Fraction(0))

    def v_cond(self, m, w):
        """M conditioned on and h_Z dropped: E[b(a',Z,M,W) | M=m, S=0, A=a', W=w]."""
        return sum((self.b(A1, z, m, w) * self.r(z, A1, m, w) for z in self.vals["Z"]),
                   Fraction(0))

    # the source's REGRESSION forms of u and v (weights h_Z, h_M)
    def hZ(self, z, m, w):
        return self.q(z, A1, w) / self.r(z, A1, m, w)

    def hM(self, z, m, w):
        return (self.hZ(z, m, w) * self.g(A1, w) / self.g(A0, w)
                * self.e(A0, m, w) / self.e(A1, m, w))

    def u_regression(self, z, w):
        den = self.p(S=0, A=A1, W=w, Z=z)
        return sum((self.p(S=0, A=A1, W=w, Z=z, M=m) / den * self.b(A1, z, m, w)
                    * self.hM(z, m, w) for m in self.vals["M"]), Fraction(0))

    def v_regression(self, m, w):
        return sum((self.r(z, A1, m, w) * self.b(A1, z, m, w) * self.hZ(z, m, w)
                    for z in self.vals["Z"]), Fraction(0))

    def table(self):
        return {"b": self.b, "b_S0": self.b_S0, "c": self.c, "t": self.t, "g": self.g,
                "q": self.q, "r": self.r, "e": self.e, "u": self.u, "ubar": self.ubar,
                "v": self.v, "vbar": self.vbar, "u_cond": self.u_cond,
                "v_cond": self.v_cond}


def _evaluate(expr, nu: _Named, o, theta) -> Fraction:
    """A named expression at observation ``o``, exactly."""
    from benchmarks.literature_eif.references import E_modern as ref

    sub = {STAR[c]: sp.Rational(Fraction(o[c])) for c in COORDS}
    sub[ref.E04_THETA] = sp.Rational(theta)
    e = expr.xreplace(sub)
    table = nu.table()
    calls = {f: sp.Rational(table[type(f).__name__](*[Fraction(sp.Rational(x)) for x in f.args]))
             for f in e.atoms(sp.Function)}
    return Fraction(sp.Rational(sp.together(e.xreplace(calls))))


def _dependent_weights():
    """Two dependent 2^6 laws (itertools.product order over S,W,A,Z,M,Y): the
    mediator mechanism moves with (A, W), Z and M are dependent given
    (A, W, S=0), and the outcome law differs between the populations."""
    out = []
    for k in (1, 2):
        out.append([1 + k * (3 * a * z + 2 * z * w + y * (a + z + 2 * s) + (k + 1) * a * w
                             + s * m + 2 * s * z * w + 2 * m * z + a * m * (1 + s)
                             + 3 * s * y * m + (k + 2) * m * w * (1 - a))
                    for s, w, a, z, m, y in itertools.product((0, 1), repeat=6)])
    return out


@lru_cache(maxsize=None)
def _laws():
    """The case's own law, two dependent binary laws, and a law with W, Z, M,
    Y three-valued (S and A stay binary: they are the source's populations and
    arms)."""
    from benchmarks.literature_eif.specs import E04_transported_mediation as e04
    from benchmarks.literature_eif.specs.E00_common import small_denominator_laws

    plan = e04._numeric()
    laws = [("case_law0", plan.laws[0])]
    binary = {c: [0, 1] for c in COORDS}
    for i, law in enumerate(small_denominator_laws(list(COORDS), binary,
                                                   _dependent_weights())):
        laws.append((f"dependent_k{i + 1}", law))
    vals3 = {"S": [0, 1], "W": [0, 1, 2], "A": [0, 1], "Z": [0, 1, 2], "M": [0, 1, 2],
             "Y": [0, 1, 2]}
    w3 = [1 + ((s + 1) * (z * m + 2 * a * w)) % 5 + 3 * s * y * (m + 1)
          + ((z + w) * (m + a)) % 4 + y * z + 2 * a * z * (1 - s)
          for s, w, a, z, m, y in itertools.product(*[vals3[c] for c in COORDS])]
    laws.append(("three_valued", small_denominator_laws(list(COORDS), vals3, [w3])[0]))
    return plan, tuple(laws)


_LAW_NAMES = ["case_law0", "dependent_k1", "dependent_k2", "three_valued"]


def _law(name):
    plan, laws = _laws()
    return plan, dict(laws)[name]


@lru_cache(maxsize=None)
def _wanted(name):
    """phi_ref (the case's PRIMITIVE transcription) at every support point."""
    plan, law = _law(name)
    return tuple((o, mass, plan.phi_ref(law, o)) for o, mass in law.support())


# ---------------------------------------------------------------- the laws

def test_the_audit_laws_can_tell_the_named_objects_apart():
    """A law on which the wrong objects coincide with the right ones would let
    a mutant pass. Each law used here has a mediator mechanism that moves with
    (A, W), a held u that differs from the conditional u, and populations with
    different outcome regressions."""
    for name in _LAW_NAMES:
        _, law = _law(name)
        nu = _Named(law)
        zs, ms, ws = (law.values(c) for c in ("Z", "M", "W"))
        assert len({nu.pM(ms[-1], a, w) for a in (A0, A1) for w in ws}) > 1, name
        assert any(nu.u(z, w) != nu.u_cond(z, w) for z in zs for w in ws), name
        assert any(nu.b(A1, z, m, w) != nu.b_S0(A1, z, m, w)
                   for z in zs for m in ms for w in ws), name


# ---------------------------------------------------------------- the reference

def test_the_named_reference_is_theorem_2s_shape():
    from benchmarks.literature_eif.references import E_modern as ref

    t0 = sp.Function("t")(0)
    heads = {type(f).__name__ for f in ref.E04_NAMED_REFERENCE.atoms(sp.Function)}
    assert heads == {"b", "c", "t", "g", "q", "r", "e", "u", "ubar", "v", "vbar"}
    # the centring is 1{S=0}/t (vbar - theta): at S = 1 it vanishes, theta included
    at_source = ref.E04_NAMED_REFERENCE.xreplace({STAR["S"]: 1})
    assert ref.E04_THETA not in at_source.free_symbols
    at_target = sp.expand(ref.E04_NAMED_REFERENCE.xreplace({STAR["S"]: 0}))
    assert sp.simplify(at_target.coeff(ref.E04_THETA) + 1 / t0) == 0


@pytest.mark.parametrize("name", _LAW_NAMES)
def test_the_named_reference_equals_the_primitive_transcription(name):
    """At EVERY support point, exactly; plus mean zero and theta = the case psi."""
    from benchmarks.literature_eif.references import E_modern as ref

    plan, law = _law(name)
    nu = _Named(law)
    theta = nu.theta()
    assert theta == plan.psi(law)
    mean = Fraction(0)
    for o, mass, want in _wanted(name):
        got = _evaluate(ref.E04_NAMED_REFERENCE, nu, o, theta)
        assert got == want, (name, o, got, want)
        mean += mass * got
    assert mean == 0


@pytest.mark.parametrize("name", _LAW_NAMES)
def test_the_papers_regression_forms_equal_the_held_forms(name):
    """The source defines u and v as regressions weighted by h_M and h_Z; the
    reference uses the held (product-measure) forms. Equal on every law, and
    vbar = ubar (Fubini), so the derivation may print either spelling."""
    from benchmarks.literature_eif.references import E_modern as ref

    _, law = _law(name)
    nu = _Named(law)
    zs, ms, ws = (law.values(c) for c in ("Z", "M", "W"))
    assert all(nu.u_regression(z, w) == nu.u(z, w) for z in zs for w in ws)
    assert all(nu.v_regression(m, w) == nu.v(m, w) for m in ms for w in ws)
    assert all(nu.vbar(w) == nu.ubar(w) for w in ws)
    fubini = ref.e04_named_reference(vbar_head="ubar")
    theta = nu.theta()
    assert all(_evaluate(fubini, nu, o, theta) == want for o, _, want in _wanted(name))


def _mutants():
    from benchmarks.literature_eif.references import E_modern as ref

    named = ref.E04_NAMED_REFERENCE
    return {
        "bare_centring": lambda: ref.e04_named_reference(centring="bare"),
        "no_transport_odds": lambda: ref.e04_named_reference(odds=False),
        "marginal_for_conditional_r": lambda: ref.e04_named_reference(r_head="q_as_r"),
        "conditional_u_for_held_u": lambda: ref.e04_named_reference(u_head="u_cond"),
        "conditional_v_without_hZ": lambda: ref.e04_named_reference(v_head="v_cond"),
        "outcome_regression_from_target": lambda: ref.e04_named_reference(b_head="b_S0"),
        "arm_swap": lambda: named.xreplace({STAR["A"]: 1 - STAR["A"]}),
        "population_swap": lambda: named.xreplace({STAR["S"]: 1 - STAR["S"]}),
        "t_dropped": lambda: named.xreplace({sp.Function("t")(0): 1}),
    }


@pytest.mark.parametrize("which", sorted(_mutants()))
def test_a_broken_reference_differs_from_the_theorem(which):
    """Each mutant breaks one named object; each must differ from the
    primitive transcription at some support point. A ZeroDivisionError is also
    a difference (the mutant is undefined where the theorem is not)."""
    expr = _mutants()[which]()
    for name in _LAW_NAMES:
        _, law = _law(name)
        nu = _Named(law)
        theta = nu.theta()
        for o, _, want in _wanted(name):
            try:
                if _evaluate(expr, nu, o, theta) != want:
                    return
            except ZeroDivisionError:
                return
    pytest.fail(f"mutant {which} agrees with the theorem on every audit law")


def test_without_source_overlap_the_reference_is_undefined():
    """No source mass at W = 0: b and c are undefined there, so the named
    reference cannot be evaluated at a target observation with W = 0. A later
    layer must refuse such a law; it must never be read as a value."""
    from benchmarks.literature_eif.harness.dgp import FiniteLaw
    from benchmarks.literature_eif.references import E_modern as ref

    weights = [0 if (s == 1 and w == 0) else 1 + s + 2 * z + m + y + a * w
               for s, w, a, z, m, y in itertools.product((0, 1), repeat=6)]
    atoms = tuple(tuple(Fraction(v) for v in pt)
                  for pt in itertools.product((0, 1), repeat=6))
    tot = sum(weights)
    law = FiniteLaw(COORDS, atoms, tuple(Fraction(x, tot) for x in weights),
                    "no-source-at-W0")
    nu = _Named(law)
    with pytest.raises(ZeroDivisionError):
        nu.theta()
    o = {"S": 0, "W": 0, "A": 1, "Z": 0, "M": 0, "Y": 0}
    with pytest.raises(ZeroDivisionError):
        _evaluate(ref.E04_NAMED_REFERENCE, nu, o, Fraction(0))


# ---------------------------------------------------------------- the closure

_S, _W, _A, _Z, _M, _Y = (sp.Symbol(n, real=True) for n in COORDS)


@lru_cache(maxsize=None)
def _derivation():
    """E04's own raw derivation and density bindings (no notation map)."""
    from autoeif.pipeline import _derive
    from autoeif.symbols import reset_registry
    from benchmarks.literature_eif.specs import E04_transported_mediation as e04

    reset_registry()
    res = _derive(e04._build().estimand, nuisances=None)
    return res.raw, dict(res.density_bindings)


def _close(expr, definitions=None, **kw):
    from autoeif.conditional_closure import close_conditional_means
    from autoeif.mediation_targets import transported_mediation_definitions
    from benchmarks.literature_eif.references import E_modern as ref

    _, bindings = _derivation()
    defs = (transported_mediation_definitions(_S, _W, _A, _Z, _M, _Y)
            if definitions is None else definitions)
    return close_conditional_means(expr, definitions=defs, bindings=bindings,
                                   binary=("S", "A"), psi=ref.E04_THETA, **kw)


def test_e04s_own_derivation_closes_to_the_named_reference():
    """Every atom and density head of the derivation is named by the source's
    definitions, and the difference from Theorem 2 closes to 0 -- by the rules
    listed, each an equality of random variables."""
    from benchmarks.literature_eif.references import E_modern as ref

    raw, _ = _derivation()
    closed = _close(raw)
    assert closed.complete, closed.unrecognised
    diff = _close(raw - ref.E04_NAMED_REFERENCE)
    assert diff.expr == 0
    for rule in ("held", "population", "selection", "tower_named", "bayes", "fubini"):
        assert rule in diff.rules, (rule, diff.rules)


def test_the_closed_centring_is_population_weighted():
    """theta enters as -1{S=0}/P(S=0) theta, never as a bare -theta."""
    from benchmarks.literature_eif.references import E_modern as ref

    raw, _ = _derivation()
    coeff = sp.cancel(sp.diff(_close(raw).expr, ref.E04_THETA))
    t1 = sp.Function("t")(1)
    assert sp.cancel(coeff - (-(1 - STAR["S"]) / (1 - t1))) == 0


@pytest.mark.parametrize("which", ["bare_centring", "no_transport_odds",
                                   "marginal_for_conditional_r", "conditional_u_for_held_u",
                                   "arm_swap", "population_swap"])
def test_a_broken_reference_is_not_the_closed_derivation(which):
    raw, _ = _derivation()
    assert _close(raw - _mutants()[which]()).expr != 0


def _inner_b(*conds):
    from autoeif.symbols import Expectation

    return Expectation(_Y, *conds)


def _atoms():
    from autoeif.symbols import Expectation, Held

    Wst, Zst, Mst = STAR["W"], STAR["Z"], STAR["M"]
    inner = _inner_b(_M, _Z, sp.Eq(_S, 1), sp.Eq(_W, Wst), sp.Eq(_A, 1))
    return {
        "held": Expectation(inner, sp.Eq(_S, 0), sp.Eq(_W, Wst), sp.Eq(_A, 0), Held(_Z)),
        "integrated": Expectation(inner, sp.Eq(_S, 0), sp.Eq(_W, Wst), sp.Eq(_A, 0)),
        "conditioned": Expectation(
            _inner_b(_M, sp.Eq(_S, 1), sp.Eq(_W, Wst), sp.Eq(_A, 1), sp.Eq(_Z, Zst)),
            sp.Eq(_S, 0), sp.Eq(_W, Wst), sp.Eq(_A, 0), sp.Eq(_Z, Zst)),
        "target_outcome": _inner_b(sp.Eq(_S, 0), sp.Eq(_W, Wst), sp.Eq(_A, 1),
                                   sp.Eq(_Z, Zst), sp.Eq(_M, Mst)),
        "unconditional_theta": Expectation(sp.Function("ubar")(_W)),
    }


def test_a_held_coordinate_is_named_and_nothing_else_is():
    """The held atom is u(z, w) at the enclosing z. The same average with Z
    INTEGRATED (its true value does not depend on z), with Z CONDITIONED ON
    (a held marginal replaced by a conditional law), an outcome mean from
    the TARGET population (b is the source's), and theta read off an
    unconditional mean all stay unnamed -- a partial closure can never pass."""
    kappa = sp.Symbol("kappa")
    atoms = _atoms()
    held = _close(kappa * atoms["held"])
    assert held.complete and sp.cancel(held.expr / kappa) == sp.Function("u")(_Z, STAR["W"])
    for name in ("integrated", "conditioned", "target_outcome", "unconditional_theta"):
        cr = _close(kappa * atoms[name])
        assert not cr.complete, (name, cr.expr)


def test_a_missing_definition_or_a_wrong_population_leaves_the_closure_incomplete():
    from autoeif.conditional_closure import NuisanceDefinition as ND
    from autoeif.mediation_targets import transported_mediation_definitions

    raw, _ = _derivation()
    defs = transported_mediation_definitions(_S, _W, _A, _Z, _M, _Y)
    by = {d.name: d for d in defs}
    for drop in ("c", "u", "g_pop", "r"):
        assert not _close(raw, [d for d in defs if d.name != drop]).complete, drop
    # g registered for the SOURCE population instead: never applied at S = 0
    g1 = ND("g", _A, (_W,), ((_S, sp.Integer(1)),), by["g"].params, "pmf")
    assert not _close(raw, [g1 if d.name == "g" else d for d in defs]).complete
    # two pmfs for one head (the mediator law beside e): the head is refused
    lvp = sp.Symbol("p_level", real=True)
    pM = ND("p", _M, (_A, _W), ((_S, sp.Integer(0)),), (lvp,), "pmf")
    assert not _close(raw, defs + [pM]).complete


def test_fubini_needs_the_same_product_measure():
    """ubar = vbar because both are the one double integral of b against
    q(z | a', w, 0) x p(m | a*, w, 0). Let v's inner law CONDITION on the held m
    (a kernel, not a product -- the held/conditional confusion) and the
    two are different functions: the rule must not fire."""
    from autoeif.conditional_closure import NuisanceDefinition as ND
    from autoeif.mediation_targets import transported_mediation_definitions

    defs = transported_mediation_definitions(_S, _W, _A, _Z, _M, _Y)
    w = STAR["W"]
    gap = sp.Function("ubar")(w) - sp.Function("vbar")(w)
    same = _close(gap, defs)
    assert same.expr == 0 and "fubini" in same.rules
    v = next(d for d in defs if d.name == "v")
    kernel = ND("v", v.target, v.free, v.fixed + ((_M, v.params[0]),), v.params)
    other = _close(gap, [kernel if d.name == "v" else d for d in defs])
    assert other.expr != 0 and "fubini" not in other.rules


def test_renamed_coordinates_and_binders_close_by_the_same_rules():
    """The rules read roles from the DEFINITIONS and density bindings, never
    from names: rename every coordinate (and so every binder) and the
    difference from the renamed reference still closes to 0."""
    from autoeif.conditional_closure import close_conditional_means
    from autoeif.mediation_targets import transported_mediation_definitions
    from benchmarks.literature_eif.references import E_modern as ref

    raw, bindings = _derivation()
    new = {"S": "R", "W": "X", "A": "D", "Z": "L", "M": "K", "Y": "V"}
    sym = {sp.Symbol(o, real=True): sp.Symbol(n, real=True) for o, n in new.items()}
    sym.update({sp.Symbol(f"{o}_star", real=True): sp.Symbol(f"{n}_star", real=True)
                for o, n in new.items()})
    raw2 = raw.xreplace(sym)
    import dataclasses

    heads = {}
    b2 = {}
    for b in bindings.values():
        nm = "f_" + "_".join(new[c] for c in b.coordinates)
        heads[b.name] = nm
        b2[nm] = dataclasses.replace(
            b, name=nm, coordinates=tuple(new[c] for c in b.coordinates),
            integrated_out=tuple(new[c] for c in b.integrated_out))
    raw2 = raw2.replace(lambda f: isinstance(f, sp.Function) and type(f).__name__ in heads,
                        lambda f: sp.Function(heads[type(f).__name__])(*f.args))
    R, X, D, L, K, V = (sym[sp.Symbol(c, real=True)] for c in COORDS)
    defs = transported_mediation_definitions(R, X, D, L, K, V)
    named = ref.E04_NAMED_REFERENCE.xreplace(sym)
    cr = close_conditional_means(raw2 - named, definitions=defs, bindings=b2,
                                 binary=("R", "D"), psi=ref.E04_THETA)
    assert cr.expr == 0, cr.unrecognised


# ---------------------------------------------------------------------------
# the typed kind
# ---------------------------------------------------------------------------
import json  # noqa: E402
import tempfile  # noqa: E402

from autoeif.formal import routes as R  # noqa: E402
from autoeif.formal.config import DEFAULT_CONFIG  # noqa: E402
from autoeif.ir import from_sympy  # noqa: E402
from autoeif.spec import ProblemSpec, SpecError  # noqa: E402

lean_available = pytest.mark.skipif(
    not DEFAULT_CONFIG.available(),
    reason="Lean toolchain / prebuilt StatLean oleans not available here",
)
ROLE_KEYS = ("population", "covariate", "treatment", "intermediate", "mediator", "outcome")


def _d(names=COORDS, observation=None, active=1, control=0):
    est = {"kind": "transported_mediation", **dict(zip(ROLE_KEYS, names)),
           "active": active, "control": control}
    return {"estimand": est,
            "model": {"kind": "nonparametric", "observation": list(observation or names)}}


def _spec(d):
    s = ProblemSpec.from_dict(d)
    s.validate()
    return s


def _small_law(d):
    """ONE dependent binary law (the first of ``_dependent_weights``), its
    support laid out in the spec's observation order: enough for the steps
    whose subject is not the numerics (the certificate, renamed input)."""
    from autoeif.numeric import DiscreteLaw

    est, obs = d["estimand"], d["model"]["observation"]
    role_of = {est[k]: c for k, c in zip(ROLE_KEYS, COORDS)}
    weights = _dependent_weights()[0]
    pts = list(itertools.product((0, 1), repeat=6))
    by_role = {pt: w for pt, w in zip(pts, weights)}
    support, probs = [], []
    total = sum(weights)
    for pt in pts:
        vals = dict(zip(COORDS, pt))
        support.append(tuple(Fraction(vals[role_of[n]]) for n in obs))
        probs.append(Fraction(by_role[pt], total))
    return DiscreteLaw(tuple(obs), tuple(support), tuple(probs), "dependent-binary")


@lru_cache(maxsize=None)
def _run_json(dj, fast):
    from autoeif.pipeline import run

    d = json.loads(dj)
    kw = {"laws": [_small_law(d)]} if fast else {}
    with tempfile.TemporaryDirectory() as tmp:
        return run(_spec(d), artifact_dir=tmp, skip_formal=True, **kw)


def _run(d, fast=False):
    return _run_json(json.dumps(d, sort_keys=True), fast)


@pytest.mark.parametrize("mutate,match", [
    (lambda d: d["estimand"].update(control=1), "different levels"),
    (lambda d: d["estimand"].update(active=2), "0 or 1"),
    (lambda d: d["estimand"].update(mediator="Z"), "distinct"),
])
def test_the_typed_input_is_validated(mutate, match):
    d = _d()
    mutate(d)
    with pytest.raises(SpecError, match=match):
        _spec(d)


def _typed_spelling(expr):
    """A named-object expression in the typed pipeline's spelling: θ^T as
    ``psi_plug``, each binary pmf through its level-one value, and vbar as ubar
    (one function: the closure's ``fubini`` rule, checked on the definitions)."""
    from benchmarks.literature_eif.references import E_modern as ref

    e = expr.xreplace({ref.E04_THETA: sp.Symbol("psi_plug", real=True)})
    e = e.replace(lambda f: isinstance(f, sp.Function) and type(f).__name__ == "vbar",
                  lambda f: sp.Function("ubar")(*f.args))
    return e.replace(
        lambda f: isinstance(f, sp.Function) and type(f).__name__ in ("g", "e", "t")
        and f.args[0] == 0, lambda f: 1 - sp.Function(type(f).__name__)(1, *f.args[1:]))


def _zero(diff):
    stars = {x for x in diff.free_symbols if x.name in ("S_star", "A_star")}
    num = sp.expand(sp.fraction(sp.together(diff))[0])
    num = sp.expand(num.xreplace({p: p.base for p in num.atoms(sp.Pow)
                                  if p.base in stars and p.exp.is_Integer and p.exp > 1}))
    return num == 0


def test_the_typed_candidate_is_the_named_reference():
    """The typed pipeline's derived candidate IS Theorem 2 in the source's
    named objects, on all four (population, treatment) cells."""
    from benchmarks.literature_eif.references import E_modern as ref

    r = _run(_d())
    assert _zero(r.candidate_sympy - _typed_spelling(ref.E04_NAMED_REFERENCE))


def test_the_typed_candidate_passes():
    from autoeif.mediation_targets import TRANSPORT_NUISANCES

    r = _run(_d())
    assert r.numerical.status == "PASS", r.numerical.to_dict()
    assert {type(f).__name__ for f in r.candidate_sympy.atoms(sp.Function)} <= \
        set(TRANSPORT_NUISANCES)


def test_swapped_arms_and_renamed_reordered_coordinates_pass():
    """a' = 0, a* = 1 is a different estimand with its own candidate; renamed
    coordinates (one of them a reserved Lean name) in another order change
    nothing but names."""
    for d in (_d(active=0, control=1),
              _d(names=("T", "X", "D", "L", "K", "u"),
                 observation=("u", "K", "T", "L", "X", "D"))):
        r = _run(d, fast=True)
        assert r.numerical.status == "PASS", (d, r.numerical.to_dict())


def _mutant_typed(which):
    return _typed_spelling(_mutants()[which]())


def _verify(spec, expr, laws, extra=None):
    from autoeif.mediation_targets import TRANSPORT_NUISANCES
    from autoeif.numeric import verify_candidate
    from autoeif.pipeline import _tm_nuisance_impls

    names = set(TRANSPORT_NUISANCES) | set(extra or {})
    node = from_sympy(expr, nuisance_names=names, param_names={"psi_plug"})
    return verify_candidate(spec, node, laws=laws,
                            nuisances={**_tm_nuisance_impls(spec), **(extra or {})})


def _u_cond_impl(spec):
    """u with Z CONDITIONED ON instead of held (the held/conditional confusion)."""
    from autoeif.numeric import tm_parts

    p = spec.estimand.params
    roles = {"S": p["population"], "W": p["covariate"], "A": p["treatment"],
             "Z": p["intermediate"], "M": p["mediator"], "Y": p["outcome"]}

    def u_cond(z, w, *, law):
        tp = tm_parts(law, roles, (p["active"], p["control"]))
        den = tp.mass(S=0, A=tp.a0, W=w, Z=z)
        return sum((tp.b(tp.a1, z, m, w) * tp.mass(S=0, A=tp.a0, W=w, Z=z, M=m) / den
                    for m in tp.vals["M"] if tp.mass(S=0, A=tp.a0, W=w, Z=z, M=m)),
                   Fraction(0))
    return {"u_cond": u_cond}


@pytest.mark.parametrize("which", ["correct", "bare_centring", "no_transport_odds",
                                   "marginal_for_conditional_r", "conditional_u_for_held_u",
                                   "arm_swap", "population_swap", "t_dropped"])
def test_the_exact_layer_separates_the_reference_from_its_mutants(which):
    from benchmarks.literature_eif.references import E_modern as ref

    d = _d()
    s = _spec(d)
    expr = (_typed_spelling(ref.E04_NAMED_REFERENCE) if which == "correct"
            else _mutant_typed(which))
    extra = _u_cond_impl(s) if which == "conditional_u_for_held_u" else None
    status = _verify(s, expr, [_small_law(d)], extra).status
    assert status == ("PASS" if which == "correct" else "FAIL"), (which, status)


def test_zero_overlap_is_not_passed():
    """No SOURCE mass at W = 0: b and the selection odds are undefined there.
    The exact layer must not report the candidate as an influence function."""
    from autoeif.numeric import DiscreteLaw, verify_candidate
    from autoeif.pipeline import _tm_nuisance_impls

    d = _d()
    s = _spec(d)
    pts, wts = [], []
    for s_, w, a, z, m, y in itertools.product((0, 1), repeat=6):
        if s_ == 1 and w == 0:
            continue
        pts.append(tuple(Fraction(v) for v in (s_, w, a, z, m, y)))
        wts.append(1 + s_ + 2 * z + m + y + a * w)
    total = sum(wts)
    law = DiscreteLaw(COORDS, tuple(pts), tuple(Fraction(x, total) for x in wts),
                      "no-source-at-W0")
    r = _run(d)
    res = verify_candidate(s, r.candidate_node, laws=[law], nuisances=_tm_nuisance_impls(s))
    assert res.status != "PASS", res.to_dict()


def test_names_that_would_share_one_lean_identifier_are_declined(monkeypatch):
    """Every user name is spelled obs_<name>, so T and obs_T are
    obs_T and obs_obs_T: distinct. Two spellings meet only through a reservation that
    itself starts with obs_ -- that genuine collision is declined."""
    from autoeif.formal import transported_mediation_codegen as tmc
    from autoeif.formal.lean_names import Reservations

    s = _spec(_d(names=("T", "W", "A", "Z", "M", "obs_T")))
    assert tmc.name_clash(s) is None
    assert (tmc.names(s)["lean"]["s"], tmc.names(s)["lean"]["y"]) == ("obs_T", "obs_obs_T")
    monkeypatch.setattr(tmc, "_NAMES", Reservations(
        tmc._placeholder_text, tmc._PLACEHOLDERS.values(), extra=tmc._RESERVED | {"obs_T"}))
    route = R.TransportedMediationRoute()
    assert not route.applies(s, None)
    assert "obs_obs_T" in route.why_not(s, None)


# ---------------------------------------------------------------------------
# the lift
# ---------------------------------------------------------------------------
def test_e04_lifts_with_its_own_roles():
    from autoeif.lift import lift_dsl_estimand
    from autoeif.symbols import reset_registry
    from benchmarks.literature_eif.specs import E04_transported_mediation as e04

    reset_registry()
    lift = lift_dsl_estimand(e04._build().estimand)
    assert lift.kind == "transported_mediation"
    est = lift.spec_dict["estimand"]
    assert tuple(est[k] for k in ROLE_KEYS) == COORDS
    assert (est["active"], est["control"]) == (1, 0)
    reset_registry()


def _build_with(names, a1=1, a0=0, divide=True):
    """E04's functional over renamed coordinates through the production
    builder (registered in the given order); ``divide=False`` drops the
    division by P(S = 0) -- a DIFFERENT estimand, P(S = 0) θ^T."""
    from autoeif import RV
    from autoeif.dsl import Estimand
    from autoeif.mediation_targets import transported_mediation_target

    rvs = {n: RV(n, continuous=(n == names[5])) for n in names}
    est = transported_mediation_target(*(rvs[n] for n in names), a1, a0)
    if divide:
        return est
    expr = est.expr
    t_s0 = [x for x in sp.preorder_traversal(expr) if isinstance(x, sp.Pow) and x.exp == -1
            and isinstance(x.base, sp.Integral) and len(x.base.limits) == 1
            and x.base.limits[0][0].name == names[1]]
    assert len(t_s0) == 1
    return Estimand(expr.xreplace({t_s0[0]: 1}))


def test_renamed_input_lifts_with_its_roles_read_off_the_functional():
    from autoeif.lift import lift_dsl_estimand
    from autoeif.symbols import reset_registry

    reset_registry()
    names = ("Pop", "Cov", "Trt", "Int", "Med", "Out")
    lift = lift_dsl_estimand(_build_with(names, a1=0, a0=1))
    est = lift.spec_dict["estimand"]
    assert tuple(est[k] for k in ROLE_KEYS) == names
    assert (est["active"], est["control"]) == (0, 1)
    reset_registry()


def test_the_functional_without_the_target_population_division_is_not_lifted():
    from autoeif.lift import LiftRefused, lift_dsl_estimand
    from autoeif.symbols import reset_registry

    reset_registry()
    with pytest.raises(LiftRefused):
        lift_dsl_estimand(_build_with(COORDS, divide=False))
    reset_registry()


def test_e04s_derivation_aligns_with_the_typed_candidate():
    from autoeif.lift import align_candidates, lift_dsl_estimand, run_lifted
    from autoeif.pipeline import _derive
    from autoeif.symbols import reset_registry
    from benchmarks.literature_eif.specs import E04_transported_mediation as e04

    reset_registry()
    b = e04._build()
    lift = lift_dsl_estimand(b.estimand)
    res = _derive(b.estimand, nuisances=None)
    with tempfile.TemporaryDirectory() as tmp:
        pres = run_lifted(lift, skip_formal=True, artifact_dir=tmp)
    align = align_candidates(lift, res.raw, dict(res.density_bindings), pres.candidate_sympy)
    assert align["aligned"], align
    assert pres.numerical.status == "PASS", pres.numerical.to_dict()
    reset_registry()


# ---------------------------------------------------------------------------
# the kernel
# ---------------------------------------------------------------------------
def _check(art, tmp_path, name, binding=None):
    from autoeif.formal.runner import check_artifact

    return check_artifact(art.source, art.theorem_name, tmp_path / name, timeout=3000,
                          expected_type=art.expected_type,
                          candidate_binding=binding or art.candidate_binding,
                          prelude_pins=getattr(art, "prelude_pins", ()))


def _layout(expr):
    """``expr`` in the pipeline's layout: the binary normal form over the
    population and the treatment, collected in the outcome-level atoms."""
    from autoeif.mediation_targets import TRANSPORT_NUISANCES
    from autoeif.pipeline import binary_normal_form

    stars = [next(x for x in expr.free_symbols if x.name == n) for n in ("S_star", "A_star")]
    linear = [f for f in expr.atoms(sp.Function)
              if type(f).__name__ in ("b", "u", "ubar", "v", "vbar")]
    linear += [x for x in expr.free_symbols if x.name in ("Y_star", "psi_plug")]
    return from_sympy(binary_normal_form(expr, stars, linear),
                      nuisance_names=TRANSPORT_NUISANCES, param_names={"psi_plug"})


@lean_available
@pytest.mark.parametrize("d", [_d(), _d(active=0, control=1),
                               _d(names=("T", "X", "D", "L", "K", "u"),
                                  observation=("u", "K", "T", "L", "X", "D"))],
                         ids=["default", "arms_swapped", "renamed_reserved"])
def test_the_certificate_verifies_bound(d, tmp_path):
    s = _spec(d)
    art = R.TransportedMediationRoute().generate(s, _run(d, fast=True).candidate_node)
    res = _check(art, tmp_path, "c.lean")
    assert res.status == "VERIFIED", res.to_dict()
    assert res.type_checked and res.candidate_bound and res.derivative_bound
    assert set(res.axioms) <= {"propext", "Classical.choice", "Quot.sound"}


@lean_available
@pytest.mark.parametrize("which", ["correct", "bare_centring", "no_transport_odds",
                                   "marginal_for_conditional_r", "arm_swap",
                                   "population_swap"])
def test_a_wrong_candidate_is_rejected_by_the_kernel(which, tmp_path):
    """Mutants in the pipeline's own layout fail as PROOFS; the reference in the
    same layout is the positive control."""
    from benchmarks.literature_eif.references import E_modern as ref

    s = _spec(_d())
    expr = (_typed_spelling(ref.E04_NAMED_REFERENCE) if which == "correct"
            else _mutant_typed(which))
    art = R.TransportedMediationRoute().generate(s, _layout(expr))
    res = _check(art, tmp_path, f"{which}.lean")
    if which == "correct":
        assert res.status == "VERIFIED" and res.candidate_bound and res.derivative_bound, \
            res.to_dict()
    else:
        assert res.status == "PROOF_FAILED", (which, res.to_dict())


@lean_available
@pytest.mark.parametrize("tamper", ["deriv", "hrepr"])
def test_a_tampered_binding_is_refused(tamper, tmp_path):
    from autoeif.formal import transported_mediation_codegen as tmc

    d = _d()
    s = _spec(d)
    art = R.TransportedMediationRoute().generate(s, _run(d, fast=True).candidate_node)
    b = list(art.candidate_binding)
    if tamper == "deriv":
        b[1] = tmc.deriv_binding(s, scale="2")
    else:
        b[2] = b[2].replace("(u (obs_Z ω) (obs_W ω))", "(v (obs_M ω) (obs_W ω))", 1)
        assert b[2] != art.candidate_binding[2]
    res = _check(art, tmp_path, f"tamper_{tamper}.lean", binding=tuple(b))
    assert res.status != "VERIFIED" or not res.derivative_bound or not res.candidate_bound, \
        res.to_dict()


@lean_available
def test_e04_reaches_a_bound_certificate_through_the_lift():
    from autoeif.lift import align_candidates, lift_dsl_estimand, run_lifted
    from autoeif.pipeline import _derive
    from autoeif.symbols import reset_registry
    from benchmarks.literature_eif.specs import E04_transported_mediation as e04

    reset_registry()
    b = e04._build()
    lift = lift_dsl_estimand(b.estimand)
    res = _derive(b.estimand, nuisances=None)
    with tempfile.TemporaryDirectory() as tmp:
        pres = run_lifted(lift, skip_formal=False, artifact_dir=tmp)
    align = align_candidates(lift, res.raw, dict(res.density_bindings), pres.candidate_sympy)
    assert align["aligned"], align
    f = pres.formal
    assert f is not None and f.status == "VERIFIED", getattr(f, "to_dict", lambda: f)()
    reset_registry()


def test_binder_checks_do_not_depend_on_density_bindings():
    """With NO density bindings the closure still knows the coordinates (from
    the definitions and the atoms), so the binder guard still refuses: the
    held atom with Z integrated is not u(Z, w)."""
    from autoeif.conditional_closure import close_conditional_means
    from autoeif.mediation_targets import transported_mediation_definitions

    kappa = sp.Symbol("kappa")
    cr = close_conditional_means(kappa * _atoms()["integrated"],
                                 definitions=transported_mediation_definitions(
                                     _S, _W, _A, _Z, _M, _Y),
                                 bindings={}, binary=("S", "A"))
    assert not cr.complete, cr.expr


def test_bayes_never_drops_a_coordinate_the_integrand_reads():
    """E[A · h(W) | S = 0, A = 1] keeps A in its integrand: dropping the
    conditioning A = 1 by Bayes' rule without substituting it first would be
    wrong, so the rule refuses."""
    from autoeif.symbols import Expectation

    kappa = sp.Symbol("kappa")
    ub = sp.Function("ubar")(_W)
    cr = _close(kappa * Expectation(_A * ub, sp.Eq(_S, 0), sp.Eq(_A, 1)))
    assert "bayes" not in cr.rules, (cr.rules, cr.expr)


# ---------------------------------------------------------------------------
# held values, fixed levels under Fubini, coordinate names
# ---------------------------------------------------------------------------
def test_a_held_value_is_never_read_as_an_integrated_coordinate():
    """`Held(Z)` spells its value with the coordinate's own name. The atom
    E[u(Z, W*) | S=0, W=W*, A=1, Held(Z)] is u(Z, W*) -- Z is NOT averaged -- so
    it must not be named ubar(W*) = E[u(Z, W*) | S=0, W=W*, A=1]."""
    from autoeif.symbols import Expectation, Held

    kappa = sp.Symbol("kappa")
    atom = Expectation(sp.Function("u")(_Z, STAR["W"]), sp.Eq(_S, 0), sp.Eq(_W, STAR["W"]),
                       sp.Eq(_A, 1), Held(_Z))
    cr = _close(kappa * atom)
    assert not cr.complete, cr.expr
    assert sp.Function("ubar")(STAR["W"]) not in cr.expr.atoms(sp.Function)


def test_fubini_refuses_an_integrand_that_reads_a_fixed_level():
    """Two iterated means whose inner integrand reads a coordinate the nests FIX
    read it at the nest's level; equal law sets do not make them one object, so
    no product form is read off."""
    from autoeif.conditional_closure import NuisanceDefinition as ND
    from autoeif.conditional_closure import _Closer

    X, Y, A, W = (sp.Symbol(n, real=True) for n in ("X", "Y", "A", "W"))
    lv = sp.Symbol("lvl", real=True)
    inner = ND("D1", Y * lv * A, (W,), ((A, sp.Integer(0)),), (lv,))
    outer = ND("N1", sp.Function("D1")(X, W), (W,), ((A, sp.Integer(1)),))
    c = _Closer([inner, outer], None, (), {X, Y, A, W}, None, None)
    assert c._product_form(outer) is None
    # control: the same shape without the fixed coordinate in the integrand
    inner_ok = ND("D2", Y * lv, (W,), ((A, sp.Integer(0)),), (lv,))
    outer_ok = ND("N2", sp.Function("D2")(X, W), (W,), ((A, sp.Integer(1)),))
    c_ok = _Closer([inner_ok, outer_ok], None, (), {X, Y, A, W}, None, None)
    assert c_ok._product_form(outer_ok) is not None


@pytest.mark.parametrize("names", [("S", "W", "A", "Z", "at", "Y"),
                                   ("S", "W", "A", "Z", "ZZ", "Y"),
                                   ("S", "W", "A", "Z", "a", "Y"),
                                   ("Pop", "Cov", "Trt", "Int", "Med", "Out")],
                         ids=["mediator_at", "mediator_ZZ", "mediator_a", "words"])
def test_the_closure_does_not_depend_on_the_coordinate_names(names):
    """A mediator that sorts after the intermediate confounder must not leave
    Fubini's renamed head unnamed (DERIVATION_FAILED); naming runs again after
    Fubini."""
    from autoeif.pipeline import Verdict, run

    d = _d(names=names)
    with tempfile.TemporaryDirectory() as tmp:
        r = run(_spec(d), artifact_dir=tmp, skip_formal=True, laws=[_small_law(d)])
    assert r.verdict != Verdict.DERIVATION_FAILED, getattr(r, "error", "")
    assert r.numerical is not None and r.numerical.status == "PASS", r.numerical


# ---------------------------------------------------------------------------
# the design: v̄ = ū is derived from the held definitions, not assumed
# ---------------------------------------------------------------------------
_TRANSPORT_FIELDS = [
    "le1", "le2", "S_binary", "IA1_binary", "IA0_binary", "S_meas1", "IA1_meas1", "IA0_meas1",
    "S_meas2", "IA1_meas2", "wY_meas", "wU_meas", "wV_meas", "B_meas", "Ub_meas", "wY_bdd",
    "wU_bdd", "wV_bdd", "c_pos", "r_pos", "g_pos", "e_pos", "t_pos", "t_mass", "Y_L2", "U_L2",
    "V_L2", "Ub_L2", "reg_b", "reg_u", "reg_v", "Ub_at", "Vbar_at", "held"]
#: The source's definitions of u, ū, v, v̄ as held iterated integrals against the two
#: target-arm kernels, with Fubini's integrability condition.
_HELD_FIELDS = ["kZ_prob", "kM_prob", "b_int", "u_def", "ubar_def", "v_def", "vbar_def"]


def _transport_prelude() -> str:
    from pathlib import Path

    return (Path(__file__).resolve().parents[1] / "lean" / "proofs"
            / "TransportedMediation.lean").read_text(encoding="utf-8")


def test_vbar_equals_ubar_is_derived_from_the_held_definitions():
    """No field of `TransportLaw` states v̄ = ū. Its fields include the source's held
    definitions (`HeldDefinitions`: u, ū, v, v̄ as iterated integrals of b(a', ·, ·, w)
    against κZ(w), κM(w), plus Fubini's integrability condition), and v̄ = ū is a
    theorem (`HeldDefinitions.fubini`, `TransportLaw.fubini`)."""
    import re

    text = _transport_prelude()
    block = text[text.index("structure TransportLaw"):text.index("\nvariable {P : Measure")]
    assert re.findall(r"^  ([A-Za-z_0-9]+) :", block, flags=re.M) == _TRANSPORT_FIELDS
    assert "held : HeldDefinitions κZ κM b u ubar v vbar" in block
    held = text[text.index("structure HeldDefinitions"):text.index("theorem HeldDefinitions.fubini")]
    assert re.findall(r"^  ([A-Za-z_0-9]+) :", held, flags=re.M) == _HELD_FIELDS
    assert "Integrable (fun p : 𝒵 × ℳ => b p.1 p.2 w) ((κZ w).prod (κM w))" in held
    for name in ("HeldDefinitions.fubini", "TransportLaw.fubini"):
        assert re.search(rf"^theorem {re.escape(name)}\b", text, flags=re.M), name
    assert "integral_integral_swap" in text
    assert "import Mathlib.MeasureTheory.Integral.Prod" in text


@pytest.mark.parametrize("d", [_d(), _d(active=0, control=1)], ids=["default", "arms_swapped"])
def test_the_law_binds_the_held_definitions_from_the_estimand(d):
    """The certificate quantifies over the two kernels and binds the covariate, the
    source regression at the ACTIVE arm and the heads u, ubar, v, vbar -- in the
    declared statement, which is pinned outside the artifact."""
    from autoeif.formal import transported_mediation_codegen as tmc
    from autoeif.formal.lean_codegen import lean_expr
    from autoeif.ir import Const

    s = _spec(d)
    n = tmc.names(s)
    a1 = lean_expr(Const(Fraction(n["a1"])))
    held = f"{n['lean']['w']} κZ κM (fun z x w => b {a1} z x w) u ubar v vbar"
    assert tmc.law_args(s).endswith(held)
    assert "(κZ κM : ℝ → Measure ℝ)" in tmc.hyp_binder(s)
    assert tmc.hyp_binder(s) in tmc.expected_type(s)


def test_the_route_lists_the_law_fields_and_derives_fubini():
    from autoeif.assumptions import check_not_circular

    d = _d()
    art = R.TransportedMediationRoute().generate(_spec(d), _run(d, fast=True).candidate_node)
    tags = [a.split("]", 1)[0] + "]" for a in art.assumptions]
    assert tags == ["[probability_law]", "[locally_nonparametric_model]",
                    "[binary_population_and_treatment]", "[positivity]",
                    "[square_integrability]", "[nuisance_identities]", "[held_definitions]",
                    "[fubini_integrability]", "[measurability]"]
    text = "\n".join(art.assumptions)
    for f in _TRANSPORT_FIELDS[:-1]:
        assert f"`{f}`" in text, f
    for f in _HELD_FIELDS:
        assert f"`held.{f}`" in text, f
    assert "DERIVED" in text and "`HeldDefinitions.fubini`" in text
    assert "assumed (not proved)" not in text
    assert "import Mathlib.MeasureTheory.Integral.Prod" in art.source
    assert "fubini : ∀ ω, Vbar ω = Ub ω" not in art.source
    check_not_circular(art.assumptions)


# ---------------------------------------------------------------------------
# the nonvacuity witness (lean/proofs/TransportedMediationWitness.lean)
# ---------------------------------------------------------------------------
_WITNESS = "TransportedMediationWitness.lean"
#: The 64-atom law: every field of `TransportLaw` (the held definitions against the
#: two-point target-arm kernels included), the derived v̄ = ū, the headline applied,
#: the named objects proved to be the conditional laws they name, the nine audit
#: mutants failing, and the held definitions shown load-bearing (`fubini_not_implied`,
#: `fubini_needed`: perturbing v by +1 keeps every other field, breaks v_def and
#: v̄ = ū, and moves the representer's mean to 1).
_WITNESS_THEOREMS = (
    "reg_bW", "reg_uW", "reg_vW", "fubiniW", "heldW", "Ub_atW", "Vbar_atW", "witness_law",
    "fubini_derived", "witness_isEIF", "theta_eq", "candidate_not_ae_zero", "selection_c",
    "target_g", "target_q", "target_r", "target_e", "target_pM", "target_M_given_Z",
    "target_bS0", "transport_odds_values", "q_ne_r", "b_ne_bS0", "Y_not_u2_measurable",
    "named_eq_candidate", "bare_centring_fails", "no_transport_odds_fails",
    "marginal_for_conditional_r_fails", "conditional_u_for_held_u_fails",
    "conditional_v_without_hZ_fails", "outcome_regression_from_target_fails",
    "arm_swap_fails", "population_swap_fails", "t_dropped_fails", "fubini_not_implied",
    "fubini_needed", "Generated.rb_b2r", "Generated.generated_law_inhabited")


def test_the_witness_embeds_the_prelude_and_proves_its_claims():
    from _lean_witness import assert_witness_code, witness_tail

    tail = witness_tail("TransportedMediation.lean", _WITNESS)
    assert "namespace AutoEIF.TransportedMediationWitness" in tail
    assert_witness_code(_WITNESS, tail, [t.split(".")[-1] for t in _WITNESS_THEOREMS])


def test_the_witness_inhabits_the_generated_hypothesis_verbatim():
    """The bridge after the witness proves `TransportLaw P u1 u2 <law_args>` with the
    codegen's CURRENT `law_args` text for the default spec (the ties U = u(Z, W),
    Ub = ū(W), V = v(M, W), Vbar = v̄(W), B = b(a', Z, M, W) and the held heads), so the
    certificate's declared hypothesis -- not only the prelude's structure -- is
    inhabited."""
    from _lean_witness import PROOFS

    from autoeif.formal import transported_mediation_codegen as tmc

    text = (PROOFS / _WITNESS).read_text(encoding="utf-8")
    bridge = text.split("namespace AutoEIF.TransportedMediationWitness.Generated", 1)[1]
    assert f"TransportLaw P u1 u2 {tmc.law_args(_spec(_d()))} := by" in bridge


@lean_available
def test_the_witness_compiles_with_standard_axioms(tmp_path):
    from _lean_witness import check_witness_kernel

    check_witness_kernel(_WITNESS, "AutoEIF.TransportedMediationWitness.witness_isEIF",
                         _WITNESS_THEOREMS, tmp_path)
