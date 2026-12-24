"""E03 -- stochastic interventional mediation under an exponential tilt.

The exact nested integral and intervention distribution from the
source's theorem; a reference built independently of the candidate; guarded
partial-conditional normalisation (``∫ g f(V, C) dV = f(C) E[g | C]``) with
explicit remaining variables; the P-dependent tilt's treatment-law block.
Audits: correlated variables, a nonconstant mediator mechanism, arm swaps,
marginal versus conditional law, dummy-binder renaming -- not only the literal
E03 expression.
"""
from __future__ import annotations

import itertools
from fractions import Fraction

import pytest
import sympy as sp

from autoeif.symbols import reset_registry

COORDS = ("Y", "A", "Z", "W")


def _primitive_value(law, o, eps):
    """E03_REFERENCE (the primitive transcription) at one observation."""
    from benchmarks.literature_eif.references import E_modern as ref

    def p(**c):
        return law.marginal_prob(c)

    def m(a, z, w):
        return law.cond_expect(lambda v: v["Y"],
                               lambda v: v["A"] == a and v["Z"] == z and v["W"] == w)

    def phi(a, w):
        return sum((m(a, z, w) * p(Z=z, W=w) / p(W=w) for z in law.values("Z")), Fraction(0))

    def gd(a, w):
        g1, g0 = p(A=1, W=w), p(A=0, W=w)
        return (eps * g1 if a == 1 else g0) / (eps * g1 + g0)
    theta = sum((p(Z=z, W=w) * m(a, z, w) * gd(a, w) for a in (0, 1)
                 for z in law.values("Z") for w in law.values("W")), Fraction(0))
    a, z, w = o["A"], o["Z"], o["W"]
    vals = {ref.E03_Y: Fraction(o["Y"]), ref.E03_EPS: eps,
            ref.E03_IND0: int(a == 0), ref.E03_IND1: int(a == 1),
            ref.E03_GW0: p(A=0, W=w), ref.E03_GW1: p(A=1, W=w),
            ref.E03_E0: p(A=0, Z=z, W=w), ref.E03_E1: p(A=1, Z=z, W=w),
            ref.E03_M0: m(0, z, w), ref.E03_M1: m(1, z, w),
            ref.E03_PHI0: phi(0, w), ref.E03_PHI1: phi(1, w),
            ref.E03_PHIBAR: sum((phi(b, w) * gd(b, w) for b in (0, 1)), Fraction(0)),
            ref.E03_THETA: theta}
    return Fraction(sp.Rational(sp.together(
        ref.E03_REFERENCE.subs({k: sp.Rational(v) for k, v in vals.items()},
                               simultaneous=True)))), theta, m, phi, p


def _named_value(expr, law, o, eps):
    """A named-nuisance expression (m, g, e, phi at the observation symbols)
    evaluated at one observation, nuisances filled in from the law."""
    from benchmarks.literature_eif.references import E_modern as ref

    _, theta, m, phi, p = _primitive_value(law, o, eps)
    z, w = o["Z"], o["W"]
    S = {n: sp.Symbol(f"{n}_star", real=True) for n in COORDS}
    f = {n: sp.Function(n) for n in ("m", "g", "e", "phi")}
    vals = {}
    for a in (0, 1):
        vals[f["g"](a, S["W"])] = p(A=a, W=w) / p(W=w)
        vals[f["e"](a, S["Z"], S["W"])] = p(A=a, Z=z, W=w) / p(Z=z, W=w)
        vals[f["m"](a, S["Z"], S["W"])] = m(a, z, w)
        vals[f["phi"](a, S["W"])] = phi(a, w)
    sub = {S["Y"]: Fraction(o["Y"]), S["A"]: o["A"], S["Z"]: z, S["W"]: w,
           ref.E03_EPSILON: eps, ref.E03_THETA: theta}
    return Fraction(sp.Rational(sp.together(expr.xreplace(vals).xreplace(sub))))


def _laws():
    """The case's own law plus two with correlated coordinates and a mediator
    mechanism that moves with (A, W) -- independence can conceal the bug."""
    from benchmarks.literature_eif.specs import E03_stochastic_mediation as e03
    from benchmarks.literature_eif.specs.E00_common import small_denominator_laws

    case = e03._numeric().laws
    weights = []
    for k in (1, 2):
        wts = []
        for y, a, z, w in itertools.product((0, 1), repeat=4):
            wts.append(1 + k * (3 * a * z + 2 * z * w + y * (a + z) + (k + 1) * a * w))
        weights.append(wts)
    extra = small_denominator_laws(list(COORDS), {c: [0, 1] for c in COORDS}, weights)
    return list(case) + list(extra)


def test_the_extra_laws_have_a_moving_mediator_mechanism():
    for law in _laws()[1:]:
        p = law.marginal_prob
        mech = {(a, w): p({"Z": 1, "A": a, "W": w}) / p({"A": a, "W": w})
                for a in (0, 1) for w in (0, 1)}
        assert len(set(mech.values())) == 4, mech


def test_the_named_reference_equals_the_primitive_transcription():
    from benchmarks.literature_eif.references import E_modern as ref
    from benchmarks.literature_eif.specs import E03_stochastic_mediation as e03

    for law in _laws():
        for pt in law.atoms:
            o = dict(zip(COORDS, pt))
            want = _primitive_value(law, o, e03.EPSILON)[0]
            assert _named_value(ref.E03_NAMED_REFERENCE, law, o, e03.EPSILON) == want


# ---------------------------------------------------------------------------
# the closure
# ---------------------------------------------------------------------------
def _closed(build=None, definitions=None, target=None, binary=("A",)):
    from autoeif.conditional_closure import close_conditional_means
    from autoeif.pipeline import _derive
    from benchmarks.literature_eif.references import E_modern as ref
    from benchmarks.literature_eif.specs import E03_stochastic_mediation as e03

    reset_registry()
    b = (build or e03._build)()
    res = _derive(b.estimand, nuisances=None)
    cr = close_conditional_means(
        res.raw, definitions=definitions if definitions is not None else e03._paper_definitions(),
        bindings=res.density_bindings, binary=binary,
        target=target if target is not None else e03._identification_target(),
        psi=ref.E03_THETA)
    reset_registry()
    return cr


def _zero(expr, a="A_star"):
    """``expr`` is 0 on A ∈ {0, 1}, with each binary pmf written through its
    level-one value."""
    plain = expr.xreplace({s: sp.Symbol(s.name) for s in expr.free_symbols})
    plain = plain.replace(
        lambda f: isinstance(f, sp.Function) and type(f).__name__ in ("g", "e")
        and f.args[0] == 0, lambda f: 1 - type(f)(1, *f.args[1:]))
    num = sp.expand(sp.fraction(sp.together(plain))[0])
    s = sp.Symbol(a)
    num = sp.expand(num.xreplace({q: q.base for q in num.atoms(sp.Pow)
                                  if q.base == s and q.exp > 1}))
    return num == 0


def test_e03s_own_derivation_closes_to_the_named_reference():
    from benchmarks.literature_eif.references import E_modern as ref

    cr = _closed()
    assert cr.complete, cr.unrecognised[:4]
    assert {"tower", "bayes", "recognise"} <= set(cr.rules)
    assert _zero(cr.expr - ref.E03_NAMED_REFERENCE)


def _mutant(which):
    """The named reference with ONE piece broken."""
    from benchmarks.literature_eif.references import E_modern as ref

    r = ref.E03_NAMED_REFERENCE
    S = {n: sp.Symbol(f"{n}_star", real=True) for n in COORDS}
    g, e, phi = sp.Function("g"), sp.Function("e"), sp.Function("phi")
    if which == "arm_swap":                      # the exposure arms exchanged
        return r.xreplace({S["A"]: 1 - S["A"]})
    if which == "marginal_for_conditional":      # e(a | z, w) replaced by g(a | w)
        return r.replace(lambda f: isinstance(f, sp.Function) and type(f).__name__ == "e",
                         lambda f: g(f.args[0], f.args[2]))
    if which == "frozen_tilt":                   # no treatment-law block: D^A dropped
        return r.replace(lambda f: isinstance(f, sp.Function) and type(f).__name__ == "phi",
                         lambda f: sp.Integer(0))
    if which == "lemma_1_block":                 # D^A without g_δ/g (a fixed intervention)
        w = S["W"]
        den = ref.E03_EPSILON * g(1, w) + g(0, w)
        gd = {1: ref.E03_EPSILON * g(1, w) / den, 0: g(0, w) / den}
        phibar = sum(phi(b, w) * gd[b] for b in (0, 1))
        wrong = sum((S["A"] if a else 1 - S["A"]) * (phi(a, w) - phibar) for a in (0, 1))
        right = sum((S["A"] if a else 1 - S["A"]) * gd[a] / g(a, w) * (phi(a, w) - phibar)
                    for a in (0, 1))
        return r - right + wrong
    raise ValueError(which)


@pytest.mark.parametrize("which", ["arm_swap", "marginal_for_conditional", "frozen_tilt",
                                   "lemma_1_block"])
def test_a_broken_reference_is_not_the_closed_derivation(which):
    from benchmarks.literature_eif.specs import E03_stochastic_mediation as e03

    cr = _closed()
    bad = _mutant(which)
    assert not _zero(cr.expr - bad), which
    # and the exact values differ somewhere on the laws (not a symbolic accident)
    law = _laws()[1]
    assert any(_named_value(bad, law, dict(zip(COORDS, pt)), e03.EPSILON)
               != _primitive_value(law, dict(zip(COORDS, pt)), e03.EPSILON)[0]
               for pt in law.atoms), which


def _build_renamed():
    """E03's input with every coordinate and every dummy binder renamed."""
    from autoeif import RV, Estimand
    from autoeif.symbols import JOINT_DENSITY
    from benchmarks.literature_eif.harness.case import DslBundle

    Y = RV("Out", continuous=True)
    A = RV("T", continuous=False)
    Z = RV("Med", continuous=False)
    W = RV("Cov", continuous=False)
    Yv, Zv, Wv = Y.symbol(), Z.symbol(), W.symbol()
    f = JOINT_DENSITY
    Yp, Zp = sp.Symbol("u1", real=True), sp.Symbol("u2", real=True)
    eps = sp.Symbol("epsilon", positive=True)

    def p_azw(a):
        return sp.Integral(f(Yp, a, Zv, Wv), (Yp, -sp.oo, sp.oo))

    def m(a):
        return sp.Integral(Yv * f(Yv, a, Zv, Wv), (Yv, -sp.oo, sp.oo)) / p_azw(a)

    def p_aw(a):
        return sp.Integral(sp.Integral(f(Yp, a, Zp, Wv), (Yp, -sp.oo, sp.oo)),
                           (Zp, -sp.oo, sp.oo))
    p_zw, p_w = p_azw(0) + p_azw(1), p_aw(0) + p_aw(1)
    g1, g0 = p_aw(1) / p_w, p_aw(0) / p_w
    gd1, gd0 = eps * g1 / (eps * g1 + g0), g0 / (eps * g1 + g0)
    psi = sp.Integral(sp.Integral((m(0) * gd0 + m(1) * gd1) * p_zw, (Zv, -sp.oo, sp.oo)),
                      (Wv, -sp.oo, sp.oo))
    return DslBundle(estimand=Estimand(psi))


def test_renamed_coordinates_and_binders_close_by_the_same_rules():
    from autoeif.conditional_closure import NuisanceDefinition
    from benchmarks.literature_eif.references import E_modern as ref

    Y, A, Z, W = (sp.Symbol(n, real=True) for n in ("Out", "T", "Med", "Cov"))
    lv = {n: sp.Symbol(f"{n}_lv", real=True) for n in ("m", "g", "e", "phi")}
    defs = [NuisanceDefinition("m", Y, (Z, W), ((A, lv["m"]),), (lv["m"],)),
            NuisanceDefinition("g", A, (W,), (), (lv["g"],), "pmf"),
            NuisanceDefinition("e", A, (Z, W), (), (lv["e"],), "pmf"),
            NuisanceDefinition("phi", sp.Function("m")(lv["phi"]), (W,), (), (lv["phi"],))]
    g, m, eps = sp.Function("g"), sp.Function("m"), ref.E03_EPSILON
    target = (m(1, Z, W) * eps * g(1, W) + m(0, Z, W) * g(0, W)) / (eps * g(1, W) + g(0, W))
    cr = _closed(_build_renamed, defs, target, binary=("T",))
    assert cr.complete, cr.unrecognised[:4]
    ren = {sp.Symbol(f"{o}_star", real=True): sp.Symbol(f"{n}_star", real=True)
           for o, n in zip(COORDS, ("Out", "T", "Med", "Cov"))}
    assert _zero(cr.expr - ref.E03_NAMED_REFERENCE.xreplace(ren), a="T_star")


def test_a_missing_definition_leaves_the_closure_incomplete():
    from benchmarks.literature_eif.specs import E03_stochastic_mediation as e03

    defs = [d for d in e03._paper_definitions() if d.name != "e"]
    cr = _closed(definitions=defs)
    assert not cr.complete


def _e03_bindings():
    from autoeif.pipeline import _derive
    from benchmarks.literature_eif.specs import E03_stochastic_mediation as e03

    reset_registry()
    res = _derive(e03._build().estimand, nuisances=None)
    return res.density_bindings


def test_a_parameter_bound_to_an_integration_variable_is_not_recognised():
    """E[ E[Y | A, Z, W = w] | W = w ] averages over A (it is E[Y | W = w]); naming
    it phi(A, w) would capture the averaged A. Checked with E03's OWN
    definitions; the closure must refuse."""
    from autoeif.conditional_closure import close_conditional_means
    from autoeif.symbols import Expectation
    from benchmarks.literature_eif.specs import E03_stochastic_mediation as e03

    bindings = _e03_bindings()
    Y, A, Z, W = (sp.Symbol(n, real=True) for n in ("Y", "A", "Z", "W"))
    w = sp.Symbol("W_star", real=True)
    atom = Expectation(Expectation(Y, A, Z, sp.Eq(W, w)), sp.Eq(W, w))
    cr = close_conditional_means(atom, definitions=e03._paper_definitions(),
                                 bindings=bindings, binary=("A",))
    captured = [f for f in cr.expr.atoms(sp.Function)
                if type(f).__name__ == "phi" and f.has(A)]
    assert not captured, cr.expr
    assert not cr.complete
    reset_registry()


@pytest.mark.parametrize("which", ["integral", "bare_integral", "derivative",
                                   "substitution"])
def test_a_node_that_binds_or_transforms_the_variable_is_never_read_through(which):
    """E[ ∫₀¹ m(1, Z, w) dZ | W = w ]: the inner integral binds Z; matching
    m(1, Z, w) under it and differentiating through the integral sign would give
    phi(1, w)·∫₀¹ dZ. E[ ∂_Z m(1, Z, w) | W = w ] would close to 0, and
    E[ m(1, Z, w)|_{Z=0} | W = w ] to phi(1, w). The closure must refuse each and
    report the node as unrecognised."""
    from autoeif.conditional_closure import close_conditional_means
    from autoeif.symbols import Expectation
    from benchmarks.literature_eif.specs import E03_stochastic_mediation as e03

    bindings = _e03_bindings()
    Z, W = (sp.Symbol(n, real=True) for n in ("Z", "W"))
    w = sp.Symbol("W_star", real=True)
    m = sp.Function("m")
    kappa = sp.Symbol("kappa")
    node = {"integral": sp.Integral(m(1, Z, w), (Z, 0, 1)),
            "bare_integral": sp.Integral(m(1, Z, w), (Z, 0, 1)),
            "derivative": sp.Derivative(m(1, Z, w), Z),
            "substitution": sp.Subs(m(1, Z, w), Z, 0)}[which]
    expr = kappa * (node if which == "bare_integral" else Expectation(node, sp.Eq(W, w)))
    cr = close_conditional_means(expr, definitions=e03._paper_definitions(),
                                 bindings=bindings, binary=("A",))
    assert not any(type(f).__name__ == "phi" for f in cr.expr.atoms(sp.Function)), cr.expr
    assert cr.expr != 0
    assert not cr.complete, cr.expr
    reset_registry()


def test_a_single_bare_atom_does_not_crash_the_closure():
    from autoeif.conditional_closure import close_conditional_means
    from autoeif.symbols import Expectation
    from benchmarks.literature_eif.specs import E03_stochastic_mediation as e03

    bindings = _e03_bindings()
    Y, A, W = (sp.Symbol(n, real=True) for n in ("Y", "A", "W"))
    atom = Expectation(Y, sp.Eq(A, 1), sp.Eq(W, sp.Symbol("W_star", real=True)))
    cr = close_conditional_means(atom, definitions=e03._paper_definitions(),
                                 bindings=bindings, binary=("A",))
    assert cr.expr is not None
    reset_registry()


def test_e04s_raw_derivation_is_refused_not_crashed():
    """E04's raw derivation holds an atom with a held coordinate, which no rule
    names yet: the closure must return it unrecognised, not raise."""
    from autoeif.conditional_closure import close_conditional_means
    from autoeif.pipeline import _derive
    from benchmarks.literature_eif.specs import E04_transported_mediation as e04

    reset_registry()
    b = e04._build()
    res = _derive(b.estimand, nuisances=None)
    cr = close_conditional_means(res.raw, bindings=res.density_bindings, binary=("A", "S"))
    assert not cr.complete
    reset_registry()


def test_a_wrong_target_is_not_recognised():
    """θ is named only by Theorem 1's own integrand: the untilted mean
    E[m(A, Z, W)] is a different functional and leaves the fragments unnamed."""
    Z, W, A = (sp.Symbol(n, real=True) for n in ("Z", "W", "A"))
    g, m = sp.Function("g"), sp.Function("m")
    untilted = m(1, Z, W) * g(1, W) + m(0, Z, W) * g(0, W)
    cr = _closed(target=untilted)
    assert not cr.complete


# ===========================================================================
# the typed kind, the lift and the kernel
# ===========================================================================
import tempfile  # noqa: E402

from autoeif.formal import routes as R  # noqa: E402
from autoeif.formal.config import DEFAULT_CONFIG  # noqa: E402
from autoeif.ir import from_sympy  # noqa: E402
from autoeif.spec import ProblemSpec, SpecError  # noqa: E402

lean_available = pytest.mark.skipif(
    not DEFAULT_CONFIG.available(),
    reason="Lean toolchain / prebuilt StatLean oleans not available here",
)
NUIS = ("m", "g", "e", "phi")


def _d(eps=2, names=("Y", "A", "Z", "W"), observation=None):
    y, a, z, w = names
    return {"estimand": {"kind": "stochastic_mediation_tilt", "outcome": y, "treatment": a,
                         "mediator": z, "covariate": w, "epsilon": eps},
            "model": {"kind": "nonparametric", "observation": list(observation or names)}}


def _spec(d):
    s = ProblemSpec.from_dict(d)
    s.validate()
    return s


def _run(d, **kw):
    from autoeif.pipeline import run

    with tempfile.TemporaryDirectory() as tmp:
        return run(_spec(d), artifact_dir=tmp, skip_formal=kw.pop("skip_formal", True), **kw)


@pytest.mark.parametrize("mutate,match", [
    (lambda d: d["estimand"].update(epsilon=0), "positive"),
    (lambda d: d["estimand"].update(epsilon=-2), "positive"),
    (lambda d: d["estimand"].update(mediator="W"), "distinct"),
])
def test_the_typed_input_is_validated(mutate, match):
    d = _d()
    mutate(d)
    with pytest.raises(SpecError, match=match):
        _spec(d)


def _named_as_candidate(expr, eps):
    """A named-nuisance expression in the typed pipeline's spelling: ψ as
    ``psi_plug``, ε fixed (or kept as the symbol), and each binary pmf through
    its level-one value, as the closure writes it."""
    from benchmarks.literature_eif.references import E_modern as ref

    e = expr.xreplace({ref.E03_THETA: sp.Symbol("psi_plug", real=True)})
    if eps != "epsilon":
        e = e.xreplace({ref.E03_EPSILON: sp.Rational(eps)})
    else:
        e = e.xreplace({ref.E03_EPSILON: sp.Symbol("epsilon", positive=True)})
    return e.replace(
        lambda f: isinstance(f, sp.Function) and type(f).__name__ in ("g", "e")
        and f.args[0] == 0, lambda f: 1 - sp.Function(type(f).__name__)(1, *f.args[1:]))


def test_the_typed_candidate_is_the_named_reference():
    """Symbolic ε: the typed pipeline's derived candidate IS Theorem 2 + Lemma 2
    in the source's named objects, on both exposure cells."""
    from benchmarks.literature_eif.references import E_modern as ref

    r = _run(_d(eps="epsilon"))
    want = _named_as_candidate(ref.E03_NAMED_REFERENCE, "epsilon")
    assert _zero(r.candidate_sympy - want)


@pytest.mark.parametrize("eps", [2, "epsilon"], ids=["eps2", "symbolic"])
def test_the_typed_candidate_passes(eps):
    r = _run(_d(eps=eps))
    assert r.numerical.status == "PASS", r.numerical.to_dict()
    assert {type(f).__name__ for f in r.candidate_sympy.atoms(sp.Function)} <= set(NUIS)


def test_renamed_and_reordered_coordinates_pass():
    r = _run(_d(names=("Out", "T", "Med", "Cov"), observation=("Cov", "T", "Med", "Out")))
    assert r.numerical.status == "PASS", r.numerical.to_dict()


def _verify(spec, expr):
    from autoeif.numeric import verify_candidate
    from autoeif.pipeline import _smt_nuisance_impls

    node = from_sympy(expr, nuisance_names=NUIS, param_names={"psi_plug"})
    return verify_candidate(spec, node, nuisances=_smt_nuisance_impls(spec))


@pytest.mark.parametrize("which", ["correct", "arm_swap", "marginal_for_conditional",
                                   "frozen_tilt", "lemma_1_block"])
def test_the_exact_layer_separates_the_reference_from_its_mutants(which):
    from benchmarks.literature_eif.references import E_modern as ref

    s = _spec(_d())
    base = ref.E03_NAMED_REFERENCE if which == "correct" else _mutant(which)
    status = _verify(s, _named_as_candidate(base, 2)).status
    assert status == ("PASS" if which == "correct" else "FAIL"), (which, status)


def test_zero_overlap_is_not_passed():
    """A law with P(A = 1 | W = 0) = 0 is outside the model (positivity): the
    exact layer must not report the candidate as an influence function there."""
    from autoeif.numeric import DiscreteLaw, verify_candidate
    from autoeif.pipeline import _smt_nuisance_impls

    s = _spec(_d())
    pts, wts = [], []
    for y, a, z, w in itertools.product((0, 1, 2), (0, 1), (0, 1, 2), (0, 1, 2)):
        if a == 1 and w == 0:
            continue
        pts.append(tuple(Fraction(v) for v in (y, a, z, w)))
        wts.append(1 + y + 2 * z + w)
    total = sum(wts)
    law = DiscreteLaw(COORDS, tuple(pts), tuple(Fraction(x, total) for x in wts), "no-overlap")
    r = _run(_d())
    res = verify_candidate(s, r.candidate_node, laws=[law], nuisances=_smt_nuisance_impls(s))
    assert res.status != "PASS", res.to_dict()


# ---------------------------------------------------------------------------
# the lift
# ---------------------------------------------------------------------------
def test_e03_lifts_with_its_own_roles():
    from autoeif.lift import lift_dsl_estimand
    from benchmarks.literature_eif.specs import E03_stochastic_mediation as e03

    reset_registry()
    lift = lift_dsl_estimand(e03._build().estimand)
    assert lift.kind == "stochastic_mediation_tilt"
    est = lift.spec_dict["estimand"]
    assert (est["outcome"], est["treatment"], est["mediator"], est["covariate"],
            est["epsilon"]) == ("Y", "A", "Z", "W", "epsilon")
    reset_registry()


def test_renamed_input_lifts_with_its_roles_read_off_the_functional():
    from autoeif.lift import lift_dsl_estimand

    reset_registry()
    lift = lift_dsl_estimand(_build_renamed().estimand)
    est = lift.spec_dict["estimand"]
    assert (est["outcome"], est["treatment"], est["mediator"], est["covariate"]) == \
        ("Out", "T", "Med", "Cov")
    reset_registry()


def test_an_untilted_functional_is_not_lifted():
    """E03's functional with g_δ replaced by g (no tilt, no ε): a different
    estimand, refused rather than restated."""
    from autoeif import RV, Estimand
    from autoeif.lift import LiftRefused, lift_dsl_estimand
    from autoeif.symbols import JOINT_DENSITY

    reset_registry()
    Y, A = RV("Y", continuous=True), RV("A", continuous=False)
    Z, W = RV("Z", continuous=False), RV("W", continuous=False)
    Yv, Zv, Wv = Y.symbol(), Z.symbol(), W.symbol()
    f, Yp, Zp = JOINT_DENSITY, sp.Symbol("Yp", real=True), sp.Symbol("Zp", real=True)

    def p_azw(a):
        return sp.Integral(f(Yp, a, Zv, Wv), (Yp, -sp.oo, sp.oo))

    def m(a):
        return sp.Integral(Yv * f(Yv, a, Zv, Wv), (Yv, -sp.oo, sp.oo)) / p_azw(a)

    def p_aw(a):
        return sp.Integral(sp.Integral(f(Yp, a, Zp, Wv), (Yp, -sp.oo, sp.oo)), (Zp, -sp.oo, sp.oo))
    p_w = p_aw(0) + p_aw(1)
    psi = sp.Integral(sp.Integral((m(0) * p_aw(0) / p_w + m(1) * p_aw(1) / p_w)
                                  * (p_azw(0) + p_azw(1)), (Zv, -sp.oo, sp.oo)),
                      (Wv, -sp.oo, sp.oo))
    with pytest.raises(LiftRefused):
        lift_dsl_estimand(Estimand(psi))
    reset_registry()


def test_e03s_derivation_aligns_with_the_typed_candidate():
    from autoeif.lift import align_candidates, lift_dsl_estimand, run_lifted
    from autoeif.pipeline import _derive
    from benchmarks.literature_eif.specs import E03_stochastic_mediation as e03

    reset_registry()
    b = e03._build()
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


def _layout(spec, expr):
    """``expr`` in the pipeline's layout: the binary normal form over the
    exposure, collected in the regressions, phi, the outcome and ψ."""
    from autoeif.pipeline import binary_normal_form

    a = next(x for x in expr.free_symbols if x.name == "A_star")
    linear = [f for f in expr.atoms(sp.Function) if type(f).__name__ in ("m", "phi")]
    linear += [x for x in expr.free_symbols if x.name in ("Y_star", "psi_plug")]
    return from_sympy(binary_normal_form(expr, [a], linear), nuisance_names=NUIS,
                      param_names={"psi_plug"})


@pytest.mark.parametrize("names,eps", [(("T", "A", "obs_T", "W"), 2),
                                       (("Y", "A", "Z", "obs_T"), "T")],
                         ids=["coordinates", "epsilon"])
def test_names_never_share_one_lean_identifier(names, eps):
    """Two binders with one identifier would make the certificate about a law in
    which the two coordinates are one. Every name is spelled
    obs_<name>, which is one-to-one: T and obs_T render as obs_T and obs_obs_T."""
    from autoeif.formal import stochastic_mediation_codegen as smc

    s = _spec(_d(eps=eps, names=names))
    n = smc.names(s)
    spelled = list(n["lean"].values()) + ([n["eps_lean"]] if n["symbolic"] else [])
    assert len(set(spelled)) == len(spelled), spelled
    assert smc.name_clash(s) is None
    assert {"obs_T", "obs_obs_T"} <= set(spelled)


@pytest.mark.parametrize("word", ["using", "forall", "exists", "to", "at", "fun", "haveI"])
def test_a_lean_keyword_name_is_never_bare_in_the_certificate(word):
    """A hand-kept list of Lean keywords would miss every keyword the route does
    not bind itself, so a coordinate named ``using`` would break the certificate
    and the failure would blame the candidate."""
    from autoeif.formal import stochastic_mediation_codegen as smc

    s = _spec(_d(names=("Y", "A", "Z", word)))
    assert smc.names(s)["lean"]["w"] == f"obs_{word}"
    assert smc.name_clash(s) is None


@lean_available
@pytest.mark.parametrize("d", [_d(), _d(eps="epsilon"),
                               _d(names=("Out", "T", "Med", "Cov"),
                                  observation=("Cov", "T", "Med", "Out"))],
                         ids=["eps2", "symbolic", "renamed"])
def test_the_certificate_verifies_bound(d, tmp_path):
    s = _spec(d)
    art = R.StochasticMediationTiltRoute().generate(s, _run(d).candidate_node)
    res = _check(art, tmp_path, "c.lean")
    assert res.status == "VERIFIED", res.to_dict()
    assert res.type_checked and res.candidate_bound and res.derivative_bound
    assert set(res.axioms) <= {"propext", "Classical.choice", "Quot.sound"}


@lean_available
@pytest.mark.parametrize("which", ["correct", "arm_swap", "marginal_for_conditional",
                                   "frozen_tilt"])
def test_a_wrong_candidate_is_rejected_by_the_kernel(which, tmp_path):
    """Mutants in the pipeline's own layout fail as PROOFS; the reference in the
    same layout is the positive control."""
    from benchmarks.literature_eif.references import E_modern as ref

    s = _spec(_d())
    base = ref.E03_NAMED_REFERENCE if which == "correct" else _mutant(which)
    art = R.StochasticMediationTiltRoute().generate(s, _layout(s, _named_as_candidate(base, 2)))
    res = _check(art, tmp_path, f"{which}.lean")
    if which == "correct":
        assert res.status == "VERIFIED" and res.candidate_bound and res.derivative_bound, \
            res.to_dict()
    else:
        assert res.status == "PROOF_FAILED", (which, res.to_dict())


@lean_available
@pytest.mark.parametrize("tamper", ["deriv", "hrepr"])
def test_a_tampered_binding_is_refused(tamper, tmp_path):
    from autoeif.formal import stochastic_mediation_codegen as smc

    s = _spec(_d())
    art = R.StochasticMediationTiltRoute().generate(s, _run(_d()).candidate_node)
    b = list(art.candidate_binding)
    if tamper == "deriv":
        b[1] = smc.deriv_binding(s, scale="2")
    else:
        ln = smc.names(s)["lean"]          # the Lean spelling (obs_<name>)
        b[2] = b[2].replace(f"(phi ({ln['a']} ω) ({ln['w']} ω))",
                            f"(phi (1 : ℝ) ({ln['w']} ω))", 1)
        assert b[2] != art.candidate_binding[2]
    res = _check(art, tmp_path, f"tamper_{tamper}.lean", binding=tuple(b))
    assert res.status != "VERIFIED" or not res.derivative_bound or not res.candidate_bound, \
        res.to_dict()


@lean_available
def test_e03_reaches_a_bound_certificate_through_the_lift():
    from autoeif.lift import align_candidates, lift_dsl_estimand, run_lifted
    from autoeif.pipeline import _derive
    from benchmarks.literature_eif.specs import E03_stochastic_mediation as e03

    reset_registry()
    b = e03._build()
    lift = lift_dsl_estimand(b.estimand)
    res = _derive(b.estimand, nuisances=None)
    with tempfile.TemporaryDirectory() as tmp:
        pres = run_lifted(lift, skip_formal=False, artifact_dir=tmp)
    align = align_candidates(lift, res.raw, dict(res.density_bindings), pres.candidate_sympy)
    assert align["aligned"], align
    f = pres.formal
    assert f is not None and f.status == "VERIFIED", getattr(f, "to_dict", lambda: f)()
    reset_registry()


# ---------------------------------------------------------------------------
# the design: the tilt identities are derived, not assumed
# ---------------------------------------------------------------------------
_TILT_FIELDS = ["eps_pos", "le0", "le2", "rY_meas", "M_meas", "rY_bdd", "A_binary", "g_pos",
                "e_pos", "Y_L2", "Phi_L2", "MZW_L2", "nuisance_m", "nuisance_g", "g_meas",
                "rA_tilt", "phi1_meas", "phi0_meas", "Phi_def", "Phib_def"]
#: What the prelude derives from those fields instead of assuming it.
_TILT_DERIVED = ("tilt_identities_of_definitions", "TiltLaw.tilt_phi", "TiltLaw.tilt_one",
                 "TiltLaw.rA_bdd", "TiltLaw.rA_aesm", "TiltLaw.Phib_meas", "TiltLaw.Phib_L2")


def _tilt_prelude() -> str:
    from pathlib import Path

    return (Path(__file__).resolve().parents[1] / "lean" / "proofs"
            / "StochasticMediationTilt.lean").read_text(encoding="utf-8")


def test_the_tilt_identities_are_derived_not_assumed():
    """`TiltLaw`'s fields are the source's definitions and assumptions: the
    propensity's binding E[A | σ(W)] = g, Lemma 2's tilt weight and the definitions
    of Φ and Φ̄ -- never the two tilt identities, which the prelude derives (with the
    tilt weight's bound and measurability, and Φ̄'s measurability and L²)."""
    import re

    text = _tilt_prelude()
    block = text[text.index("structure TiltLaw"):text.index("\nvariable {P : Measure")]
    fields = re.findall(r"^  ([A-Za-z_0-9]+) :", block, flags=re.M)
    assert fields == _TILT_FIELDS
    for name in _TILT_DERIVED:
        assert re.search(rf"^theorem {re.escape(name)}\b", text, flags=re.M), name
    assert "(A g e rY Y M rA Phi Phib MZW phi1 phi0 : Ω → ℝ)" in block


def test_the_law_binds_phi_at_both_exposures_from_the_estimand():
    """The certificate binds `phi1 = φ(1, W)` and `phi0 = φ(0, W)` from the estimand's
    `phi` head (after `g` and the weights), and the binding sits in the declared
    statement, which is pinned outside the artifact."""
    from autoeif.formal import stochastic_mediation_codegen as smc
    from autoeif.ir import Const, Nuisance, Obs

    s = _spec(_d(names=("Out", "T", "Med", "Cov"), observation=("Cov", "T", "Med", "Out")))
    w = Obs(smc.names(s)["w"])
    phi1 = smc._lam(Nuisance("phi", (Const(Fraction(1)), w)), s)
    phi0 = smc._lam(Nuisance("phi", (Const(Fraction(0)), w)), s)
    assert "obs_Cov" in phi1 and "obs_Cov" in phi0 and phi1 != phi0
    assert smc.law_args(s).endswith(f"({phi1}) ({phi0})")
    assert smc.hyp_binder(s) in smc.expected_type(s)


def test_the_route_lists_exactly_the_law_fields_and_marks_the_derived_ones():
    from autoeif.assumptions import check_not_circular

    art = R.StochasticMediationTiltRoute().generate(_spec(_d()), _run(_d()).candidate_node)
    tags = [a.split("]", 1)[0] + "]" for a in art.assumptions]
    assert tags == ["[probability_law]", "[locally_nonparametric_model]", "[binary_exposure]",
                    "[positivity]", "[square_integrability]", "[nuisance_identities]",
                    "[definitions]", "[measurability]"]
    text = "\n".join(art.assumptions)
    for f in _TILT_FIELDS:
        assert f"`{f}`" in text, f
    for name in _TILT_DERIVED[1:]:
        assert f"`{name}`" in text, name
    assert "DERIVED" in text and "`TiltLaw.tilt_one`" in text
    assert "tilt_phi :" not in art.source and "tilt_one :" not in art.source
    check_not_circular(art.assumptions)


# ---------------------------------------------------------------------------
# the nonvacuity witness (lean/proofs/StochasticMediationTiltWitness.lean)
# ---------------------------------------------------------------------------
_WITNESS = "StochasticMediationTiltWitness.lean"
#: The sixteen-atom law: the nuisances proved to be the law's own, every field of
#: `TiltLaw`, the headline applied, the four audit mutants failing, and §N: with a
#: wrong propensity every field but `nuisance_g` holds and the candidate's mean is
#: -17/162 (the propensity's binding is load-bearing).
_WITNESS_THEOREMS = (
    "nuisance_m_W", "g_is_propensity", "e_is_propensity_given_ZW", "phi_def_one",
    "phi_def_zero", "tilt_phi_W", "tilt_one_W", "theta_eq", "witness_law", "witness_isEIF",
    "witness_candidate_nonzero", "arm_swap_fails", "marginal_for_conditional_fails",
    "frozen_tilt_fails", "lemma_1_block_fails", "misspecified_other_fields",
    "misspecified_nuisance_g_fails", "misspecified_tilt_one_fails",
    "misspecified_candidate_mean", "Generated.generated_law_inhabited")


def test_the_witness_embeds_the_prelude_and_proves_its_claims():
    from _lean_witness import assert_witness_code, witness_tail

    tail = witness_tail("StochasticMediationTilt.lean", _WITNESS)
    assert "namespace AutoEIF.StochasticMediationTiltWitness" in tail
    assert_witness_code(_WITNESS, tail, [t.split(".")[-1] for t in _WITNESS_THEOREMS])


def test_the_witness_inhabits_the_generated_hypothesis_verbatim():
    """The bridge at the end of the witness proves `TiltLaw P u0 u2 <law_args>` with
    the codegen's CURRENT `law_args` text for the default spec (ε = 2), so the
    certificate's declared hypothesis -- not only the prelude's structure -- is
    inhabited."""
    from _lean_witness import PROOFS

    from autoeif.formal import stochastic_mediation_codegen as smc

    text = (PROOFS / _WITNESS).read_text(encoding="utf-8")
    bridge = text.split("namespace AutoEIF.StochasticMediationTiltWitness.Generated", 1)[1]
    assert f"TiltLaw P u0 u2 {smc.law_args(_spec(_d()))} := by" in bridge


@lean_available
def test_the_witness_compiles_with_standard_axioms(tmp_path):
    from _lean_witness import check_witness_kernel

    check_witness_kernel(_WITNESS, "AutoEIF.StochasticMediationTiltWitness.witness_isEIF",
                         _WITNESS_THEOREMS, tmp_path)
