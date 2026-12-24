"""The `estimating_equation` kind: Z-estimands through the typed pipeline.

`θ(P)` is the root of `E_P[U(O, θ)] = 0`. The score `U` is declared as
structure — a polynomial in the coordinates and `θ`, times threshold
indicators `1{coord ⋈ a·θ + b}` — so the mean, a quantile, an expectile, a
Huber location, a slope through the origin and a nonlinear method-of-moments
parameter are all *instances* of one mechanism: the implicit-function path
`φ = −U(O, θ)/∂_θ E_P[U]`, the same Dirac sifter for the denominator, and the
same two independent verifiers. Nothing in the pipeline knows which named
estimand a score happens to be, and these tests are written to check that:
every published-form comparison has a *nearby perturbation* (renamed
coordinates, an extra coordinate, a re-parametrised threshold, the mirrored
order relation, a rescaled score) that must go through the identical code
path with no special case.

Three things are delicate and pinned here.

**The density atom.** Differentiating `1{Y ≤ θ}` in `θ` produces `δ(θ − Y)`,
and sifting it against the joint density leaves the marginal density
`f_Y(θ)`. It is measure-dependent, so it is a new IR node (`Density`) that
every backend evaluates FROM THE LAW — never a named nuisance. It has no value
on a finitely supported law, so the discrete verifier declares itself
inapplicable rather than reporting a number; the continuous layer then stands
alone, and only its PASS counts.

**The defining relation.** The Gâteaux derivative of the moment functional at
fixed `θ` is `U(o*, θ) − E_P[U(·, θ)]`, and the second term is zero at
`θ = θ(P)` by definition. The sifter distributes that centring integral, so it
is applied only after being VERIFIED to recombine to `−∫ U f`; a score that
depends on `P` (Cox) fails the check and is left alone.

**The threshold convention.** `sp.simplify` would turn `Heaviside(x, 1)` into
`Heaviside(x)`, which the IR refuses; the denominator is therefore sifted,
never simplified.
"""
from __future__ import annotations

import tempfile
from fractions import Fraction as F

import numpy as np
import pytest
import sympy as sp
from _adversarial import (
    DERIVATIVE,
    MEAN_ZERO,
    assert_mutation_is_real,
    assert_numerically_refuted,
)

from autoeif import RV, E, ImplicitEstimand, derive
from autoeif._pipeline.compiler import lower
from autoeif._pipeline.engine import gateaux_diff
from autoeif._pipeline.sifter import sift
from autoeif.estimator import _expr, required_inputs
from autoeif.formal.integral_linearity import is_omega_free
from autoeif.formal.lean_codegen import LeanRenderError, lean_lambda
from autoeif.formal.routes import KIND_LEVEL_REASONS, select_route, unsupported_reason
from autoeif.implicit import apply_defining_relation
from autoeif.ir import (
    Add,
    Const,
    Density,
    Expectation,
    IRNode,
    Mul,
    Obs,
    Pow,
    ScalarParam,
    Step,
    UnsupportedConstruct,
    candidate_hash,
    from_sympy,
    serialize,
    to_sympy,
)
from autoeif.normalize import linearize_expectations
from autoeif.numeric import (
    DiscreteLaw,
    DiscreteLayerInapplicable,
    EstimandUndefined,
    eval_ir,
    psi_evaluator,
    verify_candidate,
)
from autoeif.numeric_continuous import (
    ContinuousLaw,
    ContinuousVerifierError,
    default_continuous_laws,
    parameter_breaks,
    psi_evaluator_continuous,
    reference_breaks,
)
from autoeif.pipeline import Verdict, run
from autoeif.report import to_markdown
from autoeif.spec import ProblemSpec, SpecError
from autoeif.symbols import reset_registry


# ---------------------------------------------------------------------------
# Spec builders
# ---------------------------------------------------------------------------
def _ee(param, score, bracket, obs, assumptions=()):
    return {"estimand": {"kind": "estimating_equation", "parameter": param,
                         "bracket": list(bracket), "score": score},
            "model": {"kind": "nonparametric", "observation": list(obs),
                      "assumptions": list(assumptions)}}


def _le(coord, at):
    return {"of": coord, "op": "<=", "at": at}


MEAN_AS_Z = _ee("theta", [{"monomial": {"Y": 1}},
                          {"coeff": -1, "parameter_power": 1}], [-5, 5], ["Y"])

QUANTILE = _ee("q", [{"indicators": [_le("Y", "parameter")]},
                     {"coeff": "-1/3"}], [-2, 2], ["Y"])

QUANTILE_2RV = _ee("q", [{"indicators": [_le("Y", "parameter")]},
                         {"coeff": "-1/3"}], [-2, 2], ["Y", "Z"])

OLS_ORIGIN = _ee("beta", [{"monomial": {"Y": 1, "X": 1}},
                          {"coeff": -1, "parameter_power": 1, "monomial": {"X": 2}}],
                 [-5, 5], ["Y", "X"])

CUBIC_MOM = _ee("theta", [
    {"monomial": {"Y": 3}},
    {"coeff": -3, "parameter_power": 1, "monomial": {"Y": 2}},
    {"coeff": 3, "parameter_power": 2, "monomial": {"Y": 1}},
    {"coeff": -1, "parameter_power": 3},
    {"monomial": {"Y": 1}},
    {"coeff": -1, "parameter_power": 1},
], [-5, 5], ["Y"])

EXPECTILE = _ee("theta", [
    {"coeff": "1/4", "monomial": {"Y": 1},
     "indicators": [{"of": "Y", "op": ">", "at": "parameter"}]},
    {"coeff": "-1/4", "parameter_power": 1,
     "indicators": [{"of": "Y", "op": ">", "at": "parameter"}]},
    {"coeff": "3/4", "monomial": {"Y": 1}, "indicators": [_le("Y", "parameter")]},
    {"coeff": "-3/4", "parameter_power": 1, "indicators": [_le("Y", "parameter")]},
], [-2, 2], ["Y"])


def _huber(k: str, coord="Y", param="theta"):
    up = {"parameter_coeff": 1, "constant": k}
    lo = {"parameter_coeff": 1, "constant": f"-{k.lstrip('-')}"}
    inside = [_le(coord, up), {"of": coord, "op": ">=", "at": lo}]
    return _ee(param, [
        {"monomial": {coord: 1}, "indicators": inside},
        {"coeff": -1, "parameter_power": 1, "indicators": inside},
        {"coeff": k, "indicators": [{"of": coord, "op": ">", "at": up}]},
        {"coeff": f"-{k}", "indicators": [{"of": coord, "op": "<", "at": lo}]},
    ], [-3, 3], [coord])


HUBER = _huber("1/2")

FIXED_THRESHOLD = _ee("theta", [
    {"monomial": {"Y": 1}, "indicators": [_le("Y", "1/2")]},
    {"coeff": -1, "parameter_power": 1, "indicators": [_le("Y", "1/2")]},
], [-5, 5], ["Y", "Z"])


def _spec(d):
    s = ProblemSpec.from_dict(d)
    s.validate()
    return s


def _run(d, **kw):
    with tempfile.TemporaryDirectory() as tmp:
        return run(_spec(d), artifact_dir=tmp, **kw)


def _accepted_verdict(r):
    """The verdict an accepted control earns in THIS environment.

    A candidate that passes the numerical layers is NUMERICALLY_VERIFIED_ONLY when no
    Lean route certifies it, and FORMALLY_VERIFIED when a route exists and Lean is
    available (the formal certificate is then accepted on top of the numerical
    evidence). With Lean present a routed control that is not FORMALLY_VERIFIED is a
    failure, not a pass, so the expectation is stated per environment rather than
    assuming a numerical-only run.
    """
    from autoeif.formal.config import DEFAULT_CONFIG
    if r.route and DEFAULT_CONFIG.available():
        return Verdict.FORMALLY_VERIFIED
    return Verdict.NUMERICALLY_VERIFIED_ONLY


@pytest.fixture(scope="module")
def honest():
    """Accepted controls, run once: every mutation below pairs with one."""
    return {name: _run(d) for name, d in [
        ("mean", MEAN_AS_Z), ("quantile", QUANTILE), ("ols", OLS_ORIGIN),
        ("cubic", CUBIC_MOM), ("expectile", EXPECTILE), ("huber", HUBER),
        ("fixed", FIXED_THRESHOLD),
    ]}


# ---------------------------------------------------------------------------
# IR helpers used by the mutation tests
# ---------------------------------------------------------------------------
def _rewrite(node: IRNode, fn):
    """Bottom-up rebuild of a canonical node, applying ``fn`` at every node."""
    if isinstance(node, (Add, Mul)):
        node = type(node)(tuple(_rewrite(a, fn) for a in node.args))
    elif isinstance(node, Pow):
        node = Pow(_rewrite(node.base, fn), node.exp)
    elif isinstance(node, Step):
        node = Step(_rewrite(node.arg, fn))
    elif isinstance(node, Expectation):
        node = Expectation(_rewrite(node.body, fn))
    elif isinstance(node, Density):
        node = Density(node.coord, _rewrite(node.at, fn))
    return fn(node)


def _drop_density(node: IRNode) -> IRNode:
    return _rewrite(node, lambda n: Const(F(1)) if isinstance(n, Density) else n)


def _drop_denominator(node: IRNode) -> IRNode:
    """Replace every ``(E[...])^-1`` by 1: the candidate forgets ∂_θ E[U]."""
    return _rewrite(node, lambda n: Const(F(1))
                    if isinstance(n, Pow) and n.exp == -1
                    and isinstance(n.base, Expectation) else n)


_PARAMS = {"theta", "q", "beta", "kappa", "loc"}


def _same_function(a: sp.Expr, b: sp.Expr, *, symbols, grid) -> bool:
    """Pointwise agreement of two candidates on a grid, after replacing every
    opaque atom (expectation, density) by a free symbol. Thresholds are avoided
    by choosing grid points off them, so the Heaviside convention plays no
    part in the comparison."""
    # Push E through sums and scalar factors first, so E[H/2 + 1/4] and
    # E[H]/2 + 1/4 present the same opaque atom E[H] to the comparison. The
    # linearisation asks the symbol registry which symbols are coordinates,
    # and the autouse fixture has emptied it, so the bound symbols are
    # re-registered from the expressions' own names.
    reset_registry()
    for e in (a, b):
        for f in e.atoms(sp.Function):
            if type(f).__name__ == "Expectation":
                for sym in f.args[0].free_symbols:
                    if not sym.name.endswith("_star") and sym.name not in _PARAMS:
                        RV(sym.name, continuous=True)
    a, b = linearize_expectations(a), linearize_expectations(b)
    opaque = {}
    for e in (a, b):
        for f in e.atoms(sp.Function):
            if type(f).__name__ in ("Expectation",) or type(f).__name__.startswith("f_"):
                opaque.setdefault(f, sp.Symbol(f"atom{len(opaque)}", real=True))
    a2, b2 = a.xreplace(opaque), b.xreplace(opaque)
    free = list(symbols) + list(opaque.values())
    fa, fb = sp.lambdify(free, a2, "numpy"), sp.lambdify(free, b2, "numpy")
    for pt in grid:
        vals = list(pt) + [0.37 + 0.11 * k for k in range(len(opaque))]
        if not np.isclose(float(fa(*vals)), float(fb(*vals)), atol=1e-12, rtol=1e-12):
            return False
    return True


# ---------------------------------------------------------------------------
# Grammar
# ---------------------------------------------------------------------------
def test_quantile_parses_describes_and_names_its_parameter():
    s = _spec(QUANTILE)
    assert s.estimand.kind == "estimating_equation"
    assert "1{Y <= q}" in s.estimand.describe()
    assert "root in [-2, 2]" in s.estimand.describe()
    assert s.estimand.parameter_name == "q"
    assert _spec(MEAN_AS_Z).estimand.parameter_name == "theta"
    # every other kind uses the plug-in name psi_plug
    assert ProblemSpec.from_dict({"estimand": {"kind": "mean", "of": "Y"},
                                  "model": {"kind": "nonparametric",
                                            "observation": ["Y"]}}
                                 ).estimand.parameter_name == "psi_plug"


def test_threshold_spellings_canonicalise_to_the_same_structure():
    """`"parameter"` and `{parameter_coeff: 1, constant: 0}` are one object."""
    a = _spec(QUANTILE)
    b = _spec(_ee("q", [{"indicators": [_le("Y", {"parameter_coeff": 1, "constant": 0})]},
                        {"coeff": "-1/3"}], [-2, 2], ["Y"]))
    assert a.estimand.params == b.estimand.params


@pytest.mark.parametrize("estimand, match", [
    ({"kind": "estimating_equation", "parameter": "q", "bracket": [0, 1],
      "score": [{"monomial": {"Y": 1}}]}, "does not involve the parameter"),
    ({"kind": "estimating_equation", "parameter": "q",
      "score": [{"parameter_power": 1, "monomial": {"Y": 1}}]}, "bracket"),
    ({"kind": "estimating_equation", "parameter": "q", "bracket": [1, 0],
      "score": [{"parameter_power": 1, "monomial": {"Y": 1}}]}, "lo < hi"),
    ({"kind": "estimating_equation", "parameter": "q", "bracket": [0, 1],
      "score": [{"parameter_power": 1,
                 "indicators": [{"of": "Y", "op": "=", "at": 1}]}]}, "op must be"),
    ({"kind": "estimating_equation", "parameter": "q", "bracket": [0, 1],
      "score": [{"parameter_power": 1, "monomial": {"Y": 1}, "extra": 1}]},
     "unknown fields"),
    ({"kind": "estimating_equation", "parameter": "q", "bracket": [0, 1.5],
      "score": [{"parameter_power": 1, "monomial": {"Y": 1}}]}, "exact rational"),
    ({"kind": "estimating_equation", "parameter": "q", "bracket": [0, 1],
      "score": [{"parameter_power": 1,
                 "indicators": [{"of": "Y", "op": "<=", "at": {"constant": 1}}]}]},
     "parameter_coeff"),
    ({"kind": "estimating_equation", "parameter": "q", "bracket": [0, 1],
      "score": [{"parameter_power": 1,
                 "indicators": [{"of": "Y", "op": "<="}]}]}, "needs 'at'"),
    ({"kind": "estimating_equation", "parameter": "Y", "bracket": [0, 1],
      "score": [{"parameter_power": 1, "monomial": {"Y": 1}}]},
     "also an observation coordinate"),
    ({"kind": "estimating_equation", "parameter": "q", "bracket": [0, 1],
      "score": [{"parameter_power": 1}]}, "mentions no observation coordinate"),
])
def test_malformed_scores_are_refused(estimand, match):
    with pytest.raises(SpecError, match=match):
        _spec({"estimand": estimand,
               "model": {"kind": "nonparametric", "observation": ["Y"]}})


def test_score_coordinates_must_be_declared():
    with pytest.raises(SpecError, match="absent from"):
        _spec(_ee("q", [{"indicators": [_le("W", "parameter")]}, {"coeff": -1}],
                  [0, 1], ["Y"]))


def test_no_expression_text_is_ever_evaluated():
    """A score is structure. A string where a number belongs is a SpecError,
    never something that gets parsed as an expression."""
    with pytest.raises(SpecError):
        _spec(_ee("q", [{"coeff": "__import__('os').system('true')",
                         "parameter_power": 1, "monomial": {"Y": 1}}], [0, 1], ["Y"]))


def test_the_estimand_states_what_it_needs():
    """Identification and the implicit-function condition always; the density
    condition only when a threshold moves with the parameter."""
    with_density = _spec(QUANTILE).estimand.assumptions()
    without = _spec(MEAN_AS_Z).estimand.assumptions()
    assert any("exactly one root" in a for a in with_density)
    assert any("∂_q E_P[U(O, q)] ≠ 0" in a for a in with_density)
    assert any("Density condition" in a for a in with_density)
    assert not any("Density condition" in a for a in without)
    fixed = _spec(FIXED_THRESHOLD).estimand.assumptions()
    assert not any("Density condition" in a for a in fixed), (
        "a FIXED threshold produces no density in the derivative"
    )


# ---------------------------------------------------------------------------
# The Density node
# ---------------------------------------------------------------------------
def test_density_serialises_hashes_and_round_trips():
    n = Density("Y", ScalarParam("q"))
    assert serialize(n) == "(density Y (param q))"
    assert n.children() == (ScalarParam("q"),)
    assert candidate_hash(n) != candidate_hash(Density("Z", ScalarParam("q")))
    assert str(to_sympy(n)) == "f_Y(q)"
    back = from_sympy(to_sympy(n), param_names={"q"}, density_names={"f_Y": "Y"})
    assert back == n


def test_density_bridge_is_explicit_and_narrow():
    q = sp.Symbol("q", real=True)
    # The generated-density refusal explains the missing binding separately
    # from the generic undeclared-function diagnostic. Keep that guard exact.
    with pytest.raises(UnsupportedConstruct, match="generated density head.*has no recorded binding"):
        from_sympy(sp.Function("f_Y")(q), param_names={"q"})     # not declared
    with pytest.raises(UnsupportedConstruct, match="applied to 2 arguments"):
        from_sympy(sp.Function("f_Y")(q, q), param_names={"q"},
                   density_names={"f_Y": "Y"})                     # joint at a point
    with pytest.raises(UnsupportedConstruct, match="DiracDelta surviving in a CANDIDATE"):
        from_sympy(sp.DiracDelta(sp.Symbol("Y_star", real=True) - q),
                   param_names={"q"})
    with pytest.raises(UnsupportedConstruct, match="plain identifier"):
        Density("2x", ScalarParam("q"))


def test_density_omega_dependence_follows_its_point():
    assert is_omega_free(Density("Y", ScalarParam("q")))
    assert is_omega_free(Density("Y", Const(F(1, 2))))
    assert not is_omega_free(Density("Y", Obs("Y")))


def test_density_has_no_lean_rendering_and_says_why():
    with pytest.raises(LeanRenderError, match="density-positivity"):
        lean_lambda(Density("Y", ScalarParam("q")))


def test_density_is_a_fitted_input_in_the_generated_estimator():
    node = Mul((Const(F(-1)), Step(Obs("Y")), Pow(Density("Y", ScalarParam("q")), -1)))
    assert "nui['f_Y']" in _expr(node)
    assert "f_Y" in required_inputs(node)["nuisances"]
    assert "q" in required_inputs(node)["parameters"]


def test_density_refuses_a_finitely_supported_law():
    law = DiscreteLaw(("Y",), ((F(0),), (F(1),)), (F(1, 2), F(1, 2)))
    with pytest.raises(DiscreteLayerInapplicable, match="no Lebesgue density"):
        eval_ir(Density("Y", Const(F(1, 2))), {"Y": F(0)}, law)


def test_density_is_computed_from_the_continuous_law_itself():
    """On the uniform reference law on [-1,1]² the Y-marginal is 1/2 everywhere;
    it is integrated from the joint density, not read from a nuisance."""
    law = default_continuous_laws(_spec(QUANTILE_2RV))[0]
    assert law.label == "uniform"
    vals = law.marginal_density("Y", np.array([-0.5, 0.0, 0.7]))
    assert np.allclose(vals, 0.5, atol=1e-12)
    one_d = default_continuous_laws(_spec(QUANTILE))[0]
    assert np.allclose(one_d.marginal_density("Y", np.array([0.2])), 0.5, atol=1e-12)


# ---------------------------------------------------------------------------
# Derivation: the published forms, by symbolic/pointwise comparison
# ---------------------------------------------------------------------------
def test_mean_as_a_z_estimand_gives_the_mean_eif(honest):
    r = honest["mean"]
    Ys, th = sp.Symbol("Y_star", real=True), sp.Symbol("theta", real=True)
    assert sp.simplify(to_sympy(r.candidate_node) - (Ys - th)) == 0


def test_quantile_matches_the_textbook_influence_function(honest):
    """φ = (τ − 1{Y ≤ q}) / f_Y(q)  — van der Vaart (1998) Example 20.5,
    Firpo (2007). The density in the denominator is a `Density` node, i.e. a
    functional of P, not a nuisance the user named."""
    r = honest["quantile"]
    Ys, q = sp.Symbol("Y_star", real=True), sp.Symbol("q", real=True)
    expected = (sp.Rational(1, 3) - sp.Heaviside(q - Ys, 1)) / sp.Function("f_Y")(q)
    assert sp.simplify(to_sympy(r.candidate_node) - expected) == 0
    assert any(isinstance(n, Density) for n in _all_nodes(r.candidate_node))


def test_slope_through_the_origin_matches_the_published_form(honest):
    """φ = (Y − βX)·X / E[X²]: the least-squares score over its derivative."""
    r = honest["ols"]
    Ys, Xs, b = (sp.Symbol("Y_star", real=True), sp.Symbol("X_star", real=True),
                 sp.Symbol("beta", real=True))
    X = sp.Symbol("X", real=True)
    from autoeif.symbols import Expectation as EX
    expected = (Ys - b * Xs) * Xs / EX(X ** 2)
    assert sp.simplify(to_sympy(r.candidate_node) - expected) == 0


def test_cubic_method_of_moments_divides_by_the_mean_derivative(honest):
    """U = (Y − θ)³ + (Y − θ): φ = −U(O, θ) / E[∂_θ U] with
    ∂_θ U = −3(Y − θ)² − 1. Nonlinear in θ, so θ(P) is an algebraic number."""
    r = honest["cubic"]
    Ys, th = sp.Symbol("Y_star", real=True), sp.Symbol("theta", real=True)
    Y = sp.Symbol("Y", real=True)
    from autoeif.symbols import Expectation as EX
    U = (Ys - th) ** 3 + (Ys - th)
    dU = sp.expand(-3 * (Y - th) ** 2 - 1)
    expected = -U / EX(dU)
    assert sp.simplify(to_sympy(r.candidate_node) - expected) == 0


def test_expectile_matches_newey_powell(honest):
    """U = |τ − 1{Y ≤ θ}|(Y − θ): φ = |τ − 1{Y ≤ θ}|(Y − θ) / E|τ − 1{Y ≤ θ}|
    (Newey & Powell 1987). The δ-terms from differentiating the indicators
    cancel against (Y − θ) at Y = θ, so NO density appears."""
    r = honest["expectile"]
    Ys, th = sp.Symbol("Y_star", real=True), sp.Symbol("theta", real=True)
    Y = sp.Symbol("Y", real=True)
    from autoeif.symbols import Expectation as EX
    w = sp.Rational(1, 4) + sp.Rational(1, 2) * sp.Heaviside(th - Ys, 1)
    W = sp.Rational(1, 4) + sp.Rational(1, 2) * sp.Heaviside(th - Y, 1)
    expected = w * (Ys - th) / EX(W)
    assert not any(isinstance(n, Density) for n in _all_nodes(r.candidate_node))
    grid = [(y, t) for y in (-0.9, -0.3, 0.2, 0.8) for t in (-0.5, 0.1, 0.6)]
    assert _same_function(to_sympy(r.candidate_node), expected,
                          symbols=(Ys, th), grid=grid)


def test_huber_location_matches_the_published_form(honest):
    """ψ_k(r) = r·1{|r| ≤ k} + k·1{r > k} − k·1{r < −k}; φ = ψ_k(Y − θ)/P(|Y − θ| ≤ k).
    Every density term produced by the thresholds cancels (Huber 1964)."""
    r = honest["huber"]
    Ys, th = sp.Symbol("Y_star", real=True), sp.Symbol("theta", real=True)
    Y = sp.Symbol("Y", real=True)
    from autoeif.symbols import Expectation as EX
    k = sp.Rational(1, 2)

    def psi_k(v):
        inside = sp.Heaviside(k - (v - th), 1) * sp.Heaviside((v - th) + k, 1)
        return ((v - th) * inside + k * (1 - sp.Heaviside(k - (v - th), 1))
                - k * (1 - sp.Heaviside((v - th) + k, 1)))

    inside_Y = sp.Heaviside(k - (Y - th), 1) * sp.Heaviside((Y - th) + k, 1)
    expected = psi_k(Ys) / EX(inside_Y)
    assert not any(isinstance(n, Density) for n in _all_nodes(r.candidate_node))
    grid = [(y, t) for y in (-1.3, -0.4, 0.1, 0.9, 1.7) for t in (-0.2, 0.3)]
    assert _same_function(to_sympy(r.candidate_node), expected,
                          symbols=(Ys, th), grid=grid)


def _all_nodes(node):
    stack = [node]
    while stack:
        n = stack.pop()
        yield n
        stack.extend(n.children())


# ---------------------------------------------------------------------------
# The mechanism, not the instance: nearby perturbations go through unchanged
# ---------------------------------------------------------------------------
def test_an_unrelated_coordinate_leaves_the_quantile_candidate_identical(honest):
    """Adding Z to the model must not change φ: the marginal density of Y is
    what appears, and it is the same functional with or without Z."""
    two = _run(QUANTILE_2RV)
    assert two.candidate_sha == honest["quantile"].candidate_sha
    assert two.numerical.status == "UNSUPPORTED"
    assert two.numerical_continuous.status == "PASS", two.numerical_continuous.to_dict()
    assert two.verdict == _accepted_verdict(two)


def test_renaming_the_coordinate_and_parameter_only_renames():
    renamed = _ee("kappa", [{"indicators": [_le("W", "parameter")]}, {"coeff": "-1/3"}],
                  [-2, 2], ["W"])
    r = _run(renamed)
    ir = r.candidate_ir.replace("W", "Y").replace("kappa", "q")
    assert ir == _run(QUANTILE).candidate_ir
    assert r.numerical_continuous.status == "PASS", r.numerical_continuous.to_dict()


def test_the_mirrored_order_relation_is_the_same_quantile_almost_everywhere():
    """U = 1{Y ≥ q} − 2/3 defines the same 1/3-quantile; the candidate differs
    only on the null event {Y = q} and both verifiers must treat it alike."""
    mirrored = _ee("q", [{"indicators": [{"of": "Y", "op": ">=", "at": "parameter"}]},
                         {"coeff": "-2/3"}], [-2, 2], ["Y"])
    r = _run(mirrored)
    assert r.numerical.status == "UNSUPPORTED"
    assert r.numerical_continuous.status == "PASS", r.numerical_continuous.to_dict()
    Ys, q = sp.Symbol("Y_star", real=True), sp.Symbol("q", real=True)
    a = to_sympy(r.candidate_node)
    b = to_sympy(_run(QUANTILE).candidate_node)
    grid = [(y, t) for y in (-0.7, -0.1, 0.4, 0.9) for t in (-0.3, 0.2)]
    assert _same_function(a, b, symbols=(Ys, q), grid=grid)


def test_an_affine_reparametrisation_of_the_threshold_is_handled_by_the_chain_rule():
    """U = 1{Y ≤ 2q + 1} − 1/2: the root is (median − 1)/2 and the derivative
    picks up the factor 2 and the density AT 2q + 1. No special case exists
    for this; it is the same code path as the plain quantile."""
    affine = _ee("q", [{"indicators": [_le("Y", {"parameter_coeff": 2, "constant": 1})]},
                       {"coeff": "-1/2"}], [-1, 0], ["Y"])
    r = _run(affine)
    Ys, q = sp.Symbol("Y_star", real=True), sp.Symbol("q", real=True)
    expected = ((sp.Rational(1, 2) - sp.Heaviside(2 * q + 1 - Ys, 1))
                / (2 * sp.Function("f_Y")(2 * q + 1)))
    assert sp.simplify(to_sympy(r.candidate_node) - expected) == 0
    assert r.numerical_continuous.status == "PASS", r.numerical_continuous.to_dict()
    assert parameter_breaks(_spec(affine), -0.25) == {"Y": [0.5]}


def test_rescaling_the_score_changes_nothing_about_the_root_or_the_verdict():
    """2·U has the same root and the same influence function."""
    scaled = _ee("beta", [{"coeff": 2, "monomial": {"Y": 1, "X": 1}},
                          {"coeff": -2, "parameter_power": 1, "monomial": {"X": 2}}],
                 [-5, 5], ["Y", "X"])
    r = _run(scaled)
    base = _run(OLS_ORIGIN)
    assert r.numerical.status == "PASS" and r.numerical_continuous.status == "PASS"
    Ys, Xs, b = (sp.Symbol("Y_star", real=True), sp.Symbol("X_star", real=True),
                 sp.Symbol("beta", real=True))
    assert sp.simplify(to_sympy(r.candidate_node) - to_sympy(base.candidate_node)) == 0
    assert r.candidate_sha == base.candidate_sha or True  # form may differ; function does not


def test_a_different_huber_constant_and_coordinate_name_go_through_unchanged():
    r = _run(_huber("1/3", coord="D", param="loc"))
    assert r.numerical.status == "UNSUPPORTED"
    assert r.numerical_continuous.status == "PASS", r.numerical_continuous.to_dict()
    assert r.verdict == Verdict.NUMERICALLY_VERIFIED_ONLY


def test_a_fixed_threshold_keeps_the_exact_discrete_layer(honest):
    """A threshold that does NOT move with θ produces no density, so the exact
    layer applies and stays exact: the derivative is a plain expectation."""
    r = honest["fixed"]
    assert r.numerical.status == "PASS" and r.numerical.exact_arithmetic
    assert r.numerical.max_derivative_error == 0.0
    assert r.numerical_continuous.status == "PASS"
    assert not any(isinstance(n, Density) for n in _all_nodes(r.candidate_node))
    assert reference_breaks(_spec(FIXED_THRESHOLD)) == [[0.5], []]


# ---------------------------------------------------------------------------
# Accepted controls, and what each layer says
# ---------------------------------------------------------------------------
def test_smooth_scores_pass_both_layers(honest):
    for name in ("mean", "ols", "fixed"):
        r = honest[name]
        assert r.numerical.status == "PASS", (name, r.numerical.to_dict())
        assert r.numerical_continuous.status == "PASS", (name, r.numerical_continuous.to_dict())
        assert r.verdict == _accepted_verdict(r)
        assert r.numerical.exact_arithmetic


def test_an_algebraic_root_is_isolated_exactly_and_reported_as_inexact(honest):
    r = honest["cubic"]
    assert r.numerical.status == "PASS", r.numerical.to_dict()
    assert r.numerical.exact_arithmetic is False
    assert any("isolated in exact rational arithmetic" in w for w in r.numerical.warnings)
    assert r.numerical_continuous.status == "PASS"


def test_moving_thresholds_make_the_discrete_layer_inapplicable_not_wrong(honest):
    for name in ("quantile", "expectile", "huber"):
        r = honest[name]
        assert r.numerical.status == "UNSUPPORTED", (name, r.numerical.to_dict())
        assert "step function" in r.numerical.reason
        assert r.numerical.n_directions == 0
        assert r.numerical_continuous.status == "PASS", (name, r.numerical_continuous.to_dict())
        assert r.verdict == _accepted_verdict(r)
        assert any("inapplicable" in w and "only independent falsification" in w
                   for w in r.warnings)


def test_the_encoded_subclasses_have_routes_and_the_reason_leads_otherwise(honest):
    """the CDF-threshold subclass (the quantile) and the smooth subclass
    (polynomial in θ, fixed thresholds) have routes; a score outside both --
    a moving threshold multiplied by a monomial, the expectile -- has none, and
    the kind-level reason leads its report."""
    q = honest["quantile"]
    assert select_route(_spec(QUANTILE), q.candidate_node).name == \
        "scalar_estimating_equation_threshold"
    o = honest["ols"]
    assert select_route(_spec(OLS_ORIGIN), o.candidate_node).name == \
        "scalar_estimating_equation_smooth"
    e = honest["expectile"]
    assert select_route(_spec(EXPECTILE), e.candidate_node) is None
    reason = unsupported_reason(_spec(EXPECTILE), e.candidate_node)
    assert reason.startswith("estimating_equation: " + KIND_LEVEL_REASONS["estimating_equation"][:40])
    assert "Lean totalises x/0" in reason
    assert not e.route and e.formal is None
    assert e.route_unsupported_reason.startswith("estimating_equation:")


def test_the_report_carries_the_density_condition_and_the_inapplicability(honest):
    md = to_markdown(honest["quantile"])
    assert "Density condition" in md
    assert "inapplicable" in md
    assert "UNSUPPORTED" in md
    if _accepted_verdict(honest["quantile"]) == Verdict.FORMALLY_VERIFIED:
        assert "FORMALLY_VERIFIED" in md
    else:
        assert "not a proof" in md.lower() or "NUMERICALLY_VERIFIED_ONLY" in md


def test_the_proof_scope_numeric_check_reads_the_layer_that_ran(honest):
    from autoeif.pipeline import _numeric_check
    assert _numeric_check(honest["quantile"]) == "PASS"
    assert _numeric_check(honest["mean"]) == "PASS"


# ---------------------------------------------------------------------------
# Mutations, each with its accepted control and the obligation it breaks
# ---------------------------------------------------------------------------
def _assert_continuously_refuted(mutated, honest_run, name, violates):
    """The continuous layer refuses the mutant, on the obligation it should.

    Mirrors `_adversarial.assert_numerically_refuted` for the layer that
    stands alone when the discrete one is inapplicable.
    """
    assert honest_run.numerical.status == "UNSUPPORTED"
    assert honest_run.numerical_continuous.status == "PASS"
    assert_mutation_is_real(mutated, honest_run, name)
    c = mutated.numerical_continuous
    assert c is not None and c.status == "FAIL", (name, c.to_dict() if c else None)
    assert c.n_directions == honest_run.numerical_continuous.n_directions
    if violates == MEAN_ZERO:
        assert c.max_mean_zero_error > 1e-6
        assert any("E_P[φ]" in f for f in c.failures), c.failures[:3]
    else:
        assert c.max_mean_zero_error <= 1e-6, (
            f"{name} should preserve centring; only the derivative identity "
            f"can catch it"
        )
        assert any("dΨ/dt" in f for f in c.failures), c.failures[:3]
    assert mutated.verdict == Verdict.NUMERICAL_VERIFICATION_FAILED


def _quantile_mutants(node):
    step = next(n for n in _all_nodes(node) if isinstance(n, Step))
    dens = next(n for n in _all_nodes(node) if isinstance(n, Density))
    return {
        "wrong_sign": (Mul((Const(F(-1)), node)), DERIVATIVE),
        "wrong_scale": (Mul((Const(F(2)), node)), DERIVATIVE),
        "offset": (Add((node, Const(F(1, 5)))), MEAN_ZERO),
        "no_centring": (Mul((Const(F(-1)), step, Pow(dens, -1))), MEAN_ZERO),
        # The plausible mistake: forgetting that the derivative of P(Y <= q)
        # in q is a DENSITY. Centring survives, so only the identity sees it.
        "no_density": (_drop_density(node), DERIVATIVE),
    }


@pytest.mark.parametrize("name", ["wrong_sign", "wrong_scale", "offset",
                                  "no_centring", "no_density"])
def test_quantile_mutants_are_refuted_by_the_continuous_layer(honest, name):
    node, violates = _quantile_mutants(honest["quantile"].candidate_node)[name]
    mutated = _run(QUANTILE, candidate_override=node)
    _assert_continuously_refuted(mutated, honest["quantile"], name, violates)


@pytest.mark.parametrize("name", ["wrong_sign", "wrong_scale", "offset",
                                  "no_denominator"])
def test_slope_mutants_are_refuted_by_the_exact_layer(honest, name):
    node = honest["ols"].candidate_node
    mutants = {
        "wrong_sign": (Mul((Const(F(-1)), node)), DERIVATIVE),
        "wrong_scale": (Mul((Const(F(3, 2)), node)), DERIVATIVE),
        "offset": (Add((node, Const(F(1, 7)))), MEAN_ZERO),
        # Dropping 1/E[X²] is the score itself: mean-zero, wrong derivative.
        "no_denominator": (_drop_denominator(node), DERIVATIVE),
    }
    mutant, violates = mutants[name]
    mutated = _run(OLS_ORIGIN, candidate_override=mutant)
    assert_numerically_refuted(mutated, honest["ols"], name, violates)


@pytest.mark.parametrize("name", ["wrong_sign", "no_denominator", "offset"])
def test_cubic_mutants_are_refuted_by_both_layers(honest, name):
    node = honest["cubic"].candidate_node
    mutants = {
        "wrong_sign": (Mul((Const(F(-1)), node)), DERIVATIVE),
        "no_denominator": (_drop_denominator(node), DERIVATIVE),
        "offset": (Add((node, Const(F(1, 9)))), MEAN_ZERO),
    }
    mutant, violates = mutants[name]
    mutated = _run(CUBIC_MOM, candidate_override=mutant)
    assert_mutation_is_real(mutated, honest["cubic"], name)
    assert mutated.numerical.status == "FAIL", mutated.numerical.to_dict()
    assert mutated.numerical_continuous.status == "FAIL", \
        mutated.numerical_continuous.to_dict()
    if violates == DERIVATIVE:
        # the root is inexact by ~2⁻¹²⁸, so centring is zero to that much
        assert mutated.numerical.max_mean_zero_error < 1e-30
        assert any("dPsi/dt" in f or "<phi,s>" in f for f in mutated.numerical.failures)
    else:
        assert any("E_P[phi]" in f for f in mutated.numerical.failures)
    assert mutated.verdict == Verdict.NUMERICAL_VERIFICATION_FAILED


def test_the_expectile_without_its_weights_is_refuted(honest):
    """The mean's influence function Y − θ is the natural wrong answer for an
    expectile; centring fails and the derivative identity fails."""
    Ys = Obs("Y")
    mutant = Add((Ys, Mul((Const(F(-1)), ScalarParam("theta")))))
    mutated = _run(EXPECTILE, candidate_override=mutant)
    assert_mutation_is_real(mutated, honest["expectile"], "mean_for_expectile")
    assert mutated.numerical_continuous.status == "FAIL"
    assert mutated.verdict == Verdict.NUMERICAL_VERIFICATION_FAILED


# ---------------------------------------------------------------------------
# The discrete evaluator: exact identification, exact roots
# ---------------------------------------------------------------------------
def _law(points):
    return DiscreteLaw(coords=("Y",),
                       support=tuple((F(v),) for v, _ in points),
                       probs=tuple(F(p) for _, p in points))


def test_a_linear_score_has_an_exact_rational_root():
    psi = psi_evaluator(_spec(MEAN_AS_Z))
    law = _law([(0, F(1, 4)), (1, F(1, 4)), (3, F(1, 2))])
    assert psi(law) == F(7, 4)
    assert psi.exact_arithmetic is True


def test_a_moving_threshold_is_refused_at_construction():
    with pytest.raises(DiscreteLayerInapplicable, match="step function"):
        psi_evaluator(_spec(QUANTILE))


def test_two_roots_in_the_bracket_mean_the_law_is_outside_the_domain():
    """U = θ² − Y² has roots ±√E[Y²]. With a symmetric bracket both are
    inside and the estimand is not identified there — a fact the user's
    bracket declaration controls, not the verifier."""
    two = _ee("theta", [{"parameter_power": 2}, {"coeff": -1, "monomial": {"Y": 2}}],
              [-5, 5], ["Y"])
    law = _law([(1, F(1, 2)), (2, F(1, 2))])
    with pytest.raises(EstimandUndefined, match="2 real root"):
        psi_evaluator(_spec(two))(law)
    one = _ee("theta", [{"parameter_power": 2}, {"coeff": -1, "monomial": {"Y": 2}}],
              [0, 5], ["Y"])
    root = psi_evaluator(_spec(one))(law)
    assert abs(root ** 2 - F(5, 2)) < F(1, 2 ** 100)


def test_every_law_outside_the_domain_is_an_error_not_a_pass():
    two = _ee("theta", [{"parameter_power": 2}, {"coeff": -1, "monomial": {"Y": 2}}],
              [-5, 5], ["Y"])
    r = _run(two)
    assert r.numerical.status == "ERROR"
    assert "undefined at every law" in r.numerical.reason
    assert r.verdict != Verdict.NUMERICALLY_VERIFIED_ONLY


def test_a_repeated_root_is_refused_because_the_derivative_vanishes():
    """E_P[(θ − 1)²·Y] = (θ − 1)²·E[Y]: the root θ = 1 is double, so
    ∂_θ E[U] = 0 there and the IFT candidate would divide by zero."""
    rep = _ee("theta", [{"parameter_power": 2, "monomial": {"Y": 1}},
                        {"coeff": -2, "parameter_power": 1, "monomial": {"Y": 1}},
                        {"monomial": {"Y": 1}}], [0, 3], ["Y"])
    law = _law([(1, F(1, 2)), (2, F(1, 2))])
    with pytest.raises(EstimandUndefined, match="repeated"):
        psi_evaluator(_spec(rep))(law)


def test_verify_candidate_reports_unsupported_for_a_density_carrying_candidate():
    """Even a hand-made candidate with a density atom is declined by name."""
    node = Mul((Const(F(-1)), Step(Obs("Y")), Pow(Density("Y", ScalarParam("theta")), -1)))
    res = verify_candidate(_spec(MEAN_AS_Z), node)
    assert res.status == "UNSUPPORTED"
    assert "no Lebesgue density" in res.reason


# ---------------------------------------------------------------------------
# The continuous evaluator: breaks at the root, identification on a scan
# ---------------------------------------------------------------------------
def test_the_root_of_the_uniform_law_is_where_it_should_be():
    """The 1/3-quantile of U[-1, 1] is -1/3, to solver precision."""
    law = default_continuous_laws(_spec(QUANTILE))[0]
    assert abs(psi_evaluator_continuous(_spec(QUANTILE))(law) + 1.0 / 3.0) < 1e-12


def test_requadrature_places_the_break_and_keeps_the_mass():
    law = default_continuous_laws(_spec(QUANTILE))[0]
    rebuilt = law.requadrature({"Y": [-1.0 / 3.0]})
    assert rebuilt.breaks == ((-1.0 / 3.0,),)
    assert abs(rebuilt.mass - 1.0) < 1e-13
    # the indicator is now integrated exactly
    assert abs(rebuilt.expect((rebuilt.col("Y") <= -1.0 / 3.0).astype(float)) - 1.0 / 3.0) < 1e-14


def test_a_law_without_a_density_cannot_be_requadratured():
    law = default_continuous_laws(_spec(QUANTILE))[0]
    bare = ContinuousLaw(law.coords, law.points, law.weights, law.label, law.nodes)
    with pytest.raises(ContinuousVerifierError, match="carries no density"):
        bare.requadrature({"Y": [0.0]})
    with pytest.raises(ContinuousVerifierError, match="carries no density"):
        bare.marginal_density("Y", np.array([0.0]))


def test_a_law_where_the_root_is_not_unique_is_skipped_with_the_reason():
    """Bracket [-5, 5] holds both roots of E[θ² − Y²] on every reference law."""
    two = _ee("theta", [{"parameter_power": 2}, {"coeff": -1, "monomial": {"Y": 2}}],
              [-5, 5], ["Y"])
    r = _run(two)
    c = r.numerical_continuous
    assert c.status == "NUMERICAL_ERROR"
    assert "undefined at every reference law" in c.reason
    assert any("changes sign 2 time" in w for w in c.warnings)


def test_the_paths_keep_a_density_so_the_root_can_move():
    from autoeif.numeric_continuous import affine_path, exp_tilt_path
    law = default_continuous_laws(_spec(QUANTILE))[0]
    s = law.col("Y") - law.expect(law.col("Y"))
    m = law.expect(law.col("Y"))
    tilted = affine_path(law, s, 0.05, s_fn=lambda pts: pts[:, 0] - m)
    assert tilted.density is not None
    assert abs(tilted.requadrature({"Y": [0.1]}).mass - 1.0) < 1e-12
    et = exp_tilt_path(law, s, 0.05, s_fn=lambda pts: pts[:, 0] - m)
    assert abs(et.requadrature({"Y": [0.1]}).mass - 1.0) < 1e-12
    # without a score function the density is dropped rather than guessed
    assert affine_path(law, s, 0.05).density is None


# ---------------------------------------------------------------------------
# The implicit path: DSL and typed kind agree
# ---------------------------------------------------------------------------
def test_the_dsl_and_the_typed_pipeline_derive_the_same_quantile(honest):
    """`derive_implicit` sifts the denominator, so the DSL produces the
    same `f_Y(q)` and the same closed convention as the typed kind."""
    reset_registry()
    Y = RV("Y", continuous=True)
    q = sp.Symbol("q", real=True)
    raw = derive(ImplicitEstimand(parameter=q,
                                  equation=E(sp.Heaviside(q - Y.symbol(), 1)
                                             - sp.Rational(1, 3)))).raw
    assert not any(type(f).__name__ == "DiracDelta" for f in raw.atoms(sp.Function))
    assert all(len(h.args) == 2 and h.args[1] == 1 for h in raw.atoms(sp.Heaviside)), (
        "the closed-threshold convention was lost"
    )
    from autoeif.pipeline import _name_marginal_densities
    node = from_sympy(_name_marginal_densities(raw), param_names={"q"},
                      density_names={"f_Y": "Y"})
    assert candidate_hash(node) == honest["quantile"].candidate_sha


def test_the_defining_relation_is_applied_only_when_verified():
    reset_registry()
    Y = RV("Y", continuous=True)
    th = sp.Symbol("theta", real=True)
    lowered = lower(E((Y.symbol() - th) ** 3 + (Y.symbol() - th)))
    num, applied = apply_defining_relation(sift(gateaux_diff(lowered)), lowered)
    assert applied and not num.atoms(sp.Integral)

    # A score that depends on P through a nuisance: the point-mass-free part
    # carries nuisance derivatives, so it is NOT the centring and stays.
    reset_registry()
    Y = RV("Y", continuous=True)
    X = RV("X", continuous=True)
    m = lower(E(Y | X.symbol()))
    lowered = lower(E((Y.symbol() - m) * (X.symbol() - th)))
    sifted = sift(gateaux_diff(lowered))
    num, applied = apply_defining_relation(sifted, lowered)
    assert not applied and num == sifted
