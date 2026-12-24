"""Algebraic and semantic invariance.

A system that depends on surface syntax is not doing mathematics. Estimands
that are equal as functionals of P must produce equal influence functions, and
renaming a coordinate must not change anything but the name.

These also guard against dangling variables: `E[Y]` must not depend on how
many other random variables the model happens to declare.
"""
from __future__ import annotations

import sympy as sp

import autoeif
from autoeif import RV, E, Estimand
from autoeif._pipeline.compiler import lower
from autoeif.ir import candidate_hash, from_sympy, serialize
from autoeif.symbols import reset_registry


def _derive_ir(build, names, discrete=()):
    """Declare a fresh model, derive, and canonicalise."""
    reset_registry()
    rvs = {n: RV(n, continuous=(n not in discrete)) for n in names}
    syms = {n: v.symbol() for n, v in rvs.items()}
    res = autoeif.derive(Estimand(build(syms)))
    raw = sp.simplify(res.raw)
    return from_sympy(raw), raw


# ---------------------------------------------------------------------------
# Equivalent ways of writing the same functional
# ---------------------------------------------------------------------------
def test_mean_is_invariant_to_adding_zero():
    a, _ = _derive_ir(lambda s: E(s["Y"]), ["Y"])
    b, _ = _derive_ir(lambda s: E(s["Y"] + 0), ["Y"])
    assert candidate_hash(a) == candidate_hash(b)


def test_mean_is_invariant_to_algebraic_cancellation():
    """E[(Y − Z) + Z] is E[Y]."""
    a, _ = _derive_ir(lambda s: E(s["Y"]), ["Y", "Z"])
    b, _ = _derive_ir(lambda s: E((s["Y"] - s["Z"]) + s["Z"]), ["Y", "Z"])
    assert candidate_hash(a) == candidate_hash(b)


def test_mean_is_invariant_to_scaling_and_unscaling():
    """E[2Y]/2 is E[Y]."""
    a, _ = _derive_ir(lambda s: E(s["Y"]), ["Y"])
    reset_registry()
    Y = RV("Y", continuous=True)
    res = autoeif.derive(Estimand(lower(E(2 * Y.symbol())) / 2))
    b = from_sympy(sp.simplify(res.raw))
    assert candidate_hash(a) == candidate_hash(b)


def test_variance_written_two_ways_gives_equivalent_eifs():
    """Var(Y) = E[(Y−E[Y])²] and E[Y²] − E[Y]² must agree as functionals.

    Plain `simplify` CANNOT see this: `Expectation` is an opaque SymPy
    Function, so it does not know that E is linear. The two candidates differ
    only by how the centring term is distributed —

        E[Y² − 2·E[Y]·Y + E[Y]²]   vs   E[Y²] − 2·E[Y]² + E[Y]²

    — which is the same missing abstraction that integral linearity
    (``autoeif.formal.integral_linearity``) supplies on the Lean side for the
    covariance certificate. `normalize.linearize_expectations` supplies the Python
    half; the comparison is meaningful only after it.
    """
    from autoeif.normalize import equivalent_candidates, linearize_expectations

    reset_registry()
    Y = RV("Y", continuous=True)
    y = Y.symbol()
    a = autoeif.derive(Estimand(E((y - lower(E(y))) ** 2))).raw

    reset_registry()
    Y = RV("Y", continuous=True)
    y = Y.symbol()
    b = autoeif.derive(Estimand(lower(E(y ** 2)) - lower(E(y)) ** 2)).raw

    # Without linearisation SymPy cannot decide; with it, they agree.
    assert sp.simplify(sp.expand(a - b)) != 0, (
        "if this simplifies, Expectation gained linearity rules and this "
        "test's premise should be revisited"
    )
    assert equivalent_candidates(a, b), (
        f"\n a = {linearize_expectations(a)}\n b = {linearize_expectations(b)}"
    )


# ---------------------------------------------------------------------------
# Renaming and model size
# ---------------------------------------------------------------------------
def test_coordinate_renaming_only_renames():
    a, _ = _derive_ir(lambda s: E(s["Y"]), ["Y"])
    b, _ = _derive_ir(lambda s: E(s["W"]), ["W"])
    assert serialize(a).replace("Y", "W") == serialize(b)
    assert candidate_hash(a) != candidate_hash(b)  # different coordinate names


def test_mean_does_not_depend_on_how_many_other_rvs_exist():
    """`E[Y]` in a 2-RV model is a scalar, not `∫ Y·f(Y,Z) dY` (a function of Z),
    so the EIF does not change when an unrelated coordinate is declared.
    """
    one, _ = _derive_ir(lambda s: E(s["Y"]), ["Y"])
    two, _ = _derive_ir(lambda s: E(s["Y"]), ["Y", "Z"])
    three, _ = _derive_ir(lambda s: E(s["Y"]), ["Y", "Z", "W"])
    assert candidate_hash(one) == candidate_hash(two) == candidate_hash(three)


def test_constant_is_zero_regardless_of_model_size():
    for names in (["Y"], ["Y", "Z"], ["Y", "Z", "W"]):
        node, raw = _derive_ir(lambda s: E(sp.Integer(1)), names)
        assert raw == 0, f"{names}: {raw}"


# ---------------------------------------------------------------------------
# Canonicalisation policy: the hash tracks content, not construction order
# ---------------------------------------------------------------------------
def test_hash_is_stable_across_equivalent_constructions():
    """Two routes to the same candidate must hash identically."""
    a, _ = _derive_ir(lambda s: E(s["Y"]), ["Y"])
    b, _ = _derive_ir(lambda s: E(s["Y"] + 0), ["Y"])
    c, _ = _derive_ir(lambda s: E(1 * s["Y"]), ["Y"])
    assert candidate_hash(a) == candidate_hash(b) == candidate_hash(c)


def test_numerical_verification_agrees_across_equivalent_specs(tmp_path):
    """Equivalent specs must also agree in the independent layer."""
    from autoeif.pipeline import run
    from autoeif.spec import ProblemSpec

    results = []
    for d in (
        {"estimand": {"kind": "variance", "of": "Y"},
         "model": {"kind": "nonparametric", "observation": ["Y"]}},
        {"estimand": {"kind": "variance", "of": "Y"},
         "model": {"kind": "nonparametric", "observation": ["Y", "Z"]}},
    ):
        s = ProblemSpec.from_dict(d)
        s.validate()
        r = run(s, artifact_dir=tmp_path, skip_formal=True)
        assert r.numerical.status == "PASS", r.numerical.failures
        results.append(r.candidate_sha)
    assert results[0] == results[1]
