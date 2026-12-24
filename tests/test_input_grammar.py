"""The public input grammar for `polynomial_moment` and `iterated_mean`.

Why these two kinds exist
-------------------------
Six families are derivable and canonicalisable, but not reachable from a plain
statistician-facing spec without these kinds (blocked at the *input layer*).
All six are linear combinations of moments written in some other way — `E[2Y]/2`, `E[(Y−Z)+Z]`,
`E[Y²]−E[Y]²`, `E[Y]` in a multi-coordinate model — or the iterated form
`E[E[Y|Z]]`.

`polynomial_moment` is the general answer to the first five. It is declarative
(no `eval`, no expression strings), and it subsumes `mean`, `moment`,
`variance` and `covariance` as special cases, which is the test that it is a
real abstraction rather than another one-off.

`iterated_mean` is the answer to the sixth. Under a nonparametric model it
equals `E[Y]`, but a user is entitled to specify it the way they think about it
and get the same certificate — and the collapse must be something the pipeline
*derives*, not something the parser assumes.
"""
from __future__ import annotations

from fractions import Fraction

import pytest

from autoeif.formal.config import DEFAULT_CONFIG
from autoeif.formal.routes import representer_for
from autoeif.ir import Const, Obs, serialize
from autoeif.numeric import DiscreteLaw, psi_evaluator
from autoeif.pipeline import Verdict, run
from autoeif.spec import ProblemSpec, SpecError

lean_available = pytest.mark.skipif(
    not DEFAULT_CONFIG.available(),
    reason="Lean toolchain / prebuilt StatLean oleans not available here",
)


def _np(*coords):
    return {"kind": "nonparametric", "observation": list(coords)}


def _spec(estimand, model):
    s = ProblemSpec.from_dict({"estimand": estimand, "model": model})
    s.validate()
    return s


POLY_MEAN = {"kind": "polynomial_moment",
             "terms": [{"coeff": 1, "moments": [{"Y": 1}]}]}
POLY_VARIANCE = {"kind": "polynomial_moment",
                 "terms": [{"coeff": 1, "moments": [{"Y": 2}]},
                           {"coeff": -1, "moments": [{"Y": 1}, {"Y": 1}]}]}
POLY_COVARIANCE = {"kind": "polynomial_moment",
                   "terms": [{"coeff": 1, "moments": [{"Y": 1, "Z": 1}]},
                             {"coeff": -1, "moments": [{"Y": 1}, {"Z": 1}]}]}
POLY_THIRD_CENTRAL = {
    "kind": "polynomial_moment",
    "terms": [{"coeff": 1, "moments": [{"Y": 3}]},
              {"coeff": -3, "moments": [{"Y": 2}, {"Y": 1}]},
              {"coeff": 2, "moments": [{"Y": 1}, {"Y": 1}, {"Y": 1}]}],
}
ITERATED = {"kind": "iterated_mean", "of": "Y", "given": "Z"}


# ---------------------------------------------------------------------------
# Positive parsing
# ---------------------------------------------------------------------------
def test_polynomial_parses_and_describes():
    s = _spec(POLY_VARIANCE, _np("Y"))
    assert s.estimand.kind == "polynomial_moment"
    text = s.estimand.describe()
    assert "E_P[Y^2]" in text and "E_P[Y]E_P[Y]" in text


def test_coefficient_may_be_an_exact_rational_string():
    s = _spec({"kind": "polynomial_moment",
               "terms": [{"coeff": "1/3", "moments": [{"Y": 1}]}]}, _np("Y"))
    (coeff, _), = s.estimand.params["terms"]
    assert coeff == Fraction(1, 3)


def test_coefficient_defaults_to_one():
    s = _spec({"kind": "polynomial_moment",
               "terms": [{"moments": [{"Y": 1}]}]}, _np("Y"))
    (coeff, _), = s.estimand.params["terms"]
    assert coeff == 1


def test_iterated_mean_accepts_a_bare_string_or_a_list():
    a = _spec({"kind": "iterated_mean", "of": "Y", "given": "Z"}, _np("Y", "Z"))
    b = _spec({"kind": "iterated_mean", "of": "Y", "given": ["Z"]}, _np("Y", "Z"))
    assert a.estimand.params["given"] == b.estimand.params["given"] == ("Z",)


# ---------------------------------------------------------------------------
# Negative parsing — the grammar must stay safe and closed
# ---------------------------------------------------------------------------
def test_float_coefficient_is_refused():
    """Certification is exact; a float would silently introduce rounding."""
    with pytest.raises(SpecError, match="exact rational"):
        ProblemSpec.from_dict({"estimand": {
            "kind": "polynomial_moment",
            "terms": [{"coeff": 0.5, "moments": [{"Y": 1}]}]}, "model": _np("Y")})


@pytest.mark.parametrize("bad,match", [
    ({"terms": []}, "non-empty list"),
    ({"terms": [{"moments": [{"Y": 0}]}]}, "positive integer"),
    ({"terms": [{"moments": [{"Y": 99}]}]}, "total degree"),
    ({"terms": [{"moments": [{}]}]}, "non-empty mapping"),
    ({"terms": [{"moments": [{"Y": 1}], "bogus": 1}]}, "unknown fields"),
    ({"terms": [{"moments": [{"Y": 1}]}] * 9}, "more than"),
    ({"terms": [{"moments": [{"Y": 1}] * 5}]}, "expectation factors"),
])
def test_malformed_polynomial_terms_are_refused(bad, match):
    with pytest.raises(SpecError, match=match):
        ProblemSpec.from_dict({
            "estimand": dict(kind="polynomial_moment", **bad),
            "model": _np("Y"),
        })


def test_no_expression_string_is_ever_evaluated():
    """The grammar takes structure, never source text."""
    with pytest.raises(SpecError, match="must be a plain identifier") as exc:
        ProblemSpec.from_dict({
            "estimand": {"kind": "polynomial_moment",
                         "terms": [{"moments": [{"__import__('os').system": 1}]}]},
            "model": _np("Y"),
        })
    # The payload is quoted back verbatim: it was handled as DATA.
    # A SpecError raised for any other reason would satisfy a bare
    # `pytest.raises(SpecError)` without showing that the payload was not evaluated.
    assert "__import__('os').system" in str(exc.value)


def test_polynomial_coordinates_must_be_declared_in_the_model():
    with pytest.raises(SpecError, match="absent from"):
        _spec({"kind": "polynomial_moment",
               "terms": [{"moments": [{"W": 1}]}]}, _np("Y"))


def test_iterated_mean_refuses_conditioning_on_the_outcome():
    with pytest.raises(SpecError, match="may not also appear"):
        ProblemSpec.from_dict({
            "estimand": {"kind": "iterated_mean", "of": "Y", "given": "Y"},
            "model": _np("Y"),
        })


def test_iterated_mean_requires_a_conditioning_set():
    with pytest.raises(SpecError, match="given"):
        ProblemSpec.from_dict({
            "estimand": {"kind": "iterated_mean", "of": "Y"},
            "model": _np("Y", "Z"),
        })


# ---------------------------------------------------------------------------
# The representer is built from the estimand and agrees with the special cases
# ---------------------------------------------------------------------------
def test_polynomial_representer_reproduces_the_covariance_representer():
    """If `polynomial_moment` is a real generalisation, the special case agrees."""
    generic = representer_for(_spec(POLY_COVARIANCE, _np("Y", "Z")))
    special = representer_for(_spec(
        {"kind": "covariance", "of": "Y", "other": "Z"}, _np("Y", "Z")))
    assert serialize(generic) == serialize(special)


def test_polynomial_representer_of_a_plain_mean_is_the_coordinate():
    assert representer_for(_spec(POLY_MEAN, _np("Y"))) == Obs("Y")


def test_iterated_mean_representer_is_the_outcome_coordinate():
    """E[E[Y|Z]] = E[Y] nonparametrically, so the representers coincide."""
    assert representer_for(_spec(ITERATED, _np("Y", "Z"))) == Obs("Y")


# ---------------------------------------------------------------------------
# Independent numerical semantics
# ---------------------------------------------------------------------------
def _law(coords, points):
    return DiscreteLaw(coords=tuple(coords),
                       support=tuple(tuple(Fraction(v) for v in pt) for pt, _ in points),
                       probs=tuple(Fraction(p) for _, p in points))


def test_polynomial_psi_matches_the_closed_form_variance():
    law = _law(["Y"], [((0,), Fraction(1, 4)), ((1,), Fraction(1, 4)),
                       ((3,), Fraction(1, 2))])
    generic = psi_evaluator(_spec(POLY_VARIANCE, _np("Y")))(law)
    special = psi_evaluator(_spec({"kind": "variance", "of": "Y"}, _np("Y")))(law)
    assert generic == special


def test_iterated_psi_is_computed_by_stratifying_not_by_the_tower_property():
    """Ψ is evaluated the way it is written; agreement with E[Y] is a *result*."""
    law = _law(["Y", "Z"], [((1, 0), Fraction(1, 4)), ((3, 0), Fraction(1, 4)),
                            ((5, 1), Fraction(1, 2))])
    got = psi_evaluator(_spec(ITERATED, _np("Y", "Z")))(law)
    assert got == Fraction(1, 2) * Fraction(2) + Fraction(1, 2) * Fraction(5)


# ---------------------------------------------------------------------------
# Round trip: derivation → canonical IR → the same candidate as the special case
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("generic,special,coords", [
    (POLY_MEAN, {"kind": "mean", "of": "Y"}, ("Y",)),
    (POLY_VARIANCE, {"kind": "variance", "of": "Y"}, ("Y",)),
    (POLY_COVARIANCE, {"kind": "covariance", "of": "Y", "other": "Z"}, ("Y", "Z")),
])
def test_generic_and_special_specifications_agree_as_functionals(
    generic, special, coords, tmp_path
):
    """Two spellings of one estimand must yield the *same influence function*.

    Note what is asserted and what is not. The candidates are equal as
    functionals of P; they are not always the same syntax, and therefore not
    always the same provenance hash. `variance` derives

        −E[(Y−E[Y])²] − 2E[Y]Y + E[Y]² + Y²

    keeping the centring as one nested expectation, while the `polynomial_moment`
    spelling derives

        −E[Y²] − 2E[Y]Y + 2E[Y]² + Y²

    with it distributed. Both are correct and both certify.

    The hash records what AutoEIF actually derived, which is the property a
    certificate needs — it binds the Lean theorem to the displayed expression.
    Making it record an equivalence class instead would mean normalising the
    candidate before certifying it, and then the certificate would no longer be
    about the expression the user was shown.
    """
    from autoeif.normalize import equivalent_candidates

    a = run(_spec(generic, _np(*coords)), artifact_dir=tmp_path, skip_formal=True)
    b = run(_spec(special, _np(*coords)), artifact_dir=tmp_path, skip_formal=True)
    assert equivalent_candidates(a.candidate_sympy, b.candidate_sympy), (
        a.candidate_sympy, b.candidate_sympy
    )


@pytest.mark.parametrize("generic,special,coords", [
    (POLY_MEAN, {"kind": "mean", "of": "Y"}, ("Y",)),
    (POLY_COVARIANCE, {"kind": "covariance", "of": "Y", "other": "Z"}, ("Y", "Z")),
])
def test_where_the_derivations_coincide_so_do_the_hashes(
    generic, special, coords, tmp_path
):
    """When two spellings do derive the same expression, provenance must agree.

    Otherwise the hash would be recording the spelling of the input rather than
    the mathematics of the output.
    """
    a = run(_spec(generic, _np(*coords)), artifact_dir=tmp_path, skip_formal=True)
    b = run(_spec(special, _np(*coords)), artifact_dir=tmp_path, skip_formal=True)
    assert a.candidate_ir == b.candidate_ir, (a.candidate_ir, b.candidate_ir)
    assert a.candidate_sha == b.candidate_sha


@pytest.mark.parametrize("estimand,coords", [
    (POLY_MEAN, ("Y",)),
    (POLY_VARIANCE, ("Y",)),
    (POLY_COVARIANCE, ("Y", "Z")),
    (POLY_THIRD_CENTRAL, ("Y",)),
    ({"kind": "polynomial_moment",
      "terms": [{"coeff": 2, "moments": [{"Y": 1}]}]}, ("Y",)),
    ({"kind": "polynomial_moment",
      "terms": [{"coeff": 1, "moments": [{"Y": 1}]}]}, ("Y", "Z", "W")),
    (ITERATED, ("Y", "Z")),
])
def test_every_newly_exposed_input_passes_numerical_falsification(
    estimand, coords, tmp_path
):
    r = run(_spec(estimand, _np(*coords)), artifact_dir=tmp_path, skip_formal=True)
    assert r.numerical.status == "PASS", r.numerical.failures


# ---------------------------------------------------------------------------
# End to end
# ---------------------------------------------------------------------------
@lean_available
@pytest.mark.parametrize("estimand,coords", [
    (POLY_MEAN, ("Y",)),
    (POLY_VARIANCE, ("Y",)),
    (POLY_COVARIANCE, ("Y", "Z")),
    (POLY_THIRD_CENTRAL, ("Y",)),
    (ITERATED, ("Y", "Z")),
])
def test_newly_exposed_inputs_are_formally_verified(estimand, coords, tmp_path):
    """No new Lean was written for any of these — including the third central
    moment, which no hand-coded template ever mentioned."""
    r = run(_spec(estimand, _np(*coords)), artifact_dir=tmp_path)
    assert r.verdict is Verdict.FORMALLY_VERIFIED, r.to_dict()
    assert r.formal.axioms == ["propext", "Classical.choice", "Quot.sound"]


@pytest.fixture(scope="module")
def polynomial_baseline(tmp_path_factory):
    """Accepted control: the correct third-central-moment candidate does
    obtain a certificate and a numerical PASS under this configuration."""
    spec = _spec(POLY_THIRD_CENTRAL, _np("Y"))
    r = run(spec, artifact_dir=tmp_path_factory.mktemp("poly-ok"))
    assert r.verdict is Verdict.FORMALLY_VERIFIED, r.to_dict()
    assert r.numerical.status == "PASS", r.numerical.failures
    return r


@lean_available
def test_a_wrong_polynomial_candidate_is_still_rejected(tmp_path,
                                                        polynomial_baseline):
    """`verdict is not FORMALLY_VERIFIED` alone would also be true when the route declines, when the toolchain is missing, or when the
    derivation fails outright. Pin both layers and both reasons: `+ 1` breaks
    centring numerically, and the generated proof must fail at the kernel on
    the same route the control took."""
    from _adversarial import (
        MEAN_ZERO,
        assert_lean_refused,
        assert_numerically_refuted,
    )

    from autoeif.ir import Add

    spec = _spec(POLY_THIRD_CENTRAL, _np("Y"))
    mutant = Add((polynomial_baseline.candidate_node, Const(Fraction(1))))
    r = run(spec, artifact_dir=tmp_path, candidate_override=mutant)
    assert_lean_refused(r, polynomial_baseline, "extra_constant")
    assert_numerically_refuted(r, polynomial_baseline, "extra_constant", MEAN_ZERO)
