"""A second, genuinely distinct StatLean entry point.

`candidate_isEIF_of_membership` carries an obligation the full-tangent route
never faces: representing the derivative on `T` is not enough, the candidate
must also **lie in** `T`. Restricting the tangent enlarges the set of influence
functions, and only the one inside `T` is efficient.

The model here is `T = span{Y − E[Y]}` — a one-dimensional submodel whose score
is the centred coordinate. For `Ψ(P) = E_P[Y]` the nonparametric EIF already
lies in `T`, so it stays the EIF; but that is *proved*, not assumed.
"""
from __future__ import annotations

import pytest
from _adversarial import assert_lean_refused

from autoeif.formal.config import DEFAULT_CONFIG
from autoeif.formal.routes import RepresenterSpannedTangent
from autoeif.ir import Obs
from autoeif.pipeline import Verdict, run
from autoeif.spec import ProblemSpec, SpecError

lean_available = pytest.mark.skipif(
    not DEFAULT_CONFIG.available(),
    reason="Lean toolchain / prebuilt StatLean oleans not available here",
)

FULL = {"estimand": {"kind": "mean", "of": "Y"},
        "model": {"kind": "nonparametric", "observation": ["Y"]}}
RESTRICTED = {"estimand": {"kind": "mean", "of": "Y"},
              "model": {"kind": "score_span", "observation": ["Y"],
                        "generator": {"of": "Y"}}}


def _spec(d):
    s = ProblemSpec.from_dict(d)
    s.validate()
    return s


# ---------------------------------------------------------------------------
# Declaring the model
# ---------------------------------------------------------------------------
def test_score_span_declares_a_proper_subspace():
    t = _spec(RESTRICTED).model.tangent
    assert not t.is_full
    assert t.formal_entry_point() == "candidate_isEIF_of_membership"
    assert "⊊ L²₀(P)" in t.describe()
    assert t.obligations(), "a proper subspace must declare its extra obligation"


def test_score_span_requires_a_generator():
    with pytest.raises(SpecError, match="generator"):
        ProblemSpec.from_dict({
            "estimand": {"kind": "mean", "of": "Y"},
            "model": {"kind": "score_span", "observation": ["Y"]},
        })


def test_generator_must_be_a_declared_coordinate():
    with pytest.raises(SpecError, match="observation"):
        ProblemSpec.from_dict({
            "estimand": {"kind": "mean", "of": "Y"},
            "model": {"kind": "score_span", "observation": ["Y"],
                      "generator": {"of": "W"}},
        })


def test_generator_is_rejected_on_models_where_it_is_meaningless():
    with pytest.raises(SpecError, match="only meaningful"):
        ProblemSpec.from_dict({
            "estimand": {"kind": "mean", "of": "Y"},
            "model": {"kind": "nonparametric", "observation": ["Y"],
                      "generator": {"of": "Y"}},
        })


# ---------------------------------------------------------------------------
# The numerical layer honours the restriction
# ---------------------------------------------------------------------------
def test_restricted_model_probes_fewer_directions(tmp_path):
    a = run(_spec(FULL), artifact_dir=tmp_path, skip_formal=True).numerical
    b = run(_spec(RESTRICTED), artifact_dir=tmp_path, skip_formal=True).numerical
    assert a.status == b.status == "PASS"
    assert b.n_directions < a.n_directions, (
        "the verifier is still perturbing along directions outside the model"
    )


# ---------------------------------------------------------------------------
# The formal layer takes the other entry point
# ---------------------------------------------------------------------------
@lean_available
def test_restricted_tangent_is_certified_via_membership(restricted_formal_baseline):
    r = restricted_formal_baseline
    assert r.route == "representer_spanned_tangent"
    assert r.formal.axioms == ["propext", "Classical.choice", "Quot.sound"]

    from pathlib import Path

    src = Path(r.formal.artifact_path).read_text()
    assert "candidate_isEIF_of_membership" in src
    assert "Submodule.mem_span_singleton_self" in src   # membership is proved
    assert "sorry" not in src


@lean_available
def test_the_two_routes_are_really_different(tmp_path):
    """Same estimand, different model ⟹ different theorem is invoked."""
    from pathlib import Path

    full = run(_spec(FULL), artifact_dir=tmp_path / "a")
    restricted = run(_spec(RESTRICTED), artifact_dir=tmp_path / "b")
    assert full.route != restricted.route
    a = Path(full.formal.artifact_path).read_text()
    b = Path(restricted.formal.artifact_path).read_text()
    assert "candidate_isEIF_of_full_tangent" in a
    assert "candidate_isEIF_of_membership" in b


def test_route_declines_when_membership_could_not_hold():
    """Generator ≠ estimand coordinate ⟹ φ would not lie in T.

    The accepted control is in the same test and differs only in the generator,
    on the same two-coordinate observation: without it, `applies` returning
    False would be equally consistent with the route rejecting every
    multi-coordinate model, and the membership obligation would go untested.
    """
    route = RepresenterSpannedTangent()

    ok = _spec({
        "estimand": {"kind": "mean", "of": "Y"},
        "model": {"kind": "score_span", "observation": ["Y", "Z"],
                  "generator": {"of": "Y"}},
    })
    assert route.applies(ok, Obs("Y")), route.why_not(ok, Obs("Y"))

    s = _spec({
        "estimand": {"kind": "mean", "of": "Y"},
        "model": {"kind": "score_span", "observation": ["Y", "Z"],
                  "generator": {"of": "Z"}},
    })
    assert not route.applies(s, Obs("Y"))
    assert "would not lie in T" in route.why_not(s, Obs("Y"))


@pytest.fixture(scope="module")
def restricted_formal_baseline(tmp_path_factory):
    """Accepted control: the honest candidate on the restricted model really
    does obtain a certificate through the membership entry point."""
    r = run(_spec(RESTRICTED), artifact_dir=tmp_path_factory.mktemp("restricted-ok"))
    assert r.verdict == Verdict.FORMALLY_VERIFIED, r.to_dict()
    return r


@lean_available
def test_mutated_candidate_is_not_certified_on_the_restricted_model(
        tmp_path, restricted_formal_baseline):
    """φ = 2(Y − E[Y]) still LIES IN T, and is still mean-zero.

    That is what makes it the right attack on this route: membership — the
    obligation the spanned-tangent entry point adds — is satisfied, so only the
    derivative identity distinguishes it from the truth. A route that had
    degraded to proving membership alone would certify it.

    The refusal must come from Lean: `formal is None or status != "VERIFIED"`
    is also true when the route declines and Lean is never reached.
    `assert_lean_refused` requires the artifact to exist, to quote the mutant's
    hash, and `lean` to have exited non-zero.
    """
    from fractions import Fraction

    from autoeif.ir import Add, Const, Expectation, Mul

    mutant = Mul((Const(Fraction(2)),
                  Add((Obs("Y"), Mul((Const(Fraction(-1)), Expectation(Obs("Y"))))))))
    r = run(_spec(RESTRICTED), artifact_dir=tmp_path, candidate_override=mutant)
    assert_lean_refused(r, restricted_formal_baseline, "wrong_scale")
