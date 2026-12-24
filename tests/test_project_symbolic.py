"""Symbolic projection: returning the efficient influence function, not a diagnosis.

`tangent_verify` can *detect* that a derived candidate lies outside a restricted
model's tangent space. Detecting is not enough — the user asked for the EIF, and
on a proper subspace the EIF is the projection. This module supplies that in
closed form for a finite-dimensional span, and the pipeline substitutes it.

The substitution is the delicate part, so these tests pin four things:

1. the closed form agrees with the independently computed numerical projection;
2. the projected candidate really is in `T`, and really does satisfy the von
   Mises identity along the model's own directions;
3. the substitution is never silent — what was derived is recorded, and a
   warning says the reported EIF is a projection;
4. where no closed form exists the candidate is kept and the gap is reported,
   rather than something inexact being substituted.
"""
from __future__ import annotations

from fractions import Fraction

from _gate_access import checked_candidate

from autoeif.ir import Obs, to_sympy
from autoeif.numeric import default_laws, eval_ir
from autoeif.pipeline import Verdict, run
from autoeif.project_symbolic import MAX_SPAN_DIM, project_symbolic
from autoeif.projection import project
from autoeif.spec import ProblemSpec

#: E[Y] on a model whose tangent space is span{Z − E[Z]}. The nonparametric
#: influence function Y − E[Y] is NOT in that span, so the efficient one is a
#: genuinely different object: (Cov(Y,Z)/Var(Z))·(Z − E[Z]).
SPAN_Z = {
    "estimand": {"kind": "mean", "of": "Y"},
    "model": {"kind": "score_span", "observation": ["Y", "Z"],
              "generator": {"of": "Z"}},
}
#: Here the estimand's own EIF already lies in the span, so nothing is projected.
SPAN_Y = {
    "estimand": {"kind": "mean", "of": "Y"},
    "model": {"kind": "score_span", "observation": ["Y", "Z"],
              "generator": {"of": "Y"}},
}


def _spec(d):
    s = ProblemSpec.from_dict(d)
    s.validate()
    return s


# ---------------------------------------------------------------------------
# The closed form is correct
# ---------------------------------------------------------------------------
def test_the_closed_form_matches_the_numerical_projection(tmp_path):
    """Two independent computations of Π_T φ must agree exactly."""
    spec = _spec(SPAN_Z)
    derived = run(spec, artifact_dir=tmp_path, skip_formal=True,
                  skip_continuous=True, project_onto_tangent=False)
    # The unprojected IF is not efficient for this model, so the output gate
    # withholds it (CANDIDATE_NOT_EFFICIENT_FOR_MODEL); the projection under test
    # is computed from the CHECKED candidate (tests/_gate_access.py).
    assert derived.candidate_withheld["reason_codes"] == ["TANGENT_NOT_IN_TANGENT"]
    phi_node = checked_candidate(derived)
    proj = project_symbolic(spec.model.tangent, phi_node)
    assert proj.ok, proj.reason

    for law in default_laws(spec):
        phi = [eval_ir(phi_node, dict(zip(law.coords, pt)), law)
               for pt in law.support]
        numerical = project(spec.model.tangent, law, phi)
        symbolic = [eval_ir(proj.node, dict(zip(law.coords, pt)), law)
                    for pt in law.support]
        assert numerical == symbolic, law.label


def test_the_projection_is_the_expected_regression_coefficient(tmp_path):
    """Π_T(Y − E[Y]) = (Cov(Y,Z)/Var(Z))·(Z − E[Z])."""
    spec = _spec(SPAN_Z)
    derived = run(spec, artifact_dir=tmp_path, skip_formal=True,
                  skip_continuous=True, project_onto_tangent=False)
    text = str(to_sympy(project_symbolic(spec.model.tangent,
                                         checked_candidate(derived)).node))
    assert "Z_star - Expectation(Z)" in text
    assert "Expectation((Y - Expectation(Y))*(Z - Expectation(Z)))" in text
    assert "Expectation((Z - Expectation(Z))**2)" in text


def test_the_projected_candidate_is_in_the_tangent_space(tmp_path):
    r = run(_spec(SPAN_Z), artifact_dir=tmp_path, skip_formal=True,
            skip_continuous=True)
    assert r.tangent.membership == "IN_TANGENT"
    assert Fraction(r.tangent.max_membership_residual) == 0


def test_the_projected_candidate_satisfies_the_von_mises_identity(tmp_path):
    r = run(_spec(SPAN_Z), artifact_dir=tmp_path, skip_formal=True,
            skip_continuous=True)
    assert r.numerical.status == "PASS", r.numerical.failures


def test_projection_is_idempotent(tmp_path):
    """Projecting an already-projected candidate must change nothing."""
    spec = _spec(SPAN_Z)
    r = run(spec, artifact_dir=tmp_path, skip_formal=True, skip_continuous=True)
    again = project_symbolic(spec.model.tangent, r.candidate_node)
    for law in default_laws(spec):
        once = [eval_ir(r.candidate_node, dict(zip(law.coords, pt)), law)
                for pt in law.support]
        twice = [eval_ir(again.node, dict(zip(law.coords, pt)), law)
                 for pt in law.support]
        assert once == twice, law.label


# ---------------------------------------------------------------------------
# The substitution is never silent
# ---------------------------------------------------------------------------
def test_the_substitution_records_what_was_derived(tmp_path):
    r = run(_spec(SPAN_Z), artifact_dir=tmp_path, skip_formal=True,
            skip_continuous=True)
    assert r.projected_from_ir, "the derived candidate must be recorded"
    assert r.projected_from_ir != r.candidate_ir
    assert r.projection is not None and r.projection.ok
    assert any("THE REPORTED EIF IS A PROJECTION" in w for w in r.warnings)
    assert r.to_dict()["projected_from_canonical_ir"] == r.projected_from_ir


def test_nothing_is_projected_when_the_candidate_is_already_in_T(tmp_path):
    r = run(_spec(SPAN_Y), artifact_dir=tmp_path, skip_formal=True,
            skip_continuous=True)
    assert r.projected_from_ir == ""
    assert r.projection is None
    assert r.tangent.membership == "IN_TANGENT"


def test_nothing_is_projected_on_a_full_tangent_space(tmp_path):
    r = run(_spec({"estimand": {"kind": "mean", "of": "Y"},
                   "model": {"kind": "nonparametric", "observation": ["Y"]}}),
            artifact_dir=tmp_path, skip_formal=True, skip_continuous=True)
    assert r.projected_from_ir == ""
    assert r.tangent.membership == "NOT_APPLICABLE"


def test_projection_can_be_turned_off(tmp_path):
    """Opting out must give back the diagnosis, not a silently different answer."""
    r = run(_spec(SPAN_Z), artifact_dir=tmp_path, skip_formal=True,
            skip_continuous=True, project_onto_tangent=False)
    assert r.verdict == Verdict.CANDIDATE_NOT_EFFICIENT_FOR_MODEL
    assert r.tangent.membership == "NOT_IN_TANGENT"
    assert r.projected_from_ir == ""


# ---------------------------------------------------------------------------
# Where no closed form exists, say so
# ---------------------------------------------------------------------------
def test_factorized_projection_uses_existing_conditional_ir(tmp_path):
    """Known propensity removes its score block without changing the target."""
    spec = _spec({
        "estimand": {"kind": "mean", "of": "Y"},
        "model": {"kind": "factorized", "observation": ["X", "A", "Y"],
                  "factors": [
                      {"of": "X", "given": [], "status": "unrestricted"},
                      {"of": "A", "given": ["X"], "status": "known"},
                      {"of": "Y", "given": ["X", "A"], "status": "unrestricted"}]},
    })
    r = run(spec, artifact_dir=tmp_path, skip_formal=True, skip_continuous=True)
    assert r.projection is not None and r.projection.ok
    assert "conditional" in r.projection.reason.lower()
    assert r.verdict == Verdict.NUMERICALLY_VERIFIED_ONLY
    assert r.tangent.membership == "IN_TANGENT"
    assert r.projected_from_ir
    assert r.projection.dropped_factors == ("A",)


def test_an_oversized_span_is_refused_rather_than_expanded():
    """Cramer's rule beyond a few dimensions stops being human-checkable."""
    class BigSpan:
        kind = "spanned"
        is_full = False
        generator_coords = tuple(f"V{i}" for i in range(MAX_SPAN_DIM + 1))

    proj = project_symbolic(BigSpan(), Obs("Y"))
    assert not proj.ok
    assert "dimension" in proj.reason


# ---------------------------------------------------------------------------
# A restricted model is probed only along its own tangent
# ---------------------------------------------------------------------------
def test_a_restricted_model_is_not_probed_along_point_mass_paths(tmp_path):
    """P_t = (1−t)P + t·δ has score δ/P − 1, which a restricted model does not
    contain. Testing along it asks about a path outside the model.
    """
    restricted = run(_spec(SPAN_Z), artifact_dir=tmp_path, skip_formal=True,
                     skip_continuous=True)
    assert restricted.numerical.paths == ("model_scores",)

    full = run(_spec({"estimand": {"kind": "mean", "of": "Y"},
                      "model": {"kind": "nonparametric", "observation": ["Y"]}}),
               artifact_dir=tmp_path, skip_formal=True, skip_continuous=True)
    assert "point_mass" in full.numerical.paths


def test_mutations_of_the_projected_candidate_are_still_refuted(tmp_path):
    """The projection must not have made the verifier permissive.

    The honest run is an asserted control rather than merely a source
    of `good`, and each mutation states which obligation it must break:
    `scale` and `sign` keep E_P[phi] = 0 exactly, so a FAIL coming from the
    centring check would mean the derivative identity is not being
    exercised on the PROJECTED candidate — which is the point of the test.
    """
    from _adversarial import (
        DERIVATIVE,
        MEAN_ZERO,
        assert_numerically_refuted,
    )

    from autoeif.ir import Add, Const, Mul

    spec = _spec(SPAN_Z)
    control = run(spec, artifact_dir=tmp_path, skip_formal=True,
                  skip_continuous=True)
    good = control.candidate_node
    for name, mutant, violates, verdict in [
        # `offset` also leaves the tangent space, but the branch of
        # `_adjudicate` that reports the softer
        # CANDIDATE_NOT_EFFICIENT_FOR_MODEL is guarded on the
        # numerical layer not having refuted the candidate, so this is an
        # ordinary refutation like the other two.
        ("offset", Add((good, Const(Fraction(1, 5)))), MEAN_ZERO,
         Verdict.NUMERICAL_VERIFICATION_FAILED),
        ("scale", Mul((Const(Fraction(4, 3)), good)), DERIVATIVE,
         Verdict.NUMERICAL_VERIFICATION_FAILED),
        ("sign", Mul((Const(Fraction(-1)), good)), DERIVATIVE,
         Verdict.NUMERICAL_VERIFICATION_FAILED),
    ]:
        r = run(spec, artifact_dir=tmp_path, skip_formal=True,
                skip_continuous=True, candidate_override=mutant)
        assert_numerically_refuted(r, control, name, violates, verdict=verdict)


def test_a_refuted_candidate_is_not_also_called_an_influence_function(tmp_path):
    """A refuted candidate must not get the softer 'not efficient' verdict.

    `CANDIDATE_NOT_EFFICIENT_FOR_MODEL` is a claim ABOUT a correct influence
    function: it says the derivative identity holds and only efficiency fails.
    Applying it to a candidate that is not even mean-zero states something the
    verifier has just disproved.
    """
    from autoeif.ir import Add, Const

    spec = _spec(SPAN_Z)
    good = run(spec, artifact_dir=tmp_path, skip_formal=True,
               skip_continuous=True).candidate_node
    r = run(spec, artifact_dir=tmp_path, skip_formal=True, skip_continuous=True,
            candidate_override=Add((good, Const(Fraction(1, 5)))))
    assert r.numerical.status == "FAIL"
    assert r.verdict == Verdict.NUMERICAL_VERIFICATION_FAILED, r.verdict
    assert not any("not the EFFICIENT influence function" in w for w in r.warnings)


# ---------------------------------------------------------------------------
# The record names the formula that was actually checked
# ---------------------------------------------------------------------------
def _sha(text):
    import hashlib

    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def test_the_binding_names_the_projected_formula_that_was_checked(tmp_path):
    """The binding is built after projection, so on SPAN_Z it records the hash of
    the projected (Cov(Y,Z)/Var(Z))·(Z − E[Z]) that the verifiers examined, not
    that of Y − E[Y] as the checked candidate."""
    r = run(_spec(SPAN_Z), artifact_dir=tmp_path, skip_formal=True,
            skip_continuous=True)
    unprojected = run(_spec(SPAN_Z), artifact_dir=tmp_path, skip_formal=True,
                      skip_continuous=True, project_onto_tangent=False)
    b = r.contract_binding
    assert r.projected_from_ir and r.projected_from_ir != r.candidate_ir
    # checked = the final candidate, in the canonical-IR hash space
    assert b["candidate_ir_sha256"] == r.candidate_sha == _sha(r.candidate_ir)
    # derived = the original Y − E[Y], identified independently
    assert b["derived_candidate_ir_sha256"] == _sha(r.projected_from_ir)
    assert b["derived_candidate_ir_sha256"] == unprojected.candidate_sha
    assert b["derived_candidate_ir_sha256"] != b["candidate_ir_sha256"]
    assert b["candidate_is_derived"] is False
    assert b["projected"] is True
    assert r.to_dict()["contract_binding"] == b


def test_no_projection_leaves_the_binding_on_the_derived_formula(tmp_path):
    for d in (SPAN_Y, {"estimand": {"kind": "mean", "of": "Y"},
                       "model": {"kind": "nonparametric", "observation": ["Y"]}}):
        r = run(_spec(d), artifact_dir=tmp_path, skip_formal=True,
                skip_continuous=True)
        b = r.contract_binding
        assert b["projected"] is False
        assert b["candidate_is_derived"] is True
        assert b["derived_candidate_ir_sha256"] == b["candidate_ir_sha256"] == r.candidate_sha


def test_an_override_is_still_recorded_as_not_derived(tmp_path):
    """Overrides skip projection; the binding must still name the override."""
    spec = _spec(SPAN_Z)
    base = run(spec, artifact_dir=tmp_path, skip_formal=True, skip_continuous=True,
               project_onto_tangent=False)
    mutant = Obs("Z")
    r = run(spec, artifact_dir=tmp_path, skip_formal=True, skip_continuous=True,
            candidate_override=mutant)
    b = r.contract_binding
    assert b["projected"] is False
    assert b["candidate_is_derived"] is False
    assert b["candidate_ir_sha256"] == r.candidate_sha
    assert b["derived_candidate_ir_sha256"] == base.candidate_sha
