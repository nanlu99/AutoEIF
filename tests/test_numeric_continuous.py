"""The continuous numerical verifier.

The discrete verifier's point-mass path is a genuine submodel on a finite
discrete model. On a Lebesgue-dominated model it is not: `δ_{o*}` has no density
with respect to P. Running quadrature against point-mass contamination would
produce numbers that are not evidence about a continuous model, so this layer
uses model-valid density paths and tests the inner-product form of the von Mises
identity,

    d/dt Ψ(P_t)|₀ = ∫ φ·s dP.

The tests below are organised around the three ways this could be worthless:

1. it could accept wrong candidates (the mutation tests);
2. it could report PASS when the *integration* is what converged, not the
   identity (the quadrature-convergence tests);
3. it could perturb along directions a restricted model forbids, which would
   test a different statistical problem (the tangent tests).
"""
from __future__ import annotations

import re
from fractions import Fraction

import numpy as np
import pytest

from autoeif import nl, numeric_continuous
from autoeif.ir import Add, Const, Expectation, Mul, Obs, from_sympy
from autoeif.numeric_continuous import (
    CONTINUOUS_SUPPORTED_KINDS,
    ContinuousVerifierError,
    affine_path,
    build_law,
    continuous_score_directions,
    default_continuous_laws,
    exp_tilt_path,
    psi_evaluator_continuous,
    reference_box,
    verify_candidate_continuous,
)
from autoeif.pipeline import Verdict, run
from autoeif.spec import ProblemSpec


def _np_model(*coords):
    return {"kind": "nonparametric", "observation": list(coords)}


def _spec(estimand, model):
    s = ProblemSpec.from_dict({"estimand": estimand, "model": model})
    s.validate()
    return s


MEAN = ({"kind": "mean", "of": "Y"}, _np_model("Y"))
VARIANCE = ({"kind": "variance", "of": "Y"}, _np_model("Y"))
COVARIANCE = ({"kind": "covariance", "of": "Y", "other": "Z"}, _np_model("Y", "Z"))
RATIO = ({"kind": "ratio_of_means", "numerator": "Y", "denominator": "Z"},
         _np_model("Y", "Z"))
THIRD_CENTRAL = ({"kind": "polynomial_moment",
                  "terms": [{"coeff": 1, "moments": [{"Y": 3}]},
                            {"coeff": -3, "moments": [{"Y": 2}, {"Y": 1}]},
                            {"coeff": 2, "moments": [{"Y": 1}, {"Y": 1},
                                                     {"Y": 1}]}]},
                 _np_model("Y"))
RESTRICTED = ({"kind": "mean", "of": "Y"},
              {"kind": "score_span", "observation": ["Y", "Z"],
               "generator": {"of": "Y"}})

ALL_CASES = [
    ("mean", *MEAN), ("variance", *VARIANCE), ("covariance", *COVARIANCE),
    ("ratio", *RATIO), ("third_central", *THIRD_CENTRAL),
    ("restricted", *RESTRICTED),
]


def _candidate(estimand, model, tmp_path):
    r = run(_spec(estimand, model), artifact_dir=tmp_path, skip_formal=True,
            skip_continuous=True)
    return _spec(estimand, model), from_sympy(r.candidate_sympy)


# ---------------------------------------------------------------------------
# Quadrature and laws
# ---------------------------------------------------------------------------
def test_reference_laws_integrate_to_one():
    spec = _spec(*COVARIANCE)
    for law in default_continuous_laws(spec):
        assert abs(law.mass - 1.0) < 1e-12, (law.label, law.mass)


def test_quadrature_is_exact_on_polynomials():
    """Gauss–Legendre with n nodes is exact to degree 2n−1.

    If this ever stopped holding, every `max |…|` figure in the report would be
    quadrature error wearing the costume of a verification result.
    """
    spec = _spec(*MEAN)
    law = default_continuous_laws(spec)[0]        # uniform on [−1, 1]
    y = law.col("Y")
    assert abs(law.expect(y)) < 1e-14             # ∫ y/2 dy = 0
    assert abs(law.expect(y ** 2) - 1.0 / 3.0) < 1e-14
    assert abs(law.expect(y ** 4) - 1.0 / 5.0) < 1e-14


def test_ratio_gets_a_box_where_its_model_assumption_holds():
    """`ratio_of_means` assumes E[denominator] ≠ 0.

    On a box symmetric about zero every reference law has E[Z] = 0 exactly, so
    the estimand is undefined there — the law is outside the model, not a hard
    case inside it.
    """
    box = reference_box(_spec(*RATIO))
    zi = _spec(*RATIO).model.observation.index("Z")
    assert box[zi][0] > 0
    for law in default_continuous_laws(_spec(*RATIO)):
        assert abs(law.expect(law.col("Z"))) > 0.1, law.label


def test_reference_densities_stay_positive_on_a_shifted_box():
    """Reference densities must stay positive on a shifted box."""
    for law in default_continuous_laws(_spec(*RATIO)):
        assert np.all(law.weights > 0), law.label


# ---------------------------------------------------------------------------
# Paths must be genuine submodels
# ---------------------------------------------------------------------------
def test_affine_path_refuses_to_leave_the_simplex():
    """`1 + t·s` must stay positive or it is not a density."""
    law = default_continuous_laws(_spec(*MEAN))[0]
    s = law.col("Y") - law.expect(law.col("Y"))
    assert affine_path(law, s, 0.1) is not None
    assert affine_path(law, s, 50.0) is None        # 1 + 50·s goes negative


def test_exp_tilt_is_normalised_and_survives_larger_steps():
    law = default_continuous_laws(_spec(*MEAN))[0]
    s = law.col("Y") - law.expect(law.col("Y"))
    tilted = exp_tilt_path(law, s, 2.0)
    assert tilted is not None
    assert abs(tilted.mass - 1.0) < 1e-12


def test_exp_tilt_reports_overflow_rather_than_returning_garbage():
    law = default_continuous_laws(_spec(*MEAN))[0]
    s = law.col("Y") - law.expect(law.col("Y"))
    assert exp_tilt_path(law, s, 1e6) is None


# ---------------------------------------------------------------------------
# Score directions come from the MODEL
# ---------------------------------------------------------------------------
def test_scores_are_mean_zero_under_the_law():
    spec = _spec(*COVARIANCE)
    law = default_continuous_laws(spec)[0]
    for name, s in continuous_score_directions(spec, law):
        assert abs(law.expect(s)) < 1e-12, name


def test_restricted_model_is_probed_only_along_its_own_tangent():
    """A score outside T tests a different statistical problem.

    The restricted model here declares T = span{Y − E[Y]}. It must get exactly
    that one direction, not the rich family the nonparametric model gets.
    """
    restricted = _spec(*RESTRICTED)
    full = _spec({"kind": "mean", "of": "Y"}, _np_model("Y", "Z"))
    law_r = default_continuous_laws(restricted)[0]
    law_f = default_continuous_laws(full)[0]
    assert len(continuous_score_directions(restricted, law_r)) == 1
    assert len(continuous_score_directions(full, law_f)) > 1


# ---------------------------------------------------------------------------
# Ψ is built from the spec, independently
# ---------------------------------------------------------------------------
def test_continuous_psi_matches_closed_form_for_the_uniform_law():
    spec = _spec(*VARIANCE)
    law = default_continuous_laws(spec)[0]          # uniform on [−1, 1]
    assert abs(psi_evaluator_continuous(spec)(law) - 1.0 / 3.0) < 1e-12


@pytest.mark.parametrize("kind", sorted(nl.EXAMPLE_SPECS))
def test_the_evaluator_covers_exactly_the_kinds_it_declares(kind):
    """`CONTINUOUS_SUPPORTED_KINDS` must be the truth, in both directions.

    Naming a specific unsupported family (say `mar_mean`) would decay: the day
    `mar_mean` gains a continuous evaluator, a test written that way either goes red for a good change or,
    worse, quietly starts exercising the supported path.

    Driving it off the declared set instead means it keeps testing the same
    property — *the advertised coverage is the real coverage* — however the
    coverage moves, and it also catches the opposite drift: a kind declared
    supported whose evaluator is missing would be reported UNSUPPORTED at
    runtime while the capability table claimed otherwise.

    One worked spec per kind comes from `nl.EXAMPLE_SPECS`, which a separate
    test already pins to `SUPPORTED_ESTIMANDS`, so no kind can escape here by
    having no example.
    """
    spec = ProblemSpec.from_dict(nl.EXAMPLE_SPECS[kind])
    spec.validate()
    if kind in CONTINUOUS_SUPPORTED_KINDS:
        assert callable(psi_evaluator_continuous(spec))
    else:
        with pytest.raises(ContinuousVerifierError,
                           match=f"no continuous .* evaluator for estimand "
                                 f"kind '{re.escape(kind)}'"):
            psi_evaluator_continuous(spec)


def test_an_evaluator_that_declines_yields_UNSUPPORTED_not_PASS(monkeypatch):
    """A missing Ψ evaluator must short-circuit before touching the candidate.

    With no way to compute Ψ there is nothing to compare against, so PASS would
    be a claim the layer has not earned (zero checked directions is never a pass).

    The condition is **forced** rather than named: the spec is `mean`, which is
    fully supported and whose candidate the verifier evaluates perfectly well,
    and only the evaluator is made to decline. That is the mechanism every
    unsupported kind relies on, so it cannot decay as coverage grows — and the
    accepted control below is the identical call with the patch lifted.
    """
    spec = _spec(*MEAN)
    good = Add((Obs("Y"), Mul((Const(Fraction(-1)), Expectation(Obs("Y"))))))

    # Accepted control, identical configuration.
    assert verify_candidate_continuous(spec, good).status == "PASS"

    def _decline(_spec_arg):
        raise ContinuousVerifierError("forced: no continuous Ψ evaluator")

    monkeypatch.setattr(numeric_continuous, "psi_evaluator_continuous", _decline)
    res = verify_candidate_continuous(spec, good)
    assert res.status == "UNSUPPORTED"
    assert "forced: no continuous" in res.reason
    assert not res.ok
    assert res.n_directions == 0, (
        "the layer probed directions after declaring itself unable to compute Ψ"
    )


# ---------------------------------------------------------------------------
# It confirms correct candidates
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("label,estimand,model", ALL_CASES)
def test_correct_candidates_survive_continuous_falsification(
    label, estimand, model, tmp_path
):
    spec, node = _candidate(estimand, model, tmp_path)
    res = verify_candidate_continuous(spec, node)
    assert res.status == "PASS", (label, res.to_dict())
    assert res.n_directions > 0
    assert res.max_mean_zero_error < 1e-9
    assert res.exact_arithmetic is False        # never claim exactness here


# ---------------------------------------------------------------------------
# …and refutes wrong ones. This is the only test that matters.
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("label,estimand,model", ALL_CASES)
@pytest.mark.parametrize("mutation", ["offset", "scale", "sign"])
def test_wrong_candidates_are_refuted(label, estimand, model, mutation, tmp_path):
    spec, node = _candidate(estimand, model, tmp_path)
    mutant = {
        "offset": Add((node, Const(Fraction(1, 5)))),
        "scale": Mul((Const(Fraction(4, 3)), node)),
        "sign": Mul((Const(Fraction(-1)), node)),
    }[mutation]
    res = verify_candidate_continuous(spec, mutant)
    assert res.status == "FAIL", (label, mutation, res.to_dict())
    assert res.failures


def test_a_constant_offset_is_caught_by_the_mean_zero_check(tmp_path):
    """The two checks catch different errors; this pins which one fires."""
    spec, node = _candidate(*MEAN, tmp_path)
    res = verify_candidate_continuous(spec, Add((node, Const(Fraction(1, 5)))))
    assert res.status == "FAIL"
    assert any("E_P[φ]" in f for f in res.failures)


def test_a_scaling_error_is_caught_by_the_derivative_check(tmp_path):
    """Scaling preserves mean-zero, so only the von Mises identity can see it."""
    spec, node = _candidate(*MEAN, tmp_path)
    res = verify_candidate_continuous(spec, Mul((Const(Fraction(4, 3)), node)))
    assert res.status == "FAIL"
    assert any("dΨ/dt" in f for f in res.failures)
    assert res.max_mean_zero_error < 1e-9       # mean-zero still held


# ---------------------------------------------------------------------------
# Floating point
# ---------------------------------------------------------------------------
def test_it_refuses_to_pass_when_quadrature_has_not_converged(tmp_path):
    """PASS must mean the *identity* held, not that the integrator gave up.

    Forcing an absurdly coarse rule on a law it cannot resolve must produce
    UNSTABLE, never PASS — otherwise every reported error figure would be
    quadrature noise presented as verification.
    """
    spec, node = _candidate(*VARIANCE, tmp_path)
    res = verify_candidate_continuous(spec, node, nodes=3, refine_nodes=40,
                                      quad_tol=1e-18)
    assert res.status in ("UNSTABLE", "FAIL"), res.to_dict()
    assert res.status != "PASS"


def test_a_law_without_a_density_cannot_be_refined(tmp_path):
    """Quadrature convergence is established by rebuilding, not interpolating.

    A law that carries its density is rebuilt from it on a finer rule -- a
    genuinely independent quadrature. A law WITHOUT a density
    has no finer counterpart, so convergence cannot be shown and the verifier
    must decline rather than assume.
    """
    import dataclasses

    spec, node = _candidate(*MEAN, tmp_path)
    custom = build_law(("Y",), [(-1.0, 1.0)],
                       lambda pts: np.ones(pts.shape[0]) / 2.0,
                       nodes=16, label="hand-made")
    assert verify_candidate_continuous(spec, node, laws=[custom]).status == "PASS"
    bare = dataclasses.replace(custom, density=None, label="hand-made-no-density")
    res = verify_candidate_continuous(spec, node, laws=[bare])
    assert res.status == "NUMERICAL_ERROR"
    assert any("cannot refine" in f for f in res.failures)


def test_it_never_claims_exact_arithmetic(tmp_path):
    spec, node = _candidate(*MEAN, tmp_path)
    res = verify_candidate_continuous(spec, node)
    assert res.exact_arithmetic is False
    assert res.to_dict()["exact_arithmetic"] is False


# ---------------------------------------------------------------------------
# Integration with the pipeline
# ---------------------------------------------------------------------------
def test_pipeline_runs_both_numerical_layers(tmp_path):
    r = run(_spec(*COVARIANCE), artifact_dir=tmp_path, skip_formal=True)
    assert r.numerical.status == "PASS"
    assert r.numerical_continuous.status == "PASS"
    assert r.to_dict()["numerical_verification_continuous"]["status"] == "PASS"


def test_a_continuous_failure_fails_the_verdict(tmp_path):
    """The continuous layer is a real refutation attempt, not decoration."""
    spec = _spec(*MEAN)
    good = run(spec, artifact_dir=tmp_path, skip_formal=True,
               skip_continuous=True).candidate_sympy
    mutant = Mul((Const(Fraction(4, 3)), from_sympy(good)))
    r = run(spec, artifact_dir=tmp_path, skip_formal=True,
            candidate_override=mutant)
    assert r.verdict == Verdict.NUMERICAL_VERIFICATION_FAILED


def test_skip_continuous_leaves_the_field_empty(tmp_path):
    r = run(_spec(*MEAN), artifact_dir=tmp_path, skip_formal=True,
            skip_continuous=True)
    assert r.numerical_continuous is None


def test_an_unsupported_continuous_layer_is_reported_not_hidden(
        tmp_path, monkeypatch):
    """A declined continuous layer must be reported, not pass silently.

    Forced, not named: naming a family such as `mar_mean` would stop testing the
    reporting path the day that family gains a continuous evaluator. The spec here is `mean` — supported, and PASSing in
    the control below — and only the evaluator is made to decline.
    """
    control = run(_spec(*MEAN), artifact_dir=tmp_path / "ok", skip_formal=True)
    assert control.numerical_continuous.status == "PASS"
    assert not [w for w in control.warnings
                if "continuous numerical verification not attempted" in w]

    def _decline(_spec_arg):
        raise ContinuousVerifierError("forced: no continuous Ψ evaluator")

    monkeypatch.setattr(numeric_continuous, "psi_evaluator_continuous", _decline)
    r = run(_spec(*MEAN), artifact_dir=tmp_path / "declined", skip_formal=True)
    assert r.numerical_continuous.status == "UNSUPPORTED"
    assert "forced: no continuous" in r.numerical_continuous.reason
    assert any("continuous numerical verification not attempted" in w
               for w in r.warnings)
    # The discrete layer is independent and must be unaffected.
    assert r.numerical.status == "PASS"
