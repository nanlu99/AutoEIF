"""The model → tangent-space compiler.

A model's tangent space is *derived*, not only *represented* by a declared
label ("nonparametric") or a named score span. A statistician who writes

    p(y, a, x) = p(y | a, x) · p(a | x) · p(x)

and marks the middle factor **known** is describing a model whose tangent space
is strictly smaller than L²₀(P), and no amount of declaring "nonparametric"
captures that.

The compiler decides which score blocks survive the declared factor statuses.
The tests below are organised around the four ways it could be worthless:

1. it could compute something that is not a projection at all (the projection
   laws);
2. it could *describe* a smaller space while computing the same one (the
   exclusion tests -- the most important group here);
3. it could get the decomposition wrong (the telescoping identity, and
   agreement with the hand-built MAR machinery);
4. it could overstate what has been established (the status tests).
"""
from __future__ import annotations

from fractions import Fraction

import pytest

from autoeif.model_compiler import (
    TANGENT_STATUSES,
    Factor,
    ModelCompileError,
    compile_factorized,
)
from autoeif.numeric import DiscreteLaw, eval_ir, psi_evaluator
from autoeif.pipeline import Verdict, run
from autoeif.projection import (
    conditional_expectation,
    inner,
    project,
    tangent_diagnostics,
)
from autoeif.spec import ProblemSpec, SpecError
from autoeif.tangent_verify import verify_tangent

COORDS = ("X", "A", "Y")


def _law(coords, weights):
    total = sum(weights.values())
    return DiscreteLaw(
        coords=tuple(coords),
        support=tuple(tuple(Fraction(v) for v in pt) for pt in weights),
        probs=tuple(Fraction(w, total) for w in weights.values()),
        label="probe",
    )


def law_xay():
    """Genuine dependence in both links, so no block is accidentally trivial."""
    return _law(COORDS, {
        (0, 0, 0): 6, (0, 0, 1): 2, (0, 1, 0): 1, (0, 1, 1): 3,
        (1, 0, 0): 2, (1, 0, 1): 1, (1, 1, 0): 2, (1, 1, 1): 7,
    })


def factorized(statuses, generators=None, estimand=None, coords=COORDS):
    generators = generators or {}
    factors = []
    for i, c in enumerate(coords):
        f = {"of": c, "given": list(coords[:i]), "status": statuses[c]}
        if c in generators:
            f["generators"] = generators[c]
        factors.append(f)
    spec = ProblemSpec.from_dict({
        "estimand": estimand or {"kind": "mean", "of": "Y"},
        "model": {"kind": "factorized", "observation": list(coords),
                  "factors": factors},
    })
    spec.validate()
    return spec


ALL_FREE = {"X": "unrestricted", "A": "unrestricted", "Y": "unrestricted"}
KNOWN_A = {"X": "unrestricted", "A": "known", "Y": "unrestricted"}
KNOWN_X = {"X": "known", "A": "unrestricted", "Y": "unrestricted"}


# ===========================================================================
# Model 1 — full nonparametric
# ===========================================================================
def test_nonparametric_projection_is_centring():
    from autoeif.tangent_space import FullTangent

    law = law_xay()
    f = [pt[2] for pt in law.support]
    m = sum(p * v for p, v in zip(law.probs, f))
    assert project(FullTangent(), law, f) == [v - m for v in f]


# ===========================================================================
# Model 2 — factorized, every factor unrestricted
# ===========================================================================
def test_all_unrestricted_is_recognised_as_the_full_tangent_space():
    t = factorized(ALL_FREE).model.tangent
    assert t.is_full
    assert t.formal_entry_point() == "candidate_isEIF_of_full_tangent"
    assert t.status == "TANGENT_PROVED"
    assert t.obligations() == ()


def test_the_blocks_telescope_to_plain_centring():
    """Σ_j (E[f|U_j] − E[f|U_{j−1}]) = f − E[f].

    This is the identity that makes "every factor unrestricted" and
    "nonparametric" the same model. If the compiler's block boundaries were
    wrong, this is where it would show.
    """
    law = law_xay()
    t = factorized(ALL_FREE).model.tangent
    f = [pt[0] * pt[2] + pt[1] for pt in law.support]
    m = sum(p * v for p, v in zip(law.probs, f))
    assert project(t, law, f) == [v - m for v in f]


def test_the_score_blocks_are_the_expected_conditional_differences():
    """Π_{T_A} f = E[f|A,X] − E[f|X], as the decomposition says."""
    law = law_xay()
    t = factorized(ALL_FREE).model.tangent
    f = [pt[2] for pt in law.support]
    upper = conditional_expectation(law, f, ("X", "A"))
    lower = conditional_expectation(law, f, ("X",))
    assert t.block_projections["A"](law, list(f)) == [
        a - b for a, b in zip(upper, lower)
    ]


@pytest.mark.parametrize("statuses", [ALL_FREE, KNOWN_A, KNOWN_X])
def test_the_compiled_projection_obeys_the_projection_laws(statuses):
    """Idempotent, self-adjoint, mean-zero range, orthogonal blocks — exactly."""
    diag = tangent_diagnostics(factorized(statuses).model.tangent, law_xay())
    assert diag.ok, diag.failures


# ===========================================================================
# Model 3 — known propensity: the block must actually be removed
# ===========================================================================
def test_a_known_factor_drops_its_block():
    t = factorized(KNOWN_A).model.tangent
    assert not t.is_full
    assert "T_A" not in t.describe()
    assert t.formal_entry_point() == "candidate_isEIF_of_membership"
    assert set(t.block_projections) == {"X", "Y"}


def test_the_dropped_block_really_leaves_the_space():
    """The test that distinguishes a smaller space from a smaller description.

    A direction from the removed block must be *wholly* outside T, i.e. its
    residual must carry all of its norm. A compiler that merely renamed things
    would leave the residual at zero here.
    """
    law = law_xay()
    t = factorized(KNOWN_A).model.tangent
    excluded = t.excluded_directions(law)
    assert excluded, "a known factor must expose the directions it forbids"
    for name, s in excluded:
        res = [a - b for a, b in zip(s, project(t, law, s))]
        assert inner(law, s, s) > 0
        assert inner(law, res, res) == inner(law, s, s), name


def test_a_known_factor_strictly_shrinks_the_space():
    """Some function must be in the full tangent space and not in this one."""
    law = law_xay()
    full = factorized(ALL_FREE).model.tangent
    restricted = factorized(KNOWN_A).model.tangent
    f = [pt[1] for pt in law.support]              # depends on A
    in_full = project(full, law, f)
    in_restricted = project(restricted, law, f)
    assert in_full != in_restricted


def test_verification_reports_the_dropped_block_as_a_stated_assumption():
    t = factorized(KNOWN_A).model.tangent
    joined = " ".join(t.obligations())
    assert "known exactly" in joined
    assert "optimistic" in joined       # says what goes wrong if it is not


# ===========================================================================
# Model 4 — a parametric factor gives a finite span
# ===========================================================================
PARAM_A = {"A": [{"name": "aX", "monomial": {"A": 1, "X": 1}}]}


def test_a_parametric_factor_is_a_proper_subspace_of_its_block():
    law = law_xay()
    free = factorized(ALL_FREE).model.tangent
    para = factorized({"X": "unrestricted", "A": "parametric",
                       "Y": "unrestricted"}, generators=PARAM_A).model.tangent
    assert not para.is_full
    f = [pt[1] * pt[0] + pt[1] for pt in law.support]
    # The parametric block can only reach the span of its declared score.
    assert para.block_projections["A"](law, list(f)) != \
        free.block_projections["A"](law, list(f))


def test_a_parametric_block_is_contained_in_the_unrestricted_one():
    """Declaring a parametric family must never ENLARGE the tangent space."""
    law = law_xay()
    free = factorized(ALL_FREE).model.tangent
    para = factorized({"X": "unrestricted", "A": "parametric",
                       "Y": "unrestricted"}, generators=PARAM_A).model.tangent
    for k in range(len(law.support)):
        probe = [Fraction(0)] * len(law.support)
        probe[k] = Fraction(1)
        s = para.block_projections["A"](law, list(probe))
        # s lies in the nonparametric A-block, so projecting it there is a no-op
        assert free.block_projections["A"](law, list(s)) == s


def test_a_parametric_factor_must_name_its_generators():
    with pytest.raises(ModelCompileError, match="names no score generators"):
        compile_factorized(COORDS, [
            Factor("X", (), "unrestricted"),
            Factor("A", ("X",), "parametric"),
            Factor("Y", ("X", "A"), "unrestricted"),
        ])


def test_generators_are_refused_on_a_non_parametric_factor():
    with pytest.raises(ModelCompileError, match="meaningful only for"):
        compile_factorized(COORDS, [
            Factor("X", (), "unrestricted"),
            Factor("A", ("X",), "known",
                   generators=(("aX", (("A", 1),)),)),
            Factor("Y", ("X", "A"), "unrestricted"),
        ])


# ===========================================================================
# Model 5 — agreement with the existing MAR/AIPW machinery
# ===========================================================================
MAR_COORDS = ("Z", "R", "Y")
MAR_ESTIMAND = {"kind": "mar_mean", "outcome": "Y", "indicator": "R",
                "covariate": "Z"}


def mar_law():
    return _law(MAR_COORDS, {
        (0, 0, 0): 5, (0, 0, 1): 3, (0, 1, 0): 4, (0, 1, 1): 2,
        (1, 0, 0): 2, (1, 0, 1): 4, (1, 1, 0): 3, (1, 1, 1): 7,
    })


def _aipw_candidate(tmp_path):
    spec = ProblemSpec.from_dict({
        "estimand": MAR_ESTIMAND,
        "model": {"kind": "nonparametric", "observation": list(MAR_COORDS)},
    })
    spec.validate()
    r = run(spec, artifact_dir=tmp_path, skip_formal=True, skip_continuous=True)
    return spec, r.candidate_node


def _phi_values(spec, node, law):
    from autoeif.pipeline import _nuisance_impls

    params = {"psi_plug": psi_evaluator(spec)(law)}
    return [eval_ir(node, dict(zip(law.coords, pt)), law,
                    params=params, nuisances=_nuisance_impls(spec))
            for pt in law.support]


def test_aipw_lies_in_the_known_propensity_tangent_space(tmp_path):
    """Hahn (1998): knowing the propensity does not change the ATE bound.

    So the AIPW influence function should already lie inside the *smaller*
    tangent space, and the membership obligation is satisfied rather than
    assumed. The compiler was not told this; it is a consequence of the
    decomposition it computed.
    """
    spec, node = _aipw_candidate(tmp_path)
    law = mar_law()
    phi = _phi_values(spec, node, law)

    restricted = factorized(
        {"Z": "unrestricted", "R": "known", "Y": "unrestricted"},
        estimand=MAR_ESTIMAND, coords=MAR_COORDS,
    ).model.tangent
    assert not restricted.is_full
    res = [a - b for a, b in zip(phi, project(restricted, law, phi))]
    assert inner(law, res, res) == 0


def test_the_factorized_and_nonparametric_models_agree_when_nothing_is_known(tmp_path):
    """The compiler must reproduce the hand-declared model, not approximate it."""
    spec, node = _aipw_candidate(tmp_path)
    law = mar_law()
    phi = _phi_values(spec, node, law)

    free = factorized(
        {"Z": "unrestricted", "R": "unrestricted", "Y": "unrestricted"},
        estimand=MAR_ESTIMAND, coords=MAR_COORDS,
    ).model.tangent
    m = sum(p * v for p, v in zip(law.probs, phi))
    assert project(free, law, phi) == [v - m for v in phi]


# ===========================================================================
# The compiler refuses what it cannot do
# ===========================================================================
def test_conditional_independence_is_refused_not_guessed():
    """A strict subset in `given` declares a conditional independence.

    That is a different, smaller model whose tangent space is NOT the
    telescoping sum this compiler computes, so it is refused by name.
    """
    with pytest.raises(ModelCompileError, match="conditional independence"):
        compile_factorized(COORDS, [
            Factor("X", (), "unrestricted"),
            Factor("A", ("X",), "unrestricted"),
            Factor("Y", ("A",), "unrestricted"),      # omits X
        ])


def test_every_coordinate_must_be_factorised_exactly_once():
    with pytest.raises(ModelCompileError, match="exactly one factor"):
        compile_factorized(COORDS, [
            Factor("X", (), "unrestricted"),
            Factor("A", ("X",), "unrestricted"),
        ])


def test_a_fully_known_model_has_the_zero_tangent_space():
    """`compile_factorized` does not reject an all-known factorisation on the
    ground that "no estimand is pathwise differentiable in it".

    A singleton model `{P}` has no nonconstant submodel, hence no score, hence
    `T = {0}` — a perfectly well-defined tangent space. Pathwise
    differentiability on `{0}` is not FAILED, it is VACUOUS: every functional
    has the zero derivative there, and the efficient influence function is
    identically `0`, because `0` is the only element of `T`. (The pinned
    StatLean records the same degenerate behaviour in
    `Core.TangentAbstract.tangentSpace`.)

    So the case is supported, and what it buys is a refusal in the other
    direction — a nonzero candidate is refuted, which
    `tests/test_factorized_tangent_space.py` exercises.
    """
    t = compile_factorized(("X",), [Factor("X", (), "known")])
    assert t.is_zero
    assert not t.is_full
    assert "T = {0}" in t.describe()
    text = " ".join(t.obligations())
    assert "identically zero" in text.lower()
    assert "no estimand is pathwise differentiable" not in text


def test_unknown_factor_status_is_refused():
    with pytest.raises(SpecError, match="status must be one of"):
        ProblemSpec.from_dict({
            "estimand": {"kind": "mean", "of": "Y"},
            "model": {"kind": "factorized", "observation": ["Y"],
                      "factors": [{"of": "Y", "given": [],
                                   "status": "semiparametric"}]},
        })


def test_factors_are_refused_on_other_model_kinds():
    with pytest.raises(SpecError, match="only meaningful for kind"):
        ProblemSpec.from_dict({
            "estimand": {"kind": "mean", "of": "Y"},
            "model": {"kind": "nonparametric", "observation": ["Y"],
                      "factors": [{"of": "Y", "given": []}]},
        })


def test_no_projection_means_no_silent_fallback_to_centring():
    """Falling back would treat a restricted model as nonparametric."""
    class Bare:
        kind = "bare"

        def describe(self):
            return "unencoded"

    with pytest.raises(NotImplementedError, match="refusing to fall back"):
        project(Bare(), law_xay(), [Fraction(0)] * 8)


# ===========================================================================
# Status of the compiled tangent
# ===========================================================================
def test_a_restricted_tangent_is_not_claimed_to_be_proved():
    """The decomposition theorem is standard and NOT formalised here."""
    t = factorized(KNOWN_A).model.tangent
    assert t.status == "TANGENT_UNVERIFIED"
    assert t.status in TANGENT_STATUSES
    assert "NOT formalised" in TANGENT_STATUSES[t.status] or \
        "not formalised" in " ".join(t.obligations()).lower()


def test_only_the_full_space_reaches_proved():
    assert factorized(ALL_FREE).model.tangent.status == "TANGENT_PROVED"
    for statuses in (KNOWN_A, KNOWN_X):
        assert factorized(statuses).model.tangent.status != "TANGENT_PROVED"


# ===========================================================================
# Pipeline integration
# ===========================================================================
def test_pipeline_reports_the_compiled_tangent(tmp_path):
    r = run(factorized(ALL_FREE), artifact_dir=tmp_path, skip_formal=True,
            skip_continuous=True)
    assert r.tangent is not None
    assert r.tangent.projection_laws == "OK"
    assert r.tangent.status == "TANGENT_PROVED"
    assert r.to_dict()["tangent_verification"]["projection_laws"] == "OK"


def test_a_candidate_outside_the_tangent_space_gets_its_own_verdict(tmp_path):
    """E[Y] with p(A|X) known: the bound genuinely improves.

    `Y − E[Y]` still represents the derivative, so both numerical layers pass —
    it IS an influence function. It is not in T, so it is not the EFFICIENT
    one, and saying `NUMERICAL_VERIFICATION_FAILED` would wrongly imply the
    candidate is incorrect.
    """
    r = run(factorized(KNOWN_A), artifact_dir=tmp_path, skip_formal=True,
            skip_continuous=True, project_onto_tangent=False)
    assert r.numerical.status == "PASS"
    assert r.verdict == Verdict.CANDIDATE_NOT_EFFICIENT_FOR_MODEL
    assert r.tangent.membership == "NOT_IN_TANGENT"
    assert Fraction(r.tangent.max_membership_residual) > 0
    assert any("not the" in w.lower() and "efficient" in w.lower()
               for w in r.warnings)


def test_known_propensity_mean_returns_the_restricted_eif(tmp_path):
    """A known-propensity mean returns the restricted EIF and retains a rejected
    unprojected control."""
    from autoeif.ir import Add, Const, Mul, Obs, ScalarParam, serialize

    spec = factorized(KNOWN_A)
    result = run(spec, artifact_dir=tmp_path / "projected", skip_formal=True,
                 skip_continuous=True)
    assert result.verdict == Verdict.NUMERICALLY_VERIFIED_ONLY, result.warnings
    assert result.numerical.status == "PASS"
    assert result.tangent.membership == "IN_TANGENT"
    assert result.tangent.status == "TANGENT_UNVERIFIED"
    assert result.projection.ok and result.projected_from_ir
    assert result.contract_binding["projected"] is True
    assert result.candidate_sha != result.contract_binding["derived_candidate_ir_sha256"]

    law = law_xay()
    raw_y = [point[2] for point in law.support]
    mean = sum((p * y for p, y in zip(law.probs, raw_y)), Fraction(0))
    # Direct finite-cell conditional means, independent of the projector.
    def mean_given(point, indices):
        matches = [(p, pt[2]) for pt, p in zip(law.support, law.probs)
                   if all(pt[i] == point[i] for i in indices)]
        return sum((p * y for p, y in matches), Fraction(0)) / sum(p for p, _y in matches)

    want = [pt[2] - mean_given(pt, (0, 1)) + mean_given(pt, (0,)) - mean
            for pt in law.support]
    actual = [eval_ir(result.candidate_node, dict(zip(COORDS, pt)), law,
                      params={spec.estimand.parameter_name: mean}) for pt in law.support]
    assert actual == want
    assert actual != [y - mean for y in raw_y]

    unprojected = Add((Obs("Y"), Mul((Const(Fraction(-1)), ScalarParam("psi_plug")))))
    control = run(spec, artifact_dir=tmp_path / "unprojected", skip_formal=True,
                  skip_continuous=True, candidate_override=unprojected)
    assert control.verdict == Verdict.CANDIDATE_NOT_EFFICIENT_FOR_MODEL
    assert control.numerical.status == "PASS"
    assert control.tangent.membership == "NOT_IN_TANGENT"
    # The rejected control is retained by IDENTITY: the output gate withholds a
    # refuted candidate's formula, never its hash or its refutation.
    from autoeif.ir import candidate_hash
    assert control.candidate_sha == candidate_hash(unprojected)
    assert control.candidate_withheld["reason_codes"] == ["TANGENT_NOT_IN_TANGENT"]
    assert serialize(control._withheld_check_payload[0]) == serialize(unprojected)
    assert control.projection is None and not control.projected_from_ir


def test_membership_evaluated_on_no_law_never_reaches_numerically_verified_only(
        tmp_path, monkeypatch):
    """When Ψ(P) can be evaluated on NO reference law, membership is not skipped on
    every law and reported IN_TANGENT after zero checks (which would let a
    numerical pass reach NUMERICALLY_VERIFIED_ONLY on a restricted model). The
    check says NOT_CHECKED with the reason, and the pass is not adjudicated as one.
    The control is the same restricted model (a score span) with Ψ evaluable."""
    import autoeif.tangent_verify as tv
    from autoeif.numeric import DiscreteLayerInapplicable

    spec = ProblemSpec.from_dict({
        "estimand": {"kind": "mean", "of": "Y"},
        "model": {"kind": "score_span", "observation": ["Y"], "generator": {"of": "Y"}},
    })
    spec.validate()
    control = run(spec, artifact_dir=tmp_path / "control", skip_formal=True,
                  skip_continuous=True)
    assert control.tangent.membership == "IN_TANGENT", control.tangent.to_dict()
    assert control.verdict == Verdict.NUMERICALLY_VERIFIED_ONLY

    def undefined_on_every_law(spec):
        def evaluate(law):
            raise DiscreteLayerInapplicable("Ψ is undefined on a finite law (injected)")
        return evaluate
    monkeypatch.setattr(tv, "psi_evaluator", undefined_on_every_law)

    res = verify_tangent(spec, control.candidate_node)
    assert res.membership == "NOT_CHECKED", res.to_dict()
    assert any("not checked on any law" in w for w in res.warnings), res.warnings

    r = run(spec, artifact_dir=tmp_path / "unchecked", skip_formal=True,
            skip_continuous=True)
    assert r.numerical.status == "PASS"           # the derivative identity still holds
    assert r.tangent.membership == "NOT_CHECKED"
    assert r.verdict != Verdict.NUMERICALLY_VERIFIED_ONLY
    # Output gate: unestablished membership withholds the candidate under the
    # one incomplete-checks status.
    assert r.verdict == Verdict.REQUIRED_CHECKS_INCOMPLETE
    assert r.candidate_node is None and r.candidate_withheld["status"] == "WITHHELD"
    assert any("could not be checked on any law" in w for w in r.warnings), r.warnings


def test_membership_error_on_a_restricted_model_never_reaches_numerically_verified_only(
        tmp_path, monkeypatch):
    """Same class as the previous test: a membership check that ERRORS (the candidate
    could not be evaluated on a reference law) establishes nothing about efficiency
    either, so a numerical pass on a restricted model is not adjudicated as one."""
    import autoeif.tangent_verify as tv

    spec = ProblemSpec.from_dict({
        "estimand": {"kind": "mean", "of": "Y"},
        "model": {"kind": "score_span", "observation": ["Y"], "generator": {"of": "Y"}},
    })
    spec.validate()

    def fails(*args, **kwargs):
        raise ValueError("candidate not evaluable on this law (injected)")
    monkeypatch.setattr(tv, "eval_ir", fails)
    r = run(spec, artifact_dir=tmp_path, skip_formal=True, skip_continuous=True)
    assert r.tangent.membership == "ERROR", r.tangent.to_dict()
    assert r.verdict != Verdict.NUMERICALLY_VERIFIED_ONLY
    # Output gate: unestablished membership withholds the candidate under the
    # one incomplete-checks status.
    assert r.verdict == Verdict.REQUIRED_CHECKS_INCOMPLETE
    assert r.candidate_node is None and r.candidate_withheld["status"] == "WITHHELD"
    assert any("could not be evaluated" in w for w in r.warnings), r.warnings


def test_a_quantile_under_a_score_span_is_not_passed_on_zero_membership_checks(tmp_path):
    """Beyond the two typed kinds the spec refuses: the 1/3-quantile under
    T = span{Y − E[Y]}: its nonparametric influence function (τ − 1{Y ≤ q})/f(q)
    is not in T, but no finite law has a differentiable quantile, so membership
    must not be skipped on every law and reported IN_TANGENT (which would turn the
    continuous PASS into NUMERICALLY_VERIFIED_ONLY for a candidate that is not this
    model's EIF). End to end."""
    spec = ProblemSpec.from_dict({
        "estimand": {"kind": "estimating_equation", "parameter": "q", "bracket": [-2, 2],
                     "score": [{"indicators": [{"of": "Y", "op": "<=", "at": "parameter"}]},
                               {"coeff": "-1/3"}]},
        "model": {"kind": "score_span", "observation": ["Y"], "generator": {"of": "Y"}},
    })
    spec.validate()
    r = run(spec, artifact_dir=tmp_path, skip_formal=True)
    assert r.numerical.status == "UNSUPPORTED"     # no finite law: structural decline
    assert r.numerical_continuous.status == "PASS", r.numerical_continuous.to_dict()
    assert r.tangent.membership == "NOT_CHECKED", r.tangent.to_dict()
    assert r.verdict != Verdict.NUMERICALLY_VERIFIED_ONLY
    # Output gate: unestablished membership withholds the candidate under the
    # one incomplete-checks status.
    assert r.verdict == Verdict.REQUIRED_CHECKS_INCOMPLETE
    assert r.candidate_node is None and r.candidate_withheld["status"] == "WITHHELD"
    assert any("could not be checked on any law" in w for w in r.warnings), r.warnings


def test_verify_tangent_checks_excluded_directions(tmp_path):
    res = verify_tangent(factorized(KNOWN_A), laws=[law_xay()])
    assert res.excluded_directions_checked > 0
    assert res.ok, res.failures


def test_the_continuous_layer_declines_rather_than_inventing_directions(tmp_path):
    """Empty directions would look like 'nothing to test' and pass on no evidence.

    The accepted control is the same estimand on the nonparametric model, under
    the same call: it PASSes. So the decline is attributable to the compiled
    factorised tangent — whose directions are defined by an L²(P) projection the
    quadrature backend cannot form — and not to a continuous layer that has
    stopped working for this estimand altogether.
    """
    np_spec = ProblemSpec.from_dict({
        "estimand": {"kind": "mean", "of": "Y"},
        "model": {"kind": "nonparametric", "observation": list(COORDS)},
    })
    np_spec.validate()
    control = run(np_spec, artifact_dir=tmp_path / "control", skip_formal=True)
    assert control.numerical_continuous.status == "PASS", \
        control.numerical_continuous.to_dict()

    r = run(factorized(KNOWN_A), artifact_dir=tmp_path / "factorized",
            skip_formal=True)
    assert r.numerical_continuous.status == "UNSUPPORTED"
    assert "projection" in r.numerical_continuous.reason
