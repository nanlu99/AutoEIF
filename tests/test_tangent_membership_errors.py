"""Membership must survive neither evaluator bugs nor a partial parameter check."""
from __future__ import annotations

from fractions import Fraction as F

import pytest
from _gate_access import checked_candidate

from autoeif import numeric as NUM
from autoeif import pipeline as PL
from autoeif import tangent_verify as TV
from autoeif.ir import Add, Const, Expectation, Mul, Nuisance, Obs, Pow, ScalarParam
from autoeif.spec import ProblemSpec


def _known_covariate_spec(*, incremental=False):
    estimand = ({"kind": "incremental_propensity_mean", "outcome": "Y",
                 "treatment": "A", "covariate": "X", "delta": "delta"}
                if incremental else {"kind": "mean", "of": "Y"})
    spec = ProblemSpec.from_dict({
        "estimand": estimand,
        "model": {
            "kind": "factorized", "observation": ["X", "A", "Y"],
            "factors": [{"of": "X", "given": [], "status": "known"},
                        {"of": "A", "given": ["X"], "status": "unrestricted"},
                        {"of": "Y", "given": ["X", "A"], "status": "unrestricted"}],
            "assumptions": ["Observations are i.i.d. draws from P."],
        },
    })
    spec.validate()
    return spec


@pytest.mark.parametrize("error_type", [KeyError, NUM.DefinitionMismatch])
@pytest.mark.parametrize("fail_first", [True, False], ids=["all-laws", "after-valid-law"])
def test_primary_psi_bug_is_membership_error(monkeypatch, error_type, fail_first):
    spec = _known_covariate_spec()
    laws = NUM.default_laws(spec)[:2]
    candidate = Const(F(0))
    control = TV.verify_tangent(spec, candidate, laws=laws)
    assert control.membership == "IN_TANGENT", control.to_dict()
    original = TV.psi_evaluator

    def broken_evaluator(problem):
        evaluate = original(problem)

        def evaluate_law(law):
            if fail_first or law is laws[1]:
                raise error_type("broken primary scalar source")
            return evaluate(law)

        return evaluate_law

    monkeypatch.setattr(TV, "psi_evaluator", broken_evaluator)
    result = TV.verify_tangent(spec, candidate, laws=laws)
    assert result.membership == "ERROR", result.to_dict()
    assert any(error_type.__name__ in warning for warning in result.warnings)


@pytest.mark.parametrize("error", [
    NUM.EstimandUndefined("outside the estimand domain"),
    NUM.ZeroMassCell(("X",), (F(0),)),
    NUM.DiscreteLayerInapplicable("no finite-law interpretation"),
])
@pytest.mark.parametrize("all_laws", [True, False], ids=["all-laws", "one-law"])
def test_primary_psi_domain_failure_is_an_explicit_skip(monkeypatch, error, all_laws):
    spec = _known_covariate_spec()
    laws = NUM.default_laws(spec)[:2]
    original = TV.psi_evaluator

    def outside_domain(problem):
        evaluate = original(problem)

        def evaluate_law(law):
            if all_laws or law is laws[0]:
                raise error
            return evaluate(law)

        return evaluate_law

    monkeypatch.setattr(TV, "psi_evaluator", outside_domain)
    result = TV.verify_tangent(spec, Const(F(0)), laws=laws)
    # membership on a subset of the laws is not proof, so skipping the
    # first law is NOT_CHECKED too (never IN_TANGENT).
    expected = "NOT_CHECKED"
    assert result.membership == expected, result.to_dict()
    assert any(type(error).__name__ in warning for warning in result.warnings)


def _restricted_incremental_candidate():
    """Differentiate the conditional target with P(X) held fixed.

    The Y and A score terms remain. The covariate centering term is absent
    because the model declares P(X) known. This formula is independent of the
    derivation output and of the projection implementation being checked.
    """
    x, a, y = Obs("X"), Obs("A"), Obs("Y")
    pi = Nuisance("pi", (x,))
    mu1, mu0 = Nuisance("mu1", (x,)), Nuisance("mu0", (x,))
    delta, one, neg = ScalarParam("delta"), Const(F(1)), Const(F(-1))
    denominator = Add((Mul((delta, pi)), one, Mul((neg, pi))))
    residual = Mul((
        Add((Mul((delta, a, Add((y, Mul((neg, mu1)))))),
             Mul((Add((one, Mul((neg, a)))), Add((y, Mul((neg, mu0)))))))),
        Pow(denominator, -1),
    ))
    propensity = Mul((delta, Add((mu1, Mul((neg, mu0)))),
                      Add((a, Mul((neg, pi)))), Pow(denominator, -2)))
    correct = Add((residual, propensity))
    # A nonzero direction excluded by the known P(X). It has zero inner
    # product with every allowed A/Y score, so representation cannot reject it.
    excluded = Add((x, Mul((neg, Expectation(x)))))
    mutant = Add((correct, Mul((Add((delta, Const(F(-1, 2)))), excluded))))
    return correct, mutant


def test_symbolic_family_checks_membership_beyond_first_value(tmp_path):
    spec = _known_covariate_spec(incremental=True)
    correct, mutant = _restricted_incremental_candidate()
    assert PL.DELTA_FAMILY[0] == F(1, 2)
    for value, expected in ((F(1, 2), "IN_TANGENT"), (F(2), "NOT_IN_TANGENT")):
        member_spec = PL._with_delta(spec, value)
        checked = TV.verify_tangent(
            member_spec, mutant, params={"delta": value},
            nuisances=PL._nuisance_impls(member_spec))
        assert checked.membership == expected, checked.to_dict()

    control = PL.run(spec, artifact_dir=tmp_path / "control", candidate_override=correct,
                     skip_formal=True, skip_continuous=True)
    assert control.numerical.status == "PASS", control.numerical.to_dict()
    assert control.tangent.membership == "IN_TANGENT", control.tangent.to_dict()
    assert control.verdict == PL.Verdict.NUMERICALLY_VERIFIED_ONLY

    result = PL.run(spec, artifact_dir=tmp_path / "mutant", candidate_override=mutant,
                    skip_formal=True, skip_continuous=True)
    # The mutant is not in T, so the output gate withholds it under its
    # refutation verdict; the CHECKED candidate is the override itself.
    assert checked_candidate(result) == mutant and not result.projected_from_ir
    assert result.candidate_node is None
    assert result.candidate_withheld["reason_codes"] == ["TANGENT_NOT_IN_TANGENT"]
    assert result.numerical.status == "PASS", result.numerical.to_dict()
    assert result.tangent.membership == "NOT_IN_TANGENT", result.tangent.to_dict()
    assert F(result.tangent.max_membership_residual) > 0
    assert result.verdict == PL.Verdict.CANDIDATE_NOT_EFFICIENT_FOR_MODEL


def test_projection_precheck_uses_the_whole_symbolic_family():
    spec = _known_covariate_spec(incremental=True)
    correct, mutant = _restricted_incremental_candidate()
    control = PL.PipelineResult(spec=spec, verdict=PL.Verdict.DERIVATION_FAILED)
    assert PL._project_if_needed(spec, correct, control, PL._nuisance_impls(spec)) == correct
    assert control.projection is None

    result = PL.PipelineResult(spec=spec, verdict=PL.Verdict.DERIVATION_FAILED)
    checked = PL._project_if_needed(spec, mutant, result, PL._nuisance_impls(spec))
    # With the projector supplied, the precheck must still discover the
    # later-value failure (the excluded term vanishes at the first delta),
    # then remove exactly that term across the whole family.
    assert checked != mutant
    assert result.projection is not None
    assert result.projection.ok
    assert result.projection.reason
    assert result.projected_from_ir
    for value in PL.DELTA_FAMILY:
        member_spec = PL._with_delta(spec, value)
        nuisances = PL._nuisance_impls(member_spec)
        params = {"delta": value}
        membership = TV.verify_tangent(member_spec, checked, params=params,
                                       nuisances=nuisances)
        assert membership.membership == "IN_TANGENT", membership.to_dict()
        for law in NUM.default_laws(member_spec)[:2]:
            for point in law.support:
                observation = dict(zip(law.coords, point))
                assert NUM.eval_ir(checked, observation, law, params=params,
                                   nuisances=nuisances) == NUM.eval_ir(
                    correct, observation, law, params=params, nuisances=nuisances)
