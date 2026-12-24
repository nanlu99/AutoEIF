"""Membership and projection depend only on the L2(P) equivalence class."""
from fractions import Fraction as F

import pytest

from autoeif.ir import Add, CondExp, Const, Mul, Obs
from autoeif.model_compiler import Factor, compile_factorized
from autoeif.numeric import DiscreteLaw, verify_candidate
from autoeif.projection import inner, tangent_diagnostics
from autoeif.spec import ProblemSpec
from autoeif.tangent_verify import verify_tangent


def _spec(names):
    parent, response = names
    spec = ProblemSpec.from_dict({
        "estimand": {"kind": "mean", "of": response},
        "model": {"kind": "factorized", "observation": list(names), "factors": [
            {"of": parent, "given": [], "status": "known"},
            {"of": response, "given": [parent], "status": "unrestricted"}]}})
    spec.validate()
    return spec


@pytest.mark.parametrize("names,levels,weights", [
    (("site", "reading"), (F(-2), F(3), F(9)), (F(1, 4), F(3, 4))),
    (("batch", "signal"), (F(1), F(7), F(-4)), (F(2, 5), F(3, 5))),
])
def test_null_parent_cell_preserves_membership_and_falsification(names, levels, weights):
    parent, response = names
    spec = _spec(names)
    support = ((F(0), levels[0]), (F(0), levels[1]))
    dense = DiscreteLaw(names, support, weights, "positive-only")
    sparse = DiscreteLaw(names, support + ((F(1), levels[2]),), weights + (F(0),),
                         "same-law-null-parent")
    candidate = Add((Obs(response), Mul((Const(F(-1)), CondExp(Obs(response), (parent,))))))
    for law in (dense, sparse):
        result = verify_tangent(spec, candidate=candidate, laws=[law])
        assert result.membership == "IN_TANGENT", result.to_dict()
        assert result.projection_laws == "OK", result.to_dict()
        assert verify_candidate(spec, candidate, laws=[law]).status == "PASS"
        doubled = Mul((Const(F(2)), candidate))
        assert verify_candidate(spec, doubled, laws=[law]).status == "FAIL"
        # A doubled gradient can remain in T; a wrong tangent component cannot.
        wrong_component = Add((candidate, Const(F(1))))
        rejected = verify_tangent(spec, candidate=wrong_component, laws=[law])
        assert rejected.membership == "NOT_IN_TANGENT", rejected.to_dict()


@pytest.mark.parametrize("null_parent", [False, True])
def test_candidate_evaluation_errors_at_positive_mass_are_preserved(monkeypatch, null_parent):
    import autoeif.tangent_verify as module

    names = ("site", "reading")
    support = ((F(0), F(-2)), (F(0), F(3)))
    probs = (F(1, 4), F(3, 4))
    if null_parent:
        support += ((F(1), F(9)),)
        probs += (F(0),)
    law = DiscreteLaw(names, support, probs)
    seen = []

    def broken(candidate, observation, *args, **kwargs):
        seen.append(observation)
        raise ValueError("positive-mass evaluation control")

    monkeypatch.setattr(module, "eval_ir", broken)
    result = verify_tangent(_spec(names), candidate=Obs(names[1]), laws=[law])
    assert result.membership == "ERROR"
    assert seen == [dict(zip(names, support[0]))]
    assert any("positive-mass evaluation control" in w for w in result.warnings)


@pytest.mark.parametrize("width,null_count", [(16, 1), (15, 3)])
def test_large_support_geometry_uses_weighted_residual(width, null_count, monkeypatch):
    names = ("stratum", "measurement")
    tangent = compile_factorized(names, (Factor(names[0], (), "known"),
        Factor(names[1], (names[0],), "unrestricted")))
    support = tuple((F(parent), F(value)) for parent in range(2) for value in range(width))
    masses = (F(1, len(support)),) * len(support)
    dense = DiscreteLaw(names, support, masses, "positive-support")
    sparse = DiscreteLaw(names,
        support + tuple((F(0), F(width + j)) for j in range(null_count)),
        masses + (F(0),) * null_count, "same-law-null-rows")
    assert tangent_diagnostics(tangent, dense).ok
    geometry = tangent_diagnostics(tangent, sparse)
    assert not geometry.failures, geometry.to_dict()
    assert not geometry.checked and not geometry.ok
    result = verify_tangent(_spec(names), laws=[sparse])
    assert result.projection_laws == "NOT_CHECKED", result.to_dict()
    # Actual representatives differ, but the exact weighted residual is zero.
    indicator = [F(int(j == 0)) for j in range(len(sparse.support))]
    once = tangent.project(sparse, indicator)
    twice = tangent.project(sparse, once)
    assert twice != once
    residual = [a - b for a, b in zip(twice, once)]
    assert inner(sparse, residual, residual) == 0

    class PositiveMassMutation:
        def project(self, law, values):
            return [2 * x for x in tangent.project(law, values)]

    mutant = tangent_diagnostics(PositiveMassMutation(), sparse)
    assert not mutant.checked
    assert not mutant.idempotent and mutant.failures, mutant.to_dict()
    monkey_tangent = _spec(names)
    # The consumer must propagate a real violation despite incomplete geometry.
    original_project = type(tangent).project

    def wrong_project(self, law, values):
        return [2 * x for x in original_project(self, law, values)]

    monkeypatch.setattr(type(tangent), "project", wrong_project)
    result = verify_tangent(monkey_tangent, laws=[sparse])
    assert result.projection_laws == "VIOLATED", result.to_dict()
