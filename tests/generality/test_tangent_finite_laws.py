"""Probability-law preconditions for exact L2 projection geometry."""
from fractions import Fraction as F

import pytest

from autoeif.numeric import DiscreteLaw
from autoeif.projection import inner, tangent_diagnostics
from autoeif.tangent_space import FullTangent


@pytest.mark.parametrize("coords,support,probs", [
    (("reading",), ((F(-4),), (F(2),), (F(7),)), (F(1, 7), F(2, 7), F(4, 7))),
    (("index", "value"), ((F(0), F(-2)), (F(1), F(3)), (F(2), F(4))),
     (F(0), F(2, 5), F(3, 5))),
])
def test_valid_nonuniform_and_zero_mass_laws_keep_exact_geometry(coords, support, probs):
    law = DiscreteLaw(coords, support, probs)
    tangent = FullTangent()
    f = [sum(x * x for x in pt) for pt in support]
    projected = tangent.project(law, f)
    assert inner(law, projected, [F(1)] * len(support)) == 0
    assert tangent.project(law, projected) == projected
    assert tangent_diagnostics(tangent, law).ok
    score = [F(pt[-1]) for pt in support]
    score = tangent.project(law, score)
    tilted = law.tilted(score, F(1, 100))
    assert tilted is not None and sum(tilted.probs) == 1
    assert all(p >= 0 for p in tilted.probs)


@pytest.mark.parametrize("coords,support,probs,reason", [
    (("u",), ((F(0),), (F(1),)), (F(-1), F(2)), "nonnegative"),
    (("u", "v"), ((F(0), F(1)), (F(2), F(3))), (F(3, 2), F(-1, 2)), "nonnegative"),
    (("u", "u"), ((F(0), F(1)),), (F(1),), "coordinates must be distinct"),
    (("u", "v"), ((F(0),),), (F(1),), "dimension"),
    (("u",), ((F(0), F(1)),), (F(1),), "dimension"),
    (("u",), ((F(0),), (F(0),)), (F(1, 3), F(2, 3)), "points must be distinct"),
    (("u", "v"), ((F(0), F(1)), (F(0), F(1))),
     (F(1, 2), F(1, 2)), "points must be distinct"),
])
def test_invalid_laws_are_refused_before_projection(coords, support, probs, reason):
    with pytest.raises(ValueError, match=reason):
        DiscreteLaw(coords, support, probs)


@pytest.mark.parametrize("scores", [[], [F(0)], [F(0), F(0), F(0)]])
def test_tilting_refuses_truncated_or_extended_score_vectors(scores):
    law = DiscreteLaw(("z",), ((F(0),), (F(1),)), (F(1, 2), F(1, 2)))
    with pytest.raises(ValueError, match="score vector length"):
        law.tilted(scores, F(1, 100))


@pytest.mark.parametrize("name,levels,probs", [
    ("amplitude", (F(0), F(2), F(7)), (F(1, 3), F(2, 3), F(0))),
    ("level", (F(-1), F(1), F(5)), (F(0), F(1, 4), F(3, 4))),
])
def test_falsification_is_invariant_to_candidate_values_on_null_rows(name, levels, probs):
    from autoeif.ir import Add, Const, Expectation, Mul, Obs
    from autoeif.numeric import verify_candidate
    from autoeif.spec import ProblemSpec

    law = DiscreteLaw((name,), tuple((x,) for x in levels), probs, "null-row")
    spec = ProblemSpec.from_dict({"estimand": {"kind": "mean", "of": name},
                                  "model": {"kind": "nonparametric",
                                            "observation": [name]}})
    spec.validate()
    y = Obs(name)
    good = Add((y, Mul((Const(F(-1)), Expectation(y)))))
    null = levels[probs.index(F(0))]
    factors = [Const(F(100))]
    for other in levels:
        if other != null:
            factors.extend((Add((y, Const(-other))), Const(1 / (null - other))))
    equivalent = Add((good, Mul(tuple(factors))))
    # A null-row change is zero in L2(P); all valid scores have the same action.
    assert verify_candidate(spec, good, laws=[law]).status == "PASS"
    result = verify_candidate(spec, equivalent, laws=[law])
    assert result.status == "PASS", result.to_dict()
    assert any("zero mass" in warning for warning in result.warnings)
    assert result.n_directions == 4  # two supported atoms plus two score probes
    # Changes on positive-mass rows remain falsifiable.
    wrong = verify_candidate(spec, Mul((Const(F(2)), equivalent)), laws=[law])
    assert wrong.status == "FAIL", wrong.to_dict()
