"""Large exact expressions must not crash while reporting a refutation."""
from fractions import Fraction

import pytest

from autoeif.ir import Const
from autoeif.numeric import DiscreteLaw, verify_candidate
from autoeif.spec import ProblemSpec


@pytest.mark.parametrize("depth", [0, 4], ids=["ordinary", "large-exact"])
def test_large_exact_contradiction_has_a_structured_result(depth):
    factor = {"op": "const", "value": 2}
    for _ in range(depth):
        factor = {"op": "pow", "base": factor, "power": 8}
    spec = ProblemSpec.from_dict({
        "estimand": {"kind": "expression", "program": {
            "version": 1, "definitions": {}, "body": {"op": "mul", "args": [factor,
                {"op": "expectation", "body": {"op": "coord", "name": "Y"},
                 "over": ["Y"], "law": "P"}]}}},
        "model": {"kind": "nonparametric", "observation": ["Y"]},
    })
    law = DiscreteLaw(("Y",), ((Fraction(0),), (Fraction(1),)), (Fraction(1, 2),) * 2)
    result = verify_candidate(spec, Const(Fraction(0)), laws=[law])
    assert result.status == "FAIL", result.to_dict()
    assert result.failures
    assert result.n_directions == 3
    if depth:
        assert any("clamped lower bound" in warning for warning in result.warnings)
