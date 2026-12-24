"""Nonvacuity and exact-law controls for the new request-contract examples."""
from fractions import Fraction as F

import pytest
from test_registered_request_contract import _request

from autoeif.ir import candidate_hash
from autoeif.numeric import DiscreteLaw
from autoeif.pipeline import run


@pytest.mark.parametrize("name", ["smooth", "projected_span", "projected_span_linear"])
def test_new_examples_have_satisfiable_regular_conditions(name, tmp_path):
    spec, _, candidate, _ = _request(name)
    if name == "smooth":
        law = DiscreteLaw(("Q", "V"), ((F(1), F(-2)), (F(2), F(0)),
                                        (F(4), F(1)), (F(3), F(3))),
                          (F(1, 10), F(1, 5), F(3, 10), F(2, 5)))
        # E[Q]=29/10 is the negative score slope, so the nonzero condition is
        # satisfiable and the root is exactly 4 inside the declared bracket.
        mean_q = sum(p * row[0] for row, p in zip(law.support, law.probs))
        mean_v2 = sum(p * row[1]**2 for row, p in zip(law.support, law.probs))
        assert mean_q == F(29, 10)
        assert (2 * mean_v2 + 3) / mean_q == 4
    else:
        law = DiscreteLaw(("C", "U", "B"),
                          tuple(tuple(F(x) for x in row) for row in
                                ((-1, -2, 0), (0, 1, 1), (2, 3, -1), (3, -1, 2), (1, 2, 4))),
                          tuple(F(j, 15) for j in range(1, 6)))
        mean_b = sum(p * row[2] for row, p in zip(law.support, law.probs))
        mean_c = sum(p * row[0] for row, p in zip(law.support, law.probs))
        var_b = sum(p * (row[2] - mean_b)**2 for row, p in zip(law.support, law.probs))
        var_c = sum(p * (row[0] - mean_c)**2 for row, p in zip(law.support, law.probs))
        cov = sum(p * (row[2] - mean_b) * (row[0] - mean_c)
                  for row, p in zip(law.support, law.probs))
        assert var_b * var_c - cov**2 > 0
    result = run(spec, laws=[law], artifact_dir=tmp_path / name,
                 skip_formal=True, skip_continuous=True)
    assert result.numerical.status == "PASS", result.to_dict()
    assert candidate_hash(result.candidate_node) == candidate_hash(candidate)
