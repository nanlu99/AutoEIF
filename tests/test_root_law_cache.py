"""Root reference values must track the current contents of the supplied law."""
from fractions import Fraction

from autoeif.numeric import DiscreteLaw, psi_evaluator
from autoeif.spec import ProblemSpec


def root_spec():
    return ProblemSpec.from_dict({
        "estimand": {"kind": "expression", "program": {
            "version": 1, "definitions": {}, "body": {
                "op": "root", "parameter": "theta", "law": "P", "bracket": [-1, 5],
                "equation": {"op": "sub", "args": [
                    {"op": "expectation", "body": {"op": "coord", "name": "Y"},
                     "over": ["Y"], "law": "P"},
                    {"op": "parameter", "name": "theta"}]}}}},
        "model": {"kind": "nonparametric", "observation": ["Y"]}})


def test_root_reference_rechecks_mutable_law_contents():
    probabilities = [Fraction(1, 4), Fraction(3, 4)]
    law = DiscreteLaw(("Y",), ((Fraction(0),), (Fraction(4),)), probabilities)
    psi = psi_evaluator(root_spec())
    assert psi(law) == 3
    probabilities[:] = [Fraction(3, 4), Fraction(1, 4)]
    assert psi(law) == 1


def test_distinct_immutable_laws_remain_independent():
    psi = psi_evaluator(root_spec())
    for p, expected in [(Fraction(1, 4), 3), (Fraction(3, 4), 1)]:
        law = DiscreteLaw(("Y",), ((Fraction(0),), (Fraction(4),)), (p, 1 - p))
        assert psi(law) == expected
