"""The written-out target averages over the declared covariate, whatever it is called.

``EstimandSpec.describe()`` is the reading a user confirms (``nl.echo``) and the
**Estimand** line of every report, so the outer average must name the coordinate the
specification declares, not a fixed letter. No network.
"""
from __future__ import annotations

import pytest

from autoeif.spec import ProblemSpec

KINDS = {
    "potential_outcome_mean": {"level": 1},
    "ate": {"levels": [1, 0]},
    "optimal_rule_value": {"levels": [1, 0]},
}


@pytest.mark.parametrize("kind", sorted(KINDS))
@pytest.mark.parametrize("covariate", ["W", "Z", "age"])
def test_the_outer_average_names_the_declared_covariate(kind, covariate):
    spec = ProblemSpec.from_dict({
        "estimand": {"kind": kind, "outcome": "Y", "treatment": "A", "covariate": covariate,
                     **KINDS[kind]},
        "model": {"kind": "nonparametric", "observation": [covariate, "A", "Y"]}})
    text = spec.estimand.describe()
    assert f"E_{covariate}[" in text
    if covariate != "Z":
        assert "E_Z[" not in text
