"""Existing projected-span hRepr is the original representer, before projection."""
from fractions import Fraction as F
from itertools import product

import pytest

from autoeif.formal.request_contract import request_contract
from autoeif.formal.retained_template_bridge import bind_retained_derivative
from autoeif.formal.routes import ProjectedSpannedTangent
from autoeif.ir import Const, Mul, candidate_hash
from autoeif.numeric import DiscreteLaw
from autoeif.pipeline import run
from autoeif.spec import ProblemSpec


@pytest.mark.parametrize("response,generators,observation", [
    ("Response", ["Driver"], ["Noise", "Response", "Driver"]),
    ("Metric", ["Left", "Right"], ["Left", "Metric", "Hidden", "Right"]),
])
def test_projected_span_binds_actual_unprojected_retained_ir(response, generators, observation, tmp_path):
    spec = ProblemSpec.from_dict({"estimand": {"kind": "mean", "of": response},
        "model": {"kind": "score_span", "observation": observation,
                  "generator": {"of": generators[0] if len(generators) == 1 else generators}}})
    spec.validate()
    values = {key: (F(0), F(1)) for key in observation}
    values[response] = (F(-1), F(2))
    support = tuple(product(*(values[key] for key in observation)))
    weights = []
    for point in support:
        item = dict(zip(observation, point))
        gen = sum((j + 1) * item[key] for j, key in enumerate(generators))
        noise = sum(item[key] for key in observation if key not in generators and key != response)
        weights.append(1 + (item[response] + 1) * (1 + gen) + noise)
    law = DiscreteLaw(tuple(observation), support, tuple(w / sum(weights) for w in weights), "span")
    assert all(probability > 0 for probability in law.probs)
    result = run(spec, laws=[law], artifact_dir=tmp_path, skip_formal=True, skip_continuous=True)
    assert result.numerical.status == "PASS", result.to_dict()
    assert result.candidate_node is not None and result.derivative_node is not None
    assert result.candidate_sha != result.derivative_sha
    route = ProjectedSpannedTangent()
    actual = bind_retained_derivative(spec, route, result.derivative_node, candidate=result.candidate_node)
    assert actual.bound and actual.status == "EQUAL_MOD_CONSTANT", actual.to_dict()
    assert actual.template == "autoeif.formal.routes:representer_for"
    assert actual.derivative_sha == candidate_hash(result.derivative_node)
    assert actual.to_dict()["trusted_symbolic_step"] and not actual.lean_proved
    for wrong in [Mul((Const(F(-2)), result.derivative_node)), result.candidate_node]:
        refused = bind_retained_derivative(spec, route, wrong, candidate=result.candidate_node)
        assert refused.status == "REFUSED" and not refused.bound, refused.to_dict()
    contract = request_contract(spec, route, result.candidate_node, result.derivative_node)
    assert contract is not None and not contract.artifact_error(route.generate(spec, result.candidate_node))
