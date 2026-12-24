"""An ESTABLISHED result passes through the output gate unchanged.

The fixture ``tests/fixtures/output_gate_established_base.json`` is the
``PipelineResult.to_dict()`` of each case below, recorded from a run of the
engine without the output gate, and canonicalised as
``json.loads(json.dumps(record, sort_keys=True, default=str))``. The gate may
withhold, redact and add fields only on runs it does not establish; on these
passing runs every public field -- candidate, hash, replay, contract binding,
warnings -- must be exactly as recorded.
"""
from __future__ import annotations

import json
from fractions import Fraction as F
from itertools import product
from pathlib import Path

import pytest

from autoeif import pipeline
from autoeif.numeric import DiscreteLaw
from autoeif.spec import ProblemSpec

FIXTURE = Path(__file__).parent / "fixtures" / "output_gate_established_base.json"


def _cases():
    mean = {"estimand": {"kind": "expression", "program": {"version": 1, "definitions": {}, "body": {
        "op": "expectation", "over": ["Y"], "law": "P", "body": {"op": "coord", "name": "Y"}}}},
        "model": {"kind": "nonparametric", "observation": ["Y"]}}
    yield "mean_nonparametric", mean, None, {}
    ylaw = DiscreteLaw(("Y",), ((F(0),), (F(1),), (F(3),)), (F(1, 4), F(1, 4), F(1, 2)), "y-law")
    discrete = {**mean, "model": {**mean["model"],
                                  "structured_assumptions": [{"kind": "discrete", "of": "Y"}]}}
    yield "mean_discrete_raw", discrete, [ylaw], {"refold": False}
    prog = {"version": 1, "definitions": {}, "body": {"op": "expectation", "law": "P", "over": ["W", "A"],
            "body": {"op": "mul", "args": [{"op": "coord", "name": "A"}, {"op": "coord", "name": "W"}]}}}
    model = {"kind": "factorized", "observation": ["W", "A"], "conditional_independence": "declared",
             "factors": [{"of": "W", "given": [], "status": "unrestricted"},
                         {"of": "A", "given": [], "status": "unrestricted"}]}
    w, a = (F(-1), F(0), F(2)), (F(0), F(1), F(3))
    pw, pa = (F(1, 6), F(1, 3), F(1, 2)), (F(2, 5), F(1, 5), F(2, 5))
    law = DiscreteLaw(("W", "A"), tuple(product(w, a)),
                      tuple(pw[i] * pa[j] for i in range(3) for j in range(3)), "prod-0")
    yield "product_model_projected", {"estimand": {"kind": "expression", "program": prog},
                                      "model": model}, [law], {}
    yield "score_span_mean", {"estimand": {"kind": "mean", "of": "Y"},
                              "model": {"kind": "score_span", "observation": ["Y"],
                                        "generator": {"of": "Y"}}}, None, {}


CASES = {name: (source, laws, options) for name, source, laws, options in _cases()}


@pytest.mark.parametrize("name", sorted(json.loads(FIXTURE.read_text())))
def test_established_result_is_byte_identical_to_the_pre_gate_engine(name, tmp_path):
    expected = json.loads(FIXTURE.read_text())[name]
    source, laws, options = CASES[name]
    spec = ProblemSpec.from_dict(source)
    spec.validate()
    result = pipeline.run(spec, laws=laws, artifact_dir=tmp_path, skip_formal=True,
                          skip_continuous=True, **options)
    assert result.verdict == pipeline.Verdict.NUMERICALLY_VERIFIED_ONLY
    assert result.eif_established is True and not result.candidate_withheld
    actual = json.loads(json.dumps(result.to_dict(), sort_keys=True, default=str))
    assert actual == expected
