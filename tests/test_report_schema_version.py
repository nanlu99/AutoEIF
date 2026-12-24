"""``derive-report`` JSON report: top-level ``report_schema_version``, always present."""
from __future__ import annotations

import json

from autoeif.pipeline import run
from autoeif.report import REPORT_SCHEMA_VERSION, to_json
from autoeif.spec import ProblemSpec

MEAN_SPEC = {
    "estimand": {"kind": "mean", "of": "Y"},
    "model": {"kind": "nonparametric", "observation": ["Y"]},
}


def test_current_report_schema_version():
    assert REPORT_SCHEMA_VERSION == 1


def _result(tmp_path):
    spec = ProblemSpec.from_dict(MEAN_SPEC)
    spec.validate()
    return run(spec, artifact_dir=tmp_path / "lean", skip_formal=True)


def test_report_json_always_carries_its_schema_version(tmp_path):
    result = _result(tmp_path)
    payload = json.loads(to_json(result))
    assert payload["report_schema_version"] == REPORT_SCHEMA_VERSION
    # Present even without a certificate, when there is no proof scope.
    assert payload["proof_scope"] is None
