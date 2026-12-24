"""Invalid frozen declarations must remain the first optional-task refusal."""
from dataclasses import replace

import pytest
from test_registered_request_contract import _generate, _request

from autoeif import pipeline
from autoeif.formal.proof_proposals import ProofTask


@pytest.mark.parametrize("field", ["candidate_binding", "statement_names"])
@pytest.mark.parametrize("optional", [{"prepare_proof_task": True}, {"proof_proposal": {}}])
def test_optional_task_does_not_observe_invalid_request_contract(field, optional, monkeypatch, tmp_path):
    spec, route, candidate, derivative = _request("smooth")
    artifact = replace(_generate(spec, route, candidate, derivative), **{field: None})
    monkeypatch.setattr(type(route), "generate", lambda *args, **kwargs: artifact)

    def forbidden(*args, **kwargs):
        raise AssertionError("a refused request reached the proof task or kernel")

    monkeypatch.setattr(ProofTask, "from_artifact", forbidden)
    monkeypatch.setattr(pipeline, "check_artifact", forbidden)
    checked = pipeline.run(spec, artifact_dir=tmp_path, skip_continuous=True, **optional)
    assert checked.formal.status == "REJECTED", checked.to_dict()
    assert "request contract" in checked.formal.reason
    assert ("equations" if field == "candidate_binding" else "statement names") in checked.formal.reason
    assert checked.proof_task is None
    assert checked.proof_proposal == {}
    assert not checked.proof_scope.certified_eif_relative_to_compiled_derivative
