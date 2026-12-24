"""Partly refolded expressions use semantic definitions, not nuisance callbacks."""
import json
import subprocess
import sys
from fractions import Fraction as F

import pytest
from test_raw_pipeline import ate, conditional_square, finite_laws

import autoeif
from autoeif import pipeline
from autoeif.ir import Const, Mul, candidate_hash
from autoeif.numeric import eval_ir, law_scalars


@pytest.mark.parametrize("build", (ate, conditional_square))
def test_partial_public_path_matches_raw_and_replays(build, tmp_path, monkeypatch):
    spec, laws = build(), finite_laws()
    calls = []
    real_refold = autoeif._refold

    def traced(*args, **kwargs):
        calls.append(True)
        return real_refold(*args, **kwargs)

    monkeypatch.setattr(autoeif, "_refold", traced)
    result = pipeline.run(spec, partial_candidate=True, laws=laws,
                          skip_continuous=True, artifact_dir=tmp_path / "partial")
    assert calls, "exercise a genuinely refolded compiler result"
    assert result.numerical is not None and result.numerical.status == "PASS", result.to_dict()
    assert result.verdict == pipeline.Verdict.NUMERICALLY_VERIFIED_ONLY
    assert result.formal is None and "raw" in result.route_unsupported_reason
    assert result.to_dict()["candidate"]["symbolic_form"] == "partially_refolded"
    recovered, replay = pipeline.replay_raw_report(result.to_dict())
    assert recovered == spec
    assert candidate_hash(replay) == result.candidate_sha
    raw = pipeline.run(spec, refold=False, laws=laws, skip_formal=True,
                       skip_continuous=True, artifact_dir=tmp_path / "raw")
    assert raw.numerical.status == "PASS", raw.to_dict()
    for law in laws:
        params = law_scalars(spec, law)
        for point in law.support:
            obs = dict(zip(law.coords, point))
            assert eval_ir(replay, obs, law, params) == eval_ir(raw.candidate_node, obs, law, params)
    # A new interpreter has no derivation registry, nuisance callbacks or
    # compiler snapshot. Only the saved typed report and law enter this check.
    law = laws[1]
    saved = {"report": result.to_dict(), "coordinates": list(law.coords),
             "support": [[str(x) for x in point] for point in law.support],
             "probabilities": [str(p) for p in law.probs]}
    code = """import json, sys
from fractions import Fraction as F
from autoeif.pipeline import replay_raw_report
from autoeif.numeric import DiscreteLaw, eval_ir, law_scalars
saved = json.load(sys.stdin)
spec, node = replay_raw_report(saved['report'])
law = DiscreteLaw(tuple(saved['coordinates']),
    tuple(tuple(map(F, point)) for point in saved['support']),
    tuple(map(F, saved['probabilities'])))
params = law_scalars(spec, law)
print(json.dumps([str(eval_ir(node, dict(zip(law.coords, point)), law, params))
    for point in law.support]))
"""
    replayed = subprocess.run([sys.executable, "-c", code], input=json.dumps(saved),
                              text=True, capture_output=True, check=True, timeout=60)
    params = law_scalars(spec, law)
    assert json.loads(replayed.stdout) == [
        str(eval_ir(result.candidate_node, dict(zip(law.coords, point)), law, params))
        for point in law.support]
    bad = pipeline.run(spec, partial_candidate=True, laws=laws, skip_formal=True,
                       skip_continuous=True, artifact_dir=tmp_path / "mutation",
                       candidate_override=Mul((Const(F(-1)), result.candidate_node)))
    assert bad.numerical.status == "FAIL", bad.to_dict()
    assert bad.verdict == pipeline.Verdict.NUMERICAL_VERIFICATION_FAILED
    assert not bad.contract_binding["candidate_is_derived"]
    assert bad.derivative_sha == result.derivative_sha


def test_partial_option_does_not_silently_turn_refolding_on(tmp_path):
    with pytest.raises(ValueError, match="refold"):
        pipeline.run(ate(), partial_candidate=True, refold=False, artifact_dir=tmp_path)
