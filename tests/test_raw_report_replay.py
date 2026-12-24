"""A saved raw root report must replay without its originating process."""

import copy
import hashlib
import json
import subprocess
import sys
from fractions import Fraction as F

import pytest

from autoeif import pipeline
from autoeif.ir import candidate_hash
from autoeif.numeric import DiscreteLaw, eval_ir, law_scalars, psi_evaluator
from autoeif.spec import ProblemSpec


def _coord(name):
    return {"op": "coord", "name": name}


def _expectation(body, over, law="P"):
    return {"op": "expectation", "body": body, "over": over, "law": law}


def _source_spec():
    mean = _expectation(_coord("Y"), ["Y"])
    root = {"op": "root", "parameter": "theta", "law": "P", "bracket": [0, 4],
            "equation": {"op": "sub", "args": [
                {"op": "pow", "base": {"op": "parameter", "name": "theta"}, "power": 2},
                mean]}}
    # Q is fixed when P changes. Its complete declaration belongs to the input
    # record even when a later report consumer has no access to the original spec.
    program = {"version": 1, "definitions": {"selected_root": root},
               "laws": {"Q": {"kind": "fixed_finite", "coordinates": ["Y"],
                              "support": [[0], [3]], "weights": ["1/2", "1/2"]}},
               "body": {"op": "add", "args": [
                   {"op": "ref", "name": "selected_root"},
                   _expectation(_coord("Y"), ["Y"], "Q")]}}
    return ProblemSpec.from_dict({
        "estimand": {"kind": "expression", "program": program},
        "model": {"kind": "nonparametric", "observation": ["X", "A", "Y"],
                  "structured_assumptions": [{"kind": "iid"}, *[
                      {"kind": "discrete", "of": name} for name in ("X", "A", "Y")]]},
    })


def _laws():
    support = ((F(0), F(0), F(0)), (F(1), F(1), F(3)))
    return (DiscreteLaw(("X", "A", "Y"), support, (F(3, 4), F(1, 4))),
            DiscreteLaw(("X", "A", "Y"), support, (F(1, 4), F(3, 4))))


def _source_digest(source):
    encoded = json.dumps(source, sort_keys=True, separators=(",", ":"),
                         ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@pytest.fixture(scope="module")
def saved_result(tmp_path_factory):
    result = pipeline.run(_source_spec(), refold=False, laws=_laws(),
                          skip_formal=True, skip_continuous=True,
                          artifact_dir=tmp_path_factory.mktemp("raw-root-replay"))
    assert result.verdict == pipeline.Verdict.NUMERICALLY_VERIFIED_ONLY, result.to_dict()
    assert result.numerical is not None and result.numerical.status == "PASS"
    return result


@pytest.fixture
def saved_report(saved_result):
    return saved_result.to_dict()


def test_saved_report_replays_root_under_each_new_law(saved_report, saved_result):
    report = saved_report
    assert report["source_spec"]["estimand"]["program"]["definitions"]["selected_root"]["bracket"] == ["0", "4"]
    assert report["source_spec"]["estimand"]["program"]["laws"]["Q"]["kind"] == "fixed_finite"
    spec, node = pipeline.replay_raw_report(report)
    assert candidate_hash(node) == report["candidate"]["sha256"]
    targets = []
    root_scalars = []
    for law_index, law in enumerate(_laws()):
        target = psi_evaluator(spec)(law)
        scalars = law_scalars(spec, law, target)
        targets.append(target)
        root_scalars.append(scalars["theta"])
        for row in law.support:
            observation = dict(zip(law.coords, row))
            replayed = eval_ir(node, observation, law, scalars)
            assert replayed == eval_ir(saved_result.candidate_node, observation,
                                       law, scalars)
            if law_index == 1:
                assert replayed == (observation["Y"] - F(9, 4)) / 3
    assert targets[0] != targets[1]
    assert root_scalars[0] != root_scalars[1]


def test_saved_report_replays_in_fresh_interpreter(saved_report):
    code = """import json, sys
from autoeif.pipeline import replay_raw_report
from autoeif.numeric import DiscreteLaw, eval_ir, law_scalars, psi_evaluator
from fractions import Fraction as F
spec, node = replay_raw_report(json.load(sys.stdin))
law = DiscreteLaw(('X', 'A', 'Y'), ((F(0), F(0), F(0)), (F(1), F(1), F(3))),
                  (F(1, 4), F(3, 4)))
scalars = law_scalars(spec, law)
values = [eval_ir(node, dict(zip(law.coords, row)), law, scalars)
          for row in law.support]
print(json.dumps({'target': str(psi_evaluator(spec)(law)),
                  'root': str(scalars['theta']),
                  'values': [str(value) for value in values]}))
"""
    completed = subprocess.run([sys.executable, "-c", code],
                               input=json.dumps(saved_report), text=True,
                               capture_output=True, check=True, timeout=60)
    result = json.loads(completed.stdout)
    assert result == {"target": "3", "root": "3/2", "values": ["-3/4", "1/4"]}


def test_nonroot_raw_expression_report_also_replays(tmp_path):
    spec = ProblemSpec.from_dict({
        "estimand": {"kind": "expression", "program": {
            "version": 1, "definitions": {},
            "body": _expectation(_coord("Y"), ["Y"])}},
        "model": {"kind": "nonparametric", "observation": ["X", "A", "Y"],
                  "structured_assumptions": [{"kind": "iid"}, *[
                      {"kind": "discrete", "of": name} for name in ("X", "A", "Y")]]},
    })
    result = pipeline.run(spec, refold=False, laws=_laws(), skip_formal=True,
                          skip_continuous=True, artifact_dir=tmp_path)
    assert result.raw_candidate_replay, result.to_dict()
    recovered_spec, node = pipeline.replay_raw_report(result.to_dict())
    assert recovered_spec == spec
    assert candidate_hash(node) == result.candidate_sha


def test_unused_root_definition_is_not_an_executed_root_stage(tmp_path):
    from autoeif.bundle import spec_record

    source = spec_record(_source_spec())
    source["estimand"]["program"]["body"] = _expectation(_coord("Y"), ["Y"])
    spec = ProblemSpec.from_dict(source)
    result = pipeline.run(spec, refold=False, laws=_laws(), skip_formal=True,
                          skip_continuous=True, artifact_dir=tmp_path)
    assert result.raw_candidate_replay, result.to_dict()
    assert "root_stages" not in result.dependency_contract
    recovered_spec, node = pipeline.replay_raw_report(result.to_dict())
    assert recovered_spec == spec
    assert candidate_hash(node) == result.candidate_sha
    for law in _laws():
        scalars = law_scalars(recovered_spec, law)
        assert "theta" not in scalars
        assert scalars["psi_plug"] == psi_evaluator(recovered_spec)(law)


@pytest.mark.parametrize("change", [
    "missing_source", "changed_target", "missing_bracket", "changed_bracket",
    "changed_modality", "changed_order", "changed_candidate", "changed_contract",
    "changed_binding",
])
def test_saved_report_rejects_missing_or_changed_source_and_bindings(saved_report, change):
    report = copy.deepcopy(saved_report)
    if change == "missing_source":
        del report["source_spec"]
    elif change == "changed_target":
        report["source_spec"]["estimand"]["program"]["body"]["args"][1]["law"] = "P"
    elif change == "missing_bracket":
        del report["source_spec"]["estimand"]["program"]["definitions"]["selected_root"]["bracket"]
    elif change == "changed_bracket":
        report["source_spec"]["estimand"]["program"]["definitions"]["selected_root"]["bracket"] = ["0", "5"]
    elif change == "changed_modality":
        report["source_spec"]["model"]["structured_assumptions"].pop(1)
    elif change == "changed_order":
        report["source_spec"]["model"]["observation"] = ["A", "X", "Y"]
    elif change == "changed_candidate":
        report["candidate"]["sha256"] = "0" * 64
    elif change == "changed_contract":
        report["dependency_contract"]["target"]["sha256"] = "0" * 64
    else:
        report["contract_binding"]["candidate_ir_sha256"] = "0" * 64
    if change in {"changed_modality", "changed_order"}:
        # Even a recanonicalized source hash cannot rewrite the captured raw
        # coordinate semantics carried by the actual derivation.
        report["source_spec_sha256"] = _source_digest(report["source_spec"])
        report["contract_binding"]["source_spec_sha256"] = report["source_spec_sha256"]
    with pytest.raises(ValueError):
        pipeline.replay_raw_report(report)


def test_source_spec_hash_covers_complete_program(saved_report):
    program = saved_report["source_spec"]["estimand"]["program"]
    encoded = json.dumps(program, sort_keys=True, separators=(",", ":"),
                         ensure_ascii=False).encode("utf-8")
    assert hashlib.sha256(encoded).hexdigest() == saved_report["dependency_contract"]["target"]["sha256"]
    assert _source_digest(saved_report["source_spec"]) == saved_report["source_spec_sha256"]
