"""The declared trajectory stages must survive the existing source record."""
import hashlib
import json
import subprocess
import sys

import pytest
from test_sampling_finite import _law
from test_sampling_finite_contract import _input

from autoeif.bundle import spec_record
from autoeif.sampling_finite import (
    FiniteHistoryEvaluationError,
    evaluate_finite_history,
    replay_finite_history,
)
from autoeif.sampling_finite_contract import FiniteHistoryResourceLimit
from autoeif.spec import ProblemSpec


def test_finite_history_source_roundtrip_preserves_actual_typed_stages():
    source = ProblemSpec.from_dict(_input())
    record = json.loads(json.dumps(spec_record(source, typed_stages=True)))
    restored = ProblemSpec.from_dict(record)
    assert restored == source
    assert record["estimand"]["stages"] == [["X", "A", "Y"]]


@pytest.mark.parametrize("length", [1, 2, 3])
def test_typed_stage_encoding_preserves_default_and_other_fields(length):
    stages = [[f"X{i}", f"A{i}", None] for i in range(length)]
    stages[-1][2] = "Y"
    coordinates = [name for stage in stages for name in stage if name is not None]
    source = ProblemSpec.from_dict({
        "estimand": {"kind": "trajectory_policy_value", "stages": stages,
                     "policy": "eta", "state_measure": "counting"},
        "model": {"kind": "nonparametric" if length == 1 else "nmdp",
                  "observation": coordinates},
    })
    default = spec_record(source)
    assert default == spec_record(source, typed_stages=False)
    assert default["estimand"]["stages"] == str(source.estimand.params["stages"])
    typed = spec_record(source, typed_stages=True)
    assert typed["estimand"].pop("stages") == stages
    default["estimand"].pop("stages")
    assert typed == default
    assert ProblemSpec.from_dict(spec_record(source, typed_stages=True)) == source


def _report(horizon=2):
    spec = ProblemSpec.from_dict(_input(horizon, adaptive=True))
    return json.loads(json.dumps(evaluate_finite_history(spec, _law()).to_dict()))


def _rehash(report, field):
    text = json.dumps(report[field], sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False)
    report[field + "_sha256"] = hashlib.sha256(text.encode()).hexdigest()


def test_finite_history_replay_recomputes_actual_exact_object():
    saved = _report(3)
    fresh = replay_finite_history(saved)
    assert fresh.to_dict() == saved
    assert fresh.status == "PASS" and str(fresh.target) == "4/9"
    assert len(fresh.nodes) == 73 and fresh.terminal_leaves == 512
    assert fresh.nodes[0].context_moments[0].increment_mean != 0
    assert not fresh.design_validity_established
    assert not fresh.sequential_efficiency_established and not fresh.clt_established
    assert not fresh.confidence_interval_validity_established


def test_finite_history_json_replay_in_fresh_process_has_identical_complete_evidence():
    saved = _report(3)
    code = (
        "import json, sys\n"
        "from autoeif.sampling_finite import replay_finite_history\n"
        "saved = json.load(sys.stdin)\n"
        "actual = replay_finite_history(saved).to_dict()\n"
        "print(json.dumps(actual, sort_keys=True, ensure_ascii=False, allow_nan=False))\n"
    )
    result = subprocess.run([sys.executable, "-c", code], input=json.dumps(saved),
                            capture_output=True, text=True, timeout=120, check=True)
    assert json.loads(result.stdout) == saved


@pytest.mark.parametrize("field", ["source_spec", "sampling_design", "law"])
def test_replay_rejects_identity_mutations_without_updated_hash(field):
    saved = _report()
    if field == "law":
        saved[field]["label"] = "changed"
    elif field == "source_spec":
        saved[field]["model"]["assumptions"].append("changed")
    else:
        saved[field]["horizon"]["value"] = 1
    with pytest.raises(FiniteHistoryEvaluationError, match="identity hash mismatch"):
        replay_finite_history(saved)


@pytest.mark.parametrize("field", ["source_spec_sha256", "sampling_design_sha256", "law_sha256"])
def test_replay_rejects_invalid_or_false_digests(field):
    for digest in (None, 0, "F" * 64, "0" * 64):
        saved = _report()
        saved[field] = digest
        with pytest.raises(FiniteHistoryEvaluationError):
            replay_finite_history(saved)


@pytest.mark.parametrize("mutation", ["status", "target", "node_mean", "node_reach", "node_second",
                                     "context_mean", "missing_node", "extra_node", "round_bool",
                                     "leaves_bool", "center_bool", "design", "efficiency", "clt", "ci"])
def test_replay_rejects_saved_results_and_wider_claims_without_trusting_them(mutation):
    saved = _report()
    if mutation == "status":
        saved["status"] = "FAIL"
    elif mutation == "target":
        saved["target"] = "5/9"
    elif mutation in ("node_mean", "node_reach", "node_second"):
        field = {"node_mean": "increment_mean", "node_reach": "reach_probability",
                 "node_second": "second_moment"}[mutation]
        saved["nodes"][0][field] = "17/19"
    elif mutation == "context_mean":
        saved["nodes"][0]["context_moments"][0]["increment_mean"] = "0"
    elif mutation == "missing_node":
        saved["nodes"].pop()
    elif mutation == "extra_node":
        saved["nodes"].append(saved["nodes"][0])
    elif mutation == "round_bool":
        saved["nodes"][0]["round"] = True
    elif mutation == "leaves_bool":
        saved["terminal_leaves"] = True
    elif mutation == "center_bool":
        saved["conditional_centering_established"] = 1
    else:
        field = {"design": "design_validity_established", "efficiency": "sequential_efficiency_established",
                 "clt": "clt_established", "ci": "confidence_interval_validity_established"}[mutation]
        saved[field] = True
    with pytest.raises(FiniteHistoryEvaluationError, match="complete fresh evaluation"):
        replay_finite_history(saved)


def test_replay_rejects_coordinated_source_design_edits_with_old_results():
    saved = _report()
    for design in (saved["source_spec"]["sampling_design"], saved["sampling_design"]):
        design["policy"]["definition"]["nuisance"][0]["values"][0]["value"] = "17"
    _rehash(saved, "source_spec")
    _rehash(saved, "sampling_design")
    with pytest.raises(FiniteHistoryEvaluationError, match="complete fresh evaluation"):
        replay_finite_history(saved)


def test_replay_rejects_coordinated_law_edit_and_rehash_with_old_results():
    saved = _report()
    saved["law"]["probs"][0], saved["law"]["probs"][1] = (
        saved["law"]["probs"][1], saved["law"]["probs"][0])
    _rehash(saved, "law")
    with pytest.raises(FiniteHistoryEvaluationError, match="complete fresh evaluation"):
        replay_finite_history(saved)


def test_replay_rejects_design_that_disagrees_with_source_even_after_rehash():
    saved = _report()
    saved["sampling_design"]["policy"]["definition"]["nuisance"][0]["values"][0]["value"] = "17"
    _rehash(saved, "sampling_design")
    with pytest.raises(FiniteHistoryEvaluationError, match="sampling design disagrees"):
        replay_finite_history(saved)


@pytest.mark.parametrize("unsafe", [True, 0, 0.5, "1/0", "1/" + "9" * 129, "1/2+1/3", "__import__('os')", "02/3"])
def test_replay_population_rationals_require_bounded_canonical_exact_strings(unsafe):
    saved = _report()
    saved["law"]["probs"][0] = unsafe
    _rehash(saved, "law")
    with pytest.raises(FiniteHistoryEvaluationError):
        replay_finite_history(saved)


@pytest.mark.parametrize("mutation", ["missing", "unknown", "source_unknown", "law_unknown", "tuple", "float", "key"])
def test_replay_rejects_missing_unknown_and_non_json_metadata(mutation):
    saved = _report()
    if mutation == "missing":
        del saved["nodes"]
    elif mutation == "unknown":
        saved["unproved_eif"] = True
    elif mutation == "source_unknown":
        saved["source_spec"]["unknown"] = 1
        _rehash(saved, "source_spec")
    elif mutation == "law_unknown":
        saved["law"]["callback"] = "anything"
        _rehash(saved, "law")
    elif mutation == "tuple":
        saved["nodes"] = tuple(saved["nodes"])
    elif mutation == "float":
        saved["nodes"][0]["reach_probability"] = 1.0
    else:
        saved[False] = 0
    with pytest.raises(FiniteHistoryEvaluationError):
        replay_finite_history(saved)


def test_replay_resource_limits_are_distinct_and_checked_before_evaluation():
    with pytest.raises(FiniteHistoryResourceLimit):
        replay_finite_history(_report(3), max_leaves=511)
    saved = _report()
    saved["scope"] = "x" * (16 * 1024 * 1024 + 1)
    with pytest.raises(FiniteHistoryResourceLimit, match="metadata resource limit"):
        replay_finite_history(saved)
    saved = _report()
    nested = None
    for _ in range(34):
        nested = [nested]
    saved["scope"] = nested
    with pytest.raises(FiniteHistoryResourceLimit, match="depth/items"):
        replay_finite_history(saved)


def test_replay_retains_finite_opaque_provenance_without_relaxing_exact_math():
    source = _input()
    source["sampling_design"]["provenance"] = {"note_value": 0.5}
    report = evaluate_finite_history(ProblemSpec.from_dict(source), _law()).to_dict()
    restored = replay_finite_history(json.loads(json.dumps(report)))
    assert restored.to_dict() == report
    assert report["sampling_design"]["provenance"] == {"note_value": 0.5}
    source["sampling_design"]["policy"]["definition"]["behavior"][0]["probabilities"] = [0.5, 0.5]
    with pytest.raises(ValueError):
        evaluate_finite_history(ProblemSpec.from_dict(source), _law())


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_replay_rejects_nonfinite_metadata_before_hashing(value):
    saved = _report()
    saved["scope"] = value
    with pytest.raises(FiniteHistoryEvaluationError, match="nonfinite"):
        replay_finite_history(saved)
