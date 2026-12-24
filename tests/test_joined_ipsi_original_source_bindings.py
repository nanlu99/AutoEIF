"""Inventory original D01/D03 inputs through the existing public lifted path.

No Lean/source-derivative claim is made here. There are exactly two public
runs, one per parametrized input. Setting AUTOEIF_TEST_ARTIFACT_DIR to an
existing absolute directory retains one JSON record per input there.

Only the actual CASE builders and existing semantic lift supply the targets.
No symbolic/numeric reference factory or expected EIF is consulted. The
creation-boundary compiled derivative and its real conversion are observed,
never reconstructed from the public candidate if either record is missing.
"""
from __future__ import annotations

import hashlib
import importlib
import json
from pathlib import Path

import pytest
from _artifact_dir import artifact_dir

from autoeif import pipeline
from autoeif.bundle import spec_record
from autoeif.density_binding import seal
from autoeif.ir import candidate_hash, serialize
from autoeif.lift import lift_dsl_estimand, run_lifted
from autoeif.symbols import reset_registry

INPUTS = (
    ("D01_ipsi_single", "delta",
     "d15d3e08d25d89fa69ed10ca691e11c156bb25bf0646bd059e345d10cd589077"),
    ("D03_ipsi_delta_one", "1",
     "9b722b7a0bb572ade34245b87279db12760c181c3e89f5d37bf0b260ecf5fadf"),
)


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _ir_record(node):
    # None marks a missing record; it is never replaced by the candidate.
    return None if node is None else {"canonical_ir": serialize(node),
                                      "sha256": candidate_hash(node)}


@pytest.fixture(autouse=True)
def _ordinary_registry_reset():
    reset_registry()
    yield
    reset_registry()


@pytest.mark.parametrize("case_id,expected_delta,source_sha", INPUTS)
def test_original_ipsi_source_and_retained_derivative_inventory(
        case_id, expected_delta, source_sha, tmp_path, monkeypatch):
    repo = Path(pipeline.__file__).resolve().parents[2]
    source_relative = f"benchmarks/literature_eif/specs/{case_id}.py"
    source_path = repo / source_relative
    assert _sha(source_path) == source_sha
    module = importlib.import_module(f"benchmarks.literature_eif.specs.{case_id}")
    assert Path(module.__file__).resolve() == source_path
    bundle = module.CASE.build()
    assert bundle.model is None, "original model declaration changed; inspect before updating"
    lift = lift_dsl_estimand(bundle.estimand)
    spec = lift.spec()
    assert lift.kind == spec.estimand.kind == "incremental_propensity_mean"
    assert lift.spec_dict["estimand"]["delta"] == expected_delta
    assert str(spec.estimand.params["delta"]) == expected_delta
    assert spec.estimand.params["delta_symbolic"] == (expected_delta == "delta")
    assert spec.model.kind == "nonparametric"
    assert tuple(spec.model.observation) == ("Y", "A", "X")
    assert any(check.startswith("structure:") for check in lift.checks)
    assert any("compiler.lower(DSL) == compiler.lower(" in check for check in lift.checks)

    retained = Path(artifact_dir(__file__) or str(tmp_path / "retain"))
    assert retained.is_absolute() and not retained.is_symlink()
    retained.mkdir(parents=True, exist_ok=True)
    destination = retained / f"{case_id}.json"
    assert not destination.exists(), "select a fresh inventory destination; preserve prior evidence"
    builds, conversions, numerical_runs = [], [], []
    actual_build = pipeline._build_and_derive
    actual_conversion = pipeline.from_sympy
    actual_numeric = pipeline.verify_candidate

    def observe_build(*args, **kwargs):
        output = actual_build(*args, **kwargs)
        raw, nuisance_names, parameter_names, compiler_result = output
        builds.append({
            "spec": spec_record(args[0]), "raw": raw,
            "compiled": compiler_result.compiled_derivative,
            "ordinary_derivative_present": compiler_result.derivative is not None,
            "tangent_projection_present": compiler_result.tangent_projection is not None,
            "nuisance_names": sorted(nuisance_names), "parameter_names": sorted(parameter_names),
            "density_bindings": seal(compiler_result.density_bindings),
        })
        return output

    def observe_conversion(expression, *args, **kwargs):
        node = actual_conversion(expression, *args, **kwargs)
        conversions.append({"input": expression, "node": node})
        return node

    def observe_numerical(actual_spec, *args, **kwargs):
        numerical = actual_numeric(actual_spec, *args, **kwargs)
        numerical_runs.append({"spec": spec_record(actual_spec),
                               "delta": str(actual_spec.estimand.params["delta"]),
                               "result": numerical.to_dict()})
        return numerical

    with monkeypatch.context() as observe:
        observe.setattr(pipeline, "_build_and_derive", observe_build)
        observe.setattr(pipeline, "from_sympy", observe_conversion)
        observe.setattr(pipeline, "verify_candidate", observe_numerical)
        result = run_lifted(lift, skip_formal=True, skip_continuous=True,
                            artifact_dir=tmp_path / "public")

    # Capture before acceptance assertions so a missing retained IR or numerical
    # refusal leaves its actual public error and source inventory available.
    report = result.to_dict()
    creation = builds[0] if len(builds) == 1 else None
    payload = {
        "kind": "ORIGINAL_INPUT_ENGINEERING_INVENTORY_NOT_SOURCE_PROOF",
        "source_path": source_relative, "source_sha256": source_sha,
        "shared_builder_source": {
            "path": "benchmarks/literature_eif/specs/D01_ipsi_single.py",
            "sha256": _sha(repo / "benchmarks/literature_eif/specs/D01_ipsi_single.py")},
        "test_sha256": _sha(Path(__file__)),
        "implementation_sha256": {name: _sha(repo / name) for name in (
            "src/autoeif/pipeline.py", "src/autoeif/lift.py", "src/autoeif/ir.py")},
        "original_bundle_model": None,
        "original_nuisance_declarations": [nuisance.name for nuisance in bundle.nuisances],
        "lift_spec_dict": lift.spec_dict, "actual_spec": spec_record(result.spec),
        "actual_model": spec_record(result.spec)["model"],
        "lift_checks": list(lift.checks), "lift_extra": dict(lift.extra),
        "public_result": report,
        "candidate": _ir_record(result.candidate_node),
        "retained_derivative": _ir_record(result.derivative_node),
        "dependency_contract": result.dependency_contract,
        "build_call_count": len(builds),
        "creation_boundary": None if creation is None else {
            key: value for key, value in creation.items() if key not in ("raw", "compiled")},
        "compiled_record_present": creation is not None and creation["compiled"] is not None,
        "compiled_record_aliases_creation_raw": creation is not None
        and creation["compiled"] is creation["raw"],
        "actual_ir_conversions": [{
            "index": index, "output": _ir_record(call["node"]),
            "input_is_creation_raw": creation is not None and call["input"] is creation["raw"],
            "input_is_retained_compiled": creation is not None
            and call["input"] is creation["compiled"],
        } for index, call in enumerate(conversions)],
        "numerical_runs": numerical_runs,
        "scope": "Engineering source/model/IR inventory only. The lift supplies the "
        "nonparametric model because both original bundles have model=None. DSL "
        "lowering, binary-treatment identities and compiler retention are engineering "
        "steps without a kernel proof; no functional derivative, Lean theorem, all-QMD or "
        "benchmark acceptance is asserted. Equal candidate/derivative hashes do not "
        "make the independently observed retention/conversion steps mathematical proof.",
    }
    # JSON data only: no pickle, executable object strings, eval or reconstruction.
    with destination.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, allow_nan=False)
        stream.write("\n")

    assert result.candidate_node is not None and result.candidate_sha, report
    assert result.error == "", report
    assert len(builds) == 1, ("expected one existing public derivation", payload)
    assert creation["compiled"] is not None, (
        "pipeline._build_and_derive returned no separately retained compiled_derivative; "
        "do not reconstruct it from the public candidate", payload)
    assert result.derivative_node is not None and result.derivative_sha, (
        "public PipelineResult lacks retained derivative IR/hash", payload)
    assert len(conversions) == 2, ("candidate and retained compiler conversions required", payload)
    assert conversions[0]["input"] is creation["raw"], payload
    assert conversions[1]["input"] is creation["compiled"], payload
    assert conversions[0]["node"] is result.candidate_node, payload
    assert conversions[1]["node"] is result.derivative_node, payload
    assert result.candidate_node is not result.derivative_node, payload
    assert result.candidate_ir == serialize(result.candidate_node), payload
    assert result.candidate_sha == candidate_hash(result.candidate_node), payload
    assert result.derivative_ir == serialize(result.derivative_node), payload
    assert result.derivative_sha == candidate_hash(result.derivative_node), payload
    assert result.dependency_contract.get("available") is True, payload
    assert creation["density_bindings"]["bindings"], payload
    expected_family = ["1/2", "1", "2", "5"] if expected_delta == "delta" else ["1"]
    assert [call["delta"] for call in numerical_runs] == expected_family, payload
    for call in numerical_runs:
        numeric = call["result"]
        assert numeric["status"] == "PASS", ("public numerical family member did not PASS", call)
        assert numeric["laws"] and numeric["step_sizes"] and numeric["n_directions"] > 0, call
        assert numeric["exact_arithmetic"] and numeric["converged"], call
        assert not numeric["failures"] and not numeric.get("law_skips"), call
        assert not any("skip" in warning.lower() for warning in numeric["warnings"]), call
    assert result.numerical is not None and result.numerical.status == "PASS", report
    assert result.verdict == pipeline.Verdict.NUMERICALLY_VERIFIED_ONLY, report
    assert result.formal is None and result.numerical_continuous is None, report
