"""Controls for the release gate itself: a green gate must be able to go red."""
from __future__ import annotations

import copy
import hashlib
import json
import os
import runpy
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import pytest

GATE = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts" / "package_smoke.py"))


def valid_report():
    ir = "test canonical candidate"
    return {
        "verdict": "NUMERICALLY_VERIFIED_ONLY",
        "candidate": {"canonical_ir": ir, "sha256": hashlib.sha256(ir.encode()).hexdigest()},
        "numerical_verification": {"status": "PASS", "n_directions": 1,
                                   "laws": ["control"], "failures": [], "reason": ""},
        "numerical_verification_continuous": None,
        "formal_verification": None,
    }


def test_gate_accepts_a_nonvacuous_numeric_control(tmp_path):
    path = tmp_path / "report.json"
    report = valid_report()
    path.write_text(json.dumps(report), encoding="utf-8")
    assert GATE["numerical_report"](path, "variance") == report


@pytest.mark.parametrize("corruption", ["verdict", "hash", "empty_ir", "refuted", "vacuous", "formal"])
def test_gate_rejects_broken_report_controls(tmp_path, corruption):
    report = valid_report()
    if corruption == "verdict":
        report["verdict"] = "FORMALLY_VERIFIED"
    elif corruption == "hash":
        report["candidate"]["sha256"] = "0" * 64
    elif corruption == "empty_ir":
        report["candidate"]["canonical_ir"] = ""
    elif corruption == "refuted":
        report["numerical_verification"]["status"] = "FAIL"
    elif corruption == "vacuous":
        report["numerical_verification"]["n_directions"] = 0
    elif corruption == "formal":
        report["formal_verification"] = {"status": "VERIFIED"}
    path = tmp_path / "report.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(RuntimeError):
        GATE["numerical_report"](path, "variance")


def test_quantile_requires_continuous_pass_with_discrete_reason(tmp_path):
    report = valid_report()
    report["numerical_verification_continuous"] = dict(report["numerical_verification"])
    report["numerical_verification"] = {"status": "UNSUPPORTED", "reason": "density required"}
    path = tmp_path / "report.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    GATE["numerical_report"](path, "quantile_estimating_equation")
    report["numerical_verification_continuous"]["status"] = "UNSUPPORTED"
    path.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(RuntimeError):
        GATE["numerical_report"](path, "quantile_estimating_equation")


def test_gate_propagates_command_failure_and_preserves_output(tmp_path):
    log = tmp_path / "failed.log"
    with pytest.raises(RuntimeError, match="expected exit 0, got 7"):
        GATE["execute"]([sys.executable, "-c", "print('FAIL CONTROL'); raise SystemExit(7)"],
                        cwd=tmp_path, env=dict(os.environ), log=log)
    assert "FAIL CONTROL" in log.read_text(encoding="utf-8")


def test_embedded_package_probe_compiles():
    compile(GATE["PROBE"], "<package-smoke-probe>", "exec")


@pytest.mark.parametrize("corruption", [None, "missing", "altered", "accessor"])
def test_fixed_q_probe_binds_installed_resources_without_checkout_fallback(tmp_path, corruption):
    from test_packaging_resources import _installed_layout

    repo = Path(__file__).resolve().parents[1]
    expected = GATE["checkout_proof_fingerprints"](repo)
    assert len(expected) == 7
    site = _installed_layout(tmp_path, apply_force_include=True)
    name = "FiniteReferenceGradient.lean"
    resource = site / "autoeif" / "formal" / "lean_proofs" / name
    fallback = tmp_path / "lean" / "proofs" / name
    fallback.parent.mkdir(parents=True)
    # A real checkout fallback must not conceal a missing installed resource;
    # conversely, a poisoned fallback must not override an intact resource.
    fallback.write_bytes(resource.read_bytes() if corruption == "missing" else b"poison fallback")
    prefix = f"import sys; sys.path.insert(0, {str(site)!r})\n"
    if corruption == "missing":
        resource.unlink()
        prefix += (
            "from autoeif.formal.functional_codegen import proof_source\n"
            "assert proof_source('FiniteReferenceGradient.lean')\n"
        )
    elif corruption == "altered":
        resource.write_bytes(resource.read_bytes() + b"\n-- altered packaging control\n")
    elif corruption == "accessor":
        prefix += (
            "from autoeif.formal import functional_codegen\n"
            "functional_codegen.proof_source = lambda name: 'wrong accessor bytes'\n"
        )
    result = subprocess.run(
        [sys.executable, "-I", "-B", "-c", prefix + GATE["PROBE"],
         "installed", json.dumps(expected)],
        cwd=tmp_path, capture_output=True, text=True, timeout=60,
    )
    if corruption is None:
        assert result.returncode == 0, result.stderr
        identity = json.loads(result.stdout)
        assert identity["fixed_q_proof_sha256"] == expected
        assert identity["fixed_q_proof_source_sha256"] == expected
        assert set(identity["fixed_q_proof_lookup"].values()) == {"package-resource"}
    else:
        reason = {
            "missing": "missing installed fixed-Q resource: " + name,
            "altered": "fixed-Q proof differs from frozen checkout: " + name,
            "accessor": "proof_source disagrees with resource: PsiDeriv.lean",
        }[corruption]
        assert result.returncode != 0
        assert reason in result.stderr


@pytest.mark.parametrize("status", ["PASS", "FAIL"])
def test_retained_evidence_is_small_exclusive_and_preserves_failures(tmp_path, status):
    root = tmp_path / ".cache" / "package-smoke-control"
    (root / "wheel").mkdir(parents=True)
    (root / "wheel" / "probe.log").write_text("actual probe output", encoding="utf-8")
    (root / "wheel" / "probe.json").write_text('{"fingerprint": "control"}', encoding="utf-8")
    (root / "wheel-venv").mkdir()
    (root / "wheel-venv" / "not-retained").write_text("environment", encoding="utf-8")
    summary = {"status": status, "installs": {}}
    if status == "FAIL":
        summary["error"] = "original failure control"
    destination = GATE["retain_evidence"](tmp_path, root, summary)
    assert destination == tmp_path / ".cache" / "retained" / root.name
    assert {path.name for path in destination.iterdir()} == {
        "summary.json", "wheel-probe.log", "wheel-probe.json",
    }
    assert json.loads((destination / "summary.json").read_text(encoding="utf-8")) == summary
    assert (destination / "summary.json").read_bytes() == (root / "summary.json").read_bytes()
    assert (destination / "wheel-probe.log").read_text(encoding="utf-8") == "actual probe output"
    with pytest.raises(FileExistsError):
        GATE["retain_evidence"](tmp_path, root, summary)


def test_public_package_inputs_reuse_authorized_original_fixtures():
    from test_gaussian_public_runtime import _spec
    from test_sampling_fixed_time import _data

    from autoeif.bundle import spec_record
    from autoeif.spec import ProblemSpec

    inputs = GATE["public_inputs"]()
    assert inputs["fixed_time_spec"] == _data(1)
    assert spec_record(ProblemSpec.from_dict(inputs["gaussian_spec"])) == spec_record(_spec())
    assert inputs["trajectory"] == [["0", "1", "1"]]
    assert inputs["alpha"] == "1/5"
    assert inputs["gaussian_point"] == {"mean": [["1", "2"], ["3", "6"]]}
    assert "mean" not in inputs["gaussian_spec"]["model"]
    assert not {"population", "laws", "candidate", "reference_eif"} & inputs.keys()


@pytest.fixture(scope="module")
def public_controls():
    from autoeif.gaussian_fixed_rank import GaussianMeanPoint
    from autoeif.matrix_pipeline import run_matrix
    from autoeif.sampling_fixed_time import fixed_time_interval
    from autoeif.spec import ProblemSpec

    inputs = GATE["public_inputs"]()
    fixed = fixed_time_interval(
        ProblemSpec.from_dict(inputs["fixed_time_spec"]),
        tuple(tuple(map(Fraction, row)) for row in inputs["trajectory"]),
        alpha=Fraction(inputs["alpha"])).to_dict()
    gaussian = run_matrix(ProblemSpec.from_dict(inputs["gaussian_spec"]),
                          gaussian_point=GaussianMeanPoint(inputs["gaussian_point"]["mean"])).to_dict()
    return inputs, {"fixed_time": fixed, "gaussian": gaussian}


def _rehash_public(report, capability, *, inner=False):
    if inner:
        record = report["gaussian_record"]
        record["gaussian_record_sha256"] = GATE["record_digest"]({
            key: value for key, value in record.items() if key != "gaussian_record_sha256"})
    name = "fixed_time_record_sha256" if capability == "fixed_time" else "matrix_record_sha256"
    report[name] = GATE["record_digest"]({key: value for key, value in report.items() if key != name})


@pytest.mark.parametrize("capability", ["fixed_time", "gaussian"])
def test_public_gate_accepts_complete_original_records(public_controls, capability):
    inputs, records = public_controls
    assert GATE["public_record"](records[capability], capability, inputs) == records[capability]
    GATE["compare_capabilities"](copy.deepcopy(records), records, "control")


@pytest.mark.parametrize("mutation", [
    "scope", "authentication", "formal", "source", "source_hash", "trajectory",
    "estimate", "precision", "boolean_integer", "extra_field",
])
def test_fixed_time_package_gate_rejects_rehashed_false_claims(public_controls, mutation):
    inputs, records = public_controls
    report = copy.deepcopy(records["fixed_time"])
    if mutation == "scope":
        report["anytime_valid"] = True
    elif mutation == "authentication":
        report["assumption_status"] = "AUTHENTICATED"
    elif mutation == "formal":
        report["formal_verification"]["status"] = "FORMALLY_VERIFIED"
    elif mutation == "source":
        report["source_spec"]["model"]["assumptions"] = ["invented"]
        report["source_spec_sha256"] = GATE["record_digest"](report["source_spec"])
    elif mutation == "source_hash":
        report["source_spec_sha256"] = "0" * 64
    elif mutation == "trajectory":
        report["trajectory"][0][2] = "0"
        report["trajectory_sha256"] = GATE["record_digest"](report["trajectory"])
    elif mutation == "estimate":
        report["estimate"] = "0"
    elif mutation == "precision":
        report["precision"]["log_upper"] = "0"
    elif mutation == "boolean_integer":
        report["clt_established"] = 0
    else:
        report["invented_verified"] = True
    _rehash_public(report, "fixed_time")
    with pytest.raises(RuntimeError):
        GATE["public_record"](report, "fixed_time", inputs)


@pytest.mark.parametrize("mutation", [
    "scope", "formal", "source", "source_hash", "point", "model", "candidate",
    "component_source", "inner_version_boolean", "inner_check_integer", "scope_integer",
])
def test_gaussian_package_gate_rejects_rehashed_binding_and_scope_changes(public_controls, mutation):
    inputs, records = public_controls
    report = copy.deepcopy(records["gaussian"])
    inner = report["gaussian_record"]
    if mutation == "scope":
        report["matrix_efficiency_established"] = True
    elif mutation == "formal":
        report["formal_verification"]["status"] = "FORMALLY_VERIFIED"
    elif mutation == "source":
        report["source_spec"]["model"]["known_covariance"][0][0] = "3"
        report["source_spec_sha256"] = GATE["record_digest"](report["source_spec"])
    elif mutation == "source_hash":
        report["source_spec_sha256"] = "0" * 64
    elif mutation == "point":
        inner["point"]["mean"][1] = ["4", "8"]
        inner["point_sha256"] = GATE["record_digest"](inner["point"])
    elif mutation == "model":
        inner["model"]["row_permutation"] = [1, 0]
        inner["model_sha256"] = GATE["record_digest"](inner["model"])
    elif mutation == "candidate":
        report["components"][0]["candidate_sha256"] = "0" * 64
    elif mutation == "component_source":
        report["components"][0]["source_program"] = report["components"][1]["source_program"]
        report["components"][0]["source_program_sha256"] = GATE["record_digest"](
            report["components"][0]["source_program"])
    elif mutation == "inner_version_boolean":
        inner["version"] = True
    elif mutation == "inner_check_integer":
        inner["checks"][next(iter(inner["checks"]))] = 1
    else:
        report["sampling_design_scope"]["clt_established"] = 0
    # Preserve the inner hash for True/1 confusion: dict equality alone would
    # accept this. Rehash all other nested mutations and the outer envelope.
    _rehash_public(report, "gaussian", inner=mutation not in {
        "inner_version_boolean", "inner_check_integer"})
    with pytest.raises(RuntimeError):
        GATE["public_record"](report, "gaussian", inputs)


@pytest.mark.parametrize("capability", ["fixed_time", "gaussian"])
def test_cross_install_gate_compares_records_not_wrapper_status(public_controls, capability):
    _, records = public_controls
    changed = copy.deepcopy(records)
    changed[capability]["source_spec_sha256"] = "0" * 64
    assert changed[capability]["status"] == records[capability]["status"] == "PASS"
    with pytest.raises(RuntimeError, match="complete public capability records"):
        GATE["compare_capabilities"](changed, records, "wheel")


def test_retained_public_records_and_raw_logs_are_explicit_and_small(tmp_path):
    root = tmp_path / ".cache" / "package-smoke-public-control"
    label = root / "sdist"
    label.mkdir(parents=True)
    for name in GATE["PUBLIC_EVIDENCE"]:
        (label / name).write_text("actual public evidence: " + name, encoding="utf-8")
    (label / "mar_mean_aipw.log").write_text("original failing CLI traceback", encoding="utf-8")
    (label / "not-retained").write_text("not evidence", encoding="utf-8")
    destination = GATE["retain_evidence"](tmp_path, root, {"status": "FAIL", "error": "control"})
    assert {path.name for path in destination.iterdir()} == {
        "summary.json", "sdist-mar_mean_aipw.log",
        *("sdist-" + name for name in GATE["PUBLIC_EVIDENCE"])}
    assert (destination / "sdist-mar_mean_aipw.log").read_text() == "original failing CLI traceback"
    for name in GATE["PUBLIC_EVIDENCE"]:
        assert (destination / ("sdist-" + name)).read_bytes() == (label / name).read_bytes()
