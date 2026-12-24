#!/usr/bin/env python3
"""Exercise editable, wheel, and sdist installs through the public CLI.

Run with the project .venv or in CI. Disposable installs live under .cache;
small evidence records are also retained under .cache/retained. The root environment and external Lean dependencies
are not modified. This is a numerical/packaging gate, not evidence of formal
certification.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

CASES = (
    "constant_functional", "nonparametric_mean", "second_moment", "third_moment",
    "variance", "covariance", "ratio_of_means", "cdf_at_point",
    "mar_mean_aipw", "quantile_estimating_equation",
)
#: Cases whose typed spec lives outside the example gallery (relative to the
#: repository root). The third moment is corpus case A04; its spec declares the
#: E[Y^6] condition its influence function needs.
SPEC_PATHS = {
    "third_moment": "benchmarks/literature_eif/specs/json/third_moment.json",
}
# Packaging contract for the accepted fixed-Q route, checked against its registry
# inside each environment. These hashes identify bytes, not Lean kernel approval.
FIXED_Q_PROOFS = (
    "PsiDeriv.lean", "CondExpPath.lean", "CondExpFixedWeight.lean",
    "FiniteFixedLawLift.lean", "FiniteConditionalFixedLaw.lean",
    "FiniteReferenceCells.lean", "FiniteReferenceGradient.lean",
)
PUBLIC_EVIDENCE = (
    "capabilities.json", "fixed-time-record.json", "fixed-time-replay.json",
    "gaussian-record.json", "fixed-time.log", "fixed-time-replay.log",
    "fixed-time-invalid.log", "gaussian.log", "gaussian-replay.log",
    "gaussian-strong-proof.log", "fixed-time-help.log", "system-generality.log",
)
PROBE = r'''
import hashlib
import importlib.util
import json
import sys
from importlib.metadata import version
from importlib.resources import files
from pathlib import Path
import autoeif
from autoeif.bundle import verifier_source
from autoeif.formal.conditional_target_codegen import _FIXED_Q_PROOF_FILES
from autoeif.formal.functional_codegen import proof_source
from autoeif.formal.runner import audit_driver_source
installed = sys.argv[1] == "installed"
expected = json.loads(sys.argv[2])
if (len(_FIXED_Q_PROOF_FILES) != len(expected)
        or set(_FIXED_Q_PROOF_FILES) != set(expected)):
    raise RuntimeError("fixed-Q proof registry differs from packaging contract")
root = files("autoeif")
if installed:
    if importlib.util.find_spec("benchmarks") is not None:
        raise RuntimeError("benchmark corpus is importable from the installed environment")
    resources = (
        ("example_specs", "variance.json"),
        ("bundle_scripts", "verify_bundle.sh"),
        ("formal", "lean_audit", "AuditDriver.lean"),
        ("formal", "lean_proofs", "PsiDeriv.lean"),
    )
    for components in resources:
        item = root
        for component in components:
            item = item.joinpath(component)
        if not item.is_file() or not item.read_bytes():
            raise RuntimeError("missing installed resource: " + "/".join(components))
    if not verifier_source().strip() or not audit_driver_source():
        raise RuntimeError("bundle verifier or pinned audit driver is unavailable")
proof_hashes = {}
accessor_hashes = {}
proof_lookups = {}
for name in _FIXED_Q_PROOF_FILES:
    item = root.joinpath("formal").joinpath("lean_proofs").joinpath(name)
    present = item.is_file()
    if installed and not present:
        raise RuntimeError("missing installed fixed-Q resource: " + name)
    text = proof_source(name)
    payload = item.read_bytes() if present else text.encode("utf-8")
    if not payload or (present and text != payload.decode("utf-8")):
        raise RuntimeError("proof_source disagrees with resource: " + name)
    proof_hashes[name] = hashlib.sha256(payload).hexdigest()
    accessor_hashes[name] = hashlib.sha256(text.encode("utf-8")).hexdigest()
    if proof_hashes[name] != expected[name] or accessor_hashes[name] != expected[name]:
        raise RuntimeError("fixed-Q proof differs from frozen checkout: " + name)
    proof_lookups[name] = "package-resource" if present else "checkout"
print(json.dumps({
    "module": str(Path(autoeif.__file__).resolve()),
    "prefix": sys.prefix,
    "versions": {name: version(name) for name in ("autoeif", "sympy", "numpy")},
    "python": sys.version,
    "fixed_q_proof_sha256": proof_hashes,
    "fixed_q_proof_source_sha256": accessor_hashes,
    "fixed_q_proof_lookup": proof_lookups,
}))
'''


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def checkout_proof_fingerprints(repo: Path) -> dict[str, str]:
    return {name: hashlib.sha256((repo / "lean" / "proofs" / name).read_bytes()).hexdigest()
            for name in FIXED_Q_PROOFS}


def retain_evidence(repo: Path, root: Path, summary: dict) -> Path:
    """Stage bounded public-probe records for frozen-output retention."""
    destination = repo / ".cache" / "retained" / root.name
    destination.mkdir(parents=True, exist_ok=False)
    summary["retained_records"] = str(destination.relative_to(repo))
    text = json.dumps(summary, indent=2, sort_keys=True)
    (root / "summary.json").write_text(text, encoding="utf-8")
    (destination / "summary.json").write_text(text, encoding="utf-8")
    for label in ("source", "wheel", "sdist"):
        # Keep every fixed public CLI case's original failure output too.
        for name in ("probe.log", "probe.json", *PUBLIC_EVIDENCE,
                     *(f"{case}.log" for case in CASES),
                     "demo.log", "invalid.log", "missing_lean.log"):
            source = root / label / name
            if source.is_file():
                shutil.copyfile(source, destination / f"{label}-{name}")
        # The system-generality probe is itself a multi-command public CLI
        # contract check. Preserve its failing command, summary, original
        # requests, JSON outputs and per-command stdout/stderr together so a
        # failed source/wheel/sdist run can be diagnosed from the durable
        # package record without changing any expected verdict.
        system_root = root / label / "system-generality"
        if system_root.is_dir():
            shutil.copytree(system_root, destination / f"{label}-system-generality")
    return destination


def execute(argv: list[str], *, cwd: Path, env: dict[str, str], log: Path,
            expected: int = 0, timeout: int = 600) -> subprocess.CompletedProcess:
    try:
        result = subprocess.run(argv, cwd=cwd, env=env, capture_output=True,
                                text=True, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        def text_output(value):
            return value.decode("utf-8", errors="replace") if isinstance(value, bytes) else value or ""
        log.write_text(json.dumps({"command": argv, "cwd": str(cwd), "timeout": timeout})
                       + "\nSTDOUT\n" + text_output(exc.stdout)
                       + "\nSTDERR\n" + text_output(exc.stderr), encoding="utf-8")
        raise RuntimeError(f"command timed out after {timeout}s; see {log}") from exc
    log.write_text(json.dumps({"command": argv, "cwd": str(cwd),
                               "returncode": result.returncode}, indent=2)
                   + "\nSTDOUT\n" + result.stdout + "\nSTDERR\n" + result.stderr,
                   encoding="utf-8")
    require(result.returncode == expected,
            f"expected exit {expected}, got {result.returncode}: {argv}; see {log}")
    return result


def numerical_report(path: Path, case: str, *, skipped_formal: bool = True) -> dict:
    report = json.loads(path.read_text(encoding="utf-8"))
    require(report["verdict"] == "NUMERICALLY_VERIFIED_ONLY", f"wrong verdict: {path}")
    candidate = report["candidate"]
    ir, digest = candidate["canonical_ir"], candidate["sha256"]
    require(isinstance(ir, str) and bool(ir.strip()), f"empty candidate IR: {path}")
    require(isinstance(digest, str) and re.fullmatch(r"[0-9a-f]{64}", digest) is not None,
            f"invalid candidate hash: {path}")
    require(hashlib.sha256(ir.encode("utf-8")).hexdigest() == digest,
            f"candidate IR/hash disagree: {path}")
    exact = report["numerical_verification"]
    continuous = report["numerical_verification_continuous"]
    if case == "quantile_estimating_equation":
        require(exact["status"] == "UNSUPPORTED" and bool(exact["reason"]),
                f"quantile must explain discrete inapplicability: {path}")
        corroboration = continuous
    else:
        corroboration = exact
    require(corroboration is not None and corroboration["status"] == "PASS",
            f"missing numerical PASS: {path}")
    require(corroboration["n_directions"] > 0 and bool(corroboration["laws"]),
            f"vacuous numerical PASS: {path}")
    require(not corroboration["failures"], f"numerical failure diagnostics: {path}")
    if continuous is not None:
        require(continuous["status"] in {"PASS", "UNSUPPORTED"},
                f"continuous verification was not soundly completed: {path}")
    if skipped_formal:
        require(report["formal_verification"] is None, f"--no-formal ran Lean: {path}")
    return report


def canonical(value) -> str:
    """Type-sensitive JSON comparison, including bool versus int controls."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False)


def record_digest(value) -> str:
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def public_inputs() -> dict:
    """Original tiny public inputs; no installed dependency on test helpers.

    The finite experiment is the horizon-one authorized context-history fixture;
    no population law, reference EIF, or candidate enters the interval command.
    The Gaussian model and its unknown evaluation point remain separate.
    """
    coords = ["Y00", "Y01", "Y10", "Y11"]
    indices = [[0, 0], [0, 1], [1, 0], [1, 1]]
    finite = {
        "estimand": {"kind": "trajectory_policy_value", "stages": [["X", "A", "Y"]],
                     "policy": "eta", "state_measure": "counting"},
        "model": {"kind": "nonparametric", "observation": ["X", "A", "Y"]},
        "sampling_design": {
            "kind": "adaptive", "observation_unit": "round",
            "history": ["past_X", "past_A", "past_Y"],
            "filtration": ["H_previous", "H_current"], "reveal_order": ["X", "A", "Y"],
            "policy": {"kind": "adaptive", "predictable": True, "definition": {
                "kind": "finite_history_v1",
                "roles": {"context": "X", "action": "A", "outcome": "Y"},
                "levels": {key: [0, 1] for key in ("context", "action", "outcome")},
                "regime": {"contexts": "fresh_iid", "outcomes": "stable_conditional"},
                "target_policy": {"id": "eta", "rows": [
                    {"x": 0, "probabilities": ["2/3", "1/3"]},
                    {"x": 1, "probabilities": ["1/3", "2/3"]}]},
                "behavior": [{"round": 1, "history": [], "x": x,
                              "probabilities": ["1/2", "1/2"]} for x in (0, 1)],
                "nuisance": [{"round": 1, "history": [], "values": [
                    {"x": x, "a": a, "value": "0"} for x in (0, 1) for a in (0, 1)]}]}},
            "propensity": {"knowledge": "known", "recorded": True},
            "positivity": {"declared": True, "lower_bound": "1/4"},
            "stationarity": "stationary", "horizon": {"kind": "fixed", "value": 1},
            "stopping": {"kind": "fixed_horizon"}},
        "inference_request": {"mode": "fixed_time"},
    }
    gaussian = {
        "estimand": {"kind": "expression", "program": {
            "version": 2, "definitions": {}, "body": {
                "op": "expectation", "law": "P", "over": coords, "body": {
                    "op": "stack", "shape": [2, 2],
                    "args": [{"op": "coord", "name": name} for name in coords]}}}},
        "model": {"kind": "gaussian_fixed_rank", "version": 1, "observation": coords,
                  "shape": [2, 2], "rank": 1, "entry_layout": list(map(list, zip(coords, indices))),
                  "known_covariance": [["2", "1", "0", "0"], ["1", "2", "0", "0"],
                                       ["0", "0", "1", "0"], ["0", "0", "0", "1"]],
                  "row_permutation": [0, 1], "column_permutation": [0, 1]},
    }
    return {"fixed_time_spec": finite, "trajectory": [["0", "1", "1"]], "alpha": "1/5",
            "gaussian_spec": gaussian, "gaussian_point": {"mean": [["1", "2"], ["3", "6"]]}}


def public_record(report: dict, capability: str, inputs: dict) -> dict:
    """Validate complete existing records against original inputs and replayers."""
    from autoeif.bundle import spec_record
    from autoeif.spec import ProblemSpec

    fixed = capability == "fixed_time"
    require(fixed or capability == "gaussian", "unknown public capability")
    source = spec_record(ProblemSpec.from_dict(inputs[f"{capability}_spec"]),
                         typed_stages=fixed)
    require(canonical(report.get("source_spec")) == canonical(source),
            f"{capability} original source binding changed")
    require(report.get("source_spec_sha256") == record_digest(source),
            f"{capability} source hash changed")
    require(type(report.get("version")) is int and report["version"] == 1
            and report.get("status") == "PASS", f"{capability} invalid result")
    require(report.get("formal_verification", {}).get("status") == "UNSUPPORTED",
            f"{capability} made a formal claim")
    if fixed:
        require(report.get("scope") == "fixed_horizon_under_declared_finite_experiment"
                and report.get("assumption_status") == "DECLARED_NOT_AUTHENTICATED",
                "fixed-time experiment assumptions were overclaimed")
        require(canonical(report.get("trajectory")) == canonical(inputs["trajectory"])
                and report.get("alpha") == inputs["alpha"], "fixed-time input binding changed")
        require(report.get("trajectory_sha256") == record_digest(inputs["trajectory"])
                and report.get("sampling_design_sha256") == record_digest(report["sampling_design"]),
                "fixed-time input hashes changed")
        require(report.get("estimate") == "2/3" and report.get("coverage_lower_bound") == "4/5",
                "fixed-time fixture value changed")
        flags = ("anytime_valid", "clt_established", "sequential_efficiency_established",
                 "design_validity_established")
        hash_name = "fixed_time_record_sha256"
    else:
        record = report.get("gaussian_record", {})
        require(report.get("kind") == "matrix_pipeline"
                and report.get("backend") == "gaussian_fixed_rank"
                and report.get("verdict") == "NUMERICALLY_VERIFIED_ONLY",
                "Gaussian backend/verdict changed")
        require(canonical(record.get("point")) == canonical(inputs["gaussian_point"]),
                "Gaussian separate point binding changed")
        require(record.get("qmd_proved") is False and record.get("ci_valid") is False,
                "Gaussian backend overclaimed inference")
        require(report.get("shape") == [2, 2] and len(report.get("components", [])) == 4
                and report.get("fixed_contrast") is None, "Gaussian matrix contract changed")
        joint = report.get("joint_numerical_verification", {})
        require(joint.get("status") == "PASS" and joint.get("method") == "exact_gaussian_score_span_moments"
                and joint.get("n_directions") == 3 and joint.get("n_component_comparisons") == 12
                and "laws" not in joint and joint.get("exact_arithmetic") is True,
                "Gaussian numerical evidence was replaced or vacuous")
        require(bool(joint.get("checks")) and all(value is True for value in joint["checks"].values()),
                "Gaussian checks did not all pass")
        scope = report.get("sampling_design_scope", {})
        require(all(scope.get(name) is False for name in (
            "design_validity_established", "policy_semantics_validated", "conditional_centering_established",
            "sequential_efficiency_established", "clt_established", "confidence_interval_validity_established")),
            "Gaussian population-only scope changed")
        flags = ("matrix_efficiency_established", "clt_established",
                 "confidence_interval_validity_established")
        hash_name = "matrix_record_sha256"
    require(all(report.get(name) is False for name in flags), f"{capability} overclaimed scope")
    require(report.get(hash_name) == record_digest({key: value for key, value in report.items()
                                                   if key != hash_name}),
            f"{capability} complete record hash changed")
    try:
        if fixed:
            from autoeif.sampling_fixed_time import replay_fixed_time_report
            require(canonical(replay_fixed_time_report(report).to_dict()) == canonical(report),
                    "fixed-time complete replay changed")
        else:
            from autoeif.matrix_pipeline import replay_matrix_report
            replay_matrix_report(report)
    except (ValueError, TypeError, KeyError) as exc:
        raise RuntimeError(f"{capability} complete public replay failed: {exc}") from exc
    return report


def compare_capabilities(observed: dict, baseline: dict, label: str) -> None:
    require(set(observed) == {"fixed_time", "gaussian"}
            and canonical(observed) == canonical(baseline),
            f"{label} complete public capability records differ from source")


def public_capability_smoke(repo: Path, root: Path, python: Path, cli: Path,
                            env: dict[str, str]) -> dict:
    inputs = public_inputs()
    paths = {}
    for name in ("fixed_time_spec", "trajectory", "gaussian_spec", "gaussian_point"):
        paths[name] = root / f"{name}.json"
        paths[name].write_text(canonical(inputs[name]) + "\n", encoding="utf-8")
    records = {}
    # New console/replay processes start outside the checkout, including source
    # smoke. Installed replay explicitly uses that install's Python interpreter.
    with tempfile.TemporaryDirectory(prefix="autoeif-public-smoke-", dir="/tmp") as temporary:
        cwd = Path(temporary)
        require(not cwd.resolve().is_relative_to(repo.resolve()), "public smoke cwd is inside checkout")
        help_result = execute([str(cli), "fixed-time-interval", "--help"], cwd=cwd, env=env,
                              log=root / "fixed-time-help.log")
        help_text = " ".join(help_result.stdout.split())
        require("Exit 0 means" in help_text and "not formal verification" in help_text,
                "fixed-time exit-zero meaning is not documented")
        result = execute([str(cli), "fixed-time-interval", "--spec", str(paths["fixed_time_spec"]),
                          "--trajectory", str(paths["trajectory"]), "--alpha", inputs["alpha"]],
                         cwd=cwd, env=env, log=root / "fixed-time.log")
        records["fixed_time"] = public_record(json.loads(result.stdout), "fixed_time", inputs)
        saved = root / "fixed-time-record.json"
        saved.write_text(canonical(records["fixed_time"]) + "\n", encoding="utf-8")
        replay = execute([str(cli), "replay-fixed-time-interval", "--report", str(saved)],
                         cwd=cwd, env=env, log=root / "fixed-time-replay.log")
        replayed = public_record(json.loads(replay.stdout), "fixed_time", inputs)
        require(canonical(replayed) == canonical(records["fixed_time"]), "fixed-time CLI replay differs")
        (root / "fixed-time-replay.json").write_text(canonical(replayed) + "\n", encoding="utf-8")
        invalid = json.loads(canonical(inputs["fixed_time_spec"]))
        invalid["inference_request"] = {"mode": "anytime"}
        invalid_path = root / "fixed-time-anytime.json"
        invalid_path.write_text(canonical(invalid), encoding="utf-8")
        refused = execute([str(cli), "fixed-time-interval", "--spec", str(invalid_path),
                           "--trajectory", str(paths["trajectory"]), "--alpha", inputs["alpha"]],
                          cwd=cwd, env=env, log=root / "fixed-time-invalid.log", expected=2)
        require(not refused.stdout.strip() and "anytime" in refused.stderr.lower(),
                "anytime request was not refused with an error naming the mode")
        output = cwd / "gaussian-bundle"
        args = [str(cli), "derive-report", "--spec", str(paths["gaussian_spec"]),
                "--gaussian-point", str(paths["gaussian_point"]), "--format", "json"]
        gaussian = execute([*args, "--out-dir", str(output), "--bundle"], cwd=cwd, env=env,
                           log=root / "gaussian.log", expected=10)
        records["gaussian"] = public_record(json.loads(gaussian.stdout), "gaussian", inputs)
        require(canonical(json.loads((output / "report.json").read_text(encoding="utf-8")))
                == canonical(records["gaussian"]), "Gaussian saved report differs from stdout")
        (root / "gaussian-record.json").write_text(canonical(records["gaussian"]) + "\n", encoding="utf-8")
        replay_env = dict(env, PYTHON=str(python))
        replay = execute(["bash", str(output / "verify_matrix_bundle.sh")], cwd=cwd, env=replay_env,
                         log=root / "gaussian-replay.log")
        require("no formal proof is claimed" in replay.stdout, "Gaussian replay omitted proof boundary")
        strong = execute([*args, "--out-dir", str(cwd / "gaussian-strong-proof"), "--require-end-to-end"],
                         cwd=cwd, env=env, log=root / "gaussian-strong-proof.log", expected=23)
        require(canonical(public_record(json.loads(strong.stdout), "gaussian", inputs))
                == canonical(records["gaussian"])
                and "cannot be satisfied" in strong.stderr, "strong proof refusal changed or overclaimed evidence")
    (root / "capabilities.json").write_text(canonical(records) + "\n", encoding="utf-8")
    return records


def smoke(repo: Path, root: Path, python: Path, env: dict[str, str], *,
          installed: bool, proof_fingerprints: dict[str, str]) -> dict:
    root.mkdir()
    cwd = root / "run"
    cwd.mkdir()
    cli = python.parent / "autoeif"
    require(cli.is_file(), f"missing public console script: {cli}")
    probe = execute([str(python), "-I", "-B", "-c", PROBE,
                     "installed" if installed else "source", json.dumps(proof_fingerprints)],
                    cwd=cwd, env=env,
                    log=root / "probe.log")
    identity = json.loads(probe.stdout)
    (root / "probe.json").write_text(json.dumps(identity, indent=2, sort_keys=True),
                                    encoding="utf-8")
    module = Path(identity["module"])
    expected_root = python.parent.parent if installed else repo / "src"
    require(module.is_relative_to(expected_root),
            f"wrong package imported: {module}; expected under {expected_root}")
    for name, args in (("help", ["--help"]), ("list", ["list"])):
        execute([str(cli), *args], cwd=cwd, env=env, log=root / f"{name}.log")
    reports = {}
    for case in CASES:
        spec = (repo / SPEC_PATHS.get(case, f"examples/specs/{case}.json")).read_text(
            encoding="utf-8")
        output = cwd / case
        execute([str(cli), "derive-report", "--spec-json", spec, "--no-formal",
                 "--format", "json", "--out-dir", str(output)], cwd=cwd, env=env,
                log=root / f"{case}.log", expected=10)
        report = numerical_report(output / "report.json", case)
        reports[case] = report["candidate"]["sha256"]
    demo = cwd / "demo"
    execute([str(cli), "demo", "--example", "variance", "--no-formal",
             "--out-dir", str(demo)], cwd=cwd, env=env, log=root / "demo.log", expected=10)
    require(numerical_report(demo / "report.json", "variance")["candidate"]["sha256"]
            == reports["variance"], "packaged demo differs from typed variance spec")
    invalid = {"estimand": {"kind": "no_such_kind", "of": "Y"},
               "model": {"kind": "nonparametric", "observation": ["Y"]}}
    execute([str(cli), "derive-report", "--spec-json", json.dumps(invalid),
             "--out-dir", str(cwd / "invalid")], cwd=cwd, env=env,
            log=root / "invalid.log", expected=2)
    require(not (cwd / "invalid" / "report.json").exists(), "invalid spec produced a report")
    missing = cwd / "missing_lean"
    spec = (repo / "examples" / "specs" / "nonparametric_mean.json").read_text(encoding="utf-8")
    # Lean is a requirement: a formal run without it must fail with the prerequisite diagnostic (exit 15), not downgrade
    missing_run = execute([str(cli), "derive-report", "--spec-json", spec, "--format", "json",
                           "--out-dir", str(missing)], cwd=cwd, env=env,
                          log=root / "missing_lean.log", expected=15)
    require("requires lean" in (missing_run.stdout + missing_run.stderr).lower(),
            "missing Lean must fail with a prerequisite diagnostic")
    capabilities = public_capability_smoke(repo, root, python, cli, env)
    return {"identity": identity, "candidate_hashes": reports, "capability_records": capabilities}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--uv", default=os.environ.get("AUTOEIF_UV", "uv"))
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[1]
    source_python = repo / ".venv" / "bin" / "python"
    require(source_python.is_file(), "bootstrap the root .venv first")
    require((repo / "uv.lock").is_file(), "commit a reviewed uv.lock before this gate")
    uv_found = shutil.which(args.uv)
    require(uv_found is not None, "uv is required; set AUTOEIF_UV or --uv")
    uv = str(Path(uv_found).absolute())
    cache = repo / ".cache"
    require(not cache.is_symlink(), "refusing a symlinked project .cache")
    for name in ("uv", "uv-python"):
        require(not (cache / name).is_symlink(), f"refusing a symlinked .cache/{name}")
    cache.mkdir(exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="package-smoke-", dir=cache))
    print(f"Package gate evidence: {root}", flush=True)
    env = dict(os.environ)
    for key in list(env):
        if key.startswith("AUTOEIF_") or key in {
            "PYTHONPATH", "PYTHONHOME", "PYTHONOPTIMIZE", "VIRTUAL_ENV", "CONDA_PREFIX",
            "LEAN_PATH", "UV_PROJECT_ENVIRONMENT", "UV_PYTHON", "UV_PYTHON_INSTALL_DIR",
        }:
            env.pop(key)
    env.update({"PYTHONDONTWRITEBYTECODE": "1", "PYTHONNOUSERSITE": "1",
                "PYTHONHASHSEED": "0", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
                "UV_CACHE_DIR": str(cache / "uv"),
                "UV_PYTHON_INSTALL_DIR": str(cache / "uv-python"),
                "UV_PYTHON_DOWNLOADS": "never", "UV_NO_CONFIG": "true",
                "AUTOEIF_LEAN_BIN": str(root / "missing-lean"),
                "AUTOEIF_LEAN_PREBUILT": str(root / "missing-prebuilt"),
                "AUTOEIF_STATLEAN_SRC": str(root / "missing-source"),
                "AUTOEIF_LEAN_LOCAL_BUILD": str(root / "missing-oleans")})
    temporary = root / "tmp"
    temporary.mkdir()
    env["TMPDIR"] = str(temporary)
    summary = {"started_utc": datetime.now(timezone.utc).isoformat(),
               "root": str(root), "status": "RUNNING", "installs": {}}
    try:
        proof_fingerprints = checkout_proof_fingerprints(repo)
        summary["fixed_q_checkout_sha256"] = proof_fingerprints
        summary["installs"]["source"] = smoke(repo, root / "source", source_python,
                                               env, installed=False,
                                               proof_fingerprints=proof_fingerprints)
        requirements = root / "runtime-requirements.txt"
        execute([uv, "export", "--locked", "--no-dev", "--no-emit-project",
                 "--format", "requirements-txt", "--output-file", str(requirements)],
                cwd=repo, env=env, log=root / "export.log")
        dist = root / "dist"
        execute([uv, "build", "--wheel", "--sdist", "--python", str(source_python),
                 "--out-dir", str(dist), str(repo)], cwd=root, env=env,
                log=root / "build.log", timeout=900)
        for label, pattern in (("wheel", "*.whl"), ("sdist", "*.tar.gz")):
            artifacts = list(dist.glob(pattern))
            require(len(artifacts) == 1, f"expected exactly one {label}: {artifacts}")
            artifact = artifacts[0]
            environment = root / f"{label}-venv"
            python = environment / "bin" / "python"
            execute([uv, "venv", "--python", str(source_python), str(environment)],
                    cwd=root, env=env, log=root / f"{label}-venv.log")
            execute([uv, "pip", "install", "--python", str(python), "--require-hashes",
                     "-r", str(requirements)], cwd=root, env=env,
                    log=root / f"{label}-dependencies.log", timeout=900)
            execute([uv, "pip", "install", "--python", str(python), "--no-deps",
                     str(artifact)], cwd=root, env=env,
                    log=root / f"{label}-install.log", timeout=900)
            execute([uv, "pip", "check", "--python", str(python)], cwd=root, env=env,
                    log=root / f"{label}-dependency-check.log")
            observed = smoke(repo, root / label, python, env, installed=True,
                             proof_fingerprints=proof_fingerprints)
            observed["artifact_sha256"] = hashlib.sha256(artifact.read_bytes()).hexdigest()
            summary["installs"][label] = observed
            baseline = summary["installs"]["source"]
            require(observed["identity"]["versions"] == baseline["identity"]["versions"],
                    f"{label} dependency versions do not match the locked source environment")
            require(observed["candidate_hashes"] == baseline["candidate_hashes"],
                    f"{label} candidate hashes do not match the source baseline")
            compare_capabilities(observed["capability_records"], baseline["capability_records"], label)
        summary["status"] = "PASS"
        print("PASS: source, clean wheel, and clean sdist CLI/contracts agree; no formal claim.")
        return 0
    except Exception as exc:
        summary["status"] = "FAIL"
        summary["error"] = str(exc)
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1
    finally:
        summary["finished_utc"] = datetime.now(timezone.utc).isoformat()
        (root / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True),
                                           encoding="utf-8")
        retained = retain_evidence(repo, root, summary)
        print(f"Package gate retained records: {retained}", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
