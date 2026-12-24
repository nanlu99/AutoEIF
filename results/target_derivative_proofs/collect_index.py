"""Build per_case.csv and index.json from the archived raw outputs in raw/.

usage (from the repository root): python results/target_derivative_proofs/collect_index.py
Reads raw/<case>/ (written by the runs described in README.md) and the specification files of the repository; writes
per_case.csv and index.json next to this script. No Lean and no network are needed.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
RAW = HERE / "raw"
SPEC_DIR = ROOT / "experiments" / "module_replacement" / "data" / "ref_specs"

#: the 15 nonparametric benchmark targets with an automatic target-derivative proof, plus the constant target A01.
CASES_15 = ["A02_mean", "A03_second_moment", "A04_third_moment", "A05_variance", "A06_covariance", "A07_ratio_of_means",
            "A08_cdf_at_point", "A10_mar_mean", "A11_potential_outcome_mean", "A12_ate", "A13_iterated_mean",
            "B02_frangakis_mar_mean", "B03_frangakis_mar_mean_typed", "B07_reference_population_mean_discrete", "F01_bandit_h1"]
CONSTANT_CASE = "A01_constant"
ALL_CASES = [CONSTANT_CASE] + CASES_15
EXPECTED_SCOPE = {c: "PROVED_BOUNDED_SCORE_PATH_CLASS" for c in CASES_15}
EXPECTED_SCOPE[CONSTANT_CASE] = "PROVED_DECLARED_MODEL"
EXPECTED_ROUTE = {c: "expression_target_derivative_full_tangent" for c in CASES_15}
EXPECTED_ROUTE[CONSTANT_CASE] = "constant_functional_full_tangent"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def print_axioms_targets(certificate: Path) -> list[str]:
    return re.findall(r"^#print axioms (\S+)", certificate.read_text(encoding="utf-8"), flags=re.M)


def case_record(case: str) -> dict:
    d = RAW / case
    manifest = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    report = json.loads((d / "report.json").read_text(encoding="utf-8"))
    phases = json.loads((d / "phases.json").read_text(encoding="utf-8"))
    scope = manifest["proof_scope"]
    spec_file = SPEC_DIR / f"{case}.json"
    cert = d / "certificate.lean"
    expected = EXPECTED_SCOPE[case]
    exit_code = int((d / "exit_code.txt").read_text().strip())
    got = scope.get("functional_derivative_lean")
    ok = (manifest["verdict"] == "FORMALLY_VERIFIED" and exit_code == 0 and got == expected
          and manifest["proof_route"] == EXPECTED_ROUTE[case])
    request = report.get("target_derivative_request") or {}
    return {
        "case": case,
        "spec_file": spec_file.relative_to(ROOT).as_posix(),
        "spec_sha256": sha256(spec_file),
        "verdict": manifest["verdict"],
        "route": manifest["proof_route"],
        "functional_derivative_lean": got,
        "expected_functional_derivative_lean": expected,
        "statement_bound": scope.get("functional_derivative_statement_bound"),
        "certification_basis": scope.get("certification_basis"),
        "axiom_audit": scope.get("axiom_audit"),
        "axioms": manifest["axioms"],
        "target_derivative_request_status": request.get("status"),
        "theorem": manifest["theorem"],
        "type_witness_theorem": manifest["type_witness_theorem"],
        "print_axioms_targets": print_axioms_targets(cert),
        "certificate_file": cert.relative_to(ROOT).as_posix(),
        "certificate_sha256": sha256(cert),
        "certificate_sha256_in_manifest": manifest["certificate_sha256"],
        "candidate_sha256": manifest["candidate_sha256"],
        "autoeif_commit": manifest["autoeif_commit"],
        "lean_toolchain": manifest["lean_toolchain"],
        "exit_code": exit_code,
        "wall_seconds": float((d / "wall_seconds.txt").read_text().strip()),
        "lean_total_seconds": phases.get("lean_total"),
        "status": "PASS" if ok else "UNEXPECTED",
    }


def main() -> None:
    records = [case_record(c) for c in ALL_CASES]
    by_spec: dict[str, list[str]] = {}
    for r in records:
        if r["case"] in CASES_15:
            by_spec.setdefault(r["spec_sha256"], []).append(r["case"])
    shared = [sorted(v) for v in by_spec.values() if len(v) > 1]
    index = {
        "schema": "autoeif_target_derivative_proof_index_v1",
        "command": "python -m autoeif derive-report --spec <spec_file> --out-dir out --bundle --require-end-to-end "
                   "--prove-target-derivative",
        "cases": {r["case"]: r for r in records},
        "n_cases": len(records),
        "n_automatic_target_derivative_cases": len(CASES_15),
        "n_distinct_specs_among_the_15": len(by_spec),
        "cases_sharing_a_specification": shared,
    }
    (HERE / "index.json").write_text(json.dumps(index, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    cols = ["case", "spec_file", "spec_sha256", "verdict", "route", "functional_derivative_lean", "statement_bound",
            "theorem", "certificate_sha256", "candidate_sha256", "exit_code", "wall_seconds", "lean_total_seconds", "status"]
    with (HERE / "per_case.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        for r in records:
            w.writerow(r)
    print(f"wrote index.json and per_case.csv: {len(records)} cases, "
          f"{index['n_distinct_specs_among_the_15']} distinct specs among the 15, shared: {shared}")


if __name__ == "__main__":
    main()
