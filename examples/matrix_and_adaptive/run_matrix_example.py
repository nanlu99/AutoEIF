#!/usr/bin/env python3
"""Matrix example: fixed-rank Gaussian mean, 2x2 rank one.

Statement.  Y is a fully
observed 2x2 Gaussian matrix with rank-one mean M and known covariance of its
row-wise vectorization (diagonal 2, off-diagonal 1).  Target

    psi(M) = tr(M M^T) + M_11^2 / M_22        (M_22 != 0),

evaluated at M = [[1, 2], [3, 6]].  Stated values: psi = 301/6 and

    phi(Y) = -355/108 (Y11-1) + 1471/216 (Y12-2)
             + 2551/324 (Y21-3) + 7151/648 (Y22-6).

The script (1) recomputes everything independently with exact rationals
(formula phi = J B (B^T S^-1 B)^-1 B^T S^-1 vec(Y-M)), (2) runs AutoEIF on
``matrix_request.json`` and compares, (3) checks the eight recorded
Gaussian-moment checks and the finite-difference path residuals, and (4)
optionally (``--lean``) requests the Lean certificate.  Exit code 0 only if all
checks pass.

    python examples/matrix_and_adaptive/run_matrix_example.py --out-dir OUT [--lean]
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from copy import deepcopy
from fractions import Fraction as F
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common as C  # noqa: E402

EXPECTED_TARGET = F(301, 6)
EXPECTED_JACOBIAN = (F(7, 3), F(4), F(6), F(431, 36))
EXPECTED_COEFFS = (F(-355, 108), F(1471, 216), F(2551, 324), F(7151, 648))
EXPECTED_CHECKS = (
    "actual_candidate_matches_coefficients", "all_tangent_derivative_pairings", "candidate_centered",
    "candidate_in_score_span", "finite_gaussian_second_moments", "retained_derivative_centered",
    "retained_derivative_matches_independent_target_jacobian", "score_adjoint_gaussian_moments")
REQUEST = C.HERE / "matrix_request.json"


def independent(request: dict) -> dict:
    """The stated formula with Fractions only (no autoeif import)."""
    mean = [[F(v) for v in row] for row in request["point"]["mean"]]
    sigma = [[F(v) for v in row] for row in request["model"]["known_covariance"]]
    (m00, m01), (m10, m11) = mean
    assert m00 * m11 == m01 * m10 and m00 != 0 and m11 != 0
    psi = m00**2 + m01**2 + m10**2 + m11**2 + m00**2 / m11
    # gradient of psi in vec(M) = (M00, M01, M10, M11)
    jac = [2 * m00 + 2 * m00 / m11, 2 * m01, 2 * m10, 2 * m11 - m00**2 / m11**2]
    # chart M = [[A, R], [S, S R / A]], free entries (A, R, S) = (M00, M01, M10)
    basis = [[F(1), F(0), F(0)], [F(0), F(1), F(0)], [F(0), F(0), F(1)],
             [-m10 * m01 / m00**2, m10 / m00, m01 / m00]]
    bt = C.transpose(basis)
    sigma_inv = C.solve_matrix_exact(sigma, [[F(int(i == j)) for j in range(4)] for i in range(4)])
    info = C.matmul(C.matmul(bt, sigma_inv), basis)
    # coefficients c = J B info^-1 B^T Sigma^-1
    jb = C.matmul([jac], basis)
    w = C.solve_matrix_exact(info, C.transpose(jb))      # info^-1 (J B)^T
    coeffs = C.matmul(C.matmul(C.transpose(w), bt), sigma_inv)[0]
    return {"target": psi, "jacobian": jac, "coefficients": coeffs}


def path_checks(request: dict, evidence: dict) -> list[dict]:
    """Original-target central differences along three rank-preserving chart directions."""
    from autoeif.system_request import _gaussian

    contract = evidence["coefficient_contract"]
    a, r, s = (F(v) for v in evidence["chart"]["point_coordinates"])
    rows = []
    for direction in range(evidence["chart"]["dimension"]):
        expected = F(contract["derivative_on_chart"][0][direction])
        for eps in (F(1, 100), F(1, 1000)):
            values = []
            for sign in (-1, 1):
                point = [a, r, s]
                point[direction] += sign * eps
                aa, rr, ss = point
                changed = deepcopy(request)
                changed["point"]["mean"] = [[str(aa), str(rr)], [str(ss), str(ss * rr / aa)]]
                values.append(F(_gaussian(changed).to_dict()["target_value"][0]))
            slope = (values[1] - values[0]) / (2 * eps)
            rows.append({"direction": direction, "epsilon": str(eps),
                         "original_target_central_difference": str(slope),
                         "compiled_derivative": str(expected), "residual": str(slope - expected)})
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--lean", action="store_true",
                    help="also request the conditional Lean certificate (needs the pinned Lean environment)")
    args = ap.parse_args(argv)
    out: Path = args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    from autoeif.system_request import solve_request

    request = json.loads(REQUEST.read_text(encoding="utf-8"))
    checks = C.Checks()
    print("MATRIX EXAMPLE (rank-constrained matrix means)")
    print("request:", REQUEST.name, "sha256", C.sha256_file(REQUEST))

    print("independent exact-rational recomputation (fractions only):")
    ind = independent(request)
    checks.expect("independent target == 301/6", ind["target"] == EXPECTED_TARGET, str(ind["target"]))
    checks.expect("independent Jacobian == [7/3, 4, 6, 431/36]", tuple(ind["jacobian"]) == EXPECTED_JACOBIAN,
                  str([str(v) for v in ind["jacobian"]]))
    checks.expect("independent coefficients == stated", tuple(ind["coefficients"]) == EXPECTED_COEFFS,
                  str([str(v) for v in ind["coefficients"]]))

    print("AutoEIF run (solve_request, family lowrank_gaussian):")
    scratch = tempfile.TemporaryDirectory(prefix="autoeif-matrix-")
    report = solve_request(request, scratch.name, skip_formal=not args.lean)
    evidence = report["evidence"]
    checks.expect("AutoEIF status is a pass status",
                  report["status"] in (("CONDITIONAL_CERTIFICATE",) if args.lean else ("NUMERICALLY_VERIFIED_ONLY",)),
                  report["status"])
    target = [F(v) for v in evidence["target_value"]]
    coeffs = tuple(F(v) for v in evidence["coefficient_contract"]["candidate_coefficients"][0])
    jac = tuple(F(v) for v in evidence["coefficient_contract"]["target_jacobian"][0])
    checks.expect("AutoEIF target == 301/6", target == [EXPECTED_TARGET], str(target[0]))
    checks.expect("AutoEIF Jacobian == [7/3, 4, 6, 431/36]", jac == EXPECTED_JACOBIAN)
    checks.expect("AutoEIF coefficients == stated (-355/108, 1471/216, 2551/324, 7151/648)",
                  coeffs == EXPECTED_COEFFS, str([str(v) for v in coeffs]))
    checks.expect("AutoEIF == independent recomputation", coeffs == tuple(ind["coefficients"]))
    checks.expect("eight recorded Gaussian-moment checks, all true",
                  sorted(evidence["checks"]) == sorted(EXPECTED_CHECKS) and all(evidence["checks"].values()),
                  f"{sum(evidence['checks'].values())}/{len(evidence['checks'])}")
    checks.expect("rank-one chart has three local coordinates", evidence["chart"]["dimension"] == 3)

    rows = path_checks(request, evidence)
    decreasing = all(abs(F(rows[2 * d + 1]["residual"])) <= abs(F(rows[2 * d]["residual"])) for d in range(3))
    checks.expect("finite-difference residuals decrease under step refinement (3 directions x 2 radii)",
                  decreasing and len(rows) == 6)

    scope = report["scope"]
    checks.expect("scope: tangent is DECLARED, no model-tangent theorem, no CLT/CI claim",
                  scope["tangent_connection"] == "DECLARED"
                  and scope["statistical_model_tangent_kernel_proved"] is False
                  and scope["clt_established"] is False and scope["ci_validity_established"] is False)
    if args.lean:
        formal = report["formal"]
        checks.expect("Lean: all six acceptance gates true", bool(formal.get("checks")) and all(formal["checks"].values()),
                      json.dumps(formal.get("checks"), sort_keys=True))
        checks.expect("Lean: only standard axioms (no sorryAx)",
                      "sorryAx" not in formal["runner"]["axioms"], str(formal["runner"]["axioms"]))
    else:
        checks.expect("Lean not requested: formal record is SKIPPED",
                      report["formal"]["status"] == "SKIPPED" and report["formal"]["accepted"] is False)

    summary = {
        "example": "matrix", "lean_requested": args.lean, "status": report["status"],
        "target_value": str(target[0]), "jacobian": [str(v) for v in jac],
        "eif_coefficients_row_major_Y11_Y12_Y21_Y22": [str(v) for v in coeffs],
        "eight_checks": evidence["checks"], "path_checks": rows,
        "request_sha256": C.sha256_file(REQUEST),
        "formal_status": report["formal"].get("status"), "scope": scope,
        "verification": checks.as_dict()}
    C.dump_json(out / "matrix_summary.json", C.scrub_obj(summary))
    C.dump_json(out / "matrix_public_report.json", C.scrub_obj(report))
    names = C.copy_leaf(Path(report["artifact_dir"]), out / "autoeif_leaf")
    scratch.cleanup()
    print("AutoEIF leaf files:", ", ".join(names))

    print(f"target value : {target[0]}")
    print("EIF coefficients on (Y11-1, Y12-2, Y21-3, Y22-6): " + ", ".join(str(v) for v in coeffs))
    print("report status:", report["status"], "| formal:", report["formal"].get("status"))
    if args.lean:
        print("proof scope  :", json.dumps(C.scrub_obj(report["formal"].get("scope")), sort_keys=True))
    print("RESULT:", "PASS" if checks.passed else "FAIL")
    return 0 if checks.passed else 1


if __name__ == "__main__":
    sys.exit(main())
