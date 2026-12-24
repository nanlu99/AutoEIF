#!/usr/bin/env python3
"""Adaptive-sampling example: two rounds, 16 histories, target 4/27.

Statement.  The observed
unit is a complete two-round history with one context, two actions and two
outcomes; the second-round assignment depends on the first-round history, the
assignment probabilities are known, and the conditional outcome law q(y | a) is
common to both rounds.  For two fixed target policies with values psi_1 and
psi_2 the target is psi_1^2 / psi_2.  At the specified distribution the target
is 4/27 (psi_1 = 1/3, psi_2 = 3/4).  The candidate assigns a value to each of
the 16 histories and satisfies both score equations exactly.

The script (1) recomputes everything independently with exact rationals from
the raw request (history probabilities, psi_1, psi_2, chain partials, the two
shared-kernel scores, the Riesz solve and the separately defined retained
derivative), (2) runs AutoEIF on ``adaptive_request.json`` and compares,
(3) optionally (``--lean``) requests the Lean certificate.  Exit code 0 only if
all checks pass.

    python examples/matrix_and_adaptive/run_adaptive_example.py --out-dir OUT [--lean]
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from fractions import Fraction as F
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common as C  # noqa: E402

EXPECTED_TARGET = F(4, 27)
EXPECTED_COMPONENTS = (F(1, 3), F(3, 4))
EXPECTED_PARTIALS = (F(8, 9), F(-16, 81))
REQUEST = C.HERE / "adaptive_request.json"


def independent(request: dict) -> dict:
    """Original definitions only: no autoeif import, no Gram/Riesz routine of AutoEIF."""
    law = request["law"]
    cells = [tuple(F(v) for v in row) for row in law["support"]]       # (x, a, y)
    mass = {c: F(m) for c, m in zip(cells, law["probs"])}
    definition = request["components"][0]["problem"]["sampling_design"]["policy"]["definition"]
    actions = [F(v) for v in definition["levels"]["action"]]
    outcomes = [F(v) for v in definition["levels"]["outcome"]]
    pa = {a: sum((m for (_, aa, _), m in mass.items() if aa == a), F(0)) for a in actions}
    q = {(a, y): mass[(F(0), a, y)] / pa[a] for a in actions for y in outcomes}   # one context
    mean = {a: sum((q[a, y] * y for y in outcomes), F(0)) for a in actions}
    var = {a: sum((q[a, y] * y * y for y in outcomes), F(0)) - mean[a] ** 2 for a in actions}
    eta = []
    for comp in request["components"]:
        row = comp["problem"]["sampling_design"]["policy"]["definition"]["target_policy"]["rows"][0]
        eta.append({a: F(p) for a, p in zip(actions, row["probabilities"])})
    psi = [sum((eta[k][a] * mean[a] for a in actions), F(0)) for k in range(2)]
    target = psi[0] ** 2 / psi[1]
    partials = [2 * psi[0] / psi[1], -psi[0] ** 2 / psi[1] ** 2]

    # known, history-dependent assignment pi_t(a | past) from the request (round 1 and round 2 rows)
    pi: dict[tuple, dict] = {}
    for row in definition["behavior"]:
        key = (row["round"], tuple(tuple(F(v) for v in c) for c in row["history"]))
        pi[key] = {a: F(p) for a, p in zip(actions, row["probabilities"])}
    pcells = [(F(0), a, y) for a in actions for y in outcomes]
    histories = list(product(pcells, repeat=2))
    assert len(histories) == 16

    def prob(h):
        p1 = pi[(1, ())][h[0][1]] * q[h[0][1], h[0][2]]
        p2 = pi[(2, (h[0],))][h[1][1]] * q[h[1][1], h[1][2]]
        return p1 * p2

    lik = [prob(h) for h in histories]
    # shared-kernel directions v_a(a', y) = 1{a'=a} (y - mean_a), scores S_a(h) = sum_t v_a(a_t, y_t)
    def score(a, h):
        return sum((t[2] - mean[a] for t in h if t[1] == a), F(0))

    scores = [[score(a, h) for h in histories] for a in actions]
    gram = [[sum((w * sa * sb for w, sa, sb in zip(lik, scores[i], scores[j])), F(0)) for j in range(2)]
            for i in range(2)]
    # action of the derivative along v_a: d psi_k = sum_a eta_k(a) Var_a(y);  d(psi) = partials . d psi_k
    d = [sum((partials[k] * eta[k][a] * var[a] for k in range(2)), F(0)) for a in actions]
    beta = [r[0] for r in C.solve_matrix_exact(gram, [[v] for v in d])]
    phi = [sum((beta[i] * scores[i][n] for i in range(2)), F(0)) for n in range(16)]
    # retained derivative: horizon average of eta(a_t)/pi_t(a_t | past) y_t - psi_k, chain-weighted
    retained = []
    for h in histories:
        total = F(0)
        for k in range(2):
            avg = (eta[k][h[0][1]] / pi[(1, ())][h[0][1]] * h[0][2]
                   + eta[k][h[1][1]] / pi[(2, (h[0],))][h[1][1]] * h[1][2]) / 2 - psi[k]
            total += partials[k] * avg
        retained.append(total)
    return {"psi": psi, "target": target, "partials": partials, "gram_in_score_basis": gram,
            "history_probabilities": lik, "candidate": phi, "retained": retained,
            "pairings": [sum((w * p * s for w, p, s in zip(lik, phi, scores[i])), F(0)) for i in range(2)],
            "retained_pairings": [sum((w * p * s for w, p, s in zip(lik, retained, scores[i])), F(0))
                                  for i in range(2)],
            "actions_of_derivative": d, "candidate_mean": sum((w * p for w, p in zip(lik, phi)), F(0)),
            "retained_mean": sum((w * p for w, p in zip(lik, retained)), F(0)),
            "histories": [[[str(v) for v in cell] for cell in h] for h in histories]}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--lean", action="store_true",
                    help="also request the opt-in conditional Lean certificate (needs the pinned Lean environment)")
    args = ap.parse_args(argv)
    out: Path = args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    from autoeif.system_request import solve_request

    request = json.loads(REQUEST.read_text(encoding="utf-8"))
    checks = C.Checks()
    print("ADAPTIVE EXAMPLE (composed policy values under adaptive sampling)")
    print("request:", REQUEST.name, "sha256", C.sha256_file(REQUEST))

    print("independent exact-rational recomputation (fractions only):")
    ind = independent(request)
    checks.expect("independent psi_1, psi_2 == 1/3, 3/4", tuple(ind["psi"]) == EXPECTED_COMPONENTS,
                  str([str(v) for v in ind["psi"]]))
    checks.expect("independent target psi_1^2/psi_2 == 4/27", ind["target"] == EXPECTED_TARGET, str(ind["target"]))
    checks.expect("independent chain partials == [8/9, -16/81]", tuple(ind["partials"]) == EXPECTED_PARTIALS)
    checks.expect("16 histories, probabilities sum to 1", len(ind["candidate"]) == 16
                  and sum(ind["history_probabilities"]) == 1)
    checks.expect("independent candidate: mean 0 and both score pairings equal the derivative actions",
                  ind["candidate_mean"] == 0 and ind["pairings"] == ind["actions_of_derivative"])
    checks.expect("independent retained derivative: mean 0 and the same two pairings",
                  ind["retained_mean"] == 0 and ind["retained_pairings"] == ind["actions_of_derivative"])
    checks.expect("candidate differs from the retained derivative (a different function)",
                  ind["candidate"] != ind["retained"])

    print("AutoEIF run (solve_request, family predictable_functional):")
    scratch = tempfile.TemporaryDirectory(prefix="autoeif-adaptive-")
    report = solve_request(request, scratch.name, skip_formal=not args.lean)
    ev = report["evidence"]
    checks.expect("AutoEIF status is a pass status",
                  report["status"] in (("CONDITIONAL_CERTIFICATE",) if args.lean else ("NUMERICALLY_VERIFIED_ONLY",)),
                  report["status"])
    checks.expect("AutoEIF target == 4/27", F(ev["target"]) == EXPECTED_TARGET, ev["target"])
    values = tuple(F(c["experiment"]["target"]) for c in ev["components"])
    checks.expect("AutoEIF component values == 1/3, 3/4", values == EXPECTED_COMPONENTS)
    checks.expect("AutoEIF chain partials == [8/9, -16/81]",
                  tuple(F(v) for v in ev["partials"]) == EXPECTED_PARTIALS, str(ev["partials"]))
    rep = ev["representation"]
    cand = [F(v) for v in rep["candidate"]]
    checks.expect("AutoEIF candidate has 16 history values", len(cand) == 16)
    checks.expect("AutoEIF candidate == independent candidate on all 16 histories", cand == ind["candidate"])
    checks.expect("AutoEIF retained derivative == independent retained derivative",
                  [F(v) for v in ev["retained_derivative"]] == ind["retained"])
    checks.expect("AutoEIF: both score equations hold exactly (residuals 0)",
                  all(F(v) == 0 for v in rep["pairing_residuals"]) and F(rep["candidate_mean"]) == 0,
                  str(rep["pairing_residuals"]))
    checks.expect("AutoEIF: retained-derivative pairing residuals 0",
                  all(F(v) == 0 for v in ev["retained_derivative_pairing_residuals"]))
    scope = report["scope"]
    checks.expect("scope: finite-horizon experiment; tangent DECLARED; no asymptotic/CLT/CI claim",
                  scope["finite_horizon_experiment"] is True and scope["tangent_connection"] == "DECLARED"
                  and scope["sequential_asymptotic_efficiency_established"] is False
                  and scope["clt_established"] is False and scope["ci_validity_established"] is False)
    if args.lean:
        formal = report["formal"]
        checks.expect("Lean: all six acceptance gates true", bool(formal.get("checks")) and all(formal["checks"].values()),
                      json.dumps(formal.get("checks"), sort_keys=True))
        checks.expect("Lean: only standard axioms (no sorryAx)",
                      "sorryAx" not in formal["runner"]["axioms"], str(formal["runner"]["axioms"]))
    else:
        checks.expect("Lean not requested (opt-in): formal record is SKIPPED",
                      report["formal"]["status"] == "SKIPPED" and report["formal"]["accepted"] is False)

    summary = {
        "example": "adaptive", "lean_requested": args.lean, "status": report["status"],
        "target_value": ev["target"], "component_values": [str(v) for v in values],
        "chain_partials": ev["partials"], "history_order": ind["histories"],
        "candidate_16_histories": [str(v) for v in cand],
        "retained_derivative_16_histories": [str(v) for v in ind["retained"]],
        "gram_kernel_basis": ev["components"][0]["experiment"]["gram"],
        "request_sha256": C.sha256_file(REQUEST), "formal_status": report["formal"].get("status"),
        "scope": scope, "verification": checks.as_dict()}
    C.dump_json(out / "adaptive_summary.json", C.scrub_obj(summary))
    C.dump_json(out / "adaptive_public_report.json", C.scrub_obj(report))
    names = C.copy_leaf(Path(report["artifact_dir"]), out / "autoeif_leaf")
    scratch.cleanup()
    print("AutoEIF leaf files:", ", ".join(names))

    print(f"target value : {ev['target']}  (psi_1, psi_2 = {values[0]}, {values[1]})")
    print("candidate on the 16 histories (cell order (a,y) in [(2,-1),(2,2),(5,-1),(5,2)], round-1 cell major):")
    print("  " + ", ".join(str(v) for v in cand))
    print("report status:", report["status"], "| formal:", report["formal"].get("status"))
    if args.lean:
        print("proof scope  :", json.dumps(C.scrub_obj(report["formal"].get("scope")), sort_keys=True))
    print("RESULT:", "PASS" if checks.passed else "FAIL")
    return 0 if checks.passed else 1


if __name__ == "__main__":
    sys.exit(main())
