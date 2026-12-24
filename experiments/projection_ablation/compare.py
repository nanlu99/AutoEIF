"""Compare the M3-off runs with the M3-on baseline.

usage (from the shipped data, no run directory needed):
    python experiments/projection_ablation/compare.py [--csv data/M3_off_per_case.csv] [--out OUT_DIR]
        reads the shipped data/M3_off_per_case.csv, prints the per-case table and the summary, and with --out writes OUT_DIR/RESULT_from_csv.md.
        It reproduces the summary lines and the first nine columns of every row of results/RESULT.md. Two things of RESULT.md are NOT in the
        CSV: the column "first warning/error" and the two candidate_sha lines of the summary (they come from the run summaries); the column is
        omitted and the two lines are replaced by one line marked "not in the CSV".  All 35 cases are in the CSV.
usage (from system run summaries, to produce the CSV and RESULT.md in the first place):
    python experiments/projection_ablation/compare.py DATA_DIR RUNS_DIR OUT_DIR

DATA_DIR  experiments/module_replacement/data   (ref_specs/, E_per_case.csv = M3 on, ref_runs/<case>/summary.json)
RUNS_DIR  directory with one <case>/summary.json per reference specification, written by d_kernel_run with AUTOEIF_M3_OFF=1
OUT_DIR   receives M3_off_per_case.csv and RESULT.md

Needs no kernel and no Lean: it only reads stored summaries.
"""
import csv
import json
import sys
from pathlib import Path

# Reference specifications whose model declares a restricted tangent space; all others are nonparametric (full tangent space).
RESTRICTED = {
    "A15_score_span_mean", "A16_factorized_known_propensity", "C02_cox_beta_score_operator",
    "F02_finite_h2_mdp", "F03_finite_h3_mdp", "F04_infinite_discounted",
}


def trunc(s, n=200):
    s = " ".join(str(s).split())
    return s if len(s) <= n else s[: n - 3] + "..."


def load(p):
    try:
        return json.loads(Path(p).read_text())
    except Exception:  # noqa: BLE001
        return None


def names(rs):
    return ", ".join(x["case"] for x in rs) or "none"


def summary_lines(rows, sha_lines):
    """The '## Summary' block of RESULT.md (rows: dicts with case, status, on_certified, off_certified, changed, ...)."""
    ok = [r for r in rows if r["status"] == "OK"]
    missing = [r["case"] for r in rows if r["status"] != "OK"]
    changed = [r for r in ok if r["changed"]]
    cert_to_not = [r for r in changed if r["on_certified"] == "True" and r["off_certified"] != "True"]
    not_to_cert = [r for r in changed if r["on_certified"] != "True" and r["off_certified"] == "True"]
    return ["", "## Summary", "",
            f"- Complete: {len(ok)} / {len(rows)}",
            f"- Missing: {', '.join(missing) or 'none'}",
            f"- Unchanged (certified, verdict, route all equal to M3-on): {len(ok) - len(changed)}",
            f"- Changed: {len(changed)} ({names(changed)})",
            f"- Certified in M3-on -> not certified in M3-off: {names(cert_to_not)}",
            f"- Not certified in M3-on -> certified in M3-off: {names(not_to_cert)}",
            *sha_lines, ""]


def shipped_rows(path):
    """Rows from the shipped data/M3_off_per_case.csv (same keys as the rows main() builds from run summaries)."""
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            done = r["m3_off_certified"] != ""
            rows.append({"case": r["case"], "tangent_class": r["tangent_class"], "on_certified": r["m3_on_certified"],
                         "on_verdict": r["m3_on_verdict"], "on_route": r["m3_on_route"], "off_certified": r["m3_off_certified"],
                         "off_verdict": r["m3_off_verdict"], "off_route": r["m3_off_route"],
                         "changed": r["changed"] == "1", "status": "OK" if done else "MISSING"})
    return rows


def table_lines(rows):
    """Per-case table: the first nine columns of RESULT.md (the tenth, the first warning/error, is not in the CSV)."""
    L = ["| case | tangent class | M3 on: certified | M3 on: verdict | M3 on: route | M3 off: certified | M3 off: verdict | M3 off: route | changed? |",
         "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        off = [r["off_certified"], r["off_verdict"], r["off_route"]] if r["status"] == "OK" else ["MISSING"] * 3
        L.append("| " + " | ".join([r["case"], r["tangent_class"], r["on_certified"], r["on_verdict"], r["on_route"], *off,
                                    ("yes" if r["changed"] else "no") if r["status"] == "OK" else "MISSING"]) + " |")
    return L


def projection_table(rows):
    """The projection-off table: certificates with projection on / off by the tangent situation of the unprojected candidate.
    FULL = full tangent space; restricted and unchanged = candidate already in the tangent space; restricted and changed = outside it."""
    groups = [("Full tangent space, including unrestricted histories", lambda r: r["tangent_class"] == "FULL"),
              ("In T under a restriction", lambda r: r["tangent_class"] == "RESTRICTED" and not r["changed"]),
              ("Outside T", lambda r: r["tangent_class"] == "RESTRICTED" and r["changed"])]
    L = ["| candidate before projection | cases | certificates, projection on | certificates, projection off | which |", "|---|---|---|---|---|"]
    tot = [0, 0, 0]
    for label, f in groups:
        g = [r for r in rows if f(r)]
        on = sum(r["on_certified"] == "True" for r in g)
        off = sum(r["off_certified"] == "True" for r in g)
        tot = [tot[0] + len(g), tot[1] + on, tot[2] + off]
        L.append(f"| {label} | {len(g)} | {on} | {off} | {', '.join(r['case'] for r in g) if len(g) <= 6 else '(all other cases)'} |")
    L.append(f"| Total | {tot[0]} | {tot[1]} | {tot[2]} | |")
    return L


def from_shipped(csv_path, out=None):
    rows = shipped_rows(csv_path)
    L = ["# M3 removed (no model): result rebuilt from data/M3_off_per_case.csv", ""] + table_lines(rows)
    L += summary_lines(rows, sha_lines=["- candidate_sha lines: not in the CSV (they come from the run summaries; see results/RESULT.md)"])
    L += ["## Projection on / off", ""] + projection_table(rows) + [""]
    text = "\n".join(L) + "\n"
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        (out / "RESULT_from_csv.md").write_text(text)
    return text


def main():
    argv = sys.argv[1:]
    if len(argv) != 3 or argv[0].startswith("--"):
        # default: from the shipped CSV (no run directory)
        import argparse
        ap = argparse.ArgumentParser(description="rebuild the M3-removed result from the shipped data/M3_off_per_case.csv")
        ap.add_argument("--csv", type=Path, default=Path(__file__).resolve().parent / "data" / "M3_off_per_case.csv")
        ap.add_argument("--out", type=Path)
        a = ap.parse_args(argv)
        print(from_shipped(a.csv, a.out), end="")
        return
    data, runs, out = (Path(a) for a in argv)
    out.mkdir(parents=True, exist_ok=True)
    with open(data / "E_per_case.csv", newline="") as f:
        base = {r["case"]: r for r in csv.DictReader(f)}
    # the 35 reference specifications: the files of data/ref_specs without "__" in the name
    cases = sorted(p.stem for p in (data / "ref_specs").glob("*.json") if "__" not in p.stem)
    rows = []
    for c in cases:
        b = base[c]
        s = load(runs / c / "summary.json")
        r = {"case": c, "tangent_class": "RESTRICTED" if c in RESTRICTED else "FULL",
             "on_certified": b["certified"], "on_verdict": b["verdict"], "on_route": b["route"],
             "on_sha": (load(data / "ref_runs" / c / "summary.json") or {}).get("candidate_sha", "NA")}
        if s is None or s.get("complete") is not True:
            r.update(status="MISSING", off_certified="", off_verdict="", off_route="", off_sha="", changed="", msg="")
        else:
            w = s.get("warnings") or []
            msg = ("ERROR: " + s["error"]) if s.get("error") else (w[0] if w else "")
            r.update(status="OK", off_certified=str(s.get("certified")), off_verdict=s.get("verdict"),
                     off_route=s.get("route"), off_sha=s.get("candidate_sha"), msg=trunc(msg))
            r["changed"] = (r["on_certified"] != r["off_certified"] or r["on_verdict"] != r["off_verdict"]
                            or r["on_route"] != r["off_route"])
        rows.append(r)

    ok = [r for r in rows if r["status"] == "OK"]
    sha_diff_cert = [r for r in ok if r["off_certified"] == "True" and r["off_sha"] != r["on_sha"]]
    sha_diff_nochange = [r for r in ok if not r["changed"] and r["off_sha"] != r["on_sha"]]

    with open(out / "M3_off_per_case.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["case", "tangent_class", "m3_on_certified", "m3_on_verdict", "m3_on_route",
                    "m3_off_certified", "m3_off_verdict", "m3_off_route", "changed"])
        for r in rows:
            w.writerow([r["case"], r["tangent_class"], r["on_certified"], r["on_verdict"], r["on_route"],
                        r["off_certified"], r["off_verdict"], r["off_route"],
                        "" if r["changed"] == "" else int(r["changed"])])

    L = ["# M3 removed (no model): result", "",
         "System run on the 35 reference specifications with module M3 bypassed (`AUTOEIF_M3_OFF=1`), compared with the M3-on runs "
         "(`data/E_per_case.csv`, `data/ref_runs/<case>/summary.json`).", "",
         "| case | tangent class | M3 on: certified | M3 on: verdict | M3 on: route | M3 off: certified | M3 off: verdict | M3 off: route | changed? | first warning/error (changed cases) |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if r["status"] != "OK":
            L.append(f"| {r['case']} | {r['tangent_class']} | {r['on_certified']} | {r['on_verdict']} | {r['on_route']} | MISSING | MISSING | MISSING | MISSING |  |")
            continue
        msg = r["msg"].replace("|", "/") if r["changed"] else ""
        L.append(f"| {r['case']} | {r['tangent_class']} | {r['on_certified']} | {r['on_verdict']} | {r['on_route']} | "
                 f"{r['off_certified']} | {r['off_verdict']} | {r['off_route']} | {'yes' if r['changed'] else 'no'} | {msg} |")
    L += summary_lines(rows, sha_lines=[
        f"- candidate_sha differs from baseline in an unchanged case: {names(sha_diff_nochange)}",
        f"- Certified in M3-off with candidate_sha different from baseline: {names(sha_diff_cert)}"])
    (out / "RESULT.md").write_text("\n".join(L) + "\n")
    print("\n".join(L[-10:]))


if __name__ == "__main__":
    main()
