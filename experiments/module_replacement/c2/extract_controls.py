"""Build the archived records of the C2 controls (no model, no kernel call) from a work directory of c2run.py output.

usage:  extract_controls.py original SRC_DIR OUT_DIR [C01_RUNS_DIR]
          SRC_DIR holds run 1: controls_manifest.json, controls_results.json, pc_results.json, excluded_cases.json,
          runs/<key>.<mode>.json, injections/<key>.json (the files written by c2run.py and its aggregation);
          C01_RUNS_DIR (optional) = runs/ of the separate batch of case C01 (its positive-control records pc.*.json)
        extract_controls.py rerun WORK_C2_DIR LABELS_CSV OUT_DIR
          WORK_C2_DIR = $MR_WORK/c2 of run 2 (runs/ and injections/); LABELS_CSV = the archived controls_results.csv of
          run 1, from which the label of every control key is taken (the label is a property of the injected formula and was decided by an
          independent judge of run 1, not by the system that is re-run).
Writes controls_results.csv, controls_manifest.csv, centring_fallback.csv, positive_control.csv, raw_runs.jsonl.gz, injections.jsonl.gz and
judge_records.jsonl.gz (the independent judge records that decided the labels of the control keys) into OUT_DIR
(run 2: the same names with the prefix `rerun_`). Cluster paths are removed from every string."""
import csv
import gzip
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from classify import delivered, flags, stage  # noqa: E402

FAMILY = {"control": "catalogued_incorrect", "exp1_wrong": "earlier_incorrect_answer", "mutation": "alteration", "extra": "additional",
          "refbridge": "reference_arrangement"}
IN_208 = ("control", "exp1_wrong", "mutation", "extra")
PATH = re.compile(r"/n/[A-Za-z0-9_.@+=~-]+(?:/[A-Za-z0-9_.@+=~-]+)*")
E2E15 = ["A02_mean", "A03_second_moment", "A04_third_moment", "A05_variance", "A06_covariance", "A07_ratio_of_means", "A08_cdf_at_point",
         "A10_mar_mean", "A11_potential_outcome_mean", "A12_ate", "A13_iterated_mean", "B02_frangakis_mar_mean",
         "B03_frangakis_mar_mean_typed", "B07_reference_population_mean_discrete", "F01_bandit_h1"]


def scrub(o):
    if isinstance(o, str):
        return PATH.sub(lambda m: "<path>/" + m.group(0).rsplit("/", 1)[-1], o)
    if isinstance(o, list):
        return [scrub(x) for x in o]
    if isinstance(o, dict):
        return {k: scrub(v) for k, v in o.items()}
    return o


def yn(b):
    return "yes" if b else "no"


def eq_str(r):
    e = (r.get("equals_reference") or {}).get("equal")
    return {True: "equal", False: "not_equal", None: "undecided"}[e] if r.get("equals_reference") is not None else "not_evaluated"


def result_row(key, case, group, name, category, label, mode, r, excluded, source):
    cert = bool(r.get("certified")) and r.get("verdict") == "FORMALLY_VERIFIED"
    st = stage(r, mode)
    return {"source": source, "key": key, "case": case, "family": FAMILY[group], "group": group, "control_name": name,
            "error_category": category or "", "mode": mode, "label": label,
            "counted_in_208": yn(label == "wrong" and group in IN_208 and not excluded),
            "verdict": r.get("verdict"), "certified": yn(cert), "positive_verdict_delivered": yn(delivered(r)),
            "equality_with_reference": eq_str(r), "catching_stage": "none (certified)" if st == "certified" else st,
            "all_flagging_stages": ";".join(flags(r, mode)), "e2e_status": r.get("e2e_status") or "",
            "formal_status": r.get("formal_status") or "", "lean_ran": yn(r.get("formal_status") != "UNAVAILABLE"),
            "centring_inexpressible": yn(r.get("centring_inexpressible")), "case_excluded_by_positive_control": yn(excluded),
            "seconds": round(r.get("seconds") or 0, 1)}


def centring_rows(runs, cases, inj_dir, source):
    def cert(r):
        return bool(r) and r.get("certified") and r.get("verdict") == "FORMALLY_VERIFIED" and (r.get("equals_reference") or {}).get("equal") is True
    out = []
    for c in cases:
        row = {"source": source, "case": c}
        have = False
        validated = True
        for suf in ("c1", "cp"):
            if not (inj_dir / f"{c}.{suf}.json").exists():
                row.update({f"{suf}_certified": "", f"{suf}_verdict": "", f"{suf}_flagging_stages": ""})
                continue
            have = True
            r = runs.get((f"{c}.{suf}", "default"))
            ok = cert(r)
            validated = validated and ok
            row.update({f"{suf}_certified": yn(ok) if r else "no_record", f"{suf}_verdict": (r or {}).get("verdict", ""),
                        f"{suf}_flagging_stages": ";".join(flags(r, "default")) if r else ""})
        if have:
            row["centring_validated"] = yn(validated)
            out.append(row)
    return out


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def dump_jsonl(path, items):
    with gzip.GzipFile(path, "wb", mtime=0) as g:
        for it in items:
            g.write((json.dumps(scrub(it), sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8"))


def load_runs(runs_dir):
    runs = {}
    for p in sorted(runs_dir.glob("*.json")):
        m = re.match(r"(.+)\.(default|e2e)\.json$", p.name)
        if m:
            runs[(m.group(1), m.group(2))] = json.loads(p.read_text())
    return runs


def c01_positive_rows(c01_runs):
    """Positive-control records of case C01 (runs of a separate batch)."""
    ref = json.loads((c01_runs / "C01_cox_beta_ift.none.default.json").read_text())
    rows = []
    for p in sorted(c01_runs.glob("pc.*.json")):
        _, var, mode = p.name[:-5].split(".")
        r = json.loads(p.read_text())
        rows.append({"source": "original_C01_batch", "case": "C01_cox_beta_ift", "variant": var, "mode": mode, "verdict": r.get("verdict"),
                     "certified": yn(r.get("certified")), "candidate_sha_equals_unchanged_kernel": yn(r.get("candidate_sha") == ref.get("candidate_sha")),
                     "certificate_sha_equals_unchanged_kernel": yn(r.get("certificate_sha256") == ref.get("certificate_sha256")),
                     "case_excluded_by_positive_control": "no"})
    return rows


def original(src, out, c01_runs=None):
    man = json.loads((src / "controls_manifest.json").read_text())
    res = json.loads((src / "controls_results.json").read_text())
    excl = json.loads((src / "excluded_cases.json").read_text())
    runs = load_runs(src / "runs")
    byk = {m["key"]: m for m in man}
    rows = []
    for x in res:
        m = byk[x["key"]]
        r = runs[(x["key"], x["mode"])]
        row = result_row(x["key"], x["case"], x["group"], x["name"], x["category"], x["label"], x["mode"], r, x["case"] in excl, "original")
        # cross-check against the aggregation of the original run
        assert row["verdict"] == x["verdict"] and row["certified"] == yn(x["certified"]) and row["catching_stage"] == ("none (certified)" if x["first"] == "certified" else x["first"]), x["key"]
        rows.append(row)
    write_csv(out / "controls_results.csv", rows)
    write_csv(out / "controls_manifest.csv", [{k: m.get(k, "") for k in ("key", "case", "group", "name", "category", "canonical", "kernel_sympy", "injectable")} for m in man])
    # centring fallback
    cases = sorted({m["case"] for m in man if m["case"] not in excl})
    cen = centring_rows(runs, cases, src / "injections", "original")
    write_csv(out / "centring_fallback.csv", cen)
    # positive control
    pc = json.loads((src / "pc_results.json").read_text())
    prow = []
    for case, d in sorted(pc.items()):
        for k, r in d["runs"].items():
            if r is None:       # variant not available for this case (C02: no compiled derivative to inject)
                continue
            var, mode = k.split(".")
            prow.append({"source": "original", "case": case, "variant": var, "mode": mode, "verdict": r.get("verdict"), "certified": yn(r.get("certified")),
                         "candidate_sha_equals_unchanged_kernel": yn(r.get("candidate_sha") == d["E_candidate_sha"]),
                         "certificate_sha_equals_unchanged_kernel": yn(r.get("certificate_sha256") == (d["E_cert_sha256"] if mode == "default" else
                                                            (d["runs"].get("none.e2e") or {}).get("certificate_sha256"))),
                         "case_excluded_by_positive_control": yn(case in excl)})
    if c01_runs is not None:
        prow += c01_positive_rows(c01_runs)
    write_csv(out / "positive_control.csv", prow)
    keys = set()
    for m in man:
        keys.add(m["key"])
    keys |= {f"{c}.{s}" for c in cases for s in ("c1", "cp")}
    keys |= {f"{c}.{v}" for c in pc for v in ("none", "pair", "own", "owntext")}
    dump_jsonl(out / "raw_runs.jsonl.gz", ({"key": k, "mode": md, **r} for (k, md), r in sorted(runs.items()) if k in keys))
    dump_jsonl(out / "judge_records.jsonl.gz", (json.loads(p.read_text()) for p in sorted((src / "judge").glob("*.json"))
                                                if p.stem in {m["key"] for m in man}))
    dump_jsonl(out / "injections.jsonl.gz", ({"key": p.stem, **json.loads(p.read_text())} for p in sorted((src / "injections").glob("*.json"))
                                              if p.stem in keys))
    return rows


def rerun(work, labels_csv, out):
    labels = {}
    with open(labels_csv, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            labels[r["key"]] = r
    runs = load_runs(work / "runs")
    excl = {r["case"] for r in labels.values() if r["case_excluded_by_positive_control"] == "yes"}
    rows = []
    for (key, mode), r in sorted(runs.items()):
        if key not in labels:
            continue
        L = labels[key]
        rows.append(result_row(key, L["case"], L["group"], L["control_name"], L["error_category"], L["label"], mode, r, L["case"] in excl, "rerun"))
    write_csv(out / "rerun_controls_results.csv", rows)
    cases = sorted({r["case"] for r in labels.values() if r["case"] not in excl})
    write_csv(out / "rerun_centring_fallback.csv", centring_rows(runs, cases, work / "injections", "rerun"))
    pc = []
    pc_cases = {k.split(".")[0] for (k, _m) in runs if re.match(r".+\.(pair|own|owntext)$", k)}   # cases that have injection variants
    for (key, mode), r in sorted(runs.items()):
        m = re.match(r"(.+)\.(none|pair|own|owntext)$", key)
        if m and m.group(1) in pc_cases:
            ref = runs.get((m.group(1) + ".none", mode))
            pc.append({"source": "rerun", "case": m.group(1), "variant": m.group(2), "mode": mode, "verdict": r.get("verdict"),
                       "certified": yn(r.get("certified")),
                       "candidate_sha_equals_unchanged_kernel": yn(bool(ref) and r.get("candidate_sha") == ref.get("candidate_sha")),
                       "certificate_sha_equals_unchanged_kernel": yn(bool(ref) and r.get("certificate_sha256") == ref.get("certificate_sha256")),
                       "case_excluded_by_positive_control": yn(m.group(1) in excl)})
    if pc:
        write_csv(out / "rerun_positive_control.csv", pc)
    dump_jsonl(out / "rerun_raw_runs.jsonl.gz", ({"key": k, "mode": md, **r} for (k, md), r in sorted(runs.items())))
    return rows


if __name__ == "__main__":
    if len(sys.argv) in (4, 5) and sys.argv[1] == "original":
        original(Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]) if len(sys.argv) == 5 else None)
    elif len(sys.argv) == 5 and sys.argv[1] == "rerun":
        rerun(Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]))
    else:
        sys.exit(__doc__)
