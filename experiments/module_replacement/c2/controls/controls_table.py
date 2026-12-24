"""Counts of the C2 controls, rebuilt from the archived CSV files of this directory only (no kernel, no model, no Lean).

usage: python controls_table.py [--prefix PREFIX]
  PREFIX = "" (default): the original run; "rerun_": the re-execution on the release tree (files rerun_*.csv, if present).
Reads PREFIXcontrols_results.csv, PREFIXcentring_fallback.csv and PREFIXpositive_control.csv.
Prints, for each of the two proof settings (default = core certificate accepted; e2e = target-derivative proof requested, with fallback):
the incorrect-derivative controls by family (catalogued / earlier incorrect answers / alterations / additional), how many were certified,
how many got a positive verdict, and which stage caught the rest; then the centring-fallback assessment and the positive control."""
import argparse
import csv
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
FAMILIES = ["catalogued_incorrect", "earlier_incorrect_answer", "alteration", "additional"]


def read(path):
    with Path(path).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def summarize(results, centring, positive):
    out = {"modes": {}}
    for mode in ("default", "e2e"):
        rows = [r for r in results if r["mode"] == mode and r["counted_in_208"] == "yes"]
        out["modes"][mode] = {
            "total": len(rows),
            "by_family": {fam: sum(1 for r in rows if r["family"] == fam) for fam in FAMILIES},
            "certified": sum(1 for r in rows if r["certified"] == "yes"),
            "positive_verdict_delivered": sum(1 for r in rows if r["positive_verdict_delivered"] == "yes"),
            "catching_stage": dict(sorted(Counter(r["catching_stage"] for r in rows).items())),
            "flagged_by_no_stage": sum(1 for r in rows if not r["all_flagging_stages"] and r["certified"] != "yes"),
        }
    out["centring"] = {"assessed": len(centring), "pass": sum(1 for r in centring if r["centring_validated"] == "yes"),
                       "fail": sum(1 for r in centring if r["centring_validated"] == "no")}
    inc = {r["case"] for r in positive if r["case_excluded_by_positive_control"] == "no"}
    bad = sorted({r["case"] for r in positive if r["case_excluded_by_positive_control"] == "no" and
                  (r["certified"] != "yes" or r["certificate_sha_equals_unchanged_kernel"] != "yes" or r["candidate_sha_equals_unchanged_kernel"] != "yes")})
    out["positive_control"] = {"cases": len(inc), "cases_with_a_non_passing_record": bad, "records": len(positive),
                               "sources": dict(sorted(Counter(r["source"] for r in positive).items()))}
    return out


def render(s):
    L = []
    for mode, m in s["modes"].items():
        fam = m["by_family"]
        L.append(f"[{mode}] incorrect-derivative controls: {fam['catalogued_incorrect']} + {fam['earlier_incorrect_answer']} + "
                 f"{fam['alteration']} + {fam['additional']} = {m['total']}")
        L.append(f"[{mode}]   certified: {m['certified']}; positive verdict delivered: {m['positive_verdict_delivered']}")
        L.append(f"[{mode}]   first catching stage: " + ", ".join(f"{k} {v}" for k, v in m["catching_stage"].items()))
    c = s["centring"]
    L.append(f"centring fallback (h - E[h]) positive control: {c['pass']} of {c['assessed']} problems pass, {c['fail']} fail")
    p = s["positive_control"]
    L.append(f"positive control (kernel's own derivative injected): {p['cases']} included cases, {p['records']} records, "
             f"cases with a non-passing record: {p['cases_with_a_non_passing_record'] or 'none'}")
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="")
    a = ap.parse_args(argv)
    s = summarize(read(HERE / f"{a.prefix}controls_results.csv"), read(HERE / f"{a.prefix}centring_fallback.csv"),
                  read(HERE / f"{a.prefix}positive_control.csv"))
    print(render(s))
    return s


if __name__ == "__main__":
    main()
