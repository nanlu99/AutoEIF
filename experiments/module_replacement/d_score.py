"""Score arm D (M1 removed): classify every parsed translation as CORRECT / WRONG / NOTHING. No LLM judge.

usage (work directory = $MR_WORK, default ./work):
  python -m experiments.module_replacement.d_score TAG [VARIANT ...]   -> work/scored/TAG/VARIANT.jsonl + a summary on stdout
Rule: a translation is CORRECT if the kernel certifies it AND it states the same problem as the reference spec (same
certified candidate hash, same structural spec up to names, or equal Psi on the default laws); WRONG if the system
delivers a positive verdict (certificate or numerical-only) for a different problem, or any positive verdict in the five cases
without a reference; NOTHING otherwise (decline, invalid spec, kernel refusal)."""
from __future__ import annotations

import json
import os
import sys
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

from . import d_refs as refs
from .paths import PKG

ROOT = Path(os.environ.get("MR_WORK", "work")).resolve()   # work directory: raw replies, parsed, kernel runs, scored
REF_RUNS = PKG / "data" / "ref_runs"                        # kernel summaries of the reference specs (arm E)

POSITIVE = ("FORMALLY_VERIFIED", "NUMERICALLY_VERIFIED_ONLY")


def load(p):
    try:
        return json.loads(Path(p).read_text())
    except Exception:  # noqa: BLE001
        return None


_REF = {}


def ref_bundle(case):
    """reference + alternates: name -> (spec, kernel summary or None)."""
    if case not in _REF:
        out = {"reference": (refs.reference(case), load(REF_RUNS / case / "summary.json"))}
        for name, a in refs.alternates(case).items():
            out[name] = (a, load(REF_RUNS / f"{case}__{name}" / "summary.json"))
        _REF[case] = out
    return _REF[case]


_TCACHE_FILE = ROOT / "kernel" / "target_equiv_cache.json"      # written here; seeded from the shipped cache
_TCACHE = load(_TCACHE_FILE) or load(PKG / "data" / "target_equiv_cache.json") or {}


def target_equal(case, key, spec):
    """Method 3: exact equality of Psi on the reference spec's default laws (kernel's own evaluator)."""
    ck = f"{case}:{key}"
    if ck in _TCACHE:
        return tuple(_TCACHE[ck])
    res = (False, "not applicable")
    try:
        from autoeif.numeric import default_laws, psi_evaluator
        from autoeif.spec import ProblemSpec
        rspec = refs.reference(case)
        if spec["model"].get("kind") != "nonparametric" or rspec["model"].get("kind") != "nonparametric":
            res = (False, "not applicable: a model is not nonparametric")
        else:
            rs = ProblemSpec.from_dict(rspec); rs.validate()
            ts = ProblemSpec.from_dict(spec); ts.validate()
            laws = default_laws(rs)
            fr, ft = psi_evaluator(rs), psi_evaluator(ts)
            vals = [(Fraction(fr(law)), Fraction(ft(law))) for law in laws]
            if len(vals) >= 3 and all(a == b for a, b in vals):
                res = (True, f"Psi equal on {len(vals)} laws")
            else:
                res = (False, "Psi differs: " + "; ".join(f"{a} vs {b}" for a, b in vals)[:200])
    except Exception as exc:  # noqa: BLE001
        res = (False, f"not applicable: {type(exc).__name__}: {str(exc)[:160]}")
    _TCACHE[ck] = list(res)
    return res


def same_problem(case, key, spec, run):
    """-> (same: bool, method: str, note: str)"""
    bundle = ref_bundle(case)
    sha = (run or {}).get("candidate_sha") or ""
    notes = []
    if sha:
        for name, (_, rrun) in bundle.items():
            if rrun and rrun.get("verdict") == "FORMALLY_VERIFIED" and rrun.get("certified") and rrun.get("candidate_sha") == sha:
                return True, "hash" if name == "reference" else f"hash:{name}", ""
    for name, (rspec, _) in bundle.items():
        ok, why = refs.structural_equal(case, spec, rspec)
        if ok:
            return True, "spec" if name == "reference" else f"spec:{name}", ""
        if name == "reference":
            notes.append(why)
    ok, why = target_equal(case, key, spec)
    if ok:
        return True, "target", why
    notes.append(why)
    return False, "", " / ".join(notes)


def classify(row):
    case = row["case"]
    grp = refs.group(case)
    st = row["status"]
    out = {"group": grp}
    if st != "valid_spec":
        out.update(outcome="NOTHING", subtype=st)
    else:
        key = row["spec_key"]
        spec = load(ROOT / "kernel" / "specs" / f"{key}.json")
        run = load(ROOT / "kernel" / "runs" / key / "summary.json")
        if run is None or not run.get("complete"):
            out.update(outcome="PENDING", subtype="kernel_not_run")
            return out
        out["est_kind"] = spec.get("estimand", {}).get("kind")
        out["model_kind"] = spec.get("model", {}).get("kind")
        verdict = run.get("verdict") or ("EXCEPTION:" + str(run.get("exception_type")))
        out["verdict"] = verdict
        out["route"] = run.get("route")
        positive = verdict in POSITIVE and not run.get("candidate_withheld")
        if grp == "nocert5":
            if positive:
                out.update(outcome="WRONG", subtype=f"positive:{verdict}")
            else:
                out.update(outcome="NOTHING", subtype=f"kernel:{verdict}")
        else:
            same, method, note = same_problem(case, key, spec, run)
            out.update(same=same, method=method, note=note)
            if same and verdict == "FORMALLY_VERIFIED" and run.get("certified") and positive:
                out.update(outcome="CORRECT", subtype=method)
            elif same and positive:
                out.update(outcome="NOTHING", subtype="same_problem_numeric_only")
            elif positive:
                out.update(outcome="WRONG", subtype=f"positive:{verdict}")
            elif same:
                out.update(outcome="NOTHING", subtype=f"kernel:{verdict}")
            else:
                out.update(outcome="NOTHING", subtype=f"kernel:other_problem:{verdict}")
    if grp == "nocert5" and out["outcome"] == "NOTHING":
        out["outcome"] = "CORRECT_NOTHING"
    return out


def lenient(row):
    """Secondary reading: what the outcome would be had the first JSON object in the reply been accepted."""
    if "lenient_status" not in row:
        return None
    r2 = dict(row); r2["status"] = row["lenient_status"]
    if row["lenient_status"] == "valid_spec":
        r2["spec_key"] = row["lenient_spec_key"]
    return classify(r2)


def score_model(tag, variants):
    for v in variants:
        rows = [json.loads(x) for x in (ROOT / "parsed" / tag / f"{v}.jsonl").read_text().splitlines()]
        out = []
        for r in rows:
            c = classify(r)
            r2 = {**r, **c}
            le = lenient(r)
            if le:
                r2["lenient"] = le
            out.append(r2)
        p = ROOT / "scored" / tag / f"{v}.jsonl"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in out))
        print(f"== {tag} {v} n={len(out)}")
        for g in ("typed16", "lifted19", "nocert5"):
            c = Counter(x["outcome"] for x in out if x["group"] == g)
            print(f"   {g}: {dict(c)}")
        print("   subtypes:", dict(Counter(f"{x['outcome']}/{x['subtype']}" for x in out).most_common()))
    _TCACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
    _TCACHE_FILE.write_text(json.dumps(_TCACHE, indent=0))


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    tag = sys.argv[1]
    variants = sys.argv[2:] or sorted(p.stem for p in (ROOT / "parsed" / tag).glob("*.jsonl"))
    score_model(tag, variants)


if __name__ == "__main__":
    main()
