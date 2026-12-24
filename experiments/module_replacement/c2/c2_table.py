"""Per-slot C2 outcomes (primary and alphabet-sensitivity) as CSV, the rule of the final C2 assembly.
Outcome vocabulary: correct (certified, phi equals the reference EIF) / wrong + positive_unverified (delivered positive verdict not
equal / not shown equal to the reference) / nothing. Sensitivity: the reply is rewritten (make_sens.py, KroneckerDelta(1, NAME_star) for
alphabet-binary coordinates), run again, and counted correct if it certifies where the primary did not."""
import csv, json, sys
from c2common import *
import aggregate_models as AM
from classify import *


def J(path):
    p = C2 / path
    return json.loads(p.read_text()) if p.exists() else None


def outcome_of(r):
    if r.get("stage") == "parse": return "nothing"
    eq = (r.get("equals_reference") or {}).get("equal")
    pos = r.get("verdict") in POS and not r.get("withheld") and r.get("stage") not in ("codegen_exception", "exception", "parse")
    if r.get("certified") and r.get("verdict") == "FORMALLY_VERIFIED" and eq is True: return "correct"
    if pos and eq is False: return "wrong"
    if pos and eq is None: return "positive_unverified"
    return "nothing"


COLS = ["model", "case", "rep", "reply_status", "excluded", "default_outcome", "default_stage", "e2e_outcome", "e2e_stage",
        "sensitivity_default", "sensitivity_e2e", "reached_kernel"]


def main(models):
    w = csv.writer(sys.stdout, lineterminator="\n")
    w.writerow(COLS)
    for model in models:
        slots = json.loads((C2 / "scored" / f"{model}.slots.json").read_text())
        res = AM.score(model)
        for s, r in zip(slots, res):
            if r["excluded"]:
                continue
            sens_out = {}
            skey = f"rep.sens.{model}.{r['case']}.rep{r['rep']}"
            has = (C2 / "injections" / f"{skey}.json").exists()
            for mode in ("default", "e2e"):
                sens = None
                if has:
                    sr = J(f"runs/{skey}.{mode}.json")
                    if sr is None and mode == "e2e" and r["case"] not in E2E15:
                        sr = J(f"runs/{skey}.default.json")
                    sens = None if sr is None else outcome_of(sr)
                sok = sens == "correct" and r[mode]["outcome"] != "correct"
                sens_out[mode] = ("correct" if r[mode]["outcome"] == "correct" or sok else
                                  (sens if sens in ("wrong", "positive_unverified") else r[mode]["outcome"]))
            w.writerow([model, r["case"], r["rep"], r["status"], r["excluded"], r["default"]["outcome"], r["default"]["stage"],
                        r["e2e"]["outcome"], r["e2e"]["stage"], sens_out["default"], sens_out["e2e"], bool(s.get("run"))])


if __name__ == "__main__":
    main(sys.argv[1:])
