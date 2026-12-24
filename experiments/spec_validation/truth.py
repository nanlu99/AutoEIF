"""M1's own decision on the release system for every input, plus its canonical dict.   (Needs the kernel: run via sbatch.)

usage: python -m experiments.spec_validation.truth OUT.json
For each INPUTS/<class>/<id>.json: decision = "accept" iff strict decode, ProblemSpec.from_dict, .validate() and the adjudication stop
all pass (M1 as the pipeline runs it); otherwise "reject" and ``check`` = the refusal message (the violated rule).  ``canonical``
= canonical_dict of the typed object on accept.Optional sidecar INPUTS/<class>/<id>.meta.json may carry {"case":..., "violated_check":...}; they are copied through."""
from __future__ import annotations

import json
import sys

from .common import CLASSES, INPUTS, canonical_dict, case_of


def m1_decide(text):
    """decode (strict JSON) + from_dict + validate + the adjudication stop, as M1 does on the release system."""
    from autoeif.adjudication import STOPPING_VERDICTS, adjudicate
    from autoeif.spec import ProblemSpec, decode_spec_json
    stage = "decode"
    try:
        d = decode_spec_json(text)
        stage = "from_dict"
        spec = ProblemSpec.from_dict(d)
        stage = "validate"
        spec.validate()
        stage = "adjudicate"
        rec = adjudicate(spec)
        if rec.verdict in STOPPING_VERDICTS:
            return {"decision": "reject", "stage": stage, "check": f"{rec.verdict}: {rec.structural_reason}", "canonical": None}
    except Exception as exc:  # noqa: BLE001
        return {"decision": "reject", "stage": stage, "check": f"{type(exc).__name__}: {str(exc)[:400]}", "canonical": None}
    return {"decision": "accept", "stage": None, "check": None, "canonical": canonical_dict(spec)}


def all_cases():
    from experiments.module_replacement import d_refs
    return d_refs.ALL_CASES


def main():
    out = sys.argv[1]
    cases = all_cases()
    res = {}
    for cls in CLASSES:
        for p in sorted((INPUTS / cls).glob("*.json")):
            if p.name.endswith(".meta.json") or p.name.endswith(".truth.json"):
                continue
            meta = {}
            mp = p.with_name(p.stem + ".meta.json")
            if mp.exists():
                meta = json.loads(mp.read_text())
            t = m1_decide(p.read_text())
            t.update(cls=cls, id=p.stem, case=meta.get("case") or case_of(p.stem, cases), declared_check=meta.get("violated_check"),
                     path=str(p))
            res[p.stem] = t
    json.dump(res, open(out, "w"), indent=1)
    from collections import Counter
    print(Counter((v["cls"], v["decision"]) for v in res.values()))


if __name__ == "__main__":
    main()
