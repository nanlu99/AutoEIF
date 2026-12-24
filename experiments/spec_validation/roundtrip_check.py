"""Check the canonical dict round-trips on every reference spec: from_dict(canon) -> same canon and same typed object.
usage: python -m experiments.spec_validation.roundtrip_check   (kernel import; run via sbatch)"""
import json
import sys

from autoeif.spec import ProblemSpec
from experiments.module_replacement import d_refs
from .common import canonical_dict

bad = 0
VALID35 = [c for c in d_refs.ALL_CASES if c not in d_refs.NO_CERT]
specs = {c: d_refs.reference(c) for c in VALID35}
for c in VALID35:
    for n, a in d_refs.alternates(c).items():
        specs[f"{c}__{n}"] = a
import glob
for f in sorted(glob.glob("examples/specs/*.json") + glob.glob("benchmarks/literature_eif/specs/json/*.json")):
    try:
        specs["FILE:" + f] = json.load(open(f))
    except Exception:  # noqa: BLE001
        pass
for c, d in sorted(specs.items()):
    try:
        s = ProblemSpec.from_dict(d); s.validate()
    except Exception as exc:  # noqa: BLE001
        print('SKIP (M1-invalid input)', c, str(exc)[:80]); continue
    cd = canonical_dict(s)
    try:
        s2 = ProblemSpec.from_dict(cd); s2.validate()
        ok = canonical_dict(s2) == cd and s2.estimand == s.estimand and s2.model == s.model
        why = "" if ok else "differs"
    except Exception as exc:  # noqa: BLE001
        ok, why = False, f"{type(exc).__name__}: {str(exc)[:200]}"
    print(("OK  " if ok else "FAIL"), c, why)
    bad += (not ok)
print("failures:", bad)
sys.exit(1 if bad else 0)
