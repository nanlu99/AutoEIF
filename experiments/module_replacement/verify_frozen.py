"""Check that every frozen prompt this harness would send is byte-identical to the frozen original. No model call.

  python -m experiments.module_replacement.verify_frozen

Checks: (1) prompts/SHA256SUMS (templates + C2 + C3 files); (2) C2 SHA256SUMS and C3 MANIFEST; (3) the 40 problem packets against
benchmarks/llm_alone_lit40/packets/v1/PACKET_HASHES.tsv; (4) the rendered D-P1 / D-P5 prompts for A12_ate against the rendered
examples in experiments/module_replacement/prompts/examples, and the rendered D-P1 / D-P5 prompts of all 40 cases against
prompts/crosscheck/rendered_prompt_sha256.json (both skipped if prompts/examples is absent). Exit status 0 only if everything matches."""
from __future__ import annotations

import hashlib
import json
import sys

from . import collect, prompts_d
from .paths import LIT40, PACKETS, PKG, REPO


def main():
    bad = []

    def chk(name, ok):
        print(("ok   " if ok else "FAIL ") + name)
        if not ok:
            bad.append(name)

    n = 0
    for line in (PKG / "prompts/SHA256SUMS").read_text().splitlines():
        h, f = line.split(None, 1)
        n += 1
        if hashlib.sha256((PKG / "prompts" / f.strip().lstrip("*")).read_bytes()).hexdigest() != h:
            chk("prompts/SHA256SUMS " + f, False)
    chk(f"prompts/SHA256SUMS ({n} files)", not bad)
    for c in collect.c2_cases():
        collect.c2_prompt(c)
    for c in collect.c3_manifest()["cases"]:
        collect.c3_prompt(c)
    chk("C2 (35) and C3 (5) prompts match their hash lists", True)
    hashes = {}
    for line in (LIT40 / "packets/v1/PACKET_HASHES.tsv").read_text().splitlines():
        p = line.split("\t")
        if p[0] != "public_id":
            hashes[p[0]] = p[1]
    wrong = [c for c, q in collect.IDMAP.items() if hashlib.sha256((PACKETS / f"{q}.md").read_bytes()).hexdigest() != hashes[q]]
    chk(f"problem packets vs PACKET_HASHES.tsv ({len(collect.IDMAP)} cases)", not wrong)
    ex = PKG / "prompts/examples"
    if ex.exists():
        packet = (PACKETS / "Q183.md").read_text()
        d1 = json.loads((ex / "D_P1_A12_Q183.json").read_text())
        chk("D-P1 A12 prompt vs prompts/examples", prompts_d.VARIANTS["P1"](packet) == d1["user"])
        d5 = json.loads((ex / "D_P5R_A12_Q183_round0.json").read_text())
        chk("D-P5R round-0 A12 prompt vs prompts/examples", prompts_d.VARIANTS["P5"](packet) == d5["user"])
        cc = PKG / "prompts/crosscheck/rendered_prompt_sha256.json"
        r = json.loads(cc.read_text())["D_rendered_sha"]
        badd = []
        for c, q in collect.IDMAP.items():
            pk = (PACKETS / f"{q}.md").read_text()
            if r[c]["P1"] != collect.sha(prompts_d.VARIANTS["P1"](pk)) or r[c]["P5"] != collect.sha(prompts_d.VARIANTS["P5"](pk)):
                badd.append(c)
        chk("D-P1 and D-P5 prompts, all 40 cases, vs prompts/crosscheck", not badd)
    else:
        print("skip prompts/examples (directory absent)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
