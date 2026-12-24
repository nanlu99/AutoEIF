"""Checker comparison: build judge requests (plain P1G0, checklist P2G0) for the correct candidates with the frozen generator
(experiments.module_replacement.judge_requests: HEAD/QUESTION/P1/P2, user_prompt, key rule 'judge-v1|cand_id|variant|user').
Self-check: the user text of every request equals the frozen prompt templates (PROMPTS/templates/J_*) with the placeholders filled in.
usage: build_requests.py CANDS.json OUTDIR"""
import sys, json, hashlib, os
from pathlib import Path
sys.path.insert(0, os.environ["R"])
from experiments.module_replacement import judge_requests as JR
from experiments.module_replacement.paths import PACKETS

cands = json.load(open(sys.argv[1])); out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
TPL = Path(os.environ["HARNESS_ROOT"] + "/PROMPTS/templates")
tp = {"P1G0": (TPL / "J_plain_P1G0_user_template.txt").read_text(), "P2G0": (TPL / "J_checklist_P2G0_user_template.txt").read_text()}
reqs, keymap = [], {}
for c in cands:
    if c.get("status") != "ok":
        continue
    cid = f"{c['case']}#sys"
    c["cand_id"] = cid
    packet = (PACKETS / f"{c['public_id']}.md").read_text()
    for v in ("P1G0", "P2G0"):
        user = JR.user_prompt(c, packet, v)
        # template check
        exp = tp[v].replace("<<PACKET>>", packet.strip()).replace("<<LATEX_OF_CANDIDATE>>", c["latex"])
        assert exp.strip() == user.strip(), (cid, v, "differs from frozen template")
        key = hashlib.sha256(f"{JR.PROMPT_VERSION}|{cid}|{v}|{user}".encode()).hexdigest()[:20]
        reqs.append({"key": key, "variant": v, "cand_id": cid, "system": JR.SYSTEM, "user": user})
        keymap[key] = {"cand_id": cid, "variant": v}
for v in ("P1G0", "P2G0"):
    with open(out / f"requests_{v}.jsonl", "w") as f:
        for r in reqs:
            if r["variant"] == v:
                f.write(json.dumps(r) + "\n")
json.dump(keymap, open(out / "keymap.json", "w"), indent=0)
json.dump(cands, open(out / "candidates.json", "w"), indent=1)
print(len(reqs), "requests")
