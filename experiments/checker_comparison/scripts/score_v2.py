"""Checker comparison scoring: system (internal objects, direct) + 7 LLM judges on the same rendered internal candidates.
Verdict rule: judge_verdict.parse (last 'VERDICT: CORRECT|INCORRECT' line, fallback first word; TRUNCATED/EMPTY/UNPARSEABLE/MISSING stay in the denominator)."""
import sys, os, json, csv, glob, collections
from pathlib import Path
R = Path(os.environ["R"]); M = Path(os.environ["O"]) / "checker_work"; V = M / "v2"
sys.path.insert(0, str(R))
from experiments.module_replacement.judge_verdict import parse
items = json.load(open(V / "items.json")); keymap = json.load(open(V / "keymap.json"))
key_of = {(x["cand_id"], x["variant"]): k for k, x in keymap.items()}
VAR = {"plain": "P1G0", "checklist": "P2G0"}
def verdict_of(p):
    if not p.exists(): return "MISSING"
    r = json.loads(p.read_text())
    if r.get("status") != "ok" and not r.get("complete"): return "MISSING"
    return parse(r.get("text"), r.get("finish_reason"))["verdict"]
J = {"Claude Haiku 5.5": ("haiku", "h"), "Claude Sonnet 5.5": ("sonnet", "h"), "gpt-6-luna": ("luna", "h"), "deepseek-flash": ("deepseek", "h"),
     "Qwen3.8-27B": ("qwen27b", "l"), "Llama 3.1 70B": ("llama70b", "l"), "Llama 3.1 8B": ("llama8b", "l")}
def path(tag, kind, key, var):
    return M / f"judge/raw/{tag}/{key}.s0.json" if kind == "h" else M / f"ur2/raw/{tag}/J-{var}/{key}.s0.json"
nC = sum(i["truth"] == "correct" for i in items); nW = sum(i["truth"] == "wrong" for i in items)
rows, summ = [], {}
for name, (tag, kind) in J.items():
    for pn, var in VAR.items():
        cv, wv = collections.Counter(), collections.Counter()
        for it in items:
            v = verdict_of(path(tag, kind, key_of[(it["cand_id"], var)], var))
            (cv if it["truth"] == "correct" else wv)[v] += 1
            rows.append([name, pn, it["cand_id"], it["truth"], it.get("control_kind") or "", v])
        un = lambda c: sum(n for k, n in c.items() if k not in ("CORRECT", "INCORRECT"))
        summ[f"{name}|{pn}"] = dict(correct_accepted=cv["CORRECT"], false_reject=cv["INCORRECT"], correct_unreadable=un(cv),
                                   false_accept=wv["CORRECT"], wrong_rejected=wv["INCORRECT"], wrong_unreadable=un(wv), correct_detail=dict(cv), wrong_detail=dict(wv))
# kernel
kc, kw = collections.Counter(), collections.Counter()
for f in sorted(glob.glob(str(V / "kernel/*.json"))):
    d = json.load(open(f)); kc[d["correct"]["outcome"]] += 1; rows.append(["Kernel (direct)", "-", d["correct"]["cand_id"], "correct", "", d["correct"]["outcome"]])
    for cid, w in d["wrong"].items():
        kw[w["outcome"]] += 1; rows.append(["Kernel (direct)", "-", cid, "wrong", "", w["outcome"]])
summ["Kernel (direct)"] = dict(correct_certified=kc["certified"], correct_detail=dict(kc), false_accept=kw["certified"], wrong_detail=dict(kw), n_correct=sum(kc.values()), n_wrong=sum(kw.values()))
with open(V / "rows.csv", "w", newline="") as f:
    w = csv.writer(f, lineterminator="\n"); w.writerow(["judge", "prompt", "cand_id", "truth", "control_kind", "verdict"]); w.writerows(rows)
json.dump(summ, open(V / "summary.json", "w"), indent=1)
L = [f"Kernel (internal objects, direct, release system): correct certified {kc['certified']} / {sum(kc.values())} (by construction: the system's own output); wrong certified (false accept) {kw['certified']} / {sum(kw.values())}; wrong outcomes {dict(kw)}; correct outcomes {dict(kc)}"]
for pn in VAR:
    L.append(f"\n### {pn}\n\n| judge | correct accepted / {nC} | false reject / {nC} | unreadable (correct) | false accept / {nW} | wrong rejected | unreadable (wrong) |\n|---|---|---|---|---|---|---|")
    for name in J:
        s = summ[f"{name}|{pn}"]
        L.append(f"| {name} | {s['correct_accepted']} | {s['false_reject']} | {s['correct_unreadable']} | {s['false_accept']} | {s['wrong_rejected']} | {s['wrong_unreadable']} |")
(V / "table.md").write_text("\n".join(L) + "\n"); print("\n".join(L))
