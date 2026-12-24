"""Local-model collector: one sampling setting per model across all arms (used for Qwen3.8-27B and the two Llama models).

Run from the repository root with PYTHONPATH=src. The work directory is $UR_DIR (default ./unified_run): requests/, raw/<model>/<arm>/.
  ur.py build                      -> requests/<arm>.jsonl  (frozen request list; asserts every user text against the frozen hashes)
  ur.py collect --model qwen27b --arms D-P1,C2 [--shard K/N] --base-url ... --key-file ... --vllm-version V

ONE setting per model across all arms: temperature 1.0, top_p 1.0, per-request seed 100+rep (reps 0-4),
the shared system message (the text of benchmarks/llm_alone_lit40/configs/system.v1.txt without its final newline, role=system) in
every arm incl. judge requests and repair rounds; Qwen thinking ON; no other sampling parameter. Resumable: one file per slot, a finished file is never overwritten.
Record layouts follow the scorers (D: <tag>/<variant>/<case>__r<rep>.json; C2: <case>.rep<N>.json;
C3: <case>__r<seed>.json; judge requests (J-P1G0, J-P2G0; used by experiments/checker_comparison): <key>.s<rep>.json).
Only loopback URLs accepted.
"""
from __future__ import annotations
import argparse, concurrent.futures as cf, hashlib, json, os, re, sys, time, urllib.request, threading
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
MR = REPO / "experiments/module_replacement"
LIT = REPO / "benchmarks/llm_alone_lit40"
UR = Path(os.environ.get("UR_DIR", "unified_run")).resolve()
SYSTEM = "You are a careful mathematical statistician. Answer the user's question."
SYSTEM_SHA = "4bdc21b2bc60592a0f9a7eefaf18f2317f6ecaa7873540eb394f2a6ff34c1e85"
SEEDS = [100, 101, 102, 103, 104]
ARMS = ["D-P1", "D-P5R", "C2", "C3"]       # arms built here; judge request lists (J-P1G0, J-P2G0) are supplied as UR/requests/<arm>.jsonl
MODELS = {
    "qwen27b": dict(served="Qwen3.8-27B", rev="1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0", max_tokens=131072,
                    max_model_len=155648, thinking=True),
    "llama70b": dict(served="Llama-3.1-70B-Instruct", rev="1605565b47bb9346c5515c34102e054115b4f98b", max_tokens=16384,
                     max_model_len=40960, thinking=False),
    "llama8b": dict(served="Llama-3.1-8B-Instruct", rev="0e9e39f249a16976918f6564b8830bc894c89659", max_tokens=16384,
                    max_model_len=40960, thinking=False),
}
REPAIR_ROUNDS = 2


def sha(s): return hashlib.sha256(s.encode()).hexdigest()


def req_path(arm): return UR / "requests" / f"{arm}.jsonl"


# ---------------------------------------------------------------- build
def build():
    sys.path.insert(0, str(REPO))
    from experiments.module_replacement import collect, prompts_d as dp  # noqa
    out = {a: [] for a in ARMS}
    # D: user text must equal the frozen rendering recorded in prompts/crosscheck/rendered_prompt_sha256.json
    frozen = json.loads((MR / "prompts/crosscheck/rendered_prompt_sha256.json").read_text())["D_rendered_sha"]
    idmap = collect.IDMAP
    for var, arm in (("P1", "D-P1"), ("P5", "D-P5R")):
        for case in sorted(idmap):
            packet = (LIT / "packets/v1" / f"{idmap[case]}.md").read_text()
            p = dp.VARIANTS[var](packet)
            assert sha(p) == frozen[case][var], (arm, case)
            for rep in range(5):
                out[arm].append(dict(arm=arm, case=case, public_id=idmap[case], rep=rep, seed=SEEDS[rep], user=p,
                                     user_sha256=sha(p), frozen_sha256=frozen[case][var]))
    # C2 (all prompt files x 5; excluded cases are dropped at scoring only)
    for case in collect.c2_cases():
        t = collect.c2_prompt(case)
        for rep in range(5):
            out["C2"].append(dict(arm="C2", case=case, rep=rep, seed=SEEDS[rep], user=t, user_sha256=sha(t), frozen_sha256=sha(t)))
    # C3
    for case in sorted(collect.c3_manifest()["cases"]):
        t = collect.c3_prompt(case)
        for rep in range(5):
            out["C3"].append(dict(arm="C3", case=case, rep=rep, seed=SEEDS[rep], user=t, user_sha256=sha(t), frozen_sha256=sha(t)))
    for a, rows in out.items():
        req_path(a).parent.mkdir(parents=True, exist_ok=True)
        req_path(a).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        print(a, len(rows))


# ---------------------------------------------------------------- call
def body_for(model, messages, seed):
    m = MODELS[model]
    return {"model": m["served"], "messages": messages, "temperature": 1.0, "top_p": 1.0, "seed": seed,
            "max_tokens": m["max_tokens"]}


def one_call(ctx, messages, seed):
    body = body_for(ctx.model, messages, seed)
    rh = sha(json.dumps(body, sort_keys=True, ensure_ascii=False))
    res = {"request_hash": rh, "request": {k: v for k, v in body.items() if k != "messages"}, "n_messages": len(messages)}
    err = None
    for attempt in range(3):
        t0 = time.time()
        req = urllib.request.Request(ctx.base_url + "/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json", "Authorization": f"Bearer {ctx.key}"})
        try:
            with urllib.request.urlopen(req, timeout=ctx.timeout) as r:
                raw = r.read()
            resp = json.loads(raw)
            ch = resp["choices"][0]; msg = ch["message"]
            res.update(ok=True, latency_s=time.time() - t0, content=msg.get("content") or "",
                       reasoning=msg.get("reasoning_content") or msg.get("reasoning") or "",
                       finish_reason=ch.get("finish_reason"), usage=resp.get("usage"), returned_model=resp.get("model"),
                       attempts=attempt + 1, body_text=raw.decode())
            return res
        except Exception as e:  # noqa: BLE001
            err = repr(e)
            if hasattr(e, "read"):
                try: err += " " + e.read().decode()[:500]
                except Exception: pass
            res.update(ok=False, latency_s=time.time() - t0, error=err, attempts=attempt + 1)
            time.sleep(5 * (attempt + 1))
    return res


def meta(ctx, slot, model):
    m = MODELS[model]
    return {"model_tag": model, "served": m["served"], "model_rev": m["rev"], "vllm_version": ctx.vllm_version,
            "arm": slot["arm"], "case": slot["case"], "rep": slot["rep"], "seed": slot["seed"],
            "max_tokens": m["max_tokens"], "max_model_len": m["max_model_len"], "temperature": 1.0, "top_p": 1.0,
            "thinking": m["thinking"], "system_sha256": SYSTEM_SHA, "prompt_sha256": slot["user_sha256"],
            "frozen_prompt_sha256": slot.get("frozen_sha256"), "unified_setting": "v1",
            "slurm_job": os.environ.get("SLURM_JOB_ID"), "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


def flat(res):
    """fields common to all D/C2/C3 records (drop body_text)."""
    return {k: v for k, v in res.items() if k != "body_text"}


def write(path, rec):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp%d_%d" % (os.getpid(), threading.get_ident()))
    tmp.write_text(json.dumps(rec, indent=1, ensure_ascii=False)); os.replace(tmp, path)


def out_path(model, slot):
    base = UR / "raw" / model / slot["arm"]
    a, c, r = slot["arm"], slot["case"], slot["rep"]
    if a in ("D-P1", "D-P5R"): return base / f"{c}__r{r}.json"
    if a == "C2": return base / f"{c}.rep{r}.json"
    if a == "C3": return base / f"{c}__r{slot['seed']}.json"
    return base / f"{c}.s{r}.json"


def done(path):
    if not path.exists(): return False
    try:
        d = json.loads(path.read_text())
        return d.get("complete") is True or d.get("status") == "ok" or (d.get("transport") or {}).get("status") == 200
    except Exception: return False


def run_slot(ctx, slot):
    model = ctx.model; path = out_path(model, slot)
    if done(path): return "skip"
    sysm = {"role": "system", "content": SYSTEM}
    user = slot["user"]; assert sha(user) == slot["user_sha256"]
    if slot.get("frozen_sha256"): assert slot["user_sha256"] == slot["frozen_sha256"]
    seed = slot["seed"]; arm = slot["arm"]
    if arm == "D-P5R":
        read_reply, repair_text = _p5r_imports()
        messages = [sysm, {"role": "user", "content": user}]; rounds = []
        for k in range(1 + REPAIR_ROUNDS):
            r = one_call(ctx, list(messages), seed)
            if not r["ok"]: rounds.append(flat(r)); break
            status, detail, _ = read_reply(r["content"])
            if r.get("finish_reason") == "length" and status in ("empty", "not_json", "bad_status"): status = "truncated"
            rounds.append({**flat(r), "parser_status": status, "parser_detail": detail})
            if status not in ("empty", "not_json", "bad_status", "invalid_spec"): break
            messages += [{"role": "assistant", "content": r["content"]}, {"role": "user", "content": repair_text(status, detail)}]
        rec = {**meta(ctx, slot, model), "variant": "P5R", "public_id": slot["public_id"], "rounds": rounds, "n_rounds": len(rounds)}
        rec.update(rounds[-1]); rec["complete"] = bool(rounds[-1]["ok"])
    else:
        r = one_call(ctx, [sysm, {"role": "user", "content": user}], seed)
        if arm.startswith("J-"):
            rec = {"key": slot["key"], "variant": slot["variant"], "arm": f"unified-{model}", "phase": "unified", "sample": slot["rep"],
                   "params": r["request"], "status": "ok" if r["ok"] else "error", "text": r.get("content"), "reasoning": r.get("reasoning"),
                   "finish_reason": r.get("finish_reason"), "usage": r.get("usage"), "returned_model": r.get("returned_model"),
                   "latency_s": r["latency_s"], "attempts": r["attempts"], "error": r.get("error"), **meta(ctx, slot, model),
                   "request_hash": r["request_hash"], "complete": bool(r["ok"])}
        else:
            rec = {**meta(ctx, slot, model), **flat(r), "complete": bool(r["ok"])}
            if arm == "D-P1": rec.update(variant="P1", public_id=slot["public_id"])
    write(path, rec)
    return "done" if (rec.get("complete") or rec.get("status") == "ok" or (rec.get("unified") or {}).get("complete")) else "error"


def _p5r_imports():
    sys.path.insert(0, str(REPO))
    from experiments.module_replacement.reply_parse import read_reply
    from experiments.module_replacement.collect import repair_text
    return read_reply, repair_text


class Ctx: pass


def collect(a):
    ctx = Ctx(); ctx.model = a.model; ctx.base_url = a.base_url; ctx.timeout = a.timeout; ctx.vllm_version = a.vllm_version
    assert re.match(r"^http://127\.0\.0\.1:\d+/v1$", a.base_url), "loopback only"
    ctx.key = Path(a.key_file).read_text().strip()
    if "D-P5R" in a.arms: _p5r_imports()
    k, n = (int(x) for x in a.shard.split("/")) if a.shard else (0, 1)
    for arm in a.arms.split(","):
        slots = [json.loads(l) for l in open(req_path(arm))]
        slots = [s for i, s in enumerate(slots) if i % n == k]
        if a.limit: slots = slots[:a.limit]
        t0 = time.time(); res = []
        with cf.ThreadPoolExecutor(a.concurrency) as ex:
            for i, x in enumerate(ex.map(lambda s: run_slot(ctx, s), slots)):
                res.append(x)
                if (i + 1) % 25 == 0: print(f"[{arm}] {i+1}/{len(slots)} {time.time()-t0:.0f}s", flush=True)
        print(f"[collect] {a.model} {arm} shard {k}/{n}: " + ", ".join(f"{q}={res.count(q)}" for q in ("done", "skip", "error")) +
              f" in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["build", "collect"])
    ap.add_argument("--model"); ap.add_argument("--arms", default=",".join(ARMS)); ap.add_argument("--shard", default="")
    ap.add_argument("--base-url"); ap.add_argument("--key-file"); ap.add_argument("--vllm-version", default="?")
    ap.add_argument("--concurrency", type=int, default=32); ap.add_argument("--timeout", type=float, default=21600)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    build() if a.cmd == "build" else collect(a)
