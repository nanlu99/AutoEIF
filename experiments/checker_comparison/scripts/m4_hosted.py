"""Checker comparison, LLM side, hosted models: one judgment per (candidate, prompt) through the command-line transports of the authors' harness.
Transports are the frozen ones, imported unchanged: SO/harness/cli_run.py `ask` (Claude Code CLI, no tools; haiku, sonnet),
SO/harness/ext_run.py `ask` over ext_route.Route (luna = Codex CLI gpt-6-luna medium effort; deepseek = HTTP deepseek-flash, --offpeak-only).
usage: m4_hosted.py --route haiku|sonnet|luna|deepseek --requests REQ.jsonl --out DIR [--workers N] [--limit N]
Output: DIR/<key>.s0.json (the record layout of replies/judge_<model>.tar.zst)."""
import argparse, collections, json, os, sys, threading, time
from pathlib import Path
HARNESS = Path(os.environ["HARNESS_ROOT"] + "/SO/harness")
sys.path.insert(0, str(HARNESS))
import cli_run as CR
import ext_run as ER
import ext_route

MODELS = {"haiku": "claude-haiku-5-5", "sonnet": "claude-sonnet-5-5", "luna": "gpt-6-luna", "deepseek": "deepseek-flash"}

ap = argparse.ArgumentParser()
ap.add_argument("--route", required=True, choices=list(MODELS))
ap.add_argument("--requests", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--workers", type=int, default=4)
ap.add_argument("--limit", type=int, default=0)
a = ap.parse_args()
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
CR.DEADLINE = time.time() + 86400 * 2
STATE, LOCK, log = CR.STATE, CR.LOCK, CR.log
if a.route in ("haiku", "sonnet"):
    CR.ARGS = argparse.Namespace(model=MODELS[a.route], tag=a.route, workers=a.workers)
    CR.CFG = {"model_id": MODELS[a.route], "binary": "$HOME/.local/bin/claude", "adapter": "claude_cli",
              "generation": {"max_output_tokens": 32000}}
    ok, why = CR.claude_cli.preflight(CR.CFG)
    assert ok, why
    ver = CR.claude_cli.cli_version(CR.CFG)
    ask = CR.ask
else:
    ER.R = ext_route.Route(a.route)
    ok, why = ER.R.preflight()
    assert ok, why
    ver = why
    ER.RT = ER.TAGS[a.route]
    ER.OFFPEAK_ONLY = (a.route == "deepseek")
    CR.ARGS = argparse.Namespace(model=MODELS[a.route], tag=ER.RT["tag"], workers=a.workers)
    STATE.update(cost=0.0, cost_cap=22.0 if a.route == "deepseek" else 1e9, calls=0, in_tok=0, out_tok=0)
    ask = ER.ask
log("route", a.route, "model", MODELS[a.route], "client", ver)
reqs = [json.loads(l) for l in open(a.requests)]
if a.limit:
    reqs = reqs[:a.limit]
STATE["limit"] = a.workers


def do(req):
    f = out / f"{req['key']}.s0.json"
    if f.exists():
        try:
            if json.loads(f.read_text()).get("status") == "ok":
                return "skip"
        except Exception:
            pass
    r = ask(req["system"], req["user"])
    if r is None:
        return "not_collected"
    ok = r["classification"].get("kind") == "completed"
    rec = {"key": req["key"], "variant": req["variant"], "cand_id": req.get("cand_id"), "arm": a.route, "phase": "m4-clean", "sample": 0,
           "route": r.get("route"), "argv": r.get("argv"), "classify": r["classification"], "latency_s": r.get("seconds"),
           "exit_code": r.get("exit_code"), "sent": True, "error_class": r.get("error"), "text": r["content"] or None,
           "finish_reason": r["finish_reason"], "raw_finish_reason": r.get("raw_finish_reason"),
           "returned_model": r.get("returned_model"), "usage": r.get("usage"), "extra": r.get("extra"), "flags": r.get("flags"),
           "tries": r.get("tries"), "system_sha256": r.get("system_sha256"), "prompt_sha256": r.get("prompt_sha256"),
           "stdout": r.get("stdout"), "stderr": r.get("stderr"), "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    rec["codex_version"] = ver if a.route == "luna" else None
    rec["status"] = "ok" if ok else "error"
    if not ok:
        f = f.with_name(f.name.replace(".json", f".fail{int(time.time())}.json"))
    f.write_text(json.dumps(rec, indent=1, ensure_ascii=False))
    return "done" if ok else "error"


q = collections.deque(reqs); res = []
def worker():
    while True:
        with LOCK:
            if not q or STATE["stop"]:
                return
            r = q.popleft()
        try:
            x = do(r)
        except Exception as e:
            log("EXC", repr(e)[:300]); x = "exception"
        res.append(x)
        if len(res) % 10 == 0:
            log(len(res), dict(collections.Counter(res)))
ths = [threading.Thread(target=worker, daemon=True) for _ in range(a.workers)]
[t.start() for t in ths]; [t.join() for t in ths]
log("DONE", dict(collections.Counter(res)), "stop", STATE["stop_reason"], "unstarted", len(q))
