"""Collect raw model replies for one slot (or a case, or an arm) of the module-replacement experiment.

Arms that call a model (what the model is asked, in the terminology of the evaluation):
  D-P1       M1 removed: model translates the English packet into the typed spec (frozen translation prompt v3, the package's strict parser).
  D-P5R      M1 removed (the reported translation arm): specialisation prompt + up to 2 parser-error repair rounds.
  C2         M2 removed: model writes the influence-function component h from the typed spec (35 frozen prompts).
  C3         M3 removed: model projects (5 frozen prompts).
Arm E (kernel alone) needs no model; see README.

Output: <out>/<arm>/<tag>/<slot>.json, one file per slot, resumable (a finished file is never overwritten).
The record keeps the exact prompt hash, the rounds (D-P5R), the raw reply and usage. No key or header is stored.

examples (dry run, no network):
  python -m experiments.module_replacement.collect --arm D-P1 --case A12_ate --rep 0 --provider mock --model mock --tag mock --out runs
  python -m experiments.module_replacement.collect --arm C2 --case A12_ate --rep 0 --provider mock --model mock --tag mock --out runs
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

from . import prompts_d
from .paths import PACKETS, PKG, SYSTEM_FILE
from .providers import make_provider

ARMS = ("D-P1", "D-P5R", "C2", "C3")
REPAIR_ROUNDS = 2
IDMAP = json.loads((PKG / "data" / "idmap.json").read_text())      # case id -> public packet id


def sha(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def lit40_system() -> str:
    return SYSTEM_FILE.read_text().strip()


def c2_cases():
    return sorted(l.split()[1].lstrip("*")[:-3] for l in (PKG / "prompts/c2/SHA256SUMS").read_text().splitlines() if l.strip())


def c2_prompt(case):
    text = (PKG / "prompts/c2" / f"{case}.md").read_text()
    want = dict(l.split()[::-1] for l in (PKG / "prompts/c2/SHA256SUMS").read_text().splitlines() if l.strip())
    if want[f"{case}.md"].lstrip("*") != sha(text):
        raise SystemExit(f"C2 prompt {case} does not match prompts/c2/SHA256SUMS")
    return text


def c3_manifest():
    return json.loads((PKG / "prompts/c3/MANIFEST.json").read_text())


def c3_prompt(case):
    text = (PKG / "prompts/c3" / f"{case}.txt").read_text()
    if sha(text) != c3_manifest()["cases"][case]["prompt_sha256"]:
        raise SystemExit(f"C3 prompt {case} does not match prompts/c3/MANIFEST.json")
    return text


def repair_text(status, detail):
    return ("Your reply was rejected by AutoEIF's parser and nothing was run.\n"
            f"Reason ({status}): {detail}\n"
            "Reply again with ONE corrected JSON object in the required shape and nothing else.")


def repair_prompt_single(prompt, history):
    """One user message holding the prompt plus every rejected reply and its reason (hosted/CLI-style route)."""
    parts = [prompt]
    for reply, status, detail in history:
        parts.append("\n\n=== YOUR PREVIOUS REPLY ===\n" + reply + "\n=== END OF YOUR PREVIOUS REPLY ===\n\n" + repair_text(status, detail))
    return "".join(parts)


def write(path: Path, rec):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec, indent=1, ensure_ascii=False))
    os.replace(tmp, path)


def done(path: Path):
    try:
        return bool(path.exists() and json.loads(path.read_text()).get("ok"))
    except Exception:  # noqa: BLE001
        return False


def messages_for(system, user):
    return ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]


def run_simple(prov, system, user, meta, out):
    r = prov.chat(messages_for(system, user))
    rec = {**meta, "prompt_sha256": sha(user), "system_sha256": sha(system) if system else None, **r, "complete": r["ok"],
           "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    write(out, rec)
    return rec["ok"]


def run_d(prov, variant, case, rep, system, form, meta, out):
    from .reply_parse import read_reply          # needs the autoeif package (pip install -e . or PYTHONPATH=src)
    packet = (PACKETS / f"{IDMAP[case]}.md").read_text()
    base, use_r = variant[:2], variant.endswith("R")
    prompt = prompts_d.VARIANTS[base](packet)
    rounds, history, cur, msgs = [], [], prompt, messages_for(system, prompt)
    for _ in range(1 + (REPAIR_ROUNDS if use_r else 0)):
        r = prov.chat(msgs)
        if not r["ok"]:
            rounds.append(r)
            break
        status, detail, _ = read_reply(r["content"])
        rounds.append({**r, "parser_status": status, "parser_detail": detail})
        if status not in ("empty", "not_json", "bad_status", "invalid_spec"):
            break
        history.append((r["content"], status, detail))
        if form == "single":
            cur = repair_prompt_single(prompt, history)
            msgs = messages_for(system, cur)
        else:
            msgs = msgs + [{"role": "assistant", "content": r["content"]}, {"role": "user", "content": repair_text(status, detail)}]
    last = rounds[-1]
    rec = {**meta, "variant": variant, "prompt_sha256": sha(prompt), "system_sha256": sha(system) if system else None,
           "repair_form": form if use_r else None, "n_rounds": len(rounds), "rounds": rounds,
           "ok": last["ok"], "complete": last["ok"], "content": last.get("content", ""), "finish_reason": last.get("finish_reason"),
           "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    write(out, rec)
    return rec["ok"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", required=True, choices=ARMS)
    ap.add_argument("--provider", required=True, choices=("openai", "anthropic", "vllm", "mock"))
    ap.add_argument("--model", required=True, help="model id sent to the provider")
    ap.add_argument("--tag", required=True, help="short label for the output directory (e.g. sonnet55)")
    ap.add_argument("--out", type=Path, default=Path("runs"))
    ap.add_argument("--case", action="append", help="case id (repeatable); default: all cases of the arm")
    ap.add_argument("--rep", type=int, action="append", help="repetition index (repeatable); default 0-4")
    ap.add_argument("--api-key-env", help="name of the environment variable holding the key (never the key itself)")
    ap.add_argument("--system", choices=("lit40", "none"), default=None,
                    help="system message: lit40 = the shared system line of `benchmarks/llm_alone_lit40/configs/system.v1.txt` (default for hosted routes), none (default for vllm)")
    ap.add_argument("--repair-form", choices=("single", "chat"), default=None,
                    help="D-P5R repair: single = one growing user message (default hosted), chat = multi-turn (default vllm)")
    ap.add_argument("--temperature", type=float)
    ap.add_argument("--top-p", type=float)
    ap.add_argument("--seed-base", type=int, help="if set, seed = seed_base + rep (providers that accept a seed)")
    ap.add_argument("--max-tokens", type=int, default=32000)
    ap.add_argument("--dry-print", action="store_true", help="print the rendered prompt(s) and exit; no call is made")
    a = ap.parse_args(argv)

    gen = {"max_tokens": a.max_tokens, "temperature": a.temperature, "top_p": a.top_p}
    system_mode = a.system or ("none" if a.provider == "vllm" else "lit40")
    system = lit40_system() if system_mode == "lit40" else None
    form = a.repair_form or ("chat" if a.provider == "vllm" else "single")
    reps = a.rep if a.rep is not None else list(range(5))
    outdir = a.out / a.arm / a.tag
    ok_all = True

    def provider(rep):
        g = dict(gen)
        if a.seed_base is not None:
            g["seed"] = a.seed_base + rep
        return make_provider(a.provider, a.model, a.api_key_env, **g)

    if a.arm in ("C2",):
        allc = c2_cases()
    elif a.arm == "C3":
        allc = sorted(c3_manifest()["cases"])
    else:
        allc = sorted(IDMAP)
    cases = a.case or allc
    for c in cases:
        if c not in allc:
            raise SystemExit(f"unknown case {c!r} for arm {a.arm}")
    for c in cases:
        for rep in reps:
            out = outdir / f"{c}__r{rep}.json"
            if a.dry_print:
                print({"C2": c2_prompt, "C3": c3_prompt}.get(a.arm, lambda x: prompts_d.VARIANTS[a.arm[2:4]]((PACKETS / f"{IDMAP[x]}.md").read_text()))(c))
                break
            if done(out):
                continue
            meta = {"arm": a.arm, "tag": a.tag, "case": c, "rep": rep, "model": a.model, "provider": a.provider}
            if a.arm.startswith("D-"):
                ok_all &= run_d(provider(rep), a.arm[2:], c, rep, system, form, meta, out)
            else:
                user = {"C2": c2_prompt, "C3": c3_prompt}[a.arm](c)
                ok_all &= run_simple(provider(rep), system, user, meta, out)
    if not a.dry_print:
        print(f"{a.arm}: {len(cases) * len(reps)} slot(s) -> {outdir}")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
