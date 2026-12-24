"""Write one JSON per F04 reply (7 models x 5 repetitions) from the raw reply records of arm C3.

usage: extract_f04_replies.py OUT_DIR --hosted HOSTED_ROOT [--local-tars RAW_LOCAL_DIR]
  HOSTED_ROOT  directory holding <tag>/F04_infinite_discounted__r<seed>.json for haiku55, sonnet55, luna6, dsflash
               (the stored replies of the original collection; they are not part of the repository)
  RAW_LOCAL_DIR  experiments/module_replacement/raw_local (default: next to this package); the F04 records of the three local models
               are read from <model>/C3.tar.zst (needs the `zstd` command)
Each output file records the model, repetition, the raw reply text (as returned, path-scrubbed), the extracted phi string and the
sha256 of the raw record it was taken from. Reasoning traces are not copied (the local ones stay in raw_local/*/C3.tar.zst)."""
import argparse
import hashlib
import io
import json
import re
import subprocess
import tarfile
from pathlib import Path

CASE = "F04_infinite_discounted"
HOSTED = [("haiku55", "Claude Haiku 5.5"), ("sonnet55", "Claude Sonnet 5.5"), ("luna6", "OpenAI gpt-6-luna"),
          ("dsflash", "DeepSeek deepseek-flash")]
LOCAL = [("qwen27b", "Qwen3.8-27B"), ("llama70b", "Llama 3.1 70B"), ("llama8b", "Llama 3.1 8B")]

_PATH = re.compile(r"/n/[A-Za-z0-9_.@+/=~-]+|/(?:home|Users)/[A-Za-z0-9_.@+/=~-]+")


def scrub(s: str) -> str:
    return _PATH.sub("<path>", s)


def extract_phi(text: str):
    """The value of the key "phi" of the reply when the reply is (or contains one balanced) JSON object, else None."""
    t = text.strip()
    candidates = [t]
    i = t.find("{")
    if i >= 0:
        depth = 0
        instr = esc = False
        for j in range(i, len(t)):
            c = t[j]
            if instr:
                esc = (c == "\\" and not esc)
                if c == '"' and not esc:
                    instr = False
                continue
            if c == '"':
                instr = True
            elif c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    candidates.append(t[i:j + 1])
                    break
    for c in candidates:
        try:
            obj = json.loads(c)
        except ValueError:
            continue
        if isinstance(obj, dict) and isinstance(obj.get("phi"), str):
            return obj["phi"]
    return None


def write(out: Path, tag: str, name: str, rep: int, raw_bytes: bytes, rec: dict):
    text = rec.get("content") or ""
    obj = {"case": CASE, "model": name, "model_tag": tag, "rep": rep, "seed": rec.get("seed", rec.get("seed_label")),
           "raw_record_sha256": hashlib.sha256(raw_bytes).hexdigest(),
           "prompt_sha256": rec.get("prompt_sha256"), "finish_reason": rec.get("finish_reason"),
           "raw_text": scrub(text), "phi": extract_phi(text)}
    (out / f"{tag}__rep{rep}.json").write_text(json.dumps(obj, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--hosted", type=Path, required=True)
    ap.add_argument("--local-tars", type=Path, default=Path(__file__).resolve().parent.parent / "raw_local")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for tag, name in HOSTED:
        for rep in range(5):
            p = a.hosted / tag / f"{CASE}__r{100 + rep}.json"
            b = p.read_bytes()
            write(a.out, tag, name, rep, b, json.loads(b))
    for tag, name in LOCAL:
        raw = subprocess.run(["zstd", "-dc", str(a.local_tars / tag / "C3.tar.zst")], check=True, capture_output=True).stdout
        with tarfile.open(fileobj=io.BytesIO(raw)) as tf:
            for m in tf.getmembers():
                mt = re.search(rf"{CASE}__r(\d+)\.json$", m.name)
                if mt:
                    b = tf.extractfile(m).read()
                    rec = json.loads(b)
                    write(a.out, tag, name, rec["rep"], b, rec)


if __name__ == "__main__":
    main()
