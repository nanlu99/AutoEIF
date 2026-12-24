"""Index the collected replies and queue the kernel work.  Pure Python (no kernel): login node is fine.

usage: python -m experiments.spec_validation.prepare [MODEL ...]
Writes WORK/attempts.txt (every "model input rep"), WORK/queue.txt (ONE attempt per distinct normalized dict whose kernel run is not
complete: identical dicts from different models/reps share one run).
Reply layout (the interface with the collector): REPLIES/<model>/<input_id>/rep<k>.txt = the raw reply text."""
from __future__ import annotations

import sys

from .common import RAW, REPLIES, WORK, key_of, list_replies, read_reply
from .parse_reply import parse_reply
from .run_one import kernel_summary_path, load


def main():
    models = sys.argv[1:] or sorted({p.name for d in (RAW, REPLIES) if d.is_dir() for p in d.iterdir() if p.is_dir()})
    attempts, queue, seen = [], [], set()
    for m in models:
        for i, k in list_replies(m):
            attempts.append((m, i, k))
            text, _ = read_reply(m, i, k)
            p = parse_reply(text)
            if p["status"] == "ok" and p["decision"] == "accept":
                key = key_of(p["normalized"])
                ks = load(kernel_summary_path(key))
                if key not in seen and not (ks and ks.get("complete")):
                    seen.add(key)
                    queue.append((m, i, k))
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / "attempts.txt").write_text("".join(" ".join(a) + "\n" for a in attempts))
    (WORK / "queue.txt").write_text("".join(" ".join(a) + "\n" for a in queue))
    print(f"{len(attempts)} attempts, {len(queue)} distinct kernel runs queued -> {WORK}/queue.txt")


if __name__ == "__main__":
    main()
