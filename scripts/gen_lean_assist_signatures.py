"""Write ``src/autoeif/lean_assist/data/library_signatures.txt`` from ``library_identifiers.txt``.

Run with the pinned Lean environment sourced (it starts one ``lean`` process that imports Mathlib,
which needs a few GiB of memory):

    PYTHONPATH=src python scripts/gen_lean_assist_signatures.py [--check]

Each identifier is checked with ``#check @<name>`` after the imports and ``open`` lines of the statement
prelude. The file lists the signature of every identifier that resolves and, on stderr, the identifiers
that do not. No proof body is involved: ``#check`` prints the type only. ``--check`` writes nothing and
exits 1 when the committed file differs from what Lean prints.
"""
from __future__ import annotations

import argparse
import re
import sys
import tempfile

from autoeif.lean_assist import signatures
from autoeif.lean_assist.lean_io import compile_lean, messages
from autoeif.lean_assist.library import frozen_prelude


def generate() -> tuple[str, list[str]]:
    names = signatures.identifiers()
    prelude = frozen_prelude()
    header = prelude.rstrip("\n") + "\n\n"
    body = "".join(f'#print "@@@ {n}"\n#check @{n}\n' for n in names)
    with tempfile.TemporaryDirectory() as tmp:
        run = compile_lean(header + body, tmp, timeout=1800, name="Signatures.lean")
    if not run.ran:
        raise SystemExit(f"lean did not run: {run.reason}")
    first = header.count("\n") + 1
    failed_lines = {m.line for m in messages(run.output) if m.severity == "error"}
    failed = [names[(ln - first) // 2] for ln in sorted(failed_lines) if 0 <= (ln - first) // 2 < len(names)]
    warned = [names[(m.line - first) // 2] for m in messages(run.output)
              if m.severity == "warning" and 0 <= (m.line - first) // 2 < len(names)]
    for n in warned:
        print(f"warning for: {n}", file=sys.stderr)
    entries = []
    for chunk in re.split(r"(?m)^@@@ ", run.output)[1:]:
        lines = chunk.split("\n")[1:]
        got: list[str] = []
        for ln in lines:
            if re.match(r"^\S+\.lean:\d+:\d+: ", ln):
                if got:
                    break
                continue
            if got or ln.startswith("@"):
                got.append(ln)
        if got:
            entries.append(" ".join(" ".join(got).split()))
    return "\n".join(entries) + "\n", failed + warned


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    text, failed = generate()
    for n in failed:
        print(f"unresolved: {n}", file=sys.stderr)
    target = signatures.SIGNATURES_PATH
    if args.check:
        return 0 if target.read_text(encoding="utf-8") == text and not failed else 1
    target.write_text(text, encoding="utf-8")
    print(f"wrote {target} ({len(text.splitlines())} signatures)")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
