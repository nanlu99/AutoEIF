"""Seed the checkout's Lean build dir with prebuilt oleans whose adjacent
source files are byte-identical to the pinned StatLean source.

This source comparison does not authenticate the copied olean bytes.

The prebuilt tree is only read, never written. This copies *out* of the
read-only prebuilt tree into ``lean/build/lib`` inside the checkout, so that
`lean` can resolve the whole import closure from one directory. Modules whose
pinned source differs from the prebuilt tree are deliberately NOT copied — those
must be compiled from the pin by ``build_pinned.sh``, otherwise a certificate
would be checked against code that is not the pinned revision.

Usage: uv run --no-sync python lean/scripts/seed_prebuilt.py <Root.Module.Name>
Prints the modules that still need compiling, in dependency order.
"""
from __future__ import annotations

import filecmp
import re
import shutil
import sys
from pathlib import Path

from autoeif.formal.config import LeanConfig

CONFIG = LeanConfig()
PIN = CONFIG.statlean_src
BUILT = CONFIG.prebuilt_root
OUT = Path(__file__).resolve().parents[1] / "build" / "lib"


def _imports(mod: str) -> list[str]:
    p = PIN / (mod.replace(".", "/") + ".lean")
    if not p.exists():
        return []
    out = []
    for line in p.read_text().splitlines():
        m = re.match(r"^import\s+(StatLean\.\S+)", line)
        if m:
            out.append(m.group(1))
        elif line.strip() and not line.startswith(("import", "--", "/-")):
            break
    return out


def closure(root: str) -> list[str]:
    seen: set[str] = set()
    order: list[str] = []

    def visit(m: str) -> None:
        if m in seen:
            return
        seen.add(m)
        for d in _imports(m):
            visit(d)
        order.append(m)

    visit(root)
    return order


def main(root: str) -> int:
    if not re.fullmatch(r"StatLean(?:\.[A-Za-z_][A-Za-z_0-9]*)+", root):
        print(f"invalid StatLean module name: {root}", file=sys.stderr)
        return 1
    provenance = CONFIG.source_provenance()
    if provenance["statlean_source_status"] != "matches_requested":
        print(
            "AUTOEIF_STATLEAN_SRC must be clean at the requested revision; "
            f"source status: {provenance['statlean_source_status']}, "
            f"measured revision: {provenance['statlean_source_rev']}",
            file=sys.stderr,
        )
        return 1
    if not BUILT.is_dir():
        print("set AUTOEIF_LEAN_PREBUILT to the existing prebuilt tree", file=sys.stderr)
        return 1
    if OUT.is_symlink() or OUT.parent.is_symlink():
        print(f"refusing a symlinked build output: {OUT}", file=sys.stderr)
        return 1
    need: list[str] = []
    copied = 0
    for mod in closure(root):
        rel = mod.replace(".", "/")
        src_lean = PIN / f"{rel}.lean"
        built_lean = BUILT / f"{rel}.lean"
        built_olean = BUILT / ".lake" / "build" / "lib" / "lean" / f"{rel}.olean"
        dst = OUT / f"{rel}.olean"
        if not dst.resolve().is_relative_to(OUT.resolve()):
            print(f"refusing an output path outside the local build: {dst}", file=sys.stderr)
            return 1
        identical = (
            built_lean.exists()
            and src_lean.exists()
            and filecmp.cmp(src_lean, built_lean, shallow=False)
        )
        if identical and built_olean.exists():
            if not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(built_olean, dst)
                copied += 1
        else:
            need.append(mod)

    print(f"seeded {copied} prebuilt olean(s) into {OUT}", file=sys.stderr)
    for m in need:
        print(m)
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] in ("-h", "--help"):
        print(__doc__.strip(), file=sys.stderr)
        raise SystemExit(2)
    raise SystemExit(main(sys.argv[1]))
