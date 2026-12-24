#!/usr/bin/env python3
"""Check the citation keys of the literature corpus against its BibTeX files.

Families author their own ``refs_<X>.bib`` (shared keys live in
``refs_shared.bib``) so that parallel authors never write the same file. This
merges them in memory and **checks the manifest against the result**: every
``bibkey`` a benchmark cites must exist, and a key defined twice with different
content is reported rather than silently resolved by whichever file was read
last.

A benchmark whose citation key does not resolve is a benchmark whose formula
cannot be traced to a source, which is the one thing this corpus may not have.
``benchmarks/literature_eif/tests/test_manifest_schema.py`` runs the same check.

Usage
-----
    python scripts/merge_benchmark_bib.py      # exit status 1 on a problem
"""
from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "src"))

from benchmarks.literature_eif.harness.paths import (  # noqa: E402
    BENCH_ROOT,
    MANIFEST,
)

_ENTRY = re.compile(r"@(\w+)\s*\{\s*([^,\s]+)\s*,", re.MULTILINE)


def parse_entries(text: str) -> Dict[str, str]:
    """Split a .bib file into ``{key: raw entry text}`` by brace matching."""
    out: Dict[str, str] = {}
    for m in _ENTRY.finditer(text):
        start = m.start()
        depth, i = 0, text.index("{", start)
        while i < len(text):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    break
            i += 1
        out[m.group(2)] = text[start:i + 1]
    return out


def collect(paths: List[Path]) -> Tuple[Dict[str, str], List[str]]:
    merged: Dict[str, str] = {}
    problems: List[str] = []
    origin: Dict[str, str] = {}
    for path in paths:
        if not path.is_file():
            continue
        for key, entry in parse_entries(path.read_text(encoding="utf-8")).items():
            if key in merged and _norm(merged[key]) != _norm(entry):
                problems.append(
                    f"key {key!r} defined differently in {origin[key]} and "
                    f"{path.name}; the later definition was NOT applied"
                )
                continue
            merged.setdefault(key, entry)
            origin.setdefault(key, path.name)
    return merged, problems


def _norm(entry: str) -> str:
    return re.sub(r"\s+", " ", entry).strip().lower()


def cited_keys() -> List[str]:
    if not MANIFEST.is_file():
        return []
    from benchmarks.literature_eif.harness.schema import Manifest

    keys = set()
    for row in Manifest.load(MANIFEST).rows:
        keys.add(row.source_citation.bibkey)
        if row.reference_eif is not None:
            keys.add(row.reference_eif.citation.bibkey)
    return sorted(k for k in keys if k)


def main() -> int:
    sources = sorted(BENCH_ROOT.glob("refs_*.bib"))
    merged, problems = collect(sources)
    print(f"merged {len(merged)} entries from {len(sources)} family file(s)")

    missing = [k for k in cited_keys() if k not in merged]
    if missing:
        problems.append(
            f"{len(missing)} manifest citation key(s) have no BibTeX entry: "
            f"{', '.join(missing)}"
        )
    for p in problems:
        print(f"  PROBLEM: {p}", file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
