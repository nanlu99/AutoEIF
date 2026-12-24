"""Repo locations and the import setup every entry point needs.

``autoeif`` is not pip-installed in the benchmark environment; it is imported
from ``<repo>/src``. Rather than make every caller remember ``PYTHONPATH=src``,
:func:`ensure_autoeif_importable` does it once, and — like the repo's own
``conftest.py`` — *prepends* so a stray global install cannot shadow the tree
actually being measured. A benchmark that silently measured a different
installation than the one its provenance block names would be worse than no
benchmark.
"""
from __future__ import annotations

import sys
from pathlib import Path

__all__ = [
    "REPO_ROOT", "BENCH_ROOT", "MANIFEST", "MANIFEST_DIR", "RESULTS_DIR",
    "SPECS_DIR", "REFERENCES_DIR",
    "BASELINE_POINTER", "designated_baseline", "ensure_autoeif_importable",
]

# harness/ -> literature_eif/ -> benchmarks/ -> repo root
BENCH_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = BENCH_ROOT.parents[1]

MANIFEST = BENCH_ROOT / "manifest.yaml"
MANIFEST_DIR = BENCH_ROOT / "manifest.d"
RESULTS_DIR = BENCH_ROOT / "results"
BASELINE_POINTER = RESULTS_DIR / "BASELINE"
SPECS_DIR = BENCH_ROOT / "specs"
REFERENCES_DIR = BENCH_ROOT / "references"


def ensure_autoeif_importable() -> Path:
    """Put ``<repo>/src`` and the repo root on ``sys.path``; return the root."""
    src = REPO_ROOT / "src"
    for entry in (str(REPO_ROOT), str(src)):
        if entry not in sys.path:
            sys.path.insert(0, entry)
    return REPO_ROOT


def designated_baseline() -> Path | None:
    """The frozen baseline the regression gate compares against.

    ``results/`` may hold several ``baseline_<sha>.json`` files, including
    partial ones. Sorting them by name picks by *hexadecimal accident*, so the
    gate would compare the full corpus against a partial file: every unmeasured
    row skipped as "no baseline entry yet", and every known false accept reported
    as newly introduced. A gate that cannot see the baseline is not a gate.

    So the designated baseline is named explicitly in ``results/BASELINE`` rather
    than inferred. The fallback is modification time; it is never lexicographic.
    Returns ``None`` when no baseline has been measured yet.
    """
    if BASELINE_POINTER.is_file():
        name = BASELINE_POINTER.read_text(encoding="utf-8").strip()
        if name:
            candidate = RESULTS_DIR / name
            if candidate.is_file():
                return candidate
            raise FileNotFoundError(
                f"{BASELINE_POINTER} names {name!r}, which does not exist. "
                f"Re-merge, or point it at one of: "
                f"{sorted(f.name for f in RESULTS_DIR.glob('baseline_*.json'))}"
            )
    files = list(RESULTS_DIR.glob("baseline_*.json"))
    if not files:
        return None
    return max(files, key=lambda f: f.stat().st_mtime)
