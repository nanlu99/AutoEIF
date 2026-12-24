"""Shared helpers of the two worked-example drivers (no mathematics of its own).

The drivers compare AutoEIF's output with the stated values
and with an independent exact-rational re-computation written only with
``fractions.Fraction``.
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]

try:  # pragma: no cover - environment dependent
    import autoeif  # noqa: F401
except ImportError:  # run from a checkout without installation
    sys.path.insert(0, str(REPO / "src"))

_PATH = re.compile(r"/(?:n|home|scratch|tmp|var|usr|opt)/[^\s\"'<>,;)\]]+")


def scrub(text: str) -> str:
    """Replace absolute runtime paths by a placeholder."""
    return _PATH.sub("<path>", text)


def scrub_obj(value: Any) -> Any:
    if isinstance(value, str):
        return scrub(value)
    if isinstance(value, list):
        return [scrub_obj(v) for v in value]
    if isinstance(value, dict):
        return {k: scrub_obj(v) for k, v in value.items()}
    return value


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def frac(value: Any) -> Fraction:
    return Fraction(str(value))


def dump_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
                    encoding="utf-8")


class Checks:
    """Collects named pass/fail checks and prints them."""

    def __init__(self) -> None:
        self.rows: list[tuple[str, bool, str]] = []

    def expect(self, name: str, ok: bool, detail: str = "") -> bool:
        self.rows.append((name, bool(ok), detail))
        print(f"  [{'ok' if ok else 'FAIL'}] {name}" + (f": {detail}" if detail else ""))
        return bool(ok)

    @property
    def passed(self) -> bool:
        return all(ok for _, ok, _ in self.rows)

    def as_dict(self) -> dict[str, Any]:
        return {"all_passed": self.passed,
                "checks": [{"name": n, "passed": ok, "detail": d} for n, ok, d in self.rows]}


def solve_matrix_exact(matrix: list[list[Fraction]], rhs: list[list[Fraction]]) -> list[list[Fraction]]:
    """Gauss-Jordan solve of ``matrix @ X = rhs`` in exact rationals."""
    n = len(matrix)
    aug = [list(matrix[i]) + list(rhs[i]) for i in range(n)]
    width = len(aug[0])
    for col in range(n):
        pivot = next(r for r in range(col, n) if aug[r][col] != 0)
        aug[col], aug[pivot] = aug[pivot], aug[col]
        scale = aug[col][col]
        aug[col] = [v / scale for v in aug[col]]
        for r in range(n):
            if r != col and aug[r][col] != 0:
                f = aug[r][col]
                aug[r] = [a - f * b for a, b in zip(aug[r], aug[col])]
    return [row[n:width] for row in aug]


def matmul(a: list[list[Fraction]], b: list[list[Fraction]]) -> list[list[Fraction]]:
    cols = list(zip(*b))
    return [[sum((x * y for x, y in zip(row, col)), Fraction(0)) for col in cols] for row in a]


def transpose(a: list[list[Fraction]]) -> list[list[Fraction]]:
    return [list(c) for c in zip(*a)]


#: Directories of an execution leaf that are the Lean runner's own build scratch (the
#: compiled audit module, under a randomly named subdirectory): not part of the result,
#: so neither copied nor listed.
LEAF_SCRATCH_DIRS = frozenset({"_audit"})


def copy_leaf(leaf: Path, dest: Path) -> list[str]:
    """Copy the files of an AutoEIF execution leaf, scrubbing runtime paths in text files.

    Returns the copied paths relative to the leaf. The runner's build scratch
    (:data:`LEAF_SCRATCH_DIRS`) is skipped."""
    dest.mkdir(parents=True, exist_ok=True)
    names = []
    for path in sorted(leaf.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(leaf)
        if LEAF_SCRATCH_DIRS.intersection(rel.parts[:-1]):
            continue
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            shutil.copyfile(path, target)
        else:
            target.write_text(scrub(text), encoding="utf-8")
        names.append(str(rel))
    return names
