"""One switch for keeping the artifacts of the Lean-gated source-certificate tests.

Setting ``AUTOEIF_TEST_ARTIFACT_DIR`` to an existing absolute directory makes the
``test_joined_*`` modules keep what they compile and record, instead of leaving it
in pytest's temporary directory:

* each module writes its sources, transcripts and receipt into a fresh
  sub-directory ``<dir>/<module name>`` (``<dir>/<module name>-<test name>`` for a
  module that keeps one directory per test); an existing sub-directory is never
  overwritten;
* the few modules that compile a long chain of Lean dependencies reuse compiled
  dependency ``.olean`` files from ``<dir>/olean-cache``. The cache saves time
  only: a receipt records which modules were served from it and whether the
  compile was cold.

With the variable unset nothing is kept and no cache is used.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

ENV_VAR = "AUTOEIF_TEST_ARTIFACT_DIR"


def _base() -> str | None:
    value = os.environ.get(ENV_VAR)
    return value or None


def artifact_dir(module_file: str, test_name: str | None = None) -> str | None:
    """Sub-directory of ``$AUTOEIF_TEST_ARTIFACT_DIR`` for one module (or one test).

    Returns ``None`` when the variable is unset. The caller creates the directory.
    """
    base = _base()
    if base is None:
        return None
    name = Path(module_file).stem
    if test_name is not None:
        name = f"{name}-{re.sub(r'[^A-Za-z0-9_.-]', '_', test_name)}"
    return str(Path(base) / name)


def olean_cache_dir() -> str | None:
    """Directory for reusable compiled dependency ``.olean`` files, or ``None``."""
    base = _base()
    return None if base is None else str(Path(base) / "olean-cache")


def create_artifact_dir(module_file: str, test_name: str | None = None) -> Path | None:
    """Create and return the fresh sub-directory of :func:`artifact_dir`, or ``None`` when unset.

    The base must be an existing absolute directory without ``..`` or a symbolic
    link on its path, and the sub-directory must not exist yet: an existing one
    is never reused or overwritten.
    """
    configured = artifact_dir(module_file, test_name)
    if configured is None:
        return None
    destination = Path(configured)
    assert destination.is_absolute() and ".." not in destination.parts, destination
    assert destination != Path("/") and destination.parent.is_dir(), destination
    assert all(not p.is_symlink() for p in (destination, *destination.parents)), destination
    destination.mkdir()
    return destination
