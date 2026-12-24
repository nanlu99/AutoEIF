"""The experiment hook patches apply to the shipped ``src/``.

Three experiments run a hooked copy of ``src/``: ``experiments/spec_validation`` (M1 replaced),
``experiments/projection_ablation`` (M3 bypassed) and arm C2 of ``experiments/module_replacement``
(the derivative replaced by the recorded model reply). Each ``make_hooked_kernel.sh`` copies ``src/``
and applies its ``hook.patch``; it stops when a context line of the patch no longer matches. An edit
of ``src/`` near a hunk therefore breaks the experiment without touching it; this test reports it.

Each patch is applied with ``git apply`` (exact context, no fuzz) to a copy of the files it names, in
a scratch repository under ``tmp_path``. The patched files must still compile, and the hook must be
present exactly as the experiment describes it. No Lean and no import of the patched package.
"""
from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
EXPERIMENTS = ROOT / "experiments"

# patch path -> (files it must name, one added line that identifies the hook)
PATCHES = {
    "experiments/spec_validation/hook.patch": (
        {"src/autoeif/spec.py", "src/autoeif/pipeline.py"},
        "_M1_ABLATION = None",
    ),
    "experiments/projection_ablation/hook.patch": (
        {"src/autoeif/pipeline.py"},
        'if os.environ.get("AUTOEIF_M3_OFF") == "1":',
    ),
    "experiments/module_replacement/c2/hook.patch": (
        {"src/autoeif/pipeline.py"},
        "DERIVATIVE_REPLACEMENT = None",
    ),
}

pytestmark = [
    pytest.mark.skipif(not EXPERIMENTS.is_dir(), reason="experiments/ is not part of the source distribution"),
    pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed"),
]


def _named_files(patch: str) -> set[str]:
    return set(re.findall(r"^\+\+\+ b/(\S+)$", patch, flags=re.MULTILINE))


def _git(cwd: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, timeout=60)


@pytest.mark.parametrize("patch_path", sorted(PATCHES))
def test_hook_patch_applies_to_the_shipped_src(patch_path: str, tmp_path: Path) -> None:
    expected_files, hook_line = PATCHES[patch_path]
    patch_file = ROOT / patch_path
    patch = patch_file.read_text(encoding="utf-8")
    files = _named_files(patch)
    assert files == expected_files, f"{patch_path} names {sorted(files)}"

    # A scratch repository of its own, so git never resolves paths against an enclosing checkout.
    assert _git(tmp_path, "init", "-q", ".").returncode == 0
    for rel in files:
        dest = tmp_path / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / rel, dest)

    check = _git(tmp_path, "apply", "--check", "-p1", str(patch_file))
    assert check.returncode == 0, (
        f"{patch_path} no longer applies to src/: regenerate its context lines against src/ "
        f"without changing its added and removed lines\n{check.stderr}")

    applied = _git(tmp_path, "apply", "-p1", str(patch_file))
    assert applied.returncode == 0, applied.stderr
    for rel in files:
        source = (tmp_path / rel).read_text(encoding="utf-8")
        compile(source, rel, "exec")
    assert any(hook_line in (tmp_path / rel).read_text(encoding="utf-8") for rel in files)


@pytest.mark.parametrize("patch_path", sorted(PATCHES))
def test_hook_is_absent_from_the_shipped_src(patch_path: str) -> None:
    _, hook_line = PATCHES[patch_path]
    for rel in PATCHES[patch_path][0]:
        assert hook_line not in (ROOT / rel).read_text(encoding="utf-8"), f"{rel} carries the experiment hook"


@pytest.mark.parametrize("patch_path", sorted(PATCHES))
def test_make_hooked_kernel_applies_this_patch(patch_path: str) -> None:
    script = (ROOT / patch_path).parent / "make_hooked_kernel.sh"
    text = script.read_text(encoding="utf-8")
    assert 'patch -p1 < "$HERE/hook.patch"' in text
    assert "set -euo pipefail" in text
