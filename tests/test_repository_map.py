"""The README "Repository map" names every top-level directory, and the directory README files exist.

Fast and offline: reads file names and the README text only. The map describes the git
repository; the source distribution has no ``experiments/``, and without it the module is skipped.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

pytestmark = pytest.mark.skipif(not (ROOT / "experiments").is_dir(),
                                reason="experiments/ is not part of the source distribution")

#: Directories that are tool or build output, not part of the repository's content.
_IGNORED = {"build", "dist", "node_modules", "site", "htmlcov"}

#: Directory README files that the repository map links to.
_REQUIRED_READMES = [
    "benchmarks/README.md",
    "experiments/README.md",
    "results/README.md",
    "tests/README.md",
    "src/autoeif/README.md",
]

#: Top-level files of the community and release documentation.
_REQUIRED_FILES = ["README.md", "CONTRIBUTING.md", "SECURITY.md", "ARCHITECTURE.md", "CITATION.cff", "LICENSE"]


def _top_level_dirs() -> list[str]:
    names = []
    for p in sorted(ROOT.iterdir()):
        if not p.is_dir() or p.name.startswith(".") or p.name.startswith("_"):
            continue
        if p.name in _IGNORED or p.name.endswith(".egg-info"):
            continue
        names.append(p.name)
    return names


def _map_section() -> str:
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    m = re.search(r"^## Repository map\s*$(.*?)(?=^## )", text, flags=re.S | re.M)
    assert m, "README.md has no 'Repository map' section"
    return m.group(1)


def test_every_top_level_directory_is_in_the_repository_map():
    rows = re.findall(r"^\| \[?`([A-Za-z0-9_./-]+)/`", _map_section(), flags=re.M)
    listed = {r.split("/", 1)[0] for r in rows}
    missing = [d for d in _top_level_dirs() if d not in listed]
    assert not missing, f"top-level directories missing from the README 'Repository map': {missing}"


def test_repository_map_names_only_existing_directories():
    rows = re.findall(r"^\| \[?`([A-Za-z0-9_./-]+)/`", _map_section(), flags=re.M)
    assert rows, "no directory rows found in the Repository map"
    absent = [r for r in rows if not (ROOT / r).is_dir()]
    assert not absent, f"Repository map rows without a directory: {absent}"


def test_directory_readmes_and_community_files_exist():
    missing = [p for p in _REQUIRED_READMES + _REQUIRED_FILES if not (ROOT / p).is_file()]
    assert not missing, f"missing files: {missing}"


def test_relative_markdown_links_of_the_entry_documents_resolve():
    docs = ["README.md", "CONTRIBUTING.md", "SECURITY.md", "experiments/README.md",
            "benchmarks/README.md", "results/README.md"]
    broken = []
    for rel in docs:
        path = ROOT / rel
        for target in re.findall(r"\]\(([^)\s]+)\)", path.read_text(encoding="utf-8")):
            if re.match(r"^[a-z][a-z0-9+.-]*:", target) or target.startswith("#"):
                continue
            file_part = target.split("#", 1)[0]
            if file_part and not (path.parent / file_part).resolve().exists():
                broken.append(f"{rel} -> {target}")
    assert not broken, f"broken relative links: {broken}"
