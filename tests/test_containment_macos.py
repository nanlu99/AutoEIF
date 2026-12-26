"""The macOS boundary: the `sandbox-exec` profile, its probe, and the shell copy.

These tests run on every system. They read the profile AutoEIF would hand to
`sandbox-exec` and drive the probe with stand-ins for that program. Whether the
macOS kernel enforces the profile is what `test_containment.py` measures when it
runs on a Mac: there its tests use this boundary.
"""
from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest

from autoeif.formal import containment

ROOT = Path(__file__).resolve().parents[1]
BASH = shutil.which("bash")


@pytest.fixture
def tree(tmp_path):
    """A stand-in Lean installation; the names hold a space and a quote."""
    base = tmp_path.resolve()
    lean = base / "tool chain" / "bin" / "lean"
    lean.parent.mkdir(parents=True)
    lean.write_text("#!/bin/bash\necho 'Lean (version 4.29.1)'\n")
    lean.chmod(0o755)
    libs = [base / "lib'1", base / "lib2"]
    for d in (*libs, base / "work"):
        d.mkdir()
    return base, lean, [str(p) for p in containment.lean_ro_paths(lean, ":".join(map(str, libs)))]


def _parts(args):
    """The parameters and the profile of a `sandbox-exec` argument list."""
    assert args[-2] == "-p" and len(args) % 2 == 0
    params = dict(a.split("=", 1) for f, a in zip(args[:-2:2], args[1:-2:2]) if f == "-D")
    return params, args[-1]


def test_the_profile_allows_the_listed_paths_and_nothing_else(tree) -> None:
    base, lean, ro = tree
    params, profile = _parts(containment._profile_args(base / "work", ro, str(lean)))
    assert profile.startswith("(version 1) (deny default) ")
    # The last matching rule decides, so these two hold against every rule above.
    assert profile.endswith(" (deny process-fork) (deny network*)")
    assert re.findall(r"\(allow [^()]*file-write\*[^()]*(\(.*?\)\))", profile) == [
        '(subpath (param "WORKDIR"))']
    assert params["WORKDIR"] == str(base / "work")
    read = [v for k, v in params.items() if k.startswith("READ")]
    assert read == [str(base / "tool chain"), str(base / "lib'1"), str(base / "lib2")]
    for name, path in params.items():
        assert f'(param "{name}")' in profile, "a parameter the profile does not use"
        assert path == "/" or path not in profile, "paths go in as parameters, never as profile text"
    # Above the listed paths: names and attributes only.
    above = {v for k, v in params.items() if k.startswith("ABOVE")}
    assert {"/", str(base)} <= above
    assert re.findall(r"\(allow ([^()]*) \(literal \(param \"ABOVE0\"\)\)", profile) == ["file-read-metadata"]


def test_a_symlinked_path_is_listed_by_its_real_name(tree) -> None:
    """The macOS kernel compares a rule with the resolved path; the name the
    caller uses must still be looked up on the way there."""
    base, lean, _ro = tree
    link = base / "link"
    link.symlink_to(base / "lib2")
    params, _profile = _parts(containment._profile_args(base / "work", [str(link)], str(lean)))
    assert params["READ0"] == str(base / "lib2")
    assert str(link) in {v for k, v in params.items() if k.startswith("ABOVE")}


def test_the_command_runs_with_a_reduced_environment(tree) -> None:
    base, lean, ro = tree
    cont = containment.Containment(True, containment.MECHANISM_SANDBOX_EXEC, "", None, tuple(ro),
                                   "/usr/bin/sandbox-exec")
    argv, env = containment.wrap(
        [str(lean), "-o", "x.olean", "x.lean"], workdir=base / "work", containment=cont,
        env={"LEAN_PATH": "a:b", "PATH": "/usr/bin", "LANG": "C", "SECRET": "s", "HOME": "/home/me"})
    assert argv[0] == "/usr/bin/sandbox-exec" and argv[-4:] == [str(lean), "-o", "x.olean", "x.lean"]
    work = str(base / "work")
    assert env == {"LEAN_PATH": "a:b", "PATH": "/usr/bin", "LANG": "C", "TMPDIR": work, "HOME": work,
                   "LEAN_SYSROOT": str(base / "tool chain")}


@pytest.mark.skipif(BASH is None, reason="needs bash")
def test_the_bundle_verifier_builds_the_same_arguments(tree) -> None:
    """`verify_bundle.sh` runs without Python, so it builds the profile itself."""
    base, lean, ro = tree
    script = (ROOT / "scripts" / "verify_bundle.sh").read_text(encoding="utf-8")
    functions = []
    for name in ("absolute_dir", "readable_paths", "with_parents", "sandbox_exec_args"):
        found = re.search(rf"^{name}\(\) {{.*?^}}", script, re.M | re.S)
        assert found, f"{name} not found in verify_bundle.sh"
        functions.append(found.group(0))
    out = subprocess.run(
        [BASH, "-c", "set -u\n" + "\n".join(functions) + '\nsandbox_exec_args "$WORK" "$LEAN"'],
        env={"PATH": "/usr/bin:/bin", "LEAN": str(lean), "LEAN_PATH": ":".join(ro[1:]),
             "WORK": str(base / "work")}, capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    assert out.stdout.splitlines() == containment._profile_args(base / "work", ro, str(lean))


def _stand_in(tmp_path, monkeypatch, body: str) -> None:
    """Put a `sandbox-exec` made of ``body`` on PATH and pretend to be on macOS."""
    d = tmp_path / "bin"
    d.mkdir()
    (d / "sandbox-exec").write_text("#!/bin/bash\n" + body, encoding="utf-8")
    (d / "sandbox-exec").chmod(0o755)
    monkeypatch.setenv("PATH", f"{d}:/usr/bin:/bin")
    monkeypatch.delenv(containment.DISABLE_ENV, raising=False)
    monkeypatch.setattr(containment, "_on_macos", lambda: True)


@pytest.mark.parametrize("body, reason", [
    # Runs the command but enforces nothing.
    ('while [ "$1" = -D ] || [ "$1" = -p ]; do shift 2; done\nexec "$@"\n',
     "a write outside the workdir landed"),
    # What macOS answers inside another sandbox.
    ("echo 'sandbox-exec: sandbox_apply: Operation not permitted' >&2\nexit 71\n",
     "sandbox_apply: Operation not permitted"),
])
def test_the_probe_asks_what_the_sandbox_does_not_whether_it_exists(
        tmp_path, monkeypatch, body, reason) -> None:
    _stand_in(tmp_path, monkeypatch, body)
    c = containment.probe()
    assert c.available is False and c.mechanism == containment.MECHANISM_NONE
    assert reason in c.reason


def test_a_mac_without_sandbox_exec_has_no_boundary(monkeypatch) -> None:
    monkeypatch.setattr(containment, "_on_macos", lambda: True)
    monkeypatch.setattr(containment.shutil, "which", lambda _name: None)
    monkeypatch.delenv(containment.DISABLE_ENV, raising=False)
    c = containment.probe()
    assert c.available is False and "not found" in c.reason
    assert "Terminal" in containment.how_to_get_one()
