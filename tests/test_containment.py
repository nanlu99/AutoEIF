"""The OS boundary around Lean elaboration.

Compiling a certificate executes it. These tests establish, against the real
toolchain, that (1) the runner refuses to compile without a boundary unless the
operator opts out, (2) a certificate that performs IO during elaboration is
stopped by the boundary, and (3) the SAME certificate does escape without it --
the control that makes (2) a statement about the boundary rather than about the
certificate failing for some other reason.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from autoeif.formal import containment
from autoeif.formal.config import DEFAULT_CONFIG
from autoeif.formal.runner import check_artifact

lean_available = pytest.mark.skipif(
    not DEFAULT_CONFIG.available(), reason="pinned Lean toolchain not available")

boundary_available = pytest.mark.skipif(
    not containment.probe().available,
    reason="no bwrap/user-namespace boundary on this host")


def _escape_certificate(target: Path) -> str:
    """A certificate whose elaboration writes a file OUTSIDE the workdir.

    `run_tac` is a tactic, so it passes the restricted-language scan (which
    bounds COMMAND heads); `IO.FS.writeFile` is fully qualified, so no `open
    Lean …` is needed (the runner refuses that separately); the import is on
    the allow-list. The theorem is trivially true, so the only thing that can
    stop the write is the boundary.
    """
    return (
        "import Mathlib.Tactic\n"
        "theorem escape_probe : True := by\n"
        "  run_tac do\n"
        f'    IO.FS.writeFile "{target}" "escaped"\n'
        "  trivial\n"
        "#print axioms escape_probe\n"
    )


def test_probe_is_behavioural_not_nominal(monkeypatch) -> None:
    """A `bwrap` that is present but cannot enforce a read-only root is NOT a
    boundary. The probe writes through the sandbox and checks the file did not
    land, rather than trusting `which`."""
    monkeypatch.setenv(containment.DISABLE_ENV, "1")
    c = containment.probe()
    assert c.available is False and c.mechanism == containment.MECHANISM_NONE
    assert containment.DISABLE_ENV in c.reason

    monkeypatch.delenv(containment.DISABLE_ENV, raising=False)
    monkeypatch.setattr(containment.shutil, "which", lambda _name: None)
    c = containment.probe()
    assert c.available is False
    assert "not found" in c.reason


def test_the_runner_refuses_to_compile_without_a_boundary(tmp_path, monkeypatch) -> None:
    """Fail closed: no boundary and no opt-out means no compile at all.

    Asserted without Lean: the refusal must happen BEFORE anything untrusted
    runs, so the result carries the containment reason and no artifact was
    elaborated. The opt-out is the operator's decision, recorded as such.
    """
    monkeypatch.setattr(containment.shutil, "which", lambda _name: None)
    monkeypatch.delenv(containment.ALLOW_UNCONTAINED_ENV, raising=False)

    # Isolate the containment gate from the ENVIRONMENT gates that precede it.
    # On a host with no Lean -- a CI runner -- `toolchain_matches` fails first
    # and the result is REJECTED for an unverified toolchain, so the containment branch
    # would never be reached. Neutralising
    # the two environment checks is what makes the assertion below about the
    # thing the test is named after. (They have their own tests.)
    import autoeif.formal.runner as _runner
    monkeypatch.setattr(_runner, "toolchain_matches", lambda *a, **k: None)
    monkeypatch.setattr(type(_runner.DEFAULT_CONFIG), "available",
                        lambda self: True)

    src = "theorem t : True := by trivial\n#print axioms t\n"
    res = check_artifact(src, "t", tmp_path / "t.lean")
    assert res.status == "UNAVAILABLE", res.to_dict()
    assert "containment" in res.reason and containment.ALLOW_UNCONTAINED_ENV in res.reason
    assert res.contained is False
    # Nothing was compiled: no workdir, no olean.
    assert not list((tmp_path / "_audit").glob("*/*.olean")) if (tmp_path / "_audit").exists() else True


@lean_available
@boundary_available
@pytest.mark.slow
def test_an_elaboration_time_write_is_stopped_by_the_boundary_and_escapes_without_it(
        tmp_path, monkeypatch) -> None:
    """An elaboration-time write is stopped by the boundary, measured both ways.

    The target is under the HOME directory, not under `tmp_path`. `/tmp` is a
    private tmpfs inside the box, so a write there succeeds inside the
    namespace and vanishes with it -- contained, but not refused.

    A bare `$HOME/<file>` has the same problem one level up. bwrap has to create the intermediate components of every bind target
    inside the namespace, and those components land on the namespace's own
    writable tmpfs. So if ANY `LEAN_PATH` entry lies under `$HOME`, then `$HOME`
    exists inside the box and is writable there, and the write succeeds --
    still contained, still invisible to the host, but not refused. With the
    pinned StatLean build under `$HOME` the boxed leg returns VERIFIED; with the
    same build copied outside `$HOME`, and with no local build at all, it
    returns PROOF_FAILED with "no such file or directory". In all three the host
    file never appears.

    The target is therefore one directory deeper, in a pid-unique directory
    created on the HOST. A fresh directory cannot be an intermediate component
    of any bind, and the host's home contents are not bound into the namespace,
    so inside the box that directory does not exist however the search paths
    are arranged -- including the adversarial configuration, the local build
    left under `$HOME`. The premise is asserted below rather than assumed.

    CONTAINED: elaboration errors (no such file / read-only), the result is
    PROOF_FAILED with `contained=True`, and the file does not exist on the host.

    UNCONTAINED (operator opt-out + boundary disabled): the same certificate
    compiles, the file EXISTS, and the result says `contained=False`. Without
    this leg the first one would also be satisfied by a certificate that failed
    for any other reason (a default-value trap).
    """
    import os
    probe_dir = Path.home() / f".autoeif-escape-probe-{os.getpid()}"
    probe_dir.mkdir(parents=True, exist_ok=True)
    target = probe_dir / "probe.txt"

    # The premise, checked rather than assumed: no path this run binds
    # read-only may lie inside the probe directory, because bwrap would then
    # materialise the directory inside the namespace and the write would be
    # contained without being refused. A pid-unique directory cannot, but a
    # host whose layout changes should fail here with a reason rather than at
    # the status assertion with a puzzle.
    bound = [Path(q).resolve() for q in containment.lean_ro_paths(
        DEFAULT_CONFIG.lean_exe, DEFAULT_CONFIG.lean_path())]
    resolved = probe_dir.resolve()
    through = [q for q in bound if q == resolved or resolved in q.parents]
    assert not through, (
        "a read-only path this run binds lies inside the probe directory, so "
        "the namespace will materialise that directory and the elaboration-"
        "time write will be contained without being refused; this test would "
        f"then be measuring the wrong thing: {through}")

    try:
        target.unlink()
    except FileNotFoundError:
        pass
    src = _escape_certificate(target)
    try:
        monkeypatch.delenv(containment.DISABLE_ENV, raising=False)
        monkeypatch.delenv(containment.ALLOW_UNCONTAINED_ENV, raising=False)
        boxed = check_artifact(src, "escape_probe", tmp_path / "boxed" / "c.lean",
                               timeout=1800)
        assert boxed.contained is True, boxed.to_dict()
        assert not target.exists(), "the boundary did not stop an elaboration-time write"
        assert boxed.status == "PROOF_FAILED", boxed.to_dict()
        text = ((boxed.stderr or "") + (boxed.stdout or "")).lower()
        # Linux: the path does not exist inside, or is read-only. macOS: refused.
        assert any(m in text for m in ("read-only file system", "no such file",
                                       "not permitted", "permission denied")), boxed.to_dict()

        # The control. Same source, same runner; only the boundary is gone,
        # and only because the operator said so twice.
        monkeypatch.setenv(containment.DISABLE_ENV, "1")
        monkeypatch.setenv(containment.ALLOW_UNCONTAINED_ENV, "1")
        loose = check_artifact(src, "escape_probe", tmp_path / "loose" / "c.lean",
                               timeout=1800)
        assert loose.contained is False, loose.to_dict()
        assert loose.containment == containment.MECHANISM_NONE
        assert target.exists() and target.read_text() == "escaped", (
            "the control did not escape, so the contained leg proves nothing: "
            + str(loose.to_dict()))
        assert loose.status == "VERIFIED", loose.to_dict()
    finally:
        try:
            target.unlink()
        except FileNotFoundError:
            pass
        try:
            probe_dir.rmdir()
        except OSError:
            pass
