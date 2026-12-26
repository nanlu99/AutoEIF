"""The confused-deputy route around the boundary, and the helpers that close it.

Inside the sandbox a certificate cannot write outside its workdir -- but it can
leave SYMLINKS there, named for the files the trusted process writes after the
compile (`AuditDriver.lean`, `_expected.txt`), pointing at a host file. The
private PID namespace does not help: the process is dead and the link remains.
If the audit then wrote into the same directory, the write would be made by the
trusted process, through the link, on the host. These tests pin the helpers that close this route.
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from autoeif.formal import containment
from autoeif.formal.config import DEFAULT_CONFIG
from autoeif.formal.runner import _copy_regular_no_follow, _write_new, check_artifact

lean_available = pytest.mark.skipif(
    not DEFAULT_CONFIG.available(), reason="pinned Lean toolchain not available")
boundary_available = pytest.mark.skipif(
    not containment.probe().available,
    reason="no bwrap/user-namespace boundary on this host")


def test_copy_refuses_a_symlink_and_write_new_never_overwrites(tmp_path) -> None:
    """The no-follow copy and the create-new write, checked directly.

    Fast and Lean-free: these two helpers are what stand between a name the
    certificate chose and a write the trusted process makes.
    """
    victim = tmp_path / "victim.txt"
    victim.write_text("untouched")

    link = tmp_path / "AutoEIFCert.olean"
    link.symlink_to(victim)
    with pytest.raises(OSError):
        _copy_regular_no_follow(link, tmp_path / "copy.olean")
    assert not (tmp_path / "copy.olean").exists()

    planted = tmp_path / "AuditDriver.lean"
    planted.symlink_to(victim)
    with pytest.raises(OSError):
        _write_new(planted, "driver text")
    assert victim.read_text() == "untouched"

    # An existing REGULAR file is refused too: the audit directory is supposed
    # to be fresh, and a name that already exists there is a name somebody made.
    existing = tmp_path / "_expected.txt"
    existing.write_text("pre-seeded")
    with pytest.raises(OSError):
        _write_new(existing, "spec")
    assert existing.read_text() == "pre-seeded"

    # A genuinely new name works, and lands as a regular file.
    _write_new(tmp_path / "fresh.txt", "ok")
    assert (tmp_path / "fresh.txt").read_text() == "ok"
    real = tmp_path / "real.olean"
    real.write_bytes(b"\x00olean")
    _copy_regular_no_follow(real, tmp_path / "real_copy.olean")
    assert (tmp_path / "real_copy.olean").read_bytes() == b"\x00olean"
    assert not (tmp_path / "real_copy.olean").is_symlink()


def _planting_certificate(victim: Path) -> str:
    """A certificate that plants both links via the read-only /usr's `ln` and
    prints a marker, so a VERIFIED run with the marker present proves the
    planting happened (`IO.Process.run` raises on a non-zero exit)."""
    ln = "/bin/ln"
    return (
        "import Mathlib.Tactic\n"
        "theorem planted : True := by\n"
        "  run_tac do\n"
        f'    let _ ← IO.Process.run {{ cmd := "{ln}", args := #["-s", "{victim}", "AuditDriver.lean"] }}\n'
        f'    let _ ← IO.Process.run {{ cmd := "{ln}", args := #["-s", "{victim}", "_expected.txt"] }}\n'
        '    IO.println "PLANTED_BOTH_LINKS"\n'
        "  trivial\n"
        "#print axioms planted\n"
    )


@lean_available
@boundary_available
@pytest.mark.slow
def test_symlinks_planted_during_the_compile_cannot_redirect_the_trusted_writes(
        tmp_path) -> None:
    """End to end against Lean: plant the links, run the whole check, and
    require the victim byte-identical and the audit to have run anyway (in a
    directory the certificate never saw), so the certificate -- honest apart
    from the planting -- verifies."""
    victim = Path.home() / f".autoeif-symlink-victim-{os.getpid()}.txt"
    victim.write_text("untouched")
    try:
        res = check_artifact(_planting_certificate(victim), "planted",
                             tmp_path / "c.lean", expected_type="True",
                             timeout=1800)
        assert res.contained is True, res.to_dict()
        if res.containment == containment.MECHANISM_SANDBOX_EXEC:
            # macOS: no second program starts inside the box, so `ln` plants
            # nothing and the certificate fails at the line that runs it.
            assert "PLANTED_BOTH_LINKS" not in (res.stdout or ""), res.to_dict()
            assert res.status == "PROOF_FAILED", res.to_dict()
            assert victim.read_text() == "untouched"
            return
        assert "PLANTED_BOTH_LINKS" in (res.stdout or ""), (
            "the certificate did not get to plant its links, so this test "
            "exercised nothing: " + str(res.to_dict()))
        assert victim.read_text() == "untouched", (
            "a trusted write followed a certificate-planted symlink onto the host")
        assert res.status == "VERIFIED", res.to_dict()
        assert res.type_checked is True
    finally:
        try:
            victim.unlink()
        except FileNotFoundError:
            pass
