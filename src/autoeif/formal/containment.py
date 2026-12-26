"""An OS boundary around Lean elaboration.

Compiling a certificate EXECUTES it. Lean elaboration can perform IO -- a
tactic-level ``run_tac do IO.FS.writeFile …`` passes the restricted-language
scan, because the scan bounds command heads and this is a tactic -- and on the
pinned toolchain the write lands on disk during elaboration, with ``lean``
exiting 0. Nothing in the runner's own code can prevent that: the compile is a
subprocess running as the invoking user with the invoking user's filesystem
rights.

The boundary on Linux is `bubblewrap <https://github.com/containers/bubblewrap>`_
over unprivileged user namespaces; on macOS it is ``sandbox-exec`` (the last
section below). On Linux the compile (and the audit that follows it,
which also loads the untrusted ``.olean``) runs in a mount namespace that
contains ONLY:

* the system directories (``/usr``, ``/etc``, with the usual ``/bin``,
  ``/lib``, ``/lib64``, ``/sbin`` symlinks), read-only;
* the Lean toolchain and every ``LEAN_PATH`` entry, read-only;
* exactly one writable HOST-BACKED directory: the per-run work directory the
  result is collected from, which is also ``TMPDIR`` and ``HOME``;
* a private ``/tmp`` (writable, but a tmpfs that dies with the namespace),
  ``/dev`` and ``/proc``.

The compile and the audit get DIFFERENT writable directories. The compile's is
certificate-controlled; it could not write outside it, but it could leave
symlinks in it named for the files the trusted process writes afterwards, and a
``write_text`` through such a link is a host write made by the trusted process
(a symlink planted this way is a known attack route). So the compiled module is copied -- only
if it is a regular file, and without following anything -- into a directory
created after the compile, the driver and expected-statement file are created
there with ``O_EXCL|O_NOFOLLOW``, and the audit is boxed with that directory as
its only writable path.

Nothing else exists inside -- not the user's home, not the repository, not the
audit driver's source, not the bundle verifier, not the network (the network
namespace is unshared), and no process it starts outlives it (private PID
namespace, ``--die-with-parent``). The visible paths are an allow-list rather
than "everything, read-only" (``--ro-bind / /``), because the latter fails on a
host whose mount table carries an entry that refuses the recursive read-only
remount.

Under the boundary the ``run_tac … IO.FS.writeFile`` certificate described
above fails
-- ``no such file or directory``, because the target's directory does not exist
inside the namespace (``read-only file system`` where it is a bound path) --
and no file appears on the host.

ON macOS there are no mount namespaces. The same rules are written as a profile
for ``sandbox-exec``, which is part of macOS: the kernel refuses everything the
profile does not name. The process may read the system libraries, the Lean
toolchain and every ``LEAN_PATH`` entry, read and write the per-run work
directory (``TMPDIR`` and ``HOME`` point there), and nothing else: a write or a
read outside those paths fails with ``operation not permitted``, and there is no
network. macOS has no private PID namespace, so the profile also refuses to
start any other program (``process-fork``); with ``LEAN_SYSROOT`` set, neither
the compile nor the audit needs one. Two differences follow: ``/tmp`` is refused
instead of private, and a certificate that runs a program such as ``ln`` fails.

WHAT THIS IS NOT. It is not a claim about the kernel's proof-checking, which is
the audit's job. It is not a defence against a certificate that lies to the
audit from *inside* the audit process -- the restricted language and the
out-of-artifact replay are. And it is only as strong as ``bwrap`` and the host
kernel's user namespaces, or as macOS's own sandbox; where they are absent the
runner **refuses to compile** unless the operator sets
``AUTOEIF_ALLOW_UNCONTAINED=1``, in which case every result records
``contained=False`` and every report says so. A degraded run is allowed; a
silently degraded run is not.
"""
from __future__ import annotations

import os
import platform
import shlex
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

#: Operator opt-out. Set to ``1`` to compile without a boundary on a host that
#: cannot provide one. The result is then reported as uncontained everywhere the
#: result is reported; the flag never makes an uncontained run LOOK contained.
ALLOW_UNCONTAINED_ENV = "AUTOEIF_ALLOW_UNCONTAINED"

#: Maintainer/test switch: ``1`` disables the boundary even where available, so
#: a control can show that the SAME certificate escapes without it. It is read
#: only through :func:`probe` and is recorded in the mechanism string, so a run
#: made with it cannot pass as contained.
DISABLE_ENV = "AUTOEIF_DISABLE_CONTAINMENT"

MECHANISM_BWRAP = ("bwrap user-namespace sandbox (allow-listed read-only paths, "
                   "single writable workdir, private /tmp, no network, private "
                   "PID namespace)")
MECHANISM_SANDBOX_EXEC = ("macOS sandbox-exec profile (allow-listed read-only paths, "
                          "single writable workdir, no network, no other program)")
MECHANISM_NONE = "none"

#: System directories every Lean process needs. ``/usr`` carries the libraries;
#: ``/etc`` the loader cache, locale and time zone data.
_SYSTEM_RO = ("/usr", "/etc")
#: Merged-/usr symlinks, created inside the namespace rather than bound.
_SYSTEM_SYMLINKS = (("usr/bin", "/bin"), ("usr/sbin", "/sbin"),
                    ("usr/lib", "/lib"), ("usr/lib64", "/lib64"))


@dataclass(frozen=True)
class Containment:
    """What boundary this host can put around an elaboration, and for which
    read-only paths the probe established it works."""

    available: bool
    mechanism: str
    reason: str
    bwrap: Optional[str] = None
    ro_paths: Tuple[str, ...] = ()
    sandbox_exec: Optional[str] = None

    @property
    def allowed_uncontained(self) -> bool:
        return os.environ.get(ALLOW_UNCONTAINED_ENV, "") == "1"


def _flags(workdir: Optional[Path], ro_paths: Sequence[str]) -> List[str]:
    """The bwrap flags. One place, so the probe and the real runs agree."""
    flags: List[str] = [
        # FIRST, because bubblewrap keeps only variables set by --setenv
        # options that come LATER: a --clearenv that followed a --setenv would
        # clear it, and the documented environment would not be the effective
        # one. Everything below that sets a variable therefore comes after this.
        "--clearenv",
        "--unshare-all",          # user, pid, net, ipc, uts, cgroup
        "--die-with-parent",
        "--new-session",
        "--dev", "/dev",
        "--proc", "/proc",
        "--tmpfs", "/tmp",
    ]
    for d in _SYSTEM_RO:
        if os.path.isdir(d):
            flags += ["--ro-bind", d, d]
    for target, link in _SYSTEM_SYMLINKS:
        if os.path.islink(link):
            flags += ["--symlink", target, link]
        elif os.path.isdir(link):
            flags += ["--ro-bind", link, link]
    # Each path is bound at the name the caller USES (the logical path, which
    # is what LEAN_PATH and the lean binary's own path say) and, when that
    # differs, at its resolved name too. The namespace root is empty, so a
    # logical path through a symlinked component would otherwise not exist
    # inside; binding only the resolved name makes Lean report
    # `unknown module prefix 'Mathlib'`.
    seen = set()
    for p in ro_paths:
        given = os.path.abspath(str(p))
        real = os.path.realpath(given)
        if not os.path.exists(real):
            continue
        for dest in (given, real):
            if dest in seen:
                continue
            seen.add(dest)
            flags += ["--ro-bind", real, dest]
    if workdir is not None:
        w = str(Path(workdir).resolve())
        flags += ["--bind", w, w,          # the ONE writable path
                  "--chdir", w,
                  "--setenv", "TMPDIR", w,
                  "--setenv", "HOME", w]
    return flags


def _bwrap_works(bwrap: str, ro_paths: Sequence[str]) -> Tuple[bool, str]:
    """Run a trivial command under the exact flags used for real, binding the
    exact read-only paths a real run will bind, and check that a write outside
    the workdir does not land. Behavioural: a ``bwrap`` that exists but cannot
    create user namespaces on this kernel -- or a mount that refuses the bind --
    fails here rather than at the first certificate."""
    with tempfile.TemporaryDirectory(prefix="autoeif-contain-") as tmp:
        work = Path(tmp) / "work"
        work.mkdir()
        outside = Path(tmp) / "outside_marker"
        # The probe also asks, from INSIDE, for every read-only path at the
        # name a real run will use, so a path bound at the wrong name (the
        # symlinked-LEAN_PATH failure) is caught here and not by Lean.
        checks = " && ".join(f"[ -e '{p}' ]" for p in ro_paths) or "true"
        argv = [bwrap, *_flags(work, ro_paths),
                "--setenv", "PATH", "/usr/bin:/bin", "--", "/bin/sh", "-c",
                f"{checks} && touch '{outside}' 2>/dev/null; "
                f"[ -n \"$HOME\" ] && [ -n \"$TMPDIR\" ] && touch inside_marker "
                f"&& echo CONTAINMENT_PROBE_OK"]
        try:
            run = subprocess.run(argv, capture_output=True, text=True, timeout=60)
        except (OSError, subprocess.TimeoutExpired) as e:  # pragma: no cover
            return False, f"bwrap could not start: {e}"
        if run.returncode != 0 or "CONTAINMENT_PROBE_OK" not in (run.stdout or ""):
            tail = (run.stderr or "").strip().splitlines()[-1:] or ["(no output)"]
            return False, f"bwrap exited {run.returncode}: {tail[0]}"
        if outside.exists():
            return False, "bwrap ran but a write outside the workdir landed"
        if not (work / "inside_marker").exists():
            return False, "bwrap ran but the workdir was not writable inside"
    return True, "bwrap enforced the boundary for the paths this run binds"


def _on_macos() -> bool:
    return platform.system() == "Darwin"


def how_to_get_one() -> str:
    """For the refusal message: what to do on a host without a boundary."""
    if _on_macos():
        return "Start AutoEIF from Terminal, not from a program that is itself sandboxed"
    return "Install bubblewrap with unprivileged user namespaces"


def _disk_name(path: str) -> str:
    """``path`` as the macOS kernel names it, which is what a profile rule is
    compared with: symlinks resolved, and upper and lower case as on disk (the
    usual macOS disk opens ``~/documents`` for ``~/Documents``)."""
    import fcntl

    real = os.path.realpath(path)
    try:
        fd = os.open(real, os.O_RDONLY)
    except OSError:
        return real
    try:
        named = fcntl.fcntl(fd, getattr(fcntl, "F_GETPATH", 50), bytes(1024))
        return os.fsdecode(named.split(b"\0", 1)[0]) or real
    except OSError:
        return real
    finally:
        os.close(fd)


def _profile_args(workdir: Path, ro_paths: Sequence[str], program: str) -> List[str]:
    """The ``sandbox-exec`` arguments: one profile, with every path passed as a
    parameter (``-D``), so that no path has to be quoted inside the profile.
    One place, so the probe and the real runs agree; ``scripts/verify_bundle.sh``,
    which runs without Python, builds the same arguments (a test compares them).

    ``system.sb`` is Apple's own list of what any program on that macOS version
    needs to start (system libraries, ``/dev/null``, ...). The last matching rule
    decides, so the two ``deny`` lines at the end also hold against it.
    """
    given = [os.path.abspath(p) for p in ro_paths if os.path.exists(p)]
    readable = [_disk_name(p) for p in given]
    work, prog = _disk_name(str(workdir)), _disk_name(program)
    # Opening a path also looks up each directory above it, and each symlink on
    # the way: their names and attributes, not their contents.
    above = {str(d) for p in (*given, *readable, str(workdir), work, program, prog)
             for d in (Path(p), *Path(p).parents)}
    params = {"WORKDIR": work, "PROGRAM": prog,
              **{f"READ{i}": p for i, p in enumerate(dict.fromkeys(readable))},
              **{f"ABOVE{i}": p for i, p in enumerate(sorted(above))}}

    def rules(kind: str, prefix: str) -> str:
        return " ".join(f'({kind} (param "{k}"))' for k in params if k.startswith(prefix))

    reads = rules("subpath", "READ")
    profile = " ".join([
        "(version 1)",
        "(deny default)",
        '(import "system.sb")',
        "(allow sysctl-read)",
        "(allow signal (target self))",
        '(allow process-exec (literal (param "PROGRAM")))',
        '(allow file-read* (literal (param "PROGRAM")))',
        *([f"(allow file-read* file-map-executable {reads})"] if reads else []),
        f"(allow file-read-metadata {rules('literal', 'ABOVE')})",
        '(allow file-read* file-write* (subpath (param "WORKDIR")))',
        "(deny process-fork)",
        "(deny network*)",
    ])
    return [*(a for k, v in params.items() for a in ("-D", f"{k}={v}")), "-p", profile]


def _box_env(env: Dict[str, str], workdir: Path, program: str) -> Dict[str, str]:
    """The environment inside the macOS box: what Lean needs and nothing else of
    the caller's. ``LEAN_SYSROOT`` tells ``lean`` where its own library is; without
    it the audit starts a second ``lean`` only to ask."""
    inside: Dict[str, str] = {"TMPDIR": str(workdir), "HOME": str(workdir),
                              "LEAN_SYSROOT": str(Path(program).resolve().parent.parent)}
    for k in ("LEAN_PATH", "PATH", "LANG", "LC_ALL"):
        if k in env:
            inside[k] = env[k]
    return inside


def _sandbox_exec_works(sandbox_exec: str, ro_paths: Sequence[str]) -> Tuple[bool, str]:
    """The macOS counterpart of :func:`_bwrap_works`: under the profile a real run
    uses, a shell must see every read-only path and be able to write in the
    workdir, and must fail to write next to it, to read a file next to it and to
    start a program. Then ``lean`` itself must start under the same profile."""
    with tempfile.TemporaryDirectory(prefix="autoeif-contain-") as tmp:
        base = Path(tmp).resolve()
        work, outside, private = base / "work", base / "outside_marker", base / "private"
        work.mkdir()
        private.write_text("private\n", encoding="utf-8")
        q = shlex.quote
        checks = " && ".join(f"[ -e {q(p)} ]" for p in ro_paths if os.path.exists(p)) or "true"
        # Shell built-ins only, and the attempt to start a program last: a shell
        # that cannot fork gives up on the rest of its script.
        script = (f"if {checks} && [ -n \"$HOME\" ] && [ -n \"$TMPDIR\" ]; then "
                  f"echo x > {q(str(outside))}; "
                  f"read -r line < {q(str(private))} && echo READ_OUTSIDE; "
                  "echo x > inside_marker && echo CONTAINMENT_PROBE_OK; "
                  "/bin/ls / && echo STARTED_A_PROGRAM; fi")
        shell = "/bin/bash"

        def boxed(program: str, *args: str) -> "subprocess.CompletedProcess[str]":
            return subprocess.run(
                [sandbox_exec, *_profile_args(work, ro_paths, program), program, *args],
                capture_output=True, text=True, timeout=60, cwd=str(work),
                env=_box_env({"PATH": "/usr/bin:/bin"}, work, program))
        try:
            run = boxed(shell, "-c", script)
            lean = Path(ro_paths[0]) / "bin" / "lean" if ro_paths else None
            started = boxed(str(lean), "--version") if lean is not None and lean.is_file() else None
        except (OSError, subprocess.TimeoutExpired) as e:
            return False, f"sandbox-exec could not start: {e}"
        out = run.stdout or ""
        if "CONTAINMENT_PROBE_OK" not in out:
            tail = (run.stderr or "").strip().splitlines()[-1:] or ["(no output)"]
            return False, f"sandbox-exec exited {run.returncode}: {tail[0]}"
        if outside.exists():
            return False, "sandbox-exec ran but a write outside the workdir landed"
        if "READ_OUTSIDE" in out:
            return False, "sandbox-exec ran but a file outside the listed paths could be read"
        if "STARTED_A_PROGRAM" in out:
            return False, "sandbox-exec ran but a second program could be started"
        if not (work / "inside_marker").exists():
            return False, "sandbox-exec ran but the workdir was not writable inside"
        if started is not None and started.returncode != 0:
            tail = (started.stderr or "").strip().splitlines()[-1:] or ["(no output)"]
            return False, f"lean does not start inside the sandbox (exit {started.returncode}): {tail[0]}"
    return True, "sandbox-exec enforced the boundary for the paths this run reads"


def probe(ro_paths: Sequence[Union[str, "os.PathLike[str]"]] = ()) -> Containment:
    """Detect the boundary available on this host FOR THESE PATHS.

    Behavioural, not nominal: finding ``bwrap`` on PATH is not enough, because
    unprivileged user namespaces are a kernel/sysctl decision the binary cannot
    make for itself, and whether a given directory can be bind-mounted depends
    on the host's mount table. The paths a real run will bind are probed.
    """
    ro = tuple(str(p) for p in ro_paths)
    if os.environ.get(DISABLE_ENV, "") == "1":
        return Containment(False, MECHANISM_NONE,
                           f"{DISABLE_ENV}=1 set by the operator", None, ro)
    if _on_macos():
        sandbox_exec = shutil.which("sandbox-exec")
        if not sandbox_exec:
            return Containment(False, MECHANISM_NONE, "sandbox-exec not found on PATH", None, ro)
        ok, why = _sandbox_exec_works(sandbox_exec, ro)
        if not ok:
            return Containment(False, MECHANISM_NONE, why, None, ro, sandbox_exec)
        return Containment(True, MECHANISM_SANDBOX_EXEC, why, None, ro, sandbox_exec)
    bwrap = shutil.which("bwrap")
    if not bwrap:
        return Containment(False, MECHANISM_NONE, "bwrap not found on PATH", None, ro)
    ok, why = _bwrap_works(bwrap, ro)
    if not ok:
        return Containment(False, MECHANISM_NONE, why, bwrap, ro)
    return Containment(True, MECHANISM_BWRAP, why, bwrap, ro)


def lean_ro_paths(lean_exe: Union[str, "os.PathLike[str]"], lean_path: str) -> List[Path]:
    """The read-only paths a Lean run needs: the toolchain root (``lean`` finds
    its own ``lib`` relative to the binary) and every ``LEAN_PATH`` entry."""
    paths = [Path(lean_exe).resolve().parent.parent]
    paths += [Path(p) for p in lean_path.split(os.pathsep) if p]
    return paths


def wrap(argv: Sequence[str], *, workdir: Path, env: Dict[str, str],
         containment: Containment) -> Tuple[List[str], Dict[str, str]]:
    """Return ``(argv, env)`` for running ``argv`` inside the boundary.

    ``env`` is reduced to what Lean needs and passed explicitly after
    ``--clearenv``, so nothing from the caller's environment leaks in and the
    sandboxed process cannot be steered by variables the caller did not intend.
    Callers must ensure ``workdir`` is absolute and is the ONLY place the
    command needs to write, and that ``containment`` was probed with the
    read-only paths this command needs.
    """
    if containment.available and containment.sandbox_exec is not None:
        work = Path(workdir).resolve()
        return ([containment.sandbox_exec,
                 *_profile_args(work, containment.ro_paths, argv[0]), *argv],
                _box_env(env, work, argv[0]))
    if not containment.available or containment.bwrap is None:
        raise RuntimeError("wrap() called without an available containment")
    keep = {k: env[k] for k in ("LEAN_PATH", "PATH", "LANG", "LC_ALL") if k in env}
    setenv: List[str] = []          # --clearenv is already first in _flags
    for k, v in keep.items():
        setenv += ["--setenv", k, v]
    full = [containment.bwrap, *_flags(Path(workdir).resolve(), containment.ro_paths),
            *setenv, "--", *argv]
    return full, dict(env)
