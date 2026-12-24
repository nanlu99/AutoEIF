"""Contained Lean runs and the parsing of Lean's messages, for ``autoeif lean-assist``.

Everything a model writes is compiled by Lean, and compiling a file executes it, so every
compile here runs inside the same OS boundary the runner uses for certificates
(``autoeif.formal.containment``): a read-only root, one writable directory, no network. A host
without the boundary does not compile (unless the operator opted into uncontained runs, which
is then reported).

This module decides nothing about acceptance. It runs ``lean`` and cuts the output into
messages; :mod:`autoeif.lean_assist.accept` decides.
"""
from __future__ import annotations

import os
import re
import signal
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

from ..formal import containment as _containment
from ..formal.config import DEFAULT_CONFIG, LeanConfig

#: Characters of Lean output a model is shown at most.
ERROR_CHARS = 3000

#: Lean's three standard axioms: the only ones an accepted proof may rest on.
ALLOWED_AXIOMS = frozenset({"propext", "Classical.choice", "Quot.sound"})


@dataclass
class LeanRun:
    """The outcome of one ``lean`` invocation (``status`` says whether it ran at all)."""

    status: str                      # RAN | UNAVAILABLE | TIMEOUT
    returncode: Optional[int] = None
    output: str = ""
    seconds: float = 0.0
    contained: bool = False
    containment: str = "none"
    reason: str = ""

    @property
    def ran(self) -> bool:
        return self.status == "RAN"


def compile_lean(source: str, workdir: Path | str, *, config: LeanConfig = DEFAULT_CONFIG,
                 timeout: int = 1800, name: str = "Check.lean") -> LeanRun:
    """Write ``source`` to ``workdir/name`` and run ``lean`` on it inside the containment boundary."""
    work = Path(workdir).resolve()
    work.mkdir(parents=True, exist_ok=True)
    path = work / name
    path.write_text(source, encoding="utf-8")
    if not config.available():
        return LeanRun("UNAVAILABLE", reason="Lean toolchain or prebuilt StatLean/mathlib oleans not found")
    lean_exe, lean_path = str(config.lean_exe), config.lean_path()
    cont = _containment.probe(_containment.lean_ro_paths(lean_exe, lean_path))
    if not cont.available and not cont.allowed_uncontained:
        return LeanRun("UNAVAILABLE", reason=f"no elaboration containment on this host ({cont.reason}); compiling "
                       "a file executes it, so no compile was made")
    env = dict(os.environ)
    env["LEAN_PATH"] = lean_path
    env["PATH"] = str(Path(lean_exe).parent) + os.pathsep + env.get("PATH", "")
    argv: List[str] = [lean_exe, str(path)]
    if cont.available:
        argv, env = _containment.wrap(argv, workdir=work, env=env, containment=cont)
    mechanism = cont.mechanism if cont.available else _containment.MECHANISM_NONE
    started = time.monotonic()
    try:
        with subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env,
                              cwd=str(work), start_new_session=True) as popen:
            try:
                out, _ = popen.communicate(timeout=timeout)
            except subprocess.TimeoutExpired:
                _kill_group(popen)
                popen.communicate()
                return LeanRun("TIMEOUT", None, "", round(time.monotonic() - started, 3), cont.available,
                               mechanism, f"the Lean run did not finish within {timeout} s")
            finally:
                _kill_group(popen)
            return LeanRun("RAN", popen.returncode, out or "", round(time.monotonic() - started, 3),
                           cont.available, mechanism)
    except OSError as exc:
        return LeanRun("UNAVAILABLE", reason=f"lean could not be started: {type(exc).__name__}")


def _kill_group(popen: "subprocess.Popen") -> None:
    try:
        os.killpg(os.getpgid(popen.pid), signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        pass


# --- messages -------------------------------------------------------------------------------
_MESSAGE = re.compile(r"^(\S+\.lean):(\d+):(\d+): (error|warning|info)(?:\([^)]*\))?: ?(.*)$")


@dataclass
class Message:
    severity: str
    line: int
    text: str


def messages(output: str) -> List[Message]:
    """Lean's output as messages (``error``, ``warning`` and ``info`` with a position)."""
    out: List[Message] = []
    cur: Optional[Message] = None
    for ln in output.split("\n"):
        m = _MESSAGE.match(ln)
        if m:
            if cur is not None:
                out.append(cur)
            cur = Message(m.group(4), int(m.group(2)), m.group(5))
        elif cur is not None:
            cur.text += "\n" + ln
    if cur is not None:
        out.append(cur)
    return out


def errors(output: str) -> List[Message]:
    return [m for m in messages(output) if m.severity == "error"]


def sorry_warnings(output: str) -> int:
    """Number of ``declaration uses 'sorry'`` warnings."""
    return sum(1 for m in messages(output) if m.severity == "warning" and "sorry" in m.text)


_AXIOM_RECORD = re.compile(r"'(?P<name>[^'\n]+)'\s+(?:depends on axioms:\s*\[(?P<axioms>[^\]]*)\]"
                           r"|does not depend on any axioms)", re.S)


def axioms_of(output: str, theorem: str) -> Optional[List[str]]:
    """The axioms Lean printed for ``theorem`` (``None`` when there is no record, ``[]`` for none)."""
    found: Optional[List[str]] = None
    for m in _AXIOM_RECORD.finditer(output):
        if m.group("name") != theorem:
            continue
        names = [a.strip() for a in (m.group("axioms") or "").split(",") if a.strip()]
        found = sorted(set(names) | set(found or []))
    return found


def format_errors(output: str, regions: Sequence[Tuple[str, int, int]], *, limit: int = ERROR_CHARS,
                  include_sorry: bool = True) -> str:
    """The errors (and ``sorry`` warnings) of ``output`` for a model, truncated to ``limit`` characters.

    ``regions`` is ``[(name, first_line, last_line)]``: a message inside a region is located by the
    region's name and a line number relative to its start."""
    parts: List[str] = []
    shown = [m for m in messages(output) if m.severity == "error" or (include_sorry and "sorry" in m.text)]
    for m in shown:
        loc = f"(file line {m.line})"
        for name, a, b in regions:
            if a <= m.line <= b:
                loc = f"({name}, line {m.line - a + 1})"
                break
        parts.append(f"{m.severity} {loc}: {m.text.strip()}")
    text = "\n\n".join(parts)
    if not shown and output.strip() and include_sorry:
        text = output.strip()
    if len(text) > limit:
        text = text[: int(limit * 0.7)] + "\n...[truncated]...\n" + text[-int(limit * 0.25):]
    return text
