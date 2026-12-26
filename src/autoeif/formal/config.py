"""Pinned external Lean dependencies.

Everything here is **read-only**. AutoEIF never edits, fetches, cleans, or
otherwise manages StatLean, Mathlib, or any shared Lean installation; it only
compiles against them via ``lean`` with an explicit ``LEAN_PATH``.

In particular AutoEIF does not use ``lake`` against the dependency tree.
Lake treats ``.lake/packages`` as project-managed and disposable: pointed at a
shared checkout it can delete and re-clone it (for example on a manifest URL
mismatch). Direct ``lean`` + ``LEAN_PATH`` manages no dependency tree, so it
cannot delete or re-clone anything the way ``lake`` does.

This concerns dependency management only; containment is separate.
Compiling a certificate elaborates it, elaboration runs tactics, and a tactic
can perform IO; nothing in this configuration prevents that. Containment is the job of
``autoeif.formal.containment``, which runs the compile and the audit inside an OS
boundary (bubblewrap on Linux, sandbox-exec on macOS) and refuses to compile without one unless
``AUTOEIF_ALLOW_UNCONTAINED=1`` is set.

External paths are supplied by environment variable; ``lean`` can also be
discovered on PATH. Relative paths are resolved against the caller's working
directory when the configuration is created, before a runner changes cwd.
The wall-clock budget of one Lean compile and of one audit run is read from
``AUTOEIF_LEAN_TIMEOUT_SECONDS`` when the configuration is created (default
900 seconds).
No external checkout, toolchain, or environment is created or modified here.
"""
from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

# Requested pins, not measurements of the source or compiled libraries loaded.
STATLEAN_REV = "0e16c01ad98bfc76110491598c334ce8aec273ee"
LEAN_TOOLCHAIN = "leanprover/lean4:v4.29.1"
MATHLIB_REV = "5e932f97dd25"

_REPO = Path(__file__).resolve().parents[3]

#: Default wall-clock budget, in seconds, of one Lean compile and, separately,
#: of one audit run. A budget says nothing about a proof: a run it stops is
#: reported as unfinished, never as a rejection.
LEAN_TIMEOUT_SECONDS = 900
#: Environment variable that overrides :data:`LEAN_TIMEOUT_SECONDS` (a positive
#: integer number of seconds; any other value leaves the default in force).
LEAN_TIMEOUT_ENV = "AUTOEIF_LEAN_TIMEOUT_SECONDS"


def _configured_path(name: str) -> Path:
    # An absent setting must not become Path("") and silently mean cwd.
    # The null device cannot contain a dependency tree; no sentinel is created.
    value = os.environ.get(name)
    return Path(value if value else os.devnull).expanduser().resolve()


def _lean_timeout() -> int:
    raw = os.environ.get(LEAN_TIMEOUT_ENV, "").strip()
    try:
        value = int(raw)
    except ValueError:
        return LEAN_TIMEOUT_SECONDS
    return value if value > 0 else LEAN_TIMEOUT_SECONDS


def _lean_bin() -> Path:
    if os.environ.get("AUTOEIF_LEAN_BIN"):
        return _configured_path("AUTOEIF_LEAN_BIN")
    executable = shutil.which("lean")
    return (Path(executable).absolute().parent if executable
            else Path(os.devnull))

_PACKAGES = [
    "mathlib", "batteries", "aesop", "Qq", "proofwidgets",
    "importGraph", "plausible", "LeanSearchClient", "Cli",
]


@dataclass(frozen=True)
class LeanConfig:
    """Resolved, read-only Lean environment, fixed at construction time."""

    lean_bin: Path = field(
        default_factory=_lean_bin
    )
    prebuilt_root: Path = field(
        default_factory=lambda: _configured_path("AUTOEIF_LEAN_PREBUILT")
    )
    statlean_src: Path = field(
        default_factory=lambda: _configured_path("AUTOEIF_STATLEAN_SRC")
    )
    statlean_rev: str = STATLEAN_REV
    toolchain: str = LEAN_TOOLCHAIN
    mathlib_rev: str = MATHLIB_REV
    #: Wall-clock budget, in seconds, of one compile and of one audit run when
    #: the caller passes none (``AUTOEIF_LEAN_TIMEOUT_SECONDS``, default 900).
    timeout_s: int = field(default_factory=_lean_timeout)
    _local_build: Path = field(init=False, repr=False)

    def __post_init__(self) -> None:
        for name in ("lean_bin", "prebuilt_root", "statlean_src"):
            path = Path(getattr(self, name)).expanduser().resolve()
            object.__setattr__(self, name, path)
        if type(self.timeout_s) is not int or self.timeout_s <= 0:
            raise ValueError("LeanConfig.timeout_s must be a positive integer "
                             f"number of seconds, not {self.timeout_s!r}")
        value = os.environ.get("AUTOEIF_LEAN_LOCAL_BUILD")
        local = Path(value).expanduser() if value else _REPO / "lean" / "build" / "lib"
        object.__setattr__(self, "_local_build", local.resolve())

    @property
    def lean_exe(self) -> Path:
        return self.lean_bin / "lean"

    @property
    def local_build(self) -> Path:
        """Locally built oleans for pinned StatLean modules.

        Built by ``lean/scripts/build_pinned.sh`` for the modules whose prebuilt
        oleans do not correspond to the pinned revision (e.g. the MARMean
        example). Listed FIRST so it shadows the prebuilt copies — a certificate
        must be checked against the pinned source, not against prebuilt oleans
        built from another revision.
        """
        return self._local_build

    def lean_path_entries(self) -> List[Path]:
        """Olean search path: local pinned builds, then prebuilt dependencies."""
        entries = []
        if self.local_build.is_dir():
            entries.append(self.local_build)
        for pkg in _PACKAGES:
            d = self.prebuilt_root / ".lake" / "packages" / pkg / ".lake" / "build" / "lib" / "lean"
            if d.is_dir():
                entries.append(d)
        statlean_lib = self.prebuilt_root / ".lake" / "build" / "lib" / "lean"
        if statlean_lib.is_dir():
            entries.append(statlean_lib)
        return entries

    def lean_path(self) -> str:
        return os.pathsep.join(str(p) for p in self.lean_path_entries())

    def available(self) -> bool:
        return self.lean_exe.is_file() and bool(self.lean_path_entries())

    def source_provenance(self) -> dict:
        """Measure the supplied checkout, without authenticating any oleans.

        A clean checkout at the requested revision is a source observation.
        It does not establish that a loaded binary was built from that source,
        or that every module on LEAN_PATH came from this checkout. In particular
        this method must not promote a formal verdict or change adjudication.
        """
        result = {
            "statlean_requested_rev": self.statlean_rev,
            "statlean_source_rev": None,
            "statlean_source_clean": None,
            "statlean_source_status": "unmeasured",
            "compiled_dependencies_authenticated": False,
        }
        if not self.statlean_src.is_dir() or not (self.statlean_src / ".git").exists():
            return result

        def git(*args: str) -> str:
            run = subprocess.run(
                ["git", "-C", str(self.statlean_src), *args],
                capture_output=True, text=True, check=True, timeout=10,
            )
            return run.stdout.strip()

        try:
            # Reject a subdirectory that merely inherits an ancestor's Git HEAD.
            if Path(git("rev-parse", "--show-toplevel")).resolve() != self.statlean_src:
                return result
            revision = git("rev-parse", "HEAD")
            clean = not git("status", "--porcelain", "--untracked-files=all")
        except (OSError, subprocess.SubprocessError):
            return result
        result["statlean_source_rev"] = revision
        result["statlean_source_clean"] = clean
        result["statlean_source_status"] = (
            "differs" if revision != self.statlean_rev
            else "matches_requested" if clean else "dirty"
        )
        return result

    def describe(self) -> dict:
        return {
            # This field names the requested revision, not the measured one.
            "statlean_rev": self.statlean_rev,
            **self.source_provenance(),
            "lean_toolchain": self.toolchain,
            "mathlib_rev": self.mathlib_rev,
            "lean_exe": str(self.lean_exe),
            "lean_path_entries": [str(p) for p in self.lean_path_entries()],
            "available": self.available(),
        }


DEFAULT_CONFIG = LeanConfig()

# StatLean Core modules whose source must match the pinned revision for a
# certificate compiled against prebuilt oleans to be meaningful.
# ``lean/scripts/cmp_core.sh`` checks that each is byte-identical to the source
# at STATLEAN_REV.
VERIFIED_IDENTICAL_MODULES = (
    "Core/Hilbert.lean",
    "Core/CandidateIF.lean",
    "Core/Pathwise.lean",
    "Core/EIF.lean",
    "Core/QMDPath.lean",
    "Core/MassMethod.lean",
    "Core/TangentAbstract.lean",
    "Core/LinearFunctional.lean",
)
