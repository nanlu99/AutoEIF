"""Lean is a required dependency: a normal run without it fails; --no-formal is explicit."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from autoeif import spec as spec_mod
from autoeif.formal.config import LeanConfig
from autoeif.formal.requirement import EXIT_LEAN_REQUIRED, LeanNotFoundError, require_lean
from autoeif.pipeline import run

ROOT = Path(__file__).resolve().parents[1]
SPEC = ROOT / "examples" / "specs" / "variance.json"

pytestmark = pytest.mark.lean_requirement


def _no_lean_config(tmp_path: Path) -> LeanConfig:
    return LeanConfig(lean_bin=tmp_path / "bin", prebuilt_root=tmp_path / "pre",
                      statlean_src=tmp_path / "src")


def _no_lean_env(tmp_path: Path) -> dict:
    env = {k: v for k, v in os.environ.items() if not k.startswith("AUTOEIF_")}
    env["PATH"] = os.pathsep.join(p for p in env.get("PATH", "").split(os.pathsep)
                                  if not (Path(p) / "lean").exists())
    env["PYTHONPATH"] = str(ROOT / "src")
    env["AUTOEIF_LEAN_BIN"] = str(tmp_path / "bin")
    env["AUTOEIF_LEAN_PREBUILT"] = str(tmp_path / "pre")
    env["AUTOEIF_LEAN_LOCAL_BUILD"] = str(tmp_path / "build")
    return env


def _cli(args, tmp_path):
    return subprocess.run(
        [sys.executable, "-c", "import sys; from autoeif.cli import main; sys.exit(main(sys.argv[1:]))",
         *args], env=_no_lean_env(tmp_path), capture_output=True, text=True, cwd=tmp_path)


def test_require_lean_names_remedy(tmp_path):
    with pytest.raises(LeanNotFoundError) as e:
        require_lean(_no_lean_config(tmp_path))
    msg = str(e.value)
    assert "bash scripts/setup_lean.sh <dir>" in msg and "env.sh" in msg and "--no-formal" in msg


def test_api_run_without_lean_raises(tmp_path):
    spec = spec_mod.ProblemSpec.from_dict(spec_mod.decode_spec_json(SPEC.read_text()))
    with pytest.raises(LeanNotFoundError):
        run(spec, artifact_dir=tmp_path / "a", lean_config=_no_lean_config(tmp_path))


def test_api_no_formal_runs_without_lean(tmp_path):
    spec = spec_mod.ProblemSpec.from_dict(spec_mod.decode_spec_json(SPEC.read_text()))
    result = run(spec, artifact_dir=tmp_path / "a", skip_formal=True,
                 lean_config=_no_lean_config(tmp_path))
    assert result.verdict == "NUMERICALLY_VERIFIED_ONLY"


@pytest.mark.parametrize("cmd", [["derive-report", "--spec", str(SPEC)], ["demo", "--example", "ate_aipw"]])
def test_cli_without_lean_exits_15_with_instructions(cmd, tmp_path):
    p = _cli([*cmd, "--out-dir", str(tmp_path / "o")], tmp_path)
    assert EXIT_LEAN_REQUIRED == 15 and p.returncode == 15, p.stderr
    assert "scripts/setup_lean.sh" in p.stderr and "--no-formal" in p.stderr
    assert "NUMERICALLY_VERIFIED_ONLY" not in p.stdout
    assert not (tmp_path / "o" / "report.md").exists()


def test_cli_explicit_no_formal_exits_10_and_says_no_certificate(tmp_path):
    p = _cli(["derive-report", "--spec", str(SPEC), "--out-dir", str(tmp_path / "o"), "--no-formal"],
             tmp_path)
    assert p.returncode == 10, p.stderr
    assert "No certificate was produced" in (tmp_path / "o" / "report.md").read_text()
