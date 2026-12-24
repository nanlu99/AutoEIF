"""The Lean pins written in the repository agree with each other.

`scripts/setup_lean.sh` builds the environment, `lean-toolchain` lets elan pick
the toolchain, and `autoeif.formal.config` records what certificates claim.
A pin changed in one place and not the others would silently build one
environment and report another.
"""
import re
from pathlib import Path

from autoeif.formal import config

ROOT = Path(__file__).resolve().parents[1]


def _script_pin(name: str) -> str:
    text = (ROOT / "scripts" / "setup_lean.sh").read_text(encoding="utf-8")
    match = re.search(rf'^{name}="([^"]+)"$', text, re.MULTILINE)
    assert match, f"{name} not pinned in setup_lean.sh"
    return match.group(1)


def test_lean_toolchain_file_matches_config():
    assert (ROOT / "lean-toolchain").read_text().strip() == config.LEAN_TOOLCHAIN


def test_setup_script_pins_match_config():
    assert _script_pin("TOOLCHAIN") == config.LEAN_TOOLCHAIN
    assert _script_pin("STATLEAN_REV") == config.STATLEAN_REV
    assert _script_pin("MATHLIB_REV").startswith(config.MATHLIB_REV)
