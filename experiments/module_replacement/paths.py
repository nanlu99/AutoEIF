"""Locations used by the harness. Everything is resolved relative to this package or to the repository root."""
from pathlib import Path

PKG = Path(__file__).resolve().parent
REPO = PKG.parent.parent                       # <repo>/experiments/module_replacement -> <repo>
LIT40 = REPO / "benchmarks" / "llm_alone_lit40"
PACKETS = LIT40 / "packets" / "v1"
SYSTEM_FILE = LIT40 / "configs" / "system.v1.txt"
