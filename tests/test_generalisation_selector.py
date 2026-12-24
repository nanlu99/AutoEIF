from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

SCRIPT = (Path(__file__).resolve().parents[1] / "scripts" /
          "run_generalisation_dev.py")
ITEM_IDS = ("H13a", "H13b", "H14a", "H14b", "H01")


def _fake_load(module_name: str) -> SimpleNamespace:
    item_id = module_name.rsplit(".", 1)[1].removesuffix("_stub")
    return SimpleNamespace(ITEM=SimpleNamespace(item_id=item_id))


def _load_runner():
    spec = importlib.util.spec_from_file_location("generalisation_dev_runner", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("item_id", ITEM_IDS)
def test_main_selects_exact_item_id_without_running_a_case(
    item_id: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner = _load_runner()
    dotted_names = [f"benchmarks.generalisation.dev.{item_id}_stub"
                    for item_id in ITEM_IDS]
    package_names = (
        "benchmarks",
        "benchmarks.generalisation",
        "benchmarks.generalisation.dev",
    )
    for name in package_names:
        package = ModuleType(name)
        package.__path__ = []  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, name, package)
    monkeypatch.setattr(
        sys.modules["benchmarks.generalisation.dev"],
        "item_modules",
        lambda: dotted_names,
        raising=False,
    )
    monkeypatch.setattr(
        sys.modules["benchmarks.generalisation.dev"], "load", _fake_load,
        raising=False,
    )

    selected: list[str] = []

    def record_selection(module_name: str, _formal: bool, _budget: int) -> dict:
        selected.append(module_name)
        selected_id = module_name.rsplit(".", 1)[1].removesuffix("_stub")
        return {
            "item": selected_id,
            "metrics": {"label_actual": "stub"},
            "wall_seconds": 0,
            "error": "",
        }

    monkeypatch.setattr(runner, "run_item", record_selection)
    status = runner.main(["--item", item_id, "--out", str(tmp_path)])

    assert status == 0
    assert selected == [f"benchmarks.generalisation.dev.{item_id}_stub"]


def test_main_returns_unknown_item_status_without_running_a_case(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner = _load_runner()
    package_names = (
        "benchmarks",
        "benchmarks.generalisation",
        "benchmarks.generalisation.dev",
    )
    for name in package_names:
        package = ModuleType(name)
        package.__path__ = []  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, name, package)
    monkeypatch.setattr(
        sys.modules["benchmarks.generalisation.dev"],
        "item_modules",
        lambda: [f"benchmarks.generalisation.dev.{item_id}_stub"
                 for item_id in ITEM_IDS],
        raising=False,
    )
    monkeypatch.setattr(
        sys.modules["benchmarks.generalisation.dev"], "load", _fake_load,
        raising=False,
    )

    selected: list[str] = []
    monkeypatch.setattr(
        runner,
        "run_item",
        lambda module_name, _formal, _budget: selected.append(module_name),
    )

    status = runner.main(["--item", "H99", "--out", str(tmp_path)])

    assert status == 2
    assert selected == []
