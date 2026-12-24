"""Portable configuration must not infer either local paths or binary provenance."""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

from autoeif.formal import config


def test_absent_settings_do_not_resolve_to_the_current_checkout(monkeypatch, tmp_path):
    for key in ("AUTOEIF_LEAN_BIN", "AUTOEIF_LEAN_PREBUILT", "AUTOEIF_STATLEAN_SRC",
                "AUTOEIF_LEAN_LOCAL_BUILD"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(config.shutil, "which", lambda name: None)
    monkeypatch.chdir(tmp_path)
    cfg = config.LeanConfig()
    assert cfg.prebuilt_root == Path(os.devnull).resolve()
    assert cfg.statlean_src == Path(os.devnull).resolve()
    assert not cfg.available()
    assert cfg.describe()["statlean_source_status"] == "unmeasured"


def test_relative_settings_survive_runner_chdir(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    for key, value in (("AUTOEIF_LEAN_BIN", "toolchain/bin"),
                       ("AUTOEIF_LEAN_PREBUILT", "prebuilt"),
                       ("AUTOEIF_STATLEAN_SRC", "source"),
                       ("AUTOEIF_LEAN_LOCAL_BUILD", "oleans")):
        monkeypatch.setenv(key, value)
    cfg = config.LeanConfig()
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    assert cfg.lean_exe == tmp_path / "toolchain" / "bin" / "lean"
    assert cfg.prebuilt_root == tmp_path / "prebuilt"
    assert cfg.statlean_src == tmp_path / "source"
    assert cfg.local_build == tmp_path / "oleans"


def test_explicit_missing_binary_never_falls_back_to_path(monkeypatch, tmp_path):
    monkeypatch.setattr(config.shutil, "which", lambda name: str(tmp_path / "other" / "lean"))
    monkeypatch.setenv("AUTOEIF_LEAN_BIN", str(tmp_path / "requested"))
    cfg = config.LeanConfig()
    assert cfg.lean_exe == tmp_path / "requested" / "lean"
    assert not cfg.available()
    monkeypatch.delenv("AUTOEIF_LEAN_BIN")
    assert config.LeanConfig().lean_exe == tmp_path / "other" / "lean"


def test_checkout_match_does_not_authenticate_compiled_libraries(monkeypatch, tmp_path):
    checkout = tmp_path / "Stat-Lean"
    (checkout / ".git").mkdir(parents=True)
    cfg = config.LeanConfig(statlean_src=checkout)
    state = {"revision": cfg.statlean_rev, "dirty": ""}

    def git_run(argv, **kwargs):
        args = argv[3:]
        if args == ["rev-parse", "--show-toplevel"]:
            output = str(checkout)
        elif args == ["rev-parse", "HEAD"]:
            output = state["revision"]
        else:
            assert args == ["status", "--porcelain", "--untracked-files=all"]
            output = state["dirty"]
        return subprocess.CompletedProcess(argv, 0, stdout=output + "\n", stderr="")

    monkeypatch.setattr(config.subprocess, "run", git_run)
    measured = cfg.describe()
    assert measured["statlean_requested_rev"] == cfg.statlean_rev
    assert measured["statlean_source_rev"] == cfg.statlean_rev
    assert measured["statlean_source_status"] == "matches_requested"
    assert measured["compiled_dependencies_authenticated"] is False
    state["dirty"] = " M StatLean/Core.lean"
    assert cfg.source_provenance()["statlean_source_status"] == "dirty"
    state["revision"] = "0" * 40
    assert cfg.source_provenance()["statlean_source_status"] == "differs"


def test_failed_git_measurement_is_not_a_source_match(monkeypatch, tmp_path):
    (tmp_path / ".git").mkdir()

    def failed_git(argv, **kwargs):
        raise subprocess.CalledProcessError(128, argv)

    monkeypatch.setattr(config.subprocess, "run", failed_git)
    measured = config.LeanConfig(statlean_src=tmp_path).source_provenance()
    assert measured["statlean_source_rev"] is None
    assert measured["statlean_source_clean"] is None
    assert measured["statlean_source_status"] == "unmeasured"
    assert measured["compiled_dependencies_authenticated"] is False
