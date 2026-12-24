"""Proof bundle: ``bundle_layout_version`` in ``manifest.json`` (absent means 1)."""
from __future__ import annotations

import hashlib
import json
import subprocess

import pytest

from autoeif.bundle import BUNDLE_LAYOUT_VERSION, write_bundle
from autoeif.pipeline import run
from autoeif.spec import ProblemSpec

MEAN_SPEC = {
    "estimand": {"kind": "mean", "of": "Y"},
    "model": {"kind": "nonparametric", "observation": ["Y"]},
}


def test_current_bundle_layout_version():
    assert BUNDLE_LAYOUT_VERSION == 1


def _result(tmp_path):
    spec = ProblemSpec.from_dict(MEAN_SPEC)
    spec.validate()
    return run(spec, artifact_dir=tmp_path / "lean", skip_formal=True)


def _bundle(tmp_path):
    write_bundle(_result(tmp_path), tmp_path / "bundle", spec_dict=MEAN_SPEC, pdf=False)
    return tmp_path / "bundle"


def _rewrite_manifest(root, edit):
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    edit(manifest)
    (root / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False), encoding="utf-8")
    sums = (root / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    digest = hashlib.sha256((root / "manifest.json").read_bytes()).hexdigest()
    (root / "SHA256SUMS").write_text(
        "\n".join(f"{digest}  manifest.json" if line.endswith("  manifest.json") else line
                  for line in sums) + "\n", encoding="utf-8")


def _verify(root):
    return subprocess.run(["bash", "verify_bundle.sh", "."], cwd=root,
                          capture_output=True, text=True)


def test_bundle_manifest_records_its_layout_version(tmp_path):
    root = _bundle(tmp_path)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["bundle_layout_version"] == BUNDLE_LAYOUT_VERSION
    # No certificate: the verifier gets past the layout check and says so.
    out = _verify(root)
    assert out.returncode == 4, out.stdout + out.stderr


def test_verifier_reads_a_bundle_without_the_field_as_layout_one(tmp_path):
    root = _bundle(tmp_path)
    _rewrite_manifest(root, lambda m: m.pop("bundle_layout_version"))
    out = _verify(root)
    assert out.returncode == 4, out.stdout + out.stderr
    assert "bundle layout version" not in out.stdout


@pytest.mark.parametrize("value", [2, "1"])
def test_verifier_refuses_another_layout_version(tmp_path, value):
    root = _bundle(tmp_path)
    _rewrite_manifest(root, lambda m: m.update(bundle_layout_version=value))
    out = _verify(root)
    assert out.returncode == 1, out.stdout + out.stderr
    assert "RESULT: FAILED" in out.stdout
    assert "bundle_layout_version" in out.stdout or "bundle layout version" in out.stdout
