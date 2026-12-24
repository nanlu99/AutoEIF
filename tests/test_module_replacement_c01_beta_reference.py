"""Arms E, D and B of the module-replacement experiment use the BETA-scale reference for C01 (no kernel, no Lean)."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MR = ROOT / "experiments" / "module_replacement"

if not (ROOT / "experiments").is_dir():
    pytest.skip("experiments/ is not part of the source distribution", allow_module_level=True)

from experiments.module_replacement import d_refs  # noqa: E402


def _kernel_spec():
    d = json.loads((ROOT / "benchmarks/literature_eif/specs/json/cox_score_root_log.json").read_text())
    d.pop("_comment", None)
    return d


def test_c01_reference_is_the_beta_scale_corpus_spec():
    assert d_refs.reference("C01_cox_beta_ift") == _kernel_spec()
    assert d_refs.reference("C01_cox_beta_ift")["estimand"]["scale"] == "log"


def test_w_scale_spec_is_a_mismatch_not_an_alternate():
    ref = d_refs.reference("C01_cox_beta_ift")
    w = json.loads((MR / "data/ref_specs/C01_cox_beta_ift__w_scale.json").read_text())
    w.pop("_comment", None)
    assert "scale" not in w["estimand"]
    ok, why = d_refs.structural_equal("C01_cox_beta_ift", w, ref)
    assert not ok and "scale" in why
    ok, _ = d_refs.structural_equal("C01_cox_beta_ift", copy.deepcopy(ref), ref)
    assert ok
    assert "w_scale" not in d_refs.alternates("C01_cox_beta_ift")


def test_cox_model_form_alternate_is_kept():
    ref = d_refs.reference("C01_cox_beta_ift")
    alt = d_refs.alternates("C01_cox_beta_ift")["cox_model_form"]
    assert alt["estimand"]["kind"] == "cox_ph_score_operator"
    ok, why = d_refs.structural_equal("C01_cox_beta_ift", alt, alt)
    assert ok, why
    assert not d_refs.structural_equal("C01_cox_beta_ift", alt, ref)[0]


def test_shipped_tables_regenerate():
    from experiments.module_replacement.analysis import regenerate_tables as rt
    got = rt.build(MR / "data")
    assert got == (MR / "results" / "combined_seven_models_counts.md").read_text()
