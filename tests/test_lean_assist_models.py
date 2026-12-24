"""``lean-assist``: a stored reply belongs to the model that gave it; proof work of another model is set aside."""
from __future__ import annotations

import json

from lean_assist_support import (
    FakeAccept,
    FakeLean,
    Router,
    good_script,
    proof_reply,
    spec_pair,
    system_result,
)

from autoeif.formal.config import DEFAULT_CONFIG
from autoeif.lean_assist import records
from autoeif.lean_assist.model import ModelClient
from autoeif.lean_assist.run import LeanAssistRun, Options

PROMPT = "# Task: write the Lean 4 STATEMENT ..."


def test_a_reply_stored_for_one_model_is_not_reused_for_another(tmp_path):
    first = Router(good_script())
    ModelClient(first, tmp_path / "c").ask("x", PROMPT, stage="statement")
    same = Router(good_script())
    assert ModelClient(same, tmp_path / "c").ask("x", PROMPT, stage="statement").cached and same.prompts == []
    other = Router(good_script())
    other.config.requested_model = "another-model"
    call = ModelClient(other, tmp_path / "c").ask("x", PROMPT, stage="statement")
    assert not call.cached and len(other.prompts) == 1
    stored = json.loads((tmp_path / "c" / "x" / "reply.json").read_text())
    assert stored["model_key"].endswith("another-model/")


def make(tmp_path, provider, confirm=None, rounds=2):
    sp, raw = spec_pair("nonparametric_mean")
    return LeanAssistRun(
        sp, spec_raw=raw, out_dir=tmp_path / "out", provider=provider, system_runner=lambda s, d: system_result(),
        compile_fn=FakeLean(), accept_fn=FakeAccept(), options=Options(max_rounds=rounds, toolchain="t"),
        confirm_sha=confirm, out=lambda m: None, log=lambda m: None, config=DEFAULT_CONFIG)


def test_the_proof_work_of_another_model_is_kept_aside_and_the_proof_starts_again(tmp_path):
    failing = proof_reply("lemma q : True := trivial", "BAD_x")
    cheap = Router(good_script(proof=[failing]))
    cheap.config.requested_model = "cheap-model"
    sha = make(tmp_path, cheap).run().report["llm_lean"]["statement"]["sha256"]
    first = make(tmp_path, cheap, confirm=sha).run()
    assert first.status == records.NOT_PROVED and cheap.kinds.count("proof") == 2
    strong = Router(good_script(proof=[failing]))
    strong.config.requested_model = "strong-model"
    second = make(tmp_path, strong, confirm=sha).run()
    la = tmp_path / "out" / "lean-assist"
    assert strong.kinds.count("proof") == 2                       # the replies of the other model were not reused
    assert (la / "earlier-proof-runs" / "01" / "proof" / "round-01" / "round.json").is_file()
    assert json.loads((la / "earlier-proof-runs" / "01" / "model.json").read_text())["model_key"].endswith("cheap-model/")
    assert json.loads((la / "proof-model.json").read_text())["model_key"].endswith("strong-model/")
    assert second.report["llm_lean"]["run_record"]["provider"]["requested_model"] == "strong-model"
    again = make(tmp_path, strong, confirm=sha).run()               # the same model continues: nothing is set aside
    assert again.status == records.NOT_PROVED and strong.kinds.count("proof") == 2
    assert [p.name for p in (la / "earlier-proof-runs").iterdir()] == ["01"]
