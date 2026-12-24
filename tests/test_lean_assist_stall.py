"""``lean-assist`` proof loop: placement of a replacement lemma by dependency, the stall guards, qualified names in the feedback.

Provider, Lean and acceptance are doubles (``tests/lean_assist_support.py``); the real Lean kernel is not involved.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from lean_assist_support import (
    CANDIDATE_SHA,
    FakeAccept,
    FakeLean,
    Router,
    lemmas,
    proof_body,
    proof_reply,
    reply,
    spec_pair,
    statement_part,
    system_result,
)

from autoeif import runtime_providers as providers
from autoeif.formal.config import DEFAULT_CONFIG
from autoeif.lean_assist import prompts, records
from autoeif.lean_assist.lean_io import LeanRun, errors
from autoeif.lean_assist.model import ModelClient
from autoeif.lean_assist.proof import (
    ACCEPTED,
    OPEN,
    Item,
    PlacementCycle,
    ProofLoop,
    ProofOptions,
    StallGuards,
    arrange,
    evaluate,
    mentions,
    name_hints,
)
from autoeif.lean_assist.run import LeanAssistRun, Options
from autoeif.lean_assist.statement import (
    assemble_proof,
    assemble_statement,
    lemma_context,
    prelude_text,
    split_declarations,
)


def statement_text(namespace: str = "") -> str:
    text = assemble_statement(statement_part(), prelude_text(), CANDIDATE_SHA, prompts.PROMPT_VERSION)
    if not namespace:
        return text
    cut = text.index("/-- Conditional mean")
    return text[:cut] + f"namespace {namespace}\n\n" + text[cut:] + f"\nend {namespace}\n"


class OrderLean(FakeLean):
    """FakeLean that also rejects a reference to a lemma declared LATER in the lemma block."""

    def __call__(self, source, workdir, name):
        run = super().__call__(source, workdir, name)
        lines = source.split("\n")
        first = next(i for i, ln in enumerate(lines) if ln.strip() == "-- BEGIN PROVER LEMMAS")
        last = next(i for i, ln in enumerate(lines) if ln.strip() == "-- END PROVER LEMMAS")
        starts = [(i, m.group(1)) for i in range(first + 1, last) if (m := re.match(r"(?:theorem|lemma|def)\s+(\w+)", lines[i]))]
        extra = []
        for i in range(first + 1, last):
            if lines[i].lstrip().startswith("--"):
                continue
            for j, later in starts:
                if j > i and re.search(rf"(?<![\w.]){later}(?![\w'])", lines[i]):
                    extra.append(f"{name}:{i + 1}:2: error: unknown identifier '{later}'")
        if not extra:
            return run
        return LeanRun("RAN", 1, "\n".join(filter(None, [run.output] + extra)), 0.01, True, "bwrap")


class RootLean(FakeLean):
    """FakeLean that rejects ``_root_.helper`` (the lemma lives in a namespace)."""

    def __call__(self, source, workdir, name):
        run = super().__call__(source, workdir, name)
        extra = [f"{name}:{i}:2: error: unknown identifier '_root_.helper'"
                 for i, ln in enumerate(source.split("\n"), 1) if "_root_.helper" in ln and not ln.lstrip().startswith("--")]
        if not extra:
            return run
        return LeanRun("RAN", 1, "\n".join(filter(None, [run.output] + extra)), 0.01, True, "bwrap")


def loop(tmp_path, provider, *, lean=None, accept=None, rounds=6, guards=None, statement=None, seeds=(), wall_s=7200):
    client = ModelClient(provider, tmp_path / "calls")
    fa = accept or FakeAccept()
    pl = ProofLoop(statement or statement_text(), client, lean or FakeLean(), lambda s, t, w: fa(s, t, w, ""), tmp_path / "proof",
                   options=ProofOptions(max_rounds=rounds, wall_s=wall_s, toolchain="t", guards=guards or StallGuards()),
                   seed_lemmas=seeds)
    return pl, fa


def evaluated(items, lemma_text, plan_text="", namespace=""):
    parts = arrange(items, split_declarations(lemma_text), split_declarations(plan_text), namespace)
    asm = assemble_proof(statement_text(), [p.chunk for p in parts], "trivial")
    run = FakeLean()(asm.text, Path("."), "Check.lean")
    return parts, evaluate(parts, asm.chunk_lines, errors(run.output), (asm.proof_first_line, asm.proof_last_line), True, namespace)



def names(parts):
    return [p.chunk.name for p in parts]


# ---------------------------------------------------------------------------------------------
# dependency-aware placement
# ---------------------------------------------------------------------------------------------
def helper_items():
    return [Item(OPEN, "core", "lemma core : True := by sorry"), Item(ACCEPTED, "helper", "lemma helper : True := trivial")]


def test_a_replacement_is_placed_after_a_helper_accepted_after_its_placeholder():
    parts = arrange(helper_items(), split_declarations("lemma core : True := helper"), [])
    assert names(parts) == ["helper", "core"]
    assert [p.kind for p in parts] == ["item", "new"] and parts[1].old == "lemma core : True := by sorry"


def test_a_replacement_keeps_the_position_of_its_placeholder_without_a_dependency():
    items = [Item(ACCEPTED, "a", "lemma a : True := trivial"), Item(OPEN, "core", "lemma core : True := by sorry"),
             Item(ACCEPTED, "b", "lemma b : True := trivial")]
    parts = arrange(items, split_declarations("lemma core : True := a"), [])
    assert names(parts) == ["a", "core", "b"]


def test_a_replacement_is_placed_before_the_kept_lemma_that_uses_it_and_after_the_helper_it_uses():
    items = [Item(OPEN, "core", "lemma core : True := by sorry"), Item(OPEN, "user", "lemma user : True := core"),
             Item(ACCEPTED, "helper", "lemma helper : True := trivial")]
    parts = arrange(items, split_declarations("lemma core : True := helper"), [])
    assert names(parts) == ["helper", "core", "user"]


def test_a_new_plan_that_mentions_a_new_lemma_of_the_same_reply_follows_it():
    parts = arrange([], split_declarations("def q : Prop := True"), split_declarations("lemma p : q := by sorry"))
    assert names(parts) == ["q", "p"]


def test_a_cycle_of_mentions_is_reported():
    items = [Item(OPEN, "a", "lemma a : True := by sorry"), Item(OPEN, "b", "lemma b : True := a")]
    with pytest.raises(PlacementCycle) as caught:
        arrange(items, split_declarations("lemma a : True := b"), [])
    assert set(caught.value.names) == {"a", "b"}


def test_the_names_of_the_namespace_count_as_mentions():
    assert mentions("lemma x : True := Demo.helper", "helper", "Demo")
    assert mentions("lemma x : True := _root_.Demo.helper", "helper", "Demo")
    assert mentions("lemma x : True := B.helper", "helper", "A.B")
    assert mentions("lemma x : True := A.B.helper", "helper", "A.B")
    assert not mentions("lemma x : True := _root_.helper", "helper", "Demo")
    assert not mentions("lemma x : True := Other.helper", "helper", "Demo")
    assert not mentions("lemma x : True := helper'", "helper", "")
    assert not mentions("-- helper\nlemma x : True := trivial", "helper", "")
    helpers = [Item(OPEN, "core", "lemma core : True := by sorry"), Item(ACCEPTED, "helper", "lemma helper : True := trivial")]
    assert names(arrange(helpers, split_declarations("lemma core : True := Demo.helper"), [], "Demo")) == ["helper", "core"]


def test_a_lemma_that_uses_a_placeholder_by_its_qualified_name_stays_open():
    _, ev = evaluated([], "lemma dep : True := Demo.core", "lemma core : True := by sorry", "Demo")
    assert [(i.status, i.name) for i in ev["items"]] == [(OPEN, "core"), (OPEN, "dep")]


def test_a_replacement_uses_a_helper_accepted_in_a_later_round(tmp_path):
    provider = Router({"proof": [proof_reply("", "trivial", plan="lemma core : True := by sorry"),
                                 proof_reply("lemma helper : True := trivial", "trivial"),
                                 proof_reply("lemma core : True := helper", "trivial")]})
    pl, accept = loop(tmp_path, provider, lean=OrderLean())
    out = pl.run()
    assert out.proved and out.open_lemmas == [] and out.accepted_lemmas == ["helper", "core"]
    block = accept.calls[0][1].split("-- BEGIN PROVER LEMMAS")[1].split("-- END PROVER LEMMAS")[0]
    assert block.index("lemma helper") < block.index("lemma core")


def test_a_cycle_refuses_the_round_without_a_compile(tmp_path):
    lean = OrderLean()
    provider = Router({"proof": [proof_reply("lemma b : True := a", "trivial", plan="lemma a : True := by sorry"),
                                 proof_reply("lemma a : True := b", "trivial"),
                                 proof_reply("lemma a : True := trivial", "trivial")]})
    pl, _ = loop(tmp_path, provider, lean=lean)
    out = pl.run()
    assert [r["outcome"] for r in out.rounds][:2] == ["OPEN_LEMMAS", "PLACEMENT_CYCLE"]
    assert set(out.rounds[1]["cycle"]) == {"a", "b"} and "cycle" in out.rounds[1]["headline"]
    assert len(lean.calls) == 2                                   # the refused round compiled nothing
    assert "mention each other in a cycle" in provider.prompts[2]
    assert out.proved


# ---------------------------------------------------------------------------------------------
# stall guards
# ---------------------------------------------------------------------------------------------
def cut():
    return reply("", status="TRANSPORT_FAILED", blocker="api_reply_incomplete_or_tool_call")


def failing(name="q"):
    return proof_reply(f"lemma {name} : True := trivial", "BAD_x")


def test_replies_lost_at_the_output_limit_in_consecutive_rounds_stop_the_loop(tmp_path):
    provider = Router({"proof": [cut()]})
    pl, _ = loop(tmp_path, provider, rounds=10)
    out = pl.run()
    assert out.stop == "output_limit_loop" and len(out.rounds) == 3 and provider.kinds.count("proof") == 3
    assert "3 consecutive replies were lost" in out.reason
    assert "--max-output-tokens" in out.hint and "--proof-effort" in out.hint
    assert out.rounds[-1]["outcome"] == "OUTPUT_LIMIT_LOOP"
    assert json.loads((tmp_path / "proof" / "loop.json").read_text())["guards"] == StallGuards().record()


def test_a_reply_in_between_resets_the_loss_streak(tmp_path):
    provider = Router({"proof": [cut(), cut(), failing(), cut(), cut()]})
    pl, _ = loop(tmp_path, provider, rounds=5)
    out = pl.run()
    assert out.stop == "rounds_exhausted" and len(out.rounds) == 5


def test_the_loss_guard_follows_stall_rounds_and_can_be_switched_off(tmp_path):
    pl, _ = loop(tmp_path / "a", Router({"proof": [cut()]}), rounds=10, guards=StallGuards(stall_rounds=2))
    assert pl.run().stop == "output_limit_loop"
    pl, _ = loop(tmp_path / "b", Router({"proof": [cut()]}), rounds=5, guards=StallGuards(stall_rounds=0))
    out = pl.run()
    assert out.stop == "rounds_exhausted" and len(out.rounds) == 5


def test_an_empty_reply_that_used_the_output_limit_is_a_lost_reply(tmp_path):
    spent = providers.ProviderReply("req", "PROPOSAL_RETURNED", final_text="", requested_model="m", resolved_model="m",
                                    usage={"prompt_tokens": 10, "completion_tokens": 32768})
    pl, _ = loop(tmp_path / "a", Router({"proof": [spent]}), rounds=10)
    assert pl.run().stop == "output_limit_loop"
    quiet = providers.ProviderReply("req", "PROPOSAL_RETURNED", final_text="", requested_model="m", resolved_model="m",
                                    usage={"prompt_tokens": 10, "completion_tokens": 20})
    pl, _ = loop(tmp_path / "b", Router({"proof": [quiet]}), rounds=5)
    assert pl.run().stop == "rounds_exhausted"


def deferral_script(extra=()):
    return [proof_reply("lemma e1 : True := trivial", "BAD_x", plan="lemma core : True := by sorry"),
            *[failing(f"e{k}") for k in range(2, 12)]] if not extra else list(extra)


def test_an_open_lemma_that_is_not_attempted_while_others_are_accepted_stops_the_loop(tmp_path):
    pl, _ = loop(tmp_path, Router({"proof": deferral_script()}), rounds=20, guards=StallGuards(deferral_rounds=3))
    out = pl.run()
    # round 1 plans `core`; rounds 2, 3 and 4 accept other lemmas without touching it
    assert out.stop == "deferred_core_lemma" and out.stalled_item == "core" and len(out.rounds) == 4
    assert "`core`" in out.reason and "3 rounds" in out.reason and out.hint
    assert out.rounds[-1]["deferred"] == {"core": 3}


def test_an_attempt_at_the_open_lemma_resets_the_deferral_count(tmp_path):
    script = [proof_reply("lemma e1 : True := trivial", "BAD_x", plan="lemma core : True := by sorry"),
              failing("e2"), failing("e3"),
              proof_reply("lemma core : True := by\n  BAD_z", "BAD_x"),
              failing("e5"), failing("e6")]
    pl, _ = loop(tmp_path, Router({"proof": script}), rounds=6, guards=StallGuards(deferral_rounds=3))
    out = pl.run()
    assert out.stop == "rounds_exhausted" and out.open_lemmas == ["core"]


def test_rounds_without_an_accepted_lemma_do_not_count_as_deferral(tmp_path):
    script = [proof_reply("", "BAD_x", plan="lemma core : True := by sorry")] + \
        [proof_reply(f"lemma bad{k} : True := by\n  BAD_{k}", "BAD_x") for k in range(2, 8)]
    pl, _ = loop(tmp_path, Router({"proof": script}), rounds=7, guards=StallGuards(deferral_rounds=2))
    assert pl.run().stop == "rounds_exhausted"


def test_the_deferral_guard_can_be_switched_off(tmp_path):
    pl, _ = loop(tmp_path, Router({"proof": deferral_script()}), rounds=8, guards=StallGuards(deferral_rounds=0))
    assert pl.run().stop == "rounds_exhausted"


def verdict_reply(reason="the denominator can vanish", *, lem="", prf="BAD_x"):
    return proof_reply(lem, prf) + f"```verdict\nSTATEMENT_FALSE: {reason}\n```\n"


def test_parse_verdict_reads_the_structured_block_only():
    assert prompts.parse_verdict(verdict_reply("P(G=1) can be 0")) == "P(G=1) can be 0"
    assert prompts.parse_verdict("```verdict\nSTATEMENT_FALSE: line one\nline two\n```") == "line one\nline two"
    assert prompts.parse_verdict("```verdict\nSTATEMENT_FALSE:\n```") == "(no reason given)"
    assert prompts.parse_verdict("```verdict\nOK\n```") is None
    assert prompts.parse_verdict("```proof\n-- STATEMENT_FALSE: in a comment\ntrivial\n```") is None
    assert prompts.parse_verdict("The statement is false: STATEMENT_FALSE: free text") is None
    assert prompts.parse_proof_reply(verdict_reply()) == {"lemmas": "\n", "plan": None, "proof": "BAD_x\n"}


def test_consecutive_false_claims_stop_the_loop_with_the_reports(tmp_path):
    provider = Router({"proof": [verdict_reply("report one"), verdict_reply("report two"), verdict_reply("report three")]})
    pl, _ = loop(tmp_path, provider, rounds=10)
    out = pl.run()
    assert out.stop == "statement_claimed_false" and len(out.rounds) == 3
    assert [c["reason"] for c in out.false_claims] == ["report one", "report two", "report three"]
    assert "3 consecutive rounds" in out.reason and "report three" in out.reason


def test_a_reply_that_carries_a_claim_and_a_proof_is_still_checked(tmp_path):
    provider = Router({"proof": [verdict_reply(), verdict_reply(),
                                 verdict_reply(lem="lemma a : True := trivial", prf="trivial")]})
    pl, accept = loop(tmp_path, provider, rounds=10, guards=StallGuards(false_rounds=3))
    out = pl.run()
    assert out.proved and out.stop == "proved" and len(accept.calls) == 1


def test_a_round_without_a_claim_resets_the_false_streak(tmp_path):
    provider = Router({"proof": [verdict_reply(), verdict_reply(), failing(), verdict_reply(), verdict_reply()]})
    pl, _ = loop(tmp_path, provider, rounds=5)
    assert pl.run().stop == "rounds_exhausted"


def test_the_false_guard_follows_false_rounds_and_can_be_switched_off(tmp_path):
    pl, _ = loop(tmp_path / "a", Router({"proof": [verdict_reply()]}), rounds=10, guards=StallGuards(false_rounds=1))
    out = pl.run()
    assert out.stop == "statement_claimed_false" and len(out.rounds) == 1
    pl, _ = loop(tmp_path / "b", Router({"proof": [verdict_reply()]}), rounds=4, guards=StallGuards(false_rounds=0))
    assert pl.run().stop == "rounds_exhausted"


def test_the_prompt_asks_for_a_verdict_block_only_for_a_false_statement():
    p = prompts.proof_prompt("stmt", headline="eif_certificate", round_no=1, max_rounds=3, max_output_tokens=100, toolchain="t")
    assert "```verdict" in p and "STATEMENT_FALSE: <" in p and "Send no ```verdict block otherwise" in p


# ---------------------------------------------------------------------------------------------
# guards through the whole command: the report carries the reason code, the hint and the guard settings
# ---------------------------------------------------------------------------------------------
def run_proof(tmp_path, provider, **opts):
    sp, raw = spec_pair("nonparametric_mean")
    said = []

    def make(confirm=None):
        return LeanAssistRun(
            sp, spec_raw=raw, out_dir=tmp_path / "out", provider=provider, system_runner=lambda s, d: system_result(),
            compile_fn=FakeLean(), accept_fn=FakeAccept(),
            options=Options(max_rounds=opts.pop("rounds", 6), toolchain="t", **opts), confirm_sha=confirm,
            out=said.append, log=lambda m: None, config=DEFAULT_CONFIG)
    first = make().run()
    out = make(first.report["llm_lean"]["statement"]["sha256"]).run()
    return out, said


def good_statement_script(proof):
    return {"statement": [f"```lean\n{statement_part().rstrip()}\n```\n"], "sanity": ["VERDICT: ok\nCONJUNCT: none\nDETAILS: x\nFIX: none\n"],
            "reading": ["READING: x\n"], "fidelity": ["VERDICT: faithful\nSUFFICIENT: yes\n"], "proof": proof}


@pytest.mark.parametrize("script,opts,code", [
    ([cut()], {"stall_rounds": 2}, "OUTPUT_LIMIT_LOOP"),
    (deferral_script(), {"deferral_rounds": 2}, "DEFERRED_CORE_LEMMA"),
])
def test_a_stall_is_exit_10_with_its_reason_code_and_hint(tmp_path, script, opts, code):
    out, said = run_proof(tmp_path, Router(good_statement_script(script)), rounds=12, **opts)
    llm = out.report["llm_lean"]
    assert out.exit_code == 10 and out.status == records.NOT_PROVED and llm["reason_code"] == code
    assert llm["hint"] and llm["guards"]["stall_rounds"] == opts.get("stall_rounds", 3)
    assert f"`{code}`" not in out.markdown and code in out.markdown and "what to do" in out.markdown
    assert any(code in line for line in said)
    if code == "DEFERRED_CORE_LEMMA":
        assert llm["proof"]["stalled_item"] == "core" and "`core`" in out.markdown


# ---------------------------------------------------------------------------------------------
# qualified names
# ---------------------------------------------------------------------------------------------
def test_lemma_context_reads_the_namespace_and_the_opens_where_the_lemma_block_starts():
    ctx = lemma_context(statement_text("Demo.Inner"))
    assert ctx.namespace == "Demo.Inner" and "open MeasureTheory" in ctx.opens
    assert ctx.qualified("helper") == "Demo.Inner.helper" and ctx.qualified("_root_.helper") == "helper"
    plain = lemma_context(statement_text())
    assert plain.namespace == "" and plain.qualified("helper") == "helper"
    text = ("namespace A\nsection S\nopen Foo\nend S\nopen Bar in\ndef x := 1\nnamespace B\nend B\n-- BEGIN PROVER LEMMAS\n"
            "-- END PROVER LEMMAS\n")
    scoped = lemma_context(text)
    assert scoped.namespace == "A" and scoped.opens == ()


def test_accepted_and_open_lemmas_are_listed_with_their_qualified_names():
    p = prompts.proof_prompt(
        "stmt", headline="eif_certificate", round_no=3, max_rounds=9, max_output_tokens=100, toolchain="t",
        accepted=[("lemma helper : True", "helper"), "lemma plain : True"],
        open_lemmas=[("lemma core : True := by sorry", "core")], namespace="Demo.Inner", opens=["open MeasureTheory"])
    assert "lemma helper : True   -- ACCEPTED: full name Demo.Inner.helper" in p
    assert "lemma plain : True   -- ACCEPTED" in p
    assert "-- OPEN: full name Demo.Inner.core\nlemma core : True := by sorry" not in p       # one line: the signature form
    assert "-- OPEN: full name Demo.Inner.core" in p
    assert "namespace Demo.Inner\nopen MeasureTheory" in p
    assert "never write `_root_.` before it" in p


def test_the_prompt_of_a_loop_in_a_namespace_shows_the_qualified_name(tmp_path):
    provider = Router({"proof": [proof_reply("lemma helper : True := trivial", "BAD_x", plan="lemma core : True := by sorry"),
                                 failing("other")]})
    pl, _ = loop(tmp_path, provider, rounds=2, statement=statement_text("Demo"))
    pl.run()
    p2 = provider.prompts[1]
    assert "lemma helper : True   -- ACCEPTED: full name Demo.helper" in p2
    assert "-- OPEN: full name Demo.core" in p2 and "namespace Demo" in p2


def test_an_unresolved_root_name_is_answered_with_the_qualified_name(tmp_path):
    provider = Router({"proof": [proof_reply("lemma helper : True := trivial", "trivial"),
                                 proof_reply("lemma user : True := _root_.helper", "trivial"), failing("z")]})
    pl, _ = loop(tmp_path, provider, lean=RootLean(), rounds=3, statement=statement_text("Demo"))
    pl.run()
    assert "Name hints:" not in provider.prompts[1]                 # round 2 has seen no error yet
    assert "Name hints:" in provider.prompts[2]
    assert "`_root_.helper` does not resolve, but the accepted lemma `Demo.helper`" in provider.prompts[2]


def test_name_hints_cover_the_lean_wordings_and_ignore_other_names():
    items = [Item(ACCEPTED, "helper", "lemma helper : True := trivial"), Item(OPEN, "core", "lemma core : True := by sorry")]
    errs = errors("Check.lean:3:2: error: Unknown identifier `helper`\nCheck.lean:4:2: error: unknown constant '_root_.core'\n"
                  "Check.lean:5:2: error: unknown identifier 'other'")
    hints = name_hints(errs, items, "Demo")
    assert len(hints) == 2 and "`Demo.helper`" in hints[0] and "`Demo.core`" in hints[1] and "open lemma" in hints[1]


# ---------------------------------------------------------------------------------------------
# lemmas carried over from an earlier statement
# ---------------------------------------------------------------------------------------------
def test_carried_lemmas_that_still_compile_are_kept_and_the_others_dropped(tmp_path):
    seeds = ["lemma kept_one : True := trivial\n\nlemma broken : True := by\n  BAD_x\n\nlemma uses_broken : True := broken\n\n"
             "lemma kept_two : True := kept_one"]
    provider = Router({"proof": [proof_reply("", "BAD_x")]})
    lean = FakeLean()
    pl, _ = loop(tmp_path, provider, lean=lean, rounds=1, seeds=seeds)
    out = pl.run()
    assert out.seed["offered"] == ["kept_one", "broken", "uses_broken", "kept_two"]
    assert out.seed["kept"] == ["kept_one", "kept_two"] and out.seed["dropped"] == ["broken", "uses_broken"]
    assert out.accepted_lemmas == ["kept_one", "kept_two"]
    assert "lemma kept_one : True   -- ACCEPTED: full name kept_one" in provider.prompts[0]
    assert "carried over from an earlier statement" in provider.prompts[0]
    assert len(lean.calls) == 2                       # the carry-over compile and round 1; no model call for the carry-over
    assert provider.kinds == ["proof"]


def test_a_loop_without_carried_lemmas_has_no_seed(tmp_path):
    pl, _ = loop(tmp_path, Router({"proof": [proof_reply(lemmas(), proof_body())]}), rounds=2)
    out = pl.run()
    assert out.seed == {} and out.proved
