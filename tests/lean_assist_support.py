"""Doubles and fixtures shared by the ``lean-assist`` tests.

The recorded files under ``examples/lean_assist/difference_of_conditional_means/`` are model outputs (a statement, a
lemma block and a proof of the difference of two conditional means over a binary coordinate, and the model's fidelity
review). They are used as recorded replies: no network, no key.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

from autoeif import runtime_providers as providers
from autoeif.lean_assist.accept import AcceptanceResult
from autoeif.lean_assist.lean_io import LeanRun
from autoeif.spec import ProblemSpec

ROOT = Path(__file__).resolve().parent.parent
FIX = ROOT / "examples" / "lean_assist" / "difference_of_conditional_means"
SPECS = ROOT / "examples" / "specs"

CANDIDATE_SHA = "c" * 64


def fixture(name: str) -> str:
    return (FIX / name).read_text(encoding="utf-8")


def statement_part() -> str:
    return fixture("statement-part.lean")


def lemmas() -> str:
    return fixture("lemmas.lean")


def proof_body() -> str:
    return fixture("proof.lean")


def spec_pair(name: str = "nonparametric_mean"):
    raw = json.loads((SPECS / f"{name}.json").read_text(encoding="utf-8"))
    spec = ProblemSpec.from_dict(raw)
    spec.validate()
    return spec, raw


def system_result(verdict: str = "NUMERICALLY_VERIFIED_ONLY", *, candidate: bool = True, withheld: bool = False,
                  full_tangent: bool = True) -> Any:
    return SimpleNamespace(
        verdict=verdict, candidate_sympy="Y_star - E[Y]" if candidate else None, candidate_latex="Y^* - E[Y]",
        candidate_sha=CANDIDATE_SHA, formal=None, tangent=SimpleNamespace(is_full=full_tangent),
        candidate_withheld={"status": "WITHHELD"} if withheld else None)


def reply(text: str, *, status: str = "PROPOSAL_RETURNED", blocker: str = "") -> providers.ProviderReply:
    return providers.ProviderReply("req", status, final_text=text if status == "PROPOSAL_RETURNED" else "",
                                   requested_model="fake-model", resolved_model="fake-model", latency_s=0.01,
                                   usage={"prompt_tokens": 100, "completion_tokens": 20}, blocker=blocker)


def lean_block(text: str) -> str:
    return f"```lean\n{text.rstrip()}\n```\n"


def proof_reply(lem: str, prf: str, plan: str = "") -> str:
    out = f"```lemmas\n{lem.rstrip()}\n```\n"
    if plan:
        out += f"```plan\n{plan.rstrip()}\n```\n"
    return out + f"```proof\n{prf.rstrip()}\n```\n"


SANITY_SOUND = "VERDICT: ok\nCONJUNCT: none\nDETAILS: every term of phi is in L2 by the stated hypotheses\nFIX: none\n"
SANITY_DEFECT = ("VERDICT: counterexample\nCONJUNCT: MemLp phi 2 P\nDETAILS: a heavy-tailed Y makes the product term leave L2\n"
                 "FIX: assume MemLp (fun ω => X ω * Y ω) 2 P\n")
READING = ("READING: psiFun is the difference of two conditional means recomputed under the measure.\n"
           "HYPOTHESES:\n- hY: Y is measurable; CLASS: technical-regularity\n"
           "CONCLUSION: phi is in L2, has mean zero and is the derivative along every bounded score.\n"
           "NOT_COVERED: other paths.\n")


def kind_of(prompt: str) -> str:
    if "# Task: write the Lean 4 STATEMENT" in prompt:
        return "statement"
    if "# Task: repair your Lean 4 statement" in prompt:
        return "repair"
    if "# Task: is this Lean statement TRUE" in prompt:
        return "sanity"
    if "say in plain language what a Lean statement claims" in prompt:
        return "reading"
    if "adversarial fidelity review" in prompt:
        return "fidelity"
    if "# Task: prove the frozen Lean 4 theorem" in prompt:
        return "proof"
    return "other"


class Router:
    """A provider double: replies by the KIND of prompt (statement, repair, sanity, reading, fidelity, proof).

    ``script[kind]`` is a list of reply texts (or ``ProviderReply`` / exceptions); the last one repeats."""

    def __init__(self, script: Dict[str, List[Any]], *, max_calls: int = 100):
        self.script = {k: list(v) for k, v in script.items()}
        self.prompts: List[str] = []
        self.kinds: List[str] = []
        self.config = SimpleNamespace(provider="openai_compatible_api", requested_model="fake-model", max_calls=max_calls,
                                      max_output_tokens=4096, max_prompt_bytes=10 ** 6)

    def request(self, prompt: str, *, output_schema=None, attest_no_tools=False):
        kind = kind_of(prompt)
        self.prompts.append(prompt)
        self.kinds.append(kind)
        seq = self.script.get(kind) or [f"(no scripted reply for {kind})"]
        n = self.kinds.count(kind)
        item = seq[min(n, len(seq)) - 1]
        if isinstance(item, BaseException):
            raise item
        return item if isinstance(item, providers.ProviderReply) else reply(item)


def good_script(*, proof: Optional[List[str]] = None) -> Dict[str, List[Any]]:
    return {"statement": [lean_block(statement_part())], "sanity": [SANITY_SOUND], "reading": [READING],
            "fidelity": [fixture("fidelity.txt")],
            "proof": proof or [proof_reply(lemmas(), proof_body())]}


class FakeLean:
    """``compile_fn`` double. A line containing ``BAD_`` outside a comment is an error; the headline's ``sorry`` is a
    warning; a ``#print axioms`` line prints the standard axioms; the ``#check`` dump prints a fixed type."""

    def __init__(self, *, dump: str = "@eif_certificate : DUMP", axioms: str = "propext, Classical.choice, Quot.sound",
                 status: str = "RAN"):
        self.calls: List[str] = []
        self.dump, self.axioms, self.status = dump, axioms, status

    def __call__(self, source: str, workdir: Path, name: str) -> LeanRun:
        self.calls.append(source)
        if self.status != "RAN":
            return LeanRun(self.status, None, "", 0.0, False, "none", "fake: " + self.status)
        out: List[str] = []
        lines = source.split("\n")
        for i, ln in enumerate(lines, 1):
            if "BAD_" in ln and not ln.lstrip().startswith("--"):
                out.append(f"{name}:{i}:2: error: fake error at {ln.strip()[:30]}")
        region = source.split("-- BEGIN PROOF", 1)[1].split("-- END PROOF", 1)[0] if "-- BEGIN PROOF" in source else ""
        lem_b = next((i for i, ln in enumerate(lines, 1) if ln.strip() == "-- BEGIN PROVER LEMMAS"), None)
        lem_e = next((i for i, ln in enumerate(lines, 1) if ln.strip() == "-- END PROVER LEMMAS"), None)
        if lem_b and lem_e:
            for i in range(lem_b + 1, lem_e):                      # a placeholder: a lemma with `sorry` warns at its line
                if re.search(r"\bsorry\b", lines[i - 1]) and not lines[i - 1].lstrip().startswith("--"):
                    out.append(f"{name}:{i}:6: warning: declaration uses `sorry`")
        if region.strip() == "sorry":
            idx = next(i for i, ln in enumerate(lines, 1) if ln.startswith("theorem eif_certificate"))
            out.append(f"{name}:{idx}:8: warning: declaration uses 'sorry'")
        if "#print axioms eif_certificate" in source:
            out.append(f"'eif_certificate' depends on axioms: [{self.axioms}]")
        if "#check @eif_certificate" in source:
            out.append(self.dump)
        rc = 1 if any(": error:" in o for o in out) else 0
        return LeanRun("RAN", rc, "\n".join(out), 0.01, True, "bwrap")


class FakeAccept:
    def __init__(self, accepted: bool = True, reason: str = "accepted"):
        self.accepted, self.reason = accepted, reason
        self.calls: List[tuple] = []

    def __call__(self, statement: str, proof_text: str, workdir: Path, dump: str) -> AcceptanceResult:
        self.calls.append((statement, proof_text, dump))
        return AcceptanceResult(self.accepted, self.reason,
                                [{"step": "fake acceptance", "result": "PASS" if self.accepted else "FAIL", "detail": ""}],
                                ["propext"] if self.accepted else [], "f" * 64, "VERIFIED" if self.accepted else "REJECTED",
                                True, "bwrap", False, "'eif_certificate' depends on axioms: [propext]\n")
