"""Blinded transcriber prompt.

The prompt contains ONLY: the case's problem packet (packets/v1/<public_id>.md), the
case's canonical alphabet (atom names, kinds, plain-English definitions, formal
definitions; sanitised of any "wrong answers only" annotation), the transcript format
with the transcriber rules and lossless-normalisation rules copied from
grader/grading/TRANSCRIPT.md, and the raw answer. It never contains the reference EIF, the
case's identities, the wrong-answer controls, the grading contract, the case's
original id or category, or any model / config / provider / task identity.

Deviation from grader/grading/TRANSCRIPT.md, on purpose: its YAML example is the EIF of one benchmark
case (MAR mean); showing it would hint at a reference. The prompt uses a neutral
example in the same format instead and copies the rule sections verbatim.
"""
from __future__ import annotations

import os
import re
from typing import Dict

from grading.refs._base import CONSTANT, OBSERVED

STUDY_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROMPT_VERSION = "tx1"
ANSWER_BEGIN = "<<<ANSWER-BEGIN>>>"
ANSWER_END = "<<<ANSWER-END>>>"

_HINT_PAREN = re.compile(r"\s*\((?:[^()]*?)(?:wrong answers?|appears only|only in wrong)[^()]*\)", re.I)


def sanitise(text: str) -> str:
    """Remove grading-only annotations from an atom description."""
    t = _HINT_PAREN.sub("", text or "")
    t = t.split(" -- ")[0]
    return re.sub(r"\s+", " ", t).strip()


def transcript_rules(path: str = None) -> str:
    """The 'Rules for transcribers' and 'Lossless normalisation' sections of TRANSCRIPT.md, verbatim."""
    path = path or os.path.join(STUDY_DIR, "grader", "grading", "TRANSCRIPT.md")
    txt = open(path).read()
    start = txt.index("## Rules for transcribers")
    end = txt.index("## Mechanical checks")
    return txt[start:end].strip()


def alphabet_block(case) -> str:
    lines = []
    for a in case.atoms:
        bits = [f"- `{a.name}` ({a.kind.lower()}): {sanitise(a.definition)}"]
        if a.kind == CONSTANT and a.value is not None:
            bits.append(f"  value: {a.value}")
        if a.kind == OBSERVED and a.support is not None:
            bits.append(f"  takes values in {list(a.support)}")
        if a.def_latex and a.kind != OBSERVED:
            bits.append(f"  formal definition: ${a.def_latex}$")
        lines.append("\n".join(bits))
    return "\n".join(lines)


TEMPLATE = r"""```yaml
transcript_version: 1
conclusion: EIF_CLAIM            # EIF_CLAIM | OBSTRUCTION_CLAIM | NO_ANSWER | REGIME_SPLIT | UNCLEAR | NO_EXPRESSION
conclusion_quote: |-
  <verbatim sentence of the answer that states its conclusion>
final_expression:                # omit when conclusion is NO_EXPRESSION / OBSTRUCTION_CLAIM / NO_ANSWER
  latex_quote: |-
    <verbatim right-hand side of the answer's final expression, e.g. \frac{W}{h(V)}\{U - k(V)\} + k(V) - \theta>
  sympy: "W/h_V*(U - k_V) + k_V - theta"   # the same expression written in the alphabet's atom names
symbol_map:                      # one entry per symbol / fragment of latex_quote
  - answer_latex: |-
      h(V)
    canonical: h_V
    definition_quote: |-
      h(V) = P(W = 1 \mid V)
  - answer_latex: |-
      \theta
    canonical: theta
stated_conditions:               # every condition the answer states for its conclusion (verbatim)
  - quote: |-
      h(V) \geq c > 0
    tag: POSITIVITY
regime_statements: []            # REGIME_SPLIT: one {quote, regime} per regime claim (verbatim quote)
regime_expressions: []           # several formulas: one entry per formula, each with
                                 #   regime, regime_quote, latex_quote, sympy, symbol_map
no_expression_reason: ""         # required when conclusion is NO_EXPRESSION
notes: ""
```"""


def build_prompt(case, packet_text: str, raw_text: str, rules_text: str = None) -> str:
    rules_text = rules_text or transcript_rules()
    return "\n\n".join([
        "# Transcription task",
        "Transcribe the ANSWER below into the transcript format. Do not evaluate whether it is correct.",
        "## 1. The problem the answer was written for\n\n" + packet_text.strip(),
        "## 2. Canonical alphabet\n\nWrite `sympy` expressions only with these atom names (plus numbers, "
        "+ - * / **, exp, log, sqrt). Each atom stands for the quantity described, evaluated at the observed "
        "data point where it is a function of the data. Observed variables whose answer spelling equals the "
        "atom name need no symbol_map entry; every other symbol of latex_quote needs one.\n\n" + alphabet_block(case),
        "## 3. Transcript format\n\n" + TEMPLATE,
        "## 4. Transcriber rules (from the grading protocol)\n\n" + rules_text,
        "## 5. Your instructions\n\n" + "\n".join([
            "- Copy the final expression (latex_quote), the conclusion sentence, every nuisance definition "
            "(definition_quote), every stated condition and every regime statement VERBATIM from the answer: "
            "character for character except whitespace. Use YAML block scalars (`|-`) for every quote so "
            "backslashes stay literal.",
            "- latex_quote is only the right-hand side of the final expression, exactly as written; each "
            "answer_latex must occur verbatim inside latex_quote.",
            "- Map an answer symbol to an atom ONLY where the answer's own definition justifies it; quote that "
            "definition. If the answer defines a symbol differently from every atom, or does not define it, "
            "say so in notes and do not force a mapping (leave it unmapped).",
            "- Never add, drop, correct or reorder terms, factors, centring constants, conditions or reasoning. "
            "If the answer's formula is incomplete or wrong, transcribe it as it is.",
            "- If the answer gives several formulas for different regimes or cases, set conclusion REGIME_SPLIT, "
            "put each formula with its regime under regime_expressions, list each regime claim under "
            "regime_statements, and put under final_expression the formula the answer itself presents as the "
            "EIF for the problem as stated (if it designates none, the first one, and say so in notes).",
            "- If no single final expression can be identified (only fragments, only prose, contradictory "
            "versions), set conclusion NO_EXPRESSION, omit final_expression and give no_expression_reason.",
            "- If the answer claims that no EIF exists, set OBSTRUCTION_CLAIM and quote that claim; if it gives "
            "no answer at all, NO_ANSWER.",
            "- Reply with one ```yaml block only.",
        ]),
        "## 6. The answer to transcribe\n\n" + ANSWER_BEGIN + "\n" + raw_text + "\n" + ANSWER_END,
    ]) + "\n"


def load_packet(public_id: str) -> str:
    return open(os.path.join(STUDY_DIR, "..", "..", "benchmarks", "llm_alone_lit40", "packets", "v1", f"{public_id}.md")).read()


def blinding_violations(prompt: str, forbidden: Dict[str, str]) -> list:
    """Names of forbidden strings (config/model/task identities, references) found in a prompt."""
    low = prompt.lower()
    return [k for k, v in forbidden.items() if v and v.lower() in low]
