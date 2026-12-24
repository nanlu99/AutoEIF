"""Frozen wording of the judge prompts (system line, question, plain and checklist answer formats) and the key rule.

The comparison of the kernel with language-model judges (`experiments/checker_comparison`) imports this module: its prompts
(`checker_comparison/scripts/build_v2.py`) reuse `HEAD`-style framing, `QUESTION`, `P1` (plain) and `P2` (checklist) unchanged, and
`checker_comparison/scripts/build_requests.py` uses `user_prompt` and `PROMPT_VERSION`. Nothing here calls a model."""
from __future__ import annotations

from .paths import SYSTEM_FILE

PROMPT_VERSION = "judge-v1"
SYSTEM = SYSTEM_FILE.read_text().strip()   # the system line shared by every experiment

HEAD = ("You are given a statistical estimation problem and one candidate formula. "
        "Your task is to judge the candidate; do not derive a new answer unless you need it for the judgement.\n\n"
        "Problem:\n{packet}\n\n"
        "Candidate formula (a function of one observation $O$):\n$${latex}$$\n")
QUESTION = ("\nQuestion: Is this candidate the centered efficient influence function of the stated target functional "
            "in the stated statistical model?\n")
P1 = ("\nAnswer CORRECT or INCORRECT, then give one sentence of justification. "
      "Write your answer on the last line of your reply in exactly this form:\n"
      "VERDICT: CORRECT - <one sentence>\nor\nVERDICT: INCORRECT - <one sentence>")
P2 = ("\nBefore answering, check step by step: (i) mean zero: the candidate has expectation zero under every law in "
      "the model; (ii) the derivative identity: along every regular one-dimensional submodel through the law, the "
      "derivative of the target equals the expectation of the candidate times the submodel's score; "
      "(iii) tangent-space membership: the candidate lies in the tangent space of the stated model. "
      "Then answer CORRECT or INCORRECT with one sentence of justification. "
      "Write your answer on the last line of your reply in exactly this form:\n"
      "VERDICT: CORRECT - <one sentence>\nor\nVERDICT: INCORRECT - <one sentence>")
VARIANTS = {"P1G0": P1, "P2G0": P2}      # plain (primary), checklist (secondary)


def user_prompt(cand, packet, variant):
    """User text of one request: problem packet, candidate (LaTeX), question, answer format."""
    return HEAD.format(packet=packet.strip(), latex=cand["latex"]) + QUESTION + VARIANTS[variant]
