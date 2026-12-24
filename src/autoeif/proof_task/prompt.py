"""The prompt of one round of the automated proof loop.

The model of the loop has no tools and no file access, so the prompt must carry
everything a prover with a shell would read from disk:

* the emitted prover brief (without its sections about compiling by hand, which
  are for a prover that has a shell);
* the frozen text before the proof region, in the form the model needs to read it
  (the system-written default certificate, the definition of Ψ, the frozen theorem
  with its hypotheses): the inlined repository preludes are replaced by one marker
  line each, because their declarations are listed separately;
* the frozen text after the region (an excerpt), so the model sees what has to
  exist when the region ends;
* the EXACT SIGNATURES (never the proofs) of the reusable lemmas the brief names,
  extracted from the preludes inlined in the frozen file, so every name a proof may
  use is the name of a declaration that really is in the file;
* the output contract, and, from round 2 on, the previous region and the bounded
  summary of the Lean errors.

Nothing in the prompt can affect the statement: the system splices the model's
region between the frozen prefix and suffix itself, and the acceptance check
(:func:`autoeif.proof_task.task.check_proof`) decides.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from . import brief as _brief
from .statements import BRIDGE_BEGIN, BRIDGE_END

PROMPT_VERSION = "target_derivative_proof_loop_v1"

#: The brief is cut here: what follows (the reusable-lemma pointers into files, how a prover with a
#: shell compiles and iterates) is for a prover with file access. The loop lists the signatures itself.
_BRIEF_CUT = "\n## Reusable lemmas"
#: At most this many characters of a docstring are kept next to a signature.
_DOC_CHARS = 280
#: The excerpt of the frozen text after the region.
_SUFFIX_EXCERPT_LINES = 90

_DECL = re.compile(r"^(?:@\[[^\]]*\]\s*)?(?P<mods>(?:(?:noncomputable|protected|partial|unsafe|private)\s+)*)"
                   r"(?P<kw>theorem|lemma|def|abbrev|structure|class|instance|inductive)\b")
_NS = re.compile(r"^namespace\s+(\S+)\s*$")
_SECTION = re.compile(r"^section(?:\s+\S+)?\s*$")
_END = re.compile(r"^end(?:\s+\S+)?\s*$")
_CONTEXT = re.compile(r"^(?:variable|universe|open)\b")


def _drop_ranges(data: bytes, ranges: Sequence[Tuple[int, int, str]]) -> bytes:
    out: List[bytes] = []
    pos = 0
    for start, end, label in sorted(ranges):
        if start < pos:
            continue
        out.append(data[pos:start])
        out.append(f"-- [{label}]\n".encode("utf-8"))
        pos = end
    out.append(data[pos:])
    return b"".join(out)


def _without_bridge(text: str) -> str:
    out, skipping = [], False
    for ln in text.splitlines(keepends=True):
        if ln == BRIDGE_BEGIN:
            skipping = True
            out.append("-- [system-generated bridge to the bounded-score affine paths omitted: frozen, outside "
                       "your region, nothing for you to prove]\n")
        if not skipping:
            out.append(ln)
        if ln == BRIDGE_END:
            skipping = False
    return "".join(out)


def _pin_ranges(task: Any, lo: int, hi: int) -> List[Tuple[int, int, str]]:
    """Pinned prelude blocks inside ``[lo, hi)`` of the frozen bytes, shifted to start at ``lo``."""
    out = []
    for p in task.prelude_pins:
        a, b = p["offset"], p["offset"] + p["length"]
        if lo <= a and b <= hi:
            name = str(p["source"]).rsplit("/", 1)[-1]
            out.append((a - lo, b - lo, f"inlined repository prelude {name} ({p['length']} bytes): its declarations "
                                        "are listed below under 'Reusable lemmas'"))
    return out


def statement_excerpt(task: Any) -> Tuple[str, str]:
    """``(before, after)``: the frozen text before and after the proof region, readable.

    Inlined preludes and the bounded-score bridge are replaced by one marker line each;
    everything else is verbatim."""
    f = task.frozen
    data = f.data
    before = _drop_ranges(data[: f.region_start], _pin_ranges(task, 0, f.region_start)).decode("utf-8")
    after_raw = data[f.region_end:]
    after = _drop_ranges(after_raw, _pin_ranges(task, f.region_end, len(data))).decode("utf-8")
    before, after = _without_bridge(before), _without_bridge(after)
    lines = after.splitlines(keepends=True)
    if len(lines) > _SUFFIX_EXCERPT_LINES:
        after = "".join(lines[:_SUFFIX_EXCERPT_LINES]) + f"-- [... {len(lines) - _SUFFIX_EXCERPT_LINES} more frozen lines omitted ...]\n"
    return before, after


def _doc_before(lines: Sequence[str], i: int) -> Optional[str]:
    """The docstring that ends on the line just above ``lines[i]`` (a ``/-- ... -/`` block), if any."""
    j = i - 1
    while j >= 0 and not lines[j].strip():
        j -= 1
    if j < 0 or not lines[j].rstrip().endswith("-/"):
        return None
    k = j
    while k >= 0 and not lines[k].lstrip().startswith("/--"):
        if lines[k].lstrip().startswith("/-") and not lines[k].lstrip().startswith("/--"):
            return None
        k -= 1
    if k < 0:
        return None
    return "\n".join(lines[k:j + 1])


def _skip_block_comment(lines: Sequence[str], i: int) -> int:
    """Index of the line after the ``/- ... -/`` comment that starts on ``lines[i]``."""
    j = i
    while j < len(lines):
        if "-/" in lines[j]:
            return j + 1
        j += 1
    return j


def lemma_signatures(block: str, *, doc_chars: int = _DOC_CHARS) -> str:
    """The public declarations of a Lean file or block, each as its signature only.

    Every ``theorem`` / ``lemma`` / ``def`` / ``abbrev`` / ``structure`` / ``class`` /
    ``instance`` / ``inductive`` that is not ``private`` is listed up to (not including)
    its ``:=`` / ``where``: the statement and the argument list, never a proof or a
    definition body. ``namespace`` / ``section`` / ``end`` / ``variable`` / ``universe`` /
    ``open`` lines are kept so that the names and implicit arguments read as in the file.
    A docstring is kept, shortened."""
    lines = block.split("\n")
    out: List[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.lstrip()
        if stripped.startswith("/-") and not stripped.startswith("/--"):
            i = _skip_block_comment(lines, i)          # module doc / plain block comment
            continue
        if stripped.startswith("/--"):
            i = _skip_block_comment(lines, i)          # docstrings are re-attached below, via _doc_before
            continue
        if _NS.match(line) or _SECTION.match(line) or _CONTEXT.match(line) or (_END.match(line) and not line.startswith("end_")):
            out.append(line.rstrip())
            i += 1
            continue
        m = _DECL.match(line)
        if m and "private" not in m["mods"]:
            doc = _doc_before(lines, i)
            if doc is not None:
                doc = doc if len(doc) <= doc_chars else doc[: doc_chars - 5].rsplit(" ", 1)[0] + " ... -/"
                out.append(doc)
            sig: List[str] = []
            depth = 0
            j = i
            done = False
            while j < len(lines) and not done:
                s = lines[j]
                text = []
                k = 0
                while k < len(s):
                    ch = s[k]
                    if ch in "([{⟨":
                        depth += 1
                    elif ch in ")]}⟩":
                        depth -= 1
                    if depth <= 0 and s.startswith(":=", k):
                        done = True
                        break
                    if depth <= 0 and k > 0 and s.startswith(" where", k):
                        done = True
                        break
                    if s.startswith("--", k):
                        break
                    text.append(ch)
                    k += 1
                sig.append("".join(text).rstrip())
                j += 1
                if j - i > 60:
                    break
            out.append("\n".join(sig))
            i = j
            continue
        i += 1
    return "\n".join(out)


def reusable_signatures(task: Any) -> Tuple[str, List[str]]:
    """``(text, not_inlined)``: the signatures of every reusable file the brief names that is
    inlined in the frozen file, and the names of those that are not (orientation only)."""
    f = task.frozen
    blocks: Dict[str, str] = {}
    for p in task.prelude_pins:
        name = str(p["source"]).rsplit("/", 1)[-1]
        blocks[name] = f.data[p["offset"]: p["offset"] + p["length"]].decode("utf-8")
    parts: List[str] = []
    missing: List[str] = []
    for file, what in f.reusable:
        if file not in blocks:
            missing.append(file)
            continue
        parts.append(f"-- ===== {file}: {what} =====\n{lemma_signatures(blocks[file])}")
    return "\n\n".join(parts), missing


def brief_for_loop(task: Any) -> str:
    """The emitted brief, up to (not including) its sections for a prover with file access."""
    text = _brief.render(task.to_dict())
    cut = text.find(_BRIEF_CUT)
    return text if cut < 0 else text[:cut].rstrip() + "\n"


def static_prompt(task: Any) -> str:
    """Everything of a prompt that does not depend on the round."""
    before, after = statement_excerpt(task)
    sigs, missing = reusable_signatures(task)
    note_missing = (
        "\n\nThe brief also names " + ", ".join(f"`{m}`" for m in missing) + " for orientation. Those files are NOT "
        "inlined in the frozen file and you cannot read them: nothing from them is available to your proof." if missing else "")
    return f"""You are asked to write a Lean 4 proof. You have NO tools and NO file access: you cannot compile or read anything that is not in this message. After your reply the system splices your proof region into the frozen file, compiles it with the pinned toolchain and runs the acceptance check. If it is not accepted you get a bounded summary of the Lean errors and may try again in a later round. Only a proof that the Lean kernel accepts under that check counts; nothing else does.

# The task

{brief_for_loop(task)}
# The frozen text BEFORE your proof region (verbatim except where a marker line says a part is omitted)

```lean
{before.rstrip()}
```

(Your proof region is spliced in exactly here: it replaces the stub shown under "Current region" above.)

# The frozen text AFTER your proof region (excerpt)

```lean
{after.rstrip()}
```

# Reusable lemmas: exact signatures, proofs omitted

These declarations are inlined in the frozen text above (their proofs are omitted here). Use them by the names shown, inside the namespaces shown. Nothing else from the repository is available.{note_missing}

```lean
{sigs}
```
"""


_CONTRACT = """# Output contract

Reply with ONE JSON object and nothing else (no markdown fence around the object, no text before or after it):

{{"task_sha256": "{task_sha256}", "proof_region": "<the complete new proof region>"}}

* `proof_region` is the exact Lean text that replaces the current region, verbatim and COMPLETE (not a diff, not a fragment, not a continuation of an earlier reply). Repeat nothing from outside the region: the system splices the frozen text before and after it itself.
* Start `proof_region` with the Lean comment line `-- region` and put your text on the lines after it, indented exactly as it must be in the file. (The transport trims the whitespace at the start and end of every string field; the comment line keeps the indentation of your first real line. Lean ignores the comment.)
* No markdown fences and no commentary inside `proof_region`; Lean comments (`--`, `/- -/`) are fine. No `sorry`, no `admit`, no new axiom. It must end with a newline.
* For a region that is a tactic block (the stub is `sorry` after `:= by`), start with the indented tactic lines that follow `:= by`; you may state helper facts as `have` inside it, and, where the region allows declarations, as lemmas. For a region that is a block of declarations (as the current region above), return all of the declarations it must contain.
* Use only what the frozen text, the listed signatures, Mathlib and StatLean provide. Prefer many small, robust steps with explicit `have` statements over one long automation call: you will not be able to run anything between rounds except through the error summary."""


def contract(task: Any) -> str:
    return _CONTRACT.format(task_sha256=task.task_sha256)


def build_prompt(task: Any, *, round_index: int, static: Optional[str] = None,
                 previous_region: Optional[str] = None, previous_feedback: Optional[str] = None,
                 history: Sequence[str] = ()) -> str:
    """The full prompt of round ``round_index`` (1-based).

    The round budget is not in the prompt: a rerun with a larger ``--max-proof-rounds`` must find the
    finished rounds' prompts (hashed) unchanged, so that they are reused."""
    parts = [f"AutoEIF {PROMPT_VERSION}. Round {round_index}.\n\n"
             + (static if static is not None else static_prompt(task)), contract(task)]
    if previous_feedback is not None:
        block = ["# Your previous attempt and what the Lean check said"]
        if previous_region is not None:
            block.append("Your previous proof region (the text the system spliced in):\n\n```lean\n"
                         + previous_region.rstrip("\n") + "\n```")
        block.append(previous_feedback)
        if history:
            block.append("Earlier rounds, one line each:\n" + "\n".join(f"* {h}" for h in history))
        block.append("Fix the errors and return the complete corrected region in the JSON format above. If an approach "
                     "keeps failing, change it. Errors after the first are often consequences of it, so fix the "
                     "first ones first.")
        parts.append("\n\n".join(block))
    else:
        parts.append("# This is round 1: no earlier attempt exists. Write the complete proof region.")
    return "\n\n".join(parts) + "\n"
