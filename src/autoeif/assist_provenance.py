"""Top-level provenance label: who produced each item of the selected result.

(Not to be confused with :mod:`autoeif.provenance`, which tags the dependency
of expression nodes on the law ``P``.)

Every execution envelope carries three additive fields::

    {"assisted": false,
     "provenance": {"problem": "user|translation|rewrite",
                    "candidate": "kernel|proposal:candidate|proposal:simplify|user",
                    "proof_body": "kernel|deterministic_retry|proposal|user"},
     "refusal": {"module": ..., "reason_code": ..., "detail": ...} | null}

``candidate`` and ``proof_body`` are read from the stage label of the
*selected* attempt (``deterministic``, ``deterministic_proof_<i>``,
``runtime_<i>_candidate_ir``, ``runtime_<i>_proof_body``, ``user_candidate``,
``user_proof``; native requests: ``runtime_proof_<i>``; Simplify's
``simplify_<i>``, which labels only the reported shorter form). ``assisted`` is true
exactly when some item of the selected result was produced by a proposal (a
translated or rewritten problem counts). AutoEIF's own deterministic pipeline
(producer ``"kernel"``), its fixed deterministic proof retries and the user's
own submissions are not assistance.
``refusal`` is :mod:`autoeif.refusal`'s record of the selected result.

Labels only: nothing here selects, accepts or changes an exit code. A result
that depends on a proposal is selected only under the same certification
contract as an unassisted result (``execution._certified``).

:func:`label_report` adds the block to a ``derive-report`` ``report.json`` and
to the head of ``report.md`` **only when assisted**; an unassisted report is
returned byte-identical.
"""
from __future__ import annotations

import json
import re
from typing import Any, Mapping

PROBLEM_PRODUCERS = ("user", "translation", "rewrite")
#: Producers that are not assistance: AutoEIF itself (``"kernel"``), its fixed proof
#: retries, and the user's own typed problem or submission.
_UNASSISTED = frozenset({"user", "kernel", "deterministic_retry"})
_FIXED_STAGES = {
    "deterministic": ("kernel", "kernel"),
    "user_candidate": ("user", "kernel"),
    "user_proof": ("kernel", "user"),
    # `--target-derivative-proof`: the default certificate is AutoEIF's; the proof of
    # the target-derivative theorem is a proposal accepted only by the Lean kernel.
    "target_derivative_proof": ("kernel", "proposal"),
}
_STAGE_PATTERNS = (
    (re.compile(r"deterministic_proof_[0-9]+"), ("kernel", "deterministic_retry")),
    (re.compile(r"runtime_[0-9]+_candidate_ir"), ("proposal:candidate", "kernel")),
    (re.compile(r"runtime_[0-9]+_proof_body"), ("kernel", "proposal")),
    (re.compile(r"runtime_proof_[0-9]+"), ("kernel", "proposal")),
    # Simplify: a shorter form of AutoEIF's certified candidate. Never the
    # selected stage; it labels ``simplified.shorter_form`` only.
    (re.compile(r"simplify_[0-9]+"), ("proposal:simplify", "kernel")),
)
BLOCK_KEYS = ("assisted", "provenance", "refusal")


def producers(stage: str, *, problem: str = "user") -> dict[str, str]:
    """The ``provenance`` record of a selected attempt's stage label."""
    if problem not in PROBLEM_PRODUCERS:
        raise ValueError(f"unknown problem producer {problem!r}")
    pair = _FIXED_STAGES.get(stage)
    if pair is None:
        pair = next((value for pattern, value in _STAGE_PATTERNS if pattern.fullmatch(stage)), None)
    if pair is None:
        raise ValueError(f"no provenance for stage label {stage!r}")
    return {"problem": problem, "candidate": pair[0], "proof_body": pair[1]}


def is_assisted(provenance: Mapping[str, str]) -> bool:
    """True when some item was produced by a proposal."""
    return any(value not in _UNASSISTED for value in provenance.values())


def block(stage: str, refusal: Mapping[str, Any] | None, *, problem: str = "user") -> dict[str, Any]:
    """``{"assisted", "provenance", "refusal"}`` for a selected stage."""
    record = producers(stage, problem=problem)
    return {"assisted": is_assisted(record), "provenance": record,
            "refusal": dict(refusal) if refusal is not None else None}


def block_of(envelope: Mapping[str, Any]) -> dict[str, Any]:
    """The block of an execution envelope (``ExecutionResult.to_dict()`` or an
    ``execute_request`` envelope); raises ``KeyError`` if a key is missing."""
    return {key: envelope[key] for key in BLOCK_KEYS}


def markdown_lines(label: Mapping[str, Any]) -> list[str]:
    """The ``report.md`` lines for an assisted result (empty when unassisted)."""
    if not label.get("assisted"):
        return []
    record = label["provenance"]
    lines = ["**Assisted result** (`assisted: true`). Producers: problem "
             f"`{record['problem']}`, candidate `{record['candidate']}`, proof body "
             f"`{record['proof_body']}`. A proposal's contribution is accepted only with a "
             "Lean certificate. Count this result separately from unassisted results.", ""]
    refusal = label.get("refusal")
    if refusal:
        lines += [f"Refusal: module `{refusal['module']}`, reason `{refusal['reason_code']}`.", ""]
    return lines


def label_report(markdown: str, report_json: str, label: Mapping[str, Any]) -> tuple[str, str]:
    """``(report.md, report.json)`` with the block added when assisted.

    ``label`` is a block (:func:`block_of` of the execution envelope). The JSON
    text is re-serialised exactly as ``report.to_json`` writes it
    (``indent=2``, ``sort_keys=True``); the markdown lines go right after the
    report title. Unassisted: both strings are returned unchanged.
    """
    if not label.get("assisted"):
        return markdown, report_json
    payload = json.loads(report_json)
    payload.update({key: label[key] for key in BLOCK_KEYS})
    lines = "\n".join(markdown_lines(label)) + "\n"
    head, sep, rest = markdown.partition("\n\n")
    labelled = head + sep + lines + rest if sep else markdown + "\n\n" + lines
    return labelled, json.dumps(payload, indent=2, sort_keys=True)
