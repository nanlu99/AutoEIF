"""Stage 5 of ``lean-assist``: the system accepts or rejects a proof. No model takes part.

A proof file is accepted only if ALL of these hold:

1. everything outside the lemma block and the proof region is byte-identical to the confirmed statement file, the
   proof region is non-empty, the added text passes the construct scan, and the headline statement is therefore
   untouched;
2. the runner's audit (``autoeif.formal.runner.check_artifact``, the one the certificates face): restricted language,
   containment, one compile, kernel replay of every declaration, the axiom allow-list, no ``sorryAx``;
3. a fresh compile in a clean directory: exit 0, no error, no ``sorry``, the printed axioms of the headline within the
   allow-list, and the headline's type, printed with every name and instance fully elaborated, equal to the type
   printed for the confirmed statement (so a definition or an instance added to the lemma block cannot change what
   the headline means).

Acceptance means the Lean kernel checked a proof of THIS statement. It does not say the statement is faithful.
"""
from __future__ import annotations

import hashlib
import re
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from ..formal.config import DEFAULT_CONFIG, LeanConfig
from ..formal.runner import strip_comments
from . import lean_io
from .lean_io import ALLOWED_AXIOMS, LeanRun
from .statement import (
    dump_suffix,
    forbidden_hits,
    headline_dump,
    outside_regions,
    qualified_headline,
    region_texts,
    with_audit,
)

CompileFn = Callable[[str, Path, str], LeanRun]


@dataclass
class AcceptanceResult:
    accepted: bool
    reason: str = ""
    stages: List[Dict[str, str]] = field(default_factory=list)
    axioms: List[str] = field(default_factory=list)
    proof_sha256: str = ""
    runner_status: str = ""
    contained: bool = False
    containment: str = "none"
    unavailable: bool = False
    verification_output: str = ""
    headline_dump: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {"accepted": self.accepted, "reason": self.reason, "stages": self.stages, "axioms": self.axioms,
                "proof_sha256": self.proof_sha256, "runner_status": self.runner_status,
                "contained": self.contained, "containment": self.containment, "unavailable": self.unavailable}


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def text_gate(statement: str, proof_text: str) -> Optional[str]:
    """``None`` if ``proof_text`` is ``statement`` with only the two regions replaced, else why not."""
    want, have = outside_regions(statement), outside_regions(proof_text)
    if want is None:
        return "the confirmed statement has no (or a repeated) region marker"
    if have is None:
        return "a region marker of the statement is missing or repeated in the proof file"
    names = ("the text before the lemma block", "the text between the lemma block and the proof region",
             "the text after the proof region")
    for k, (w, h) in enumerate(zip(want, have)):
        if k == 2:
            w, h = w.rstrip(), h.rstrip()
        if w != h:
            line = next((i for i, (a, b) in enumerate(zip(w, h)) if a != b), min(len(w), len(h)))
            return (f"{names[k]} differs from the confirmed statement (first difference at character {line}): "
                    "the headline, a definition or a hypothesis was changed")
    regions = region_texts(proof_text)
    prf = regions["proof"].strip()
    if not prf or prf == "sorry":
        return "the proof region is empty"
    hits = forbidden_hits(regions["lemmas"] + "\n" + regions["proof"], scope_commands=True)
    if hits:
        return "forbidden constructs in the added text: " + ", ".join(hits)
    lemma_lines = [ln for ln in strip_comments(regions["lemmas"]).split("\n") if ln.strip()]
    if lemma_lines and re.search(r"\bin\s*$", lemma_lines[-1]):
        return ("the lemma block ends with a prefix command (`... in`) that would apply to the headline theorem that "
                "follows it")
    return None


def accept(statement: str, proof_text: str, workdir: Path | str, *, reference_dump: str,
           config: LeanConfig = DEFAULT_CONFIG, timeout: int = 3600,
           compile_fn: Optional[CompileFn] = None, check: Optional[Callable[..., Any]] = None) -> AcceptanceResult:
    """Decide whether ``proof_text`` proves ``statement``. Never raises on a bad proof."""
    work = Path(workdir)
    work.mkdir(parents=True, exist_ok=True)
    source = with_audit(proof_text, statement)
    res = AcceptanceResult(False, proof_sha256=sha256_text(source))
    stages = res.stages

    def stage(step: str, ok: bool, detail: str = "") -> None:
        stages.append({"step": step, "result": "PASS" if ok else "FAIL", "detail": detail})

    bad = text_gate(statement, proof_text)
    stage("outside the regions the file is byte-identical to the confirmed statement; the added text passes the "
          "construct scan", bad is None, bad or "")
    if bad:
        res.reason = bad
        return res
    theorem = qualified_headline(statement)
    if check is None:
        from ..formal.runner import check_artifact

        check = check_artifact
    runner = check(source, theorem, work / "Certificate.lean", config=config, timeout=timeout,
                   allow_resource_options=True)
    res.runner_status = runner.status
    res.contained, res.containment = bool(runner.contained), str(runner.containment)
    res.axioms = list(runner.axioms)
    res.verification_output = (runner.stdout or "") + (runner.stderr or "")
    ok_runner = runner.status == "VERIFIED" and set(runner.axioms) <= ALLOWED_AXIOMS and bool(runner.contained)
    stage("runner audit: restricted language, containment, compile, kernel replay, axiom allow-list, no sorryAx",
          ok_runner, runner.status + (f": {runner.reason}" if runner.reason else "")
          + ("" if runner.contained or runner.status != "VERIFIED" else "; the run was not contained"))
    if not ok_runner:
        res.unavailable = runner.status == "UNAVAILABLE" or (runner.status == "VERIFIED" and not runner.contained)
        if runner.status != "VERIFIED":
            res.reason = runner.reason or f"the runner returned {runner.status}"
        elif not set(runner.axioms) <= ALLOWED_AXIOMS:
            res.reason = ("the runner returned VERIFIED with axioms outside the allow-list: "
                          f"{sorted(set(runner.axioms) - ALLOWED_AXIOMS)}")
        else:
            res.reason = "the run was not contained: no OS sandbox was in force, so the proof is not accepted"
        return res
    compile_fn = compile_fn or (lambda src, d, name: lean_io.compile_lean(src, d, config=config, timeout=timeout, name=name))
    fresh = Path(tempfile.mkdtemp(prefix="fresh-", dir=work))
    run = compile_fn(source + dump_suffix(statement), fresh, "Fresh.lean")
    why = _fresh_problem(run, theorem, reference_dump, statement)
    res.headline_dump = headline_dump(run.output, statement) if run.ran else ""
    stage("fresh compile in a clean directory: exit 0, no error, no sorry, axioms of the headline in the allow-list, "
          "headline type identical to the confirmed statement's", why is None, why or "")
    if why:
        res.unavailable = not run.ran
        res.reason = why
        return res
    res.accepted, res.reason = True, "accepted"
    return res


def _fresh_problem(run: LeanRun, theorem: str, reference_dump: str, statement: str) -> Optional[str]:
    if not run.ran:
        return run.reason or f"the fresh compile did not run ({run.status})"
    if run.returncode != 0 or lean_io.errors(run.output):
        return "the fresh compile reported errors"
    if lean_io.sorry_warnings(run.output) or "sorryAx" in run.output:
        return "the fresh compile reports a sorry"
    ax = lean_io.axioms_of(run.output, theorem)
    if ax is None:
        return "the fresh compile printed no axioms for the headline"
    extra = sorted(set(ax) - ALLOWED_AXIOMS)
    if extra:
        return f"the headline depends on axioms outside the allow-list: {extra}"
    dump = headline_dump(run.output, statement)
    if not dump or not reference_dump:
        return "the headline type could not be read from the compile output"
    if dump != reference_dump:
        return ("the headline's elaborated type differs from the one of the confirmed statement: something in the "
                "added text changed what the headline means")
    return None
