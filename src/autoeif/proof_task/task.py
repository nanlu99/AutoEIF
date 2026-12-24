"""Build, write, read and check a target-derivative proof task.

``build_task(spec)`` produces the frozen statement from the typed spec and the
AutoEIF's own default certificate; ``write_task`` emits the task directory;
``check_proof`` decides whether a proposed ``Proof.lean`` is accepted.

The acceptance rule is the project's: no bespoke check of what the proposer
wrote. The proof is accepted if and only if

0. the task it is checked against is the one REGENERATED from the user's spec
   (the report path does this in ``apply.py``; ``proof-task check --spec`` does it
   here): the task directory is never trusted, it must equal the regenerated task
   (statement bytes, task hash, every ``task.json`` field). Without a spec the call
   is a dry lint that can never return ACCEPTED or a scope;
1. the file is the frozen statement with only the proof region replaced (byte
   comparison of everything outside the region -- this is what fixes WHICH
   theorem is proved), and
2. the repository's own runner (:func:`autoeif.formal.runner.check_artifact`),
   the one every ordinary certificate goes through, accepts it: a lexical scan,
   the pinned preludes compared with a reference rebuilt from the repository, one
   compile under the pinned toolchain, a replay of EVERY declaration through the
   kernel in an environment the file never touched, the joined theorem's declared
   type re-elaborated OUTSIDE the file, and every axiom of every declaration
   within ``propext``, ``Classical.choice``, ``Quot.sound``; both the candidate
   and the derivative/statement bindings must hold, and
3. the run was contained (OS sandbox): the proof file is Lean source and can
   execute code at check time, so an uncontained run is never accepted.

What the text scans do NOT do: they are early refusals, not the defence. The
runner's scan and ``region_violation`` refuse the spellings they list
(``sorry``, ``axiom``, ``elab``, ``macro``, ``run_meta``, ``run_tac``, ``notation3``,
``simproc``, ``local instance``, ``export`` ...) but Lean has more ways to run
code (``open ... in``, ``universe``/``variable``, ``alias``, ``irreducible_def``,
``unseal``, ``native_decide``, a closed-and-reopened namespace, ...) and the scan
does not block them. None of them yields a false acceptance, because acceptance
rests on item 2 and not on the scan; they can only make the file fail.
"""
from __future__ import annotations

import json
import re
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ..formal.bounded_path_contract import REQUIRED_STATLEAN_MODULES
from ..formal.config import DEFAULT_CONFIG, LeanConfig
from ..spec import ProblemSpec
from . import brief as _brief
from .model import SCOPE_NONPARAMETRIC, FrozenStatement, TaskRefusal, sha256
from .statements import DefaultCertificate, classify, generate

SCHEMA = "autoeif_target_derivative_proof_task_v1"
RESULT_SCHEMA = "autoeif_target_derivative_proof_check_v1"
ALLOWED_AXIOMS = ("propext", "Classical.choice", "Quot.sound")
#: A proposed file larger than this is refused unread: a proof file of these
#: statements (statement included) is about 1 MB at most, and the cap keeps a
#: hostile file from exhausting the host.
MAX_PROOF_BYTES = 16 * 1024 * 1024

#: Files of the task directory.
STATEMENT = "Statement.lean"
STATEMENT_SHA = "statement.sha256"
TASK_JSON = "task.json"
BRIEF = "PROVER_BRIEF.md"


@dataclass
class Task:
    frozen: FrozenStatement
    spec_record: Dict[str, Any]
    default_sha256: str
    #: The default artifact's own binding equations (candidate, derivative, ...).
    default_bindings: Tuple[str, ...]
    prelude_pins: List[dict]
    lean_toolchain: str
    statlean_rev: str

    # -- identity ---------------------------------------------------------
    @property
    def statement_sha256(self) -> str:
        return sha256(self.frozen.data)

    @property
    def task_sha256(self) -> str:
        """Binds the statement, the spec and the declared type: a proof for another task never matches."""
        return sha256(json.dumps(
            {"statement": self.statement_sha256, "spec": self.spec_record,
             "joined": self.frozen.joined_theorem, "expected_type": self.frozen.expected_type},
            sort_keys=True, ensure_ascii=False, separators=(",", ":")))

    def _statement_names(self) -> List[str]:
        """Generated names the declared type and the bindings may name, as the runner wants them.

        The runner reads a bare name as living in the joined theorem's namespace. For the
        three kinds whose joined theorem is ``AutoEIF.Generated.<...>`` that is right. For
        the factorized kind the joined theorem is ``AutoEIF.Final.joined_certificate`` while
        the names (the default certificate's ``candidate``, ``hRepr``, ``tangent``, ... and the
        frozen ``InModel``, ``Joined_Statement``, ...) live in ``AutoEIF.Generated``, so they
        are given fully qualified (``_root_.``)."""
        from ..formal.prelude_pin import binding_heads

        names = list(self.frozen.statement_names)
        if self.frozen.joined_theorem.rsplit(".", 1)[0] == "AutoEIF.Generated":
            return names
        heads = list(binding_heads(self.default_bindings)) + ["hRepr_memLp"] + names
        out: List[str] = []
        for h in heads:
            q = f"_root_.AutoEIF.Generated.{h}"
            if q not in out:
                out.append(q)
        return out

    def to_dict(self) -> Dict[str, Any]:
        f = self.frozen
        return {
            "schema": SCHEMA,
            "task_sha256": self.task_sha256,
            "kind": f.kind,
            "statement_pinned": f.statement_pinned,
            "notes": list(f.notes),
            "spec": self.spec_record,
            "default_certificate_sha256": self.default_sha256,
            "statement_file": STATEMENT,
            "statement_sha256": self.statement_sha256,
            "prefix_sha256": sha256(f.prefix),
            "suffix_sha256": sha256(f.suffix),
            "region_start_byte": f.region_start,
            "region_end_byte": f.region_end,
            "region_stub": f.region.decode("utf-8"),
            "region_rule": f.region_rule,
            "prover_theorems": list(f.prover_theorems),
            "joined_theorem": f.joined_theorem,
            "expected_type": f.expected_type,
            "statement_names": self._statement_names(),
            "bindings": list(self.default_bindings) + list(f.bindings),
            "witness_in_source": _witness_in_source(f),
            "bridged": f.scope_value == SCOPE_NONPARAMETRIC,
            "required_modules": (list(REQUIRED_STATLEAN_MODULES) if f.scope_value == SCOPE_NONPARAMETRIC
                                 else []),
            "prelude_pins": self.prelude_pins,
            "allowed_axioms": list(ALLOWED_AXIOMS),
            "scope": {"functional_derivative_lean": f.scope_value,
                      "path_class": ("bounded-score AFFINE paths dP_t = (1 + t g) dP "
                                     + ("inside the declared known-mechanism model"
                                        if f.scope_value.endswith("_IN_MODEL") else
                                        "(the model is nonparametric)"))},
            "statement_in_words": f.statement_in_words,
            "hypotheses": list(f.hypotheses),
            "caveats": list(f.caveats),
            "reusable_lemmas": [{"file": a, "what": b} for a, b in f.reusable],
            "lean_toolchain": self.lean_toolchain,
            "statlean_rev": self.statlean_rev,
            "check": "autoeif proof-task check --spec <spec.json> --task <dir> --proof Proof.lean",
        }


def _witness_in_source(f: FrozenStatement) -> bool:
    """Whether the frozen text already declares ``<joined>_binds_declared_statement``."""
    return (f"theorem {f.joined_theorem}_binds_declared_statement" in f.text)


# ---------------------------------------------------------------------------
# building
# ---------------------------------------------------------------------------
def _no_lean_config() -> LeanConfig:
    """A config under which the runner reports UNAVAILABLE at once (nothing is compiled).

    Used to obtain the default artifact from the pipeline without paying for its
    Lean check: the task needs the artifact's text, bindings and pins, not a verdict.
    """
    return LeanConfig(lean_bin=Path("/nonexistent/autoeif-no-lean/bin"))


def default_artifact(spec: ProblemSpec, *, lean_config: Optional[LeanConfig] = None):
    """AutoEIF's own default artifact for ``spec`` (a ``GeneratedArtifact``).

    Taken from the ordinary pipeline, so it is exactly what a default run
    certifies. ``lean_config`` defaults to a configuration that compiles nothing.
    """
    from .. import pipeline
    from ..formal.requirement import lean_requirement_waived

    if lean_config is None:
        # Nothing is compiled under the no-Lean configuration, so the Lean
        # requirement of a normal run does not apply to this artifact-only run.
        with lean_requirement_waived():
            out = pipeline.run(spec, artifact_dir=tempfile.gettempdir(), prepare_proof_task=True,
                               lean_config=_no_lean_config())
    else:
        out = pipeline.run(spec, artifact_dir=tempfile.gettempdir(), prepare_proof_task=True,
                           lean_config=lean_config)
    art = pipeline._private_get(out, "generated_artifact")
    if art is None:
        why = (getattr(out, "route_unsupported_reason", "") or getattr(out, "error", "")
               or f"verdict {getattr(out, 'verdict', '?')}")
        raise TaskRefusal("the default pipeline produced no certificate for this spec, so there is no "
                          f"default certificate to extend: {why}")
    return art


def build_task(spec: ProblemSpec, *, artifact=None, lean_config: Optional[LeanConfig] = None) -> Task:
    """The frozen task for ``spec``; raises :class:`TaskRefusal` when no template covers it."""
    from ..bundle import spec_record
    from ..formal import prelude_pin as pp
    from ..formal.runner import type_witness

    classify(spec)                      # refuses uncovered kinds before any work
    art = artifact if artifact is not None else default_artifact(spec, lean_config=lean_config)
    default_text = art.source + type_witness(art.theorem_name, art.expected_type)
    cfg = lean_config or DEFAULT_CONFIG
    # The pins of everything the statement inlines: the default certificate's own
    # (rebuilt from its recorded pins, so the same blocks are pinned in the new file)
    # plus those the generator pastes.
    with pp.recording() as rec:
        for pin in art.prelude_pins:
            if pin.source == pp.GENERATED:
                rec.explicit.append(pp._Ref(pin.source, pin.transform, pin.file_sha256, pin.text))
                continue
            block = art.source.encode("utf-8")[pin.offset:pin.offset + pin.length].decode("utf-8")
            rec.explicit.append(pp._Ref(pin.source, pin.transform, pin.file_sha256, block))
        frozen = generate(spec, DefaultCertificate(default_text, art.route, art.candidate_sha))
    pins = pp.pin_source(frozen.text, rec, imports_and_opens_only=True)
    return Task(frozen=frozen, spec_record=spec_record(spec), default_sha256=sha256(default_text),
                default_bindings=tuple(b for b in art.candidate_binding if b),
                prelude_pins=[p.to_dict() for p in pins],
                lean_toolchain=cfg.toolchain, statlean_rev=cfg.statlean_rev)


def write_task(task: Task, out_dir: Path | str) -> Path:
    """Write ``Statement.lean``, ``statement.sha256``, ``PROVER_BRIEF.md`` and ``task.json``."""
    d = Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    f = task.frozen
    (d / STATEMENT).write_bytes(f.data)
    (d / STATEMENT_SHA).write_text(
        f"{sha256(f.prefix)}  prefix\n{sha256(f.suffix)}  suffix\n{sha256(f.data)}  {STATEMENT}\n",
        encoding="utf-8")
    meta = task.to_dict()
    (d / TASK_JSON).write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (d / BRIEF).write_text(_brief.render(meta), encoding="utf-8")
    return d


@dataclass
class LoadedTask:
    dir: Path
    meta: Dict[str, Any]
    statement: bytes

    @property
    def prefix(self) -> bytes:
        return self.statement[: self.meta["region_start_byte"]]

    @property
    def suffix(self) -> bytes:
        return self.statement[self.meta["region_end_byte"]:]


class TaskError(ValueError):
    """The task directory itself is damaged or tampered with (not a verdict on a proof)."""


def load_task(task_dir: Path | str) -> LoadedTask:
    d = Path(task_dir)
    try:
        meta = json.loads((d / TASK_JSON).read_text(encoding="utf-8"))
        data = (d / STATEMENT).read_bytes()
        shas = {ln.split()[1]: ln.split()[0]
                for ln in (d / STATEMENT_SHA).read_text(encoding="utf-8").splitlines() if ln.strip()}
    except (OSError, ValueError, IndexError) as exc:
        raise TaskError(f"{d} is not a proof-task directory ({type(exc).__name__}: {exc})") from exc
    if meta.get("schema") != SCHEMA:
        raise TaskError(f"unknown task schema {meta.get('schema')!r}")
    a, b = meta["region_start_byte"], meta["region_end_byte"]
    if (sha256(data) != meta["statement_sha256"] or sha256(data) != shas.get(STATEMENT)
            or sha256(data[:a]) != meta["prefix_sha256"] or sha256(data[:a]) != shas.get("prefix")
            or sha256(data[b:]) != meta["suffix_sha256"] or sha256(data[b:]) != shas.get("suffix")):
        raise TaskError("the task directory is inconsistent: Statement.lean does not match "
                        "statement.sha256 / task.json (it was edited after emission)")
    return LoadedTask(d, meta, data)


# ---------------------------------------------------------------------------
# checking
# ---------------------------------------------------------------------------
@dataclass
class CheckResult:
    accepted: bool
    #: ``NOT_ACCEPTED`` reasons are single plain sentences ("sorry ...", "statement differs ...").
    reason: str
    stage: str                       # where it stopped: lint | task | text | runner | accepted
    task_sha256: str
    kind: str
    proof_sha256: str = ""
    certificate_sha256: str = ""
    scope_value: str = ""
    lean_status: str = ""
    axioms: List[str] = field(default_factory=list)
    type_checked: bool = False
    candidate_bound: bool = False
    derivative_bound: bool = False
    stages: List[Dict[str, str]] = field(default_factory=list)
    lean: Any = None                 # the runner's LeanResult, when it ran
    #: The task the proof was checked against was REGENERATED from the user's spec (or handed over
    #: in memory by the report path), never read from the task directory alone.
    bound_to_spec: bool = False
    #: The Lean run happened inside the OS sandbox (``containment.py``) and by which mechanism.
    contained: bool = False
    containment: str = ""
    #: Nothing was decided: the toolchain is missing, a budget expired, or no sandbox exists.
    unavailable: bool = False
    #: A dry lint of the task directory without a spec: never a verdict, never a scope.
    lint: bool = False
    lint_ok: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {"schema": RESULT_SCHEMA, "accepted": self.accepted, "reason": self.reason,
                "stage": self.stage, "task_sha256": self.task_sha256, "kind": self.kind,
                "proof_sha256": self.proof_sha256, "certificate_sha256": self.certificate_sha256,
                "scope": self.scope_value if self.accepted else "NONE",
                "proof_body": "proposal", "lean_status": self.lean_status, "axioms": self.axioms,
                "type_checked": self.type_checked, "candidate_bound": self.candidate_bound,
                "derivative_bound": self.derivative_bound, "bound_to_spec": self.bound_to_spec,
                "contained": self.contained, "containment": self.containment,
                "unavailable": self.unavailable, "lint": self.lint, "lint_ok": self.lint_ok,
                "stages": self.stages}


def text_gate(task: LoadedTask, proof: bytes) -> Optional[str]:
    """``None`` if ``proof`` is the frozen statement with only the proof region replaced."""
    pre, suf = task.prefix, task.suffix
    if len(proof) > MAX_PROOF_BYTES:
        return f"the proof file is larger than {MAX_PROOF_BYTES} bytes"
    if not proof.startswith(pre):
        k = next((i for i, (x, y) in enumerate(zip(pre, proof)) if x != y), min(len(pre), len(proof)))
        line = pre[:k].count(b"\n") + 1
        return ("the text BEFORE the proof region differs from the frozen statement (first difference at "
                f"line {line}): the theorem, a definition or a hypothesis was changed, or this proof is for "
                "another task")
    if len(proof) < len(pre) + len(suf) or not proof.endswith(suf):
        return ("the text AFTER the proof region differs from the frozen statement (the joined theorem, "
                "the type witness or the axiom prints were changed or removed)")
    region = proof[len(pre): len(proof) - len(suf)]
    if not region.strip():
        return "the proof region is empty"
    try:
        region.decode("utf-8")
    except UnicodeDecodeError:
        return "the proof region is not UTF-8 text"
    return None


#: Meta-programming spellings a proof region has no use for. The runner's scan already refuses
#: ``elab``, ``macro``, ``syntax``, ``notation``, ``run_cmd``, ``#eval`` ...; these are the same
#: capabilities under other names (``run_meta`` and
#: ``run_tac`` run to completion if not refused). This scan is a CHEAP EARLY REFUSAL, not the defence: acceptance
#: rests on the kernel replay of every declaration, the axiom allow-list and the type comparison in
#: an environment the file cannot reach (see the module docstring).
_REGION_FORBIDDEN = (
    (re.compile(r"(?<![A-Za-z0-9_'.])(?:run_meta|run_elab|run_tac|by_elab|notation3|binder_predicate|"
                r"simproc|dsimproc|simproc_decl|builtin_simproc|builtin_dsimproc|eval%)(?![A-Za-z0-9_'])"),
     "uses a meta-programming construct ({0!r})"),
    (re.compile(r"(?<![A-Za-z0-9_'.])local\s+instance(?![A-Za-z0-9_'])"), "declares a `local instance`"),
    (re.compile(r"(?<![A-Za-z0-9_'.])export(?![A-Za-z0-9_'])"), "uses `export`"),
)


def region_violation(region: str) -> Optional[str]:
    """First meta construct of the (comment- and string-stripped) proof region, or ``None``."""
    from ..formal.runner import strip_comments_and_literals

    text = strip_comments_and_literals(region)
    for rx, why in _REGION_FORBIDDEN:
        m = rx.search(text)
        if m:
            return "the proof region " + why.format(m.group(0))
    return None


def task_mismatch(task: Task, loaded: LoadedTask) -> Optional[str]:
    """Why the task directory is not the task regenerated from the spec, or ``None``.

    Compares the statement bytes, the task hash and EVERY field of ``task.json`` (declared type,
    bindings, pins, scope, region offsets, module list, toolchain ...)."""
    if loaded.statement != task.frozen.data:
        return ("Statement.lean in the task directory differs from the statement regenerated from the "
                "spec (a hypothesis, the theorem or a definition was changed, or the directory is for "
                "another spec)")
    want = json.loads(json.dumps(task.to_dict(), ensure_ascii=False))
    if loaded.meta.get("task_sha256") != want["task_sha256"]:
        return "the task hash in task.json differs from the one regenerated from the spec"
    for k in sorted(set(want) | set(loaded.meta)):
        if want.get(k) != loaded.meta.get(k):
            return (f"task.json field {k!r} differs from the value regenerated from the spec "
                    "(the declared type, bindings, pins or scope were changed)")
    return None


def _read_proof(proof_path: Path | str) -> Tuple[Optional[bytes], str]:
    try:
        return Path(proof_path).read_bytes(), ""
    except OSError as exc:
        return None, f"cannot read the proof file: {exc}"


def lint_proof(task_dir: Path | str, proof_path: Path | str) -> CheckResult:
    """Dry lint WITHOUT the spec: never ``accepted``, never a scope, no Lean.

    The directory is not trusted (it can be edited together with its hashes), so nothing here can
    say a proof is accepted. It reports whether the file is the directory's statement with only the
    region replaced and passes the cheap lexical refusals."""
    from ..formal.runner import _scan_source, _without_resource_options

    task = load_task(task_dir)
    meta = task.meta
    base = dict(task_sha256=meta["task_sha256"], kind=meta["kind"], lint=True)
    proof, err = _read_proof(proof_path)
    if proof is None:
        return CheckResult(False, err, "lint", stages=[{"step": "read", "result": "FAIL"}], **base)
    base["proof_sha256"] = sha256(proof)
    bad = text_gate(task, proof)
    stages = [{"step": "outside-region byte identity (against the DIRECTORY, which is not trusted)",
               "result": "FAIL" if bad else "PASS", "detail": bad or ""}]
    if not bad:
        region = proof[len(task.prefix): len(proof) - len(task.suffix)].decode("utf-8")
        bad = region_violation(region) or _scan_source(_without_resource_options(proof.decode("utf-8")))
        stages.append({"step": "lexical refusals", "result": "FAIL" if bad else "PASS", "detail": bad or ""})
    if bad:
        return CheckResult(False, f"lint failed: {bad}", "lint", stages=stages, **base)
    return CheckResult(False, "lint only: no spec was given, so nothing was decided (no Lean run, no "
                              "scope); pass --spec to check the proof against the task regenerated from it",
                       "lint", stages=stages, lint_ok=True, **base)


def check_proof(task_dir: Path | str, proof_path: Path | str, *, spec: Optional[ProblemSpec] = None,
                task: Optional[Task] = None, lean_config: Optional[LeanConfig] = None,
                timeout: int = 3600, work_dir: Optional[Path | str] = None) -> CheckResult:
    """Decide whether ``proof_path`` proves the task of ``spec``. Never raises on a bad proof.

    The task directory is NOT trusted. The trusted task is regenerated in memory from ``spec`` (or
    handed over as ``task`` by the report path, which has just generated it from the same spec); the
    directory must equal it (statement bytes, task hash, every ``task.json`` field), and everything
    below is taken from the regenerated task, not from the directory. Without ``spec`` or ``task``
    the call is a lint (:func:`lint_proof`) and can never return ``accepted``.
    """
    from ..formal.runner import check_artifact

    if task is None and spec is None:
        return lint_proof(task_dir, proof_path)
    loaded = load_task(task_dir)
    if task is None:
        assert spec is not None          # a lint was returned above when both are None
        try:
            task = build_task(spec)
        except TaskRefusal as exc:
            return CheckResult(False, f"this spec is not covered by a statement template: {exc}",
                               "task", loaded.meta.get("task_sha256", ""), loaded.meta.get("kind", ""),
                               stages=[{"step": "regenerate the task from the spec", "result": "FAIL"}])
    why = task_mismatch(task, loaded)
    if why:
        return CheckResult(False, why, "task", task.task_sha256, task.frozen.kind,
                           stages=[{"step": "task directory equals the task regenerated from the spec",
                                    "result": "FAIL", "detail": why}])
    # From here on only the regenerated (trusted) task is read.
    meta = json.loads(json.dumps(task.to_dict(), ensure_ascii=False))
    trusted = LoadedTask(Path(task_dir), meta, task.frozen.data)
    stages: List[Dict[str, str]] = [
        {"step": "task directory equals the task regenerated from the spec", "result": "PASS",
         "detail": f"task {task.task_sha256[:16]}"}]
    proof, err = _read_proof(proof_path)
    if proof is None:
        return CheckResult(False, err, "text", meta["task_sha256"], meta["kind"], bound_to_spec=True,
                           stages=stages + [{"step": "read", "result": "FAIL"}])
    base = dict(task_sha256=meta["task_sha256"], kind=meta["kind"], proof_sha256=sha256(proof),
                bound_to_spec=True)
    bad = text_gate(trusted, proof)
    if bad:
        stages.append({"step": "outside-region byte identity", "result": "FAIL", "detail": bad})
        return CheckResult(False, bad, "text", stages=stages, **base)
    stages.append({"step": "outside-region byte identity", "result": "PASS",
                   "detail": "everything outside the proof region equals the frozen statement"})
    try:
        source = proof.decode("utf-8")
    except UnicodeDecodeError:
        return CheckResult(False, "the proof file is not UTF-8 text", "text", stages=stages, **base)
    bad = region_violation(source[len(trusted.prefix.decode("utf-8")):
                                  len(source) - len(trusted.suffix.decode("utf-8"))])
    if bad:
        stages.append({"step": "meta-construct refusals in the proof region", "result": "FAIL", "detail": bad})
        return CheckResult(False, bad, "text", stages=stages, **base)

    work = Path(work_dir) if work_dir else Path(tempfile.mkdtemp(prefix="autoeif-proof-task-"))
    work.mkdir(parents=True, exist_ok=True)
    # A certificate left by an earlier check must not sit beside this verdict.
    (work / "ProofTaskCertificate.lean").unlink(missing_ok=True)
    res = check_artifact(
        source, meta["joined_theorem"], work / "ProofTaskCertificate.lean",
        config=lean_config or DEFAULT_CONFIG, timeout=timeout,
        expected_type=meta["expected_type"], candidate_binding=tuple(meta["bindings"]),
        prelude_pins=meta["prelude_pins"], statement_names=tuple(meta["statement_names"]),
        required_modules=tuple(meta.get("required_modules", ())),
        witness_in_source=meta["witness_in_source"], allow_resource_options=True,
        statement_context=(trusted.prefix + trusted.suffix).decode("utf-8"))
    contained = bool(getattr(res, "contained", False))
    stages.append({"step": "runner audit (restricted language, pinned preludes, one compile, kernel "
                           "replay, declared type re-elaborated outside the file, axiom allow-list)",
                   "result": "PASS" if res.status == "VERIFIED" else "FAIL",
                   "detail": res.status + (f": {res.reason}" if res.reason else "")})
    stages.append({"step": "containment (the proof file executes code at check time)",
                   "result": "PASS" if contained else "FAIL",
                   "detail": str(getattr(res, "containment", ""))})
    ok = (res.status == "VERIFIED" and res.type_checked and set(res.axioms) <= set(ALLOWED_AXIOMS)
          and res.candidate_bound and res.derivative_bound and contained)
    if ok:
        reason = ""
    elif res.status != "VERIFIED":
        reason = res.reason or f"the runner returned status {res.status}"
    elif not contained:
        reason = ("the run was not contained: no OS sandbox was in force (the proof file executes code at "
                  "check time), so it is not accepted")
    else:
        reason = ("the runner accepted the file but did not bind the candidate, the derivative, the "
                  "declared type or the axioms")
    return CheckResult(
        ok, reason or "accepted", "accepted" if ok else "runner", stages=stages, lean=res,
        certificate_sha256=res.certificate_sha, scope_value=meta["scope"]["functional_derivative_lean"],
        lean_status=res.status, axioms=list(res.axioms), type_checked=res.type_checked,
        candidate_bound=res.candidate_bound, derivative_bound=res.derivative_bound,
        contained=contained, containment=str(getattr(res, "containment", "")),
        unavailable=(res.status == "UNAVAILABLE") or (res.status == "VERIFIED" and not contained), **base)
