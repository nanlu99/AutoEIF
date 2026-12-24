"""Public typed system requests, replay, and explicit optional runtime modes."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .runtime_providers import ProviderNotRun, ProviderTransportError


def _proposal_budget(limit: int):
    """An argparse type for ``--max-proposals``: an integer in 0..``limit``."""
    def parse(raw: str) -> int:
        try:
            value = int(raw)
        except ValueError:
            raise argparse.ArgumentTypeError(f"expected an integer in 0..{limit}, got {raw!r}") from None
        if not 0 <= value <= limit:
            raise argparse.ArgumentTypeError(f"expected an integer in 0..{limit}, got {value}")
        return value
    parse.__name__ = "max_proposals"
    return parse


def _read(path: str) -> dict:
    from .execution import _closed_json
    # Saved joint reports can be larger than proposal JSON; family parsers
    # impose their separate request/schema budgets after this bounded read.
    limit = 16_000_000
    with Path(path).open("rb") as handle:
        raw = handle.read(limit + 1)
    if len(raw) > limit:
        raise ValueError("JSON input exceeds the 16 MB input limit")
    return _closed_json(raw.decode("utf-8"), max_bytes=limit)


def _provider(path: str | None, mode: str, api_key_file: str | None = None):
    """The provider of a provider file.

    ``api_key_file`` (``interpret --api-key-file``) replaces the file's own key source
    (``api_key_env`` or ``api_key_file``) for this run; it applies to the two API provider kinds
    (``openai_compatible_api`` and ``anthropic_messages_api``), the kinds that read a key, and is
    read, like the file's, at request time.
    """
    if mode == "deterministic-only":
        if path or api_key_file:
            raise ValueError("deterministic-only does not accept provider configuration")
        return None
    if not path:
        raise ValueError(f"{mode} requires --provider-config")
    from .runtime_providers import (
        ANTHROPIC_PROVIDER,
        API_PROVIDER,
        TRANSLATION_MAX_PROMPT_BYTES,
        ProviderConfig,
        ProviderLedger,
        ProviderPaths,
        RuntimeProvider,
    )
    config = _read(path)
    if set(config) != {"config", "paths", "ledger"}:
        raise ValueError("provider file requires exactly config, paths and ledger")
    if api_key_file:
        if not isinstance(config["config"], dict) or config["config"].get("provider") not in (API_PROVIDER,
                                                                                            ANTHROPIC_PROVIDER):
            raise ValueError(f"--api-key-file applies only to the {API_PROVIDER} and {ANTHROPIC_PROVIDER} providers")
        config["config"] = {**{k: v for k, v in config["config"].items() if k != "api_key_env"},
                            "api_key_file": api_key_file}
    paths = dict(config["paths"])
    for name in ("scratch_root", "native_codex_binary", "auth_file", "bwrap", "local_tokenizer",
                 "callcap_run", "native_claude_binary", "claude_credentials_file"):
        if name in paths and paths[name] is not None:
            paths[name] = Path(paths[name])
    provider_config = ProviderConfig.from_config(config["config"])
    provider_config.validate()
    # A translation request is larger than a proposal request; a file that sets no
    # max_prompt_bytes gets the translation default for it, one that sets it keeps its value.
    explicit = isinstance(config["config"], dict) and "max_prompt_bytes" in config["config"]
    return RuntimeProvider(provider_config, ProviderLedger(Path(config["ledger"])), ProviderPaths(**paths),
                           translation_max_prompt_bytes=None if explicit else TRANSLATION_MAX_PROMPT_BYTES)


def _write(record: dict[str, Any], output: str | None) -> None:
    text = json.dumps(record, indent=2, allow_nan=False) + "\n"
    if output:
        target = Path(output)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text)
    print(text, end="")


def _record_assist(out_dir: str, rows) -> None:
    """Append assist-record rows to ``<out-dir>/assist-records.jsonl`` (local only).

    Reporting only: a failure to write is a warning and never changes the
    printed record or the exit code.
    """
    import sys

    from .assist_records import append, default_path
    try:
        append(default_path(out_dir), rows())
    except (OSError, ValueError, TypeError, KeyError) as exc:
        print(f"warning: assist record not written: {exc}", file=sys.stderr)


def _note_rejections(rows: Any) -> None:
    """One stderr line per provider request refused with HTTP 4xx/5xx (reporting only).

    ``rows`` is an execution record's ``attempts`` or a single attempt-shaped
    record (a rewrite or translation result).
    """
    import sys

    from .failure_taxonomy import provider_rejections, rejection_text

    for item in provider_rejections(rows if isinstance(rows, list) else [rows]):
        print(f"[{item.get('stage') or 'assist'}: {rejection_text(item)} ({item['failure_category']}/"
              f"{item['failure_detail_code']})]", file=sys.stderr)


def _note_simplified(record: dict[str, Any]) -> None:
    """``--simplify``: one stderr line after the JSON; the result stays the headline.

    AutoEIF's candidate stays ``result``; a certified shorter form is named
    second, with its own hash. Nothing here changes the record or the exit code.
    """
    import sys

    simplified = record.get("simplified")
    if not isinstance(simplified, dict):
        return
    kernel = simplified.get("kernel") or {}
    shorter = simplified.get("shorter_form")
    if shorter:
        print(f"[simplify: AutoEIF's candidate {kernel.get('candidate_sha256')} "
              f"({kernel.get('node_count')} nodes) is the result; "
              f"{shorter['label']}: {shorter['candidate_sha256']} ({shorter['node_count']} nodes), "
              f"stage {shorter['result_stage']}]", file=sys.stderr)
    else:
        print(f"[simplify: {simplified.get('status')}"
              + (f" ({simplified['reason_code']})" if simplified.get("reason_code") else "")
              + "; no shorter form reported]", file=sys.stderr)


def _target_derivative_option(args) -> dict[str, Any]:
    """``{"request_target_derivative": True}`` when the target-derivative proof is requested.

    Requested by ``--prove-target-derivative`` and, by default, by a plain
    deterministic run; ``--no-prove-target-derivative`` turns it off.
    """
    asked = getattr(args, "prove_target_derivative", None)
    if asked is not None:  # explicit `--prove-target-derivative` / `--no-prove-target-derivative`
        return {"request_target_derivative": True} if asked else {}
    # The default is ON, wherever the request does not conflict with another option: the plain
    # deterministic run, with no proposal and no user-supplied proof.
    # A --no-formal run attempts no proof, so the default request does not apply to it either.
    if (getattr(args, "mode", "deterministic-only") != "deterministic-only"
            or getattr(args, "candidate_proposal", None) or getattr(args, "proof_proposal", None)
            or getattr(args, "target_derivative_proof", None) or getattr(args, "no_formal", False)):
        return {}
    return {"request_target_derivative": True}


def _note_target_derivative(record: dict[str, Any]) -> None:
    """``--prove-target-derivative``: one stderr line after the JSON.

    Says whether the joined theorem was obtained (and along which path class)
    or the default result is reported. Nothing here changes the record or the
    exit code.
    """
    import sys

    from .target_derivative_request import terminal_line

    request = record.get("target_derivative_request")
    if not isinstance(request, dict):
        result = record.get("result")
        request = result.get("target_derivative_request") if isinstance(result, dict) else None
    if isinstance(request, dict):
        line = terminal_line(request)
        if line:  # "" when the record has nothing to report (e.g. `--no-formal`)
            print(line, file=sys.stderr)


def _proof_loop_options(args, provider):
    """``LoopOptions`` of ``--target-derivative-proof-assist``; ``None`` when absent; ``False`` after a usage
    error (already reported as the JSON record, exit 2)."""
    asked = bool(getattr(args, "target_derivative_proof_assist", False))
    rounds, wall = getattr(args, "max_proof_rounds", None), getattr(args, "proof_loop_wall_s", None)
    if not asked:
        if rounds is not None or wall is not None:
            _write({"status": "INVALID_INPUT", "reason": "--max-proof-rounds and --proof-loop-wall-s require "
                                                         "--target-derivative-proof-assist"}, args.output)
            return False
        return None
    if provider is None or args.mode != "deterministic-first":
        _write({"status": "INVALID_INPUT", "reason": "--target-derivative-proof-assist requires --mode "
                                                     "deterministic-first and --provider-config"}, args.output)
        return False
    if (getattr(args, "prove_target_derivative", False) or getattr(args, "target_derivative_proof", None)
            or args.candidate_proposal or args.proof_proposal or getattr(args, "rewrite", False)
            or getattr(args, "confirmed_spec", None)):
        _write({"status": "INVALID_INPUT",
                "reason": "--target-derivative-proof-assist cannot be combined with --prove-target-derivative, "
                          "--target-derivative-proof, --candidate-proposal, --proof-proposal or --rewrite"},
               args.output)
        return False
    from .proof_task.loop import DEFAULT_ROUNDS, DEFAULT_WALL_S, LoopOptions, LoopOptionsError

    try:
        return LoopOptions(max_rounds=DEFAULT_ROUNDS if rounds is None else rounds,
                           wall_s=DEFAULT_WALL_S if wall is None else wall).validate()
    except LoopOptionsError as exc:
        _write({"status": "INVALID_INPUT", "reason": str(exc)}, args.output)
        return False


def _problem_sha256(problem: dict) -> str:
    from .bundle import spec_record
    from .execution import _sha
    from .spec import ProblemSpec
    return _sha(spec_record(ProblemSpec.from_dict(problem)))


def _submission_exit(record: dict[str, Any], item: dict[str, Any]) -> int:
    """The exit one user submission (a separately requested check) maps to.

    An unknown verdict is a failure (20), except the output gate's own verdict
    (24); a submission whose checked candidate was withheld never maps below 24.
    """
    from .cli import _EXIT, _EXIT_GUARDED, _is_withheld, _withheld_exit
    code = _EXIT.get(item["verdict"], _EXIT_GUARDED.get(item["verdict"], 20))
    withheld = any(_is_withheld(row.get("result") or {}) for row in record.get("attempts") or ()
                   if isinstance(row, dict) and row.get("stage") == item.get("stage"))
    if withheld:
        # Judge the withholding before the code-0 -> 12 rewrite below.
        return _withheld_exit(code, True)
    return 12 if code == 0 else code


def _execution_exit(record: dict[str, Any]) -> int:
    from .cli import _EXIT, _EXIT_ADJUDICATED, _EXIT_GUARDED, _is_withheld, _withheld_exit
    result = record["result"]
    if result["verdict"] in _EXIT_ADJUDICATED:
        # Decided about the TARGET before any candidate: no proposal
        # can change it, so no submission's status may replace it.
        return _EXIT_ADJUDICATED[result["verdict"]]
    if record.get("requested_proposal_accepted") is False:
        # A separately requested candidate check cannot borrow the successful
        # deterministic candidate's exit status. Its certificate remains saved.
        codes = [_submission_exit(record, item) for item in record["user_submissions"]]
        return max(codes, default=20)
    if result["verdict"] in _EXIT_GUARDED:
        # Output gate: required checks incomplete, no candidate released (24).
        return _EXIT_GUARDED[result["verdict"]]
    code = _EXIT.get(result["verdict"], 14)
    # Output gate: a withheld candidate never exits in the delivered/neutral
    # band (FORMAL_VERIFICATION_NOT_COMPLETED 14, UNSUPPORTED 11, ...); a
    # refutation (>= 20) keeps its exit.
    code = _withheld_exit(code, _is_withheld(result))
    if code == 0:
        scope = result.get("proof_scope")
        if not isinstance(scope, dict):
            return 31
        if scope.get("certification_basis") not in ("COMPILED_DERIVATIVE", "ESTIMAND_TEMPLATE"):
            return 12
    return code


_SYSTEM_STATUS_EXIT = {
    "CONDITIONAL_CERTIFICATE": 12, "NUMERICALLY_VERIFIED_ONLY": 10,
    "UNVERIFIED_PROPOSAL": 12,
    "UNSUPPORTED_CAPABILITY": 11, "UNSUPPORTED": 11,
    "RESOURCE_LIMIT": 14, "INFRASTRUCTURE_FAILURE": 14,
    # Adjudicated before any candidate existed.
    "NOT_IDENTIFIED": 40, "WITNESS_REPLAY_FAILED": 44,
    "FORMALLY_VERIFIED": 0,
}


def _system_exit(record: dict[str, Any]) -> int:
    """Exit for a ``solve``/``replay-solve`` record (default 20 = not delivered).

    The output gate's own status (REQUIRED_CHECKS_INCOMPLETE) is 24. A scalar
    record whose evidence carries ``candidate_withheld`` takes the exit its
    native verdict maps to (14 for FORMAL_VERIFICATION_NOT_COMPLETED, 11 for
    FORMAL_VERIFICATION_UNSUPPORTED, ...) and, if that is below 20, 24.
    """
    from .cli import _EXIT, _EXIT_GUARDED, _is_withheld, _withheld_exit
    status = record["status"]
    if status in _EXIT_GUARDED:
        return _EXIT_GUARDED[status]
    code = _SYSTEM_STATUS_EXIT.get(status)
    if _is_withheld(record.get("evidence") or {}):
        if code is None:
            code = 14 if status == "FORMAL_VERIFICATION_NOT_COMPLETED" else _EXIT.get(status, 20)
        return _withheld_exit(code, True)
    return 20 if code is None else code


def _system(args) -> int:
    from .system_request import replay_request, solve_request
    try:
        function = replay_request if args.command == "replay-solve" else solve_request
        record = function(_read(args.request), args.out_dir, skip_formal=args.no_formal)
        _write(record, args.output)
        if record["status"] == "FORMALLY_VERIFIED":
            formal = record.get("formal") or {}
            scope = formal.get("scope") or {}
            if (formal.get("accepted") is not True or not isinstance(scope, dict)
                    or scope.get("certification_basis") not in ("COMPILED_DERIVATIVE", "ESTIMAND_TEMPLATE")):
                return 12
        return _system_exit(record)
    except (ValueError, TypeError, OSError) as exc:
        _write({"status": "INVALID_INPUT", "reason": str(exc)}, args.output)
        return 2


def _execute(args) -> int:
    from .execution import execute
    from .spec import ProblemSpec
    if getattr(args, "rewrite", False) or getattr(args, "confirmed_spec", None):
        if getattr(args, "simplify", False):
            # Simplify acts on a certified result, Rewrite on a refusal.
            _write({"status": "INVALID_INPUT", "reason": "--simplify cannot be combined with --rewrite"},
                   args.output)
            return 2
        if getattr(args, "prove_target_derivative", False):
            _write({"status": "INVALID_INPUT",
                    "reason": "--prove-target-derivative cannot be combined with --rewrite"},
                   args.output)
            return 2
        if getattr(args, "target_derivative_proof", None):
            _write({"status": "INVALID_INPUT",
                    "reason": "--target-derivative-proof cannot be combined with --rewrite"},
                   args.output)
            return 2
        if getattr(args, "target_derivative_proof_assist", False):
            _write({"status": "INVALID_INPUT",
                    "reason": "--target-derivative-proof-assist cannot be combined with --rewrite"},
                   args.output)
            return 2
        from .rewrite import run_cli
        return run_cli(args)
    try:
        provider = _provider(args.provider_config, args.mode)
        loop_options = _proof_loop_options(args, provider)
        if loop_options is False:
            return 2
        spec = ProblemSpec.from_dict(_read(args.spec))
        spec.validate()
        result = execute(spec, mode=args.mode, provider=provider, artifact_dir=args.out_dir,
                         candidate_proposal=_read(args.candidate_proposal) if args.candidate_proposal else None,
                         proof_proposal=_read(args.proof_proposal) if args.proof_proposal else None,
                         skip_formal=args.no_formal, max_proposals=args.max_proposals,
                         simplify=args.simplify, **_target_derivative_option(args),
                         **({"target_derivative_proof": args.target_derivative_proof}
                            if getattr(args, "target_derivative_proof", None) else {}),
                         **({"target_derivative_proof_assist": loop_options} if loop_options is not None else {}))
        record = result.to_dict()
        _write(record, args.output)
        _note_rejections(record.get("attempts"))
        _note_simplified(record)
        _note_target_derivative(record)
        if provider is not None:
            from .assist_records import execution_rows, proposer_of
            from .bundle import spec_record
            from .execution import _sha
            _record_assist(args.out_dir, lambda: execution_rows(
                record, problem_sha256=_sha(spec_record(spec)), proposer=proposer_of(provider)))
        return _execution_exit(record)
    except (ProviderNotRun, ProviderTransportError) as exc:
        _write({"status": "NOT_RUN", "reason": str(exc), "provider_calls": 0}, args.output)
        return 14
    except (ValueError, TypeError, OSError) as exc:
        _write({"status": "INVALID_INPUT", "reason": str(exc)}, args.output)
        return 2


#: ``interpret`` statuses: (exit code, what it means, what to do). Exit 11 covers five of them;
#: the status name is the first line of stderr and ``status`` in the JSON record.
_INTERPRET_STATUSES: dict[str, tuple[int, str, str]] = {
    "TYPED_TASK_CONFIRMED": (
        0, "the translation was confirmed and executed",
        "the exit code is that of the execution (0, 10, 12, ...); read the record's execution"),
    "UNVERIFIED_TRANSLATION": (
        11, "the translation parsed and is shown, but nobody confirmed it",
        "read the reading below; accept it with --yes (and --accept-semantic-risk), or require "
        "the model's reply to equal a spec you reviewed with --confirmed-spec FILE"),
    "TRANSLATION_MISMATCH": (
        11, "the translation parsed but differs from the --confirmed-spec you gave",
        "compare the proposed spec with yours; confirm the new one, or rerun"),
    "NEEDS_CLARIFICATION": (
        11, "the model asked a question instead of translating",
        "answer the questions in the description file and rerun"),
    "MALFORMED_TRANSLATION": (
        11, "the parser refused the model's reply (after the repair rounds, if any)",
        "see the refusal below; rerun, raise --max-repairs, or use a stronger model"),
    "UNSUPPORTED_CAPABILITY": (
        11, "no translation was produced: --mode deterministic-only has no model, or the model "
            "answered out_of_scope",
        "use --mode deterministic-first with --provider-config, or write the spec by hand"),
    "INFRASTRUCTURE_FAILURE": (
        14, "the provider did not answer (transport, limit or HTTP error)",
        "see the reason below; check the provider file, the key and the limits, then rerun"),
}


def _interpret_confirmation(source_text: str, args):
    """The ``--yes`` confirmation of ``interpret``: the contract of ``translate --yes``.

    The gate is the one ``translate`` applies, with no audit model (``interpret`` has no
    ``--audit-*`` options): a contradiction the deterministic check finds between the
    description and the spec blocks even ``--yes``; otherwise the correspondence is unresolved
    (``AUDIT_UNAVAILABLE``), so ``--yes`` needs ``--accept-semantic-risk`` as well. Without
    ``--yes`` nothing is confirmed here.
    """
    if not getattr(args, "yes", False):
        return None
    from .semantic_audit import audit_source, confirmation_record

    risk = bool(getattr(args, "accept_semantic_risk", False))

    def confirm(spec, translation):
        audit = audit_source(source_text, spec)
        if audit.status == "MISMATCH":
            accepted, method = False, "blocked_mismatch"
        elif audit.status in ("AMBIGUOUS", "AUDIT_UNAVAILABLE") and not risk:
            accepted, method = False, "bare_yes_refused"
        else:
            accepted, method = True, "explicit_flags"
        return accepted, confirmation_record(audit, accepted=accepted, accept_semantic_risk=risk, method=method)
    return confirm


def _interpret_report(result: dict[str, Any], args, source_text: str, exit_code: int) -> None:
    """Everything ``interpret`` says on stderr; the status name is the first line."""
    import contextlib
    import sys

    status = str(result.get("status"))
    meaning = _INTERPRET_STATUSES.get(status)
    print(f"status: {status} (exit {exit_code})", file=sys.stderr)
    if meaning is not None:
        print(f"  meaning: {meaning[1]}", file=sys.stderr)
        print(f"  to do:   {meaning[2]}", file=sys.stderr)
    repairs = result.get("translation_repairs")
    if isinstance(repairs, dict):
        print(f"translation repair rounds used: {repairs.get('used')} (at most {repairs.get('max_repairs')})",
              file=sys.stderr)
        for item in repairs.get("attempts") or []:
            if item.get("refusal"):
                print(f"  round {item['round']}: parser refused the reply: {item['refusal']}", file=sys.stderr)
        if repairs.get("stopped"):
            print(f"  the next repair request was not answered: {repairs['stopped']}", file=sys.stderr)
    if status in ("MALFORMED_TRANSLATION", "INFRASTRUCTURE_FAILURE", "UNSUPPORTED_CAPABILITY") and result.get("reason"):
        print(f"reason: {result['reason']}", file=sys.stderr)
    translation = result.get("translation")
    if isinstance(translation, dict):
        if translation.get("why"):
            print(f"out of scope: {translation['why']}", file=sys.stderr)
        for question in translation.get("questions") or []:
            print(f"  - {question}", file=sys.stderr)
    spec_dict = translation.get("spec") if isinstance(translation, dict) else None
    if status in ("UNVERIFIED_TRANSLATION", "TRANSLATION_MISMATCH", "TYPED_TASK_CONFIRMED") and spec_dict:
        from .cli import _print_english_reading
        from .nl import echo
        from .spec import ProblemSpec

        spec = ProblemSpec.from_dict(spec_dict)
        with contextlib.redirect_stdout(sys.stderr):
            print()
            print(echo(spec, source_text))
            _print_english_reading(spec_dict)
            print()
            print("The translator is outside AutoEIF's trust boundary. It proposed this reading; the typed")
            print("parser validated it; nothing downstream depends on it. Whether it is YOUR question is your call.")
        confirmation = result.get("confirmation")
        if isinstance(confirmation, dict) and not confirmation["user_confirmation"]["accepted"]:
            method = confirmation["user_confirmation"]["method"]
            print("--yes was not accepted: " + (
                "the semantic audit found a contradiction between the description and the spec"
                if method == "blocked_mismatch" else
                "the correspondence to the description is unresolved; add --accept-semantic-risk "
                "after reviewing the reading"), file=sys.stderr)
        if status == "UNVERIFIED_TRANSLATION":
            target = Path(args.out_dir) / "interpret-proposed-spec.json"
            proposed: Path | None = target
            try:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(json.dumps(spec_dict, indent=2, ensure_ascii=False) + "\n")
            except OSError:
                proposed = None
            print(f"next: {_interpret_rerun(args)} --yes --accept-semantic-risk", file=sys.stderr)
            if proposed is not None:
                print(f"  (a new request is sent; the proposed spec is saved at {proposed}; "
                      f"--confirmed-spec {proposed} requires the new reply to equal it exactly)",
                      file=sys.stderr)


def _interpret_rerun(args) -> str:
    """The ``interpret`` command of this run with every option it was given (paths quoted for a shell),
    without the confirmation flags."""
    import shlex

    parts = ["autoeif interpret", "--text", shlex.quote(str(args.text)), "--mode", args.mode]
    for flag, value in (("--provider-config", args.provider_config), ("--out-dir", args.out_dir),
                        ("--output", getattr(args, "output", None)),
                        ("--api-key-file", getattr(args, "api_key_file", None)),
                        ("--max-repairs", getattr(args, "max_repairs", None)),
                        ("--prompt-version", getattr(args, "prompt_version", None))):
        if value is not None:
            parts += [flag, shlex.quote(str(value))]
    return " ".join(parts)


def _interpret(args) -> int:
    from .execution import translate_and_execute
    exit_code = 2
    result: dict[str, Any] = {}
    try:
        provider = _provider(args.provider_config, args.mode, getattr(args, "api_key_file", None))
        confirmed = _read(args.confirmed_spec) if args.confirmed_spec else None
        source_text = Path(args.text).read_text()
        from .nl import DEFAULT_MAX_REPAIRS
        result = translate_and_execute(
            source_text, mode=args.mode, provider=provider, confirmed_spec=confirmed,
            artifact_dir=args.out_dir,
            max_repairs=(DEFAULT_MAX_REPAIRS if getattr(args, "max_repairs", None) is None
                         else args.max_repairs),
            prompt_version=getattr(args, "prompt_version", None),
            confirm=_interpret_confirmation(source_text, args))
        _write(result, args.output)
        if result.get("status") == "TYPED_TASK_CONFIRMED":
            exit_code = _execution_exit(result["execution"])
        else:
            exit_code = 14 if result.get("status") == "INFRASTRUCTURE_FAILURE" else 11
        _interpret_report(result, args, source_text, exit_code)
        _note_rejections({**result, "stage": "translation"})
        if provider is not None:
            from .assist_records import proposer_of, translation_rows
            _record_assist(args.out_dir, lambda: translation_rows(
                result, proposer=proposer_of(provider),
                problem_sha256=(_problem_sha256(confirmed if confirmed is not None else
                                                result["translation"]["spec"])
                                if result.get("status") == "TYPED_TASK_CONFIRMED" else None)))
        return exit_code
    except (ProviderNotRun, ProviderTransportError) as exc:
        _write({"status": "NOT_RUN", "reason": str(exc), "provider_calls": 0}, args.output)
        _interpret_failure("NOT_RUN", 14, str(exc))
        return 14
    except (ValueError, TypeError, OSError) as exc:
        _write({"status": "INVALID_INPUT", "reason": str(exc)}, args.output)
        _interpret_failure("INVALID_INPUT", 2, str(exc))
        return 2


def _interpret_failure(status: str, code: int, reason: str) -> None:
    import sys

    print(f"status: {status} (exit {code})", file=sys.stderr)
    print(f"reason: {reason}", file=sys.stderr)


def _execute_request(args) -> int:
    from .request_execution import execute_request
    try:
        provider = _provider(args.provider_config, args.mode)
        record = execute_request(_read(args.request), artifact_dir=args.out_dir,
            mode=args.mode, provider=provider,
            candidate_proposal=_read(args.candidate_proposal) if args.candidate_proposal else None,
            proof_proposal=_read(args.proof_proposal) if args.proof_proposal else None,
            skip_formal=args.no_formal, max_proposals=args.max_proposals,
            simplify=args.simplify, **_target_derivative_option(args))
        _write(record, args.output)
        _note_simplified(record)
        _note_target_derivative(record)
        if provider is not None:
            from .assist_records import execution_rows, proposer_of
            _record_assist(args.out_dir, lambda: execution_rows(
                record, proposer=proposer_of(provider),
                problem_sha256=(_problem_sha256(record["request"]["problem"]) if record["family"] == "scalar"
                                else record["request_sha256"])))
        if record["family"] == "scalar":
            return _execution_exit(record["result"])
        if record.get("requested_proposal_accepted") is False:
            return 12
        from .cli import _EXIT_GUARDED
        return {"CONDITIONAL_CERTIFICATE": 12, "NUMERICALLY_VERIFIED_ONLY": 10,
                "UNSUPPORTED": 11, "INFRASTRUCTURE_FAILURE": 14,
                "RESOURCE_LIMIT": 14, **_EXIT_GUARDED}.get(record["status"], 20)
    except (ProviderNotRun, ProviderTransportError) as exc:
        _write({"status": "NOT_RUN", "reason": str(exc), "provider_calls": 0}, args.output)
        return 14
    except (ValueError, TypeError, OSError) as exc:
        _write({"status": "INVALID_INPUT", "reason": str(exc)}, args.output)
        return 2


def register_commands(sub) -> None:
    system_commands = {
        "solve": ("solve an explicit request of family scalar, lowrank_gaussian (matrix/rank) or "
                  "predictable_functional (adaptive experiment); prints one JSON report",
                  "the typed JSON request"),
        "replay-solve": ("recompute a saved `solve` report from its request and check that the "
                         "candidate, derivative and numerical evidence match; a saved formal result "
                         "is never carried over (Lean runs again unless --no-formal)",
                         "the saved JSON report of `solve`"),
    }
    for command, (summary, request_help) in system_commands.items():
        parser = sub.add_parser(command, help=summary, description=summary)
        parser.add_argument("--request", required=True, help=request_help)
        parser.add_argument("--out-dir", default="autoeif-out",
                            help="directory for the run's artifacts (default autoeif-out)")
        parser.add_argument("--output", help="also save the JSON report to this file")
        parser.add_argument("--no-formal", action="store_true",
                            help="skip Lean (numerical layer only)")
        parser.set_defaults(func=_system)
    summaries = {
        "execute": "run a typed specification, deterministic-only or with bounded provider proposals "
                   "(one JSON record)",
        "execute-request": "run a typed request (scalar, lowrank_gaussian or predictable_functional), "
                           "deterministic-only or with bounded provider proposals (one JSON record)",
        "interpret": "translate an English description (a file) through a provider file and run it "
                     "only once the reading is confirmed (one JSON record)",
    }
    for command in ("execute", "execute-request", "interpret"):
        parser = sub.add_parser(command, help=summaries[command])
        # candidate-proposal-track is measurement only: the exit code and status
        # stay the deterministic baseline's; the track is reported in the JSON.
        modes = ("deterministic-only", "deterministic-first") + (
            ("candidate-proposal-track",) if command != "interpret" else ())
        mode_help = (
            "deterministic-only (the default: no model is contacted, so nothing is translated and "
            "the status is UNSUPPORTED_CAPABILITY) or deterministic-first (the provider translates "
            "the description)" if command == "interpret" else
            "deterministic-only (the default: no model is contacted), deterministic-first (the "
            "provider is asked when the deterministic run ends without a certificate, and by the "
            "options below that ask it for something, such as --simplify) or candidate-proposal-track "
            "(measurement mode for experiments: after the deterministic-only run one candidate is "
            "requested and checked separately; the status and exit code are those of "
            "deterministic-only)")
        parser.add_argument("--mode", choices=modes, default="deterministic-only", help=mode_help)
        parser.add_argument("--provider-config", metavar="FILE",
                            help="provider file (JSON: config, paths, ledger) of kind codex_subscription, "
                                 "claude_subscription, local_llama, openai_compatible_api or "
                                 "anthropic_messages_api; required unless --mode deterministic-only")
        parser.add_argument("--out-dir", default="autoeif-out",
                            help="directory for the run's artifacts and records (default autoeif-out)")
        parser.add_argument("--output", help="also save the JSON record to this file")
        if command in ("execute", "execute-request"):
            if command == "execute":
                parser.add_argument("--spec", required=True, help="path to a JSON specification")
            else:
                parser.add_argument("--request", required=True,
                                    help="path to a typed JSON request (family scalar, lowrank_gaussian "
                                         "or predictable_functional)")
            parser.add_argument("--candidate-proposal", metavar="FILE",
                                help="your own candidate to check: JSON {task_sha256, candidate_ir} bound "
                                     "to this problem's frozen task; it faces every ordinary check and "
                                     "is reported as a separate submission")
            parser.add_argument("--proof-proposal", metavar="FILE",
                                help="your own Lean proof body for the generated theorem: JSON "
                                     "{task_sha256, proof_body}; accepted only if the Lean kernel "
                                     "accepts it")
            # execution.execute accepts 0..4 proposals, request_execution.execute_request 0..2.
            max_proposals = 4 if command == "execute" else 2
            parser.add_argument("--max-proposals", type=_proposal_budget(max_proposals), default=2,
                                help="with --mode deterministic-first: at most this many provider "
                                     f"proposals, 0..{max_proposals} (default 2)")
            parser.add_argument("--no-formal", action="store_true",
                                help="skip Lean (numerical layer only)")
            parser.add_argument("--simplify", action="store_true",
                                help="with --mode deterministic-first: when AutoEIF's own result is "
                                     "certified, ask the provider for a shorter equal form of its candidate. "
                                     "A shorter form is reported second (simplified.shorter_form) only if "
                                     "Lean certifies it; the result, status and exit code are unchanged")
            from .cli import _PROVE_TARGET_DERIVATIVE_HELP

            parser.add_argument("--prove-target-derivative", action=argparse.BooleanOptionalAction, default=None,
                                help=_PROVE_TARGET_DERIVATIVE_HELP
                                     + " Requires --mode deterministic-only. ON BY DEFAULT there (without "
                                       + ("a proposal, --target-derivative-proof or --no-formal); "
                                          if command == "execute" else "a proposal or --no-formal); ")
                                       + "--no-prove-target-derivative turns it off. The record carries "
                                         "target_derivative_request")
            if command == "execute":
                parser.add_argument("--target-derivative-proof", metavar="PROOF.LEAN",
                                    help="a proof (written by an LLM or any prover) of the frozen "
                                         "target-derivative theorem of `autoeif proof-task emit` for this "
                                         "spec. Accepted only if the Lean kernel accepts it; then the "
                                         "result's scope is the end-to-end scope of the kind and "
                                         "proof_body is `proposal`. Otherwise the default result stands. "
                                         "Requires --mode deterministic-only")
                parser.add_argument("--target-derivative-proof-assist", action="store_true",
                                    help="with --mode deterministic-first and --provider-config: when the "
                                         "result is certified but not end-to-end and the spec is one of the "
                                         "four kinds of `autoeif proof-task emit`, ask the provider for the "
                                         "PROOF of the frozen target-derivative theorem, round after round "
                                         "(the Lean errors of the unchanged check go back to the model). "
                                         "Accepted only on a Lean PASS of that check; otherwise the result "
                                         "is unchanged, with 'target-derivative proof requested from "
                                         "<provider>, not obtained after N rounds: <reason>'. Each round "
                                         "compiles in Lean: it needs a machine with enough memory "
                                         "and the pinned Lean environment")
                parser.add_argument("--max-proof-rounds", type=int, default=None, metavar="N",
                                    help="with --target-derivative-proof-assist: rounds to try, 1..20 (default 6)")
                parser.add_argument("--proof-loop-wall-s", type=int, default=None, metavar="S",
                                    help="with --target-derivative-proof-assist: wall-clock budget of the loop "
                                         "in seconds (default 7200)")
                parser.add_argument("--rewrite", action="store_true", help="on an eligible refusal, or a numerical-only result with no proof route, ask the provider for an equivalent typed request; it is run only once confirmed (exit 12 if certified)")
                parser.add_argument("--confirmed-spec", help="with --rewrite: the recorded rewritten typed request (<out-dir>/rewrite-proposals/<sha256>.json) you confirm is your problem; no provider is asked")
            parser.set_defaults(func=_execute if command == "execute" else _execute_request)
        else:
            parser.add_argument("--text", required=True, metavar="FILE",
                                help="a file holding the description (unlike `translate --text`, "
                                     "which takes the text inline)")
            parser.add_argument("--confirmed-spec", help="independently confirmed canonical typed problem: the "
                                "translation must equal it exactly, then it is executed")
            parser.add_argument("--yes", action="store_true",
                                help="accept the displayed reading of the translation and execute it; a "
                                     "contradiction found by the semantic audit blocks it. interpret asks no "
                                     "audit model, so the correspondence is unresolved and --yes also needs "
                                     "--accept-semantic-risk")
            parser.add_argument("--accept-semantic-risk", action="store_true",
                                help="with --yes: you accept that the match between the description "
                                     "and the specification is unresolved, after reading both "
                                     "yourself; never overrides a contradiction")
            parser.add_argument("--api-key-file", metavar="PATH",
                                help="a file holding the API key of an openai_compatible_api or "
                                     "anthropic_messages_api provider file; it "
                                     "replaces the provider file's api_key_env/api_key_file for this run. Read "
                                     "inside the running program, never printed or recorded")
            parser.add_argument("--max-repairs", type=int, default=None, metavar="N", choices=range(0, 4),
                                help="repair rounds when the parser refuses the reply (malformed JSON, an "
                                     "unknown field, an invalid specification): one follow-up request carries "
                                     "the original request, the refused reply and the parser's message. 0 "
                                     "disables; at most 3; default 1. Each request counts toward max_calls")
            from .cli import _prompt_version_help
            from .nl import PROMPT_VERSIONS

            parser.add_argument("--prompt-version", default=None, choices=PROMPT_VERSIONS, metavar="VERSION",
                                help=_prompt_version_help())
            parser.set_defaults(func=_interpret)
