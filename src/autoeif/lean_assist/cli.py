"""``autoeif lean-assist``: a language model writes the Lean statement and proof for a problem without a system proof route.

The result is an LLM-assisted result of AutoEIF, reported as such and never as ``FORMALLY_VERIFIED``: see
``docs/llm-assistance.md`` (slot 7) and ``docs/lean-assist.md``.
"""
from __future__ import annotations

import argparse
import dataclasses
import math
import shlex
import sys
from pathlib import Path
from typing import Any, List

from . import records

DEFAULT_STATEMENT_EFFORT = "medium"
DEFAULT_PROOF_EFFORT = "low"
#: The ``max_prompt_bytes`` a provider file should allow: below it, a warning (the proof prompts can be larger).
RECOMMENDED_PROMPT_BYTES = 200000

EPILOG = """\
The command runs the normal pipeline first and proceeds only when the system has a candidate it did not refute and no
Lean certificate for it (NUMERICALLY_VERIFIED_ONLY, or FORMAL_VERIFICATION_UNSUPPORTED with a candidate), and only for a
nonparametric model. A language model then writes the Lean theorem statement; the command stops and shows it to you.
Re-run it with --confirm-statement SHA256 (the hash it printed) to let the model prove that statement; --yes confirms
nothing and is for unattended runs (the report says the statement was NOT confirmed by a person). The Lean kernel checks
the proof and the system re-checks the file, the headline and the axioms. The result is an LLM-assisted result of AutoEIF:
the statement was written by a model and its fidelity rests on your confirmation.

--statement-only stops after the statement (no proof stage); --statement-candidates N writes up to N statements to compare.
--attempts N makes up to N independent proof attempts and stops at the first one the system accepts. The proof loop stops early
when it is stalled (--stall-rounds, --deferral-rounds, --false-rounds). A price table in the provider file
("prices_usd_per_million_tokens": {"prompt": x, "completion": y}; the system ships none) gives cost estimates and the
--max-cost-usd ceiling (an optional "long_prompt" tier prices calls with a long prompt); tokens and calls are always reported, and
the last line on stderr summarises the invocation (status, exit code, calls, tokens, cost; a total that leaves out calls of
unknown usage says "lower bound").

exit codes of this command (no other command uses this table):
  0   a proof was accepted for the statement you confirmed with --confirm-statement
  2   usage error or unreadable input
  3   not run: already certified by the system, refuted, no candidate, another verdict, or a model outside the statement
      form (the report names the reason code)
  10  no proof was accepted within the budget (rounds, wall time, cost ceiling, provider limits) or the loop stopped on a stall guard
      (the report names the reason code: ROUNDS_EXHAUSTED, WALL_BUDGET, PROVIDER_UNAVAILABLE, PROVIDER_FAILURES, VERIFIER_UNAVAILABLE,
      COST_LIMIT, OUTPUT_LIMIT_LOOP, DEFERRED_CORE_LEMMA, STATEMENT_CLAIMED_FALSE)
  12  a proof was accepted, but the statement was confirmed only by --yes (NOT confirmed by a person)
  13  a resource the package ships (the frozen library block) is missing or is not its pinned text
  15  Lean (the pinned toolchain and StatLean) is required and was not found
  20  the statement was written and is not confirmed: no proof was attempted (also: a prover found the statement false and a
      changed statement is waiting for your confirmation; several candidates are waiting for your choice)
  21  no statement reached the confirmation step: none passed the system's checks (STATEMENT_FAILED), the statement stage
      was stopped (COST_LIMIT, PROVIDER_UNAVAILABLE, PROVIDER_FAILURES, LEAN_UNAVAILABLE), or --yes met a statement the
      counterexample check flags as false as written (SANITY_DEFECT_UNRESOLVED); no proof was attempted
"""


def register(sub: Any) -> None:
    p = sub.add_parser(
        "lean-assist",
        help="a language model writes the Lean statement and proof for a problem without a system proof route "
             "(you confirm the statement; the result is reported as LLM-assisted)",
        description="A language model writes a Lean theorem STATEMENT (that the system's candidate is the efficient "
                    "influence function, for a nonparametric model) and, after you confirm it, its PROOF. The Lean kernel "
                    "checks the proof. This is an LLM-assisted result of AutoEIF: the statement is only as faithful as you judge it.",
        epilog=EPILOG, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--spec", help="path to a JSON specification (as for derive-report)")
    p.add_argument("--spec-json", help="inline JSON specification")
    p.add_argument("--provider-config", metavar="FILE", required=True,
                   help="provider file (the JSON format of execute --provider-config): the model, its budgets "
                        "(max_calls, max_prompt_bytes, max_output_tokens, wall_s per call, at most 1800) and its ledger; optionally "
                        "\"prices_usd_per_million_tokens\" for cost reports. Prompts are large: set max_prompt_bytes to at least "
                        f"{RECOMMENDED_PROMPT_BYTES} and max_calls to at least max-rounds x attempts + 8 (a provider file allows at most 100)")
    p.add_argument("--out-dir", default="autoeif-lean-assist-out", help="output directory (re-use it to continue)")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--confirm-statement", metavar="SHA256",
                   help="confirm the statement with this SHA-256 (the one printed when it was written) and start the proof")
    g.add_argument("--yes", action="store_true",
                   help="unattended: attempt the proof without a confirmation. Confirms nothing; the report records "
                        "'statement NOT confirmed by a person' and a proved run exits 12, not 0")
    g.add_argument("--statement-only", action="store_true",
                   help="write, check and show the statement, then stop (exit 20); no proof stage is started and no proof "
                        "prompt is sent")
    p.add_argument("--statement-candidates", type=int, default=1, metavar="N",
                   help="produce up to N (1..4, default 1) independent statements that pass the system's checks and show them side "
                        "by side (hashes, hypotheses, the advisory reviews); confirm the one you choose with --confirm-statement")
    p.add_argument("--attempts", type=int, default=1, metavar="N",
                   help="independent proof attempts of the confirmed statement, 1..8 (default 1), one after the other in "
                        "out-dir/attempts/aK with one ledger and one set of budgets; the first attempt the system accepts ends "
                        "the run and the others are not started")
    p.add_argument("--stall-rounds", type=int, default=3, metavar="N",
                   help="stop with OUTPUT_LIMIT_LOOP after N consecutive proof rounds whose reply is lost at the output limit "
                        "(0..100, default 3; 0 = off)")
    p.add_argument("--deferral-rounds", type=int, default=8, metavar="N",
                   help="stop with DEFERRED_CORE_LEMMA when an open lemma is not attempted in N rounds in which other lemmas "
                        "are accepted (0..100, default 8; 0 = off)")
    p.add_argument("--false-rounds", type=int, default=3, metavar="N",
                   help="after N consecutive rounds in which the prover reports the statement false (a ```verdict block), send "
                        "the statement back to the counterexample check once and stop with STATEMENT_CLAIMED_FALSE, or, if the "
                        "statement is changed, exit 20 for your confirmation (0..100, default 3; 0 = off)")
    p.add_argument("--max-cost-usd", type=float, default=None, metavar="USD",
                   help="stop with COST_LIMIT once the run directory has spent this many USD (checked before each model call); "
                        "needs \"prices_usd_per_million_tokens\" in the provider file")
    p.add_argument("--max-rounds", type=int, default=20, metavar="N", help="proof rounds (model call + Lean compile), 1..100 (default 20)")
    p.add_argument("--max-output-tokens", type=int, default=None, metavar="N",
                   help="output tokens per model call, 1..32768, or 1..64000 when the provider file says "
                        "\"allow_large_output\": true (default: the provider file's max_output_tokens)")
    p.add_argument("--statement-effort", choices=("low", "medium", "high"), default=None,
                   help="reasoning effort of the statement, counterexample-check, reading and review calls (provider kind "
                        "anthropic_messages_api only). Default: the provider file's reasoning_effort, else medium")
    p.add_argument("--proof-effort", choices=("low", "medium", "high"), default=None,
                   help="reasoning effort of the proof rounds (provider kind anthropic_messages_api only). Default: the "
                        "provider file's reasoning_effort, else low")
    p.add_argument("--proof-wall-s", type=int, default=7200, metavar="S",
                   help="wall-clock budget of the proof loop in seconds, at least 60 (default 7200); no round starts once it "
                        "is spent")
    p.add_argument("--timeout", type=int, default=3600, metavar="S",
                   help="seconds for one Lean compile or audit, at least 60 (default 3600)")
    p.add_argument("--bundle", action="store_true",
                   help="also write out-dir/bundle: Statement.lean, Proof.lean, verification output, the model's reading and "
                        "review, ledger, records, SHA256SUMS and verify_bundle.sh (re-checkable with only lean and StatLean)")
    p.set_defaults(func=_cmd)


def _continue_command(args: argparse.Namespace) -> Any:
    def build(sha: str) -> str:
        parts: List[str] = ["autoeif lean-assist"]
        if args.spec:
            parts += ["--spec", shlex.quote(args.spec)]
        if args.spec_json:
            parts += ["--spec-json", shlex.quote(args.spec_json)]
        parts += ["--provider-config", shlex.quote(args.provider_config), "--out-dir", shlex.quote(args.out_dir)]
        if args.max_rounds != 20:
            parts += ["--max-rounds", str(args.max_rounds)]
        if args.max_output_tokens:
            parts += ["--max-output-tokens", str(args.max_output_tokens)]
        if args.statement_effort:
            parts += ["--statement-effort", args.statement_effort]
        if args.proof_effort:
            parts += ["--proof-effort", args.proof_effort]
        if args.proof_wall_s != 7200:
            parts += ["--proof-wall-s", str(args.proof_wall_s)]
        if args.bundle:
            parts.append("--bundle")
        for flag, default in (("attempts", 1), ("stall_rounds", 3), ("deferral_rounds", 8), ("false_rounds", 3)):
            if getattr(args, flag) != default:
                parts += ["--" + flag.replace("_", "-"), str(getattr(args, flag))]
        if args.max_cost_usd is not None:
            parts += ["--max-cost-usd", f"{args.max_cost_usd:g}"]
        parts += ["--confirm-statement", sha]
        return " ".join(parts)
    return build


def _provider(args: argparse.Namespace) -> Any:
    """``(provider, stage_providers, efforts, prices)``, or ``None`` after printing the refusal.

    ``stage_providers`` maps a stage (``statement``, ``sanity``, ``reading``, ``fidelity``, ``proof``) to a provider with
    the stage's reasoning effort: the same ledger, paths and budgets, a configuration that differs in ``reasoning_effort``
    only. It is empty for a provider kind that does not carry the option."""
    import tempfile

    from ..execution_cli import _provider as load
    from ..runtime_providers import (
        ANTHROPIC_PROVIDER,
        ProviderConfigKeyError,
        ProviderLimit,
        ProviderNotRun,
        ProviderTransportError,
        RuntimeProvider,
    )
    from .pricing import PriceError, split_provider_file

    try:
        prices, stripped = split_provider_file(args.provider_config)
    except PriceError as exc:
        print(f"error: provider file: {exc}", file=sys.stderr)
        return None
    if args.max_cost_usd is not None and prices is None:
        print("error: --max-cost-usd needs a price table: add \"prices_usd_per_million_tokens\": {\"prompt\": x, \"completion\": y} "
              "(USD per million tokens) to the provider file. The system ships no prices.", file=sys.stderr)
        return None
    try:
        if stripped is None:
            provider = load(args.provider_config, "deterministic-first")
        else:
            with tempfile.TemporaryDirectory(prefix="autoeif-provider-") as tmp:
                plain = Path(tmp) / "provider.json"
                plain.write_text(stripped, encoding="utf-8")
                provider = load(str(plain), "deterministic-first")
        if args.max_output_tokens is not None:
            cfg = dataclasses.replace(provider.config, max_output_tokens=args.max_output_tokens)
            cfg.validate()
            provider = RuntimeProvider(cfg, provider.ledger, provider.paths)
        stage_providers: dict = {}
        efforts: dict = {}
        if provider.config.provider == ANTHROPIC_PROVIDER:
            efforts = {"statement": args.statement_effort or provider.config.reasoning_effort or DEFAULT_STATEMENT_EFFORT,
                       "proof": args.proof_effort or provider.config.reasoning_effort or DEFAULT_PROOF_EFFORT}
            for group, stages in (("statement", ("statement", "sanity", "reading", "fidelity")), ("proof", ("proof",))):
                cfg = dataclasses.replace(provider.config, reasoning_effort=efforts[group])
                cfg.validate()
                member = RuntimeProvider(cfg, provider.ledger, provider.paths)
                stage_providers.update({stage: member for stage in stages})
        elif args.statement_effort or args.proof_effort:
            print("error: --statement-effort and --proof-effort need a provider file of kind anthropic_messages_api "
                  f"(this one is {provider.config.provider}, which does not carry a reasoning effort)", file=sys.stderr)
            return None
    except (ProviderNotRun, ProviderLimit, ProviderTransportError, ProviderConfigKeyError) as exc:
        print(f"error: provider configuration refused: {exc}", file=sys.stderr)
        return None
    except (ValueError, TypeError, KeyError, OSError) as exc:
        print(f"error: provider configuration unreadable ({type(exc).__name__})", file=sys.stderr)
        return None
    cfg = provider.config
    if cfg.max_prompt_bytes < RECOMMENDED_PROMPT_BYTES:
        print(f"warning: max_prompt_bytes is {cfg.max_prompt_bytes}; the proof prompts can be larger than that (raise it to at "
              f"least {RECOMMENDED_PROMPT_BYTES} in the provider file)", file=sys.stderr)
    needed = args.max_rounds * args.attempts + 8
    if cfg.max_calls < needed:
        print(f"warning: max_calls is {cfg.max_calls}, fewer than max-rounds x attempts + 8 ({needed}); the run stops when the "
              "provider's call cap is reached", file=sys.stderr)
    return provider, stage_providers, efforts, prices


def _system_runner(spec: Any, system_dir: Path) -> Any:
    """The normal pipeline, exactly as ``derive-report`` runs it by default; its report is kept beside ours."""
    from ..report import to_json, to_markdown
    from ..target_derivative_request import run_requesting_target_derivative

    result = run_requesting_target_derivative(spec, artifact_dir=system_dir / "lean", skip_formal=False)
    system_dir.mkdir(parents=True, exist_ok=True)
    try:
        (system_dir / "report.md").write_text(to_markdown(result), encoding="utf-8")
        (system_dir / "report.json").write_text(to_json(result), encoding="utf-8")
    except Exception as exc:  # the system's own report is kept as a courtesy; it never decides anything here
        (system_dir / "report-error.txt").write_text(f"{type(exc).__name__}\n", encoding="utf-8")
    return result


def _cmd(args: argparse.Namespace) -> int:
    from ..cli import _load_spec, _plain_reading, _raw_spec_dict
    from ..formal.config import DEFAULT_CONFIG
    from ..formal.requirement import require_lean
    from ..spec import SpecError
    from . import accept as _accept
    from . import lean_io
    from .proof import MAX_GUARD_ROUNDS, MAX_ROUNDS_CAP
    from .run import MAX_ATTEMPTS, MAX_CANDIDATES, LeanAssistRun, Options

    if not 1 <= args.max_rounds <= MAX_ROUNDS_CAP:
        print(f"error: --max-rounds must be in 1..{MAX_ROUNDS_CAP}", file=sys.stderr)
        return records.EXIT_USAGE
    if args.max_output_tokens is not None and not 1 <= args.max_output_tokens <= 64000:
        print("error: --max-output-tokens must be in 1..64000 (32768 unless the provider file allows large output)",
              file=sys.stderr)
        return records.EXIT_USAGE
    if not 1 <= args.attempts <= MAX_ATTEMPTS:
        print(f"error: --attempts must be in 1..{MAX_ATTEMPTS}", file=sys.stderr)
        return records.EXIT_USAGE
    if not 1 <= args.statement_candidates <= MAX_CANDIDATES:
        print(f"error: --statement-candidates must be in 1..{MAX_CANDIDATES}", file=sys.stderr)
        return records.EXIT_USAGE
    if args.statement_candidates > 1 and args.yes:
        print("error: --yes cannot choose between several statement candidates; confirm one with --confirm-statement",
              file=sys.stderr)
        return records.EXIT_USAGE
    for flag in ("stall_rounds", "deferral_rounds", "false_rounds"):
        if not 0 <= getattr(args, flag) <= MAX_GUARD_ROUNDS:
            print(f"error: --{flag.replace('_', '-')} must be in 0..{MAX_GUARD_ROUNDS} (0 switches the guard off)", file=sys.stderr)
            return records.EXIT_USAGE
    if args.max_cost_usd is not None and not (math.isfinite(args.max_cost_usd) and args.max_cost_usd > 0):
        print("error: --max-cost-usd must be a positive number of USD", file=sys.stderr)
        return records.EXIT_USAGE
    if args.proof_wall_s < 60 or args.timeout < 60:
        print("error: --proof-wall-s and --timeout must be at least 60 seconds", file=sys.stderr)
        return records.EXIT_USAGE
    if args.confirm_statement and not _is_sha(args.confirm_statement):
        print("error: --confirm-statement takes the 64-hex-digit SHA-256 printed with the statement", file=sys.stderr)
        return records.EXIT_USAGE
    try:
        spec = _load_spec(args.spec, args.spec_json)
    except Exception as exc:  # SpecError, JSON and I/O errors: one path, as in derive-report
        if isinstance(exc, (SpecError, ValueError, OSError)):
            print(f"error: {exc}", file=sys.stderr)
            return records.EXIT_USAGE
        raise
    loaded = _provider(args)
    if loaded is None:
        return records.EXIT_USAGE
    provider, stage_providers, efforts, prices = loaded
    require_lean()                      # exit 15 with the install instructions, like every command that needs Lean
    timeout = args.timeout
    run = LeanAssistRun(
        spec, spec_raw=_raw_spec_dict(args.spec, args.spec_json), out_dir=args.out_dir, provider=provider,
        stage_providers=stage_providers, efforts=efforts,
        system_runner=_system_runner,
        compile_fn=lambda src, d, name: lean_io.compile_lean(src, d, config=DEFAULT_CONFIG, timeout=timeout, name=name),
        accept_fn=lambda stmt, text, wd, dump: _accept.accept(stmt, text, wd, reference_dump=dump, config=DEFAULT_CONFIG,
                                                              timeout=timeout),
        options=Options(max_rounds=args.max_rounds, wall_s=args.proof_wall_s,
                        max_output_tokens=args.max_output_tokens or provider.config.max_output_tokens,
                        toolchain=DEFAULT_CONFIG.toolchain, bundle=args.bundle, timeout=timeout,
                        stall_rounds=args.stall_rounds, deferral_rounds=args.deferral_rounds, false_rounds=args.false_rounds,
                        attempts=args.attempts, statement_only=args.statement_only,
                        statement_candidates=args.statement_candidates, max_cost_usd=args.max_cost_usd),
        confirm_sha=args.confirm_statement, yes=args.yes, continue_command=_continue_command(args), config=DEFAULT_CONFIG,
        plain_reading=_plain_reading, prices=prices)
    outcome = run.run()
    if outcome.report:
        print(f"report: {Path(args.out_dir) / 'report.md'} (llm_lean status {outcome.status}, exit {outcome.exit_code})", flush=True)
    print(run.summary_line(outcome), file=sys.stderr, flush=True)
    return outcome.exit_code


def _is_sha(text: str) -> bool:
    return len(text) == 64 and all(c in "0123456789abcdefABCDEF" for c in text)
