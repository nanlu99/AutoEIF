"""``autoeif`` command line — one invocation, whole pipeline.

    autoeif derive-report --spec problem.json --out-dir out/

parses the typed spec, derives the candidate, canonicalises it, tries to
falsify it numerically, generates and kernel-checks a Lean certificate when a
proof route applies, and writes Markdown + JSON reports.

For derive-report, exit status is the verdict *together with its scope*. ``0`` means the Lean
kernel accepted a certificate **and** that certificate certifies the candidate
(certification_basis COMPILED_DERIVATIVE, or ESTIMAND_TEMPLATE on the
efficient-score route). An accepted artifact that certifies
nothing — typically one with no kernel-checked typed witness, so nothing says
which proposition it proved — exits ``12`` instead, so a CI gate cannot mistake
it for a proof. ``--require-end-to-end`` additionally demands the end-to-end
scope (requested by default, never required for the verdict), i.e. that Lean
also proved Ψ → DΨ over the declared model or,
for a nonparametric model, relative to the bounded-score affine paths
``dP_t = (1 + t g) dP`` with the statement bound, or, with
``--accept-in-model-path-class``, relative to those paths inside a restricted
model (``PROVED_BOUNDED_SCORE_PATH_CLASS_IN_MODEL``), and
exits ``23`` when it was not delivered. Numerical evidence alone can never
produce ``0``. See ``_EXIT`` and ``docs/trust-model.md``.

The target-derivative request is ON BY DEFAULT (``--no-prove-target-derivative``
turns it off): it requests the joined theorem that also proves, in
Lean, the target's derivative along bounded-score affine paths
``dP_t = (1 + t g) dP``. Where the joined route delivers it, the report names
that path class. Where it does not, the run reports exactly the result of
``--no-prove-target-derivative`` (same verdict, certificate and exit code) plus one line
saying the proof was requested and not obtained, with the reason. The request
never changes an exit code by itself, and ``--require-end-to-end`` is not
relaxed by it: the gate reads the proof scope of the reported result, whichever
one that is. A ``--no-formal`` run runs no Lean and attempts no proof: the
default request does not apply to it, and an explicit ``--prove-target-derivative``
is kept in ``report.json`` only as a record with ``attempted: false``, with no line
in the report or on stderr.

The separate fixed-time-interval and replay-fixed-time-interval commands emit
the declared-experiment interval record as JSON. Their exit ``0``
means calculation/replay and serialization completed, never formal verification
or authenticated sampling assumptions. They use exit ``2`` for invalid or
unsupported input/I/O and ``14`` for a resource limit. No population-verification,
CLT, efficiency, or anytime verdict is issued by these commands.
"""
from __future__ import annotations

import argparse
import json
import shlex
import sys
import textwrap
from pathlib import Path
from typing import Any

from .formal.scope import ScopeError
from .formal.scope import require as require_scope
from .pipeline import Verdict, run
from .report import to_json, to_markdown
from .spec import SUPPORTED_ESTIMANDS, SUPPORTED_MODELS, ProblemSpec, SpecError, decode_spec_json

# derive-report exit codes are banded; fixed-time commands have the separate
# command-specific statuses documented above and in their --help text.
# The following band is the contract a population-verification CI gate reads:
#
#     0        complete  — the kernel accepted a certificate AND it certifies
#                          the candidate (certification_basis COMPILED_DERIVATIVE
#                          or ESTIMAND_TEMPLATE)
#     10 – 19  incomplete — nothing failed, but nothing was completely proved
#     20 – 29  failure    — refuted, rejected, or asked for and not delivered
#     30 – 39  fault      — the system contradicted itself; do not use the result
#     40 – 49  adjudicated — a verdict about the TARGET on the declared model,
#                          decided before any candidate existed:
#                          40 NOT_IDENTIFIED (replayed witness), 44
#                          WITNESS_REPLAY_FAILED (fail-closed)
#
# 0 means the kernel accepted a certificate that certifies the candidate
# (certification_basis COMPILED_DERIVATIVE or ESTIMAND_TEMPLATE). It reaches the
# declared estimand itself only when functional_derivative_lean says so; that is
# what --require-end-to-end gates (23). An accepted artifact that certifies
# nothing (certification_basis NONE) exits 12, so a CI gate reading only the
# status cannot confuse the two: the distinction `formal.scope` exists to keep.
#
# 12 is an *incompleteness*, not a failure: the kernel did accept a
# real theorem about this exact candidate and the numerical layers did pass, so
# it sits one notch above NUMERICALLY_VERIFIED_ONLY (10) rather than beside a
# refutation. A caller who needs the whole chain says so with
# --require-end-to-end and gets 23, in the failure band, because then the thing
# they asked for was not delivered.
_EXIT = {
    Verdict.FORMALLY_VERIFIED: 0,
    Verdict.NUMERICALLY_VERIFIED_ONLY: 10,
    Verdict.FORMAL_VERIFICATION_UNSUPPORTED: 11,
    Verdict.FORMAL_PROOF_FAILED: 20,
    Verdict.NUMERICAL_VERIFICATION_FAILED: 21,
    Verdict.DERIVATION_FAILED: 22,
    Verdict.INCONSISTENT_VERIFICATION_RESULTS: 30,
}

#: The kernel accepted a proof about this exact candidate, but at least one link
#: between that proof and "φ is the EIF of the declared estimand" is
#: undischarged. Not a failure: the gate was only partly satisfied.
_EXIT_PARTIAL_CERTIFICATE = 12

#: A resource the package should ship is absent. Not a usage error (2) and not
#: a statement about any candidate: the installation is incomplete.
_EXIT_MISSING_RESOURCE = 13

#: --require-end-to-end was given and what it asks for was not delivered:
#: either the candidate was not certified at all, or Lean did not additionally
#: prove Ψ → DΨ — over the declared model (`PROVED_DECLARED_MODEL`), or, for a
#: nonparametric model with the target-derivative headline statement-bound, relative to
#: the bounded-score affine paths dP_t = (1 + t g) dP
#: (`PROVED_BOUNDED_SCORE_PATH_CLASS`), or, for a restricted model with a kernel-
#: accepted `--target-derivative-proof` or `--target-derivative-proof-assist`
#: proof, relative to those paths inside the model
#: (`PROVED_BOUNDED_SCORE_PATH_CLASS_IN_MODEL`) -- the last one only together with
#: `--accept-in-model-path-class`, because maximality of that path class is not proved.
#: The flag is the only way to demand any of them: the end-to-end scope is requested by
#: default but never required for the verdict.
_EXIT_END_TO_END_REQUIRED = 23

#: The Lean run did not finish: a budget expired or the OS killed it, so
#: nothing was established in either direction.
#:
#: Outside `_EXIT`, whose entries are fixed verdict for verdict. 14 sits in the
#: informational band beside 11 (no route encoded) and 12 (a partial
#: certificate), not in the 20s: an unfinished Lean run is not a failure of the
#: candidate. 13 is reserved for a missing package resource.
_EXIT_FORMAL_NOT_COMPLETED = 14

#: Output gate: REQUIRED_CHECKS_INCOMPLETE -- a
#: required check did not complete, so no candidate was released. In the failure
#: band (20-29, "asked for and not delivered"), never beside 10/11, because no
#: answer was delivered; it is not a refutation (21) either.
#: Outside `_EXIT`, as 14 is: its entries are pinned.
_EXIT_REQUIRED_CHECKS_INCOMPLETE = 24
_EXIT_GUARDED = {
    Verdict.REQUIRED_CHECKS_INCOMPLETE: _EXIT_REQUIRED_CHECKS_INCOMPLETE,
}


#: Shared by ``derive-report``, ``execute`` and ``execute-request``.
_PROVE_TARGET_DERIVATIVE_HELP = (
    "request the joined theorem: besides certifying the candidate relative to "
    "the compiled derivative, Lean also proves that the declared target has "
    "that derivative along bounded-score affine paths dP_t = (1 + t g) dP. "
    "Where the joined route does not apply or "
    "its proof is not accepted, the run reports exactly the result of "
    "--no-prove-target-derivative (same verdict, certificate and exit code) and adds a "
    "line saying the proof was requested and not obtained, with the reason. A --no-formal "
    "run attempts no proof and adds no such line (an explicit request is kept in the JSON "
    "record only, as attempted: false). "
    "Scalar specifications only; not combinable with proposals or a provider.")


def _is_withheld(report: Any) -> bool:
    """Whether a result (object or its ``to_dict`` record) withheld its candidate.

    Reads only the public ``candidate_withheld`` record, never a private payload.
    """
    if isinstance(report, dict):
        return bool(report.get("candidate_withheld"))
    return bool(getattr(report, "candidate_withheld", None))


def _withheld_exit(code: int, withheld: bool) -> int:
    """The exit a result with a withheld candidate may use.

    A run that released no candidate must never exit 0/10/11/12/14 ("verified",
    "no route", "partial certificate", "lean did not finish"): those read as a
    delivered answer or a neutral refusal. Anything below the failure band
    becomes ``_EXIT_REQUIRED_CHECKS_INCOMPLETE`` (24); exits already in the
    failure band (a refutation such as 21, 20, 22, 30, 40, 44) are unchanged.
    """
    return _EXIT_REQUIRED_CHECKS_INCOMPLETE if withheld and code < 20 else code

#: A certificate exists but its scope is missing or malformed. Printing a
#: verdict with no statement of what it covers is the one thing this command
#: must never do, so an unknown scope is a fault rather than an omission.
_EXIT_SCOPE_UNAVAILABLE = 31

#: Adjudicated outcomes (:data:`autoeif.adjudication.EXIT_CODES`).
#: Outside `_EXIT`, as 14 is: its entries are pinned. 40 is a refusal of the TARGET with an exactly replayed witness, a
#: statement about the declared model rather than about any candidate; 44 is
#: the fail-closed fault of a witness that did not replay.
_EXIT_NOT_IDENTIFIED = 40
_EXIT_WITNESS_REPLAY_FAILED = 44
_EXIT_ADJUDICATED = {
    Verdict.NOT_IDENTIFIED: _EXIT_NOT_IDENTIFIED,
    Verdict.WITNESS_REPLAY_FAILED: _EXIT_WITNESS_REPLAY_FAILED,
}

#: Short labels for the scope dimensions, for the terminal digest. No
#: internal spaces: the digest is wrapped by `textwrap`, which would otherwise
#: split a label across two lines. The prose lives in `formal.scope` and is
#: never paraphrased here.
_CHAIN_LABELS = (
    ("symbolic_derivative", "Ψ→DΨ-core-step"),
    ("symbolic_derivative_numeric_check", "numeric"),
    ("candidate_representation", "represents-dΨ"),
    ("tangent_connection", "T"),
    ("candidate_membership", "φ∈T"),
    ("axiom_audit", "axioms"),
    ("functional_derivative_lean", "Ψ→DΨ-in-Lean"),
    ("lean_typechecked", "statement-bound"),
)


def _scope_summary(scope, *, exit_code: int, required: bool,
                   accepted: bool = True) -> str:
    """The proof-scope block as it appears in a terminal.

    Compact on purpose: the headline, the chain in one digest line, and every
    undischarged link spelled out. A reader must be able to learn what was NOT
    established without opening the Lean file or the Markdown report.

    ``accepted`` is whether the kernel actually accepted the artifact. When it
    did not, `scope.headline()` is not used at all: every one of its sentences
    opens "The Lean kernel accepted …", which would be false. The route's scope
    is still shown, labelled as what the attempt WOULD have established.
    """
    width = 76
    if accepted:
        out = ["", "[proof scope] what the Lean certificate establishes"]
        out += textwrap.wrap(scope.headline(), width,
                             initial_indent="  ", subsequent_indent="  ")
    else:
        out = ["", "[proof scope] no certificate was accepted by the kernel"]
        out += textwrap.wrap(
            "The scope below is what the attempted route WOULD have "
            "established. Nothing was proved by this run.",
            width, initial_indent="  ", subsequent_indent="  ")

    digest = "  ".join(f"{label}={getattr(scope, name)}"
                       for name, label in _CHAIN_LABELS)
    out += textwrap.wrap(digest, width, break_on_hyphens=False,
                         break_long_words=False,
                         initial_indent="  chain: ", subsequent_indent="         ")

    # `undischarged` lists every dimension not at its STRONGEST state, which is
    # not the same question as whether the candidate was certified: a certified
    # run still reports `tangent_connection=DECLARED` (a modelling input, not a
    # theorem) and `functional_derivative_lean=NONE` (no end-to-end certificate
    # was obtained; the end-to-end proof is not required for the verdict). The two cases
    # therefore get different labels; neither is softened.
    undischarged = scope.undischarged()
    if undischarged and accepted and scope.certification_basis != "NONE":
        out.append("  open items, but the candidate IS certified relative to "
                   + ("the compiled derivative:"
                      if scope.certification_basis == "COMPILED_DERIVATIVE" else
                      "the estimand-template derivative (no compiled derivative "
                      "exists on this route):"))
        for item in undischarged:
            out += textwrap.wrap(item, width,
                                 initial_indent="    - ", subsequent_indent="      ")
    elif undischarged:
        out.append("  open — NOT established by the kernel:")
        for item in undischarged:
            out += textwrap.wrap(item, width,
                                 initial_indent="    - ", subsequent_indent="      ")
    else:
        out.append("  nothing is open.")

    for note in scope.notes:
        out += textwrap.wrap(note, width,
                             initial_indent="    note: ", subsequent_indent="          ")

    if exit_code == _EXIT_PARTIAL_CERTIFICATE:
        out.append(f"  exit {exit_code}: the kernel accepted an artifact, but "
                   f"the candidate was NOT")
        out.append("           certified even relative to the compiled "
                   "derivative. Pass")
        out.append("           --require-end-to-end to make this a CI failure "
                   "instead.")
    elif exit_code == _EXIT_END_TO_END_REQUIRED:
        out.append(f"  exit {exit_code}: --require-end-to-end was given and Lean "
                   f"did not additionally")
        out.append("           prove Ψ → DΨ over the declared model, nor (with "
                   "the statement bound, on")
        out.append("           the full nonparametric tangent space) relative "
                   "to the bounded-score")
        out.append("           affine paths dP_t = (1 + t g) dP, nor (through "
                   "--target-derivative-proof or")
        out.append("           --target-derivative-proof-assist, for a restricted "
                   "model) relative to those")
        out.append("           paths inside the model (or the candidate was not "
                   "certified at all).")
        if getattr(scope, "end_to_end_relative_to_bounded_score_paths_in_model", False):
            out.append(f"           This run's scope is {scope.functional_derivative_lean}: "
                       "maximality of the path class")
            out.append("           is not proved, so the plain flag does not accept it; add "
                       "--accept-in-model-path-class.")
    elif exit_code == 0 and required and getattr(
            scope, "end_to_end_relative_to_bounded_score_paths", False):
        out.append("  exit 0: as --require-end-to-end demanded, Lean also "
                   "proved from Ψ itself that")
        out.append("          φ is the EIF of Ψ relative to the bounded-score "
                   "affine paths")
        out.append("          dP_t = (1 + t g) dP, whose scores are dense in "
                   "L2_0(P), under the")
        out.append("          certificate's hypotheses. Other paths (same-score "
                   "non-affine, unbounded-")
        out.append("          score, general QMD) and restricted models are not "
                   "covered.")
    elif exit_code == 0 and required and getattr(
            scope, "end_to_end_relative_to_bounded_score_paths_in_model", False):
        out.append("  exit 0: as --require-end-to-end --accept-in-model-path-class demanded, "
                   "a kernel-checked proof (proof_body: proposal)")
        out.append("          of the target-derivative theorem shows that φ is the EIF "
                   "of Ψ relative to the")
        out.append("          bounded-score affine paths dP_t = (1 + t g) dP that stay "
                   "INSIDE the declared")
        out.append("          model, under the certificate's hypotheses. Maximality of "
                   "that path class is not")
        out.append("          proved; other paths and general QMD paths are not covered.")
    elif exit_code == 0 and required:
        out.append("  exit 0: Lean also proved Ψ → DΨ over the declared model, "
                   "as")
        out.append("          --require-end-to-end demanded.")
    return "\n".join(out)


def _load_spec(path: str | None, inline: str | None) -> ProblemSpec:
    """Parse AND validate, so every rejection reaches the user the same way.

    ``from_dict`` catches what one field can decide on its own — an unknown
    estimand kind, a malformed model. ``validate`` catches what only the whole
    specification can decide, such as an estimand naming a coordinate the model
    does not observe. Validating here gives both kinds of rejection the same
    ``error: ...`` path. ``pipeline.run`` still validates for callers that
    build a spec themselves; the check is idempotent.
    """
    if inline:
        data = decode_spec_json(inline)
    elif path:
        text = Path(path).read_text(encoding="utf-8")
        data = decode_spec_json(text)
    else:
        raise SpecError("provide --spec <file.json> or --spec-json '<json>'")
    spec = ProblemSpec.from_dict(data)
    spec.validate()
    return spec


def _raw_spec_dict(path: str | None, inline: str | None) -> Any:
    """The decoded JSON of a specification, for display only (``None`` if unreadable)."""
    try:
        text = inline if inline else Path(path).read_text(encoding="utf-8")  # type: ignore[arg-type]
        return decode_spec_json(text)
    except (SpecError, OSError, TypeError):
        return None


def _plain_reading(raw: Any) -> str:
    """The deterministic plain-English reading of a decoded specification (the text ``explain-spec`` prints)."""
    from .spec_english import render_spec

    return render_spec(raw)


def _cmd_explain_spec(args: argparse.Namespace) -> int:
    """Print the deterministic plain-English rendering of a typed specification."""
    from .spec_english import render_spec

    path = args.spec_file or args.spec
    try:
        if not (path or args.spec_json):
            raise SpecError("provide <spec.json>, --spec <file.json> or --spec-json '<json>'")
        if args.spec_json:
            data = decode_spec_json(args.spec_json)
        else:
            data = decode_spec_json(Path(path).read_text(encoding="utf-8"))
        print(render_spec(data), end="")
    except (SpecError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


def _cmd_matrix_report(args: argparse.Namespace, spec: ProblemSpec) -> int:
    """Matrix view onto the shared component pipeline and joint checker."""
    from .matrix_pipeline import run_matrix
    from .numeric import default_laws

    gaussian = spec.model.kind == "gaussian_fixed_rank"
    point_path = getattr(args, "gaussian_point", None)
    if point_path and not gaussian:
        print("--gaussian-point requires the explicit gaussian_fixed_rank model.", file=sys.stderr)
        return 2
    if not gaussian and len(spec.model.observation) > 3:
        print("the command-line matrix route checks at most three observation "
              "coordinates (its built-in finite test laws grow as 3^k); for more, call "
              "run_matrix(spec, laws=...) from Python with explicit bounded finite laws.",
              file=sys.stderr)
        return 2
    if args.pdf or getattr(args, "theorem", False):
        print("matrix PDF/theorem rendering is not supported; use JSON/Markdown and "
              "the optional numerical replay bundle. No joint Lean theorem is supplied.",
              file=sys.stderr)
        return 2
    out_dir = Path(args.out_dir)
    if gaussian:
        from .gaussian_fixed_rank import GaussianMeanPoint

        try:
            if not point_path:
                raise ValueError("Gaussian matrix checks require --gaussian-point FILE; "
                                 "the unknown mean is not a known model parameter")
            point_data = decode_spec_json(Path(point_path).read_text(encoding="utf-8"))
            if not isinstance(point_data, dict) or set(point_data) != {"mean"}:
                raise ValueError("Gaussian point must contain exactly the mean matrix")
            point = GaussianMeanPoint(point_data["mean"])
        except (OSError, SpecError, ValueError, TypeError) as exc:
            print(f"Gaussian evaluation point: {exc}", file=sys.stderr)
            return 2
        result = run_matrix(spec, gaussian_point=point, artifact_dir=out_dir / "components")
    else:
        result = run_matrix(spec, laws=default_laws(spec), artifact_dir=out_dir / "components")
    payload = result.to_dict()
    markdown = result.to_markdown()
    withheld_children = [list(index) for index, child in zip(result.ordered_indices, result.components)
                         if _is_withheld(child)]
    if withheld_children:
        # The matrix record already says REQUIRED_CHECKS_INCOMPLETE (or FAIL); say
        # plainly which scalar candidates were withheld (hashes only, no formula).
        markdown += ("\nCandidate withheld for component(s) "
                     + ", ".join(str(index) for index in withheld_children)
                     + ": required checks did not establish an answer "
                     "(see each component's `candidate_withheld`). The matrix result is "
                     "REQUIRED_CHECKS_INCOMPLETE, not an accepted result.\n")
    encoded = json.dumps(payload, indent=2, sort_keys=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.md").write_text(markdown, encoding="utf-8")
    (out_dir / "report.json").write_text(encoded + "\n", encoding="utf-8")
    bundle_unavailable = False
    if args.bundle:
        from .bundle import write_matrix_bundle

        try:
            write_matrix_bundle(result, out_dir)
        except ValueError as exc:
            print(f"matrix numerical replay bundle unavailable: {exc}", file=sys.stderr)
            bundle_unavailable = True
    print(markdown if args.format == "markdown" else encoded)
    evidence = "exact Gaussian moment/score-span" if gaussian else "finite-law numerical"
    print(f"[written: {out_dir}/report.md, {out_dir}/report.json; "
          f"matrix {evidence} evidence only, no joint Lean certificate]", file=sys.stderr)
    code = _EXIT.get(result.verdict, _EXIT_GUARDED.get(result.verdict, 1))
    if withheld_children:
        # Any withheld child makes the whole matrix incomplete, unless the matrix
        # is already a refutation/fault (21, 22 ...), which keeps its exit.
        code = _withheld_exit(code, True)
        print(f"[{Verdict.REQUIRED_CHECKS_INCOMPLETE}: candidate withheld for component(s) "
              f"{withheld_children}; exit {code}]", file=sys.stderr)
    if getattr(args, "require_end_to_end", False) and code in (10, 11):
        print("--require-end-to-end cannot be satisfied by this numerical matrix route.",
              file=sys.stderr)
        code = _EXIT_END_TO_END_REQUIRED
    if bundle_unavailable and code == 10:
        # Export failed, but do not replace a scientific FAIL/ERROR/UNSUPPORTED
        # or a stronger-proof-required result with a usage code.
        code = 2
    return code


def _assist_provider(args: argparse.Namespace) -> "tuple[Any, int] | int":
    """The proposer and proposal budget of ``--assist``, or a usage exit (2).

    Never echoes a configuration value: the file names only WHERE an API key
    is read, and the key is read at request time by the provider itself.
    """
    path = getattr(args, "assist_provider_config", None)
    budget = getattr(args, "max_proposals", None)
    if not getattr(args, "assist", False):
        if path is not None or budget is not None or getattr(args, "simplify", False):
            print("error: --assist-provider-config, --max-proposals and --simplify require --assist",
                  file=sys.stderr)
            return 2
        return None, 0
    budget = 2 if budget is None else budget
    if not 0 <= budget <= 4:
        print("error: --max-proposals must be in 0..4", file=sys.stderr)
        return 2
    if not path:
        print("error: --assist requires --assist-provider-config FILE", file=sys.stderr)
        return 2
    if getattr(args, "gaussian_point", None):
        print("error: --assist applies to scalar specifications only, not --gaussian-point",
              file=sys.stderr)
        return 2
    from .execution_cli import _provider
    from .runtime_providers import ProviderConfigKeyError, ProviderNotRun, ProviderTransportError

    try:
        return _provider(path, "deterministic-first"), budget
    except (ProviderNotRun, ProviderTransportError, ProviderConfigKeyError) as exc:
        print(f"error: assist provider configuration refused: {exc}", file=sys.stderr)
    except (ValueError, TypeError, KeyError, OSError) as exc:
        print(f"error: assist provider configuration unreadable ({type(exc).__name__})",
              file=sys.stderr)
    return 2


def _proof_loop_options(args: argparse.Namespace, provider: Any) -> "Any | int":
    """The ``LoopOptions`` of ``--target-derivative-proof-assist``, ``None`` when the flag is absent, or a
    usage exit (2). Never echoes a configuration value."""
    asked = bool(getattr(args, "target_derivative_proof_assist", False))
    rounds, wall = getattr(args, "max_proof_rounds", None), getattr(args, "proof_loop_wall_s", None)
    if not asked:
        if rounds is not None or wall is not None:
            print("error: --max-proof-rounds and --proof-loop-wall-s require --target-derivative-proof-assist",
                  file=sys.stderr)
            return 2
        return None
    if provider is None:
        print("error: --target-derivative-proof-assist requires --assist and --assist-provider-config FILE "
              "(the provider the proof is asked of)", file=sys.stderr)
        return 2
    if getattr(args, "prove_target_derivative", False) or getattr(args, "target_derivative_proof", None):
        print("error: --target-derivative-proof-assist cannot be combined with --prove-target-derivative or "
              "--target-derivative-proof (use one route at a time)", file=sys.stderr)
        return 2
    from .proof_task.loop import DEFAULT_ROUNDS, DEFAULT_WALL_S, LoopOptions, LoopOptionsError

    try:
        options = LoopOptions(max_rounds=DEFAULT_ROUNDS if rounds is None else rounds,
                              wall_s=DEFAULT_WALL_S if wall is None else wall).validate()
    except LoopOptionsError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    max_calls = getattr(getattr(provider, "config", None), "max_calls", None)
    if isinstance(max_calls, int) and max_calls < options.max_rounds:
        print(f"warning: the provider configuration allows max_calls={max_calls}, fewer than "
              f"--max-proof-rounds {options.max_rounds}; the loop stops when the call cap is reached "
              "(raise max_calls in the provider file)", file=sys.stderr)
    return options


def _cmd_derive_report(args: argparse.Namespace) -> int:
    spec_dict_override = None
    audit_records: list[dict[str, Any]] = []
    assist = _assist_provider(args)
    if isinstance(assist, int):
        return assist
    provider, max_proposals = assist
    # Tri-state: True (`--prove-target-derivative`), False (`--no-prove-target-derivative`) or None (the
    # default, which requests the joined theorem wherever it can be requested without conflicting with
    # another option; see `implicit_request` below). Only an EXPLICIT request is a usage error in a
    # combination that cannot serve it.
    request_target = bool(getattr(args, "prove_target_derivative", None))
    implicit_request = getattr(args, "prove_target_derivative", None) is None
    if request_target and provider is not None:
        # The proposer checks a candidate or a proof body against the frozen
        # DEFAULT theorem; the joined theorem is a different statement.
        print("error: --prove-target-derivative cannot be combined with --assist",
              file=sys.stderr)
        return 2
    loop_options = _proof_loop_options(args, provider)
    if isinstance(loop_options, int):
        return loop_options
    target_proof = getattr(args, "target_derivative_proof", None)
    if target_proof and (provider is not None or request_target):
        print("error: --target-derivative-proof cannot be combined with --assist or "
              "--prove-target-derivative", file=sys.stderr)
        return 2
    if target_proof and not Path(target_proof).is_file():
        print(f"error: --target-derivative-proof: no such file: {target_proof}", file=sys.stderr)
        return 2
    if getattr(args, "ask", None):
        # English in. The translation is proposed by a model, validated by the
        # same typed parser a hand-written file goes through, and shown to the
        # user before anything is derived. Nothing downstream can tell the
        # difference, which is the point: the trust boundary is the parser.
        args.text, args.text_file, args.kind = args.ask, None, None
        got = _translate(args)
        if got is _PROMPT_PRINTED:
            # `--ask ... --print-prompt` is the offline route reached from this
            # command: the prompt is the deliverable, so stop here, successfully.
            return 0
        if got is None:
            return 2
        spec, spec_dict_override, translator = got
        accepted = _confirm(spec, args.ask, translator, args.yes,
                            audit=_audit_for_args(spec, args.ask, args),
                            accept_semantic_risk=args.accept_semantic_risk,
                            audit_records=audit_records, spec_dict=spec_dict_override)
        _record_repairs(args, audit_records)
        _write_semantic_record(Path(args.out_dir) / "semantic_audit.json", audit_records)
        if not accepted:
            print("not accepted; nothing derived", file=sys.stderr)
            return 3
    else:
        try:
            spec = _load_spec(args.spec, args.spec_json)
        except (SpecError, json.JSONDecodeError, OSError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2

        # An ordinary translated file keeps its source in a separate durable
        # record. Re-audit the actual loaded Spec; old status/confirmation and
        # ignored `_comment` text never authorize a new derivation.
        if args.spec:
            sidecar = Path(args.spec).with_suffix(".semantic-audit.json")
            if sidecar.exists():
                try:
                    previous = decode_spec_json(sidecar.read_text(encoding="utf-8"))
                    source = previous["source_text"]
                    if not isinstance(source, str) or not source.strip():
                        raise ValueError("missing original source description")
                except (OSError, SpecError, ValueError, KeyError, TypeError) as exc:
                    print(f"semantic source record rejected: {exc}", file=sys.stderr)
                    return 2
                accepted = _confirm(spec, source, "saved translated source", args.yes,
                                    audit=_audit_for_args(spec, source, args),
                                    accept_semantic_risk=args.accept_semantic_risk,
                                    audit_records=audit_records,
                                    spec_dict=_raw_spec_dict(args.spec, args.spec_json))
                _write_semantic_record(Path(args.out_dir) / "semantic_audit.json", audit_records)
                if not accepted:
                    print("not accepted; nothing derived", file=sys.stderr)
                    return 3

    if getattr(args, "gaussian_point", None) and spec.model.kind != "gaussian_fixed_rank":
        print("--gaussian-point requires the explicit gaussian_fixed_rank model.", file=sys.stderr)
        return 2
    if spec.estimand.kind == "expression":
        from .target import target_shape

        if target_shape(spec.estimand.params["program"]):
            if provider is not None:
                print("error: --assist applies to scalar specifications only", file=sys.stderr)
                return 2
            if loop_options is not None:
                print("error: --target-derivative-proof-assist applies to scalar specifications only",
                      file=sys.stderr)
                return 2
            if request_target or target_proof:
                print("error: --prove-target-derivative and --target-derivative-proof apply to "
                      "scalar specifications only; the matrix route supplies no joint Lean theorem",
                      file=sys.stderr)
                return 2
            return _cmd_matrix_report(args, spec)

    out_dir = Path(args.out_dir)
    execution = None
    if (implicit_request and provider is None and loop_options is None and not target_proof
            and not args.no_formal):
        # The default: the joined theorem where its route delivers it, otherwise the default result
        # unchanged (same verdict, certificate and exit code) plus the record "not obtained". A
        # --no-formal run attempts no proof, so the default request does not apply to it.
        request_target = True
    if provider is None and request_target:
        # Try the joined theorem; otherwise the default result, unchanged, with
        # a record that the proof was requested and not obtained (on a --no-formal
        # run nothing is attempted: the record carries attempted: false and is not shown).
        from .target_derivative_request import run_requesting_target_derivative

        result = run_requesting_target_derivative(
            spec,
            artifact_dir=out_dir / "lean",
            skip_formal=args.no_formal,
        )
    elif provider is None:
        result = run(
            spec,
            artifact_dir=out_dir / "lean",
            skip_formal=args.no_formal,
        )
        if target_proof:
            # The default result, exactly as without the option, then the proof of the
            # frozen target-derivative theorem: accepted only by the Lean kernel (see
            # `autoeif.proof_task.apply`); otherwise the default result stands.
            from .proof_task.apply import apply_target_derivative_proof

            result = apply_target_derivative_proof(result, spec, target_proof, out_dir=out_dir)
    else:
        # The deterministic run first; the proposer is asked only when it does
        # not end in a certificate, and a proposal replaces it only when the
        # unchanged checks and the Lean kernel certify it (execution._certified).
        # Everything below reports the selected result with the unchanged rules.
        from .execution import execute

        if args.no_formal:
            print("[--assist with --no-formal: no proposal can be certified, so none "
                  "can be accepted; the deterministic result is reported]", file=sys.stderr)
        if loop_options is not None and args.no_formal:
            print("[--target-derivative-proof-assist with --no-formal: no proof can be checked, so no model is "
                  "asked for one]", file=sys.stderr)
        execution = execute(spec, mode="deterministic-first", provider=provider,
                            artifact_dir=out_dir / "lean", skip_formal=args.no_formal,
                            max_proposals=max_proposals,
                            simplify=bool(getattr(args, "simplify", False)),
                            **({"target_derivative_proof_assist": loop_options} if loop_options is not None else {}))
        result = execution.selected

    from .next_steps import set_context as _set_report_context

    _set_report_context(result, spec_path="" if getattr(args, "ask", None) else str(args.spec or ""),
                        from_text=bool(getattr(args, "ask", None)), assist=provider is not None,
                        simplify=bool(getattr(args, "simplify", False)))
    # What a certificate covers has to be known BEFORE a verdict is printed.
    # `require` raises on a missing or malformed scope rather than letting the
    # run report a bare verdict, which would be exactly the "kernel accepted ⇒
    # the EIF was proved" reading this command exists to stop. A run with no
    # certificate at all (--no-formal, or no encoded route) has nothing to
    # scope and is reported normally.
    scope = None
    if result.formal is not None or result.verdict == Verdict.FORMALLY_VERIFIED:
        try:
            scope = require_scope(getattr(result, "proof_scope", None))
        except ScopeError as exc:
            print(f"error: {exc}", file=sys.stderr)
            print("refusing to report this run: a certificate exists but what "
                  "it establishes could not be determined.", file=sys.stderr)
            return _EXIT_SCOPE_UNAVAILABLE

    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        md = to_markdown(result)
        js = to_json(result)
    except ScopeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return _EXIT_SCOPE_UNAVAILABLE
    label = None
    _tdr = getattr(result, "target_derivative_request", None)
    if (target_proof and isinstance(_tdr, dict) and _tdr.get("origin") == "proof_task"
            and _tdr.get("status") == "OBTAINED"):
        # `proof_body: proposal`: label the report like any other assisted result.
        from .assist_provenance import block, label_report

        md, js = label_report(md, js, block("target_derivative_proof", None))
    if execution is not None:
        # Provenance block of the selected result; label_report changes the
        # report only when it is assisted (a proposal produced some item).
        from .assist_provenance import block_of, label_report

        label = block_of(execution.to_dict())
        md, js = label_report(md, js, label)
        if execution.simplified is not None:
            from .execution_cli import _note_simplified

            _note_simplified({"simplified": execution.to_dict()["simplified"]})
        md, js = _assist_report_sections(md, js, execution)
    (out_dir / "report.md").write_text(md, encoding="utf-8")
    (out_dir / "report.json").write_text(js, encoding="utf-8")

    written = [f"{out_dir}/report.md", f"{out_dir}/report.json"]
    if args.bundle:
        from .bundle import write_bundle

        if spec_dict_override is not None:
            data = spec_dict_override
        else:
            try:
                data = json.loads(Path(args.spec).read_text()) if args.spec else \
                    json.loads(args.spec_json)
            except Exception:
                data = None
        manifest = write_bundle(
            result, out_dir, spec_dict=data, pdf=args.pdf, provenance=label,
            theorem=bool(args.pdf or getattr(args, "theorem", False)),
            report_extra=(None if execution is None else
                          lambda md, js: _assist_report_sections(md, js, execution)))
        written.append(f"{out_dir}/ (bundle: manifest.json, REPRODUCE.md, "
                       f"certificate.lean, verify_bundle.sh, SHA256SUMS, …)")
        print(f"[bundle verdict {manifest.verdict}; candidate "
              f"{manifest.candidate_sha256[:12]}…]", file=sys.stderr)
    elif args.pdf:
        from .report_pdf import PdfUnavailable, render_pdf

        try:
            pdf = render_pdf(result, out_dir / "report.pdf")
            written.append(str(pdf))
        except PdfUnavailable as exc:
            # Never fail the verification because typesetting is unavailable —
            # the verdict is what matters; the PDF is presentation.
            print(f"warning: PDF not produced: {exc}", file=sys.stderr)

    if getattr(args, "theorem", False) and not args.bundle:
        # Independent of --pdf: the two documents answer different questions,
        # and a reader who wants the theorem usually does not want the audit.
        from .report_pdf import PdfUnavailable
        from .theorem_pdf import render_theorem_pdf

        try:
            th = render_theorem_pdf(result, out_dir / "theorem.pdf")
            written.append(str(th))
        except PdfUnavailable as exc:
            print(f"warning: theorem PDF not produced: {exc}", file=sys.stderr)

    print(md if args.format == "markdown" else js)

    required = bool(getattr(args, "require_end_to_end", False))
    code = _EXIT.get(result.verdict, 1)
    if result.verdict == Verdict.FORMAL_VERIFICATION_NOT_COMPLETED:
        code = _EXIT_FORMAL_NOT_COMPLETED
        print(f"[lean run did not complete: "
              f"{result.formal_not_completed_reason}; nothing was established "
              f"in either direction]", file=sys.stderr)
    if result.verdict in _EXIT_GUARDED:
        code = _EXIT_GUARDED[result.verdict]
        print(f"[{result.verdict}: no candidate is released on this run; see "
              f"'candidate_withheld' and 'output_gate' in the report]", file=sys.stderr)
    if result.verdict in _EXIT_ADJUDICATED:
        code = _EXIT_ADJUDICATED[result.verdict]
        adjudication = getattr(result, "adjudication", None) or {}
        print(f"[adjudicated before any candidate: {result.verdict}; "
              f"{adjudication.get('structural_reason', '')}]", file=sys.stderr)
    if _is_withheld(result):
        # Output gate: whatever the verdict says (FORMAL_VERIFICATION_NOT_COMPLETED
        # 14, FORMAL_VERIFICATION_UNSUPPORTED 11 ...), no candidate was released,
        # so the exit cannot be in the "delivered or neutral" band. Refutations
        # (>= 20) keep their exit.
        released = code
        code = _withheld_exit(code, True)
        if result.verdict not in _EXIT_GUARDED:
            reasons = ", ".join(result.candidate_withheld.get("reason_codes", ()))
            print(f"[candidate withheld ({reasons}); verdict {result.verdict}"
                  + (f", exit {released} -> {code}" if code != released else f", exit {code}")
                  + "]", file=sys.stderr)
    if code == 0 and scope is not None:
        # Two independent gates. The first is the core decision: was the
        # candidate certified at all (certification_basis not NONE)? The second
        # is the end-to-end scope, requested by default and required only by
        # `--require-end-to-end` (docs/trust-model.md).
        if scope.certification_basis == "NONE":
            code = _EXIT_END_TO_END_REQUIRED if required else _EXIT_PARTIAL_CERTIFICATE
        elif required and not (
                scope.functional_derivative_lean == "PROVED_DECLARED_MODEL"
                # Also accepted: Lean proved from Ψ itself that the candidate is
                # the EIF of Ψ relative to the bounded-score affine paths, on
                # the full nonparametric tangent space, with the statement bound.
                or scope.end_to_end_relative_to_bounded_score_paths
                # Or, through a kernel-accepted target-derivative proof task
                # (`--target-derivative-proof`), relative to the bounded-score affine
                # paths proved to stay inside a restricted model -- ONLY with the
                # separate flag `--accept-in-model-path-class`: the path class
                # is proved to lie in the model, its maximality is not.
                or (scope.end_to_end_relative_to_bounded_score_paths_in_model
                    and bool(getattr(args, "accept_in_model_path_class", False)))):
            code = _EXIT_END_TO_END_REQUIRED
            if scope.end_to_end_relative_to_bounded_score_paths_in_model:
                print(f"[--require-end-to-end: scope {scope.functional_derivative_lean} is not accepted "
                      "by the plain flag. It states the result relative to the bounded-score affine "
                      "paths proved to stay INSIDE the declared model; maximality of that path class is "
                      "not proved. Add --accept-in-model-path-class to accept exactly that statement.]",
                      file=sys.stderr)

    if scope is not None:
        # stderr, so `--format json` still pipes clean JSON into jq while a
        # person at a terminal sees the scope right under the report.
        print(_scope_summary(scope, exit_code=code, required=required,
                             accepted=bool(getattr(result.formal, "ok", False))),
              file=sys.stderr)
    target_request = getattr(result, "target_derivative_request", None)
    if target_request:
        from .target_derivative_request import rendered_record, terminal_line

        if rendered_record(result):
            # Not for a verdict decided before any candidate existed.
            line = terminal_line(target_request)
            if line:
                print(line, file=sys.stderr)
        if required:
            # The gate above read the scope of the REPORTED result. The request
            # neither relaxes it nor tightens it.
            print(f"[--require-end-to-end is not relaxed by {target_request.get('option', '--prove-target-derivative')}: "
                  + ("the result reported is the default pipeline's, and the gate judged it "
                     "exactly as without the request" if target_request.get("fallback") else
                     "the gate judged the scope value the joined theorem recorded")
                  + f"; exit {code}]", file=sys.stderr)
    if execution is not None:
        written += _write_assist_records(execution, provider, spec, out_dir)
    print("\n[written: " + ", ".join(written) + "]", file=sys.stderr)
    return code


def _assist_report_sections(md: str, js: str, execution: Any) -> tuple[str, str]:
    """``--assist``: the Simplify record and the rejected-request section, in report order.

    The same text is written to ``report.md`` / ``report.json`` with and without
    ``--bundle``.
    """
    if execution.simplified is not None:
        md, js = _simplified_report(md, js, execution.to_dict()["simplified"])
    return _rejections_report(md, js, execution.attempts)


def _rejections_report(md: str, js: str, attempts: Any) -> tuple[str, str]:
    """``--assist``: say so when the provider refused a proposal request (HTTP 4xx/5xx).

    Without this, a refused request looks like a model with nothing to offer.
    Reporting only: the verdict, the accepted proposal and the exit code are
    those of the run, and a run with no refused request is returned unchanged.
    The message is the provider's own, cut to 200 characters; nothing of the
    request is shown. The same hook also lists the proposals that were not
    accepted for their form or size (:func:`_unaccepted_report`).
    """
    from .failure_taxonomy import provider_rejections, rejection_text

    md, js = _unaccepted_report(md, js, attempts)
    rejections = provider_rejections(attempts)
    if not rejections:
        return md, js
    payload = json.loads(js)
    payload["assist_provider_rejections"] = rejections
    js = json.dumps(payload, indent=2, sort_keys=True)
    lines = ["", "## Assisted proposals: requests the provider rejected", ""]
    lines += [f"- Stage `{item['stage']}`: {rejection_text(item)} (reason code `{item['failure_category']}` / "
              f"`{item['failure_detail_code']}`)" for item in rejections]
    lines += ["", "No proposal came from these requests; the result above is not changed by them.", ""]
    return md.rstrip("\n") + "\n" + "\n".join(lines), js


def _unaccepted_report(md: str, js: str, attempts: Any) -> tuple[str, str]:
    """``--assist``: say so when a proposal was refused for its form or size.

    A reply that is not exactly one JSON object (a Markdown fence, text around
    it, not JSON, over the size limit, cut at the output limit) and a request
    that was not sent because its prompt exceeds ``max_prompt_bytes`` are
    listed with their failure codes. Reporting only; a run with none
    of them is returned unchanged.
    """
    from .failure_taxonomy import proposal_refusals

    items = proposal_refusals(attempts)
    if not items:
        return md, js
    payload = json.loads(js)
    payload["assist_proposals_not_accepted"] = items
    js = json.dumps(payload, indent=2, sort_keys=True)
    lines = ["", "## Assisted proposals: not accepted", ""]
    lines += [f"- Stage `{item['stage']}`: {item['meaning']} (reason code `{item['failure_category']}` / "
              f"`{item['failure_detail_code']}`)" for item in items]
    lines += ["", "No proposal was checked from these attempts; the result above is not changed by them.", ""]
    return md.rstrip("\n") + "\n" + "\n".join(lines), js


def _simplified_report(md: str, js: str, simplified: dict[str, Any]) -> tuple[str, str]:
    """``--simplify``: the Simplify record in ``report.json``; a certified shorter
    form is shown in ``report.md`` AFTER the result, never in its place.

    The result above it (formula, verdict, certificate, exit code) is
    AutoEIF's own and stays the result. The shorter form carries its own hash and
    certificate; an uncertified proposal is not shown here (it is in
    ``assist-execution.json``).
    """
    payload = json.loads(js)
    payload["simplified"] = simplified
    js = json.dumps(payload, indent=2, sort_keys=True)
    form = simplified.get("shorter_form")
    if not form:
        return md, js
    kernel = simplified.get("kernel") or {}
    certificate = form.get("certificate") or {}
    provenance = form.get("provenance") or {}
    lines = ["", "## Also certified: shorter form (proposed)", "",
             "A proposer suggested a shorter form of the candidate above. The same Lean "
             "theorem (same compiled derivative, same tangent space) certifies it. The "
             "candidate above remains the result.", "",
             f"- Shorter form ({form['label']}): `{form.get('sympy')}`",
             f"- Its candidate SHA-256: `{form['candidate_sha256']}` ({form['node_count']} IR nodes; "
             f"the result's candidate `{kernel.get('candidate_sha256')}` has "
             f"{form['kernel_node_count']})",
             f"- Certificate: `{certificate.get('artifact_path')}` (SHA-256 "
             f"`{certificate.get('certificate_sha256')}`), basis `{form.get('certification_basis')}`",
             f"- Producers: candidate `{provenance.get('candidate')}`, proof body "
             f"`{provenance.get('proof_body')}` (assisted; count separately)", ""]
    return md.rstrip("\n") + "\n" + "\n".join(lines), js


def _write_assist_records(execution: Any, provider: Any, spec: ProblemSpec,
                          out_dir: Path) -> list[str]:
    """Save the ``--assist`` records; reporting only, never an exit code.

    ``assist-execution.json`` is the execution record ``autoeif execute``
    prints (every attempt, its provider receipt and checked outcome);
    ``assist-records.jsonl`` gets one hashes-only row per proposal attempt.
    Neither contains the API key: the provider reads it only for the request.
    """
    from .assist_records import append, default_path, execution_rows, proposer_of
    from .bundle import spec_record
    from .execution import _sha

    record = execution.to_dict()
    path = out_dir / "assist-execution.json"
    path.write_text(json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n",
                    encoding="utf-8")
    written = [str(path)]
    try:
        rows = execution_rows(record, problem_sha256=_sha(spec_record(spec)),
                              proposer=proposer_of(provider))
        if rows:
            append(default_path(out_dir), rows)
            written.append(str(default_path(out_dir)))
    except (OSError, ValueError, TypeError, KeyError) as exc:
        print(f"warning: assist record not written: {type(exc).__name__}", file=sys.stderr)
    from .failure_taxonomy import (
        proposal_refusals,
        provider_rejections,
        refusal_text,
        rejection_text,
    )

    for item in provider_rejections(execution.attempts):
        print(f"[assist: {item['stage']}: {rejection_text(item)} ({item['failure_category']}/"
              f"{item['failure_detail_code']})]", file=sys.stderr)
    for item in proposal_refusals(execution.attempts):
        print(f"{refusal_text(item)} [stage {item['stage']}]", file=sys.stderr)
    print(f"[assist: {execution.provider_calls} provider call(s); reported result from "
          f"stage {execution.selected_stage!r}; assisted={record['assisted']}; "
          f"status {record['status']}]", file=sys.stderr)
    return written


def _cmd_fixed_time_interval(args: argparse.Namespace) -> int:
    """Serialize a fixed-time interval record; success is not a proof verdict."""
    from .sampling_finite_contract import FiniteHistoryContractError, FiniteHistoryResourceLimit
    from .sampling_fixed_time import fixed_time_interval, replay_fixed_time_report
    from .target import TargetError, _fixed_rational

    try:
        if args.command == "replay-fixed-time-interval":
            saved = decode_spec_json(Path(args.report).read_text(encoding="utf-8"))
            result = replay_fixed_time_report(saved, max_leaves=args.max_leaves)
        else:
            spec = _load_spec(args.spec, None)
            raw = decode_spec_json(Path(args.trajectory).read_text(encoding="utf-8"))
            if type(raw) is not list or any(type(row) is not list or len(row) != 3 for row in raw):
                raise SpecError("trajectory must be a JSON array of role-order triples")
            # Reuse the bounded exact input grammar before passing Fraction/int
            # values to the interval API; floats and bools are never coerced.
            trajectory = tuple(tuple(_fixed_rational(value) for value in row) for row in raw)
            result = fixed_time_interval(spec, trajectory, alpha=_fixed_rational(args.alpha),
                                         max_leaves=args.max_leaves)
        encoded = json.dumps(result.to_dict(), indent=2, sort_keys=True, allow_nan=False)
        print(encoded)
    except FiniteHistoryResourceLimit as exc:
        print(f"error: fixed-time resource limit: {exc}", file=sys.stderr)
        return 14
    except (SpecError, FiniteHistoryContractError, TargetError, OSError, UnicodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


def _cmd_list(args: argparse.Namespace) -> int:
    print("Supported estimands:")
    _print_named(SUPPORTED_ESTIMANDS)
    print("\nSupported models:")
    _print_named(SUPPORTED_MODELS)
    return 0


#: ``autoeif list``: the width of the name column; a longer name puts its description
#: on the next line, indented to the column.
_LIST_NAME_WIDTH = 24


def _print_named(table: dict[str, str]) -> None:
    pad = " " * (2 + _LIST_NAME_WIDTH + 1)
    for name, text in sorted(table.items()):
        if len(name) <= _LIST_NAME_WIDTH:
            print(f"  {name:{_LIST_NAME_WIDTH}} {text}")
        else:
            print(f"  {name}")
            print(f"{pad}{text}")


def _cmd_serve(args) -> int:
    """The UI is a view onto the pipeline, never a second implementation."""
    from .webui import serve

    serve(host=args.host, port=args.port, artifact_dir=args.out_dir,
          open_browser=args.open_browser)
    return 0


#: Where the shipped example specifications live, resource first.
#:
#: `autoeif demo` is the documented one-command check. The specs are shipped as
#: package data under the same force-include pattern as the Lean proofs, and
#: read the same way: resource first so an installed wheel does not silently
#: prefer a checkout, checkout second so in-tree work needs no build.
_EXAMPLE_RESOURCE = "example_specs"


def _example_specs() -> "tuple[Any, list[str]]":
    """``(container, names)`` for the shipped specs; container is None if absent.

    ``container`` is either a ``Traversable`` (installed) or a ``Path``
    (checkout); both answer ``joinpath`` and ``is_file``.
    """
    from pathlib import Path

    try:
        from importlib.resources import files

        res = files("autoeif").joinpath(_EXAMPLE_RESOURCE)
        if res.is_dir():
            names = sorted(p.name[:-5] for p in res.iterdir()
                           if p.name.endswith(".json"))
            if names:
                return res, names
    except (ModuleNotFoundError, FileNotFoundError, NotADirectoryError):
        pass
    local = Path(__file__).resolve().parents[2] / "examples" / "specs"
    if local.is_dir():
        return local, sorted(p.stem for p in local.glob("*.json"))
    return None, []


def _cmd_demo(args) -> int:
    """Run a committed example end to end — the one-command 'does it work?'."""
    import tempfile
    from pathlib import Path

    container, available = _example_specs()
    if container is None:
        # A packaging fault, not a usage error: say so, and do not pretend the
        # user chose a bad name.
        print("the shipped example specifications are not available: they were "
              f"found neither as the package resource autoeif/{_EXAMPLE_RESOURCE} "
              "nor in a source checkout. Reinstall autoeif from an official wheel "
              f"(it ships them as autoeif/{_EXAMPLE_RESOURCE}), or run from a source "
              "checkout.",
              file=sys.stderr)
        return _EXIT_MISSING_RESOURCE
    if args.example not in available:
        print(f"no example named {args.example!r}", file=sys.stderr)
        print(f"available: {', '.join(available)}", file=sys.stderr)
        return 2

    src = container.joinpath(f"{args.example}.json")
    path = Path(str(src))
    if not path.is_file():
        # An installed resource may not be a real filesystem path (a zip
        # import, say). Materialise it so `--spec` can read it like any other.
        tmp = Path(tempfile.mkdtemp(prefix="autoeif-demo-")) / f"{args.example}.json"
        tmp.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
        path = tmp
    print(f"# running example: {args.example}.json\n")
    ns = argparse.Namespace(spec=str(path), spec_json=None, out_dir=args.out_dir,
                            format="markdown", no_formal=args.no_formal,
                            pdf=False, bundle=False, require_end_to_end=False)
    return _cmd_derive_report(ns)


def _read_text_arg(text: str | None, path: str | None) -> str:
    if text:
        return text
    if path:
        return Path(path).read_text(encoding="utf-8")
    raise SpecError("provide --text '<description>' or --text-file <path>")


def _cmd_explain_input(args) -> int:
    """What a user must state before a question is answerable.

    Generated from the same field tables the translator prompt uses, so the
    advice and the grammar cannot drift apart.
    """
    from .nl import TranslationError, checklist, grammar_reference, structured_assumptions_reference

    try:
        text = checklist(args.kind)
    except TranslationError as exc:
        # An unknown --kind is a usage error: a typed refusal, not a traceback.
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(text)
    if args.grammar:
        print()
        print(grammar_reference())
        print()
        print(structured_assumptions_reference(include_discrete=True))
    return 0


def _audit_for_args(spec, source_text, args):
    from .semantic_audit import audit_source, audit_with_config

    supplied = getattr(args, "audit_response_file", None)
    if supplied:
        try:
            raw = Path(supplied).read_text(encoding="utf-8")
        except OSError:
            raw = ""
        return audit_source(source_text, spec, supplied_reply=raw)
    return audit_with_config(source_text, spec, vars(args),
                             on_egress=lambda msg: print(f"audit note: {msg}", file=sys.stderr))


def _write_semantic_record(path, records):
    if records:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(records[-1], indent=2, ensure_ascii=False) + "\n",
                        encoding="utf-8")


def _write_translated_pair(output, payload, record):
    """Stage both accepted files; an audit-write failure restores the old spec."""
    import tempfile

    sidecar = output.with_suffix(".semantic-audit.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    previous = output.read_bytes() if output.exists() else None
    stages = []
    spec_replaced = False
    try:
        for destination, content in (
            (output, payload + "\n"),
            (sidecar, json.dumps(record, indent=2, ensure_ascii=False) + "\n"),
        ):
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", delete=False,
                                              dir=output.parent, prefix=f".{destination.name}.") as stage:
                stages.append(Path(stage.name))
                stage.write(content)
        stages[0].replace(output)
        spec_replaced = True
        stages[1].replace(sidecar)
    except OSError:
        if spec_replaced:
            if previous is None:
                output.unlink()
            else:
                output.write_bytes(previous)
        raise
    finally:
        for stage in stages:
            stage.unlink(missing_ok=True)


def _print_english_reading(spec_dict) -> None:
    """Show the deterministic plain-English rendering next to the JSON.

    Display only: it reads the specification and nothing else, so it cannot
    change the audit, the confirmation record or any verdict. A failure to
    render is reported and never blocks the confirmation, which still has the
    echo and the JSON.
    """
    if spec_dict is None:
        return
    from .spec_english import render_spec

    try:
        text = render_spec(spec_dict)
    except Exception as exc:  # a courtesy, never a gate
        print(f"(plain-English rendering unavailable: {exc})")
        return
    print()
    print(text, end="")
    shown = {k: v for k, v in spec_dict.items() if k != "_comment"}
    print()
    print("The typed specification (JSON) that this reading was generated from:")
    print(json.dumps(shown, indent=2, ensure_ascii=False))


def _confirm(spec, source_text: str, translator: str, assume_yes: bool, *,
             audit=None, accept_semantic_risk: bool = False,
             audit_records=None, spec_dict=None) -> bool:
    """Show the parsed reading and require the user to accept it.

    This is the enforcement point for the whole natural-language path. A
    translation that mis-reads "variance" as "second moment" yields a perfectly
    valid specification of the wrong estimand, which the pipeline would then
    verify. The echo is derived from the PARSED spec, never from the
    translator's own summary, so it shows what will actually be done.
    """
    from .nl import echo
    from .semantic_audit import audit_source, confirmation_record

    audit = audit or audit_source(source_text, spec)

    def record(accepted, method):
        if audit_records is not None:
            audit_records.append(confirmation_record(
                audit, accepted=accepted, accept_semantic_risk=accept_semantic_risk,
                method=method))
        return accepted

    print()
    print(echo(spec, source_text, semantic_audit=audit))
    _print_english_reading(spec_dict)
    print()
    print("Transcribed by:", translator)
    print("The translator is outside AutoEIF's trust boundary. It proposed this")
    print("reading of your description; the typed parser validated it; nothing")
    print("downstream depends on it. Whether it is YOUR question is your call.")
    print()
    if audit.status == "MISMATCH":
        print("Semantic contradiction blocks derivation, including --yes. "
              "Revise or clarify the description or the specification.", file=sys.stderr)
        return record(False, "blocked_mismatch")
    if audit.status in ("AMBIGUOUS", "AUDIT_UNAVAILABLE"):
        print(f"Semantic audit is {audit.status}: source correspondence is unresolved. "
              "Acceptance does not establish fidelity or mathematical assurance.", file=sys.stderr)
        if assume_yes and not accept_semantic_risk:
            print("--yes alone cannot accept unresolved semantics. Clarify the input "
                  "or use --accept-semantic-risk after reading the description and the specification yourself.",
                  file=sys.stderr)
            return record(False, "bare_yes_refused")
        if not accept_semantic_risk:
            try:
                risk = input("Type 'accept semantic risk' to acknowledge unresolved source fidelity: ")
            except EOFError:
                print("no terminal to acknowledge the semantic risk on; after reviewing the reading above, "
                      "re-run with --yes --accept-semantic-risk to accept it", file=sys.stderr)
                return record(False, "no_informed_confirmation")
            if risk.strip().lower() != "accept semantic risk":
                return record(False, "semantic_risk_declined")
            accept_semantic_risk = True
    if assume_yes:
        print("(--yes given: accepting a machine transcription without review)")
        return record(True, "explicit_flags")
    try:
        reply = input("Is this the question you meant? [y/N] ").strip().lower()
    except EOFError:
        unresolved = audit.status in ("AMBIGUOUS", "AUDIT_UNAVAILABLE")
        print("no terminal to confirm on; after reviewing the reading above, re-run with --yes"
              + (" --accept-semantic-risk" if unresolved else "") + " to accept it, or use "
              "--print-prompt and --response-file to read the model's reply before accepting it",
              file=sys.stderr)
        return record(False, "no_terminal")
    return record(reply in ("y", "yes"), "interactive_review")


class _PromptPrinted:
    """Sentinel: ``--print-prompt`` did its job and there is nothing to return.

    ``_translate`` reports failure by returning ``None``, and its callers turn
    that into a non-zero exit. Printing the prompt is a success (exit 0),
    distinct from a failed translation, which returns ``None``: the documented
    no-network path — print the prompt, paste it elsewhere, feed the reply back
    with ``--response-file`` — must not look like a failure.
    """

    def __repr__(self) -> str:  # pragma: no cover - diagnostics only
        return "<prompt printed>"


_PROMPT_PRINTED = _PromptPrinted()


def _translate(args):
    """Shared by `translate` and `derive-report --ask`.

    Returns ``(spec, annotated_dict, translator_name)``; ``_PROMPT_PRINTED``
    when ``--print-prompt`` printed the prompt and there is no specification to
    produce; or ``None`` when the translation did not produce a usable
    specification, which includes a request for clarification and an
    out-of-scope answer.
    """
    from .nl import (
        DEFAULT_PROMPT_VERSION,
        TranslationError,
        make_translator,
        parse_response,
        spec_from_translation,
        translation_prompt,
        with_provenance,
    )
    from .nl import (
        translate as run_translate,
    )

    try:
        text = _read_text_arg(args.text, args.text_file)
    except (SpecError, OSError) as exc:
        # Missing --text, or an unreadable --text-file. A usage error deserves
        # the same typed refusal as a malformed specification, not a traceback.
        print(f"error: {exc}", file=sys.stderr)
        return None

    prompt_version = getattr(args, "prompt_version", None) or DEFAULT_PROMPT_VERSION
    if getattr(args, "print_prompt", False):
        try:
            prompt = translation_prompt(text, kind=args.kind, version=prompt_version)
        except TranslationError as exc:
            # An unknown --kind or prompt version: a usage error (exit 2).
            print(f"error: {exc}", file=sys.stderr)
            return None
        print(prompt)
        return _PROMPT_PRINTED

    if args.response_file:
        try:
            raw = Path(args.response_file).read_text(encoding="utf-8")
        except (OSError, UnicodeError) as exc:
            # The same typed refusal as an unreadable --text-file: exit 2, no traceback.
            reason = exc.strerror if isinstance(exc, OSError) and exc.strerror else type(exc).__name__
            print(f"error: --response-file {args.response_file}: {reason}", file=sys.stderr)
            return None
    try:
        if args.response_file:
            t = parse_response(raw, source_text=text,
                               translator=f"pasted:{args.response_file}")
        else:
            translator = make_translator(
                args.provider, model=args.model, api_key=args.api_key,
                api_key_file=getattr(args, "api_key_file", None),
                base_url=args.base_url,
                on_egress=lambda msg: print(f"note: {msg}", file=sys.stderr),
            )
            t = run_translate(text, translator, kind=args.kind, version=prompt_version,
                              max_repairs=_max_repairs(args))
    except TranslationError as exc:
        print(f"translation failed: {exc}", file=sys.stderr)
        if exc.repair_rounds:
            print(f"note: {_repair_note(exc.repair_rounds, _max_repairs(args))}", file=sys.stderr)
        return None

    if t.status == "out_of_scope":
        # Naming the family and its blocker is the difference between
        # "unsupported" and "here is what is missing, and here is what you can
        # still get".
        from .nl import BLOCKED_FAMILIES

        print("AutoEIF has no specification for this estimand.", file=sys.stderr)
        print(f"  {t.why}", file=sys.stderr)
        known = {b.name: b for b in BLOCKED_FAMILIES}
        b = known.get(t.family or "")
        if b is not None:
            print(file=sys.stderr)
            print(f"  family    {b.name}", file=sys.stderr)
            print(f"  which is  {b.what}", file=sys.stderr)
            print(f"  blocked   {b.blocker}", file=sys.stderr)
            if b.reference:
                print(f"  reference {b.reference}", file=sys.stderr)
            print(file=sys.stderr)
            if b.dsl:
                print("  A symbolic derivation IS available through the Python "
                      "DSL, and", file=sys.stderr)
                print("  produces a candidate influence function — but NOT a "
                      "verdict: no", file=sys.stderr)
                print("  canonical IR, no provenance hash, no independent "
                      "numerical", file=sys.stderr)
                print("  falsification, no proof route. Treat it as a "
                      "derivation to check,", file=sys.stderr)
                print(f"  not a result to rely on. See {b.test} in the "
                      "AutoEIF source repository.", file=sys.stderr)
            else:
                print("  There is no symbolic derivation for this either.",
                      file=sys.stderr)
        print(file=sys.stderr)
        print("  docs/estimand-corpus.md lists every known family with its "
              "blocker.", file=sys.stderr)
        for q in t.questions:
            print(f"  - {q}", file=sys.stderr)
        return None

    if t.status != "ok":
        # A clarification request: questions, not a guess.
        print("The description does not determine the problem yet:", file=sys.stderr)
        for q in t.questions:
            print(f"  - {q}", file=sys.stderr)
        print(file=sys.stderr)
        print("Answer these in your description and try again, or run "
              "`autoeif explain-input` for the full checklist.", file=sys.stderr)
        return None

    try:
        spec = spec_from_translation(t)
    except TranslationError as exc:
        print(f"translation rejected: {exc}", file=sys.stderr)
        return None

    for note in t.notes:
        print(f"note: {note}", file=sys.stderr)
    if t.repair_rounds:
        print(f"note: {_repair_note(t.repair_rounds, _max_repairs(args))}", file=sys.stderr)
    annotated = with_provenance(t.spec_dict, source_text=text,
                                translator=t.translator, repair_rounds=t.repair_rounds)
    args._repair_rounds = t.repair_rounds
    return spec, annotated, t.translator


def _max_repairs(args) -> int:
    from .nl import DEFAULT_MAX_REPAIRS

    value = getattr(args, "max_repairs", None)
    return DEFAULT_MAX_REPAIRS if value is None else value


def _repair_note(used: int, allowed: int) -> str:
    return f"translation repair rounds used: {used} (at most {allowed})"


def _record_repairs(args, audit_records: list[dict[str, Any]]) -> None:
    """State in the semantic-audit record how many repair rounds the translation used."""
    if audit_records and getattr(args, "_repair_rounds", None) is not None:
        audit_records[-1]["translation_repair_rounds"] = args._repair_rounds
        audit_records[-1]["translation_max_repairs"] = _max_repairs(args)


def _cmd_translate(args) -> int:
    got = _translate(args)
    if got is _PROMPT_PRINTED:
        return 0
    if got is None:
        return 2
    spec, annotated, translator = got
    # The source text the consistency flags compare against: --text-file too,
    # already read successfully by `_translate`, not only an inline --text.
    source = _read_text_arg(args.text, args.text_file)
    audit_records: list[dict[str, Any]] = []
    accepted = _confirm(spec, source, translator, args.yes,
                        audit=_audit_for_args(spec, source, args),
                        accept_semantic_risk=args.accept_semantic_risk,
                        audit_records=audit_records, spec_dict=annotated)
    _record_repairs(args, audit_records)
    if not args.out:
        print("Semantic audit record: " + json.dumps(audit_records[-1], ensure_ascii=False),
              file=sys.stderr)
    if not accepted:
        if args.out:
            import secrets

            attempt = Path(args.out).with_suffix(f".semantic-audit-attempt-{secrets.token_hex(8)}.json")
            _write_semantic_record(attempt, audit_records)
            print(f"not accepted; active specification and source record unchanged; "
                  f"rejected audit recorded at {attempt}", file=sys.stderr)
        else:
            print("not accepted; no specification emitted", file=sys.stderr)
        return 3
    payload = json.dumps(annotated, indent=2, ensure_ascii=False)
    if args.out:
        try:
            _write_translated_pair(Path(args.out), payload, audit_records[-1])
        except OSError as exc:
            print(f"could not write accepted specification/source pair: {exc}", file=sys.stderr)
            return 2
        print(f"wrote {args.out}")
        print(f"run: autoeif derive-report --spec {shlex.quote(args.out)}")
        # The sidecar makes derive-report re-run the confirmation (and the semantic audit) on this file.
        print(f"  (derive-report confirms the reading again, from "
              f"{Path(args.out).with_suffix('.semantic-audit.json')}: answer at a terminal, or add "
              "--yes --accept-semantic-risk; --yes alone is enough only when that run's semantic audit "
              "(--audit-model) finds MATCH)")
    else:
        print(payload)
    return 0


def _prompt_version_help() -> str:
    """The ``--prompt-version`` help of ``translate``, ``derive-report --ask`` and ``interpret``."""
    from .nl import DEFAULT_PROMPT_VERSION, PROMPT_VERSIONS, RECORDED_PROMPT_VERSIONS

    return (f"the translation prompt version: {', '.join(PROMPT_VERSIONS)}. "
            f"{DEFAULT_PROMPT_VERSION} is the current default, generated from the input "
            f"grammar; {', '.join(RECORDED_PROMPT_VERSIONS)} are the recorded prompts of the "
            "evaluation, kept and sent byte for byte (see docs/natural-language-input.md)")


def _add_nl_args(p: argparse.ArgumentParser, ask_mode: bool = False) -> None:
    """Flags shared by `translate` and `derive-report --ask`."""
    if not ask_mode:
        p.add_argument("--text", help="the description, inline")
        p.add_argument("--text-file", help="a file holding the description")
        p.add_argument("--kind", help="hint: restrict the prompt to one "
                                      "estimand kind")
    from .nl import PROMPT_VERSIONS, PROVIDERS

    defaults = ", ".join(f"{name}: {provider.default_model}" for name, provider in PROVIDERS.items()
                         if provider.default_model)
    p.add_argument("--provider", default="anthropic",
                   help="which endpoint to call: anthropic (default), openai, or "
                        "openai-compatible (bring your own base URL). The vendor "
                        "package (anthropic or openai) must be installed")
    p.add_argument("--model",
                   help="model name, passed through verbatim; the endpoint is "
                        f"the authority on what it serves. Default: {defaults}; "
                        "required for openai-compatible")
    p.add_argument("--api-key",
                   help="your key. Read from the provider's environment "
                        "variable when omitted. AutoEIF ships no key, stores "
                        "none, and sends nothing through any AutoEIF service")
    p.add_argument("--api-key-file", metavar="PATH",
                   help="a file holding your key (one regular file, at most 8 KiB, ASCII). "
                        "It is read inside the running program, never printed and never "
                        "written to a report or a ledger. At most one of --api-key and "
                        "--api-key-file")
    p.add_argument("--max-repairs", type=int, default=None, metavar="N",
                   choices=range(0, 4),
                   help="repair rounds when the parser refuses the reply (malformed JSON, "
                        "an unknown field, an invalid specification): one follow-up request "
                        "carries the original request, the refused reply and the parser's "
                        "message, and its reply goes through the same parser. 0 disables; at "
                        "most 3; default 1")
    p.add_argument("--prompt-version", default=None, choices=PROMPT_VERSIONS,
                   metavar="VERSION", help=_prompt_version_help())
    p.add_argument("--base-url",
                   help="endpoint URL. Required for --provider openai-compatible: "
                        "OpenRouter, Together, Groq, or a local vLLM/Ollama "
                        "server; with anthropic or openai it replaces the vendor's "
                        "API URL. A local server keeps your description on your "
                        "own machine")
    p.add_argument(
        "--print-prompt", action="store_true",
        help="print the translation prompt and stop. Paste it into any "
             "assistant and feed the reply back with --response-file; no "
             "API key or network access is needed for that route")
    p.add_argument("--response-file",
                   help="read a translator's reply from this file instead of "
                        "calling an API")
    p.add_argument("--yes", action="store_true",
                   help="accept the reading shown when the semantic audit finds MATCH; it "
                        "never overrides MISMATCH, and an AMBIGUOUS or AUDIT_UNAVAILABLE "
                        "audit also needs --accept-semantic-risk")
    p.add_argument("--audit-provider", default="openai",
                   help="independent semantic auditor endpoint (separate from translator; "
                        "default openai); used only with --audit-model")
    p.add_argument("--audit-model",
                   help="the model that audits whether the specification matches the "
                        "description (choose a capable one; the translator's model and default "
                        "are never reused). Without it "
                        "no audit request is sent and the audit status is AUDIT_UNAVAILABLE (or "
                        "MISMATCH when the deterministic check finds a contradiction); an "
                        "audit that cannot be completed (endpoint error, malformed reply) is "
                        "AUDIT_UNAVAILABLE too")
    p.add_argument("--audit-api-key", help="audit endpoint key; otherwise its environment variable")
    p.add_argument("--audit-base-url", help="audit endpoint for openai-compatible provider")
    p.add_argument("--audit-response-file",
                   help="supplied audit JSON bound to exact source_sha256 and spec_sha256; "
                        "recorded as supplied, never as a live model call")
    p.add_argument("--accept-semantic-risk", action="store_true",
                   help="you accept an AMBIGUOUS or AUDIT_UNAVAILABLE semantic audit after "
                        "reading the description and the specification yourself; never "
                        "overrides MISMATCH")


#: The exit codes of ``derive-report`` (and ``demo``), printed by ``autoeif derive-report --help``.
DERIVE_REPORT_EXIT_CODES = """\
exit codes of derive-report and demo (banded: 0 complete, 10-19 incomplete, 20-29 failure,
30-39 fault, 40-49 adjudicated; docs/getting-started.md, "Reading a report"):
  0   FORMALLY_VERIFIED, and the kernel-accepted certificate certifies the candidate
      (certification_basis COMPILED_DERIVATIVE, or ESTIMAND_TEMPLATE on the efficient-score route)
  2   usage error, or invalid or unsupported input
  3   --ask, or --spec of a translated file with its .semantic-audit.json: the reading was not
      accepted; nothing was derived
  10  NUMERICALLY_VERIFIED_ONLY: the numerical checks corroborated the candidate; no certificate
  11  FORMAL_VERIFICATION_UNSUPPORTED: no certificate, and the numerical checks did not
      corroborate the candidate
  12  the kernel accepted an artifact that certifies nothing (certification_basis NONE)
  13  a resource the package should ship is missing
  14  FORMAL_VERIFICATION_NOT_COMPLETED: the Lean run did not finish
  15  Lean (the pinned toolchain and StatLean) is required and was not found
  20  FORMAL_PROOF_FAILED
  21  NUMERICAL_VERIFICATION_FAILED
  22  DERIVATION_FAILED
  23  --require-end-to-end was given and the end-to-end scope was not delivered
  24  REQUIRED_CHECKS_INCOMPLETE, or any run that withheld its candidate while its own code
      would be below 20
  30  INCONSISTENT_VERIFICATION_RESULTS
  31  a certificate exists but its proof scope is missing or malformed
  40  NOT_IDENTIFIED (an exactly replayed witness)
  44  WITNESS_REPLAY_FAILED
"""

#: ``autoeif --help``: where each command's exit codes are listed.
_TOP_LEVEL_EPILOG = """\
exit codes: each command has its own. derive-report and demo: `autoeif derive-report --help`;
lean-assist: `autoeif lean-assist --help`; proof-task check: `autoeif proof-task check --help`;
fixed-time-interval and replay-fixed-time-interval: their --help; translate and interpret:
docs/natural-language-input.md. execute and execute-request (scalar family) exit with the
derive-report code of the selected result (a requested proposal that was not accepted takes
its own code; 14 when the provider could not be run); execute --rewrite exits 12 when the
rewritten problem was confirmed and certified, 11 when it was not confirmed. solve,
replay-solve and the native execute-request families map their record status onto the
same bands (0 complete, 10-19 incomplete, 20-29 failure, 30-39 fault, 40-49 target
adjudicated). Details: docs/public-interface.md, section 5. Every command exits 2 on a
usage error.
"""


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="autoeif",
        description="AutoEIF command line: derive an efficient influence function, check it "
                    "numerically and in Lean, and report what was established.",
        epilog=_TOP_LEVEL_EPILOG, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    from .execution_cli import register_commands

    register_commands(sub)
    from .proof_task.cli import register as _register_proof_task

    _register_proof_task(sub)
    from .lean_assist.cli import register as _register_lean_assist

    _register_lean_assist(sub)

    d = sub.add_parser("derive-report",
                       help="derive, verify numerically and formally, and report",
                       epilog=DERIVE_REPORT_EXIT_CODES, formatter_class=argparse.RawDescriptionHelpFormatter)
    d.add_argument("--spec", help="path to a JSON specification")
    d.add_argument("--spec-json", help="inline JSON specification")
    d.add_argument("--out-dir", default="autoeif-out", help="output directory")
    d.add_argument("--gaussian-point", metavar="FILE",
                   help="JSON file with the exact mean matrix at which to evaluate the "
                        "gaussian_fixed_rank model (an evaluation point, not a known "
                        "parameter of the model)")
    d.add_argument("--format", choices=("markdown", "json"), default="markdown",
                   help="what is printed on stdout: the markdown report (default) or "
                        "report.json; both files are written to --out-dir either way")
    d.add_argument("--no-formal", action="store_true",
                   help="skip Lean certification (numerical layer only)")
    d.add_argument("--pdf", action="store_true",
                   help="also typeset a PDF certificate containing the full "
                        "generated Lean proof (needs xelatex or lualatex)")
    d.add_argument("--theorem", action="store_true",
                   help="also typeset a short paper-style document stating the "
                        "result as a theorem, with its proof and an account of "
                        "what the Lean kernel did and did not check "
                        "(needs xelatex or lualatex)")
    d.add_argument("--bundle", action="store_true",
                   help="write a self-contained, independently re-checkable "
                        "proof bundle (spec, canonical IR, certificate, axioms, "
                        "reports, manifest, REPRODUCE.md)")
    d.add_argument("--require-end-to-end", action="store_true",
                   help="fail (exit 23) when the Lean certificate does not "
                        "prove the whole chain from the declared estimand to "
                        "the candidate: over the declared model "
                        "(PROVED_DECLARED_MODEL), or, for a nonparametric model, "
                        "relative to the bounded-score affine paths "
                        "dP_t = (1 + t g) dP (PROVED_BOUNDED_SCORE_PATH_CLASS, "
                        "obtained with the target-derivative request, on by "
                        "default, --target-derivative-proof or "
                        "--target-derivative-proof-assist), or, through "
                        "--target-derivative-proof or "
                        "--target-derivative-proof-assist for a restricted model, "
                        "relative to the bounded-score affine paths inside it "
                        "(PROVED_BOUNDED_SCORE_PATH_CLASS_IN_MODEL; ONLY with "
                        "--accept-in-model-path-class). Without this flag such a "
                        "run exits 0 when the candidate is certified relative to "
                        "the compiled derivative (12 only when the kernel-accepted "
                        "artifact certifies nothing, certification_basis NONE)")
    d.add_argument("--accept-in-model-path-class", action="store_true",
                   help="with --require-end-to-end: also accept the scope "
                        "PROVED_BOUNDED_SCORE_PATH_CLASS_IN_MODEL (restricted model, "
                        "obtained through --target-derivative-proof or "
                        "--target-derivative-proof-assist). PROVED: for the "
                        "bounded-score affine paths dP_t = (1 + t g) dP that stay inside "
                        "the declared model, Psi is differentiable with derivative "
                        "<phi, g>, and the declared tangent space is the closure of the "
                        "scores of those paths. NOT PROVED: that these are ALL the "
                        "bounded-score paths of the model (maximality), other or general "
                        "QMD paths, the model's own canonical gradient. Without this "
                        "flag --require-end-to-end exits 23 on that scope")
    d.add_argument("--prove-target-derivative", action=argparse.BooleanOptionalAction, default=None,
                   help=_PROVE_TARGET_DERIVATIVE_HELP
                        + " ON BY DEFAULT, except on a --no-formal run; "
                          "--no-prove-target-derivative turns it off. The explicit "
                          "--prove-target-derivative makes a combination that cannot serve it a "
                          "usage error, where the default silently does not apply. With "
                          "--require-end-to-end the gate is not relaxed: "
                          "it reads the proof scope of the reported result, so a "
                          "fallback exits exactly as it does without this option")
    d.add_argument("--target-derivative-proof", metavar="PROOF.LEAN",
                   help="a proof, written by an LLM or any prover, of the frozen "
                        "target-derivative theorem that `autoeif proof-task emit` writes for "
                        "this spec (four typed kinds: incremental propensity mean, single-time "
                        "modified treatment policy mean, 1/3-quantile threshold root, "
                        "factorized model with a known mechanism). Accepted only if the Lean "
                        "kernel accepts it under the runner's audit; then the report carries "
                        "the end-to-end scope of the kind (proof_body: proposal). Otherwise "
                        "the default result stands, unchanged, with a "
                        "'submitted, not accepted' line. With --require-end-to-end the gate "
                        "reads the scope of the reported result")
    d.add_argument("--ask", metavar="DESCRIPTION",
                   help="describe the problem in English instead of supplying "
                        "a spec; the translation is shown and must be confirmed "
                        "before anything is derived")
    d.add_argument("--assist", action="store_true",
                   help="when the deterministic run does not end in a Lean "
                        "certificate, ask the configured proposer for a "
                        "candidate formula or a proof body. A proposal is accepted only "
                        "if the Lean kernel certifies it; otherwise the "
                        "deterministic result and its exit code stand")
    d.add_argument("--assist-provider-config", metavar="FILE",
                   help="proposer configuration for --assist (the JSON format of "
                        "execute --provider-config)")
    d.add_argument("--max-proposals", type=int, default=None,
                   help="proposal budget for --assist, 0..4 (default 2)")
    d.add_argument("--target-derivative-proof-assist", action="store_true",
                   help="with --assist: when the result is certified but not end-to-end and the spec "
                        "is one of the four kinds of `autoeif proof-task emit`, the system emits "
                        "the frozen target-derivative theorem in memory and asks the configured "
                        "provider for the PROOF, round after round (the Lean errors of the "
                        "unchanged `proof-task check` go back to the model). Accepted ONLY on a "
                        "Lean PASS of that check (then proof_body: proposal and the end-to-end scope "
                        "of the kind); otherwise the result stands exactly as without the flag, "
                        "plus 'target-derivative proof requested from <provider>, not obtained "
                        "after N rounds: <reason>'. Each round compiles in Lean (several minutes, "
                        "up to about 7 GB of memory), so it needs a machine with that much memory and the pinned "
                        "Lean environment. Raise max_calls, "
                        "max_prompt_bytes, max_output_bytes and max_output_tokens in the provider "
                        "file (docs/llm-assistance.md, slot 6: Target-derivative proof)")
    d.add_argument("--max-proof-rounds", type=int, default=None, metavar="N",
                   help="with --target-derivative-proof-assist: rounds (model call + Lean check) "
                        "to try, 1..20 (default 6)")
    d.add_argument("--proof-loop-wall-s", type=int, default=None, metavar="S",
                   help="with --target-derivative-proof-assist: total wall-clock budget of the loop "
                        "in seconds (default 7200); no round is started once it is spent")
    d.add_argument("--simplify", action="store_true",
                   help="with --assist: when AutoEIF's own result is certified, ask "
                        "the proposer for a shorter form of its candidate. A shorter form "
                        "is shown second in the report only if Lean certifies it; the "
                        "result and the exit code are unchanged")
    _add_nl_args(d, ask_mode=True)
    d.set_defaults(func=_cmd_derive_report)

    interval_scope = (
        "The JSON record retains DECLARED_NOT_AUTHENTICATED assumptions. Exit 0 means "
        "declared-scope calculation/replay and serialization completed, not formal "
        "verification or authenticated design. No CLT, sequential efficiency or anytime "
        "claim is made. Exit 2 means invalid/unsupported input or I/O; exit 14 means a "
        "resource limit. JSON files use the 1 MiB limit of the public JSON decoder.")
    interval = sub.add_parser(
        "fixed-time-interval", help="calculate a declared-experiment fixed-time interval as JSON",
        description="Calculate the fixed-horizon finite-experiment interval. " + interval_scope)
    interval.add_argument("--spec", required=True, help="path to the typed JSON specification")
    interval.add_argument(
        "--trajectory", required=True,
        help="JSON file: one [context, action, outcome] triple per declared round; "
             "entries are integers or exact rational strings, never floats")
    interval.add_argument(
        "--alpha", required=True, help="explicit precommitted failure probability p/q with 0 < alpha < 1")
    interval.add_argument("--max-leaves", type=int, default=4096,
                          help="finite-history work budget (positive integer; default: 4096)")
    interval.set_defaults(func=_cmd_fixed_time_interval)

    replay_interval = sub.add_parser(
        "replay-fixed-time-interval", help="recompute a saved fixed-time interval JSON record",
        description="Replay a complete saved fixed-time record in its own schema. " + interval_scope)
    replay_interval.add_argument("--report", required=True, help="path to the complete interval JSON record")
    replay_interval.add_argument("--max-leaves", type=int, default=4096,
                                 help="finite-history work budget (positive integer; default: 4096)")
    replay_interval.set_defaults(func=_cmd_fixed_time_interval)

    lst = sub.add_parser("list", help="list supported estimands and models")
    lst.set_defaults(func=_cmd_list)

    x = sub.add_parser(
        "explain-input",
        help="what you must state before a question is answerable")
    x.add_argument("--kind", help="restrict the checklist to one estimand kind")
    x.add_argument("--grammar", action="store_true",
                   help="also print the exact JSON shapes, examples and the "
                        "structured-assumption entries")
    x.set_defaults(func=_cmd_explain_input)

    es = sub.add_parser(
        "explain-spec",
        help="print a deterministic plain-English reading of a typed specification "
             "(no model involved; changes no verdict)")
    es.add_argument("spec_file", nargs="?", metavar="spec.json",
                    help="the specification file")
    es.add_argument("--spec", help="the specification file (same as the positional argument)")
    es.add_argument("--spec-json", help="the specification as an inline JSON string")
    es.set_defaults(func=_cmd_explain_spec)

    t = sub.add_parser(
        "translate",
        help="turn an English description into a typed specification "
             "(a machine proposes it; the parser validates it; you confirm it)")
    _add_nl_args(t)
    t.add_argument("--out", help="write the specification here instead of stdout")
    t.set_defaults(func=_cmd_translate)

    w = sub.add_parser("serve",
                       help="run the local web interface (localhost only by default)")
    w.add_argument("--host", default="127.0.0.1",
                   help="interface to bind; anything other than localhost is "
                        "reachable from the network and there is no auth")
    w.add_argument("--port", type=int, default=8000, help="TCP port (default 8000)")
    w.add_argument("--out-dir", default="autoeif-out",
                   help="where generated artifacts are written")
    w.add_argument("--open", action="store_true", dest="open_browser",
                   help="open a browser once the server is up")
    w.set_defaults(func=_cmd_serve)

    dm = sub.add_parser("demo",
                        help="run one worked example end to end and print the report")
    dm.add_argument("--example", default="variance",
                    help="name of a spec in examples/specs (without .json)")
    dm.add_argument("--out-dir", default="autoeif-out",
                    help="output directory (default autoeif-out)")
    dm.add_argument("--no-formal", action="store_true",
                    help="skip Lean certification (numerical layer only)")
    dm.set_defaults(func=_cmd_demo)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    from .formal.requirement import EXIT_LEAN_REQUIRED, LeanNotFoundError

    try:
        return args.func(args)
    except LeanNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        if getattr(args, "no_formal", None) is False:
            # The command takes --no-formal: name the exact form that runs here.
            given = list(sys.argv[1:] if argv is None else argv)
            print("next: to run without Lean (numerical checks only, no certificate): "
                  + shlex.join(["autoeif", *given, "--no-formal"]), file=sys.stderr)
        return EXIT_LEAN_REQUIRED


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
