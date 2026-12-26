"""Self-contained, independently re-checkable proof bundle.

A verdict is only as good as someone else's ability to re-derive it. A bundle
therefore carries everything needed to repeat the check without trusting this
process: the exact input, the canonical candidate, the generated Lean source,
the recorded axioms, the reports, a manifest of every version involved, a
``SHA256SUMS`` an ordinary ``sha256sum -c`` can check, the re-checking script
itself, and a ``REPRODUCE.md`` with the literal command to run.

"Self-contained" is meant literally: a reader with ``lean`` and the pinned
StatLean must be able to re-check the certificate with **no AutoEIF checkout**.
That is why ``verify_bundle.sh`` is copied in rather than referenced, and why
generated certificates inline their ``AutoEIF.PsiDeriv`` prelude instead of
importing a repository-local module. A bundle whose instructions point at a
repository the reader does not have is evidence only for people who already
have the repository.

For the same reason the verifier is a *package resource*: the wheel carries
``scripts/verify_bundle.sh`` at ``autoeif/bundle_scripts/verify_bundle.sh``, so
an installed AutoEIF writes the same complete bundle a checkout does. If the
verifier cannot be found, writing the bundle is an error; there is no fallback
command.

Every hash in the manifest is computed from bytes on disk, so a bundle whose
contents were edited after the fact will not re-verify.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Callable, List, Optional

from .formal.config import DEFAULT_CONFIG, LeanConfig
from .formal.runner import _WITNESS_SUFFIX, unaudited_statlean_imports
from .formal.scope import SCOPE_CONTRACT_VERSION, ProofScope
from .formal.scope import require as require_scope
from .pipeline import PipelineResult, Verdict
from .report import (
    LIMITS_HEADING,
    NO_LIMITS_TEXT,
    target_derivative_certificate_obtained,
    to_json,
    to_markdown,
)
from .withheld_view import is_withheld, published_view, withheld_note

if TYPE_CHECKING:
    from .matrix_pipeline import MatrixPipelineResult

__all__ = ["write_bundle", "BundleManifest", "BUNDLE_LAYOUT_VERSION", "autoeif_commit",
           "verifier_source", "spec_record", "write_matrix_bundle"]

#: Version of the proof-bundle layout: the file set and the ``manifest.json``
#: fields written by :func:`write_bundle`. Recorded in the manifest as
#: ``bundle_layout_version``. A manifest without the field is read as layout
#: version 1; ``verify_bundle.sh`` refuses any other value. Independent of ``scope_contract_version``, which versions only
#: the proof-scope vocabulary.
BUNDLE_LAYOUT_VERSION = 1


def write_matrix_bundle(result: MatrixPipelineResult, out_dir: Path | str) -> dict:
    """Save self-contained raw data for installed-package numerical replay.

    Unlike a scalar Lean proof bundle this needs AutoEIF installed, and checks
    numerical consistency only. No joint formal theorem or inference guarantee
    is supplied. Hashes detect alteration, not authenticity or correctness.
    """
    from .matrix_pipeline import MatrixPipelineResult

    if not isinstance(result, MatrixPipelineResult):
        raise TypeError("write_matrix_bundle requires a MatrixPipelineResult")
    report = result.to_dict()
    gaussian = report.get("backend") == "gaussian_fixed_rank"
    if gaussian:
        from .matrix_pipeline import replay_matrix_report

        # The distinct backend supplies its complete Gaussian source/model/point
        # record, not invented finite laws or scalar raw replay children.
        replay_matrix_report(report)
    elif (not report["components"] or not report["joint_numerical_verification"]["laws"]
          or any(not entry["report"].get("candidate", {}).get("raw_replay")
                 for entry in report["components"])):
        raise ValueError("matrix replay bundle needs complete raw candidates and joint-law records; "
                         "save the ordinary diagnostic report instead")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    replay_script = '''#!/usr/bin/env bash
set -euo pipefail
bundle_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "$bundle_dir"
if command -v sha256sum >/dev/null; then sha256sum -c SHA256SUMS; else shasum -a 256 -c SHA256SUMS; fi   # macOS: shasum
"${PYTHON:-python3}" - report.json <<'PY'
import json
import sys
from autoeif.matrix_pipeline import replay_matrix_report
with open(sys.argv[1], encoding="utf-8") as stream:
    report = json.load(stream)
with open("manifest.json", encoding="utf-8") as stream:
    manifest = json.load(stream)
with open("spec.json", encoding="utf-8") as stream:
    source = json.load(stream)
if (manifest.get("kind") != "matrix_numerical_replay"
        or type(manifest.get("version")) is not int or manifest.get("version") != 1
        or manifest.get("formal_certificate") is not None
        or manifest.get("source_spec_sha256") != report.get("source_spec_sha256")
        or manifest.get("matrix_record_sha256") != report.get("matrix_record_sha256")
        or json.dumps(source, sort_keys=True, separators=(",", ":"), allow_nan=False)
        != json.dumps(report.get("source_spec"), sort_keys=True,
                      separators=(",", ":"), allow_nan=False)):
    raise ValueError("matrix bundle manifest/source/report binding mismatch")
replay_matrix_report(report)
print("Numerical matrix replay agrees with the saved record; no formal proof is claimed.")
PY
'''
    replay_description = (
        "repeats exact Gaussian moment/score-span checks at the separately recorded "
        "unknown mean point, with the declared known SPD noise and rank chart. "
        "It does not authenticate the declared Gaussian experiment or prove QMD. "
        if gaussian else
        "repeats the original-target finite-law checks and covariance calculations. ")
    texts = {
        "spec.json": json.dumps(report["source_spec"], indent=2, sort_keys=True) + "\n",
        "report.json": json.dumps(report, indent=2, sort_keys=True) + "\n",
        "report.md": result.to_markdown(),
        "verify_matrix_bundle.sh": replay_script,
        "REPRODUCE.md": (
            "# Matrix numerical replay\n\n"
            "Use the recorded AutoEIF revision and its locked dependencies in an installed "
            "Python environment. Large replays need a machine with enough memory; the "
            "replay runs no Lean.\n\n"
            "```bash\nPYTHON=/path/to/project/.venv/bin/python bash verify_matrix_bundle.sh\n```\n\n"
            "Paths inside this bundle are relative. The verifier checks saved file hashes, "
            "reconstructs ordered scalar source/candidate bindings and independently "
            + replay_description +
            "It does not rerun symbolic derivation or prove source-to-derivative correctness. "
            "Matching hashes do not authenticate the producer. No joint Lean, model "
            "efficiency, CLT, design-validity or confidence-interval claim is made.\n"),
    }
    for name, content in texts.items():
        (out / name).write_text(content, encoding="utf-8")
    files = {name: _sha256_file(out / name) for name in texts}
    manifest = {"kind": "matrix_numerical_replay", "version": 1,
                "autoeif_commit": autoeif_commit(), "files": files,
                "source_spec_sha256": report["source_spec_sha256"],
                "matrix_record_sha256": report["matrix_record_sha256"],
                "formal_certificate": None}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n",
                                       encoding="utf-8")
    files_with_manifest = {**files, "manifest.json": _sha256_file(out / "manifest.json")}
    (out / "SHA256SUMS").write_text(
        "".join(f"{digest}  {name}\n" for name, digest in sorted(files_with_manifest.items())),
        encoding="utf-8")
    return manifest

#: Where the wheel carries `scripts/verify_bundle.sh`, and the file's name
#: inside the bundle. Named once so `pyproject.toml`'s force-include and the
#: lookup below can be compared.
_VERIFIER_RESOURCE = "bundle_scripts"
_VERIFIER_NAME = "verify_bundle.sh"


def _checkout_verifier() -> Path:
    return Path(__file__).resolve().parents[2] / "scripts" / _VERIFIER_NAME


def verifier_source() -> str:
    """The text of ``verify_bundle.sh``, from the wheel or from the checkout.

    The verifier is runtime data, not a development script: every bundle ships
    a copy, because a bundle that tells its reader to run a file living in the
    AutoEIF checkout is not self-contained. It therefore has to travel in the
    wheel, the same way `lean/proofs` and `lean/audit` do.

    Resource first, checkout second — an installed wheel must not silently
    prefer a checkout that happens to sit on the same machine, and in-tree
    development must work with no build step. Raises rather than degrading:
    a fallback command naming `lean/scripts/run_lean.sh` would point into the
    *repository*, not the bundle, so a bundle written from an installed wheel
    would instruct its reader to run a file it had not shipped. A bundle that cannot carry its own
    verifier is not a bundle, and failing here is how that stays true.
    """
    from importlib.resources import files

    try:
        # ONE argument per `joinpath` call. `Traversable.joinpath` accepts
        # several only from Python 3.11, and `requires-python` is >=3.10, where
        # a plain wheel hands back a `pathlib.Path` (multi-arg works, so the
        # bug hides) but a namespace or zip install hands back a
        # `MultiplexedPath`, which raises `TypeError` — not caught below, so it
        # would escape as a crash on exactly the layouts this lookup exists for.
        res = files("autoeif").joinpath(_VERIFIER_RESOURCE).joinpath(_VERIFIER_NAME)
        if res.is_file():
            return res.read_text(encoding="utf-8")
    except (ModuleNotFoundError, FileNotFoundError, NotADirectoryError):
        pass
    local = _checkout_verifier()
    if local.is_file():
        return local.read_text(encoding="utf-8")
    raise FileNotFoundError(
        f"the bundle verifier {_VERIFIER_NAME!r} is not available: it was found "
        f"neither as the package resource "
        f"autoeif/{_VERIFIER_RESOURCE}/{_VERIFIER_NAME} nor at {local}. Every "
        f"bundle ships this script, because a bundle is only re-checkable "
        f"without an AutoEIF checkout if the checker travels with it. "
        f"Reinstall autoeif from a wheel built with the "
        f"`scripts/verify_bundle.sh` force-include, or run from a source "
        f"checkout."
    )


def spec_record(spec, *, typed_stages: bool = False) -> dict:
    """The ``spec.json`` written when the caller passes no input dict.

    Structured assumptions are added only when declared. Non-factorized
    records otherwise keep their bytes and hashes. Score-span
    records retain their declared generators, which determine the tangent.
    Factorized records also carry their declared factors and conditional-independence
    marker; omitting them would lose the model needed for replay.

    ``typed_stages=True`` preserves trajectory stage arrays for replay
    consumers. The default (False) keeps the stage-string form;
    do not parse its diagnostic stage string as executable input.
    """
    out = {
        "estimand": {"kind": spec.estimand.kind,
                     **{k: (str(v) if not isinstance(v, (int, str)) else v)
                        for k, v in spec.estimand.params.items()}},
        "model": {"kind": spec.model.kind,
                  "observation": list(spec.model.observation),
                  "assumptions": list(spec.model.assumptions)},
    }
    for key in ("treatment_levels", "indicator_levels"):
        # Declared supports only, as exact JSON levels (the generic line above would
        # stringify the tuple); a spec that declares none keeps its bytes.
        if key in spec.estimand.params:
            out["estimand"][key] = [int(v) if v.denominator == 1 else str(v)
                                    for v in spec.estimand.params[key]]
    if spec.estimand.kind == "expression":
        out["estimand"] = {"kind": "expression",
                           "program": spec.estimand.params["program"].to_dict()}
    elif typed_stages and spec.estimand.kind == "trajectory_policy_value":
        out["estimand"]["stages"] = [list(stage) for stage in spec.estimand.params["stages"]]
    if spec.model.structured_assumptions:
        out["model"]["structured_assumptions"] = [
            a.to_dict() for a in spec.model.structured_assumptions]
    if spec.model.kind == "score_span":
        out["model"]["generator"] = {
            key: list(value) if isinstance(value, tuple) else value
            for key, value in spec.model.generator}
    if spec.model.kind == "gaussian_fixed_rank" and spec.model.gaussian_fixed_rank is not None:
        out["model"].update(spec.model.gaussian_fixed_rank.to_dict())
    full_data = getattr(spec.model, "full_data", None)
    if full_data is not None:
        # Only when declared: every other record keeps its bytes.
        out["model"]["full_data"] = full_data.to_dict()
    if spec.model.kind == "factorized":
        # Preserve the DECLARED model, not a factorization inferred from its
        # candidate or compiled tangent. Factor order need not be column order.
        factors = []
        for stored in spec.model.factors:
            factor = dict(stored)
            record = {"of": factor["of"], "given": list(factor["given"]),
                      "status": factor["status"]}
            if factor["generators"]:
                record["generators"] = [
                    {"name": name, "monomial": dict(monomial)}
                    for name, monomial in factor["generators"]]
            factors.append(record)
        out["model"]["factors"] = factors
        if spec.model.conditional_independence:
            out["model"]["conditional_independence"] = spec.model.conditional_independence
    # Keep input identities unchanged when no such declarations were given.
    # A declaration identifies sampling/inference intent, never its validity.
    out.update(spec.sampling_record())
    return out


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


#: Paths, relative to the checkout root, whose content generates a bundle:
#: the package (code generation, routes, reports), the Lean preludes and the
#: auditor it inlines or ships, and the verifier copied into every bundle.
#: Local changes anywhere else (for example a bundle being regenerated under
#: ``examples/``) do not change what generated it.
_GENERATOR_PATHS = ("src", "lean", "scripts/verify_bundle.sh", "pyproject.toml")

#: Suffix of :func:`autoeif_commit` when the generating code has local changes.
DIRTY_SUFFIX = "+dirty"


def autoeif_commit(repo_root: Optional[Path] = None) -> str:
    """The AutoEIF commit that generated this bundle, as far as it is known.

    * ``<sha>`` -- a git checkout whose generating code (:data:`_GENERATOR_PATHS`)
      has no local changes: the bundle was generated by exactly that commit.
    * ``<sha>+dirty`` -- the generating code has uncommitted changes, so the
      commit is the base the code was edited from, not the code that ran.
    * ``unknown`` -- not a git checkout of this package (an installed wheel, a
      source archive, or git unavailable).

    Recorded so a certificate can be tied to the generator that produced it —
    the proof depends on the codegen as much as on StatLean.
    """
    package_dir = Path(__file__).resolve().parent
    root = (repo_root or package_dir.parents[1]).resolve()
    if repo_root is None and (root / "src" / "autoeif").resolve() != package_dir:
        # Installed outside a checkout: a repository that merely encloses the
        # install location (a virtualenv inside some checkout) is not ours.
        return "unknown"

    def git(*args: str) -> Optional[str]:
        try:
            out = subprocess.run(["git", "-C", str(root), *args],
                                 capture_output=True, text=True, timeout=30)
        except (OSError, subprocess.SubprocessError):
            return None
        return out.stdout if out.returncode == 0 else None

    top = git("rev-parse", "--show-toplevel")
    head = git("rev-parse", "HEAD")
    if top is None or head is None or Path(top.strip()).resolve() != root:
        return "unknown"
    status = git("status", "--porcelain", "--", *_GENERATOR_PATHS)
    if status is None:
        return "unknown"
    return head.strip() + (DIRTY_SUFFIX if status.strip() else "")


def _describe_commit(commit: str) -> str:
    """The ``AutoEIF commit`` cell of ``REPRODUCE.md``: the value and its meaning."""
    if commit.endswith(DIRTY_SUFFIX):
        base = commit[: -len(DIRTY_SUFFIX)]
        return (f"`{commit}`: generated from a checkout of `{base}` with uncommitted "
                f"changes to the generating code, so no commit holds exactly that code")
    if commit == "unknown":
        return "`unknown`: generated outside a git checkout of AutoEIF"
    return f"`{commit}`"


@dataclass
class BundleManifest:
    verdict: str
    estimand: str
    model: str
    proof_route: str
    #: The fully qualified name of the headline theorem. Recorded because a
    #: certificate contains several `#print axioms` lines — the inlined
    #: `AutoEIF.PsiDeriv` prelude prints its own — and an axiom audit that
    #: reads whichever line comes first is auditing a lemma, not the result.
    theorem: str
    autoeif_commit: str
    statlean_rev: str
    lean_toolchain: str
    mathlib_rev: str
    spec_sha256: str
    candidate_sha256: str
    certificate_sha256: str
    axioms: list
    verification_command: str
    files: dict
    #: The full proof scope, exactly as recorded beside the
    #: certificate. ``None`` only when the bundle ships no certificate — a
    #: certificate without a scope is refused outright, because a proof
    #: artifact with no statement of coverage is the failure mode this field
    #: exists to prevent.
    proof_scope: Optional[dict] = None
    #: Recomputed from ``ProofScope`` when the bundle is written, rather than
    #: copied from anywhere.
    #:
    #: WHAT THAT IS AND IS NOT WORTH. It stops this field drifting from the
    #: dimensions beside it *in a bundle this code wrote*. It is not evidence
    #: and it is not tamper-proof: anyone can edit ``manifest.json`` and set it
    #: to ``true``, or supply the strongest value for every dimension so that
    #: recomputation returns ``true``. A forged payload CAN assert the conclusion, so
    #: no claim to the contrary is made.
    #:
    #: The defence is therefore not in this file. ``scripts/verify_bundle.sh``
    #: re-derives what the artifact can prove on its own — hashes, compilation,
    #: the axiom allow-list, the candidate hash inside the Lean source, and the
    #: PRESENCE of the typed witness (presence only: the script recompiles the
    #: artifact, which is not the out-of-artifact replay the in-process audit
    #: performs) — recomputes this Boolean from the reported dimensions,
    #: refuses the strong announcement when the manifest's claim outruns that
    #: evidence, and labels everything it cannot re-derive as *reported* rather
    #: than *verified*. In particular the two structural equations are not
    #: re-elaborated there; `candidate_bound` and `derivative_bound` reach the
    #: script as reported values.
    certified_eif_relative_to_compiled_derivative: bool = False
    #: The separately named interpretation for routes with a template-defined
    #: derivative (no compiled derivative exists); never folded into the above.
    certified_eif_relative_to_estimand_template: bool = False
    #: Whether an elaboration OUTSIDE the artifact tied the headline theorem to
    #: the statement its route declared — the audit replays the module through
    #: the kernel and re-states the declared type there, so the file does not
    #: get to certify itself. Reported here for a human reader; the verifier
    #: checks that the artifact's own witness is present and compiles, which
    #: catches a manifest that overstates it but is weaker than what produced
    #: the value.
    certificate_type_checked: bool = False
    #: Whether the audit elaborated, OUTSIDE the artifact, the equation tying
    #: the certificate's `candidate` definition to the IR term the report
    #: displays -- and, separately, the equation tying the derivative the
    #: headline is stated relative to. Two fields because the certification
    #: rule reads two facts. REPORTED here: `verify_bundle.sh` prints them and
    #: refuses a manifest that claims the certification with either false, but
    #: it does not repeat the elaboration.
    candidate_bound: bool = False
    derivative_bound: bool = False
    #: Whether the compile and audit that produced this certificate ran inside
    #: an OS boundary (read-only root, one writable workdir, no network, private
    #: PID namespace), and which one. REPORTED: the verifier re-runs its own
    #: compile inside a boundary of its own where the host allows it.
    elaboration_contained: bool = False
    containment_mechanism: str = "none"
    #: The declaration that carries that binding, by name. Derived from the
    #: runner's own suffix constant rather than spelled out here, so a rename
    #: there cannot leave this field naming a declaration that no longer exists.
    type_witness_theorem: str = ""
    #: The vocabulary the values above are written in. Archived so a bundle is
    #: never silently reinterpreted against a later contract.
    scope_contract_version: int = SCOPE_CONTRACT_VERSION
    #: The layout this bundle is written in (:data:`BUNDLE_LAYOUT_VERSION`).
    bundle_layout_version: int = BUNDLE_LAYOUT_VERSION
    #: StatLean modules this certificate imports whose *prebuilt* oleans are
    #: NOT known to correspond to the pinned source, and which must therefore
    #: be built from the pin before the certificate will compile. Empty for a
    #: certificate that needs only audited-identical modules — the case where a
    #: bundle re-checks against nothing but a built StatLean. Recorded because
    #: "self-contained" has to survive contact with a reader who does not have
    #: this repository, and because discovering this as an elaboration error is
    #: much worse than reading it as a prerequisite.
    requires_pinned_build: list = field(default_factory=list)

    def to_json(self) -> str:
        # `ensure_ascii=False` so the estimand and model read as themselves
        # ("Ψ(P) = E_P[Y]", not "Ψ(P) = E_P[Y]"). A manifest is meant to be
        # read by a person re-checking the bundle, and every tool that consumes
        # it does so as UTF-8.
        return json.dumps(self.__dict__, indent=2, sort_keys=True,
                          ensure_ascii=False)


def _recorded_scope(result) -> object:
    """The scope the pipeline recorded for this result, or ``None``.

    Read from the one place the pipeline writes it — the same place
    ``report.resolve_scope`` reads — and **never** re-derived here. Re-selecting
    the route and regenerating its artifact would produce a scope this module
    invented after the fact, which could disagree with the one that actually
    accompanied the certified theorem: precisely the kind of plausible-looking,
    unverified claim the bundle exists to rule out. Absent is absent, and
    absent is a hard failure below.
    """
    return getattr(result, "proof_scope", None)


def _ships_certificate(result) -> bool:
    """Will this bundle contain a ``certificate.lean``?

    Deliberately keyed on the file being shipped rather than on the verdict.
    ``report.certificate_present`` asks the narrower question — did the kernel
    accept — because that is when a *verdict* owes a coverage statement. A
    bundle is broader: a ``FORMAL_PROOF_FAILED`` run still hands the reader
    Lean source, and Lean source in an archive equally needs a statement of
    what it would have established, or the next reader supplies one.
    """
    if is_withheld(result):
        # Output gate: the certificate defines the withheld candidate, so
        # it is never shipped, whatever is on disk. The file is left alone.
        return False
    formal = getattr(result, "formal", None)
    path = getattr(formal, "artifact_path", "") if formal is not None else ""
    return bool(path) and Path(path).is_file()


def _needs_pinned_build(source: str) -> List[str]:
    """StatLean imports whose prebuilt oleans are not audited against the pin.

    `lean/scripts/cmp_core.sh` established that a specific set of StatLean
    `Core/` modules is byte-identical to the pinned revision, which is what
    makes compiling against *prebuilt* oleans equivalent to compiling against
    the pin. Everything else — `Examples/MARMean/*` most importantly — must be
    built from the pinned source first, and a reader who does not know that
    meets it as an "unknown identifier" error deep inside a proof.

    Mathlib imports are not listed: they are pinned by the toolchain and the
    recorded mathlib revision, which `verify_bundle.sh` prints but does not
    check.

    ONE DEFINITION, in `formal/runner.py`. The runner applies it BEFORE the
    compile; a bundle and a run therefore cannot disagree about which imports
    need the pinned build.
    """
    return unaudited_statlean_imports(source)


def _cell(text: str) -> str:
    return str(text).replace("|", "\\|")


def _scope_section(scope: Optional[ProofScope], ships_certificate: bool) -> str:
    """The REPRODUCE.md section that states coverage, in prose.

    Every sentence here is either a fixed caveat or taken verbatim from
    ``ProofScope``: this module never phrases a claim of its own, so the
    bundle, the report, and the web UI cannot disagree about how strongly they
    read.
    """
    tail = (
        "A kernel-accepted theorem does **not** mean the downstream "
        "estimator's asymptotic behaviour has been formally verified — that "
        "rests on the stated regularity conditions.\n\n"
        "A numerical PASS is evidence, never proof, and never appears as "
        "`FORMALLY_VERIFIED` on its own."
    )
    if scope is None:
        return (
            "This bundle carries **no Lean certificate**, so it establishes no "
            "formal claim at all: nothing here was checked by the Lean "
            "kernel.\n\n" + tail
        )

    lines = [scope.headline(), ""]
    if not ships_certificate:
        lines += [
            "*(No `certificate.lean` is shipped, so the scope below describes "
            "the route that was selected, not a theorem the kernel accepted.)*",
            "",
        ]
    lines += [
        f"Proof-scope contract version `{SCOPE_CONTRACT_VERSION}`. The links "
        "in the table below are independent and are not combined into a "
        "single score.",
        "",
        "| Link in the chain | State | What that means |",
        "|---|---|---|",
    ]
    for name, value, prose in scope.explain():
        lines.append(f"| `{_cell(name)}` | `{_cell(value)}` | {_cell(prose)} |")

    answer = ("**yes**" if scope.certified_eif_relative_to_compiled_derivative
              else "**no**")
    checked = ("The Ψ → DΨ step is a formal symbolic calculation, checked by "
               "numerical falsification (where that ran); the Lean representer / "
               "EIF certificate starts from its result and does not check it.")
    value = scope.functional_derivative_lean
    if target_derivative_certificate_obtained(scope):
        derivative_step = (
            checked + " In addition, a target-derivative certificate was "
            f"obtained: Lean proved the step, to the extent of `{value}` (the "
            "path class named in the table above) — see `docs/trust-model.md`.")
    elif value == "NONE":
        derivative_step = (
            checked + " No target-derivative certificate was obtained for it "
            "in this bundle (`functional_derivative_lean`: `NONE`), so it is "
            "not proved in Lean here — see `docs/trust-model.md`.")
    else:
        derivative_step = (
            checked + f" The route also reports a Lean result for it (`{value}`) "
            "that is not independently statement-bound, so it is informational: "
            "no target-derivative certificate was obtained in this bundle — see "
            "`docs/trust-model.md`.")
    lines += [
        "",
        f"**Did Lean certify the candidate as the EIF relative to the "
        f"COMPILED derivative and the tangent-space specification?** "
        f"{answer} (`certified_eif_relative_to_compiled_derivative` in "
        f"`manifest.json`). {derivative_step} "
        f"(`docs/` is in the AutoEIF repository, not in this bundle; nothing "
        f"in this bundle needs it to re-check the certificate.)"
        + (f" This route has NO independently compiled derivative: certified "
           f"relative to the estimand-template derivative: "
           f"{'**yes**' if scope.certified_eif_relative_to_estimand_template else '**no**'} "
           f"(`certified_eif_relative_to_estimand_template`)."
           if scope.retained_derivative_binding == "ESTIMAND_TEMPLATE_BY_DESIGN" else ""),
        "",
        "### Reported here versus re-derived by the verifier",
        "",
        "Everything in the table above is **reported by `manifest.json`**. A "
        "manifest is a text file: it can be edited, and supplying the "
        "strongest value for every dimension makes the Boolean above come out "
        "`true` with no proof behind it. Do not read the table as evidence.",
        "",
        "`verify_bundle.sh` re-derives, from the artifact itself and from the "
        "kernel it runs in front of you: that the bundle's bytes match their "
        "recorded hashes; that `certificate.lean` compiles under the pinned "
        "toolchain; that every `#print axioms` record — wrapped lines "
        "reassembled — stays inside Lean's three standard axioms; that the "
        "headline theorem appears in that transcript exactly once; that the "
        "candidate hash is inside the Lean source; and whether the typed "
        "witness that binds the headline theorem to a declared statement is "
        "present and compiles. It recomputes the Boolean above from the "
        "reported dimensions and refuses the strong announcement when the "
        "manifest claims more than that evidence supports.",
        "",
        "Two things it does NOT re-derive. It does not repeat the audit's "
        "out-of-artifact replay, so the witness is checked as part of this "
        "file rather than re-stated in an environment the file cannot reach. "
        "And it does not re-elaborate the two structural equations tying "
        "`candidate` and the derivative to the formulas the report displays — "
        "`candidate_bound` and `derivative_bound` in `manifest.json` are "
        "reported values there, not re-derived ones; the script prints them "
        "under *What this bundle REPORTS* and refuses a manifest that claims "
        "the certification with either one false.",
        "",
        "Compiling a certificate EXECUTES it. This bundle records whether the "
        "run that produced it was contained (`elaboration_contained`, "
        "`containment_mechanism`), and `verify_bundle.sh` puts its own compile "
        "behind the same kind of boundary where the host provides one (`bwrap` "
        "with unprivileged user namespaces on Linux, `sandbox-exec` on macOS) "
        "-- otherwise it refuses unless you set AUTOEIF_ALLOW_UNCONTAINED=1, "
        "and then says so.",
        "",
        "What no local check can re-derive is whether the *declared statement* "
        "is the right statement for the estimand in `spec.json`. That is "
        "reported, and reading the Lean source is the only way to confirm it.",
        "",
        f"### {LIMITS_HEADING}",
        "",
    ]
    undischarged = scope.undischarged()
    if undischarged:
        lines += [f"- {item}" for item in undischarged]
    else:
        lines.append(NO_LIMITS_TEXT)

    if scope.notes:
        lines += ["", "### Route notes", ""]
        lines += [f"- {note}" for note in scope.notes]

    lines += ["", tail]
    return "\n".join(lines)


#: Header of ``PINNED_BUILD_REQUIRED.txt``. ``verify_bundle.sh`` skips lines
#: starting with ``#`` and blank lines; every other line is one module.
_PINNED_HEADER = (
    "# StatLean modules this certificate imports whose prebuilt .olean files are\n"
    "# not known to be identical to the pinned StatLean source ({rev}).\n"
    "# Build each listed module from that source into the directory named by\n"
    "# AUTOEIF_LEAN_LOCAL_BUILD before running verify_bundle.sh. One module per\n"
    "# line; lines starting with '#' are comments.{none}\n"
)


def _pinned_build_text(modules: List[str], statlean_rev: str) -> str:
    none = "" if modules else "\n# No module is listed: the prebuilt .olean files suffice."
    return (_PINNED_HEADER.format(rev=statlean_rev or "revision not recorded", none=none)
            + "".join(m + "\n" for m in modules))


def _pinned_note(ships_certificate: bool, modules: List[str]) -> str:
    """The ``REPRODUCE.md`` sentence on ``PINNED_BUILD_REQUIRED.txt``."""
    if not ships_certificate:
        return ""
    if not modules:
        return ("`PINNED_BUILD_REQUIRED.txt` lists no module: every StatLean module this "
                "certificate imports is one whose prebuilt `.olean` files are known to be "
                "identical to the pinned source.")
    listed = ", ".join(f"`{m}`" for m in modules)
    return ("`PINNED_BUILD_REQUIRED.txt` lists the StatLean modules this certificate imports "
            "whose prebuilt `.olean` files are not known to be identical to the pinned "
            f"source ({listed}). Build them from the pinned StatLean source into the directory "
            "named by `AUTOEIF_LEAN_LOCAL_BUILD` first; `verify_bundle.sh` prints the same "
            "list before it compiles.")


def _binding_note(ships_certificate: bool, candidate_bound: bool) -> str:
    """Section 1 of ``REPRODUCE.md``: whether THIS certificate has that binding."""
    if not ships_certificate:
        return "This bundle ships no certificate, so there is nothing to bind."
    if candidate_bound:
        return ("For this certificate the audit elaborated that equation "
                "(`candidate_bound: true` in `manifest.json`).")
    return ("For this certificate no such equation was elaborated "
            "(`candidate_bound: false` in `manifest.json`): only the hash ties the "
            "certificate to the node, so a generator fault that emitted a different "
            "definition under the same comment would not be detected by these checks.")


def _relative_inside(path: Path, root: Path) -> Optional[str]:
    """``path`` relative to ``root`` (POSIX form) when it is a file inside it."""
    try:
        rel = path.resolve().relative_to(root.resolve())
    except (OSError, ValueError):
        return None
    return rel.as_posix() if (root / rel).is_file() else None


#: Written after ``SHA256SUMS``, or ``SHA256SUMS`` itself: never listed in it.
_NOT_HASHED = ("manifest.json", "REPRODUCE.md", "SHA256SUMS")


def _unlisted_text(out: Path, files: dict) -> str:
    """The files in ``out`` that ``SHA256SUMS`` does not list, as prose.

    Read from the directory rather than assumed, so the sentence stays true
    when the directory also holds files this function did not write.
    """
    present = sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file())
    others = [name for name in present if name not in files and name not in _NOT_HASHED]
    named = [f"`{name}`" for name in ("manifest.json", "REPRODUCE.md")]
    named += [f"`{name}`" for name in others]
    named.append("`SHA256SUMS` itself")
    text = ", ".join(named[:-1]) + " and " + named[-1]
    if others:
        text += (" (" + ("that file is" if len(others) == 1 else "those files are")
                 + " not part of the bundle's recorded evidence)")
    return text


_REPRODUCE_HEAD = """# {title}

{opening}

## What is claimed

- **Estimand:** {estimand}
- **Model:** {model}
- **Verdict:** `{verdict}`
- **Proof route:** `{route}`

{claim_note}

"""

#: Opening paragraph of REPRODUCE.md, for a bundle with and without a certificate.
_OPENING_CERTIFICATE = (
    "This bundle is self-contained evidence. Nothing below trusts the process that\n"
    "produced it: you re-run the Lean kernel yourself and compare hashes.")
_OPENING_NO_CERTIFICATE = (
    "This bundle ships no Lean certificate, so there is no proof to re-run. What\n"
    "can be re-checked is that its files are the ones it was written with.")

#: REPRODUCE.md sections for a bundle that ships no certificate.
_REPRODUCE_NO_CERTIFICATE = """## 1. Check the files have not been altered

```bash
sha256sum -c SHA256SUMS      # every file listed in manifest.json (macOS: shasum -a 256 -c SHA256SUMS)
```

`SHA256SUMS` and the `files` table of `manifest.json` list the same files:
every file in this directory except {unlisted}.

`bash verify_bundle.sh .` checks the same hashes and then exits `4`: the bundle
ships no certificate, so there is nothing for the Lean kernel to re-check.

## 2. What this bundle does and does not establish

{scope_section}
"""

#: REPRODUCE.md sections for a bundle that ships a certificate.
_REPRODUCE_CERTIFICATE = """## 1. Check the candidate is the one that was certified

`canonical_ir.txt` holds the canonical form of the derived EIF. Its SHA-256 is

```
{candidate_sha}
```

That same hash appears inside `certificate.lean`, as a COMMENT. It is
provenance: it says which canonical node this certificate was generated from,
and it is what the check below compares. It is not, on its own, a binding —
a comment cannot constrain a Lean definition.

What ties the Lean definition to that node is the audit elaborating
`(candidate …).raw = <the node's term> := rfl` outside the artifact. Not every
proof route supplies that equation. {binding_note}

## 2. Check the certificate has not been altered

```bash
sha256sum -c SHA256SUMS      # every file listed in manifest.json (macOS: shasum -a 256 -c SHA256SUMS)
sha256sum certificate.lean
# expected: {certificate_sha}
```

`SHA256SUMS` and the `files` table of `manifest.json` list the same files:
every file in this directory except {unlisted}.

## 3. Re-run the proof

Everything needed is in this directory. `verify_bundle.sh` re-checks the bundle
from scratch — hashes, toolchain pin, compilation, axioms — and does **not**
re-derive the candidate, because re-running AutoEIF would only show that
AutoEIF agrees with itself. It needs no AutoEIF checkout: the certificate inlines the
`AutoEIF.PsiDeriv` prelude it depends on.

Requires Lean `{toolchain}` and StatLean at `{statlean_rev}` (read-only):

```bash
{command}
```

Point it at your environment if the defaults do not match:

```bash
AUTOEIF_LEAN_BIN=/path/to/lean4-{toolchain_version}/bin \\
AUTOEIF_LEAN_PREBUILT=/path/to/Stat-Lean \\
AUTOEIF_STATLEAN_SRC=/path/to/Stat-Lean \\
  bash verify_bundle.sh .
```

It exits `0` only when the kernel re-accepted the certificate; `3` means a
prerequisite of the Lean re-check was missing (the pinned Lean,
`AuditDriver.lean`, or the headline theorem name in `manifest.json`), which is a
failure and not a skip. Use `lean` directly, as the script does; `lake build`
would try to fetch or rebuild StatLean's dependencies instead of using the
pinned build.

{pinned_note}

A successful re-check prints the axiom list and no errors. It must read:

```
{axioms}
```

Any occurrence of `sorryAx` would mean the theorem is **not** proved.

## 4. What this bundle does and does not establish

{scope_section}
"""

_REPRODUCE_VERSIONS = """
## Versions

| Component | Value |
|---|---|
| AutoEIF commit | {autoeif_commit} |
| StatLean revision | `{statlean_rev}` |
| Lean toolchain | `{toolchain}` |
| mathlib revision | `{mathlib_rev}` |
"""


def _audit_driver_source():
    """Indirection so the import is local to bundle writing.

    Importing `runner` at module scope would drag the Lean
    configuration into every consumer of `bundle`, including those
    that only read a manifest.
    """
    from .formal.runner import audit_driver_source

    return audit_driver_source()


def write_bundle(
    result: PipelineResult,
    out_dir: Path | str,
    *,
    spec_dict: Optional[dict] = None,
    config: LeanConfig = DEFAULT_CONFIG,
    pdf: bool = True,
    provenance: Optional[dict] = None,
    report_extra: Optional[Callable[[str, str], tuple[str, str]]] = None,
    theorem: Optional[bool] = None,
) -> BundleManifest:
    """Write a complete, re-checkable bundle for ``result`` into ``out_dir``.

    Raises ``ScopeError`` when a certificate would be shipped without a proof
    scope, and ``FileNotFoundError`` when ``verify_bundle.sh`` cannot be
    located. Both checks run *first*, before any file is created: shipping a
    Lean artifact with no statement of what it covers, or an archive that tells
    its reader to run a checker it does not contain, are the exact failures
    this bundle format exists to prevent, so a half-written bundle must not
    survive them either.

    ``provenance`` is an execution envelope's ``{"assisted", "provenance",
    "refusal"}`` block (``assist_provenance.block_of``). When it says
    ``assisted``, ``report.md``, ``report.json`` and ``manifest.json`` carry
    it; otherwise every file is written exactly as without it.

    ``report_extra`` maps the bundle's ``(report.md, report.json)`` text to the
    text to write (the ``--assist`` section of requests the provider rejected);
    the recorded file hashes are those of the written text.

    ``pdf`` writes ``report.pdf``; ``theorem`` writes ``theorem.pdf`` and
    defaults to ``pdf``. Every file written here is listed in ``SHA256SUMS``, so
    a caller that wants ``theorem.pdf`` in a bundle passes ``theorem=True``
    rather than rendering it into the directory afterwards.
    """
    # Read before anything is written. The verifier is not an optional extra —
    # `REPRODUCE.md` and `manifest.json` both name it as *the* command to run —
    # so discovering it is missing after eight files are on disk would leave an
    # archive that documents a command nobody can execute.
    verifier_text = verifier_source()
    ships_certificate = _ships_certificate(result)
    raw_scope = _recorded_scope(result)
    if ships_certificate:
        scope: Optional[ProofScope] = require_scope(raw_scope)
    elif raw_scope is not None:
        # No certificate, but the route still declared its coverage. Validate it
        # anyway — a malformed scope is a broken artifact whether or not Lean ran.
        scope = require_scope(raw_scope)
    else:
        scope = None

    # The pipeline retains the nodes and their recorded serialization/hash.
    # Refuse edits between checking and bundling rather than generating an
    # estimator from one node while the report names a different candidate.
    from .ir import candidate_hash, serialize

    for label, node, recorded_ir, recorded_hash in (
        ("candidate", result.candidate_node, result.candidate_ir, result.candidate_sha),
        ("derivative", result.derivative_node, result.derivative_ir, result.derivative_sha),
    ):
        if node is not None and (serialize(node) != recorded_ir or candidate_hash(node) != recorded_hash):
            raise ValueError(f"bundle {label} bindings do not match the retained IR")

    # Bind a caller-supplied source to the source actually checked. Parse it
    # through the public interface, allowing equivalent defaults/comments but
    # never a different target, model, tangent or sampling declaration.
    if spec_dict is not None:
        from .spec import ProblemSpec

        supplied = ProblemSpec.from_dict(spec_dict)
        supplied.validate()
        if spec_record(supplied, typed_stages=True) != spec_record(result.spec, typed_stages=True):
            raise ValueError("bundle source does not match the checked specification")

    # Snapshot the bytes once: a changed artifact must not inherit a prior
    # checker's hash, and the bytes checked here must be the bytes shipped.
    certificate_bytes = None
    if ships_certificate:
        formal = result.formal
        certificate_bytes = Path(getattr(formal, "artifact_path")).read_bytes()
        recorded_sha = getattr(formal, "certificate_sha", None)
        if recorded_sha and hashlib.sha256(certificate_bytes).hexdigest() != recorded_sha:
            raise ValueError("bundle certificate bytes do not match the recorded certificate hash")

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    files: dict = {}

    # --- input -----------------------------------------------------------
    if spec_dict is None:
        spec_dict = spec_record(result.spec)
    spec_text = json.dumps(spec_dict, indent=2, sort_keys=True)
    (out / "spec.json").write_text(spec_text, encoding="utf-8")
    files["spec.json"] = _sha256_text(spec_text)

    # --- candidate -------------------------------------------------------
    withheld = is_withheld(result)
    if withheld:
        # Output gate: the identity and the reasons, never a formula.
        (out / "canonical_ir.txt").write_text(
            "(candidate withheld; see candidate.json for the reason codes)\n",
            encoding="utf-8")
        candidate_json = json.dumps({
            "candidate_withheld": dict(result.candidate_withheld),
            "sha256": result.candidate_sha,
        }, indent=2, sort_keys=True)
    else:
        (out / "canonical_ir.txt").write_text(result.candidate_ir + "\n", encoding="utf-8")
        candidate_json = json.dumps({
            "sympy": str(result.candidate_sympy),
            "latex": result.candidate_latex,
            "canonical_ir": result.candidate_ir,
            "sha256": result.candidate_sha,
        }, indent=2, sort_keys=True)
    files["canonical_ir.txt"] = _sha256_file(out / "canonical_ir.txt")
    (out / "candidate.json").write_text(candidate_json, encoding="utf-8")
    files["candidate.json"] = _sha256_text(candidate_json)

    # --- certificate -----------------------------------------------------
    cert_sha = ""
    axioms: list = []
    pinned_build: List[str] = []
    f = result.formal
    if certificate_bytes is not None:
        src = certificate_bytes.decode("utf-8")
        (out / "certificate.lean").write_bytes(certificate_bytes)
        files["certificate.lean"] = _sha256_file(out / "certificate.lean")
        # `or` rather than a getattr default of the wrong type: the attribute
        # is a str. The fallback is the hash of the bytes just written, which is
        # the right answer whenever the runner did not record one.
        cert_sha = str(getattr(f, "certificate_sha", None) or files["certificate.lean"])
        axioms = list(getattr(f, "axioms", None) or [])
        (out / "axioms.txt").write_text(
            (", ".join(axioms) if axioms else "(none recorded)") + "\n", encoding="utf-8")
        files["axioms.txt"] = _sha256_file(out / "axioms.txt")
        # What Lean said, when it rejected the certificate: standard output, where
        # Lean writes its diagnostics, with file-system paths removed. The report
        # shows the first lines (`Lean errors (first lines)`); this is the rest.
        lean_stdout = getattr(f, "stdout", "") or ""
        if getattr(f, "status", None) == "PROOF_FAILED" and lean_stdout:
            from .formal.lean_errors import MAX_CHARS, redact_paths

            (out / "lean_output.txt").write_text(
                redact_paths(lean_stdout)[:MAX_CHARS], encoding="utf-8")
            files["lean_output.txt"] = _sha256_file(out / "lean_output.txt")

        # The prerequisite a reader would otherwise discover as an
        # "unknown identifier" error inside someone else's proof. Written as a
        # plain line-per-module file as well as into the manifest, so
        # `verify_bundle.sh` can read it with no JSON parser.
        pinned_build = _needs_pinned_build(src)
        (out / "PINNED_BUILD_REQUIRED.txt").write_text(
            _pinned_build_text(pinned_build,
                               getattr(f, "statlean_rev", "") or config.statlean_rev),
            encoding="utf-8")
        files["PINNED_BUILD_REQUIRED.txt"] = _sha256_file(
            out / "PINNED_BUILD_REQUIRED.txt")

        # The trusted auditor travels WITH the certificate.
        #
        # `verify_bundle.sh` re-reads the axioms from the compiled module rather
        # than from what the certificate printed about itself, and the program
        # that does that is `AuditDriver.lean`. Without it in the bundle, the
        # only account of the axioms available to an outside reader is the
        # certificate's own — which is the arrangement the driver exists to
        # replace. The verifier refuses to proceed in that case, so shipping the
        # driver is what makes a bundle checkable at all, not an extra.
        #
        # It has no dependencies beyond `import Lean`, so a reader can audit
        # the auditor.
        driver = _audit_driver_source()
        if driver is not None:
            (out / "AuditDriver.lean").write_text(driver, encoding="utf-8")
            files["AuditDriver.lean"] = _sha256_file(out / "AuditDriver.lean")

    # --- estimating function, bound to the certified candidate -----------
    # Generated from `candidate_node` — THE canonical node the certificate is
    # about — rather than re-parsed from the SymPy rendering, so any estimand's
    # nuisances and per-arm centring scalars are rendered.
    try:
        from .estimator import to_numpy_source

        node = result.candidate_node
        if withheld:
            node = None
        elif node is None and result.candidate_sympy is not None:
            # Only for a caller that built a result without the node; the
            # pipeline always sets it.
            import sympy as sp

            from .ir import from_sympy

            raw = result.candidate_sympy
            psi = sp.Symbol("psi_plug", real=True)
            raw = raw.xreplace({it: psi for it in raw.atoms(sp.Integral)})
            node = from_sympy(raw, param_names={"psi_plug"})
        if node is not None:
            est_src = to_numpy_source(
                node, estimand=result.spec.estimand.describe(),
                sha=result.candidate_sha, ir=result.candidate_ir,
                verdict=str(result.verdict))
            (out / "estimator.py").write_text(est_src, encoding="utf-8")
            files["estimator.py"] = _sha256_text(est_src)
    except Exception as exc:  # never let codegen break the evidence bundle
        (out / "estimator_error.txt").write_text(str(exc), encoding="utf-8")
        files["estimator_error.txt"] = _sha256_file(out / "estimator_error.txt")

    # --- reports ---------------------------------------------------------
    # A withheld run is rendered from its publication view: no artifact path,
    # no Lean process output (see withheld_view).
    shown = published_view(result)
    md, js = to_markdown(shown), to_json(shown)
    assist_label = provenance if provenance and provenance.get("assisted") else None
    if assist_label is not None:
        from .assist_provenance import label_report

        md, js = label_report(md, js, assist_label)
    if report_extra is not None:
        md, js = report_extra(md, js)
    (out / "report.md").write_text(md, encoding="utf-8")
    (out / "report.json").write_text(js, encoding="utf-8")
    files["report.md"] = _sha256_text(md)
    files["report.json"] = _sha256_text(js)

    if pdf:
        try:
            from .report_pdf import render_pdf

            render_pdf(shown, out / "report.pdf")
            files["report.pdf"] = _sha256_file(out / "report.pdf")
        except Exception as exc:  # typesetting must never break the bundle
            (out / "report_pdf_error.txt").write_text(str(exc), encoding="utf-8")
            files["report_pdf_error.txt"] = _sha256_file(out / "report_pdf_error.txt")
        # The LaTeX source is kept beside the PDF (also when typesetting
        # failed, for diagnosis), so it is hashed like every other file.
        if (out / "report.tex").is_file():
            files["report.tex"] = _sha256_file(out / "report.tex")

    if pdf if theorem is None else theorem:
        # The mathematical result, stated as a theorem. `report.pdf` answers
        # "what did the machine check?"; this answers "what was proved?", which
        # is the question a reader of the estimand actually has. Same rule: a
        # failure to typeset must never break the bundle, because the verdict
        # does not depend on it. Written here, before SHA256SUMS, so that it is
        # listed like every other shipped file.
        try:
            from .theorem_pdf import render_theorem_pdf

            render_theorem_pdf(shown, out / "theorem.pdf")
            files["theorem.pdf"] = _sha256_file(out / "theorem.pdf")
        except Exception as exc:
            (out / "theorem_pdf_error.txt").write_text(str(exc), encoding="utf-8")
            files["theorem_pdf_error.txt"] = _sha256_file(out / "theorem_pdf_error.txt")
        if (out / "theorem.tex").is_file():
            files["theorem.tex"] = _sha256_file(out / "theorem.tex")

    # --- the runner's own copy of the certificate --------------------------
    # When the run's artifact directory lies inside the bundle directory (the
    # CLI's `--out-dir` puts it under `lean/`), the file the report names as
    # "Generated artifact" is in the bundle too. It holds the same bytes as
    # `certificate.lean` (checked above against the recorded hash), and it is
    # hashed like every other shipped file.
    if certificate_bytes is not None:
        runner_copy = _relative_inside(Path(getattr(f, "artifact_path")), out)
        if runner_copy is not None and runner_copy != "certificate.lean":
            files[runner_copy] = _sha256_file(out / runner_copy)

    # --- the re-checker, shipped with the evidence -----------------------
    # A bundle that tells the reader to run a script living in the AutoEIF
    # checkout is not self-contained: the whole point is that someone with
    # `lean` and the pinned StatLean can re-check the certificate without this
    # repository. So the checker travels inside the bundle, and the recorded
    # command is relative to the bundle directory rather than to a checkout.
    # `verifier_text` was resolved before any file was written, so there is no
    # branch here in which the command names something that is not present.
    (out / _VERIFIER_NAME).write_text(verifier_text, encoding="utf-8")
    (out / _VERIFIER_NAME).chmod(0o755)
    files[_VERIFIER_NAME] = _sha256_file(out / _VERIFIER_NAME)
    command = f"bash {_VERIFIER_NAME} ."

    # `sha256sum -c` format, so integrity needs no JSON parser and no Python —
    # only the tool a Lean reader already has. SHA256SUMS is itself excluded:
    # a manifest cannot hash the file that lists the hashes.
    if files:
        (out / "SHA256SUMS").write_text(
            "".join(f"{sha}  {name}\n" for name, sha in sorted(files.items())),
            encoding="utf-8")

    claim_note = {
        Verdict.FORMALLY_VERIFIED:
            "The Lean kernel checked this candidate against StatLean.",
        Verdict.NUMERICALLY_VERIFIED_ONLY:
            "**No formal proof.** The candidate survived independent numerical "
            "falsification only; there is nothing here for Lean to re-check.",
        Verdict.FORMAL_PROOF_FAILED:
            "**A proof was attempted and did not check.** Lean's diagnostics "
            "are under \"Lean errors (first lines)\" in `report.md`"
            + (" and, in full, in `lean_output.txt`." if "lean_output.txt" in files
               else "."),
        Verdict.FORMAL_VERIFICATION_NOT_COMPLETED:
            "**The Lean run did not finish.** A budget expired or the process "
            "was killed, so nothing was established in either direction. This "
            "bundle records an unfinished attempt, not a result.",
    }.get(result.verdict,
          "See the report for what was and was not established.")
    if withheld:
        claim_note = ("**No candidate is released.** " + withheld_note(result)
                      + " This bundle ships no Lean certificate and no formula.")
    if scope is not None and ships_certificate:
        # The headline a reader meets first must be exactly as strong as the
        # scope allows — no stronger. `ProofScope.headline` is the single place
        # that sentence is phrased, so this cannot drift from the report.
        claim_note = (scope.headline()
                      + "\n\nSection 4 below breaks that down link by link.")
    target_request = getattr(result, "target_derivative_request", None)
    if target_request:
        # Only for a run that requested the target-derivative proof
        # (on by default in the CLI): say here, too, whether it was obtained.
        # Not for a verdict decided before any candidate existed; the record
        # itself still goes into the manifest below.
        from .target_derivative_request import markdown_lines, rendered_record

        if rendered_record(result):
            claim_note += "\n\n" + "\n".join(markdown_lines(target_request)).rstrip()

    manifest = BundleManifest(
        verdict=result.verdict,
        estimand=result.spec.estimand.describe(),
        model=result.spec.model.describe(),
        proof_route=result.route or "(none)",
        theorem=getattr(f, "theorem", "") or "",
        autoeif_commit=autoeif_commit(),
        statlean_rev=getattr(f, "statlean_rev", "") or config.statlean_rev,
        lean_toolchain=getattr(f, "lean_toolchain", "") or config.toolchain,
        mathlib_rev=config.mathlib_rev,
        spec_sha256=files["spec.json"],
        candidate_sha256=result.candidate_sha,
        certificate_sha256=cert_sha,
        axioms=axioms,
        verification_command=command,
        files=files,
        proof_scope=scope.to_dict() if scope is not None else None,
        certified_eif_relative_to_compiled_derivative=bool(
            scope is not None
            and scope.certified_eif_relative_to_compiled_derivative),
        certified_eif_relative_to_estimand_template=bool(
            scope is not None
            and scope.certified_eif_relative_to_estimand_template),
        certificate_type_checked=bool(getattr(f, "type_checked", False)),
        candidate_bound=bool(getattr(f, "candidate_bound", False)),
        derivative_bound=bool(getattr(f, "derivative_bound", False)),
        elaboration_contained=bool(getattr(f, "contained", False)),
        containment_mechanism=str(getattr(f, "containment", "none") or "none"),
        type_witness_theorem=(
            (getattr(f, "theorem", "") + _WITNESS_SUFFIX)
            if getattr(f, "type_checked", False) and getattr(f, "theorem", "")
            else ""),
        scope_contract_version=SCOPE_CONTRACT_VERSION,
        requires_pinned_build=pinned_build,
    )
    manifest_text = manifest.to_json()
    if assist_label is not None:
        # Optional: written only for an assisted result; an unassisted
        # manifest carries none of these keys.
        from .assist_provenance import BLOCK_KEYS

        manifest_text = json.dumps({**json.loads(manifest_text),
                                    **{key: assist_label[key] for key in BLOCK_KEYS}},
                                   indent=2, sort_keys=True, ensure_ascii=False)
    if target_request:
        # Optional, like the block above: written only when the proof was
        # requested; every other manifest carries no such key.
        manifest_text = json.dumps({**json.loads(manifest_text),
                                    "target_derivative_request": target_request},
                                   indent=2, sort_keys=True, ensure_ascii=False)
    (out / "manifest.json").write_text(manifest_text, encoding="utf-8")

    ships_lean = certificate_bytes is not None
    template = (_REPRODUCE_HEAD
                + (_REPRODUCE_CERTIFICATE if ships_lean else _REPRODUCE_NO_CERTIFICATE)
                + _REPRODUCE_VERSIONS)
    (out / "REPRODUCE.md").write_text(
        template.format(
            title="Reproducing this certificate" if ships_lean else "Re-checking this bundle",
            opening=_OPENING_CERTIFICATE if ships_lean else _OPENING_NO_CERTIFICATE,
            estimand=manifest.estimand,
            model=manifest.model,
            verdict=manifest.verdict,
            route=manifest.proof_route,
            claim_note=claim_note,
            candidate_sha=manifest.candidate_sha256 or "(none)",
            certificate_sha=manifest.certificate_sha256 or "(no certificate)",
            toolchain=manifest.lean_toolchain,
            toolchain_version=manifest.lean_toolchain.rsplit(":v", 1)[-1],
            statlean_rev=manifest.statlean_rev,
            mathlib_rev=manifest.mathlib_rev,
            command=command,
            axioms=", ".join(axioms) if axioms else "(none recorded)",
            autoeif_commit=_describe_commit(manifest.autoeif_commit),
            scope_section=_scope_section(scope, ships_certificate),
            binding_note=_binding_note(ships_lean, manifest.candidate_bound),
            unlisted=_unlisted_text(out, files),
            pinned_note=_pinned_note(ships_lean, pinned_build),
        ),
        encoding="utf-8",
    )
    return manifest
