"""The report and the bundle of ``lean-assist``.

A report says, in its first lines, who wrote what and what has NOT been established. The result is an LLM-assisted result of
AutoEIF: AutoEIF runs the system pipeline, orchestrates the model, checks the proof with the Lean kernel and bundles the
evidence, while the statement is written by a model and its fidelity rests on the person who confirms it. The report carries
the system's own verdict of the candidate unchanged (``system``) and, apart from it, the model-written Lean work
(``llm_lean``). It never uses the vocabulary of the deterministic certificate path (``FORMALLY_VERIFIED``, a proof scope, a
certification basis) for the model's work.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

REPORT_SCHEMA = "autoeif_lean_assist_report_v1"
BUNDLE_KIND = "llm_lean_assist"
#: ``report.json`` / ``manifest.json``: the kind of the result and who wrote its statement.
RESULT_KIND = "llm_assisted"
STATEMENT_AUTHORSHIP = "language_model"

_LEAD = "This is an LLM-assisted result of AutoEIF. "
_NOT_DERIVED = "The statement was not produced by AutoEIF's deterministic derivation"
#: The first paragraph of every report; ``{sha}`` is the SHA-256 of ``Statement.lean``. A report whose proof was accepted.
BANNER_PROVED = (_LEAD + "A language model wrote the Lean theorem and its proof; AutoEIF ran the system pipeline, checked the "
                 "proof with the Lean kernel and bundled the evidence. " + _NOT_DERIVED + ": it is the statement you "
                 "confirmed (SHA-256 {sha}), so how faithful it is rests on your confirmation.")
#: The same, when the run used ``--yes``: nobody confirmed the statement.
BANNER_PROVED_UNATTENDED = (_LEAD + "A language model wrote the Lean theorem and its proof; AutoEIF ran the system pipeline, "
                            "checked the proof with the Lean kernel and bundled the evidence. " + _NOT_DERIVED + ": it is the "
                            "statement that `--yes` let through without a person's confirmation (SHA-256 {sha}), so nobody "
                            "has judged how faithful it is.")
BANNER_NOT_PROVED = (_LEAD + "A language model wrote the Lean theorem statement (SHA-256 {sha}) and AutoEIF ran the system "
                     "pipeline and the proof loop. " + _NOT_DERIVED + ", so how faithful it is rests on your "
                     "confirmation. No proof of it has been accepted by the Lean kernel.")
BANNER_NOT_PROVED_UNATTENDED = (_LEAD + "A language model wrote the Lean theorem statement (SHA-256 {sha}) and AutoEIF ran the "
                                "system pipeline and the proof loop. " + _NOT_DERIVED + ", and `--yes` let it through without "
                                "a person's confirmation. No proof of it has been accepted by the Lean kernel.")
BANNER_UNCONFIRMED = (_LEAD + "A language model wrote the Lean theorem statement{shaclause}, which has NOT been confirmed by "
                      "you, so no proof of it has been attempted. " + _NOT_DERIVED + ": how faithful it is rests on your "
                      "confirmation.")
BANNER_FAILED = (_LEAD + "A language model was asked to write a Lean theorem statement and no statement passed the system's "
                 "checks. No statement was produced and no proof has been attempted.")
#: ``STATEMENT_FAILED`` with ``SANITY_DEFECT_UNRESOLVED``: ``--yes`` met a statement that the counterexample check flags.
BANNER_FAILED_FLAGGED = (_LEAD + "A language model wrote a Lean theorem statement (SHA-256 {sha}) that passed the system's "
                         "checks, and the counterexample check (model output, advisory) still flags it as false or vacuous as "
                         "written. `--yes` does not let such a statement through, so it was not confirmed and no proof has been "
                         "attempted. " + _NOT_DERIVED + ".")
#: ``STATEMENT_FAILED`` with a stop of the statement stage (:data:`STATEMENT_STOPS`); ``{stop}`` says which, ``{written}`` whether a
#: statement had passed the system's checks before the stop.
BANNER_FAILED_STOPPED = (_LEAD + "A language model was asked to write a Lean theorem statement, and the statement stage was "
                         "stopped ({stop}) before any statement reached the confirmation step. {written} No proof has been "
                         "attempted.")
#: The stops of the statement stage (``llm_lean.reason_code``) and what each says in :data:`BANNER_FAILED_STOPPED`.
STATEMENT_STOPS = {"COST_LIMIT": "the cost ceiling was reached", "PROVIDER_FAILURES": "the provider failed repeatedly",
                   "PROVIDER_UNAVAILABLE": "the provider could not be asked", "LEAN_UNAVAILABLE": "Lean is not available"}
_STOPPED_WRITTEN = ("A statement had passed the system's checks (static checks and the Lean compile) before the stop; its "
                    "reviews were not completed and it was not confirmed (the attempts below list it).")
_STOPPED_NONE = "No statement had passed the system's checks before the stop."
BANNER_NOT_RUN = (_LEAD + "No language model was asked and no Lean statement was written, so there is nothing to confirm and "
                  "nothing to prove.")

#: ``llm_lean.status`` values.
PROVED = "PROVED"
NOT_PROVED = "NOT_PROVED"
#: ``proof_attempts[].status`` of an attempt that stopped before its first proof round (nothing was checked).
NOT_STARTED = "NOT_STARTED"
STATEMENT_NOT_CONFIRMED = "STATEMENT_NOT_CONFIRMED"
STATEMENT_FAILED = "STATEMENT_FAILED"
NOT_RUN = "NOT_RUN"

#: The command's own exit codes (documented in docs/getting-started.md; no other command uses this table).
EXIT_PROVED = 0
EXIT_USAGE = 2
EXIT_NOT_RUN = 3
EXIT_RESOURCE = 13          # a resource the package ships (the library block) is missing or is not its pinned text
EXIT_NOT_PROVED = 10
EXIT_PROVED_UNCONFIRMED = 12
EXIT_STATEMENT_NOT_CONFIRMED = 20
EXIT_STATEMENT_FAILED = 21
# 15 (Lean required) is the code of every command that needs Lean: autoeif.formal.requirement.EXIT_LEAN_REQUIRED.

EXIT_BY_STATUS = {PROVED: EXIT_PROVED, NOT_PROVED: EXIT_NOT_PROVED, STATEMENT_NOT_CONFIRMED: EXIT_STATEMENT_NOT_CONFIRMED,
                  STATEMENT_FAILED: EXIT_STATEMENT_FAILED, NOT_RUN: EXIT_NOT_RUN}

UNATTENDED_NOTE = "statement NOT confirmed by a person"


def fidelity_sentence(confirmation: Optional[Dict[str, Any]]) -> str:
    """Who, if anyone, judged how faithful the statement is: derived from how it was confirmed."""
    who = confirmed_by(confirmation)
    if who == "person":
        return "its fidelity rests on the person who confirmed it (`--confirm-statement` with its hash)"
    if who == "yes_flag":
        return "`--yes` let it through without a person's confirmation, so its fidelity has not been judged by anyone"
    return "it has not been confirmed, so its fidelity has not been judged by anyone"


def headline_check_sentence(confirmation: Optional[Dict[str, Any]]) -> str:
    """Which statement the accepted headline was re-checked against, derived from how it was confirmed."""
    if confirmed_by(confirmation) == "person":
        return "byte-identical to the one you confirmed"
    return "byte-identical to the statement that `--yes` let through (nobody confirmed it)"


def lower_bound_note(unknown_calls: int) -> str:
    """The words that go with a total that leaves out calls whose usage is unknown."""
    return f"lower bound ({unknown_calls} call{'s' if unknown_calls != 1 else ''} with unknown usage)" if unknown_calls else ""


def describe_total(total: Dict[str, Any], *, no_prices: str = "cost unknown: no price table", cost_note: str = "") -> str:
    """One phrase for calls, tokens and cost: ``12 calls, 100 prompt and 50 completion tokens, 0.0610 USD``; a total that leaves out
    calls of unknown usage ends with ``; lower bound (N calls with unknown usage)``."""
    text = (f"{total.get('calls', 0)} calls, {total.get('prompt_tokens', 0):,} prompt and {total.get('completion_tokens', 0):,} "
            "completion tokens, ")
    text += f"{total['cost_usd']:.4f} USD{cost_note}" if total.get("cost_usd") is not None else no_prices
    note = lower_bound_note(int(total.get("calls_with_unknown_usage", 0) or 0))
    if note:
        text += f"; {note}"
        if total.get("cost_usd_upper_bound") is not None:
            text += f", at most {total['cost_usd_upper_bound']:.4f} USD if each used its whole output limit"
    return text


def banner(status: str, statement_sha: str = "", *, unattended: bool = False, reason_code: str = "",
           statement_compiled: bool = False) -> str:
    """The first paragraph of the report for ``status``; ``statement_sha`` is the SHA-256 of ``Statement.lean`` when there is one,
    ``unattended`` is true when the run used ``--yes`` (no person confirmed the statement).

    A ``STATEMENT_FAILED`` banner follows ``reason_code`` (``llm_lean.reason_code``): ``SANITY_DEFECT_UNRESOLVED`` (a statement
    exists, ``--yes`` did not let it through), a stop of the statement stage (:data:`STATEMENT_STOPS`; ``statement_compiled``
    says whether a statement had passed the system's checks before it), or no statement passing the checks."""
    if status == PROVED:
        text = BANNER_PROVED_UNATTENDED if unattended else BANNER_PROVED
    elif status == NOT_PROVED:
        text = BANNER_NOT_PROVED_UNATTENDED if unattended else BANNER_NOT_PROVED
    elif status == STATEMENT_FAILED and reason_code == "SANITY_DEFECT_UNRESOLVED":
        text = BANNER_FAILED_FLAGGED
    elif status == STATEMENT_FAILED and reason_code in STATEMENT_STOPS:
        text = BANNER_FAILED_STOPPED.format(stop=STATEMENT_STOPS[reason_code],
                                            written=_STOPPED_WRITTEN if statement_compiled else _STOPPED_NONE)
    else:
        text = {STATEMENT_NOT_CONFIRMED: BANNER_UNCONFIRMED, STATEMENT_FAILED: BANNER_FAILED, NOT_RUN: BANNER_NOT_RUN}[status]
    return text.format(sha=statement_sha, shaclause=f" (SHA-256 {statement_sha})" if statement_sha else "")


def confirmed_by(confirmation: Optional[Dict[str, Any]]) -> Optional[str]:
    """``"person"`` (``--confirm-statement`` named the hash), ``"yes_flag"`` (``--yes``) or ``None`` (not confirmed)."""
    if not confirmation:
        return None
    return "person" if confirmation.get("confirmed_by_person") else "yes_flag"


def exit_code(status: str, confirmation: Optional[Dict[str, Any]]) -> int:
    """0 only for a proof of a statement the user confirmed by its hash; 12 for the same under ``--yes``."""
    if status == PROVED and confirmation and not confirmation.get("confirmed_by_person"):
        return EXIT_PROVED_UNCONFIRMED
    return EXIT_BY_STATUS[status]


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# --------------------------------------------------------------------------------------------
# the report
# --------------------------------------------------------------------------------------------
def build_report(*, status: str, system: Dict[str, Any], llm_lean: Dict[str, Any]) -> Dict[str, Any]:
    """The JSON report. ``system`` is the system's own result, untouched; ``llm_lean`` is the model-written work."""
    llm = dict(llm_lean)
    llm["status"] = status
    conf = llm.get("confirmation")
    llm["exit_code"] = exit_code(status, conf)
    sha = (llm.get("statement") or {}).get("sha256", "")
    compiled = any(isinstance(row, dict) and row.get("outcome") == "COMPILED" for row in llm.get("attempts") or ())
    return {"schema": REPORT_SCHEMA,
            "notice": banner(status, sha, unattended=confirmed_by(conf) == "yes_flag",
                             reason_code=str(llm.get("reason_code") or ""), statement_compiled=compiled),
            "result_kind": RESULT_KIND, "statement_authorship": STATEMENT_AUTHORSHIP,
            "statement_confirmed_by": confirmed_by(conf), "system": system, "llm_lean": llm}


def _fence(text: str, lang: str = "") -> str:
    return f"```{lang}\n{text.rstrip()}\n```\n"


def render_markdown(report: Dict[str, Any], *, reading: str = "", fidelity: str = "", statement_part: str = "") -> str:
    """The Markdown report. The banner is its first paragraph."""
    llm, system = report["llm_lean"], report["system"]
    lines: List[str] = ["# AutoEIF lean-assist report", "", report["notice"], ""]
    lines += ["## Status", "", f"- **llm_lean status: `{llm['status']}`**" + (f" ({llm['reason_code']})" if llm.get("reason_code") else ""),
              f"- exit code: {llm['exit_code']}"]
    if llm.get("reason"):
        lines.append(f"- reason: {llm['reason']}")
    if llm.get("hint"):
        lines.append(f"- what to do: {llm['hint']}")
    lines += ["", "## The system's own result (unchanged)", "",
              f"- **Verdict: `{system['verdict']}`** (the exit code `derive-report` gives this input: "
              f"{system.get('derive_report_exit_code', 'n/a')})"]
    cand = system.get("candidate") or {}
    if cand:
        lines += [f"- Candidate EIF (system): `{cand.get('sympy', '')}`", f"- Candidate SHA-256: `{cand.get('sha256', '')}`"]
    lines += ["- The system's report is in `system/report.md`. It derived the candidate and checked it numerically; it has no "
              "Lean certificate for it. Nothing below changes that verdict.", ""]
    cands = llm.get("candidates")
    if cands:
        lines += ["## Statement candidates (written by a language model; compare them and confirm one)", ""]
        for c in cands:
            if c.get("sha256"):
                lines += [f"### Candidate {c['index']}: `{c['sha256']}`", "", f"- file: `{c.get('file', '')}`",
                          f"- counterexample check (advisory): `{c.get('sanity', 'not run')}`; fidelity review (advisory): "
                          f"`{c.get('fidelity_verdict', 'not asked')}`; hypotheses sufficient (its answer): `{c.get('sufficient', 'not asked')}`"]
                if c.get("duplicate_of"):
                    lines.append(f"- the same text as candidate {c['duplicate_of']}")
                lines += ["- hypotheses as written:"] + [f"  - `{h}`" for h in c.get("hypotheses", [])]
                lines += [f"- conclusion as written: `{c.get('conclusion', '')}`", ""]
            else:
                lines += [f"### Candidate {c['index']}: no statement", "", f"- {c.get('reason', 'no statement passed the checks')}", ""]
    st = llm.get("statement")
    if st:
        lines += ["## The statement (written by a language model)", "",
                  f"- SHA-256 of `Statement.lean`: `{st['sha256']}`", f"- headline theorem: `{st['headline']}`",
                  "- form: the candidate is in L2 with mean zero, and the functional recomputed under every bounded "
                  "mean-zero score path has the two-sided derivative `∫ phi · s dP` at 0 (nonparametric model: the tangent "
                  "space is all of L2_0(P)).", ""]
        if st.get("library"):
            lines += [f"- frozen library block: `{st['library']['name']}` version {st['library']['version']}, sha256 "
                      f"`{st['library']['sha256']}` (written by the repository, not by the model)", ""]
        if reading.strip():
            lines += ["### Plain-language reading (model-written; advisory)", "", _fence(reading)]
        lines += ["### Variables and hypotheses, read from the theorem by the system", ""]
        for b in st.get("binders", []):
            lines.append(f"- `{b['text']}`" + ("  (hypothesis by name)" if b.get("hypothesis") else ""))
        lines += ["", f"Conclusion as written: `{st.get('conclusion', '')}`", ""]
        if st.get("frozen_definitions"):
            lines += ["### Definitions used by the statement (frozen; written by the repository, not by the model)", ""]
            for d in st["frozen_definitions"]:
                lines += [f"- `{d['name']}` ({d['source']}):", "", _fence(d["text"], "lean")]
        san = st.get("sanity", {})
        lines += ["### Reviews by a language model (advisory; never evidence)", "",
                  f"- counterexample check (\"is it false as written?\"): `{san.get('status', 'not run')}`",
                  f"- fidelity review (a second call): `{st.get('fidelity_verdict', 'not asked')}`; hypotheses sufficient "
                  f"(its answer): `{st.get('sufficient', 'not asked')}`", ""]
        if fidelity.strip():
            lines += [_fence(fidelity)]
        if statement_part.strip():
            lines += ["### The statement as written (Lean, after the fixed prelude)", "", _fence(statement_part, "lean")]
    conf = llm.get("confirmation")
    lines += ["## Confirmation of the statement", ""]
    if not conf and llm.get("proof_attempts"):
        lines += ["- not confirmed: no proof of this statement has been attempted; the proof rounds listed below were made "
                  "on the earlier statement it replaces."]
    elif not conf:
        lines += ["- not confirmed: no proof was attempted."]
    elif conf.get("confirmed_by_person"):
        lines += [f"- confirmed with `--confirm-statement {conf['statement_sha256']}`: the user named the hash of the "
                  "statement shown above."]
    else:
        lines += [f"- **{UNATTENDED_NOTE}**: the run used `--yes`, which confirms nothing; nobody read this statement before "
                  "the proof was attempted."]
    pr = llm.get("proof")
    if pr:
        lines += ["", "## The proof loop", "",
                  f"- rounds used: {pr['rounds_used']} of at most {pr['max_rounds']}; stop: `{pr['stop']}`",
                  f"- lemmas accepted along the way: {', '.join(pr['accepted_lemmas']) or 'none'}; "
                  f"open at the end: {', '.join(pr.get('open_lemmas', [])) or 'none'}"]
        if pr.get("stalled_item"):
            lines.append(f"- the open lemma that was not attempted: `{pr['stalled_item']}`")
        if pr.get("seed", {}).get("offered"):
            lines.append(f"- lemmas carried over from the earlier statement: kept {', '.join(pr['seed']['kept']) or 'none'}; "
                         f"dropped {', '.join(pr['seed']['dropped']) or 'none'}")
        g = llm.get("guards")
        if g:
            lines.append(f"- stall guards: stall rounds {g['stall_rounds']}, deferral rounds {g['deferral_rounds']}, "
                         f"false-statement rounds {g['false_rounds']} (0 = off)")
    att = llm.get("proof_attempts")
    if att:
        lines += ["", "## Attempts", ""]
        for a in att:
            lines.append(f"- attempt {a['attempt']}: `{a['status']}` ({a.get('reason_code') or 'accepted'}), {a['rounds_used']} rounds, "
                         f"{a['usage'].get('calls', 0)} calls, {a['usage'].get('prompt_tokens', 0)} prompt and "
                         f"{a['usage'].get('completion_tokens', 0)} completion tokens"
                         + (f", {a['usage']['cost_usd']:.4f} USD" if a['usage'].get('cost_usd') is not None else "")
                         + (f"; {lower_bound_note(a['usage']['calls_with_unknown_usage'])}"
                            if a['usage'].get('calls_with_unknown_usage') else ""))
    fr = llm.get("prover_report")
    if fr:
        lines += ["", "## The prover reported the statement false", "",
                  f"- reports in {len(fr.get('reports', []))} rounds; the counterexample check was run again with them: "
                  f"`{fr.get('result', '')}`"]
        if fr.get("new_statement_sha256"):
            lines.append(f"- a changed statement was written: `{fr['new_statement_sha256']}` (the earlier one, "
                         f"`{fr.get('old_statement_sha256', '')}`, is kept under `lean-assist/superseded/`); it needs your confirmation")
    acc = llm.get("acceptance")
    if acc:
        lines += ["", "## Acceptance (the system, no model)", ""]
        for s in acc["stages"]:
            lines.append(f"- [{s['result']}] {s['step']}" + (f" -- {s['detail']}" if s.get("detail") and s["result"] != "PASS" else ""))
        lines.append(f"- axioms of the headline: {', '.join(acc['axioms']) or 'none'}")
    tok = llm.get("usage") or {}
    if tok:
        lines += ["", "## Model usage", "",
                  f"- provider: `{llm.get('provider', '')}`; prompt version `{llm.get('prompt_version', '')}`",
                  f"- calls: {tok.get('calls', 0)} (reused from an earlier run: {tok.get('calls_reused_from_earlier_run', 0)}); "
                  f"prompt tokens {tok.get('prompt_tokens', 0)}; completion tokens {tok.get('completion_tokens', 0)}"
                  + (f"; {lower_bound_note(tok['calls_with_unknown_usage'])}" if tok.get("calls_with_unknown_usage") else "")]
        rt = tok.get("run_total")
        if rt:
            lines.append("- the whole run directory so far: "
                         + describe_total(rt, no_prices="no price table was given, so no cost is reported",
                                          cost_note=" (from the price table in the provider file)"))
        est = llm.get("cost_estimate")
        if est:
            for label, key in (("typical", "typical"), ("worst case", "worst_case")):
                e = est[key]
                lines.append(f"- estimate before the run, {label}: {e['calls']} calls, about {e['prompt_tokens']} prompt and "
                             f"{e['completion_tokens']} completion tokens" + (f", about {e['usd']:.2f} USD" if "usd" in e else ""))
        rr = llm.get("run_record")
        if rr:
            lines.append(f"- run record: provider kind `{rr['provider']['kind']}`, model `{rr['provider']['requested_model']}`, "
                         f"reasoning effort `{json.dumps(rr.get('reasoning_effort') or {}, sort_keys=True)}`, library "
                         + (f"`{rr['library']['name']}` {rr['library']['version']} (sha256 `{rr['library']['sha256']}`)" if rr.get("library") else "none")
                         + f", Lean `{rr['lean']['toolchain']}`, StatLean `{rr['lean']['statlean_rev']}`")
    lines += ["", "## What this does and does not establish", ""]
    if llm["status"] == PROVED:
        lines += ["- The Lean kernel accepted a proof of exactly the statement above (the system re-checked that the headline is "
                  f"{headline_check_sentence(conf)} and that the axioms are Lean's three standard ones).",
                  "- Whether that statement says \"this candidate is the efficient influence function of this functional in this "
                  "model\" is a judgement only you can make. The reviews above are model output.",
                  "- This is an LLM-assisted result: the statement was written by a model and "
                  f"{fidelity_sentence(conf)}; it was not produced by AutoEIF's deterministic derivation. The system's "
                  "own verdict is the one above."]
    else:
        lines += ["- Nothing in this report is a proof of the candidate."]
    lines += ["- The statement covers the bounded affine paths `dP_t = (1 + t s) dP` of a nonparametric model. It says nothing "
              "about estimators, asymptotics or other paths.", ""]
    return "\n".join(lines)


# --------------------------------------------------------------------------------------------
# the bundle
# --------------------------------------------------------------------------------------------
_REPRODUCE = """# Re-checking this lean-assist bundle

{banner}

## What this is

A bundle of the language-model-written Lean work for one problem: the statement (`Statement.lean`), the proof of it
(`Proof.lean`, when one was accepted), the kernel's account of it (`verification.out`), the model's plain-language
reading and review of the statement (`reading.txt`, `fidelity.txt`: model output, advisory), the provider ledger and the
records of the run. It is an LLM-assisted result of AutoEIF: the statement was written by a model and {fidelity}. The
system's own verdict for the candidate is `{verdict}`.

- statement SHA-256: `{statement_sha}`
- frozen library block: {library}
- confirmation: {confirmation}
- status: `{status}`

## Re-check

Needs only `lean` ({toolchain}) and StatLean at `{statlean_rev}`; no AutoEIF checkout.

```bash
{command}
```

`verify_bundle.sh` checks the file hashes, that the frozen library block in `Statement.lean` (when the manifest names one)
is the pinned one and equals `Library.lean`, that `Proof.lean` equals `Statement.lean` outside the lemma block and the proof
region, that the added text contains no forbidden construct, then compiles `Proof.lean` as a module, requires no error and
no `sorry`, checks that the headline's elaborated type equals the one recorded for the statement (`headline-type.txt`),
and reads the headline's axioms out of the compiled module with `AuditDriver.lean`: they must be within
`propext`, `Classical.choice`, `Quot.sound`. It exits 0 when all of that holds. It does not and cannot tell whether
`Statement.lean` is a faithful statement: read it.

## Versions

| Component | Value |
|---|---|
| AutoEIF commit | `{autoeif_commit}` |
| StatLean revision | `{statlean_rev}` |
| Lean toolchain | `{toolchain}` |
| mathlib revision | `{mathlib_rev}` |
"""


def write_bundle(out: Path | str, *, report: Dict[str, Any], report_md: str, spec_text: str, candidate: Dict[str, Any],
                 statement: str, proof: Optional[str], verification: str, reading: str, fidelity: str,
                 ledger_rows: List[Dict[str, Any]], records: List[Dict[str, Any]], theorem: str,
                 estimand: str, model: str, config: Any, headline_type: str = "", library: Any = None,
                 run_record: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Write ``out`` (a directory) and return the manifest. ``verify_bundle.sh`` re-checks it with only Lean and StatLean."""
    from ..bundle import _VERIFIER_NAME, autoeif_commit, verifier_source

    d = Path(out)
    d.mkdir(parents=True, exist_ok=True)
    verifier = verifier_source()          # raises when the verifier is unavailable: no bundle without its checker
    files: Dict[str, str] = {}

    def put(name: str, text: str) -> None:
        (d / name).write_text(text, encoding="utf-8")
        files[name] = sha256_text(text)

    llm = report["llm_lean"]
    put("spec.json", spec_text if spec_text.endswith("\n") else spec_text + "\n")
    put("candidate.json", json.dumps(candidate, indent=2, sort_keys=True) + "\n")
    put("Statement.lean", statement)
    if proof is not None:
        put("Proof.lean", proof)
    put("verification.out", verification)
    put("headline-type.txt", headline_type if headline_type.endswith("\n") or not headline_type else headline_type + "\n")
    if library is not None:
        put("Library.lean", library.text)
    put("reading.txt", reading)
    put("fidelity.txt", fidelity)
    put("report.md", report_md)
    put("report.json", json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n")
    put("ledger.jsonl", "".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in ledger_rows))
    put("records.jsonl", "".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in records))
    from ..formal.runner import audit_driver_source

    driver = audit_driver_source()
    if driver is not None:
        put("AuditDriver.lean", driver)
    (d / _VERIFIER_NAME).write_text(verifier, encoding="utf-8")
    (d / _VERIFIER_NAME).chmod(0o755)
    files[_VERIFIER_NAME] = sha256_text(verifier)
    conf = llm.get("confirmation") or {}
    command = f"bash {_VERIFIER_NAME} ."
    manifest: Dict[str, Any] = {
        "bundle_kind": BUNDLE_KIND, "bundle_layout_version": 1,
        "verdict": report["system"]["verdict"], "estimand": estimand, "model": model,
        "proof_route": "language-model-written statement and proof (LLM-assisted)",
        "theorem": theorem, "autoeif_commit": autoeif_commit(), "statlean_rev": config.statlean_rev,
        "lean_toolchain": config.toolchain, "mathlib_rev": config.mathlib_rev,
        "spec_sha256": files["spec.json"], "candidate_sha256": candidate.get("sha256", ""),
        "statement_sha256": files["Statement.lean"], "proof_sha256": files.get("Proof.lean", ""),
        "llm_lean_status": llm["status"],
        "statement_confirmed_by_person": bool(conf.get("confirmed_by_person")),
        "confirmation_mode": conf.get("mode", "none"),
        "axioms": list((llm.get("acceptance") or {}).get("axioms", [])),
        "result_kind": RESULT_KIND, "statement_authorship": STATEMENT_AUTHORSHIP,
        "statement_confirmed_by": confirmed_by(llm.get("confirmation")),
        "library_name": library.name if library else "", "library_version": library.version if library else "",
        "library_sha256": library.sha256 if library else "",
        "verification_command": command, "files": dict(sorted(files.items())),
    }
    if run_record:
        manifest.update({"prompt_version": run_record.get("prompt_version", ""),
                         "provider_kind": run_record["provider"]["kind"], "provider_model": run_record["provider"]["requested_model"],
                         "resolved_models": run_record["provider"]["resolved_models"],
                         "reasoning_effort": run_record.get("reasoning_effort") or {}, "flags": run_record.get("flags", {}),
                         "run_record": run_record})
    text = json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    (d / "manifest.json").write_text(text, encoding="utf-8")
    (d / "REPRODUCE.md").write_text(_REPRODUCE.format(
        banner=report["notice"], verdict=report["system"]["verdict"], statement_sha=files["Statement.lean"],
        fidelity=fidelity_sentence(llm.get("confirmation")),
        confirmation=("by the user, with `--confirm-statement`" if conf.get("confirmed_by_person")
                      else UNATTENDED_NOTE if conf else "none"),
        library=(f"`{library.name}` version {library.version}, sha256 `{library.sha256}` (`Library.lean`; also pasted in `Statement.lean`)"
                 if library else "none"),
        status=llm["status"], toolchain=config.toolchain, statlean_rev=config.statlean_rev,
        mathlib_rev=config.mathlib_rev, command=command, autoeif_commit=manifest["autoeif_commit"]), encoding="utf-8")
    files["REPRODUCE.md"] = sha256_file(d / "REPRODUCE.md")
    files["manifest.json"] = sha256_file(d / "manifest.json")
    (d / "SHA256SUMS").write_text("".join(f"{sha}  {name}\n" for name, sha in sorted(files.items())), encoding="utf-8")
    return manifest


def sanitized_ledger(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Provider ledger rows without the configuration, invocation and tool details (hashes, counts and statuses stay)."""
    drop = {"config", "invocation", "cli_result", "callcap", "callcap_evidence", "cli_support", "operational_notices",
            "no_tools_attestation"}
    return [{k: v for k, v in row.items() if k not in drop} for row in rows]
