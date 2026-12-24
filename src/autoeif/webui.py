"""A local web interface for AutoEIF.

It is a *view* onto the pipeline, not a second implementation: every run goes
through the same call ``autoeif derive-report`` makes with its defaults —
:func:`autoeif.target_derivative_request.run_requesting_target_derivative`
(the target-derivative request, which falls back to exactly the result of
:func:`autoeif.pipeline.run`), or :func:`autoeif.pipeline.run` itself when
formal verification is off — so the UI cannot drift from the source of truth
or quietly reach a different verdict.

Design constraints, and why each one
------------------------------------
* **Standard library only** — `http.server` plus `json`. A verification tool
  should not require a build toolchain and a dependency tree to look at its own
  output.
* **Localhost by default.** Binding elsewhere requires an explicit `--host`, and
  the banner says so. There is no authentication because there is no intended
  multi-user deployment.
* **Optional translation and independent semantic audit use user-configured
  endpoints.** Keys are request-local. The server retains original source and
  binds review to the actual parsed specification before invoking the pipeline.
* **Typed input only reaches derivation.** Nothing is `eval`'d;
  `spec.ProblemSpec.from_dict` rejects unknown fields.
* **The compiled tangent structure is shown to the user.** The model determines
  the tangent space, the tangent space determines what was proved, and a UI that
  hid it would let a user mistake a restricted-model result for a nonparametric
  one.
* **Verdict words are not softened.** `NUMERICALLY_VERIFIED_ONLY` renders as
  "not a proof", in the same colour as a failure would, because that is what it
  is.
* **A certificate is shown with its scope or not at all.** `FORMALLY_VERIFIED`
  does not on its own mean "the EIF of the declared estimand was proved" — most
  routes certify the candidate against the compiled derivative (the symbolic
  compiler's output). The page
  therefore renders `ProofScope`'s headline and its undischarged links beside
  the verdict, and the decision about whether an unqualified proof claim is
  permitted is taken in Python (`scope_presentation`) from
  `ProofScope.certified_eif_relative_to_compiled_derivative`, never re-derived in JavaScript.
"""
from __future__ import annotations

import json
import secrets
import threading
import traceback
import webbrowser
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict

from .formal.scope import ScopeError
from .formal.scope import require as require_scope
from .pipeline import Verdict, run
from .spec import SUPPORTED_ESTIMANDS, SUPPORTED_MODELS, ProblemSpec, SpecError, decode_spec_json
from .target_derivative_request import run_requesting_target_derivative

__all__ = ["serve", "build_payload", "scope_presentation", "PAGE"]


# ---------------------------------------------------------------------------
# The pipeline call, and the payload the page renders
# ---------------------------------------------------------------------------
def _english_reading(spec_dict: Any) -> str:
    """The deterministic plain-English rendering, for display only ("" if unavailable)."""
    from .spec_english import render_spec

    try:
        return render_spec(spec_dict)
    except Exception:  # a courtesy, never a gate
        return ""


def build_payload(spec_dict: Dict[str, Any], *, artifact_dir: Path,
                  skip_formal: bool = False) -> Dict[str, Any]:
    """Run the pipeline on a posted spec and shape it for the page.

    Raises nothing: parse errors and derivation failures become structured
    payloads, because a blank screen is a worse diagnostic than a message.

    The run is the one ``autoeif derive-report`` makes by default: with formal
    verification on, the target-derivative request (the joined theorem where
    its route delivers it, otherwise the default result unchanged plus a
    record saying it was not obtained); with ``skip_formal``, the plain
    pipeline, as ``derive-report --no-formal`` does.
    """
    try:
        spec = ProblemSpec.from_dict(spec_dict)
        spec.validate()
    except SpecError as exc:
        return {"ok": False, "stage": "spec", "error": str(exc)}
    except Exception as exc:  # noqa: BLE001 - surface anything the parser throws
        return {"ok": False, "stage": "spec",
                "error": f"{type(exc).__name__}: {exc}"}

    try:
        if skip_formal:
            result = run(spec, artifact_dir=artifact_dir, skip_formal=True)
        else:
            result = run_requesting_target_derivative(
                spec, artifact_dir=artifact_dir, skip_formal=False)
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "stage": "pipeline",
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc()}

    # A certificate whose scope cannot be determined is a hard failure, not a
    # field quietly left out: rendering a verdict beside no statement of what it
    # covers is the exact reading `formal.scope` exists to prevent. A run with
    # no certificate (skip_formal, or no encoded route) has nothing to scope and
    # renders normally.
    scope = None
    if result.formal is not None or result.verdict == Verdict.FORMALLY_VERIFIED:
        try:
            scope = require_scope(getattr(result, "proof_scope", None))
        except ScopeError as exc:
            return {"ok": False, "stage": "proof_scope", "error": str(exc)}

    accepted = bool(getattr(result.formal, "ok", False))
    display = scope_presentation(scope, accepted=accepted)

    tangent = spec.model.tangent
    payload = result.to_dict()
    payload.update({
        "ok": True,
        "stage": "done",
        # The compiled tangent structure, shown rather than implied.
        "tangent": {
            "kind": tangent.kind,
            "describe": tangent.describe(),
            "is_full": tangent.is_full,
            "formal_entry_point": tangent.formal_entry_point(),
            "obligations": list(tangent.obligations()),
        },
        "verdict_meaning": verdict_meaning(
            result.verdict, getattr(result, "candidate_withheld", None) or None),
        # The one line derive-report prints about the target-derivative
        # request ("" when there is nothing to show).
        "target_derivative_line": _target_derivative_line(result),
        # The canonical scope dict, exactly as `ProofScope.to_dict` emits it, so
        # a consumer can feed it straight back to `ProofScope.from_dict` — which
        # rejects unknown fields. Anything the PAGE needs but the contract does
        # not define (the headline, the per-dimension prose) therefore lives
        # beside it in `proof_scope_display`, not inside it.
        "proof_scope": scope.to_dict() if scope is not None else None,
        "proof_scope_display": display,
        # "Is this a proof of the declared estimand's EIF?" — a kernel-accepted
        # verdict is necessary and NOT sufficient: a verdict alone would not
        # distinguish a representer-only certificate from an end-to-end one.
        "is_proof": display["is_proof"],
    })
    return payload


def _target_derivative_line(result) -> str:
    """The line ``derive-report`` prints about the target-derivative request."""
    record = getattr(result, "target_derivative_request", None)
    if not record:
        return ""
    from .target_derivative_request import rendered_record, terminal_line

    try:
        return terminal_line(record) if rendered_record(result) else ""
    except Exception:  # noqa: BLE001 - a courtesy line, never a gate
        return ""


def scope_presentation(scope, *, accepted: bool) -> Dict[str, Any]:
    """Everything the page is ALLOWED to say about a certificate.

    Decided here, in Python, rather than in the page's JavaScript, for two
    reasons: `ProofScope.certified_eif_relative_to_compiled_derivative` stays the single authority on
    whether an unqualified proof claim may be made, and the decision is directly
    testable without a browser. The page renders these strings; it does not
    compute them.

    ``accepted`` is whether the kernel accepted the artifact. When it did not,
    `scope.headline()` is not used — each of its sentences opens
    "The Lean kernel accepted …", which would be false — and the route's scope
    is shown as what the attempt would have established.
    """
    if scope is None:
        return {
            "has_certificate": False,
            "is_proof": False,
            "tone": "warn",
            "headline": "",
            "qualifier": "",
            "undischarged": [],
            "explain": [],
            "notes": [],
        }
    if not accepted:
        return {
            "has_certificate": False,
            "is_proof": False,
            "tone": "bad",
            "headline": ("The Lean kernel did NOT accept a certificate for this "
                         "run. Nothing below was proved; it is what the "
                         "attempted route would have established."),
            "qualifier": "",
            "undischarged": list(scope.undischarged()),
            "explain": [list(e) for e in scope.explain()],
            "notes": list(scope.notes),
        }
    complete = scope.certification_basis != "NONE"
    # Two different partial states, and they may not share a sentence. With no
    # kernel-checked typed witness the artifact compiled and nothing says what
    # it proved, so "a theorem about this exact candidate" would be exactly the
    # claim the binding was supposed to earn.
    unbound = not scope.lean_typechecked
    if unbound:
        qualifier = (
            "UNBOUND — the kernel accepted this artifact, but its route "
            "declared no statement, so no typed witness ties the theorem to "
            "this candidate. Nothing establishes WHICH proposition was proved, "
            "and no claim about the candidate follows from it.")
    elif complete:
        qualifier = ""
    else:
        # "about this exact candidate" is only true where a structural binding
        # ran. The scope says: `candidate_representation` is UNVERIFIED exactly
        # when no binding tied the certificate's `candidate` definition to the
        # displayed term, and asserting the stronger sentence there was the same
        # overclaim the binding exists to stop.
        tied = scope.candidate_representation != "UNVERIFIED"
        subject = ("a theorem about this exact candidate"
                   if tied else
                   "a theorem about the certificate's own `candidate` "
                   "definition, which nothing in this run tied to the "
                   "candidate displayed above")
        qualifier = (
            f"PARTIAL — the kernel accepted {subject}, but the chain from that "
            f"theorem to the EIF of the DECLARED estimand is not complete. The "
            f"links below were not established formally.")
    return {
        "has_certificate": True,
        "is_proof": complete,
        "tone": "ok" if complete else "warn",
        "headline": scope.headline(),
        "qualifier": qualifier,
        "undischarged": list(scope.undischarged()),
        "explain": [list(e) for e in scope.explain()],
        "notes": list(scope.notes),
    }


VERDICT_MEANING = {
    Verdict.FORMALLY_VERIFIED:
        "The Lean kernel accepted the generated certificate, with no sorryAx. "
        "The regularity hypotheses listed below are assumptions, not theorems "
        "— and this verdict alone does NOT say the candidate was proved to be "
        "the EIF of the declared estimand, nor, where the route bound no "
        "statement, even that the theorem is about this candidate. Read the "
        "proof scope below for which links the certificate establishes.",
    Verdict.NUMERICALLY_VERIFIED_ONLY:
        "Both numerical layers failed to refute the candidate. This is "
        "evidence, NOT a proof — no Lean certificate was produced.",
    Verdict.NUMERICAL_VERIFICATION_FAILED:
        "A numerical layer refuted the candidate. Do not use this result.",
    Verdict.FORMAL_VERIFICATION_UNSUPPORTED:
        "No certificate, and the numerical checks did not corroborate the "
        "candidate; the reason is shown. Not a statement that the candidate "
        "is wrong.",
    Verdict.FORMAL_PROOF_FAILED:
        "A proof route applied, Lean ran to completion, and it rejected the "
        "generated proof, with a diagnostic. Either the candidate is wrong or "
        "the template cannot prove a candidate of this shape.",
    Verdict.FORMAL_VERIFICATION_NOT_COMPLETED:
        "The Lean run did not finish -- a budget expired, or the OS killed the "
        "process. Nothing was established in either direction: this is a fact "
        "about the machine, not about the candidate. Do not read it as "
        "assurance and do not read it as a refutation; re-run it somewhere "
        "with the CPU and memory to finish.",
    Verdict.DERIVATION_FAILED:
        "No candidate was produced.",
    Verdict.CANDIDATE_NOT_EFFICIENT_FOR_MODEL:
        "The candidate satisfies the derivative identity, but it does not lie "
        "in this model's tangent space -- so it is an influence function, NOT "
        "the efficient one. A restricted model admits many influence functions "
        "and only the one inside T is efficient.",
    Verdict.INCONSISTENT_VERIFICATION_RESULTS:
        "The verification layers disagree. This is a system fault. Do not use "
        "this result.",
    Verdict.NOT_IDENTIFIED:
        "The target is not identified on the declared full-data model: two laws "
        "of that model give the same observed law and different target values. "
        "The witness was replayed exactly before this refusal; no candidate was "
        "built. It is not a Lean certificate.",
    Verdict.WITNESS_REPLAY_FAILED:
        "An identification witness did not replay. No result and no refusal is "
        "reported, and no candidate was built.",
    Verdict.REQUIRED_CHECKS_INCOMPLETE:
        "No answer is released: a required check (target evaluation, the "
        "numerical derivative check, root validity, or tangent membership on a "
        "restricted model) did not complete. Not a refutation; see the reason "
        "codes and re-run after fixing the cause.",
}


#: Verdicts whose own gloss stays correct beside a withheld candidate: each one
#: already says that no answer (or a refutation) was delivered.
_WITHHELD_KEEPS_GLOSS = frozenset({
    Verdict.NUMERICAL_VERIFICATION_FAILED, Verdict.CANDIDATE_NOT_EFFICIENT_FOR_MODEL,
    Verdict.INCONSISTENT_VERIFICATION_RESULTS, Verdict.DERIVATION_FAILED,
    Verdict.NOT_IDENTIFIED, Verdict.WITNESS_REPLAY_FAILED,
    Verdict.REQUIRED_CHECKS_INCOMPLETE,
})


def verdict_meaning(verdict: str, withheld: Dict[str, Any] | None = None) -> str:
    """The sentence shown beside the verdict.

    For a run that WITHHELD its candidate, the glosses of the other verdicts are
    wrong (``FORMAL_VERIFICATION_UNSUPPORTED``: "Not a statement that the candidate is wrong";
    ``NUMERICALLY_VERIFIED_ONLY``: "failed to refute the candidate"): nothing was
    released and the checks the candidate needs did not establish an answer. Those
    are replaced by a statement of the withholding and its reason codes; a verdict
    that already denies an answer (a refutation, ``REQUIRED_CHECKS_INCOMPLETE``)
    keeps its own sentence, followed by the codes.
    """
    base = VERDICT_MEANING.get(verdict, "See docs/getting-started.md.")
    if not withheld:
        return base
    codes = ", ".join(str(c) for c in withheld.get("reason_codes", ()))
    reason = str(withheld.get("reason", ""))
    if verdict in _WITHHELD_KEEPS_GLOSS:
        return f"{base} Candidate withheld (WITHHELD); reason codes: {codes}."
    return ("No candidate is released on this run (WITHHELD). " + reason
            + f" Reason codes: {codes}. The verdict {verdict} describes only the "
            "verification stage that produced it; it is not assurance about a "
            "candidate and not a statement that the candidate is sound.")


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------
PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>AutoEIF</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
 :root{--bg:#fbfbfd;--fg:#16181d;--mut:#6b7280;--line:#e3e5ea;--card:#fff;
       --ok:#15803d;--warn:#b45309;--bad:#b91c1c;--acc:#1d4ed8}
 @media(prefers-color-scheme:dark){:root{--bg:#0f1115;--fg:#e7e9ee;--mut:#9aa1ad;
       --line:#262a33;--card:#161a21;--ok:#4ade80;--warn:#fbbf24;--bad:#f87171;--acc:#7aa2f7}}
 *{box-sizing:border-box}
 body{margin:0;background:var(--bg);color:var(--fg);
      font:15px/1.55 ui-sans-serif,system-ui,-apple-system,"Segoe UI",sans-serif}
 header{padding:22px 24px;border-bottom:1px solid var(--line)}
 h1{margin:0;font-size:19px;letter-spacing:-.01em}
 header p{margin:6px 0 0;color:var(--mut);font-size:13px;max-width:70ch}
 main{display:grid;grid-template-columns:minmax(340px,420px) 1fr;gap:20px;
      padding:20px 24px;align-items:start}
 @media(max-width:900px){main{grid-template-columns:1fr}}
 .card{background:var(--card);border:1px solid var(--line);border-radius:10px;
       padding:16px 18px;margin-bottom:16px}
 .card h2{margin:0 0 12px;font-size:13px;text-transform:uppercase;
          letter-spacing:.07em;color:var(--mut);font-weight:600}
 label{display:block;font-size:12px;color:var(--mut);margin:10px 0 4px}
 select,textarea,input{width:100%;font:inherit;color:var(--fg);background:var(--bg);
        border:1px solid var(--line);border-radius:7px;padding:8px 10px}
 textarea{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:12.5px;
          min-height:230px;resize:vertical}
 button{margin-top:14px;width:100%;padding:11px;border:0;border-radius:7px;
        background:var(--acc);color:#fff;font:inherit;font-weight:600;cursor:pointer}
 button:disabled{opacity:.55;cursor:progress}
 .row{display:flex;align-items:center;gap:8px;margin-top:10px}
 .row input{width:auto}
 .row label{margin:0}
 pre{background:var(--bg);border:1px solid var(--line);border-radius:7px;
     padding:11px 13px;overflow-x:auto;font-size:12.5px;margin:0;
     font-family:ui-monospace,SFMono-Regular,Menlo,monospace}
 .verdict{font-size:17px;font-weight:700;letter-spacing:-.01em}
 .note{color:var(--mut);font-size:13px;margin:8px 0 0;max-width:80ch}
 /* after .note on purpose: `class="note warn"` must read as warn, and these
    are equal-specificity single-class rules, so the later one wins. */
 .ok{color:var(--ok)} .warn{color:var(--warn)} .bad{color:var(--bad)}
 table{width:100%;border-collapse:collapse;font-size:13px}
 td{padding:5px 0;vertical-align:top;border-bottom:1px solid var(--line)}
 td:first-child{color:var(--mut);width:42%;padding-right:12px}
 ul{margin:8px 0 0;padding-left:18px;font-size:13px}
 li{margin:3px 0}
 .sha{font-family:ui-monospace,monospace;font-size:11.5px;word-break:break-all}
 .empty{color:var(--mut);font-size:13px}
</style></head><body>
<header>
  <h1>AutoEIF — a certifying system for deriving efficient influence functions</h1>
  <p>AutoEIF proposes. Two independent numerical layers try to refute. The Lean
     kernel proves. This page reports exactly which of those happened — it calls
     the same pipeline as the CLI and cannot reach a different verdict. A
     kernel-accepted certificate is reported with its <b>scope</b>: which links
     between the declared estimand and this candidate it actually establishes,
     and which it does not.</p>
</header>
<main>
 <div>
  <div class="card">
    <h2>Input</h2>
    <label for="source">Plain-English description (optional; a model translates it)</label>
    <textarea id="source" spellcheck="false" style="min-height:90px"></textarea>
    <label for="provider">Translation provider</label>
    <select id="provider"><option>anthropic</option><option>openai</option><option>openai-compatible</option></select>
    <label for="model">Translation model (provider default if empty)</label><input id="model">
    <label for="api-key">Translation API key</label><input id="api-key" type="password" autocomplete="off">
    <label for="base-url">Translation base URL (compatible provider)</label><input id="base-url">
    <label for="audit-provider">Independent semantic audit provider</label>
    <select id="audit-provider"><option>openai</option><option>anthropic</option><option>openai-compatible</option></select>
    <label for="audit-model">Explicit high-capability audit model</label><input id="audit-model">
    <label for="audit-api-key">Audit API key</label><input id="audit-api-key" type="password" autocomplete="off">
    <label for="audit-base-url">Audit base URL (compatible provider)</label><input id="audit-base-url">
    <p class="note">Translation and semantic auditing send your source description to the configured endpoints.
      Keys are used for each request. An empty audit model leaves fidelity AUDIT_UNAVAILABLE.</p>
    <button id="translate">Translate and audit</button>
    <div id="source-review" hidden>
      <pre id="audit-reading" style="white-space:pre-wrap"></pre>
      <div class="row"><input id="reviewed" type="checkbox"><label for="reviewed">I have read the original description and the specification produced from it.</label></div>
      <div class="row"><input id="semantic-risk" type="checkbox"><label for="semantic-risk">I accept that the audit could not confirm the specification matches the description (AMBIGUOUS or AUDIT_UNAVAILABLE). This is not a proof that they match.</label></div>
      <p class="note">JSON edits retain the original source and require a refreshed audit and review. Translate again to change the description.</p>
    </div>
    <label for="example">Start from an example</label>
    <select id="example"></select>
    <label for="spec">Specification (typed JSON — never evaluated as code)</label>
    <textarea id="spec" spellcheck="false"></textarea>
    <div class="row">
      <input type="checkbox" id="skipformal">
      <label for="skipformal">Skip Lean (faster; verdict becomes numerical-only)</label>
    </div>
    <button id="go">Derive and verify</button>
  </div>
  <div class="card">
    <h2>Supported</h2>
    <div id="supported" class="empty">loading…</div>
  </div>
 </div>
 <div id="out"><div class="card"><h2>Result</h2>
   <p class="empty">Choose an example or write a specification, then run it.</p></div></div>
</main>
<script>
const $ = s => document.querySelector(s);
let EXAMPLES = {};
let TRANSLATION = null;

const esc = s => String(s).replace(/[&<>]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));
const cls = v => v === 'FORMALLY_VERIFIED' ? 'ok'
  : (v === 'NUMERICALLY_VERIFIED_ONLY' || v === 'FORMAL_VERIFICATION_UNSUPPORTED') ? 'warn' : 'bad';
// A withheld run released no answer: never coloured as a (partial) success.
const REFUTING_CODES = ['NUMERICAL_FAIL', 'CONTINUOUS_REFUTATION', 'TANGENT_NOT_IN_TANGENT', 'PROJECTION_LAWS_VIOLATED'];
const mark = s => s === 'PASS' || s === 'VERIFIED' ? 'ok'
  : (s === 'UNSUPPORTED' || s === 'NOT ATTEMPTED' || s === 'UNSTABLE') ? 'warn' : 'bad';

fetch('/api/meta').then(r => r.json()).then(m => {
  EXAMPLES = m.examples;
  const sel = $('#example');
  sel.innerHTML = Object.keys(EXAMPLES).map(k => `<option>${esc(k)}</option>`).join('');
  sel.onchange = async () => {
    if (TRANSLATION && !confirm('Load this example? It replaces the translated specification, and the original description is discarded.')) return;
    const response = await fetch('/api/structured-input', {method:'POST',
      headers:{'Content-Type':'application/json'}, body:JSON.stringify({discard_source:true})});
    if (!(await response.json()).ok) return;
    TRANSLATION = null; $('#source-review').hidden = true; $('#source').value = '';
    $('#spec').value = JSON.stringify(EXAMPLES[sel.value], null, 2);
  };
  $('#spec').value = JSON.stringify(EXAMPLES[sel.value], null, 2);
  $('#supported').innerHTML =
    '<table>' +
    Object.entries(m.estimands).map(([k, v]) =>
      `<tr><td><code>${esc(k)}</code></td><td>${esc(v)}</td></tr>`).join('') +
    Object.entries(m.models).map(([k, v]) =>
      `<tr><td><code>${esc(k)}</code></td><td>${esc(v)}</td></tr>`).join('') +
    '</table>';
});

function auditConfig() {
  return {audit_provider:$('#audit-provider').value, audit_model:$('#audit-model').value,
    audit_api_key:$('#audit-api-key').value, audit_base_url:$('#audit-base-url').value};
}
function showAudit(d) {
  if (!d.semantic_audit) return;
  TRANSLATION = {id:d.translation_id || (TRANSLATION && TRANSLATION.id),
    digest:d.review_digest || d.semantic_audit.review_digest};
  $('#source-review').hidden = false;
  $('#source').value = d.semantic_audit.source_text;
  $('#audit-reading').textContent = (d.echo || '') + '\n\n' + (d.english ? d.english + '\n' : '') + JSON.stringify(d.semantic_audit, null, 2);
  $('#reviewed').checked = false; $('#semantic-risk').checked = false;
}
function invalidateReview() {
  if (TRANSLATION) TRANSLATION.digest = null;
  $('#reviewed').checked = false; $('#semantic-risk').checked = false;
}
$('#spec').oninput = invalidateReview;
$('#source').oninput = invalidateReview;
$('#translate').onclick = async () => {
  invalidateReview();
  const btn = $('#translate'); btn.disabled = true;
  try {
    const r = await fetch('/api/translate', {method:'POST', headers:{'Content-Type':'application/json'},
      body:JSON.stringify({text:$('#source').value, provider:$('#provider').value,
        model:$('#model').value, api_key:$('#api-key').value, base_url:$('#base-url').value, ...auditConfig()})});
    const d = await r.json();
    if (!d.ok) { render(d); return; }
    $('#spec').value = JSON.stringify(d.spec, null, 2); showAudit(d);
  } catch (e) { render({ok:false, stage:'network', error:String(e)}); }
  finally { btn.disabled = false; }
};

$('#go').onclick = async () => {
  const btn = $('#go');
  btn.disabled = true; btn.textContent = 'Running (Lean can take ~40 s)…';
  $('#out').innerHTML = '<div class="card"><h2>Result</h2><p class="empty">Working…</p></div>';
  let spec;
  try { spec = JSON.parse($('#spec').value); }
  catch (e) { render({ok:false, stage:'json', error:'Invalid JSON: ' + e.message}); reset(); return; }
  try {
    const review = TRANSLATION ? {translation_id:TRANSLATION.id, review_digest:TRANSLATION.digest,
      confirmed:$('#reviewed').checked, accept_semantic_risk:$('#semantic-risk').checked,
      ...auditConfig()} : {};
    const currentSource = $('#source').value;
    const sourceBinding = (TRANSLATION || currentSource.trim()) ? {source_text:currentSource} : {};
    const r = await fetch('/api/derive', {
      method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({spec, skip_formal: $('#skipformal').checked, ...review, ...sourceBinding})});
    const d = await r.json(); if (!d.ok) showAudit(d); render(d);
  } catch (e) { render({ok:false, stage:'network', error:String(e)}); }
  reset();
  function reset(){ btn.disabled = false; btn.textContent = 'Derive and verify'; }
};

function card(title, inner) {
  return `<div class="card"><h2>${esc(title)}</h2>${inner}</div>`;
}
function rows(pairs) {
  return '<table>' + pairs.filter(p => p[1] !== undefined && p[1] !== null && p[1] !== '')
    .map(([k, v]) => `<tr><td>${esc(k)}</td><td>${v}</td></tr>`).join('') + '</table>';
}

function render(d) {
  if (!d.ok) {
    $('#out').innerHTML = card('Result',
      `<p class="verdict bad">${esc((d.stage||'error').toUpperCase())}</p>
       <pre>${esc(d.error || 'unknown error')}</pre>`);
    return;
  }
  // Every sentence about what was proved comes from the server, which derived
  // it from ProofScope.certified_eif_relative_to_compiled_derivative. Nothing here re-decides it.
  const ps = d.proof_scope_display || null;
  // A kernel-accepted verdict whose chain stops short must not be coloured as a
  // success. FORMALLY_VERIFIED is the only verdict this can downgrade.
  const w = d.candidate_withheld || null;
  const vc = w ? 'bad'
    : (d.verdict === 'FORMALLY_VERIFIED' && ps && !ps.is_proof)
    ? 'warn' : cls(d.verdict);
  let h = card('Verdict',
    `<p class="verdict ${vc}">${esc(d.verdict)}</p>
     <p class="note">${esc(d.verdict_meaning)}</p>` +
    (d.target_derivative_line
      ? `<p class="note">${esc(d.target_derivative_line)}</p>` : '') +
    (ps && ps.qualifier ? `<p class="note warn"><b>${esc(ps.qualifier)}</b></p>` : ''));
  if (w) {
    const codes = w.reason_codes || [];
    h += card('Candidate withheld',
      `<p class="verdict bad">${esc(w.status)}</p>
       <p class="note">${esc(w.reason)}</p>` +
      rows([['Reason codes', codes.map(c => `<code>${esc(c)}</code>`).join(' ')],
            ['Kind', codes.some(c => REFUTING_CODES.includes(c))
              ? 'a required check refuted the candidate' : 'incomplete: not a refutation'],
            ['Candidate SHA-256 (identity only)', `<span class="sha">${esc(w.candidate_sha256)}</span>`]]));
  }
  if (d.semantic_audit) {
    h += card('Source correspondence (separate from mathematical assurance)',
      `<p class="verdict warn">${esc(d.semantic_audit.status)}</p>` +
      `<pre style="white-space:pre-wrap">${esc(JSON.stringify(d.semantic_audit, null, 2))}</pre>`);
  }

  if (ps && ps.headline) {
    h += card('What the certificate establishes',
      `<p class="note ${ps.tone}"><b>${esc(ps.headline)}</b></p>` +
      (ps.undischarged.length
        ? '<p class="note">Undischarged connections — NOT established by the ' +
          'kernel:</p><ul>' +
          ps.undischarged.map(u => `<li>${esc(u)}</li>`).join('') + '</ul>'
        : '<p class="note">Every link in the chain is discharged.</p>') +
      '<table>' + ps.explain.map(e =>
        `<tr><td><code>${esc(e[0])}</code></td><td><b>${esc(e[1])}</b><br>
             <span class="note">${esc(e[2])}</span></td></tr>`).join('') +
      '</table>' +
      (ps.notes.length
        ? '<ul>' + ps.notes.map(n => `<li>${esc(n)}</li>`).join('') + '</ul>'
        : ''));
  }

  h += card('Problem', rows([
    ['Estimand', esc(d.estimand)],
    ['Model', esc(d.model)]]));

  const t = d.tangent;
  h += card('Compiled tangent structure', rows([
    ['Tangent space', esc(t.describe)],
    ['Is all of L²₀(P)?', t.is_full ? 'yes' : '<b>no — a proper subspace</b>'],
    ['Lean entry point', `<code>${esc(t.formal_entry_point)}</code>`]]) +
    (t.obligations.length
      ? '<p class="note">Obligations this tangent space imposes:</p><ul>' +
        t.obligations.map(o => `<li>${esc(o)}</li>`).join('') + '</ul>'
      : ''));

  h += w ? card('Candidate EIF',
    '<p class="empty">Withheld: no candidate formula is shown for this run. ' +
    'The checks the candidate needs did not establish an answer.</p>')
  : card('Candidate EIF',
    `<pre>${esc(d.candidate.sympy)}</pre>` +
    rows([['Canonical IR', `<span class="sha">${esc(d.candidate.canonical_ir)}</span>`],
          ['SHA-256', `<span class="sha">${esc(d.candidate.sha256)}</span>`]]) +
    `<p class="note">The expression shown here, the one both verifiers attacked,
      and the one inside the Lean theorem are renderings of a single canonical
      node identified by that hash, so the renderings agree with each other.
      Whether the Lean <em>definition</em> is that node is a separate
      question, answered by the audit's structural binding on the routes
      that supply one.</p>`);

  const n = d.numerical_verification;
  h += card('Numerical verification 1 — discrete, exact', n ? rows([
    ['Status', `<b class="${mark(n.status)}">${esc(n.status)}</b>`],
    ['Paths', esc((n.paths||[]).join(', '))],
    ['Directions checked', n.n_directions],
    ['Exact rational arithmetic', n.exact_arithmetic ? 'yes' : 'no'],
    ['max |E_P[φ]|', n.max_mean_zero_error.toExponential(3)],
    ['max |dΨ/dt − φ|', n.max_derivative_error.toExponential(3)]]) +
    ((n.failures||[]).length ? '<ul>' + n.failures.map(f => `<li>${esc(f)}</li>`).join('') + '</ul>' : '')
    : '<p class="empty">not run</p>');

  const c = d.numerical_verification_continuous;
  h += card('Numerical verification 2 — continuous, floating-point', c ?
    (c.status === 'UNSUPPORTED'
      ? rows([['Status', `<b class="warn">UNSUPPORTED</b>`], ['Reason', esc(c.reason)]])
      : rows([
        ['Status', `<b class="${mark(c.status)}">${esc(c.status)}</b>`],
        ['Paths', esc((c.paths||[]).join(', '))],
        ['Reference laws', esc((c.laws||[]).join(', '))],
        ['Score-direction × path checks', c.n_directions],
        ['Quadrature nodes per axis', esc((c.quadrature_nodes||[]).join(' / '))],
        ['max Ψ drift between rules', c.max_quadrature_drift.toExponential(3)],
        ['max |E_P[φ]|', c.max_mean_zero_error.toExponential(3)],
        ['max |dΨ/dt − ∫φ·s dP|', c.max_derivative_error.toExponential(3)],
        ['Exact arithmetic', 'no — floating point'],
      ]) + ((c.failures||[]).length
        ? '<ul>' + c.failures.map(f => `<li>${esc(f)}</li>`).join('') + '</ul>' : ''))
    : '<p class="empty">not run</p>');

  const f = d.formal_verification;
  h += card('Formal verification (Lean / StatLean)', f ? rows([
    ['Status', `<b class="${mark(f.status)}">${esc(f.status)}</b>`],
    ['Proof route', `<code>${esc(d.proof_route)}</code>`],
    ['Theorem', `<code>${esc(f.theorem)}</code>`],
    ['StatLean revision', `<span class="sha">${esc(f.statlean_rev || '')}</span>`],
    ['Certificate SHA-256', `<span class="sha">${esc(f.certificate_sha256 || '')}</span>`],
    ['#print axioms', esc((f.axioms||[]).join(', '))],
    ['Contains sorryAx', (f.axioms||[]).includes('sorryAx')
        ? '<b class="bad">YES</b>' : 'no'],
    ['Artifact', w ? '[withheld]' : `<span class="sha">${esc(f.artifact_path || '')}</span>`],
  ]) : rows([['Status', '<b class="warn">NOT ATTEMPTED</b>'],
             ['Reason', esc(d.formal_unsupported_reason || '')]]));

  h += card('Assumptions',
    (d.assumptions||[]).length
      ? '<ul>' + d.assumptions.map(a => `<li>${esc(a)}</li>`).join('') + '</ul>' +
        '<p class="note">These are the assumptions recorded for this run (the ' +
        'model\'s stated assumptions and the derivation\'s conditions); this run ' +
        'establishes none of them.</p>'
      : '<p class="empty">none recorded</p>');

  if ((d.warnings||[]).length) {
    h += card('Warnings', '<ul>' + d.warnings.map(w => `<li>${esc(w)}</li>`).join('') + '</ul>');
  }
  $('#out').innerHTML = h;
}
</script></body></html>
"""


# ---------------------------------------------------------------------------
# Server
# ---------------------------------------------------------------------------
def _examples() -> Dict[str, Any]:
    """Every shipped example spec, for the dropdown.

    Located as ``autoeif demo`` locates them (:func:`autoeif.cli._example_specs`):
    the package resource ``autoeif/example_specs`` of an installed wheel first,
    the checkout's ``examples/specs`` second.
    """
    from .cli import _example_specs

    container, names = _example_specs()
    out: Dict[str, Any] = {}
    if container is not None:
        for name in names:
            try:
                text = container.joinpath(f"{name}.json").read_text(encoding="utf-8")
                out[name] = json.loads(text)
            except (OSError, UnicodeError, json.JSONDecodeError):
                continue
    if not out:
        out["mean"] = {
            "estimand": {"kind": "mean", "of": "Y"},
            "model": {"kind": "nonparametric", "observation": ["Y"]},
        }
    return out


def _providers():
    """Endpoints the browser may offer. No AutoEIF key is involved anywhere."""
    from .nl import PROVIDERS

    return [
        {"name": p.name, "env_var": p.env_var, "package": p.package,
         "default_model": p.default_model, "needs_base_url": p.needs_base_url,
         "note": p.note}
        for p in PROVIDERS.values()
    ]


def _checklist() -> str:
    from .nl import checklist

    return checklist()


def _handler(artifact_dir: Path):
    examples = _examples()
    lock = threading.Lock()
    # Source lives on the server, outside ignored `_comment` and client audit
    # data. The HttpOnly cookie keeps it attached when a browser edits JSON or
    # drops the response's translation_id by accident.
    sessions: Dict[str, Any] = {}

    class Handler(BaseHTTPRequestHandler):
        server_version = "AutoEIF"

        def log_message(self, fmt, *args):   # quieter than the default
            pass

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            if getattr(self, "_translation_cookie", None):
                self.send_header("Set-Cookie", "autoeif_translation=" + self._translation_cookie
                                 + "; HttpOnly; SameSite=Strict; Path=/")
            if getattr(self, "_clear_translation_cookie", False):
                self.send_header("Set-Cookie", "autoeif_translation=; Max-Age=0; HttpOnly; SameSite=Strict; Path=/")
            # This page is entirely self-contained; forbid outbound requests so
            # a local tool cannot become a network client by accident.
            self.send_header("Content-Security-Policy",
                             "default-src 'self'; style-src 'unsafe-inline'; "
                             "script-src 'unsafe-inline'")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code: int, payload: Any) -> None:
            self._send(code, json.dumps(payload).encode("utf-8"),
                       "application/json; charset=utf-8")

        def do_GET(self):  # noqa: N802
            if self.path in ("/", "/index.html"):
                self._send(200, PAGE.encode("utf-8"), "text/html; charset=utf-8")
            elif self.path == "/api/meta":
                self._json(200, {
                    "examples": examples,
                    "estimands": dict(SUPPORTED_ESTIMANDS),
                    "models": dict(SUPPORTED_MODELS),
                    "providers": _providers(),
                    "checklist": _checklist(),
                })
            else:
                self._json(404, {"error": "not found"})

        def _translate(self, body):
            """Turn English into a candidate spec. BRING YOUR OWN KEY.

            The key arrives in this request, is used for this request, and is
            never written anywhere: not to disk, not to the artifact directory,
            not into the response, not into the server log (`log_message` is
            already silenced, and nothing here echoes the body).

            The reply is NOT run. It is parsed by the same typed parser a
            hand-written file goes through and returned to the browser for the
            user to read and accept. Accepting is a second, explicit request.
            """
            from .assumption_checks import consistency_flags
            from .nl import (
                TranslationError,
                echo,
                make_translator,
                spec_from_translation,
                translate,
                with_provenance,
            )
            from .semantic_audit import audit_with_config

            text = body.get("text")
            if not isinstance(text, str) or not text.strip():
                # 200 with ok:false, like every other failure on this endpoint.
                # The browser renders one structured error path; a lone 4xx
                # here would need a second one for no benefit.
                return 200, {"ok": False, "stage": "input",
                             "error": "describe the problem first"}
            try:
                translator = make_translator(
                    body.get("provider") or "anthropic",
                    model=body.get("model") or None,
                    api_key=body.get("api_key") or None,
                    base_url=body.get("base_url") or None,
                )
                t = translate(text, translator)
            except TranslationError as exc:
                return 200, {"ok": False, "stage": "translate", "error": str(exc)}

            if t.status != "ok":
                return 200, {"ok": False, "stage": t.status,
                             "questions": t.questions, "why": t.why,
                             "family": t.family, "notes": t.notes}
            try:
                spec = spec_from_translation(t)
            except TranslationError as exc:
                return 200, {"ok": False, "stage": "validate", "error": str(exc)}
            audit = audit_with_config(text, spec, body)
            token = secrets.token_urlsafe(32)
            sessions[token] = {"source_text": text, "audit": audit,
                               "config": {k: body[k] for k in (
                                   "audit_provider", "audit_model", "audit_base_url") if k in body}}
            try:
                self._save_audit(token, audit, accepted=False, risk=False, method="awaiting_review")
            except OSError:
                return 200, {"ok": False, "stage": "semantic_record",
                             "error": "Could not persist the separate source fidelity record."}
            return 200, {
                "ok": True,
                "spec": with_provenance(t.spec_dict, source_text=text,
                                        translator=t.translator),
                "echo": echo(spec, text, semantic_audit=audit),
                "english": _english_reading(t.spec_dict),
                "flags": [f.render() for f in consistency_flags(spec, text)],
                "notes": t.notes,
                "translator": t.translator,
                "translation_id": token,
                "semantic_audit": audit.to_dict(),
                "review_digest": audit.review_digest,
            }

        def _save_audit(self, token, audit, *, accepted, risk, method):
            from .semantic_audit import confirmation_record

            directory = artifact_dir / "semantic_audits"
            directory.mkdir(parents=True, exist_ok=True)
            (directory / f"{token}.json").write_text(json.dumps(confirmation_record(
                audit, accepted=accepted, accept_semantic_risk=risk, method=method),
                indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        def _derive(self, body, *, translation_id=None):
            """Server-enforced fidelity gate; never consume client audit verdicts."""
            from .nl import echo
            from .semantic_audit import audit_with_config, confirmation_record, normalized_spec

            if not isinstance(body, dict) or not isinstance(body.get("spec"), dict):
                return {"ok": False, "stage": "spec", "error": "spec must be a JSON object"}
            token = translation_id or body.get("translation_id")
            if token is None:
                if "source_text" in body or "semantic_audit" in body:
                    return {"ok": False, "stage": "semantic_audit",
                            "error": "Source-bearing requests require a server translation session; translate and review first."}
                # An original structured input has no claimed source audit.
                return build_payload(body["spec"], artifact_dir=artifact_dir,
                                     skip_formal=bool(body.get("skip_formal")))
            if not isinstance(token, str) or token not in sessions:
                return {"ok": False, "stage": "semantic_audit",
                        "error": "Unknown source session; translate and review the source again."}
            session = sessions[token]
            if "source_text" in body and body["source_text"] != session["source_text"]:
                return {"ok": False, "stage": "semantic_audit",
                        "error": "Original source cannot be replaced within a translation session."}
            try:
                spec = ProblemSpec.from_dict(body["spec"])
                spec.validate()
            except (SpecError, ValueError) as exc:
                return {"ok": False, "stage": "spec", "error": str(exc)}
            audit = session["audit"]
            # Compare normalized parsed data, not comment bytes or client
            # digests. Any scientific edit requires a fresh audit and review.
            from .semantic_audit import _digest

            if _digest(normalized_spec(spec)) != audit.spec_sha256:
                config = {**session["config"], **{k: body[k] for k in (
                    "audit_provider", "audit_model", "audit_api_key", "audit_base_url") if k in body}}
                audit = audit_with_config(session["source_text"], spec, config)
                session["audit"] = audit
            risk = body.get("accept_semantic_risk") is True
            accepted = (audit.status != "MISMATCH" and body.get("confirmed") is True
                        and body.get("review_digest") == audit.review_digest
                        and (audit.status == "MATCH" or risk))
            record = confirmation_record(audit, accepted=accepted,
                                         accept_semantic_risk=risk, method="web_review")
            try:
                self._save_audit(token, audit, accepted=accepted, risk=risk, method="web_review")
            except OSError:
                return {"ok": False, "stage": "semantic_record",
                        "error": "Could not persist the separate source fidelity record."}
            if not accepted:
                return {"ok": False, "stage": "semantic_audit",
                        "error": ("The audit found a contradiction between the description and the specification; nothing is derived. Revise or clarify the description or the specification."
                                  if audit.status == "MISMATCH" else
                                  "Read the audit of the description and the specification, and accept the unresolved match explicitly, before deriving."),
                        "semantic_audit": record, "review_digest": audit.review_digest,
                        "translation_id": token,
                        "echo": echo(spec, session["source_text"], semantic_audit=audit)}
            payload = build_payload(body["spec"], artifact_dir=artifact_dir,
                                    skip_formal=bool(body.get("skip_formal")))
            payload["semantic_audit"] = record
            return payload

        def do_POST(self):  # noqa: N802
            if self.path not in ("/api/derive", "/api/translate", "/api/structured-input"):
                self._json(404, {"error": "not found"})
                return
            length = int(self.headers.get("Content-Length") or 0)
            if length > 256 * 1024:
                self._json(413, {"ok": False, "stage": "request",
                                 "error": "specification too large"})
                return
            try:
                body = decode_spec_json((self.rfile.read(length) or b"{}").decode("utf-8"))
                if not isinstance(body, dict):
                    raise SpecError("request must be a JSON object")
            except (SpecError, UnicodeError) as exc:
                self._json(400, {"ok": False, "stage": "json", "error": str(exc)})
                return
            if self.path == "/api/translate":
                code, payload = self._translate(body)
                if payload.get("translation_id"):
                    self._translation_cookie = payload["translation_id"]
                self._json(code, payload)
                return
            # Derivation mutates the global RV registry, so one run at a time.
            cookie = SimpleCookie()
            try:
                cookie.load(self.headers.get("Cookie") or "")
                token = cookie["autoeif_translation"].value if "autoeif_translation" in cookie else None
            except Exception:  # noqa: BLE001 - malformed cookie cannot detach source
                self._json(400, {"ok": False, "stage": "semantic_audit", "error": "Invalid source cookie"})
                return
            supplied_token = body.get("translation_id")
            if self.path == "/api/structured-input":
                if body.get("discard_source") is not True:
                    self._json(400, {"ok": False, "stage": "semantic_audit",
                                     "error": "Switching to structured input requires explicit source-discard acknowledgment."})
                    return
                with lock:
                    if token:
                        sessions.pop(token, None)
                self._clear_translation_cookie = True
                self._json(200, {"ok": True, "input_mode": "structured"})
                return
            if token and supplied_token is not None and supplied_token != token:
                self._json(400, {"ok": False, "stage": "semantic_audit",
                                 "error": "Source session identifiers disagree"})
                return
            with lock:
                payload = self._derive(body, translation_id=token)
            self._json(200, payload)

    return Handler


def serve(host: str = "127.0.0.1", port: int = 8000, *,
          artifact_dir: str = "autoeif-out", open_browser: bool = False) -> None:
    """Run the local UI until interrupted."""
    out = Path(artifact_dir)
    out.mkdir(parents=True, exist_ok=True)
    httpd = ThreadingHTTPServer((host, port), _handler(out))
    url = f"http://{host}:{port}/"
    print(f"AutoEIF UI on {url}")
    if host not in ("127.0.0.1", "localhost", "::1"):
        print(f"  WARNING: bound to {host}, which is reachable from the network. "
              f"There is no authentication; serve it only on a trusted local interface.")
    print(f"  artifacts: {out.resolve()}")
    print("  Ctrl-C to stop.")
    if open_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        httpd.server_close()
