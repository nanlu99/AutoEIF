"""The local web UI.

The UI's one job is to be a *view* onto the pipeline. The tests here are
therefore mostly about what it must NOT do:

* it must not reimplement any pipeline logic, so its payload has to come from
  `pipeline.run` and agree with it field for field;
* it must not evaluate anything the user types;
* it must not soften a verdict — `NUMERICALLY_VERIFIED_ONLY` has to read as
  "not a proof";
* it must not hide the compiled tangent structure, because a user who cannot
  see the model cannot tell a restricted-model result from a nonparametric one;
* it must not let `FORMALLY_VERIFIED` read as a proof about the candidate when
  the certificate carries no kernel-checked typed witness, and must not let a
  certified run read as "Lean verified the derivation from the input estimand"
  — the core certificate starts at the compiled derivative (docs/trust-model.md),
  and only `functional_derivative_lean == "PROVED_DECLARED_MODEL"` licenses that
  sentence.
"""
from __future__ import annotations

import json
import re
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

from autoeif import webui
from autoeif.formal.runner import LeanResult
from autoeif.formal.scope import ProofScope
from autoeif.pipeline import Verdict, run
from autoeif.spec import ProblemSpec
from autoeif.webui import (
    PAGE,
    VERDICT_MEANING,
    _handler,
    build_payload,
    scope_presentation,
)

MEAN = {"estimand": {"kind": "mean", "of": "Y"},
        "model": {"kind": "nonparametric", "observation": ["Y"]}}
RESTRICTED = {"estimand": {"kind": "mean", "of": "Y"},
              "model": {"kind": "score_span", "observation": ["Y", "Z"],
                        "generator": {"of": "Y"}}}

#: The kernel accepted an artifact whose statement nobody checked: the route
#: bound no `expected_type`, so no typed witness ties the theorem to this
#: candidate and nothing may be claimed about it.
PARTIAL = ProofScope(
    symbolic_derivative_numeric_check="PASS",
    candidate_representation="UNVERIFIED",
    tangent_connection="UNVERIFIED",
    candidate_membership="UNVERIFIED",
    axiom_audit="PASS",
    lean_typechecked=False,
    notes=("the route declared no expected_type",),
)

#: What a certified run reaches: the candidate is the EIF RELATIVE to the
#: compiled derivative, and Lean additionally proved Ψ → DΨ over the declared
#: model (the target-derivative certificate).
COMPLETE = ProofScope(
    symbolic_derivative_numeric_check="PASS",
    candidate_representation="PROVED",
    tangent_connection="DECLARED",
    candidate_membership="PROVED",
    axiom_audit="PASS",
    functional_derivative_lean="PROVED_DECLARED_MODEL",
    lean_typechecked=True,
    # The pipeline also stamps the retained-derivative binding; a certified run
    # records BOUND (certification is strict on it).
    retained_derivative_binding="BOUND",
)

CERTIFICATE = LeanResult(
    status="VERIFIED", theorem="AutoEIF.Generated.candidate_isEIF",
    artifact_path="/tmp/x.lean", axioms=["propext", "Classical.choice"],
    certificate_sha="ab" * 32, statlean_rev="deadbeef", lean_toolchain="v4.x",
)


def _with_certificate(monkeypatch, scope, *, lean=CERTIFICATE,
                      verdict=Verdict.FORMALLY_VERIFIED):
    """Run the real pipeline, then dress the result as a certified one.

    Lean is not available in every environment and takes ~40 s where it is, so
    the kernel outcome is stubbed. Everything that is being tested here — how a
    scope is turned into what the page may say — is downstream of that.
    """
    real = webui.run

    def fake(spec, **kw):
        kw["skip_formal"] = True
        res = real(spec, **kw)
        res.formal = lean
        res.proof_scope = scope
        res.verdict = verdict
        return res

    monkeypatch.setattr(webui, "run", fake)
    # With formal verification on, the page makes derive-report's default call.
    monkeypatch.setattr(webui, "run_requesting_target_derivative", fake)


# ---------------------------------------------------------------------------
# The payload is the pipeline's, not the UI's
# ---------------------------------------------------------------------------
def test_payload_agrees_with_the_pipeline(tmp_path):
    """If these ever diverge, the UI has started reimplementing the pipeline."""
    payload = build_payload(MEAN, artifact_dir=tmp_path, skip_formal=True)
    spec = ProblemSpec.from_dict(MEAN)
    spec.validate()
    direct = run(spec, artifact_dir=tmp_path, skip_formal=True)

    assert payload["ok"]
    assert payload["verdict"] == direct.verdict
    assert payload["candidate"]["sha256"] == direct.candidate_sha
    assert payload["candidate"]["canonical_ir"] == direct.candidate_ir
    assert payload["numerical_verification"]["status"] == direct.numerical.status


def test_payload_exposes_the_compiled_tangent_structure(tmp_path):
    payload = build_payload(MEAN, artifact_dir=tmp_path, skip_formal=True)
    t = payload["tangent"]
    assert t["is_full"] is True
    assert "L²₀(P)" in t["describe"]
    assert t["formal_entry_point"] == "candidate_isEIF_of_full_tangent"


def test_a_restricted_model_is_shown_as_restricted(tmp_path):
    """The UI must never let a proper subspace look like the full tangent space."""
    payload = build_payload(RESTRICTED, artifact_dir=tmp_path, skip_formal=True)
    t = payload["tangent"]
    assert t["is_full"] is False
    assert t["formal_entry_point"] == "candidate_isEIF_of_membership"
    assert t["obligations"], "a restricted tangent space must state its obligations"


# ---------------------------------------------------------------------------
# Errors are payloads, not blank screens
# ---------------------------------------------------------------------------
def test_a_malformed_spec_returns_a_structured_error(tmp_path):
    payload = build_payload({"estimand": {"kind": "nonsense"}, "model": {}},
                            artifact_dir=tmp_path, skip_formal=True)
    assert payload["ok"] is False
    assert payload["stage"] == "spec"
    assert "unsupported estimand kind" in payload["error"]


def test_a_missing_model_is_refused(tmp_path):
    """An EIF is a property of an estimand together with a model."""
    payload = build_payload({"estimand": {"kind": "mean", "of": "Y"}},
                            artifact_dir=tmp_path, skip_formal=True)
    assert payload["ok"] is False
    assert "model" in payload["error"]


def test_user_input_is_never_evaluated(tmp_path):
    """The spec is data. There is no path from the browser to `eval`."""
    hostile = {"estimand": {"kind": "polynomial_moment",
                            "terms": [{"moments": [{"__import__('os').system": 1}]}]},
               "model": {"kind": "nonparametric", "observation": ["Y"]}}
    payload = build_payload(hostile, artifact_dir=tmp_path, skip_formal=True)
    assert payload["ok"] is False
    assert payload["stage"] == "spec"


# ---------------------------------------------------------------------------
# Verdicts are not softened
# ---------------------------------------------------------------------------
def test_numerical_only_is_described_as_not_a_proof(tmp_path):
    payload = build_payload(MEAN, artifact_dir=tmp_path, skip_formal=True)
    assert payload["verdict"] == Verdict.NUMERICALLY_VERIFIED_ONLY
    assert payload["is_proof"] is False
    assert "not a proof" in payload["verdict_meaning"].lower()


def test_every_verdict_has_an_explanation():
    for name, value in vars(Verdict).items():
        if name.startswith("_") or not isinstance(value, str):
            continue
        assert value in VERDICT_MEANING, f"verdict {value} has no UI explanation"


def test_inconsistency_is_described_as_a_fault():
    text = VERDICT_MEANING[Verdict.INCONSISTENT_VERIFICATION_RESULTS].lower()
    assert "fault" in text and "do not use" in text


def test_page_does_not_claim_proof_for_numerical_passes():
    # The banner is line-wrapped in the source, so compare on collapsed
    # whitespace rather than on the literal bytes.
    flat = " ".join(PAGE.split())
    assert "AutoEIF proposes." in flat
    assert "The Lean kernel proves." in flat
    assert "try to refute" in flat


def test_page_is_self_contained():
    """No CDN, no build step, no network access from a local verification tool."""
    for bad in ("http://", "https://", "cdn.", "unpkg", "jsdelivr"):
        assert bad not in PAGE, f"page references external resource: {bad}"


# ---------------------------------------------------------------------------
# Proof scope: a verdict is never shown without what it covers
# ---------------------------------------------------------------------------
def test_payload_carries_the_full_scope_dict(monkeypatch, tmp_path):
    """The canonical dict, round-trippable through the contract's own parser.

    `ProofScope.from_dict` rejects unknown fields, so this also pins that the
    page's rendering extras were kept OUT of `proof_scope`.
    """
    _with_certificate(monkeypatch, PARTIAL)
    payload = build_payload(MEAN, artifact_dir=tmp_path)

    assert payload["ok"] is True
    got = payload["proof_scope"]
    assert got["candidate_representation"] == "UNVERIFIED"
    assert got["lean_typechecked"] is False
    assert got["certified_eif_relative_to_compiled_derivative"] is False
    assert got["undischarged"]
    assert ProofScope.from_dict(got) == PARTIAL


def test_a_partial_certificate_is_not_reported_as_a_proof(monkeypatch, tmp_path):
    """FORMALLY_VERIFIED plus an unbound scope is not a proof.

    The payload must not say `is_proof: true` here: the kernel accepted a file,
    and without a bound scope nothing says what it proved.
    """
    _with_certificate(monkeypatch, PARTIAL)
    payload = build_payload(MEAN, artifact_dir=tmp_path)

    assert payload["verdict"] == Verdict.FORMALLY_VERIFIED
    assert payload["is_proof"] is False
    display = payload["proof_scope_display"]
    assert display["tone"] == "warn"
    assert "COMPILED ARTIFACT, UNCHECKED STATEMENT" in display["headline"]
    assert display["qualifier"].startswith("UNBOUND")
    # The page must not repeat the contract-1 sentence for an unbound artifact.
    assert "theorem about this exact candidate" not in display["qualifier"]
    assert any("NO KERNEL-CHECKED TYPED WITNESS" in u
               for u in display["undischarged"])


def test_a_complete_certificate_may_say_so(monkeypatch, tmp_path):
    _with_certificate(monkeypatch, COMPLETE)
    payload = build_payload(MEAN, artifact_dir=tmp_path)

    assert payload["is_proof"] is True
    display = payload["proof_scope_display"]
    assert display["tone"] == "ok"
    assert display["qualifier"] == ""
    assert "formally certified the emitted candidate" in display["headline"]
    assert "relative to that compiled derivative" in display["headline"]
    # Still honest about the one dimension that is an input rather than a
    # theorem: no route derives T from a structural factorisation, so even a
    # certified run lists the declared tangent space. "Certified" means the
    # candidate was proved to be the EIF of the COMPILED derivative on T, not
    # that nothing is left to say.
    assert display["undischarged"] == [
        row[2] for row in display["explain"] if row[0] == "tangent_connection"]


def test_the_display_carries_every_link_for_the_page_to_render(monkeypatch, tmp_path):
    _with_certificate(monkeypatch, PARTIAL)
    display = build_payload(MEAN, artifact_dir=tmp_path)["proof_scope_display"]
    dims = {row[0] for row in display["explain"]}
    assert dims == {"symbolic_derivative", "symbolic_derivative_numeric_check",
                    "candidate_representation", "tangent_connection",
                    "candidate_membership", "axiom_audit",
                    "functional_derivative_lean", "lean_typechecked"}
    assert all(len(row) == 3 and row[2] for row in display["explain"])


def test_a_rejected_artifact_never_borrows_the_accepted_headline(monkeypatch,
                                                                 tmp_path):
    """Every `ProofScope.headline()` sentence opens "The Lean kernel accepted".

    A route whose artifact the kernel REJECTED still has a scope, and printing
    that headline beside it would assert an acceptance that never happened.
    """
    rejected = LeanResult(status="PROOF_FAILED", theorem="t",
                          reason="kernel rejected the generated proof")
    _with_certificate(monkeypatch, COMPLETE, lean=rejected,
                      verdict=Verdict.FORMAL_PROOF_FAILED)
    display = build_payload(MEAN, artifact_dir=tmp_path)["proof_scope_display"]

    assert display["is_proof"] is False
    assert display["has_certificate"] is False
    assert "did NOT accept" in display["headline"]
    assert "kernel accepted" not in display["headline"]


def test_a_certificate_without_a_scope_is_a_hard_failure(monkeypatch, tmp_path):
    """Not a field silently left out — no verdict is rendered at all."""
    _with_certificate(monkeypatch, None)
    payload = build_payload(MEAN, artifact_dir=tmp_path)

    assert payload["ok"] is False
    assert payload["stage"] == "proof_scope"
    assert "refusing to report" in payload["error"]
    assert "verdict" not in payload


def test_a_malformed_scope_is_a_hard_failure(monkeypatch, tmp_path):
    _with_certificate(monkeypatch, {"functional_derivative_lean": "wishful"})
    payload = build_payload(MEAN, artifact_dir=tmp_path)

    assert payload["ok"] is False
    assert payload["stage"] == "proof_scope"


def test_a_run_with_no_certificate_still_works(tmp_path):
    """--no-formal / no encoded route has nothing to scope and must not break."""
    payload = build_payload(MEAN, artifact_dir=tmp_path, skip_formal=True)
    assert payload["ok"] is True
    assert payload["proof_scope"] is None
    assert payload["proof_scope_display"]["has_certificate"] is False
    assert payload["proof_scope_display"]["headline"] == ""


def test_the_proof_claim_is_decided_only_by_the_scope():
    """`scope_presentation` must not re-derive the rule — it must ask.

    Every scope one link short of complete has to come back as "not a proof";
    if this ever passes for a weakened chain, the authority has moved out of
    `ProofScope.certified_eif_relative_to_compiled_derivative`.
    """
    assert scope_presentation(COMPLETE, accepted=True)["is_proof"] is True
    weakenings = [
        {"candidate_representation": "UNVERIFIED"},
        {"tangent_connection": "NUMERICALLY_CHECKED"},
        {"candidate_membership": "UNVERIFIED"},
        {"axiom_audit": "FAIL"},
        # The precondition. An artifact the kernel accepted but whose statement
        # nobody bound must not render as a proof either.
        {"lean_typechecked": False},
        # The derivative not shown to be the compiled one (scope contract 3).
        {"retained_derivative_binding": "NOT_RECORDED"},
        {"retained_derivative_binding": "REFUSED"},
    ]
    # Every dimension is copied, the binding included: copying all but the
    # binding would leave it NOT_RECORDED and make every weakening pass for
    # that one reason, testing nothing about the others.
    dimensions = ("symbolic_derivative", "symbolic_derivative_numeric_check",
                  "candidate_representation", "tangent_connection",
                  "candidate_membership", "axiom_audit",
                  "functional_derivative_lean", "lean_typechecked",
                  "retained_derivative_binding")
    unchanged = ProofScope(**{name: getattr(COMPLETE, name) for name in dimensions})
    assert scope_presentation(unchanged, accepted=True)["is_proof"] is True
    for change in weakenings:
        weaker = ProofScope(**{name: change.get(name, getattr(COMPLETE, name))
                               for name in dimensions})
        display = scope_presentation(weaker, accepted=True)
        assert display["is_proof"] is False, change
        assert display["qualifier"], change
        assert display["undischarged"], change


def test_no_unqualified_proof_claim_for_a_partial_certificate():
    """Nothing the page may print about a partial certificate asserts the EIF."""
    display = scope_presentation(PARTIAL, accepted=True)
    blob = " ".join([display["headline"], display["qualifier"]]
                    + display["undischarged"] + display["notes"])
    # The sentence a COMPLETE scope earns must not appear for a partial one.
    complete_claim = scope_presentation(COMPLETE, accepted=True)["headline"]
    assert complete_claim not in blob
    assert "formally certified the emitted candidate" not in blob
    assert "chain from the input estimand is closed formally" not in blob
    # ... and it must say plainly that nothing about the candidate follows.
    assert "nothing establishes WHICH proposition was proved" in blob


def test_page_renders_the_scope_beside_the_verdict():
    flat = " ".join(PAGE.split())
    assert "proof_scope_display" in flat
    assert "What the certificate establishes" in flat
    assert "Undischarged connections" in flat
    # The page renders the server's decision and never recomputes it: it reads
    # `ps.is_proof`, and never reaches into the raw contract dict to re-apply
    # the rule itself.
    assert "ps.is_proof" in flat
    assert re.search(r"d\.proof_scope(?!_display)", flat) is None, \
        "the page is re-deriving the proof claim instead of asking the server"


def test_page_does_not_colour_a_partial_certificate_as_success():
    """FORMALLY_VERIFIED with an incomplete chain must not be green."""
    flat = " ".join(PAGE.split())
    assert "d.verdict === 'FORMALLY_VERIFIED' && ps && !ps.is_proof" in flat
    assert "? 'warn' : cls(d.verdict)" in flat
    assert 'class="verdict ${vc}"' in flat


# ---------------------------------------------------------------------------
# The server
# ---------------------------------------------------------------------------
@pytest.fixture()
def server(tmp_path):
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _handler(tmp_path))
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()
    httpd.server_close()


def _get(url):
    with urllib.request.urlopen(url, timeout=30) as r:
        return r.status, r.read(), dict(r.headers)


def _post(url, payload):
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=300) as r:
        return r.status, json.loads(r.read())


def test_index_serves_the_page(server):
    status, body, headers = _get(server + "/")
    assert status == 200
    assert b"AutoEIF" in body
    assert "Content-Security-Policy" in headers


def test_meta_lists_examples_and_supported_kinds(server):
    status, body, _ = _get(server + "/api/meta")
    assert status == 200
    meta = json.loads(body)
    assert meta["examples"], "the dropdown would be empty"
    assert "mean" in meta["estimands"]
    assert "nonparametric" in meta["models"]
    for name, spec in meta["examples"].items():
        s = ProblemSpec.from_dict(spec)
        s.validate()          # every offered example must actually be runnable


def test_derive_endpoint_runs_the_pipeline(server):
    status, payload = _post(server + "/api/derive",
                            {"spec": MEAN, "skip_formal": True})
    assert status == 200
    assert payload["ok"] is True
    assert payload["verdict"] == Verdict.NUMERICALLY_VERIFIED_ONLY
    assert payload["candidate"]["sha256"]


def test_unknown_routes_404(server):
    with pytest.raises(urllib.error.HTTPError) as exc:
        _get(server + "/etc/passwd")
    assert exc.value.code == 404


def test_oversized_request_is_refused(server):
    """The refusal may arrive as 413 or as a dropped connection.

    The server answers from the Content-Length header without draining the
    body, so it can reply and close while the client is still writing. The
    client then sees EPIPE / connection reset rather than reading the 413.
    Both outcomes mean refused, so the test accepts either.
    """
    req = urllib.request.Request(
        server + "/api/derive",
        data=json.dumps({"spec": {"pad": "x" * 300_000}}).encode(),
        headers={"Content-Type": "application/json"}, method="POST")
    try:
        urllib.request.urlopen(req, timeout=30)
    except urllib.error.HTTPError as exc:
        assert exc.code == 413
    except (urllib.error.URLError, ConnectionError, BrokenPipeError):
        pass          # refused by closing the connection
    else:
        pytest.fail("an oversized specification was accepted")


# ---------------------------------------------------------------------------
# The translate endpoint: bring your own key
# ---------------------------------------------------------------------------
def test_meta_advertises_providers_and_the_checklist(server):
    _status, body, _ = _get(server + "/api/meta")
    meta = json.loads(body)
    names = {p["name"] for p in meta["providers"]}
    assert {"anthropic", "openai", "openai-compatible"} <= names
    # An endpoint the user brings themselves needs a base URL, and the UI has
    # to know that in order to ask for one.
    byo = [p for p in meta["providers"] if p["name"] == "openai-compatible"][0]
    assert byo["needs_base_url"] is True
    assert "WHAT AUTOEIF NEEDS TO KNOW" in meta["checklist"]


def test_translate_without_a_key_explains_rather_than_crashing(server):
    """No key configured is the common first experience. The message must name
    the environment variable AND the offline route, not merely fail."""
    status, payload = _post(server + "/api/translate",
                            {"text": "the mean of Y", "provider": "anthropic"})
    assert status == 200
    assert payload["ok"] is False
    assert payload["stage"] == "translate"
    assert "ANTHROPIC_API_KEY" in payload["error"]
    assert "--print-prompt" in payload["error"]


def test_translate_refuses_an_empty_description(server):
    status, payload = _post(server + "/api/translate", {"text": "   "})
    assert status == 200
    assert payload["ok"] is False
    assert payload["stage"] == "input"


def test_translate_refuses_an_unknown_provider(server):
    status, payload = _post(server + "/api/translate",
                            {"text": "the mean of Y", "provider": "nope"})
    assert status == 200
    assert payload["ok"] is False
    assert "unknown provider" in payload["error"]


def test_a_key_is_never_echoed_back(server):
    """The response is rendered in a browser and may be pasted into an issue.

    A key that round-tripped through it would leak by accident rather than by
    attack, which is how credentials usually leak.
    """
    secret = "sk-test-DO-NOT-ECHO-12345"
    _status, payload = _post(server + "/api/translate", {
        "text": "the mean of Y", "provider": "openai-compatible",
        "base_url": "http://127.0.0.1:1/v1", "model": "m",
        "api_key": secret,
    })
    assert secret not in json.dumps(payload)


def test_a_template_defined_scope_is_a_proof_but_never_called_compiled():
    from dataclasses import replace

    template = replace(COMPLETE, functional_derivative_lean="NONE",
                       retained_derivative_binding="ESTIMAND_TEMPLATE_BY_DESIGN")
    display = scope_presentation(template, accepted=True)
    assert display["is_proof"] is True
    blob = " ".join([display["headline"], display.get("qualifier") or ""]
                    + display["undischarged"])
    assert "TEMPLATE-DEFINED derivative" in blob
    assert "relative to that compiled derivative" not in blob


# ---------------------------------------------------------------------------
# The page runs what derive-report runs by default
# ---------------------------------------------------------------------------
def test_a_formal_run_makes_the_target_derivative_request(monkeypatch, tmp_path):
    """With formal verification on, the page makes derive-report's default call;
    with it off, the plain pipeline, as `derive-report --no-formal` does."""
    calls = []

    def requester(spec, **kw):
        calls.append(("request", kw.get("skip_formal")))
        return run(spec, artifact_dir=kw["artifact_dir"], skip_formal=True)

    def plain(spec, **kw):
        calls.append(("plain", kw.get("skip_formal")))
        return run(spec, **kw)

    monkeypatch.setattr(webui, "run_requesting_target_derivative", requester)
    monkeypatch.setattr(webui, "run", plain)
    assert build_payload(MEAN, artifact_dir=tmp_path / "a")["ok"] is True
    assert build_payload(MEAN, artifact_dir=tmp_path / "b", skip_formal=True)["ok"] is True
    assert calls == [("request", False), ("plain", True)]


def test_examples_come_from_the_same_place_as_demo(monkeypatch, tmp_path):
    """The dropdown reads the shipped specs where `autoeif demo` does (the wheel
    resource first), not a checkout-relative path."""
    from autoeif import cli

    shipped = tmp_path / "example_specs"
    shipped.mkdir()
    (shipped / "only_here.json").write_text(json.dumps(MEAN), encoding="utf-8")
    monkeypatch.setattr(cli, "_example_specs", lambda: (shipped, ["only_here"]))
    assert webui._examples() == {"only_here": MEAN}
