"""Enforce the semantic gate on the actual CLI and server paths."""
import json
import shutil
import subprocess
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

from autoeif import cli, nl, webui
from autoeif.semantic_audit import DIMENSIONS
from autoeif.spec import ProblemSpec

MEAN = {"estimand": {"kind": "mean", "of": "Y"},
        "model": {"kind": "nonparametric", "observation": ["Y"],
                  "structured_assumptions": [{"kind": "iid"}]}}
SOURCE = "Observations are iid. Estimate the mean of Y."


def test_bare_yes_does_not_accept_unavailable_or_ambiguity():
    assert not cli._confirm(ProblemSpec.from_dict(MEAN), SOURCE, "test", True)


def test_yes_cannot_override_a_contradiction():
    spec = ProblemSpec.from_dict({"estimand": {"kind": "mean", "of": "Y"},
                                  "model": {"kind": "nonparametric", "observation": ["Y"]}})
    assert not cli._confirm(spec, SOURCE, "test", True, accept_semantic_risk=True)


def test_explicit_unavailable_acceptance_is_recorded_separately():
    records = []
    assert cli._confirm(ProblemSpec.from_dict(MEAN), SOURCE, "test", True,
                        accept_semantic_risk=True, audit_records=records)
    assert records[0]["status"] == "AUDIT_UNAVAILABLE"
    assert records[0]["user_confirmation"]["accepted"]
    assert records[0]["user_confirmation"]["accept_semantic_risk"]


def test_cli_translate_sidecar_and_direct_structured_input(monkeypatch, tmp_path):
    raw = tmp_path / "response.json"
    raw.write_text(json.dumps({"status": "ok", "spec": MEAN}))
    output = tmp_path / "spec.json"
    assert cli.main(["translate", "--text", SOURCE, "--response-file", str(raw),
                     "--yes", "--out", str(output)]) == 3
    assert not output.exists()
    assert cli.main(["translate", "--text", SOURCE, "--response-file", str(raw),
                     "--yes", "--accept-semantic-risk", "--out", str(output)]) == 0
    record = json.loads(output.with_suffix(".semantic-audit.json").read_text())
    assert record["source_text"] == SOURCE
    assert record["user_confirmation"]["accepted"]
    assert cli._load_spec(str(output), None) == ProblemSpec.from_dict(MEAN)


def handler(tmp_path, monkeypatch):
    def translator(*args, **kwargs):
        return lambda _: json.dumps({"status": "ok", "spec": MEAN})
    monkeypatch.setattr(nl, "make_translator", translator)
    return object.__new__(webui._handler(tmp_path))


def test_web_server_blocks_client_match_and_missing_confirmation(tmp_path, monkeypatch):
    h = handler(tmp_path, monkeypatch)
    code, translated = h._translate({"text": SOURCE})
    assert code == 200 and translated["ok"]
    token = translated["translation_id"]
    result = h._derive({"spec": translated["spec"], "semantic_audit": {"status": "MATCH"}},
                       translation_id=token)
    assert not result["ok"] and result["stage"] == "semantic_audit"
    assert result["semantic_audit"]["status"] == "AUDIT_UNAVAILABLE"


def test_web_changed_spec_is_reaudited_and_cannot_strip_source(tmp_path, monkeypatch):
    h = handler(tmp_path, monkeypatch)
    _, translated = h._translate({"text": SOURCE})
    token = translated["translation_id"]
    edited = {"estimand": {"kind": "mean", "of": "Y"},
              "model": {"kind": "nonparametric", "observation": ["Y"]}}
    result = h._derive({"spec": edited, "accept_semantic_risk": True,
                        "review_digest": translated["review_digest"]}, translation_id=token)
    assert not result["ok"] and result["semantic_audit"]["status"] == "MISMATCH"
    assert result["semantic_audit"]["spec_sha256"] != translated["semantic_audit"]["spec_sha256"]


def test_web_bound_explicit_acceptance_preserves_math_labels(tmp_path, monkeypatch):
    h = handler(tmp_path, monkeypatch)
    _, translated = h._translate({"text": SOURCE})
    result = h._derive({"spec": translated["spec"], "skip_formal": True,
                        "review_digest": translated["review_digest"],
                        "accept_semantic_risk": True, "confirmed": True},
                       translation_id=translated["translation_id"])
    assert result["ok"]
    assert result["verdict"] == "NUMERICALLY_VERIFIED_ONLY"
    assert result["semantic_audit"]["status"] == "AUDIT_UNAVAILABLE"
    assert result["semantic_audit"]["user_confirmation"]["accepted"]
    direct = h._derive({"spec": MEAN, "skip_formal": True})
    assert direct["ok"] and "semantic_audit" not in direct


def test_web_independent_model_configuration(tmp_path, monkeypatch):
    calls = []
    def factory(provider, **kwargs):
        calls.append((provider, kwargs.get("model")))
        if kwargs.get("model") == "independent-high-capability":
            return lambda _: json.dumps({"status": "MATCH", "findings": [],
                                         "checked_dimensions": list(DIMENSIONS)})
        return lambda _: json.dumps({"status": "ok", "spec": MEAN})
    monkeypatch.setattr(nl, "make_translator", factory)
    h = object.__new__(webui._handler(tmp_path))
    _, result = h._translate({"text": SOURCE, "model": "cheap-translator",
                              "audit_provider": "openai",
                              "audit_model": "independent-high-capability"})
    assert result["semantic_audit"]["status"] == "MATCH"
    assert calls == [("anthropic", "cheap-translator"),
                     ("openai", "independent-high-capability")]


def test_web_wrong_review_digest_and_nonboolean_confirmation_fail(tmp_path, monkeypatch):
    h = handler(tmp_path, monkeypatch)
    _, translated = h._translate({"text": SOURCE})
    token = translated["translation_id"]
    for confirmation in [{"review_digest": "0" * 64, "confirmed": True,
                           "accept_semantic_risk": True},
                          {"review_digest": translated["review_digest"],
                           "confirmed": "yes", "accept_semantic_risk": True},
                          {"review_digest": translated["review_digest"],
                           "confirmed": True, "accept_semantic_risk": "yes"}]:
        result = h._derive({"spec": MEAN, **confirmation}, translation_id=token)
        assert not result["ok"] and result["stage"] == "semantic_audit"


@pytest.fixture
def http_server(tmp_path, monkeypatch):
    monkeypatch.setattr(nl, "make_translator", lambda *a, **kw: lambda _: json.dumps({
        "status": "ok", "spec": MEAN}))
    server = ThreadingHTTPServer(("127.0.0.1", 0), webui._handler(tmp_path))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()
    thread.join(timeout=5)


def _post(url, path, body, cookie=None):
    headers = {"Content-Type": "application/json"}
    if cookie:
        headers["Cookie"] = cookie
    request = urllib.request.Request(url + path, data=json.dumps(body).encode(),
                                     headers=headers, method="POST")
    try:
        response = urllib.request.urlopen(request, timeout=30)
    except urllib.error.HTTPError as exc:
        response = exc
    with response:
        return response.status, json.loads(response.read()), response.headers.get("Set-Cookie")


def test_http_cookie_keeps_source_when_client_drops_all_audit_metadata(http_server):
    _, translated, cookie = _post(http_server, "/api/translate", {"text": SOURCE})
    assert "HttpOnly" in cookie and "SameSite=Strict" in cookie
    cookie = cookie.split(";", 1)[0]
    _, result, _ = _post(http_server, "/api/derive", {"spec": MEAN, "skip_formal": True}, cookie)
    assert not result["ok"] and result["semantic_audit"]["source_text"] == SOURCE
    assert result["stage"] == "semantic_audit"
    # A client-supplied positive audit has no authority either, even with the
    # server cookie but without the server-issued review digest.
    _, result, _ = _post(http_server, "/api/derive", {
        "spec": MEAN, "semantic_audit": {"status": "MATCH"}, "confirmed": True}, cookie)
    assert not result["ok"] and result["semantic_audit"]["status"] == "AUDIT_UNAVAILABLE"
    _, accepted, _ = _post(http_server, "/api/derive", {
        "spec": MEAN, "skip_formal": True, "confirmed": True, "accept_semantic_risk": True,
        "review_digest": translated["review_digest"]}, cookie)
    assert accepted["ok"] and accepted["verdict"] == "NUMERICALLY_VERIFIED_ONLY"


def test_http_source_bearing_unknown_session_requests_fail_closed(http_server):
    for extra in [{"source_text": SOURCE}, {"semantic_audit": {"status": "MATCH"}},
                  {"translation_id": "unknown-source-session"}]:
        _, result, _ = _post(http_server, "/api/derive", {"spec": MEAN, **extra})
        assert not result["ok"] and result["stage"] == "semantic_audit"


def test_http_edit_refreshes_audit_and_explicit_mode_switch_keeps_direct_path(http_server):
    _, translated, cookie = _post(http_server, "/api/translate", {"text": SOURCE})
    cookie = cookie.split(";", 1)[0]
    changed = {"estimand": {"kind": "mean", "of": "Y"},
               "model": {"kind": "nonparametric", "observation": ["Y"]}}
    _, result, _ = _post(http_server, "/api/derive", {
        "spec": changed, "confirmed": True, "accept_semantic_risk": True,
        "review_digest": translated["review_digest"]}, cookie)
    assert result["semantic_audit"]["status"] == "MISMATCH" and not result["ok"]
    assert result["review_digest"] != translated["review_digest"]
    status, result, _ = _post(http_server, "/api/structured-input", {"discard_source": False}, cookie)
    assert status == 400 and not result["ok"]
    status, result, cleared = _post(http_server, "/api/structured-input", {"discard_source": True}, cookie)
    assert status == 200 and result["input_mode"] == "structured" and "Max-Age=0" in cleared
    _, direct, _ = _post(http_server, "/api/derive", {"spec": MEAN, "skip_formal": True})
    assert direct["ok"] and "semantic_audit" not in direct


def test_page_wires_explicit_semantic_review_and_displays_audit():
    for marker in ["/api/translate", "/api/structured-input", "review_digest", "confirmed:",
                   "accept_semantic_risk:", "audit-reading", "d.semantic_audit", "showAudit(d)"]:
        assert marker in webui.PAGE


def test_rejected_translation_preserves_accepted_spec_and_active_source_pair(tmp_path, capsys):
    raw = tmp_path / "response-a.json"
    raw.write_text(json.dumps({"status": "ok", "spec": MEAN}))
    output = tmp_path / "spec.json"
    assert cli.main(["translate", "--text", SOURCE, "--response-file", str(raw), "--yes",
                     "--accept-semantic-risk", "--out", str(output)]) == 0
    sidecar = output.with_suffix(".semantic-audit.json")
    before_spec, before_audit = output.read_bytes(), sidecar.read_bytes()
    dropped_iid = {"estimand": {"kind": "mean", "of": "Y"},
                   "model": {"kind": "nonparametric", "observation": ["Y"]}}
    raw_b = tmp_path / "response-b.json"
    raw_b.write_text(json.dumps({"status": "ok", "spec": dropped_iid}))
    source_b = "Observations are iid. Estimate the mean of Y in the second study."
    assert cli.main(["translate", "--text", source_b, "--response-file", str(raw_b), "--yes",
                     "--accept-semantic-risk", "--out", str(output)]) == 3
    assert output.read_bytes() == before_spec and sidecar.read_bytes() == before_audit
    failures = list(tmp_path.glob("spec.semantic-audit-attempt-*.json"))
    assert len(failures) == 1
    attempt = json.loads(failures[0].read_text())
    assert attempt["source_text"] == source_b and attempt["status"] == "MISMATCH"
    assert attempt["user_confirmation"]["accepted"] is False
    assert "nothing written" not in capsys.readouterr().err


def test_http_current_browser_source_must_equal_original_session_source(http_server):
    _, translated, cookie = _post(http_server, "/api/translate", {"text": SOURCE})
    cookie = cookie.split(";", 1)[0]
    _, result, _ = _post(http_server, "/api/derive", {
        "spec": MEAN, "source_text": "Estimate the mean of Z.", "confirmed": True,
        "accept_semantic_risk": True, "review_digest": translated["review_digest"]}, cookie)
    assert not result["ok"] and result["stage"] == "semantic_audit"
    _, control, _ = _post(http_server, "/api/derive", {
        "spec": MEAN, "source_text": SOURCE, "confirmed": True, "skip_formal": True,
        "accept_semantic_risk": True, "review_digest": translated["review_digest"]}, cookie)
    assert control["ok"] and control["semantic_audit"]["source_text"] == SOURCE


def test_actual_page_browser_source_edits_and_failed_retranslation_invalidate_review():
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is needed to execute the actual PAGE JavaScript browser flow")
    script = webui.PAGE.split("<script>", 1)[1].split("</script>", 1)[0]
    harness = r"""
const fs = require('fs'), vm = require('vm');
const data = JSON.parse(fs.readFileSync(0, 'utf8'));
const elements = {}, sent = [];
function element(selector) {
  if (!elements[selector]) elements[selector] = {value:'', checked:false, hidden:false,
    innerHTML:'', textContent:'', disabled:false};
  return elements[selector];
}
element('#example').value = 'mean';
element('#provider').value = 'anthropic'; element('#audit-provider').value = 'openai';
let translateOK = true;
const context = {document:{querySelector:element}, confirm:()=>true,
  fetch:async (url, options) => {
    const body = options ? JSON.parse(options.body) : null;
    if (body) sent.push({url, body});
    let response;
    if (url === '/api/meta') response = {examples:{mean:data.mean}, estimands:{}, models:{}};
    else if (url === '/api/translate') response = translateOK ? {
      ok:true, spec:data.mean, translation_id:'source-A', review_digest:'digest-A',
      semantic_audit:{status:'AUDIT_UNAVAILABLE', source_text:data.source}} :
      {ok:false, stage:'translate', error:'Translator unavailable'};
    else response = {ok:false, stage:'semantic_audit', error:'Review required'};
    return {json:async()=>response};
  }};
vm.runInNewContext(data.script, context);
(async () => {
  await new Promise(resolve=>setImmediate(resolve));
  element('#source').value = data.source; element('#source').oninput();
  await element('#go').onclick();
  await element('#translate').onclick();
  element('#reviewed').checked = true; element('#semantic-risk').checked = true;
  await element('#go').onclick();
  element('#source').value = 'Estimate the mean of Z.'; element('#source').oninput();
  const afterEdit = {confirmed:element('#reviewed').checked, risk:element('#semantic-risk').checked};
  await element('#go').onclick();
  // Even a failed retranscription must invalidate a previously checked review.
  element('#reviewed').checked = true; element('#semantic-risk').checked = true;
  translateOK = false; await element('#translate').onclick();
  await element('#go').onclick();
  process.stdout.write(JSON.stringify({sent, afterEdit}));
})().catch(e=>{process.stderr.write(String(e)); process.exitCode=1;});
"""
    completed = subprocess.run([node, "-e", harness], input=json.dumps({"script": script,
                               "source": SOURCE, "mean": MEAN}), text=True,
                               capture_output=True, timeout=30, check=True)
    result = json.loads(completed.stdout)
    derives = [r["body"] for r in result["sent"] if r["url"] == "/api/derive"]
    assert derives[0]["source_text"] == SOURCE and "translation_id" not in derives[0]
    assert derives[1]["source_text"] == SOURCE and derives[1]["review_digest"] == "digest-A"
    assert derives[1]["confirmed"] is True and derives[1]["accept_semantic_risk"] is True
    assert result["afterEdit"] == {"confirmed": False, "risk": False}
    for request in derives[2:]:
        assert request["source_text"] == "Estimate the mean of Z."
        assert request["translation_id"] == "source-A" and request["review_digest"] is None
        assert request["confirmed"] is False and request["accept_semantic_risk"] is False
