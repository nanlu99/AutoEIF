# callcap

Counts, caps and records the model calls of the subscription CLI providers.

`autoeif.runtime_providers` runs every model call of the Codex CLI and Claude CLI
providers (`codex_subscription`, `claude_subscription`) under this wrapper and
refuses to run one without it. The wrapper runs the command inside a
network-contained sandbox behind a local proxy that counts and caps inference
requests and writes a hash-chained ledger. The addon refuses Codex inference
WebSocket upgrades with HTTP 426 before forwarding, so the pinned Codex CLI uses
HTTP, which the proxy can count. Wrapper (`callcap_run.sh`) SHA-256:
`fe7a47c9719e0e76d730aed856ed06f4ae0cd318f0d28c3e3cfa9227ba6f8495`; addon
(`callcap_addon.py`) SHA-256:
`700b95d95cddf14d104764ca403e8f89727f95a4f3cc44ea00786699c99d5de9`. See
[the trust guidance](../../docs/security-and-trust.md).

The runtime (mitmproxy environment) is not vendored. Set `CALLCAP_HOME` to a
directory that holds a `venv/` with mitmproxy (`venv/bin/python`,
`venv/bin/mitmdump`; see `callcap_run.sh` and `runtime_providers._callcap_tool`);
`CALLCAP_PYTHON` and `CALLCAP_MITMDUMP` override the two tool paths.
`runtime_providers.py` verifies the exact wrapper and addon hashes before any
invocation, and an addon copy that differs fails closed. `requirements.lock`
records the environment the add-on is run with.

Tests (all without network, collected by the default `pytest` run): `tests/test_callcap_policy.py`
(the addon's host, path, WebSocket and cap policy), `tests/generality/test_provenance_runtime.py` (the hash-chained
ledger under concurrent callers and proxy writers) and `tests/test_runtime_providers.py` (how the provider layer
checks the wrapper and runs a model call under it).
