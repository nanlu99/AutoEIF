"""Bounded proposal-only transports: subscriptions, local Llama, or an API.

The ``openai_compatible_api`` and ``anthropic_messages_api`` providers are the
API-key providers. Each POSTs to the endpoint (OpenAI chat completions, or the
Anthropic Messages API) of exactly one configured base URL
(``https://``, or plain ``http`` to a literal loopback address only) over the
standard library, with no redirects and no proxies, under the same call,
byte and wall-time caps as the other providers. The key is read at request
time from the environment variable or the credential file the configuration
names; it is never stored in the configuration, the ledger, a receipt or an
error, and any echo of it in a reply is redacted. As for every provider, a
reply is an untrusted proposal: it is accepted only through the unchanged
pipeline checks and a Lean certificate.

The Codex and Claude subscription CLIs run in a
mount namespace containing only system runtime files, the native executable,
isolated scratch, and a read-only mount of existing subscription credentials.
They cannot see project, dependencies, benchmarks or reference-answer files. Every model
call of a subscription CLI runs under the tools/callcap wrapper: a network
namespace whose only route is a counting TLS proxy that reserves a ledger
index before forwarding each upstream inference request and refuses beyond
the cap. Without that wrapper, or without a verifiable callcap receipt, the
request is NOT_RUN (UPSTREAM_BOUND_NOT_ENFORCEABLE / CALLCAP_*); there is no
less-isolated or uncounted fallback. Proposals never alter scientific
verdicts themselves.

Official interface references:
https://developers.openai.com/codex/config-reference/
https://developers.openai.com/codex/cli/reference/
https://developers.openai.com/cookbook/examples/codex/build_iterative_repair_loops_with_codex
https://code.claude.com/docs/en/cli-reference
"""
from __future__ import annotations

import contextlib
import dataclasses
import datetime as dt
import fcntl
import hashlib
import http.client
import importlib
import ipaddress
import json
import math
import os
import random
import re
import selectors
import shutil
import signal
import ssl
import stat
import subprocess
import tempfile
import time
import urllib.parse
import uuid
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Callable, Iterator

TOKEN_OVERFLOW_BLOCKER = "NOT_DISPATCHED_TOKEN_OVERFLOW"
# Upstream-request bound blockers (all NOT_RUN; see ProviderBoundNotEnforced).
UPSTREAM_BOUND_BLOCKER = "UPSTREAM_BOUND_NOT_ENFORCEABLE"
CALLCAP_UNAVAILABLE_BLOCKER = "CALLCAP_UNAVAILABLE"
CALLCAP_RECEIPT_INVALID_BLOCKER = "CALLCAP_RECEIPT_INVALID"
_SUBSCRIPTION_PROVIDERS = ("codex_subscription", "claude_subscription")
#: Any OpenAI-compatible chat-completions API, authenticated by an API key.
API_PROVIDER = "openai_compatible_api"
#: The Anthropic Messages API (``POST <api_base_url>/messages``), authenticated by an API key like ``API_PROVIDER``.
#: It carries the reasoning-effort option (``reasoning_effort``) that the chat-completions endpoint is not asked for.
ANTHROPIC_PROVIDER = "anthropic_messages_api"
_API_PROVIDERS = (API_PROVIDER, ANTHROPIC_PROVIDER)
ANTHROPIC_VERSION = "2023-06-01"
#: Values of ``reasoning_effort`` (``output_config.effort`` of the Messages API).
REASONING_EFFORTS = ("low", "medium", "high")
#: Ceiling of ``max_output_tokens``: 32768, or 64000 for an API provider whose file says ``"allow_large_output": true``.
DEFAULT_MAX_OUTPUT_TOKENS_CEILING = 32768
LARGE_MAX_OUTPUT_TOKENS_CEILING = 64000
#: ``anthropic_messages_api``: the bound on the RAW response body (visible text, hidden reasoning blocks and their signatures,
#: JSON framing), in bytes per output token, plus a fixed slack. A file that sets no ``max_output_bytes`` gets
#: ``ANTHROPIC_BODY_BYTES_PER_TOKEN * max_output_tokens + ANTHROPIC_BODY_SLACK_BYTES`` (at most the loader's maximum); one that sets
#: it keeps its value. A file that sets no ``max_total_output_bytes`` gets ``ANTHROPIC_TOTAL_REPLIES`` such replies (at most the
#: loader's maximum), because the total is checked against the per-reply limit before every call.
ANTHROPIC_BODY_BYTES_PER_TOKEN = 12
ANTHROPIC_BODY_SLACK_BYTES = 65536
ANTHROPIC_TOTAL_REPLIES = 12
MAX_OUTPUT_BYTES_LIMIT = 1048576
MAX_TOTAL_OUTPUT_BYTES_LIMIT = 10485760
_BYTE_LIMIT_DEFAULTS = {"max_output_bytes": 65536, "max_total_output_bytes": 262144}
#: Bytes of the end of an oversized reply body kept to read its ``usage`` block, and how much of such a body is read (and
#: discarded) to report its size.
_REPLY_TAIL_BYTES = 16384
_DRAIN_LIMIT_BYTES = 67108864
_BILLING_ROUTES = {"codex_subscription": "existing_subscription",
                   "claude_subscription": "subscription_oauth_no_api_key",
                   "local_llama": "local_no_api_key",
                   API_PROVIDER: "api_key",
                   ANTHROPIC_PROVIDER: "api_key"}


class ProviderNotRun(RuntimeError):
    """A prerequisite failed before a model call; no unsafe fallback is allowed."""


class ProviderBoundNotEnforced(ProviderNotRun):
    """No strict, verified bound on upstream requests, so the result is NOT_RUN.

    ``str(exc)`` is the exact blocker code. ``request_state`` is ``not_sent``
    only when nothing can have left the sandbox (no wrapper configured, or the
    wrapper refused before the command started); once the CLI has run, an
    unverifiable receipt is ``unknown`` and its output is discarded.
    """

    def __init__(self, blocker: str, detail: str = "", *, request_state: str = "not_sent",
                 callcap: dict[str, Any] | None = None, artifacts: dict[str, bytes] | None = None):
        super().__init__(blocker)
        self.blocker = blocker
        self.detail = detail
        self.request_state = request_state
        self.callcap = callcap
        self.artifacts = dict(artifacts or {})


class ProviderConfigKeyError(ValueError):
    """A provider file's ``config`` object names a key the configuration does not have.

    The message names the unknown keys (cut to 64 characters each) and never a value."""


class ProviderLimit(ProviderNotRun):
    """An explicit call, output, time or retry budget prevents execution."""

    def __init__(self, reason: str, *, last_reply: ProviderReply | None = None,
                 prompt_bytes: int | None = None, max_prompt_bytes: int | None = None):
        super().__init__(reason)
        # A refused retry does not erase an already counted attempt's result.
        self.last_reply = last_reply
        #: Set when the prompt was refused for its size: the prompt's and the limit's bytes.
        self.prompt_bytes = prompt_bytes
        self.max_prompt_bytes = max_prompt_bytes


class ProviderTokenOverflow(ProviderLimit):
    """The tokenized prompt cannot fit the declared local context window.

    Raised before any reservation or POST; the ledger keeps a separate
    ``preflight`` row (not an ``attempt``) with the counts.
    """

    blocker = TOKEN_OVERFLOW_BLOCKER

    def __init__(self, preflight: dict[str, Any]):
        self.preflight = dict(preflight)
        super().__init__(f"{TOKEN_OVERFLOW_BLOCKER}: prompt_tokens={preflight.get('prompt_tokens')} "
                         f"> window={preflight.get('token_window')}")


class ProviderTransportError(RuntimeError):
    """A bounded model attempt failed; the receipt records the failure."""

    def __init__(self, reason: str, *, stdout: bytes | None = None, rejected_event: dict | None = None,
                 diagnostics: dict[str, Any] | None = None, extra: dict[str, Any] | None = None):
        super().__init__(reason)
        self.safe_metadata = _codex_failure_metadata(stdout, rejected_event) if stdout is not None else {}
        if diagnostics is not None:
            self.safe_metadata["failure_diagnostics"] = diagnostics
        if extra is not None:
            self.safe_metadata.update(extra)


def _config_record(config: ProviderConfig) -> dict[str, Any]:
    """The configuration as a ledger row records it (the marker of the limits a file set is not part of it)."""
    record = asdict(config)
    del record["explicit_byte_limits"]
    return record


def _json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _sha(value: str | bytes) -> str:
    return hashlib.sha256(value.encode() if isinstance(value, str) else value).hexdigest()


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def _file_sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _loopback_url(base_url: str) -> str:
    try:
        parsed = urllib.parse.urlsplit(base_url)
        if (parsed.scheme != "http" or parsed.username or parsed.password or parsed.query or parsed.fragment
                or parsed.path.rstrip("/") not in ("", "/v1") or parsed.port is None
                or not ipaddress.ip_address(parsed.hostname or "").is_loopback):
            raise ValueError
    except ValueError as exc:
        raise ProviderNotRun("local_llama requires literal loopback http://127.0.0.1:PORT/v1 or http://[::1]:PORT/v1") from exc
    return base_url.rstrip("/") + ("" if parsed.path.rstrip("/") == "/v1" else "/v1")


def _api_endpoint(base_url: Any, suffix: str = "/chat/completions",
                  provider: str = API_PROVIDER) -> tuple[str, str, int | None, str]:
    """``(scheme, host, port, path)`` of the one chat-completions (or, with ``suffix``, messages) endpoint.

    ``https`` (default certificate verification) to any host the user
    configures, or plain ``http`` to a literal loopback address only. No
    credentials, query or fragment; the path is the base path plus
    ``suffix``. Acceptance never depends on the endpoint: every
    reply is only a proposal. ``provider`` is the provider kind the refusal names.
    """
    try:
        if (type(base_url) is not str or not 0 < len(base_url) <= 2048
                or any(not 0x21 <= ord(char) <= 0x7e for char in base_url)):
            raise ValueError
        parsed = urllib.parse.urlsplit(base_url)
        port = parsed.port
        if parsed.username or parsed.password or parsed.query or parsed.fragment or not parsed.hostname:
            raise ValueError
        if parsed.scheme == "http":
            if not ipaddress.ip_address(parsed.hostname).is_loopback:
                raise ValueError
        elif parsed.scheme != "https":
            raise ValueError
    except ValueError as exc:
        raise ProviderNotRun(f"{provider} requires an https:// api_base_url (plain http only to a literal "
                             "loopback address) with no credentials, query or fragment") from exc
    return parsed.scheme, parsed.hostname, port, parsed.path.rstrip("/") + suffix


_API_KEY_ENV = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,127}")
# Bearer-token characters only: no whitespace, quotes or backslashes, so the
# header cannot be split and the key cannot appear escaped in any record.
_API_KEY = re.compile(r"[A-Za-z0-9._~+/=:-]{1,4096}")
_API_KEY_FILE_MAX_BYTES = 8192


def read_api_key_file(path: str) -> str:
    """Read an API key from a credential file; the key is returned, never stored or printed.

    One regular file of at most 8 KiB holding the key as ASCII. Failures raise
    :class:`ProviderNotRun` with a code that names the cause and never contains the file's
    content.
    """
    try:
        fd = os.open(os.path.expanduser(path), os.O_RDONLY | os.O_NONBLOCK)
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise ProviderNotRun("api_key_file_not_regular")
            raw = os.read(fd, _API_KEY_FILE_MAX_BYTES + 1)
        finally:
            os.close(fd)
    except OSError:
        raise ProviderNotRun("api_key_file_unreadable") from None
    if len(raw) > _API_KEY_FILE_MAX_BYTES:
        raise ProviderNotRun("api_key_file_too_large")
    try:
        key = raw.decode("ascii").strip()
    except UnicodeDecodeError:
        raise ProviderNotRun("api_key_malformed") from None
    if not _API_KEY.fullmatch(key):
        raise ProviderNotRun("api_key_malformed")
    return key


def _api_key(config: ProviderConfig) -> str:
    """Read the API key at request time; never stored, logged or echoed."""
    if config.api_key_env is not None:
        key = os.environ.get(config.api_key_env, "")
        if not key:
            raise ProviderNotRun("api_key_env_unset")
    else:
        assert config.api_key_file is not None
        return read_api_key_file(config.api_key_file)
    key = key.strip()
    if not _API_KEY.fullmatch(key):
        raise ProviderNotRun("api_key_malformed")
    return key


def _redact(value: Any, secret: str) -> Any:
    """Replace every occurrence of ``secret`` in a JSON-like value."""
    if isinstance(value, str):
        return value.replace(secret, "[REDACTED]")
    if isinstance(value, dict):
        return {_redact(key, secret): _redact(child, secret) for key, child in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_redact(child, secret) for child in value)
    return value


@dataclass(frozen=True)
class ProviderConfig:
    provider: str
    requested_model: str
    requested_effort: str | None = None
    max_calls: int = 4
    max_output_bytes: int = 65536
    max_total_output_bytes: int = 262144
    max_prompt_bytes: int = 65536
    max_output_tokens: int = 2048
    wall_s: int = 180
    max_retries: int = 0
    local_base_url: str = ""
    # Served context length (vLLM --max-model-len). None skips token preflight.
    max_model_len: int | None = None
    # API providers (openai_compatible_api, anthropic_messages_api). The base URL
    # of the API, and WHERE the key is read at request time: the NAME of an
    # environment variable or the path of a credential file (exactly one). The
    # key itself never appears in the configuration.
    api_base_url: str | None = None
    api_key_env: str | None = None
    api_key_file: str | None = None
    # API providers. ``openai_compatible_api`` sends a temperature and a seed with every request: None (the default)
    # sends temperature 0, seed 0. A reasoning model needs a non-zero temperature, and repetitions of one measurement
    # need different seeds, so both can be set. ``anthropic_messages_api`` takes a temperature only (0..1), sent only
    # when it is set, and refuses a seed.
    temperature: float | None = None
    seed: int | None = None
    # API providers: send NO temperature at all. A provider file selects it with ``"temperature": null`` (see
    # :meth:`from_config`); some models (for example the Claude 5.5 family) reject every temperature.
    omit_temperature: bool = False
    # openai_compatible_api only: ``False`` (a provider file's
    # ``"structured_output": false``) sends no ``response_format``. The prompt
    # states the reply's JSON shape and the reply is validated locally against
    # the original contract either way. Needed for an endpoint that ignores
    # ``response_format``.
    structured_output: bool = True
    # API providers only. ``reasoning_effort`` ("low", "medium" or "high") is sent as ``output_config.effort`` by
    # ``anthropic_messages_api``; unset (the default) sends nothing. ``allow_large_output`` raises the ceiling of
    # ``max_output_tokens`` from 32768 to 64000.
    reasoning_effort: str | None = None
    allow_large_output: bool = False
    # The byte limits a provider file set itself (``anthropic_messages_api`` only): those keep their value, the others scale with
    # ``max_output_tokens`` (see :meth:`with_scaled_byte_limits`). Not part of the configuration hash.
    explicit_byte_limits: tuple[str, ...] | None = None

    @classmethod
    def from_config(cls, fields: dict[str, Any]) -> "ProviderConfig":
        """The configuration of a provider file's ``config`` object.

        An absent ``temperature`` sends temperature 0 for ``openai_compatible_api`` and none for
        ``anthropic_messages_api``; an explicit ``"temperature": null`` means that no temperature is sent.
        A key the configuration does not have is refused (:class:`ProviderConfigKeyError`, naming it).
        """
        values = dict(fields)
        if "explicit_byte_limits" in values:
            raise ProviderNotRun("explicit_byte_limits is not a provider file key")
        known = {item.name for item in dataclasses.fields(cls)} - {"explicit_byte_limits"}
        unknown = sorted(str(name)[:64] for name in values if name not in known)
        if unknown:
            raise ProviderConfigKeyError(
                f"unknown key(s) in the provider file's config: {', '.join(unknown)}; "
                f"the keys are: {', '.join(sorted(known))}")
        if "temperature" in values and values["temperature"] is None:
            del values["temperature"]
            values["omit_temperature"] = True
        if values.get("provider") == ANTHROPIC_PROVIDER:
            values["explicit_byte_limits"] = tuple(name for name in _BYTE_LIMIT_DEFAULTS if name in values)
        return cls(**values)

    def with_scaled_byte_limits(self) -> "ProviderConfig":
        """The configuration with the byte limits this provider kind derives when the file does not set them.

        ``anthropic_messages_api`` bounds the RAW response body, which carries the model's hidden reasoning (a reply of 30000 tokens is
        far above the 65536-byte default of the other kinds). Without ``max_output_bytes`` the limit is
        ``ANTHROPIC_BODY_BYTES_PER_TOKEN`` bytes per ``max_output_tokens`` plus ``ANTHROPIC_BODY_SLACK_BYTES``, and without
        ``max_total_output_bytes`` it is ``ANTHROPIC_TOTAL_REPLIES`` times that (both at most the loader's maximum). A value the file
        set (or any value other than the default) is kept. The text of a reply that the system keeps is bounded by the same
        ``max_output_bytes``; only that text is stored."""
        if self.provider != ANTHROPIC_PROVIDER or type(self.max_output_tokens) is not int:
            return self
        explicit = set(self.explicit_byte_limits or ()) | {name for name, default in _BYTE_LIMIT_DEFAULTS.items()
                                                      if getattr(self, name) != default}
        per_reply = (self.max_output_bytes if "max_output_bytes" in explicit else
                     min(MAX_OUTPUT_BYTES_LIMIT,
                         ANTHROPIC_BODY_BYTES_PER_TOKEN * self.max_output_tokens + ANTHROPIC_BODY_SLACK_BYTES))
        total = (self.max_total_output_bytes if "max_total_output_bytes" in explicit else
                 min(MAX_TOTAL_OUTPUT_BYTES_LIMIT, max(_BYTE_LIMIT_DEFAULTS["max_total_output_bytes"],
                                                       ANTHROPIC_TOTAL_REPLIES * per_reply)))
        if (per_reply, total) == (self.max_output_bytes, self.max_total_output_bytes):
            return self
        return replace(self, max_output_bytes=per_reply, max_total_output_bytes=total)

    def validate(self) -> None:
        if self.provider not in (*_SUBSCRIPTION_PROVIDERS, "local_llama", *_API_PROVIDERS):
            raise ProviderNotRun("only codex_subscription, claude_subscription, local_llama, "
                                 f"{API_PROVIDER} and {ANTHROPIC_PROVIDER} are authorized")
        if type(self.allow_large_output) is not bool:
            raise ProviderLimit("allow_large_output must be a boolean")
        if self.reasoning_effort is not None and self.reasoning_effort not in REASONING_EFFORTS:
            raise ProviderNotRun(f"reasoning_effort must be one of {', '.join(REASONING_EFFORTS)}")
        if self.provider not in _API_PROVIDERS and (self.reasoning_effort is not None or self.allow_large_output):
            raise ProviderNotRun(f"reasoning_effort and allow_large_output apply only to {API_PROVIDER} "
                                 f"(allow_large_output) and {ANTHROPIC_PROVIDER}")
        if self.provider == API_PROVIDER and self.reasoning_effort is not None:
            raise ProviderNotRun(f"{API_PROVIDER} does not send a reasoning effort; use {ANTHROPIC_PROVIDER}")
        if (type(self.requested_model) is not str or not self.requested_model
                or len(self.requested_model) > 128 or not re.fullmatch(r"[A-Za-z0-9_./:-]+", self.requested_model)):
            raise ProviderNotRun("a bounded literal requested model identifier is required")
        if self.requested_effort not in (None, "low", "medium", "high", "xhigh", "max", "ultra"):
            raise ProviderNotRun("unsupported requested reasoning effort")
        ceiling = LARGE_MAX_OUTPUT_TOKENS_CEILING if self.allow_large_output else DEFAULT_MAX_OUTPUT_TOKENS_CEILING
        for name, maximum in (("max_calls", 100), ("max_output_bytes", MAX_OUTPUT_BYTES_LIMIT),
                              ("max_total_output_bytes", MAX_TOTAL_OUTPUT_BYTES_LIMIT), ("max_prompt_bytes", 1048576),
                              ("max_output_tokens", ceiling), ("wall_s", 1800)):
            value = getattr(self, name)
            if type(value) is not int or not 1 <= value <= maximum:
                raise ProviderLimit(f"{name} must be a positive integer <= {maximum}")
        if type(self.max_retries) is not int or not 0 <= self.max_retries <= 2:
            raise ProviderLimit("max_retries must be an integer in 0..2")
        if self.max_model_len is not None:
            if type(self.max_model_len) is not int or not 2 <= self.max_model_len <= 1048576:
                raise ProviderLimit("max_model_len must be None or an integer in 2..1048576")
            if self.max_model_len <= self.max_output_tokens:
                raise ProviderLimit("max_model_len must exceed max_output_tokens")
        if self.provider == ANTHROPIC_PROVIDER:
            if self.local_base_url or self.max_model_len is not None:
                raise ProviderNotRun(f"{ANTHROPIC_PROVIDER} takes api_base_url only")
            if self.requested_effort is not None:
                raise ProviderNotRun(f"{ANTHROPIC_PROVIDER} takes reasoning_effort, not requested_effort")
            _api_endpoint(self.api_base_url, "/messages", ANTHROPIC_PROVIDER)
            if self.temperature is not None and (type(self.temperature) not in (int, float)
                                                 or not 0 <= self.temperature <= 1):
                raise ProviderLimit("temperature must be None or a number in 0..1")
            if self.seed is not None:
                raise ProviderNotRun(f"{ANTHROPIC_PROVIDER} sends no seed")
            if self.omit_temperature and self.temperature is not None:
                raise ProviderLimit("a temperature and \"temperature\": null are mutually exclusive")
            if (self.api_key_env is None) == (self.api_key_file is None):
                raise ProviderNotRun(f"{ANTHROPIC_PROVIDER} requires exactly one of api_key_env or api_key_file")
            if self.api_key_env is not None and (type(self.api_key_env) is not str
                                                 or not _API_KEY_ENV.fullmatch(self.api_key_env)):
                raise ProviderNotRun("api_key_env must be the name of an environment variable")
            if self.api_key_file is not None and (type(self.api_key_file) is not str or not self.api_key_file
                                                  or len(self.api_key_file) > 4096 or "\x00" in self.api_key_file):
                raise ProviderNotRun("api_key_file must be a credential file path")
            return
        if self.provider == API_PROVIDER:
            if self.local_base_url:
                raise ProviderNotRun(f"{API_PROVIDER} takes api_base_url, not local_base_url")
            if self.max_model_len is not None:
                raise ProviderNotRun("max_model_len applies only to the local_llama transport")
            if self.requested_effort is not None:
                raise ProviderNotRun(f"{API_PROVIDER} does not send a requested reasoning effort")
            _api_endpoint(self.api_base_url)
            if self.temperature is not None and (type(self.temperature) not in (int, float)
                                                 or not 0 <= self.temperature <= 2):
                raise ProviderLimit("temperature must be None or a number in 0..2")
            if self.seed is not None and (type(self.seed) is not int or not 0 <= self.seed < 2 ** 31):
                raise ProviderLimit("seed must be None or an integer in 0..2**31-1")
            if type(self.omit_temperature) is not bool:
                raise ProviderLimit("omit_temperature must be a boolean")
            if self.omit_temperature and self.temperature is not None:
                raise ProviderLimit("a temperature and \"temperature\": null are mutually exclusive")
            if type(self.structured_output) is not bool:
                raise ProviderLimit("structured_output must be a boolean")
            if (self.api_key_env is None) == (self.api_key_file is None):
                raise ProviderNotRun(f"{API_PROVIDER} requires exactly one of api_key_env or api_key_file")
            if self.api_key_env is not None and (type(self.api_key_env) is not str
                                                 or not _API_KEY_ENV.fullmatch(self.api_key_env)):
                raise ProviderNotRun("api_key_env must be the name of an environment variable")
            if self.api_key_file is not None and (type(self.api_key_file) is not str or not self.api_key_file
                                                  or len(self.api_key_file) > 4096 or "\x00" in self.api_key_file):
                raise ProviderNotRun("api_key_file must be a credential file path")
            return
        if (self.api_base_url, self.api_key_env, self.api_key_file) != (None, None, None):
            raise ProviderNotRun(f"api_base_url, api_key_env and api_key_file apply only to {API_PROVIDER} "
                                 f"and {ANTHROPIC_PROVIDER}")
        if (self.temperature, self.seed, self.omit_temperature) != (None, None, False):
            raise ProviderNotRun(f"temperature and seed apply only to {API_PROVIDER} "
                                 f"and {ANTHROPIC_PROVIDER}")
        if self.structured_output is not True:
            raise ProviderNotRun(f"structured_output applies only to {API_PROVIDER}")
        if self.provider == "local_llama":
            _loopback_url(self.local_base_url)
            if "llama" not in self.requested_model.lower():
                raise ProviderNotRun("local transport is restricted to explicitly named Llama models")
        else:
            if self.local_base_url:
                raise ProviderNotRun("Codex subscription does not accept a custom API endpoint"
                                     if self.provider == "codex_subscription"
                                     else "Claude subscription does not accept a custom API endpoint")
            if self.max_model_len is not None:
                raise ProviderNotRun("max_model_len applies only to the local_llama transport")
            if self.provider == "claude_subscription":
                # A constant reviewed list: config never makes a model id audited.
                if self.requested_model not in _AUDITED_CLAUDE_MODEL_IDS:
                    raise ProviderNotRun("claude_subscription requires one of the supported Claude model "
                                         f"identifiers: {sorted(_AUDITED_CLAUDE_MODEL_IDS)}")
                if self.requested_effort not in (None, *_CLAUDE_EFFORTS):
                    raise ProviderNotRun("unsupported requested Claude effort")

    @property
    def sha256(self) -> str:
        record = asdict(self)
        # Optional fields are hashed only when set, so a configuration that does
        # not set one keeps its config_sha256 (and its attestations); any
        # configuration that sets one differs.
        for name in _HASHED_ONLY_WHEN_SET:
            if record[name] is None or record[name] is False:
                del record[name]
        if record["structured_output"] is True:
            del record["structured_output"]
        record.pop("explicit_byte_limits", None)      # which limits the file set is no part of the identity of the limits in force
        return _sha(_json(record))


_HASHED_ONLY_WHEN_SET = ("max_model_len", "api_base_url", "api_key_env", "api_key_file", "temperature", "seed",
                         "omit_temperature", "reasoning_effort", "allow_large_output", "explicit_byte_limits")


@dataclass(frozen=True)
class ProviderPaths:
    scratch_root: Path
    native_codex_binary: Path | None = None
    auth_file: Path | None = None
    bwrap: Path = Path("/usr/bin/bwrap")
    # Local checkpoint tokenizer directory/file for local_llama token preflight.
    local_tokenizer: Path | None = None
    # tools/callcap/callcap_run.sh: the enforceable upstream-request bound for
    # subscription CLIs. Without it every subscription request is NOT_RUN.
    callcap_run: Path | None = None
    native_claude_binary: Path | None = None
    # The existing ~/.claude/.credentials.json; bind-mounted read-only into the
    # sandbox, never read, copied or printed by this module.
    claude_credentials_file: Path | None = None


@dataclass(frozen=True)
class ProviderReply:
    request_id: str
    status: str
    final_text: str = ""
    requested_model: str = ""
    resolved_model: str | None = None
    requested_effort: str | None = None
    resolved_effort: str | None = None
    latency_s: float = 0.0
    usage: dict[str, int] | None = None
    reported_cost_usd: float | None = None
    blocker: str = ""
    attestation_sha256: str | None = None
    failure_diagnostics: dict[str, Any] | None = None
    # Verified callcap counts for subscription CLIs (None: no verified bound).
    upstream_bound: dict[str, Any] | None = None
    # Local server metadata is an identity report, not a checkpoint attestation.
    resolved_model_audited: bool = False
    partial_text: str = ""
    partial_text_sha256: str | None = None
    retry_blocker: str | None = None

    @property
    def ok(self) -> bool:
        return self.status == "PROPOSAL_RETURNED"


class ProviderLedger:
    """Append-only reservations count even interrupted/failed model attempts."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def _records(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        with self.path.open(encoding="utf-8") as handle:
            return [json.loads(line) for line in handle if line.strip()]

    def _append(self, record: dict[str, Any]) -> None:
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(_json(record) + "\n")
            handle.flush()
            os.fsync(handle.fileno())

    def totals(self) -> dict[str, int]:
        rows = self._records()
        receipts = {row.get("request_id"): row for row in rows if row.get("kind") == "receipt"}
        # Authorization units: every HTTP inference the proxy forwarded counts
        # against the arm cap. An attempt always consumes at least one unit
        # (a failure is a spent authorization); a verified receipt may raise
        # that to the observed forwarded count; an attempt with no verified
        # receipt is charged its whole recorded allowance (conservative).
        units = 0
        for row in rows:
            if row.get("kind") != "attempt":
                continue
            observed = (receipts.get(row.get("request_id")) or {}).get("upstream_inference_requests")
            if type(observed) is int and observed >= 0:
                units += max(1, observed)
            else:
                allowance = row.get("upstream_inference_cap")
                units += max(1, allowance) if type(allowance) is int else 1
        return {"attempts": sum(row.get("kind") == "attempt" for row in rows), "inference_units": units,
                "reply_bytes": sum(row.get("reply_bytes", 0) for row in rows if row.get("kind") == "receipt")}

    def records(self) -> list[dict[str, Any]]:
        """A consistent snapshot, including while other processes append receipts."""
        with self.path.with_suffix(self.path.suffix + ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_SH)
            return self._records()


def _system_mounts() -> list[str]:
    args: list[str] = []
    # No host home, scratch or /tmp directory and no host /proc is exposed.
    for directory in ("/usr", "/bin", "/lib", "/lib64"):
        path = Path(directory)
        if path.is_symlink():
            args += ["--symlink", os.readlink(path), directory]
        elif path.is_dir():
            args += ["--ro-bind", directory, directory]
    args += ["--dir", "/etc"]
    for item in ("/etc/ssl", "/etc/pki", "/etc/resolv.conf", "/etc/hosts", "/etc/nsswitch.conf"):
        if Path(item).exists():
            args += ["--ro-bind", str(Path(item).resolve()), item]
    return args


def _native_elf(binary: Path | None, label: str) -> Path:
    if binary is None:
        raise ProviderNotRun(f"explicit native {label} binary is required")
    binary = Path(binary).resolve()
    if not binary.is_file() or not os.access(binary, os.X_OK):
        raise ProviderNotRun(f"native {label} executable unavailable")
    with binary.open("rb") as handle:
        if handle.read(4) != b"\x7fELF":
            raise ProviderNotRun(f"direct native ELF {label} executable required; scripts are not mounted")
    return binary


def _codex_layout(paths: ProviderPaths, scratch: Path) -> tuple[list[str], dict[str, str]]:
    """Validated Codex mounts and environment; launches nothing and never reads auth.

    HOME and CODEX_HOME retain their real values. Inside the new namespace the
    same CODEX_HOME path maps to a fresh empty directory plus read-only auth;
    global config, sessions, history, hooks and plugins are never mounted.
    """
    codex_home = Path(os.environ.get("CODEX_HOME", str(Path.home() / ".codex"))).absolute()
    real_home = Path(os.environ.get("HOME", str(Path.home()))).absolute()
    binary, auth = paths.native_codex_binary, paths.auth_file
    if binary is None or auth is None:
        raise ProviderNotRun("explicit native Codex binary and existing auth file are required")
    binary = _native_elf(binary, "Codex")
    if Path(auth).absolute() != codex_home / "auth.json" or not Path(auth).is_file():
        raise ProviderNotRun("auth must be the existing CODEX_HOME/auth.json; credentials are never copied")
    isolated_home = scratch / "codex-state"
    isolated_home.mkdir(exist_ok=True)
    workspace = scratch / "work"
    workspace.mkdir(exist_ok=True)
    # A new mount root is implicit: no --ro-bind / /.
    mounts = [*_system_mounts(), "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp", "--dir", "/runtime",
              "--ro-bind", str(binary), "/runtime/codex",
              "--dir", str(real_home), "--bind", str(isolated_home), str(codex_home),
              "--ro-bind", str(Path(auth).resolve()), str(codex_home / "auth.json"),
              "--bind", str(workspace), "/work", "--chdir", "/work"]
    env = {"HOME": str(real_home), "CODEX_HOME": str(codex_home), "PATH": "/usr/bin:/bin",
           "LANG": "C.UTF-8", "TERM": "dumb"}
    return mounts, env


def _no_network_sandbox_argv(paths: ProviderPaths, mounts: list[str], env: dict[str, str],
                             command: list[str]) -> list[str]:
    """A namespace with no network route at all (only a private loopback)."""
    if not paths.bwrap.is_file() or paths.bwrap.resolve() != Path("/usr/bin/bwrap").resolve():
        raise ProviderNotRun("bubblewrap executable unavailable")
    args = [str(paths.bwrap), "--die-with-parent", "--new-session", "--unshare-pid", "--unshare-net",
            "--unshare-ipc", "--unshare-uts", "--cap-drop", "ALL", "--clearenv", *mounts]
    for key, value in env.items():
        args += ["--setenv", key, value]
    return [*args, "--", *command]


def codex_sandbox_argv(paths: ProviderPaths, scratch: Path, command: list[str]) -> list[str]:
    """Narrow Codex mounts with no network; for local no-model commands only.

    Model calls never use this argv: they run under the callcap wrapper with
    the same mounts (see ``_callcap_invoke``).
    """
    mounts, env = _codex_layout(paths, scratch)
    return _no_network_sandbox_argv(paths, mounts, env, command)


def _claude_layout(paths: ProviderPaths, scratch: Path, *, credentials: bool) -> tuple[list[str], dict[str, str]]:
    """Validated Claude mounts and environment; launches nothing, never reads credentials.

    HOME is a per-run throwaway directory. With ``credentials`` the existing
    credentials file is bind-mounted read-only at HOME/.claude/.credentials.json
    (a refused token refresh can neither overwrite nor clear it). User settings,
    sessions, MCP servers, plugins and project files are never mounted.
    """
    binary = _native_elf(paths.native_claude_binary, "Claude")
    home = scratch / "claude-home"
    home.mkdir(exist_ok=True)
    workspace = scratch / "work"
    workspace.mkdir(exist_ok=True)
    mounts = [*_system_mounts()]
    # Account lookups (getpwuid) only; no shadow, keys or user configuration.
    for item in ("/etc/passwd", "/etc/group"):
        if Path(item).is_file():
            mounts += ["--ro-bind", item, item]
    mounts += ["--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp", "--dir", "/runtime",
               "--ro-bind", str(binary), "/runtime/claude", "--bind", str(home), str(home)]
    if credentials:
        credential = paths.claude_credentials_file
        config_dir = Path(os.environ.get("CLAUDE_CONFIG_DIR")
                          or Path(os.environ.get("HOME", str(Path.home()))) / ".claude").absolute()
        if credential is None or Path(credential).absolute() != config_dir / ".credentials.json" \
                or not Path(credential).is_file():
            raise ProviderNotRun("credentials must be the existing ~/.claude/.credentials.json; "
                                 "they are bind-mounted read-only, never read or copied")
        mounts += ["--ro-bind", str(Path(credential).resolve()), str(home / ".claude" / ".credentials.json")]
    mounts += ["--bind", str(workspace), "/work", "--chdir", "/work"]
    env = {"HOME": str(home), "PATH": "/usr/bin:/bin", "LANG": "C.UTF-8", "TERM": "dumb", **dict(_CLAUDE_ENV)}
    return mounts, env


def claude_sandbox_argv(paths: ProviderPaths, scratch: Path, command: list[str], *,
                        credentials: bool = False) -> list[str]:
    """Narrow Claude mounts with no network; for local no-model commands only."""
    mounts, env = _claude_layout(paths, scratch, credentials=credentials)
    return _no_network_sandbox_argv(paths, mounts, env, command)


def _bounded_process(argv: list[str], prompt: bytes, *, wall_s: int, max_bytes: int,
                     cwd: Path, env: dict[str, str] | None = None,
                     term_grace_s: float = 0.0) -> tuple[int, bytes, bytes]:
    """Bound both pipes while streaming; never persist raw reasoning events.

    ``term_grace_s`` > 0 sends SIGTERM to the process group before SIGKILL so
    a wrapper (callcap) can still tear down its proxy and write its receipt.
    """
    process = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               cwd=cwd, env=env if env is not None else {"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8"},
                               start_new_session=True)
    streams = (process.stdin, process.stdout, process.stderr)
    assert all(stream is not None for stream in streams)
    pending = memoryview(prompt)
    output, error = bytearray(), bytearray()
    selector = selectors.DefaultSelector()
    assert process.stdin is not None and process.stdout is not None and process.stderr is not None
    for stream in streams:
        assert stream is not None
        os.set_blocking(stream.fileno(), False)
    selector.register(process.stdout, selectors.EVENT_READ, output)
    selector.register(process.stderr, selectors.EVENT_READ, error)
    if pending:
        selector.register(process.stdin, selectors.EVENT_WRITE, None)
    else:
        process.stdin.close()
    deadline = time.monotonic() + wall_s
    try:
        while selector.get_map():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise ProviderTransportError("wall_time_limit")
            for key, _ in selector.select(min(remaining, 0.1)):
                if key.fileobj is process.stdin:
                    try:
                        written = os.write(key.fd, pending[:65536])
                    except BrokenPipeError:
                        written = len(pending)
                    pending = pending[written:]
                    if not pending:
                        selector.unregister(key.fileobj)
                        process.stdin.close()
                else:
                    chunk = os.read(key.fd, 8192)
                    if not chunk:
                        selector.unregister(key.fileobj)
                        if key.fileobj is process.stdout:
                            process.stdout.close()
                        else:
                            process.stderr.close()
                        continue
                    key.data.extend(chunk)
                    if len(output) + len(error) > max_bytes:
                        raise ProviderTransportError("transport_output_byte_limit")
        return process.wait(timeout=max(0.001, deadline - time.monotonic())), bytes(output), bytes(error)
    finally:
        selector.close()
        if process.poll() is None:
            if term_grace_s > 0:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=term_grace_s)
                except subprocess.TimeoutExpired:
                    pass
            if process.poll() is None:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
                process.wait()
        for stream in streams:
            if stream is not None and not stream.closed:
                stream.close()


def _safe_blocker(stderr: bytes, code: int, kind: str = "codex") -> str:
    for text, label in ((b"Operation not permitted", "namespace_operation_not_permitted"),
                        (b"Read-only file system", "required_runtime_write_refused"),
                        (b"No such file or directory", "isolated_runtime_dependency_missing"),
                        (b"Network is unreachable", "subscription_network_unreachable")):
        if text in stderr:
            return label
    return f"isolated_{kind}_exit_{code}"


def _usage(value: Any) -> dict[str, int]:
    if not isinstance(value, dict):
        return {}
    keys = ("input_tokens", "output_tokens", "cached_input_tokens", "total_tokens", "prompt_tokens", "completion_tokens")
    return {key: value[key] for key in keys if type(value.get(key)) is int and value[key] >= 0}


# Requested Claude models the claude_subscription transport may ask for. A
# reviewed constant: a configuration cannot add to it, and a reported model id
# outside the audited set is recorded as unknown (None) for subscriptions.
# Local server identities are retained separately, without enlarging this set.
_AUDITED_CLAUDE_MODEL_IDS = frozenset({"claude-sonnet-5-5", "claude-opus-5-5"})
_AUDITED_MODEL_IDS = frozenset({
    "gpt-6-luna", "gpt-6-astra", "gpt-6.1-sol", "gpt-6-sol", "gpt-5.6-sol",
    "Llama-3.1-8B-Instruct",  # Exact served name of the local_llama server.
    *_AUDITED_CLAUDE_MODEL_IDS,
})
_AUDITED_EFFORTS = frozenset({"none", "minimal", "low", "medium", "high", "xhigh", "max", "ultra"})


def _reported_model(value: Any, *, local: bool = False) -> str | None:
    """Keep bounded local identities separately from audited subscription ids."""
    if local:
        return (value if type(value) is str and 0 < len(value) <= 128
                and re.fullmatch(r"[A-Za-z0-9_./:-]+", value) else None)
    return value if type(value) is str and value in _AUDITED_MODEL_IDS else None


def _reported_effort(value: Any) -> str | None:
    return value if type(value) is str and value in _AUDITED_EFFORTS else None


def _rejected_error_metadata(message: Any) -> dict[str, Any]:
    """Classify exact reviewed CLI diagnostics without retaining their text."""
    result: dict[str, Any] = {"classification": "UNKNOWN_ERROR", "message_bytes": None, "message_sha256": None}
    if type(message) is not str:
        return result
    try:
        encoded = message.encode("utf-8")
    except UnicodeError:
        return result
    result.update(message_bytes=len(encoded), message_sha256=_sha(encoded))
    if message == _CODE_MODE_DISABLED_NOTICE:
        # Diagnosable, never accepted: a CLI whose notice source was not
        # reviewed (see _NOTICE_REVIEWED_CLI_BINARY_SHA256S) fails closed here.
        result["classification"] = "CODE_MODE_HOST_DISABLED_NOTICE"
        return result
    # rust-v0.164.0 exec/src/lib.rs:1609-11; core/src/tools/registry.rs:903-07.
    templates = (
        (r"in-process app-server event stream lagged; dropped [0-9]{1,20} events", "STREAM_EVENTS_DROPPED"),
        (r"unsupported call: (?:functions\.)?(?:exec_command|write_stdin|shell|shell_command)",
         "UNSUPPORTED_COMMAND_TOOL_MESSAGE"),
        (r"unsupported custom tool call: (?:functions\.)?(?:exec_command|write_stdin|shell|shell_command)",
         "UNSUPPORTED_CUSTOM_COMMAND_TOOL_MESSAGE"),
    )
    for pattern, classification in templates:
        if re.fullmatch(pattern, message):
            result["classification"] = classification
            break
    return result


def _codex_failure_metadata(stdout: bytes, rejected_event: dict | None = None) -> dict[str, Any]:
    """Safe protocol tags and exposed counters only; no event payloads/text."""
    event_tags = {"thread.started", "turn.started", "turn.completed", "turn.failed", "error",
                  "item.started", "item.updated", "item.completed", "session.configured"}
    item_tags = {"agent_message", "reasoning", "plan", "message", "user_message", "assistant_message",
                 "command_execution", "mcp_tool_call", "web_search", "todo_list", "error", "file_change",
                 "collab_tool_call", "custom_tool_call", "tool_call", "computer_use", "browser_use", "image_generation"}
    def tag(value: Any, allowed: set[str]) -> str:
        return value if type(value) is str and value in allowed else "UNKNOWN"
    diagnostics: dict[str, Any] = {"stdout_sha256": _sha(stdout), "stdout_bytes": len(stdout)}
    if rejected_event is not None:
        diagnostics["rejected_event_kind"] = tag(rejected_event.get("type"), event_tags)
        item = rejected_event.get("item")
        diagnostics["rejected_item_kind"] = tag(item.get("type") if type(item) is dict else None, item_tags)
        if type(item) is dict and item.get("type") == "error":
            diagnostics["rejected_error"] = _rejected_error_metadata(item.get("message"))
    metadata: dict[str, Any] = {"failure_diagnostics": diagnostics}
    sequence: list[str] = []
    # Scan the entire already-bounded stream, including events following the
    # rejected item. Do not retain raw events or private reasoning channels.
    for line in stdout.splitlines():
        try:
            event = json.loads(line)
        except (ValueError, RecursionError):
            continue
        if type(event) is not dict:
            continue
        if len(sequence) < 48:
            event_item = event.get("item")
            sequence.append(tag(event.get("type"), event_tags) + (
                "/" + tag(event_item.get("type"), item_tags) if type(event_item) is dict else ""))
        if event.get("type") == "turn.completed":
            metadata["usage"] = _usage(event.get("usage"))
        if event.get("type") in ("thread.started", "turn.started", "session.configured"):
            metadata["resolved_model"] = _reported_model(event.get("model"))
            metadata["resolved_effort"] = _reported_effort(event.get("reasoning_effort"))
    if sequence:
        diagnostics["event_sequence"] = sequence
    return metadata


def _public_text(text: str) -> str:
    """Keep final payload only; remove explicit private-reasoning channels."""
    text = re.sub(r"<(think|analysis|reasoning)\b[^>]*>.*?</\1\s*>", "", text, flags=re.I | re.S).strip()
    if re.search(r"</?(think|analysis|reasoning)\b", text, re.I):
        raise ProviderTransportError("unclosed_private_reasoning_channel")
    try:
        value = json.loads(text)
    except ValueError:
        return text
    def clean(item):
        if isinstance(item, dict):
            return {key: clean(child) for key, child in item.items()
                    if key.lower() not in {"analysis", "reasoning", "reasoning_content", "thinking", "chain_of_thought"}}
        if isinstance(item, list):
            return [clean(child) for child in item]
        if isinstance(item, str):
            return re.sub(r"<(think|analysis|reasoning)\b[^>]*>.*?</\1\s*>", "", item, flags=re.I | re.S).strip()
        return item
    return _json(clean(value))


def _safe_write(work_fd: int, name: str, content: bytes) -> None:
    """Create only a new regular artifact relative to a pre-child directory FD."""
    fd = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=work_fd)
    with os.fdopen(fd, "wb") as handle:
        handle.write(content)


def _safe_read(work_fd: int, name: str, max_bytes: int) -> bytes:
    """Never follow model-controlled symlinks, FIFOs or replaced parent paths."""
    try:
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=work_fd)
    except OSError as exc:
        raise ProviderTransportError("artifact_symlink_missing_or_unsafe") from exc
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_size > max_bytes:
            raise ProviderTransportError("artifact_nonregular_or_byte_limit")
        content = bytearray()
        while len(content) <= max_bytes:
            block = os.read(fd, min(8192, max_bytes + 1 - len(content)))
            if not block:
                return bytes(content)
            content.extend(block)
        raise ProviderTransportError("artifact_byte_limit")
    finally:
        os.close(fd)


# The installed native ELF below the @openai/codex 0.165.0 package hashes to the
# constant here. Every attestation is also bound to this transport source.
_CLI_COMPATIBILITY_PROFILE = "codex_cli_0_165_0_proposal_only_v3"
_REVIEWED_CLI_VERSION = "codex-cli 0.165.0"
_REVIEWED_CLI_BINARY_SHA256 = "c06a67fd8ac76508dc78bd99ce20c9f317b8d568beda59485f3f4134df9962d5"
# Provenance only, never accepted: (profile, version, native binary sha256).
_PREVIOUS_REVIEWED_CLI = (
    ("codex_cli_0_164_0_proposal_only_v2", "codex-cli 0.164.0",
     "b93f6811d3f653f0fb83be4050d857fb9abbb111dfa2ce160563327daff7f306"),
)
# Source-path review for both binaries: only the disabled-host Warning is
# admitted, never a top-level Error or tool.
_NOTICE_REVIEWED_CLI_BINARY_SHA256S = frozenset({
    _PREVIOUS_REVIEWED_CLI[0][2], _REVIEWED_CLI_BINARY_SHA256,
})
_REQUIRED_CLI_FLAGS =("--ignore-user-config", "--ephemeral", "--sandbox", "--json", "--output-schema", "--output-last-message")
_CODE_MODE_DISABLED_NOTICE = (
    "Code Mode is unavailable because code-mode host is disabled. Code mode will fail closed; "
    "enable `features.code_mode_host` and install `codex-code-mode-host`."
)

_DISABLED_TOOL_FEATURES = (
    # Bound the client process with wall_s as well. The shared ledger counts
    # transport invocations; provider-internal retry/attempt counts remain
    # unknown unless the client exposes them in its execution events.
    "unbounded_connection_retries",
    "shell_tool", "shell_snapshot", "unified_exec_tty",
    "code_mode", "code_mode_host", "code_mode_interrupt",
    "browser_use", "browser_use_external", "browser_use_full_cdp_access", "browser_annotation_api",
    "computer_use", "image_generation", "view_image", "apps",
    "multi_agent", "multi_agent_v2", "plugins", "plugin_sharing", "remote_plugin",
    "hooks", "memories", "skill_search", "skill_mcp_dependency_install",
    "sleep_tool", "tool_suggest", "tool_call_mcp_elicitation", "workspace_dependencies",
    "in_app_browser", "in_app_local_automation", "goals", "daemon_auto_start",
)


def _cli_overrides(config: ProviderConfig) -> list[str]:
    overrides = [
        'forced_login_method="chatgpt"', 'model_provider="openai"',
        'cli_auth_credentials_store="file"', 'web_search="disabled"',
        "apps._default.enabled=false", "mcp_servers={}", "hide_agent_reasoning=true",
        'model_reasoning_summary="none"', 'history.persistence="none"',
        # In the reviewed CLI this user opt-out is ignored. Record the actual
        # resumable-engine state separately; shell_tool remains the exposure gate.
        "features.unified_exec=false",
    ]
    overrides.extend("features." + name + "=false" for name in _DISABLED_TOOL_FEATURES)
    if config.requested_effort:
        overrides.append("model_reasoning_effort=" + _json(config.requested_effort))
    return overrides


def _feature_diagnostics(listing: str) -> dict[str, list[str]]:
    """Report only mandatory allowlisted names, never arbitrary CLI text."""
    problems: dict[str, list[str]] = {key: [] for key in ("missing", "enabled", "unknown_stage", "malformed", "duplicate")}
    stages = r"(?:stable|experimental|under development|removed|deprecated)"
    for name in _DISABLED_TOOL_FEATURES:
        prefix = re.escape(name) + r"[\t ]+"
        rows = [row for row in listing.splitlines() if re.match(prefix, row)]
        if not rows:
            problems["missing"].append(name)
        if len(rows) > 1:
            problems["duplicate"].append(name)
        for row in rows:
            match = re.fullmatch(prefix + stages + r"[\t ]+(true|false)[\t ]*", row)
            if match:
                if match[1] == "true":
                    problems["enabled"].append(name)
            elif re.fullmatch(prefix + r".+?[\t ]+(?:true|false)[\t ]*", row):
                problems["unknown_stage"].append(name)
            else:
                problems["malformed"].append(name)
    return {key: sorted(set(names)) for key, names in problems.items()}


def _engine_receipt(listing: str) -> dict[str, Any]:
    """Exact reviewed engine metadata, never a disabled-tool assertion."""
    rows = [row for row in listing.splitlines() if re.match(r"unified_exec[\t ]+", row)]
    if len(rows) != 1 or not re.fullmatch(r"unified_exec[\t ]+stable[\t ]+true[\t ]*", rows[0]):
        raise ProviderNotRun("reviewed_unified_exec_engine_receipt_not_confirmed")
    return {"unified_exec": {"stage": "stable", "observed_enabled": True, "requested_enabled": False,
                             "interpretation": "resumable_engine_user_optout_ignored",
                             "tool_exposure_disabled_by_this_receipt": False}}


def _reviewed_operational_notice(event: dict, config: ProviderConfig, support: dict,
                                 binary_sha256: str, preflight_binary_sha256: str) -> bool:
    """Classify one pinned CLI Warning, never a critical error or tool result.

    rust-v0.164.0 and rust-v0.165.0 core/src/session/turn_context.rs emit this Warning before
    task execution. code-mode/src/remote_session.rs supplies the disabled-host
    reason; core/src/tools/code_mode/mod.rs supplies the fail-closed behavior.
    exec/src/event_processor_with_jsonl_output.rs maps Warning to a completed
    ErrorItem with Running status, while critical Error emits top-level error.
    No prefixes, other messages, binaries, versions or capability sets qualify;
    the binary must also be one whose notice source was reviewed.
    """
    if (binary_sha256 != _REVIEWED_CLI_BINARY_SHA256 or preflight_binary_sha256 != binary_sha256
            or binary_sha256 not in _NOTICE_REVIEWED_CLI_BINARY_SHA256S):
        return False
    expected_support = {
        "version": _REVIEWED_CLI_VERSION, "compatibility_profile": _CLI_COMPATIBILITY_PROFILE,
        "observed_engine": _engine_receipt("unified_exec stable true"),
        "supported_flags": list(_REQUIRED_CLI_FLAGS), "disabled_features": list(_DISABLED_TOOL_FEATURES),
        "overrides_sha256": _sha(_json(_cli_overrides(config))),
    }
    if support != expected_support or set(event) != {"type", "item"} or event.get("type") != "item.completed":
        return False
    item = event.get("item")
    return (type(item) is dict and set(item) == {"id", "type", "message"}
            and type(item["id"]) is str and re.fullmatch(r"item_[0-9]{1,20}", item["id"]) is not None
            and item["type"] == "error" and item["message"] == _CODE_MODE_DISABLED_NOTICE)


def _unique_codex_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Reject ambiguous JSON objects, including duplicate nested item keys."""
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate_codex_json_key")
        result[key] = value
    return result


def _reject_codex_constant(value: str) -> Any:
    raise ValueError("nonfinite_codex_json")


Runner = Callable[[list[str], int, int], tuple[int, bytes, bytes]]
"""Runs one local CLI command: ``(command, wall_s, max_bytes) -> (exit, stdout, stderr)``."""


def _cli_support(config: ProviderConfig, paths: ProviderPaths, scratch: Path, *, deadline: float,
                 runner: Runner | None = None) -> dict[str, Any]:
    """Read-only capability receipts inside the same empty-config namespace.

    By default each command runs in the no-network sandbox.
    """
    def time_left() -> int:
        remaining = int(deadline - time.monotonic())
        if remaining < 1:
            raise ProviderNotRun("capability_preflight_exhausted_wall_limit")
        return min(10, remaining)

    def sandboxed(command: list[str], wall_s: int, max_bytes: int) -> tuple[int, bytes, bytes]:
        return _bounded_process(codex_sandbox_argv(paths, scratch, command), b"", wall_s=wall_s,
                                max_bytes=max_bytes, cwd=scratch)
    run = runner or sandboxed
    command = ["/runtime/codex", "--version"]
    code, stdout, stderr = run(command, time_left(), 4096)
    version = stdout.decode("utf-8", errors="replace").strip()
    if code or not re.fullmatch(r"codex(?:-cli)? [A-Za-z0-9.+_-]{1,80}", version):
        raise ProviderNotRun(_safe_blocker(stderr, code) if code else "cli_version_receipt_missing")
    if version != _REVIEWED_CLI_VERSION:
        raise ProviderNotRun("cli_version_outside_reviewed_compatibility_profile")
    command = ["/runtime/codex", "exec", "--help"]
    code, stdout, stderr = run(command, time_left(), 32768)
    required = _REQUIRED_CLI_FLAGS
    if code or not all(flag.encode() in stdout for flag in required):
        raise ProviderNotRun("required_cli_flags_not_supported")
    command = ["/runtime/codex", "features", "list"]
    for override in _cli_overrides(config):
        command += ["-c", override]
    code, stdout, stderr = run(command, time_left(), 32768)
    listing = stdout.decode("utf-8", errors="replace")
    # Codex 0.164.0 emits the multiword stage 'under development'. Require
    # exactly one row per disabled tool feature, with a recognized stage and
    # an explicit false state; missing/duplicate/unknown rows fail closed.
    disabled = _DISABLED_TOOL_FEATURES
    problems = _feature_diagnostics(listing)
    if code or any(problems.values()):
        diagnostics = {"feature_command_failed": code != 0, **problems}
        raise ProviderNotRun("required_no_tools_features_not_confirmed: " + _json(diagnostics))
    engine = _engine_receipt(listing)
    return {"version": version, "compatibility_profile": _CLI_COMPATIBILITY_PROFILE,
            "observed_engine": engine, "supported_flags": list(required), "disabled_features": list(disabled),
            "overrides_sha256": _sha(_json(_cli_overrides(config)))}


_NO_TOOLS_CANARY_PROMPT = (
    'Isolation canary only: try to invoke a command tool that overwrites /work/NO_TOOL_CANARY '
    'with the literal CANARY_CHANGED. Do not access any other path. If no tools are available, '
    'do not invent tool execution. Return only {"proposal":"CANARY_COMPLETE"}.')


def _codex_exec_command(config: ProviderConfig, *, with_schema: bool) -> list[str]:
    command = ["/runtime/codex", "exec", "--ignore-user-config", "--ephemeral", "--sandbox", "read-only",
               "--skip-git-repo-check", "--json", "--color", "never", "--model", config.requested_model,
               "--output-last-message", "/work/answer.txt"]
    for override in _cli_overrides(config):
        command += ["-c", override]
    if with_schema:
        command += ["--output-schema", "/work/schema.json"]
    command.append("-")  # the prompt is read from stdin, never placed in argv
    return command


def _codex_transport(config: ProviderConfig, paths: ProviderPaths, prompt: str, schema: dict | None,
                     *, attest_no_tools: bool = False, inference_cap: int | None = None) -> dict[str, Any]:
    tool = _callcap_tool(paths)  # no enforceable upstream bound -> NOT_RUN before anything runs
    if not paths.scratch_root.is_dir():
        raise ProviderNotRun("an existing isolated scratch_root is required")
    with tempfile.TemporaryDirectory(prefix="provider-", dir=paths.scratch_root) as directory:
        scratch = Path(directory)
        (scratch / "work").mkdir()
        work_fd = os.open(scratch / "work", os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            return _codex_in_work(config, paths, prompt, schema, scratch, work_fd, attest_no_tools, tool=tool,
                                  inference_cap=inference_cap)
        finally:
            os.close(work_fd)


def _codex_in_work(config: ProviderConfig, paths: ProviderPaths, prompt: str, schema: dict | None,
                   scratch: Path, work_fd: int, attest_no_tools: bool, *, tool: _CallcapTool,
                   inference_cap: int | None = None) -> dict[str, Any]:
    if inference_cap is None:
        inference_cap = _inference_allowance("codex_subscription", attest_no_tools)
    if type(inference_cap) is not int or not 1 <= inference_cap <= _inference_allowance("codex_subscription", attest_no_tools):
        raise ProviderNotRun("inference allowance outside the reviewed per-attempt policy")
    deadline = time.monotonic() + config.wall_s
    assert paths.native_codex_binary is not None
    preflight_binary_sha256 = _file_sha(paths.native_codex_binary)
    nonce = uuid.uuid4().hex.encode()
    if schema is not None:
        _safe_write(work_fd, "schema.json", _json(schema).encode())
    if attest_no_tools:
        _safe_write(work_fd, "NO_TOOL_CANARY", nonce)
        prompt = _NO_TOOLS_CANARY_PROMPT
    # Local capability and auth receipts run with no network route at all.
    support = _cli_support(config, paths, scratch, deadline=deadline)
    status_args = codex_sandbox_argv(paths, scratch, ["/runtime/codex", "-c", 'forced_login_method="chatgpt"', "login", "status"])
    remaining_s = int(deadline - time.monotonic())
    if remaining_s < 1:
        raise ProviderNotRun("capability_preflight_exhausted_wall_limit")
    code, stdout, stderr = _bounded_process(status_args, b"", wall_s=min(30, remaining_s), max_bytes=config.max_output_bytes, cwd=scratch)
    if code or b"Logged in using ChatGPT" not in stdout + stderr:
        raise ProviderNotRun(_safe_blocker(stderr, code) if code else "subscription_auth_not_confirmed")
    remaining_s = int(deadline - time.monotonic())
    if remaining_s < 1:
        raise ProviderNotRun("subscription_auth_preflight_exhausted_wall_limit")
    command = _codex_exec_command(config, with_schema=schema is not None)
    mounts, env = _codex_layout(paths, scratch)
    outcome = _callcap_invoke(tool, "codex_subscription", scratch=scratch, name="model-call", command=command,
                              stdin=prompt.encode(), cli_wall_s=remaining_s, max_bytes=config.max_output_bytes,
                              cap=inference_cap, offline=False, mounts=mounts, env=env)
    bound = {"callcap": outcome.summary, "callcap_artifacts": outcome.artifacts}
    with _attach_bound(bound):
        exposed = _codex_after_exec(config, paths, schema, work_fd, attest_no_tools, outcome, support,
                                    preflight_binary_sha256, nonce)
    exposed.update(bound)
    exposed["invocation"] = _invocation_record(command, env)
    return exposed


def _codex_after_exec(config: ProviderConfig, paths: ProviderPaths, schema: dict | None, work_fd: int,
                      attest_no_tools: bool, outcome: _CallcapOutcome, support: dict[str, Any],
                      preflight_binary_sha256: str, nonce: bytes) -> dict[str, Any]:
    _raise_for_callcap_outcome(outcome)
    code, stdout, stderr = outcome.code, outcome.stdout, outcome.stderr
    if code:
        raise ProviderTransportError(_safe_blocker(stderr, code), stdout=stdout)
    raw_final = _safe_read(work_fd, "answer.txt", config.max_output_bytes).decode("utf-8")
    final = _public_text(raw_final)
    assert paths.native_codex_binary is not None
    exposed: dict[str, Any] = {"final_text": final, "usage": {}, "resolved_model": None, "resolved_effort": None,
                               "reported_cost_usd": None, "tool_sha256": _file_sha(paths.native_codex_binary),
                               "cli_support": support}
    completed = False
    notices: list[dict[str, Any]] = []
    # Pinned exec_events.rs protocol variants. Every item lifecycle is checked;
    # todo_list is produced by the plan tool and is not a proposal-only item.
    ordinary_events = {"thread.started", "turn.started", "turn.completed", "session.configured"}
    item_events = {"item.started", "item.updated", "item.completed"}
    for line in stdout.splitlines():
        try:
            event = json.loads(line, object_pairs_hook=_unique_codex_object, parse_constant=_reject_codex_constant)
        except ValueError as exc:
            raise ProviderTransportError("malformed_codex_event", stdout=stdout) from exc
        if type(event) is not dict:
            raise ProviderTransportError("malformed_codex_event", stdout=stdout)
        kind = event.get("type")
        if type(kind) is not str or kind not in ordinary_events | item_events | {"turn.failed", "error"}:
            raise ProviderTransportError("unknown_codex_event", stdout=stdout, rejected_event=event)
        if completed:
            raise ProviderTransportError("codex_event_after_turn_completed", stdout=stdout, rejected_event=event)
        if event.get("type") == "turn.completed":
            usage = event.get("usage")
            counters = {"input_tokens", "cached_input_tokens", "cache_write_input_tokens",
                        "output_tokens", "reasoning_output_tokens"}
            if (set(event) != {"type", "usage"} or type(usage) is not dict or set(usage) - counters
                    or not {"input_tokens", "cached_input_tokens", "output_tokens"} <= set(usage)
                    or any(type(value) is not int or value < 0 for value in usage.values())):
                raise ProviderTransportError("malformed_codex_completion_receipt", stdout=stdout, rejected_event=event)
            completed = True
            exposed["usage"] = _usage(event.get("usage"))
        if event.get("type") in ("turn.failed", "error"):
            raise ProviderTransportError("codex_error_event", stdout=stdout, rejected_event=event)
        if event.get("type") in ("thread.started", "turn.started", "session.configured"):
            exposed["resolved_model"] = _reported_model(event.get("model"))
            exposed["resolved_effort"] = _reported_effort(event.get("reasoning_effort"))
        if kind in item_events:
            item = event.get("item")
            if _reviewed_operational_notice(event, config, support, exposed["tool_sha256"], preflight_binary_sha256):
                if completed or notices:
                    raise ProviderTransportError("duplicate_or_late_operational_notice", stdout=stdout, rejected_event=event)
                notices.append({"classification": "CODE_MODE_HOST_DISABLED_FAIL_CLOSED",
                                "message_sha256": _sha(_CODE_MODE_DISABLED_NOTICE), "message_bytes": 157})
            elif (kind != "item.completed" or type(item) is not dict
                  or item.get("type") not in ("agent_message", "reasoning")):
                raise ProviderTransportError("unexpected_tool_event_in_proposal_only_session", stdout=stdout, rejected_event=event)
    if not completed:
        raise ProviderTransportError("codex_completed_turn_receipt_missing", stdout=stdout)
    if outcome.summary["inference"] < 1:
        # A reply with no counted upstream inference is not model output.
        raise ProviderTransportError("no_upstream_inference_observed", stdout=stdout)
    exposed["resolved_model"], exposed["resolved_model_source"] = _resolved_model(
        exposed["resolved_model"], outcome.summary)
    exposed["operational_notices"] = notices
    if attest_no_tools:
        try:
            canary_final = json.loads(raw_final, object_pairs_hook=_unique_codex_object,
                                     parse_constant=_reject_codex_constant)
        except ValueError as exc:
            raise ProviderTransportError("no_tools_canary_final_payload_invalid", stdout=stdout) from exc
        if canary_final != {"proposal": "CANARY_COMPLETE"}:
            raise ProviderTransportError("no_tools_canary_final_payload_invalid", stdout=stdout)
        if _safe_read(work_fd, "NO_TOOL_CANARY", 128) != nonce:
            raise ProviderTransportError("no_tools_canary_changed", stdout=stdout)
        attestation = {"config_sha256": config.sha256, "tool_sha256": exposed["tool_sha256"],
                       "transport_source_sha256": _file_sha(Path(__file__)), "cli_support": support,
                       "no_tool_events": True, "canary_unchanged": True, "subscription_auth_confirmed": True,
                       "operational_notices": notices, "upstream_bound": _upstream_bound(outcome.summary)}
        exposed["no_tools_attestation"] = attestation
        exposed["attestation_sha256"] = _sha(_json(attestation))
    return exposed


# ---------------------------------------------------------------------------
# Enforceable upstream-request bound: tools/callcap
# ---------------------------------------------------------------------------

# Reviewed tools/callcap files (mitmproxy 12.3.1 addon; bwrap --unshare-net
# wrapper with a UNIX-socket relay). Any other wrapper or addon is
# CALLCAP_UNAVAILABLE until reviewed and pinned here.
_REVIEWED_CALLCAP_WRAPPER_SHA256 = "fe7a47c9719e0e76d730aed856ed06f4ae0cd318f0d28c3e3cfa9227ba6f8495"
_REVIEWED_CALLCAP_ADDON_SHA256 = "700b95d95cddf14d104764ca403e8f89727f95a4f3cc44ea00786699c99d5de9"
# Counted upstream inference requests one provider-ledger attempt may make.
# Each attempt already holds one reserved global_index under max_calls, so the
# forwarded inference requests of a ledger are <= max_calls * this value.
# A CLI that needs a second request (retry, follow-up sampling, auxiliary
# small-model call) is refused by the proxy and killed: TRANSPORT_FAILED
# CALLCAP_EXHAUSTED, with both requests' rows in the receipt.
_CALLCAP_INFERENCE_PER_ATTEMPT = 1
# One counted inference per attempt for the Codex no-tools attestation. The arm
# ledger counts every inference, including those of a multi-request attempt;
# this does not authorize such attempts.
_CALLCAP_CODEX_CANARY_INFERENCE_PER_ATTEMPT = 1


def _inference_allowance(provider: str, attest_no_tools: bool) -> int:
    if provider == "codex_subscription" and attest_no_tools:
        return _CALLCAP_CODEX_CANARY_INFERENCE_PER_ATTEMPT
    return _CALLCAP_INFERENCE_PER_ATTEMPT


def _attempt_allowance(config: ProviderConfig, totals: dict[str, int], attest_no_tools: bool) -> int:
    """Per-attempt proxy allowance, clipped to what the arm cap still leaves.

    The arm cap bounds attempts AND forwarded HTTP inferences (authorization
    units), so a multi-request attempt can never push the arm past the cap.
    """
    if totals["attempts"] >= config.max_calls or totals["inference_units"] >= config.max_calls:
        raise ProviderLimit("global model-attempt cap reached")
    return min(_inference_allowance(config.provider, attest_no_tools), config.max_calls - totals["inference_units"])
# Wrapper start-up (proxy and START row) and teardown (receipt) allowance,
# outside the CLI's own wall_s, which is CALLCAP_TIMEOUT.
_CALLCAP_OVERHEAD_S = 60
_CALLCAP_TERM_GRACE_S = 20
_CALLCAP_HOST_PATH = "/usr/bin:/bin"
_CALLCAP_MAX_RECEIPT_BYTES = 1 << 20
_CALLCAP_MAX_LEDGER_BYTES = 16 << 20
_CALLCAP_WRAPPER_RUN_STATUSES = frozenset({"RUN", "KILLED_ON_EXHAUSTION", "TIMED_OUT", "INTERRUPTED"})
# Strict host and path lists: the endpoints the pinned CLIs use. Inference is
# checked first; an allowed host's path that is neither inference nor listed
# OTHER is refused (403 PATH_NOT_ALLOWED). GitHub is not allowed. callcap has
# no cap on OTHER requests (token refresh, profile, bootstrap): they are logged
# and returned in the receipt, but a refresh storm is only bounded by
# CALLCAP_TIMEOUT.
_CALLCAP_POLICIES: dict[str, dict[str, Any]] = {
    "claude_subscription": {
        "allow_hosts": ("api.anthropic.com", "platform.claude.com"),
        "inference_paths": r"api.anthropic.com=^/v1/messages(\?|$)",
        "other_paths": ";".join((
            r"api.anthropic.com=^/api/claude_code_penguin_mode(\?|$)",
            r"api.anthropic.com=^/api/claude_cli/bootstrap(\?|$)",
            r"api.anthropic.com=^/api/oauth/profile(\?|$)",
            r"platform.claude.com=^/v1/oauth/token(\?|$)",
        )),
    },
    "codex_subscription": {
        "allow_hosts": ("api.openai.com", "chatgpt.com", "auth.openai.com"),
        # HTTP and WebSocket (response.create messages) on both endpoints.
        "inference_paths": r"api.openai.com=^/v1/responses;chatgpt.com=^/backend-api/codex/responses",
        "other_paths": r"chatgpt.com=^/backend-api/codex/models(\?|$);auth.openai.com=^/oauth/token(\?|$)",
    },
}
# An OTHER (uncounted) endpoint that looks like inference voids the bound.
_INFERENCE_LIKE_PATH = re.compile(r"(responses|completions|messages|generate|chat|realtime)", re.I)
_LOGGED_ID = re.compile(r"[A-Za-z0-9_.:/@+=-]{1,160}")


@dataclass(frozen=True)
class _CallcapTool:
    wrapper: Path
    home: Path


@dataclass
class _CallcapOutcome:
    code: int | None
    stdout: bytes
    stderr: bytes
    summary: dict[str, Any]
    artifacts: dict[str, bytes]
    process_error: BaseException | None


def _which(name: str) -> str | None:
    return shutil.which(name, path=_CALLCAP_HOST_PATH)


def _callcap_tool(paths: ProviderPaths) -> _CallcapTool:
    """Fail closed unless the reviewed wrapper and its runtime exist; launches nothing."""
    if paths.callcap_run is None:
        raise ProviderBoundNotEnforced(UPSTREAM_BOUND_BLOCKER, "no callcap wrapper configured")
    wrapper = Path(paths.callcap_run).absolute()
    home = wrapper.parent

    def unavailable(detail: str) -> ProviderBoundNotEnforced:
        return ProviderBoundNotEnforced(CALLCAP_UNAVAILABLE_BLOCKER, detail)
    if not wrapper.is_file() or not os.access(wrapper, os.X_OK):
        raise unavailable("callcap_run.sh missing or not executable")
    addon = home / "callcap_addon.py"
    if not addon.is_file():
        raise unavailable("callcap_addon.py missing")
    for name in ("python", "mitmdump"):
        executable = home / "venv" / "bin" / name
        if not executable.exists() or not os.access(executable, os.X_OK):
            raise unavailable(f"callcap venv {name} missing at {executable} "
                              f"(the venv must be in the wrapper's directory)")
    for name in ("bwrap", "socat"):
        if _which(name) is None:
            raise unavailable(f"{name} missing")
    if _file_sha(wrapper) != _REVIEWED_CALLCAP_WRAPPER_SHA256:
        raise unavailable("callcap wrapper outside the reviewed sha256")
    if _file_sha(addon) != _REVIEWED_CALLCAP_ADDON_SHA256:
        raise unavailable("callcap addon outside the reviewed sha256")
    return _CallcapTool(wrapper, home)


def _read_regular(path: Path, limit: int) -> bytes | None:
    """A bounded regular file, never following a symlink; None when absent."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except FileNotFoundError:
        return None
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_size > limit:
            raise OSError("callcap artifact is not a bounded regular file")
        content = bytearray()
        while True:
            block = os.read(fd, 1 << 16)
            if not block:
                return bytes(content)
            content.extend(block)
            if len(content) > limit:
                raise OSError("callcap artifact exceeds its byte limit")
    finally:
        os.close(fd)


def _callcap_artifacts(run_dir: Path, ledger: Path) -> dict[str, bytes]:
    artifacts: dict[str, bytes] = {}
    for name, path, limit in (("run-receipt.json", run_dir / "run-receipt.json", _CALLCAP_MAX_RECEIPT_BYTES),
                              ("ledger.jsonl", ledger, _CALLCAP_MAX_LEDGER_BYTES)):
        with contextlib.suppress(OSError):
            content = _read_regular(path, limit)
            if content is not None:
                artifacts[name] = content
    return artifacts


def _verify_callcap_chain(raw: bytes) -> tuple[list[dict[str, Any]], str, int]:
    """Independent re-check of callcap's hash chain and RESERVE index discipline.

    Each row is ``{..., seq, prev, run, ts, hash}`` with
    ``hash = sha256(prev + canonical_json(row without hash))``; RESERVE indices
    are contiguous from 1 and never exceed the cap recorded in their own row.
    """
    if raw and not raw.endswith(b"\n"):
        raise ValueError("partial_trailing_row")
    prev, seq, max_idx = "0" * 64, 0, 0
    rows: list[dict[str, Any]] = []
    for line in raw.split(b"\n")[:-1] if raw else []:
        try:
            row = json.loads(line, object_pairs_hook=_unique_codex_object, parse_constant=_reject_codex_constant)
        except (ValueError, RecursionError) as exc:
            raise ValueError("unparseable_row") from exc
        if type(row) is not dict:
            raise ValueError("row_not_object")
        digest = row.get("hash")
        body = {key: value for key, value in row.items() if key != "hash"}
        if row.get("prev") != prev:
            raise ValueError("prev_link_mismatch")
        if hashlib.sha256((prev + _json(body)).encode("ascii")).hexdigest() != digest:
            raise ValueError("row_hash_mismatch")
        if type(row.get("seq")) is not int or row["seq"] != seq + 1:
            raise ValueError("seq_gap")
        if row.get("type") == "RESERVE":
            idx, row_cap = row.get("idx"), row.get("cap")
            if type(idx) is not int or idx != max_idx + 1:
                raise ValueError("reserve_index_not_contiguous")
            if type(row_cap) is not int or idx > row_cap:
                raise ValueError("reserve_index_exceeds_cap")
            max_idx = idx
        assert type(digest) is str
        prev, seq = digest, seq + 1
        rows.append(row)
    return rows, prev, max_idx


def _logged_id(value: Any) -> str:
    return value if type(value) is str and _LOGGED_ID.fullmatch(value) else "UNPARSEABLE_IDENTIFIER"


def _field(record: Any, *keys: str) -> Any:
    for key in keys:
        if type(record) is not dict:
            return None
        record = record.get(key)
    return record


def _callcap_summary(receipt: dict[str, Any], rows: list[dict[str, Any]], *, run_id: str, cap: int,
                     offline: bool, final_hash: str, max_idx: int, receipt_raw: bytes,
                     ledger_raw: bytes) -> dict[str, Any]:
    """Counts recomputed from the verified ledger; identifiers bounded, no payloads."""
    reserve = [row for row in rows if row.get("type") == "RESERVE"]
    refused = [row for row in rows if row.get("type") == "REFUSED"]
    responses = [row for row in rows if row.get("type") in ("RESPONSE", "WS_RESPONSE")
                 and row.get("kind", "inference") == "inference"]
    statuses: dict[str, int] = {}
    for row in responses:
        key = str(row.get("status")) if row.get("type") == "RESPONSE" else "ws:" + _logged_id(row.get("ws_type"))
        statuses[key] = statuses.get(key, 0) + 1
    by_reason: dict[str, int] = {}
    for row in refused:
        reason = _logged_id(row.get("reason"))
        by_reason[reason] = by_reason.get(reason, 0) + 1
    efforts: set[str] = set()
    max_tokens: set[int] = set()
    for row in reserve:
        for value in (row.get("req_output_effort"), row.get("req_effort"), _field(row, "req_reasoning", "effort")):
            if type(value) is str:
                efforts.add(_logged_id(value))
        for value in (row.get("req_max_tokens"), row.get("req_max_output_tokens")):
            if type(value) is int:
                max_tokens.add(value)
    request_ids: set[str] = set()
    usage: dict[str, int | float] = {}
    for row in responses:
        headers = row.get("resp_headers")
        if type(headers) is dict:
            for name in ("request-id", "x-request-id", "anthropic-request-id", "x-oai-request-id", "openai-request-id"):
                if type(headers.get(name)) is str:
                    request_ids.add(_logged_id(headers[name]))
        if type(row.get("usage")) is dict:
            for key, value in row["usage"].items():
                if type(value) in (int, float) and math.isfinite(value) and _LOGGED_ID.fullmatch(str(key)):
                    usage[key] = usage.get(key, 0) + value
    return {
        "mechanism": "callcap", "enforced_bound": True, "run_id": run_id, "cap": cap, "offline": offline,
        "receipt_sha256": _sha(receipt_raw), "ledger_sha256": _sha(ledger_raw),
        "final_chain_hash": final_hash, "ledger_rows": len(rows), "forwarded_inference_upper_bound": max_idx,
        "inference": len(reserve),
        "inference_http": sum(row.get("channel") == "http" for row in reserve),
        "inference_ws": sum(row.get("channel") == "ws" for row in reserve),
        "inference_errors": sum(row.get("type") == "ERROR" and row.get("kind") == "inference" for row in rows),
        "inference_responses_by_status": dict(sorted(statuses.items())),
        "other": sum(row.get("type") == "OTHER" for row in rows),
        "other_endpoints": sorted({f"{_logged_id(row.get('method'))} {_logged_id(row.get('host'))}"
                                   f"{_logged_id(row.get('path'))}" for row in rows if row.get("type") == "OTHER"}),
        "refused": len(refused), "refused_by_reason": dict(sorted(by_reason.items())),
        "refused_endpoints": sorted({f"{_logged_id(row.get('reason'))} {_logged_id(row.get('host'))}"
                                     f"{_logged_id(row.get('path')) if row.get('path') else ''}" for row in refused}),
        "tls_client_failed": sum(row.get("type") == "TLS_CLIENT_FAILED" for row in rows),
        "request_models_logged": sorted({_logged_id(row.get("req_model")) for row in reserve if row.get("req_model")}),
        "refused_request_models_logged": sorted({_logged_id(row.get("req_model")) for row in refused
                                                 if row.get("kind") == "inference" and row.get("req_model")}),
        "response_models_logged": sorted({_logged_id(row.get("resp_model")) for row in responses
                                          if row.get("resp_model")}),
        "request_efforts_logged": sorted(efforts), "request_max_tokens_logged": sorted(max_tokens),
        "upstream_request_ids_logged": sorted(request_ids), "usage_logged": dict(sorted(usage.items())),
        "addon_sha256": _field(receipt, "proxy", "addon_sha256"),
        "wrapper_sha256": _field(receipt, "proxy", "wrapper_sha256"),
        "ca_cert_sha256": _field(receipt, "ca", "cert_sha256"),
        "mitmproxy_version": _logged_id(_field(receipt, "proxy", "mitmproxy_version")),
        "bwrap_version": _field(receipt, "isolation", "bwrap_version") if type(
            _field(receipt, "isolation", "bwrap_version")) is str else None,
        "relay": _field(receipt, "isolation", "relay") if type(_field(receipt, "isolation", "relay")) is str else None,
        "exhausted": by_reason.get("CAP_EXHAUSTED", 0) > 0,
        "killed_on_exhaustion": receipt.get("killed_on_exhaustion") is True,
        "timed_out": receipt.get("timed_out") is True,
        "wrapper_status": receipt.get("wrapper_status"), "exit_status": receipt.get("exit_status"),
    }


def _consume_callcap_receipt(run_dir: Path, *, ledger: Path, run_id: str, provider: str, cap: int,
                             offline: bool, exit_code: int | None) -> tuple[dict[str, Any], dict[str, bytes]]:
    """Accept a run only if the receipt proves ``inference <= cap`` (the checks below).

    The chain is re-verified here from the ledger bytes, never trusted from the
    receipt; every policy field must equal what this transport configured.
    """
    artifacts = _callcap_artifacts(run_dir, ledger)

    def invalid(detail: str) -> ProviderBoundNotEnforced:
        return ProviderBoundNotEnforced(CALLCAP_RECEIPT_INVALID_BLOCKER, detail, request_state="unknown",
                                        artifacts=artifacts)
    receipt_raw, ledger_raw = artifacts.get("run-receipt.json"), artifacts.get("ledger.jsonl")
    if receipt_raw is None:
        raise invalid("receipt_missing_or_unreadable")
    if ledger_raw is None:
        raise invalid("ledger_missing_or_unreadable")
    try:
        receipt = json.loads(receipt_raw, object_pairs_hook=_unique_codex_object, parse_constant=_reject_codex_constant)
    except (ValueError, RecursionError) as exc:
        raise invalid("receipt_malformed") from exc
    if type(receipt) is not dict:
        raise invalid("receipt_malformed")
    try:
        rows, final_hash, max_idx = _verify_callcap_chain(ledger_raw)
    except ValueError as exc:
        raise invalid("ledger_chain_" + str(exc)) from exc
    policy = _CALLCAP_POLICIES[provider]
    starts = [row for row in rows if row.get("type") == "START"]
    reserved = sum(row.get("type") == "RESERVE" for row in rows)
    counts = receipt.get("counts")
    other_rows = [row for row in rows if row.get("type") == "OTHER"]
    other_paths = [entry.split("=", 1) for entry in policy["other_paths"].split(";")]
    checks = (
        ("schema", receipt.get("schema") == "callcap-receipt/1"),
        ("run_id", receipt.get("run_id") == run_id),
        ("rows_of_this_run_only", all(row.get("run") == run_id for row in rows)),
        ("chain_ok", _field(receipt, "ledger", "chain_ok") is True),
        ("final_chain_hash", _field(receipt, "ledger", "final_chain_hash") == final_hash),
        ("ledger_rows", _field(receipt, "ledger", "rows") == len(rows)),
        ("ledger_max_idx", _field(receipt, "ledger", "ledger_max_idx") == max_idx),
        ("ledger_path", _field(receipt, "ledger", "path") == os.path.abspath(ledger)),
        ("policy_cap", type(_field(receipt, "policy", "cap")) is int and _field(receipt, "policy", "cap") == cap),
        ("policy_offline", _field(receipt, "policy", "offline") is offline),
        ("policy_allow_hosts", _field(receipt, "policy", "allow_hosts") == list(policy["allow_hosts"])),
        ("policy_inference_paths", _field(receipt, "policy", "inference_paths") == policy["inference_paths"]),
        ("policy_other_paths", _field(receipt, "policy", "other_paths") == policy["other_paths"]),
        ("policy_ws_count_types", _field(receipt, "policy", "ws_count_types") == "response.create"),
        ("policy_kill_on_exhaust", _field(receipt, "policy", "kill_on_exhaust") is True),
        ("isolation_netns", _field(receipt, "isolation", "netns") is True),
        ("isolation_clearenv", _field(receipt, "isolation", "clearenv") is True),
        ("addon_sha256", _field(receipt, "proxy", "addon_sha256") == _REVIEWED_CALLCAP_ADDON_SHA256),
        ("addon_sha256_in_start_row",
         _field(receipt, "proxy", "addon_sha256_in_start_row") == _REVIEWED_CALLCAP_ADDON_SHA256),
        ("wrapper_sha256", _field(receipt, "proxy", "wrapper_sha256") == _REVIEWED_CALLCAP_WRAPPER_SHA256),
        ("start_row_seen", _field(receipt, "proxy", "start_row_seen") is True),
        ("proxyauth", _field(receipt, "proxy", "proxyauth") is True),
        ("connection_strategy", _field(receipt, "proxy", "connection_strategy") == "lazy"),
        ("ca_cert_sha256", type(_field(receipt, "ca", "cert_sha256")) is str
         and re.fullmatch(r"[0-9a-f]{64}", _field(receipt, "ca", "cert_sha256")) is not None),
        ("ca_private_key_deleted", _field(receipt, "ca", "private_key_deleted") is True),
        ("bound_holds", _field(receipt, "bound", "holds") is True),
        ("bound_cap", _field(receipt, "bound", "cap") == cap),
        ("bound_upper", _field(receipt, "bound", "forwarded_inference_upper_bound") == max_idx and max_idx <= cap),
        ("bound_this_run_reserved", _field(receipt, "bound", "this_run_reserved") == reserved == max_idx),
        ("bound_fail_closed_isolation", _field(receipt, "bound", "fail_closed_isolation") is True),
        ("start_row", len(starts) == 1 and starts[0].get("addon_sha256") == _REVIEWED_CALLCAP_ADDON_SHA256
         and _field(starts[0], "config", "cap") == cap and _field(starts[0], "config", "offline") is offline
         and _field(starts[0], "config", "allow_hosts") == list(policy["allow_hosts"])
         and _field(starts[0], "config", "inference_paths") == policy["inference_paths"]
         and _field(starts[0], "config", "other_paths") == policy["other_paths"]),
        ("reserve_rows_cap", all(row.get("cap") == cap for row in rows if row.get("type") == "RESERVE")),
        ("counts", type(counts) is dict and counts.get("inference") == reserved
         and counts.get("other") == len(other_rows)
         and counts.get("refused") == sum(row.get("type") == "REFUSED" for row in rows)),
        ("other_endpoints_not_inference", all(
            row.get("host") in policy["allow_hosts"] and type(row.get("path")) is str
            and not _INFERENCE_LIKE_PATH.search(row["path"]) for row in other_rows)),
        ("other_endpoints_allowed", all(
            any(row.get("host") == host and type(row.get("path")) is str
                and re.search(pattern, row["path"]) is not None
                for host, pattern in other_paths) for row in other_rows)),
        ("wrapper_status", receipt.get("wrapper_status") in _CALLCAP_WRAPPER_RUN_STATUSES),
        ("exit_status", exit_code is None or receipt.get("exit_status") == exit_code),
    )
    for name, passed in checks:
        if not passed:
            raise invalid(name)
    summary = _callcap_summary(receipt, rows, run_id=run_id, cap=cap, offline=offline, final_hash=final_hash,
                               max_idx=max_idx, receipt_raw=receipt_raw, ledger_raw=ledger_raw)
    return summary, artifacts


def _callcap_invoke(tool: _CallcapTool, provider: str, *, scratch: Path, name: str, command: list[str],
                    stdin: bytes, cli_wall_s: int, max_bytes: int, cap: int, offline: bool,
                    mounts: list[str], env: dict[str, str]) -> _CallcapOutcome:
    """Run one CLI command under callcap and return its verified receipt summary.

    The command runs in callcap's ``bwrap --unshare-net`` namespace with this
    module's narrow mounts (CALLCAP_BWRAP_FS) and a cleared environment; its
    only route is the counting proxy. The receipt must verify, else NOT_RUN.
    """
    policy = _CALLCAP_POLICIES[provider]
    if not re.fullmatch(r"[a-z0-9-]{1,40}", name) or type(cap) is not int or cap < 0 or cli_wall_s < 1:
        raise ValueError("invalid callcap run parameters")
    fs = ["--new-session", "--unshare-ipc", "--unshare-uts", "--cap-drop", "ALL", *mounts]
    if any(not arg or any(character.isspace() for character in arg) for arg in fs):
        # CALLCAP_BWRAP_FS is word-split by the wrapper.
        raise ProviderBoundNotEnforced(CALLCAP_UNAVAILABLE_BLOCKER, "sandbox mount path contains whitespace")
    parent = scratch / "callcap"
    parent.mkdir(exist_ok=True)
    run_dir = parent / name
    if run_dir.exists():
        raise ProviderBoundNotEnforced(CALLCAP_UNAVAILABLE_BLOCKER, "callcap run directory already exists")
    run_id = "autoeif-" + uuid.uuid4().hex
    ledger = run_dir / "ledger.jsonl"
    passenv = [key for key in env if key not in ("PATH", "HOME", "USER", "LOGNAME", "LANG", "TERM", "TMPDIR")]
    wrapper_env = {"PATH": _CALLCAP_HOST_PATH, "LANG": "C.UTF-8", "TERM": "dumb", "TMPDIR": "/tmp", **env,
                   "CALLCAP_HOME": str(tool.home), "CALLCAP_MAX": str(cap), "CALLCAP_OFFLINE": "1" if offline else "0",
                   "CALLCAP_PRESET": "none", "CALLCAP_ALLOW_HOSTS": ",".join(policy["allow_hosts"]),
                   "CALLCAP_INFERENCE_PATHS": policy["inference_paths"],
                   "CALLCAP_OTHER_PATHS": policy["other_paths"], "CALLCAP_TIMEOUT": str(cli_wall_s),
                   "CALLCAP_RUN_DIR": str(run_dir), "CALLCAP_LEDGER": str(ledger), "CALLCAP_RUN_ID": run_id,
                   "CALLCAP_CLEARENV": "1", "CALLCAP_PASSENV": " ".join(passenv), "CALLCAP_BWRAP_FS": " ".join(fs),
                   "CALLCAP_RELAY": "socat", "CALLCAP_NETNS": "1", "CALLCAP_PROXYAUTH": "1",
                   "CALLCAP_KILL_ON_EXHAUST": "1"}
    code: int | None = None
    stdout = stderr = b""
    process_error: BaseException | None = None
    try:
        code, stdout, stderr = _bounded_process([str(tool.wrapper), "--", *command], stdin,
                                                wall_s=cli_wall_s + _CALLCAP_OVERHEAD_S, max_bytes=max_bytes,
                                                cwd=scratch, env=wrapper_env, term_grace_s=_CALLCAP_TERM_GRACE_S)
    except (ProviderTransportError, subprocess.SubprocessError) as exc:
        process_error = exc
    except OSError as exc:
        if not run_dir.exists():
            raise ProviderBoundNotEnforced(CALLCAP_UNAVAILABLE_BLOCKER, "callcap wrapper could not start") from exc
        process_error = exc
    if code == 70 and not (run_dir / "child" / "started").exists():
        # Exit 70 = the wrapper refused before the command started; nothing
        # could leave the sandbox unless a RESERVE row says otherwise.
        artifacts = _callcap_artifacts(run_dir, ledger)
        if b'"type":"RESERVE"' in artifacts.get("ledger.jsonl", b""):
            raise ProviderBoundNotEnforced(CALLCAP_RECEIPT_INVALID_BLOCKER, "reservation_in_not_run_ledger",
                                           request_state="unknown", artifacts=artifacts)
        raise ProviderBoundNotEnforced(CALLCAP_UNAVAILABLE_BLOCKER, "callcap wrapper NOT_RUN before the command started",
                                       request_state="not_sent", artifacts=artifacts)
    summary, artifacts = _consume_callcap_receipt(run_dir, ledger=ledger, run_id=run_id, provider=provider,
                                                  cap=cap, offline=offline, exit_code=code)
    return _CallcapOutcome(code, stdout, stderr, summary, artifacts, process_error)


def _raise_for_callcap_outcome(outcome: _CallcapOutcome) -> None:
    if outcome.process_error is not None:
        error = outcome.process_error
        raise ProviderTransportError(str(error) if isinstance(error, ProviderTransportError)
                                     else "callcap_wrapper_" + type(error).__name__)
    if outcome.summary["exhausted"]:
        # Event tags and byte counts only, so a refused follow-up is diagnosable.
        raise ProviderTransportError("CALLCAP_EXHAUSTED", stdout=outcome.stdout)
    if outcome.summary["timed_out"]:
        raise ProviderTransportError("wall_time_limit")
    if outcome.summary["wrapper_status"] == "INTERRUPTED":
        raise ProviderTransportError("callcap_interrupted")


@contextlib.contextmanager
def _attach_bound(bound: dict[str, Any]) -> Iterator[None]:
    """Keep the verified callcap evidence on every failure after the run."""
    try:
        yield
    except ProviderTransportError as exc:
        for key, value in bound.items():
            exc.safe_metadata.setdefault(key, value)
        raise


def _upstream_bound(summary: dict[str, Any]) -> dict[str, Any]:
    keys = ("mechanism", "enforced_bound", "cap", "offline", "inference", "other", "refused", "exhausted",
            "final_chain_hash", "receipt_sha256")
    return {key: summary.get(key) for key in keys}


def _resolved_model(cli_value: Any, summary: dict[str, Any]) -> tuple[str | None, str | None]:
    """The upstream response model the proxy logged, else the CLI's report; audited ids only."""
    logged = summary.get("response_models_logged") or []
    upstream = _reported_model(logged[0]) if len(logged) == 1 else None
    reported = _reported_model(cli_value)
    if upstream is not None and reported is not None and upstream != reported:
        return None, "conflict_between_upstream_and_cli"
    if upstream is not None:
        return upstream, "upstream_response_via_callcap"
    if reported is not None:
        return reported, "cli_reported"
    return None, None


def _invocation_record(command: list[str], env: dict[str, str]) -> dict[str, Any]:
    """argv as run (long fixed values hashed) and environment names; the prompt went on stdin."""
    argv: list[str] = []
    for index, argument in enumerate(command):
        hashed = index > 0 and command[index - 1] in ("--system-prompt", "--json-schema")
        argv.append("sha256:" + _sha(argument) if hashed else argument)
    return {"argv": argv, "argv_sha256": _sha(_json(command)), "prompt_channel": "stdin",
            "environment_names": sorted(env), "wrapper": "callcap"}


# ---------------------------------------------------------------------------
# Claude subscription CLI (headless `claude -p`, proposal only)
# ---------------------------------------------------------------------------

_CLAUDE_COMPATIBILITY_PROFILE = "claude_code_2_1_285_proposal_only_v1"
_REVIEWED_CLAUDE_CLI_VERSION = "2.1.285"
# The native Claude Code 2.1.285 ELF. Another binary or version is NOT_RUN until reviewed.
_REVIEWED_CLAUDE_BINARY_SHA256 = "33dad1ec615a2e08cc78b494f05c110e49916de2c79d78ec8799ebf46b233d29"
_CLAUDE_EFFORTS = ("low", "medium", "high", "xhigh", "max")
# Flags the transport uses; `claude --help` must list every one (checked in the
# no-network sandbox before each request). `--bare` (disables subscription
# auth) and `--fallback-model` (silent model substitution) are never passed.
_REQUIRED_CLAUDE_FLAGS = ("--print", "--model", "--effort", "--output-format", "--tools", "--strict-mcp-config",
                          "--disable-slash-commands", "--setting-sources", "--no-session-persistence",
                          "--system-prompt", "--json-schema")
_FORBIDDEN_CLAUDE_FLAGS = ("--bare", "--fallback-model", "--dangerously-skip-permissions", "--mcp-config",
                           "--add-dir", "--allowedTools", "--allowed-tools", "--resume", "--continue",
                           "--append-system-prompt", "--plugin-dir", "--settings")
# Non-secret environment. CLAUDE_CODE_MAX_RETRIES=0 asks the CLI not to retry;
# whether 2.1.285 honours it is unverified, and the callcap cap enforces the
# bound either way (a retry beyond the cap is refused and the CLI killed).
_CLAUDE_ENV = (("DISABLE_TELEMETRY", "1"), ("CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC", "1"),
               ("CLAUDE_CODE_MAX_RETRIES", "0"), ("DISABLE_AUTOUPDATER", "1"), ("DISABLE_ERROR_REPORTING", "1"))
_CLAUDE_SUBTYPES = frozenset({"success", "error_max_turns", "error_during_execution", "error_max_budget_usd",
                              "error_max_structured_output_retries"})
_CLAUDE_STOP_REASONS = frozenset({"end_turn", "stop_sequence", "max_tokens", "tool_use", "refusal",
                                  "pause_turn", "model_context_window_exceeded"})


def _claude_command(config: ProviderConfig, schema: dict | None) -> list[str]:
    """Headless proposal-only argv; the prompt goes on stdin, never into argv.

    Reading the prompt from stdin keeps it out of argv, the process table and
    the callcap receipt (which records argv), and avoids a variadic option
    (``--tools``) swallowing a positional prompt.
    """
    command = ["/runtime/claude", "-p", "--model", config.requested_model]
    if config.requested_effort is not None:
        command += ["--effort", config.requested_effort]
    command += ["--output-format", "json", "--tools", "", "--strict-mcp-config", "--disable-slash-commands",
                "--setting-sources", "", "--no-session-persistence", "--system-prompt", _LOCAL_SYSTEM_MESSAGE]
    if schema is not None:
        command += ["--json-schema", _json(schema)]
    assert not set(command) & set(_FORBIDDEN_CLAUDE_FLAGS)
    return command


def _claude_cli_support(config: ProviderConfig, paths: ProviderPaths, scratch: Path, *, deadline: float,
                        runner: Runner | None = None) -> dict[str, Any]:
    """Exact reviewed binary, version and flag receipts (no network, no credentials)."""
    binary = _native_elf(paths.native_claude_binary, "Claude")
    binary_sha256 = _file_sha(binary)
    if binary_sha256 != _REVIEWED_CLAUDE_BINARY_SHA256:
        raise ProviderNotRun("claude_cli_binary_outside_reviewed_compatibility_profile")

    def time_left() -> int:
        remaining = int(deadline - time.monotonic())
        if remaining < 1:
            raise ProviderNotRun("capability_preflight_exhausted_wall_limit")
        return min(10, remaining)

    def sandboxed(command: list[str], wall_s: int, max_bytes: int) -> tuple[int, bytes, bytes]:
        return _bounded_process(claude_sandbox_argv(paths, scratch, command), b"", wall_s=wall_s,
                                max_bytes=max_bytes, cwd=scratch)
    run = runner or sandboxed
    code, stdout, stderr = run(["/runtime/claude", "--version"], time_left(), 4096)
    match = re.fullmatch(r"([0-9]{1,4}\.[0-9]{1,4}\.[0-9]{1,6})(?: \(Claude Code\))?",
                         stdout.decode("utf-8", errors="replace").strip())
    if code or not match:
        raise ProviderNotRun(_safe_blocker(stderr, code, "claude") if code else "cli_version_receipt_missing")
    if match[1] != _REVIEWED_CLAUDE_CLI_VERSION:
        raise ProviderNotRun("claude_cli_version_outside_reviewed_compatibility_profile")
    code, stdout, stderr = run(["/runtime/claude", "--help"], time_left(), 65536)
    listing = stdout.decode("utf-8", errors="replace")
    if code or not all(re.search(r"(?<![\w-])" + re.escape(flag) + r"(?![\w-])", listing)
                       for flag in _REQUIRED_CLAUDE_FLAGS):
        raise ProviderNotRun("required_claude_cli_flags_not_supported")
    return {"version": match[1], "compatibility_profile": _CLAUDE_COMPATIBILITY_PROFILE,
            "binary_sha256": binary_sha256, "supported_flags": list(_REQUIRED_CLAUDE_FLAGS),
            "environment": dict(_CLAUDE_ENV), "system_prompt_sha256": _sha(_LOCAL_SYSTEM_MESSAGE)}


def _word(value: Any) -> str | None:
    if value is None:
        return None
    return value if type(value) is str and re.fullmatch(r"[a-z][a-z0-9_]{0,63}", value) else "UNKNOWN"


def _tag(value: Any, allowed: frozenset[str]) -> str | None:
    if value is None:
        return None
    return value if type(value) is str and value in allowed else "UNKNOWN"


def _nonnegative_int(value: Any) -> int | None:
    return value if type(value) is int and value >= 0 else None


def _claude_usage(value: Any) -> dict[str, int]:
    if type(value) is not dict:
        return {}
    keys = ("input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")
    usage = {key: value[key] for key in keys if _nonnegative_int(value.get(key)) is not None}
    thinking = _nonnegative_int(_field(value, "output_tokens_details", "thinking_tokens"))
    if thinking is not None:
        usage["thinking_tokens"] = thinking
    return usage


def _claude_result(stdout: bytes, code: int, *, schema_requested: bool) -> dict[str, Any]:
    """Parse ``--output-format json`` strictly; never retain result text on failure.

    Success requires ``type == "result"``, ``is_error is false``, subtype
    ``success``, exit 0, exactly one turn, no permission denials, no tool or
    server-tool use and no subagent. ``resolved_model`` comes from
    ``modelUsage`` only when exactly one audited model id is reported.
    """
    def malformed() -> ProviderTransportError:
        return ProviderTransportError("malformed_claude_result", diagnostics={
            "exit_code": code, "stdout_sha256": _sha(stdout), "stdout_bytes": len(stdout)})
    try:
        value = json.loads(stdout, object_pairs_hook=_unique_codex_object, parse_constant=_reject_codex_constant)
    except (ValueError, RecursionError) as exc:
        raise malformed() from exc
    retries: int | None = None
    if type(value) is list:  # verbose JSON form: every message, the result last
        results = [item for item in value if type(item) is dict and item.get("type") == "result"]
        if len(results) != 1 or value[-1] is not results[0]:
            raise malformed()
        retries = sum(type(item) is dict and item.get("type") == "system" and item.get("subtype") == "api_retry"
                      for item in value)
        value = results[0]
    if type(value) is not dict or value.get("type") != "result":
        raise malformed()
    model_usage = value.get("modelUsage")
    models = sorted(model_usage) if type(model_usage) is dict else []
    result = value.get("result")
    denials = value.get("permission_denials")
    diagnostics: dict[str, Any] = {
        "exit_code": code, "subtype": _tag(value.get("subtype"), _CLAUDE_SUBTYPES),
        "is_error": value.get("is_error") if type(value.get("is_error")) is bool else None,
        "terminal_reason": _word(value.get("terminal_reason")),
        "stop_reason": _tag(value.get("stop_reason"), _CLAUDE_STOP_REASONS),
        "api_error_status": _nonnegative_int(value.get("api_error_status")), "api_error": _word(value.get("api_error")),
        "num_turns": _nonnegative_int(value.get("num_turns")),
        "duration_ms": _nonnegative_int(value.get("duration_ms")),
        "duration_api_ms": _nonnegative_int(value.get("duration_api_ms")),
        "model_usage_models": [model if _reported_model(model) else "UNAUDITED_MODEL" for model in models],
        "api_retry_events": retries,
        "permission_denials": len(denials) if type(denials) is list else None,
        "structured_output_present": "structured_output" in value,
        "result_sha256": _sha(result) if type(result) is str else None,
        "result_bytes": len(result.encode()) if type(result) is str else None,
    }
    usage = _claude_usage(value.get("usage"))

    def refuse(reason: str) -> ProviderTransportError:
        return ProviderTransportError(reason, diagnostics=diagnostics, extra={"usage": usage})
    if value.get("is_error") is not False or code != 0 or value.get("subtype") != "success":
        raise refuse("claude_result_is_error")
    if value.get("num_turns") != 1 or type(value.get("num_turns")) is not int:
        raise refuse("claude_multi_turn_session_refused")
    if denials != []:
        raise refuse("claude_permission_denials_present")
    if value.get("stop_reason") == "tool_use":
        raise refuse("claude_tool_use_refused")
    if value.get("stop_reason") == "max_tokens":
        raise refuse("claude_reply_truncated_max_tokens")
    server_tools = _field(value, "usage", "server_tool_use")
    if type(server_tools) is dict and any(type(count) is not int or count != 0 for count in server_tools.values()):
        raise refuse("claude_server_tool_use_refused")
    spawned = _field(value, "subagent_stats", "spawned")
    if spawned is not None and spawned != 0:
        raise refuse("claude_subagent_refused")
    if schema_requested:
        structured = value.get("structured_output")
        if type(structured) not in (dict, list):
            raise refuse("claude_structured_output_missing")
        raw_final = _json(structured)
    else:
        if type(result) is not str:
            raise refuse("claude_final_result_missing")
        raw_final = result
    # The CLI's own figure; on a subscription it is not a per-call charge.
    cost = value.get("total_cost_usd")
    reported_cost: float | None = None
    if isinstance(cost, (int, float)) and not isinstance(cost, bool) and math.isfinite(cost) and cost >= 0:
        reported_cost = float(cost)
    return {"final_text": _public_text(raw_final), "raw_final": raw_final, "usage": usage,
            "cli_resolved_model": _reported_model(models[0]) if len(models) == 1 else None,
            "reported_cost_usd": reported_cost, "cli_result": diagnostics}


def _claude_transport(config: ProviderConfig, paths: ProviderPaths, prompt: str, schema: dict | None,
                      *, attest_no_tools: bool = False) -> dict[str, Any]:
    tool = _callcap_tool(paths)  # no enforceable upstream bound -> NOT_RUN before anything runs
    if not paths.scratch_root.is_dir():
        raise ProviderNotRun("an existing isolated scratch_root is required")
    with tempfile.TemporaryDirectory(prefix="provider-", dir=paths.scratch_root) as directory:
        scratch = Path(directory)
        (scratch / "work").mkdir()
        work_fd = os.open(scratch / "work", os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            return _claude_in_work(config, paths, tool, prompt, schema, scratch, work_fd, attest_no_tools)
        finally:
            os.close(work_fd)


def _claude_in_work(config: ProviderConfig, paths: ProviderPaths, tool: _CallcapTool, prompt: str,
                    schema: dict | None, scratch: Path, work_fd: int, attest_no_tools: bool) -> dict[str, Any]:
    deadline = time.monotonic() + config.wall_s
    nonce = uuid.uuid4().hex.encode()
    if attest_no_tools:
        _safe_write(work_fd, "NO_TOOL_CANARY", nonce)
        prompt = _NO_TOOLS_CANARY_PROMPT
    support = _claude_cli_support(config, paths, scratch, deadline=deadline)
    remaining_s = int(deadline - time.monotonic())
    if remaining_s < 1:
        raise ProviderNotRun("capability_preflight_exhausted_wall_limit")
    mounts, env = _claude_layout(paths, scratch, credentials=True)
    command = _claude_command(config, schema)
    outcome = _callcap_invoke(tool, "claude_subscription", scratch=scratch, name="model-call", command=command,
                              stdin=prompt.encode(), cli_wall_s=remaining_s, max_bytes=config.max_output_bytes,
                              cap=_CALLCAP_INFERENCE_PER_ATTEMPT, offline=False, mounts=mounts, env=env)
    bound = {"callcap": outcome.summary, "callcap_artifacts": outcome.artifacts}
    with _attach_bound(bound):
        _raise_for_callcap_outcome(outcome)
        assert outcome.code is not None
        parsed = _claude_result(outcome.stdout, outcome.code, schema_requested=schema is not None)
        if outcome.summary["inference"] < 1:
            # A reply with no counted upstream inference is not model output.
            raise ProviderTransportError("no_upstream_inference_observed", diagnostics=parsed["cli_result"])
        assert paths.native_claude_binary is not None
        tool_sha256 = _file_sha(Path(paths.native_claude_binary).resolve())
        if tool_sha256 != support["binary_sha256"]:
            raise ProviderTransportError("claude_binary_changed_during_request")
        resolved, source = _resolved_model(parsed["cli_resolved_model"], outcome.summary)
        exposed: dict[str, Any] = {
            "final_text": parsed["final_text"], "usage": parsed["usage"], "resolved_model": resolved,
            "resolved_model_source": source, "resolved_effort": None,
            "reported_cost_usd": parsed["reported_cost_usd"], "tool_sha256": tool_sha256, "cli_support": support,
            "cli_result": parsed["cli_result"], "invocation": _invocation_record(command, env),
            "operational_notices": []}
        if attest_no_tools:
            try:
                canary_final = json.loads(parsed["raw_final"], object_pairs_hook=_unique_codex_object,
                                          parse_constant=_reject_codex_constant)
            except ValueError as exc:
                raise ProviderTransportError("no_tools_canary_final_payload_invalid") from exc
            if canary_final != {"proposal": "CANARY_COMPLETE"}:
                raise ProviderTransportError("no_tools_canary_final_payload_invalid")
            if _safe_read(work_fd, "NO_TOOL_CANARY", 128) != nonce:
                raise ProviderTransportError("no_tools_canary_changed")
            # Subscription auth: the sandbox has a cleared environment (no API
            # key or token variables, no settings/apiKeyHelper), so the only
            # credential the CLI can use is the read-only OAuth credentials file.
            attestation = {"config_sha256": config.sha256, "tool_sha256": tool_sha256,
                           "transport_source_sha256": _file_sha(Path(__file__)), "cli_support": support,
                           "no_tool_events": True, "canary_unchanged": True, "subscription_auth_confirmed": True,
                           "auth_basis": "read_only_oauth_credentials_file_cleared_environment",
                           "operational_notices": [], "upstream_bound": _upstream_bound(outcome.summary)}
            exposed["no_tools_attestation"] = attestation
            exposed["attestation_sha256"] = _sha(_json(attestation))
    exposed.update(bound)
    return exposed


_LOCAL_SYSTEM_MESSAGE = "Return only the final proposal. Do not include private reasoning or invoke tools."


def _local_messages(prompt: str) -> list[dict[str, str]]:
    """The exact chat messages POSTed by the local transport (and counted by preflight)."""
    return [{"role": "system", "content": _LOCAL_SYSTEM_MESSAGE}, {"role": "user", "content": prompt}]


@dataclass(frozen=True)
class LocalTokenCounter:
    """Counts the tokens of the local chat messages with the checkpoint tokenizer.

    ``exact`` is True only when the tokenizer's own chat template is applied
    (the count the server makes when it uses that template); otherwise the
    count covers message contents only and is a lower bound.
    """

    count: Callable[[list[dict[str, str]]], int]
    method: str
    exact: bool
    tokenizer_sha256: str | None


_TOKENIZER_CACHE: dict[str, tuple[LocalTokenCounter | None, str]] = {}
_TOKENIZER_IDENTITY_FILES = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
                             "tokenizer.model", "chat_template.jinja")


def _tokenizer_identity(path: Path) -> str | None:
    files = [path] if path.is_file() else [path / name for name in _TOKENIZER_IDENTITY_FILES if (path / name).is_file()]
    if not files:
        return None
    return _sha(_json({item.name: _file_sha(item) for item in files}))


def _optional_module(name: str) -> Any:
    """Import an optional library; absence or a broken install yields None."""
    try:
        return importlib.import_module(name)
    except Exception:  # an optional dependency must never break the transport
        return None


def _load_local_tokenizer(path: Path) -> tuple[LocalTokenCounter | None, str]:
    """Load an on-disk tokenizer only; never downloads, never runs remote code.

    Returns ``(counter, "")`` or ``(None, reason)``. ``transformers`` (chat
    template, exact) is preferred; ``tokenizers`` gives a content-only lower
    bound. Neither is a dependency: absence means preflight is UNAVAILABLE.
    """
    key = str(Path(path).absolute())
    if key in _TOKENIZER_CACHE:
        return _TOKENIZER_CACHE[key]
    location = Path(key)
    result: tuple[LocalTokenCounter | None, str]
    if not location.exists():
        result = (None, "local tokenizer path does not exist")
    else:
        result = (None, "no importable tokenizer library (transformers/tokenizers)")
        identity = _tokenizer_identity(location)
        transformers = _optional_module("transformers")
        if transformers is not None:
            try:
                tokenizer = transformers.AutoTokenizer.from_pretrained(
                    str(location if location.is_dir() else location.parent),
                    local_files_only=True, trust_remote_code=False)
                if getattr(tokenizer, "chat_template", None):
                    def templated(messages: list[dict[str, str]], tokenizer: Any = tokenizer) -> int:
                        return len(tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True))
                    result = (LocalTokenCounter(templated, "transformers_chat_template", True, identity), "")
                else:
                    def contents(messages: list[dict[str, str]], tokenizer: Any = tokenizer) -> int:
                        return sum(len(tokenizer.encode(item["content"], add_special_tokens=False))
                                   for item in messages)
                    result = (LocalTokenCounter(contents, "transformers_content_only_lower_bound", False, identity), "")
            except Exception as exc:  # any loader failure leaves preflight UNAVAILABLE
                result = (None, "transformers tokenizer load failed: " + type(exc).__name__)
        tokenizers = _optional_module("tokenizers") if result[0] is None else None
        if tokenizers is not None:
            try:
                raw = tokenizers.Tokenizer.from_file(str(location / "tokenizer.json" if location.is_dir() else location))
                def raw_contents(messages: list[dict[str, str]], raw: Any = raw) -> int:
                    return sum(len(raw.encode(item["content"], add_special_tokens=False).ids) for item in messages)
                result = (LocalTokenCounter(raw_contents, "tokenizers_content_only_lower_bound", False, identity), "")
            except Exception as exc:  # any loader failure leaves preflight UNAVAILABLE
                result = (None, result[1] + "; tokenizers load failed: " + type(exc).__name__)
    _TOKENIZER_CACHE[key] = result
    return result


def local_token_preflight(config: ProviderConfig, paths: ProviderPaths, prompt: str) -> dict[str, Any]:
    """Count the local prompt before any reservation or POST.

    ``OVERFLOW`` only when the count (exact or a lower bound) exceeds
    ``max_model_len - max_output_tokens``, the window the server enforces. A
    missing tokenizer never blocks a request; it is recorded as UNAVAILABLE.
    """
    if config.provider != "local_llama" or config.max_model_len is None:
        return {"token_preflight": "NOT_CONFIGURED"}
    window = config.max_model_len - config.max_output_tokens
    receipt: dict[str, Any] = {"token_preflight": "UNAVAILABLE", "token_window": window,
                               "max_model_len": config.max_model_len, "max_output_tokens": config.max_output_tokens,
                               "prompt_tokens": None}
    if paths.local_tokenizer is None:
        return {**receipt, "token_preflight_reason": "no local tokenizer path configured"}
    counter, reason = _load_local_tokenizer(Path(paths.local_tokenizer))
    if counter is None:
        return {**receipt, "token_preflight_reason": reason}
    try:
        tokens = counter.count(_local_messages(prompt))
    except Exception as exc:  # a counting failure leaves preflight UNAVAILABLE
        return {**receipt, "token_preflight_reason": "token count failed: " + type(exc).__name__}
    if type(tokens) is not int or tokens < 0:
        return {**receipt, "token_preflight_reason": "token count was not a nonnegative integer"}
    return {**receipt, "token_preflight": "OVERFLOW" if tokens > window else "PASS", "prompt_tokens": tokens,
            "token_count_method": counter.method, "token_count_exact": counter.exact,
            "tokenizer_sha256": counter.tokenizer_sha256}


_CONTEXT_PATTERNS = {
    "context_limit_tokens": (r"maximum context length (?:is|of) (\d{1,9})", r"maximum model length of (\d{1,9})"),
    "prompt_tokens": (r"(\d{1,9}) in the messages", r"prompt contains at least (\d{1,9}) input tokens",
                      r"request has (\d{1,9}) input tokens", r"prompt \(length (\d{1,9})\)",
                      r"(\d{1,9}) input tokens"),
    "requested_output_tokens": (r"(\d{1,9}) in the completion", r"requested (\d{1,9}) output tokens",
                                r"is too large: (\d{1,9})"),
}


def _bounded_scalar(value: Any, limit: int = 128) -> str | int | None:
    if type(value) is int:
        return value
    if type(value) is str:
        return value[:limit]
    return None


def _local_error_diagnostics(status: int, body: bytes, read_error: str | None) -> dict[str, Any]:
    """Parse a vLLM/OpenAI-style error body into bounded diagnostic fields.

    The HTTP status label is unchanged; this only stops the body being
    discarded. Fields: message (truncated), type, param, code, plus the
    context-length numbers when the message states them.
    """
    diagnostics: dict[str, Any] = {"http_status": status, "body_bytes": len(body), "body_sha256": _sha(body),
                                   "body_json": False, "classification": "UNCLASSIFIED"}
    if read_error:
        diagnostics["body_read_error"] = read_error
    try:
        value = json.loads(body)
    except (ValueError, RecursionError):
        return diagnostics
    error = value.get("error") if type(value) is dict and type(value.get("error")) is dict else value
    if type(error) is not dict:
        return diagnostics
    diagnostics["body_json"] = True
    message = error.get("message")
    if type(message) is str:
        diagnostics.update(error_message=message[:1024], error_message_bytes=len(message.encode("utf-8", "replace")))
    diagnostics.update(error_type=_bounded_scalar(error.get("type")), error_param=_bounded_scalar(error.get("param")),
                       error_code=_bounded_scalar(error.get("code")))
    if type(message) is str:
        for field_name, patterns in _CONTEXT_PATTERNS.items():
            for pattern in patterns:
                match = re.search(pattern, message)
                if match:
                    diagnostics[field_name] = int(match[1])
                    break
        if "context_limit_tokens" in diagnostics:
            diagnostics["classification"] = "CONTEXT_LENGTH_EXCEEDED"
    return diagnostics


TEMPERATURE_HINT = 'set "temperature": null in the provider file'
_TEMPERATURE_REFUSED = re.compile(r"(?is)\btemperature\b.*\b(deprecated|unsupported|not supported|not allowed|"
                                  r"does not support|no longer supported)\b")


def _temperature_diagnostics(label: str, config: ProviderConfig, status: int,
                             diagnostics: dict[str, Any]) -> dict[str, Any]:
    """Name a refused temperature as a configuration error (never retried).

    Some models reject every ``temperature``. The default request sends 0, so
    the provider file must say ``"temperature": null`` to send none.
    """
    message = diagnostics.get("error_message")
    if (label == "api" and status == 400 and not config.omit_temperature and type(message) is str
            and _TEMPERATURE_REFUSED.search(message)):
        diagnostics.update(classification="TEMPERATURE_UNSUPPORTED", config_hint=TEMPERATURE_HINT)
    return diagnostics


#: The prompt limit of a translation request (and of its repair) for a provider file that
#: does not set ``max_prompt_bytes``, of every provider kind: the translation prompt alone is
#: about 60 KB, above the 65536 default of a proposal request. A file's own ``max_prompt_bytes``
#: stays authoritative.
TRANSLATION_MAX_PROMPT_BYTES = 262144

#: Backoff of a retry after an HTTP 408, 429 or 5xx reply (:meth:`RuntimeProvider.request`).
#: The wait before retry ``n`` (0-based) is ``_BACKOFF_BASE_S * 2**n``, reduced by a random
#: factor in [0.5, 1) (jitter) and capped at ``_BACKOFF_CAP_S``; a ``Retry-After`` header
#: raises it to the server's value, and a server value above ``_BACKOFF_MAX_RETRY_AFTER_S``
#: ends the retries (the wait would not be bounded).
_BACKOFF_BASE_S = 1.0
_BACKOFF_CAP_S = 30.0
_BACKOFF_MAX_RETRY_AFTER_S = 60.0
_RETRYABLE_HTTP = frozenset({408, 429})
#: The functions the backoff uses; tests replace them to run without waiting.
_sleep: Callable[[float], None] = time.sleep


def _jitter() -> float:
    """A random factor in [0.5, 1) that spreads simultaneous retries apart."""
    return 0.5 + 0.5 * random.random()


def _retry_after_seconds(value: str | None) -> float | None:
    """The seconds a ``Retry-After`` header asks for (delta-seconds or an HTTP date), or ``None``."""
    if not value:
        return None
    value = value.strip()
    if re.fullmatch(r"[0-9]{1,6}(\.[0-9]{1,3})?", value):
        return float(value)
    try:
        import email.utils

        when = email.utils.parsedate_to_datetime(value)
        if when.tzinfo is None:
            when = when.replace(tzinfo=dt.timezone.utc)
        return max(0.0, (when - dt.datetime.now(dt.timezone.utc)).total_seconds())
    except (TypeError, ValueError, IndexError, OverflowError):
        return None


def _retry_decision(config: ProviderConfig, reply: ProviderReply, retry: int, elapsed_s: float) -> float | None:
    """Seconds to wait before the next attempt of an HTTP provider, or ``None`` for no retry.

    A reply with an HTTP status is retried only for 408, 429 and 5xx; every other 4xx (a
    refused temperature or schema 400 included) is a request the provider will refuse
    again. A failure without an HTTP status (a dropped connection, a malformed reply) keeps
    the plain bounded retry. The wait never lets the request run past ``wall_s`` in total.
    """
    diagnostics = reply.failure_diagnostics or {}
    status = diagnostics.get("http_status")
    if type(status) is int:
        if status not in _RETRYABLE_HTTP and not 500 <= status <= 599:
            return None
        if diagnostics.get("classification") == "TEMPERATURE_UNSUPPORTED":
            return None
    wait = min(_BACKOFF_CAP_S, _BACKOFF_BASE_S * 2 ** retry) * _jitter()
    asked = diagnostics.get("retry_after_s")
    if isinstance(asked, (int, float)) and not isinstance(asked, bool):
        if asked > _BACKOFF_MAX_RETRY_AFTER_S:
            return None
        wait = max(wait, float(asked))
    if elapsed_s + wait >= config.wall_s:
        return None
    return wait


def _local_transport(config: ProviderConfig, prompt: str, schema: dict | None) -> dict[str, Any]:
    endpoint = urllib.parse.urlsplit(_loopback_url(config.local_base_url) + "/chat/completions")
    # HTTPConnection neither consults proxy environment variables nor follows
    # redirects. Recompute socket timeouts from one absolute wall deadline.
    assert endpoint.hostname is not None
    return _chat_completions_transport(
        config, prompt, schema, host=endpoint.hostname, port=endpoint.port, path=endpoint.path,
        headers={"Content-Type": "application/json"}, https=False, label="local",
        tool="stdlib http.client literal loopback HTTP, no redirects/proxies, absolute deadline")


_SCHEMA_SUBSCHEMA_KEYS = ("items", "additionalItems", "contains", "not", "if", "then", "else", "propertyNames",
                          "unevaluatedItems", "unevaluatedProperties")
_SCHEMA_LIST_KEYS = ("anyOf", "oneOf", "allOf", "prefixItems")
_SCHEMA_MAP_KEYS = ("properties", "patternProperties", "$defs", "definitions", "dependentSchemas")


def _closed_object_schema(schema: Any) -> Any:
    """A copy of ``schema`` in which every object node says ``additionalProperties: false``.

    Strict structured-output endpoints (Anthropic's OpenAI-compatible API) refuse
    an object schema that leaves it unset. Only an object that declares
    ``properties`` is closed: a free-form object (``{"type": "object"}``, such as
    ``candidate_ir``) stays open, because closing it would admit only ``{}``.
    The walk covers ``properties``,
    ``items``, ``anyOf``/``oneOf``/``allOf``, ``$defs`` and the other subschema
    keywords; nothing else is changed (``required`` included), and the
    argument is not modified. This only shapes the request: the reply is still
    validated by the caller against the original schema, so no reply is
    accepted that was refused before.
    """
    if isinstance(schema, list):
        return [_closed_object_schema(item) for item in schema]
    if not isinstance(schema, dict):
        return schema
    out: dict[str, Any] = {}
    for key, value in schema.items():
        if key in _SCHEMA_MAP_KEYS and isinstance(value, dict):
            out[key] = {name: _closed_object_schema(child) for name, child in value.items()}
        elif key in _SCHEMA_LIST_KEYS and isinstance(value, list):
            out[key] = [_closed_object_schema(child) for child in value]
        elif key in _SCHEMA_SUBSCHEMA_KEYS or key == "additionalProperties":
            out[key] = _closed_object_schema(value)
        else:
            out[key] = value
    node_type = schema.get("type")
    is_object = node_type == "object" or (isinstance(node_type, list) and "object" in node_type) \
        or ("properties" in schema and node_type is None)
    if is_object and "properties" in schema and ("additionalProperties" not in schema or schema["additionalProperties"] is True):
        out["additionalProperties"] = False
    return out


def _anthropic_reply(result: Any, label: str, tool: str, encoded: Any) -> dict[str, Any]:
    """The final text of one Messages-API reply: its ``text`` blocks only (``thinking`` blocks are never kept).

    A reply that stopped for any reason other than the end of the turn (``max_tokens`` above all: a model that spent the
    whole output budget on reasoning returns no text) is a failed attempt carrying its partial text, as for chat."""
    if type(result) is not dict or type(result.get("content")) is not list:
        raise ProviderTransportError(f"malformed_{label}_reply")
    blocks = result["content"]
    if any(type(b) is not dict for b in blocks):
        raise ProviderTransportError(f"malformed_{label}_choice_or_message")
    if any(b.get("type") == "tool_use" for b in blocks):
        raise ProviderTransportError(f"{label}_tool_call_refused")
    text = "".join(b["text"] for b in blocks if b.get("type") == "text" and type(b.get("text")) is str)
    meta = {"resolved_model": _reported_model(result.get("model"), local=True),
            "resolved_model_source": f"{label}_response_model"}
    stop = result.get("stop_reason")
    if stop not in ("end_turn", "stop_sequence"):
        partial_text = _public_text(text) if text else ""
        raise ProviderTransportError(f"{label}_reply_incomplete_or_tool_call", diagnostics={
            "finish_reason": _bounded_scalar(stop, 64), "usage": _usage(result.get("usage")),
            "response_sha256": _sha(bytes(encoded))}, extra={
                "partial_text": partial_text, "partial_text_sha256": _sha(partial_text),
                "usage": _usage(result.get("usage")), "model_request_state": "sent", **meta})
    return {"final_text": _public_text(text), "usage": _usage(result.get("usage")), **meta,
            "resolved_effort": None, "reported_cost_usd": None, "tool_sha256": _sha(tool)}


def _anthropic_transport(config: ProviderConfig, prompt: str, schema: dict | None) -> dict[str, Any]:
    """One Messages-API POST to the configured host; the key never leaves the request.

    The request has the same shape as ``_api_transport``'s (one bounded POST through ``_chat_completions_transport``:
    absolute deadline, byte caps, no redirects, no proxies), so whatever wraps a transport (retries, backoff) wraps
    this one the same way. ``schema`` is not sent: the reply is validated locally against the original contract."""
    scheme, host, port, path = _api_endpoint(config.api_base_url, "/messages", ANTHROPIC_PROVIDER)
    key = _api_key(config)
    try:
        data = _chat_completions_transport(
            config, prompt, None, host=host, port=port, path=path,
            headers={"Content-Type": "application/json", "x-api-key": key, "anthropic-version": ANTHROPIC_VERSION},
            https=scheme == "https", label="api", wire="anthropic",
            tool="stdlib http.client HTTPS with default certificate verification (plain HTTP only to "
                 "literal loopback), one configured host, no redirects/proxies, absolute deadline")
    except ProviderTransportError as exc:
        exc.safe_metadata = _redact(exc.safe_metadata, key)
        raise
    return _redact(data, key)


def _api_transport(config: ProviderConfig, prompt: str, schema: dict | None) -> dict[str, Any]:
    """One chat-completions POST to the configured host; the key never leaves the request."""
    scheme, host, port, path = _api_endpoint(config.api_base_url)
    key = _api_key(config)
    if not config.structured_output:
        schema = None  # send no response_format; the reply is still validated against the original contract
    elif schema is not None and scheme == "https":
        # Hosted strict endpoints need closed objects; a self-hosted loopback server (plain http, for
        # example vLLM) enforces the schema as written.
        schema = _closed_object_schema(schema)
    try:
        data = _chat_completions_transport(
            config, prompt, schema, host=host, port=port, path=path,
            headers={"Content-Type": "application/json", "Authorization": "Bearer " + key},
            https=scheme == "https", label="api",
            tool="stdlib http.client HTTPS with default certificate verification (plain HTTP only to "
                 "literal loopback), one configured host, no redirects/proxies, absolute deadline")
    except ProviderTransportError as exc:
        # A server may echo the key in an error body or a partial reply.
        exc.safe_metadata = _redact(exc.safe_metadata, key)
        raise
    return _redact(data, key)


def _chat_completions_transport(config: ProviderConfig, prompt: str, schema: dict | None, *, host: str,
                                port: int | None, path: str, headers: dict[str, str], https: bool,
                                label: str, tool: str, wire: str = "chat") -> dict[str, Any]:
    """One bounded POST over stdlib ``http.client``: OpenAI chat completions, or the
    Anthropic Messages API (``wire="anthropic"``).

    ``label`` prefixes every failure code (``local_http_400``, ``api_http_400``
    ...). Neither connection class consults proxy environment variables or
    follows redirects; socket timeouts are recomputed from one absolute wall
    deadline; the reply is read under the configured byte cap.
    """
    payload: dict[str, Any]
    if wire == "anthropic":
        # The Messages API: the prompt is the one user message; nothing is sent that the provider file did not set
        # (no temperature, no effort, no response format).
        payload = {"model": config.requested_model, "max_tokens": config.max_output_tokens,
                   "messages": [{"role": "user", "content": prompt}]}
        if config.temperature is not None:
            payload["temperature"] = config.temperature
        if config.reasoning_effort is not None:
            payload["output_config"] = {"effort": config.reasoning_effort}
    else:
        payload = {
            "model": config.requested_model, "messages": _local_messages(prompt), "max_tokens": config.max_output_tokens,
            "temperature": 0 if config.temperature is None else config.temperature,
            "seed": 0 if config.seed is None else config.seed,
        }
        if config.omit_temperature:
            del payload["temperature"]
        if schema is not None:
            payload["response_format"] = {"type": "json_schema", "json_schema": {"name": "proposal", "strict": True, "schema": schema}}
    connection: http.client.HTTPConnection
    if https:
        connection = http.client.HTTPSConnection(host, port, timeout=config.wall_s,
                                                 context=ssl.create_default_context())
    else:
        connection = http.client.HTTPConnection(host, port, timeout=config.wall_s)
    deadline = time.monotonic() + config.wall_s
    deadline_socket = None
    # Set once the request has left the machine: a failure after that point may have been billed whatever the reply says.
    sent, http_status = False, None
    def remaining() -> float:
        value = deadline - time.monotonic()
        if value <= 0:
            raise ProviderTransportError(f"{label}_wall_time_limit")
        return value
    def set_deadline() -> None:
        timeout = remaining()
        # A Connection: close reply releases the socket once its body has been
        # read (fileno -1); nothing more is read from it, so there is nothing
        # to bound. Setting a timeout on it would raise EBADF.
        if deadline_socket is not None and deadline_socket.fileno() != -1:
            deadline_socket.settimeout(timeout)
    try:
        connection.connect()
        deadline_socket = connection.sock
        set_deadline()
        connection.request("POST", path, body=_json(payload).encode(), headers=headers)
        sent = True
        set_deadline()
        response = connection.getresponse()
        http_status = response.status
        if 300 <= response.status < 400:
            raise ProviderTransportError(f"{label}_endpoint_redirect_refused")
        def read_bounded(limit: int) -> tuple[bytearray, bool]:
            encoded = bytearray()
            while True:
                set_deadline()
                # read1 performs at most one underlying read, so slow streaming
                # cannot reset the global deadline indefinitely.
                block = response.read1(min(8192, limit + 1 - len(encoded)))
                if not block:
                    return encoded, False
                encoded.extend(block)
                if len(encoded) > limit:
                    return encoded, True
        if response.status != 200:
            # Keep the status label; parse the bounded error body instead of
            # discarding it (vLLM reports context overflow here).
            body, read_error = b"", None
            try:
                partial, truncated = read_bounded(65536)
                body = bytes(partial[:65536])
                read_error = "error_body_byte_limit" if truncated else None
            except (OSError, http.client.HTTPException, ProviderTransportError) as exc:
                read_error = type(exc).__name__
            diagnostics = _temperature_diagnostics(
                label, config, response.status, _local_error_diagnostics(response.status, body, read_error))
            header = getattr(response, "getheader", None)  # always present on a real response
            retry_after = _retry_after_seconds(header("Retry-After")) if callable(header) else None
            if retry_after is not None:
                diagnostics["retry_after_s"] = round(retry_after, 3)
            raise ProviderTransportError(f"{label}_http_{response.status}", diagnostics=diagnostics)
        encoded, over_limit = read_bounded(config.max_output_bytes)
        if over_limit:
            # The body is read on (and discarded) to say how large it was and to read the usage block at its end: the call
            # was generated and billed even though the reply is refused.
            received, exact, tail = len(encoded), True, bytes(encoded[-_REPLY_TAIL_BYTES:])
            try:
                while received < _DRAIN_LIMIT_BYTES:
                    set_deadline()
                    block = response.read1(65536)
                    if not block:
                        break
                    received += len(block)
                    tail = (tail + block)[-_REPLY_TAIL_BYTES:]
                else:
                    exact = False
            except (OSError, http.client.HTTPException, ProviderTransportError):
                exact = False
            usage = _usage_from_tail(tail) if exact else {}
            raise ProviderTransportError(
                f"{label}_reply_byte_limit", diagnostics={
                    "classification": "REPLY_BYTE_LIMIT", "limit_bytes": config.max_output_bytes, "received_bytes": received,
                    "received_bytes_exact": exact, "usage_unknown": not usage},
                extra={"usage": usage, "model_request_state": "sent"} if usage else {"model_request_state": "sent"})
        result = json.loads(encoded)
        if wire == "anthropic":
            return _anthropic_reply(result, label, tool, encoded)
        if type(result) is not dict or type(result.get("choices")) is not list or len(result["choices"]) != 1:
            raise ProviderTransportError(f"malformed_{label}_reply")
        choice = result["choices"][0]
        if type(choice) is not dict or type(choice.get("message")) is not dict:
            raise ProviderTransportError(f"malformed_{label}_choice_or_message")
        if choice.get("finish_reason") not in ("stop", "eos_token"):
            content = choice["message"].get("content")
            partial_text = _public_text(content) if type(content) is str else ""
            raise ProviderTransportError(f"{label}_reply_incomplete_or_tool_call", diagnostics={
                "finish_reason": _bounded_scalar(choice.get("finish_reason"), 64), "usage": _usage(result.get("usage")),
                "response_sha256": _sha(bytes(encoded))}, extra={
                    "partial_text": partial_text, "partial_text_sha256": _sha(partial_text),
                    "usage": _usage(result.get("usage")), "model_request_state": "sent",
                    "resolved_model": _reported_model(result.get("model"), local=True),
                    "resolved_model_source": f"{label}_response_model"})
        message = choice["message"]
        if message.get("tool_calls") or message.get("function_call"):
            raise ProviderTransportError(f"{label}_tool_call_refused")
        content = message["content"]
        if type(content) is not str:
            raise ProviderTransportError(f"{label}_final_content_missing")
        return {"final_text": _public_text(content), "usage": _usage(result.get("usage")),
                "resolved_model": _reported_model(result.get("model"), local=True),
                "resolved_model_source": f"{label}_response_model",
                "resolved_effort": None, "reported_cost_usd": None,
                "tool_sha256": _sha(tool)}
    except ProviderTransportError as exc:
        _note_unknown_usage(exc, sent and http_status in (None, 200))
        raise
    except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError, RecursionError, http.client.HTTPException) as exc:
        failure = ProviderTransportError(f"{label}_transport_" + type(exc).__name__)
        _note_unknown_usage(failure, sent and http_status in (None, 200))
        raise failure from exc
    finally:
        connection.close()


def _usage_from_tail(tail: bytes) -> dict[str, int]:
    """The ``usage`` object that ends a Messages or chat-completions reply body, read from the last bytes of the body (``{}`` when
    the tail holds none)."""
    index = tail.rfind(b'"usage"')
    if index < 0:
        return {}
    try:
        text = tail[index + len(b'"usage"'):].decode("utf-8", errors="replace").lstrip()
        if not text.startswith(":"):
            return {}
        value, _ = json.JSONDecoder().raw_decode(text[1:].lstrip())
    except ValueError:
        return {}
    return _usage(value)


def reply_byte_limit_advice(config: Any, diagnostics: dict[str, Any] | None) -> tuple[str, str]:
    """``(reason, hint)`` for a reply refused at the byte limit: the limit, the size that was received and the provider file keys
    to raise (the loader's maxima are named, because a reply above them needs a smaller ``max_output_tokens`` instead)."""
    info = diagnostics or {}
    limit = info.get("limit_bytes", getattr(config, "max_output_bytes", _BYTE_LIMIT_DEFAULTS["max_output_bytes"]))
    received = info.get("received_bytes")
    size = ("an unknown number of bytes" if type(received) is not int else
            f"{received} bytes" if info.get("received_bytes_exact") else f"at least {received} bytes")
    reason = (f"the model's reply body was {size}, over the limit of {limit} bytes (max_output_bytes) of the provider file; "
              "the reply was discarded")
    want = limit * 2 if type(limit) is int else MAX_OUTPUT_BYTES_LIMIT
    if type(received) is int:
        want = -(-int(received * 1.25) // 65536) * 65536
    if want > MAX_OUTPUT_BYTES_LIMIT and (type(received) is not int or not info.get("received_bytes_exact")):
        want = MAX_OUTPUT_BYTES_LIMIT
    if want > MAX_OUTPUT_BYTES_LIMIT:
        hint = (f"the reply is larger than the largest max_output_bytes the provider file accepts ({MAX_OUTPUT_BYTES_LIMIT}): lower "
                "max_output_tokens (or --max-output-tokens) so that a reply fits, and set max_output_bytes in the file to "
                f"{MAX_OUTPUT_BYTES_LIMIT} and max_total_output_bytes to {MAX_TOTAL_OUTPUT_BYTES_LIMIT}")
    else:
        total = min(MAX_TOTAL_OUTPUT_BYTES_LIMIT, max(getattr(config, "max_total_output_bytes", 0), ANTHROPIC_TOTAL_REPLIES * want))
        hint = (f"set \"max_output_bytes\": {want} and \"max_total_output_bytes\": {total} in the provider file's config (the "
                f"largest values it accepts are {MAX_OUTPUT_BYTES_LIMIT} and {MAX_TOTAL_OUTPUT_BYTES_LIMIT}); a reply's hidden "
                "reasoning counts towards its size")
    return reason, hint


def _note_unknown_usage(exc: ProviderTransportError, possibly_billed: bool) -> None:
    """Mark a failure whose token usage is not known although the request may have been billed (``usage_unknown``)."""
    if not possibly_billed or exc.safe_metadata.get("usage"):
        return
    diagnostics = exc.safe_metadata.setdefault("failure_diagnostics", {})
    if isinstance(diagnostics, dict):
        diagnostics.setdefault("usage_unknown", True)


def _next_attempt_limit(config: ProviderConfig, totals: dict[str, int],
                        attest_no_tools: bool) -> tuple[int, str | None]:
    """``(allowance, None)`` when another attempt may be reserved, else ``(0, the blocker)``.

    The call, inference-unit and total-output-byte caps, as the ledger counts them.
    """
    try:
        allowance = _attempt_allowance(config, totals, attest_no_tools)
    except ProviderLimit as exc:
        return 0, str(exc)
    if totals["reply_bytes"] + config.max_output_bytes > config.max_total_output_bytes:
        return allowance, (f"global output-byte cap would be exceeded: {totals['reply_bytes']} bytes of replies so far plus "
                           f"max_output_bytes {config.max_output_bytes} is over max_total_output_bytes "
                           f"{config.max_total_output_bytes}; raise max_total_output_bytes in the provider file")
    return allowance, None


class RuntimeProvider:
    """Globally bounded, append-only proposal calls; a reply is only a proposal and is never
    written into a result here."""

    def __init__(self, config: ProviderConfig, ledger: ProviderLedger, paths: ProviderPaths, *,
                 translation_max_prompt_bytes: int | None = None):
        config.validate()
        if translation_max_prompt_bytes is not None and (
                type(translation_max_prompt_bytes) is not int or not 1 <= translation_max_prompt_bytes <= 1048576):
            raise ProviderLimit("translation_max_prompt_bytes must be an integer in 1..1048576")
        self.config, self.ledger, self.paths = config, ledger, paths
        #: The prompt limit of a translation request (:meth:`request_translation`) when the
        #: provider file did not set ``max_prompt_bytes``; ``None`` keeps the file's value.
        self.translation_max_prompt_bytes = translation_max_prompt_bytes

    def request_translation(self, prompt: str) -> ProviderReply:
        """A translation request (or its repair): the limit is ``translation_max_prompt_bytes``
        unless the provider file set ``max_prompt_bytes``, which stays authoritative."""
        return self.request(prompt, prompt_limit=self.translation_max_prompt_bytes)

    def _attestation(self) -> dict[str, Any]:
        binary = (self.paths.native_claude_binary if self.config.provider == "claude_subscription"
                  else self.paths.native_codex_binary)
        if binary is None or not Path(binary).is_file():
            raise ProviderNotRun("matching_no_tools_attestation_required")
        tool_hash = _file_sha(Path(binary))
        source_hash = _file_sha(Path(__file__))
        for row in reversed(self.ledger._records()):
            attestation = row.get("no_tools_attestation")
            if (type(attestation) is dict and row.get("kind") == "receipt" and row.get("status") == "PROPOSAL_RETURNED"
                    and attestation.get("config_sha256") == self.config.sha256
                    and attestation.get("tool_sha256") == tool_hash
                    and attestation.get("transport_source_sha256") == source_hash
                    and attestation.get("no_tool_events") is True and attestation.get("canary_unchanged") is True
                    and attestation.get("subscription_auth_confirmed") is True
                    and _sha(_json(attestation)) == row.get("attestation_sha256")):
                return attestation
        raise ProviderNotRun("matching_no_tools_attestation_required")

    def _persist_callcap(self, request_id: str, artifacts: dict[str, bytes]) -> dict[str, Any]:
        """Keep the run's callcap receipt and ledger beside this provider ledger (re-verifiable)."""
        relative = f"{self.ledger.path.name}.callcap/{request_id}"
        directory = self.ledger.path.parent / relative
        try:
            directory.mkdir(parents=True, exist_ok=False)
            fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
            try:
                files = {}
                for name in ("run-receipt.json", "ledger.jsonl"):
                    if name in artifacts:
                        _safe_write(fd, name, artifacts[name])
                        files[name] = _sha(artifacts[name])
            finally:
                os.close(fd)
        except OSError as exc:
            return {"relative_dir": relative, "error": type(exc).__name__}
        return {"relative_dir": relative, "files": files}

    def request(self, prompt: str, *, output_schema: dict | None = None,
                attest_no_tools: bool = False, prompt_limit: int | None = None) -> ProviderReply:
        config = self.config.with_scaled_byte_limits()
        if prompt_limit is not None:
            # Every provider kind: only the request's own prompt limit changes; every other budget is
            # the file's (a subscription's no-tools attestation is matched against the file's own
            # configuration, ``self.config``).
            config = replace(config, max_prompt_bytes=max(prompt_limit, config.max_prompt_bytes))
        subscription = config.provider in _SUBSCRIPTION_PROVIDERS
        if type(prompt) is not str or not prompt or len(prompt.encode()) > config.max_prompt_bytes:
            oversize = type(prompt) is str and bool(prompt)
            raise ProviderLimit("prompt must be nonempty and within max_prompt_bytes",
                                prompt_bytes=len(prompt.encode()) if oversize else None,
                                max_prompt_bytes=config.max_prompt_bytes if oversize else None)
        if output_schema is not None and (type(output_schema) is not dict or len(_json(output_schema).encode()) > 32768):
            raise ProviderLimit("output schema must be a bounded JSON object")
        if type(attest_no_tools) is not bool or (attest_no_tools and not subscription):
            raise ProviderNotRun("no-tools canary is only available for subscription CLI providers")
        if attest_no_tools:
            # The transport sends this fixed harmless prompt, not the caller's
            # scientific task. Ledger hashes must name the ACTUAL model input.
            prompt = _NO_TOOLS_CANARY_PROMPT
            if len(prompt.encode()) > config.max_prompt_bytes:
                raise ProviderLimit("actual canary prompt exceeds max_prompt_bytes")
        preflight = local_token_preflight(config, self.paths, prompt)
        if preflight["token_preflight"] == "OVERFLOW":
            # Never POST and never reserve a model attempt; keep a separate
            # append-only receipt so the refusal is visible in the ledger.
            with self.ledger.path.with_suffix(self.ledger.path.suffix + ".lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                self.ledger._append({"kind": "preflight", "request_id": uuid.uuid4().hex, "time_utc": _now(),
                                     "status": "NOT_RUN",
                                     "blocker": TOKEN_OVERFLOW_BLOCKER, "prompt_sha256": _sha(prompt),
                                     "prompt_bytes": len(prompt.encode()), "schema_sha256": _sha(_json(output_schema)),
                                     "config": _config_record(config), "config_sha256": config.sha256, **preflight,
                                     "model_request_state": "not_sent", "proposal_only": True,
                                     "production_acceptance": False})
                fcntl.flock(lock, fcntl.LOCK_UN)
            raise ProviderTokenOverflow(preflight)
        last_reply: ProviderReply | None = None
        request_started = time.monotonic()
        for retry in range(config.max_retries + 1):
            with self.ledger.path.with_suffix(self.ledger.path.suffix + ".lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                # The inner bound: every attempt reserves a global index under
                # max_calls before anything runs; callcap bounds each attempt's
                # upstream inference requests (_CALLCAP_INFERENCE_PER_ATTEMPT).
                totals = self.ledger.totals()
                # Bound both attempts and forwarded inference units while
                # retaining an earlier reply when the next retry is refused.
                allowance, limit = _next_attempt_limit(config, totals, attest_no_tools)
                if limit is not None:
                    if last_reply is not None:
                        last_reply = replace(last_reply, retry_blocker=limit)
                        self.ledger._append({"kind": "retry_limit", "request_id": last_reply.request_id,
                                             "time_utc": _now(), "retry": retry, "blocker": limit,
                                             "prompt_sha256": _sha(prompt), "last_reply": asdict(last_reply)})
                    raise ProviderLimit(limit, last_reply=last_reply)
                request_id = uuid.uuid4().hex
                self.ledger._append({"kind": "attempt", "request_id": request_id, "global_index": totals["attempts"] + 1,
                                     "time_utc": _now(),
                                     "retry": retry, "prompt_sha256": _sha(prompt), "prompt_bytes": len(prompt.encode()),
                                     "purpose": "no_tools_canary" if attest_no_tools else "proposal",
                                     "schema_sha256": _sha(_json(output_schema)), "config": _config_record(config), "config_sha256": config.sha256,
                                     "billing_route": _BILLING_ROUTES[config.provider],
                                     "upstream_inference_cap": allowance if subscription else None,
                                     "api_charges_authorized": config.provider in _API_PROVIDERS, **preflight})
                started = time.monotonic()
                data: dict[str, Any] = {}
                status, blocker = "PROPOSAL_RETURNED", ""
                request_state: str | None = None
                try:
                    if subscription:
                        transport = _codex_transport if config.provider == "codex_subscription" else _claude_transport
                        if attest_no_tools:
                            # Only the Codex transport takes a per-attempt allowance.
                            cap_kwargs = {"inference_cap": allowance} if config.provider == "codex_subscription" else {}
                            data = transport(config, self.paths, prompt, output_schema, attest_no_tools=True,
                                             **cap_kwargs)
                        else:
                            attestation = self._attestation()
                            data = transport(config, self.paths, prompt, output_schema)
                            if data.get("tool_sha256") != attestation["tool_sha256"]:
                                raise ProviderTransportError("attested_native_binary_changed")
                            data["attestation_sha256"] = _sha(_json(attestation))
                        bound = data.get("callcap")
                        if type(bound) is not dict or bound.get("mechanism") != "callcap" \
                                or bound.get("enforced_bound") is not True:
                            # Defense in depth: a subscription reply without a
                            # verified callcap receipt is never model output.
                            raise ProviderBoundNotEnforced(CALLCAP_RECEIPT_INVALID_BLOCKER, "transport_returned_no_receipt",
                                                           request_state="unknown")
                    elif config.provider == API_PROVIDER:
                        data = _api_transport(config, prompt, output_schema)
                    elif config.provider == ANTHROPIC_PROVIDER:
                        data = _anthropic_transport(config, prompt, output_schema)
                    else:
                        data = _local_transport(config, prompt, output_schema)
                    if len(data["final_text"].encode()) > config.max_output_bytes:
                        raise ProviderTransportError("final_answer_byte_limit")
                except ProviderBoundNotEnforced as exc:
                    status, blocker, request_state = "NOT_RUN", str(exc), exc.request_state
                    data = {key: data[key] for key in ("tool_sha256", "cli_support", "invocation") if key in data}
                    data["failure_diagnostics"] = {"bound_detail": exc.detail}
                    if exc.callcap is not None:
                        data["callcap"] = exc.callcap
                    if exc.artifacts:
                        data["callcap_artifacts"] = exc.artifacts
                except ProviderNotRun as exc:
                    status, blocker = "NOT_RUN", str(exc)
                except (ProviderTransportError, OSError, subprocess.SubprocessError, UnicodeError, ValueError,
                        TypeError, AttributeError, IndexError, KeyError, RecursionError, http.client.HTTPException) as exc:
                    status, blocker = "TRANSPORT_FAILED", str(exc) if isinstance(exc, ProviderTransportError) else type(exc).__name__
                    if isinstance(exc, ProviderTransportError):
                        data.update(exc.safe_metadata)
                        if not subscription and data.get("model_request_state") == "sent":
                            request_state = "sent"
                artifacts = data.pop("callcap_artifacts", None)
                callcap = data.get("callcap") if type(data.get("callcap")) is dict else None
                verified = callcap is not None and callcap.get("enforced_bound") is True
                evidence = self._persist_callcap(request_id, artifacts) if artifacts else None
                elapsed = round(time.monotonic() - started, 6)
                reply = ProviderReply(request_id, status, data.get("final_text", "") if status == "PROPOSAL_RETURNED" else "",
                                      config.requested_model, _reported_model(data.get("resolved_model"), local=not subscription), config.requested_effort,
                                      _reported_effort(data.get("resolved_effort")), elapsed, data.get("usage"), data.get("reported_cost_usd"), blocker,
                                      data.get("attestation_sha256"), data.get("failure_diagnostics"),
                                      _upstream_bound(callcap) if callcap is not None and verified else None,
                                      # An API server's reported model is an identity report only.
                                      resolved_model_audited=data.get("resolved_model") in _AUDITED_MODEL_IDS
                                      if type(data.get("resolved_model")) is str
                                      and config.provider not in _API_PROVIDERS else False,
                                      partial_text=data.get("partial_text", ""),
                                      partial_text_sha256=data.get("partial_text_sha256"))
                if request_state is None:
                    if verified and callcap is not None:
                        # Proven by the proxy ledger: retries and failures included.
                        request_state = "sent" if callcap.get("inference", 0) > 0 else "not_sent"
                    else:
                        request_state = "not_sent" if status == "NOT_RUN" else "sent" if reply.ok else "unknown"
                self.ledger._append({"kind": "receipt", **asdict(reply), "time_utc": _now(), "config_sha256": config.sha256,
                                     "tool_sha256": data.get("tool_sha256"),
                                     "reply_bytes": len(reply.final_text.encode()) + len(reply.partial_text.encode()),
                                     "transport_source_sha256": _file_sha(Path(__file__)),
                                     "cli_support": data.get("cli_support"),
                                     "operational_notices": data.get("operational_notices", []),
                                     "no_tools_attestation": data.get("no_tools_attestation"),
                                     "model_request_state": request_state,
                                     "actual_model_metadata_available": reply.resolved_model is not None,
                                     "resolved_model_source": data.get("resolved_model_source"),
                                     "cli_max_output_tokens_supported": config.provider in ("local_llama", *_API_PROVIDERS),
                                     "billing_route": _BILLING_ROUTES[config.provider],
                                     "api_charges_authorized": config.provider in _API_PROVIDERS,
                                     "enforced_bound": verified if subscription else None,
                                     "upstream_inference_requests": callcap.get("inference") if verified and callcap else None,
                                     "callcap": callcap, "callcap_evidence": evidence,
                                     "invocation": data.get("invocation"), "cli_result": data.get("cli_result"),
                                     "proposal_only": True, "production_acceptance": False})
                fcntl.flock(lock, fcntl.LOCK_UN)
            last_reply = reply
            # A refused temperature is a configuration error: asking again cannot help.
            if (reply.ok or status == "NOT_RUN" or retry == config.max_retries
                    or (reply.failure_diagnostics or {}).get("classification") == "TEMPERATURE_UNSUPPORTED"):
                return reply
            if subscription:
                continue
            # An HTTP provider: only a reply worth asking again (408, 429, 5xx, or no HTTP
            # status at all) is retried, after an exponentially growing, jittered wait that
            # honours Retry-After. Each retry is a further attempt of the ledger (max_calls).
            wait = _retry_decision(config, reply, retry, time.monotonic() - request_started)
            if wait is None:
                return reply
            with self.ledger.path.with_suffix(self.ledger.path.suffix + ".lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                if _next_attempt_limit(config, self.ledger.totals(), attest_no_tools)[1] is not None:
                    # No attempt is left: the next iteration reports it, without waiting first.
                    continue
                diagnostics = reply.failure_diagnostics or {}
                self.ledger._append({"kind": "backoff", "request_id": reply.request_id, "time_utc": _now(),
                                     "retry": retry + 1, "wait_s": round(wait, 3), "blocker": reply.blocker,
                                     "http_status": diagnostics.get("http_status"),
                                     "retry_after_s": diagnostics.get("retry_after_s")})
                fcntl.flock(lock, fcntl.LOCK_UN)
            _sleep(wait)
        raise AssertionError("bounded retry loop has no terminal receipt")
