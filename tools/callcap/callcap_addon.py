#!/usr/bin/env python3
"""callcap -- an enforceable upstream-request cap for subscription LLM CLIs.

Two roles in one file (so one sha256 identifies the whole policy):

1. mitmproxy addon, configured only from the environment:
       mitmdump -s callcap_addon.py ...
   CALLCAP_LEDGER           JSONL ledger path (required; created if absent, resumed if present)
   CALLCAP_MAX              integer cap on counted inference requests (required, >= 0)
   CALLCAP_ALLOW_HOSTS      comma list of hostnames ("host", "host:port" or "*.domain");
                            every other host is refused with 403
   CALLCAP_INFERENCE_PATHS  "host=regex;host=regex" or a JSON object {host: [regex, ...]};
                            host "*" applies to every allowed host. Matched with re.search
                            against the request path (path + query).
   CALLCAP_OTHER_PATHS      optional, same format. If set, a request to an allowed host that
                            matches neither list is refused (403 PATH_NOT_ALLOWED). If unset,
                            every non-inference request to an allowed host is OTHER.
   CALLCAP_WS_COUNT_TYPES   comma list of client WebSocket message types that are inference
                            (default "response.create"). Unparseable client messages on an
                            inference WebSocket are also counted (conservative).
   CALLCAP_OFFLINE          "1": refuse every request locally after TLS interception
                            (zero upstream traffic); used for dry runs.
   CALLCAP_RUN_ID           label written into every row (default: random)
   CALLCAP_EXHAUST_MARKER   file created on the first cap refusal (the wrapper watches it)
   CALLCAP_REFUSE_STATUS    status for cap refusals (default 429)
   CALLCAP_FORCE_IDENTITY   "1" (default): set accept-encoding: identity on inference requests
                            so response metadata can be parsed while streaming

2. ledger tool (no mitmproxy needed):
       python callcap_addon.py verify LEDGER [--run RUN_ID]
       python callcap_addon.py receipt --out FILE      (used by callcap_run.sh)

Invariant enforced: an inference request (or WebSocket inference message) is forwarded
upstream only after a RESERVE row with index i <= cap has been appended to the ledger and
fsynced. Indices are contiguous 1, 2, 3, ... across the life of the ledger (a file lock
serialises writers), so the number of forwarded inference requests is <= the largest
RESERVE index <= cap. Every row is hash-chained: hash = sha256(prev_hash + canonical(row)).
Failures of the addon itself refuse the request (fail closed); they never forward it.
"""
from __future__ import annotations

import collections
import contextlib
import datetime as _dt
import fcntl
import hashlib
import json
import logging
import math
import os
import re
import secrets
import sys
import time
import zlib

# Addon role only when mitmproxy's script loader imports us (module "__mitmproxy_script__.<stem>");
# as __main__ or a plain import this file is just the ledger tool and never imports mitmproxy.
ADDON_ROLE = __name__.startswith("__mitmproxy_script__")
ctx = http = None  # type: ignore
MITMPROXY_VERSION = None
if ADDON_ROLE:
    from mitmproxy import ctx, http  # type: ignore  # noqa: F811
    from mitmproxy import version as _mitm_version  # type: ignore

    MITMPROXY_VERSION = getattr(_mitm_version, "VERSION", "unknown")

SCHEMA = "callcap-ledger/1"
GENESIS = "0" * 64
MAX_EVENT_BYTES = 16 * 1024 * 1024
MAX_JSON_BODY = 16 * 1024 * 1024
log = logging.getLogger("callcap")

# ---------------------------------------------------------------------------
# canonical JSON + hash chain
# ---------------------------------------------------------------------------


def canon(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def row_hash(prev: str, body: dict) -> str:
    return hashlib.sha256((prev + canon(body)).encode("ascii")).hexdigest()


def now_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def sha256_file(path: str) -> str | None:
    try:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
        return h.hexdigest()
    except OSError:
        return None


class LedgerError(Exception):
    pass


class ChainChecker:
    """Verifies prev/hash/seq links and the RESERVE index discipline row by row."""

    def __init__(self) -> None:
        self.prev = GENESIS
        self.seq = 0
        self.max_idx = 0

    def feed(self, row: dict) -> None:
        if not isinstance(row, dict):
            raise LedgerError("row is not an object")
        h = row.get("hash")
        body = {k: v for k, v in row.items() if k != "hash"}
        if row.get("prev") != self.prev:
            raise LedgerError(f"seq {row.get('seq')}: prev link mismatch")
        if row_hash(self.prev, body) != h:
            raise LedgerError(f"seq {row.get('seq')}: row hash mismatch")
        if row.get("seq") != self.seq + 1:
            raise LedgerError(f"seq {row.get('seq')}: expected {self.seq + 1}")
        if row.get("type") == "RESERVE":
            idx, cap = row.get("idx"), row.get("cap")
            if idx != self.max_idx + 1:
                raise LedgerError(f"seq {row['seq']}: RESERVE idx {idx} not contiguous (expected {self.max_idx + 1})")
            if not isinstance(cap, int) or isinstance(cap, bool) or idx > cap:
                raise LedgerError(f"seq {row['seq']}: RESERVE idx {idx} exceeds cap {cap}")
            self.max_idx = idx
        self.prev = h
        self.seq += 1


class Ledger:
    """Append-only, fsynced, hash-chained JSONL ledger holding the persistent counter.

    All writers take an exclusive flock and first catch up on rows appended by other
    processes, so several proxies may share one ledger (one global budget).
    """

    def __init__(self, path: str, run_id: str) -> None:
        self.path = os.path.abspath(path)
        self.run_id = run_id
        parent = os.path.dirname(self.path)
        os.makedirs(parent, exist_ok=True)
        self.fd = os.open(self.path, os.O_RDWR | os.O_CREAT | os.O_APPEND, 0o600)
        self.offset = 0
        self.chk = ChainChecker()
        with self._locked():
            self._catch_up()
        with contextlib.suppress(OSError):  # make the directory entry durable
            dfd = os.open(parent, os.O_RDONLY)
            try:
                os.fsync(dfd)
            finally:
                os.close(dfd)

    @contextlib.contextmanager
    def _locked(self):
        fcntl.flock(self.fd, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(self.fd, fcntl.LOCK_UN)

    def _catch_up(self) -> None:
        size = os.fstat(self.fd).st_size
        if size == self.offset:
            return
        if size < self.offset:
            raise LedgerError("ledger shrank underneath us")
        data = os.pread(self.fd, size - self.offset, self.offset)
        if not data.endswith(b"\n"):
            raise LedgerError("ledger has a partial trailing row (crash mid-write?)")
        for line in data.split(b"\n")[:-1]:
            try:
                row = json.loads(line)
            except ValueError as e:
                raise LedgerError(f"unparseable row: {e}") from e
            self.chk.feed(row)
        self.offset = size

    def _append_locked(self, row: dict) -> dict:
        row = dict(row)
        row["seq"] = self.chk.seq + 1
        row["prev"] = self.chk.prev
        row["run"] = self.run_id
        row.setdefault("ts", now_iso())
        row.pop("hash", None)
        row["hash"] = row_hash(self.chk.prev, row)
        line = (canon(row) + "\n").encode("ascii")
        n = os.write(self.fd, line)
        if n != len(line):
            raise LedgerError(f"short write ({n} of {len(line)} bytes)")
        os.fsync(self.fd)
        self.chk.feed(row)
        self.offset += len(line)
        return row

    def append(self, row: dict) -> dict:
        with self._locked():
            self._catch_up()
            return self._append_locked(row)

    def reserve(self, cap: int, fields: dict) -> tuple[int | None, dict]:
        """Durably reserve the next inference index, or record a refusal if the cap is reached."""
        with self._locked():
            self._catch_up()
            nxt = self.chk.max_idx + 1
            if nxt > cap:
                row = {**fields, "type": "REFUSED", "reason": "CAP_EXHAUSTED", "would_be_idx": nxt, "cap": cap}
                return None, self._append_locked(row)
            row = {**fields, "type": "RESERVE", "idx": nxt, "cap": cap}
            return nxt, self._append_locked(row)

    @property
    def count(self) -> int:
        return self.chk.max_idx


def read_ledger(path: str) -> tuple[list[dict], dict]:
    """Read and verify a ledger. Returns (rows, status) and never raises on bad content."""
    rows: list[dict] = []
    chk = ChainChecker()
    status = {"path": os.path.abspath(path), "chain_ok": True, "error": None}
    try:
        with open(path, "rb") as f:
            with contextlib.suppress(OSError):
                fcntl.flock(f.fileno(), fcntl.LOCK_SH)
            data = f.read()
    except OSError as e:
        status.update(chain_ok=False, error=f"cannot read ledger: {e}")
        return rows, status
    if data and not data.endswith(b"\n"):
        status.update(chain_ok=False, error="partial trailing row")
        data = data[: data.rfind(b"\n") + 1]
    for line in data.split(b"\n")[:-1] if data else []:
        try:
            row = json.loads(line)
            chk.feed(row)
        except (ValueError, LedgerError) as e:
            status.update(chain_ok=False, error=str(e))
            break
        rows.append(row)
    status.update(rows=len(rows), final_chain_hash=chk.prev, max_idx=chk.max_idx)
    return rows, status


def summarize(rows: list[dict], run_id: str | None = None) -> dict:
    sel = [r for r in rows if run_id is None or r.get("run") == run_id]
    types = collections.Counter(r.get("type") for r in sel)
    refused = collections.Counter(r.get("reason") for r in sel if r.get("type") == "REFUSED")
    res = [r for r in sel if r.get("type") == "RESERVE"]
    statuses: collections.Counter = collections.Counter()
    for r in sel:
        if r.get("type") in ("RESPONSE",) and r.get("kind") == "inference":
            statuses[str(r.get("status"))] += 1
        if r.get("type") == "WS_RESPONSE":
            statuses["ws:" + str(r.get("ws_type"))] += 1
    errors = sum(1 for r in sel if r.get("type") == "ERROR" and r.get("kind") == "inference")
    usage_tot: collections.Counter = collections.Counter()
    resolved, requested = set(), set()
    for r in sel:
        if r.get("type") in ("RESPONSE", "WS_RESPONSE") and r.get("kind", "inference") == "inference":
            if r.get("resp_model"):
                resolved.add(str(r["resp_model"]))
            for k, v in (r.get("usage") or {}).items():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    usage_tot[k] += v
    for r in res:
        if r.get("req_model"):
            requested.add(str(r["req_model"]))
    other_seen = sorted({f"{r.get('method')} {r.get('host')}{r.get('path')}" for r in sel if r.get("type") == "OTHER"})
    refused_seen = sorted({f"{r.get('reason')} {r.get('host')}{r.get('path') or ''}"
                           for r in sel if r.get("type") == "REFUSED"})
    idxs = [r["idx"] for r in res]
    return {
        "inference": len(res),
        "inference_http": sum(1 for r in res if r.get("channel") == "http"),
        "inference_ws": sum(1 for r in res if r.get("channel") == "ws"),
        "inference_idx_range": [min(idxs), max(idxs)] if idxs else None,
        "inference_errors": errors,
        "inference_responses_by_status": dict(sorted(statuses.items())),
        "other": types.get("OTHER", 0),
        "refused": sum(refused.values()),
        "refused_by_reason": dict(sorted(refused.items())),
        "rows_by_type": dict(sorted(types.items())),
        "models_requested": sorted(requested),
        "models_resolved": sorted(resolved),
        "usage_totals": dict(sorted(usage_tot.items())),
        "other_endpoints_seen": other_seen,
        "refused_endpoints_seen": refused_seen,
    }


# ---------------------------------------------------------------------------
# configuration
# ---------------------------------------------------------------------------


def _parse_path_map(spec: str) -> dict[str, list[re.Pattern]]:
    spec = (spec or "").strip()
    out: dict[str, list[re.Pattern]] = {}
    if not spec:
        return out
    if spec.startswith("{"):
        raw = json.loads(spec)
        items = [(h, r) for h, rs in raw.items() for r in ([rs] if isinstance(rs, str) else rs)]
    else:
        items = []
        for part in spec.split(";"):
            part = part.strip()
            if not part:
                continue
            if "=" not in part:
                raise ValueError(f"path spec entry without host= : {part!r}")
            h, r = part.split("=", 1)
            items.append((h, r))
    for h, r in items:
        out.setdefault(h.strip().lower(), []).append(re.compile(r))
    return out


def _host_match(entry: str, host: str, port: int | None) -> bool:
    ehost, eport = entry, None
    if entry.count(":") == 1:
        ehost, p = entry.split(":")
        eport = int(p)
    if eport is not None and port != eport:
        return False
    if ehost.startswith("*."):
        return host.endswith(ehost[1:])
    return host == ehost


class Config:
    def __init__(self, env) -> None:
        self.ledger_path = env.get("CALLCAP_LEDGER") or ""
        if not self.ledger_path:
            raise ValueError("CALLCAP_LEDGER is required")
        cap = env.get("CALLCAP_MAX", "")
        if not re.fullmatch(r"\d+", cap.strip()):
            raise ValueError(f"CALLCAP_MAX must be a non-negative integer, got {cap!r}")
        self.cap = int(cap)
        self.allow_hosts = [h.strip().lower() for h in env.get("CALLCAP_ALLOW_HOSTS", "").split(",") if h.strip()]
        self.inference_paths_spec = env.get("CALLCAP_INFERENCE_PATHS", "")
        self.other_paths_spec = env.get("CALLCAP_OTHER_PATHS", "")
        self.inference_paths = _parse_path_map(self.inference_paths_spec)
        self.other_paths = _parse_path_map(self.other_paths_spec)
        self.strict_paths = bool(self.other_paths_spec.strip())
        self.ws_count_types = {t.strip() for t in env.get("CALLCAP_WS_COUNT_TYPES", "response.create").split(",") if t.strip()}
        self.offline = env.get("CALLCAP_OFFLINE", "0") == "1"
        self.run_id = env.get("CALLCAP_RUN_ID") or ("run-" + secrets.token_hex(6))
        self.exhaust_marker = env.get("CALLCAP_EXHAUST_MARKER") or None
        self.refuse_status = int(env.get("CALLCAP_REFUSE_STATUS", "429"))
        self.force_identity = env.get("CALLCAP_FORCE_IDENTITY", "1") == "1"
        if not self.inference_paths and not self.offline and self.allow_hosts:
            raise ValueError("CALLCAP_INFERENCE_PATHS is empty: nothing would be counted (refusing to start)")

    def host_allowed(self, host: str, port: int | None) -> bool:
        host = (host or "").lower().rstrip(".")
        return any(_host_match(e, host, port) for e in self.allow_hosts)

    @staticmethod
    def _match(table: dict[str, list[re.Pattern]], host: str, path: str) -> bool:
        pats = table.get(host.lower(), []) + table.get("*", [])
        return any(p.search(path) for p in pats)

    def classify(self, host: str, path: str) -> str:
        if self._match(self.inference_paths, host, path):
            return "inference"
        if not self.strict_paths or self._match(self.other_paths, host, path):
            return "other"
        return "unlisted"

    def describe(self) -> dict:
        return {
            "cap": self.cap,
            "allow_hosts": self.allow_hosts,
            "inference_paths": self.inference_paths_spec,
            "other_paths": self.other_paths_spec or None,
            "ws_count_types": sorted(self.ws_count_types),
            "offline": self.offline,
            "refuse_status": self.refuse_status,
            "force_identity": self.force_identity,
        }


# ---------------------------------------------------------------------------
# request / response metadata extraction (never logs prompts, tokens or cookies)
# ---------------------------------------------------------------------------

REQ_HEADER_KEEP = {
    "user-agent", "x-stainless-retry-count", "x-stainless-timeout", "x-stainless-package-version",
    "x-stainless-runtime-version", "x-app", "anthropic-version", "anthropic-beta", "x-client-request-id",
    "originator", "version", "openai-beta", "session_id", "conversation_id", "content-type",
    "content-encoding", "accept", "accept-encoding", "x-request-id",
}
RESP_HEADER_RE = re.compile(
    r"^(request-id|x-request-id|anthropic-request-id|x-oai-request-id|openai-request-id|cf-ray|"
    r"openai-processing-ms|openai-model|openai-version|x-envoy-upstream-service-time|x-should-retry|"
    r"retry-after|content-type|content-encoding|anthropic-ratelimit-[a-z0-9-]+|x-ratelimit-[a-z0-9-]+|"
    r"x-codex-[a-z0-9-]+)$"
)
SECRETISH = re.compile(r"auth|cookie|token|key|secret|session-token|password", re.I)
TYPE_RE = re.compile(rb'"type"\s*:\s*"([^"\\]{1,80})"')
SSE_INTEREST = {
    "message_start", "message_delta", "message_stop", "error",
    "response.created", "response.completed", "response.failed", "response.incomplete", "response.done",
}
WS_TERMINAL = {"response.completed", "response.failed", "response.incomplete", "response.done", "error"}


def _scalar(v):
    if isinstance(v, bool) or v is None or isinstance(v, int):
        return v
    if isinstance(v, float):
        return v if math.isfinite(v) else None
    if isinstance(v, str):
        return v[:200]
    return None


def _numeric_tree(v, depth: int = 0):
    """Keep finite numbers (and short strings) from a usage object, up to depth 3."""
    if isinstance(v, dict) and depth < 3:
        out = {}
        for k, x in list(v.items())[:64]:
            y = _numeric_tree(x, depth + 1)
            if y is not None and y != {}:
                out[str(k)[:64]] = y
        return out
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return v if math.isfinite(v) else None
    if isinstance(v, str) and len(v) <= 40:
        return v
    return None


def _err(e) -> dict | None:
    if isinstance(e, dict):
        out = {k: _scalar(e.get(k)) for k in ("type", "code", "param") if _scalar(e.get(k)) is not None}
        msg = e.get("message")
        if isinstance(msg, str):
            out["message"] = msg[:300]
        return out
    if isinstance(e, str):
        return {"message": e[:300]}
    return None


def request_fields(obj) -> dict:
    out: dict = {}
    if not isinstance(obj, dict):
        return out
    srcs = [obj] + ([obj["response"]] if isinstance(obj.get("response"), dict) else [])
    for src in srcs:
        for k in ("model", "stream", "max_tokens", "max_output_tokens", "service_tier", "effort", "temperature"):
            if k in src and f"req_{k}" not in out and _scalar(src[k]) is not None:
                out[f"req_{k}"] = _scalar(src[k])
        th = src.get("thinking")
        if isinstance(th, dict) and "req_thinking" not in out:
            out["req_thinking"] = {k: _scalar(th[k]) for k in ("type", "budget_tokens") if k in th}
        oc = src.get("output_config")
        if isinstance(oc, dict) and "effort" in oc and "req_output_effort" not in out:
            out["req_output_effort"] = _scalar(oc["effort"])
        rs = src.get("reasoning")
        if isinstance(rs, dict) and "req_reasoning" not in out:
            out["req_reasoning"] = {k: _scalar(rs[k]) for k in ("effort", "summary") if k in rs}
        tx = src.get("text")
        if isinstance(tx, dict) and "verbosity" in tx and "req_text_verbosity" not in out:
            out["req_text_verbosity"] = _scalar(tx["verbosity"])
    return out


def apply_event(info: dict, typ: str, obj) -> None:
    if not isinstance(obj, dict):
        return
    seen = info.setdefault("events_seen", [])
    if len(seen) < 24 and typ not in seen:
        seen.append(typ)
    if typ == "message_start":
        m = obj.get("message") or {}
        if isinstance(m, dict):
            info["resp_model"] = _scalar(m.get("model"))
            info["resp_id"] = _scalar(m.get("id"))
            info["_usage_start"] = _numeric_tree(m.get("usage")) or {}
    elif typ == "message_delta":
        d = obj.get("delta") or {}
        if isinstance(d, dict) and d.get("stop_reason") is not None:
            info["stop_reason"] = _scalar(d.get("stop_reason"))
        info["_usage_delta"] = _numeric_tree(obj.get("usage")) or {}
    elif typ == "message_stop":
        info["completed"] = True
    elif typ.startswith("response."):
        r = obj.get("response") if isinstance(obj.get("response"), dict) else obj
        if r.get("model"):
            info["resp_model"] = _scalar(r.get("model"))
        if r.get("id"):
            info["resp_id"] = _scalar(r.get("id"))
        if r.get("status"):
            info["resp_status"] = _scalar(r.get("status"))
        if r.get("usage"):
            info["usage"] = _numeric_tree(r.get("usage"))
        if r.get("error"):
            info["error"] = _err(r.get("error"))
        if typ in WS_TERMINAL:
            info["terminal_event"] = typ
            info["completed"] = typ in ("response.completed", "response.done")
    elif typ == "error":
        info["error"] = _err(obj.get("error") if obj.get("error") is not None else obj)
        info["terminal_event"] = "error"
    if "_usage_start" in info or "_usage_delta" in info:
        merged = dict(info.get("_usage_start") or {})
        merged.update(info.get("_usage_delta") or {})
        info["usage"] = merged


def json_response_fields(body: bytes) -> dict:
    out: dict = {}
    if not body or len(body) > MAX_JSON_BODY:
        return out
    try:
        obj = json.loads(body)
    except ValueError:
        return {"resp_unparsed": True}
    if not isinstance(obj, dict):
        return out
    if obj.get("type") == "error" or ("error" in obj and "model" not in obj):
        out["error"] = _err(obj.get("error"))
    if obj.get("model"):
        out["resp_model"] = _scalar(obj.get("model"))
    if obj.get("id"):
        out["resp_id"] = _scalar(obj.get("id"))
    for k in ("stop_reason", "status"):
        if obj.get(k) is not None:
            out[f"resp_{k}" if k == "status" else k] = _scalar(obj.get(k))
    if obj.get("usage"):
        out["usage"] = _numeric_tree(obj.get("usage"))
    return out


def _make_decoder(encoding: str | None):
    enc = (encoding or "").strip().lower()
    if enc in ("", "identity"):
        return None
    if enc in ("gzip", "x-gzip", "deflate"):
        d = zlib.decompressobj(47)
        return d.decompress
    if enc == "br":
        try:
            import brotli  # type: ignore

            return brotli.Decompressor().process
        except Exception:
            return False
    if enc == "zstd":
        for mod in ("compression.zstd", "backports.zstd"):
            try:
                z = __import__(mod, fromlist=["ZstdDecompressor"])
                return z.ZstdDecompressor().decompress
            except Exception:
                continue
        return False
    return False


class SSEObserver:
    """Per-chunk passthrough that parses SSE events on the side (never alters bytes)."""

    def __init__(self, encoding: str | None, t0: float) -> None:
        self.t0 = t0
        self.buf = bytearray()
        self.event: str | None = None
        self.data: list[bytes] = []
        self.data_len = 0
        self.skip = False
        self.n_events = 0
        self.bytes = 0
        self.first_chunk_ms: float | None = None
        self.info: dict = {}
        self.decoder = _make_decoder(encoding)
        if self.decoder is False:
            self.info["resp_unparsed_encoding"] = encoding

    def __call__(self, chunk: bytes) -> bytes:
        try:
            self._feed(chunk)
        except Exception as e:  # parsing must never break the passthrough
            self.info.setdefault("parse_error", repr(e)[:200])
        return chunk

    def _feed(self, chunk: bytes) -> None:
        if chunk and self.first_chunk_ms is None:
            self.first_chunk_ms = round((time.monotonic() - self.t0) * 1000, 3)
        self.bytes += len(chunk)
        if self.decoder is False:
            return
        data = self.decoder(chunk) if (self.decoder and chunk) else chunk
        self.buf += data
        while True:
            i = self.buf.find(b"\n")
            if i < 0:
                break
            line = bytes(self.buf[:i]).rstrip(b"\r")
            del self.buf[: i + 1]
            self._line(line)
        if len(self.buf) > MAX_EVENT_BYTES:
            self.buf.clear()
            self.info["sse_overflow"] = True
        if chunk == b"":
            if self.buf:
                self._line(bytes(self.buf).rstrip(b"\r"))
                self.buf.clear()
            self._dispatch()

    def _line(self, line: bytes) -> None:
        if not line:
            self._dispatch()
            return
        if line.startswith(b":"):
            return
        field, _, value = line.partition(b":")
        if value.startswith(b" "):
            value = value[1:]
        if field == b"event":
            self.event = value.decode("utf-8", "replace")
            self.skip = self.event not in SSE_INTEREST
        elif field == b"data" and not self.skip:
            self.data_len += len(value)
            if self.data_len <= MAX_EVENT_BYTES:
                self.data.append(value)

    def _dispatch(self) -> None:
        if self.event is None and not self.data:
            return
        self.n_events += 1
        typ, data = self.event, b"\n".join(self.data)
        self.event, self.data, self.data_len, self.skip = None, [], 0, False
        if typ is None or typ not in SSE_INTEREST:
            m = TYPE_RE.search(data[:256])
            typ = m.group(1).decode("utf-8", "replace") if m else typ
        if typ not in SSE_INTEREST or not data:
            return
        try:
            obj = json.loads(data)
        except ValueError:
            return
        apply_event(self.info, typ, obj)

    def summary(self) -> dict:
        out = {k: v for k, v in self.info.items() if not k.startswith("_")}
        out.update(sse_events=self.n_events, resp_bytes=self.bytes, first_body_ms=self.first_chunk_ms)
        return out


class ByteCounter:
    def __init__(self) -> None:
        self.bytes = 0

    def __call__(self, chunk: bytes) -> bytes:
        self.bytes += len(chunk)
        return chunk


# ---------------------------------------------------------------------------
# the mitmproxy addon
# ---------------------------------------------------------------------------


def _ms(t0: float) -> float:
    return round((time.monotonic() - t0) * 1000, 3)


def _addon_sha256() -> str | None:
    return sha256_file(os.path.abspath(__file__))


class CallCap:
    def __init__(self) -> None:
        self.cfg: Config | None = None
        self.ledger: Ledger | None = None
        self.fatal: str | None = None
        self.state: dict[str, dict] = {}
        self.marker_written = False
        try:
            self.cfg = Config(os.environ)
            self.ledger = Ledger(self.cfg.ledger_path, self.cfg.run_id)
        except Exception as e:  # fail closed: refuse everything, never write START
            self.fatal = f"{type(e).__name__}: {e}"
            log.error("callcap FATAL (refusing all traffic): %s", self.fatal)

    # -- lifecycle -----------------------------------------------------------
    def configure(self, updated) -> None:
        if ctx is None or self.fatal:
            return
        opts = ctx.options
        # Streaming request bodies would forward bytes before the `request` hook runs,
        # i.e. before the reservation. Refuse to operate in that configuration.
        if getattr(opts, "stream_large_bodies", None):
            self.fatal = "stream_large_bodies is set; reservation-before-forward cannot be guaranteed"
        if getattr(opts, "ignore_hosts", None) or getattr(opts, "allow_hosts", None):
            self.fatal = "ignore_hosts/allow_hosts (TLS passthrough) would bypass counting"
        if self.fatal:
            log.error("callcap FATAL (refusing all traffic): %s", self.fatal)

    def running(self) -> None:
        if self.fatal or not self.ledger:
            return
        try:
            opts = ctx.options if ctx else None
            self.ledger.append({
                "type": "START",
                "schema": SCHEMA,
                "pid": os.getpid(),
                "config": self.cfg.describe(),
                "addon_sha256": _addon_sha256(),
                "mitmproxy_version": MITMPROXY_VERSION,
                "python": sys.version.split()[0],
                "resumed_max_idx": self.ledger.count,
                "connection_strategy": getattr(opts, "connection_strategy", None),
                "http2": getattr(opts, "http2", None),
                "proxyauth_enabled": bool(getattr(opts, "proxyauth", None)),
            })
        except Exception as e:
            self.fatal = f"cannot write START row: {e}"
            log.error("callcap FATAL: %s", self.fatal)

    def done(self) -> None:
        if self.fatal or not self.ledger:
            return
        with contextlib.suppress(Exception):
            self.ledger.append({"type": "STOP", "max_idx": self.ledger.count})

    # -- helpers ---------------------------------------------------------------
    def _log(self, row: dict) -> None:
        try:
            if self.ledger:
                self.ledger.append(row)
        except Exception as e:
            log.error("callcap: ledger append failed: %s", e)

    def _exhausted(self) -> None:
        if self.marker_written or not self.cfg or not self.cfg.exhaust_marker:
            return
        self.marker_written = True
        with contextlib.suppress(OSError):
            fd = os.open(self.cfg.exhaust_marker, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            os.write(fd, now_iso().encode())
            os.close(fd)

    def _refuse(self, flow, status: int, code: str, row: dict | None = None, log_row: bool = True) -> None:
        body = json.dumps({"error": code}).encode()
        headers = {"content-type": "application/json", "x-should-retry": "false", "x-callcap": code}
        flow.response = http.Response.make(status, body, headers)
        st = self.state.setdefault(flow.id, {})
        st["refused"] = code
        if log_row:
            self._log({**(row or {}), "type": "REFUSED", "reason": code, "status": status})

    @staticmethod
    def _req_info(flow) -> dict:
        req = flow.request
        path, _, query = req.path.partition("?")
        qkeys = sorted({kv.split("=", 1)[0] for kv in query.split("&") if kv})[:20] if query else []
        hdrs = {k.lower(): v[:200] for k, v in req.headers.items() if k.lower() in REQ_HEADER_KEEP and not SECRETISH.search(k)}
        return {
            "flow": flow.id,
            "method": req.method,
            "scheme": req.scheme,
            "host": req.host,
            "port": req.port,
            "authority": (req.host_header or "")[:200],
            "path": path[:512],
            "query_keys": qkeys,
            "http_version": req.http_version,
            "client_alpn": (flow.client_conn.alpn or b"").decode("ascii", "replace") or None,
            "client_sni": flow.client_conn.sni,
            "req_headers": hdrs,
        }

    @staticmethod
    def _resp_headers(resp) -> dict:
        return {k.lower(): v[:200] for k, v in resp.headers.items()
                if RESP_HEADER_RE.match(k.lower()) and not SECRETISH.search(k)}

    # -- HTTP hooks ---------------------------------------------------------------
    def http_connect(self, flow) -> None:
        try:
            if flow.response is not None:  # e.g. proxyauth already answered 407
                return
            info = {"flow": flow.id, "method": "CONNECT", "host": flow.request.host, "port": flow.request.port,
                    "channel": "connect"}
            if self.fatal:
                self._refuse(flow, 503, "CALLCAP_FATAL", {**info, "detail": self.fatal[:300]})
            elif not self.cfg.host_allowed(flow.request.host, flow.request.port):
                self._refuse(flow, 403, "HOST_NOT_ALLOWED", info)
        except Exception as e:
            self._refuse(flow, 503, "CALLCAP_INTERNAL_ERROR", {"flow": flow.id, "detail": repr(e)[:300]})
        finally:
            self.state.pop(flow.id, None)  # CONNECT flows get no response hook

    def requestheaders(self, flow) -> None:
        # never let a request body be streamed: the reservation happens in `request`
        with contextlib.suppress(Exception):
            flow.request.stream = False

    def request(self, flow) -> None:
        try:
            self._request(flow)
        except Exception as e:  # fail closed
            log.exception("callcap: request hook failed")
            with contextlib.suppress(Exception):
                self._refuse(flow, 503, "CALLCAP_INTERNAL_ERROR", {"flow": flow.id, "detail": repr(e)[:300]})

    def _request(self, flow) -> None:
        st = self.state.setdefault(flow.id, {})
        if flow.response is not None:  # answered by an earlier addon (e.g. proxyauth 407); never forwarded
            st["refused"] = "PREANSWERED"
            return
        if flow.request.stream:
            # cannot happen with the configure() guard; if it does, the bytes are already gone
            self.fatal = "request body was streamed before reservation"
        info = self._req_info(flow)
        if self.fatal:
            return self._refuse(flow, 503, "CALLCAP_FATAL", {**info, "detail": self.fatal[:300]})
        req = flow.request
        hh = (req.host_header or "").strip()
        hh_host, hh_port = hh, req.port
        if hh.count(":") == 1:
            hh_host, p = hh.split(":")
            hh_port = int(p) if p.isdigit() else -1
        hh_host = hh_host.strip("[]")
        # both the connection target (CONNECT/absolute URL) and the Host/:authority must be allowed
        if not self.cfg.host_allowed(req.host, req.port) or (hh_host and not self.cfg.host_allowed(hh_host, hh_port)):
            return self._refuse(flow, 403, "HOST_NOT_ALLOWED", info)
        is_ws = req.headers.get("upgrade", "").lower() == "websocket"
        kind = self.cfg.classify(req.host, req.path)
        info["kind"] = kind
        if kind == "unlisted":
            return self._refuse(flow, 403, "PATH_NOT_ALLOWED", info)
        body = b""
        if not is_ws:
            body = req.get_content(strict=False) or b""
            info["req_bytes"] = len(body)
            info["req_sha256"] = hashlib.sha256(body).hexdigest()
        if kind == "inference" and not is_ws:
            with contextlib.suppress(ValueError, UnicodeDecodeError, RecursionError):
                info.update(request_fields(json.loads(body)))
        if self.cfg.offline:
            return self._refuse(flow, 403, "OFFLINE", {**info, "channel": "ws_upgrade" if is_ws else "http"})
        # Codex 0.165.0 sends a counted response.create warm-up before the
        # actual request. Its reviewed client.rs handles HTTP 426 by switching
        # to HTTP, without the warm-up. Refuse locally before any WS handshake
        # or message reaches upstream. HTTP reservation/cap logic is unchanged.
        if is_ws and kind == "inference" and req.host in {"chatgpt.com", "api.openai.com"}:
            return self._refuse(flow, 426, "CODEX_HTTP_REQUIRED", {**info, "channel": "ws_upgrade"})
        st.update(kind=kind, t0=time.monotonic())
        if is_ws:
            st.update(ws=True, pending=collections.deque(), ws_other_client=0, ws_server_msgs=0)
            self._log({**info, "type": "WS_UPGRADE", "channel": "ws_upgrade"})
            return
        if kind == "inference":
            if self.cfg.force_identity:
                req.headers["accept-encoding"] = "identity"
            idx, _row = self.ledger.reserve(self.cfg.cap, {**info, "channel": "http"})
            if idx is None:
                self._exhausted()
                return self._refuse(flow, self.cfg.refuse_status, "CALLCAP_EXHAUSTED", log_row=False)
            st["idx"] = idx
            st["t0"] = time.monotonic()  # forwarding starts when this hook returns
        else:
            self._log({**info, "type": "OTHER", "channel": "http"})

    def responseheaders(self, flow) -> None:
        try:
            st = self.state.get(flow.id)
            if not st or st.get("refused") or st.get("ws"):
                return
            st["ttfb_ms"] = _ms(st["t0"])
            ct = flow.response.headers.get("content-type", "").lower()
            if st.get("kind") == "inference" and "text/event-stream" in ct:
                obs = SSEObserver(flow.response.headers.get("content-encoding"), st["t0"])
                st["obs"] = obs
                flow.response.stream = obs
            elif st.get("kind") != "inference" or "text/event-stream" in ct:
                bc = ByteCounter()
                st["bc"] = bc
                flow.response.stream = bc
            # non-streaming inference responses (JSON) are buffered and parsed in `response`
        except Exception:
            log.exception("callcap: responseheaders hook failed")

    def response(self, flow) -> None:
        st = self.state.pop(flow.id, None)
        if not st or st.get("refused"):
            return
        if st.get("ws") and flow.websocket is not None:
            self.state[flow.id] = st  # handshake succeeded: keep WS state until websocket_end
            return
        try:
            resp = flow.response
            row = {
                "type": "RESPONSE",
                "flow": flow.id,
                "kind": "ws_upgrade" if st.get("ws") else st.get("kind"),
                "host": flow.request.host,
                "path": flow.request.path.partition("?")[0][:512],
                "status": resp.status_code,
                "resp_http_version": resp.http_version,
                "server_alpn": (flow.server_conn.alpn or b"").decode("ascii", "replace") or None,
                "upstream_addr": list(flow.server_conn.peername) if flow.server_conn.peername else None,
                "resp_headers": self._resp_headers(resp),
                "ttfb_ms": st.get("ttfb_ms"),
                "total_ms": _ms(st["t0"]),
            }
            if st.get("idx") is not None:
                row["idx"] = st["idx"]
            if "obs" in st:
                row.update(st["obs"].summary())
            elif "bc" in st:
                row["resp_bytes"] = st["bc"].bytes
            elif st.get("kind") == "inference":
                body = resp.get_content(strict=False) or b""
                row["resp_bytes"] = len(resp.raw_content or b"")
                row.update(json_response_fields(body))
            else:
                row["resp_bytes"] = len(resp.raw_content or b"")
            self._log(row)
        except Exception as e:
            log.exception("callcap: response hook failed")
            self._log({"type": "RESPONSE", "flow": flow.id, "idx": st.get("idx"), "kind": st.get("kind"),
                       "log_error": repr(e)[:300]})

    def error(self, flow) -> None:
        st = self.state.pop(flow.id, None)
        if not st or st.get("refused"):
            return
        row = {"type": "ERROR", "flow": flow.id, "kind": st.get("kind"), "host": flow.request.host,
               "path": flow.request.path.partition("?")[0][:512],
               "msg": (flow.error.msg if flow.error else "")[:300],
               "ttfb_ms": st.get("ttfb_ms"), "total_ms": _ms(st["t0"]) if "t0" in st else None,
               "status": flow.response.status_code if flow.response else None}
        if st.get("idx") is not None:
            row["idx"] = st["idx"]
        if "obs" in st:
            row.update(st["obs"].summary())
        if st.get("ws"):
            row["unanswered_idx"] = [i for i, _ in st.get("pending", [])]
        self._log(row)

    # -- WebSocket hooks ------------------------------------------------------------
    def websocket_start(self, flow) -> None:
        st = self.state.get(flow.id)
        if st is not None:
            st["ws_open_ms"] = _ms(st["t0"])

    def websocket_message(self, flow) -> None:
        msg = flow.websocket.messages[-1]
        if msg.injected:
            return
        st = self.state.get(flow.id)
        try:
            if st is None or self.fatal:
                # unknown or broken state: fail closed for client->server traffic
                if msg.from_client:
                    msg.drop()
                    self._log({"type": "REFUSED", "reason": "CALLCAP_FATAL" if self.fatal else "WS_NO_STATE",
                               "flow": flow.id, "channel": "ws"})
                    self._close_ws(flow)
                return
            if msg.from_client:
                self._ws_client(flow, msg, st)
            else:
                self._ws_server(flow, msg, st)
        except Exception as e:
            log.exception("callcap: websocket_message failed")
            if msg.from_client:  # fail closed
                msg.drop()
                self._log({"type": "REFUSED", "reason": "CALLCAP_INTERNAL_ERROR", "flow": flow.id,
                           "channel": "ws", "detail": repr(e)[:300]})
                self._close_ws(flow)

    def _ws_client(self, flow, msg, st) -> None:
        obj, typ = None, None
        try:
            obj = json.loads(msg.content)
            typ = obj.get("type") if isinstance(obj, dict) else None
        except (ValueError, UnicodeDecodeError, RecursionError):
            pass
        if st.get("kind") != "inference":
            st["ws_other_client"] += 1
            return
        conservative = typ is None
        if not conservative and typ not in self.cfg.ws_count_types:
            st["ws_other_client"] += 1
            return
        fields = {"flow": flow.id, "channel": "ws", "host": flow.request.host,
                  "path": flow.request.path.partition("?")[0][:512], "ws_type": typ,
                  "ws_bytes": len(msg.content), "ws_sha256": hashlib.sha256(msg.content).hexdigest(),
                  "conservative": conservative, **request_fields(obj)}
        idx, _row = self.ledger.reserve(self.cfg.cap, fields)
        if idx is None:
            msg.drop()
            self._exhausted()
            err = {"type": "error", "status": self.cfg.refuse_status,
                   "error": {"type": "callcap_exhausted", "code": "CALLCAP_EXHAUSTED",
                             "message": "callcap: upstream request cap exhausted"}}
            with contextlib.suppress(Exception):
                ctx.master.commands.call("inject.websocket", flow, True, json.dumps(err).encode(), True)
            self._close_ws(flow)
            return
        if not conservative:  # unparseable messages are counted but expect no reply; keep the FIFO aligned
            st["pending"].append([idx, time.monotonic(), None])

    def _ws_server(self, flow, msg, st) -> None:
        st["ws_server_msgs"] += 1
        m = TYPE_RE.search(msg.content[:256])
        typ = m.group(1).decode("utf-8", "replace") if m else None
        if typ not in SSE_INTEREST or not st.get("pending"):
            return
        head = st["pending"][0]
        if head[2] is None:
            head[2] = _ms(head[1])  # time to first server event for this request
        if typ not in WS_TERMINAL:
            return
        info: dict = {}
        with contextlib.suppress(ValueError, UnicodeDecodeError, RecursionError):
            apply_event(info, typ, json.loads(msg.content))
        idx, t0, ttfb = st["pending"].popleft()
        self._log({"type": "WS_RESPONSE", "kind": "inference", "flow": flow.id, "idx": idx, "ws_type": typ,
                   "ttfb_ms": ttfb, "total_ms": _ms(t0),
                   **{k: v for k, v in info.items() if not k.startswith("_")}})

    def websocket_end(self, flow) -> None:
        st = self.state.pop(flow.id, None)
        if st is None:
            return
        ws = flow.websocket
        self._log({"type": "WS_CLOSE", "flow": flow.id, "kind": st.get("kind"), "host": flow.request.host,
                   "close_code": ws.close_code if ws else None,
                   "closed_by_client": ws.closed_by_client if ws else None,
                   "unanswered_idx": [p[0] for p in st.get("pending", [])],
                   "other_client_msgs": st.get("ws_other_client"), "server_msgs": st.get("ws_server_msgs"),
                   "total_ms": _ms(st["t0"]) if "t0" in st else None})

    def _close_ws(self, flow) -> None:
        """Close the client connection shortly after (so an injected error frame goes out first)."""
        import asyncio

        def _do() -> None:
            try:
                ps = ctx.master.addons.get("proxyserver")
                handler = ps.connections.get(flow.client_conn.id)
                if handler is not None:
                    handler.close_connection(flow.client_conn)
            except Exception as e:  # the message was already dropped; closing is best effort
                log.warning("callcap: could not close websocket: %s", e)

        with contextlib.suppress(Exception):
            asyncio.get_running_loop().call_later(0.2, _do)

    # -- non-HTTP traffic is never relayed ---------------------------------------
    def tcp_start(self, flow) -> None:
        self._log({"type": "REFUSED", "reason": "NON_HTTP_TCP", "flow": flow.id,
                   "host": (flow.server_conn.address or ("?",))[0] if flow.server_conn else None})
        with contextlib.suppress(Exception):
            flow.kill()

    def udp_start(self, flow) -> None:
        self._log({"type": "REFUSED", "reason": "NON_HTTP_UDP", "flow": flow.id})
        with contextlib.suppress(Exception):
            flow.kill()

    def tls_failed_client(self, data) -> None:
        # typical cause: the client does not trust the per-run CA (diagnostic only; nothing forwarded)
        with contextlib.suppress(Exception):
            self._log({"type": "TLS_CLIENT_FAILED", "sni": data.context.client.sni,
                       "error": str(data.conn.error)[:300] if data.conn.error else None})

    def tls_failed_server(self, data) -> None:
        with contextlib.suppress(Exception):
            self._log({"type": "TLS_SERVER_FAILED", "sni": data.conn.sni,
                       "error": str(data.conn.error)[:300] if data.conn.error else None})


if ADDON_ROLE:
    addons = [CallCap()]


# ---------------------------------------------------------------------------
# tool role: verify / receipt
# ---------------------------------------------------------------------------


def _cmd_verify(argv: list[str]) -> int:
    import argparse

    ap = argparse.ArgumentParser(prog="callcap_addon.py verify")
    ap.add_argument("ledger")
    ap.add_argument("--run", default=None)
    a = ap.parse_args(argv)
    rows, status = read_ledger(a.ledger)
    out = {"ledger": status, "summary": summarize(rows, a.run)}
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0 if status["chain_ok"] else 1


def _cmd_receipt(argv: list[str]) -> int:
    import argparse

    ap = argparse.ArgumentParser(prog="callcap_addon.py receipt")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    E = os.environ.get
    run_id = E("CALLCAP_RUN_ID")
    ledger_path = E("CALLCAP_LEDGER")
    rows, status = read_ledger(ledger_path)
    summ = summarize(rows, run_id)
    starts = [r for r in rows if r.get("type") == "START" and r.get("run") == run_id]
    stops = [r for r in rows if r.get("type") == "STOP" and r.get("run") == run_id]
    argv_file = E("CALLCAP_R_ARGV_FILE")
    child_argv: list[str] = []
    if argv_file and os.path.exists(argv_file):
        with open(argv_file, "rb") as f:
            child_argv = [x.decode("utf-8", "surrogateescape") for x in f.read().split(b"\0")[:-1]]
    env_names: list[str] = []
    if E("CALLCAP_R_ENV_NAMES") and os.path.exists(E("CALLCAP_R_ENV_NAMES")):
        with open(E("CALLCAP_R_ENV_NAMES")) as f:
            env_names = [x for x in f.read().split("\n") if x]
    cap = int(E("CALLCAP_MAX", "0"))
    max_idx = status.get("max_idx", 0)
    run_res = [r for r in rows if r.get("type") == "RESERVE" and r.get("run") == run_id]
    exit_status = E("CALLCAP_R_EXIT_STATUS")
    receipt = {
        "schema": "callcap-receipt/1",
        "run_id": run_id,
        "started_utc": E("CALLCAP_R_STARTED"),
        "ended_utc": now_iso(),
        "argv": child_argv,
        "argv0_resolved": E("CALLCAP_R_ARGV0_PATH") or None,
        "argv0_sha256": E("CALLCAP_R_ARGV0_SHA256") or None,
        "child_env_sha256": E("CALLCAP_R_ENV_SHA256") or None,
        "child_env_names": env_names,
        "policy": {
            "cap": cap,
            "preset": E("CALLCAP_PRESET") or None,
            "allow_hosts": [h for h in (E("CALLCAP_ALLOW_HOSTS") or "").split(",") if h],
            "inference_paths": E("CALLCAP_INFERENCE_PATHS") or None,
            "other_paths": E("CALLCAP_OTHER_PATHS") or None,
            "ws_count_types": E("CALLCAP_WS_COUNT_TYPES", "response.create"),
            "offline": E("CALLCAP_OFFLINE", "0") == "1",
            "kill_on_exhaust": E("CALLCAP_KILL_ON_EXHAUST", "1") == "1",
        },
        "isolation": {
            "netns": E("CALLCAP_R_NETNS") == "1",
            "bwrap_version": E("CALLCAP_R_BWRAP_VERSION") or None,
            "relay": E("CALLCAP_R_RELAY") or None,
            "clearenv": E("CALLCAP_CLEARENV", "0") == "1",
        },
        "proxy": {
            "mitmproxy_version": starts[0].get("mitmproxy_version") if starts else None,
            "connection_strategy": starts[0].get("connection_strategy") if starts else None,
            "addon_sha256": E("CALLCAP_R_ADDON_SHA256") or None,
            "addon_sha256_in_start_row": starts[0].get("addon_sha256") if starts else None,
            "wrapper_sha256": E("CALLCAP_R_WRAPPER_SHA256") or None,
            "listen": E("CALLCAP_R_LISTEN") or None,
            "proxyauth": E("CALLCAP_PROXYAUTH", "1") == "1",
            "start_row_seen": bool(starts),
            "stop_row_seen": bool(stops),
        },
        "ca": {
            "cert_sha256": E("CALLCAP_R_CA_SHA256") or None,
            "private_key_deleted": E("CALLCAP_R_CA_KEY_DELETED") == "1",
        },
        "ledger": {
            "path": status.get("path"),
            "chain_ok": status.get("chain_ok"),
            "error": status.get("error"),
            "rows": status.get("rows"),
            "final_chain_hash": status.get("final_chain_hash"),
            "ledger_max_idx": max_idx,
        },
        "counts": summ,
        "bound": {
            "cap": cap,
            "forwarded_inference_upper_bound": max_idx,
            "this_run_reserved": len(run_res),
            "holds": bool(status.get("chain_ok")) and max_idx <= cap and bool(starts),
            "fail_closed_isolation": E("CALLCAP_R_NETNS") == "1",
        },
        "exhausted": summ.get("refused_by_reason", {}).get("CAP_EXHAUSTED", 0) > 0,
        "killed_on_exhaustion": E("CALLCAP_R_KILLED") == "1",
        "timed_out": E("CALLCAP_R_TIMED_OUT") == "1",
        "exit_status": int(exit_status) if exit_status not in (None, "") else None,
        "wrapper_status": E("CALLCAP_R_WRAPPER_STATUS") or None,
    }
    tmp = a.out + ".tmp"
    with open(tmp, "w") as f:
        json.dump(receipt, f, indent=2, sort_keys=True)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, a.out)
    return 0 if status.get("chain_ok") else 1


def main(argv: list[str]) -> int:
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    if argv[0] == "verify":
        return _cmd_verify(argv[1:])
    if argv[0] == "receipt":
        return _cmd_receipt(argv[1:])
    print(f"unknown command {argv[0]!r}; use verify|receipt", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
