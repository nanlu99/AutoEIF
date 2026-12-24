"""Model providers, configured ONLY through environment variables (no key is ever read from a file, printed or stored).

provider      what it talks to                          environment variables
-----------   ---------------------------------------   ------------------------------------------------------------
openai        any OpenAI-compatible /chat/completions   MR_OPENAI_BASE_URL (default https://api.openai.com/v1)
              endpoint (hosted API, DeepSeek, ...)      key read from the variable named by --api-key-env
                                                        (default OPENAI_API_KEY)
vllm          a local vLLM / OpenAI-compatible server   MR_VLLM_BASE_URL (default http://127.0.0.1:8000/v1); the
                                                        Authorization header is sent only if MR_VLLM_API_KEY is set
anthropic     Anthropic Messages API                    ANTHROPIC_API_KEY (or the variable named by --api-key-env),
                                                        optional ANTHROPIC_BASE_URL
mock          no network: a deterministic canned reply  none (for dry runs and tests)

Every provider returns the same record: {ok, content, finish_reason, usage, returned_model, seconds, error, request}
where `request` holds the sampling settings that were sent (never headers, never the key).
Sampling: nothing is sent unless asked for (--temperature/--top-p/--seed); max_tokens defaults to 32000.
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request


def _post(url, headers, body, timeout):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json", **headers})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def _fail(t0, exc, request):
    detail = ""
    if isinstance(exc, urllib.error.HTTPError):
        try:
            detail = exc.read().decode(errors="replace")[:1000]
        except Exception:  # noqa: BLE001
            pass
    return {"ok": False, "content": "", "finish_reason": None, "usage": None, "returned_model": None,
            "seconds": time.time() - t0, "error": f"{type(exc).__name__}: {exc} {detail}".strip(), "request": request}


class OpenAICompatible:
    def __init__(self, base_url, key, model, **gen):
        self.base_url, self.key, self.model, self.gen = base_url.rstrip("/"), key, model, gen

    def chat(self, messages, timeout=1800.0):
        body = {"model": self.model, "messages": messages, "max_tokens": self.gen.get("max_tokens", 32000)}
        for k in ("temperature", "top_p", "seed"):
            if self.gen.get(k) is not None:
                body[k] = self.gen[k]
        headers = {"Authorization": f"Bearer {self.key}"} if self.key else {}
        t0 = time.time()
        try:
            resp = _post(self.base_url + "/chat/completions", headers, body, timeout)
            ch = resp["choices"][0]
            msg = ch["message"]
            return {"ok": True, "content": msg.get("content") or "", "finish_reason": ch.get("finish_reason"),
                    "usage": resp.get("usage"), "returned_model": resp.get("model"), "seconds": time.time() - t0,
                    "error": None, "request": {k: v for k, v in body.items() if k != "messages"}}
        except Exception as exc:  # noqa: BLE001
            return _fail(t0, exc, {k: v for k, v in body.items() if k != "messages"})


class Anthropic:
    def __init__(self, base_url, key, model, **gen):
        self.base_url, self.key, self.model, self.gen = base_url.rstrip("/"), key, model, gen

    def chat(self, messages, timeout=1800.0):
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        body = {"model": self.model, "max_tokens": self.gen.get("max_tokens", 32000),
                "messages": [m for m in messages if m["role"] != "system"]}
        if system:
            body["system"] = system
        for k in ("temperature", "top_p"):
            if self.gen.get(k) is not None:
                body[k] = self.gen[k]
        headers = {"x-api-key": self.key, "anthropic-version": "2023-06-01"}
        t0 = time.time()
        try:
            resp = _post(self.base_url + "/v1/messages", headers, body, timeout)
            text = "".join(b.get("text", "") for b in resp.get("content", []) if b.get("type") == "text")
            return {"ok": True, "content": text, "finish_reason": resp.get("stop_reason"), "usage": resp.get("usage"),
                    "returned_model": resp.get("model"), "seconds": time.time() - t0, "error": None,
                    "request": {k: v for k, v in body.items() if k not in ("messages", "system")}}
        except Exception as exc:  # noqa: BLE001
            return _fail(t0, exc, {k: v for k, v in body.items() if k not in ("messages", "system")})


class Mock:
    """Deterministic, offline. Replies with a needs_clarification envelope for translation prompts, a fixed verdict
    for judge prompts and a plain sentence otherwise, so every arm's plumbing can be exercised without a model."""

    def __init__(self, model="mock", **gen):
        self.model, self.gen = model, gen

    def chat(self, messages, timeout=0.0):
        text = messages[-1]["content"]
        if "VERDICT:" in text:
            out = "VERDICT: INCORRECT - mock reply."
        elif "needs_clarification" in text:
            out = json.dumps({"status": "needs_clarification", "questions": ["mock provider: no model was called"]})
        else:
            out = "mock reply (no model was called)"
        return {"ok": True, "content": out, "finish_reason": "stop", "usage": {"input_tokens": 0, "output_tokens": 0},
                "returned_model": self.model, "seconds": 0.0, "error": None, "request": {"mock": True}}


def make_provider(name, model, api_key_env=None, **gen):
    """Build a provider from the environment. Raises SystemExit with a clear message if a required variable is unset."""
    if name == "mock":
        return Mock(model, **gen)
    if name == "vllm":
        return OpenAICompatible(os.environ.get("MR_VLLM_BASE_URL", "http://127.0.0.1:8000/v1"),
                                os.environ.get("MR_VLLM_API_KEY"), model, **gen)
    if name in ("openai", "anthropic"):
        var = api_key_env or ("OPENAI_API_KEY" if name == "openai" else "ANTHROPIC_API_KEY")
        key = os.environ.get(var)
        if not key:
            raise SystemExit(f"environment variable {var} is not set (the harness reads keys from the environment only)")
        if name == "openai":
            return OpenAICompatible(os.environ.get("MR_OPENAI_BASE_URL", "https://api.openai.com/v1"), key, model, **gen)
        return Anthropic(os.environ.get("ANTHROPIC_BASE_URL", "https://api.anthropic.com"), key, model, **gen)
    raise SystemExit(f"unknown provider {name!r}")
