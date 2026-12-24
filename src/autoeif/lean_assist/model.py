"""One model call of ``lean-assist``: the provider, a per-call directory, and the token counts.

Every call goes through :class:`autoeif.runtime_providers.RuntimeProvider`, so the provider file's budgets
(``max_calls``, ``max_prompt_bytes``, ``max_output_tokens``, ``wall_s`` ...) bind it and the provider ledger counts it.
A call keeps its prompt and its reply in its own directory; a rerun with the same prompt and the same model (provider kind,
model, reasoning effort) reuses the stored reply and asks nothing (so a resumed run never spends a call twice); a reply stored
for another model is never reused.

A :class:`Meter` counts the calls and tokens of a run, converts them into USD when the provider file carries a price table
(:mod:`autoeif.lean_assist.pricing`), appends one row per call to a cost ledger and refuses a new request once the cost ceiling is
reached. Several clients (the attempts of a run, the candidates of a statement) share one meter, so the ledger and the ceiling
cover the run as a whole.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from .pricing import Prices


class ProviderUnavailable(RuntimeError):
    """The model could not be asked at all (a budget or a configuration refused it); asking again cannot help.

    ``hint`` says what to change when that is known (the provider file key to raise, for example)."""

    def __init__(self, reason: str, code: str = "PROVIDER_UNAVAILABLE", hint: str = ""):
        super().__init__(reason)
        self.code = code
        self.hint = hint


@dataclass
class ModelCall:
    name: str
    ok: bool
    text: str = ""
    status: str = ""
    blocker: str = ""
    cut_off: bool = False
    cached: bool = False
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_s: float = 0.0
    requested_model: str = ""
    resolved_model: str = ""
    request_id: str = ""
    prompt_sha256: str = ""
    reply_sha256: str = ""
    stage: str = ""
    cost_usd: Optional[float] = None
    #: The call may have been billed, but the reply carried no usage block (a reply refused at the byte limit whose end could not
    #: be read, a timeout after the request was sent): its tokens and cost are counted as zero in the totals, which are then
    #: lower bounds, and as ``worst_case_usd`` (every output token used) in the cost ceiling.
    usage_unknown: bool = False
    worst_case_usd: Optional[float] = None
    #: The size of the prompt and the output limit of the call (they price ``worst_case_usd``).
    prompt_bytes: int = 0
    max_output_tokens: int = 0

    def record(self) -> Dict[str, Any]:
        """The hashes and counts of the call (never the texts)."""
        d = asdict(self)
        d.pop("text", None)
        for key in ("prompt_bytes", "max_output_tokens"):
            d.pop(key, None)
        if not d["usage_unknown"]:
            d.pop("usage_unknown")
            d.pop("worst_case_usd")
        return d


@dataclass
class Usage:
    """Totals over the calls of one run."""

    calls: int = 0
    cached_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    by_stage: Dict[str, int] = field(default_factory=dict)
    #: Calls whose usage is unknown (counted in ``calls`` with zero tokens), their worst-case cost and the cost of the others.
    unknown_calls: int = 0
    unknown_worst_case_usd: float = 0.0
    cost_usd: float = 0.0

    def add(self, stage: str, call: ModelCall) -> None:
        if call.cached:
            self.cached_calls += 1
            return
        self.calls += 1
        self.prompt_tokens += call.prompt_tokens
        self.completion_tokens += call.completion_tokens
        self.by_stage[stage] = self.by_stage.get(stage, 0) + 1
        self.cost_usd += call.cost_usd or 0.0
        if call.usage_unknown:
            self.unknown_calls += 1
            self.unknown_worst_case_usd += call.worst_case_usd or 0.0

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {"calls": self.calls, "calls_reused_from_earlier_run": self.cached_calls,
                             "prompt_tokens": self.prompt_tokens, "completion_tokens": self.completion_tokens,
                             "calls_by_stage": dict(sorted(self.by_stage.items()))}
        if self.unknown_calls:
            d["calls_with_unknown_usage"] = self.unknown_calls
        return d

    def snapshot(self) -> "Usage":
        return Usage(self.calls, self.cached_calls, self.prompt_tokens, self.completion_tokens, dict(self.by_stage),
                     self.unknown_calls, self.unknown_worst_case_usd, self.cost_usd)

    def since(self, earlier: "Usage") -> "Usage":
        """The usage added after ``earlier`` (a snapshot of this object)."""
        return Usage(self.calls - earlier.calls, self.cached_calls - earlier.cached_calls,
                     self.prompt_tokens - earlier.prompt_tokens, self.completion_tokens - earlier.completion_tokens,
                     {k: v - earlier.by_stage.get(k, 0) for k, v in self.by_stage.items() if v - earlier.by_stage.get(k, 0)},
                     self.unknown_calls - earlier.unknown_calls, self.unknown_worst_case_usd - earlier.unknown_worst_case_usd,
                     self.cost_usd - earlier.cost_usd)


class Meter:
    """The calls, tokens and cost of a run, shared by the clients that belong to it.

    The cost ledger (one JSON row per call, appended as the call is booked) is the record of what the run directory has spent: the
    rows of replies obtained from a provider are summed at the start of an invocation, so a run that is continued after a stop
    keeps its running total and its ceiling.

    A call is priced as one call (a price table may have a tier for long prompts). A call whose usage is unknown (``usage_unknown``:
    the reply was refused or lost although the request may have been billed) counts as zero tokens in the totals, which are then
    lower bounds and say so; the cost ceiling counts such a call at its worst case, when a price table exists."""

    def __init__(self, *, prices: Optional[Prices] = None, max_cost_usd: Optional[float] = None,
                 ledger: Optional[Path | str] = None):
        self.prices = prices
        self.max_cost_usd = max_cost_usd
        self.ledger = Path(ledger) if ledger else None
        self.usage = Usage()
        self.calls: List[ModelCall] = []
        #: Calls and tokens that earlier invocations on the same run directory obtained from the provider.
        self.prior_calls = self.prior_prompt_tokens = self.prior_completion_tokens = 0
        self.prior_unknown_calls = 0
        self.prior_cost_usd = self.prior_unknown_worst_case_usd = 0.0
        for row in _ledger_rows(self.ledger):
            if not row.get("cached"):
                p, c = int(row.get("prompt_tokens", 0) or 0), int(row.get("completion_tokens", 0) or 0)
                self.prior_calls += 1
                self.prior_prompt_tokens += p
                self.prior_completion_tokens += c
                if prices is not None:
                    self.prior_cost_usd += prices.cost(p, c)
                if row.get("usage_unknown"):
                    self.prior_unknown_calls += 1
                    self.prior_unknown_worst_case_usd += float(row.get("worst_case_usd") or 0.0)

    def total_tokens(self) -> tuple[int, int]:
        return (self.usage.prompt_tokens + self.prior_prompt_tokens, self.usage.completion_tokens + self.prior_completion_tokens)

    def unknown_calls(self) -> int:
        """Calls of the run directory whose usage is unknown."""
        return self.usage.unknown_calls + self.prior_unknown_calls

    def spent_usd(self) -> Optional[float]:
        """The USD spent on this run directory so far, from the calls whose usage is known (``None`` without a price table): a
        lower bound when :meth:`unknown_calls` is not zero."""
        return None if self.prices is None else self.prior_cost_usd + self.usage.cost_usd

    def committed_usd(self) -> Optional[float]:
        """What the cost ceiling compares with: :meth:`spent_usd` plus the worst case of every call of unknown usage."""
        spent = self.spent_usd()
        return None if spent is None else spent + self.prior_unknown_worst_case_usd + self.usage.unknown_worst_case_usd

    def cost_of(self, usage: Usage) -> Optional[float]:
        return None if self.prices is None else usage.cost_usd

    def worst_case_of(self, prompt_bytes: int, max_output_tokens: int) -> Optional[float]:
        """The cost of a call that sends ``prompt_bytes`` and returns ``max_output_tokens`` (``None`` without a price table)."""
        from .pricing import tokens_of

        return None if self.prices is None else self.prices.cost(tokens_of(prompt_bytes), max_output_tokens)

    def run_total(self) -> Dict[str, Any]:
        """Calls, tokens and (with prices) USD of the whole run directory. With calls of unknown usage the figures are lower bounds:
        ``calls_with_unknown_usage`` says how many, and ``lower_bound`` is true."""
        prompt, completion = self.total_tokens()
        total: Dict[str, Any] = {"calls": self.usage.calls + self.prior_calls, "prompt_tokens": prompt, "completion_tokens": completion}
        if self.prices is not None:
            total["cost_usd"] = round(self.spent_usd() or 0.0, 6)
        unknown = self.unknown_calls()
        if unknown:
            total["lower_bound"] = True
            total["calls_with_unknown_usage"] = unknown
            if self.prices is not None:
                total["cost_usd_upper_bound"] = round(self.committed_usd() or 0.0, 6)
        return total

    def check_ceiling(self) -> None:
        committed = self.committed_usd()
        if self.max_cost_usd is not None and committed is not None and committed >= self.max_cost_usd:
            unknown = self.unknown_calls()
            spent = self.spent_usd() or 0.0
            counted = (f"{committed:.4f} USD committed: {spent:.4f} USD on calls of known usage plus "
                       f"{committed - spent:.4f} USD, the worst case of {unknown} call{'s' if unknown != 1 else ''} "
                       "with unknown usage" if unknown else f"{committed:.4f} USD spent")
            raise ProviderUnavailable(f"the cost ceiling of {self.max_cost_usd:g} USD was reached ({counted}); no further "
                                      "model call was made", "COST_LIMIT")

    def book(self, call: ModelCall) -> None:
        """Count ``call``, price it and append its row to the cost ledger."""
        if self.prices is not None:
            call.cost_usd = round(self.prices.cost(call.prompt_tokens, call.completion_tokens), 6)
            if call.usage_unknown and not call.cached:
                call.worst_case_usd = round(self.worst_case_of(call.prompt_bytes, call.max_output_tokens) or 0.0, 6)
        self.usage.add(call.stage, call)
        self.calls.append(call)
        if self.ledger is not None:
            row: Dict[str, Any] = {"call": call.name, "stage": call.stage, "cached": call.cached,
                                   "prompt_tokens": call.prompt_tokens, "completion_tokens": call.completion_tokens}
            if call.usage_unknown:
                row["usage_unknown"] = True
                if call.worst_case_usd is not None:
                    row["worst_case_usd"] = call.worst_case_usd
            if self.prices is not None:
                row["cost_usd"] = call.cost_usd
                row["running_total_usd"] = round(self.spent_usd() or 0.0, 6)
            self.ledger.parent.mkdir(parents=True, exist_ok=True)
            with self.ledger.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, sort_keys=True) + "\n")


def _ledger_rows(path: Optional[Path]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if path is None or not path.is_file():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            value = json.loads(line)
        except ValueError:
            continue
        if isinstance(value, dict):
            rows.append(value)
    return rows


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _tokens(usage: Optional[Dict[str, int]]) -> tuple[int, int]:
    u = usage or {}
    return (int(u.get("prompt_tokens", u.get("input_tokens", 0)) or 0),
            int(u.get("completion_tokens", u.get("output_tokens", 0)) or 0))


class ModelClient:
    """Asks a provider and stores each call under ``root/<name>/``."""

    def __init__(self, provider: Any, root: Path | str, *, log: Optional[Callable[[str], None]] = None,
                 stage_providers: Optional[Dict[str, Any]] = None, meter: Optional[Meter] = None):
        self.provider = provider
        self.meter = meter if meter is not None else Meter()
        #: stage -> provider, for a stage that is asked with settings of its own (its reasoning effort); the others use
        #: ``provider``. All of them share one ledger, so the provider file's budgets bind the run as a whole.
        self.stage_providers = dict(stage_providers or {})
        self.root = Path(root)
        self.log = log or (lambda message: None)

    @property
    def usage(self) -> Usage:
        return self.meter.usage

    @property
    def calls(self) -> List[ModelCall]:
        return self.meter.calls

    def sibling(self, root: Path | str) -> "ModelClient":
        """A client with the same provider and meter whose calls are stored under ``root``."""
        return ModelClient(self.provider, root, log=self.log, stage_providers=self.stage_providers, meter=self.meter)

    @property
    def config(self) -> Any:
        return getattr(self.provider, "config", None)

    def model_key(self, stage: str) -> str:
        """The identity a stored reply is tied to: provider kind, requested model and reasoning effort of ``stage``'s provider."""
        cfg = getattr(self.stage_providers.get(stage, self.provider), "config", None)
        return "/".join(str(getattr(cfg, a, "") or "") for a in ("provider", "requested_model", "reasoning_effort"))

    def label(self) -> str:
        c = self.config
        return f"{getattr(c, 'provider', type(self.provider).__name__)}/{getattr(c, 'requested_model', '?')}"

    def ask(self, name: str, prompt: str, *, stage: str) -> ModelCall:
        from ..runtime_providers import (
            ProviderLimit,
            ProviderNotRun,
            ProviderReply,
            ProviderTransportError,
        )

        d = self.root / name
        d.mkdir(parents=True, exist_ok=True)
        psha = _sha(prompt)
        key = self.model_key(stage)
        stored = _read_json(d / "reply.json")
        if stored and stored.get("prompt_sha256") == psha and stored.get("model_key") == key \
                and stored.get("reply", {}).get("status") == "PROPOSAL_RETURNED":
            try:
                earlier = ProviderReply(**stored["reply"])
            except TypeError:
                earlier = None
            if earlier is not None:
                call = self._call(name, earlier, psha, cached=True)
                call.stage = stage
                self.meter.book(call)
                return call
        self.meter.check_ceiling()
        _write(d / "prompt.txt", prompt)
        reply: Any
        try:
            reply = self.stage_providers.get(stage, self.provider).request(prompt)
        except ProviderLimit as exc:
            if getattr(exc, "last_reply", None) is None:
                raise ProviderUnavailable(str(exc), "PROVIDER_LIMIT") from exc
            reply = exc.last_reply
        except (ProviderNotRun, ProviderTransportError) as exc:
            raise ProviderUnavailable(str(exc), "PROVIDER_NOT_RUN") from exc
        _write(d / "reply.json", json.dumps({"prompt_sha256": psha, "model_key": key, "reply": asdict(reply)}, indent=1,
                                            sort_keys=True))
        if reply.status == "NOT_RUN":
            raise ProviderUnavailable(f"the model was not run ({reply.blocker or 'NOT_RUN'})", "PROVIDER_NOT_RUN")
        call = self._call(name, reply, psha, cached=False)
        if reply.ok:
            _write(d / "reply.txt", reply.final_text)
        call.stage = stage
        call.prompt_bytes = len(prompt.encode("utf-8"))
        call.max_output_tokens = int(getattr(getattr(self.stage_providers.get(stage, self.provider), "config", None),
                                             "max_output_tokens", 0) or 0)
        self.meter.book(call)
        if not reply.ok and (reply.blocker or "").endswith("reply_byte_limit"):
            # The provider file's byte limit threw a whole reply away; every further call would meet it again.
            from ..runtime_providers import reply_byte_limit_advice

            provider_config = getattr(self.stage_providers.get(stage, self.provider), "config", None)
            scaled = getattr(provider_config, "with_scaled_byte_limits", None)
            reason, hint = reply_byte_limit_advice(scaled() if callable(scaled) else provider_config, reply.failure_diagnostics)
            raise ProviderUnavailable(f"model call failed ({reply.blocker}): {reason}", "PROVIDER_FAILURES", hint)
        return call

    @staticmethod
    def _call(name: str, reply: Any, psha: str, *, cached: bool) -> ModelCall:
        p, c = _tokens(reply.usage)
        text = reply.final_text if reply.ok else ""
        unknown = (not cached and not reply.ok and not (p or c)
                   and bool((reply.failure_diagnostics or {}).get("usage_unknown")))
        return ModelCall(name=name, ok=bool(reply.ok), text=text, status=reply.status, blocker=reply.blocker or "",
                         cut_off="reply_incomplete" in (reply.blocker or ""), cached=cached, prompt_tokens=p,
                         completion_tokens=c, latency_s=float(reply.latency_s or 0.0),
                         requested_model=reply.requested_model or "", resolved_model=reply.resolved_model or "",
                         request_id=reply.request_id, prompt_sha256=psha, reply_sha256=_sha(text) if text else "",
                         usage_unknown=unknown)


def _read_json(path: Path) -> Optional[dict]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def _write(path: Path, data: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(data, encoding="utf-8")
    os.replace(tmp, path)
