"""Token prices, cost estimates and the cost ceiling of ``lean-assist``.

The system ships no prices. A price table is read from the provider file when the user adds one::

    "prices_usd_per_million_tokens": {"prompt": 3.0, "completion": 15.0}

A provider that charges more for a long prompt adds the optional tier ``"long_prompt": {"threshold_tokens": N, "prompt": x,
"completion": y}``: a call whose prompt has more than N tokens is priced entirely at the tier's prices.

It sits beside ``config``, ``paths`` and ``ledger`` and is removed before the file goes to the provider loader, which accepts those
three keys only. Without a table the command reports tokens and calls and refuses ``--max-cost-usd``.

An estimate is a planning aid, not a prediction: prompt sizes are measured on the prompts the command will send (a token is taken to
be :data:`CHARS_PER_TOKEN` characters, which over-counts Lean text), the growth of the proof prompt from round to round and the
completion length of a typical call are assumptions named below.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PRICES_KEY = "prices_usd_per_million_tokens"
#: Characters per token assumed when a prompt size in bytes is turned into tokens (over-counts, so the estimate errs high).
CHARS_PER_TOKEN = 3.0
#: Assumed growth of the proof prompt per round (accepted signatures, open lemmas, errors), in tokens.
PROMPT_GROWTH_TOKENS = 2000
#: A typical proof loop: rounds used, and completion tokens of a call (capped by the output limit).
TYPICAL_PROOF_ROUNDS = 8
TYPICAL_COMPLETION_TOKENS = 8000
#: Calls of the statement stage: typical (statement, counterexample check, reading, review) and the worst case of the stage
#: (4 statement attempts, 2 counterexample checks, 3 repairs, reading, review).
TYPICAL_STATEMENT_CALLS = 4
WORST_STATEMENT_CALLS = 11


class PriceError(ValueError):
    """The price table of the provider file is not usable."""


@dataclass(frozen=True)
class LongPromptPrices:
    """The prices of a call whose prompt has more than ``threshold_tokens`` tokens (the whole call, not the excess)."""

    threshold_tokens: int
    prompt: float
    completion: float

    def record(self) -> Dict[str, Any]:
        return {"threshold_tokens": self.threshold_tokens, "prompt": self.prompt, "completion": self.completion}


@dataclass(frozen=True)
class Prices:
    prompt: float          # USD per million prompt tokens
    completion: float      # USD per million completion tokens
    long_prompt: Optional[LongPromptPrices] = None

    def cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        """The cost of ONE call (the tier depends on the prompt of that call, so totals of several calls are not priced here)."""
        tier = self.long_prompt
        if tier is not None and prompt_tokens > tier.threshold_tokens:
            return (prompt_tokens * tier.prompt + completion_tokens * tier.completion) / 1_000_000
        return (prompt_tokens * self.prompt + completion_tokens * self.completion) / 1_000_000

    def record(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {"prompt": self.prompt, "completion": self.completion}
        if self.long_prompt is not None:
            d["long_prompt"] = self.long_prompt.record()
        return d


def _price(value: Any, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise PriceError(f"{where} must be a non-negative finite number (USD per million tokens)")
    return float(value)


def parse_prices(value: Any) -> Prices:
    """The price table of a provider file: ``{"prompt": x, "completion": y}`` (non-negative finite numbers) and, optionally,
    ``"long_prompt": {"threshold_tokens": N, "prompt": x, "completion": y}`` for the calls whose prompt has more than N tokens."""
    if not isinstance(value, dict) or not {"prompt", "completion"} <= set(value) or set(value) - {"prompt", "completion", "long_prompt"}:
        raise PriceError(f"{PRICES_KEY} must be an object with the keys \"prompt\" and \"completion\" and, optionally, \"long_prompt\"")
    prompt, completion = _price(value["prompt"], f"{PRICES_KEY}.prompt"), _price(value["completion"], f"{PRICES_KEY}.completion")
    tier = None
    if "long_prompt" in value:
        raw = value["long_prompt"]
        if not isinstance(raw, dict) or set(raw) != {"threshold_tokens", "prompt", "completion"}:
            raise PriceError(f"{PRICES_KEY}.long_prompt must be an object with exactly the keys \"threshold_tokens\", \"prompt\" "
                             "and \"completion\"")
        n = raw["threshold_tokens"]
        if isinstance(n, bool) or not isinstance(n, int) or n < 1:
            raise PriceError(f"{PRICES_KEY}.long_prompt.threshold_tokens must be a positive integer")
        tier = LongPromptPrices(n, _price(raw["prompt"], f"{PRICES_KEY}.long_prompt.prompt"),
                                _price(raw["completion"], f"{PRICES_KEY}.long_prompt.completion"))
    return Prices(prompt, completion, tier)


def split_provider_file(path: str) -> Tuple[Optional[Prices], Optional[str]]:
    """``(prices, text)`` of a provider file: the price table (``None`` when absent) and the file's JSON text without that key,
    or ``None`` for the text when the file has no price table (nothing to strip). Raises :class:`PriceError` for a bad table."""
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None, None                      # the provider loader reports an unreadable file in its own words
    if not isinstance(raw, dict) or PRICES_KEY not in raw:
        return None, None
    prices = parse_prices(raw[PRICES_KEY])
    rest = {k: v for k, v in raw.items() if k != PRICES_KEY}
    return prices, json.dumps(rest)


def tokens_of(size_bytes: int) -> int:
    return int(math.ceil(size_bytes / CHARS_PER_TOKEN))


@dataclass(frozen=True)
class Estimate:
    """Calls and tokens of a stage or a run, and its cost when prices are known."""

    calls: int
    prompt_tokens: int
    completion_tokens: int
    usd: Optional[float] = None

    def __add__(self, other: "Estimate") -> "Estimate":
        usd = None if self.usd is None or other.usd is None else self.usd + other.usd
        return Estimate(self.calls + other.calls, self.prompt_tokens + other.prompt_tokens,
                        self.completion_tokens + other.completion_tokens, usd)

    def record(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {"calls": self.calls, "prompt_tokens": self.prompt_tokens, "completion_tokens": self.completion_tokens}
        if self.usd is not None:
            d["usd"] = round(self.usd, 4)
        return d


def _est(per_call: List[Tuple[int, int]], prices: Optional[Prices]) -> Estimate:
    """The estimate of calls given as ``(prompt tokens, completion tokens)`` pairs, each priced as one call."""
    return Estimate(len(per_call), sum(p for p, _ in per_call), sum(c for _, c in per_call),
                    sum(prices.cost(p, c) for p, c in per_call) if prices else None)


def estimate_run(*, statement_prompt_bytes: int, review_prompt_bytes: int, proof_prompt_bytes: int, max_rounds: int,
                 max_output_tokens: int, attempts: int = 1, candidates: int = 1, include_statement: bool = True,
                 include_proof: bool = True, prices: Optional[Prices] = None) -> Dict[str, Any]:
    """``{"typical": ..., "worst_case": ..., "assumptions": ...}``: estimates of the calls, tokens and (with ``prices``) USD.

    Worst case: every call returns ``max_output_tokens``, the statement stage uses all its calls, every proof round of every attempt
    is used and the proof prompt grows by :data:`PROMPT_GROWTH_TOKENS` per round. Typical: the statement stage with one call of
    each kind, :data:`TYPICAL_PROOF_ROUNDS` rounds of one attempt, completions of :data:`TYPICAL_COMPLETION_TOKENS` tokens."""
    sp, rp, pp = tokens_of(statement_prompt_bytes), tokens_of(review_prompt_bytes), tokens_of(proof_prompt_bytes)
    typical_out = min(max_output_tokens, TYPICAL_COMPLETION_TOKENS)

    def statement(calls: int, out_tokens: int) -> Estimate:
        return _est([(sp if k == 0 else rp, out_tokens) for k in range(calls)], prices)

    def proof(rounds: int, out_tokens: int) -> Estimate:
        return _est([(pp + k * PROMPT_GROWTH_TOKENS, out_tokens) for k in range(rounds)], prices)

    typical = Estimate(0, 0, 0, 0.0 if prices else None)
    worst = Estimate(0, 0, 0, 0.0 if prices else None)
    if include_statement:
        for _ in range(max(1, candidates)):
            typical += statement(TYPICAL_STATEMENT_CALLS, typical_out)
            worst += statement(WORST_STATEMENT_CALLS, max_output_tokens)
    if include_proof:
        typical += proof(min(max_rounds, TYPICAL_PROOF_ROUNDS), typical_out)
        for _ in range(max(1, attempts)):
            worst += proof(max_rounds, max_output_tokens)
    return {"typical": typical.record(), "worst_case": worst.record(),
            "assumptions": {"chars_per_token": CHARS_PER_TOKEN, "prompt_growth_tokens_per_round": PROMPT_GROWTH_TOKENS,
                            "typical_proof_rounds": TYPICAL_PROOF_ROUNDS, "typical_completion_tokens": TYPICAL_COMPLETION_TOKENS,
                            "priced": prices is not None}}


def describe(est: Dict[str, Any]) -> str:
    """One paragraph for the terminal."""
    def line(label: str, e: Dict[str, Any]) -> str:
        usd = f", about {e['usd']:.2f} USD" if "usd" in e else ""
        return (f"  {label}: {e['calls']} calls, about {e['prompt_tokens']:,} prompt and {e['completion_tokens']:,} completion tokens{usd}")
    text = [line("typical   ", est["typical"]), line("worst case", est["worst_case"])]
    if not est["assumptions"]["priced"]:
        text.append("  (no price table in the provider file: tokens and calls only; add \"prices_usd_per_million_tokens\" for USD)")
    return "\n".join(text)
