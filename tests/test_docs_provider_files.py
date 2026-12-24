"""The provider files shown in the documentation are read by the real loader, so the documented values cannot drift from the limits
the loader enforces. Keys only: nothing is sent and no key file is read."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from autoeif import runtime_providers as providers
from autoeif.lean_assist import pricing

ROOT = Path(__file__).resolve().parent.parent
DOCS = sorted((ROOT / "docs").glob("*.md")) + [ROOT / "README.md"]


def fenced_blocks(text: str):
    """``(language, first line number, body)`` of every fenced code block."""
    lang, body, start = None, [], 0
    for number, line in enumerate(text.split("\n"), 1):
        m = re.match(r"^\s*```(\w*)\s*$", line)
        if not m:
            if lang is not None:
                body.append(line)
            continue
        if lang is None:
            lang, body, start = m.group(1), [], number
        else:
            yield lang, start, "\n".join(body)
            lang = None


def provider_snippets():
    found = []
    for path in DOCS:
        for lang, line, body in fenced_blocks(path.read_text(encoding="utf-8")):
            if lang in ("", "json") and '"provider"' in body and '"config"' in body:
                found.append(pytest.param(path, line, body, id=f"{path.name}:{line}"))
    return found


SNIPPETS = provider_snippets()


def test_the_documentation_shows_provider_files():
    assert len(SNIPPETS) >= 8
    assert {p.values[0].name for p in SNIPPETS} >= {"lean-assist.md", "llm-assistance.md", "getting-started.md", "README.md"}


@pytest.mark.parametrize("path,line,body", SNIPPETS)
def test_a_documented_provider_file_is_accepted_by_the_loader(path, line, body):
    document = json.loads(body)
    assert set(document) - {pricing.PRICES_KEY} == {"config", "paths", "ledger"}, f"{path.name}:{line}"
    if pricing.PRICES_KEY in document:
        pricing.parse_prices(document[pricing.PRICES_KEY])
    config = providers.ProviderConfig.from_config(document["config"])
    config.validate()                                     # raises for a key or a value the loader refuses


LIMITS = {"max_calls": 100, "max_prompt_bytes": 1048576, "max_output_bytes": 1048576, "max_total_output_bytes": 10485760,
          "max_output_tokens": 32768, "wall_s": 1800}


def documented_limits():
    text = (ROOT / "docs" / "llm-assistance.md").read_text(encoding="utf-8")
    rows = re.findall(r"^\| `(\w+)` \| (\d+) to (\d+)(?: \(1 to (\d+) with `allow_large_output`\))? \|$", text, flags=re.M)
    return {name: (int(low), int(high), int(large) if large else None) for name, low, high, large in rows}


def base_config(**changes):
    fields = {"api_base_url": "https://api.example.com/v1", "api_key_env": "AUTOEIF_TEST_API_KEY"}
    fields.update(changes)
    return providers.ProviderConfig("anthropic_messages_api", "claude-haiku-5-5", **fields)


def test_the_documented_limits_are_the_loader_limits():
    documented = documented_limits()
    assert set(documented) == set(LIMITS) | {"max_retries"}
    for name, maximum in LIMITS.items():
        low, high, large = documented[name]
        assert (low, high) == (1, maximum), name
        base_config(**{name: high}).validate()
        with pytest.raises(providers.ProviderLimit):
            base_config(**{name: high + 1}).validate()
        with pytest.raises(providers.ProviderLimit):
            base_config(**{name: low - 1}).validate()
    assert documented["max_output_tokens"][2] == 64000
    base_config(max_output_tokens=64000, allow_large_output=True).validate()
    with pytest.raises(providers.ProviderLimit):
        base_config(max_output_tokens=64001, allow_large_output=True).validate()
    low, high, _ = documented["max_retries"]
    assert (low, high) == (0, 2)
    base_config(max_retries=high).validate()
    for bad in (low - 1, high + 1):
        with pytest.raises(providers.ProviderLimit):
            base_config(max_retries=bad).validate()
