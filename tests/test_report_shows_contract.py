"""The report must say what the formula is a function of.

A report that prints a candidate and its assumptions still does not tell a
reader what the candidate *depends on*. That gap makes the
dependency record easy to miss: the information exists on every result and
must reach a human.

The failure mode specific to rendering it is omission. An absent contract that
is quietly left out of the page reads as "there was nothing to say", which a
reader can easily take for "nothing depends on P" -- and for the two special
drivers that bypass the ordinary pipeline, that reading would be badly wrong.
So an unavailable contract is printed as unavailable, with its reason, and with
an explicit note that it is a statement about the record rather than about the
mathematics.
"""
from __future__ import annotations

from autoeif.report import _fmt_dependency_contract

AVAILABLE = {
    "available": True,
    "reason": "",
    "varies_with_P": True,
    "sources": ["law:P"],
    "by_head": [["f", "law"]],
    "density_bindings": {"f_Y": "marginal of Y wrt Lebesgue"},
    "unresolved_obligations": [],
}


def test_an_available_contract_shows_sources_and_heads():
    text = _fmt_dependency_contract(AVAILABLE)
    assert "law:P" in text
    assert "Varies with P" in text and "True" in text
    assert "f_Y" in text and "Lebesgue" in text


def test_an_unavailable_contract_is_printed_not_omitted():
    """Omission is the failure mode; silence reads as independence."""
    text = _fmt_dependency_contract(
        {"available": False, "reason": "no provenance was recorded"})
    assert "Unavailable" in text
    assert "no provenance was recorded" in text


def test_an_unavailable_contract_warns_against_the_wrong_reading():
    text = _fmt_dependency_contract({"available": False, "reason": "x"})
    assert "not about the mathematics" in text
    assert "independent of" in text


def test_the_first_unresolved_obligation_is_named_not_counted():
    """A count tells a reader there is work; the first one tells them what."""
    text = _fmt_dependency_contract(
        dict(AVAILABLE, unresolved_obligations=["mu is unique a.s.",
                                                "pi is bounded away from 0"]))
    assert "mu is unique a.s." in text
    assert "pi is bounded away from 0" in text


def test_no_obligations_says_none_rather_than_staying_silent():
    text = _fmt_dependency_contract(AVAILABLE)
    assert "none recorded" in text


def test_a_missing_contract_renders_without_crashing():
    for empty in ({}, None):
        assert "Not recorded" in _fmt_dependency_contract(empty)


def test_the_rendering_makes_no_efficiency_claim():
    text = _fmt_dependency_contract(AVAILABLE).lower()
    for forbidden in ("efficient", "certified", "verified", "proved"):
        assert forbidden not in text
