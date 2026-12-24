"""A SymPy cache eviction must not change any derivation's result.

What this pins.

SymPy interns `UndefinedFunction` classes -- the things `sp.Function("f")`
returns -- in a cache of bounded size. Ordinary load evicts from it; nothing
has to call `clear_cache()`. After an eviction `sp.Function("f")` returns a
NEW class object which is `==` the old one and hashes the same, but is not
`is` it.

The refolder, the expectation recogniser and the three proof routes therefore
decide with `same_head`, not `is`: a test `node.func is captured_class` would
silently go false after an eviction, the rewrite it guards would never fire,
and the caller would get an unreduced expression -- for example the selected-mean proof
route would refuse with

    NotReducible: term has 3 sibling integrals: ...

i.e. a REFUSAL on a derivation the system handles correctly, which looks like a
mathematical objection.

Two properties make the failure hard to see, and both are reasons to keep these
tests:

  * it is invisible to value comparison. `srepr`, `==` and printing all agree
    across the two classes, so every structural diff says "identical";
  * it needs no polluting test. A bare `clear_cache()` reproduces it.
"""
from __future__ import annotations

import sympy as sp

from autoeif.symbols import same_head


def test_the_sympy_property_this_all_rests_on():
    """If SymPy ever stops doing this, the rest of the file is moot."""
    old = sp.Function("aeif_probe_head")
    node = old(sp.Symbol("X", real=True))
    sp.core.cache.clear_cache()
    new = sp.Function("aeif_probe_head")

    assert new is not old, "SymPy does not re-create the class after a clear"
    assert new == old, "equality must survive, or `same_head` is wrong"
    assert hash(new) == hash(old), "class-keyed dicts rely on this"
    assert node.func is not new, "an `is` test on the head fails after an eviction"
    assert same_head(node.func, new), "same_head must see through it"


def test_same_head_keeps_differing_assumptions_apart():
    """`same_head` must not conflate two heads that share a name.

    This is why it compares with `==` and not a comparison of `__name__`: the names
    are equal here and the functions are not the same function.
    """
    plain = sp.Function("g")
    real = sp.Function("g", real=True)
    assert plain.__name__ == real.__name__
    assert not same_head(plain, real), (
        "same_head merged two heads that differ in assumptions")


def test_the_joint_density_rule_survives_a_reset_after_eviction():
    """`reset_registry` preserves the joint density's Gateaux rule.

    It skipped it with `is`, so after an eviction the skip failed and the
    reset DELETED the joint density's Gateaux rule. Nothing downstream
    can derive correctly without it.
    """
    from autoeif import symbols as S

    S.reset_registry()
    assert any(same_head(f, S.JOINT_DENSITY) for f in S._PERTURBED_ATOMS), (
        "the joint density rule is missing before eviction")

    sp.core.cache.clear_cache()
    S.reset_registry()
    assert any(same_head(f, S.JOINT_DENSITY) for f in S._PERTURBED_ATOMS), (
        "reset_registry deleted the joint density rule after a cache eviction")
