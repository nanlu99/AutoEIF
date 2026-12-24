"""``Model`` context manager: scoped RV declarations.

Verifies that ``with autoeif.model() as m:`` snapshots and restores the
global RV registry, so multiple estimands defined in one script don't
silently share state.
"""
from __future__ import annotations

import pytest
import sympy as sp

import autoeif
from autoeif import RV, E, Estimand, derive
from autoeif.symbols import _REGISTRY, _SYMMETRIC_FUNCTIONS, MARGINAL_DENSITY


def test_round_trip_equivalence_same_estimand_inside_and_outside():
    """Deriving the same estimand inside and outside ``with`` must match
    byte-identically (post srepr) — the context manager is a no-op modulo
    snapshot/restore."""
    # Outside.
    Y_out = RV("Y")
    eif_out = derive(Estimand(expr=E(Y_out)))
    raw_out = sp.srepr(eif_out.raw)

    # Inside a fresh model scope.
    with autoeif.model() as m:
        Y_in = m.RV("Y")
        eif_in = derive(Estimand(expr=E(Y_in)))
        raw_in = sp.srepr(eif_in.raw)

    assert raw_in == raw_out, (
        "Estimand derived inside ``with autoeif.model()`` differs from the "
        "same estimand derived outside; the context manager must be a no-op."
    )


def test_no_leak_between_blocks():
    """An RV declared inside one ``with`` block must not be visible inside
    a second, independent ``with`` block."""
    with autoeif.model() as m:
        m.RV("Y")
        assert "Y" in _REGISTRY

    # Second block — entirely fresh.
    with autoeif.model() as m2:
        assert "Y" not in _REGISTRY, (
            "Registry leaked across model() blocks: 'Y' from the first "
            "block is visible in the second."
        )
        m2.RV("Z")
        assert "Z" in _REGISTRY
        assert "Y" not in _REGISTRY


def test_state_restored_on_normal_exit():
    """RVs declared *outside* ``with`` survive the block; RVs declared
    inside vanish on exit."""
    RV("X")
    assert "X" in _REGISTRY

    with autoeif.model() as m:
        m.RV("Y")
        assert "Y" in _REGISTRY
        # Inside the block, the outer "X" is gone (a fresh scope was entered).
        assert "X" not in _REGISTRY

    # On exit, "X" must be back and "Y" must be gone.
    assert "X" in _REGISTRY, "Outer registry not restored after with-block"
    assert "Y" not in _REGISTRY, "Inner-block RV leaked out of with-block"


def test_state_restored_on_exception():
    """If an exception escapes the ``with`` body, the registry must still
    be restored — ``__exit__`` runs even on exceptional unwind."""
    RV("Outer")
    pre_keys = set(_REGISTRY.keys())
    pre_marg = set(MARGINAL_DENSITY.keys())
    pre_sym_count = len(_SYMMETRIC_FUNCTIONS)

    with pytest.raises(RuntimeError, match="boom"):
        with autoeif.model() as m:
            m.RV("Inner")
            raise RuntimeError("boom")

    # Registry contents must be byte-identical to the pre-with snapshot.
    assert set(_REGISTRY.keys()) == pre_keys, (
        f"Registry not restored after exception: expected {pre_keys}, "
        f"got {set(_REGISTRY.keys())}"
    )
    assert "Inner" not in _REGISTRY
    assert "Outer" in _REGISTRY
    # Sibling mutables also restored.
    assert set(MARGINAL_DENSITY.keys()) == pre_marg
    assert len(_SYMMETRIC_FUNCTIONS) == pre_sym_count
