"""Test-only access to the CHECKED candidate of a run, released or withheld.

With the output gate, a run whose
required checks did not complete -- for example a structural-discrete kind run
with ``skip_continuous=True`` purely for test speed -- withholds its candidate:
``candidate_node`` is ``None`` and the node survives only as the private
``_withheld_check_payload``. Derivation, structure and codegen tests that
examine the DERIVED object (not whether it is released) read it through these
helpers. They are never a public interface and never a substitute for asserting
what a public result releases.
"""
from __future__ import annotations

from typing import Any


def checked_candidate(result: Any):
    """The candidate node the run checked: released, else the withheld one."""
    if result.candidate_node is not None:
        return result.candidate_node
    payload = getattr(result, "_withheld_check_payload", None)
    return payload[0] if payload else None


def checked_candidate_ir(result: Any) -> str:
    """Canonical IR of :func:`checked_candidate` ("" when there is none)."""
    from autoeif.ir import serialize

    node = checked_candidate(result)
    return result.candidate_ir or (serialize(node) if node is not None else "")


def checked_candidate_sympy(result: Any):
    """SymPy form of the checked candidate (the released one when released)."""
    if result.candidate_sympy is not None:
        return result.candidate_sympy
    private = getattr(result, "_withheld_candidate_sympy", None)
    if private is not None:
        return private
    from autoeif.ir import to_sympy

    node = checked_candidate(result)
    return to_sympy(node) if node is not None else None


def checked_derivative(result: Any):
    """The retained compiled derivative node, released or withheld."""
    if result.derivative_node is not None:
        return result.derivative_node
    withheld = getattr(result, "_withheld_derivative", None)
    return withheld[0] if withheld else None


def checked_derivative_ir(result: Any) -> str:
    if result.derivative_ir:
        return result.derivative_ir
    withheld = getattr(result, "_withheld_derivative", None)
    return withheld[1] if withheld else ""
