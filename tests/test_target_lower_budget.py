"""Symbolic lowering must bound work before constructing huge constants."""
from fractions import Fraction

import pytest

from autoeif.symbols import reset_registry
from autoeif.target import FixedLaw, Node, TargetError, TargetProgram
from autoeif.target_lower import lower_target


def test_nested_constant_powers_have_a_lowering_budget():
    # Without the budget this input allocates about 256 KiB; larger
    # syntax-valid inputs grow doubly exponentially in nesting depth.
    node = Node("const", value=2)
    for _ in range(7):
        node = Node("pow", args=(node,), power=8)
    reset_registry()
    with pytest.raises(TargetError, match="budget"):
        lower_target(TargetProgram(version=1, definitions=(), body=node), ("Y",))


def test_small_constant_power_still_lowers():
    node = Node("pow", args=(Node("const", value=2),), power=8)
    reset_registry()
    assert lower_target(TargetProgram(version=1, definitions=(), body=node), ("Y",)) == 256


def test_nested_fixed_law_expansion_has_a_preallocation_budget():
    fixed = FixedLaw("Q", ("Y",), tuple((Fraction(i),) for i in range(32)),
                     (Fraction(1, 32),) * 32)
    node = Node("coord", name="Y")
    for _ in range(4):
        node = Node("expectation", args=(node,), over=("Y",), law="Q")
    reset_registry()
    with pytest.raises(TargetError, match="budget"):
        lower_target(TargetProgram(version=1, definitions=(), body=node, laws=(fixed,)),
                     ("Y",))
