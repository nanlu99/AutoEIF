"""Benchmark A07_ratio_of_means.

The estimand's construction, its reference formula and its laws live in
``_classical``: these twelve cases differ only in those three things, and
twelve near-identical modules would obscure that rather than document it.
"""
from ._classical import build_case

CASE = build_case("A07_ratio_of_means")
