"""Formal (Lean/StatLean) certification layer.

AutoEIF proposes a candidate; this layer asks the Lean kernel to certify it.
Only a completed Lean certificate may produce a ``FORMALLY_VERIFIED`` verdict —
a numerical PASS never can.

External Lean dependencies (StatLean, Mathlib, toolchains, prebuilt oleans) are
strictly read-only.
"""
from .config import DEFAULT_CONFIG, LEAN_TOOLCHAIN, STATLEAN_REV, LeanConfig
from .lean_codegen import LeanRenderError, RouteRefusal, lean_expr, lean_lambda
from .routes import ALL_ROUTES, GeneratedArtifact, Route, select_route, unsupported_reason
from .runner import STANDARD_AXIOMS, LeanResult, check_artifact, parse_axioms

__all__ = [
    "DEFAULT_CONFIG",
    "LeanConfig",
    "STATLEAN_REV",
    "LEAN_TOOLCHAIN",
    "lean_expr",
    "lean_lambda",
    "LeanRenderError",
    "RouteRefusal",
    "ALL_ROUTES",
    "GeneratedArtifact",
    "Route",
    "select_route",
    "unsupported_reason",
    "LeanResult",
    "check_artifact",
    "parse_axioms",
    "STANDARD_AXIOMS",
]
