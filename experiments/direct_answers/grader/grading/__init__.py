"""Grader of the direct-answer baseline (benchmark ``benchmarks/llm_alone_lit40``, grader version v5).

Independent of AutoEIF (nothing here imports ``autoeif``) and of generated answers. The reference solutions
(``refs``), the finite-law evaluation (``finite_law``) and the symbolic comparison (``symbolic``) are the modules of
``benchmarks/llm_alone_lit40/grading``; the package path is extended to that directory so that
``from .refs import load_case`` resolves there.
"""
import os

GRADER_VERSION = "v5"

_BENCHMARK_GRADING = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..",
                                                   "benchmarks", "llm_alone_lit40", "grading"))
__path__.append(_BENCHMARK_GRADING)  # noqa: F821  (``__path__`` is defined by the import system)
