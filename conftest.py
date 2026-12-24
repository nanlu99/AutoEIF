"""Top-level conftest: ensure tests run against this checkout's ``src/autoeif``,
not whatever ``autoeif`` happens to be pip-installed in the active environment.

``<checkout>/src`` is prepended to ``sys.path`` at collection time; this is a
no-op when no other ``autoeif`` is installed.
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.join(_HERE, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)
