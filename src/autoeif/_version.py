"""Single source of the package version. Read by ``__init__.py``."""
from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("autoeif")
except PackageNotFoundError:
    # No installed metadata (e.g. running from a source tree): fall back to a literal.
    __version__ = "0.5.1"
