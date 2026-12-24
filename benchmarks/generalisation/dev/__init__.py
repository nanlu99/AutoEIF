"""Development group: one module per item, each exposing ``ITEM`` and ``CASE``."""
import importlib
import pkgutil
import re

_PAT = re.compile(r"^H\d\d[a-z]?_")


def item_modules():
    """Sorted dotted module names of every item module in this package."""
    return sorted(f"{__name__}.{m.name}" for m in pkgutil.iter_modules(__path__)
                  if _PAT.match(m.name))


def load(module_name):
    return importlib.import_module(module_name)
