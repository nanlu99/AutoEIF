"""``python -m autoeif`` is the same as the ``autoeif`` console script."""
from autoeif.cli import main

if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
