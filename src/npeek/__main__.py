"""Enable running the package via ``python -m npeek``."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
