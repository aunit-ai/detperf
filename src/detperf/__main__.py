"""Allow invoking DetPerf via ``python -m detperf``."""

from detperf.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
