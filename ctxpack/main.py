"""Command-line entry point for CtxPack."""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence
from pathlib import Path

from .config import DEFAULT_CONFIG, ConfigError, ConfigStore
from .tui import CtxPackApp


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        self.print_usage(sys.stderr)
        self.exit(2, f"{self.prog}: error: {message}\n")


def _prefer_utf8_stdio() -> None:
    """Paths and prices may be non-ASCII. A cp1252 Windows console must not crash on them."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            reconfigure(encoding="utf-8", errors="replace")
        except (OSError, ValueError):
            continue


def main(argv: Sequence[str] | None = None) -> int:
    _prefer_utf8_stdio()
    parser = _Parser(prog="ctxpack", usage="%(prog)s [-h] [path]", add_help=False,
                     description="Pick project files, estimate the input cost, and pack a prompt.")
    group = parser.add_argument_group("arguments")
    group.add_argument("path", nargs="?", default=".", metavar="path", help="project directory (default: current directory)")
    group.add_argument("-h", "--help", action="help", help="show this help message and exit")
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return int(exc.code or 0)
    try:
        root = Path(args.path).expanduser().resolve(strict=True)
        if not root.is_dir() or not os.access(root, os.R_OK | os.X_OK):
            print(f"Directory is not readable: {root}", file=sys.stderr)
            return 2
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"Could not open directory {args.path}: {exc}", file=sys.stderr)
        return 2
    warning = None
    show_onboarding = False
    try:
        store = ConfigStore()
        show_onboarding = not store.exists()
        config = store.load()
    except ConfigError as exc:
        config = DEFAULT_CONFIG
        warning = f"{exc}\nUsing in-memory defaults."
    try:
        app = CtxPackApp(root, store, config, show_onboarding, warning)
        app.run()
        return app.return_code or 0
    except KeyboardInterrupt:
        return 130
    except (OSError, RuntimeError) as exc:
        print(f"Could not start CtxPack: {exc}", file=sys.stderr)
        return 1


def entrypoint() -> None:
    raise SystemExit(main())


if __name__ == "__main__":
    raise SystemExit(main())
