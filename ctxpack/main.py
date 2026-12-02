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
    def format_usage(self) -> str:
        return super().format_usage().replace("usage:", "Использование:", 1)

    def format_help(self) -> str:
        return super().format_help().replace("usage:", "Использование:", 1)

    def error(self, message: str) -> None:
        message = message.replace("unrecognized arguments:", "неизвестные аргументы:")
        self.print_usage(sys.stderr)
        self.exit(2, f"Ошибка аргументов: {message}\n")


def _prefer_utf8_stdio() -> None:
    """Help text is Russian. A cp1252 Windows console must not crash on it."""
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
    parser = _Parser(prog="ctxpack", usage="%(prog)s [-h] [путь]", add_help=False,
                     description="Выбор файлов проекта, оценка стоимости и сборка промпта.")
    group = parser.add_argument_group("Аргументы")
    group.add_argument("path", nargs="?", default=".", metavar="путь", help="каталог проекта (по умолчанию текущий)")
    group.add_argument("-h", "--help", action="help", help="показать справку и выйти")
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return int(exc.code or 0)
    try:
        root = Path(args.path).expanduser().resolve(strict=True)
        if not root.is_dir() or not os.access(root, os.R_OK | os.X_OK):
            print(f"Каталог недоступен для чтения: {root}", file=sys.stderr)
            return 2
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"Не удалось открыть каталог {args.path}: {exc}", file=sys.stderr)
        return 2
    warning = None
    show_onboarding = False
    try:
        store = ConfigStore()
        show_onboarding = not store.exists()
        config = store.load()
    except ConfigError as exc:
        config = DEFAULT_CONFIG
        warning = f"{exc}\nИспользуются настройки по умолчанию в памяти."
    try:
        app = CtxPackApp(root, store, config, show_onboarding, warning)
        app.run()
        return app.return_code or 0
    except KeyboardInterrupt:
        return 130
    except (OSError, RuntimeError) as exc:
        print(f"Не удалось запустить CtxPack: {exc}", file=sys.stderr)
        return 1


def entrypoint() -> None:
    raise SystemExit(main())


if __name__ == "__main__":
    raise SystemExit(main())
