"""Validated user preferences stored as an atomically replaced UTF-8 JSON object."""

from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Final, Literal


@dataclass(frozen=True)
class AppConfig:
    selected_model: str
    include_tree: Literal["ask", "always", "never"]
    output_format: Literal["xml", "markdown"]
    respect_gitignore: bool
    custom_ignore: str
    price_warning_usd: float


DEFAULT_CONFIG: Final[AppConfig] = AppConfig(
    selected_model="anthropic/claude-3.7-sonnet",
    include_tree="ask",
    output_format="xml",
    respect_gitignore=True,
    custom_ignore="*.lock, *.min.js, migrations/",
    price_warning_usd=0.10,
)


class ConfigError(Exception):
    """A preference could not be validated, read or persisted."""


def _validate(data: object) -> AppConfig:
    if not isinstance(data, dict):
        raise ConfigError("Настройки должны быть объектом JSON.")
    values = asdict(DEFAULT_CONFIG) | data
    model = values["selected_model"]
    tree = values["include_tree"]
    fmt = values["output_format"]
    ignore = values["custom_ignore"]
    gitignore = values["respect_gitignore"]
    price = values["price_warning_usd"]
    if not isinstance(model, str) or not model.strip():
        raise ConfigError("Укажите непустой идентификатор модели.")
    if tree not in ("ask", "always", "never"):
        raise ConfigError("Недопустимый режим добавления дерева.")
    if fmt not in ("xml", "markdown"):
        raise ConfigError("Формат промпта должен быть XML или Markdown.")
    if not isinstance(gitignore, bool):
        raise ConfigError("Параметр respect_gitignore должен быть логическим.")
    if not isinstance(ignore, str):
        raise ConfigError("Пользовательские исключения должны быть строкой.")
    try:
        if isinstance(price, bool) or not isinstance(price, (int, float)):
            raise ValueError
        threshold = float(price)
        if not math.isfinite(threshold) or threshold <= 0:
            raise ValueError
    except (ValueError, OverflowError) as exc:
        raise ConfigError("Порог стоимости должен быть положительным конечным числом.") from exc
    return AppConfig(model.strip(), tree, fmt, gitignore, ignore, threshold)


class ConfigStore:
    def __init__(self, path: Path | None = None) -> None:
        self.path = path if path is not None else Path.home() / ".ctxpack_config.json"

    def exists(self) -> bool:
        try:
            self.path.stat()
        except FileNotFoundError:
            return False
        except OSError as exc:
            raise ConfigError(f"Не удалось проверить настройки {self.path}: {exc}") from exc
        return True

    def load(self) -> AppConfig:
        try:
            with self.path.open(encoding="utf-8") as source:
                return _validate(json.load(source))
        except FileNotFoundError:
            return self.reset()
        except (OSError, ValueError, ConfigError, RecursionError) as exc:
            raise ConfigError(f"Не удалось прочитать настройки {self.path}: {exc}") from exc

    def save(self, config: AppConfig) -> None:
        validated = _validate(asdict(config))
        temporary: Path | None = None
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            try:
                with NamedTemporaryFile(
                    mode="w", encoding="utf-8", dir=self.path.parent, delete=False
                ) as out:
                    temporary = Path(out.name)
                    json.dump(asdict(validated), out, ensure_ascii=False, indent=2, allow_nan=False)
                    out.write("\n")
                    out.flush()
                    os.fsync(out.fileno())
                temporary.replace(self.path)
            finally:
                if temporary is not None:
                    temporary.unlink(missing_ok=True)
        except (OSError, UnicodeError) as exc:
            raise ConfigError(f"Не удалось сохранить настройки {self.path}: {exc}") from exc

    def reset(self) -> AppConfig:
        self.save(DEFAULT_CONFIG)
        return DEFAULT_CONFIG
