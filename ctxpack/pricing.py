"""OpenRouter input prices. Cache schema v1 stores updated_at and normalized models."""

from __future__ import annotations

import http.client
import json
import math
import os
import time
import urllib.request
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Literal


@dataclass(frozen=True)
class ModelInfo:
    id: str
    name: str
    provider: str
    input_usd_per_million: float
    context_length: int
    is_fallback: bool = False


@dataclass(frozen=True)
class PricingSnapshot:
    models: tuple[ModelInfo, ...]
    source: Literal["live", "cache", "fallback"]
    updated_at: float | None
    error: str | None


class PricingError(Exception):
    """The catalog or an input cost could not be interpreted."""


_URL = "https://openrouter.ai/api/v1/models"
_PROVIDERS = {
    "openai": "OpenAI", "anthropic": "Anthropic", "google": "Google",
    "deepseek": "DeepSeek", "x-ai": "xAI", "xai": "xAI",
}
# Historical input rates and context windows from the providers' model listings.
# These offline references are estimates, including for retired model IDs.
_FALLBACK = {model.id: model for model in (
    ModelInfo("anthropic/claude-3.7-sonnet", "Claude 3.7 Sonnet", "Anthropic", 3.0, 200_000, True),
    ModelInfo("openai/gpt-4o-mini", "GPT-4o mini", "OpenAI", 0.15, 128_000, True),
    ModelInfo("google/gemini-2.0-flash-001", "Gemini 2.0 Flash", "Google", 0.10, 1_000_000, True),
    ModelInfo("deepseek/deepseek-r1-0528", "DeepSeek R1 0528", "DeepSeek", 0.50, 163_840, True),
    ModelInfo("x-ai/grok-3-mini", "Grok 3 Mini", "xAI", 0.30, 131_072, True),
)}


def _number(value: object) -> float:
    if not isinstance(value, (float, int, str)) or isinstance(value, bool):
        raise ValueError("Ожидалось число.")
    result = float(value)
    if not math.isfinite(result) or result < 0:
        raise ValueError("Ожидалось конечное неотрицательное число.")
    return result


def _model(data: object, *, cached: bool) -> ModelInfo:
    if not isinstance(data, dict):
        raise ValueError("Запись модели должна быть объектом.")
    model_id, name, context = data.get("id"), data.get("name"), data.get("context_length")
    if not all(isinstance(s, str) and s.strip() for s in (model_id, name)):
        raise ValueError("Отсутствует идентификатор или название модели.")
    if type(context) is not int or context <= 0:
        raise ValueError("Некорректная длина контекста.")
    prefix = model_id.strip().split("/", 1)[0].lower()
    provider = _PROVIDERS.get(prefix, prefix)
    if cached:
        price = _number(data.get("input_usd_per_million"))
        fallback = data.get("is_fallback", False)
        if not isinstance(fallback, bool):
            raise ValueError("Некорректная отметка резервной цены.")
    else:
        architecture = data.get("architecture")
        if isinstance(architecture, dict) and "input_modalities" in architecture:
            modes = architecture["input_modalities"]
            if not isinstance(modes, list) or "text" not in modes:
                raise ValueError("Модель не принимает текст.")
        pricing = data.get("pricing")
        if not isinstance(pricing, dict):
            raise ValueError("Отсутствует цена входных токенов.")
        price = _number(_number(pricing.get("prompt")) * 1_000_000)
        fallback = False
    return ModelInfo(model_id.strip(), name.strip(), provider, price, context, fallback)


class PricingService:
    def __init__(self, cache_path: Path | None = None) -> None:
        self.cache_path = cache_path if cache_path is not None else Path.home() / ".ctxpack_models_cache.json"
        self._last_good: PricingSnapshot | None = None

    def load_cached_or_fallback(self) -> PricingSnapshot:
        error = None
        try:
            with self.cache_path.open(encoding="utf-8") as source:
                data = json.load(source)
            if not isinstance(data, dict) or data.get("version") != 1:
                raise ValueError("Неизвестный формат кэша.")
            timestamp = _number(data.get("updated_at"))
            if timestamp > time.time() + 300:
                raise ValueError("Дата кэша находится в будущем.")
            rows = data.get("models")
            if not isinstance(rows, list) or not rows:
                raise ValueError("Кэш не содержит моделей.")
            models = tuple(_model(row, cached=True) for row in rows)
            if len(models) != len({model.id for model in models}):
                raise ValueError("В кэше повторяются идентификаторы моделей.")
            self._last_good = PricingSnapshot(models, "cache", timestamp, None)
            return self._last_good
        except FileNotFoundError:
            error = None
        except (OSError, ValueError, OverflowError, RecursionError) as exc:
            error = f"Не удалось прочитать кэш цен {self.cache_path}: {exc}"
        if self._last_good is not None:
            return replace(self._last_good, error=error)
        return PricingSnapshot(tuple(_FALLBACK.values()), "fallback", None, error)

    def is_stale(self, snapshot: PricingSnapshot) -> bool:
        return snapshot.updated_at is None or time.time() - snapshot.updated_at >= 24 * 3600

    def _save(self, snapshot: PricingSnapshot) -> None:
        data = {"version": 1, "updated_at": snapshot.updated_at, "models": [asdict(m) for m in snapshot.models]}
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        temporary: Path | None = None
        try:
            with NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.cache_path.parent, delete=False) as out:
                temporary = Path(out.name)
                json.dump(data, out, allow_nan=False)
                out.flush()
                os.fsync(out.fileno())
            temporary.replace(self.cache_path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    def refresh(self) -> PricingSnapshot:
        previous = self._last_good or self.load_cached_or_fallback()
        request = urllib.request.Request(_URL, headers={"User-Agent": "CtxPack/0.1.0", "Accept": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=5) as response:
                data = json.load(response)
            if not isinstance(data, dict) or not isinstance(data.get("data"), list):
                raise PricingError("Ответ не содержит списка моделей.")
            models: dict[str, ModelInfo] = {}
            for row in data["data"]:
                try:
                    model = _model(row, cached=False)
                except (ValueError, OverflowError):
                    continue  # A single unpriced or non-text model must not invalidate the catalog.
                models.setdefault(model.id, model)
            if not models:
                raise PricingError("Нет моделей с доступной ценой за ввод текста.")
        except (OSError, http.client.HTTPException, ValueError, PricingError, RecursionError) as exc:
            message = f"Не удалось обновить цены OpenRouter. Используются сохранённые или резервные данные. {exc}"
            return replace(previous, error=message)

        # Preserve the last observed quote of a delisted model across restarts.
        if previous.source != "fallback":
            for old in previous.models:
                if old.id not in models:
                    models[old.id] = replace(old, is_fallback=True)
        snapshot = PricingSnapshot(tuple(models.values()), "live", time.time(), None)
        try:
            self._save(snapshot)
        except (OSError, ValueError) as exc:
            snapshot = replace(snapshot, error=f"Цены загружены, но кэш {self.cache_path} не сохранён: {exc}")
        self._last_good = snapshot
        return snapshot

    def resolve_model(self, snapshot: PricingSnapshot, model_id: str) -> ModelInfo | None:
        return next((m for m in snapshot.models if m.id == model_id), _FALLBACK.get(model_id))

    def display_models(self, snapshot: PricingSnapshot, selected_model_id: str) -> list[ModelInfo]:
        # Stable partition of API order. No popularity rank is inferred from catalog position.
        eligible = [m for m in snapshot.models if snapshot.source == "fallback" or not m.is_fallback]
        preferred = set(_PROVIDERS.values())
        result = sorted(eligible, key=lambda m: m.provider not in preferred)[:25]
        selected = self.resolve_model(snapshot, selected_model_id)
        if selected is not None and selected not in result:
            result.append(selected)
        return result


def format_usd(amount: float) -> str:
    """Format an input price so tiny and large amounts both stay readable."""
    if isinstance(amount, bool) or not isinstance(amount, (int, float)) or not math.isfinite(amount) or amount < 0:
        return "—"
    if amount == 0:
        return "$0.00"
    if amount >= 1:
        return f"${amount:,.2f}"
    if amount >= 0.0001:
        return f"${amount:.4f}"
    text = f"{amount:.6f}".rstrip("0").rstrip(".")
    return f"${text}"


def format_dialog_cost(single_cost: float, turns: int = 5) -> str:
    """LLMs re-read the packed context on every turn, so N turns cost about N times the input."""
    if isinstance(turns, bool) or type(turns) is not int or turns <= 0:
        turns = 5
    if isinstance(single_cost, bool) or not isinstance(single_cost, (int, float)) or not math.isfinite(single_cost):
        return f"Диалог ({turns} ходов): —"
    total = single_cost * turns
    if not math.isfinite(total) or total < 0:
        return f"Диалог ({turns} ходов): —"
    if total >= 0.01:
        body = f"${total:,.2f}"
    else:
        body = format_usd(total)
    return f"Диалог ({turns} ходов): ~{body}"


def estimate_cost_usd(tokens: int, model: ModelInfo) -> float:
    if type(tokens) is not int or tokens < 0:
        raise PricingError("Количество токенов должно быть неотрицательным целым числом.")
    try:
        price = _number(model.input_usd_per_million)
        cost = tokens * price / 1_000_000
        if not math.isfinite(cost):
            cost = (tokens / 1_000_000) * price
        return _number(cost)
    except (OverflowError, ValueError) as exc:
        raise PricingError("Не удалось рассчитать конечную стоимость ввода.") from exc
