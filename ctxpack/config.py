"""Validated user preferences and named selection presets."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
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
    system_prefix: str = ""
    strip_empty_lines: bool = False
    graph_theme: Literal["obsidian", "matrix"] = "obsidian"
    tree_width_percent: int = 65
    border_style: str = "round"
    accent_color: str = "#7c6af7"
    auto_invert_text: bool = True
    animations_enabled: bool = True
    transition_ms: int = 250
    theme_preset: str = "obsidian"
    redact_secrets: bool = True
    prompt_template: str = "none"
    ui_layout: Literal["classic", "cards"] = "classic"
    ui_language: Literal["en", "ru"] = "en"


DEFAULT_CONFIG: Final[AppConfig] = AppConfig(
    selected_model="anthropic/claude-3.7-sonnet",
    include_tree="ask",
    output_format="xml",
    respect_gitignore=True,
    custom_ignore="*.lock, *.min.js, migrations/",
    price_warning_usd=0.10,
    system_prefix="",
    strip_empty_lines=False,
    graph_theme="obsidian",
    tree_width_percent=65,
    border_style="round",
    accent_color="#7c6af7",
    auto_invert_text=True,
    animations_enabled=True,
    transition_ms=250,
    theme_preset="obsidian",
    redact_secrets=True,
    prompt_template="none",
    ui_layout="classic",
    ui_language="en",
)

# Selecting a preset writes its accent. A later manual hex edit is stored as "custom"
# and is never replaced by the preset color while a configuration file is loaded.
THEME_PRESETS: Final[dict[str, str]] = {
    "obsidian": "#7c6af7",
    "cyberpunk": "#00f5d4",
    "catppuccin": "#cba6f7",
    "nord": "#88c0d0",
    "mono": "#e2e8f0",
}
CUSTOM_THEME: Final[str] = "custom"
PROMPT_TEMPLATES: Final[dict[str, str]] = {
    "none": "",
    "bug_hunt": "Analyze this codebase carefully, identify potential bugs, race conditions, and edge-case flaws, and propose exact fixes:",
    "refactor": "Review the architecture of these files and suggest clean, modular refactoring improvements:",
    "tests": "Write comprehensive unit tests covering the core logic and edge cases of these modules:",
    "explain": "Explain how these modules interact, tracing the main data flow step by step:",
}
CUSTOM_TEMPLATE: Final[str] = "custom"
THEME_SURFACES: Final[dict[str, dict[str, str]]] = {
    "obsidian": {
        "bg": "#15161d", "header": "#2b2738", "panel": "#191920", "dialog": "#24232d",
        "footer": "#292734", "text": "#e1dfeb", "graph_bg": "#15141a", "graph_panel": "#17161c",
    },
    "cyberpunk": {
        "bg": "#071016", "header": "#0c1c22", "panel": "#0a1418", "dialog": "#102026",
        "footer": "#0c1c22", "text": "#e7fffb", "graph_bg": "#071016", "graph_panel": "#0a1418",
    },
    "catppuccin": {
        "bg": "#1e1e2e", "header": "#181825", "panel": "#181825", "dialog": "#313244",
        "footer": "#181825", "text": "#cdd6f4", "graph_bg": "#1e1e2e", "graph_panel": "#181825",
    },
    "nord": {
        "bg": "#2e3440", "header": "#3b4252", "panel": "#2e3440", "dialog": "#3b4252",
        "footer": "#3b4252", "text": "#eceff4", "graph_bg": "#2e3440", "graph_panel": "#3b4252",
    },
    "mono": {
        "bg": "#111113", "header": "#1c1c1f", "panel": "#161618", "dialog": "#232326",
        "footer": "#1c1c1f", "text": "#f4f4f5", "graph_bg": "#111113", "graph_panel": "#161618",
    },
}
UI_LAYOUTS: Final[frozenset[str]] = frozenset({"classic", "cards"})
UI_LANGUAGES: Final[frozenset[str]] = frozenset({"en", "ru"})
_THEME_IDS = frozenset((*THEME_PRESETS, CUSTOM_THEME))
_TEMPLATE_IDS = frozenset((*PROMPT_TEMPLATES, CUSTOM_TEMPLATE))

_MAX_PREFIX = 8_000


class ConfigError(Exception):
    """A preference could not be validated, read or persisted."""


BORDER_STYLES: Final[frozenset[str]] = frozenset({"round", "heavy", "double", "ascii"})
DARK_TEXT: Final[str] = "#0f1117"
LIGHT_TEXT: Final[str] = "#ffffff"
_HEX_COLOR = re.compile(r"^#[0-9A-Fa-f]{6}$")
_TREE_WIDTH_ERROR = "Tree width must be between 35% and 80%."
_BORDER_ERROR = "Choose a supported border style."
_COLOR_ERROR = "Color must be in #RRGGBB format."
_TRANSITION_ERROR = "Transition duration must be a non-negative integer."
_MIN_TREE_WIDTH = 35
_MAX_TREE_WIDTH = 80
_MAX_TRANSITION_MS = 5000


def parse_tree_width(value: object) -> int:
    """Accept an integer percentage from 35 through 80. Booleans and other types fail."""
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped.isdecimal():
            raise ConfigError(_TREE_WIDTH_ERROR)
        value = int(stripped)
    if isinstance(value, bool) or not isinstance(value, int) or not _MIN_TREE_WIDTH <= value <= _MAX_TREE_WIDTH:
        raise ConfigError(_TREE_WIDTH_ERROR)
    return value


def parse_border_style(value: object) -> str:
    if not isinstance(value, str) or value not in BORDER_STYLES:
        raise ConfigError(_BORDER_ERROR)
    return value


def normalize_hex_color(value: object) -> str:
    if not isinstance(value, str) or _HEX_COLOR.fullmatch(value) is None:
        raise ConfigError(_COLOR_ERROR)
    return value.lower()


def parse_transition_ms(value: object) -> int:
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped.isdecimal():
            raise ConfigError(_TRANSITION_ERROR)
        value = int(stripped)
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= _MAX_TRANSITION_MS:
        raise ConfigError(_TRANSITION_ERROR)
    return value


def surfaces_for(theme_preset: str) -> dict[str, str]:
    return THEME_SURFACES.get(theme_preset, THEME_SURFACES["obsidian"])


def parse_theme_preset(value: object) -> str:
    if not isinstance(value, str) or value not in _THEME_IDS:
        raise ConfigError("Choose a supported color theme.")
    return value


def parse_ui_layout(value: object) -> str:
    if not isinstance(value, str) or value not in UI_LAYOUTS:
        raise ConfigError("Choose a supported layout.")
    return value


def parse_ui_language(value: object) -> str:
    if not isinstance(value, str) or value not in UI_LANGUAGES:
        raise ConfigError("Interface language must be English or Russian.")
    return value


def parse_prompt_template(value: object) -> str:
    if not isinstance(value, str) or value not in _TEMPLATE_IDS:
        raise ConfigError("Choose a supported prompt role.")
    return value


def parse_strict_bool(value: object, message: str) -> bool:
    if not isinstance(value, bool):
        raise ConfigError(message)
    return value


def _linear_channel(channel: int) -> float:
    value = channel / 255.0
    if value <= 0.04045:
        return value / 12.92
    return ((value + 0.055) / 1.055) ** 2.4


def relative_luminance(hex_color: str) -> float:
    """WCAG relative luminance for a #RRGGBB color."""
    normalized = normalize_hex_color(hex_color)
    red = int(normalized[1:3], 16)
    green = int(normalized[3:5], 16)
    blue = int(normalized[5:7], 16)
    return (
        0.2126 * _linear_channel(red)
        + 0.7152 * _linear_channel(green)
        + 0.0722 * _linear_channel(blue)
    )


def contrast_ratio(foreground: str, background: str) -> float:
    lighter = relative_luminance(foreground)
    darker = relative_luminance(background)
    if darker > lighter:
        lighter, darker = darker, lighter
    return (lighter + 0.05) / (darker + 0.05)


def choose_contrast_text(background: str) -> str:
    """Pick ``#0f1117`` or ``#ffffff``, whichever contrasts more with ``background``."""
    dark = contrast_ratio(DARK_TEXT, background)
    light = contrast_ratio(LIGHT_TEXT, background)
    return DARK_TEXT if dark > light else LIGHT_TEXT


def panel_widths(tree_width_percent: int) -> tuple[int, int]:
    width = parse_tree_width(tree_width_percent)
    return width, 100 - width


def appearance_dict(config: AppConfig) -> dict[str, object]:
    surfaces = surfaces_for(config.theme_preset)
    preset = config.theme_preset if config.theme_preset in _THEME_IDS else "obsidian"
    return {
        "tree_width_percent": config.tree_width_percent,
        "border_style": config.border_style,
        "accent_color": config.accent_color,
        "auto_invert_text": config.auto_invert_text,
        "animations_enabled": config.animations_enabled,
        "transition_ms": config.transition_ms,
        "theme_preset": preset,
        "surface_bg": surfaces["graph_bg"],
        "surface_panel": surfaces["graph_panel"],
        "ui_language": config.ui_language if config.ui_language in UI_LANGUAGES else "en",
    }


def effective_transition_ms(config: AppConfig) -> int:
    """Decorative transition duration. Interactive graph physics does not use this value."""
    if not config.animations_enabled:
        return 0
    return config.transition_ms


def theme_variables_for(config: AppConfig) -> dict[str, str]:
    foreground = choose_contrast_text(config.accent_color) if config.auto_invert_text else "#e1dfeb"
    surfaces = surfaces_for(config.theme_preset)
    return {
        "ctx-accent": config.accent_color,
        "ctx-accent-text": foreground,
        "ctx-border": config.border_style,
        "ctx-tree-width": f"{config.tree_width_percent}%",
        "ctx-budget-width": f"{100 - config.tree_width_percent}%",
        "ctx-tree-fr": f"{config.tree_width_percent}fr",
        "ctx-budget-fr": f"{100 - config.tree_width_percent}fr",
        "ctx-transition": f"{effective_transition_ms(config)}ms",
        "ctx-bg": surfaces["bg"],
        "ctx-text": surfaces["text"],
        "ctx-header": surfaces["header"],
        "ctx-panel": surfaces["panel"],
        "ctx-dialog": surfaces["dialog"],
        "ctx-footer": surfaces["footer"],
    }


def _validate(data: object) -> AppConfig:
    if not isinstance(data, dict):
        raise ConfigError("Settings must be a JSON object.")
    values = asdict(DEFAULT_CONFIG) | data
    model = values["selected_model"]
    tree = values["include_tree"]
    fmt = values["output_format"]
    ignore = values["custom_ignore"]
    gitignore = values["respect_gitignore"]
    price = values["price_warning_usd"]
    if not isinstance(model, str) or not model.strip():
        raise ConfigError("Enter a non-empty model id.")
    if tree not in ("ask", "always", "never"):
        raise ConfigError("Invalid file-tree mode.")
    if fmt not in ("xml", "markdown"):
        raise ConfigError("Prompt format must be XML or Markdown.")
    if not isinstance(gitignore, bool):
        raise ConfigError("respect_gitignore must be a boolean.")
    if not isinstance(ignore, str):
        raise ConfigError("Custom ignore patterns must be a string.")
    try:
        if isinstance(price, bool) or not isinstance(price, (int, float)):
            raise ValueError
        threshold = float(price)
        if not math.isfinite(threshold) or threshold <= 0:
            raise ValueError
    except (ValueError, OverflowError) as exc:
        raise ConfigError("Cost threshold must be a positive finite number.") from exc
    prefix = values.get("system_prefix", "")
    if not isinstance(prefix, str):
        prefix = ""
    prefix = prefix.replace("\x00", "")
    if len(prefix) > _MAX_PREFIX:
        prefix = prefix[:_MAX_PREFIX]
    strip_empty = values.get("strip_empty_lines", False)
    if not isinstance(strip_empty, bool):
        strip_empty = False
    theme = values.get("graph_theme", "obsidian")
    if theme not in ("obsidian", "matrix"):
        theme = "obsidian"
    width = parse_tree_width(values.get("tree_width_percent", DEFAULT_CONFIG.tree_width_percent))
    border = parse_border_style(values.get("border_style", DEFAULT_CONFIG.border_style))
    accent = normalize_hex_color(values.get("accent_color", DEFAULT_CONFIG.accent_color))
    invert = parse_strict_bool(values.get("auto_invert_text", DEFAULT_CONFIG.auto_invert_text),
                                "auto_invert_text must be a boolean.")
    animations = parse_strict_bool(values.get("animations_enabled", DEFAULT_CONFIG.animations_enabled),
                                    "animations_enabled must be a boolean.")
    transition = parse_transition_ms(values.get("transition_ms", DEFAULT_CONFIG.transition_ms))
    preset = parse_theme_preset(values.get("theme_preset", DEFAULT_CONFIG.theme_preset))
    redact = parse_strict_bool(
        values.get("redact_secrets", DEFAULT_CONFIG.redact_secrets),
        "redact_secrets must be a boolean.",
    )
    template = parse_prompt_template(values.get("prompt_template", DEFAULT_CONFIG.prompt_template))
    layout = parse_ui_layout(values.get("ui_layout", DEFAULT_CONFIG.ui_layout))
    language = parse_ui_language(values.get("ui_language", DEFAULT_CONFIG.ui_language))
    return AppConfig(
        model.strip(), tree, fmt, gitignore, ignore, threshold, prefix, strip_empty, theme,
        width, border, accent, invert, animations, transition, preset, redact, template, layout, language,
    )


class ConfigStore:
    def __init__(self, path: Path | None = None) -> None:
        self.path = path if path is not None else Path.home() / ".ctxpack_config.json"

    def exists(self) -> bool:
        try:
            self.path.stat()
        except FileNotFoundError:
            return False
        except OSError as exc:
            raise ConfigError(f"Could not check settings {self.path}: {exc}") from exc
        return True

    def load(self) -> AppConfig:
        try:
            with self.path.open(encoding="utf-8-sig") as source:
                return _validate(json.load(source))
        except FileNotFoundError:
            return self.reset()
        except (OSError, ValueError, ConfigError, RecursionError) as exc:
            raise ConfigError(f"Could not read settings {self.path}: {exc}") from exc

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
            raise ConfigError(f"Could not save settings {self.path}: {exc}") from exc

    def reset(self) -> AppConfig:
        self.save(DEFAULT_CONFIG)
        return DEFAULT_CONFIG


_MAX_PRESET_NAME = 80
_MAX_PRESET_PATHS = 20_000
_MAX_PRESETS = 100


def _clean_preset_name(name: object) -> str | None:
    if not isinstance(name, str):
        return None
    cleaned = " ".join(name.split())
    if not cleaned or len(cleaned) > _MAX_PRESET_NAME or any(ord(char) < 32 for char in cleaned):
        return None
    return cleaned


def _clean_preset_paths(value: object) -> tuple[str, ...] | None:
    if not isinstance(value, list) or len(value) > _MAX_PRESET_PATHS:
        return None
    paths: list[str] = []
    for item in value:
        if not isinstance(item, str) or not item or len(item) > 4096 or "\x00" in item:
            continue
        if item.startswith(("/", "\\")) or "\\" in item:
            continue
        parts = item.split("/")
        if any(part in ("", ".", "..") for part in parts):
            continue
        paths.append(item)
    return tuple(dict.fromkeys(paths))


def _parse_presets(data: object) -> dict[str, tuple[str, ...]]:
    if isinstance(data, dict) and isinstance(data.get("presets"), dict):
        payload = data["presets"]
    elif isinstance(data, dict):
        payload = data
    else:
        raise ConfigError("Presets must be a JSON object.")
    if len(payload) > _MAX_PRESETS:
        raise ConfigError("Too many presets.")
    presets: dict[str, tuple[str, ...]] = {}
    for name, paths in payload.items():
        cleaned = _clean_preset_name(name)
        cleaned_paths = _clean_preset_paths(paths)
        if cleaned is None or cleaned_paths is None:
            continue
        presets[cleaned] = cleaned_paths
    return presets


def _atomic_write(path: Path, text: str) -> None:
    temporary: Path | None = None
    replaced = False
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as out:
            temporary = Path(out.name)
            out.write(text)
            out.flush()
            os.fsync(out.fileno())
        temporary.replace(path)
        replaced = True
    finally:
        if temporary is not None and not replaced:
            temporary.unlink(missing_ok=True)


class PresetStore:
    """Named checkbox sets. The project file wins; a user directory is the read-only fallback."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.project_path = root / ".ctxpack_presets.json"
        digest = hashlib.sha256(os.fsencode(str(root))).hexdigest()[:16]
        self.fallback_path = Path.home() / ".ctxpack" / "presets" / digest / "presets.json"
        writable = False
        try:
            writable = os.access(root, os.W_OK | os.X_OK)
        except OSError:
            writable = False
        self.path = self.project_path if writable else self.fallback_path

    def load(self) -> tuple[dict[str, tuple[str, ...]], str | None]:
        source = self.path
        if source == self.fallback_path and not source.exists() and self.project_path.exists():
            source = self.project_path
        if not source.exists():
            return {}, None
        try:
            with source.open(encoding="utf-8-sig") as handle:
                return _parse_presets(json.load(handle)), None
        except FileNotFoundError:
            return {}, None
        except (OSError, ValueError, ConfigError, RecursionError, MemoryError) as exc:
            return {}, f"Could not read presets {source}: {exc}"

    def save(self, presets: dict[str, tuple[str, ...]]) -> None:
        if len(presets) > _MAX_PRESETS:
            raise ConfigError("Too many presets.")
        cleaned: dict[str, tuple[str, ...]] = {}
        for name, paths in presets.items():
            preset_name = _clean_preset_name(name)
            preset_paths = _clean_preset_paths(list(paths))
            if preset_name is None or preset_paths is None:
                raise ConfigError(f"Invalid preset: {name!r}")
            cleaned[preset_name] = preset_paths
        text = json.dumps({"version": 1, "presets": cleaned}, ensure_ascii=False, indent=2) + "\n"
        try:
            _atomic_write(self.project_path, text)
            self.path = self.project_path
        except OSError:
            try:
                _atomic_write(self.fallback_path, text)
            except OSError as exc:
                raise ConfigError(f"Could not save presets: {exc}") from exc
            self.path = self.fallback_path
