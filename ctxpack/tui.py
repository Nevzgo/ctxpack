"""Terminal UI. The Textual thread owns the entire selection."""

from __future__ import annotations

import asyncio
import logging
import math
import re
import threading
import webbrowser
from collections import defaultdict
from collections.abc import Callable, Collection
from concurrent.futures import CancelledError
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Literal, TypeVar, cast

from rich.cells import cell_len
from rich.style import Style
from rich.text import Text
from textual import events, on
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen, Screen
from textual.widgets import (
    Button, Checkbox, Footer, Header, Input, Link, OptionList, ProgressBar, Select, Static, TextArea, Tree,
)
from textual.widgets.option_list import Option
from textual.widgets.tree import TreeNode

from .config import (
    CUSTOM_TEMPLATE, CUSTOM_THEME, DEFAULT_CONFIG, PROMPT_TEMPLATES, THEME_PRESETS, AppConfig, ConfigError,
    ConfigStore, PresetStore, appearance_dict, choose_contrast_text, normalize_hex_color, parse_border_style,
    parse_prompt_template, parse_theme_preset, parse_transition_ms, parse_tree_width, parse_ui_language,
    parse_ui_layout, theme_variables_for,
)
from .graph import (
    DependencyGraphData, GraphError, GraphNode, GraphServer, GraphState, build_dependency_graph,
    build_folder_graph_from_files, render_ascii_dependency_graph, toggle_folder_paths,
)
from .packer import (
    ClipboardError, PreparedPrompt, PackingError, PromptInspection, copy_to_clipboard, finalize_prompt,
    inspect_prompt, instruction_tokens, render_source,
)
from .pricing import (
    ModelInfo, PricingService, PricingSnapshot, estimate_cost_usd, format_dialog_cost, format_usd,
)
from .scanner import (
    FileRecord, GitStatus, ProjectScanner, ScanError, ScanResult, context_percent, count_ordinary_tokens,
    encoding_for_model, estimate_selected_tokens, expand_git_impact, git_changed_files, read_scanned_source,
    scale_base_tokens,
)
from .secrets import SecretFinding, format_finding


GITHUB_URL = "https://github.com/Nevzgo/ctxpack"
USDT_TRC20_ADDRESS = "TA68HChPw8nh1bCSMswFwyPCozpfyxwgJa"
TON_ADDRESS = "UQBipclLMw_5iOXriCEB5TxLrmKVBrGKTN25KM38eCK4s3CY"
_ONBOARDING = "First run: Space — select | d — Git | Shift+D — deps | v — preview | / — filter | x — skeleton | g — browser | ? — help"
_UI = {
    "en": {
        "project": "Project Files",
        "budget": "Budget",
        "model": "Model",
        "model_cards": "MODEL",
        "selection": "Selection",
        "selection_cards": "SELECTION",
        "cost": "Input cost",
        "cost_cards": "INPUT COST",
        "dialog_cards": "CHAT (5 TURNS)",
        "context": "Context",
        "context_cards": "CONTEXT",
        "tokens": "tokens",
        "prices": "Prices",
        "estimate": "Estimate uses file contents. The tree and formatting add tokens.",
        "filter": "Filter files and folders…",
        "onboarding": _ONBOARDING,
        "language": "Interface language",
    },
    "ru": {
        "project": "Файлы проекта",
        "budget": "Бюджет",
        "model": "Модель",
        "model_cards": "МОДЕЛЬ",
        "selection": "Выборка",
        "selection_cards": "ВЫБОРКА",
        "cost": "Стоимость ввода",
        "cost_cards": "СТОИМОСТЬ ВВОДА",
        "dialog_cards": "ДИАЛОГ (5 ХОДОВ)",
        "context": "Контекст",
        "context_cards": "КОНТЕКСТ",
        "tokens": "токены",
        "prices": "Цены",
        "estimate": "Оценка считает содержимое файлов. Дерево и оформление добавляют токены.",
        "filter": "Фильтр файлов и папок…",
        "onboarding": "Первый запуск: Space — выбор | d — Git | Shift+D — зависимости | v — просмотр | / — фильтр | x — скелет | g — браузер | ? — справка",
        "language": "Язык интерфейса",
    },
}
_THEME_OPTIONS = [
    ("Obsidian", "obsidian"), ("Cyberpunk", "cyberpunk"), ("Catppuccin", "catppuccin"),
    ("Nord", "nord"), ("Mono", "mono"), ("Custom", CUSTOM_THEME),
]
_TEMPLATE_OPTIONS = [
    ("No template", "none"), ("Bug hunt", "bug_hunt"), ("Refactor", "refactor"),
    ("Write tests", "tests"), ("Explain code", "explain"), ("Custom text", CUSTOM_TEMPLATE),
]
_LOG = logging.getLogger(__name__)
_T = TypeVar("_T")


def cost_color(cost: float, threshold: float) -> Literal["green", "yellow", "red"]:
    if cost < threshold * 0.5:
        return "green"
    return "red" if cost > threshold else "yellow"


def _safe_name(name: str) -> str:
    return name.replace("\r", r"\r").replace("\n", r"\n").replace("\t", r"\t")


def _files_label(count: int) -> str:
    return "1 file" if count == 1 else f"{count:,} files"


def visible_tree_paths(paths: Collection[str], query: str) -> set[str] | None:
    """Paths that match ``query``, plus the folders that contain them. ``None`` means show everything."""
    folded = query.strip().casefold()
    if not folded:
        return None
    visible: set[str] = set()
    for path in paths:
        if folded not in path.casefold():
            continue
        visible.add(path)
        parent = path.rpartition("/")[0]
        while parent:
            visible.add(parent)
            parent = parent.rpartition("/")[0]
    return visible


def highlight_match(name: str, query: str) -> Text:
    needle = query.strip()
    if not needle:
        return Text(name)
    text = Text()
    cursor = 0
    for match in re.finditer(re.escape(needle), name, flags=re.IGNORECASE):
        text.append(name[cursor:match.start()])
        text.append(match.group(0), style="bold #ffe08a")
        cursor = match.end()
    text.append(name[cursor:])
    return text


@dataclass(frozen=True)
class PresetApply:
    name: str
    paths: frozenset[str]
    missing: int


class SettingsModal(ModalScreen[AppConfig | None]):
    BINDINGS = [Binding("escape", "dismiss", "Close")]

    def __init__(self, config: AppConfig, store: ConfigStore, on_reset: Callable[[AppConfig], None]) -> None:
        super().__init__()
        self._config = config
        self._store = store
        self._on_reset = on_reset
        self._ready = False
        self._syncing = False
        self._template_value = config.prompt_template
        self._theme_value = config.theme_preset

    def compose(self) -> ComposeResult:
        with VerticalScroll(classes="dialog"):
            yield Static("Settings", classes="heading")
            yield Static("Interface language", id="label-language")
            yield Select([("English", "en"), ("Русский", "ru")],
                         value=self._config.ui_language, allow_blank=False, id="ui-language")
            yield Static("Selected file tree")
            yield Select([("Ask", "ask"), ("Always include", "always"), ("Never include", "never")],
                         value=self._config.include_tree, allow_blank=False, id="include-tree")
            yield Static("Prompt format")
            yield Select([("XML", "xml"), ("Markdown", "markdown")], allow_blank=False,
                         value=self._config.output_format, id="output-format")
            yield Checkbox("Respect .gitignore", value=self._config.respect_gitignore, id="gitignore")
            yield Static("Ignore patterns, comma-separated")
            yield Input(value=self._config.custom_ignore, id="ignore-patterns")
            yield Static("Cost warning threshold, USD")
            yield Input(value=str(self._config.price_warning_usd), id="threshold")
            yield Static("Prompt role")
            yield Select(_TEMPLATE_OPTIONS, value=self._config.prompt_template, allow_blank=False, id="prompt-template")
            yield Static("Instruction prefix")
            yield Input(value=self._config.system_prefix, placeholder="For example: Analyze this codebase and find bugs:",
                        id="system-prefix")
            yield Checkbox("Collapse consecutive blank lines", value=self._config.strip_empty_lines, id="strip-empty")
            yield Checkbox("Detect and redact secrets", value=self._config.redact_secrets, id="redact-secrets")
            yield Static("Dependency graph theme")
            yield Select([("Obsidian", "obsidian"), ("Matrix", "matrix")], value=self._config.graph_theme,
                         allow_blank=False, id="graph-theme")
            yield Static("File tree width (%)")
            yield Input(value=str(self._config.tree_width_percent), id="tree-width")
            yield Static("Border style")
            yield Select([
                ("Rounded (round)", "round"),
                ("Heavy (heavy)", "heavy"),
                ("Double (double)", "double"),
                ("ASCII (ascii)", "ascii"),
            ], value=self._config.border_style, allow_blank=False, id="border-style")
            yield Static("Layout")
            yield Select([("Classic", "classic"), ("Cards", "cards")],
                         value=self._config.ui_layout, allow_blank=False, id="ui-layout")
            yield Static("Color theme")
            yield Select(_THEME_OPTIONS, value=self._config.theme_preset, allow_blank=False, id="theme-preset")
            yield Static("Accent color (HEX)")
            yield Input(value=self._config.accent_color, id="accent-color")
            yield Checkbox("Auto-invert text", value=self._config.auto_invert_text, id="auto-invert")
            yield Checkbox("Animations", value=self._config.animations_enabled, id="animations")
            yield Static("Transition duration (ms)")
            yield Input(value=str(self._config.transition_ms), id="transition-ms")
            yield Static("", id="settings-error", classes="error", markup=False)
            with Horizontal(classes="buttons"):
                yield Button("Save", variant="primary", id="save-settings")
                yield Button("Reset to defaults", id="reset-settings")

    def on_mount(self) -> None:
        self._template_value = self.query_one("#prompt-template", Select).value
        self._theme_value = self.query_one("#theme-preset", Select).value
        language = self._config.ui_language if self._config.ui_language in _UI else "en"
        self.query_one("#label-language", Static).update(_UI[language]["language"])
        self._ready = True

    def _matching_template(self, text: str) -> str:
        for key, value in PROMPT_TEMPLATES.items():
            if value == text:
                return key
        return CUSTOM_TEMPLATE

    def _matching_theme(self, color: str) -> str:
        for key, value in THEME_PRESETS.items():
            if value == color:
                return key
        return CUSTOM_THEME

    @on(Select.Changed)
    def _selection_changed(self, event: Select.Changed) -> None:
        if not self._ready or self._syncing:
            return
        if event.select.id == "prompt-template":
            if event.value == self._template_value or event.value not in PROMPT_TEMPLATES:
                self._template_value = event.value
                return
            self._template_value = event.value
            self._syncing = True
            try:
                self.query_one("#system-prefix", Input).value = PROMPT_TEMPLATES[str(event.value)]
            finally:
                self._syncing = False
        elif event.select.id == "ui-language":
            try:
                language = parse_ui_language(event.value)
            except ConfigError as exc:
                self.query_one("#settings-error", Static).update(str(exc))
                return
            if language == self._config.ui_language:
                return
            config = replace(self._config, ui_language=cast(Literal["en", "ru"], language))
            try:
                self._store.save(config)
            except ConfigError as exc:
                self.query_one("#settings-error", Static).update(str(exc))
                return
            self._config = config
            self.query_one("#label-language", Static).update(_UI[language]["language"])
            self.query_one("#settings-error", Static).update("")
            self._on_reset(config)
        elif event.select.id == "ui-layout":
            try:
                layout = parse_ui_layout(event.value)
            except ConfigError as exc:
                self.query_one("#settings-error", Static).update(str(exc))
                return
            if layout == self._config.ui_layout:
                return
            config = replace(self._config, ui_layout=cast(Literal["classic", "cards"], layout))
            try:
                self._store.save(config)
            except ConfigError as exc:
                self.query_one("#settings-error", Static).update(str(exc))
                return
            self._config = config
            self.query_one("#settings-error", Static).update("")
            self._on_reset(config)
        elif event.select.id == "theme-preset":
            self._theme_value = event.value
            if event.value in THEME_PRESETS:
                self._syncing = True
                try:
                    self.query_one("#accent-color", Input).value = THEME_PRESETS[str(event.value)]
                finally:
                    self._syncing = False

    @on(Input.Changed)
    def _input_changed(self, event: Input.Changed) -> None:
        if not self._ready or self._syncing:
            return
        if event.input.id == "system-prefix":
            match = self._matching_template(event.value)
            select = self.query_one("#prompt-template", Select)
            if select.value != match:
                self._syncing = True
                try:
                    select.value = match
                    self._template_value = match
                finally:
                    self._syncing = False
        elif event.input.id == "accent-color":
            try:
                color = normalize_hex_color(event.value.strip())
            except ConfigError:
                return
            match = self._matching_theme(color)
            select = self.query_one("#theme-preset", Select)
            if select.value != match:
                self._syncing = True
                try:
                    select.value = match
                    self._theme_value = match
                finally:
                    self._syncing = False

    @on(Button.Pressed, "#save-settings")
    def save_settings(self) -> None:
        error = self.query_one("#settings-error", Static)
        try:
            threshold = float(self.query_one("#threshold", Input).value.strip().replace(",", "."))
            if not math.isfinite(threshold) or threshold <= 0:
                raise ValueError
        except (ValueError, OverflowError):
            error.update("Cost threshold must be a positive number.")
            self.query_one("#threshold", Input).focus()
            return
        theme = self.query_one("#graph-theme", Select).value
        if theme not in ("obsidian", "matrix"):
            theme = "obsidian"
        try:
            tree_width = parse_tree_width(self.query_one("#tree-width", Input).value)
            border_style = parse_border_style(self.query_one("#border-style", Select).value)
            accent_color = normalize_hex_color(self.query_one("#accent-color", Input).value.strip())
            transition_ms = parse_transition_ms(self.query_one("#transition-ms", Input).value)
            theme_preset = parse_theme_preset(self.query_one("#theme-preset", Select).value)
            prompt_template = parse_prompt_template(self.query_one("#prompt-template", Select).value)
            ui_layout = parse_ui_layout(self.query_one("#ui-layout", Select).value)
            ui_language = parse_ui_language(self.query_one("#ui-language", Select).value)
        except ConfigError as exc:
            error.update(str(exc))
            return
        config = replace(
            self._config, include_tree=cast(Literal["ask", "always", "never"], self.query_one("#include-tree", Select).value),
            output_format=cast(Literal["xml", "markdown"], self.query_one("#output-format", Select).value),
            respect_gitignore=self.query_one("#gitignore", Checkbox).value,
            custom_ignore=self.query_one("#ignore-patterns", Input).value, price_warning_usd=threshold,
            system_prefix=self.query_one("#system-prefix", Input).value,
            strip_empty_lines=self.query_one("#strip-empty", Checkbox).value,
            graph_theme=cast(Literal["obsidian", "matrix"], theme),
            tree_width_percent=tree_width,
            border_style=border_style,
            accent_color=accent_color,
            auto_invert_text=self.query_one("#auto-invert", Checkbox).value,
            animations_enabled=self.query_one("#animations", Checkbox).value,
            transition_ms=transition_ms,
            theme_preset=theme_preset,
            redact_secrets=self.query_one("#redact-secrets", Checkbox).value,
            prompt_template=prompt_template,
            ui_layout=cast(Literal["classic", "cards"], ui_layout),
            ui_language=cast(Literal["en", "ru"], ui_language),
        )
        try:
            self._store.save(config)
        except ConfigError as exc:
            error.update(str(exc))
            return
        self.dismiss(config)

    @on(Button.Pressed, "#reset-settings")
    def reset_settings(self) -> None:
        try:
            defaults = self._store.reset()
        except ConfigError as exc:
            self.query_one("#settings-error", Static).update(str(exc))
            return
        self._config = defaults
        self._syncing = True
        try:
            self.query_one("#include-tree", Select).value = defaults.include_tree
            self.query_one("#output-format", Select).value = defaults.output_format
            self.query_one("#gitignore", Checkbox).value = defaults.respect_gitignore
            self.query_one("#ignore-patterns", Input).value = defaults.custom_ignore
            self.query_one("#threshold", Input).value = str(defaults.price_warning_usd)
            self.query_one("#prompt-template", Select).value = defaults.prompt_template
            self.query_one("#system-prefix", Input).value = defaults.system_prefix
            self.query_one("#strip-empty", Checkbox).value = defaults.strip_empty_lines
            self.query_one("#redact-secrets", Checkbox).value = defaults.redact_secrets
            self.query_one("#graph-theme", Select).value = defaults.graph_theme
            self.query_one("#tree-width", Input).value = str(defaults.tree_width_percent)
            self.query_one("#border-style", Select).value = defaults.border_style
            self.query_one("#ui-layout", Select).value = defaults.ui_layout
            self.query_one("#ui-language", Select).value = defaults.ui_language
            self.query_one("#label-language", Static).update(
                _UI[defaults.ui_language if defaults.ui_language in _UI else "en"]["language"])
            self.query_one("#theme-preset", Select).value = defaults.theme_preset
            self.query_one("#accent-color", Input).value = defaults.accent_color
            self.query_one("#auto-invert", Checkbox).value = defaults.auto_invert_text
            self.query_one("#animations", Checkbox).value = defaults.animations_enabled
            self.query_one("#transition-ms", Input).value = str(defaults.transition_ms)
            self._template_value = defaults.prompt_template
            self._theme_value = defaults.theme_preset
        finally:
            self._syncing = False
        self.query_one("#settings-error", Static).update("")
        self._on_reset(defaults)
        self.notify("Defaults saved.")


class HelpModal(ModalScreen[None]):
    BINDINGS = [Binding("escape", "dismiss", "Close")]

    def __init__(self, warnings: tuple[str, ...] = ()) -> None:
        super().__init__()
        self._warnings = warnings

    def compose(self) -> ComposeResult:
        with VerticalScroll(classes="dialog"):
            yield Static("Help", classes="heading")
            yield Static("1. Select files with Space, or from the graph (g)\n"
                         "2. Check the $ budget\n"
                         "3. Press Enter to copy the prompt")
            yield Static("Keys", classes="subheading")
            yield Static("Space  Select a file or folder\n← →    Collapse or expand a folder\n"
                         "Enter  Build the prompt and copy it\n"
                         "v      Preview the final prompt\n"
                         "g      Dependency graph in the browser\n"
                         "Shift+G  Dependency graph in the terminal\n"
                         "x      X-Ray skeleton\n"
                         "d      Select Git-changed files\n"
                         "Shift+D  Smart Git selection plus neighboring imports\n"
                         "/      Filter the tree\np      Selection presets\n"
                         "m      Choose a model\ns      Settings\n"
                         "u      Refresh OpenRouter prices\nr      Rescan the project\n"
                         "?      Help\nq      Quit\n"
                         "Esc    Close a dialog, cancel secret review, or clear the filter")
            yield Static("Graph and appearance", classes="subheading")
            yield Static("The browser page has two modes: Import Network and Folder Hierarchy. "
                         "Hovering highlights neighboring files, and dragging keeps the spring layout. "
                         "Shift+G draws the same dependency graph in the terminal. "
                         "Settings (s) apply tree width, borders, layout (classic or cards), color theme, accent, text contrast, and animations immediately. "
                         "Interface language is English by default and switches to Russian from that same Settings screen. "
                         "Enter and v build the same prompt. When secret detection is on, you can redact matches before copying "
                         "or previewing. "
                         "Directories named *.egg-info, .eggs, .pytest_cache, .mypy_cache, and .ruff_cache, plus "
                         ".ctxpack_presets.json, are left out of the scan. Presets are still saved.")
            yield Static("Tokens and cost", classes="subheading")
            yield Static("The estimate uses the contents of the selected files. The tree and formatting add "
                         "tokens. Other providers use an approximate calibration. "
                         "Only the input-token price is counted. The chat line prices 5 turns, "
                         "because the model rereads the context on every message. "
                         "X-Ray skeleton (x) replaces Python function bodies with \"...\" and drops extra comments.")
            if self._warnings:
                yield Static("Scan warnings", classes="subheading")
                yield Static("\n".join(self._warnings), markup=False)
            yield Static("Project and support", classes="subheading")
            yield Link(GITHUB_URL, url=GITHUB_URL)
            if "/OWNER/" in GITHUB_URL:
                yield Static("Replace OWNER in the GitHub URL with the project owner.", classes="muted")
            yield Static(f"USDT TRC20 · {USDT_TRC20_ADDRESS}\nTON · {TON_ADDRESS}", markup=False)
            yield Button("Close", id="close-help")

    @on(Button.Pressed, "#close-help")
    def close_help(self) -> None:
        self.dismiss(None)


class _ModelFilter(Input):
    BINDINGS = [Binding("down", "focus_models", show=False)]

    def action_focus_models(self) -> None:
        self.screen.query_one(OptionList).focus()


class ModelModal(ModalScreen[str | None]):
    BINDINGS = [Binding("escape", "dismiss", "Close")]

    def __init__(self, service: PricingService, snapshot: PricingSnapshot, selected_model_id: str) -> None:
        super().__init__()
        self._service = service
        self._snapshot = snapshot
        self._selected = selected_model_id

    def compose(self) -> ComposeResult:
        with Vertical(classes="dialog", id="model-dialog"):
            yield Static("Model", classes="heading")
            yield _ModelFilter(placeholder="Filter by name or id", id="model-filter")
            yield Static("", id="model-message", markup=False)
            yield OptionList(id="models", markup=False)
            yield Button("Cancel", id="cancel-model")

    def on_mount(self) -> None:
        self._filter_models()
        self.query_one(Input).focus()

    def update_catalog(self, snapshot: PricingSnapshot) -> None:
        self._snapshot = snapshot
        self._filter_models()

    @on(Input.Changed)
    def _filter_models(self) -> None:
        query = self.query_one(Input).value.strip().casefold()
        models = self._service.display_models(self._snapshot, self._selected)
        if query:
            catalog = {m.id: m for m in (*models, *self._snapshot.models) if not m.is_fallback or
                       m.id == self._selected or self._snapshot.source == "fallback"}
            models = [m for m in catalog.values() if query in m.name.casefold() or query in m.id.casefold()]
        menu = self.query_one(OptionList)
        menu.clear_options()
        for model in models:
            rate = f"{model.input_usd_per_million:.6f}".rstrip("0").rstrip(".") or "0"
            flag = " · fallback estimate" if model.is_fallback else ""
            menu.add_option(Option(Text(f"{model.name} · {model.provider}\n{model.id}\n"
                                        f"${rate} / 1M input · {model.context_length:,} tokens{flag}"),
                                   id=model.id))
        if models:
            menu.highlighted = next((i for i, m in enumerate(models) if m.id == self._selected), 0)
        message = "" if models else "No models found."
        if self._service.resolve_model(self._snapshot, self._selected) is None:
            message = f"No price for {self._selected}. Pick another model. {message}"
        self.query_one("#model-message", Static).update(message)

    @on(OptionList.OptionSelected)
    def choose_model(self, event: OptionList.OptionSelected) -> None:
        self.dismiss(event.option.id)

    @on(Input.Submitted)
    def submit_filter(self) -> None:
        menu = self.query_one(OptionList)
        if menu.highlighted is not None:
            self.dismiss(menu.get_option_at_index(menu.highlighted).id)

    @on(Button.Pressed, "#cancel-model")
    def cancel_model(self) -> None:
        self.dismiss(None)


class IncludeTreeModal(ModalScreen[bool | None]):
    BINDINGS = [Binding("escape", "dismiss", "Cancel")]

    def compose(self) -> ComposeResult:
        with Vertical(classes="dialog"):
            yield Static("Add the selected file tree to the start of the prompt?", classes="heading")
            with Horizontal(classes="buttons"):
                yield Button("Yes", id="tree-yes", variant="primary")
                yield Button("No", id="tree-no")

    @on(Button.Pressed)
    def choose_tree(self, event: Button.Pressed) -> None:
        self.dismiss(event.button.id == "tree-yes")


class PresetsModal(ModalScreen[PresetApply | None]):
    BINDINGS = [Binding("escape", "dismiss", "Close")]

    def __init__(self, store: PresetStore, selected: frozenset[str], available: frozenset[str]) -> None:
        super().__init__()
        self._store = store
        self._selected = selected
        self._available = available
        self._presets, self._warning = store.load()

    def compose(self) -> ComposeResult:
        with Vertical(classes="dialog", id="preset-dialog"):
            yield Static("Selection presets", classes="heading")
            yield Input(placeholder="Preset name, for example Backend API", id="preset-name")
            yield Static("", id="preset-message", markup=False)
            yield OptionList(id="presets")
            with Horizontal(classes="buttons"):
                yield Button("Save", id="save-preset", variant="primary")
                yield Button("Apply", id="apply-preset")
                yield Button("Delete", id="delete-preset")
                yield Button("Close", id="close-presets")

    def on_mount(self) -> None:
        self._refresh()
        self.query_one("#preset-name", Input).focus()

    def _message(self, text: str) -> None:
        self.query_one("#preset-message", Static).update(text)

    def _selected_name(self) -> str | None:
        menu = self.query_one("#presets", OptionList)
        if menu.highlighted is None or menu.option_count == 0:
            return None
        option_id = menu.get_option_at_index(menu.highlighted).id
        return option_id if isinstance(option_id, str) else None

    def _refresh(self, prefer: str | None = None) -> None:
        menu = self.query_one("#presets", OptionList)
        menu.clear_options()
        for name, paths in self._presets.items():
            menu.add_option(Option(f"{name} · {_files_label(len(paths))}", id=name))
        if self._presets:
            menu.highlighted = next((index for index, name in enumerate(self._presets) if name == prefer), 0)
        note = self._warning or ""
        if self._store.path != self._store.project_path:
            note = (note + " " if note else "") + "Project is not writable. Presets are stored in your user directory."
        if not self._presets and not note:
            note = "No saved presets."
        self._message(note.strip())

    def _persist(self) -> bool:
        try:
            self._store.save(self._presets)
        except ConfigError as exc:
            self._message(str(exc))
            return False
        self._warning = None
        return True

    @on(Button.Pressed, "#save-preset")
    def save_preset(self) -> None:
        name = " ".join(self.query_one("#preset-name", Input).value.split())
        if not name:
            self._message("Enter a preset name.")
            return
        if len(name) > 80:
            self._message("Preset name is longer than 80 characters.")
            return
        if not self._selected:
            self._message("No selected files to save.")
            return
        self._presets[name] = tuple(sorted(self._selected))
        if not self._persist():
            self._presets.pop(name, None)
            return
        self._refresh(name)
        self.notify(f"Preset \"{name}\" saved ({_files_label(len(self._selected))}).")

    @on(Button.Pressed, "#apply-preset")
    def apply_preset(self) -> None:
        name = self._selected_name()
        if name is None or name not in self._presets:
            self._message("Select a preset in the list.")
            return
        stored = self._presets[name]
        present = frozenset(path for path in stored if path in self._available)
        self.dismiss(PresetApply(name, present, len(stored) - len(present)))

    @on(OptionList.OptionSelected, "#presets")
    def apply_from_list(self, event: OptionList.OptionSelected) -> None:
        if isinstance(event.option.id, str):
            self.query_one("#preset-name", Input).value = event.option.id
            self.apply_preset()

    @on(Button.Pressed, "#delete-preset")
    def delete_preset(self) -> None:
        name = self._selected_name()
        if name is None or name not in self._presets:
            self._message("Select the preset to delete.")
            return
        removed = self._presets.pop(name)
        if not self._persist():
            self._presets[name] = removed
            return
        self._refresh()
        self.notify(f"Preset \"{name}\" deleted.")

    @on(Button.Pressed, "#close-presets")
    def close_presets(self) -> None:
        self.dismiss(None)


class _TreeFilter(Input):
    BINDINGS = [
        Binding("escape", "clear_filter", show=False),
        Binding("enter", "focus_tree", show=False),
    ]

    def on_input_changed(self, event: Input.Changed) -> None:
        # The "/" shortcut can land in the field after it takes focus. Paths are relative.
        value = event.value[1:] if event.value.startswith("/") else event.value
        if value != event.value:
            self.value = value
            return
        cast(CtxPackApp, self.app)._set_tree_query(value)

    def action_clear_filter(self) -> None:
        cast(CtxPackApp, self.app).action_clear_filter()

    def action_focus_tree(self) -> None:
        cast(CtxPackApp, self.app)._home.query_one(_ProjectTree).focus()


class _ProjectTree(Tree[str]):
    BINDINGS = [
        Binding("left", "collapse_or_parent", show=False),
        Binding("right", "expand_or_child", show=False),
        Binding("space", "toggle_current", "Select", show=False),
        Binding("enter", "pack", "Copy", show=False),
    ]

    def action_toggle_current(self) -> None:
        cast(CtxPackApp, self.app).action_toggle_current()

    def action_pack(self) -> None:
        cast(CtxPackApp, self.app).action_pack()

    def action_collapse_or_parent(self) -> None:
        node = self.cursor_node
        if node is not None:
            if node.allow_expand and node.is_expanded:
                node.collapse()
            elif node.parent is not None:
                self.move_cursor(node.parent)

    def action_expand_or_child(self) -> None:
        node = self.cursor_node
        if node is not None and node.allow_expand:
            if node.is_expanded and node.children:
                self.move_cursor(node.children[0])
            else:
                node.expand()

    def render_label(self, node: TreeNode[str], base_style: Style, style: Style) -> Text:
        text = super().render_label(node, base_style, style)
        app = self.app
        if not isinstance(app, CtxPackApp) or app.config.ui_layout != "cards" or not isinstance(node.data, str):
            return text
        tokens = f"{app._totals.get(node.data, 0):,}"
        guide = 0
        current: TreeNode[str] | None = node
        while current is not None and current.parent is not None:
            guide += self.guide_depth
            current = current.parent
        if not self.show_root and guide:
            guide -= self.guide_depth
        target = self.scrollable_content_region.width
        gap = max(2, target - guide - text.cell_len - cell_len(tokens)) if target else 2
        figures = Text(" " * gap + tokens, style="#9a94aa")
        if style.bgcolor is not None:
            figures.stylize(style)
        text.append(figures)
        return text


class AsciiGraphModal(ModalScreen[None]):
    BINDINGS = [Binding("escape", "dismiss", "Close")]

    def __init__(self, text: str) -> None:
        super().__init__()
        self._text = text

    def compose(self) -> ComposeResult:
        with VerticalScroll(classes="dialog", id="ascii-dialog"):
            yield Static("Dependency graph", classes="heading")
            yield Static(self._text, id="ascii-graph", markup=False)
            yield Button("Close", id="close-ascii")

    @on(Button.Pressed, "#close-ascii")
    def close_ascii(self) -> None:
        self.dismiss(None)


class SecretConfirmationModal(ModalScreen[str | None]):
    """Three outcomes: redact, keep the original text, or cancel the operation."""

    BINDINGS = [Binding("escape", "cancel", "Cancel", priority=True)]

    def __init__(self, findings: tuple[SecretFinding, ...]) -> None:
        super().__init__()
        self._findings = findings

    def compose(self) -> ComposeResult:
        with Vertical(classes="dialog", id="secret-dialog"):
            yield Static("Potential secrets found", classes="heading")
            yield Static(
                "Potential secrets were found. If you continue without redacting, "
                "they will be included in the prompt and the clipboard.\n"
                f"Found: {len(self._findings)}. Line numbers refer to the text that will go into the prompt.",
                markup=False,
            )
            with VerticalScroll(id="secret-list"):
                yield Static("\n".join(format_finding(finding) for finding in self._findings), markup=False)
            with Vertical(classes="buttons"):
                yield Button("Redact secrets and continue", variant="primary", id="secret-redact")
                yield Button("Keep original text", id="secret-keep")
                yield Button("Cancel", id="secret-cancel")

    def on_mount(self) -> None:
        self.query_one("#secret-redact", Button).focus()

    def action_cancel(self) -> None:
        self.dismiss("cancel")

    @on(Button.Pressed, "#secret-redact")
    def redact(self) -> None:
        self.dismiss("redact")

    @on(Button.Pressed, "#secret-keep")
    def keep(self) -> None:
        self.dismiss("keep")

    @on(Button.Pressed, "#secret-cancel")
    def cancel(self) -> None:
        self.dismiss("cancel")


class PromptPreviewModal(ModalScreen[None]):
    """Immutable snapshot of one prepared prompt."""

    BINDINGS = [Binding("escape", "dismiss", "Close", priority=True)]

    def __init__(self, prepared: PreparedPrompt) -> None:
        super().__init__()
        self.prepared = prepared

    def compose(self) -> ComposeResult:
        cost = self.prepared.estimated_cost_usd
        cost_text = f"${cost:.4f}" if isinstance(cost, float) and math.isfinite(cost) and cost >= 0 else "—"
        with Vertical(classes="dialog", id="preview-dialog"):
            yield Static("Final prompt preview", classes="heading")
            yield Static(
                f"Files: {self.prepared.file_count}\n"
                f"Tokens in the final prompt: {self.prepared.token_count:,}\n"
                f"Estimated cost: {cost_text}\n"
                f"Format: {'XML' if self.prepared.output_format == 'xml' else 'Markdown'}\n"
                f"Exact count for the tiktoken encoding {self.prepared.encoding_name}. "
                "Cost is an estimate for the selected model, not the provider's meter.",
                id="preview-stats",
                markup=False,
            )
            yield TextArea(self.prepared.text, read_only=True, show_line_numbers=False, id="preview-text")
            with Horizontal(classes="buttons"):
                yield Button("Copy to clipboard", variant="primary", id="copy-preview")
                yield Button("Close", id="close-preview")

    @on(Button.Pressed, "#copy-preview")
    def copy_preview(self) -> None:
        try:
            copy_to_clipboard(self.prepared.text)
        except ClipboardError as exc:
            self.notify(str(exc), severity="error", markup=False)
            return
        self.notify("Prompt copied to the clipboard.")

    @on(Button.Pressed, "#close-preview")
    def close_preview(self) -> None:
        self.dismiss(None)


@dataclass(frozen=True)
class _GitJob:
    impact: bool
    status: GitStatus
    paths: tuple[str, ...]
    graph: DependencyGraphData | None
    graph_failed: bool
    scan_id: int


class _ProjectScreen(Screen[None]):
    # Only the project screen owns these bindings. Modal inputs route their own keys.
    BINDINGS = [
        Binding("space", "app.toggle_current", "Select", key_display="Space"),
        Binding("d", "app.git_select", "Git"),
        Binding("D", "app.git_impact", "Git+", key_display="Shift+D"),
        Binding("shift+d", "app.git_impact", show=False),
        Binding("v", "app.preview", "Preview"),
        Binding("slash", "app.filter_tree", "Filter", key_display="/"),
        Binding("x", "app.skeleton", "Skeleton"),
        Binding("p", "app.presets", "Presets"),
        Binding("g", "app.graph", "Graph"),
        Binding("G", "app.ascii_graph", "ASCII", key_display="Shift+G"),
        Binding("shift+g", "app.ascii_graph", show=False),
        Binding("m", "app.models", "Model"),
        Binding("s", "app.settings", "Settings"),
        Binding("u", "app.refresh_prices", "Prices", show=False),
        Binding("enter", "app.pack", "Copy", key_display="Enter"),
        Binding("question_mark", "app.help", "Help", key_display="?"),
        Binding("q", "app.quit", "Quit"),
        Binding("r", "app.rescan", "Rescan", show=False),
        Binding("escape", "app.clear_filter", show=False),
    ]

    def on_resize(self, event: events.Resize) -> None:
        self.set_class(event.size.width < 68, "narrow")


class CtxPackApp(App[None]):
    TITLE = "CtxPack"
    ENABLE_COMMAND_PALETTE = False
    CSS = """
    Screen { background: $ctx-bg; color: $ctx-text; }
    Header { background: $ctx-header; color: $ctx-text; }
    Footer { background: $ctx-footer; }
    #onboarding { height: auto; padding: 0 1; background: #3b3150; color: #eee1ff; }
    #panels { height: 1fr; }
    #project, #budget {
        border: $ctx-border $ctx-accent;
        border-title-color: $ctx-accent;
        transition: width $ctx-transition in_out_cubic;
    }
    #project { width: $ctx-tree-width; }
    #budget { width: $ctx-budget-width; padding: 0 1; }
    #files { height: 1fr; background: $ctx-panel; }
    #scan-status { height: auto; max-height: 4; color: #b7b2c6; padding: 0 1; }
    #budget Static { height: auto; }
    .subheading { margin-top: 1; text-style: bold; color: #ccc4de; }
    .heading { text-style: bold; color: #e0caff; margin-bottom: 1; height: auto; }
    .muted, #pricing-status, #estimate-note { color: #b9b4c8; }
    #tree-filter { margin: 0 0 1 0; }
    #cost { text-style: bold; }
    #dialog-cost, #skeleton-status { color: #b9b4c8; }
    .green { color: #8bdfad; } .yellow { color: #f0cc77; } .red, .error { color: #ff958e; }
    #context-bar { width: 100%; } #context-bar Bar { width: 1fr; }
    #context-bar Bar > .bar--bar { color: $ctx-accent; }
    #files:focus > .tree--cursor { background: $ctx-accent; color: $ctx-accent-text; }
    Button.-style-default, Button.-style-flat {
        background: $ctx-accent;
        color: $ctx-accent-text;
        border: $ctx-border $ctx-accent;
    }
    #context-bar.overflow Bar > .bar--bar { color: #ff958e; }
    #token-heading { display: none; height: 1; }
    #cost-callout, #dialog-callout { height: auto; width: 100%; padding: 0; margin: 0; border: none; }
    #dialog-label { display: none; }
    .cards Screen, .cards Header { background: #0b0d14; }
    .cards #panels {
        layout: grid;
        grid-size: 2;
        grid-columns: $ctx-tree-fr $ctx-budget-fr;
        grid-gutter: 1 2;
        margin: 1 1 0 1;
        padding: 0;
        background: #0b0d14;
    }
    .cards #project, .cards #budget {
        width: 100%;
        height: 1fr;
        background: #141724;
        padding: 1 2;
        margin: 0;
        border: $ctx-border $ctx-accent;
    }
    .cards #files, .cards #scan-status { background: #141724; }
    .cards #token-heading {
        display: block;
        width: 100%;
        height: 1;
        content-align: right middle;
        color: #8a849c;
        text-style: italic;
        background: #141724;
    }
    .cards #current-model {
        border: round $ctx-accent;
        background: #10131c;
        padding: 0 1;
        margin: 0 0 1 0;
        height: auto;
        text-style: bold;
    }
    .cards #cost-callout, .cards #dialog-callout {
        border: round $ctx-accent;
        background: #1b2138;
        padding: 0 1;
        margin: 0 0 1 0;
        height: auto;
    }
    .cards #cost-callout .subheading, .cards #dialog-callout .subheading {
        margin-top: 0;
        color: #c9c3dc;
        text-style: bold;
    }
    .cards #dialog-label { display: block; height: auto; }
    .cards #cost { text-style: bold; color: #e8fff2; }
    .cards #cost.green { color: #8bdfad; }
    .cards #cost.yellow { color: #f0cc77; }
    .cards #cost.red { color: #ff958e; }
    .cards #dialog-cost { text-style: bold; color: #ffffff; }
    .cards #context-bar {
        width: 100%;
        height: 1;
        margin: 1 0 0 0;
        background: #0e111b;
    }
    .cards #context-bar Bar { width: 1fr; height: 1; }
    .cards #context-bar Bar > .bar--bar { color: #d4c6ff; background: #0e111b; }
    .cards #context-bar.overflow Bar > .bar--bar { color: #ff958e; background: #0e111b; }
    .cards Footer { margin: 1; background: #141724; }
    .narrow #panels { layout: vertical; }
    .narrow #project, .narrow #budget { width: 100%; height: 1fr; }
    .cards .narrow #panels {
        layout: grid;
        grid-size: 1;
        grid-columns: 1fr;
        grid-gutter: 1 2;
    }
    .cards .narrow #project, .cards .narrow #budget { width: 100%; height: 1fr; }
    ModalScreen { align: center middle; background: #090911 75%; }
    .dialog { width: 72; max-width: 96%; height: auto; max-height: 94%;
              border: $ctx-border $ctx-accent; background: $ctx-dialog; padding: 1 2; }
    #ascii-dialog { width: 88; height: 80%; }
    #preview-dialog { width: 92; height: 90%; }
    #preview-text { height: 1fr; }
    #preview-stats { height: auto; margin-bottom: 1; }
    #secret-dialog { width: 88; height: 86%; }
    #secret-list { height: 1fr; border: round #39364a; padding: 0 1; margin-bottom: 1; }
    #secret-dialog .buttons { layout: vertical; height: auto; }
    #secret-dialog .buttons Button { width: 100%; margin: 0 0 1 0; }
    #ascii-graph { width: auto; }
    .dialog Select, .dialog Input, .dialog Checkbox { margin-bottom: 1; }
    .buttons { height: auto; } .buttons Button { min-width: 5; width: auto; margin-right: 1; }
    #model-dialog, #preset-dialog { height: 85%; } #models, #presets { height: 1fr; }
    #model-message, #settings-error { height: auto; }
    """

    def __init__(self, root: Path, config_store: ConfigStore, config: AppConfig, show_onboarding: bool,
                 startup_warning: str | None = None) -> None:
        super().__init__()
        self._scanner = ProjectScanner(root, config)
        self.root = self._scanner.root
        self.config_store = config_store
        self.config = config
        self.show_onboarding = show_onboarding
        self._startup_warning = startup_warning
        self.selected_paths: set[str] = set()
        self.scan_result: ScanResult | None = None
        self._prices = PricingService()
        self.pricing_snapshot = self._prices.load_cached_or_fallback()
        self._model = self._prices.resolve_model(self.pricing_snapshot, config.selected_model)
        self.graph_data: DependencyGraphData | None = None
        self.graph_server: GraphServer | None = None
        self._shutting_down = threading.Event()
        self._scanning = self._refreshing = self._building_graph = self._packing = False
        self._open_requested = False
        self._scan_generation = self._graph_generation = 0
        self._scan_error = ""
        self._path_nodes: dict[str, TreeNode[str]] = {}
        self._descendants: dict[str, list[str]] = {}
        self._totals: dict[str, int] = {}
        self._financial: GraphState | None = None
        self.skeleton_mode = False
        self._transformed_base: dict[str, int] | None = None
        self._transforming = False
        self._transform_generation = 0
        self._active_transform: int | None = None
        self._tree_query = ""
        self._expanded_before_filter: set[str] | None = None
        self._git_loading = False
        self._ascii_requested = False
        self._prompt_generation = 0
        self._prompt_action = "copy"
        self._pending_inspection: PromptInspection | None = None
        self._home = _ProjectScreen()

    def get_theme_variable_defaults(self) -> dict[str, str]:
        config = self.config if isinstance(getattr(self, "config", None), AppConfig) else DEFAULT_CONFIG
        return theme_variables_for(config)

    def apply_appearance(self) -> None:
        """Apply the saved appearance immediately to mounted widgets and the open graph."""
        self.set_class(self.config.ui_layout == "cards", "cards")
        if self.is_mounted:
            self._sync_layout_copy()
            self.refresh_css(animate=bool(self.config.animations_enabled and self.config.transition_ms))
            for path, node in list(self._path_nodes.items()):
                node.set_label(self._label(path))
        if self.graph_server is not None:
            self.graph_server.set_appearance(appearance_dict(self.config))

    def _ui(self, key: str) -> str:
        language = self.config.ui_language if self.config.ui_language in _UI else "en"
        return _UI[language][key]

    def _sync_layout_copy(self) -> None:
        """Swap dashboard wording. Classic keeps the original sentence case."""
        cards = self.config.ui_layout == "cards"
        home = self._home
        home.query_one("#model-label", Static).update(self._ui("model_cards" if cards else "model"))
        home.query_one("#selection-label", Static).update(self._ui("selection_cards" if cards else "selection"))
        home.query_one("#cost-label", Static).update(self._ui("cost_cards" if cards else "cost"))
        home.query_one("#dialog-label", Static).update(self._ui("dialog_cards") if cards else "")
        home.query_one("#context-label", Static).update(self._ui("context_cards" if cards else "context"))
        home.query_one("#project").border_title = self._ui("project")
        home.query_one("#budget").border_title = self._ui("budget")
        home.query_one("#token-heading", Static).update(self._ui("tokens"))
        home.query_one("#prices-label", Static).update(self._ui("prices"))
        home.query_one("#estimate-note", Static).update(self._ui("estimate"))
        home.query_one("#onboarding", Static).update(self._ui("onboarding"))
        home.query_one("#tree-filter", _TreeFilter).placeholder = self._ui("filter")

    def _dialog_value(self, cost: float | None) -> str:
        """Classic keeps the full sentence. Cards show only the hero amount."""
        if cost is None:
            amount = "—"
            sentence = "Chat (5 turns): —"
        else:
            sentence = format_dialog_cost(cost)
            amount = sentence.split(": ", 1)[1] if ": " in sentence else sentence
        if self.config.ui_language == "ru":
            sentence = sentence.replace("Chat (", "Диалог (", 1).replace(" turns)", " ходов)", 1)
        return amount if self.config.ui_layout == "cards" else sentence

    def get_default_screen(self) -> Screen[None]:
        return self._home

    def compose(self) -> ComposeResult:
        yield Header()
        yield Static(_ONBOARDING, id="onboarding", markup=False)
        with Horizontal(id="panels"):
            with Vertical(id="project"):
                yield Static("tokens", id="token-heading")
                yield _TreeFilter(placeholder="Filter files and folders…", id="tree-filter")
                yield _ProjectTree(Text(self.root.name or "."), "", id="files")
                yield Static("", id="scan-status", markup=False)
            with VerticalScroll(id="budget"):
                yield Static("Model", id="model-label", classes="subheading")
                yield Static("", id="current-model", markup=False)
                yield Static("Selection", id="selection-label", classes="subheading")
                yield Static("", id="selection", markup=False)
                with Vertical(id="cost-callout"):
                    yield Static("Input cost", id="cost-label", classes="subheading")
                    yield Static("", id="cost", markup=False)
                with Vertical(id="dialog-callout"):
                    yield Static("", id="dialog-label", classes="subheading")
                    yield Static("", id="dialog-cost", markup=False)
                yield Static("", id="skeleton-status", markup=False)
                yield Static("Context", id="context-label", classes="subheading")
                yield Static("", id="context", markup=False)
                yield ProgressBar(total=100, show_eta=False, show_percentage=False, id="context-bar")
                yield Static("Prices", id="prices-label", classes="subheading")
                yield Static("", id="pricing-status", markup=False)
                yield Static("Estimate uses file contents. The tree and formatting add tokens.",
                             id="estimate-note", classes="subheading")
        yield Footer(show_command_palette=False, compact=True)

    def on_mount(self) -> None:
        self.theme = "textual-dark"
        self.sub_title = _safe_name(self.root.name or str(self.root))
        self._home.query_one("#project").border_title = "Project Files"
        self._home.query_one("#budget").border_title = "Budget"
        self._home.query_one("#onboarding").display = self.show_onboarding
        tree = self._home.query_one(_ProjectTree)
        tree.auto_expand = False
        tree.root.expand()
        self._home.query_one(_TreeFilter).display = False
        if self._startup_warning:
            self.notify(self._startup_warning, severity="warning", timeout=12, markup=False)
        if self.pricing_snapshot.error:
            self.notify(self.pricing_snapshot.error, severity="warning", markup=False)
        self.action_rescan()
        self.apply_appearance()
        if self.focused is None or not self.focused.display:
            tree.focus()
        if self._prices.is_stale(self.pricing_snapshot):
            self.action_refresh_prices()

    async def on_event(self, event: events.Event) -> None:
        await super().on_event(event)
        if self.show_onboarding and isinstance(event, (events.Key, events.MouseUp)) and self.is_mounted:
            self.show_onboarding = False
            self.call_after_refresh(self._hide_onboarding)

    def _hide_onboarding(self) -> None:
        if not self._shutting_down.is_set():
            self._home.query_one("#onboarding").display = False

    def _worker(self, name: str, work: Callable[[], _T], done: Callable[[_T], None],
                failed: Callable[[str], None]) -> None:
        def deliver(callback: Callable[[_T], None], value: _T) -> None:
            if not self._shutting_down.is_set():
                callback(value)

        def publish(callback: Callable[[_T], None], value: _T) -> None:
            if self._shutting_down.is_set():
                return
            try:
                self.call_from_thread(deliver, callback, value)
            except (RuntimeError, CancelledError) as exc:
                if not self._shutting_down.is_set():
                    _LOG.exception("Could not deliver %s result: %s", name, exc)

        def run() -> None:
            try:
                value = work()
            except Exception as exc:
                _LOG.debug("Worker %s failed", name, exc_info=True)
                publish(failed, str(exc))
            else:
                publish(done, value)

        try:
            threading.Thread(target=run, daemon=True, name=f"ctxpack-{name}").start()
        except RuntimeError as exc:
            failed(f"Could not start a background task: {exc}")

    def action_rescan(self) -> None:
        self._scan_generation += 1
        self.scan_result = None
        self._scan_error = ""
        self._invalidate_graph()
        self._home.query_one(_ProjectTree).disabled = True
        self._update_dashboard()
        if not self._scanning:
            self._launch_scan()

    def _launch_scan(self) -> None:
        self._scanning = True
        generation = self._scan_generation
        config = self.config
        encoding = encoding_for_model(self._model) if self._model else "cl100k_base"

        def scan() -> ScanResult:
            # At most one scan uses the scanner and its token cache at any time.
            self._scanner.config = config
            return self._scanner.scan(encoding)

        self._worker("scan", scan, lambda result: self._finish_scan(generation, result, ""),
                     lambda error: self._finish_scan(generation, None, error))

    def _finish_scan(self, generation: int, result: ScanResult | None, error: str) -> None:
        self._scanning = False
        if generation != self._scan_generation:
            self._launch_scan()
            return
        self.scan_result = result
        self._scan_error = error
        if result is None:
            self.notify(f"Could not scan the project. {error}", severity="error", markup=False)
        else:
            self.selected_paths.intersection_update(result.files)
            self._transformed_base = None
            self._rebuild_tree()
            self._schedule_transform()
            if result.warnings:
                self.notify(f"Warnings: {len(result.warnings)}. Details are in help (?).",
                            severity="warning")
        self._update_dashboard()
        self._ensure_graph()

    def _file_tokens(self, path: str, record: FileRecord) -> int:
        base = record.base_tokens
        if self._transformed_base is not None:
            base = self._transformed_base.get(path, base)
        if self._model is None:
            return base
        try:
            return scale_base_tokens(base, self._model)
        except ScanError:
            return base

    def _rebuild_tree(self, expanded: set[str] | None = None, *, expand_all: bool = False) -> None:
        scan = self.scan_result
        if scan is None:
            return
        tree = self._home.query_one(_ProjectTree)
        cursor = tree.cursor_node.data if tree.cursor_node is not None else ""
        if expanded is None:
            expanded = {p for p, n in self._path_nodes.items() if n.is_expanded}
        visible = visible_tree_paths(scan.files, self._tree_query)
        descendants: dict[str, list[str]] = defaultdict(list)
        descendants[""] = []
        totals: dict[str, int] = defaultdict(int)
        for path, record in scan.files.items():
            if visible is not None and path not in visible:
                continue
            count = self._file_tokens(path, record)
            totals[path] = count
            for ancestor in PurePosixPath(path).parents:
                directory = "" if ancestor == PurePosixPath(".") else ancestor.as_posix()
                descendants[directory].append(path)
                totals[directory] += count
        self._descendants, self._totals = dict(descendants), dict(totals)
        tree.clear()
        self._path_nodes = {"": tree.root}
        tree.root.set_label(self._label(""))
        for path in sorted(directory for directory in descendants if directory):
            parent = path.rpartition("/")[0]
            self._path_nodes[path] = self._path_nodes[parent].add(
                self._label(path), path, expand=expand_all or path in expanded,
            )
        for path in scan.files:
            if visible is not None and path not in visible:
                continue
            parent = path.rpartition("/")[0]
            parent_node = self._path_nodes.get(parent)
            if parent_node is None:
                continue
            self._path_nodes[path] = parent_node.add_leaf(self._label(path), path)
        tree.disabled = False
        if cursor in self._path_nodes:
            tree.call_after_refresh(tree.move_cursor, self._path_nodes[cursor])
        # The hidden filter is the first input, so it can hold focus while the tree is still disabled.
        if self.screen is self._home and (self.focused is None or not self.focused.display):
            tree.focus()

    def _label(self, path: str) -> Text:
        if path in self._descendants:
            children = self._descendants[path]
            count = sum(p in self.selected_paths for p in children)
            mark = " " if count == 0 else ("x" if count == len(children) else "-")
        else:
            mark = "x" if path in self.selected_paths else " "
        name = _safe_name(PurePosixPath(path).name if path else self.root.name or ".")
        unit = "tokens" if self._model else "base tokens"
        label = Text()
        if mark == " ":
            mark_style = "#aaa5b7"
        else:
            accent = self.config.accent_color
            foreground = choose_contrast_text(accent) if self.config.auto_invert_text else "#e1dfeb"
            mark_style = f"{foreground} on {accent}"
        label.append(f"[{mark}] ", style=mark_style)
        label.append_text(highlight_match(name, self._tree_query))
        if self.config.ui_layout != "cards":
            label.append(f"  {self._totals.get(path, 0):,} {unit}", style="#aaa5b7")
        return label

    def _change_selection(self, paths: Collection[str], *, select: bool) -> None:
        targets = set(paths)
        changed = targets - self.selected_paths if select else targets & self.selected_paths
        if select:
            self.selected_paths.update(changed)
        else:
            self.selected_paths.difference_update(changed)
        labels = set(changed)
        for path in changed:
            labels.update("" if p == PurePosixPath(".") else p.as_posix() for p in PurePosixPath(path).parents)
        for path in labels:
            node = self._path_nodes.get(path)
            if node is not None:
                node.set_label(self._label(path))
        self._update_dashboard()

    def _set_selection(self, paths: Collection[str]) -> None:
        scan = self.scan_result
        if scan is None:
            return
        self.selected_paths = {path for path in paths if path in scan.files}
        for path, node in self._path_nodes.items():
            node.set_label(self._label(path))
        self._update_dashboard()

    def _toggle(self, path: str) -> None:
        if self.scan_result is None:
            return
        if path in self._descendants:
            targets = self._descendants[path]
            self._change_selection(targets, select=not all(p in self.selected_paths for p in targets))
        elif path in self.scan_result.files:
            self._change_selection((path,), select=path not in self.selected_paths)

    def action_toggle_current(self) -> None:
        node = self._home.query_one(_ProjectTree).cursor_node
        if node is not None and node.data is not None:
            self._toggle(node.data)

    @on(Tree.NodeSelected, "#files")
    def _mouse_selection(self, event: Tree.NodeSelected[str]) -> None:
        if event.node.data is not None:
            self._toggle(event.node.data)

    def _update_dashboard(self) -> None:
        model = self._model
        home = self._home
        scan = self.scan_result
        model_text = f"{model.name}\n{model.id}" if model else f"{self.config.selected_model}\nNo price · m — choose a model"
        if model and model.is_fallback:
            model_text += "\nFallback price estimate"
        home.query_one("#current-model", Static).update(model_text)
        cost_widget = home.query_one("#cost", Static)
        dialog_widget = home.query_one("#dialog-cost", Static)
        skeleton_widget = home.query_one("#skeleton-status", Static)
        context_widget = home.query_one("#context", Static)
        bar = home.query_one("#context-bar", ProgressBar)
        self._financial = None
        percent = 0.0
        saved_tokens = 0
        saved_cost = 0.0
        if scan is not None and model is not None:
            try:
                tokens = estimate_selected_tokens(scan, self.selected_paths, model, self._transformed_base)
                tokens += instruction_tokens(self.config, scan.encoding_name, model)
                full_tokens = estimate_selected_tokens(scan, self.selected_paths, model)
                full_tokens += instruction_tokens(self.config, scan.encoding_name, model)
                cost = estimate_cost_usd(tokens, model)
                full_cost = estimate_cost_usd(full_tokens, model)
            except (ScanError, PricingError) as exc:
                home.query_one("#selection", Static).update(f"Files: {len(self.selected_paths)}")
                cost_widget.update("—")
                cost_widget.set_classes("red")
                dialog_widget.update(self._dialog_value(None))
                context_widget.update(str(exc))
                bar.update(progress=0)
            else:
                saved_tokens = max(0, full_tokens - tokens)
                saved_cost = max(0.0, full_cost - cost)
                self._financial = GraphState(
                    frozenset(self.selected_paths), tokens, cost, model.id, model.context_length,
                )
                percent = context_percent(tokens, model.context_length)
                home.query_one("#selection", Static).update(f"Files: {len(self.selected_paths)}\n≈ {tokens:,} tokens")
                cost_widget.update(format_usd(cost))
                cost_widget.set_classes(cost_color(cost, self.config.price_warning_usd))
                dialog_widget.update(self._dialog_value(cost))
                overflow = " · over limit!" if percent > 100 else ""
                shown = min(percent, 9999.9)
                context_widget.update(f"{shown:.1f}% / {model.context_length:,}{overflow}")
        else:
            home.query_one("#selection", Static).update("Scanning…" if scan is None and not self._scan_error
                                                      else f"Files: {len(self.selected_paths)}")
            cost_widget.update("—")
            cost_widget.set_classes("")
            dialog_widget.update(self._dialog_value(None))
            context_widget.update(f"— / {model.context_length:,}" if model else "—")
        if self._transforming:
            skeleton_line = "Recounting tokens…"
        elif self.skeleton_mode:
            skeleton_line = f"Skeleton: on · saved ≈ {saved_tokens:,} tokens (~{format_usd(saved_cost)})"
        else:
            skeleton_line = "Skeleton: off · press x"
        if self.config.strip_empty_lines and not self._transforming:
            skeleton_line += " · blank lines collapsed"
        skeleton_widget.update(skeleton_line)
        context_widget.set_class(percent > 100, "red")
        bar.set_class(percent > 100, "overflow")
        bar.update(progress=min(max(percent, 0.0), 100.0))
        status = {"live": "OpenRouter", "cache": "OpenRouter cache", "fallback": "Fallback data"}[self.pricing_snapshot.source]
        if self.pricing_snapshot.updated_at is not None:
            status += datetime.fromtimestamp(self.pricing_snapshot.updated_at).strftime(" · %Y-%m-%d %H:%M")
        if self._refreshing:
            status += "\nRefreshing prices…"
        elif self.pricing_snapshot.error:
            status += "\n" + self.pricing_snapshot.error
        home.query_one("#pricing-status", Static).update(status)
        if self._scan_error:
            scan_status = f"{self._scan_error} · r — retry"
        elif scan is None:
            scan_status = "Scanning the project…"
        else:
            scan_status = f"Files available: {len(scan.files)}"
            if scan.warnings:
                scan_status += f" · Warnings: {len(scan.warnings)} (?)"
        if self._building_graph:
            scan_status += " · Building graph…"
        if self._packing:
            scan_status += " · Preparing prompt…"
        home.query_one("#scan-status", Static).update(scan_status)

    def action_refresh_prices(self) -> None:
        if self._refreshing or self._shutting_down.is_set():
            return
        self._refreshing = True
        self._update_dashboard()
        self._worker("prices", self._prices.refresh, self._apply_prices,
                     lambda error: self._apply_prices(replace(self.pricing_snapshot, error=f"Price refresh failed: {error}")))

    def _apply_prices(self, snapshot: PricingSnapshot) -> None:
        self._refreshing = False
        self.pricing_snapshot = snapshot
        self._update_model_and_scan(self.config)
        if isinstance(self.screen, ModelModal):
            self.screen.update_catalog(snapshot)
        if snapshot.error:
            self.notify(snapshot.error, severity="warning", markup=False)

    def action_models(self) -> None:
        self.push_screen(ModelModal(self._prices, self.pricing_snapshot, self.config.selected_model), self._choose_model)

    def _choose_model(self, model_id: str | None) -> None:
        if model_id is None or model_id == self.config.selected_model:
            return
        config = replace(self.config, selected_model=model_id)
        try:
            self.config_store.save(config)
        except ConfigError as exc:
            self.notify(str(exc), severity="error", markup=False)
            return
        self._apply_settings(config)

    def action_settings(self) -> None:
        self.push_screen(SettingsModal(self.config, self.config_store, self._apply_settings), self._apply_settings)

    def _apply_settings(self, config: AppConfig | None) -> None:
        if config is None:
            return
        previous, self.config = self.config, config
        self.apply_appearance()
        if self.graph_server is not None and previous.graph_theme != config.graph_theme:
            self.graph_server.set_theme(config.graph_theme)
            self.notify("Graph theme saved. Reload the browser page.")
        self._update_model_and_scan(previous)

    def _update_model_and_scan(self, previous: AppConfig) -> None:
        old_model = self._model
        self._model = self._prices.resolve_model(self.pricing_snapshot, self.config.selected_model)
        encoding = encoding_for_model(self._model) if self._model else "cl100k_base"
        old_encoding = encoding_for_model(old_model) if old_model else "cl100k_base"
        if (previous.custom_ignore != self.config.custom_ignore or previous.respect_gitignore != self.config.respect_gitignore
                or encoding != old_encoding):
            self.action_rescan()
            return
        if old_model != self._model:
            self._invalidate_graph()
            self._rebuild_tree()
            self._ensure_graph()
        if previous.strip_empty_lines != self.config.strip_empty_lines:
            self._schedule_transform()
        else:
            self._update_dashboard()

    def action_help(self) -> None:
        self.push_screen(HelpModal(self.scan_result.warnings if self.scan_result else ()))

    def _invalidate_graph(self) -> None:
        self._graph_generation += 1
        self.graph_data = None

    def action_graph(self) -> None:
        if self.scan_result is None or self._model is None:
            self.notify("A scan and a priced model are required to build the graph.", severity="warning")
            return
        self._open_requested = True
        self._ensure_graph()

    def action_ascii_graph(self) -> None:
        if self.scan_result is None or self._model is None:
            self.notify("A scan and a priced model are required to build the graph.", severity="warning")
            return
        if self.graph_data is not None:
            self._show_ascii()
            return
        self._ascii_requested = True
        self._ensure_graph()

    def _show_ascii(self) -> None:
        self._ascii_requested = False
        graph = self.graph_data
        text = render_ascii_dependency_graph(graph) if graph is not None else "No files to build a dependency graph."
        self.push_screen(AsciiGraphModal(text))

    def _ensure_graph(self) -> None:
        if self._building_graph or not (self.graph_server or self._open_requested or self._ascii_requested):
            return
        scan, model = self.scan_result, self._model
        if scan is None or model is None:
            return
        if self.graph_data is not None:
            if self._ascii_requested:
                self._show_ascii()
            if self._open_requested:
                self._open_graph()
            return
        generation = self._graph_generation
        self._building_graph = True
        self._update_dashboard()
        self._worker("graph", lambda: build_dependency_graph(scan, model),
                     lambda graph: self._finish_graph(generation, graph, ""),
                     lambda error: self._finish_graph(generation, None, error))

    def _finish_graph(self, generation: int, graph: DependencyGraphData | None, error: str) -> None:
        self._building_graph = False
        self._update_dashboard()
        if generation != self._graph_generation:
            self._ensure_graph()
            return
        if graph is None:
            self._open_requested = False
            self._ascii_requested = False
            self.notify(f"Could not build the graph. {error}", severity="error", markup=False)
            return
        self.graph_data = graph
        self._refresh_graph_tokens()
        if self._ascii_requested:
            self._show_ascii()
        if self._open_requested:
            self._open_graph()

    def _graph_state(self) -> GraphState:
        if self._shutting_down.is_set() or self.graph_data is None or self._financial is None:
            raise GraphError("Data is not ready. Wait for the scan, or rescan (r).")
        return self._financial

    def _toggle_graph_file(self, path: str) -> GraphState:
        self._graph_state()
        if self.scan_result is None or path not in self.scan_result.files:
            raise GraphError("File is no longer in the project.")
        self._toggle(path)
        return self._graph_state()

    def _select_dependencies(self, path: str) -> GraphState:
        self._graph_state()
        if self.scan_result is None or path not in self.scan_result.files or self.graph_data is None:
            raise GraphError("File is no longer in the project.")
        targets = {e.target for e in self.graph_data.edges if e.source == path}
        targets.add(path)
        self._change_selection(targets, select=True)
        return self._graph_state()

    def _toggle_graph_folder(self, path: str) -> GraphState:
        self._graph_state()
        scan = self.scan_result
        if scan is None:
            raise GraphError("Folder is not in the project.")
        updated = toggle_folder_paths(path, scan.files, self.selected_paths)
        if path != "." and updated == frozenset(self.selected_paths) and not any(
            file_path.startswith(path + "/") for file_path in scan.files
        ):
            raise GraphError("Folder is not in the project.")
        self._set_selection(updated)
        return self._graph_state()

    def _folder_graph(self):
        graph = self.graph_data
        if graph is None:
            return None
        return build_folder_graph_from_files(
            [(node.path, node.tokens) for node in graph.nodes],
            self.root.name or ".",
        )

    def _bridge(self, callback: Callable[..., GraphState], *args: str) -> GraphState:
        if self._shutting_down.is_set():
            raise GraphError("The app is shutting down.")
        try:
            return self.call_from_thread(callback, *args)
        except (RuntimeError, CancelledError) as exc:
            raise GraphError("The terminal UI is unavailable.") from exc

    def _open_graph(self) -> None:
        self._open_requested = False
        if self.graph_data is None:
            return
        if self.graph_server is None:
            folder = self._folder_graph()
            self.graph_server = GraphServer(
                self.graph_data, lambda: self._bridge(self._graph_state),
                lambda path: self._bridge(self._toggle_graph_file, path),
                lambda path: self._bridge(self._select_dependencies, path),
                self.config.graph_theme,
                folder_graph=folder,
                toggle_folder=lambda path: self._bridge(self._toggle_graph_folder, path),
                appearance=appearance_dict(self.config),
            )
        try:
            url = self.graph_server.start()
        except GraphError as exc:
            self.graph_server = None
            self.notify(str(exc), severity="error", markup=False)
            return

        def browser_failed(reason: str) -> None:
            self.notify(f"Could not open the browser. Open {url} manually. {reason}",
                        severity="warning", timeout=15, markup=False)

        def opened(success: bool) -> None:
            if success:
                self.notify(f"Graph URL: {url}", markup=False)
            else:
                browser_failed("")

        self._worker("browser", lambda: webbrowser.open(url), opened, browser_failed)

    def _can_pack(self) -> bool:
        if self._packing:
            return False
        if self.scan_result is None:
            self.notify("The file list is not ready yet. Press r to rescan.", severity="warning")
        elif not self.selected_paths:
            self.notify("No files selected to copy.", severity="warning")
        elif self._model is None:
            self.notify("Choose a model with a known price (m).", severity="warning")
        else:
            return True
        return False

    def action_pack(self) -> None:
        self._begin_prompt("copy")

    def action_preview(self) -> None:
        self._begin_prompt("preview")

    def _begin_prompt(self, action: str) -> None:
        if not self._can_pack():
            return
        self._prompt_action = action
        self._prompt_generation += 1
        self._packing = True
        self._pending_inspection = None
        self._update_dashboard()
        if self.config.include_tree == "ask":
            self.push_screen(IncludeTreeModal(), self._after_tree)
        else:
            self._after_tree(self.config.include_tree == "always")

    def _after_tree(self, include_tree: bool | None) -> None:
        if include_tree is None:
            self._packing = False
            self._pending_inspection = None
            self._update_dashboard()
            return
        generation = self._prompt_generation
        scan, model, config = self.scan_result, self._model, self.config
        if scan is None or model is None or not self.selected_paths:
            self._packing = False
            self._update_dashboard()
            return
        selection = frozenset(self.selected_paths)
        skeleton = self.skeleton_mode
        detect = config.redact_secrets

        def inspect() -> PromptInspection:
            if self._shutting_down.is_set():
                raise PackingError("The app is shutting down.")
            return inspect_prompt(
                scan, selection, config, include_tree, model, skeleton=skeleton, detect_secrets=detect,
            )

        self._worker(
            "prompt",
            inspect,
            lambda inspection: self._inspected(generation, inspection),
            lambda error: self._prompt_failed(generation, error),
        )

    def _prompt_failed(self, generation: int, error: str) -> None:
        if generation != self._prompt_generation:
            return
        self._packing = False
        self._pending_inspection = None
        self._update_dashboard()
        self.notify(error, severity="error", markup=False)

    def _inspected(self, generation: int, inspection: PromptInspection) -> None:
        if generation != self._prompt_generation or self._shutting_down.is_set():
            return
        self._pending_inspection = inspection
        if self.config.redact_secrets and inspection.findings:
            self.push_screen(SecretConfirmationModal(inspection.findings), lambda decision: self._secret_decision(generation, decision))
            return
        self._finish_prompt(generation, "keep")

    def _secret_decision(self, generation: int, decision: str | None) -> None:
        if generation != self._prompt_generation:
            return
        if decision not in ("redact", "keep"):
            self._packing = False
            self._pending_inspection = None
            self._update_dashboard()
            return
        self._finish_prompt(generation, decision)

    def _finish_prompt(self, generation: int, decision: str) -> None:
        inspection = self._pending_inspection
        action = self._prompt_action
        if inspection is None or decision not in ("redact", "keep"):
            self._prompt_failed(generation, "Could not prepare the prompt.")
            return

        def finish() -> PreparedPrompt:
            if self._shutting_down.is_set():
                raise PackingError("The app is shutting down.")
            prepared = finalize_prompt(inspection, cast(Literal["redact", "keep"], decision))
            if action == "copy":
                copy_to_clipboard(prepared.text)
            return prepared

        self._worker(
            "prompt-final",
            finish,
            lambda prepared: self._prompt_ready(generation, action, prepared),
            lambda error: self._prompt_failed(generation, error),
        )

    def _prompt_ready(self, generation: int, action: str, prepared: PreparedPrompt) -> None:
        if generation != self._prompt_generation or self._shutting_down.is_set():
            return
        self._packing = False
        self._pending_inspection = None
        self._update_dashboard()
        if action == "preview":
            self.push_screen(PromptPreviewModal(prepared))
            return
        self.notify(
            f"Copied {_files_label(prepared.file_count)} ({prepared.token_count:,} tokens, "
            f"~{format_usd(prepared.estimated_cost_usd)}) to the clipboard!"
        )

    def _set_tree_query(self, query: str) -> None:
        if query == self._tree_query:
            return
        entering = not self._tree_query.strip() and bool(query.strip())
        leaving = bool(self._tree_query.strip()) and not query.strip()
        if entering:
            self._expanded_before_filter = {path for path, node in self._path_nodes.items() if node.is_expanded}
        restore: set[str] | None = None
        if leaving and self._expanded_before_filter is not None:
            restore = self._expanded_before_filter
            self._expanded_before_filter = None
        self._tree_query = query
        if self.scan_result is not None:
            self._rebuild_tree(restore, expand_all=bool(query.strip()) and restore is None)

    def action_filter_tree(self) -> None:
        box = self._home.query_one(_TreeFilter)
        box.display = True
        box.focus()

    def action_clear_filter(self) -> None:
        box = self._home.query_one(_TreeFilter)
        restore_tree = box.display or self.focused is box or bool(box.value or self._tree_query)
        box.display = False
        if box.value:
            box.value = ""
        elif self._tree_query:
            self._set_tree_query("")
        if restore_tree and self.screen is self._home and not self._shutting_down.is_set():
            self._home.query_one(_ProjectTree).focus()

    def action_git_select(self) -> None:
        self._start_git(False)

    def action_git_impact(self) -> None:
        self._start_git(True)

    def _start_git(self, impact: bool) -> None:
        if self.scan_result is None:
            self.notify("The file list is not ready yet. Press r to rescan.", severity="warning")
            return
        if self._git_loading:
            return
        self._git_loading = True
        root = self.root
        scan = self.scan_result
        graph = self.graph_data
        model = self._model
        scan_id = id(scan)

        def work() -> _GitJob:
            status = git_changed_files(root)
            if not impact:
                return _GitJob(False, status, status.paths, None, False, scan_id)
            if not status.available or not status.paths:
                return _GitJob(True, status, (), None, False, scan_id)
            built: DependencyGraphData | None = None
            failed = False
            if graph is not None:
                edges = tuple((edge.source, edge.target) for edge in graph.edges)
            elif model is not None:
                try:
                    built = build_dependency_graph(scan, model)
                    edges = tuple((edge.source, edge.target) for edge in built.edges)
                except GraphError:
                    built = None
                    edges = ()
                    failed = True
            else:
                edges = ()
                failed = True
            paths = expand_git_impact(status.paths, edges, scan.files)
            return _GitJob(True, status, paths, built, failed, scan_id)

        self._worker("git", work, self._apply_git_job, self._git_failed)

    def _git_failed(self, error: str) -> None:
        self._git_loading = False
        self.notify(f"Could not read Git. {error}", severity="error", markup=False)

    def _apply_git_job(self, job: _GitJob) -> None:
        self._git_loading = False
        scan = self.scan_result
        if scan is None or id(scan) != job.scan_id:
            return
        if job.graph is not None and self.graph_data is None and not self._building_graph:
            self.graph_data = job.graph
            self._refresh_graph_tokens()
        if not job.status.available or not job.status.paths:
            self.notify(job.status.detail or "No changed files in Git.", severity="warning", markup=False)
            return
        if job.impact:
            found = [path for path in job.paths if path in scan.files]
        else:
            found = [path for path in job.status.paths if path in scan.files]
        if not found:
            self.notify("Git changes are not in the tree (ignored, binary, or deleted).",
                        severity="warning", markup=False)
            return
        self._change_selection(found, select=True)
        if job.impact and job.graph_failed:
            self.notify(f"Selected {_files_label(len(found))} from Git. Dependencies could not be read.",
                        severity="warning", markup=False)
            return
        if job.impact:
            self.notify(f"Selected {_files_label(len(found))} (Git changes + related dependencies)")
            return
        self.notify(f"Selected {_files_label(len(found))} changed in Git")

    def action_skeleton(self) -> None:
        self.skeleton_mode = not self.skeleton_mode
        self._schedule_transform()
        self.notify("X-Ray skeleton on." if self.skeleton_mode else "X-Ray skeleton off.")

    def action_presets(self) -> None:
        if self.scan_result is None:
            self.notify("The file list is not ready yet. Press r to rescan.", severity="warning")
            return
        store = PresetStore(self.root)
        self.push_screen(
            PresetsModal(store, frozenset(self.selected_paths), frozenset(self.scan_result.files)),
            self._apply_preset,
        )

    def _apply_preset(self, result: PresetApply | None) -> None:
        if result is None or self.scan_result is None:
            return
        self._set_selection(result.paths)
        missing = f" Missing paths skipped: {result.missing}." if result.missing else ""
        self.notify(f"Preset \"{result.name}\": {_files_label(len(result.paths))}.{missing}")

    def _refresh_graph_tokens(self) -> None:
        graph = self.graph_data
        scan = self.scan_result
        if graph is None or scan is None:
            return
        nodes = []
        for node in graph.nodes:
            record = scan.files.get(node.path)
            if record is None:
                continue
            nodes.append(GraphNode(node.path, self._file_tokens(node.path, record)))
        edges = tuple(edge for edge in graph.edges if edge.source in scan.files and edge.target in scan.files)
        self.graph_data = DependencyGraphData(tuple(nodes), edges)
        if self.graph_server is not None:
            self.graph_server.replace_graph(self.graph_data, self._folder_graph())

    def _schedule_transform(self) -> None:
        """Re-tokenize visible compression without blocking the terminal thread."""
        self._transform_generation += 1
        wants_transform = self.scan_result is not None and (self.skeleton_mode or self.config.strip_empty_lines)
        if not wants_transform:
            self._transformed_base = None
            self._transforming = False
            if self._active_transform is None and self.scan_result is not None:
                self._rebuild_tree()
                self._refresh_graph_tokens()
            self._update_dashboard()
            return
        if self._active_transform is not None:
            self._transforming = True
            self._update_dashboard()
            return
        self._launch_transform()

    def _launch_transform(self) -> None:
        scan = self.scan_result
        if scan is None or not (self.skeleton_mode or self.config.strip_empty_lines):
            self._transforming = False
            self._active_transform = None
            self._transformed_base = None
            self._update_dashboard()
            return
        generation = self._transform_generation
        skeleton = self.skeleton_mode
        strip = self.config.strip_empty_lines
        self._active_transform = generation
        self._transforming = True
        self._update_dashboard()

        def work() -> dict[str, int]:
            counts: dict[str, int] = {}
            for path, record in scan.files.items():
                try:
                    source = read_scanned_source(scan.root, record)
                    rendered = render_source(path, source, skeleton=skeleton, strip_empty=strip)
                    counts[path] = count_ordinary_tokens(rendered, scan.encoding_name)
                except (ScanError, OSError, ValueError, RecursionError, MemoryError):
                    counts[path] = record.base_tokens
            return counts

        def finish_locked() -> bool:
            """Return True when this worker still owns the transform slot."""
            if generation != self._active_transform:
                return False
            self._active_transform = None
            self._transforming = False
            return True

        def done(counts: dict[str, int]) -> None:
            if not finish_locked():
                return
            if generation != self._transform_generation:
                if self.skeleton_mode or self.config.strip_empty_lines:
                    self._launch_transform()
                else:
                    self._transformed_base = None
                    if self.scan_result is not None:
                        self._rebuild_tree()
                        self._refresh_graph_tokens()
                    self._update_dashboard()
                return
            self._transformed_base = counts
            self._rebuild_tree()
            self._refresh_graph_tokens()
            self._update_dashboard()

        def failed(error: str) -> None:
            if not finish_locked():
                return
            self.notify(f"Could not recount tokens. {error}", severity="error", markup=False)
            if generation != self._transform_generation and (self.skeleton_mode or self.config.strip_empty_lines):
                self._launch_transform()
            else:
                self._update_dashboard()

        self._worker("tokens", work, done, failed)

    def _shutdown_services(self) -> None:
        self._shutting_down.set()
        if self.graph_server is not None:
            self.graph_server.stop()
            self.graph_server = None

    async def action_quit(self) -> None:
        # Stop the HTTP server off the UI thread so a handler blocked in call_from_thread can finish.
        self._shutting_down.set()
        server = self.graph_server
        self.graph_server = None
        if server is not None:
            await asyncio.to_thread(server.stop)
        self.exit()

    def on_unmount(self) -> None:
        self._shutdown_services()

