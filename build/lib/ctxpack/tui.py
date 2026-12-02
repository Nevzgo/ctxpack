"""Russian-language terminal UI. The Textual thread owns the entire selection."""

from __future__ import annotations

import logging
import math
import threading
import webbrowser
from collections import defaultdict
from collections.abc import Callable, Collection
from concurrent.futures import CancelledError
from dataclasses import replace
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Literal, TypeVar, cast

from rich.text import Text
from textual import events, on
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen, Screen
from textual.widgets import (
    Button, Checkbox, Footer, Header, Input, Link, OptionList, ProgressBar, Select, Static, Tree,
)
from textual.widgets.option_list import Option
from textual.widgets.tree import TreeNode

from .config import AppConfig, ConfigError, ConfigStore
from .graph import DependencyGraphData, GraphError, GraphServer, GraphState, build_dependency_graph
from .packer import PackResult, PackingError, build_prompt, copy_to_clipboard
from .pricing import ModelInfo, PricingService, PricingSnapshot, estimate_cost_usd
from .scanner import ProjectScanner, ScanResult, encoding_for_model, estimate_file_tokens, estimate_selected_tokens


# Replace OWNER and the two address constants when publishing the project.
GITHUB_URL = "https://github.com/OWNER/CtxPack"
USDT_TRC20_ADDRESS = "Адрес USDT TRC20 не указан"
TON_ADDRESS = "Адрес TON не указан"
_ONBOARDING = "Первый запуск: Space — выбрать файл/папку | g — граф зависимостей | s — настройки | ? — справка"
_LOG = logging.getLogger(__name__)
_T = TypeVar("_T")


def cost_color(cost: float, threshold: float) -> Literal["green", "yellow", "red"]:
    if cost < threshold * 0.5:
        return "green"
    return "red" if cost > threshold else "yellow"


def _safe_name(name: str) -> str:
    return name.replace("\r", r"\r").replace("\n", r"\n").replace("\t", r"\t")


class SettingsModal(ModalScreen[AppConfig | None]):
    BINDINGS = [Binding("escape", "dismiss", "Закрыть")]

    def __init__(self, config: AppConfig, store: ConfigStore, on_reset: Callable[[AppConfig], None]) -> None:
        super().__init__()
        self._config = config
        self._store = store
        self._on_reset = on_reset

    def compose(self) -> ComposeResult:
        with VerticalScroll(classes="dialog"):
            yield Static("Настройки", classes="heading")
            yield Static("Дерево выбранных файлов")
            yield Select([("Спрашивать", "ask"), ("Всегда добавлять", "always"), ("Не добавлять", "never")],
                         value=self._config.include_tree, allow_blank=False, id="include-tree")
            yield Static("Формат промпта")
            yield Select([("XML", "xml"), ("Markdown", "markdown")], allow_blank=False,
                         value=self._config.output_format, id="output-format")
            yield Checkbox("Учитывать .gitignore", value=self._config.respect_gitignore, id="gitignore")
            yield Static("Исключения через запятую")
            yield Input(value=self._config.custom_ignore, id="ignore-patterns")
            yield Static("Порог стоимости, USD")
            yield Input(value=str(self._config.price_warning_usd), id="threshold")
            yield Static("", id="settings-error", classes="error", markup=False)
            with Horizontal(classes="buttons"):
                yield Button("Сохранить", variant="primary", id="save-settings")
                yield Button("Сбросить по умолчанию", id="reset-settings")

    @on(Button.Pressed, "#save-settings")
    def save_settings(self) -> None:
        error = self.query_one("#settings-error", Static)
        try:
            threshold = float(self.query_one("#threshold", Input).value.strip().replace(",", "."))
            if not math.isfinite(threshold) or threshold <= 0:
                raise ValueError
        except (ValueError, OverflowError):
            error.update("Порог стоимости должен быть положительным числом.")
            self.query_one("#threshold", Input).focus()
            return
        config = replace(
            self._config, include_tree=cast(Literal["ask", "always", "never"], self.query_one("#include-tree", Select).value),
            output_format=cast(Literal["xml", "markdown"], self.query_one("#output-format", Select).value),
            respect_gitignore=self.query_one("#gitignore", Checkbox).value,
            custom_ignore=self.query_one("#ignore-patterns", Input).value, price_warning_usd=threshold,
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
        self.query_one("#include-tree", Select).value = defaults.include_tree
        self.query_one("#output-format", Select).value = defaults.output_format
        self.query_one("#gitignore", Checkbox).value = defaults.respect_gitignore
        self.query_one("#ignore-patterns", Input).value = defaults.custom_ignore
        self.query_one("#threshold", Input).value = str(defaults.price_warning_usd)
        self.query_one("#settings-error", Static).update("")
        self._on_reset(defaults)
        self.notify("Настройки по умолчанию сохранены.")


class HelpModal(ModalScreen[None]):
    BINDINGS = [Binding("escape", "dismiss", "Закрыть")]

    def __init__(self, warnings: tuple[str, ...] = ()) -> None:
        super().__init__()
        self._warnings = warnings

    def compose(self) -> ComposeResult:
        with VerticalScroll(classes="dialog"):
            yield Static("Справка", classes="heading")
            yield Static("1. Отметьте файлы пробелом или через граф g\n"
                         "2. Проверьте бюджет в $\n"
                         "3. Нажмите Enter для копирования в буфер")
            yield Static("Клавиши", classes="subheading")
            yield Static("Space  Выбрать файл или папку\n← →    Свернуть или раскрыть папку\n"
                         "g      Граф зависимостей\nm      Выбор модели\ns      Настройки\n"
                         "u      Обновить цены OpenRouter\nr      Пересканировать проект\n"
                         "Enter  Собрать и скопировать промпт\n?      Справка\nq      Выход\nEsc    Закрыть окно")
            yield Static("Токены и стоимость", classes="subheading")
            yield Static("Оценка учитывает содержимое выбранных файлов. Дерево и оформление добавляют "
                         "токены. Для сторонних моделей применяется приближённая калибровка. "
                         "Учитывается только цена входных токенов.")
            if self._warnings:
                yield Static("Предупреждения сканирования", classes="subheading")
                yield Static("\n".join(self._warnings), markup=False)
            yield Static("Проект и поддержка", classes="subheading")
            yield Link(GITHUB_URL, url=GITHUB_URL)
            if "/OWNER/" in GITHUB_URL:
                yield Static("В адресе GitHub замените OWNER на владельца проекта.", classes="muted")
            yield Static(f"USDT TRC20 · {USDT_TRC20_ADDRESS}\nTON · {TON_ADDRESS}", markup=False)
            yield Button("Закрыть", id="close-help")

    @on(Button.Pressed, "#close-help")
    def close_help(self) -> None:
        self.dismiss(None)


class _ModelFilter(Input):
    BINDINGS = [Binding("down", "focus_models", show=False)]

    def action_focus_models(self) -> None:
        self.screen.query_one(OptionList).focus()


class ModelModal(ModalScreen[str | None]):
    BINDINGS = [Binding("escape", "dismiss", "Закрыть")]

    def __init__(self, service: PricingService, snapshot: PricingSnapshot, selected_model_id: str) -> None:
        super().__init__()
        self._service = service
        self._snapshot = snapshot
        self._selected = selected_model_id

    def compose(self) -> ComposeResult:
        with Vertical(classes="dialog", id="model-dialog"):
            yield Static("Модель", classes="heading")
            yield _ModelFilter(placeholder="Фильтр по названию или идентификатору", id="model-filter")
            yield Static("", id="model-message", markup=False)
            yield OptionList(id="models", markup=False)
            yield Button("Отмена", id="cancel-model")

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
            flag = " · резервная оценка" if model.is_fallback else ""
            menu.add_option(Option(Text(f"{model.name} · {model.provider}\n{model.id}\n"
                                        f"${rate} / 1 млн вх. · {model.context_length:,} токенов{flag}"),
                                   id=model.id))
        if models:
            menu.highlighted = next((i for i, m in enumerate(models) if m.id == self._selected), 0)
        message = "" if models else "Модели не найдены."
        if self._service.resolve_model(self._snapshot, self._selected) is None:
            message = f"Нет цены для {self._selected}. Выберите другую модель. {message}"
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
    BINDINGS = [Binding("escape", "dismiss", "Отмена")]

    def compose(self) -> ComposeResult:
        with Vertical(classes="dialog"):
            yield Static("Добавить дерево выбранных файлов в начало промпта?", classes="heading")
            with Horizontal(classes="buttons"):
                yield Button("Да", id="tree-yes", variant="primary")
                yield Button("Нет", id="tree-no")

    @on(Button.Pressed)
    def choose_tree(self, event: Button.Pressed) -> None:
        self.dismiss(event.button.id == "tree-yes")


class _ProjectTree(Tree[str]):
    BINDINGS = [
        Binding("left", "collapse_or_parent", show=False),
        Binding("right", "expand_or_child", show=False),
    ]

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


class _ProjectScreen(Screen[None]):
    # Only the project screen owns these bindings. Modal inputs route their own keys.
    BINDINGS = [
        Binding("space", "app.toggle_current", "Выбор", key_display="Space", priority=True),
        Binding("g", "app.graph", "Граф"),
        Binding("m", "app.models", "Модель"),
        Binding("s", "app.settings", "Настройки"),
        Binding("u", "app.refresh_prices", "Цены"),
        Binding("enter", "app.pack", "Копия", key_display="Enter", priority=True),
        Binding("question_mark", "app.help", "Справка", key_display="?"),
        Binding("q", "app.quit", "Выход"),
        Binding("r", "app.rescan", "Пересканировать", show=False),
    ]

    def on_resize(self, event: events.Resize) -> None:
        self.set_class(event.size.width < 68, "narrow")


class CtxPackApp(App[None]):
    TITLE = "CtxPack"
    ENABLE_COMMAND_PALETTE = False
    CSS = """
    Screen { background: #15161d; color: #e1dfeb; }
    Header { background: #2b2738; color: #ede8fa; }
    Footer { background: #292734; }
    #onboarding { height: auto; padding: 0 1; background: #3b3150; color: #eee1ff; }
    #panels { height: 1fr; }
    #project, #budget { border: round #524b63; border-title-color: #d5baff; }
    #project { width: 65%; }
    #budget { width: 35%; padding: 0 1; }
    #files { height: 1fr; background: #191920; }
    #scan-status { height: auto; max-height: 4; color: #b7b2c6; padding: 0 1; }
    #budget Static { height: auto; }
    .subheading { margin-top: 1; text-style: bold; color: #ccc4de; }
    .heading { text-style: bold; color: #e0caff; margin-bottom: 1; height: auto; }
    .muted, #pricing-status, #estimate-note { color: #b9b4c8; }
    #cost { text-style: bold; }
    .green { color: #8bdfad; } .yellow { color: #f0cc77; } .red, .error { color: #ff958e; }
    #context-bar { width: 100%; } #context-bar Bar { width: 1fr; }
    #context-bar Bar > .bar--bar { color: #a28ace; }
    #context-bar.overflow Bar > .bar--bar { color: #ff958e; }
    .narrow #panels { layout: vertical; }
    .narrow #project, .narrow #budget { width: 100%; height: 1fr; }
    ModalScreen { align: center middle; background: #090911 75%; }
    .dialog { width: 72; max-width: 96%; height: auto; max-height: 94%;
              border: round #9280aa; background: #24232d; padding: 1 2; }
    .dialog Select, .dialog Input, .dialog Checkbox { margin-bottom: 1; }
    .buttons { height: auto; } .buttons Button { min-width: 5; width: auto; margin-right: 1; }
    #model-dialog { height: 85%; } #models { height: 1fr; }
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
        self._closing = threading.Event()
        self._scanning = self._refreshing = self._building_graph = self._packing = False
        self._open_requested = False
        self._scan_generation = self._graph_generation = 0
        self._scan_error = ""
        self._nodes: dict[str, TreeNode[str]] = {}
        self._descendants: dict[str, list[str]] = {}
        self._totals: dict[str, int] = {}
        self._financial: GraphState | None = None
        self._home = _ProjectScreen()

    def get_default_screen(self) -> Screen[None]:
        return self._home

    def compose(self) -> ComposeResult:
        yield Header()
        yield Static(_ONBOARDING, id="onboarding", markup=False)
        with Horizontal(id="panels"):
            with Vertical(id="project"):
                yield _ProjectTree(Text(self.root.name or "."), "", id="files")
                yield Static("", id="scan-status", markup=False)
            with VerticalScroll(id="budget"):
                yield Static("Модель", classes="subheading")
                yield Static("", id="current-model", markup=False)
                yield Static("Выборка", classes="subheading")
                yield Static("", id="selection", markup=False)
                yield Static("Стоимость ввода", classes="subheading")
                yield Static("", id="cost", markup=False)
                yield Static("Контекст", classes="subheading")
                yield Static("", id="context", markup=False)
                yield ProgressBar(total=100, show_eta=False, show_percentage=False, id="context-bar")
                yield Static("Цены", classes="subheading")
                yield Static("", id="pricing-status", markup=False)
                yield Static("Оценка по содержимому файлов. Дерево и оформление добавляют токены.",
                             id="estimate-note", classes="subheading")
        yield Footer(show_command_palette=False, compact=True)

    def on_mount(self) -> None:
        self.theme = "textual-dark"
        self.sub_title = _safe_name(self.root.name or str(self.root))
        self._home.query_one("#project").border_title = "Файлы проекта"
        self._home.query_one("#budget").border_title = "Бюджет"
        self._home.query_one("#onboarding").display = self.show_onboarding
        tree = self._home.query_one(_ProjectTree)
        tree.auto_expand = False
        tree.root.expand()
        tree.focus()
        if self._startup_warning:
            self.notify(self._startup_warning, severity="warning", timeout=12, markup=False)
        if self.pricing_snapshot.error:
            self.notify(self.pricing_snapshot.error, severity="warning", markup=False)
        self.action_rescan()
        if self._prices.is_stale(self.pricing_snapshot):
            self.action_refresh_prices()

    async def on_event(self, event: events.Event) -> None:
        await super().on_event(event)
        if self.show_onboarding and isinstance(event, (events.Key, events.MouseUp)) and self.is_mounted:
            self.show_onboarding = False
            self.call_after_refresh(self._hide_onboarding)

    def _hide_onboarding(self) -> None:
        if not self._closing.is_set():
            self._home.query_one("#onboarding").display = False

    def _worker(self, name: str, work: Callable[[], _T], done: Callable[[_T], None],
                failed: Callable[[str], None]) -> None:
        def deliver(callback: Callable[[_T], None], value: _T) -> None:
            if not self._closing.is_set():
                callback(value)

        def publish(callback: Callable[[_T], None], value: _T) -> None:
            if self._closing.is_set():
                return
            try:
                self.call_from_thread(deliver, callback, value)
            except (RuntimeError, CancelledError) as exc:
                if not self._closing.is_set():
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
            failed(f"Не удалось запустить фоновую задачу: {exc}")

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
            self.notify(f"Не удалось просканировать проект. {error}", severity="error", markup=False)
        else:
            self.selected_paths.intersection_update(result.files)
            self._rebuild_tree()
            if result.warnings:
                self.notify(f"Предупреждений: {len(result.warnings)}. Подробнее в справке (?).",
                            severity="warning")
        self._update_dashboard()
        self._ensure_graph()

    def _rebuild_tree(self) -> None:
        scan = self.scan_result
        if scan is None:
            return
        tree = self._home.query_one(_ProjectTree)
        cursor = tree.cursor_node.data if tree.cursor_node is not None else ""
        expanded = {p for p, n in self._nodes.items() if n.is_expanded}
        descendants: dict[str, list[str]] = defaultdict(list)
        descendants[""] = []
        totals: dict[str, int] = defaultdict(int)
        for path, record in scan.files.items():
            count = estimate_file_tokens(record, self._model) if self._model else record.base_tokens
            totals[path] = count
            for ancestor in PurePosixPath(path).parents:
                directory = "" if ancestor == PurePosixPath(".") else ancestor.as_posix()
                descendants[directory].append(path)
                totals[directory] += count
        self._descendants, self._totals = dict(descendants), dict(totals)
        tree.clear()
        self._nodes = {"": tree.root}
        tree.root.set_label(self._label(""))
        for path in sorted(p for p in descendants if p):
            parent = path.rpartition("/")[0]
            self._nodes[path] = self._nodes[parent].add(self._label(path), path, expand=path in expanded)
        for path in scan.files:
            parent = path.rpartition("/")[0]
            self._nodes[path] = self._nodes[parent].add_leaf(self._label(path), path)
        tree.disabled = False
        if cursor in self._nodes:
            tree.call_after_refresh(tree.move_cursor, self._nodes[cursor])
        if self.screen is self._home and self.focused is None:
            tree.focus()

    def _label(self, path: str) -> Text:
        if path in self._descendants:
            children = self._descendants[path]
            count = sum(p in self.selected_paths for p in children)
            mark = " " if count == 0 else ("x" if count == len(children) else "-")
        else:
            mark = "x" if path in self.selected_paths else " "
        name = _safe_name(PurePosixPath(path).name if path else self.root.name or ".")
        unit = "токенов" if self._model else "базовых токенов"
        return Text.assemble((f"[{mark}] ", "#c8a7fa" if mark != " " else "#aaa5b7"),
                             name, (f"  {self._totals.get(path, 0):,} {unit}", "#aaa5b7"))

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
            self._nodes[path].set_label(self._label(path))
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
        model_text = f"{model.name}\n{model.id}" if model else f"{self.config.selected_model}\nНет тарифа · m — выбор модели"
        if model and model.is_fallback:
            model_text += "\nРезервная оценка цены"
        home.query_one("#current-model", Static).update(model_text)
        cost_widget = home.query_one("#cost", Static)
        context_widget = home.query_one("#context", Static)
        bar = home.query_one("#context-bar", ProgressBar)
        self._financial = None
        percent = 0.0
        if scan is not None and model is not None:
            tokens = estimate_selected_tokens(scan, self.selected_paths, model)
            cost = estimate_cost_usd(tokens, model)
            self._financial = GraphState(frozenset(self.selected_paths), tokens, cost, model.id, model.context_length)
            percent = tokens / model.context_length * 100
            home.query_one("#selection", Static).update(f"Файлов: {len(self.selected_paths)}\n≈ {tokens:,} токенов")
            cost_widget.update(f"${cost:.4f}")
            cost_widget.set_classes(cost_color(cost, self.config.price_warning_usd))
            overflow = " · превышен!" if percent > 100 else ""
            context_widget.update(f"{percent:.1f}% / {model.context_length:,}{overflow}")
        else:
            home.query_one("#selection", Static).update("Идёт сканирование…" if scan is None and not self._scan_error
                                                      else f"Файлов: {len(self.selected_paths)}")
            cost_widget.update("—")
            cost_widget.set_classes("")
            context_widget.update(f"— / {model.context_length:,}" if model else "—")
        context_widget.set_class(percent > 100, "red")
        bar.set_class(percent > 100, "overflow")
        bar.update(progress=min(percent, 100))
        status = {"live": "OpenRouter", "cache": "Кэш OpenRouter", "fallback": "Резервные данные"}[self.pricing_snapshot.source]
        if self.pricing_snapshot.updated_at is not None:
            status += datetime.fromtimestamp(self.pricing_snapshot.updated_at).strftime(" · %d.%m.%Y %H:%M")
        if self._refreshing:
            status += "\nОбновление цен…"
        elif self.pricing_snapshot.error:
            status += "\n" + self.pricing_snapshot.error
        home.query_one("#pricing-status", Static).update(status)
        if self._scan_error:
            scan_status = f"{self._scan_error} · r — повторить"
        elif scan is None:
            scan_status = "Сканирование проекта…"
        else:
            scan_status = f"Доступно файлов: {len(scan.files)}"
            if scan.warnings:
                scan_status += f" · Предупреждений: {len(scan.warnings)} (?)"
        if self._building_graph:
            scan_status += " · Построение графа…"
        if self._packing:
            scan_status += " · Подготовка промпта…"
        home.query_one("#scan-status", Static).update(scan_status)

    def action_refresh_prices(self) -> None:
        if self._refreshing or self._closing.is_set():
            return
        self._refreshing = True
        self._update_dashboard()
        self._worker("prices", self._prices.refresh, self._apply_prices,
                     lambda error: self._apply_prices(replace(self.pricing_snapshot, error=f"Ошибка обновления цен: {error}")))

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
        if config is not None:
            previous, self.config = self.config, config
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
        self._update_dashboard()

    def action_help(self) -> None:
        self.push_screen(HelpModal(self.scan_result.warnings if self.scan_result else ()))

    def _invalidate_graph(self) -> None:
        self._graph_generation += 1
        self.graph_data = None

    def action_graph(self) -> None:
        if self.scan_result is None or self._model is None:
            self.notify("Для построения графа нужны результат сканирования и модель с тарифом.", severity="warning")
            return
        self._open_requested = True
        self._ensure_graph()

    def _ensure_graph(self) -> None:
        if self._building_graph or not (self.graph_server or self._open_requested):
            return
        scan, model = self.scan_result, self._model
        if scan is None or model is None:
            return
        if self.graph_data is not None:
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
            self.notify(f"Не удалось построить граф. {error}", severity="error", markup=False)
            return
        self.graph_data = graph
        if self.graph_server is not None:
            self.graph_server.replace_graph(graph)
        if self._open_requested:
            self._open_graph()

    def _graph_state(self) -> GraphState:
        if self._closing.is_set() or self.graph_data is None or self._financial is None:
            raise GraphError("Данные недоступны. Дождитесь сканирования или обновите проект (r).")
        return self._financial

    def _toggle_graph_file(self, path: str) -> GraphState:
        self._graph_state()
        if self.scan_result is None or path not in self.scan_result.files:
            raise GraphError("Файл больше не входит в проект.")
        self._toggle(path)
        return self._graph_state()

    def _select_dependencies(self, path: str) -> GraphState:
        self._graph_state()
        if self.scan_result is None or path not in self.scan_result.files or self.graph_data is None:
            raise GraphError("Файл больше не входит в проект.")
        targets = {e.target for e in self.graph_data.edges if e.source == path}
        targets.add(path)
        self._change_selection(targets, select=True)
        return self._graph_state()

    def _bridge(self, callback: Callable[..., GraphState], *args: str) -> GraphState:
        if self._closing.is_set():
            raise GraphError("Приложение завершает работу.")
        try:
            return self.call_from_thread(callback, *args)
        except (RuntimeError, CancelledError) as exc:
            raise GraphError("Терминальный интерфейс недоступен.") from exc

    def _open_graph(self) -> None:
        self._open_requested = False
        if self.graph_data is None:
            return
        if self.graph_server is None:
            self.graph_server = GraphServer(
                self.graph_data, lambda: self._bridge(self._graph_state),
                lambda path: self._bridge(self._toggle_graph_file, path),
                lambda path: self._bridge(self._select_dependencies, path),
            )
        try:
            url = self.graph_server.start()
        except GraphError as exc:
            self.graph_server = None
            self.notify(str(exc), severity="error", markup=False)
            return

        def browser_failed(reason: str) -> None:
            self.notify(f"Не удалось открыть браузер. Откройте {url} вручную. {reason}",
                        severity="warning", timeout=15, markup=False)

        def opened(success: bool) -> None:
            if success:
                self.notify(f"Адрес графа: {url}", markup=False)
            else:
                browser_failed("")

        self._worker("browser", lambda: webbrowser.open(url), opened, browser_failed)

    def _can_pack(self) -> bool:
        if self._packing:
            return False
        if self.scan_result is None:
            self.notify("Список файлов ещё не готов. Для повторного сканирования нажмите r.", severity="warning")
        elif not self.selected_paths:
            self.notify("Не выбраны файлы для копирования.", severity="warning")
        elif self._model is None:
            self.notify("Выберите модель с доступным тарифом (m).", severity="warning")
        else:
            return True
        return False

    def action_pack(self) -> None:
        if self._can_pack():
            if self.config.include_tree == "ask":
                self.push_screen(IncludeTreeModal(), self._pack)
            else:
                self._pack(self.config.include_tree == "always")

    def _pack(self, include_tree: bool | None) -> None:
        if include_tree is None or not self._can_pack():
            return
        scan, model, config = self.scan_result, self._model, self.config
        if scan is None or model is None:
            return
        selection = frozenset(self.selected_paths)
        self._packing = True
        self._update_dashboard()

        def pack() -> PackResult:
            result = build_prompt(scan, selection, config, include_tree, model)
            if self._closing.is_set():
                raise PackingError("Приложение завершает работу.")
            copy_to_clipboard(result.text)
            return result

        self._worker("clipboard", pack, self._copied, self._pack_failed)

    def _copied(self, result: PackResult) -> None:
        self._packing = False
        self._update_dashboard()
        self.notify(f"Скопировано {result.file_count} файлов ({result.estimated_tokens} токенов, "
                    f"~${result.estimated_cost_usd:.4f}) в буфер обмена!")

    def _pack_failed(self, error: str) -> None:
        self._packing = False
        self._update_dashboard()
        self.notify(error, severity="error", markup=False)

    def _shutdown_services(self) -> None:
        self._closing.set()
        if self.graph_server is not None:
            self.graph_server.stop()
            self.graph_server = None

    async def action_quit(self) -> None:
        self._shutdown_services()
        self.exit()

    def on_unmount(self) -> None:
        self._shutdown_services()

