"""Local import analysis and a loopback-only, callback-driven dependency viewer."""

from __future__ import annotations

import ast
import json
import logging
import posixpath
import re
import threading
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path, PurePosixPath
from socketserver import ThreadingMixIn
from typing import Literal
from urllib.parse import parse_qs, urlsplit

from .config import (
    DEFAULT_CONFIG, ConfigError, appearance_dict, normalize_hex_color, parse_border_style, parse_transition_ms,
    parse_tree_width, parse_ui_language,
)
from .pricing import ModelInfo
from .scanner import FileRecord, ScanError, ScanResult, encoding_for_model, estimate_file_tokens, read_scanned_source


@dataclass(frozen=True)
class GraphNode:
    path: str
    tokens: int


@dataclass(frozen=True)
class GraphEdge:
    source: str
    target: str


@dataclass(frozen=True)
class DependencyGraphData:
    nodes: tuple[GraphNode, ...]
    edges: tuple[GraphEdge, ...]


NodeKind = Literal["directory", "file"]
SelectionState = Literal["none", "partial", "all", "neutral"]


@dataclass(frozen=True)
class FolderNode:
    node_id: str
    kind: NodeKind
    path: str
    label: str
    tokens: int


@dataclass(frozen=True)
class FolderEdge:
    source: str
    target: str
    edge_type: str = "contains"


@dataclass(frozen=True)
class FolderGraphData:
    nodes: tuple[FolderNode, ...]
    edges: tuple[FolderEdge, ...]


@dataclass(frozen=True)
class GraphState:
    selected_paths: frozenset[str]
    selected_tokens: int
    estimated_cost_usd: float
    model_id: str
    context_length: int


class GraphError(Exception):
    """Graph construction, synchronization, or server startup failed."""


_LOG = logging.getLogger(__name__)
_JS_EXTENSIONS = (".js", ".jsx", ".ts", ".tsx")
# Skip comments and quoted prose. Parse literal specifiers in ordinary ES imports
# and CommonJS require calls. Computed module names cannot be resolved statically.
_JS_IMPORTS = re.compile(
    r"""//[^\r\n]*|/\*[\s\S]*?\*/|`(?:\\[\s\S]|[^`\\])*`"""
    r"""|\b(?:import\s*(?:[\w$*,{}\s]+?\bfrom\s*)?|require\s*\(\s*)"""
    r"""(?P<quote>['"])(?P<path>\.{1,2}/[^'"\r\n]+)(?P=quote)"""
    r"""|"(?:\\[\s\S]|[^"\\])*"|'(?:\\[\s\S]|[^'\\])*'"""
)


@lru_cache(maxsize=4096)
def _import_candidates(root: Path, record: FileRecord, change_time: int) -> tuple[tuple[str, ...], ...]:
    """Cache candidate names, not resolved edges; ignore changes can alter resolution."""
    source = read_scanned_source(root, record)
    path = PurePosixPath(record.relative_path)
    groups: list[tuple[str, ...]] = []
    if path.suffix.lower() in _JS_EXTENSIONS:
        for match in _JS_IMPORTS.finditer(source):
            specifier = match["path"]
            if specifier is None:
                continue
            local = posixpath.normpath(posixpath.join(str(path.parent), specifier))
            if local == ".." or local.startswith("../") or local.startswith("/"):
                continue
            base, ext = posixpath.splitext(local)
            candidates = [local]
            if not ext or ext in _JS_EXTENSIONS:
                candidates.extend((base if ext else local) + suffix for suffix in _JS_EXTENSIONS)
            candidates.extend(posixpath.join(local, "index" + suffix) for suffix in _JS_EXTENSIONS)
            groups.append(tuple(candidates))
        return tuple(groups)

    def module_files(parts: tuple[str, ...], absolute: bool) -> tuple[str, ...]:
        stem = "/".join(parts)
        prefixes = ("", "src/") if absolute else ("",)
        return tuple(prefix + stem + suffix for prefix in prefixes for suffix in ("/__init__.py", ".py"))

    try:
        tree = ast.parse(source.removeprefix("\ufeff"), filename=record.relative_path)
    except (SyntaxError, ValueError, RecursionError) as exc:
        _LOG.warning("Could not parse imports in %s: %s", record.relative_path, exc)
        return ()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            groups.extend(module_files(tuple(alias.name.split(".")), True) for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            package = path.parent.parts
            if node.level > len(package):
                continue
            parent = package[:len(package) + 1 - node.level] if node.level else ()
            base = parent + (tuple(node.module.split(".")) if node.module else ())
            for alias in node.names:
                child = module_files(base + (alias.name,), not node.level) if alias.name != "*" else ()
                groups.append(child + module_files(base, not node.level))
    return tuple(groups)


def build_dependency_graph(scan: ScanResult, model: ModelInfo) -> DependencyGraphData:
    if scan.encoding_name != encoding_for_model(model):
        raise GraphError("The scan encoding does not match the graph model.")
    nodes: list[GraphNode] = []
    edges: set[tuple[str, str]] = set()
    for path, record in sorted(scan.files.items()):
        nodes.append(GraphNode(path, estimate_file_tokens(record, model)))
        if PurePosixPath(path).suffix.lower() not in (".py", *_JS_EXTENSIONS):
            continue
        try:
            info = record.absolute_path.lstat()
            if (info.st_size, info.st_mtime_ns) != (record.size_bytes, record.mtime_ns):
                raise ScanError("File changed after the scan. Refresh the file list.")
            groups = _import_candidates(scan.root, record, info.st_ctime_ns)
        except (OSError, ScanError, RecursionError, MemoryError) as exc:
            # One unreadable or raced file must not discard the rest of the graph.
            _LOG.warning("Skipped dependencies for %s: %s", path, exc)
            continue
        for group in groups:
            target = next((candidate for candidate in group if candidate in scan.files), None)
            if target is not None and target != path:
                edges.add((path, target))
    return DependencyGraphData(tuple(nodes), tuple(GraphEdge(*pair) for pair in sorted(edges)))


def directory_node_id(path: str) -> str:
    return "dir:." if path in ("", ".") else f"dir:{path}"


def file_node_id(path: str) -> str:
    return f"file:{path}"


def descendant_files(directory: str, file_paths: Collection[str]) -> tuple[str, ...]:
    """Included files inside ``directory``. ``.`` and ``\"\"`` mean the project root."""
    if directory in ("", "."):
        return tuple(sorted(file_paths))
    prefix = directory.rstrip("/") + "/"
    return tuple(sorted(path for path in file_paths if path.startswith(prefix)))


def folder_selection_state(directory: str, file_paths: Collection[str], selected: Collection[str]) -> SelectionState:
    files = descendant_files(directory, file_paths)
    if not files:
        return "neutral"
    chosen = sum(path in selected for path in files)
    if chosen == 0:
        return "none"
    if chosen == len(files):
        return "all"
    return "partial"


def toggle_folder_paths(directory: str, file_paths: Collection[str], selected: Collection[str]) -> frozenset[str]:
    """Select every descendant when any is missing; otherwise clear those descendants."""
    files = set(descendant_files(directory, file_paths))
    current = set(selected)
    if not files:
        return frozenset(current)
    if files <= current:
        return frozenset(current - files)
    return frozenset(current | files)


def build_folder_graph_from_files(files: Sequence[tuple[str, int]], root_label: str = ".") -> FolderGraphData:
    """Parent-child hierarchy for real included files. Import edges are not used."""
    cleaned = tuple(sorted((path, tokens) for path, tokens in files))
    if not cleaned:
        return FolderGraphData((), ())
    directories: set[str] = set()
    for path, _tokens in cleaned:
        parent = posixpath.dirname(path)
        while parent:
            directories.add(parent)
            parent = posixpath.dirname(parent)
    totals: dict[str, int] = {directory: 0 for directory in directories}
    totals["."] = 0
    for path, tokens in cleaned:
        totals["."] += tokens
        parent = posixpath.dirname(path)
        while parent:
            totals[parent] += tokens
            parent = posixpath.dirname(parent)
    label = root_label or "."
    nodes = [FolderNode(directory_node_id("."), "directory", ".", label, totals["."])]
    nodes.extend(
        FolderNode(directory_node_id(path), "directory", path, PurePosixPath(path).name, totals[path])
        for path in sorted(directories)
    )
    nodes.extend(
        FolderNode(file_node_id(path), "file", path, PurePosixPath(path).name, tokens)
        for path, tokens in cleaned
    )
    edges: list[FolderEdge] = []
    child_paths = sorted(directories) + [path for path, _tokens in cleaned]
    for path in child_paths:
        parent = posixpath.dirname(path)
        parent_id = directory_node_id(parent)
        child_id = directory_node_id(path) if path in directories else file_node_id(path)
        edges.append(FolderEdge(parent_id, child_id, "contains"))
    edges.sort(key=lambda edge: (edge.source, edge.target, edge.edge_type))
    return FolderGraphData(tuple(nodes), tuple(edges))


def build_folder_graph(scan: ScanResult, model: ModelInfo, root_label: str = ".") -> FolderGraphData:
    if scan.encoding_name != encoding_for_model(model):
        raise GraphError("The scan encoding does not match the graph model.")
    files = tuple((path, estimate_file_tokens(record, model)) for path, record in sorted(scan.files.items()))
    return build_folder_graph_from_files(files, root_label)


def render_ascii_dependency_graph(graph: DependencyGraphData) -> str:
    """Deterministic adjacency rendering. Edges point from importer to imported file."""
    if not graph.nodes:
        return "No files to build a dependency graph."
    outgoing: dict[str, list[str]] = {node.path: [] for node in graph.nodes}
    seen: set[tuple[str, str]] = set()
    for edge in graph.edges:
        pair = (edge.source, edge.target)
        if pair in seen or edge.source not in outgoing:
            continue
        seen.add(pair)
        outgoing[edge.source].append(edge.target)
    for targets in outgoing.values():
        targets.sort()
    paths = sorted(outgoing)
    lines = ["┌─ Dependency graph"]
    if len(paths) > 15:
        lines.append(f"│  Files: {len(paths)} · edges: {len(seen)}")
    for index, path in enumerate(paths):
        last = index == len(paths) - 1
        lines.append(f"{'└─' if last else '├─'} {path}")
        prefix = "   " if last else "│  "
        dependencies = outgoing[path]
        if not dependencies:
            lines.append(f"{prefix}└──▶ no local dependencies")
        else:
            for dep_index, dependency in enumerate(dependencies):
                arm = "└──▶" if dep_index == len(dependencies) - 1 else "├──▶"
                lines.append(f"{prefix}{arm} {dependency}")
        if not last:
            lines.append("│")
    return "\n".join(lines)


IMPORTS_PHYSICS: dict[str, object] = {
    "enabled": True,
    "solver": "barnesHut",
    "barnesHut": {
        "gravitationalConstant": -14000,
        "centralGravity": 0.06,
        "springLength": 220,
        "springConstant": 0.02,
        "damping": 0.22,
        "avoidOverlap": 1.0,
    },
    "stabilization": {"iterations": 160, "fit": False},
}

FOLDER_LAYOUT: dict[str, object] = {
    "hierarchical": {
        "enabled": True,
        "direction": "UD",
        "sortMethod": "directed",
        "levelSeparation": 110,
        "nodeSpacing": 160,
        "treeSpacing": 200,
        "shakeTowards": "roots",
    }
}

FOLDER_PHYSICS: dict[str, object] = {"enabled": False, "solver": "barnesHut"}


def _safe_language(value: object) -> str:
    try:
        return parse_ui_language(value)
    except ConfigError:
        return "en"


def _safe_appearance(raw: object) -> dict[str, object]:
    """Keep browser CSS limited to values that already passed the config rules."""
    defaults = appearance_dict(DEFAULT_CONFIG)
    data = raw if isinstance(raw, dict) else {}
    try:
        accent = normalize_hex_color(data.get("accent_color", defaults["accent_color"]))
    except ConfigError:
        accent = str(defaults["accent_color"])
    try:
        border = parse_border_style(data.get("border_style", defaults["border_style"]))
    except ConfigError:
        border = str(defaults["border_style"])
    try:
        width = parse_tree_width(data.get("tree_width_percent", defaults["tree_width_percent"]))
    except ConfigError:
        width = int(defaults["tree_width_percent"])  # type: ignore[arg-type]
    try:
        transition = parse_transition_ms(data.get("transition_ms", defaults["transition_ms"]))
    except ConfigError:
        transition = int(defaults["transition_ms"])  # type: ignore[arg-type]
    invert = data.get("auto_invert_text", defaults["auto_invert_text"])
    animations = data.get("animations_enabled", defaults["animations_enabled"])
    preset = data.get("theme_preset", defaults.get("theme_preset", "obsidian"))
    if not isinstance(preset, str) or preset not in {"obsidian", "cyberpunk", "catppuccin", "nord", "mono", "custom"}:
        preset = "obsidian"
    try:
        surface_bg = normalize_hex_color(data.get("surface_bg", defaults.get("surface_bg", "#15141a")))
    except ConfigError:
        surface_bg = "#15141a"
    try:
        surface_panel = normalize_hex_color(data.get("surface_panel", defaults.get("surface_panel", "#17161c")))
    except ConfigError:
        surface_panel = "#17161c"
    return {
        "tree_width_percent": width,
        "border_style": border,
        "accent_color": accent,
        "auto_invert_text": invert if isinstance(invert, bool) else True,
        "animations_enabled": animations if isinstance(animations, bool) else True,
        "transition_ms": transition,
        "theme_preset": preset,
        "surface_bg": surface_bg,
        "surface_panel": surface_panel,
        "ui_language": _safe_language(data.get("ui_language", defaults.get("ui_language", "en"))),
    }


def _graph_selector(path: object) -> str | None:
    if not isinstance(path, str) or not path or len(path) > 4096 or "\x00" in path or "\\" in path:
        return None
    if path.startswith("/") or re.match(r"^[A-Za-z]:", path):
        return None
    if path == ".":
        return path
    parts = path.split("/")
    if any(part in ("", ".", "..") for part in parts):
        return None
    return path


_PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>CtxPack · Project graph</title>
<style>
:root {color-scheme:dark; font:15px/1.5 "Segoe UI",system-ui,sans-serif;color:#eae8f2;background:#15141a;
  --accent:#7c6af7; --accent-text:#ffffff; --transition-duration:250ms; --surface:#15141a; --surface-panel:#17161c}
* {box-sizing:border-box} body {margin:0;min-height:100vh;background:var(--surface)}
header {padding:12px 22px;border-bottom:1px solid #39363f;display:flex;align-items:center;gap:18px;flex-wrap:wrap}
header strong {letter-spacing:.04em} h1,h2,p {margin:0} h1 {font-size:1rem;font-weight:500;color:#c6c0d1}
.modes {display:flex;gap:8px}
button.mode, aside button, .badge {
  transition: background-color var(--transition-duration) ease, color var(--transition-duration) ease,
    border-color var(--transition-duration) ease, opacity var(--transition-duration) ease}
body.no-anim button, body.no-anim .badge, body.no-anim #canvas {transition:none}
button.mode {width:auto;padding:8px 14px;border:1px solid #6d687c;background:#2a2833;color:#eae8f2;border-radius:999px;cursor:pointer;font:inherit}
button.mode.active {background:var(--accent);color:var(--accent-text);border-color:var(--accent)}
button.mode:focus-visible, aside button:focus-visible {outline:2px solid var(--accent);outline-offset:2px}
main {display:grid;grid-template-columns:minmax(0,1fr) 290px;height:calc(100dvh - 62px);min-height:480px}
#canvas {height:100%;min-height:480px;background-color:var(--surface-panel);background-image:radial-gradient(#34303d 1px,transparent 1px);background-size:22px 22px}
aside {padding:22px;background:#201e26;border-left:1px solid #39363f;overflow:auto}
h2 {font-size:1.05rem} dt,.hint {color:#b9b3c6} dl {display:grid;grid-template-columns:1fr auto;gap:8px;margin:15px 0}
dd {margin:0;font-variant-numeric:tabular-nums} #cost {color:#b8e9c3} #model,#file {overflow-wrap:anywhere}
section+section {border-top:1px solid #49434e;margin-top:22px;padding-top:18px}
#file {font-family:ui-monospace,monospace;margin:12px 0}
aside button {width:100%;padding:10px 12px;border:1px solid var(--accent);background:var(--accent);color:var(--accent-text);border-radius:6px;cursor:pointer;font:inherit}
aside button:disabled {opacity:.5;cursor:default}
#error {color:#ffb4ac} #error:not(:empty) {padding:10px 22px;background:#3d272c}
@media(max-width:680px) {main {grid-template-columns:1fr;grid-template-rows:minmax(420px,55vh) auto;height:auto} aside {border-top:1px solid #39363f;border-left:0}}
body.matrix {color:#d7ffe4;background:#020805}
body.matrix header {border-bottom-color:#145c38}
body.matrix h1, body.matrix dt, body.matrix .hint {color:#9dccb0}
body.matrix #canvas {background-color:#010a06;background-image:radial-gradient(#145c38 1px,transparent 1px)}
body.matrix aside {background:#03140c;border-left-color:#145c38}
body.matrix section+section {border-top-color:#145c38}
body.matrix #cost {color:#8dffb0}
</style>
<script defer src="https://cdn.jsdelivr.net/npm/vis-network@9.1.9/standalone/umd/vis-network.min.js"></script>
</head><body class="__THEME__"><header><strong>CtxPack</strong><h1 id="graph-title" data-i18n="title">Project graph</h1>
<nav class="modes" id="mode-nav" role="tablist" aria-label="Graph mode">
<button type="button" class="mode active" id="mode-imports" role="tab" aria-selected="true" data-i18n="imports" title="Show files linked by imports">Import Network</button>
<button type="button" class="mode" id="mode-folders" role="tab" aria-selected="false" data-i18n="folders" title="Show directories and the files inside them">Folder Hierarchy</button>
</nav></header>
<p id="error" role="alert"></p><main><div id="canvas" aria-label="Interactive file graph" data-i18n-aria="canvas"></div>
<aside><section><h2 data-i18n="selection">Selection</h2><p id="model" class="hint"></p>
<dl><dt data-i18n="files">Files</dt><dd id="count">—</dd><dt data-i18n="tokens">Tokens ≈</dt><dd id="tokens">—</dd>
<dt data-i18n="cost">Input cost ≈</dt><dd id="cost">—</dd><dt data-i18n="context">Context</dt><dd id="context">—</dd></dl></section>
<section><h2 data-i18n="file">File</h2><p id="file">Click a node.</p><p id="details" class="hint"></p>
<button id="deps" disabled data-i18n="deps">Select file &amp; 1st-degree dependencies</button></section>
<section class="hint" id="hint" data-i18n="hint">Click a file to toggle it. Click a folder to select or clear every nested file.
Hover to highlight neighboring nodes. An arrow points from a file to its dependency.
Drag nodes: connected files stay on springs.</section></aside></main>
<script>
"use strict";
const IMPORTS_PHYSICS = __PHYSICS__;
const FOLDER_LAYOUT = __FOLDER_LAYOUT__;
const FOLDER_PHYSICS = __FOLDER_PHYSICS__;
let appearance = __APPEARANCE__;
const DIM = 0.12;
const NODE_FONT = "ui-monospace, SFMono-Regular, Menlo, Consolas, monospace";
const COPY = {
  en: {
    title: "Project graph", mode: "Graph mode",
    imports: "Import Network", folders: "Folder Hierarchy",
    importsTip: "Show files linked by imports",
    foldersTip: "Show directories and the files inside them",
    canvas: "Interactive file graph", selection: "Selection", files: "Files",
    tokens: "Tokens ≈", cost: "Input cost ≈", context: "Context", file: "File",
    click: "Click a node.", empty: "No files available in this project.",
    deps: "Select file & 1st-degree dependencies",
    hint: "Click a file to toggle it. Click a folder to select or clear every nested file. Hover to highlight neighboring nodes. An arrow points from a file to its dependency. Drag nodes: connected files stay on springs.",
    none: "nothing selected", partial: "partially selected", all: "fully selected", neutral: "no files",
    selected: "selected", idle: "not selected", tokensWord: "tokens",
    cdn: "Could not load vis-network from the CDN. Check your connection and reload the page.",
    refresh: "Could not refresh the graph. "
  },
  ru: {
    title: "Граф проекта", mode: "Режим графа",
    imports: "Сеть импортов", folders: "Иерархия папок",
    importsTip: "Файлы, связанные импортами",
    foldersTip: "Каталоги и файлы внутри них",
    canvas: "Интерактивный граф файлов", selection: "Выборка", files: "Файлы",
    tokens: "Токены ≈", cost: "Стоимость ввода ≈", context: "Контекст", file: "Файл",
    click: "Нажмите узел.", empty: "В проекте нет файлов.",
    deps: "Выбрать файл и зависимости 1-го уровня",
    hint: "Щёлкните файл, чтобы выбрать его. Щёлкните папку, чтобы выбрать или снять все вложенные файлы. Наведите курсор, чтобы подсветить соседей. Стрелка ведёт от файла к его зависимости. Перетаскивайте узлы: связанные файлы держатся на пружинах.",
    none: "ничего не выбрано", partial: "выбрано частично", all: "выбрано полностью", neutral: "нет файлов",
    selected: "выбран", idle: "не выбран", tokensWord: "токенов",
    cdn: "Не удалось загрузить vis-network с CDN. Проверьте соединение и обновите страницу.",
    refresh: "Не удалось обновить граф. "
  }
};
const themeNormal = "__NODE_NORMAL__";
const themeChosen = "__NODE_CHOSEN__";
const el = id => document.getElementById(id);
function locale() { return appearance && appearance.ui_language === "ru" ? "ru" : "en"; }
function t(key) { return COPY[locale()][key]; }
function applyCopy() {
  const lang = locale();
  document.documentElement.lang = lang;
  document.querySelectorAll("[data-i18n]").forEach(node => {
    const key = node.getAttribute("data-i18n");
    if (key && COPY[lang][key] != null) node.textContent = COPY[lang][key];
  });
  document.querySelectorAll("[data-i18n-aria]").forEach(node => {
    const key = node.getAttribute("data-i18n-aria");
    if (key && COPY[lang][key] != null) node.setAttribute("aria-label", COPY[lang][key]);
  });
  const nav = el("mode-nav");
  if (nav) nav.setAttribute("aria-label", t("mode"));
  const imports = el("mode-imports");
  const folders = el("mode-folders");
  if (imports) imports.title = t("importsTip");
  if (folders) folders.title = t("foldersTip");
}
const fmt = n => n.toLocaleString(locale() === "ru" ? "ru-RU" : "en-US");
function money(n) {
  if (!Number.isFinite(n) || n < 0) return "—";
  if (n === 0) return "$0.00";
  if (n >= 1) return "$" + n.toLocaleString("en-US", {minimumFractionDigits:2, maximumFractionDigits:2});
  if (n >= 0.0001) return "$" + n.toFixed(4);
  return "$" + n.toFixed(6).replace(/0+$/, "").replace(/\.$/, "");
}
/* contrast-start */
function channelLinear(channel) {
  const value = channel / 255;
  if (value <= 0.04045) return value / 12.92;
  return Math.pow((value + 0.055) / 1.055, 2.4);
}
function relativeLuminance(hex) {
  const normalized = normalizeHex(hex);
  const red = parseInt(normalized.slice(1, 3), 16);
  const green = parseInt(normalized.slice(3, 5), 16);
  const blue = parseInt(normalized.slice(5, 7), 16);
  return 0.2126 * channelLinear(red) + 0.7152 * channelLinear(green) + 0.0722 * channelLinear(blue);
}
function contrastRatio(foreground, background) {
  const first = relativeLuminance(foreground);
  const second = relativeLuminance(background);
  const lighter = Math.max(first, second);
  const darker = Math.min(first, second);
  return (lighter + 0.05) / (darker + 0.05);
}
function chooseContrastText(background) {
  const dark = contrastRatio("#0f1117", background);
  const light = contrastRatio("#ffffff", background);
  return dark > light ? "#0f1117" : "#ffffff";
}
function normalizeHex(hex) {
  if (typeof hex !== "string" || !/^#[0-9a-fA-F]{6}$/.test(hex)) throw Error("bad color");
  return hex.toLowerCase();
}
/* contrast-end */
function accentColor() {
  try { return normalizeHex(appearance.accent_color); }
  catch (err) { return normalizeHex(themeChosen); }
}
function readable(background) {
  if (!appearance.auto_invert_text) return "#eae8f2";
  return chooseContrastText(background);
}
let revision = -1, nodes, edges, network, activePath = null, selected = new Set();
let currentMode = "imports", lastState = null, hoverId = null, hoverToken = 0;
let edgeRecords = [], filePaths = [];
let queue = Promise.resolve();
function enqueue(job) {
  queue = queue.then(job).then(() => { el("error").textContent = ""; })
    .catch(err => { el("error").textContent = t("refresh") + err.message; });
  return queue;
}
async function request(url, path) {
  const options = path === undefined ? {} : {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify({path:path})};
  const response = await fetch(url, Object.assign({}, options, {cache:"no-store"}));
  const data = await response.json();
  if (!response.ok) throw Error(data.error || ("HTTP " + response.status));
  return data;
}
function canvasColor() {
  return document.body.classList.contains("matrix") ? "#010a06" : "#17161c";
}
function descendantFiles(directory) {
  if (!nodes) return [];
  const files = [];
  nodes.forEach(node => {
    if (node.nodeKind !== "file") return;
    if (directory === "." || (typeof node.path === "string" && node.path.startsWith(directory + "/"))) files.push(node.path);
  });
  return files;
}
function directoryState(path) {
  const files = descendantFiles(path);
  if (!files.length) return "neutral";
  let count = 0;
  for (const file of files) if (selected.has(file)) count += 1;
  if (count === 0) return "none";
  if (count === files.length) return "all";
  return "partial";
}
function colorsFor(kind, state) {
  const accent = accentColor();
  if (kind === "file") {
    const fill = state === "selected" ? accent : themeNormal;
    return {background: fill, border: fill, borderWidth: 1};
  }
  if (state === "all") return {background: accent, border: accent, borderWidth: 1};
  if (state === "partial") return {background: "#3c3948", border: accent, borderWidth: 3};
  if (state === "neutral") return {background: "#2a2833", border: "#4e4a5c", borderWidth: 1};
  return {background: "#3c3948", border: "#6d6878", borderWidth: 1};
}
function labelSize() {
  const scale = network && typeof network.getScale === "function" ? network.getScale() : 1;
  const safe = Math.max(scale, 0.05);
  const screen = Math.max(11, Math.min(28, 14 * Math.pow(safe, 0.65)));
  return Math.round((screen / safe) * 10) / 10;
}
function nodeFont(color) {
  return {color: color, face: NODE_FONT, size: labelSize(), strokeWidth: 3, strokeColor: canvasColor()};
}
function glowFor(node, zone, active) {
  const chosen = node.nodeKind === "directory"
    ? directoryState(node.path) === "all"
    : selected.has(node.path);
  if (active && node.id === active) return 1;
  if (zone && zone.nodes.has(node.id)) return 0.62;
  if (!zone && chosen) return 0.42;
  return 0;
}
function visualRow(node, opacity, glow) {
  const state = node.nodeKind === "directory" ? directoryState(node.path) : (selected.has(node.path) ? "selected" : "idle");
  const palette = colorsFor(node.nodeKind, state);
  const fontBackground = node.nodeKind === "directory" ? palette.background : canvasColor();
  const amount = glow || 0;
  return {
    id: node.id,
    color: {background: palette.background, border: palette.border},
    borderWidth: palette.borderWidth,
    opacity: opacity,
    shadow: amount > 0.04
      ? {enabled: true, color: accentColor(), size: 6 + 16 * amount, x: 0, y: 0}
      : {enabled: false, color: "rgba(0,0,0,0)", size: 0, x: 0, y: 0},
    font: nodeFont(readable(fontBackground))
  };
}
function neighborhood(id) {
  const activeNodes = new Set([id]);
  const activeEdges = new Set();
  for (const edge of edgeRecords) {
    if (edge.from === id || edge.to === id) {
      activeEdges.add(edge.id);
      activeNodes.add(edge.from);
      activeNodes.add(edge.to);
    }
  }
  return {nodes: activeNodes, edges: activeEdges};
}
function mixChannel(from, to, t) {
  return Math.round(from + (to - from) * t);
}
function mixHex(from, to, t) {
  const read = hex => {
    const normalized = normalizeHex(hex);
    return [parseInt(normalized.slice(1, 3), 16), parseInt(normalized.slice(3, 5), 16), parseInt(normalized.slice(5, 7), 16)];
  };
  let start;
  let end;
  try { start = read(from); end = read(to); }
  catch (err) { return to; }
  const body = [0, 1, 2].map(index => mixChannel(start[index], end[index], t).toString(16).padStart(2, "0")).join("");
  return "#" + body;
}
function edgeSnapshot(edge) {
  const current = edges.get(edge.id);
  const color = current && current.color && typeof current.color === "object" && typeof current.color.color === "string"
    ? current.color.color : "#666174";
  const opacity = current && current.color && typeof current.color === "object" && typeof current.color.opacity === "number"
    ? current.color.opacity : 1;
  const width = current && typeof current.width === "number" ? current.width : 1;
  return {color, opacity, width};
}
function renderVisual(active, animate) {
  if (!nodes || !edges) return;
  const zone = active ? neighborhood(active) : null;
  const nodeRows = [];
  const nodeFrom = new Map();
  nodes.forEach(node => {
    const on = !zone || zone.nodes.has(node.id);
    const current = nodes.get(node.id);
    nodeFrom.set(node.id, {
      opacity: current && typeof current.opacity === "number" ? current.opacity : 1,
      glow: current && current.shadow && current.shadow.enabled && typeof current.shadow.size === "number"
        ? Math.max(0, Math.min(1, (current.shadow.size - 6) / 16)) : 0
    });
    nodeRows.push(visualRow(node, on ? 1 : DIM, glowFor(node, zone, active)));
  });
  const edgeRows = edgeRecords.map(edge => {
    const on = !zone || zone.edges.has(edge.id);
    return {
      id: edge.id,
      color: {color: on ? accentColor() : "#666174", opacity: on ? 1 : DIM},
      width: on ? 2 : 1,
      arrows: currentMode === "imports" ? {to: {enabled: true, scaleFactor: 0.7}} : {to: {enabled: false}}
    };
  });
  const edgeFrom = new Map(edgeRows.map(row => [row.id, edgeSnapshot(row)]));
  const apply = () => { nodes.update(nodeRows); edges.update(edgeRows); };
  const motion = animate !== false && appearance.animations_enabled && appearance.transition_ms;
  if (!motion) { hoverToken += 1; apply(); return; }
  const token = ++hoverToken;
  const started = performance.now();
  const duration = appearance.transition_ms;
  const step = now => {
    if (token !== hoverToken || !nodes || !edges) return;
    const raw = Math.min(1, (now - started) / duration);
    const t = 1 - Math.pow(1 - raw, 3);
    nodes.update(nodeRows.map(row => {
      const from = nodeFrom.get(row.id) || {opacity: 1, glow: 0};
      const glow = from.glow + (((row.shadow && row.shadow.enabled) ? Math.max(0, Math.min(1, (row.shadow.size - 6) / 16)) : 0) - from.glow) * t;
      const painted = Object.assign({}, row, {
        opacity: from.opacity + (row.opacity - from.opacity) * t,
        shadow: glow > 0.04
          ? {enabled: true, color: accentColor(), size: 6 + 16 * glow, x: 0, y: 0}
          : {enabled: false, color: "rgba(0,0,0,0)", size: 0, x: 0, y: 0}
      });
      return painted;
    }));
    edges.update(edgeRows.map(row => {
      const from = edgeFrom.get(row.id) || {color: "#666174", opacity: 1, width: 1};
      return Object.assign({}, row, {
        width: from.width + (row.width - from.width) * t,
        color: {color: mixHex(from.color, row.color.color, t), opacity: from.opacity + (row.color.opacity - from.opacity) * t}
      });
    }));
    if (raw < 1) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}
function nodeByPath(path) {
  if (!nodes || path == null) return null;
  let found = null;
  nodes.forEach(node => { if (node.path === path) found = node; });
  return found;
}
function inspector() {
  const node = nodeByPath(activePath);
  const directory = node && node.nodeKind === "directory";
  el("deps").disabled = !node || directory || currentMode !== "imports";
  el("file").textContent = node ? (node.path === "." ? node.label : node.path) : t("click");
  if (!node) { el("details").textContent = ""; return; }
  if (directory) {
    const state = directoryState(node.path);
    const names = {none: t("none"), partial: t("partial"), all: t("all"), neutral: t("neutral")};
    el("details").textContent = fmt(node.tokens || 0) + " " + t("tokensWord") + " · " + (names[state] || state);
  } else {
    el("details").textContent = fmt(node.tokens || 0) + " " + t("tokensWord") + " · " + (selected.has(node.path) ? t("selected") : t("idle"));
  }
}
function destroyNetwork() {
  hoverId = null;
  hoverToken += 1;
  if (network) { network.destroy(); network = null; }
  nodes = null; edges = null; edgeRecords = [];
  el("canvas").replaceChildren();
}
function bindNetwork(options) {
  network = new vis.Network(el("canvas"), {nodes: nodes, edges: edges}, options);
  network.on("click", event => {
    const id = network.getNodeAt(event.pointer.DOM);
    if (id === undefined || !nodes.get(id)) return;
    const node = nodes.get(id);
    activePath = node.path;
    inspector();
    const url = node.nodeKind === "directory" ? "/toggle-folder" : "/toggle";
    enqueue(async () => applyState(await request(url, node.path), true));
  });
  network.on("hoverNode", params => { hoverId = params.node; renderVisual(hoverId); inspector(); });
  network.on("blurNode", () => { hoverId = null; renderVisual(null); });
  network.on("dragStart", () => {
    if (currentMode === "imports" && network) network.setOptions({physics: IMPORTS_PHYSICS});
  });
  network.on("dragging", params => {
    if (currentMode !== "imports" || !params.nodes || !params.nodes.length) return;
  });
  network.on("dragEnd", params => {
    if (nodes && params.nodes && params.nodes.length) {
      nodes.update(params.nodes.map(id => ({id: id, fixed: {x: false, y: false}})));
    }
    if (currentMode === "imports" && network) network.setOptions({physics: IMPORTS_PHYSICS});
  });
  network.on("zoom", () => { if (nodes) renderVisual(hoverId, false); });
  if (currentMode === "folders") {
    requestAnimationFrame(() => { if (network) network.fit({animation: false}); });
  } else {
    network.once("stabilizationIterationsDone", () => { if (network) network.fit({animation: false}); });
  }
}
function rowsFromImport(graph) {
  filePaths = graph.nodes.map(node => node.path);
  return graph.nodes.map(node => {
    const title = document.createElement("span");
    title.textContent = node.path;
    return {
      id: node.path, path: node.path, label: node.path.split("/").pop(), nodeKind: "file", tokens: node.tokens, title: title,
      shape: "dot", size: 8 + Math.min(26, Math.log2(1 + node.tokens) * 2),
      font: nodeFont("#eae8f2"), scaling: {label: {enabled: true, min: 12, max: 24}}
    };
  });
}
function rowsFromFolders(graph) {
  filePaths = graph.nodes.filter(node => node.type === "file").map(node => node.path);
  return graph.nodes.map(node => {
    const title = document.createElement("span");
    title.textContent = node.path === "." ? node.label : node.path;
    return {
      id: node.id, path: node.path, label: node.label, nodeKind: node.type, tokens: node.tokens, title: title,
      shape: node.type === "directory" ? "box" : "dot",
      size: node.type === "directory" ? 18 : 8 + Math.min(22, Math.log2(1 + node.tokens) * 2),
      font: nodeFont("#eae8f2"), scaling: {label: {enabled: true, min: 12, max: 24}}
    };
  });
}
async function rebuild() {
  const graph = await request(currentMode === "folders" ? "/graph?mode=folders" : "/graph?mode=imports");
  destroyNetwork();
  const nodeRows = currentMode === "folders" ? rowsFromFolders(graph) : rowsFromImport(graph);
  nodes = new vis.DataSet(nodeRows);
  edgeRecords = graph.edges.map((edge, index) => ({
    id: "e" + index,
    from: currentMode === "folders" ? edge.source : edge.source,
    to: currentMode === "folders" ? edge.target : edge.target
  }));
  edges = new vis.DataSet(edgeRecords.map(edge => Object.assign({arrows: currentMode === "imports" ? "to" : {to: {enabled: false}}}, edge)));
  if (currentMode === "folders") {
    bindNetwork({
      nodes: {shape: "box", margin: 8, font: nodeFont("#eae8f2"), scaling: {label: {enabled: true, min: 12, max: 24}}},
      edges: {arrows: {to: {enabled: false}}, color: {color: "#8d879c"}, smooth: false},
      interaction: {hover: true, hoverConnectedEdges: true, dragNodes: true, dragView: true, zoomView: true, selectable: false, tooltipDelay: 80},
      layout: FOLDER_LAYOUT,
      physics: FOLDER_PHYSICS
    });
  } else {
    bindNetwork({
      nodes: {shape: "dot", font: nodeFont("#e4e0eb"), scaling: {label: {enabled: true, min: 12, max: 24}}},
      edges: {arrows: {to: {enabled: true, scaleFactor: 0.7}}, color: {color: "#666174"}, smooth: {enabled: true, type: "continuous", roundness: 0.42}},
      interaction: {hover: true, hoverConnectedEdges: true, dragNodes: true, dragView: true, zoomView: true, selectable: false, tooltipDelay: 80},
      layout: {hierarchical: {enabled: false}},
      physics: IMPORTS_PHYSICS
    });
  }
  revision = graph.revision;
  selected = new Set();
  if (activePath && !nodeRows.some(row => row.path === activePath)) activePath = null;
  if (!nodeRows.length) el("file").textContent = t("empty");
}
function applyAppearance(next) {
  if (!next || typeof next !== "object") return;
  appearance = next;
  const accent = accentColor();
  const text = readable(accent);
  const duration = next.animations_enabled ? Number(next.transition_ms) || 0 : 0;
  const root = document.documentElement;
  root.style.setProperty("--accent", accent);
  root.style.setProperty("--accent-text", text);
  root.style.setProperty("--transition-duration", duration + "ms");
  try {
    if (typeof next.surface_bg === "string") root.style.setProperty("--surface", normalizeHex(next.surface_bg));
    if (typeof next.surface_panel === "string") root.style.setProperty("--surface-panel", normalizeHex(next.surface_panel));
  } catch (err) { /* keep the stylesheet surfaces */ }
  document.body.classList.toggle("no-anim", !next.animations_enabled);
  applyCopy();
  inspector();
  if (nodes) renderVisual(hoverId);
}
async function applyState(state, allowReload) {
  lastState = state;
  if (state.appearance) applyAppearance(state.appearance);
  if (allowReload && revision !== state.revision) await rebuild();
  selected = new Set(state.selected_paths || []);
  renderVisual(hoverId);
  inspector();
  if (nodes && nodes.getIds().length === 0) el("file").textContent = t("empty");
  el("count").textContent = fmt(selected.size);
  el("tokens").textContent = fmt(state.selected_tokens);
  el("cost").textContent = money(state.estimated_cost_usd);
  el("model").textContent = state.model_id;
  el("context").textContent = fmt(state.context_length);
}
function showMode(mode) {
  if (mode !== "imports" && mode !== "folders") return;
  if (mode === currentMode && network) return;
  currentMode = mode;
  for (const id of ["mode-imports", "mode-folders"]) {
    const button = el(id);
    const active = id === "mode-" + mode;
    button.classList.toggle("active", active);
    button.setAttribute("aria-selected", active ? "true" : "false");
  }
  const canvas = el("canvas");
  const fade = Boolean(appearance.animations_enabled && appearance.transition_ms);
  if (fade) canvas.style.opacity = "0";
  enqueue(async () => {
    await rebuild();
    if (lastState) await applyState(lastState, false);
    canvas.style.opacity = "1";
  });
}
async function poll() {
  await enqueue(async () => applyState(await request("/state"), true));
  setTimeout(poll, 750);
}
window.addEventListener("DOMContentLoaded", () => {
  applyAppearance(appearance);
  if (!window.vis || !vis.Network) {
    el("error").textContent = t("cdn");
    return;
  }
  el("mode-imports").addEventListener("click", () => showMode("imports"));
  el("mode-folders").addEventListener("click", () => showMode("folders"));
  el("deps").addEventListener("click", () => {
    if (currentMode === "imports" && activePath) enqueue(async () => applyState(await request("/select-deps", activePath), true));
  });
  poll();
});
</script></body></html>"""


def _embed(value: object) -> str:
    return json.dumps(value, ensure_ascii=True, allow_nan=False, separators=(",", ":"))


def _render_page(theme: str, appearance: dict[str, object] | None = None) -> bytes:
    chosen = theme if theme in ("obsidian", "matrix") else "obsidian"
    normal, selected = {"obsidian": ("#666176", "#bb94ff"), "matrix": ("#1f6b45", "#5dff9a")}[chosen]
    snapshot = _safe_appearance(appearance if appearance is not None else appearance_dict(DEFAULT_CONFIG))
    page = (
        _PAGE.replace("__THEME__", chosen)
        .replace("__NODE_NORMAL__", normal)
        .replace("__NODE_CHOSEN__", selected)
        .replace("__PHYSICS__", _embed(IMPORTS_PHYSICS))
        .replace("__FOLDER_LAYOUT__", _embed(FOLDER_LAYOUT))
        .replace("__FOLDER_PHYSICS__", _embed(FOLDER_PHYSICS))
        .replace("__APPEARANCE__", _embed(snapshot))
    )
    leftover = [token for token in ("__THEME__", "__NODE_NORMAL__", "__NODE_CHOSEN__", "__PHYSICS__",
                                    "__FOLDER_LAYOUT__", "__FOLDER_PHYSICS__", "__APPEARANCE__") if token in page]
    if leftover:
        raise GraphError("The graph page template was not fully rendered.")
    return page.encode("utf-8")


def _json(value: object) -> bytes:
    return json.dumps(value, ensure_ascii=True, allow_nan=False, separators=(",", ":")).encode("ascii")


class _HTTPServer(ThreadingMixIn, HTTPServer):
    # A handler may be waiting on the TUI thread while that thread calls stop().
    daemon_threads = True
    block_on_close = False


class GraphServer:
    def __init__(
        self,
        graph: DependencyGraphData,
        get_state: Callable[[], GraphState],
        toggle_file: Callable[[str], GraphState],
        select_dependencies: Callable[[str], GraphState],
        theme: str = "obsidian",
        *,
        folder_graph: FolderGraphData | None = None,
        toggle_folder: Callable[[str], GraphState] | None = None,
        appearance: dict[str, object] | None = None,
    ) -> None:
        self._get_state = get_state
        self._toggle = toggle_file
        self._select = select_dependencies
        self._toggle_folder = toggle_folder
        self._lock = threading.Lock()
        self._lifecycle = threading.Lock()
        self._http: _HTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._revision = 0
        self._theme = theme if theme in ("obsidian", "matrix") else "obsidian"
        self._appearance = _safe_appearance(appearance if appearance is not None else appearance_dict(DEFAULT_CONFIG))
        self._page = _render_page(self._theme, self._appearance)
        self._import_bytes: bytes | None = None
        self._folder_bytes: bytes | None = None
        self.replace_graph(graph, folder_graph)

    def set_theme(self, theme: str) -> None:
        chosen = theme if theme in ("obsidian", "matrix") else "obsidian"
        with self._lock:
            appearance = dict(self._appearance)
        page = _render_page(chosen, appearance)
        with self._lock:
            self._theme = chosen
            self._page = page

    def set_appearance(self, appearance: dict[str, object]) -> None:
        snapshot = _safe_appearance(appearance)
        with self._lock:
            theme = self._theme
        page = _render_page(theme, snapshot)
        with self._lock:
            self._appearance = snapshot
            self._page = page

    def page_bytes(self) -> bytes:
        with self._lock:
            return self._page

    def replace_graph(self, graph: DependencyGraphData, folder_graph: FolderGraphData | None = None) -> None:
        folders = folder_graph if folder_graph is not None else build_folder_graph_from_files(
            [(node.path, node.tokens) for node in graph.nodes]
        )
        paths = frozenset(node.path for node in graph.nodes)
        directories = frozenset(node.path for node in folders.nodes if node.kind == "directory")
        with self._lock:
            self._graph = graph
            self._folders = folders
            self._paths = paths
            self._directories = directories
            self._revision += 1
            self._import_bytes = None
            self._folder_bytes = None

    def _import_payload(self) -> bytes:
        with self._lock:
            if self._import_bytes is not None:
                return self._import_bytes
            graph, revision = self._graph, self._revision
        data = _json({
            "nodes": [{"path": node.path, "tokens": node.tokens} for node in graph.nodes],
            "edges": [{"source": edge.source, "target": edge.target} for edge in graph.edges],
            "revision": revision,
        })
        with self._lock:
            if revision == self._revision:
                self._import_bytes = data
        return data

    def _folder_payload(self) -> bytes:
        with self._lock:
            if self._folder_bytes is not None:
                return self._folder_bytes
            folders, revision = self._folders, self._revision
        data = _json({
            "nodes": [
                {"id": node.node_id, "type": node.kind, "path": node.path, "label": node.label, "tokens": node.tokens}
                for node in folders.nodes
            ],
            "edges": [
                {"source": edge.source, "target": edge.target, "type": edge.edge_type}
                for edge in folders.edges
            ],
            "revision": revision,
        })
        with self._lock:
            if revision == self._revision:
                self._folder_bytes = data
        return data

    def _state_bytes(self, state: GraphState, revision: int) -> bytes:
        with self._lock:
            appearance = dict(self._appearance)
        return _json({
            "selected_paths": sorted(state.selected_paths),
            "selected_tokens": state.selected_tokens,
            "estimated_cost_usd": state.estimated_cost_usd,
            "model_id": state.model_id,
            "context_length": state.context_length,
            "revision": revision,
            "appearance": appearance,
        })

    def _handler(self, closing: threading.Event) -> type[BaseHTTPRequestHandler]:
        owner = self

        class Handler(BaseHTTPRequestHandler):
            timeout = 4.0

            def log_message(self, format: str, *args: object) -> None:
                _LOG.debug("HTTP %s", format % args)

            def _send(self, code: int, body: bytes, mime: str = "application/json") -> None:
                self.send_response(code)
                self.send_header("Content-Type", mime)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("X-Frame-Options", "DENY")
                self.end_headers()
                self.wfile.write(body)

            def _error(self, code: int, message: str) -> None:
                self._send(code, _json({"error": message}))

            def _serve(self, post: bool) -> None:
                host = f"127.0.0.1:{self.server.server_address[1]}"
                if self.headers.get("Host") != host:
                    self._error(403, "Invalid server address.")
                    return
                if closing.is_set():
                    self._error(503, "The server is shutting down.")
                    return
                parsed = urlsplit(self.path)
                route = parsed.path
                if not post and route == "/":
                    self._send(200, owner.page_bytes(), "text/html; charset=utf-8")
                    return
                if not post and route == "/graph":
                    modes = parse_qs(parsed.query, keep_blank_values=False).get("mode", ["imports"])
                    if len(modes) != 1 or modes[0] not in ("imports", "folders"):
                        self._error(400, "Unknown graph mode.")
                        return
                    self._send(200, owner._folder_payload() if modes[0] == "folders" else owner._import_payload())
                    return
                with owner._lock:
                    revision = owner._revision
                    paths = owner._paths
                    directories = owner._directories
                if post and route in ("/toggle", "/select-deps", "/toggle-folder"):
                    if (self.headers.get("Origin", "http://" + host) != "http://" + host
                            or self.headers.get("Sec-Fetch-Site") == "cross-site"):
                        self._error(403, "Invalid request origin.")
                        return
                    if self.headers.get_content_type() != "application/json":
                        self._error(415, "Expected a JSON request.")
                        return
                    lengths = self.headers.get_all("Content-Length", [])
                    if len(lengths) != 1 or not re.fullmatch(r"[0-9]{1,8}", lengths[0]) or "Transfer-Encoding" in self.headers:
                        self._error(400, "Invalid request size.")
                        return
                    length = int(lengths[0])
                    if length > 16384:
                        self._error(413, "Request is too large.")
                        return
                    raw = self.rfile.read(length)
                    try:
                        if len(raw) != length:
                            raise ValueError("Incomplete request.")
                        payload = json.loads(raw.decode("utf-8"))
                    except (ValueError, RecursionError) as exc:
                        self._error(400, f"Invalid JSON: {exc}")
                        return
                    path = _graph_selector(payload.get("path") if isinstance(payload, dict) else None)
                    if path is None:
                        self._error(400, "Invalid identifier.")
                        return
                    if route == "/toggle-folder":
                        if path not in directories:
                            self._error(404, "Folder is not in the graph.")
                            return
                        if owner._toggle_folder is None:
                            self._error(503, "Folder selection is unavailable.")
                            return
                        state = owner._toggle_folder(path)
                    else:
                        if path not in paths:
                            self._error(404, "File is not in the graph.")
                            return
                        state = owner._toggle(path) if route == "/toggle" else owner._select(path)
                elif not post and route == "/state":
                    state = owner._get_state()
                else:
                    self._error(404, "Address not found.")
                    return
                self._send(200, owner._state_bytes(state, revision))

            def _dispatch(self, post: bool) -> None:
                try:
                    self._serve(post)
                except (ConnectionError, TimeoutError) as exc:
                    _LOG.debug("HTTP connection closed: %s", exc)
                except (GraphError, RuntimeError) as exc:
                    self._error(503, f"Graph is temporarily unavailable: {exc}")
                except Exception:
                    _LOG.exception("Graph request failed")
                    self._error(500, "Could not handle the graph request.")

            def do_GET(self) -> None:
                self._dispatch(False)

            def do_POST(self) -> None:
                self._dispatch(True)

        return Handler

    def start(self) -> str:
        with self._lifecycle:
            if self._http is None:
                self._closing = threading.Event()
                try:
                    http = _HTTPServer(("127.0.0.1", 0), self._handler(self._closing))
                    thread = threading.Thread(target=http.serve_forever, kwargs={"poll_interval": 0.05},
                                              name="ctxpack-http", daemon=True)
                    try:
                        thread.start()
                    except RuntimeError:
                        http.server_close()
                        raise
                except (OSError, RuntimeError) as exc:
                    raise GraphError(f"Could not start the local dependency-graph server. {exc}") from exc
                self._http, self._thread = http, thread
            if self._http.server_address[0] != "127.0.0.1":
                raise GraphError("The graph server must listen only on 127.0.0.1.")
            return f"http://127.0.0.1:{self._http.server_port}/"

    def stop(self) -> None:
        with self._lifecycle:
            if self._http is not None:
                self._closing.set()
                self._http.shutdown()
                self._http.server_close()
                if self._thread is not None:
                    self._thread.join(timeout=1)
                self._http = None
                self._thread = None
