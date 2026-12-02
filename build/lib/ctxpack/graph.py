"""Local import analysis and a loopback-only, callback-driven dependency viewer."""

from __future__ import annotations

import ast
import json
import logging
import posixpath
import re
import threading
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path, PurePosixPath
from socketserver import ThreadingMixIn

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
        _LOG.warning("Не удалось разобрать импорты %s: %s", record.relative_path, exc)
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
        raise GraphError("Кодировка сканирования не соответствует модели графа.")
    nodes: list[GraphNode] = []
    edges: set[tuple[str, str]] = set()
    for path, record in sorted(scan.files.items()):
        nodes.append(GraphNode(path, estimate_file_tokens(record, model)))
        if PurePosixPath(path).suffix.lower() not in (".py", *_JS_EXTENSIONS):
            continue
        try:
            info = record.absolute_path.lstat()
            if (info.st_size, info.st_mtime_ns) != (record.size_bytes, record.mtime_ns):
                raise ScanError("Файл изменился после сканирования. Обновите список файлов.")
            groups = _import_candidates(scan.root, record, info.st_ctime_ns)
        except (OSError, ScanError) as exc:
            raise GraphError(f"Не удалось построить зависимости для {path}: {exc}") from exc
        for group in groups:
            target = next((candidate for candidate in group if candidate in scan.files), None)
            if target is not None and target != path:
                edges.add((path, target))
    return DependencyGraphData(tuple(nodes), tuple(GraphEdge(*pair) for pair in sorted(edges)))


_PAGE = """<!doctype html>
<html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>CtxPack · Граф зависимостей</title>
<style>
:root {color-scheme:dark; font:15px/1.5 "Segoe UI",system-ui,sans-serif;color:#eae8f2;background:#15141a}
* {box-sizing:border-box} body {margin:0;min-height:100vh} header {padding:14px 22px;border-bottom:1px solid #39363f;display:flex;align-items:center;gap:18px}
header strong {letter-spacing:.04em} h1,h2,p {margin:0} h1 {font-size:1rem;font-weight:500;color:#c6c0d1}
main {display:grid;grid-template-columns:minmax(0,1fr) 290px;height:calc(100dvh - 53px)}
#canvas {min-height:240px;background-color:#17161c;background-image:radial-gradient(#34303d 1px,transparent 1px);background-size:22px 22px}
aside {padding:22px;background:#201e26;border-left:1px solid #39363f;overflow:auto}
h2 {font-size:1.05rem} dt,.hint {color:#b9b3c6} dl {display:grid;grid-template-columns:1fr auto;gap:8px;margin:15px 0}
dd {margin:0;font-variant-numeric:tabular-nums} #cost {color:#b8e9c3} #model,#file {overflow-wrap:anywhere}
section+section {border-top:1px solid #49434e;margin-top:22px;padding-top:18px}
#file {font-family:ui-monospace,monospace;margin:12px 0} button {width:100%;padding:10px 12px;border:1px solid #9c80d0;background:#7354a2;color:white;border-radius:6px;cursor:pointer;font:inherit}
button:focus-visible {outline:2px solid white} button:disabled {opacity:.5;cursor:default} #error {color:#ffb4ac} #error:not(:empty) {padding:10px 22px;background:#3d272c}
@media(max-width:680px) {main {grid-template-columns:1fr;grid-template-rows:minmax(260px,55vh) auto;height:auto} aside {border-top:1px solid #39363f;border-left:0}}
</style>
<script defer src="https://cdn.jsdelivr.net/npm/vis-network@9.1.9/standalone/umd/vis-network.min.js"></script>
</head><body><header><strong>CtxPack</strong><h1>Граф зависимостей</h1></header>
<p id="error" role="alert"></p><main><div id="canvas" aria-label="Интерактивный граф файлов"></div>
<aside><section><h2>Выборка</h2><p id="model" class="hint"></p>
<dl><dt>Файлов</dt><dd id="count">—</dd><dt>Токенов ≈</dt><dd id="tokens">—</dd>
<dt>Стоимость ввода ≈</dt><dd id="cost">—</dd><dt>Контекст</dt><dd id="context">—</dd></dl></section>
<section><h2>Файл</h2><p id="file">Нажмите на узел графа.</p><p id="details" class="hint"></p>
<button id="deps" disabled>Выбрать файл и все зависимости 1-го уровня</button></section>
<section class="hint">Щелчок меняет выбор файла. Стрелка ведёт от файла к его зависимости.
Перетаскивайте узлы и меняйте масштаб колёсиком.</section></aside></main>
<script>
"use strict";
const el = id => document.getElementById(id);
const fmt = n => n.toLocaleString("ru-RU");
const normal = "#666176", chosen = "#bb94ff";
let revision = -1, nodes, network, active = null, selected = new Set();
let queue = Promise.resolve();
function enqueue(job) {
  queue = queue.then(job).then(() => { el("error").textContent = ""; })
    .catch(err => { el("error").textContent = "Не удалось обновить граф. " + err.message; });
  return queue;
}
async function request(url, path) {
  const options = path === undefined ? {} : {method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({path})};
  const response = await fetch(url, {...options, cache:"no-store"});
  const data = await response.json();
  if (!response.ok) throw Error(data.error || ("HTTP " + response.status));
  return data;
}
function inspector() {
  const node = active && nodes.get(active);
  el("deps").disabled = !node;
  el("file").textContent = node ? active : "Нажмите на узел графа.";
  el("details").textContent = node ? fmt(node.tokens) + " токенов · " + (selected.has(active) ? "выбран" : "не выбран") : "";
}
async function topology() {
  const graph = await request("/graph");
  const rows = graph.nodes.map(n => {
    const title = document.createElement("span"); title.textContent = n.path;
    return {id:n.path,label:n.path.split("/").pop(),tokens:n.tokens,title,color:normal,
      size:8+Math.min(26,Math.log2(1+n.tokens)*2)};
  });
  nodes = new vis.DataSet(rows);
  const data = {nodes,edges:graph.edges.map(e => ({from:e.source,to:e.target}))};
  if (network) network.setData(data);
  else {
    network = new vis.Network(el("canvas"),data,{nodes:{shape:"dot",font:{color:"#e4e0eb"}},
      edges:{arrows:"to",color:"#666174",smooth:false},interaction:{hover:true,selectable:false},
      physics:{stabilization:{iterations:160}}});
    network.on("click", event => {
      const id = network.getNodeAt(event.pointer.DOM);
      if (id !== undefined) {
        active = id; inspector();
        enqueue(async () => paint(await request("/toggle",id)));
      }
    });
  }
  selected = new Set(); revision = graph.revision;
  if (active && !nodes.get(active)) active = null;
  if (!rows.length) el("file").textContent = "В проекте нет доступных файлов.";
}
async function paint(state) {
  if (revision !== state.revision) await topology();
  const next = new Set(state.selected_paths), edits = [];
  for (const id of new Set([...selected,...next])) {
    if (selected.has(id) !== next.has(id) && nodes.get(id)) edits.push({id,color:next.has(id)?chosen:normal});
  }
  if (edits.length) nodes.update(edits);
  selected = next; inspector();
  if (!nodes.length) el("file").textContent = "В проекте нет доступных файлов.";
  el("count").textContent = fmt(next.size); el("tokens").textContent = fmt(state.selected_tokens);
  el("cost").textContent = "$"+state.estimated_cost_usd.toFixed(4);
  el("model").textContent = state.model_id; el("context").textContent = fmt(state.context_length);
}
async function poll() {
  await enqueue(async () => paint(await request("/state")));
  setTimeout(poll,750);
}
window.addEventListener("DOMContentLoaded", () => {
  if (!window.vis || !vis.Network) {
    el("error").textContent = "Не удалось загрузить vis-network из CDN. Проверьте подключение и обновите страницу."; return;
  }
  el("deps").addEventListener("click", () => {
    const id = active; if (id) enqueue(async () => paint(await request("/select-deps",id)));
  });
  poll();
});
</script></body></html>""".encode("utf-8")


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
    ) -> None:
        self._get_state = get_state
        self._toggle = toggle_file
        self._select = select_dependencies
        self._lock = threading.Lock()
        self._lifecycle = threading.Lock()
        self._http: _HTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._revision = 0
        self.replace_graph(graph)

    def replace_graph(self, graph: DependencyGraphData) -> None:
        paths = frozenset(node.path for node in graph.nodes)
        with self._lock:
            self._graph = graph
            self._paths = paths
            self._revision += 1
            self._serialized: bytes | None = None

    def _graph_bytes(self) -> bytes:
        with self._lock:
            if self._serialized is not None:
                return self._serialized
            graph, revision = self._graph, self._revision
        data = _json({
            "nodes": [{"path": n.path, "tokens": n.tokens} for n in graph.nodes],
            "edges": [{"source": e.source, "target": e.target} for e in graph.edges],
            "revision": revision,
        })
        with self._lock:
            if revision == self._revision:
                self._serialized = data
        return data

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
                    self._error(403, "Недопустимый адрес сервера.")
                    return
                if closing.is_set():
                    self._error(503, "Сервер завершает работу.")
                    return
                if not post and self.path == "/":
                    self._send(200, _PAGE, "text/html; charset=utf-8")
                    return
                if not post and self.path == "/graph":
                    self._send(200, owner._graph_bytes())
                    return
                with owner._lock:
                    revision = owner._revision
                    paths = owner._paths
                if post and self.path in ("/toggle", "/select-deps"):
                    if (self.headers.get("Origin", "http://" + host) != "http://" + host
                            or self.headers.get("Sec-Fetch-Site") == "cross-site"):
                        self._error(403, "Недопустимый источник запроса.")
                        return
                    if self.headers.get_content_type() != "application/json":
                        self._error(415, "Ожидался запрос в формате JSON.")
                        return
                    lengths = self.headers.get_all("Content-Length", [])
                    if len(lengths) != 1 or not re.fullmatch(r"[0-9]{1,8}", lengths[0]) or "Transfer-Encoding" in self.headers:
                        self._error(400, "Некорректный размер запроса.")
                        return
                    length = int(lengths[0])
                    if length > 16384:
                        self._error(413, "Слишком большой запрос.")
                        return
                    raw = self.rfile.read(length)
                    try:
                        if len(raw) != length:
                            raise ValueError("Неполный запрос.")
                        payload = json.loads(raw.decode("utf-8"))
                    except (ValueError, RecursionError) as exc:
                        self._error(400, f"Некорректный JSON: {exc}")
                        return
                    path = payload.get("path") if isinstance(payload, dict) else None
                    if not isinstance(path, str) or not path or ".." in path.split("/") or path.startswith("/"):
                        self._error(400, "Некорректный идентификатор файла.")
                        return
                    if path not in paths:
                        self._error(404, "Файл отсутствует в графе.")
                        return
                    state = owner._toggle(path) if self.path == "/toggle" else owner._select(path)
                elif not post and self.path == "/state":
                    state = owner._get_state()
                else:
                    self._error(404, "Адрес не найден.")
                    return
                self._send(200, _json({
                    "selected_paths": sorted(state.selected_paths), "selected_tokens": state.selected_tokens,
                    "estimated_cost_usd": state.estimated_cost_usd, "model_id": state.model_id,
                    "context_length": state.context_length, "revision": revision,
                }))

            def _dispatch(self, post: bool) -> None:
                try:
                    self._serve(post)
                except (ConnectionError, TimeoutError) as exc:
                    _LOG.debug("HTTP connection closed: %s", exc)
                except (GraphError, RuntimeError) as exc:
                    self._error(503, f"Граф временно недоступен: {exc}")
                except Exception:
                    _LOG.exception("Graph request failed")
                    self._error(500, "Не удалось обработать запрос графа.")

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
                    raise GraphError(f"Не удалось запустить локальный сервер графа зависимостей. {exc}") from exc
                self._http, self._thread = http, thread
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
