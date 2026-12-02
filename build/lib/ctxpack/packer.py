"""Deterministic prompt formatting and system clipboard integration."""

from __future__ import annotations

import re
import subprocess
import sys
from collections import defaultdict
from collections.abc import Collection
from dataclasses import dataclass
from pathlib import PurePosixPath
from xml.sax.saxutils import escape, quoteattr

import pyperclip

from .config import AppConfig
from .pricing import ModelInfo, PricingError, estimate_cost_usd
from .scanner import ScanError, ScanResult, estimate_selected_tokens, read_scanned_source


@dataclass(frozen=True)
class PackResult:
    text: str
    file_count: int
    estimated_tokens: int
    estimated_cost_usd: float


class PackingError(Exception):
    """A selection could not be serialized in full."""


class ClipboardError(Exception):
    """The system clipboard could not accept the prompt."""


_LANGUAGES = {
    ".py": "python", ".js": "javascript", ".jsx": "jsx", ".ts": "typescript",
    ".tsx": "tsx", ".json": "json", ".md": "markdown", ".html": "html",
    ".css": "css", ".sh": "bash", ".yml": "yaml", ".yaml": "yaml", ".toml": "toml",
    ".xml": "xml", ".rs": "rust", ".go": "go", ".c": "c", ".cpp": "cpp", ".java": "java",
}
_INVALID_XML = re.compile(r"[^\x09\x0a\x0d\x20-\ud7ff\ue000-\ufffd\U00010000-\U0010ffff]")
_BACKTICKS = re.compile(r"\x60+")


def _one_line(name: str) -> str:
    return name.replace("\r", r"\r").replace("\n", r"\n")


def _tree(root_name: str, paths: list[str]) -> str:
    children: dict[tuple[str, ...], set[str]] = defaultdict(set)
    for path in paths:
        parts = PurePosixPath(path).parts
        for index, name in enumerate(parts):
            children[parts[:index]].add(name)
    lines = [_one_line(root_name) + "/"]
    stack: list[tuple[tuple[str, ...], str, bool]] = []

    def push(parent: tuple[str, ...], prefix: str) -> None:
        ordered = sorted(children[parent], key=lambda name: (parent + (name,) not in children, name))
        for index in range(len(ordered) - 1, -1, -1):
            stack.append((parent + (ordered[index],), prefix, index == len(ordered) - 1))

    push((), "")
    while stack:
        parts, prefix, last = stack.pop()
        is_dir = parts in children
        lines.append(prefix + (chr(96) + "-- " if last else "|-- ") + _one_line(parts[-1]) + ("/" if is_dir else ""))
        if is_dir:
            push(parts, prefix + ("    " if last else "|   "))
    return "\n".join(lines)


def _xml(value: str, path: str, *, attribute: bool = False) -> str:
    invalid = _INVALID_XML.search(value)
    if invalid:
        raise PackingError(f"{path}: символ U+{ord(invalid[0]):04X} недопустим в XML 1.0. Выберите Markdown.")
    # XML parsers normalize literal CR; use a character reference to preserve CRLF.
    return quoteattr(value) if attribute else escape(value, {"\r": "&#13;"})


def _fenced(language: str, contents: str) -> str:
    longest = max((len(m[0]) for m in _BACKTICKS.finditer(contents)), default=0)
    fence = chr(96) * max(3, longest + 1)
    newline = "" if contents.endswith("\n") else "\n"
    return f"{fence}{language}\n{contents}{newline}{fence}"


def build_prompt(
    scan: ScanResult,
    selected_paths: Collection[str],
    config: AppConfig,
    include_tree: bool,
    model: ModelInfo,
) -> PackResult:
    paths = sorted(set(selected_paths))
    if not paths:
        raise PackingError("Не выбраны файлы для копирования.")
    if config.output_format not in ("xml", "markdown"):
        raise PackingError("Неизвестный формат промпта.")
    xml = config.output_format == "xml"
    blocks = []
    try:
        tokens = estimate_selected_tokens(scan, paths, model)
        cost = estimate_cost_usd(tokens, model)
        if include_tree:
            tree = _tree(scan.root.name or ".", paths)
            blocks.append("<tree>" + _xml(tree, "Дерево") + "</tree>" if xml else _fenced("text", tree))
        for path in paths:
            record = scan.files[path]
            if record.relative_path != path:
                raise PackingError(f"Несовпадение путей в результатах сканирования: {path}")
            source = read_scanned_source(scan.root, record)
            if xml:
                blocks.append(f"<file path={_xml(path, path, attribute=True)}>{_xml(source, path)}</file>")
            else:
                language = _LANGUAGES.get(PurePosixPath(path).suffix.lower(), "text")
                blocks.append(_fenced(language, f"# path: {_one_line(path)}\n{source}"))
    except (ScanError, PricingError) as exc:
        raise PackingError(str(exc)) from exc
    text = "<context>\n" + "\n".join(blocks) + "\n</context>" if xml else "\n\n".join(blocks)
    return PackResult(text, len(paths), tokens, cost)


def copy_to_clipboard(text: str) -> None:
    try:
        pyperclip.copy(text)
    except (pyperclip.PyperclipException, OSError, subprocess.SubprocessError, UnicodeError) as exc:
        guidance = " Для Linux установите wl-clipboard или xclip." if sys.platform.startswith("linux") else ""
        raise ClipboardError(f"Не удалось скопировать текст в буфер обмена.{guidance} {exc}") from exc

