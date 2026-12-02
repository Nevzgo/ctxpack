"""Deterministic prompt formatting, skeleton compression, and clipboard integration."""

from __future__ import annotations

import ast
import re
import subprocess
import sys
from collections import defaultdict
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Literal
from xml.sax.saxutils import escape, quoteattr

import pyperclip

from .config import AppConfig
from .pricing import ModelInfo, PricingError, estimate_cost_usd
from .scanner import (
    EncodingName,
    ScanError,
    ScanResult,
    count_ordinary_tokens,
    read_scanned_source,
    scale_base_tokens,
)
from .secrets import SecretFinding, apply_redactions, find_secrets


@dataclass(frozen=True)
class PackResult:
    """Packed prompt. ``estimated_tokens`` is the exact tiktoken count of ``text``.

    ``estimated_cost_usd`` applies the model's provider calibration to that count.
    """

    text: str
    file_count: int
    estimated_tokens: int
    estimated_cost_usd: float


@dataclass(frozen=True)
class PromptInspection:
    """Rendered file snapshot used by both preview and clipboard."""

    scan: ScanResult
    config: AppConfig
    model: ModelInfo
    paths: tuple[str, ...]
    rendered: tuple[tuple[str, str], ...]
    findings: tuple[SecretFinding, ...]
    include_tree: bool


@dataclass(frozen=True)
class PreparedPrompt:
    text: str
    file_count: int
    token_count: int
    billed_tokens: int
    estimated_cost_usd: float
    secret_findings: tuple[SecretFinding, ...]
    output_format: str
    encoding_name: str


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


_C_LIKE = {
    ".js", ".jsx", ".mjs", ".cjs", ".ts", ".tsx", ".java", ".c", ".h", ".cpp", ".hpp",
    ".cc", ".hh", ".cs", ".go", ".rs", ".css", ".scss", ".php", ".kt", ".kts", ".swift",
    ".scala", ".m", ".mm", ".vue", ".svelte",
}
_HASH_CODE = {".sh", ".bash", ".zsh", ".rb", ".pl", ".r", ".toml", ".yml", ".yaml"}


def collapse_blank_lines(text: str) -> str:
    """Reduce runs of whitespace-only lines to a single blank line."""
    if not text:
        return text
    lines = text.splitlines(keepends=True)
    kept: list[str] = []
    blanks = 0
    for line in lines:
        ending = ""
        body = line
        if line.endswith("\r\n"):
            ending, body = "\r\n", line[:-2]
        elif line.endswith("\n"):
            ending, body = "\n", line[:-1]
        elif line.endswith("\r"):
            ending, body = "\r", line[:-1]
        if body.strip(" \t") == "":
            blanks += 1
            if blanks <= 1:
                kept.append(ending or "\n")
            continue
        blanks = 0
        kept.append(line)
    return "".join(kept)


def _rstrip_lines(text: str) -> str:
    lines = text.splitlines(keepends=True)
    result: list[str] = []
    for line in lines:
        ending = ""
        body = line
        if line.endswith("\r\n"):
            ending, body = "\r\n", line[:-2]
        elif line.endswith("\n"):
            ending, body = "\n", line[:-1]
        elif line.endswith("\r"):
            ending, body = "\r", line[:-1]
        result.append(body.rstrip(" \t") + ending)
    return "".join(result)


def _strip_hash_comments(source: str) -> str:
    lines = source.splitlines(keepends=True)
    result: list[str] = []
    for line in lines:
        ending = ""
        body = line
        if line.endswith("\r\n"):
            ending, body = "\r\n", line[:-2]
        elif line.endswith("\n"):
            ending, body = "\n", line[:-1]
        elif line.endswith("\r"):
            ending, body = "\r", line[:-1]
        quote: str | None = None
        escaped = False
        cut = None
        for index, char in enumerate(body):
            if quote is not None:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == quote:
                    quote = None
                continue
            if char in {"'", '"'}:
                quote = char
                continue
            if char == "#":
                cut = index
                break
        if cut is not None:
            body = body[:cut].rstrip(" \t")
        result.append(body + ending)
    return "".join(result)


def _strip_c_comments(source: str) -> str:
    out: list[str] = []
    index = 0
    length = len(source)
    quote: str | None = None
    while index < length:
        char = source[index]
        nxt = source[index + 1] if index + 1 < length else ""
        if quote is not None:
            out.append(char)
            if char == "\\" and quote != "`" and nxt:
                out.append(nxt)
                index += 2
                continue
            if char == quote:
                quote = None
            index += 1
            continue
        if char in {"'", '"', "`"}:
            quote = char
            out.append(char)
            index += 1
            continue
        if char == "/" and nxt == "/":
            index += 2
            while index < length and source[index] not in "\r\n":
                index += 1
            continue
        if char == "/" and nxt == "*":
            index += 2
            while index + 1 < length and not (source[index] == "*" and source[index + 1] == "/"):
                if source[index] in "\r\n":
                    out.append(source[index])
                index += 1
            index = min(length, index + 2)
            continue
        out.append(char)
        index += 1
    return "".join(out)


def _is_docstring(statement: ast.stmt) -> bool:
    return (
        isinstance(statement, ast.Expr)
        and isinstance(statement.value, ast.Constant)
        and isinstance(statement.value.value, str)
    )


def _is_placeholder(statement: ast.stmt) -> bool:
    if isinstance(statement, ast.Pass):
        return True
    return (
        isinstance(statement, ast.Expr)
        and isinstance(statement.value, ast.Constant)
        and statement.value.value is Ellipsis
    )


class _Skeletonizer(ast.NodeTransformer):
    """Drop function implementations but keep signatures, annotations, and nested defs."""

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.FunctionDef:
        return self._function(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AsyncFunctionDef:
        return self._function(node)

    def _function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> ast.FunctionDef | ast.AsyncFunctionDef:
        body = list(node.body)
        docstring = body.pop(0) if body and _is_docstring(body[0]) else None
        kept: list[ast.stmt] = []
        dropped = False
        for statement in body:
            if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                kept.append(self.visit(statement))
            elif not _is_placeholder(statement):
                dropped = True
        replacement: list[ast.stmt] = []
        if docstring is not None:
            replacement.append(docstring)
        replacement.extend(kept)
        if dropped or not kept:
            replacement.append(ast.Expr(value=ast.Constant(value=Ellipsis)))
        node.body = replacement
        return node


def _leading_markers(source: str) -> str:
    markers: list[str] = []
    for line in source.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("#!") or (stripped.startswith("#") and "coding" in stripped):
            markers.append(stripped)
            continue
        break
    return "\n".join(markers)


def python_skeleton(source: str) -> str:
    """Replace function bodies with ``...``. Unparseable modules are returned unchanged."""
    try:
        tree = ast.parse(source.removeprefix("\ufeff"))
        tree = _Skeletonizer().visit(tree)
        ast.fix_missing_locations(tree)
        rendered = ast.unparse(tree)
    except (SyntaxError, ValueError, TypeError, RecursionError, MemoryError, OverflowError):
        return source
    markers = _leading_markers(source)
    if markers and not rendered.startswith(markers.splitlines()[0]):
        rendered = markers + "\n" + rendered
    if source.endswith(("\n", "\r")) and not rendered.endswith(("\n", "\r")):
        rendered += "\n"
    return rendered


def render_source(path: str, source: str, *, skeleton: bool, strip_empty: bool) -> str:
    """Apply the active compression options. Failures keep the original text."""
    text = source
    suffix = PurePosixPath(path).suffix.lower()
    if skeleton:
        try:
            if suffix == ".py":
                text = python_skeleton(text)
            elif suffix in _C_LIKE:
                text = collapse_blank_lines(_rstrip_lines(_strip_c_comments(text)))
            elif suffix in _HASH_CODE:
                text = collapse_blank_lines(_rstrip_lines(_strip_hash_comments(text)))
        except (RecursionError, MemoryError, ValueError):
            text = source
    if strip_empty:
        try:
            text = collapse_blank_lines(text)
        except (RecursionError, MemoryError):
            return source if not skeleton else text
    return text


def instruction_prefix(config: AppConfig, *, xml: bool) -> str:
    header = config.system_prefix.strip()
    if not header:
        return ""
    if xml:
        return "<instruction>" + _xml(header, "Инструкция") + "</instruction>"
    return header


def instruction_tokens(config: AppConfig, encoding_name: EncodingName, model: ModelInfo) -> int:
    try:
        block = instruction_prefix(config, xml=config.output_format == "xml")
    except PackingError:
        block = config.system_prefix.strip()
    if not block:
        return 0
    return scale_base_tokens(count_ordinary_tokens(block, encoding_name), model)


def _fenced(language: str, contents: str) -> str:
    longest = max((len(m[0]) for m in _BACKTICKS.finditer(contents)), default=0)
    fence = chr(96) * max(3, longest + 1)
    newline = "" if contents.endswith("\n") else "\n"
    return f"{fence}{language}\n{contents}{newline}{fence}"


def _assemble(
    scan: ScanResult,
    config: AppConfig,
    model: ModelInfo,
    paths: Sequence[str],
    rendered: Sequence[tuple[str, str]],
    include_tree: bool,
) -> tuple[str, int, int, float]:
    if config.output_format not in ("xml", "markdown"):
        raise PackingError("Неизвестный формат промпта.")
    xml = config.output_format == "xml"
    blocks: list[str] = []
    if include_tree:
        tree = _tree(scan.root.name or ".", list(paths))
        blocks.append("<tree>" + _xml(tree, "Дерево") + "</tree>" if xml else _fenced("text", tree))
    for path, source in rendered:
        if xml:
            blocks.append(f"<file path={_xml(path, path, attribute=True)}>{_xml(source, path)}</file>")
        else:
            language = _LANGUAGES.get(PurePosixPath(path).suffix.lower(), "text")
            blocks.append(_fenced(language, f"# path: {_one_line(path)}\n{source}"))
    text = "<context>\n" + "\n".join(blocks) + "\n</context>" if xml else "\n\n".join(blocks)
    header = instruction_prefix(config, xml=xml)
    if header:
        text = header + "\n" + text
    exact = count_ordinary_tokens(text, scan.encoding_name)
    billed = scale_base_tokens(exact, model)
    return text, exact, billed, estimate_cost_usd(billed, model)


def inspect_prompt(
    scan: ScanResult,
    selected_paths: Collection[str],
    config: AppConfig,
    include_tree: bool,
    model: ModelInfo,
    *,
    skeleton: bool = False,
    detect_secrets: bool = True,
) -> PromptInspection:
    """Read and compress the current selection. Detection uses that same rendered text."""
    paths = tuple(sorted(set(selected_paths)))
    if not paths:
        raise PackingError("Не выбраны файлы для копирования.")
    if config.output_format not in ("xml", "markdown"):
        raise PackingError("Неизвестный формат промпта.")
    rendered: list[tuple[str, str]] = []
    findings: list[SecretFinding] = []
    try:
        for path in paths:
            record = scan.files.get(path)
            if record is None or record.relative_path != path:
                raise PackingError(f"Файл отсутствует в результатах сканирования: {path}")
            source = render_source(
                path,
                read_scanned_source(scan.root, record),
                skeleton=skeleton,
                strip_empty=config.strip_empty_lines,
            )
            rendered.append((path, source))
            if detect_secrets:
                findings.extend(find_secrets(path, source))
    except ScanError as exc:
        raise PackingError(str(exc)) from exc
    ordered = tuple(sorted(findings, key=lambda item: (item.relative_path, item.line_number, item.start_offset, item.rule_name)))
    return PromptInspection(scan, config, model, paths, tuple(rendered), ordered, include_tree)


def finalize_prompt(inspection: PromptInspection, redaction: Literal["redact", "keep"]) -> PreparedPrompt:
    """Assemble the exact prompt for ``redaction`` without reading the files again."""
    if redaction not in ("redact", "keep"):
        raise PackingError("Неизвестное решение по секретам.")
    grouped: dict[str, list[SecretFinding]] = defaultdict(list)
    for finding in inspection.findings:
        grouped[finding.relative_path].append(finding)
    rendered = []
    for path, source in inspection.rendered:
        if redaction == "redact":
            source = apply_redactions(source, grouped.get(path, ()))
        rendered.append((path, source))
    try:
        text, exact, billed, cost = _assemble(
            inspection.scan, inspection.config, inspection.model, inspection.paths, rendered, inspection.include_tree,
        )
    except (ScanError, PricingError) as exc:
        raise PackingError(str(exc)) from exc
    return PreparedPrompt(
        text, len(inspection.paths), exact, billed, cost, inspection.findings,
        inspection.config.output_format, inspection.scan.encoding_name,
    )


def prepare_prompt(
    scan: ScanResult,
    selected_paths: Collection[str],
    config: AppConfig,
    include_tree: bool,
    model: ModelInfo,
    *,
    skeleton: bool = False,
    redaction: Literal["redact", "keep"] = "keep",
    detect_secrets: bool = True,
) -> PreparedPrompt:
    inspection = inspect_prompt(
        scan, selected_paths, config, include_tree, model, skeleton=skeleton, detect_secrets=detect_secrets,
    )
    return finalize_prompt(inspection, redaction)


def build_prompt(
    scan: ScanResult,
    selected_paths: Collection[str],
    config: AppConfig,
    include_tree: bool,
    model: ModelInfo,
    *,
    skeleton: bool = False,
    base_overrides: Mapping[str, int] | None = None,
) -> PackResult:
    """Backward-compatible packer. Token totals come from the final prompt text.

    ``base_overrides`` remains accepted so existing callers keep working. The packed
    text is tokenized directly, so those counts are not a second source of truth.
    """
    del base_overrides
    prepared = prepare_prompt(
        scan, selected_paths, config, include_tree, model, skeleton=skeleton, detect_secrets=False,
    )
    return PackResult(prepared.text, prepared.file_count, prepared.token_count, prepared.estimated_cost_usd)


def copy_to_clipboard(text: str) -> None:
    try:
        pyperclip.copy(text)
    except (pyperclip.PyperclipException, OSError, subprocess.SubprocessError, UnicodeError) as exc:
        guidance = " Для Linux установите wl-clipboard или xclip." if sys.platform.startswith("linux") else ""
        raise ClipboardError(f"Не удалось скопировать текст в буфер обмена.{guidance} {exc}") from exc

