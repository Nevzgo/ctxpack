"""Project traversal, checked source reads, and offline tiktoken accounting."""

from __future__ import annotations

import base64
import fnmatch
import gzip
import hashlib
import json
import math
import os
import stat
from collections.abc import Collection, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from importlib.resources import files
from pathlib import Path
from typing import BinaryIO, Literal

import tiktoken

from .config import AppConfig
from .pricing import ModelInfo


EncodingName = Literal["cl100k_base", "o200k_base"]
_EXCLUDED = frozenset({".git", "node_modules", "venv", ".venv", "__pycache__", ".idea", ".vscode", "dist", "build"})
_Stamp = tuple[int, int, int, int, int]
_CacheKey = tuple[str, _Stamp, EncodingName]


@dataclass(frozen=True)
class FileRecord:
    relative_path: str
    absolute_path: Path
    size_bytes: int
    mtime_ns: int
    base_tokens: int


@dataclass(frozen=True)
class ScanResult:
    root: Path
    encoding_name: EncodingName
    files: dict[str, FileRecord]
    warnings: tuple[str, ...]


class ScanError(Exception):
    """The project or a particular source file could not be read consistently."""


@lru_cache(maxsize=2)
def _encoding(name: EncodingName) -> tiktoken.Encoding:
    """Load the upstream BPE table and its constructor metadata without network I/O."""
    if name not in ("cl100k_base", "o200k_base"):
        raise ScanError(f"Неизвестная кодировка токенизатора: {name}")
    try:
        with files("ctxpack").joinpath("data", f"{name}.gz").open("rb") as resource:
            with gzip.GzipFile(fileobj=resource) as stream:
                header = json.loads(stream.readline())
                table = stream.read()
        if hashlib.sha256(table).hexdigest() != header["sha256"]:
            raise ValueError("Нарушена целостность словаря.")
        ranks = {}
        for line in table.splitlines():
            token, rank = line.split()
            ranks[base64.b64decode(token, validate=True)] = int(rank)
        return tiktoken.Encoding(name, pat_str=header["pat_str"], mergeable_ranks=ranks,
                                 special_tokens=header["special_tokens"])
    except (OSError, ValueError, EOFError, KeyError, TypeError, RuntimeError) as exc:
        raise ScanError(f"Не удалось загрузить словарь {name}: {exc}") from exc


@dataclass(frozen=True)
class _Rule:
    parts: tuple[str, ...]
    basename_only: bool
    directory_only: bool
    exclude: bool

    def matches(self, parts: tuple[str, ...], directory: bool) -> bool:
        if self.directory_only and not directory:
            return False
        if self.basename_only:
            return fnmatch.fnmatchcase(parts[-1], self.parts[0])
        return _match_parts(parts, self.parts)


@lru_cache(maxsize=8192)
def _match_parts(parts: tuple[str, ...], pattern: tuple[str, ...]) -> bool:
    if not pattern:
        return not parts
    if pattern[0] == "**":
        if len(pattern) == 1:
            return bool(parts)
        return any(_match_parts(parts[i:], pattern[1:]) for i in range(len(parts) + 1))
    return bool(parts and fnmatch.fnmatchcase(parts[0], pattern[0]) and _match_parts(parts[1:], pattern[1:]))


def _rules(lines: Collection[str]) -> list[_Rule]:
    result = []
    for line in lines:
        pattern = line.strip()
        if not pattern or pattern.startswith("#"):
            continue
        exclude = not pattern.startswith("!")
        if not exclude:
            pattern = pattern[1:]
        if pattern.startswith((r"\!", r"\#")):
            pattern = pattern[1:]
        anchored = pattern.startswith("/")
        directory = pattern.endswith("/")
        pattern = pattern.strip("/")
        if pattern:
            result.append(_Rule(tuple(pattern.split("/")), "/" not in pattern and not anchored, directory, exclude))
    return result


def _stamp(info: os.stat_result) -> _Stamp:
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _changed(relative: str) -> ScanError:
    return ScanError(f"{relative}: файл изменился после сканирования. Обновите список файлов и повторите попытку.")


@contextmanager
def _open_source(root: Path, relative: str) -> Iterator[BinaryIO]:
    """Open a regular file without following links; verify its identity again on exit."""
    path = root / relative
    if not relative or path == root or not path.is_relative_to(root) or path.relative_to(root).as_posix() != relative:
        raise ScanError(f"Недопустимый путь в проекте: {relative!r}")
    if ".." in path.relative_to(root).parts or path.resolve(strict=True) != path:
        raise ScanError(f"Путь выходит за границы проекта или содержит ссылку: {relative!r}")
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NONBLOCK", 0)
    if os.open in os.supports_dir_fd and hasattr(os, "O_NOFOLLOW"):
        # Anchor every component to an open parent, including during a concurrent rename.
        directory_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
        parent = os.open(root, directory_flags)
        try:
            for component in path.relative_to(root).parts[:-1]:
                child = os.open(component, directory_flags, dir_fd=parent)
                os.close(parent)
                parent = child
            fd = os.open(path.name, flags | os.O_NOFOLLOW, dir_fd=parent)
        finally:
            os.close(parent)
    else:
        fd = os.open(path, flags)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode):
            raise ScanError(f"Путь не является обычным файлом: {relative}")
        if path.resolve(strict=True) != path or _stamp(path.lstat()) != _stamp(info):
            raise _changed(relative)
        yield stream
        if path.resolve(strict=True) != path or _stamp(path.lstat()) != _stamp(info):
            raise _changed(relative)


def read_scanned_source(root: Path, record: FileRecord) -> str:
    """Read exactly the file described by a scan, preserving its original line endings."""
    relative = record.relative_path
    if root / relative != record.absolute_path:
        raise ScanError(f"Несовпадение путей файла: {relative}")
    try:
        with _open_source(root, relative) as stream:
            info = os.fstat(stream.fileno())
            if (info.st_size, info.st_mtime_ns) != (record.size_bytes, record.mtime_ns):
                raise _changed(relative)
            sample = stream.read(1024)
            if b"\x00" in sample:
                raise ScanError(f"Файл содержит двоичные данные: {relative}")
            return (sample + stream.read()).decode("utf-8")
    except (OSError, UnicodeError, RuntimeError, ValueError) as exc:
        raise ScanError(f"Не удалось прочитать {relative}: {exc}") from exc


class ProjectScanner:
    def __init__(self, root: Path, config: AppConfig) -> None:
        try:
            self.root = root.expanduser().resolve(strict=True)
            if not self.root.is_dir() or not os.access(self.root, os.R_OK | os.X_OK):
                raise ScanError(f"Каталог недоступен для чтения: {self.root}")
        except (OSError, RuntimeError, ValueError) as exc:
            raise ScanError(f"Не удалось открыть каталог {root}: {exc}") from exc
        self.config = config
        self._counts: dict[_CacheKey, int] = {}

    def _ignore_rules(self, warnings: list[str]) -> list[_Rule]:
        rules: list[_Rule] = []
        if self.config.respect_gitignore:
            try:
                with _open_source(self.root, ".gitignore") as stream:
                    contents = stream.read().decode("utf-8-sig")
                if "\x00" in contents:
                    raise ValueError("Обнаружены двоичные данные.")
                rules = _rules(contents.splitlines())
            except FileNotFoundError:
                rules = []
            except (OSError, ValueError, ScanError, RuntimeError) as exc:
                warnings.append(f"Не удалось применить .gitignore: {exc}")
        return rules + _rules(self.config.custom_ignore.split(","))

    def scan(self, encoding_name: EncodingName = "cl100k_base") -> ScanResult:
        encoding = _encoding(encoding_name)
        warnings: list[str] = []
        rules = self._ignore_rules(warnings)
        records: dict[str, FileRecord] = {}
        stamps: dict[str, _Stamp] = {}
        directories = [self.root]
        while directories:
            directory = directories.pop()
            try:
                if directory.resolve(strict=True) != directory:
                    raise ScanError(f"Каталог заменён ссылкой: {directory}")
                entries = sorted(directory.iterdir(), key=lambda p: p.name)
            except (OSError, RuntimeError, ScanError) as exc:
                if directory == self.root:
                    raise ScanError(f"Не удалось прочитать каталог {directory}: {exc}") from exc
                warnings.append(f"Не удалось прочитать каталог {directory.relative_to(self.root)}: {exc}")
                continue
            children = []
            for path in entries:
                local = path.relative_to(self.root)
                relative = local.as_posix()
                try:
                    mode = path.lstat().st_mode
                    is_dir = stat.S_ISDIR(mode)
                    if not (is_dir or stat.S_ISREG(mode)) or (is_dir and path.name in _EXCLUDED):
                        continue
                    if next((r.exclude for r in reversed(rules) if r.matches(local.parts, is_dir)), False):
                        continue
                    if is_dir:
                        children.append(path)
                        continue
                    with _open_source(self.root, relative) as stream:
                        info = os.fstat(stream.fileno())
                        stamp = _stamp(info)
                        key = (relative, stamp, encoding_name)
                        count = self._counts.get(key)
                        if count is None:
                            sample = stream.read(1024)
                            if b"\x00" in sample:
                                continue
                            source = (sample + stream.read()).decode("utf-8")
                            count = len(encoding.encode_ordinary(source))
                    self._counts[key] = count
                    stamps[relative] = stamp
                    records[relative] = FileRecord(relative, path, info.st_size, info.st_mtime_ns, count)
                except (OSError, ValueError, RuntimeError, ScanError, OverflowError) as exc:
                    warnings.append(f"Пропущен файл {relative}: {exc}")
            directories.extend(reversed(children))
        self._counts = {k: v for k, v in self._counts.items() if stamps.get(k[0]) == k[1]}
        return ScanResult(self.root, encoding_name, dict(sorted(records.items())), tuple(warnings))

    def read_source(self, record: FileRecord) -> str:
        return read_scanned_source(self.root, record)


def encoding_for_model(model: ModelInfo) -> EncodingName:
    if model.provider.lower() != "openai":
        return "cl100k_base"
    try:
        known = tiktoken.encoding_name_for_model(model.id.split("/", 1)[-1])
    except KeyError:
        known = "o200k_base"
    return "cl100k_base" if known == "cl100k_base" else "o200k_base"


def estimate_file_tokens(record: FileRecord, model: ModelInfo) -> int:
    # Integer percentages avoid rounding up an exact integer due to float multiplication.
    factor = {"anthropic": 112, "google": 105, "deepseek": 105}.get(model.provider.lower(), 100)
    return math.ceil(record.base_tokens * factor / 100)


def estimate_selected_tokens(scan: ScanResult, selected_paths: Collection[str], model: ModelInfo) -> int:
    if scan.encoding_name != encoding_for_model(model):
        raise ScanError("Кодировка сканирования не соответствует модели. Обновите список файлов.")
    try:
        return sum(estimate_file_tokens(scan.files[path], model) for path in set(selected_paths))
    except KeyError as exc:
        raise ScanError(f"Файл отсутствует в результатах сканирования: {exc}") from exc
