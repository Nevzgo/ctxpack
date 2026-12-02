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
import subprocess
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
_EXCLUDED = frozenset({
    ".git", "node_modules", "venv", ".venv", "__pycache__", ".idea", ".vscode", "dist", "build",
    ".eggs", ".pytest_cache", ".mypy_cache", ".ruff_cache",
})
_PRESET_FILE = ".ctxpack_presets.json"


def is_permanently_excluded(name: str, *, directory: bool) -> bool:
    """Return True for paths that no ignore setting is allowed to bring back.

    ``*.egg-info`` matches a directory basename only, at any depth. A source file
    whose name merely contains the substring ``egg-info`` is not excluded.
    """
    if directory and (name in _EXCLUDED or fnmatch.fnmatchcase(name, "*.egg-info")):
        return True
    return not directory and name == _PRESET_FILE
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


@dataclass(frozen=True)
class GitStatus:
    """Changed paths from `git status`, or an explanation when Git cannot answer."""

    available: bool
    paths: tuple[str, ...]
    detail: str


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
                    if not (is_dir or stat.S_ISREG(mode)) or is_permanently_excluded(path.name, directory=is_dir):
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


def count_ordinary_tokens(text: str, encoding_name: EncodingName) -> int:
    if not isinstance(text, str):
        raise ScanError("Токенизатор принимает только текст.")
    try:
        return len(_encoding(encoding_name).encode_ordinary(text))
    except (UnicodeEncodeError, ValueError, RuntimeError, RecursionError, MemoryError) as exc:
        raise ScanError(f"Не удалось посчитать токены: {exc}") from exc


def scale_base_tokens(base_tokens: int, model: ModelInfo) -> int:
    # Integer percentages avoid rounding up an exact integer due to float multiplication.
    if type(base_tokens) is not int or base_tokens < 0:
        raise ScanError("Некорректное число базовых токенов.")
    factor = {"anthropic": 112, "google": 105, "deepseek": 105}.get(model.provider.lower(), 100)
    try:
        scaled = math.ceil(base_tokens * factor / 100)
    except (OverflowError, ValueError) as exc:
        raise ScanError("Слишком большое число токенов.") from exc
    return scaled


def estimate_file_tokens(record: FileRecord, model: ModelInfo, base_override: int | None = None) -> int:
    base = record.base_tokens if base_override is None else base_override
    return scale_base_tokens(base, model)


def estimate_selected_tokens(
    scan: ScanResult,
    selected_paths: Collection[str],
    model: ModelInfo,
    base_overrides: Collection[tuple[str, int]] | dict[str, int] | None = None,
) -> int:
    if scan.encoding_name != encoding_for_model(model):
        raise ScanError("Кодировка сканирования не соответствует модели. Обновите список файлов.")
    overrides = dict(base_overrides or ())
    try:
        return sum(
            estimate_file_tokens(scan.files[path], model, overrides.get(path))
            for path in set(selected_paths)
        )
    except KeyError as exc:
        raise ScanError(f"Файл отсутствует в результатах сканирования: {exc}") from exc


def context_percent(tokens: int, context_length: int) -> float:
    """Return a finite non-negative percentage. Values above 100 mean the window is exceeded."""
    if type(tokens) is not int or isinstance(tokens, bool) or type(context_length) is not int or isinstance(context_length, bool):
        return 0.0
    if tokens <= 0 or context_length <= 0:
        return 0.0
    try:
        percent = tokens * 100 / context_length
    except (OverflowError, ZeroDivisionError):
        return 100.0
    if not math.isfinite(percent) or percent < 0:
        return 0.0
    return percent


def parse_git_porcelain_z(payload: bytes) -> tuple[str, ...]:
    """Return current paths for modified, staged, and untracked porcelain records.

    With ``-z``, a rename or copy is ``XY new\\0old\\0``. Deletions and ignored
    records are omitted because those paths are not selectable sources.
    """
    paths: list[str] = []
    parts = payload.split(b"\0")
    index = 0
    while index < len(parts):
        raw = parts[index]
        index += 1
        if not raw:
            continue
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            continue
        if len(text) < 4 or text[2] != " ":
            continue
        status, path = text[:2], text[3:]
        if status[0] in "RC":
            index += 1
        if not path or path.endswith("/") or status == "!!" or status[1] == "D" or status[0] == "D":
            continue
        if path.startswith(("/", "\\")) or "\x00" in path:
            continue
        normalized = path.replace("\\", "/")
        parts_of_path = normalized.split("/")
        if any(part in ("", ".", "..") for part in parts_of_path):
            continue
        paths.append(normalized)
    return tuple(dict.fromkeys(paths))


def _git_status(root: Path) -> subprocess.CompletedProcess[bytes]:
    env = os.environ.copy()
    env["LC_ALL"] = "C"
    env["LANG"] = "C"
    base = ["status", "--porcelain", "-z", "--untracked-files=all"]
    commands = (["git", "--no-optional-locks", *base], ["git", *base])
    completed: subprocess.CompletedProcess[bytes] | None = None
    for command in commands:
        completed = subprocess.run(
            command,
            cwd=root,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=8,
            check=False,
        )
        if completed.returncode != 129:
            return completed
    assert completed is not None
    return completed


def _git_prefix(root: Path) -> str:
    """Directory of ``root`` inside its repository, with a trailing slash. Empty at the repo root."""
    env = os.environ.copy()
    env["LC_ALL"] = "C"
    env["LANG"] = "C"
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "--show-prefix"],
            cwd=root,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=8,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    if completed.returncode != 0:
        return ""
    text = completed.stdout.decode("utf-8", "replace").replace("\\", "/").strip()
    if not text:
        return ""
    if not text.endswith("/"):
        text += "/"
    if any(part in ("", ".", "..") for part in text.split("/")[:-1]):
        return ""
    return text


def _path_in_scan(root: Path, path: str, prefix: str) -> str | None:
    """Map a Git path onto a regular file relative to the scanned project."""
    normalized = path.replace("\\", "/")
    options = []
    if prefix and normalized.startswith(prefix):
        options.append(normalized[len(prefix):])
    options.append(normalized)
    seen: set[str] = set()
    for option in options:
        if option in seen:
            continue
        seen.add(option)
        if not option or option.endswith("/") or option.startswith(("/", "\\")):
            continue
        parts = option.split("/")
        if any(part in ("", ".", "..") for part in parts):
            continue
        try:
            if (root / option).is_file():
                return option
        except OSError:
            continue
    return None


def expand_git_impact(
    changed: Collection[str],
    edges: Collection[tuple[str, str]],
    included: Collection[str],
) -> tuple[str, ...]:
    """Changed files plus one hop of imports in both directions.

    An edge ``(source, target)`` means ``source`` imports ``target``. Neighbors of
    the newly added files are not followed.
    """
    included_set = set(included)
    base = {path for path in changed if path in included_set}
    selected = set(base)
    for source, target in edges:
        if source in base and target in included_set:
            selected.add(target)
        if target in base and source in included_set:
            selected.add(source)
    return tuple(sorted(selected))


def git_changed_files(root: Path) -> GitStatus:
    """Run git status in ``root``. Never raises for a missing binary, a non-repo, or an empty diff.

    Paths are relative to ``root`` even when that directory is nested inside a larger
    repository. Deleted paths and files outside the scanned directory are omitted.
    """
    try:
        completed = _git_status(root)
    except FileNotFoundError:
        return GitStatus(False, (), "Команда git не найдена.")
    except (OSError, subprocess.SubprocessError) as exc:
        return GitStatus(False, (), f"Не удалось запустить git: {exc}")
    if completed.returncode != 0:
        error = completed.stderr.decode("utf-8", "replace").strip()
        lowered = error.lower()
        if completed.returncode == 128 and ("not a git repository" in lowered or "репозитор" in lowered):
            return GitStatus(False, (), "Каталог не является Git-репозиторием.")
        detail = error.splitlines()[0] if error else f"git завершился с кодом {completed.returncode}"
        return GitStatus(False, (), f"Git не вернул список изменений. {detail}")
    reported = parse_git_porcelain_z(completed.stdout)
    if not reported:
        return GitStatus(True, (), "В Git нет изменённых файлов.")
    prefix = _git_prefix(root)
    paths = tuple(dict.fromkeys(
        project_path for path in reported if (project_path := _path_in_scan(root, path, prefix)) is not None
    ))
    if not paths:
        return GitStatus(True, (), "В текущем каталоге нет изменённых файлов Git.")
    return GitStatus(True, paths, "")
