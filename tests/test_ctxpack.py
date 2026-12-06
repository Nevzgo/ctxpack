"""Coverage for the flagship features, settings, and the edge cases found in the audit."""

from __future__ import annotations

import json
import logging
import os
import subprocess
from contextlib import contextmanager
import tempfile
import threading
import unittest
import urllib.request
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from rich.style import Style

from ctxpack.config import (
    DEFAULT_CONFIG, PROMPT_TEMPLATES, THEME_PRESETS, ConfigError, ConfigStore, PresetStore,
    appearance_dict, choose_contrast_text, theme_variables_for,
)
from ctxpack.graph import DependencyGraphData, GraphNode, GraphServer, GraphState, _render_page, build_dependency_graph
from ctxpack.packer import (
    ClipboardError, build_prompt, collapse_blank_lines, copy_to_clipboard, finalize_prompt, inspect_prompt,
    prepare_prompt, python_skeleton, render_source,
)
from ctxpack.pricing import ModelInfo, PricingService, estimate_cost_usd, format_dialog_cost, format_usd
from ctxpack.scanner import (
    ProjectScanner,
    context_percent,
    count_ordinary_tokens,
    expand_git_impact,
    git_changed_files,
    parse_git_porcelain_z,
    scale_base_tokens,
)
from ctxpack.secrets import REDACTION_MARKER, apply_redactions, find_secrets, is_placeholder_secret, mask_secret
from ctxpack.tui import (
    CtxPackApp,
    HelpModal,
    PresetsModal,
    PromptPreviewModal,
    SecretConfirmationModal,
    SettingsModal,
    _ProjectScreen,
    _ProjectTree,
    highlight_match,
    visible_tree_paths,
)

_MODEL = ModelInfo("anthropic/claude-3.7-sonnet", "Claude", "Anthropic", 3.0, 200_000, True)
_GIT_ENV = {
    **os.environ,
    "GIT_AUTHOR_NAME": "CtxPack",
    "GIT_AUTHOR_EMAIL": "ctxpack@example.com",
    "GIT_COMMITTER_NAME": "CtxPack",
    "GIT_COMMITTER_EMAIL": "ctxpack@example.com",
}


def _widget_text(widget: object) -> str:
    return str(getattr(widget, "_Static__content"))


def _workspace_temp() -> tempfile.TemporaryDirectory[str]:
    root = Path(__file__).resolve().parents[1]
    return tempfile.TemporaryDirectory(dir=root)


class MoneyTests(unittest.TestCase):
    def test_tiny_and_large_amounts(self) -> None:
        self.assertEqual(format_usd(0.0004), "$0.0004")
        self.assertEqual(format_usd(0.0753), "$0.0753")
        self.assertEqual(format_usd(12.5), "$12.50")
        self.assertEqual(format_usd(1_250_000.5), "$1,250,000.50")
        self.assertEqual(format_usd(0), "$0.00")
        self.assertEqual(format_usd(float("nan")), "—")

    def test_five_turn_dialog_rounds_the_repeated_context(self) -> None:
        self.assertEqual(format_dialog_cost(0.0753), "Chat (5 turns): ~$0.38")
        self.assertEqual(format_dialog_cost(0.0004), "Chat (5 turns): ~$0.0020")
        self.assertEqual(format_dialog_cost(12.5), "Chat (5 turns): ~$62.50")

    def test_context_percent_stays_finite(self) -> None:
        self.assertEqual(context_percent(0, 100), 0.0)
        self.assertEqual(context_percent(50, 0), 0.0)
        self.assertEqual(context_percent(250, 100), 250.0)
        self.assertEqual(context_percent(True, 100), 0.0)  # type: ignore[arg-type]
        self.assertEqual(min(max(context_percent(250, 100), 0.0), 100.0), 100.0)


class ConfigAndPresetTests(unittest.TestCase):
    def test_old_config_gains_safe_defaults(self) -> None:
        with _workspace_temp() as tmp:
            path = Path(tmp) / "config.json"
            path.write_text(json.dumps({
                "selected_model": "openai/gpt-4o-mini",
                "include_tree": "always",
                "output_format": "markdown",
                "respect_gitignore": False,
                "custom_ignore": "*.log",
                "price_warning_usd": 1.5,
            }), encoding="utf-8")
            loaded = ConfigStore(path).load()
        self.assertEqual(loaded.selected_model, "openai/gpt-4o-mini")
        self.assertEqual(loaded.system_prefix, "")
        self.assertFalse(loaded.strip_empty_lines)
        self.assertEqual(loaded.graph_theme, "obsidian")

    def test_invalid_new_fields_do_not_discard_the_rest(self) -> None:
        with _workspace_temp() as tmp:
            path = Path(tmp) / "config.json"
            path.write_text(json.dumps({
                "selected_model": "openai/gpt-4o-mini",
                "include_tree": "ask",
                "output_format": "xml",
                "respect_gitignore": True,
                "custom_ignore": "",
                "price_warning_usd": 0.2,
                "system_prefix": 12,
                "strip_empty_lines": "yes",
                "graph_theme": "neon",
            }), encoding="utf-8")
            loaded = ConfigStore(path).load()
        self.assertEqual(loaded.selected_model, "openai/gpt-4o-mini")
        self.assertEqual(loaded.system_prefix, "")
        self.assertFalse(loaded.strip_empty_lines)
        self.assertEqual(loaded.graph_theme, "obsidian")

    def test_prefix_is_capped_and_round_trips(self) -> None:
        with _workspace_temp() as tmp:
            store = ConfigStore(Path(tmp) / "config.json")
            config = replace(DEFAULT_CONFIG, system_prefix="Analyze this codebase and find bugs:",
                             strip_empty_lines=True, graph_theme="matrix")
            store.save(config)
            self.assertEqual(store.load(), config)
            huge = replace(DEFAULT_CONFIG, system_prefix="я" * 9000)
            store.save(huge)
            self.assertEqual(len(store.load().system_prefix), 8000)

    def test_corrupt_config_is_an_error_not_a_crash(self) -> None:
        with _workspace_temp() as tmp:
            path = Path(tmp) / "config.json"
            path.write_text("{", encoding="utf-8")
            with self.assertRaises(ConfigError):
                ConfigStore(path).load()

    def test_presets_round_trip_and_reject_unsafe_paths(self) -> None:
        with _workspace_temp() as tmp:
            root = Path(tmp)
            store = PresetStore(root)
            store.save({"Backend API": ("src/app.py", "src/../secret.py", "src//x.py"), "Ядро": ("core.py",)})
            loaded, warning = PresetStore(root).load()
        self.assertIsNone(warning)
        self.assertEqual(loaded["Backend API"], ("src/app.py",))
        self.assertEqual(loaded["Ядро"], ("core.py",))

    def test_corrupt_presets_return_empty(self) -> None:
        with _workspace_temp() as tmp:
            root = Path(tmp)
            (root / ".ctxpack_presets.json").write_text("{", encoding="utf-8")
            loaded, warning = PresetStore(root).load()
        self.assertEqual(loaded, {})
        self.assertIsNotNone(warning)

    def test_read_only_project_uses_the_user_directory(self) -> None:
        if os.geteuid() == 0:
            self.skipTest("root ignores directory mode bits")
        with _workspace_temp() as tmp:
            root = Path(tmp) / "project"
            home = Path(tmp) / "home"
            root.mkdir()
            home.mkdir()
            old = os.environ.get("HOME")
            os.environ["HOME"] = str(home)
            try:
                PresetStore(root).save({"Core Logic": ("core.py",)})
                root.chmod(0o555)
                try:
                    store = PresetStore(root)
                    loaded, _warning = store.load()
                    self.assertEqual(loaded["Core Logic"], ("core.py",))
                    store.save({"Core Logic": ("core.py", "extra.py")})
                    self.assertTrue(str(store.path).startswith(str(home)))
                    again, _warning = PresetStore(root).load()
                    self.assertEqual(again["Core Logic"], ("core.py", "extra.py"))
                finally:
                    root.chmod(0o755)
            finally:
                if old is None:
                    os.environ.pop("HOME", None)
                else:
                    os.environ["HOME"] = old


class CompressionTests(unittest.TestCase):
    def test_python_skeleton_keeps_signatures_and_docstrings(self) -> None:
        source = '''import os
from typing import Iterable

@decorator
class Box:
    """A box."""
    value: int

    def __init__(self, value: int) -> None:
        """Create."""
        self.value = value

    async def area(self, scale: int = 1) -> int:
        return self.value * scale

def outer():
    def inner(x: int) -> int:
        return x + 1
    return inner

def run(items: Iterable[int]) -> None:
    for item in items:
        print(item)
'''
        skeleton = python_skeleton(source)
        self.assertIn("import os", skeleton)
        self.assertIn('"""A box."""', skeleton)
        self.assertIn('"""Create."""', skeleton)
        self.assertIn("value: int", skeleton)
        self.assertIn("def __init__(self, value: int) -> None:", skeleton)
        self.assertIn("async def area(self, scale: int=1) -> int:", skeleton)
        self.assertIn("def inner(x: int) -> int:", skeleton)
        self.assertIn("@decorator", skeleton)
        self.assertNotIn("self.value * scale", skeleton)
        self.assertNotIn("x + 1", skeleton)
        self.assertNotIn("print(item)", skeleton)
        self.assertIn("...", skeleton)

    def test_syntax_error_does_not_raise(self) -> None:
        broken = "def f(:\n    return 1\n"
        self.assertEqual(python_skeleton(broken), broken)
        self.assertEqual(render_source("mod.py", broken, skeleton=True, strip_empty=False), broken)

    def test_other_code_loses_comments_not_strings(self) -> None:
        rendered = render_source(
            "app.js",
            'const url = "http://x"; // note\n/* hide */\nconst a = 1;\n\n\n',
            skeleton=True,
            strip_empty=False,
        )
        self.assertIn('const url = "http://x";', rendered)
        self.assertNotIn("note", rendered)
        self.assertNotIn("hide", rendered)
        self.assertNotIn("\n\n\n", rendered)
        yaml = render_source("a.yml", 'name: "a#b" # comment\n\n\nvalue: 1\n', skeleton=True, strip_empty=False)
        self.assertIn('"a#b"', yaml)
        self.assertNotIn("comment", yaml)

    def test_strip_empty_lines_collapses_runs_only(self) -> None:
        self.assertEqual(collapse_blank_lines("a\n\n\n\nb\n"), "a\n\nb\n")
        self.assertEqual(render_source("notes.md", "a\n\n\nb\n", skeleton=False, strip_empty=True), "a\n\nb\n")
        self.assertEqual(render_source("notes.md", "# keep\n\n\nbody\n", skeleton=True, strip_empty=False), "# keep\n\n\nbody\n")


class PromptAndGraphTests(unittest.TestCase):
    def _scan(self, root: Path):
        (root / "pkg" / "sub").mkdir(parents=True)
        (root / "pkg" / "__init__.py").write_text("", encoding="utf-8")
        (root / "pkg" / "parent.py").write_text("x = 1\n\n\n", encoding="utf-8")
        (root / "pkg" / "other.py").write_text("name = 1\n", encoding="utf-8")
        (root / "pkg" / "sub" / "local.py").write_text("thing = 1\n", encoding="utf-8")
        (root / "pkg" / "sub" / "mod.py").write_text(
            "from . import local\nfrom .local import thing\nfrom .. import parent\nfrom ..other import name\n\n"
            "def run(value: int) -> int:\n    return value + 1\n",
            encoding="utf-8",
        )
        (root / "app.js").write_text('export const n = 1; // drop\n', encoding="utf-8")
        (root / ".ctxpack_presets.json").write_text("{}\n", encoding="utf-8")
        return ProjectScanner(root, DEFAULT_CONFIG).scan("cl100k_base")

    def test_prompt_prefix_skeleton_and_blank_lines(self) -> None:
        with _workspace_temp() as tmp:
            scan = self._scan(Path(tmp))
            self.assertNotIn(".ctxpack_presets.json", scan.files)
            config = replace(
                DEFAULT_CONFIG,
                output_format="xml",
                system_prefix="Analyze this codebase and find bugs:",
                strip_empty_lines=True,
            )
            result = build_prompt(scan, ["pkg/parent.py", "pkg/sub/mod.py", "app.js"], config, False, _MODEL, skeleton=True)
        self.assertTrue(result.text.startswith("<instruction>Analyze this codebase and find bugs:</instruction>\n"))
        self.assertNotIn("value + 1", result.text)
        self.assertIn("def run(value: int) -&gt; int:", result.text)
        self.assertNotIn("// drop", result.text)
        self.assertNotIn("\n\n\n", result.text)
        self.assertGreater(result.estimated_tokens, 0)
        self.assertGreater(result.estimated_cost_usd, 0)

    def test_missing_path_is_a_packing_error(self) -> None:
        with _workspace_temp() as tmp:
            scan = self._scan(Path(tmp))
            from ctxpack.packer import PackingError
            with self.assertRaises(PackingError):
                build_prompt(scan, ["missing.py"], DEFAULT_CONFIG, False, _MODEL)

    def test_relative_imports_resolve_inside_the_package(self) -> None:
        with _workspace_temp() as tmp:
            scan = self._scan(Path(tmp))
            graph = build_dependency_graph(scan, _MODEL)
        edges = {(edge.source, edge.target) for edge in graph.edges}
        self.assertIn(("pkg/sub/mod.py", "pkg/sub/local.py"), edges)
        self.assertIn(("pkg/sub/mod.py", "pkg/parent.py"), edges)
        self.assertIn(("pkg/sub/mod.py", "pkg/other.py"), edges)

    def test_unreadable_file_does_not_discard_the_graph(self) -> None:
        with _workspace_temp() as tmp:
            root = Path(tmp)
            scan = self._scan(root)
            target = root / "pkg" / "sub" / "mod.py"
            target.chmod(0)
            try:
                if os.access(target, os.R_OK):
                    self.skipTest("process can still read mode 000")
                graph = build_dependency_graph(scan, _MODEL)
            finally:
                target.chmod(0o644)
        self.assertTrue(any(node.path == "pkg/parent.py" for node in graph.nodes))

    def test_graph_themes(self) -> None:
        matrix = _render_page("matrix")
        obsidian = _render_page("obsidian")
        self.assertIn(b'class="matrix"', matrix)
        self.assertIn(b"#020805", matrix)
        self.assertIn(b"#5dff9a", matrix)
        self.assertNotIn(b"__THEME__", matrix)
        self.assertIn(b'class="obsidian"', obsidian)
        self.assertIn(b"#bb94ff", obsidian)
        self.assertIn(b'class="obsidian"', _render_page("neon"))


class ScannerEdgeTests(unittest.TestCase):
    def test_empty_unicode_symlink_and_binary_do_not_crash(self) -> None:
        with _workspace_temp() as tmp:
            root = Path(tmp) / "project"
            outside = Path(tmp) / "outside"
            root.mkdir()
            outside.mkdir()
            (root / "empty").mkdir()
            (root / "ok.py").write_text("value = 'значение'\n", encoding="utf-8")
            (root / "bad.bin").write_bytes(b"\xff\xfe not utf-8")
            (root / "zero.bin").write_bytes(b"a\0b")
            (outside / "secret.py").write_text("secret = 1\n", encoding="utf-8")
            (root / "linked.py").symlink_to(outside / "secret.py")
            (root / "linked-dir").symlink_to(outside, target_is_directory=True)
            blocked = root / "blocked.py"
            blocked.write_text("hidden = 1\n", encoding="utf-8")
            blocked.chmod(0)
            try:
                scan = ProjectScanner(root, DEFAULT_CONFIG).scan("cl100k_base")
            finally:
                blocked.chmod(0o644)
        self.assertIn("ok.py", scan.files)
        self.assertNotIn("bad.bin", scan.files)
        self.assertNotIn("zero.bin", scan.files)
        self.assertNotIn("linked.py", scan.files)
        self.assertFalse(any(path.startswith("linked-dir/") for path in scan.files))
        if not os.access(blocked, os.R_OK):
            self.assertNotIn("blocked.py", scan.files)
        self.assertTrue(scan.warnings or "blocked.py" in scan.files)

    def test_porcelain_selects_current_paths_only(self) -> None:
        payload = b"R  renamed.py\0a file.py\0A  sub/new.py\0 M dirty.py\0D  gone.py\0?? fresh.py\0!! ignored.py\0?? dir/\0"
        self.assertEqual(parse_git_porcelain_z(payload), ("renamed.py", "sub/new.py", "dirty.py", "fresh.py"))

    def test_git_status_on_a_real_worktree(self) -> None:
        with _workspace_temp() as tmp:
            root = Path(tmp)
            subprocess.run(["git", "init"], cwd=root, check=True, capture_output=True)
            (root / "keep.py").write_text("keep = 1\n", encoding="utf-8")
            (root / "changed.py").write_text("value = 1\n", encoding="utf-8")
            subprocess.run(["git", "add", "keep.py", "changed.py"], cwd=root, check=True, capture_output=True)
            subprocess.run(["git", "commit", "-m", "init"], cwd=root, check=True, capture_output=True, env=_GIT_ENV)
            (root / "changed.py").write_text("value = 2\n", encoding="utf-8")
            (root / "fresh.py").write_text("fresh = 1\n", encoding="utf-8")
            (root / ".gitignore").write_text("ignored.py\n", encoding="utf-8")
            (root / "ignored.py").write_text("ignored = 1\n", encoding="utf-8")
            status = git_changed_files(root)
            plain = root / "not-a-repo"
            plain.mkdir()
            with _without_parent_repository(plain):
                not_repo = git_changed_files(plain)
        self.assertTrue(status.available)
        self.assertIn("changed.py", status.paths)
        self.assertIn("fresh.py", status.paths)
        self.assertNotIn("keep.py", status.paths)
        self.assertNotIn("ignored.py", status.paths)
        self.assertFalse(not_repo.available)
        self.assertIn("not a Git repository", not_repo.detail)

    def test_missing_git_binary(self) -> None:
        with patch("ctxpack.scanner.subprocess.run", side_effect=FileNotFoundError):
            status = git_changed_files(Path("."))
        self.assertFalse(status.available)
        self.assertIn("not found", status.detail)


class PricingResilienceTests(unittest.TestCase):
    def test_corrupt_cache_and_timeout_fall_back(self) -> None:
        with _workspace_temp() as tmp:
            cache = Path(tmp) / "cache.json"
            cache.write_text("{", encoding="utf-8")
            service = PricingService(cache)
            cached = service.load_cached_or_fallback()
            self.assertEqual(cached.source, "fallback")
            with patch("urllib.request.urlopen", side_effect=TimeoutError("timed out")):
                refreshed = service.refresh()
        self.assertEqual(refreshed.source, "fallback")
        self.assertIsNotNone(refreshed.error)
        self.assertTrue(any(model.id == _MODEL.id for model in refreshed.models))


class GraphServerTests(unittest.TestCase):
    def test_stop_returns_while_a_handler_is_in_a_callback(self) -> None:
        started = threading.Event()
        release = threading.Event()

        def toggle(path: str) -> GraphState:
            started.set()
            self.assertTrue(release.wait(3))
            return GraphState(frozenset({path}), 1, 0.0, "m", 10)

        graph = DependencyGraphData((GraphNode("a.py", 1),), ())
        empty = GraphState(frozenset(), 0, 0.0, "m", 10)
        server = GraphServer(graph, lambda: empty, toggle, toggle, "matrix")
        url = server.start()
        host = url.removeprefix("http://").rstrip("/")

        def post() -> None:
            request = urllib.request.Request(
                url + "toggle",
                data=b'{"path":"a.py"}',
                headers={"Content-Type": "application/json", "Origin": "http://" + host},
                method="POST",
            )
            try:
                urllib.request.urlopen(request, timeout=3).read()
            except OSError:
                pass

        worker = threading.Thread(target=post)
        worker.start()
        try:
            self.assertTrue(started.wait(2))
            stopper = threading.Thread(target=server.stop)
            stopper.start()
            release.set()
            stopper.join(3)
            self.assertFalse(stopper.is_alive())
        finally:
            release.set()
            server.stop()
            worker.join(3)


class FilterTests(unittest.TestCase):
    def test_visible_paths_keep_ancestors_and_ignore_case(self) -> None:
        paths = ["Alpha.py", "sub/beta.py", "sub/deep/c.py"]
        self.assertIsNone(visible_tree_paths(paths, "  "))
        visible = visible_tree_paths(paths, "SUB")
        self.assertIsNotNone(visible)
        assert visible is not None
        self.assertEqual(visible, {"sub", "sub/beta.py", "sub/deep", "sub/deep/c.py"})
        self.assertNotIn("Alpha.py", visible)
        self.assertIn("lph", highlight_match("Alpha.py", "lph").plain)


class InterfaceTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self._home = _workspace_temp()
        self._old_home = os.environ.get("HOME")
        os.environ["HOME"] = self._home.name
        self._stale = patch.object(PricingService, "is_stale", lambda self, snapshot: False)
        self._stale.start()

    async def asyncTearDown(self) -> None:
        self._stale.stop()
        if self._old_home is None:
            os.environ.pop("HOME", None)
        else:
            os.environ["HOME"] = self._old_home
        self._home.cleanup()

    def _project(self) -> Path:
        root = Path(self._home.name) / "project"
        (root / "sub").mkdir(parents=True)
        (root / "alpha.py").write_text("def alpha(value: int) -> int:\n    return value + 1\n", encoding="utf-8")
        (root / "sub" / "beta.py").write_text("beta = 1\n\n\n", encoding="utf-8")
        (root / "big.py").write_text(
            "def big() -> None:\n" + "".join(f"    value_{index} = {index}\n" for index in range(40)),
            encoding="utf-8",
        )
        return root

    async def _scan(self, app: CtxPackApp, pilot) -> None:
        for _ in range(200):
            if app.scan_result is not None or app._scan_error:
                break
            await pilot.pause(0.05)
        self.assertIsNotNone(app.scan_result, app._scan_error)

    async def test_keys_filter_git_skeleton_presets_and_graph_thread(self) -> None:
        root = self._project()
        subprocess.run(["git", "init"], cwd=root, check=True, capture_output=True)
        subprocess.run(["git", "add", "alpha.py", "sub/beta.py", "big.py"], cwd=root, check=True, capture_output=True)
        subprocess.run(["git", "commit", "-m", "init"], cwd=root, check=True, capture_output=True, env=_GIT_ENV)
        (root / "alpha.py").write_text(
            "def alpha(value: int) -> int:\n    return value + 2\n",
            encoding="utf-8",
        )
        (root / "fresh.py").write_text("fresh = 1\n", encoding="utf-8")
        store = ConfigStore(Path(self._home.name) / "config.json")
        app = CtxPackApp(root, store, DEFAULT_CONFIG, False)
        async with app.run_test(size=(110, 36)) as pilot:
            await self._scan(app, pilot)
            self.assertIn("d", {binding.key for binding in _ProjectScreen.BINDINGS})
            self.assertIn("slash", {binding.key for binding in _ProjectScreen.BINDINGS})
            self.assertIn("x", {binding.key for binding in _ProjectScreen.BINDINGS})
            self.assertIn("p", {binding.key for binding in _ProjectScreen.BINDINGS})
            dialog = _widget_text(app.query_one("#dialog-cost"))
            self.assertIn("Chat (5 turns)", dialog)
            full_big = app.scan_result.files["big.py"].base_tokens if app.scan_result else 0

            app._set_selection(["alpha.py", "sub/beta.py"])
            await pilot.press("slash")
            await pilot.pause()
            await pilot.press("a", "l", "p", "h", "a")
            await pilot.pause()
            self.assertIn("alpha.py", app._path_nodes, f"query={app._tree_query!r} files={list(app.scan_result.files) if app.scan_result else None}")
            self.assertNotIn("sub/beta.py", app._path_nodes)
            self.assertIn("sub/beta.py", app.selected_paths)
            await pilot.press("escape")
            await pilot.pause()
            self.assertIn("sub/beta.py", app._path_nodes)
            self.assertIn("alpha.py", app.selected_paths)
            self.assertIn("sub/beta.py", app.selected_paths)

            app._set_selection([])
            await pilot.press("d")
            for _ in range(100):
                if app.selected_paths:
                    break
                await pilot.pause(0.05)
            self.assertIn(
                "alpha.py",
                app.selected_paths,
                f"focused={type(app.focused).__name__ if app.focused else None} "
                f"query={app._tree_query!r} git={git_changed_files(app.root)} loading={app._git_loading}",
            )
            self.assertIn("fresh.py", app.selected_paths)
            self.assertNotIn("sub/beta.py", app.selected_paths)

            before = count_ordinary_tokens(Path(root, "big.py").read_text(encoding="utf-8"), "cl100k_base")
            await pilot.press("x")
            for _ in range(200):
                if app._transformed_base is not None and not app._transforming:
                    break
                await pilot.pause(0.05)
            self.assertIsNotNone(app._transformed_base)
            assert app._transformed_base is not None
            self.assertLess(app._transformed_base["big.py"], before)
            self.assertLess(app._transformed_base["big.py"], full_big)
            self.assertIn("Skeleton: on", _widget_text(app.query_one("#skeleton-status")))
            self.assertIn("Chat (5 turns): ~$", _widget_text(app.query_one("#dialog-cost")))

            app._set_selection(["alpha.py", "big.py"])
            await pilot.press("p")
            await pilot.pause()
            self.assertIsInstance(app.screen, PresetsModal)
            await pilot.press(*"Core Logic")
            await pilot.click("#save-preset")
            await pilot.pause()
            self.assertIn("Core Logic", json.loads((root / ".ctxpack_presets.json").read_text(encoding="utf-8"))["presets"])
            await pilot.click("#apply-preset")
            await pilot.pause()
            self.assertEqual(app.selected_paths, {"alpha.py", "big.py"})

            await pilot.press("s")
            await pilot.pause()
            self.assertIsNotNone(app.screen.query_one("#system-prefix"))
            self.assertIsNotNone(app.screen.query_one("#strip-empty"))
            self.assertIsNotNone(app.screen.query_one("#graph-theme"))
            await pilot.press("escape")
            await pilot.press("question_mark")
            await pilot.pause()
            help_text = " ".join(_widget_text(widget) for widget in app.screen.query("Static"))
            self.assertIn("X-Ray skeleton", help_text)
            self.assertIn("Selection presets", help_text)
            self.assertIn("Git-changed files", help_text)
            await pilot.press("escape")

            assert app.scan_result is not None
            app.graph_data = DependencyGraphData(
                tuple(GraphNode(path, 1) for path in app.scan_result.files), ()
            )
            app._set_selection([])
            finished: list[GraphState] = []

            def from_thread() -> None:
                finished.append(app.call_from_thread(app._toggle_graph_file, "fresh.py"))

            thread = threading.Thread(target=from_thread)
            thread.start()
            for _ in range(50):
                if finished:
                    break
                await pilot.pause(0.05)
            thread.join(2)
            self.assertIn("fresh.py", app.selected_paths)
            self.assertTrue(finished)
            await pilot.press("q")


def _fail_if_present(testcase: unittest.TestCase, secret: str, text: str) -> None:
    if secret and secret in text:
        testcase.fail("sensitive value leaked")


def _require_present(testcase: unittest.TestCase, secret: str, text: str) -> None:
    if secret not in text:
        testcase.fail("expected sensitive value to be preserved")


_OPENAI = "sk-proj-" + "Ab9kLm2Q" * 4
_ANTHROPIC = "sk-ant-api03-" + "Zx8cV7bN6m" * 3
_OPENROUTER = "sk-or-v1-" + "qW3eR5tY7u" * 3
_GITHUB = "ghp_" + "a1" * 18
_GITHUB_PAT = "github_pat_" + "ab12_" * 8
_AWS = "AKIA" + "0123456789ABCDEF"
_GOOGLE = "AIza" + "SyD3wX91kLm0Qp" * 2 + "2Qabcde"
_SLACK = "xoxb-" + "123456789012-" + "abcdefghijklmnop"
_TELEGRAM = "123456789:" + "A" * 35
_BEARER = "abcdefghijklmnopQRSTUV123456"
_PEM_BODY = "MIIE-super-secret-key-body-line"


def _git(root: Path, *args: str, env: dict[str, str] | None = None) -> None:
    subprocess.run(["git", *args], cwd=root, check=True, capture_output=True, env=env)


@contextmanager
def _without_parent_repository(directory: Path):
    """Stop Git from discovering a worktree above ``directory``."""
    key = "GIT_CEILING_DIRECTORIES"
    previous = os.environ.get(key)
    ceiling = str(directory.resolve().parent)
    os.environ[key] = ceiling if previous is None else f"{ceiling}{os.pathsep}{previous}"
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = previous


class SmartGitImpactTests(unittest.TestCase):
    def test_one_hop_both_directions_and_not_the_second_hop(self) -> None:
        changed = ["auth.py"]
        edges = [
            ("main.py", "auth.py"),
            ("auth.py", "database.py"),
            ("auth.py", "config.py"),
            ("database.py", "utils.py"),
        ]
        included = ["main.py", "auth.py", "database.py", "config.py", "utils.py"]
        self.assertEqual(
            set(expand_git_impact(changed, edges, included)),
            {"main.py", "auth.py", "database.py", "config.py"},
        )

    def test_circular_several_files_and_no_dependencies(self) -> None:
        self.assertEqual(
            set(expand_git_impact(["b.py"], [("a.py", "b.py"), ("b.py", "a.py"), ("a.py", "c.py")], ["a.py", "b.py", "c.py"])),
            {"a.py", "b.py"},
        )
        self.assertEqual(
            expand_git_impact(["a.py", "c.py"], [("a.py", "b.py")], ["a.py", "b.py", "c.py"]),
            ("a.py", "b.py", "c.py"),
        )
        self.assertEqual(expand_git_impact(["solo.py"], [], ["solo.py", "other.py"]), ("solo.py",))

    def test_excluded_and_deleted_paths_stay_out(self) -> None:
        included = ["auth.py", "main.py"]
        selected = expand_git_impact(
            ["auth.py", ".pytest_cache/x.py", "pkg.egg-info/PKG-INFO", "gone.py"],
            [("main.py", "auth.py"), ("auth.py", "utils.py"), (".pytest_cache/x.py", "main.py")],
            included,
        )
        self.assertEqual(set(selected), {"auth.py", "main.py"})

    def test_real_repository_statuses_spaces_unicode_and_nested_root(self) -> None:
        with _workspace_temp() as tmp:
            root = Path(tmp) / "repo"
            root.mkdir()
            nested = root / "nested dir"
            nested.mkdir()
            (root / "keep.py").write_text("keep = 1\n", encoding="utf-8")
            (root / "changed.py").write_text("value = 1\n", encoding="utf-8")
            (root / "gone.py").write_text("gone = 1\n", encoding="utf-8")
            (nested / "файл.py").write_text("ю = 1\n", encoding="utf-8")
            _git(root, "init")
            _git(root, "add", ".")
            _git(root, "commit", "-m", "init", env=_GIT_ENV)
            (root / "changed.py").write_text("value = 2\n", encoding="utf-8")
            (root / "staged.py").write_text("staged = 1\n", encoding="utf-8")
            _git(root, "add", "staged.py")
            (root / "my file.py").write_text("space = 1\n", encoding="utf-8")
            _git(root, "mv", "keep.py", "renamed file.py")
            _git(root, "rm", "gone.py")
            (nested / "файл.py").write_text("ю = 2\n", encoding="utf-8")
            (nested / "new file.py").write_text("new = 1\n", encoding="utf-8")
            status = git_changed_files(root)
            nested_status = git_changed_files(nested)
            plain = Path(tmp) / "not-a-repo"
            plain.mkdir()
            with _without_parent_repository(plain):
                missing = git_changed_files(plain)
        self.assertTrue(status.available)
        self.assertIn("changed.py", status.paths)
        self.assertIn("staged.py", status.paths)
        self.assertIn("my file.py", status.paths)
        self.assertIn("renamed file.py", status.paths)
        self.assertNotIn("keep.py", status.paths)
        self.assertNotIn("gone.py", status.paths)
        self.assertIn("nested dir/файл.py", status.paths)
        self.assertIn("nested dir/new file.py", status.paths)
        self.assertTrue(nested_status.available)
        self.assertEqual(set(nested_status.paths), {"файл.py", "new file.py"})
        self.assertFalse(missing.available)
        self.assertIn("not a Git repository", missing.detail)
        self.assertEqual(parse_git_porcelain_z("C  copy.py\0old.py\0".encode()), ("copy.py",))

    def test_lowercase_binding_is_not_the_impact_action(self) -> None:
        actions = {binding.key: binding.action for binding in _ProjectScreen.BINDINGS}
        self.assertEqual(actions["d"], "app.git_select")
        self.assertEqual(actions["D"], "app.git_impact")
        self.assertEqual(actions["shift+d"], "app.git_impact")
        self.assertNotEqual(actions["d"], actions["D"])


class ThemePresetTests(unittest.TestCase):
    def test_five_presets_default_and_contrast(self) -> None:
        self.assertEqual(set(THEME_PRESETS), {"obsidian", "cyberpunk", "catppuccin", "nord", "mono"})
        self.assertEqual(THEME_PRESETS["obsidian"], "#7c6af7")
        self.assertEqual(THEME_PRESETS["cyberpunk"], "#00f5d4")
        self.assertEqual(THEME_PRESETS["catppuccin"], "#cba6f7")
        self.assertEqual(THEME_PRESETS["nord"], "#88c0d0")
        self.assertEqual(THEME_PRESETS["mono"], "#e2e8f0")
        self.assertEqual(DEFAULT_CONFIG.ui_layout, "classic")
        self.assertEqual(DEFAULT_CONFIG.theme_preset, "obsidian")
        self.assertEqual(DEFAULT_CONFIG.accent_color, "#7c6af7")
        for accent in ("#00f5d4", "#e2e8f0", "#cba6f7", "#88c0d0"):
            chosen = choose_contrast_text(accent)
            other = "#ffffff" if chosen == "#0f1117" else "#0f1117"
            self.assertGreaterEqual(
                __import__("ctxpack.config", fromlist=["contrast_ratio"]).contrast_ratio(chosen, accent),
                __import__("ctxpack.config", fromlist=["contrast_ratio"]).contrast_ratio(other, accent),
            )
        self.assertEqual(choose_contrast_text("#00f5d4"), "#0f1117")
        self.assertEqual(choose_contrast_text("#e2e8f0"), "#0f1117")

    def test_old_config_manual_override_and_reset(self) -> None:
        with _workspace_temp() as tmp:
            path = Path(tmp) / "config.json"
            path.write_text(json.dumps({
                "selected_model": "openai/gpt-4o-mini",
                "include_tree": "always",
                "output_format": "markdown",
                "respect_gitignore": False,
                "custom_ignore": "*.log",
                "price_warning_usd": 1.5,
                "system_prefix": "Keep this instruction",
                "accent_color": "#ff6600",
            }), encoding="utf-8")
            loaded = ConfigStore(path).load()
            self.assertEqual(loaded.system_prefix, "Keep this instruction")
            self.assertEqual(loaded.accent_color, "#ff6600")
            self.assertEqual(loaded.theme_preset, "obsidian")
            self.assertTrue(loaded.redact_secrets)
            self.assertEqual(loaded.prompt_template, "none")
            self.assertEqual(loaded.ui_layout, "classic")
            custom = replace(loaded, theme_preset="custom", accent_color="#ff6600", prompt_template="bug_hunt",
                             system_prefix="Keep this instruction and more")
            ConfigStore(path).save(custom)
            again = ConfigStore(path).load()
            self.assertEqual(again.accent_color, "#ff6600")
            self.assertEqual(again.system_prefix, "Keep this instruction and more")
            self.assertNotEqual(again.accent_color, THEME_PRESETS["obsidian"])
            path.write_text(json.dumps({
                "selected_model": "openai/gpt-4o-mini",
                "include_tree": "ask",
                "output_format": "xml",
                "respect_gitignore": True,
                "custom_ignore": "",
                "price_warning_usd": 0.2,
                "theme_preset": "cyberpunk",
                "accent_color": "#ff6600",
                "prompt_template": "bug_hunt",
                "system_prefix": "Edited after the template",
            }), encoding="utf-8")
            preserved = ConfigStore(path).load()
            self.assertEqual(preserved.accent_color, "#ff6600")
            self.assertEqual(preserved.system_prefix, "Edited after the template")
            self.assertEqual(ConfigStore(path).reset(), DEFAULT_CONFIG)
            for bad in ("neon", 1, False):
                path.write_text(json.dumps({
                    "selected_model": "openai/gpt-4o-mini",
                    "include_tree": "ask",
                    "output_format": "xml",
                    "respect_gitignore": True,
                    "custom_ignore": "",
                    "price_warning_usd": 0.2,
                    "theme_preset": bad,
                }), encoding="utf-8")
                with self.assertRaises(ConfigError):
                    ConfigStore(path).load()
            path.write_text(json.dumps({
                "selected_model": "openai/gpt-4o-mini",
                "include_tree": "ask",
                "output_format": "xml",
                "respect_gitignore": True,
                "custom_ignore": "",
                "price_warning_usd": 0.2,
                "redact_secrets": "false",
            }), encoding="utf-8")
            with self.assertRaises(ConfigError):
                ConfigStore(path).load()

    def test_ui_layout_loads_validates_and_switches(self) -> None:
        self.assertEqual(DEFAULT_CONFIG.ui_layout, "classic")
        with _workspace_temp() as tmp:
            path = Path(tmp) / "config.json"
            path.write_text(json.dumps({
                "selected_model": "openai/gpt-4o-mini",
                "include_tree": "ask",
                "output_format": "xml",
                "respect_gitignore": True,
                "custom_ignore": "",
                "price_warning_usd": 0.2,
            }), encoding="utf-8")
            store = ConfigStore(path)
            loaded = store.load()
            self.assertEqual(loaded.ui_layout, "classic")
            store.save(replace(loaded, ui_layout="cards"))
            self.assertEqual(store.load().ui_layout, "cards")
            store.save(replace(store.load(), ui_layout="classic"))
            switched = store.load()
            self.assertEqual(switched.ui_layout, "classic")
            self.assertEqual(switched.selected_model, "openai/gpt-4o-mini")
            raw = json.loads(path.read_text(encoding="utf-8"))
            for bad in ("grid", False, 1):
                raw["ui_layout"] = bad
                path.write_text(json.dumps(raw), encoding="utf-8")
                with self.assertRaises(ConfigError):
                    store.load()

    def test_browser_appearance_follows_the_saved_accent(self) -> None:
        config = replace(DEFAULT_CONFIG, theme_preset="cyberpunk", accent_color="#00f5d4")
        graph = DependencyGraphData((GraphNode("a.py", 1),), ())
        server = GraphServer(graph, lambda: GraphState(frozenset(), 0, 0.0, "m", 10), lambda path: GraphState(frozenset(), 0, 0.0, "m", 10),
                              lambda path: GraphState(frozenset(), 0, 0.0, "m", 10), appearance=appearance_dict(config))
        page = server.page_bytes()
        self.assertIn(b"#00f5d4", page)
        self.assertIn(b"#071016", page)
        self.assertIn(b"#b8e9c3", page)
        variables = theme_variables_for(config)
        self.assertEqual(variables["ctx-accent"], "#00f5d4")
        self.assertEqual(variables["ctx-accent-text"], "#0f1117")
        self.assertEqual(variables["ctx-bg"], "#071016")


class SecretDetectionTests(unittest.TestCase):
    def _one(self, text: str, rule: str) -> None:
        findings = find_secrets("src/config.py", text)
        self.assertEqual(len(findings), 1, rule)
        self.assertEqual(findings[0].rule_name, rule)
        self.assertNotEqual(findings[0].masked_preview, text[findings[0].start_offset:findings[0].end_offset])
        _fail_if_present(self, text[findings[0].start_offset:findings[0].end_offset], findings[0].masked_preview)

    def test_known_signatures(self) -> None:
        samples = {
            "OpenAI API Key": f'token = "{_OPENAI}"',
            "Anthropic API Key": _ANTHROPIC,
            "OpenRouter API Key": _OPENROUTER,
            "GitHub Token": _GITHUB,
            "AWS Access Key": _AWS,
            "Google API Key": _GOOGLE,
            "Slack Token": _SLACK,
            "Telegram Bot Token": _TELEGRAM,
            "Bearer Token": f'Authorization: Bearer {_BEARER}',
        }
        for rule, text in samples.items():
            with self.subTest(rule=rule):
                self._one(text, rule)
        self._one(_GITHUB_PAT, "GitHub Token")
        for prefix in ("xoxa-", "xoxp-", "xoxr-", "xoxs-"):
            with self.subTest(prefix=prefix):
                self._one(prefix + "1234567890-abcdefghij", "Slack Token")
        self._one('headers = {"Authorization": "Bearer ' + _BEARER + '"}', "Bearer Token")
        pem = f"-----BEGIN RSA PRIVATE KEY-----\n{_PEM_BODY}\n-----END RSA PRIVATE KEY-----\n"
        findings = find_secrets("keys.pem", pem)
        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0].masked_preview, "[PRIVATE KEY BLOCK]")
        _fail_if_present(self, _PEM_BODY, findings[0].masked_preview)
        redacted = apply_redactions(pem, findings)
        _fail_if_present(self, _PEM_BODY, redacted)
        self.assertNotIn("BEGIN RSA PRIVATE KEY", redacted)
        self.assertIn(REDACTION_MARKER, redacted)
        self.assertNotIn("REDACTED_[REDACTED", redacted)
        self.assertEqual(find_secrets("docs.md", "Use a Bearer token in the documentation."), ())
        self.assertEqual(find_secrets("docs.md", "AKIA is not a full key"), ())

    def test_assignments_placeholders_overlap_and_lines(self) -> None:
        samples = [
            'PASSWORD = "very_secret_password"',
            'SECRET = "anothersecret"',
            'API_KEY = "real_api_key_value"',
            "export ACCESS_TOKEN=abcdef1234567890",
            'const JWT_SECRET = "supersecretvalue";',
            'readonly APP_PRIVATE_KEY = "supersecretvalue";',
            'DB_PASSWORD="database-secret"',
            'OPENAI_API_KEY = "not_a_provider_token"',
            'GITHUB_ACCESS_TOKEN = "github-token-value"',
            'PROD_DATABASE_URL = "postgres://user:password@host/db"',
            '"DATABASE_URL": "postgres://user:password@host/db"',
        ]
        for sample in samples:
            with self.subTest(sample=sample[:24]):
                findings = find_secrets("src/app.ts", sample)
                self.assertEqual(len(findings), 1)
                self.assertEqual(findings[0].rule_name, "Sensitive assignment")
        ignored = [
            'API_KEY="changeme"',
            'PASSWORD="example"',
            'SECRET="your_secret_here"',
            'ACCESS_TOKEN="xxx"',
            'PRIVATE_KEY="***"',
            "DATABASE_URL=None",
            "API_KEY=null",
            "SECRET=false",
            'PASSWORD="<your_password>"',
            'API_KEY="YOUR_API_KEY"',
            'SECRET="your-secret-here"',
            'API_KEY="placeholder"',
            'API_KEY="replace_me"',
            'API_KEY="example_token"',
            'API_KEY="dummy_value"',
            'API_KEY="test_value"',
            'PASSWORD="1234567"',
            'SECRETARY = "abcdefghijklmnop"',
        ]
        for sample in ignored:
            with self.subTest(sample=sample):
                self.assertEqual(find_secrets("src/app.py", sample), ())
                self.assertTrue(is_placeholder_secret(sample.split("=", 1)[-1].strip().strip("\"'")) or "1234567" in sample or "SECRETARY" in sample)
        mixed = f'OPENAI_API_KEY = "{_OPENAI}"'
        findings = find_secrets("src/config.py", mixed)
        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0].rule_name, "OpenAI API Key")
        line = 'PASSWORD="abcdefghij"; API_KEY="klmnopqrstuv"\n'
        both = find_secrets(".env", "\n" + line)
        self.assertEqual(len(both), 2)
        self.assertEqual(both[0].line_number, 2)
        redacted = apply_redactions("\n" + line, both)
        self.assertEqual(redacted.count(REDACTION_MARKER), 2)
        _fail_if_present(self, "abcdefghij", redacted)
        _fail_if_present(self, "klmnopqrstuv", redacted)
        self.assertIn('PASSWORD="', redacted)
        numbered = find_secrets("src/config.py", "\n\nAPI_KEY = \"real_api_key_value\"\n")
        self.assertEqual(numbered[0].line_number, 3)
        self.assertIn("src/config.py : line 3 — Sensitive assignment — ", __import__("ctxpack.secrets", fromlist=["format_finding"]).format_finding(numbered[0]))
        authentic = "sk-proj-" + "abcexampleXXXXXXXXXXXXXXXX"
        token_findings = find_secrets("a.py", authentic)
        self.assertEqual(len(token_findings), 1)
        self.assertFalse(is_placeholder_secret(authentic))

    def test_redaction_does_not_touch_files_logs_or_removed_skeletons(self) -> None:
        with _workspace_temp() as tmp:
            path = Path(tmp) / "config.py"
            original = f'API_KEY = "{_OPENAI}"\n\ndef run():\n    password = "supersecretvalue"\n    return password\n'
            path.write_text(original, encoding="utf-8")
            before = path.read_bytes()
            rendered = render_source("config.py", original, skeleton=True, strip_empty=False)
            findings = find_secrets("config.py", rendered)
            redacted = apply_redactions(rendered, findings)
            records: list[str] = []

            class _Handler(logging.Handler):
                def emit(self, record: logging.LogRecord) -> None:
                    records.append(record.getMessage())

            handler = _Handler()
            logger = logging.getLogger()
            logger.addHandler(handler)
            try:
                find_secrets("config.py", original)
            finally:
                logger.removeHandler(handler)
            self.assertEqual(path.read_bytes(), before)
        self.assertTrue(any(item.rule_name == "OpenAI API Key" for item in findings))
        self.assertFalse(any(item.rule_name == "Sensitive assignment" and "supersecretvalue" in rendered[item.start_offset:item.end_offset] for item in findings))
        _fail_if_present(self, _OPENAI, redacted)
        self.assertIn("def run", redacted)
        self.assertTrue(all(_OPENAI not in item for item in records))


class PromptTemplateAndPreviewTests(unittest.TestCase):
    def _project(self, root: Path) -> object:
        (root / "pkg").mkdir()
        (root / "main.py").write_text("import auth\nvalue = 'юникод'\n", encoding="utf-8")
        (root / "auth.py").write_text(
            f'import database\nimport config\nAPI_KEY = "{_OPENAI}"\n\ndef run(value):\n    return value + 1\n',
            encoding="utf-8",
        )
        (root / "database.py").write_text("import utils\n", encoding="utf-8")
        (root / "config.py").write_text("name = 1\n", encoding="utf-8")
        (root / "utils.py").write_text("value = 1\n", encoding="utf-8")
        return ProjectScanner(root, DEFAULT_CONFIG).scan("cl100k_base")

    def test_exact_templates_and_saved_prefix_survives_reload(self) -> None:
        self.assertEqual(set(PROMPT_TEMPLATES), {"none", "bug_hunt", "refactor", "tests", "explain"})
        self.assertEqual(PROMPT_TEMPLATES["none"], "")
        self.assertEqual(
            PROMPT_TEMPLATES["bug_hunt"],
            "Analyze this codebase carefully, identify potential bugs, race conditions, and edge-case flaws, and propose exact fixes:",
        )
        self.assertEqual(
            PROMPT_TEMPLATES["refactor"],
            "Review the architecture of these files and suggest clean, modular refactoring improvements:",
        )
        self.assertEqual(
            PROMPT_TEMPLATES["tests"],
            "Write comprehensive unit tests covering the core logic and edge cases of these modules:",
        )
        self.assertEqual(
            PROMPT_TEMPLATES["explain"],
            "Explain how these modules interact, tracing the main data flow step by step:",
        )
        with _workspace_temp() as tmp:
            path = Path(tmp) / "config.json"
            ConfigStore(path).save(replace(DEFAULT_CONFIG, prompt_template="custom", system_prefix="Своя инструкция\nвторая"))
            loaded = ConfigStore(path).load()
        self.assertEqual(loaded.system_prefix, "Своя инструкция\nвторая")
        self.assertEqual(loaded.prompt_template, "custom")

    def test_prepare_prompt_formats_tree_compression_redaction_and_tokens(self) -> None:
        with _workspace_temp() as tmp:
            root = Path(tmp)
            scan = self._project(root)
            original = (root / "auth.py").read_bytes()
            graph = build_dependency_graph(scan, _MODEL)
            edges = [(edge.source, edge.target) for edge in graph.edges]
            self.assertEqual(
                set(expand_git_impact(["auth.py"], edges, scan.files)),
                {"main.py", "auth.py", "database.py", "config.py"},
            )
            self.assertNotIn("utils.py", expand_git_impact(["auth.py"], edges, scan.files))
            for template, fmt in (("bug_hunt", "xml"), ("explain", "markdown"), ("none", "xml")):
                config = replace(DEFAULT_CONFIG, output_format=fmt, system_prefix=PROMPT_TEMPLATES[template], prompt_template=template)
                inspection = inspect_prompt(scan, ["main.py", "auth.py"], config, True, _MODEL, skeleton=True)
                redacted = finalize_prompt(inspection, "redact")
                kept = finalize_prompt(inspection, "keep")
                self.assertEqual(redacted.text, prepare_prompt(
                    scan, ["main.py", "auth.py"], config, True, _MODEL, skeleton=True, redaction="redact",
                ).text)
                self.assertEqual(redacted.token_count, count_ordinary_tokens(redacted.text, scan.encoding_name))
                self.assertEqual(
                    redacted.estimated_cost_usd,
                    estimate_cost_usd(scale_base_tokens(redacted.token_count, _MODEL), _MODEL),
                )
                self.assertNotEqual(redacted.token_count, 0)
                self.assertIn(REDACTION_MARKER, redacted.text)
                _fail_if_present(self, _OPENAI, redacted.text)
                _require_present(self, _OPENAI, kept.text)
                self.assertNotIn("value + 1", redacted.text)
                self.assertIn("юникод", redacted.text)
                if PROMPT_TEMPLATES[template]:
                    self.assertEqual(redacted.text.count(PROMPT_TEMPLATES[template]), 1)
                    self.assertTrue(redacted.text.startswith(PROMPT_TEMPLATES[template] if fmt == "markdown" else "<instruction>"))
                else:
                    self.assertFalse(redacted.text.startswith("<instruction>"))
                if fmt == "xml":
                    self.assertIn("<tree>", redacted.text)
                    self.assertIn("<file ", redacted.text)
                else:
                    self.assertIn("# path: auth.py", redacted.text)
                self.assertEqual(PromptPreviewModal(redacted).prepared.text, redacted.text)
            plain = replace(DEFAULT_CONFIG, include_tree="never", system_prefix="")
            without_tree = prepare_prompt(scan, ["main.py"], plain, False, _MODEL, detect_secrets=False)
            self.assertNotIn("<tree>", without_tree.text)
            self.assertEqual((root / "auth.py").read_bytes(), original)
            with self.assertRaises(__import__("ctxpack.packer", fromlist=["PackingError"]).PackingError):
                inspect_prompt(scan, [], plain, False, _MODEL)
            (root / "main.py").write_text("changed = True\n", encoding="utf-8")
            with self.assertRaises(__import__("ctxpack.packer", fromlist=["PackingError"]).PackingError):
                inspect_prompt(scan, ["main.py"], plain, False, _MODEL)

    def test_clipboard_failure_names_the_linux_tools(self) -> None:
        with patch("ctxpack.packer.pyperclip.copy", side_effect=__import__("pyperclip").PyperclipException("missing")):
            with self.assertRaises(ClipboardError) as caught:
                copy_to_clipboard("hello")
        self.assertIn("xclip", str(caught.exception))
        self.assertNotIn("hello", str(caught.exception))


class FeatureInterfaceTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self._home = _workspace_temp()
        self._old_home = os.environ.get("HOME")
        os.environ["HOME"] = self._home.name
        self._stale = patch.object(PricingService, "is_stale", lambda self, snapshot: False)
        self._stale.start()

    async def asyncTearDown(self) -> None:
        self._stale.stop()
        if self._old_home is None:
            os.environ.pop("HOME", None)
        else:
            os.environ["HOME"] = self._old_home
        self._home.cleanup()

    def _project(self) -> Path:
        root = Path(self._home.name) / "project"
        root.mkdir()
        (root / "main.py").write_text("import auth\n", encoding="utf-8")
        (root / "auth.py").write_text("import database\nimport config\nvalue = 1\n", encoding="utf-8")
        (root / "database.py").write_text("import utils\n", encoding="utf-8")
        (root / "config.py").write_text(f'API_KEY = "{_OPENAI}"\n', encoding="utf-8")
        (root / "utils.py").write_text("value = 1\n", encoding="utf-8")
        _git(root, "init")
        _git(root, "add", ".")
        _git(root, "commit", "-m", "init", env=_GIT_ENV)
        (root / "auth.py").write_text("import database\nimport config\nvalue = 2\n", encoding="utf-8")
        return root

    async def _scan(self, app: CtxPackApp, pilot) -> None:
        for _ in range(200):
            if app.scan_result is not None or app._scan_error:
                break
            await pilot.pause(0.05)
        self.assertIsNotNone(app.scan_result, app._scan_error)

    async def _wait_screen(self, app: CtxPackApp, pilot, kind: type) -> None:
        for _ in range(100):
            if isinstance(app.screen, kind):
                return
            await pilot.pause(0.05)
        self.assertIsInstance(app.screen, kind)

    async def test_git_secrets_preview_theme_and_keys(self) -> None:
        root = self._project()
        store = ConfigStore(Path(self._home.name) / "config.json")
        config = replace(DEFAULT_CONFIG, include_tree="always")
        app = CtxPackApp(root, store, config, False)
        copied: list[str] = []

        def _copy(text: str) -> None:
            copied.append(text)

        with patch("ctxpack.packer.pyperclip.copy", side_effect=_copy):
            async with app.run_test(size=(120, 40)) as pilot:
                await self._scan(app, pilot)
                actions = {binding.key: binding.action for binding in _ProjectScreen.BINDINGS}
                tree_actions = {binding.key: binding.action for binding in _ProjectTree.BINDINGS}
                for key, action in {
                    "space": "app.toggle_current",
                    "enter": "app.pack",
                    "v": "app.preview",
                    "g": "app.graph",
                    "G": "app.ascii_graph",
                    "shift+g": "app.ascii_graph",
                    "x": "app.skeleton",
                    "d": "app.git_select",
                    "D": "app.git_impact",
                    "shift+d": "app.git_impact",
                    "slash": "app.filter_tree",
                    "p": "app.presets",
                    "m": "app.models",
                    "s": "app.settings",
                    "u": "app.refresh_prices",
                    "question_mark": "app.help",
                    "q": "app.quit",
                }.items():
                    self.assertEqual(actions[key], action)
                self.assertEqual(tree_actions["space"], "toggle_current")
                self.assertIn(".green", app.CSS)
                self.assertIn(".yellow", app.CSS)
                self.assertIn(".red", app.CSS)

                await pilot.press("d")
                for _ in range(100):
                    if app.selected_paths:
                        break
                    await pilot.pause(0.05)
                self.assertEqual(app.selected_paths, {"auth.py"})

                app._set_selection([])
                await pilot.press("shift+d")
                for _ in range(150):
                    if "main.py" in app.selected_paths and "database.py" in app.selected_paths:
                        break
                    await pilot.pause(0.05)
                self.assertEqual(app.selected_paths, {"main.py", "auth.py", "database.py", "config.py"})
                self.assertNotIn("utils.py", app.selected_paths)
                self.assertTrue(any("related dependencies" in note.message for note in app._notifications))

                app._set_selection(["config.py"])
                before = (root / "config.py").read_bytes()
                await pilot.press("enter")
                await self._wait_screen(app, pilot, SecretConfirmationModal)
                modal_text = " ".join(_widget_text(widget) for widget in app.screen.query("Static"))
                _fail_if_present(self, _OPENAI, modal_text)
                self.assertIn("OpenAI API Key", modal_text)
                self.assertIn("line 1", modal_text)
                app.screen.query_one("#secret-redact").press()
                for _ in range(100):
                    if copied and any(note.message.startswith("Copied") for note in app._notifications):
                        break
                    await pilot.pause(0.05)
                self.assertEqual(len(copied), 1)
                _fail_if_present(self, _OPENAI, copied[0])
                self.assertIn(REDACTION_MARKER, copied[0])
                self.assertIn("<tree>", copied[0])
                self.assertEqual((root / "config.py").read_bytes(), before)
                self.assertTrue(any(note.message.startswith("Copied") for note in app._notifications))

                copied.clear()
                await pilot.press("v")
                await self._wait_screen(app, pilot, SecretConfirmationModal)
                app.screen.query_one("#secret-keep").press()
                await self._wait_screen(app, pilot, PromptPreviewModal)
                preview = app.screen.query_one("#preview-text").text
                _require_present(self, _OPENAI, preview)
                self.assertIn("Tokens in the final prompt", _widget_text(app.screen.query_one("#preview-stats")))
                self.assertIn("$", _widget_text(app.screen.query_one("#preview-stats")))
                app.screen.query_one("#copy-preview").press()
                await pilot.pause()
                self.assertEqual(copied[-1], preview)
                await pilot.press("escape")
                await pilot.pause()
                self.assertNotIsInstance(app.screen, PromptPreviewModal)

                copied.clear()
                await pilot.press("enter")
                await self._wait_screen(app, pilot, SecretConfirmationModal)
                await pilot.press("escape")
                await pilot.pause()
                self.assertEqual(copied, [])
                self.assertNotIsInstance(app.screen, (SecretConfirmationModal, PromptPreviewModal))

                await pilot.press("s")
                await self._wait_screen(app, pilot, SettingsModal)
                app.screen.query_one("#theme-preset").value = "cyberpunk"
                await pilot.pause()
                self.assertEqual(app.screen.query_one("#accent-color").value, "#00f5d4")
                app.screen.query_one("#accent-color").value = "#ff6600"
                await pilot.pause()
                self.assertEqual(app.screen.query_one("#theme-preset").value, "custom")
                app.screen.query_one("#prompt-template").value = "bug_hunt"
                await pilot.pause()
                self.assertEqual(app.screen.query_one("#system-prefix").value, PROMPT_TEMPLATES["bug_hunt"])
                app.screen.query_one("#system-prefix").value = PROMPT_TEMPLATES["bug_hunt"] + " Extra."
                await pilot.pause()
                self.assertEqual(app.screen.query_one("#prompt-template").value, "custom")
                app.screen.query_one("#system-prefix").focus()
                await pilot.press("v", "d")
                await pilot.pause()
                self.assertIsInstance(app.screen, SettingsModal)
                self.assertTrue(app.screen.query_one("#system-prefix").value.endswith("vd"))
                app.screen.query_one("#system-prefix").value = PROMPT_TEMPLATES["bug_hunt"] + " Extra."
                app.screen.query_one(".dialog").scroll_end(animate=False)
                await pilot.pause()
                await pilot.click("#save-settings")
                await pilot.pause()
                self.assertNotIsInstance(app.screen, SettingsModal)
                self.assertEqual(app.selected_paths, {"config.py"})
                self.assertEqual(app.config.accent_color, "#ff6600")
                self.assertEqual(app.config.theme_preset, "custom")
                self.assertTrue(app.config.system_prefix.endswith("Extra."))
                self.assertEqual(app.get_theme_variable_defaults()["ctx-accent"], "#ff6600")
                self.assertEqual(app.get_theme_variable_defaults()["ctx-accent-text"], "#0f1117")
                self.assertEqual(store.load().system_prefix, app.config.system_prefix)
                self.assertEqual(store.load().accent_color, "#ff6600")
                self.assertEqual(store.load().theme_preset, "custom")

                await pilot.press("s")
                await self._wait_screen(app, pilot, SettingsModal)
                app.screen.query_one("#reset-settings").press()
                await pilot.pause()
                self.assertEqual(app.screen.query_one("#theme-preset").value, "obsidian")
                self.assertEqual(app.screen.query_one("#accent-color").value, "#7c6af7")
                self.assertEqual(app.screen.query_one("#prompt-template").value, "none")
                self.assertTrue(app.screen.query_one("#redact-secrets").value)
                await pilot.press("escape")

                await pilot.press("question_mark")
                await self._wait_screen(app, pilot, HelpModal)
                help_text = " ".join(_widget_text(widget) for widget in app.screen.query("Static"))
                for phrase in ("Preview", "Shift+D", "Git-changed files", "X-Ray skeleton", "Selection presets"):
                    self.assertIn(phrase, help_text)
                await pilot.press("escape")
                await pilot.press("q")

    async def test_disabled_redaction_copies_directly_and_clipboard_errors_are_visible(self) -> None:
        root = Path(self._home.name) / "plain"
        root.mkdir()
        (root / "config.py").write_text(f'API_KEY = "{_OPENAI}"\n', encoding="utf-8")
        store = ConfigStore(Path(self._home.name) / "plain-config.json")
        app = CtxPackApp(root, store, replace(DEFAULT_CONFIG, include_tree="never", redact_secrets=False), False)
        copied: list[str] = []
        with patch("ctxpack.packer.pyperclip.copy", side_effect=copied.append):
            async with app.run_test(size=(100, 32)) as pilot:
                await self._scan(app, pilot)
                app._set_selection(["config.py"])
                await pilot.press("v")
                await self._wait_screen(app, pilot, PromptPreviewModal)
                _require_present(self, _OPENAI, app.screen.query_one("#preview-text").text)
                await pilot.press("escape")
                await pilot.press("shift+d")
                for _ in range(80):
                    if any("not a Git repository" in note.message for note in app._notifications):
                        break
                    await pilot.pause(0.05)
                self.assertEqual(app.selected_paths, {"config.py"})
                await pilot.press("q")
        app = CtxPackApp(root, store, replace(DEFAULT_CONFIG, include_tree="never", redact_secrets=False), False)
        with patch("ctxpack.packer.pyperclip.copy", side_effect=__import__("pyperclip").PyperclipException("missing")):
            async with app.run_test(size=(100, 32)) as pilot:
                await self._scan(app, pilot)
                app._set_selection(["config.py"])
                await pilot.press("enter")
                for _ in range(80):
                    if any(note.severity == "error" for note in app._notifications):
                        break
                    await pilot.pause(0.05)
                self.assertFalse(any(note.message.startswith("Copied") for note in app._notifications))
                self.assertTrue(any("xclip" in note.message for note in app._notifications))
                await pilot.press("q")


class LayoutSwitchTests(unittest.IsolatedAsyncioTestCase):
    async def test_settings_switch_applies_immediately_and_persists(self) -> None:
        home = tempfile.TemporaryDirectory()
        previous = os.environ.get("HOME")
        os.environ["HOME"] = home.name
        stale = patch.object(PricingService, "is_stale", lambda self, snapshot: False)
        stale.start()
        try:
            root = Path(home.name) / "project"
            root.mkdir()
            (root / "main.py").write_text("value = 1\n", encoding="utf-8")
            store = ConfigStore(Path(home.name) / "layout.json")
            app = CtxPackApp(root, store, DEFAULT_CONFIG, False)
            async with app.run_test(size=(100, 32)) as pilot:
                for _ in range(80):
                    if app.scan_result is not None or app._scan_error:
                        break
                    await pilot.pause(0.05)
                self.assertFalse(app.has_class("cards"))
                await pilot.press("s")
                for _ in range(40):
                    if isinstance(app.screen, SettingsModal):
                        break
                    await pilot.pause(0.05)
                self.assertIsInstance(app.screen, SettingsModal)
                app.screen.query_one("#ui-layout").value = "cards"
                await pilot.pause()
                self.assertTrue(app.has_class("cards"))
                self.assertEqual(store.load().ui_layout, "cards")
                panels = app.query_one("#panels")
                self.assertEqual(panels.styles.grid_gutter_horizontal, 1)
                self.assertEqual(panels.styles.grid_gutter_vertical, 2)
                self.assertEqual(app.query_one("#project").styles.padding.left, 2)
                self.assertTrue(app.query_one("#token-heading").display)
                self.assertEqual(_widget_text(app.query_one("#cost-label")), "INPUT COST")
                self.assertEqual(_widget_text(app.query_one("#dialog-label")), "CHAT (5 TURNS)")
                self.assertNotIn("tokens", _widget_text(app.query_one("#dialog-cost")))
                rendered = app.query_one("#files").render_label(app._path_nodes[""], Style(), Style()).plain
                self.assertNotIn("tokens", rendered)
                self.assertRegex(rendered, r"\d")
                app.screen.query_one("#ui-layout").value = "classic"
                await pilot.pause()
                self.assertFalse(app.has_class("cards"))
                self.assertEqual(store.load().ui_layout, "classic")
                self.assertFalse(app.query_one("#token-heading").display)
                self.assertEqual(_widget_text(app.query_one("#cost-label")), "Input cost")
                self.assertIn("Chat (5 turns)", _widget_text(app.query_one("#dialog-cost")))
                classic = app.query_one("#files").render_label(app._path_nodes[""], Style(), Style()).plain
                self.assertIn("tokens", classic)
                await pilot.press("escape")
                await pilot.press("q")
        finally:
            stale.stop()
            if previous is None:
                os.environ.pop("HOME", None)
            else:
                os.environ["HOME"] = previous
            home.cleanup()


class CliEncodingTests(unittest.TestCase):
    def test_help_survives_a_cp1252_console(self) -> None:
        import io

        from ctxpack.main import main

        stdout = io.TextIOWrapper(io.BytesIO(), encoding="cp1252", errors="strict")
        stderr = io.TextIOWrapper(io.BytesIO(), encoding="cp1252", errors="strict")
        with patch("sys.stdout", stdout), patch("sys.stderr", stderr):
            code = main(["-h"])
            stdout.flush()
            text = stdout.buffer.getvalue().decode("utf-8")
        self.assertEqual(code, 0)
        self.assertIn("usage:", text)
        self.assertIn("ctxpack", text)

