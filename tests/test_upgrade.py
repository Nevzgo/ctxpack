"""Regression coverage for scanner exclusions, appearance, and both graph modes."""

from __future__ import annotations

import json
import os
import threading
import unittest
import urllib.error
import urllib.request
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from ctxpack.config import (
    DEFAULT_CONFIG, ConfigError, ConfigStore, PresetStore, appearance_dict, choose_contrast_text,
    contrast_ratio, effective_transition_ms, normalize_hex_color, panel_widths, parse_border_style,
    parse_transition_ms, parse_tree_width, relative_luminance, theme_variables_for,
)
from ctxpack.graph import (
    DependencyGraphData, GraphEdge, GraphNode, GraphServer, GraphState, IMPORTS_PHYSICS, FOLDER_LAYOUT,
    FOLDER_PHYSICS, _render_page, build_folder_graph_from_files, folder_selection_state, render_ascii_dependency_graph,
    toggle_folder_paths,
)
from ctxpack.scanner import ProjectScanner, is_permanently_excluded
from ctxpack.tui import AsciiGraphModal, CtxPackApp, SettingsModal, _ProjectScreen

_MODEL_ID = DEFAULT_CONFIG.selected_model


def _workspace() -> TemporaryDirectory[str]:
    return TemporaryDirectory(dir=Path(__file__).resolve().parents[1])


def _artifact_project(root: Path) -> None:
    (root / "main.py").write_text("value = 1\n", encoding="utf-8")
    (root / "package").mkdir()
    (root / "package" / "module.py").write_text("name = 1\n", encoding="utf-8")
    (root / "nested").mkdir()
    (root / "nested" / "valid.py").write_text("valid = 1\n", encoding="utf-8")
    (root / "ordinary.txt").write_text("plain\n", encoding="utf-8")
    (root / "SOURCES.txt").write_text("not metadata\n", encoding="utf-8")
    (root / "notes_egg-info.py").write_text("kept = 1\n", encoding="utf-8")
    egg = root / "sample_project.egg-info"
    egg.mkdir()
    for name in ("PKG-INFO", "SOURCES.txt", "top_level.txt", "dependency_links.txt", "entry_points.txt"):
        (egg / name).write_text(name + "\n", encoding="utf-8")
    nested = root / "nested" / "nested_package.egg-info"
    nested.mkdir()
    (nested / "PKG-INFO").write_text("nested\n", encoding="utf-8")
    for directory in (".eggs", ".pytest_cache", ".mypy_cache", ".ruff_cache"):
        path = root / directory
        path.mkdir()
        (path / "cache_data").write_text("cache\n", encoding="utf-8")
        if directory == ".eggs":
            (path / "helper.py").write_text("helper = 1\n", encoding="utf-8")
    (root / ".ctxpack_presets.json").write_text('{"presets": {}}\n', encoding="utf-8")
    (root / "nested" / ".ctxpack_presets.json").write_text("{}\n", encoding="utf-8")
    (root / ".gitignore").write_text("!sample_project.egg-info/\n!*.egg-info\n!PKG-INFO\n", encoding="utf-8")


class ExclusionTests(unittest.TestCase):
    def _assert_clean(self, config) -> None:
        with _workspace() as tmp:
            root = Path(tmp)
            _artifact_project(root)
            scan = ProjectScanner(root, config).scan("cl100k_base")
        self.assertIn("main.py", scan.files)
        self.assertIn("package/module.py", scan.files)
        self.assertIn("nested/valid.py", scan.files)
        self.assertIn("ordinary.txt", scan.files)
        self.assertIn("SOURCES.txt", scan.files)
        self.assertIn("notes_egg-info.py", scan.files)
        blocked = [path for path in scan.files if ".egg-info" in path or path.endswith(".ctxpack_presets.json") or path.split("/")[0] in {
            ".eggs", ".pytest_cache", ".mypy_cache", ".ruff_cache",
        }]
        self.assertEqual(blocked, [])

    def test_permanent_exclusions_survive_gitignore_and_custom_rules(self) -> None:
        self.assertTrue(is_permanently_excluded("sample_project.egg-info", directory=True))
        self.assertFalse(is_permanently_excluded("notes_egg-info.py", directory=False))
        self.assertFalse(is_permanently_excluded("SOURCES.txt", directory=False))
        self._assert_clean(DEFAULT_CONFIG)
        self._assert_clean(replace(DEFAULT_CONFIG, respect_gitignore=False))
        self._assert_clean(replace(DEFAULT_CONFIG, respect_gitignore=False, custom_ignore="!*.egg-info, !PKG-INFO, *.md"))

    def test_presets_still_round_trip_when_the_file_is_not_scanned(self) -> None:
        with _workspace() as tmp:
            root = Path(tmp)
            _artifact_project(root)
            store = PresetStore(root)
            store.save({"Core": ("main.py", "sample_project.egg-info/PKG-INFO")})
            loaded, warning = PresetStore(root).load()
            scan = ProjectScanner(root, DEFAULT_CONFIG).scan("cl100k_base")
        self.assertIsNone(warning)
        self.assertIn("main.py", loaded["Core"])
        self.assertNotIn(".ctxpack_presets.json", scan.files)
        self.assertNotIn("sample_project.egg-info/PKG-INFO", scan.files)
        self.assertEqual([path for path in loaded["Core"] if path in scan.files], ["main.py"])


class AppearanceConfigTests(unittest.TestCase):
    def test_old_config_keeps_preferences_and_gains_appearance_defaults(self) -> None:
        with _workspace() as tmp:
            path = Path(tmp) / "config.json"
            original = {
                "selected_model": "openai/gpt-4o-mini",
                "include_tree": "always",
                "output_format": "markdown",
                "respect_gitignore": False,
                "custom_ignore": "*.log",
                "price_warning_usd": 1.5,
            }
            path.write_text(json.dumps(original), encoding="utf-8")
            loaded = ConfigStore(path).load()
            self.assertEqual(loaded.selected_model, "openai/gpt-4o-mini")
            self.assertEqual(loaded.include_tree, "always")
            self.assertEqual(loaded.output_format, "markdown")
            self.assertFalse(loaded.respect_gitignore)
            self.assertEqual(loaded.custom_ignore, "*.log")
            self.assertEqual(loaded.price_warning_usd, 1.5)
            self.assertEqual(appearance_dict(loaded), appearance_dict(DEFAULT_CONFIG))
            ConfigStore(path).save(loaded)
            again = ConfigStore(path).load()
            self.assertEqual(again, loaded)
            reset = ConfigStore(path).reset()
            self.assertEqual(reset, DEFAULT_CONFIG)

    def test_validation_rejects_bad_appearance_and_accepts_boundaries(self) -> None:
        base = {
            "selected_model": "openai/gpt-4o-mini",
            "include_tree": "ask",
            "output_format": "xml",
            "respect_gitignore": True,
            "custom_ignore": "",
            "price_warning_usd": 0.2,
        }
        rejected = {
            "tree_width_percent": [34, 81, True, 20, 90],
            "border_style": ["invalid", "unknown"],
            "accent_color": ["blue", "#GGGGGG", "#12345", "red; background: black", "purple", "#xyz"],
            "transition_ms": [-100, True, "fast", -1],
            "auto_invert_text": ["yes", 1],
            "animations_enabled": ["false", 0],
        }
        with _workspace() as tmp:
            path = Path(tmp) / "config.json"
            for field, values in rejected.items():
                for value in values:
                    path.write_text(json.dumps(base | {field: value}), encoding="utf-8")
                    with self.assertRaises(ConfigError):
                        ConfigStore(path).load()
            accepted = base | {
                "tree_width_percent": 35,
                "border_style": "ascii",
                "accent_color": "#FFCC00",
                "auto_invert_text": False,
                "animations_enabled": False,
                "transition_ms": 0,
            }
            path.write_text(json.dumps(accepted), encoding="utf-8")
            loaded = ConfigStore(path).load()
        self.assertEqual(loaded.tree_width_percent, 35)
        self.assertEqual(loaded.border_style, "ascii")
        self.assertEqual(loaded.accent_color, "#ffcc00")
        self.assertFalse(loaded.auto_invert_text)
        self.assertFalse(loaded.animations_enabled)
        self.assertEqual(loaded.transition_ms, 0)
        self.assertEqual(parse_tree_width(80), 80)
        self.assertEqual(parse_border_style("heavy"), "heavy")
        self.assertEqual(parse_border_style("double"), "double")
        self.assertEqual(parse_border_style("round"), "round")
        with self.assertRaises(ConfigError):
            parse_border_style("invalid")
        self.assertEqual(normalize_hex_color("#7C6AF7"), "#7c6af7")
        self.assertEqual(parse_transition_ms(5000), 5000)
        self.assertEqual(panel_widths(35), (35, 65))
        self.assertEqual(panel_widths(65), (65, 35))
        self.assertEqual(panel_widths(80), (80, 20))

    def test_contrast_choices_follow_wcag(self) -> None:
        self.assertEqual(choose_contrast_text("#000000"), "#ffffff")
        self.assertEqual(choose_contrast_text("#ffffff"), "#0f1117")
        self.assertEqual(choose_contrast_text("#ffff00"), "#0f1117")
        self.assertEqual(choose_contrast_text("#050a20"), "#ffffff")
        self.assertGreater(relative_luminance("#ffffff"), relative_luminance("#000000"))
        for background in ("#000000", "#ffffff", "#ffff00", "#050a20", "#7c6af7", "#888888"):
            chosen = choose_contrast_text(background)
            other = "#ffffff" if chosen == "#0f1117" else "#0f1117"
            self.assertGreaterEqual(contrast_ratio(chosen, background), contrast_ratio(other, background))
        with self.assertRaises(ConfigError):
            normalize_hex_color("#12345")
        disabled = replace(DEFAULT_CONFIG, animations_enabled=False, transition_ms=600)
        self.assertEqual(effective_transition_ms(disabled), 0)
        self.assertEqual(theme_variables_for(disabled)["ctx-transition"], "0ms")
        enabled = replace(disabled, animations_enabled=True)
        self.assertEqual(effective_transition_ms(enabled), 600)
        self.assertEqual(theme_variables_for(enabled)["ctx-transition"], "600ms")
        self.assertTrue(IMPORTS_PHYSICS["enabled"])
        barnes = IMPORTS_PHYSICS["barnesHut"]
        assert isinstance(barnes, dict)
        self.assertEqual(barnes["gravitationalConstant"], -14000)
        self.assertEqual(barnes["centralGravity"], 0.08)
        self.assertEqual(barnes["springLength"], 230)
        self.assertEqual(barnes["springConstant"], 0.025)
        self.assertEqual(barnes["damping"], 0.18)
        self.assertEqual(barnes["avoidOverlap"], 1.0)
        self.assertEqual(FOLDER_PHYSICS["enabled"], False)
        hierarchical = FOLDER_LAYOUT["hierarchical"]
        assert isinstance(hierarchical, dict)
        self.assertTrue(hierarchical["enabled"])
        page = _render_page("obsidian", appearance_dict(disabled))
        compact = page.replace(b" ", b"")
        self.assertIn(b'"gravitationalConstant":-14000', compact)
        self.assertIn(b'"centralGravity":0.08', compact)
        self.assertIn(b'"springLength":230', compact)
        self.assertIn(b'"springConstant":0.025', compact)
        self.assertIn(b'"damping":0.18', compact)
        self.assertIn(b'"avoidOverlap":1.0', compact)
        self.assertIn(b'"solver":"barnesHut"', compact)
        self.assertIn(b"\xd0\x93\xd1\x80\xd0\xb0\xd1\x84 \xd0\xb7\xd0\xb0\xd0\xb2\xd0\xb8\xd1\x81\xd0\xb8\xd0\xbc\xd0\xbe\xd1\x81\xd1\x82\xd0\xb5\xd0\xb9", page)
        self.assertIn("Дерево папок".encode(), page)
        self.assertIn(b"hoverNode", page)
        self.assertIn(b"blurNode", page)
        self.assertIn(b"dragStart", page)
        self.assertIn(b"dragging", page)
        self.assertIn(b"dragEnd", page)
        self.assertIn(b"#bb94ff", page)
        self.assertNotIn(b"__THEME__", page)


class GraphModeTests(unittest.TestCase):
    def test_ascii_graph_is_directional_and_finite(self) -> None:
        self.assertEqual(render_ascii_dependency_graph(DependencyGraphData((), ())),
                         "Нет файлов для построения графа зависимостей.")
        graph = DependencyGraphData(
            (
                GraphNode("pricing.py", 1),
                GraphNode("main.py", 2),
                GraphNode("scanner.py", 3),
                GraphNode("config.py", 4),
                GraphNode("юникод.py", 5),
            ),
            (
                GraphEdge("main.py", "config.py"),
                GraphEdge("main.py", "scanner.py"),
                GraphEdge("main.py", "scanner.py"),
                GraphEdge("scanner.py", "pricing.py"),
                GraphEdge("pricing.py", "scanner.py"),
                GraphEdge("юникод.py", "юникод.py"),
            ),
        )
        rendered = render_ascii_dependency_graph(graph)
        self.assertIn("├─", rendered)
        self.assertIn("└─", rendered)
        self.assertIn("──▶", rendered)
        self.assertLess(rendered.index("main.py"), rendered.index("──▶ config.py"))
        self.assertIn("└──▶ нет локальных зависимостей", rendered)
        self.assertIn("юникод.py", rendered)
        self.assertEqual(rendered, render_ascii_dependency_graph(graph))
        wide = DependencyGraphData(tuple(GraphNode(f"f{index}.py", 1) for index in range(16)), ())
        wide_text = render_ascii_dependency_graph(wide)
        self.assertIn("Файлов: 16", wide_text)
        self.assertEqual(wide_text.count("──▶"), 16)

    def test_folder_hierarchy_uses_real_directories(self) -> None:
        files = [("src/main.py", 10), ("src/utils.py", 4), ("tests/test_main.py", 3)]
        graph = build_folder_graph_from_files(files, "project")
        nodes = {node.node_id: node for node in graph.nodes}
        edges = {(edge.source, edge.target, edge.edge_type) for edge in graph.edges}
        self.assertEqual(nodes["dir:."].kind, "directory")
        self.assertEqual(nodes["dir:."].label, "project")
        self.assertEqual(nodes["dir:src"].path, "src")
        self.assertEqual(nodes["dir:tests"].path, "tests")
        self.assertEqual(nodes["file:src/main.py"].kind, "file")
        self.assertIn(("dir:.", "dir:src", "contains"), edges)
        self.assertIn(("dir:.", "dir:tests", "contains"), edges)
        self.assertIn(("dir:src", "file:src/main.py", "contains"), edges)
        self.assertIn(("dir:src", "file:src/utils.py", "contains"), edges)
        self.assertIn(("dir:tests", "file:tests/test_main.py", "contains"), edges)
        self.assertTrue(all(edge.edge_type == "contains" for edge in graph.edges))
        child_ids = {edge.target for edge in graph.edges}
        self.assertTrue(all(node.node_id == "dir:." or node.node_id in child_ids for node in graph.nodes))
        self.assertNotIn("dir:sample_project.egg-info", nodes)
        paths = [path for path, _tokens in files]
        self.assertEqual(folder_selection_state("src", paths, []), "none")
        self.assertEqual(folder_selection_state("src", paths, ["src/main.py"]), "partial")
        self.assertEqual(folder_selection_state("src", paths, ["src/main.py", "src/utils.py"]), "all")
        selected = toggle_folder_paths("src", paths, ["tests/test_main.py"])
        self.assertEqual(selected, frozenset({"src/main.py", "src/utils.py", "tests/test_main.py"}))
        cleared = toggle_folder_paths("src", paths, selected)
        self.assertEqual(cleared, frozenset({"tests/test_main.py"}))
        partial = toggle_folder_paths("src", paths, ["src/main.py", "tests/test_main.py"])
        self.assertEqual(partial, frozenset({"src/main.py", "src/utils.py", "tests/test_main.py"}))

    def test_http_modes_selection_and_localhost(self) -> None:
        files = ["src/main.py", "src/utils.py", "tests/test_main.py"]
        selected: set[str] = set()
        graph = DependencyGraphData(
            tuple(GraphNode(path, index + 1) for index, path in enumerate(files)),
            (GraphEdge("src/main.py", "src/utils.py"),),
        )
        folders = build_folder_graph_from_files([(path, index + 1) for index, path in enumerate(files)], "project")

        def state() -> GraphState:
            return GraphState(frozenset(selected), len(selected), float(len(selected)), "m", 100)

        def toggle(path: str) -> GraphState:
            if path in selected:
                selected.remove(path)
            else:
                selected.add(path)
            return state()

        def toggle_folder(path: str) -> GraphState:
            selected.clear()
            selected.update(toggle_folder_paths(path, files, selected))
            return state()

        server = GraphServer(
            graph, state, toggle, toggle, "obsidian",
            folder_graph=folders, toggle_folder=toggle_folder, appearance=appearance_dict(DEFAULT_CONFIG),
        )
        url = server.start()
        self.assertTrue(url.startswith("http://127.0.0.1:"))
        assert server._http is not None
        self.assertEqual(server._http.server_address[0], "127.0.0.1")
        try:
            imports = json.loads(urllib.request.urlopen(url + "graph", timeout=3).read())
            self.assertEqual([node["path"] for node in imports["nodes"]], files)
            self.assertEqual(imports["edges"], [{"source": "src/main.py", "target": "src/utils.py"}])
            self.assertNotIn("id", imports["nodes"][0])
            folders_payload = json.loads(urllib.request.urlopen(url + "graph?mode=folders", timeout=3).read())
            kinds = {node["path"]: node["type"] for node in folders_payload["nodes"]}
            self.assertEqual(kinds["src"], "directory")
            self.assertEqual(kinds["src/main.py"], "file")
            self.assertTrue(all(edge["type"] == "contains" for edge in folders_payload["edges"]))
            self.assertFalse(any(edge.get("type") == "import" for edge in folders_payload["edges"]))
            host = url.removeprefix("http://").rstrip("/")
            request = urllib.request.Request(
                url + "toggle-folder", data=b'{"path":"src"}', method="POST",
                headers={"Content-Type": "application/json", "Origin": "http://" + host},
            )
            body = json.loads(urllib.request.urlopen(request, timeout=3).read())
            self.assertEqual(body["selected_paths"], ["src/main.py", "src/utils.py"])
            self.assertEqual(body["appearance"]["accent_color"], "#7c6af7")
            self.assertEqual(body["selected_tokens"], 2)
            bad = urllib.request.Request(
                url + "toggle-folder", data=b'{"path":"../secret"}', method="POST",
                headers={"Content-Type": "application/json", "Origin": "http://" + host},
            )
            with self.assertRaises(urllib.error.HTTPError) as caught:
                urllib.request.urlopen(bad, timeout=3)
            self.assertEqual(caught.exception.code, 400)
            caught.exception.close()
            missing = urllib.request.Request(
                url + "toggle-folder", data=b'{"path":"missing"}', method="POST",
                headers={"Content-Type": "application/json", "Origin": "http://" + host},
            )
            with self.assertRaises(urllib.error.HTTPError) as missing_error:
                urllib.request.urlopen(missing, timeout=3)
            self.assertEqual(missing_error.exception.code, 404)
            missing_error.exception.close()
            file_as_folder = urllib.request.Request(
                url + "toggle", data=b'{"path":"src"}', method="POST",
                headers={"Content-Type": "application/json", "Origin": "http://" + host},
            )
            with self.assertRaises(urllib.error.HTTPError) as file_error:
                urllib.request.urlopen(file_as_folder, timeout=3)
            self.assertEqual(file_error.exception.code, 404)
            file_error.exception.close()
        finally:
            server.stop()


class InterfaceUpgradeTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self._home = _workspace()
        self._old_home = os.environ.get("HOME")
        os.environ["HOME"] = self._home.name
        self._stale = patch("ctxpack.tui.PricingService.is_stale", lambda self, snapshot: False)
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
        (root / "src").mkdir(parents=True)
        (root / "src" / "main.py").write_text("import utils\nvalue = 1\n", encoding="utf-8")
        (root / "src" / "utils.py").write_text("value = 2\n", encoding="utf-8")
        (root / "alpha.py").write_text("alpha = 1\n", encoding="utf-8")
        egg = root / "ctxpack.egg-info"
        egg.mkdir()
        (egg / "PKG-INFO").write_text("metadata\n", encoding="utf-8")
        return root

    async def _scan(self, app: CtxPackApp, pilot) -> None:
        for _ in range(200):
            if app.scan_result is not None or app._scan_error:
                break
            await pilot.pause(0.05)
        self.assertIsNotNone(app.scan_result, app._scan_error)

    async def test_shortcuts_ascii_graph_and_live_settings(self) -> None:
        root = self._project()
        store = ConfigStore(Path(self._home.name) / "config.json")
        app = CtxPackApp(root, store, DEFAULT_CONFIG, False)
        async with app.run_test(size=(110, 36)) as pilot:
            await self._scan(app, pilot)
            actions = {binding.key: binding.action for binding in _ProjectScreen.BINDINGS}
            for key, action in {
                "d": "app.git_select",
                "slash": "app.filter_tree",
                "x": "app.skeleton",
                "p": "app.presets",
                "g": "app.graph",
                "G": "app.ascii_graph",
                "shift+g": "app.ascii_graph",
                "m": "app.models",
                "s": "app.settings",
                "u": "app.refresh_prices",
                "enter": "app.pack",
                "question_mark": "app.help",
                "q": "app.quit",
            }.items():
                self.assertEqual(actions[key], action)
            assert app.scan_result is not None
            self.assertNotIn("ctxpack.egg-info/PKG-INFO", app.scan_result.files)
            app._set_selection(["alpha.py", "ctxpack.egg-info/PKG-INFO"])
            self.assertEqual(app.selected_paths, {"alpha.py"})
            app.graph_data = DependencyGraphData(
                tuple(GraphNode(path, 1) for path in sorted(app.scan_result.files)),
                (GraphEdge("src/main.py", "src/utils.py"),),
            )
            app.query_one("#files").focus()
            await pilot.press("G")
            await pilot.pause()
            if not isinstance(app.screen, AsciiGraphModal):
                await pilot.press("shift+g")
                await pilot.pause()
            self.assertIsInstance(app.screen, AsciiGraphModal)
            graph_text = str(getattr(app.screen.query_one("#ascii-graph"), "_Static__content"))
            self.assertIn("──▶", graph_text)
            await pilot.press("escape")
            await pilot.pause()
            self.assertNotIsInstance(app.screen, AsciiGraphModal)

            await pilot.press("s")
            await pilot.pause()
            self.assertIsInstance(app.screen, SettingsModal)
            accent = app.screen.query_one("#accent-color")
            accent.focus()
            await pilot.press("g", "q")
            await pilot.pause()
            self.assertIsInstance(app.screen, SettingsModal)
            self.assertTrue(app.screen.query_one("#accent-color").value.endswith("gq"))
            await pilot.press("escape")
            await pilot.pause()

            app._set_selection(["alpha.py"])
            await pilot.press("s")
            await pilot.pause()
            app.screen.query_one("#tree-width").value = "20"
            app.screen.query_one(".dialog").scroll_end(animate=False)
            await pilot.pause()
            await pilot.click("#save-settings")
            await pilot.pause()
            self.assertIsInstance(app.screen, SettingsModal)
            self.assertIn("35", str(app.screen.query_one("#settings-error").render()))
            app.screen.query_one("#tree-width").value = "75"
            app.screen.query_one("#border-style").value = "double"
            app.screen.query_one("#accent-color").value = "#ffcc00"
            app.screen.query_one("#auto-invert").value = True
            app.screen.query_one("#animations").value = False
            app.screen.query_one("#transition-ms").value = "600"
            identity = id(app)
            app.screen.query_one(".dialog").scroll_end(animate=False)
            await pilot.pause()
            await pilot.click("#save-settings")
            await pilot.pause()
            self.assertEqual(id(app), identity)
            self.assertNotIsInstance(app.screen, SettingsModal)
            self.assertEqual(app.selected_paths, {"alpha.py"})
            self.assertEqual(app.config.tree_width_percent, 75)
            self.assertEqual(app.config.border_style, "double")
            self.assertEqual(app.config.accent_color, "#ffcc00")
            self.assertTrue(app.config.auto_invert_text)
            self.assertFalse(app.config.animations_enabled)
            self.assertEqual(app.config.transition_ms, 600)
            self.assertEqual(str(app.query_one("#project").styles.width), "75w")
            self.assertEqual(str(app.query_one("#budget").styles.width), "25w")
            self.assertEqual(app.query_one("#project").styles.border.top[0], "double")
            self.assertEqual(app.get_theme_variable_defaults()["ctx-accent"], "#ffcc00")
            self.assertEqual(app.get_theme_variable_defaults()["ctx-accent-text"], "#0f1117")
            self.assertEqual(app.get_theme_variable_defaults()["ctx-transition"], "0ms")
            self.assertEqual(app.config_store.load().transition_ms, 600)

            await pilot.press("s")
            await pilot.pause()
            app.screen.query_one("#animations").value = True
            app.screen.query_one(".dialog").scroll_end(animate=False)
            await pilot.pause()
            await pilot.click("#save-settings")
            await pilot.pause()
            self.assertTrue(app.config.animations_enabled)
            self.assertEqual(app.config.transition_ms, 600)
            self.assertEqual(app.get_theme_variable_defaults()["ctx-transition"], "600ms")
            self.assertEqual(app.selected_paths, {"alpha.py"})
            await pilot.press("q")


class GraphCallbackTests(unittest.TestCase):
    def test_stop_still_returns_while_folder_callback_waits(self) -> None:
        started = threading.Event()
        release = threading.Event()

        def toggle_folder(path: str) -> GraphState:
            started.set()
            self.assertTrue(release.wait(3))
            return GraphState(frozenset({path}), 1, 0.0, "m", 10)

        graph = DependencyGraphData((GraphNode("src/a.py", 1),), ())
        folders = build_folder_graph_from_files([("src/a.py", 1)], "project")
        server = GraphServer(graph, lambda: GraphState(frozenset(), 0, 0.0, "m", 10), toggle_folder, toggle_folder,
                              folder_graph=folders, toggle_folder=toggle_folder)
        url = server.start()
        host = url.removeprefix("http://").rstrip("/")

        def post() -> None:
            request = urllib.request.Request(
                url + "toggle-folder", data=b'{"path":"src"}', method="POST",
                headers={"Content-Type": "application/json", "Origin": "http://" + host},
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


if __name__ == "__main__":
    unittest.main()
