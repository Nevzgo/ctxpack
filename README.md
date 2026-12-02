# CtxPack

Pack the files that matter, see what they will cost, and copy a prompt that is ready for the model.

CtxPack is a terminal UI for local projects. You pick files, watch an OpenRouter input-token budget update as the selection changes, and copy XML or Markdown with one key. Token counts use bundled tiktoken vocabularies, so a scan does not need the network. Prices do: live OpenRouter rates when they can be fetched, then a local cache, then a small built-in fallback.

The interface is in Russian. Shortcuts below are the same keys the app shows.

## Features

- **Live USD budget.** Input price and context window come from the OpenRouter model list (`u` refreshes it). The panel prices the current selection, not a guess from file size.
- **Five-turn chat estimate.** A second figure assumes the model rereads the same context on each of five turns.
- **Browser graph (`g`).** Opens a localhost page with the import graph. Drag a node and the spring layout keeps moving. Switch that page to a folder tree when you want directories instead of imports. The page theme is Obsidian or Matrix, separate from the app theme.
- **ASCII graph (`Shift+G`).** The same dependency graph, drawn in the terminal.
- **X-Ray skeleton (`x`).** Python function and method bodies collapse to `...` while signatures and docstrings stay. Other languages drop comments. The source files on disk are not rewritten.
- **Git selection (`d`) and Smart Git Impact (`Shift+D`).** `d` selects files Git reports as changed. `Shift+D` adds one hop of direct and reverse imports. Deleted paths are left out.
- **Secret review before copy.** Provider tokens (OpenAI, Anthropic, OpenRouter, GitHub, AWS, Google, Slack, Telegram, Bearer, PEM private keys) and assignments such as `API_KEY` or `DATABASE_URL` are detected in the packed text. A modal lets you redact, keep the original, or cancel. Placeholders are ignored. Nothing is written back to the project.
- **Live preview (`v`).** Shows the exact prompt Enter would copy, with the file count, the tiktoken count of that final string, and the calibrated cost. Secret review runs first when it is enabled.
- **Selection presets (`p`).** Save and restore a set of paths for the project in `.ctxpack_presets.json`.
- **Five themes.** Obsidian, Cyberpunk, Catppuccin, Nord, and Mono, plus any manual `#RRGGBB` accent. Text contrast follows the accent when auto-invert is on.
- **Prompt roles.** Settings can fill the instruction prefix with a bug hunt, a refactor, tests, or an explanation. A hand-edited prefix is kept.

Settings live in `~/.ctxpack_config.json`.

## Keyboard shortcuts

These bindings are ignored while a text field has focus.

| Key | Action |
| --- | --- |
| Space | Select or clear the current file or folder |
| ← → | Collapse or expand a folder |
| Enter | Build the prompt and copy it |
| `v` | Preview the exact prompt |
| `g` | Open the browser dependency graph |
| Shift+G | ASCII dependency graph |
| `x` | Toggle X-Ray skeleton compression |
| `d` | Select Git-changed files |
| Shift+D | Git changes plus one import hop |
| `/` | Filter the file tree |
| `p` | Selection presets |
| `m` | Choose the priced model |
| `s` | Settings |
| `u` | Refresh OpenRouter prices |
| `r` | Rescan the project |
| `?` | Help |
| `q` | Quit |
| Esc | Close a dialog, cancel secret review, or clear the filter |

## Installation

Python 3.11 or newer.

### pipx

```bash
pipx install "git+https://github.com/Nevzgo/ctxpack.git"
ctxpack
```

Pass a project path when you do not want the current directory: `ctxpack ~/src/app`.

### Editable install

```bash
git clone https://github.com/Nevzgo/ctxpack.git
cd ctxpack
python -m pip install -e .
ctxpack
```

### Standalone binaries

GitHub Releases for tags named `v*` include two executables built with PyInstaller:

- `ctxpack-linux-x64`
- `ctxpack-windows-x64.exe`

```bash
chmod +x ctxpack-linux-x64
./ctxpack-linux-x64
```

Both builds carry the `cl100k_base` and `o200k_base` vocabularies, so token counts work without a network connection. Price refresh still calls OpenRouter when you press `u`.

On Linux, copying to the clipboard needs `xclip` (X11) or `wl-clipboard` (Wayland). Without one of them, CtxPack still builds the prompt and reports that the clipboard tool is missing.

```bash
# Debian, Ubuntu
sudo apt install xclip
# or, on Wayland
sudo apt install wl-clipboard
```

## Support

CtxPack is free under the MIT license. If it saves you a context window, you can send a tip:

| Network | Address |
| --- | --- |
| USDT (TRC20) | `YOUR_USDT_TRC20_ADDRESS` |
| TON | `YOUR_TON_ADDRESS` |

Replace the placeholders before publishing a wallet address. The same two lines appear in the in-app help.
