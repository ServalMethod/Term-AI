# TermAI

A terminal-style desktop chat client for **Qwen2.5-7B-Instruct**, running 100% locally on Windows 11 via [llama.cpp](https://github.com/ggml-org/llama.cpp). Built for an NVIDIA RTX GPU with at least 6 GB VRAM.

- Prompt-style interface with slash commands
- Streaming responses with live tokens/sec and VRAM readout
- Pin (always on top), Mini (compact) mode, and a global show/hide hotkey
- File attachments: text, code, CSV/JSON/XML/YAML, PDF, DOCX
- Chats saved locally as JSON
- No telemetry. The network is used only for the first-run download.

## Requirements

- Windows 11, NVIDIA GPU with a recent driver (6 GB VRAM or more recommended)
- Python 3.11 or 3.12 (only needed to run from source or build the .exe)
- About 6 GB free disk space (model ~4.7 GB, llama.cpp ~250 MB)

## Installation

### Option A: run from source

```
pip install -r requirements.txt
python termai.py
```

### Option B: build a standalone .exe

Double-click `build.bat`. It creates a virtual environment, installs dependencies, and runs PyInstaller. The result is `dist\TermAI\TermAI.exe`. Keep the whole `TermAI` folder together; you can move it anywhere.

## First run

On first launch TermAI downloads, then starts, everything it needs:

1. **llama.cpp** (CUDA build of `llama-server`), unpacked into `data\bin\`
2. **Qwen2.5-7B-Instruct Q4_K_M** (~4.7 GB), saved to `data\models\` and checked against its SHA-256 hash

Progress shows in the status bar. If you close the app mid-download, run it again (or type `/setup`) and the download resumes. After setup completes, the app makes no outside network calls.

If the automatic llama.cpp download fails, download a `win-cuda…x64` zip from the llama.cpp releases page and extract it into `data\bin\`, then run `/restart`.

## Basic use

Type a message and press **Enter**. Use **Shift+Enter** for a new line. Anything starting with `/` is a command (press **Tab** to complete).

### Keyboard

| Key | Action |
|---|---|
| Enter / Shift+Enter | Send / new line |
| Up / Down | Browse your previous inputs |
| Tab | Complete a slash command |
| Esc | Stop generation |
| Ctrl+L | Clear the screen |
| Ctrl+Shift+P | Pin (always on top) |
| Ctrl+Shift+M | Mini mode |
| Ctrl+Alt+J | Show / hide the window from anywhere (configurable) |

### Commands

| Command | Description |
|---|---|
| `/help` | List all commands |
| `/new` or `/clear` | Start a new chat |
| `/retry` | Regenerate the last answer |
| `/stop` | Stop generation |
| `/copy` | Copy the last answer to the clipboard |
| `/upload [path]` | Attach a file (opens a picker if no path is given) |
| `/files` | List pending attachments |
| `/detach [n]` | Remove one or all pending attachments |
| `/history` | List saved chats |
| `/load <n>` | Open chat number *n* from `/history` |
| `/delete <n>` | Delete chat number *n* from `/history` |
| `/pin` | Toggle always-on-top |
| `/mini` | Toggle compact mode (shows only the latest exchange) |
| `/hotkey [keys]` | Set the global hotkey, e.g. `/hotkey ctrl+alt+t` |
| `/cls` | Clear the screen (keeps the chat) |
| `/system [text\|reset]` | View or set the system prompt |
| `/temp <0-2>` | Set temperature |
| `/max <n>` | Max new tokens per answer |
| `/ctx <n>` | Context size; restarts the model |
| `/ngl <n>` | GPU layers (99 = all); restarts the model |
| `/quant <Q4_K_M\|Q3_K_M\|Q4_K_S\|Q5_K_M>` | Switch quantization (downloads if missing) |
| `/status` | Show current settings |
| `/restart` | Restart the model server |
| `/setup` | Re-run the first-run download and verification |
| `/quit` | Exit |

### Attaching files

Drag a file onto the window or use `/upload`. Supported: `.txt .md .csv .json .xml .yaml .log`, most source-code files, `.pdf` and `.docx`. The attachment is sent with your **next message**, so attach first, then ask your question. Files too large for the context window are truncated and the app tells you so. Scanned (image-only) PDFs have no extractable text.

## Tips for 6 GB VRAM

- The default context is **4096 tokens**; 8192 is usually fine. Beyond that, memory spills into system RAM and slows generation.
- If the model fails to load, the app automatically retries with fewer GPU layers. You can also try `/ctx 2048` or `/quant Q3_K_M`.
- The model server stops when you quit TermAI, which frees the VRAM and RAM it was using.

## Where things are stored

Everything lives in a `data\` folder next to the app:

| Path | Contents |
|---|---|
| `data\models\` | Model file |
| `data\bin\` | llama.cpp binaries |
| `data\chats\` | Saved chats (JSON, one per conversation) |
| `data\config.json` | Your settings |
| `data\server.log` | Log from the last model-server launch (check this if loading fails) |

To move or rebuild the app and keep everything, copy the `data\` folder with it.

## Troubleshooting

| Problem | Try |
|---|---|
| Hotkey warning on startup | Another app holds that combination. Pick another with `/hotkey`. |
| Setup fails or stalls | Run `/setup`; downloads resume. Check your connection or proxy. |
| Model won't load / CUDA errors | Update your NVIDIA driver; check `data\server.log`; try `/ctx 2048` or `/ngl 20`. |
| Answers cut off | Raise `/max`. |
| Slow responses | Lower `/ctx`, close other GPU-heavy apps, or check `/status` for the GPU layer count. |
