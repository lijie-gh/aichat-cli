# aichat

**English** · [简体中文](README.zh-CN.md)

Pure-chat AI command-line terminal. Single file (`aichat.py`), zero third-party dependencies (Python 3.8+ standard library only), **no tool calls ever** — `tools` / `functions` are never sent in requests. DeepSeek official API first, plus custom and local reverse-proxy APIs. Bilingual interface (English / 中文).

![aichat chatting with DeepSeek official API](docs/screenshots/01-chat-en.png)

*Real run against the DeepSeek official API (`deepseek-flash`): reasoning chain, final answer, latency and token usage.*

## Features

- **Pure chat, zero tools** — never sends `tools` / `functions`, never executes local commands.
- **opencode-style terminal UI (TUI, not a GUI)** — navigate with arrow keys + `Enter`; press `1–9` in popups to select directly; type `/` for a filtered command palette (`Tab` to complete). Help and settings open as temporary popups that never enter chat history.
- **Quick bar = 3 items only** — **Thinking** (show/hide reasoning), **Effort**, **Stream**. **Temperature and Skills are not on the quick bar** (`/temp`, `/skill`).
- **Effort levels fetched from server `/models`** — reads `effort.supported_levels` / `default_level` live (DeepSeek currently returns `low` / `high` / `max`), plus protocol-level `default` (omit `reasoning_effort`) and `none` (disable thinking). Never hardcoded.
- **Custom skills only, never auto-used** — no built-in skills. Create your own with `/skill new`; a skill only takes effect after `/skill use`, and only for the current session (cleared on `/new` or `/load`).
- **Multi-chat & multi-location storage** — each `.json` chat file holds multiple conversations, and you can mount multiple folders or files. Default is one dedicated `chats.json` next to `aichat.py`.
- **Multi-provider & local reverse proxy** — DeepSeek (default), OpenAI, Anthropic, Gemini, Kimi, Zhipu, Qwen, SiliconFlow, OpenRouter, custom providers (`openai` / `anthropic` / `gemini` protocols), and **local reverse-proxy APIs (non-Ollama)** via `/provider local`.
- **Bilingual UI** — switch anytime with `/lang zh` or `/lang en`.

## Screenshots

| Reasoning effort from server `/models` (`/effort`) | Multi-location storage manager (`/store`) |
| :---: | :---: |
| ![Effort picker](docs/screenshots/02-effort-picker.png) | ![Store manager](docs/screenshots/03-store-manager.png) |

## Quick start

```bash
# Full-screen TUI (recommended)
python aichat.py

# One-shot query (also: python aichat.py - < prompt.txt)
python aichat.py "Explain MoE in one sentence" --quiet

# Session-only overrides (never written to config.json)
python aichat.py --provider deepseek --model deepseek-chat --lang en
python aichat.py --plain   # simple line-by-line mode (auto-used when piped)
```

- **What is `aichat.cmd`?** Just a 3-line Windows wrapper: it sets `PYTHONUTF8=1` and runs `python "%~dp0aichat.py" %*` (ensuring clean UTF-8 Chinese and passing arguments through). `python aichat.py` works directly on any OS.
- **Set your API key** (default DeepSeek `https://api.deepseek.com`): run `/apikey sk-...` inside the app (saved to `config.json`), set env `DEEPSEEK_API_KEY`, or pass `--api-key` (not saved). Other presets use `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, etc.

## Commands

Type `/` in the TUI to browse with `↑↓` + `Enter`; in popups press `1–9` for direct selection, `Esc` to cancel.

| Command | Description |
| --- | --- |
| `/new` (`/clear`) · `/save [name]` | Start a new chat (old chats kept) · save current chat |
| `/load` · `/sessions` | Switch saved chat · list conversations across all chat files |
| `/model [name\|index]` | List models (live from `/models` when supported) or switch model |
| `/provider` · `/provider local <url> [proto] [model]` | Switch provider · configure local reverse proxy (non-Ollama; `proto`: `openai`/`anthropic`/`gemini`) |
| `/provider add <name> <url> [proto] [model]` | Add a custom API provider |
| `/effort [default\|none\|<level>]` | Set reasoning effort (levels fetched live from server `/models`) |
| `/think [on\|off]` · `/stream [on\|off]` | Toggle reasoning display · streaming output |
| `/temp [val\|off]` · `/top_p` · `/max` | Sampling parameters (session only; not on quick bar) |
| `/skill` · `/skill use <name\|idx>` · `/skill off` | Manage custom skills · manually enable · disable |
| `/skill new <name> <instruction>` | Create a custom skill (never auto-enabled) |
| `/system [text\|-c]` | Show / set / clear system prompt (session only) |
| `/lang [zh\|en]` · `/export [path]` · `/usage` | Switch UI language · export Markdown · token usage |
| `/retry` · `/undo [n]` · `/history` · `/exit` | Regenerate reply · undo n turns · browse history · quit |

## Chat storage (`/store`)

Default chat file is **`chats.json` next to `aichat.py`** (auto-created on startup; full-screen TUI auto-saves there, `--plain` line mode saves on `/save`). Each chat file holds multiple conversations, and multiple locations can be active:

| Subcommand | Effect |
| --- | --- |
| `/store` or `/store open` | Open interactive storage manager |
| `/store add <p1;p2>` | Add folder(s) (`<folder>/chats.json`) or `.json` file(s); separate with `;` |
| `/store use <index\|path>` | Choose which chat file new conversations are written to |
| `/store set <p1;p2>` · `/store rm <i\|path>` | Replace list · remove from list (**never deletes files on disk**) |
| `/store merge [target]` · `/store default` | Merge chats from all locations into one file (deduplicated, sources kept) · reset to default |

- **Local reverse proxy example (non-Ollama)**: `/provider local http://127.0.0.1:8080/v1 openai my-model` — localhost/LAN addresses connect directly by default (no system proxy) and require no key unless set. Use `--proxy` for remote APIs behind a proxy.
- **Env overrides**: `AICHAT_CHAT_FILE` (default chat file path), `AICHAT_HOME` (config directory).

## Language & data persistence

- **UI language**: follows OS language by default. `/lang` saves `"lang"` in `storage.json`; `--lang` or `AICHAT_LANG` only affects the current run.

| File | Location | What is stored |
| --- | --- | --- |
| Chat file(s) | Default `chats.json` next to `aichat.py` | Conversations only: title/timestamps + message `role` / `content` / `ts` (no reasoning, usage or skills) |
| `config.json` | `~/.aichat/` | Connection identity only: providers (base_url, API keys), current provider/model, timeout, version |
| `storage.json` | `~/.aichat/` | Chat file locations, active write target, legacy toggle, UI language |

**Never written to config or chat files:** `/help` and menu views, system prompts, temperature / top_p / max_tokens, reasoning effort, active skill, token usage.

MIT License ([LICENSE](LICENSE))
