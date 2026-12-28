# aichat

**English** · [简体中文](README.zh-CN.md)

Pure-chat AI command-line terminal. Single file (`aichat.py`), zero third-party dependencies (Python 3.8+ standard library only), **no tool calls ever** — `tools` / `functions` are never sent in requests. DeepSeek official API first, with native OpenAI / Anthropic / Gemini / xAI and 16 built-in providers. Bilingual interface (English / 中文).

![aichat chatting with DeepSeek official API](docs/screenshots/01-chat-en.png)

*Real run against the DeepSeek official API (`deepseek-flash`): reasoning chain, final answer, latency and token usage. Foreign providers are implemented to official specs and verified via local protocol mocks; live calls to OpenAI / Claude / Gemini / etc. require your own API keys.*

## Features

- **Pure chat, zero tools** — never sends `tools` / `functions`, never executes local commands.
- **opencode-style terminal UI (TUI, not a GUI)** — arrow keys + `Enter`, `1–9` direct selection in popups, `/` for the filtered command palette. Help and settings are temporary popups, never saved into chat history.
- **Quick bar = 3 items only** — **Thinking** (show/hide reasoning), **Effort**, **Stream**. Temperature and skills live in `/temp` and `/skill`, not on the quick bar.
- **Custom skills only, never auto-used** — no built-in skills; create with `/skill new` and enable manually with `/skill use` (session-only, cleared on `/new` or `/load`).
- **Multi-chat & multi-location storage** — each `.json` chat file holds multiple conversations and multiple locations can be mounted. Default is one `chats.json` next to `aichat.py`.
- **Bilingual UI** — switch anytime with `/lang zh` or `/lang en`.

## Providers (16 presets)

| Preset | Protocol | Default model | Key env var |
| --- | --- | --- | --- |
| `deepseek` (default) | OpenAI | `deepseek-chat` (`deepseek-reasoner` also listed) | `DEEPSEEK_API_KEY` |
| `openai` | OpenAI | `gpt-6-luna` (also `gpt-6.3-astra`, `gpt-6.2-sol`, `gpt-6.1-terra`, `gpt-5.5`, `o4-mini`, `gpt-4o`, …) | `OPENAI_API_KEY` |
| `anthropic` | Anthropic | `claude-sonnet-4-6` (also `claude-opus-4-7`, `claude-opus-4-6`, `claude-haiku-4-5`, …) | `ANTHROPIC_API_KEY` |
| `gemini` | Gemini | `gemini-3.8-flash` (also `gemini-4-argon`, `gemini-3.1-pro-preview`, `gemini-2.5-flash`, …) | `GEMINI_API_KEY` |
| `xai` | OpenAI | `grok-4.7` | `XAI_API_KEY` |
| `mistral` | OpenAI | `mistral-small-latest` (`mistral-large-latest`, Magistral, …) | `MISTRAL_API_KEY` |
| `groq` | OpenAI | `openai/gpt-oss-120b` (Llama 3.3 / 3.1, …) | `GROQ_API_KEY` |
| `together` | OpenAI | `openai/gpt-oss-20b` (Llama, Qwen, DeepSeek, Kimi, …) | `TOGETHER_API_KEY` |
| `azure` | OpenAI | set via deployment URL below | `AZURE_OPENAI_API_KEY` |
| `openrouter` | OpenAI | `deepseek/deepseek-chat` (hundreds of models via `/model fetch`) | `OPENROUTER_API_KEY` |
| `moonshot` · `zhipu` · `qwen` · `siliconflow` | OpenAI | `kimi-latest` · `glm-4.5` · `qwen-plus` · DeepSeek-V3 | `MOONSHOT_API_KEY` · `ZHIPU_API_KEY` · `DASHSCOPE_API_KEY` · `SILICONFLOW_API_KEY` |
| `ollama` · `local` (non-Ollama reverse proxy) | OpenAI | local models / custom reverse proxy | optional |

**Protocol-specific adaptation:**
- **Effort from server, never hardcoded vendor lists**: DeepSeek reads `effort.supported_levels` from `/models`. For built-in OpenAI / Anthropic / Gemini / xAI whose `/models` omits `effort` enums, a minimal validation probe asks the server's own parameter checker for valid levels. Fixed options `default` (omit effort) and `none` (off) are always present; if the server does not enumerate levels, a manual option passes your typed level verbatim for the server to accept or reject. Custom providers and local reverse proxies only accept explicit `effort` metadata from `/models`.
- **OpenAI GPT-5 / GPT-6 / o-series**: automatically sends `max_completion_tokens` instead of `max_tokens` and omits `temperature` / `top_p` on strict reasoning models; `reasoning_effort=max` auto-falls back to `xhigh` on Chat Completions, and if `none` is rejected it omits effort with a notice. **Note:** OpenAI Chat Completions returns `reasoning_tokens` usage counts, not raw chain-of-thought text.
- **Anthropic Claude**: Opus 4.7 / Sonnet 4.6 use adaptive thinking (`thinking: adaptive` with `display: summarized`) + `output_config.effort`; older models auto-fall back to `budget_tokens`. Sampling params are omitted while thinking is on. `default` omits `thinking`; `none` sends `disabled`.
- **Google Gemini**: sends `generationConfig.thinkingConfig` (`thinkingLevel` + `includeThoughts`) on Gemini 3, parses `thought` parts and `thoughtsTokenCount`, and automatically falls back to `thinkingBudget` for Gemini 2.5 or models rejecting `thinkingLevel`.
- **Azure OpenAI**: uses `api-key` header (no Bearer) and handles `?api-version=...` query strings.
- **Live model list (`/model fetch`)**: pulls real-time models from server `/models` (OpenAI / Anthropic / Gemini formats), filters out embedding/TTS/image models, and lets you pick by arrow keys or number.

## Screenshots

| Effort picker | Multi-location storage manager (`/store`) |
| :---: | :---: |
| ![Effort picker](docs/screenshots/02-effort-picker.png) | ![Store manager](docs/screenshots/03-store-manager.png) |

## Quick start

```bash
python aichat.py                          # full-screen TUI (recommended)
python aichat.py "Explain MoE in one sentence" --quiet   # one-shot
python aichat.py --plain                  # simple line mode (auto-used when piped)

# Foreign providers (set env var, then switch inside app or via CLI flags)
export OPENAI_API_KEY=sk-...              # PowerShell: $env:OPENAI_API_KEY="sk-..."
python aichat.py --provider openai --model gpt-6-luna
```

- **Set API keys**: set the env vars above, or run `/apikey <key>` inside the app (saved to `~/.aichat/config.json`), or pass `--api-key` (this session only). Set `/provider <name>` then `/model` or `/model fetch` to pick models.
- **Azure example**: `/provider azure`, then `/provider url https://YOUR-RESOURCE.openai.azure.com/openai/deployments/YOUR-DEPLOYMENT` (append `?api-version=2024-10-21` if desired), set key with `/apikey` or `AZURE_OPENAI_API_KEY`.
- **Local reverse proxy (non-Ollama)**: `/provider local http://127.0.0.1:8080/v1 openai my-model` — localhost/LAN connects directly without system proxy and needs no key by default. Use `--proxy` for remote APIs behind a proxy.
- **What is `aichat.cmd`?** A tiny Windows wrapper that sets `PYTHONUTF8=1` and runs `python "%~dp0aichat.py" %*` (avoids Chinese encoding issues). `python aichat.py` works directly on any OS.

## Commands

Type `/` in the TUI to browse with `↑↓` + `Enter`; in popups press `1–9` for direct selection, `Esc` to cancel.

| Command | Description |
| --- | --- |
| `/new` (`/clear`) · `/save [name]` | Start a new chat (old chats kept) · save current chat |
| `/load` · `/sessions` | Switch saved chat · list conversations across all chat files |
| `/model` · `/model presets` · `/model fetch` | Model picker (presets + fetch entry) · preset-only list · pull live list from server `/models` |
| `/model <name\|index>` | Switch model directly by name or number |
| `/provider` · `/provider local <url> [proto] [model]` | Switch provider · configure local reverse proxy (`openai` / `anthropic` / `gemini` protocol) |
| `/provider add <name> <url> [proto] [model]` · `/provider url <url>` | Add custom provider · change current provider's base URL (handy for Azure) |
| `/effort [default\|none\|<level>]` | Set reasoning effort (levels fetched from server; manual input supported where server allows) |
| `/think [on\|off]` · `/stream [on\|off]` | Toggle reasoning display · streaming output |
| `/temp [val\|off]` · `/top_p` · `/max` | Sampling parameters (session only; not on quick bar) |
| `/skill` · `/skill new <name> <instruction>` · `/skill use <name\|idx>` | Manage custom skills · create · manually enable (`/skill off` disables) |
| `/system [text\|-c]` | Show / set / clear system prompt (session only) |
| `/lang [zh\|en]` · `/export [path]` · `/usage` | Switch UI language · export Markdown · token usage |
| `/retry` · `/undo [n]` · `/history` · `/exit` | Regenerate reply · undo n turns · browse history · quit |

## Chat storage (`/store`) & persistence

Default chat file is **`chats.json` next to `aichat.py`** (auto-created on startup; full-screen TUI auto-saves, `--plain` saves on `/save`). Each file holds multiple conversations, and you can mount multiple folders or `.json` files.

- `/store` — interactive manager · `/store add <p1;p2>` add folder(s) (`<folder>/chats.json`) or `.json` file(s) · `/store use <i|path>` choose write target
- `/store set <p1;p2>` / `/store rm <i|path>` — replace / remove locations (**never deletes files on disk**) · `/store merge [target]` — merge chats (deduplicated, sources kept) · `/store default` — reset
- Env overrides: `AICHAT_CHAT_FILE` (default chat file path), `AICHAT_HOME` (config directory).

| File | Location | What is stored |
| --- | --- | --- |
| Chat file(s) | Default `chats.json` next to `aichat.py` | Conversations only: title/timestamps + message `role` / `content` / `ts` |
| `config.json` | `~/.aichat/` | Connection identity only: providers (base_url, API keys), current provider/model, timeout, version |
| `storage.json` | `~/.aichat/` | Chat file locations, active write target, legacy toggle, UI language (`/lang` persists here; `--lang` / `AICHAT_LANG` session-only) |

**Never written to config or chat files:** `/help` and menu views, system prompts, temperature / top_p / max_tokens, reasoning effort, active skill, token usage.

MIT License ([LICENSE](LICENSE))
