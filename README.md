# aichat — Pure-Chat AI Terminal / 纯聊天 AI 命令行终端

**[English](#english) · [中文](#中文)** ｜ Single-file, zero-dependency Python CLI · **No tool calls ever (`tools` / `functions` are never sent)** · DeepSeek official first.

单文件零依赖纯聊天终端：**永不携带工具调用**，优先适配 DeepSeek 官方 API，支持自定义与本地反代 API，中英双语界面。

---

# English

`aichat.py` is a pure command-line chat terminal — an opencode-inspired **TUI, not a GUI**, using only the Python 3.8+ standard library. Requests carry only `model`, `messages` and sampling/thinking parameters — **never `tools` or `functions`**, and nothing runs locally.

![aichat chatting with DeepSeek official API](docs/screenshots/01-chat-en.png)

*Real run on the DeepSeek official API (`deepseek-flash`): reasoning chain, final answer, latency and token usage.*

## Highlights

- **Keyboard-first, pure terminal menus** — `←→↑↓` + `Enter` everywhere; number keys `1–9` directly select popup items; typing `/` opens a filtered command palette (`Tab` completes). Help and settings open as temporary popups that never enter chat history.
- **Bottom quick bar = 3 items only** — **Thinking** (show/hide reasoning), **Effort**, **Stream** (adjust with arrow keys). **Temperature and Skills are not in the quick bar** (`/temp`, `/skill`).
- **Effort levels fetched from server `/models`** — reads `effort.supported_levels` / `default_level` live (DeepSeek currently returns `low` / `high` / `max`), plus protocol-level `default` (omit `reasoning_effort`) and `none` (disable thinking). Never hardcoded.
- **Custom skills only, never auto-used** — zero built-in skills; create with `/skill new`, enable only manually via `/skill use` (session-only, cleared on `/new` or `/load`).
- **Multi-chat & multi-file storage (`/store`)** — each `.json` chat file holds many conversations; multiple folders/files can be mounted and switched. Default is one dedicated `chats.json` next to `aichat.py`.
- **Multi-provider + local reverse proxy** — DeepSeek (default), OpenAI, Anthropic, Gemini, Kimi, Zhipu, Qwen, SiliconFlow, OpenRouter, custom providers (`openai` / `anthropic` / `gemini` protocols), and **local reverse-proxy APIs (non-Ollama)** via `/provider local`.

## Screenshots

| Effort levels from server `/models` (`/effort`) | Multi-location storage manager (`/store`) |
| :---: | :---: |
| ![Effort picker](docs/screenshots/02-effort-picker.png) | ![Store manager](docs/screenshots/03-store-manager.png) |

## Quick start

```bash
# Full-screen TUI (recommended)
python aichat.py

# One-shot query (also: python aichat.py - < prompt.txt)
python aichat.py "Explain MoE in one sentence" --quiet

# Session-only overrides (never saved to config.json)
python aichat.py --provider deepseek --model deepseek-chat --lang en
python aichat.py --plain   # plain line-by-line mode (auto-used when piped)
```

- **What is `aichat.cmd`?** A 3-line Windows wrapper that simply runs `set PYTHONUTF8=1` then `python "%~dp0aichat.py" %*` (so UTF-8 Chinese works cleanly and arguments pass straight through). Run `python aichat.py` directly on any OS.
- **Set API key** (DeepSeek default `https://api.deepseek.com`): `/apikey sk-...` inside the app, or env `DEEPSEEK_API_KEY`, or `python aichat.py --api-key sk-...` (not saved). Other presets use `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, etc.

## Common commands

Type `/` in the TUI to browse with `↑↓` + `Enter`; in popups press `1–9` to pick directly, `Esc` to cancel.

| Command | Description |
| --- | --- |
| `/new` (`/clear`) · `/save [name]` | New chat context (old chats kept) · save current chat |
| `/load` · `/sessions` | Load saved chat · list conversations across all chat files |
| `/model [name\|index]` | List models (live from `/models` when supported) or switch model |
| `/provider` · `/provider <name>` | List / switch providers |
| `/provider local <url> [proto] [model]` | Quick-configure local reverse-proxy API (non-Ollama, `proto`: `openai` default / `anthropic` / `gemini`) |
| `/provider add <name> <url> [proto] [model]` | Add a custom API provider |
| `/effort [default\|none\|<level>]` | Pick or set reasoning effort (levels fetched live from server `/models`) |
| `/think [on\|off]` · `/stream [on\|off]` | Toggle reasoning display · streaming output |
| `/temp [val\|off]` · `/top_p` · `/max` | Sampling parameters (session only; not on quick bar) |
| `/skill` · `/skill use <name\|idx>` · `/skill off` | Manage custom skills · manually enable · disable |
| `/skill new <name> <instruction>` | Create a custom skill (never auto-enabled) |
| `/system [text\|-c]` | Show / set / clear system prompt (session only) |
| `/lang [zh\|en]` · `/export [path]` · `/usage` | Switch language · export Markdown · token usage |
| `/retry` · `/undo [n]` · `/history` · `/exit` | Regenerate reply · undo n turns · history · quit |

## Chat storage (`/store`)

Default chat file: **`chats.json` in the same folder as `aichat.py`** (auto-created on startup; full-screen TUI auto-saves there, `--plain` mode saves on `/save`). Each file stores many conversations, and you can mount several locations:

| Subcommand | Effect |
| --- | --- |
| `/store` or `/store open` | Interactive storage manager (arrow keys / numbers) |
| `/store add <p1;p2>` | Add folder(s) (`<folder>/chats.json`) or `.json` file(s); separate with `;` |
| `/store use <index\|path>` | Set which chat file new conversations are written to |
| `/store set <p1;p2>` · `/store rm <i\|path>` | Replace location list · remove from list (**never deletes files on disk**) |
| `/store merge [target]` · `/store default` | Merge chats from all locations into one file (dedup, sources kept) · reset to default |

Env overrides: `AICHAT_CHAT_FILE` (default chat file), `AICHAT_HOME` (config directory).

## Local reverse-proxy example (non-Ollama)

For local new-api / one-api / vLLM / LiteLLM or other OpenAI-compatible relays:

```text
/provider local http://127.0.0.1:8080/v1 openai my-model
/apikey <key-if-needed>
/model
```

Localhost / LAN addresses connect directly by default (no system proxy) and need no key unless set. For remote APIs behind a proxy use `--proxy http://127.0.0.1:port`.

## Language & data persistence

- **Language**: default follows OS language. `/lang en` or `/lang zh` switches immediately and saves `"lang"` in `storage.json`; `--lang` or `AICHAT_LANG` applies only to the current run.
- **What is saved:**

| File | Location | Contents |
| --- | --- | --- |
| Chat file(s) | `chats.json` next to `aichat.py` by default | Conversations only: title/timestamps + message `role` / `content` / `ts` (no reasoning chains, usage or skills) |
| `config.json` | `~/.aichat/` | Connection identity only: providers (base_url, API keys), current provider/model, timeout, version |
| `storage.json` | `~/.aichat/` | Chat file locations, active write target, legacy toggle, UI language |

- **Never written to config or chat files**: `/help` and menu views, system prompts, temperature / top_p / max_tokens, reasoning effort, active skill, token usage.

MIT License ([LICENSE](LICENSE)) · Repository: <https://github.com/lijie-gh/aichat-cli>

---

# 中文

`aichat.py` 是一个纯命令行聊天终端，界面像 opencode 风格的 **TUI（不是图形界面）**，只用 Python 3.8+ 标准库。请求体只有模型、消息和采样/思考参数，**永远不发送 `tools` / `functions`**，不执行任何本地命令。

![中文界面真实调用 DeepSeek 实测](docs/screenshots/04-chat-zh.png)

*中文界面真实调用 DeepSeek 官方 API 实测（思考强度与存储弹窗的实测截图见上方 English 部分）。*

## 核心特点

- **纯终端键盘操作**：`←→↑↓` + `Enter` 选择菜单；弹窗里数字键 `1–9` 直接选中；输入 `/` 弹出过滤命令面板，`Tab` 补全。帮助、设置都是临时弹窗，关闭即消失，**绝不写进聊天记录**。
- **底部快捷条只有 3 项**：**思考过程**（显示/隐藏）、**思考强度**、**流式输出**，方向键直接调整。**温度和技能不放进快捷条**，走 `/temp` 和 `/skill`。
- **思考强度实时向服务端索要**：`/effort` 读取服务端 `/models` 的 `effort.supported_levels` / `default_level`（DeepSeek 当前为 `low` / `high` / `max`），不本地编造档位；另有 `default`（不发该参数，跟随服务端默认）和 `none`（关闭思考）。
- **技能全自定义、绝不自动使用**：无内置技能，全部用 `/skill new` 创建；保存后也不会自动生效，只能手动 `/skill use` 启用，**仅本次运行有效**，`/new` 或切换对话即失效。
- **多对话 + 多位置多聊天文件**：一个 `.json` 文件存多段对话，也能同时配置多个位置用 `/store` 管理；默认集中放在 `aichat.py` 同目录的 `chats.json`。
- **多服务商 + 本地反代**：内置 DeepSeek（默认优先）、OpenAI、Claude、Gemini、Kimi、智谱、通义、硅基流动、OpenRouter、Ollama、自定义服务商（`openai` / `anthropic` / `gemini` 协议），以及专门的**本地反代 API（非 Ollama）** `/provider local`。
- **中英双语**：`/lang zh` 或 `/lang en` 随时切换。

## 快速开始与 `.cmd` 说明

```bash
python aichat.py                                  # 进入全屏 TUI
python aichat.py "用一句话解释 MoE" --quiet        # 一次性提问后退出
python aichat.py --model deepseek-chat --lang zh   # 临时指定参数（不写配置）
python aichat.py --plain                          # 逐行简单模式（管道输入时自动启用）
```

- **`aichat.cmd` 是干什么的？** 它只是一个 3 行的 Windows 启动小脚本：先 `set PYTHONUTF8=1`（保证中文编码正常），再执行 `python "%~dp0aichat.py" %*` 把参数原样传给 `aichat.py`。不想用脚本直接运行 `python aichat.py` 效果完全一样。
- **设置 Key**（默认 DeepSeek 官方）：程序内 `/apikey sk-...`（存入 `config.json`），或环境变量 `DEEPSEEK_API_KEY`（其他服务商用各自的 `OPENAI_API_KEY` 等），或启动参数 `--api-key`（仅本次有效）。

## 常用命令

输入 `/` 弹出命令列表用 `↑↓` 选择、`Enter` 打开；弹窗内可按数字 `1–9` 直选，`Esc` 关闭。

| 命令 | 说明 |
| --- | --- |
| `/new`（`/clear`） · `/save [名称]` | 新建对话（旧对话保留）· 保存当前对话 |
| `/load` · `/sessions` | 切换已保存对话 · 跨聊天文件查看对话列表 |
| `/model [名称\|序号]` | 查看模型列表（支持时实时拉取 `/models`）或切换模型 |
| `/provider` · `/provider local <地址> [协议] [模型]` | 切换服务商 · 配置本地反代 API（非 Ollama，协议可选 `openai`/`anthropic`/`gemini`） |
| `/provider add <名称> <地址> [协议] [模型]` | 添加自定义 API 服务商 |
| `/effort [default\|none\|<档位>]` | 查看 / 设置思考强度（档位来自服务端 `/models`） |
| `/think [on\|off]` · `/stream [on\|off]` | 思考过程显示开关 · 流式输出开关 |
| `/temp [值\|off]` · `/top_p` · `/max` | 温度等采样参数（仅本次运行有效，不在快捷条） |
| `/skill` · `/skill use <名称\|序号>` · `/skill off` | 管理自定义技能 · 手动启用 · 停用 |
| `/skill new <名称> <指令>` | 新建自定义技能（绝不自动启用） |
| `/system [文本\|-c]` | 系统提示词（仅本次运行有效） |
| `/lang [zh\|en]` · `/export [路径]` · `/usage` | 切换语言 · 导出 Markdown · 查看 token 用量 |
| `/retry` · `/undo [n]` · `/history` · `/exit` | 重答上一条 · 撤回 n 轮 · 查看历史 · 退出 |

## 聊天记录存放（`/store`）

默认存放在 `aichat.py` 同目录的专用文件 **`chats.json`**（启动自动创建；全屏模式自动保存，`--plain` 行模式在 `/save` 时保存）。每个聊天文件可存多段对话，也能添加多个位置：

- `/store` 或 `/store open`：打开方向键可操作的存储管理器。
- `/store add <路径>`：添加文件夹（用 `<文件夹>/chats.json`）或 `.json` 文件，多个用 `;` 分隔；`/store use <序号|路径>`：切换新对话写入哪个文件。
- `/store set <p1;p2>` 替换列表；`/store rm <序号|路径>` 仅从列表移除（**不删除磁盘文件**）。
- `/store merge [目标]` 合并各位置对话到一个文件（去重、保留源文件）；`/store default` 恢复默认。
- 本地反代示例：`/provider local http://127.0.0.1:8080/v1 openai 模型名`（本机/内网自动直连、默认无需 Key；需要代理的远程接口用 `--proxy`）。
- 环境变量：`AICHAT_CHAT_FILE`（指定默认聊天文件）、`AICHAT_HOME`（指定配置目录）。

## 语言与落盘边界

- **语言**：默认跟随系统语言；`/lang` 切换会记入 `storage.json` 的 `lang`；`--lang` 或 `AICHAT_LANG` 只对本次运行有效。
- **聊天文件（默认同目录 `chats.json`）**：只存对话标题/时间戳和消息的 `role` / `content` / `ts`，不存思考过程、用量或技能。
- **`config.json`（`~/.aichat/`）**：只存连接身份（服务商、base_url、API Key、当前 provider/model、超时、版本）。
- **`storage.json`（`~/.aichat/`）**：只存聊天文件位置列表、写入目标、旧目录开关和语言 `lang`。
- **绝不落盘到 config 或聊天文件**：`/help` 与菜单、系统提示词、温度/top_p/max_tokens、思考强度、当前技能、token 用量。

MIT 协议（[LICENSE](LICENSE)）· 仓库：<https://github.com/lijie-gh/aichat-cli>
