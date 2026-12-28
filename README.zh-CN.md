# aichat

[English](README.md) · **简体中文**

纯聊天 AI 命令行终端。单文件（`aichat.py`），零第三方依赖（只需 Python 3.8+ 标准库），**永不包含工具调用**——请求体里绝不出现 `tools` / `functions`。优先适配 DeepSeek 官方 API，原生支持 OpenAI / Anthropic / Gemini / xAI 等共 16 家内置服务商，支持本地反代 API，界面支持中英双语切换。

![中文界面真实调用 DeepSeek 实测](docs/screenshots/04-chat-zh.png)

*中文界面真实调用 DeepSeek 官方 API（`deepseek-flash`）实测：思考过程、正文回答、耗时与 token 统计完整显示。海外各模型适配按官方接口规范实现并通过本地协议模拟测试；本机无各家海外 Key，真实联网调用需填入你自己的 Key 实测。*

## 特点

- **纯聊天、零工具调用**：永不发送 `tools` / `functions`，不执行本地命令。
- **opencode 风格的纯终端界面（TUI，不是图形 UI）**：方向键 + `Enter` 选择，弹窗按 `1–9` 数字直选，输入 `/` 弹出过滤命令面板。帮助和设置都是临时弹窗，**绝不写进聊天记录**。
- **底部快捷条只有 3 项**：**思考过程**（显示/隐藏）、**思考强度**、**流式输出**。温度和技能走 `/temp`、`/skill`，不进快捷条。
- **技能全部自定义、绝不自动使用**：无内置技能，自己用 `/skill new` 创建，手动 `/skill use` 才生效（仅本次运行有效，`/new` 或切换对话即清空）。
- **多对话 + 多位置多聊天文件**：一个 `.json` 聊天文件可存多段对话，也能同时挂载多个文件夹或 `.json` 文件；默认放在 `aichat.py` 同目录的 `chats.json`。
- **中英双语**：输入 `/lang en` 或 `/lang zh` 随时切换。

## 内置服务商（16 家预设）

| 预设名 | 协议 | 默认模型（括号内为其它内置示例，均可用 `/model fetch` 拉全量） | Key 环境变量 |
| --- | --- | --- | --- |
| `deepseek`（默认） | OpenAI | `deepseek-chat`（另有 `deepseek-reasoner`） | `DEEPSEEK_API_KEY` |
| `openai` | OpenAI | `gpt-6-luna`（另有 `gpt-6.3-astra`、`gpt-6.2-sol`、`gpt-6.1-terra`、`gpt-5.5`、`o4-mini`、`gpt-4o` 等） | `OPENAI_API_KEY` |
| `anthropic` | Anthropic | `claude-sonnet-4-6`（另有 `claude-opus-4-7`、`claude-opus-4-6`、`claude-haiku-4-5` 等） | `ANTHROPIC_API_KEY` |
| `gemini` | Gemini | `gemini-3.8-flash`（另有 `gemini-4-argon`、`gemini-3.1-pro-preview`、`gemini-2.5-flash` 等） | `GEMINI_API_KEY` |
| `xai` | OpenAI | `grok-4.7` | `XAI_API_KEY` |
| `mistral` | OpenAI | `mistral-small-latest`（`mistral-large-latest`、Magistral 等） | `MISTRAL_API_KEY` |
| `groq` | OpenAI | `openai/gpt-oss-120b`（Llama 3.3 / 3.1 等） | `GROQ_API_KEY` |
| `together` | OpenAI | `openai/gpt-oss-20b`（Llama、Qwen、DeepSeek、Kimi 等） | `TOGETHER_API_KEY` |
| `azure` | OpenAI | 按下方 Azure 部署地址配置 | `AZURE_OPENAI_API_KEY` |
| `openrouter` | OpenAI | `deepseek/deepseek-chat`（可 `/model fetch` 拉取全平台上百模型） | `OPENROUTER_API_KEY` |
| `moonshot` · `zhipu` · `qwen` · `siliconflow` | OpenAI | `kimi-latest` · `glm-4.5` · `qwen-plus` · DeepSeek-V3 | `MOONSHOT_API_KEY` · `ZHIPU_API_KEY` · `DASHSCOPE_API_KEY` · `SILICONFLOW_API_KEY` |
| `ollama` · `local`（本地反代，非 Ollama） | OpenAI | 本地模型 / 自建反代地址 | 按需 |

**各协议参数与思考强度适配：**
- **思考强度向服务端索要、不本地写死厂商档位**：DeepSeek 直接读 `/models` 的 `effort.supported_levels`；对 `/models` 不返回 `effort` 枚举的内置 OpenAI / Anthropic / Gemini / xAI，会用极小探针向服务端参数校验层询问合法档位（只展示服务端返回的枚举）。固定提供 `default`（不发 effort，跟随服务端默认）和 `none`（关思考）；若服务端不给枚举列表，只额外给“手动输入档位”入口，把你输入的档位名原样发给服务端裁决，代码不预置档位。自定义服务商与本地反代仍严格只认 `/models` 里的 `effort` 元数据。
- **OpenAI GPT-5 / GPT-6 / o 系列推理模型**：自动改用 `max_completion_tokens` 并省略 `temperature`/`top_p`；Chat Completions 下 `reasoning_effort=max` 遇不支持自动回退 `xhigh`，`none` 被拒时省略 effort 并给出提示。注意：OpenAI Chat Completions 只返回 `reasoning_tokens` 用量统计，不返回思维链原文。
- **Anthropic Claude**：Opus 4.7 / Sonnet 4.6 使用 adaptive thinking（`thinking.type=adaptive` + `display: summarized`）配合 `output_config.effort`；旧模型自动回退 `budget_tokens`；思考开启时不发 `temperature`/`top_p`；`default` 不发 `thinking`，`none` 发 `disabled`。
- **Google Gemini**：Gemini 3 发送 `generationConfig.thinkingConfig`（大写 `thinkingLevel` + `includeThoughts`），解析 `thought: true` 思考文本与 `thoughtsTokenCount`；旧 Gemini 2.5 或不支持 `thinkingLevel` 的模型自动回退 `thinkingBudget`。
- **Azure OpenAI**：自动使用 `api-key` 请求头（不发 Bearer），自动保留或补充 `api-version` 查询参数。
- **实时模型列表（`/model fetch`）**：直接从服务端 `/models` 拉取当前 Key 可用模型（支持 OpenAI / Anthropic / Gemini 三种列表格式），自动过滤嵌入、语音、绘图等非聊天模型，用方向键或数字键选择。

## 实测截图

| 思考强度选择弹窗 | 多位置聊天存储管理（`/store`） |
| :---: | :---: |
| ![思考强度弹窗](docs/screenshots/02-effort-picker.png) | ![存储管理弹窗](docs/screenshots/03-store-manager.png) |

## 快速开始

```bash
python aichat.py                          # 全屏 TUI（推荐）
python aichat.py "用一句话解释什么是 MoE" --quiet   # 一次性提问
python aichat.py --plain                  # 简单逐行模式（管道输入自动启用）

# 海外模型：先设环境变量再指定服务商/模型
# PowerShell: $env:OPENAI_API_KEY="sk-..."    Linux/macOS: export OPENAI_API_KEY=sk-...
python aichat.py --provider openai --model gpt-6-luna
```

- **设置 Key**：设置上表的环境变量；或程序内 `/apikey <key>`（写入 `~/.aichat/config.json` 保存）；或 `--api-key`（仅本次运行不保存）。切换服务商后用 `/model` 或 `/model fetch` 选模型。
- **Azure 用法**：先 `/provider azure`，再 `/provider url https://你的资源名.openai.azure.com/openai/deployments/你的部署名`（可带 `?api-version=2024-10-21`），设置 Key 后 `/model fetch` 或 `/model` 使用。
- **本地反代（非 Ollama）**：`/provider local http://127.0.0.1:8080/v1 openai 模型名`——本机与内网地址默认直连（不走系统代理）且默认无需 Key；远程接口走代理加 `--proxy`。
- **`aichat.cmd` 是干什么的？** 只是一个几行的 Windows 小包装脚本：先 `set PYTHONUTF8=1` 防中文乱码，再执行 `python "%~dp0aichat.py" %*`。直接运行 `python aichat.py` 效果一样，跨平台通用。

## 常用命令

在全屏界面输入 `/` 用 `↑↓` + `Enter` 选择；弹窗内可按 `1–9` 直选，`Esc` 取消。

| 命令 | 作用 |
| --- | --- |
| `/new`（`/clear`） · `/save [名称]` | 新建对话（旧对话保留）· 保存当前对话 |
| `/load` · `/sessions` | 切换已保存对话 · 跨聊天文件查看对话列表 |
| `/model` · `/model presets` · `/model fetch` | 模型弹窗（预设+拉取入口）· 只看预设列表 · 从服务端实时拉取 `/models` 列表 |
| `/model <名称\|序号>` | 直接按模型名或序号切换模型 |
| `/provider` · `/provider local <地址> [协议] [模型]` | 切换服务商 · 配置本地反代（协议 `openai` / `anthropic` / `gemini`） |
| `/provider add <名称> <地址> [协议] [模型]` · `/provider url <地址>` | 添加自定义服务商 · 修改当前服务商地址（适合 Azure 部署地址） |
| `/effort [default\|none\|<档位>]` | 设置思考强度（档位向服务端获取；服务端未枚举时支持手动输入透传） |
| `/think [on\|off]` · `/stream [on\|off]` | 思考过程显示开关 · 流式输出开关 |
| `/temp [值\|off]` · `/top_p` · `/max` | 温度等采样参数（仅本次运行有效，不进快捷条） |
| `/skill` · `/skill new <名称> <指令>` · `/skill use <名称\|序号>` | 管理自定义技能 · 创建 · 手动启用（`/skill off` 停用） |
| `/system [文本\|-c]` | 查看 / 设置 / 清除系统提示词（仅本次运行有效） |
| `/lang [zh\|en]` · `/export [路径]` · `/usage` | 切换界面语言 · 导出 Markdown · 查看 token 用量 |
| `/retry` · `/undo [n]` · `/history` · `/exit` | 重答上一条 · 撤回 n 轮 · 查看历史 · 退出 |

## 聊天记录存放（`/store`）与保存边界

默认聊天文件是 **`aichat.py` 同目录下的 `chats.json`**（启动即自动创建；全屏 TUI 自动保存，`--plain` 在 `/save` 时保存）。每个文件可存多段对话，也能挂载多个文件夹或 `.json` 文件。

- `/store` 打开管理弹窗 · `/store add <路径1;路径2>` 添加位置（文件夹对应 `<文件夹>/chats.json`，或直接 `.json` 文件）· `/store use <序号|路径>` 指定当前写入文件
- `/store set <p1;p2>` / `/store rm <序号|路径>` 替换 / 移除位置（**绝不删除磁盘文件**）· `/store merge [目标]` 合并去重（保留源文件）· `/store default` 恢复默认
- 环境变量：`AICHAT_CHAT_FILE`（指定默认聊天文件路径）、`AICHAT_HOME`（指定配置目录）。

| 文件 | 位置 | 保存内容 |
| --- | --- | --- |
| 聊天文件 | 默认 py 同目录 `chats.json` | 只存对话：标题/时间戳和每条消息的 `role` / `content` / `ts`（不存思考过程、用量、技能） |
| `config.json` | `~/.aichat/` | 只存连接身份：服务商（base_url、API Key）、当前 provider/model、超时、版本 |
| `storage.json` | `~/.aichat/` | 聊天文件位置列表、当前写入目标、旧目录开关、界面语言（`/lang` 记在这里；`--lang` / `AICHAT_LANG` 仅本次有效） |

**绝不写入配置或聊天文件的内容**：`/help` 与菜单界面、系统提示词、温度 / top_p / max_tokens、思考强度、当前启用的技能、token 用量——全部仅本次运行有效。

MIT 开源协议（[LICENSE](LICENSE)）
