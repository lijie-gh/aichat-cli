# aichat

[English](README.md) · **简体中文**

纯聊天 AI 命令行终端。单文件（`aichat.py`），零第三方依赖（只需 Python 3.8+ 标准库），**永不包含工具调用**——请求体里绝不出现 `tools` / `functions`。优先适配 DeepSeek 官方 API，同时支持自定义服务商与本地反代 API，界面支持中英双语切换。

![中文界面真实调用 DeepSeek 实测](docs/screenshots/04-chat-zh.png)

*中文界面真实调用 DeepSeek 官方 API（`deepseek-flash`）实测：思考过程、正文回答、耗时与 token 统计完整显示。*

## 特点

- **纯聊天、零工具调用**：永不发送 `tools` / `functions`，不执行本地命令。
- **opencode 风格的纯终端界面（TUI，不是图形 UI）**：方向键 + `Enter` 选择菜单；弹窗里按数字键 `1–9` 直接选中；输入 `/` 弹出过滤命令面板（`Tab` 补全）。帮助和设置都是临时弹窗，关闭即消失，**绝不写进聊天记录**。
- **底部快捷条只有 3 项**：**思考过程**（显示/隐藏）、**思考强度**、**流式输出**。**温度和技能不在快捷条里**，分别用 `/temp` 和 `/skill`。
- **思考强度档位向服务端索要**：实时读取服务端 `/models` 返回的 `effort.supported_levels` / `default_level`（DeepSeek 当前为 `low` / `high` / `max`），不在本地编造；另有协议级的 `default`（不发该参数，跟随服务端默认）和 `none`（关闭思考）。
- **技能全部自定义、绝不自动使用**：没有任何内置技能，全部自己用 `/skill new` 创建；只有手动 `/skill use` 才生效，且**仅本次运行有效**（`/new` 或切换对话即清空）。
- **多对话 + 多位置多聊天文件**：一个 `.json` 聊天文件可存多段对话，也能同时挂载多个文件夹或 `.json` 文件；默认集中放在 `aichat.py` 同目录的 `chats.json`。
- **多服务商 + 本地反代**：内置 DeepSeek（默认优先）、OpenAI、Claude、Gemini、Kimi、智谱、通义千问、硅基流动、OpenRouter、Ollama、自定义服务商（`openai` / `anthropic` / `gemini` 协议），以及专门的**本地反代 API（非 Ollama）** `/provider local`。
- **中英双语**：输入 `/lang en` 或 `/lang zh` 随时切换。

## 快速开始

```bash
# 全屏 TUI（推荐）
python aichat.py

# 一次性提问后退出（也支持：python aichat.py - < prompt.txt）
python aichat.py "用一句话解释什么是 MoE" --quiet

# 本次运行临时指定参数（绝不写入 config.json）
python aichat.py --provider deepseek --model deepseek-chat --lang zh
python aichat.py --plain   # 简单逐行模式（管道输入时自动启用）
```

- **`aichat.cmd` 是干什么的？** 只是一个 3 行的 Windows 小包装脚本：先 `set PYTHONUTF8=1`（避免中文编码乱码），再运行 `python "%~dp0aichat.py" %*`（原样传入参数）。直接运行 `python aichat.py` 效果完全一样，跨平台通用。
- **设置 API Key**（默认 DeepSeek 官方 `https://api.deepseek.com`）：程序内输入 `/apikey sk-...`（存入 `config.json`），或设环境变量 `DEEPSEEK_API_KEY`，或加启动参数 `--api-key`（不保存）。其他内置服务商对应 `OPENAI_API_KEY`、`ANTHROPIC_API_KEY`、`GEMINI_API_KEY` 等环境变量。

## 常用命令

在全屏界面输入 `/` 弹出命令菜单，用 `↑↓` + `Enter` 选择；弹窗里可按 `1–9` 数字直选，`Esc` 取消。

| 命令 | 作用 |
| --- | --- |
| `/new`（`/clear`） · `/save [名称]` | 新建对话（旧对话保留）· 保存当前对话 |
| `/load` · `/sessions` | 切换已保存对话 · 跨聊天文件查看对话列表 |
| `/model [名称\|序号]` | 查看模型列表（支持时实时拉取 `/models`）或切换模型 |
| `/provider` · `/provider local <地址> [协议] [模型]` | 切换服务商 · 配置本地反代（非 Ollama；协议 `openai`/`anthropic`/`gemini`） |
| `/provider add <名称> <地址> [协议] [模型]` | 添加自定义 API 服务商 |
| `/effort [default\|none\|<档位>]` | 查看 / 设置思考强度（档位实时取自服务端 `/models`） |
| `/think [on\|off]` · `/stream [on\|off]` | 思考过程显示开关 · 流式输出开关 |
| `/temp [值\|off]` · `/top_p` · `/max` | 温度等采样参数（仅本次运行有效，不进快捷条） |
| `/skill` · `/skill use <名称\|序号>` · `/skill off` | 管理自定义技能 · 手动启用 · 停用 |
| `/skill new <名称> <指令>` | 新建自定义技能（绝不自动启用） |
| `/system [文本\|-c]` | 查看 / 设置 / 清除系统提示词（仅本次运行有效） |
| `/lang [zh\|en]` · `/export [路径]` · `/usage` | 切换界面语言 · 导出 Markdown · 查看 token 用量 |
| `/retry` · `/undo [n]` · `/history` · `/exit` | 重答上一条 · 撤回 n 轮 · 查看历史 · 退出 |

## 聊天记录存放（`/store`）

默认聊天文件是 **`aichat.py` 同目录下的 `chats.json`**（启动即自动创建；全屏 TUI 自动保存，`--plain` 行模式在 `/save` 时保存）。每个聊天文件里可以存多段对话，还能配置多个存放位置：

| 子命令 | 作用 |
| --- | --- |
| `/store` 或 `/store open` | 打开方向键可操作的存储管理弹窗 |
| `/store add <路径1;路径2>` | 添加文件夹（对应 `<文件夹>/chats.json`）或 `.json` 文件，用 `;` 分隔多个 |
| `/store use <序号\|路径>` | 指定新对话写入哪个聊天文件 |
| `/store set <p1;p2>` · `/store rm <序号\|路径>` | 替换位置列表 · 从列表移除（**绝不删除磁盘文件**） |
| `/store merge [目标]` · `/store default` | 合并各位置的对话到一个文件（去重、保留源文件）· 恢复默认 |

- **本地反代示例（非 Ollama）**：`/provider local http://127.0.0.1:8080/v1 openai 模型名`——本机与内网地址默认直连（不走系统代理）且默认无需 Key；远程接口走代理用 `--proxy`。
- **环境变量**：`AICHAT_CHAT_FILE`（指定默认聊天文件路径）、`AICHAT_HOME`（指定配置目录）。

## 语言与数据保存边界

- **界面语言**：默认跟随操作系统语言；`/lang` 切换后写入 `storage.json` 的 `lang` 长期记忆；`--lang` 或环境变量 `AICHAT_LANG` 只对本次运行有效。

| 文件 | 位置 | 保存内容 |
| --- | --- | --- |
| 聊天文件 | 默认 py 同目录 `chats.json` | 只存对话：标题/时间戳和每条消息的 `role` / `content` / `ts`（不存思考过程、用量、技能） |
| `config.json` | `~/.aichat/` | 只存连接身份：服务商（base_url、API Key）、当前 provider/model、超时、版本 |
| `storage.json` | `~/.aichat/` | 聊天文件位置列表、当前写入目标、旧目录开关、界面语言 |

**绝不写入配置或聊天文件的内容**：`/help` 与菜单界面、系统提示词、温度 / top_p / max_tokens、思考强度、当前启用的技能、token 用量——全部仅本次运行有效，关掉即消失。

MIT 开源协议（[LICENSE](LICENSE)）
