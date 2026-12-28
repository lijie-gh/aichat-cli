#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
aichat — 纯聊天命令行 AI 终端（不包含任何工具调用）

特点：
  * 零第三方依赖（仅 Python 标准库），Windows / macOS / Linux 均可直接运行
  * 优先适配 DeepSeek 官方 API（默认服务商；支持 deepseek-chat / deepseek-reasoner，
    流式显示思考过程 reasoning_content，统计 prompt_cache_hit_tokens 缓存命中）
  * 兼容多种 API 协议：OpenAI 兼容（DeepSeek、OpenAI、Kimi、智谱、通义、SiliconFlow、
    OpenRouter、Ollama、本地反代 API 等）、Anthropic Messages、Google Gemini
  * 本地反代 API（非 Ollama）：/provider local <base_url> [协议] [模型] 配置，默认无需 Key、
    自动直连不走系统代理，支持 OpenAI 兼容 / Anthropic / Gemini 反代
  * 请求体中永远不发送 tools / functions 字段，模型只能进行纯文本对话
  * 交互式终端为 opencode 风格全屏 TUI：底部常驻快捷设置条（思考过程 / 思考强度 /
    流式输出，方向键上下切换行、左右选择、Enter 切换/打开）、底部菜单与斜杠命令、
    选择弹窗（模型/服务商/对话支持数字键直选）、
    帮助/配置等临时弹窗不进入对话记录；全屏界面自动保留多段对话并可随时切换；
    管道/非交互环境自动回退为行模式（也可 --plain 强制）
  * 思考强度：档位（supported_levels / default_level）实时向服务端 /models 元数据获取，
    不内置固定档位；通过 reasoning_effort 控制 OpenAI 兼容接口（DeepSeek 官方等）；
    也支持 --effort
  * 自定义技能：没有任何内置技能，技能 = 名称 + 指令，全部由用户创建、只保存在本地 skills 目录；
    只有用户手动选用后才附到系统提示词，绝不自动选择或自动触发；/new、/load、重启后停用
  * 聊天记录默认集中保存在 aichat.py 同目录的专用聊天文件 chats.json（一个文件内含多段对话，
    启动即自动创建；存放位置可用 /store 自定义为多位置/多聊天文件；~/.aichat 只放配置与位置索引）
  * 轻量持久化：config.json 只存服务商 / API Key / 模型 / 超时；系统提示词与采样参数等仅本次运行
    有效、不落盘；全屏界面每段对话自动分别保留（多对话可切换），会话文件只存聊天正文

运行：python aichat.py          进入交互式聊天（全屏 TUI）
      python aichat.py "你好"   一次性提问后退出
      python aichat.py --help   查看全部参数
"""
from __future__ import annotations

import argparse
import copy
import ipaddress
import json
import os
import queue
import re
import shutil
import socket
import sys
import threading
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

VERSION = "2.5.0"
USER_AGENT = f"aichat-cli/{VERSION}"

# ---------------------------------------------------------------------------
# 内置服务商预设
# ---------------------------------------------------------------------------
BUILTIN_PROVIDERS: Dict[str, Dict[str, Any]] = {
    "deepseek": {
        "label": "DeepSeek 官方",
        "protocol": "openai",
        "base_url": "https://api.deepseek.com",
        "env_key": "DEEPSEEK_API_KEY",
        "default_model": "deepseek-chat",
        "models": ["deepseek-chat", "deepseek-reasoner"],
        "include_usage": True,
        "requires_key": True,
    },
    "local": {
        "label": "本地反代 API（非 Ollama）",
        "protocol": "openai",
        "base_url": "http://127.0.0.1:8080/v1",
        "env_key": "LOCAL_API_KEY",
        "default_model": "",
        "models": [],
        "include_usage": True,
        "requires_key": False,
    },
    "openai": {
        "label": "OpenAI GPT",
        "protocol": "openai",
        "base_url": "https://api.openai.com/v1",
        "env_key": "OPENAI_API_KEY",
        "default_model": "gpt-6-luna",
        "models": [
            "gpt-6-luna", "gpt-6.1-terra", "gpt-6.2-sol", "gpt-6.3-astra",
            "gpt-5.5", "gpt-5.4", "gpt-5.4-mini", "o4-mini",
            "gpt-4o", "gpt-4o-mini",
        ],
        "include_usage": True,
        "requires_key": True,
    },
    "anthropic": {
        "label": "Anthropic Claude",
        "protocol": "anthropic",
        "base_url": "https://api.anthropic.com/v1",
        "env_key": "ANTHROPIC_API_KEY",
        "default_model": "claude-sonnet-4-6",
        "models": [
            "claude-sonnet-4-6", "claude-opus-4-7", "claude-opus-4-6",
            "claude-haiku-4-5", "claude-sonnet-4-5",
        ],
        "include_usage": True,
        "requires_key": True,
    },
    "gemini": {
        "label": "Google Gemini",
        "protocol": "gemini",
        "base_url": "https://generativelanguage.googleapis.com/v1beta",
        "env_key": "GEMINI_API_KEY",
        "default_model": "gemini-3.8-flash",
        "models": [
            "gemini-3.8-flash", "gemini-3.5-flash-lite", "gemini-3.6-flash",
            "gemini-3.1-pro-preview", "gemini-4-argon", "gemini-2.5-flash", "gemini-2.5-pro",
        ],
        "include_usage": True,
        "requires_key": True,
    },
    "xai": {
        "label": "xAI Grok",
        "protocol": "openai",
        "base_url": "https://api.x.ai/v1",
        "env_key": "XAI_API_KEY",
        "default_model": "grok-4.7",
        "models": [
            "grok-4.7", "grok-4.6", "grok-4.5", "grok-4.3",
            "grok-4.20-reasoning", "grok-4.20-non-reasoning",
        ],
        "include_usage": True,
        "requires_key": True,
    },
    "mistral": {
        "label": "Mistral AI",
        "protocol": "openai",
        "base_url": "https://api.mistral.ai/v1",
        "env_key": "MISTRAL_API_KEY",
        "default_model": "mistral-small-latest",
        "models": [
            "mistral-small-latest", "mistral-large-latest", "mistral-large-4-0",
            "magistral-small-latest", "magistral-medium-latest",
        ],
        "include_usage": True,
        "requires_key": True,
    },
    "groq": {
        "label": "Groq",
        "protocol": "openai",
        "base_url": "https://api.groq.com/openai/v1",
        "env_key": "GROQ_API_KEY",
        "default_model": "openai/gpt-oss-120b",
        "models": [
            "openai/gpt-oss-120b", "openai/gpt-oss-20b",
            "llama-3.3-70b-versatile", "llama-3.1-8b-instant",
        ],
        "include_usage": True,
        "requires_key": True,
    },
    "together": {
        "label": "Together AI",
        "protocol": "openai",
        "base_url": "https://api.together.ai/v1",
        "env_key": "TOGETHER_API_KEY",
        "default_model": "openai/gpt-oss-20b",
        "models": [
            "openai/gpt-oss-20b", "openai/gpt-oss-120b",
            "meta-llama/Llama-3.3-70B-Instruct-Turbo", "Qwen/Qwen3.5-9B",
            "deepseek-ai/DeepSeek-V3.1", "moonshotai/Kimi-K2.5",
        ],
        "include_usage": True,
        "requires_key": True,
    },
    "azure": {
        "label": "Azure OpenAI",
        "protocol": "openai",
        "base_url": "https://YOUR-RESOURCE.openai.azure.com/openai/deployments/YOUR-DEPLOYMENT",
        "env_key": "AZURE_OPENAI_API_KEY",
        "default_model": "",
        "models": [],
        "include_usage": True,
        "requires_key": True,
    },
    "moonshot": {
        "label": "Kimi（月之暗面）",
        "protocol": "openai",
        "base_url": "https://api.moonshot.cn/v1",
        "env_key": "MOONSHOT_API_KEY",
        "default_model": "kimi-latest",
        "models": ["kimi-latest"],
        "include_usage": True,
        "requires_key": True,
    },
    "zhipu": {
        "label": "智谱 GLM",
        "protocol": "openai",
        "base_url": "https://open.bigmodel.cn/api/paas/v4",
        "env_key": "ZHIPU_API_KEY",
        "default_model": "glm-4.5",
        "models": ["glm-4.5", "glm-4.5-air"],
        "include_usage": True,
        "requires_key": True,
    },
    "qwen": {
        "label": "通义千问（DashScope 兼容模式）",
        "protocol": "openai",
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "env_key": "DASHSCOPE_API_KEY",
        "default_model": "qwen-plus",
        "models": ["qwen-plus", "qwen-max", "qwen-turbo"],
        "include_usage": True,
        "requires_key": True,
    },
    "siliconflow": {
        "label": "硅基流动 SiliconFlow",
        "protocol": "openai",
        "base_url": "https://api.siliconflow.cn/v1",
        "env_key": "SILICONFLOW_API_KEY",
        "default_model": "deepseek-ai/DeepSeek-V3",
        "models": ["deepseek-ai/DeepSeek-V3"],
        "include_usage": True,
        "requires_key": True,
    },
    "openrouter": {
        "label": "OpenRouter",
        "protocol": "openai",
        "base_url": "https://openrouter.ai/api/v1",
        "env_key": "OPENROUTER_API_KEY",
        "default_model": "deepseek/deepseek-chat",
        "models": ["deepseek/deepseek-chat"],
        "include_usage": True,
        "requires_key": True,
    },
    "ollama": {
        "label": "Ollama 本地模型",
        "protocol": "openai",
        "base_url": "http://127.0.0.1:11434/v1",
        "env_key": "",
        "default_model": "qwen2.5:7b",
        "models": ["qwen2.5:7b"],
        "include_usage": False,
        "requires_key": False,
    },
}

# 说明：除 DeepSeek 外，其余服务商的模型名仅为示例，随时可用 /model <模型名> 改成任意模型。
DEFAULT_SETTINGS: Dict[str, Any] = {
    "version": 1,
    "provider": "deepseek",
    "model": "deepseek-chat",
    "temperature": None,      # None = 不发送，使用 API 默认值
    "top_p": None,
    "max_tokens": None,
    "system": "",
    "stream": True,
    "show_reasoning": True,
    "reasoning_effort": None,  # None = 不发送；可选 none / low / high / max（OpenAI 兼容接口）
    "timeout": 300,
}

RETRY_STATUS = {408, 409, 429, 500, 502, 503, 504}
ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")

# 思考强度：可用档位不本地写死，而是向服务端 GET /models 读取当前模型的
# effort.supported_levels / default_level（DeepSeek 官方 /models 会返回这些元数据）。
# 本地只负责中文标签与“default / none”这两个协议固定语义：
#   - default（不发送 reasoning_effort）交给服务端默认，
#   - none 关闭思考模式（/models 的 supported_levels 不包含 none）。
EFFORT_LABELS: Dict[str, str] = {
    "none": "关", "minimal": "极低", "low": "低",
    "medium": "中", "high": "高", "xhigh": "超高", "max": "最大",
}
# 这些原生推理服务商支持 effort / thinking 参数，但官方 /models 不一定列出 effort 枚举：
# 当 /models 没给 effort.supported_levels 时，会向服务端发一次最小校验请求（哨兵值，预期 400 验证错误），
# 从服务端返回的错误枚举里解析真实支持档位；绝不本地写死各厂商档位列表。
NATIVE_EFFORT_PROVIDERS = {"openai", "anthropic", "gemini", "xai"}
EFFORT_DEFAULT_TOKENS = {"", "default", "auto", "默认", "api默认"}
EFFORT_OFF_TOKENS = {"none", "off", "disable", "disabled", "关", "关闭"}
EFFORT_ZH_TOKENS = {"低": "low", "中": "medium", "高": "high", "极高": "xhigh", "超高": "xhigh", "极低": "minimal", "最大": "max", "最高": "max"}
# 旧版 DeepSeek 模型名已下线/重定向到 deepseek-flash，仅用于在 /models 中定位对应条目
DEEPSEEK_LEGACY_MODEL_ALIASES = {
    "deepseek-chat": "deepseek-flash",
    "deepseek-reasoner": "deepseek-flash",
    "deepseek-v4-flash": "deepseek-flash",
}
# 持久化策略：config.json 只保存“连接身份”类字段（服务商、Key、模型、超时）。
# 下面这些是运行时设置，只留在内存里：不写入 config.json，启动时也不从旧配置加载。
TRANSIENT_SETTINGS = ("system", "temperature", "top_p", "max_tokens", "stream", "show_reasoning",
                      "reasoning_effort")
PERSISTED_SETTINGS = ("version", "provider", "model", "timeout")


def parse_effort_input(value: Any) -> Optional[str]:
    """把用户输入规范成 default(None) / none / 服务端档位原值；不校验档位是否存在。"""
    if value is None:
        return None
    s = str(value).strip().lower()
    if s in EFFORT_DEFAULT_TOKENS:
        return None
    if s in EFFORT_OFF_TOKENS:
        return "none"
    if s in EFFORT_ZH_TOKENS:
        return EFFORT_ZH_TOKENS[s]
    return s


def effort_label(value: Any) -> str:
    if value is None:
        return "默认"
    return EFFORT_LABELS.get(str(value), str(value))


def extract_effort_meta(models: Any, model: str, provider_name: str = "") -> Optional[Dict[str, Any]]:
    """从服务端 /models 返回的模型列表中提取当前模型的思考强度档位。"""
    if not isinstance(models, list):
        return None
    cur = str(model or "").strip()
    entry: Optional[Dict[str, Any]] = None
    for m in models:
        if isinstance(m, dict) and str(m.get("id") or "") == cur:
            entry = m
            break
    if entry is None and provider_name == "deepseek":
        alias = DEEPSEEK_LEGACY_MODEL_ALIASES.get(cur)
        if alias:
            for m in models:
                if isinstance(m, dict) and str(m.get("id") or "") == alias:
                    entry = m
                    break
    if entry is None:
        return None
    eff = entry.get("effort")
    if not isinstance(eff, dict):
        return None
    levels: List[str] = []
    for x in eff.get("supported_levels") or []:
        lv = str(x or "").strip().lower()
        if lv and lv not in levels:
            levels.append(lv)
    if not levels:
        return None
    default = str(eff.get("default_level") or "").strip().lower() or None
    if default is not None and default not in levels:
        default = None
    return {"supported_levels": levels, "default_level": default}


def effort_usage(meta: Dict[str, Any]) -> str:
    return "|".join(str(s) for s in (["default", "none"] + list(meta.get("supported_levels") or [])) if s)


def is_effort_allowed(meta: Dict[str, Any], val: Optional[str]) -> bool:
    """校验思考强度是否允许选择：优先严格匹配服务端给出的 supported_levels；
    若服务端未公开档位枚举且允许透传（原生推理服务商），交给服务端校验用户给定档位。"""
    if val in (None, "none"):
        return True
    levels = [str(x) for x in (meta.get("supported_levels") or []) if x]
    if levels:
        return val in levels
    return bool(meta.get("allow_passthrough")) and bool(val) and val != "__custom__"


def effort_option_entries(meta: Dict[str, Any]) -> List[Tuple[Optional[str], str, str]]:
    """把服务端档位元数据转成选择弹窗条目 (值, 标签, 说明)。"""
    levels = list(meta.get("supported_levels") or [])
    default = meta.get("default_level")
    default_desc = "不发送 reasoning_effort，由服务端默认" + (f"（{default}）" if default else "处理")
    entries: List[Tuple[Optional[str], str, str]] = [
        (None, "默认", default_desc),
        ("none", "关", "reasoning_effort = none（关闭思考模式）"),
    ]
    for lv in levels:
        if lv == "none":
            continue
        desc = f"reasoning_effort = {lv}" + ("（服务端默认档位）" if lv == default else "")
        entries.append((lv, effort_label(lv), desc))
    if not levels and meta.get("allow_passthrough"):
        entries.append((
            "__custom__", "手动输入档位…",
            "服务端 /models 未列出具体档位；输入档位名直接透传给服务端校验",
        ))
    return entries


# ---------------------------------------------------------------------------
# 小工具：时间、路径、配置
# ---------------------------------------------------------------------------
def now_iso() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def home_dir() -> Path:
    env = os.environ.get("AICHAT_HOME", "").strip()
    if env:
        return Path(env).expanduser()
    return Path.home() / ".aichat"


def config_path() -> Path:
    return home_dir() / "config.json"


def sessions_dir() -> Path:
    d = home_dir() / "sessions"
    d.mkdir(parents=True, exist_ok=True)
    return d


# ---------------------------------------------------------------------------
# 中英双语界面（/lang zh|en、--lang zh|en、AICHAT_LANG=zh|en）：
#   * 默认按系统界面语言选择（中文系统为中文，其它系统为英文，可用环境变量覆盖）
#   * /lang 选择持久化到 storage.json 的 lang 字段；绝不写入 config.json（保持连接配置纯净）
#   * --lang 与 AICHAT_LANG 仅本次运行有效，不覆盖已保存的语言偏好
#   * tr_ui 只作用于界面文本（菜单、快捷设置、弹窗、提示、help），绝不改动聊天正文与请求体
# ---------------------------------------------------------------------------
_UI_LANG = "zh"


def _normalize_lang(val: Any) -> str:
    s = str(val or "").strip().lower().replace("_", "-")
    if s in ("zh", "zh-cn", "zh-hans", "cn", "中文"):
        return "zh"
    if s in ("en", "en-us", "en-gb", "english", "英文"):
        return "en"
    return ""


def _detect_default_lang() -> str:
    env = _normalize_lang(os.environ.get("AICHAT_LANG", ""))
    if env:
        return env
    try:
        if os.name == "nt":
            import ctypes
            langid = int(ctypes.windll.kernel32.GetUserDefaultUILanguage())
            return "zh" if (langid & 0x3FF) == 0x04 else "en"
    except Exception:
        pass
    try:
        import locale
        loc = ""
        fn = getattr(locale, "getdefaultlocale", None)
        if fn:
            loc = str(fn()[0] or "")
        if not loc:
            loc = str(locale.getlocale()[0] or "")
        return "zh" if loc.lower().startswith("zh") else ("en" if loc else "zh")
    except Exception:
        return "zh"


_UI_LANG = _detect_default_lang()


def ui_lang() -> str:
    return _UI_LANG


def _read_saved_lang() -> str:
    try:
        p = home_dir() / "storage.json"
        if p.exists():
            with open(p, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                return _normalize_lang(data.get("lang"))
    except Exception:
        pass
    return ""


def init_ui_lang(cli_lang: Optional[str] = None) -> None:
    """进程入口初始化界面语言：CLI --lang > 环境变量 AICHAT_LANG > storage.json 保存值 > 系统默认。"""
    global _UI_LANG
    if cli_lang:
        norm = _normalize_lang(cli_lang)
        if norm:
            _UI_LANG = norm
            return
    env_lang = _normalize_lang(os.environ.get("AICHAT_LANG", ""))
    if env_lang:
        _UI_LANG = env_lang
        return
    _UI_LANG = _read_saved_lang() or _detect_default_lang()


def set_ui_lang(lang: Any, persist: bool = True) -> str:
    """切换界面语言（zh / en）；persist=True 时写入独立 storage.json（不动 config.json）。"""
    global _UI_LANG
    norm = _normalize_lang(lang)
    if not norm:
        raise ValueError("不支持的语言：" + str(lang) + "（可选：zh 中文 / en English）")
    _UI_LANG = norm
    if persist:
        try:
            spath = home_dir() / "storage.json"
            data: Dict[str, Any] = {}
            if spath.exists():
                with open(spath, "r", encoding="utf-8") as f:
                    raw = json.load(f)
                if isinstance(raw, dict):
                    data = raw
            if "files" not in data or "active" not in data:
                # 尚未生成过 storage.json 时，用默认位置结构初始化，避免丢字段
                d = str(default_chat_file())
                data = {"version": 1, "files": [d], "active": d, "include_legacy": False, **data}
            data["lang"] = norm
            spath.parent.mkdir(parents=True, exist_ok=True)
            tmp = spath.with_name(spath.name + ".tmp")
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
                f.write("\n")
            os.replace(tmp, spath)
        except OSError:
            pass
    return _UI_LANG


_UI_EXACT_EN: Dict[str, str] = {
    # 底部菜单与快捷设置
    "对话": "Chats", "模型": "Model", "服务": "API", "新建": "New",
    "参数": "Params", "历史": "History", "帮助": "Help", "退出": "Exit",
    "思考过程": "Thinking", "思考强度": "Effort", "流式输出": "Stream",
    "开": "On", "关": "Off", "默认": "default", "低": "Low", "高": "High", "最大": "Max",
    "错误：": "Error: ", "错误": "Error",
    # 主界面提示与顶栏
    "输入消息，或 ←→ 选菜单/快捷设置，Enter 打开，/ 命令…":
        "Type a message, or ←→ menu/settings, Enter open, / commands…",
    "←→ 选择 · ↑ 到快捷设置 · Enter 打开 · ↓ 历史(有输入时) · Tab 命令 · PgUp/PgDn 翻页 · Ctrl+C 清空 · Ctrl+D 退出":
        "←→ select · ↑ settings · Enter open · ↓ history · Tab cmds · PgUp/PgDn scroll · Ctrl+D exit",
    "快捷设置：←→ 选择 · Enter 切换/打开 · ↓ / Esc 返回菜单 · ↑ 同排":
        "Settings: ←→ select · Enter toggle/open · ↓ / Esc back to menu",
    "↑↓ 选择 · Enter 执行 · Tab 补全 · Esc 取消":
        "↑↓ select · Enter run · Tab complete · Esc cancel",
    "生成中": "Generating", "思考中": "Thinking", "等待响应": "Waiting",
    "Esc 中断生成": "Esc to stop", "正在生成中，按 Esc 中断": "Generating... press Esc to stop",
    "▌ 你": "▌ You", "▌ AI": "▌ AI", "▌ 请求失败": "▌ Request failed", "已中断": "interrupted",
    # 通用弹窗 footer / label
    "Esc 关闭": "Esc to close",
    "↑↓ 选择 · 数字键 直接打开 · Enter 确认 · Esc 关闭": "↑↓ select · 1-9 direct · Enter confirm · Esc close",
    "↑↓ 选择 · 数字键 直接切换 · Enter 确认 · Esc 取消": "↑↓ select · 1-9 direct · Enter confirm · Esc cancel",
    "↑↓ 选择 · 数字键 直接切换 · Enter 打开 · Esc 取消": "↑↓ select · 1-9 direct · Enter open · Esc cancel",
    "↑↓ 选择 · 数字键 直接选择 · Enter 手动启用/打开 · Esc 关闭": "↑↓ select · 1-9 direct · Enter enable/open · Esc close",
    "↑↓ / PgUp PgDn 滚动 · Esc 关闭": "↑↓ / PgUp PgDn scroll · Esc close",
    "Enter 确认 · Esc 取消": "Enter confirm · Esc cancel",
    "Enter 保存 · Esc 取消": "Enter save · Esc cancel",
    "Enter 应用 · 留空 = API 默认 · Esc 取消": "Enter apply · empty = API default · Esc cancel",
    "Enter 应用 · 清空后 Enter 取消设置 · Esc 取消": "Enter apply · clear + Enter to unset · Esc cancel",
    "Enter 下一步 · Esc 取消（技能全部自定义）": "Enter next · Esc cancel (all skills user-defined)",
    "Enter 保存（保存后不会自动启用）· Esc 取消": "Enter save (not auto-enabled) · Esc cancel",
    "Enter 保存（不会自动启用）· Esc 取消": "Enter save (never auto-enabled) · Esc cancel",
    "路径 › ": "Path › ", "名称 › ": "Name › ", "指令 › ": "Instruction › ",
    "模型名 › ": "Model name › ", "服务商 › ": "Provider › ", "名称/序号 › ": "Name/index › ",
    # 模型 / 服务商 / 思考强度弹窗
    "选择模型": "Select model", "选择服务商": "Select provider", "选择思考强度": "Select reasoning effort",
    "思考强度（服务端档位）": "Reasoning effort (server levels)",
    "自定义模型…": "Custom model…", "输入模型名称…": "Enter model name…",
    "当前模型": "Current", "服务端推荐": "Server default", "服务端默认": "Server default",
    "默认（不发送 reasoning_effort）": "Default (omit reasoning_effort)",
    "关（none，关闭思考）": "Off (none — disable thinking)",
    "留空或 default = 服务端默认": "Empty or default = server default",
    "不发送 reasoning_effort，用服务端默认": "Omit reasoning_effort; use server default",
    "发送 none 关闭思考": "Send none to disable thinking",
    # 参数面板
    "参数设置（仅本次运行有效）": "Parameters (session only)", "参数设置": "Parameters",
    "温度 temperature": "Temperature", "核采样 top_p": "Top-p sampling", "最大输出 max_tokens": "Max tokens",
    "系统提示词": "System prompt", "思考过程显示": "Show reasoning", "思考强度": "Reasoning effort",
    "流式输出": "Streaming", "修改 temperature…": "Set temperature…", "修改 top_p…": "Set top_p…",
    "修改 max_tokens…": "Set max_tokens…", "编辑系统提示词…": "Edit system prompt…",
    "off（使用 API 默认）": "off (API default)",
    # 对话列表 / 技能 / 存储管理
    "对话列表": "Conversations", "对话列表（暂无已保存对话）": "Conversations (no saved chats yet)",
    "＋ 新建对话": "+ New chat", "新建对话": "New chat", "新对话": "New chat",
    "存储位置与聊天文件…": "Storage locations & files…",
    "保留现有对话，开始一段新对话": "Keep existing chats and start a new one",
    "管理存放目录 / 多个聊天文件（/store）": "Manage folders / multiple chat files (/store)",
    "当前": "Current", "条消息": "messages",
    "当前启用 · ": "Active · ", "指令：": "Instruction: ",
    "自定义技能（全部自定义，手动启用）": "Custom skills (user-defined, manual only)",
    "自定义技能": "Custom skills", "没有任何自定义技能": "No custom skills yet",
    "＋ 新建技能…": "+ New skill…", "停用当前技能": "Disable current skill",
    "当前技能": "Current skill", "未启用技能": "No skill active",
    "新建自定义技能（1/2）：名称": "New custom skill (1/2): name",
    "新建自定义技能（2/2）：指令": "New custom skill (2/2): instructions",
    "编辑技能指令": "Edit skill instructions",
    "聊天存储管理": "Chat storage manager",
    "＋ 添加聊天文件位置…": "+ Add chat file location…",
    "设为当前写入文件…": "Set active write file…",
    "设置全部位置（替换列表）…": "Set all locations (replace list)…",
    "从列表移除位置…": "Remove a location from list…",
    "合并全部位置与旧对话到此文件…": "Merge all locations & legacy chats here…",
    "恢复默认位置（与 aichat.py 同目录）": "Reset to default (next to aichat.py)",
    "查看详细用法": "Show detailed help",
    "设为当前写入文件": "Set as active write file",
    "查看这里的对话": "Browse conversations in this file",
    "把其它位置与旧对话合并到此文件": "Merge other locations & legacy chats here",
    "从列表移除（不删除文件）": "Remove from list (keep file on disk)",
    "返回存储管理": "Back to storage manager",
    "当前已是当前写入": "Already the active write file",
    "之后新建的对话保存到这里": "New conversations will be saved here",
    "列出这个聊天文件中的所有对话，Enter 切换": "List chats in this file; Enter to open",
    "自动去重；不删除其它位置的源文件": "Deduplicates; never deletes source files",
    "仅从位置列表移出，磁盘文件原样保留": "Removed from list only; file kept on disk",
    "添加聊天文件位置（可用 ; 分隔多个）": "Add chat file location(s) (; separated)",
    "设置全部聊天文件位置（替换列表，; 分隔）": "Set all chat file locations (replace list, ; separated)",
    "选择当前写入的聊天文件（新对话保存到这里）": "Select active write file (new chats saved here)",
    "选择要从列表移除的位置（不删除磁盘文件）": "Select location to remove from list (files kept)",
    "以 .json 结尾=聊天文件，否则=目录（用其中 chats.json）· Enter 添加 · Esc 取消":
        ".json = chat file, otherwise folder (uses chats.json) · Enter add · Esc cancel",
    "以 .json 结尾=聊天文件，否则=目录 · Enter 替换列表 · Esc 取消":
        ".json = chat file, otherwise folder · Enter replace list · Esc cancel",
    "尚未创建（首次保存时生成）": "Not created yet (created on first save)",
    "文件读取失败（查看 /store 详情）": "Read error (see /store info)",
    "聊天存储管理 /store": "Chat storage manager /store", "聊天存储详情": "Chat storage details",
    "指定之后新建对话保存到哪个聊天文件": "Which chat file new conversations are saved to",
    "输入一个或多个位置，用 ; 分隔": "One or more locations separated by ;",
    "只移出列表，绝不删除磁盘上的文件": "Only removed from list; never deletes files on disk",
    "合并到当前写入文件（去重、不删源文件）": "Merge into active write file (dedup, keep source files)",
    "目录或 .json 文件；可用 ; 分隔多个": "Folder or .json file; separate multiple with ;",
    # help / 信息弹窗标题与文本标签
    "配置与文件位置": "Configuration & file locations", "当前配置": "Current configuration",
    "当前会话用量": "Current session usage", "Token 用量": "Token usage",
    "历史消息": "Message history", "查看历史": "History",
    "键盘": "Keyboard", "菜单操作（无需输入斜杠命令）": "Menu controls (no slash command needed)",
    "快捷设置（常驻底部，无需命令，仅本次运行有效）": "Quick settings (bottom bar, session only)",
    "自定义技能（全部自定义、手动启用，绝不自动使用）": "Custom skills (100% user-defined, manual only)",
    "模型与参数": "Models & parameters", "会话与其他": "Sessions & misc", "保存策略": "Persistence policy",
    # 斜杠命令面板描述与参数占位
    "[名称|序号]": "[name|index]", "[名称|add|url|local|del]": "[name|add|url|local|del]",
    "[文本|-c]": "[text|-c]", "[名称]": "[name]", "[路径]": "[path]", "[值|off]": "[val|off]",
    "[on|off]": "[on|off]", "[default|none|<服务端档位>]": "[default|none|<server-level>]",
    "[use|off|new|edit|del]": "[use|off|new|edit|del]", "[key|-c]": "[key|-c]", "[zh|en]": "[zh|en]",
    "切换模型": "Switch model", "切换 / 管理服务商（含本地反代）": "Switch / manage API providers (incl. local relay)",
    "新建对话（旧对话保留）": "New chat (previous chats kept)", "重新生成上一条回答": "Regenerate last reply",
    "撤回最近 n 轮对话": "Undo last n turns", "删除某条消息": "Delete a message by index",
    "查看历史消息": "Show message history", "系统提示词（仅本次有效）": "System prompt (session only)",
    "保存 / 重命名当前对话": "Save / rename current chat", "切换对话": "Switch conversation",
    "对话列表（跨聊天文件切换 / 新建）": "Conversation list (switch / create across files)",
    "聊天文件存放位置（多位置 / 多文件）": "Chat storage locations (multiple files/folders)",
    "导出 Markdown": "Export as Markdown", "查看 token 用量": "Show token usage",
    "查看当前配置": "Show current configuration", "设置 temperature": "Set temperature",
    "设置 top_p": "Set top_p", "设置 max_tokens": "Set max_tokens", "显示 / 隐藏思考过程": "Show / hide reasoning",
    "思考强度（档位来自服务端 /models）": "Reasoning effort (levels fetched from server /models)",
    "流式 / 非流式输出": "Streaming on / off", "自定义技能（手动启用）": "Custom skills (manual enable)",
    "设置 API Key": "Set API key", "显示帮助": "Show help", "界面语言 / UI language": "界面语言 / UI language",
    "界面语言": "Interface language",
    # 提示条 / toast / 命令结果（精确串）
    "思考过程显示：开": "Show reasoning: On", "思考过程显示：关": "Show reasoning: Off",
    "流式输出：开": "Streaming: On", "流式输出：关": "Streaming: Off",
    "没有需要回复的消息": "No message to reply to", "当前对话还没有消息": "Current chat has no messages yet",
    "已中断生成；/retry 可重新生成": "Generation stopped; /retry to regenerate",
    "模型返回了空内容": "Model returned empty content", "已退出": "Exited",
    "（已中断生成；输入 /retry 可重新生成）": "(generation interrupted; type /retry to regenerate)",
    "（模型返回了空内容）": "(model returned empty content)",
    "当前会话还没有消息。": "Current session has no messages yet.",
    "没有任何内置技能": "No built-in skills", "没有任何内置技能（初始列表为空）": "No built-in skills (list empty)",
    "已停用技能（不再附加任何自定义技能指令）": "Skill disabled (no custom instructions appended)",
    "没有需要回复的用户消息。": "No user message to reply to.",
    "已开始新会话（上下文、用量与当前技能已清空；系统提示词与设置仅本次运行有效，仍保留）。":
        "Started a new chat (context, usage and active skill cleared; system prompt and settings kept for this session).",
    "已撤回 2 条消息": "Removed last 2 messages",
    "已达输出上限": "output limit reached",
    "未返回 token 用量": "no token usage",
    "未注明": "unspecified",
    "reasoning_effort = none（关闭思考模式）": "reasoning_effort = none (disable thinking)",
    "↑↓ 选择 · 数字键 直选 · Enter 确认 · Esc 取消": "↑↓ select · 1-9 direct · Enter confirm · Esc cancel",
    "路径 ›": "Path ›", "名称 ›": "Name ›", "指令 ›": "Instruction ›",
    "模型名 ›": "Model ›", "服务商 ›": "Provider ›", "名称/序号 ›": "Name/index ›", "系统 ›": "System ›",
    "· 纯聊天 AI 命令行（无工具调用）": "· Pure-chat AI CLI (no tool calls)",
    "输入 /help 查看命令，/exit 退出；Ctrl+C 可中断生成，Ctrl+D 退出；行尾加 \\ 可换行续写":
        "Type /help for commands, /exit to quit; Ctrl+C interrupts generation, Ctrl+D exits; trailing \\ for newline",
    # 模型 / 服务商 / 技能 / 参数面板补充词条
    "切换服务商": "Switch provider",
    "通用对话": "General chat", "深度思考（显示思维链）": "Deep reasoning (shows CoT)",
    "输入任意模型名": "Enter any model name",
    "DeepSeek 官方": "DeepSeek Official", "本地反代 API（非 Ollama）": "Local relay API (non-Ollama)",
    "Kimi（月之暗面）": "Kimi (Moonshot)", "智谱 GLM": "Zhipu GLM",
    "通义千问（DashScope 兼容模式）": "Qwen (DashScope compatible)",
    "硅基流动 SiliconFlow": "SiliconFlow", "Ollama 本地模型": "Ollama (local models)",
    "配置本地反代 API…": "Configure local relay API…", "配置本地反代 API": "Configure local relay API",
    "非 Ollama · /provider local <地址> [协议] [模型]": "Non-Ollama · /provider local <url> [protocol] [model]",
    "添加自定义服务商…": "Add custom provider…", "添加自定义服务商": "Add custom provider",
    "填好命令后回车": "Type command and press Enter",
    "↑↓ 选择 · 数字键 1~9 直选 · Enter 打开 · Esc 关闭": "↑↓ select · 1-9 direct · Enter open · Esc close",
    "/store 命令格式与路径规则": "/store command syntax & path rules",
    "自定义技能（全部手动启用，不会自动使用）": "Custom skills (manual enable only, never auto-used)",
    "不使用技能": "No skill (disable)", "当前启用": "Active now",
    "名称 + 指令，全部自定义；保存后不自动启用": "Name + instructions, all custom; saved but never auto-enabled",
    "参数与设置（运行时设置仅本次运行有效）": "Parameters & settings (session-only, not persisted)",
    "显示思考过程": "Show reasoning",
    "↑↓ 选择 · 数字键 直接打开 · Enter 打开 · Esc 返回": "↑↓ select · 1-9 direct · Enter open · Esc back",
    "设为当前写入文件": "Set active write file",
    "API 默认": "API default", "（未设置）": "(not set)",
    "档位向服务端 /models 获取": "levels fetched from server /models",
    "<序号>": "<index>", "[序号]": "[index]", "<名称>": "<name>", "<文本>": "<text>",
    # 外模适配与实时模型拉取
    "极低": "Minimal", "中": "Medium", "超高": "Extra high",
    "手动输入档位…": "Enter level manually…",
    "服务端 /models 未列出具体档位；输入档位名直接透传给服务端校验":
        "Server /models did not list levels; value is sent directly to server for validation",
    "手动输入思考强度档位（直接发给服务端校验）": "Enter effort level (validated directly by server)",
    "档位 › ": "Level › ", "档位 ›": "Level ›", "未输入档位名": "No level entered", "未注明": "unspecified",
    "从服务端拉取模型列表…": "Fetch models from server…",
    "从服务端 /models 获取实时模型列表": "Fetch live model list from server /models",
    "刷新服务端列表…": "Refresh from server…", "返回示例模型列表": "Back to preset models",
    "服务端返回 0 个可用文本聊天模型": "Server returned 0 usable text-chat models",
    "已从服务端拉取 0 个可用聊天模型": "Fetched 0 usable chat models from server",
    "用法：/model <模型名>，也可以 /model <序号> 选择示例模型；/model fetch 从服务端拉取实时列表。":
        "Usage: /model <name> or /model <index> for presets; /model fetch pulls live models from server.",
    "用法：输入 /model <序号> 选择上面列出的模型，或直接 /model <模型名>。":
        "Type /model <index> to pick from the list above, or /model <name> directly.",
    "说明：档位以服务端为准，不本地编造；default 不发送 reasoning_effort，none 关闭思考；仅本次运行有效。":
        "Note: levels are governed by the server, never hardcoded; default omits reasoning_effort, none disables thinking; session only.",
    "提示：": "Note: ",
    # 参数兼容自动降级提示
    "服务端在 Chat Completions 下不支持 reasoning_effort=max，已按官方建议改用 xhigh":
        "Server rejected reasoning_effort=max on Chat Completions; switched to xhigh per official guidance",
    "服务端不支持 reasoning_effort=none（无法关闭思考），已省略该参数交由服务端默认处理":
        "Server rejected reasoning_effort=none (thinking cannot be turned off); omitted effort to use server default",
    "该模型要求使用 developer 角色替代 system，已自动转换":
        "Model requires developer role instead of system; converted automatically",
    "该推理模型不支持自定义 temperature，已按服务端默认发送":
        "Reasoning model does not accept custom temperature; sent with server default",
    "该推理模型不支持自定义 top_p，已按服务端默认发送":
        "Reasoning model does not accept custom top_p; sent with server default",
    "服务端未接受 output_config.effort，已仅开启 adaptive thinking":
        "Server rejected output_config.effort; kept adaptive thinking only",
    "该模型不支持 adaptive thinking，已自动回退为 budget_tokens 扩展思考":
        "Model does not support adaptive thinking; fell back to budget_tokens extended thinking",
    "该模型不支持显式关闭思考（thinking=disabled），已交由服务端默认处理":
        "Model does not support explicit thinking=disabled; using server default",
    "思考模式下服务端不接受自定义 temperature/top_p，已按默认采样发送":
        "Sampling params rejected in thinking mode; sent with default sampling",
    "Claude 思考模式下不支持自定义 temperature/top_p，已按服务端默认发送":
        "Claude thinking mode does not support custom temperature/top_p; sent with server default",
    "该模型不支持 thinkingBudget=0 关闭思考，已尝试最低思考档位 MINIMAL":
        "Model rejected thinkingBudget=0; tried minimum thinkingLevel MINIMAL",
    "该模型不支持通过参数关闭思考，已交由服务端默认处理":
        "Model does not support disabling thinking via params; using server default",
    "该模型不支持 thinkingLevel，已自动改用 thinkingBudget 参数":
        "Model does not support thinkingLevel; switched to thinkingBudget",
    "服务端拒绝了思考配置，已交由服务端默认思考行为处理":
        "Server rejected thinking config; using server default thinking behavior",
    "该模型不支持 thinkingConfig 思考参数，已交由服务端默认处理":
        "Model does not support thinkingConfig; using server default",
    # 模型说明（模型弹窗中显示，描述会走 tr_ui）
    "极速低价 · 支持思考开关": "Fast & cheap · toggleable reasoning",
    "均衡推理与速度": "Balanced reasoning & speed",
    "日常主力旗舰": "Everyday flagship",
    "复杂推理旗舰": "Flagship complex reasoning",
    "GPT-5 旗舰": "GPT-5 flagship",
    "轻量推理": "Lightweight reasoning",
    "o 系推理模型": "o-series reasoning",
    "多模态通用": "Multimodal general",
    "轻量快速多模态": "Lightweight multimodal",
    "Claude 均衡主力": "Balanced Claude",
    "Claude 最强推理": "Strongest Claude reasoning",
    "Claude 轻量高速": "Fast lightweight Claude",
    "Gemini 快速主力": "Gemini fast workhorse",
    "Gemini 超轻量": "Gemini ultra-light",
    "Gemini 预览旗舰": "Gemini preview flagship",
    "Grok 旗舰推理": "Grok flagship reasoning",
    "Grok 快速推理": "Grok fast reasoning",
    "Mistral 快速小模型": "Mistral fast small model",
    "Mistral 旗舰大模型": "Mistral flagship large model",
    "Mistral 推理模型": "Mistral reasoning model",
    "超高速开源推理": "Ultra-fast open-weight reasoning",
    "超高速轻量模型": "Ultra-fast lightweight model",
    "Llama 开源通用": "Llama open-weight general",
    "Together 开源推理": "Together open-weight reasoning",
    "Together 轻量开源": "Together lightweight open-weight",
    "Azure 部署名（自定义）": "Azure deployment name (custom)",
}


_UI_REGEX_EN: List[Any] = [
    # 外模适配与实时模型拉取（放在前面优先于通用 ^用法： 等模板匹配）
    (re.compile(r"^已从服务端拉取 (\d+) 个聊天模型（原始 (\d+) 个，已过滤 (\d+) 个嵌入/语音/绘图等非聊天模型）：$"),
     r"Fetched \1 chat models from server (\2 total, \3 non-chat embedding/audio/image models filtered):"),
    (re.compile(r"^服务端共返回 (\d+) 个模型，未找到可用的文本聊天模型。$"),
     r"Server returned \1 models, but no usable text-chat models found."),
    (re.compile(r"^… 其余 (\d+) 个可直接用 /model <模型名> 切换$"),
     r"… \1 more models available via /model <name>"),
    (re.compile(r"^(\[\d+\] \S+)（当前）$"), r"\1 (current)"),
    (re.compile(r"^已从服务端获取 (\d+) 个聊天模型（已过滤 (\d+) 个非聊天模型）$"),
     r"Fetched \1 chat models from server (\2 non-chat models filtered)"),
    (re.compile(r"^切换模型 · (.+)（服务端 /models）$"), r"Switch model · \1 (server /models)"),
    (re.compile(r"^思考强度 · (.+) · 服务端未枚举档位（可选 default/none 或手动透传）· 仅本次运行有效$"),
     r"Effort · \1 · levels not enumerated by server (default/none or manual passthrough) · session only"),
    (re.compile(r"^思考强度 · (.+) · 协议固定档位（默认 / 关）· 仅本次运行有效$"),
     r"Effort · \1 · protocol fixed levels (default / off) · session only"),
    (re.compile(r"^协议固定可选项：default\|none（服务端 /models 未列出档位枚举；也可用 /effort <档位名> 直接透传给服务端，由服务端决定是否支持）(；服务端默认：.*)?$"),
     lambda m: ("Protocol options: default|none (server /models does not enumerate levels; "
                "you can also /effort <level> to pass straight to server for validation)"
                + _tail_default_en(m.group(1)))),
    (re.compile(r"^协议固定可选项：default\|none（服务端 /models 未提供该模型的具体档位列表）(；服务端默认：.*)?$"),
     lambda m: "Protocol options: default|none (server /models did not list levels for this model)"
               + _tail_default_en(m.group(1))),
    (re.compile(r"^提示：(.+)$"), lambda m: "Note: " + tr_ui(m.group(1))),
    (re.compile(r"^服务端不支持 reasoning_effort=(.+)，已省略该参数交由服务端默认处理$"),
     r"Server rejected reasoning_effort=\1; omitted effort param to use server default"),
    (re.compile(r"^思考预算超出该模型限制，已自动调整为 budget_tokens=(\d+)$"),
     r"Thinking budget exceeded model limit; auto-adjusted to budget_tokens=\1"),
    (re.compile(r"^用法：/model <模型名>，也可以 /model <序号> 选择示例模型；/model fetch 从服务端拉取实时列表。$"),
     "Usage: /model <name> or /model <index> for presets; /model fetch pulls live models from server."),
    (re.compile(r"^(\d+) 条消息$"), r"\1 msgs"),
    (re.compile(r"^技能:(.+)$"), r"Skill:\1"),
    (re.compile(r"^输入 (\S+) → 输出 (\S+) tokens$"), r"in \1 → out \2 tokens"),
    (re.compile(r"^思考 (\S+)$"), r"reasoning \1"),
    (re.compile(r"^缓存命中 (\S+)$"), r"cache hit \1"),
    (re.compile(r"^思考强度：(.+)（不发送 reasoning_effort，服务端默认(.*)） · 仅本次运行有效$"), r"Effort: \1 (omit reasoning_effort; server default\2) · session only"),
    (re.compile(r"^思考强度：(.+)（none，关闭思考） · 仅本次运行有效$"), r"Effort: \1 (none — thinking off) · session only"),
    (re.compile(r"^思考强度：(.+)（(.+)） · 仅本次运行有效$"), r"Effort: \1 (\2) · session only"),
    (re.compile(r"^思考强度：(.+)$"), r"Effort: \1"),
    (re.compile(r"^思考过程显示：(.+)（仅本次运行有效）$"), r"Show reasoning: \1 (session only)"),
    (re.compile(r"^流式输出：(.+)（仅本次运行有效）$"), r"Streaming: \1 (session only)"),
    (re.compile(r"^已手动启用技能：(.+)（仅本次运行有效，不会自动使用）$"), r"Skill enabled manually: \1 (session only, never auto-used)"),
    (re.compile(r"^已停用技能$"), r"Skill disabled"),
    (re.compile(r"^已删除技能：(.+)$"), r"Skill deleted: \1"),
    (re.compile(r"^已保存技能：(.+)$"), r"Skill saved: \1"),
    (re.compile(r"^已新建并保存技能：(.+)（不会自动启用）$"), r"Skill created: \1 (not auto-enabled)"),
    (re.compile(r"^已更新技能：(.+)（不会自动启用）$"), r"Skill updated: \1 (not auto-enabled)"),
    (re.compile(r"^找不到自定义技能：(.+)$"), r"Custom skill not found: \1"),
    (re.compile(r"^用法：/skill (.+)$"), r"Usage: /skill \1"),
    (re.compile(r"^当前 · (.+)$"), lambda m: "Current · " + tr_ui(m.group(1))),
    (re.compile(r"^(.+) 条消息 · (.+)$"), r"\1 msgs · \2"),
    (re.compile(r"^(\d+) 段对话$"), r"\1 chats"),
    (re.compile(r"^当前写入 · (.+)$"), lambda m: "Active write · " + tr_ui(m.group(1))),
    (re.compile(r"^当前写入 · (.*)$"), r"Active write · \1"),
    (re.compile(r"^当前写入文件：(.+)$"), r"Active write file: \1"),
    (re.compile(r"^当前写入聊天文件：(.+)$"), r"Active write chat file: \1"),
    (re.compile(r"^已恢复上次对话：(.+)（(\d+) 条消息(.*)$"), r"Resumed last chat: \1 (\2 messages\3"),
    (re.compile(r"^已载入对话：(.+)（(\d+) 条消息；技能已停用）$"), r"Loaded chat: \1 (\2 messages; skill disabled)"),
    (re.compile(r"^已载入会话：(.+)（(\d+) 条消息）$"), r"Loaded session: \1 (\2 messages)"),
    (re.compile(r"^已保存对话：(.+)（(\d+) 条消息）(.*)$"), r"Saved chat: \1 (\2 messages)\3"),
    (re.compile(r"^已保存会话：(.+)（(\d+) 条消息）$"), r"Saved session: \1 (\2 messages)"),
    (re.compile(r"^聊天文件：(.+)（该文件共 (\d+) 段对话）$"), r"Chat file: \1 (\2 conversations in this file)"),
    (re.compile(r"^已删除第 (\d+) 条消息$"), r"Deleted message #\1"),
    (re.compile(r"^找不到对话：(.+)$"), r"Conversation not found: \1"),
    (re.compile(r"^找不到会话：(.+)$"), r"Session not found: \1"),
    (re.compile(r"^保存对话失败：(.+)$"), r"Failed to save chat: \1"),
    (re.compile(r"^保存失败：(.+)$"), r"Save failed: \1"),
    (re.compile(r"^用法：(.+)$"), r"Usage: \1"),
    (re.compile(r"^已切换到服务商：(.+)$"), r"Switched provider: \1"),
    (re.compile(r"^模型已切换为：(.+)$"), r"Model switched to: \1"),
    (re.compile(r"^当前模型：(.+)$"), r"Current model: \1"),
    (re.compile(r"^已设置温度：(.+)$"), r"Temperature set to: \1"),
    (re.compile(r"^temperature = (.+)$"), r"temperature = \1"),
    (re.compile(r"^top_p = (.+)$"), r"top_p = \1"),
    (re.compile(r"^max_tokens = (.+)$"), r"max_tokens = \1"),
    (re.compile(r"^未知命令：(.+)$"), r"Unknown command: \1"),
    (re.compile(r"^服务商：(.+)$"), r"Provider: \1"),
    (re.compile(r"^模型：(.+)$"), r"Model: \1"),
    (re.compile(r"^已从列表移除（文件仍保留在磁盘上）：(.+)$"), r"Removed from list (file kept on disk): \1"),
    (re.compile(r"^已恢复默认聊天文件：(.+)$"), r"Reset to default chat file: \1"),
    (re.compile(r"^已添加 (\d+) 个聊天文件位置：$"), r"Added \1 chat file location(s):"),
    (re.compile(r"^旧版会话目录兼容显示：(.+)（(.+)）$"), r"Legacy sessions folder display: \1 (\2)"),
    (re.compile(r"^旧版会话目录兼容显示：开$"), r"Legacy sessions folder display: On"),
    (re.compile(r"^旧版会话目录兼容显示：关$"), r"Legacy sessions folder display: Off"),
    (re.compile(r"^设为当前写入文件…$"), r"Set active write file…"),
    (re.compile(r"^当前 · (\d+) 条消息 · (.+)$"), r"Current · \1 msgs · \2"),
    (re.compile(r"^不发送 reasoning_effort，由服务端默认（(.+)）$"), r"Omit reasoning_effort (server default: \1)"),
    (re.compile(r"^不发送 reasoning_effort，由服务端默认处理$"), r"Omit reasoning_effort (server default)"),
    (re.compile(r"^reasoning_effort = (.+)（服务端默认档位）$"), r"reasoning_effort = \1 (server default)"),
    (re.compile(r"^思考强度 · (.+) · 档位来自服务端 /models（默认 (.+)）· 仅本次运行有效$"),
     lambda m: f"Effort · {m.group(1)} · server /models (default {tr_ui(m.group(2))}) · session only"),
    (re.compile(r"^对话列表 · (.+)$"), r"Conversations · \1"),
    (re.compile(r"^选择模型（当前 (.+)）$"), r"Select model (current: \1)"),
    (re.compile(r"^选择服务商（当前 (.+)）$"), r"Select provider (current: \1)"),
    # 复合结构优先放在靠前位置（递归调用 tr_ui 翻译子段）
    (re.compile(r"^(.+) · (openai|anthropic|gemini) · (Key 未设置|Key 已配置|无需 Key)$"),
     lambda m: tr_ui(m.group(1)) + f" · {m.group(2)} · " + {"Key 未设置": "Key: not set", "Key 已配置": "Key: set", "无需 Key": "no Key needed"}[m.group(3)]),
    (re.compile(r"^当前：(.*)$"), lambda m: "Current: " + tr_ui(m.group(1))),
    (re.compile(r"^当前 · (.+)$"), lambda m: "Current · " + tr_ui(m.group(1))),
    (re.compile(r"^默认（(.*)）$"), lambda m: "default (" + tr_ui(m.group(1)) + ")"),
    (re.compile(r"^默认 · (.+)$"), lambda m: "default · " + tr_ui(m.group(1))),
    (re.compile(r"^开启 · (.+)$"), r"On · \1"),
    (re.compile(r"^切换模型 · (.+)$"), r"Switch model · \1"),
    (re.compile(r"^聊天存储管理 · 当前写入 (.+)$"), r"Chat storage · active write: \1"),
    (re.compile(r"^(\d+) 段对话( · .*)$"), r"\1 chats\2"),
    (re.compile(r"^(\d+) 段对话$"), r"\1 chats"),
    (re.compile(r"^默认关 · 目录 (.+) · Enter 切换$"), r"Off by default · folder \1 · Enter toggles"),
    (re.compile(r"^不发送 reasoning_effort，由服务端默认（(.+)）$"), r"Omit reasoning_effort (server default: \1)"),
    (re.compile(r"^不发送 reasoning_effort，由服务端默认处理$"), r"Omit reasoning_effort (server default)"),
]


def _tail_default_en(tail: Optional[str]) -> str:
    if not tail:
        return ""
    m = re.search(r"：(.*)$", tail)
    return "; server default: " + (m.group(1) if m else "")


def tr_ui(s: Any) -> str:
    """把界面文本翻译成当前界面语言（当前为中文时原样返回；英文时按精确表 + 正则模板翻译）。"""
    text = str(s if s is not None else "")
    if _UI_LANG != "en" or not text:
        return text
    out_lines: List[str] = []
    for ln in text.split("\n"):
        stripped = ln.strip()
        if not stripped:
            out_lines.append(ln)
            continue
        lead = ln[:len(ln) - len(ln.lstrip())]
        trail = ln[len(ln.rstrip()):]
        if stripped in _UI_EXACT_EN:
            out_lines.append(lead + _UI_EXACT_EN[stripped] + trail)
            continue
        # 处理把空格/下划线/空格拼接的标签（如 "设为当前写入文件" 无尾空格版）
        key_alt = stripped.rstrip("…")
        hit = None
        for k, v in _UI_EXACT_EN.items():
            if k.rstrip("…") == key_alt and k.endswith("…"):
                hit = v
                break
        if hit is not None and stripped.endswith("…"):
            out_lines.append(lead + hit)
            continue
        matched = False
        for pat, repl in _UI_REGEX_EN:
            m = pat.match(stripped)
            if m:
                res = repl(m) if callable(repl) else m.expand(repl)
                out_lines.append(lead + res + trail)
                matched = True
                break
        if not matched:
            out_lines.append(ln)
    return "\n".join(out_lines)


STORE_HELP_TEXT_EN = """/store - Chat storage locations & files (multi-location / multi-file / many chats per file)

Usage:
  /store                     Show current write file and all configured locations
  /store info                Detailed storage summary
  /store add <p1[;p2...]>    Add locations (.json = chat file; folder = folder/chats.json; ; separated)
  /store use <index|path>    Set which chat file new conversations are written to
  /store set <p1[;p2...]>    Replace the whole location list
  /store rm <index|path>     Remove a location from list (never deletes files on disk)
  /store merge [target]      Merge all locations + legacy sessions into target (default: active file; dedup; keeps sources)
  /store default             Reset active & location list to chats.json next to aichat.py
  /store legacy [on|off]     Show/hide legacy sessions in ~/.aichat/sessions (default: off)

Persistence & behavior:
  * storage.json stores ONLY the list of file paths, active file, legacy flag and UI language (never chat text).
  * Each chat file is UTF-8 JSON {"version":1,"conversations":[...]}; can hold many conversations.
  * Line mode saves only on /save; full-screen TUI auto-saves every turn to the active write file."""


def tui_help_lines() -> List[str]:
    return TUI_HELP_LINES_EN if _UI_LANG == "en" else TUI_HELP_LINES


TUI_HELP_LINES_EN: List[str] = [
    "Keyboard",
    "  Enter send · Tab complete / open command palette · ←→ move cursor · trailing \\ + Enter = newline",
    "  Esc close modal / stop generation / clear input",
    "  Ctrl+C stop or clear input (exit when input empty) · Ctrl+D quit",
    "  When input is empty: ←→ select in current row, ↑↓ switch between Quick Settings row and Menu row",
    "",
    "Menu navigation (no slash commands needed)",
    "  Bottom menu: Chats / Model / API / New / Params / History / Help / Exit",
    "  ←→ select item · ↑ go up to quick settings · ↓ back down to menu · Enter open / toggle",
    "  Tab on empty input: open full command menu (↑↓ choose, Enter run)",
    "  In modals: ↑↓ navigate · digit keys 1-9 quick select · Enter confirm · Esc close",
    "",
    "Quick settings (always at bottom, session-only)",
    "  Quick bar: Thinking:On │ Effort:default │ Stream:On",
    "  Effort levels come live from server /models metadata (supported_levels / default_level), never hardcoded",
    "  Default omits reasoning_effort; Off sends none",
    "  Temperature is not on the quick bar — use Params menu or /temp. Skills are managed via /skill",
    "",
    "Custom skills (100% user-defined, manual enable only)",
    "  Skills are user-created (name + instruction) stored in the skills folder. No built-in skills.",
    "  /skill opens the skill list (Enter manually enables; create / edit / delete from the list)",
    "  /skill use <name|index> · /skill off · /skill new <name> <instruction> · /skill del <name>",
    "  Never auto-enabled; deactivated on /new, /load and restart; never saved into chat history",
    "",
    "Language / 界面语言",
    "  /lang en or /lang zh  Switch UI language (saved to storage.json, survives restarts)",
    "  --lang en|zh or AICHAT_LANG=en|zh  Override UI language for this run only",
    "",
    "Chats",
    "  /new new chat (old ones kept, skill disabled) · /retry regenerate · /undo [n] · /del <index>",
    "  /history [index] · /system [text|-c] system prompt (session only)",
    "  /sessions or /load opens conversation list (across all chat files)",
    "",
    "Chat storage /store (multi-location / multi-file / many chats per file)",
    "  Default chat file: chats.json in the same folder as aichat.py (auto-created on startup)",
    "  /store open storage manager · /store add <path> · /store use <index|path> · /store set <p1;p2>",
    "  /store rm <index|path> · /store merge [target] · /store default · /store legacy on|off",
    "",
    "Models & parameters",
    "  /model [name|index] · /model fetch (live from server /models) · /provider [name] · /temp /top_p /max [value|off]",
    "  /effort [default|none|<server-level>] · /think /stream [on|off]",
    "  Foreign presets: openai, anthropic, gemini, xai, mistral, groq, together, azure, openrouter",
    "  GPT-5/6 auto use max_completion_tokens & omit temperature; Claude adaptive thinking + output_config.effort; Gemini thinkingLevel",
    "  Custom / local relay API (non-Ollama): /provider add <name> <base_url> [openai|anthropic|gemini] [model]",
    "  Quick local relay: /provider local <base_url> [openai|anthropic|gemini] [model]",
    "",
    "Persistence policy",
    "  config.json stores connection identity only (provider, API key, model, timeout)",
    "  storage.json stores chat file locations, include_legacy flag and UI language (no chat content)",
    "  System prompt, sampling params, effort, active skill and help views are never persisted to config or chat files",
    "  Chat files store only conversation titles/timestamps and message role/content/ts",
]


def line_help_text_en() -> str:
    return f"""aichat v{VERSION} — Pure-chat CLI AI terminal (zero tool calls, zero third-party packages)

[Chat]
  /new, /clear          Start a fresh chat context (keeps system prompt & session settings)
  /retry                Regenerate the last assistant reply
  /undo [n]             Undo the last n turns (default 1)
  /del <index>          Delete the Nth message in /history
  /history [index]      List history messages, or show full content (with reasoning) of message N
  /system [text|-c]     Show / set / clear system prompt (session only)

[Language / 语言]
  /lang [zh|en]         Switch UI language (English or 中文); saved to storage.json and kept across restarts
  --lang en|zh          Override UI language for this run only (also env AICHAT_LANG=en|zh)

[Sessions & chat storage /store]
  /save [name]          Save current chat (new chats go to the active write file; saved ones write back in place)
  /load [name|index]    Load a saved chat; no argument lists all
  /sessions             List saved conversations across all configured chat files
  /store [subcommand]   Manage storage locations (multi-location / multi-file / many chats per file)
  /store add <p1;p2>    Add chat file(s) or folder(s) (.json = chat file, otherwise folder/chats.json)
  /store use <i|path>   Set active write chat file
  /store set <p1;p2>    Replace the location list
  /store rm <i|path>    Remove from list (never deletes files on disk)
  /store merge [target] Merge all locations + legacy sessions into one chat file (dedup, source files kept)
  /store default / legacy  Reset to default file / toggle legacy folder display (default off)
  Default chat file: {default_chat_file()} (same directory as aichat.py, auto-created on startup)
  /export [path.md]     Export current conversation to Markdown

[Model & parameters]
  /model [name|index]   Show or switch model (any model name accepted)
  /model fetch          Pull live model list from server /models (OpenAI / Claude / Gemini / Grok etc.; filters non-chat models)
  /temp [val|off]       Set temperature (off = use API default; session only)
  /top_p [val|off]      Set top_p
  /max [val|off]        Set max_tokens
  /stream [on|off]      Toggle streaming output
  /think [on|off]       Toggle showing reasoning content
  /effort [default|none|<level>]  Reasoning effort (levels fetched live from server /models)
  /usage                Show session token usage
  /config               Show configuration and file paths

[Custom skills (user-defined, never auto-used)]
  /skill                List / manage skills
  /skill use <name|idx> Manually enable a skill (session only; cleared on /new, /load)
  /skill off            Disable active skill
  /skill new <name> <instruction>   Create skill (never auto-enabled)
  /skill edit <name> <new-instruction>
  /skill del <name|idx> Delete skill

[Providers & API keys]
  Built-in foreign presets: openai (GPT-6/5), anthropic (Claude), gemini, xai (Grok), mistral,
                            groq, together, azure (Azure OpenAI) plus openrouter
  Foreign key env vars: OPENAI_API_KEY, ANTHROPIC_API_KEY, GEMINI_API_KEY, XAI_API_KEY,
                        MISTRAL_API_KEY, GROQ_API_KEY, TOGETHER_API_KEY, AZURE_OPENAI_API_KEY
  Note: OpenAI Chat Completions returns reasoning_tokens usage (not raw CoT text); CoT display works for Claude/Gemini/DeepSeek.
  /provider             List providers (* = active)
  /provider <name>      Switch provider
  /provider add <name> <base_url> [openai|anthropic|gemini] [model]   Add custom provider
  /provider local <base_url> [openai|anthropic|gemini] [model]         Local reverse-proxy API (non-Ollama)
  /provider url <url>   Change current provider base_url
  /apikey [key|-c]      Show / set / clear API key (local relays usually need no key)

[Other & notes]
  /help · /exit
  * Interface language defaults to your OS language; switch anytime with /lang en or /lang zh.
  * Line mode only saves chats on /save; full-screen mode auto-saves conversations to chats.json.
  * Requests NEVER include tools or functions. All files are UTF-8."""


def provider_from_spec(name: str, spec: Dict[str, Any], builtin: bool = True) -> Dict[str, Any]:
    return {
        "label": spec.get("label", name),
        "protocol": spec.get("protocol", "openai"),
        "base_url": spec.get("base_url", ""),
        "api_key": spec.get("api_key", ""),
        "env_key": spec.get("env_key", ""),
        "default_model": spec.get("default_model", ""),
        "models": list(spec.get("models", [])),
        "include_usage": spec.get("include_usage", True),
        "requires_key": spec.get("requires_key", True),
        "builtin": builtin,
    }


def default_config() -> Dict[str, Any]:
    cfg: Dict[str, Any] = dict(DEFAULT_SETTINGS)
    cfg["providers"] = {name: provider_from_spec(name, spec) for name, spec in BUILTIN_PROVIDERS.items()}
    return cfg


def save_config(cfg: Dict[str, Any]) -> None:
    """只把连接身份相关字段和服务商定义写入 config.json；运行时设置（系统提示词、采样参数等）一律不落盘。"""
    path = config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    data: Dict[str, Any] = {k: copy.deepcopy(cfg.get(k)) for k in PERSISTED_SETTINGS if k in cfg}
    providers: Dict[str, Any] = {}
    for name, p in (cfg.get("providers") or {}).items():
        if not isinstance(p, dict):
            continue
        providers[name] = {k: copy.deepcopy(v) for k, v in p.items() if not str(k).startswith("_")}
    data["providers"] = providers
    tmp = path.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")
    os.replace(tmp, path)
    try:
        if os.name != "nt":
            os.chmod(path, 0o600)
    except OSError:
        pass


def load_config() -> Dict[str, Any]:
    path = config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        cfg = default_config()
        save_config(cfg)
        return cfg

    cfg: Any = None
    try:
        with open(path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        if not isinstance(cfg, dict):
            raise ValueError("配置文件根节点必须是 JSON 对象")
    except Exception as e:  # 配置损坏：备份旧文件后用默认配置
        backup = path.with_name("config.json.bak")
        try:
            shutil.copyfile(path, backup)
        except OSError:
            pass
        print(f"警告：配置文件无法解析（{e}），已备份到 {backup} 并恢复默认配置。", file=sys.stderr)
        cfg = default_config()
        save_config(cfg)
        return cfg

    cfg.pop("_ephemeral", None)
    providers = cfg.get("providers")
    if not isinstance(providers, dict):
        providers = {}

    # 补齐内置服务商与缺失字段（保留用户已有的 api_key / base_url 等）
    for name, spec in BUILTIN_PROVIDERS.items():
        base = provider_from_spec(name, spec)
        cur = providers.get(name)
        if not isinstance(cur, dict):
            providers[name] = base
        else:
            for k, v in base.items():
                cur.setdefault(k, v)
            cur["builtin"] = True
            if not cur.get("base_url"):
                cur["base_url"] = base["base_url"]
            if name == "local":
                # 兼容旧配置：local 统一按“本地反代 API（默认无需 Key）”处理
                cur["requires_key"] = False
                if not cur.get("label") or cur.get("label") in ("自定义", name):
                    cur["label"] = base["label"]
            elif base.get("models"):
                # 把新版内置型号补充进示例列表（放前面方便选新型号），同时保留用户自己加过的型号；
                # 绝不改动用户当前选中的 cfg["model"]、default_model、api_key 或 base_url。
                merged: List[str] = []
                for m in list(base["models"]) + [str(x) for x in (cur.get("models") or [])]:
                    m = str(m)
                    if m and m not in merged:
                        merged.append(m)
                cur["models"] = merged
        providers[name].pop("_ephemeral", None)
        providers[name].pop("_cli_key", None)

    # 清理非法条目
    for name in list(providers.keys()):
        p = providers[name]
        if not isinstance(p, dict):
            providers.pop(name, None)
            continue
        p.setdefault("label", name)
        p.setdefault("protocol", "openai")
        p.setdefault("base_url", "")
        p.setdefault("api_key", "")
        p.setdefault("env_key", re.sub(r"[^A-Z0-9]+", "_", str(name).upper()) + "_API_KEY")
        p.setdefault("default_model", "")
        p.setdefault("models", [])
        p.setdefault("include_usage", True)
        p.setdefault("requires_key", True)
        p.setdefault("builtin", False)
    cfg["providers"] = providers

    for k, v in DEFAULT_SETTINGS.items():
        if k in TRANSIENT_SETTINGS:
            # 运行时设置不持久化：忽略旧配置里残留的 system / temperature 等字段
            cfg[k] = copy.deepcopy(v)
        else:
            cfg.setdefault(k, copy.deepcopy(v))

    if cfg.get("provider") not in providers:
        cfg["provider"] = "deepseek"
    cur_p = providers[cfg["provider"]]
    if not cfg.get("model"):
        cfg["model"] = cur_p.get("default_model") or "deepseek-chat"
    return cfg


def resolve_key(name: str, p: Dict[str, Any]) -> Tuple[str, str]:
    """返回 (api_key, 来源说明)。优先级：命令行覆盖 > 配置文件 > 环境变量。"""
    cli_key = (p.get("_cli_key") or "").strip()
    if cli_key:
        return cli_key, "命令行参数"
    key = (p.get("api_key") or "").strip()
    if key:
        return key, "配置文件"
    env = (p.get("env_key") or "").strip()
    if env and os.environ.get(env, "").strip():
        return os.environ[env].strip(), f"环境变量 {env}"
    if not p.get("requires_key", True):
        return "", "无需 Key"
    return "", ""


def mask_key(key: str) -> str:
    if not key:
        return ""
    if len(key) > 10:
        return key[:3] + "…" + key[-4:]
    if len(key) > 4:
        return key[:2] + "***" + key[-1]
    return "***"


def join_url(base: str, suffix: str) -> str:
    b = (base or "").rstrip("/")
    if b.endswith(suffix):
        return b
    return b + suffix


def is_azure_openai_base(base_url: str) -> bool:
    """判断是否为 Azure OpenAI（或 Azure AI Foundry 托管 OpenAI）端点。"""
    try:
        u = urllib.parse.urlsplit(str(base_url or "").strip())
    except Exception:
        return False
    host = (u.hostname or "").lower()
    path = (u.path or "").lower()
    return (host.endswith(".openai.azure.com")
            or host.endswith(".cognitiveservices.azure.com")
            or "/openai/deployments/" in path)


def openai_endpoint_url(base_url: str, suffix: str) -> str:
    """构造 OpenAI 兼容端点 URL：正确处理带 ?api-version= 的地址、已带 /chat/completions
    的地址，以及 Azure OpenAI deployment 地址（Azure 模型列表在 /openai/models）。"""
    raw = str(base_url or "").strip()
    if not raw:
        return ""
    try:
        u = urllib.parse.urlsplit(raw)
    except Exception:
        return join_url(raw, suffix)
    path = (u.path or "").rstrip("/")
    is_azure = is_azure_openai_base(raw)
    for tail in ("/chat/completions", "/models"):
        if path.endswith(tail):
            path = path[:-len(tail)]
            break
    if suffix == "/models" and "/openai/deployments/" in path.lower():
        idx = path.lower().index("/openai/deployments/")
        path = path[:idx] + "/openai/models"
    else:
        path = path + suffix
    q = urllib.parse.parse_qsl(u.query, keep_blank_values=True)
    if is_azure and not any(k.lower() == "api-version" for k, _ in q):
        q.append(("api-version", "2024-10-21"))
    query = urllib.parse.urlencode(q) if q else ""
    return urllib.parse.urlunsplit((u.scheme, u.netloc, path, query, ""))


def normalize_base_url(url: str) -> str:
    """补全协议并去掉末尾斜杠：本地地址允许只写 127.0.0.1:8080/v1。"""
    s = str(url or "").strip()
    if not s:
        return ""
    if "://" not in s:
        s = "http://" + s
    return s.rstrip("/")


def validate_base_url(url: str) -> Tuple[str, str]:
    """返回 (规范化后的 base_url, 错误信息)；错误信息为空表示合法。"""
    s = normalize_base_url(url)
    if not s:
        return "", "base_url 不能为空"
    if not re.match(r"^https?://", s, re.I):
        return "", "base_url 需以 http:// 或 https:// 开头"
    try:
        parsed = urllib.parse.urlsplit(s)
        host = parsed.hostname
    except Exception:
        return "", "base_url 格式不正确"
    if not host:
        return "", "base_url 缺少主机名"
    return s, ""


def is_local_base_url(url: str) -> bool:
    """判断是否为本地/局域网地址（本地反代 API、Ollama 或内网网关）。"""
    s = normalize_base_url(url)
    if not s:
        return False
    try:
        host = (urllib.parse.urlsplit(s).hostname or "").strip().lower().strip("[]")
    except Exception:
        return False
    if not host:
        return False
    if host in ("localhost", "0.0.0.0", "::1", "host.docker.internal") or host.endswith(".local"):
        return True
    try:
        ip = ipaddress.ip_address(host)
        return bool(ip.is_loopback or ip.is_private or ip.is_link_local)
    except ValueError:
        return False


def make_custom_provider_entry(name: str, base_url: str, protocol: str, model: str) -> Dict[str, Any]:
    """创建 /provider add 的自定义服务商条目；本地地址自动按本地反代处理（默认无需 Key，仍可 /apikey）。"""
    local = is_local_base_url(base_url)
    return {
        "label": "本地反代" if local else "自定义",
        "protocol": protocol,
        "base_url": base_url.rstrip("/"),
        "api_key": "",
        "env_key": re.sub(r"[^A-Z0-9]+", "_", name.upper()) + "_API_KEY",
        "default_model": model,
        "models": [model] if model else [],
        "include_usage": True,
        "requires_key": not local,
        "builtin": False,
    }


def _network_error_message(url: str, reason: Any) -> str:
    if is_local_base_url(url):
        return (f"无法连接本地反代 API：{reason}（请确认本地反代已启动、地址和端口正确；"
                f"可用 /provider url <地址> 修改当前服务商地址）")
    return f"网络请求失败：{reason}（请检查网络或代理设置）"


# ---------------------------------------------------------------------------
# 错误类型与 HTTP 请求
# ---------------------------------------------------------------------------
class ApiError(Exception):
    def __init__(self, message: str, status: Optional[int] = None, raw: str = "", retry_after: Optional[float] = None):
        super().__init__(message)
        self.message = message
        self.status = status
        self.raw = raw or ""
        self.retry_after = retry_after


def _extract_err_msg(raw: str) -> str:
    raw = (raw or "").strip()
    if not raw:
        return ""
    try:
        data = json.loads(raw)
    except Exception:
        return raw[:300]
    if isinstance(data, dict):
        err = data.get("error")
        if isinstance(err, dict):
            m = err.get("message") or err.get("msg") or err.get("code")
            if m:
                return str(m)
        if isinstance(err, str) and err:
            return err
        for k in ("message", "msg", "detail", "error_msg"):
            v = data.get(k)
            if isinstance(v, str) and v:
                return v
    if isinstance(data, list) and data and isinstance(data[0], dict):
        err = data[0].get("error")
        if isinstance(err, dict) and err.get("message"):
            return str(err["message"])
    return raw[:300]


def friendly_error(status: int, raw: str) -> str:
    msg = _extract_err_msg(raw)
    hints = {
        400: "请求参数有误",
        401: "API Key 无效或未授权；可用 /apikey <key> 重新设置",
        402: "余额不足或额度用尽（DeepSeek 官方请到 platform.deepseek.com 充值）",
        403: "无权限访问（Key 权限不足或地区受限）",
        404: "接口地址或模型不存在；请检查 base_url 与 /model",
        413: "请求体过大（上下文太长）；可用 /undo 撤回或 /new 开新会话",
        422: "请求参数无效",
        429: "请求过于频繁或触发限流，请稍后再试",
        500: "服务端内部错误，请稍后再试",
        502: "服务端网关错误，请稍后再试",
        503: "服务端繁忙/过载，请稍后再试",
        504: "服务端网关超时，请稍后再试",
    }
    hint = hints.get(status, "")
    core = f"HTTP {status}"
    if msg:
        core += f": {msg}"
    if hint:
        core += f"（{hint}）"
    return core


def _retry_after(headers: Any) -> Optional[float]:
    try:
        v = headers.get("Retry-After") if headers is not None else None
        if v is None:
            return None
        sec = float(str(v).strip())
        return max(0.0, min(sec, 10.0))
    except Exception:
        return None


def _proxy_endpoint(proxy_url: str) -> Optional[Tuple[str, int]]:
    try:
        s = str(proxy_url).strip()
        if "://" not in s:
            s = "http://" + s
        u = urllib.parse.urlsplit(s)
        if not u.hostname:
            return None
        port = u.port or (443 if u.scheme == "https" else 80)
        return u.hostname, int(port)
    except Exception:
        return None


def _proxy_tcp_reachable(proxy_url: str, timeout: float = 0.8) -> bool:
    """快速探测代理端口能否建立 TCP 连接；配置无法解析时按“可用”处理，交给请求本身报错。"""
    ep = _proxy_endpoint(proxy_url)
    if ep is None:
        return True
    try:
        with socket.create_connection(ep, timeout=timeout):
            return True
    except OSError:
        return False


class ProxyFallbackOpener:
    """带自动直连回退的 opener。

    优先使用 --proxy 或系统/环境代理；如果代理端口根本连不上（例如代理软件没开、
    继承了失效的 HTTP_PROXY），自动改用直连并在本次运行内记住该选择。
    """

    def __init__(self, proxy: Optional[str] = None):
        self.explicit_proxy = str(proxy).strip() if proxy else ""
        if self.explicit_proxy:
            proxies = {"http": self.explicit_proxy, "https": self.explicit_proxy}
        else:
            raw = urllib.request.getproxies() or {}
            proxies = {}
            for key in ("http", "https"):
                val = str(raw.get(key) or "").strip()
                if val:
                    proxies[key] = val
        self.proxies = proxies
        self.has_proxy = bool(proxies)
        self._direct = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self._proxy = self._direct
        self.used_direct_fallback = False
        if self.has_proxy:
            unique_urls = list(dict.fromkeys(proxies.values()))
            if not any(_proxy_tcp_reachable(u) for u in unique_urls):
                # 代理端口没人监听：别白白请求失败，直接直连
                self.used_direct_fallback = True
            else:
                self._proxy = urllib.request.build_opener(urllib.request.ProxyHandler(proxies))

    @staticmethod
    def _is_dead_proxy_error(exc: BaseException) -> bool:
        if isinstance(exc, urllib.error.HTTPError):
            return False
        reason = getattr(exc, "reason", None)
        for x in (exc, reason):
            if x is None:
                continue
            if isinstance(x, ConnectionRefusedError):
                return True
            if isinstance(x, OSError):
                if getattr(x, "winerror", None) == 10061:
                    return True
                if getattr(x, "errno", None) in (61, 111, 10061):
                    return True
            if isinstance(x, str) and "refused" in x.lower():
                return True
        return False

    @staticmethod
    def _request_url(args: Any) -> str:
        if not args:
            return ""
        target = args[0]
        u = getattr(target, "full_url", None)
        if not u and isinstance(target, str):
            u = target
        return str(u or "")

    def open(self, *args, **kwargs):
        # 本地反代 / 局域网服务永远直连，不绕系统代理或 --proxy
        if is_local_base_url(self._request_url(args)):
            return self._direct.open(*args, **kwargs)
        if not self.has_proxy or self.used_direct_fallback:
            return self._direct.open(*args, **kwargs)
        try:
            return self._proxy.open(*args, **kwargs)
        except Exception as e:
            if not self._is_dead_proxy_error(e):
                raise
            # 运行中代理突然退出：改直连重试一次，并把直连选择记住
            try:
                resp = self._direct.open(*args, **kwargs)
            except Exception:
                raise e from None
            self.used_direct_fallback = True
            return resp


def make_opener(proxy: Optional[str] = None) -> ProxyFallbackOpener:
    return ProxyFallbackOpener(proxy)


def http_post(url: str, headers: Dict[str, str], body_bytes: bytes, timeout: float, opener: urllib.request.OpenerDirector):
    """POST 并返回响应对象；对网络错误 / 429 / 5xx 自动重试最多 3 次。"""
    last_err: Optional[ApiError] = None
    for attempt in range(3):
        req = urllib.request.Request(url, data=body_bytes, headers=headers, method="POST")
        try:
            return opener.open(req, timeout=timeout)
        except urllib.error.HTTPError as e:
            raw = ""
            try:
                raw = e.read().decode("utf-8", "replace")
            except Exception:
                pass
            err = ApiError(friendly_error(e.code, raw), status=e.code, raw=raw, retry_after=_retry_after(e.headers))
            last_err = err
            if e.code in RETRY_STATUS and attempt < 2:
                delay = err.retry_after if err.retry_after is not None else 1.2 * (attempt + 1)
                time.sleep(delay)
                continue
            raise err from None
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            reason = getattr(e, "reason", None) or e
            err = ApiError(_network_error_message(url, reason), status=None)
            last_err = err
            if attempt < 2:
                time.sleep(1.2 * (attempt + 1))
                continue
            raise err from None
    raise last_err or ApiError("请求失败")


def http_get(url: str, headers: Dict[str, str], timeout: float,
             opener: urllib.request.OpenerDirector) -> str:
    """带有限重试的 GET 请求，返回响应文本（错误统一转 ApiError，含 HTTP 状态与原文）。"""
    last_err: Optional[ApiError] = None
    req_timeout = min(20.0, max(3.0, timeout))
    for attempt in range(3):
        req = urllib.request.Request(url, headers=headers, method="GET")
        try:
            with opener.open(req, timeout=req_timeout) as resp:
                return resp.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as e:
            try:
                raw = e.read().decode("utf-8", "replace")
            except Exception:
                raw = ""
            err = ApiError(friendly_error(e.code, raw), status=e.code, raw=raw,
                           retry_after=_retry_after(e.headers))
            last_err = err
            if e.code in RETRY_STATUS and attempt < 2:
                wait = err.retry_after if err.retry_after is not None else (0.6 * (2 ** attempt))
                time.sleep(min(wait, 5.0))
                continue
            raise err from None
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            reason = getattr(e, "reason", None) or e
            err = ApiError(_network_error_message(url, reason), status=None)
            last_err = err
            if attempt < 2:
                time.sleep(0.5 * (2 ** attempt))
                continue
            raise err from None
    raise last_err or ApiError("网络请求失败")


def _append_query_params(url: str, params: List[Tuple[str, str]]) -> str:
    u = urllib.parse.urlsplit(url)
    q = urllib.parse.parse_qsl(u.query, keep_blank_values=True) + list(params)
    return urllib.parse.urlunsplit((u.scheme, u.netloc, u.path, urllib.parse.urlencode(q), u.fragment))


def _models_catalog_headers(p: Dict[str, Any], key: str, protocol: str) -> Dict[str, str]:
    headers = {"Accept": "application/json", "User-Agent": USER_AGENT}
    if protocol == "anthropic":
        if key:
            headers["x-api-key"] = key
        headers["anthropic-version"] = "2023-06-01"
    elif protocol == "gemini":
        if key:
            headers["x-goog-api-key"] = key
    elif is_azure_openai_base(str(p.get("base_url") or "")):
        if key:
            headers["api-key"] = key
    elif key:
        headers["Authorization"] = "Bearer " + key
    return headers


def fetch_model_catalog(provider_name: str, p: Dict[str, Any], key: str,
                        timeout: float, opener: urllib.request.OpenerDirector,
                        err_prefix: str = "无法从服务端获取思考强度档位") -> List[Dict[str, Any]]:
    """GET 服务端模型目录，返回每项含 id 的字典列表。

    支持 openai（含 Azure OpenAI / 本地反代）、anthropic（/v1/models）、gemini（/models）三种原生协议。
    """
    protocol = str(p.get("protocol") or "openai").strip().lower()
    if protocol not in ("openai", "anthropic", "gemini"):
        raise ApiError(f"{err_prefix}：当前协议（{protocol}）不支持拉取模型列表")
    if not key and p.get("requires_key", True):
        raise ApiError(f"{err_prefix}：当前服务商未设置 API Key，无法向服务端获取模型列表")
    base = str(p.get("base_url") or "").strip().rstrip("/")
    if not base:
        raise ApiError(f"{err_prefix}：当前服务商未配置 base_url")
    headers = _models_catalog_headers(p, key, protocol)
    try:
        if protocol == "openai":
            url = openai_endpoint_url(base, "/models")
            obj = json.loads(http_get(url, headers, timeout, opener))
            data = None
            if isinstance(obj, dict):
                data = obj.get("data")
                if data is None and isinstance(obj.get("value"), list):
                    data = obj["value"]
            elif isinstance(obj, list):
                data = obj
            if not isinstance(data, list):
                raise ApiError(f"{err_prefix}：服务端 /models 返回格式异常（缺少 data 列表）")
            out: List[Dict[str, Any]] = []
            for x in data:
                if isinstance(x, dict):
                    d = dict(x)
                    mid = d.get("id") or d.get("model")
                    if mid:
                        d["id"] = str(mid)
                        out.append(d)
            return out
        if protocol == "anthropic":
            items: List[Dict[str, Any]] = []
            after_id = ""
            for _ in range(4):
                params = [("limit", "1000")] + ([("after_id", after_id)] if after_id else [])
                url = _append_query_params(join_url(base, "/models"), params)
                obj = json.loads(http_get(url, headers, timeout, opener))
                data = obj.get("data") if isinstance(obj, dict) else None
                if not isinstance(data, list):
                    raise ApiError(f"{err_prefix}：Anthropic /v1/models 返回缺少 data 列表")
                for x in data:
                    if isinstance(x, dict) and x.get("id"):
                        d = dict(x)
                        d["id"] = str(d["id"])
                        items.append(d)
                if isinstance(obj, dict) and obj.get("has_more") and data and isinstance(data[-1], dict):
                    after_id = str(data[-1].get("id") or "")
                    if after_id:
                        continue
                break
            return items
        # gemini
        items = []
        page_token = ""
        for _ in range(5):
            params = [("pageSize", "1000")] + ([("pageToken", page_token)] if page_token else [])
            url = _append_query_params(join_url(base, "/models"), params)
            obj = json.loads(http_get(url, headers, timeout, opener))
            data = obj.get("models") if isinstance(obj, dict) else None
            if not isinstance(data, list):
                raise ApiError(f"{err_prefix}：Gemini /models 返回缺少 models 列表")
            for x in data:
                if isinstance(x, dict):
                    mid = str(x.get("name") or x.get("id") or "")
                    if mid.startswith("models/"):
                        mid = mid[len("models/"):]
                    if mid:
                        d = dict(x)
                        d["id"] = mid
                        items.append(d)
            if isinstance(obj, dict) and obj.get("nextPageToken"):
                page_token = str(obj["nextPageToken"])
                continue
            break
        return items
    except ApiError as e:
        if e.message.startswith(err_prefix):
            raise
        raise ApiError(f"{err_prefix}：{e.message}", status=e.status, raw=e.raw) from None
    except json.JSONDecodeError:
        raise ApiError(f"{err_prefix}：/models 返回的不是有效 JSON") from None


_NON_CHAT_MODEL_MARKERS = (
    "embed", "tts", "whisper", "transcribe", "transcription", "realtime", "audio", "speech",
    "voice", "image", "dall-e", "imagen", "sora", "veo-", "lyria", "moderation", "rerank",
    "babbage", "similarity", "aqa",
)


def filter_chat_model_ids(models: List[Dict[str, Any]]) -> List[str]:
    """从服务端模型目录筛出适合纯文本聊天的模型 id（剔除嵌入/语音/绘图/审核等非聊天模型）。"""
    out: List[str] = []
    for item in models or []:
        if not isinstance(item, dict):
            continue
        mid = str(item.get("id") or "").strip()
        if not mid:
            continue
        methods = item.get("supportedGenerationMethods")
        if isinstance(methods, list) and methods:
            if not any(m in ("generateContent", "streamGenerateContent") for m in methods):
                continue
        ml = mid.lower()
        if any(mark in ml for mark in _NON_CHAT_MODEL_MARKERS):
            continue
        if mid not in out:
            out.append(mid)
    return out


def fetch_live_chat_models(cfg: Dict[str, Any], opener: urllib.request.OpenerDirector,
                           provider_name: Optional[str] = None) -> Tuple[List[str], int, int]:
    """向服务端拉取实时聊天模型列表：返回 (聊天模型 id 列表, 原始条目数, 被过滤的非聊天条目数)。"""
    name = provider_name or cfg.get("provider") or ""
    p = (cfg.get("providers") or {}).get(name) or {}
    key, _ = resolve_key(name, p)
    timeout = float(cfg.get("timeout") or 300)
    catalog = fetch_model_catalog(name, p, key, timeout, opener,
                                  err_prefix="无法从服务端拉取模型列表")
    ids = filter_chat_model_ids(catalog)
    return ids, len(catalog), max(0, len(catalog) - len(ids))


def _parse_effort_levels_from_error(text: str) -> List[str]:
    """从服务端 400 校验错误原文里提取它声明支持的 effort 枚举值（绝不本地写死档位）。"""
    if not text:
        return []
    markers = [
        r"supported\s+values\s*(?:are|:)?\s*[:=]?\s*",
        r"valid\s+(?:enum\s+)?values\s*(?:are|:)?\s*[:=]?\s*",
        r"allowed\s+values\s*(?:are|:)?\s*[:=]?\s*",
        r"input\s+should\s+be\s*",
        r"(?:must\s+be|expected|choose)\s+one\s+of\s*[:=]?\s*",
        r"expected\s+one\s+of\s*[:=]?\s*",
    ]
    stop = {
        "value", "values", "supported", "valid", "allowed", "expected", "one", "of", "or", "and",
        "be", "must", "is", "are", "type", "string", "enum", "field", "parameter", "param",
        "reasoning", "effort", "reasoning_effort", "input", "should", "but", "got", "received",
        "instead", "default", "true", "false", "null", "invalid", "input_value", "input_type",
        "thinking", "level", "levels", "list", "str", "int", "given", "found", "please", "use",
        "at", "in", "to", "with", "on", "for", "the", "a", "an", "server", "error", "code",
    }
    core_levels = {"none", "minimal", "low", "medium", "high", "xhigh", "max"}
    out: List[str] = []
    low_text = text.lower()
    for pat in markers:
        for m in re.finditer(pat, low_text):
            seg = text[m.end():m.end() + 320].split("\n")[0]
            seg = re.split(r"\s+(?:for|in)\s+['\"]?(?:reasoning|output_config|generation)", seg)[0]
            cands: List[str] = re.findall(r"['\"`]([A-Za-z][A-Za-z0-9_-]{0,23})['\"`]", seg)
            if not cands:
                cands = re.findall(r"\b[A-Za-z][A-Za-z0-9_-]{1,23}\b", seg)
            batch: List[str] = []
            for c in cands:
                cl = c.lower()
                if cl in stop or cl in ("none", "default"):
                    continue
                if len(cl) > 16 or "_" in cl or not re.match(r"^[a-z][a-z0-9]*$", cl):
                    continue
                if cl in core_levels:
                    if cl not in batch:
                        batch.append(cl)
                elif any(x in core_levels for x in batch) and (f"'{c}'" in seg or f'"{c}"' in seg):
                    if cl not in batch:
                        batch.append(cl)
            if any(x in core_levels for x in batch) or any(x in core_levels for x in out):
                for lv in batch:
                    if lv not in out:
                        out.append(lv)
    return out


def _probe_effort_levels(provider_name: str, p: Dict[str, Any], key: str, model: str,
                         timeout: float, opener: urllib.request.OpenerDirector) -> Dict[str, Any]:
    """当官方 /models 不列 effort.supported_levels 时，向服务端发一次最小参数校验请求（哨兵档位值），
    从服务端 400 错误里它声明的枚举列表中解析真实档位。参数校验在生成前失败、不消耗正常输出 token；
    若服务端忽略非法值返回 200，max_tokens 上限限制在 16。绝不本地写死各厂商档位列表。"""
    protocol = str(p.get("protocol") or "openai").strip().lower()
    timeout_s = min(20.0, max(5.0, timeout))
    try:
        if protocol == "anthropic":
            url = join_url(p.get("base_url") or "", "/messages")
            headers = {
                "Content-Type": "application/json",
                "anthropic-version": "2023-06-01",
                "User-Agent": USER_AGENT,
            }
            if key:
                headers["x-api-key"] = key
            body = {
                "model": model, "max_tokens": 16, "stream": False,
                "messages": [{"role": "user", "content": "ping"}],
                "thinking": {"type": "adaptive"},
                "output_config": {"effort": "__aichat_probe__"},
            }
            with_bytes = json.dumps(body, ensure_ascii=False).encode("utf-8")
            resp = http_post(url, headers, with_bytes, timeout_s, opener)
            resp.close()
            return {"supported_levels": [], "default_level": None, "has_server_levels": False,
                    "allow_passthrough": True}
        if protocol == "gemini":
            base = str(p.get("base_url") or "").rstrip("/")
            url = f"{base}/models/{urllib.parse.quote(model, safe='')}:generateContent"
            headers = {"Content-Type": "application/json", "User-Agent": USER_AGENT}
            if key:
                headers["x-goog-api-key"] = key
            body = {
                "contents": [{"role": "user", "parts": [{"text": "ping"}]}],
                "generationConfig": {
                    "maxOutputTokens": 16,
                    "thinkingConfig": {"thinkingLevel": "AICHAT_INVALID_LEVEL_PROBE"},
                },
            }
            resp = http_post(url, headers, json.dumps(body, ensure_ascii=False).encode("utf-8"),
                             timeout_s, opener)
            resp.close()
            return {"supported_levels": [], "default_level": None, "has_server_levels": False,
                    "allow_passthrough": True}
        # openai 兼容（含 xAI）
        headers = _openai_headers(key, False, p)
        body = _openai_body(provider_name, p, model, "", [{"role": "user", "content": "ping"}],
                            False, None, None, 16, reasoning_effort="__aichat_probe__")
        url = openai_endpoint_url(p.get("base_url") or "", "/chat/completions")
        resp = http_post(url, headers, json.dumps(body, ensure_ascii=False).encode("utf-8"),
                         timeout_s, opener)
        resp.close()
        return {"supported_levels": [], "default_level": None, "has_server_levels": False,
                "allow_passthrough": True}
    except ApiError as e:
        if e.status == 404:
            raise ApiError(f"无法从服务端获取思考强度档位：{e.message}", status=404, raw=e.raw) from None
        if e.status not in (400, 422):
            raise ApiError(f"无法从服务端获取思考强度档位（服务端校验失败）：{e.message}") from None
        raw_err = (e.raw or "") + "\n" + (e.message or "")
        levels = _parse_effort_levels_from_error(raw_err)
        if levels:
            return {"supported_levels": levels, "default_level": None, "has_server_levels": True,
                    "allow_passthrough": False, "source": "server_validation"}
        allow_pass = True
        low = raw_err.lower()
        if protocol == "anthropic" and "adaptive" in low and (
                "not support" in low or "unsupported" in low or "only" in low):
            allow_pass = False
        return {"supported_levels": [], "default_level": None, "has_server_levels": False,
                "allow_passthrough": allow_pass}


def fetch_effort_meta(provider_name: str, p: Dict[str, Any], key: str, model: str,
                      timeout: float, opener: urllib.request.OpenerDirector) -> Dict[str, Any]:
    models = fetch_model_catalog(provider_name, p, key, timeout, opener)
    meta = extract_effort_meta(models, model, provider_name)
    if meta:
        out = dict(meta)
        out["has_server_levels"] = True
        return out
    # 原生推理服务商（OpenAI GPT / Claude / Gemini / xAI 内置预设）官方 /models 通常不列 effort 枚举：
    # 向服务端参数校验层索要真实档位；DeepSeek 与自定义/本地服务商维持严格规则，绝不本地编造档位。
    if provider_name in NATIVE_EFFORT_PROVIDERS and p.get("builtin"):
        return _probe_effort_levels(provider_name, p, key, model, timeout, opener)
    raise ApiError(f"服务端 /models 未提供模型「{model}」的思考强度档位（effort 元数据）")


def cached_effort_meta(cfg: Dict[str, Any], opener: urllib.request.OpenerDirector,
                       cache: Dict[Any, Any], force: bool = False) -> Dict[str, Any]:
    """按 (服务商, base_url, 模型, Key) 缓存服务端档位，默认 300 秒内复用。"""
    name = cfg.get("provider") or ""
    p = (cfg.get("providers") or {}).get(name) or {}
    key, _ = resolve_key(name, p)
    model = str(cfg.get("model") or "")
    ck = (name, str(p.get("base_url") or ""), model, key)
    now = time.time()
    hit = cache.get(ck)
    if not force and hit and now - hit[0] < 300:
        return hit[1]
    timeout = min(15.0, max(3.0, float(cfg.get("timeout") or 300)))
    meta = fetch_effort_meta(name, p, key, model, timeout, opener)
    cache[ck] = (now, meta)
    return meta


# ---------------------------------------------------------------------------
# 对话结果与 usage 处理
# ---------------------------------------------------------------------------
@dataclass
class ChatResult:
    content: str = ""
    reasoning: str = ""
    usage: Dict[str, Any] = field(default_factory=dict)
    finish_reason: Optional[str] = None
    model: str = ""
    interrupted: bool = False
    warnings: List[str] = field(default_factory=list)


def _as_text(v: Any) -> str:
    if v is None:
        return ""
    if isinstance(v, str):
        return v
    if isinstance(v, list):
        parts: List[str] = []
        for item in v:
            if isinstance(item, dict):
                if "text" in item:
                    parts.append(str(item.get("text") or ""))
            elif isinstance(item, str):
                parts.append(item)
        return "".join(parts)
    return str(v)


def _finalize_usage(u: Dict[str, Any]) -> None:
    if not isinstance(u, dict):
        return
    for k in ("prompt", "completion", "total", "cache_hit", "reasoning"):
        v = u.get(k)
        if v is not None:
            try:
                u[k] = int(v)
            except (TypeError, ValueError):
                u.pop(k, None)
    if u.get("total") is None and u.get("prompt") is not None and u.get("completion") is not None:
        u["total"] = u["prompt"] + u["completion"]


def _apply_openai_usage(result: ChatResult, u: Any) -> None:
    if not isinstance(u, dict):
        return
    us = result.usage
    if u.get("prompt_tokens") is not None:
        us["prompt"] = u["prompt_tokens"]
    if u.get("completion_tokens") is not None:
        us["completion"] = u["completion_tokens"]
    if u.get("total_tokens") is not None:
        us["total"] = u["total_tokens"]
    if u.get("prompt_cache_hit_tokens") is not None:
        us["cache_hit"] = u["prompt_cache_hit_tokens"]
    elif isinstance(u.get("prompt_tokens_details"), dict) and u["prompt_tokens_details"].get("cached_tokens") is not None:
        us["cache_hit"] = u["prompt_tokens_details"]["cached_tokens"]
    ctd = u.get("completion_tokens_details")
    if isinstance(ctd, dict) and ctd.get("reasoning_tokens") is not None:
        us["reasoning"] = ctd["reasoning_tokens"]
    _finalize_usage(us)


def _merge_consecutive(messages: List[Dict[str, Any]]) -> List[Dict[str, str]]:
    """把连续同角色消息合并（Anthropic / Gemini 要求角色交替）。"""
    out: List[Dict[str, str]] = []
    for m in messages:
        role = m.get("role")
        if role not in ("user", "assistant"):
            continue
        content = m.get("content") or ""
        if out and out[-1]["role"] == role:
            out[-1]["content"] = out[-1]["content"] + "\n\n" + content
        else:
            out.append({"role": role, "content": content})
    return out


# ---------------------------------------------------------------------------
# 三种协议：请求构造 + 流式/非流式解析
# ---------------------------------------------------------------------------
def _is_openai_strict_reasoning(model: str) -> bool:
    """OpenAI 原生推理模型（o1/o3/o4、gpt-5/gpt-6 非 chat 变体）：
    不支持自定义 temperature/top_p，且输出上限参数用 max_completion_tokens。"""
    b = str(model or "").strip().lower().split("/")[-1]
    if "-chat" in b:
        return False
    return bool(re.match(r"^(o1|o3|o4)(-|$)", b) or re.match(r"^gpt-[56](?:\.\d+)?(?:-|$)", b))


def _openai_body(provider_name: str, p: Dict[str, Any], model: str, system: str,
                 messages: List[Dict[str, Any]], stream: bool,
                 temperature: Optional[float], top_p: Optional[float],
                 max_tokens: Optional[int],
                 reasoning_effort: Optional[str] = None) -> Dict[str, Any]:
    msgs: List[Dict[str, str]] = []
    if system and system.strip():
        msgs.append({"role": "system", "content": system})
    for m in messages:
        role = m.get("role")
        if role in ("user", "assistant"):
            msgs.append({"role": role, "content": m.get("content") or ""})
    body: Dict[str, Any] = {"model": model, "messages": msgs, "stream": bool(stream)}

    base_low = str(p.get("base_url") or "").lower()
    openai_native = (provider_name in ("openai", "azure")
                     or "api.openai.com" in base_low
                     or is_azure_openai_base(base_low))
    strict_reasoning = _is_openai_strict_reasoning(model)

    # DeepSeek reasoner 与 OpenAI o 系 / GPT-5 / GPT-6 推理模型不支持自定义 temperature / top_p
    skip_sampling = ((provider_name == "deepseek" and "reasoner" in str(model).lower())
                     or (strict_reasoning and openai_native))
    if not skip_sampling:
        if temperature is not None:
            body["temperature"] = float(temperature)
        if top_p is not None:
            body["top_p"] = float(top_p)
    if max_tokens:
        if strict_reasoning and openai_native:
            body["max_completion_tokens"] = int(max_tokens)
        else:
            body["max_tokens"] = int(max_tokens)
    if reasoning_effort:
        # Chat Completions 顶层 reasoning_effort：DeepSeek 为 none/low/high/max，
        # OpenAI 为 none/minimal/low/medium/high/xhigh（以服务端返回的档位为准）。
        body["reasoning_effort"] = reasoning_effort
    if stream and p.get("include_usage", True):
        body["stream_options"] = {"include_usage": True}
    return body


def _openai_headers(key: str, stream: bool, p: Optional[Dict[str, Any]] = None) -> Dict[str, str]:
    h = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream" if stream else "application/json",
        "User-Agent": USER_AGENT,
    }
    if p and is_azure_openai_base(str(p.get("base_url") or "")):
        if key:
            h["api-key"] = key
    elif key:
        h["Authorization"] = "Bearer " + key
    return h


def _openai_send(p: Dict[str, Any], key: str, body: Dict[str, Any], stream: bool,
                 timeout: float, opener: urllib.request.OpenerDirector,
                 notes: Optional[List[str]] = None):
    """发送 OpenAI 兼容请求；遇到不兼容的参数/角色时按服务端 400 提示自动降级重试。"""
    url = openai_endpoint_url(p.get("base_url", ""), "/chat/completions")
    headers = _openai_headers(key, stream, p)
    cur = dict(body)
    cur["messages"] = [dict(m) for m in body.get("messages") or []]
    tries = 0
    bad_words = ("unsupported", "not support", "不支持", "unrecognized", "unknown",
                 "invalid", "unexpected", "does not", "only the default", "not allowed")
    while True:
        payload = json.dumps(cur, ensure_ascii=False).encode("utf-8")
        try:
            return http_post(url, headers, payload, timeout, opener)
        except ApiError as e:
            if e.status != 400 or tries >= 6:
                raise
            low = (str(e.message) + " " + (e.raw or "")).lower()
            changed = False
            cur_eff = str(cur.get("reasoning_effort") or "")
            eff_mentioned = ("reasoning_effort" in low or "reasoning.effort" in low
                             or (bool(cur_eff) and (f"'{cur_eff}'" in low or f'"{cur_eff}"' in low) and "value" in low))
            if "stream_options" in low and "stream_options" in cur:
                cur.pop("stream_options", None)
                changed = True
            elif "max_completion_tokens" in low and "max_tokens" in cur:
                cur["max_completion_tokens"] = cur.pop("max_tokens")
                changed = True
            elif "max_tokens" in low and "max_completion_tokens" in cur and any(w in low for w in bad_words):
                cur["max_tokens"] = cur.pop("max_completion_tokens")
                changed = True
            elif (cur.get("reasoning_effort") == "max" and eff_mentioned
                  and ("unsupported_value" in low or any(w in low for w in bad_words))):
                # OpenAI 官方指南：Chat Completions 下 max 被拒（unsupported_value）时改用 xhigh
                cur["reasoning_effort"] = "xhigh"
                if notes is not None:
                    notes.append("服务端在 Chat Completions 下不支持 reasoning_effort=max，已按官方建议改用 xhigh")
                changed = True
            elif eff_mentioned and "reasoning_effort" in cur and any(
                    w in low for w in bad_words + ("unrecognized",)):
                dropped = str(cur.get("reasoning_effort") or "")
                cur.pop("reasoning_effort", None)
                if notes is not None:
                    if dropped == "none":
                        notes.append("服务端不支持 reasoning_effort=none（无法关闭思考），已省略该参数交由服务端默认处理")
                    else:
                        notes.append(f"服务端不支持 reasoning_effort={dropped}，已省略该参数交由服务端默认处理")
                changed = True
            elif "temperature" in low and "temperature" in cur and any(
                    w in low for w in bad_words + ("default",)):
                cur.pop("temperature", None)
                changed = True
            elif "top_p" in low and "top_p" in cur and any(
                    w in low for w in bad_words + ("default",)):
                cur.pop("top_p", None)
                changed = True
            elif ("developer" in low and "system" in low and "role" in low and cur.get("messages")
                  and cur["messages"][0].get("role") == "system"):
                cur["messages"][0]["role"] = "developer"
                if notes is not None:
                    notes.append("该模型要求使用 developer 角色替代 system，已自动转换")
                changed = True
            if not changed:
                raise
            tries += 1


def _consume_sse(resp: Any, result: ChatResult, handle_payload: Callable[[str], None]) -> None:
    """逐行读取 SSE；handle_payload 可能抛出 ApiError。"""
    try:
        while True:
            raw = resp.readline()
            if not raw:
                break
            line = raw.decode("utf-8", "replace").strip()
            if not line or line.startswith(":"):
                continue
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if not payload:
                continue
            if payload == "[DONE]":
                break
            handle_payload(payload)
    except ApiError:
        raise
    except KeyboardInterrupt:
        result.interrupted = True
    except Exception as e:  # 读取中途断开等
        if result.content or result.reasoning:
            result.interrupted = True
        else:
            raise ApiError(f"读取流式响应失败：{e}") from None
    finally:
        try:
            resp.close()
        except Exception:
            pass


def _read_json(resp: Any) -> Any:
    try:
        raw = resp.read()
    except Exception as e:
        raise ApiError(f"读取响应失败：{e}") from None
    finally:
        try:
            resp.close()
        except Exception:
            pass
    text = raw.decode("utf-8", "replace").strip()
    if not text:
        raise ApiError("服务端返回了空响应")
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        raise ApiError("无法解析服务端返回的 JSON：" + text[:200]) from None


def _stream_error_message(obj: Any) -> Optional[str]:
    if isinstance(obj, dict) and obj.get("error"):
        err = obj["error"]
        if isinstance(err, dict):
            return str(err.get("message") or err)
        return str(err)
    return None


def _openai_chat(provider_name: str, p: Dict[str, Any], key: str, model: str, *,
                 system: str, messages: List[Dict[str, Any]], stream: bool,
                 temperature: Optional[float], top_p: Optional[float], max_tokens: Optional[int],
                 timeout: float, opener: urllib.request.OpenerDirector,
                 on_reasoning: Optional[Callable[[str], None]],
                 on_text: Optional[Callable[[str], None]],
                 reasoning_effort: Optional[str] = None) -> ChatResult:
    body = _openai_body(provider_name, p, model, system, messages, stream,
                        temperature, top_p, max_tokens, reasoning_effort=reasoning_effort)
    warnings: List[str] = []
    if temperature is not None and "temperature" not in body and _is_openai_strict_reasoning(model):
        warnings.append("该推理模型不支持自定义 temperature，已按服务端默认发送")
    if top_p is not None and "top_p" not in body and _is_openai_strict_reasoning(model):
        warnings.append("该推理模型不支持自定义 top_p，已按服务端默认发送")
    resp = _openai_send(p, key, body, stream, timeout, opener, notes=warnings)
    result = ChatResult(model=model, warnings=warnings)

    if stream:
        def handle(payload: str) -> None:
            try:
                obj = json.loads(payload)
            except json.JSONDecodeError:
                return
            if not isinstance(obj, dict):
                return
            err_msg = _stream_error_message(obj)
            if err_msg:
                raise ApiError(f"服务端返回错误：{err_msg}")
            if obj.get("usage"):
                _apply_openai_usage(result, obj.get("usage"))
            choices = obj.get("choices") or []
            if not choices or not isinstance(choices[0], dict):
                return
            ch = choices[0]
            delta = ch.get("delta") or {}
            if isinstance(delta, dict):
                rc = _as_text(delta.get("reasoning_content") or delta.get("reasoning"))
                if rc:
                    result.reasoning += rc
                    if on_reasoning:
                        on_reasoning(rc)
                ct = _as_text(delta.get("content"))
                if ct:
                    result.content += ct
                    if on_text:
                        on_text(ct)
            fr = ch.get("finish_reason")
            if fr:
                result.finish_reason = fr
        _consume_sse(resp, result, handle)
        return result

    # 非流式
    data = _read_json(resp)
    err_msg = _stream_error_message(data)
    if err_msg:
        raise ApiError(f"服务端返回错误：{err_msg}")
    if not isinstance(data, dict):
        raise ApiError("服务端返回格式异常")
    choices = data.get("choices") or []
    if not choices or not isinstance(choices[0], dict):
        raise ApiError("服务端响应中没有 choices")
    ch = choices[0]
    msg = ch.get("message") or {}
    result.content = _as_text(msg.get("content"))
    result.reasoning = _as_text(msg.get("reasoning_content") or msg.get("reasoning"))
    result.finish_reason = ch.get("finish_reason")
    _apply_openai_usage(result, data.get("usage"))
    if result.reasoning and on_reasoning:
        on_reasoning(result.reasoning)
    if result.content and on_text:
        on_text(result.content)
    return result


# ------------------------------ Anthropic ---------------------------------
def _anthropic_level_budget(level: str, max_tokens: int) -> int:
    base = {"minimal": 1024, "low": 2048, "medium": 8192,
            "high": 16384, "xhigh": 24576, "max": 32768}.get(str(level or "").lower(), 8192)
    cap = max(1024, int(max_tokens or 16000) - 1024)
    return max(1024, min(base, cap))


def _anthropic_send_adapt(url: str, headers: Dict[str, str], body: Dict[str, Any],
                          timeout: float, opener: urllib.request.OpenerDirector,
                          effort: Optional[str], warnings: List[str]):
    """发送 Anthropic /messages，遇到 thinking 参数不兼容（如旧模型不支持 adaptive、
    Opus 4.7 之外模型对 disabled 的限制、adaptive 与 temperature 冲突等）按 400 原文自动降级。"""
    cur = json.loads(json.dumps(body, ensure_ascii=False))
    tries = 0
    while True:
        payload = json.dumps(cur, ensure_ascii=False).encode("utf-8")
        try:
            return http_post(url, headers, payload, timeout, opener)
        except ApiError as e:
            if e.status not in (400, 422) or tries >= 5:
                raise
            low = (str(e.message) + " " + (e.raw or "")).lower()
            bad = ("not support" in low or "unsupported" in low
                   or "unrecognized" in low or "extra" in low or "not allowed" in low
                   or "not permitted" in low or "does not" in low or "invalid" in low)
            thinking = cur.get("thinking") if isinstance(cur.get("thinking"), dict) else {}
            ttype = thinking.get("type")
            changed = False
            # 1) adaptive + output_config：若服务端只报 output_config 不支持，先去掉 output_config 保留 adaptive
            if ttype == "adaptive" and "output_config" in cur and "output_config" in low and bad:
                cur.pop("output_config", None)
                warnings.append("服务端未接受 output_config.effort，已仅开启 adaptive thinking")
                changed = True
            # 2) 模型不支持 adaptive thinking（如 Sonnet 4.5 / Haiku 4.5 仅支持 enabled + budget_tokens）→ 回退手动预算
            elif ttype == "adaptive" and ("adaptive" in low or "budget_tokens" in low
                                         or "thinking" in low and "enabled" in low) and (
                    "not support" in low or "unsupported" in low or "only" in low
                    or "enabled" in low or "budget_tokens" in low):
                lv = str((cur.get("output_config") or {}).get("effort") or effort or "medium")
                mt = int(cur.get("max_tokens") or 16000)
                if mt < 16384:
                    mt = 16384
                    cur["max_tokens"] = mt
                budget = _anthropic_level_budget(lv, mt)
                cur["thinking"] = {"type": "enabled", "budget_tokens": budget}
                cur.pop("output_config", None)
                warnings.append("该模型不支持 adaptive thinking，已自动回退为 budget_tokens 扩展思考")
                changed = True
            # 3) budget_tokens 超出允许范围：调整到合法区间
            elif ttype == "enabled" and "budget_tokens" in low and ("max_tokens" in low or "1024" in low or "less" in low or "greater" in low):
                mt = max(2048, int(cur.get("max_tokens") or 16000))
                old_b = int(thinking.get("budget_tokens") or 4096)
                new_b = max(1024, min(old_b, mt - 1024))
                cur["max_tokens"] = mt
                if new_b != old_b:
                    cur["thinking"] = {"type": "enabled", "budget_tokens": new_b}
                    warnings.append(f"思考预算超出该模型限制，已自动调整为 budget_tokens={new_b}")
                    changed = True
            # 4) Mythos 等模型不支持 thinking=disabled：去掉 disabled 交服务端默认
            elif ttype == "disabled" and ("thinking" in low or "disabled" in low) and (
                    bad or "adaptive" in low or "only" in low):
                cur.pop("thinking", None)
                warnings.append("该模型不支持显式关闭思考（thinking=disabled），已交由服务端默认处理")
                changed = True
            # 5) 思考模式下拒绝 temperature / top_p
            elif (ttype in ("adaptive", "enabled")) and ("temperature" in low or "top_p" in low) and (
                    ("temperature" in cur) or ("top_p" in cur)):
                if "temperature" in cur:
                    cur.pop("temperature", None)
                if "top_p" in cur:
                    cur.pop("top_p", None)
                warnings.append("思考模式下服务端不接受自定义 temperature/top_p，已按默认采样发送")
                changed = True
            # 6) 非思考请求里的普通 temperature/top_p 参数不兼容兜底
            elif "temperature" in low and "temperature" in cur and bad:
                cur.pop("temperature", None)
                changed = True
            elif "top_p" in low and "top_p" in cur and bad:
                cur.pop("top_p", None)
                changed = True
            if not changed:
                raise
            tries += 1


def _anthropic_chat(p: Dict[str, Any], key: str, model: str, *,
                    system: str, messages: List[Dict[str, Any]], stream: bool,
                    temperature: Optional[float], top_p: Optional[float], max_tokens: Optional[int],
                    timeout: float, opener: urllib.request.OpenerDirector,
                    on_reasoning: Optional[Callable[[str], None]],
                    on_text: Optional[Callable[[str], None]],
                    reasoning_effort: Optional[str] = None) -> ChatResult:
    url = join_url(p.get("base_url", ""), "/messages")
    headers = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream" if stream else "application/json",
        "anthropic-version": "2023-06-01",
        "User-Agent": USER_AGENT,
    }
    if key:
        headers["x-api-key"] = key
    msgs = _merge_consecutive(messages)
    effort = parse_effort_input(reasoning_effort)
    thinking_on = bool(effort and effort != "none")
    body: Dict[str, Any] = {
        "model": model,
        "max_tokens": int(max_tokens) if max_tokens else (16000 if thinking_on else 4096),
        "messages": msgs,
        "stream": bool(stream),
    }
    if system and system.strip():
        body["system"] = system
    warnings: List[str] = []
    if effort == "none":
        body["thinking"] = {"type": "disabled"}
    elif effort:
        # Claude Opus 4.7 / 4.6、Sonnet 4.6 使用 adaptive thinking + output_config.effort；
        # display="summarized" 让思考摘要文本在响应中返回（Opus 4.7 默认 omitted 会返回空思考）。
        body["thinking"] = {"type": "adaptive", "display": "summarized"}
        body["output_config"] = {"effort": effort}
    # Anthropic 思考模式下要求默认采样（temperature=1）；非思考时 temperature 范围 0~1
    if thinking_on:
        if temperature is not None or top_p is not None:
            warnings.append("Claude 思考模式下不支持自定义 temperature/top_p，已按服务端默认发送")
    else:
        if temperature is not None:
            body["temperature"] = max(0.0, min(1.0, float(temperature)))
        elif top_p is not None:
            body["top_p"] = max(0.0, min(1.0, float(top_p)))

    resp = _anthropic_send_adapt(url, headers, body, timeout, opener, effort, warnings)
    result = ChatResult(model=model, warnings=warnings)

    if not stream:
        data = _read_json(resp)
        if isinstance(data, dict) and data.get("type") == "error":
            err = data.get("error") or {}
            raise ApiError("Anthropic 返回错误：" + str(err.get("message") if isinstance(err, dict) else err))
        err_msg = _stream_error_message(data)
        if err_msg:
            raise ApiError(f"服务端返回错误：{err_msg}")
        if not isinstance(data, dict):
            raise ApiError("服务端返回格式异常")
        for block in data.get("content") or []:
            if not isinstance(block, dict):
                continue
            btype = block.get("type")
            if btype == "text":
                result.content += str(block.get("text") or "")
            elif btype == "thinking":
                result.reasoning += str(block.get("thinking") or "")
        u = data.get("usage") or {}
        if isinstance(u, dict):
            if u.get("input_tokens") is not None:
                result.usage["prompt"] = u["input_tokens"]
            if u.get("output_tokens") is not None:
                result.usage["completion"] = u["output_tokens"]
        result.finish_reason = data.get("stop_reason")
        if result.reasoning and on_reasoning:
            on_reasoning(result.reasoning)
        if result.content and on_text:
            on_text(result.content)
        return result

    def handle(payload_str: str) -> None:
        try:
            obj = json.loads(payload_str)
        except json.JSONDecodeError:
            return
        if not isinstance(obj, dict):
            return
        t = obj.get("type")
        if t == "error":
            err = obj.get("error") or {}
            raise ApiError("Anthropic 返回错误：" + str(err.get("message") if isinstance(err, dict) else err))
        if t == "message_start":
            u = (obj.get("message") or {}).get("usage") or {}
            if isinstance(u, dict) and u.get("input_tokens") is not None:
                result.usage["prompt"] = u["input_tokens"]
        elif t == "content_block_delta":
            d = obj.get("delta") or {}
            if not isinstance(d, dict):
                return
            if d.get("type") == "text_delta":
                txt = str(d.get("text") or "")
                if txt:
                    result.content += txt
                    if on_text:
                        on_text(txt)
            elif d.get("type") == "thinking_delta":
                txt = str(d.get("thinking") or "")
                if txt:
                    result.reasoning += txt
                    if on_reasoning:
                        on_reasoning(txt)
        elif t == "message_delta":
            d = obj.get("delta") or {}
            if isinstance(d, dict) and d.get("stop_reason"):
                result.finish_reason = d.get("stop_reason")
            u = obj.get("usage") or {}
            if isinstance(u, dict) and u.get("output_tokens") is not None:
                result.usage["completion"] = u["output_tokens"]
    _consume_sse(resp, result, handle)
    return result


# -------------------------------- Gemini ----------------------------------
def _apply_gemini_obj(obj: Dict[str, Any], result: ChatResult,
                      on_reasoning: Optional[Callable[[str], None]],
                      on_text: Optional[Callable[[str], None]]) -> None:
    err_msg = _stream_error_message(obj)
    if err_msg:
        raise ApiError(f"Gemini 返回错误：{err_msg}")
    pf = obj.get("promptFeedback") or {}
    if isinstance(pf, dict) and pf.get("blockReason"):
        raise ApiError(f"Gemini 安全策略拦截了该请求（{pf.get('blockReason')}）")
    for cand in obj.get("candidates") or []:
        if not isinstance(cand, dict):
            continue
        content = cand.get("content") or {}
        if isinstance(content, dict):
            for part in content.get("parts") or []:
                if not isinstance(part, dict):
                    continue
                txt = str(part.get("text") or "")
                if not txt:
                    continue
                if part.get("thought"):
                    result.reasoning += txt
                    if on_reasoning:
                        on_reasoning(txt)
                else:
                    result.content += txt
                    if on_text:
                        on_text(txt)
        fr = cand.get("finishReason")
        if fr:
            result.finish_reason = fr
    um = obj.get("usageMetadata") or {}
    if isinstance(um, dict) and um:
        us = result.usage
        if um.get("promptTokenCount") is not None:
            us["prompt"] = um["promptTokenCount"]
        if um.get("candidatesTokenCount") is not None:
            us["completion"] = um["candidatesTokenCount"]
        if um.get("thoughtsTokenCount") is not None:
            us["reasoning"] = um["thoughtsTokenCount"]
        if um.get("totalTokenCount") is not None:
            us["total"] = um["totalTokenCount"]


def _gemini_budget_for_level(level: str, max_out: Optional[int]) -> int:
    base = {"minimal": 512, "low": 2048, "medium": 8192,
            "high": 24576, "xhigh": 24576, "max": 24576}.get(str(level or "").lower(), 8192)
    if max_out:
        return max(64, min(base, int(max_out) // 2))
    return base


def _gemini_send_adapt(url: str, headers: Dict[str, str], body: Dict[str, Any],
                       timeout: float, opener: urllib.request.OpenerDirector,
                       effort: Optional[str], warnings: List[str]):
    """发送 Gemini generateContent：优先按官方 Gemini 3+ 规则发送 thinkingLevel，
    若模型仅支持旧 thinkingBudget 或不支持思考参数，根据服务端 400 原文自动降级。"""
    import copy
    cur = copy.deepcopy(body)
    tries = 0
    used_budget_fallback = False
    used_minimal_fallback = False
    while True:
        payload = json.dumps(cur, ensure_ascii=False).encode("utf-8")
        try:
            return http_post(url, headers, payload, timeout, opener)
        except ApiError as e:
            if e.status not in (400, 422) or tries >= 4:
                raise
            low = (str(e.message) + " " + (e.raw or "")).lower()
            gen = cur.get("generationConfig") if isinstance(cur.get("generationConfig"), dict) else {}
            tc = gen.get("thinkingConfig") if isinstance(gen.get("thinkingConfig"), dict) else None
            if tc is None:
                # 模型不支持 thinkingConfig 本身（非思考模型收到 thinkingConfig）
                if "thinking" in low or "thought" in low:
                    cur["generationConfig"].pop("thinkingConfig", None)
                    if not cur["generationConfig"]:
                        cur.pop("generationConfig", None)
                    warnings.append("该模型不支持 thinkingConfig 思考参数，已交由服务端默认处理")
                    tries += 1
                    continue
                raise
            if not any(k in low for k in ("thinking", "thinkinglevel", "thinking_level", "thinkingbudget", "thinking_budget")):
                raise
            if effort == "none":
                if tc.get("thinkingBudget") == 0 and not used_minimal_fallback:
                    gen["thinkingConfig"] = {"thinkingLevel": "MINIMAL", "includeThoughts": False}
                    used_minimal_fallback = True
                    warnings.append("该模型不支持 thinkingBudget=0 关闭思考，已尝试最低思考档位 MINIMAL")
                else:
                    cur["generationConfig"].pop("thinkingConfig", None)
                    warnings.append("该模型不支持通过参数关闭思考，已交由服务端默认处理")
                tries += 1
                continue
            # 具体档位：thinkingLevel → thinkingBudget 回退 → 移除 thinkingConfig 兜底
            if "thinkingLevel" in tc and not used_budget_fallback and (
                    "thinkinglevel" in low or "thinking_level" in low or "thinkingconfig" in low or "invalid" in low):
                budget = _gemini_budget_for_level(effort or "medium", gen.get("maxOutputTokens"))
                gen["thinkingConfig"] = {"thinkingBudget": budget, "includeThoughts": True}
                used_budget_fallback = True
                warnings.append("该模型不支持 thinkingLevel，已自动改用 thinkingBudget 参数")
                tries += 1
                continue
            cur["generationConfig"].pop("thinkingConfig", None)
            if not cur["generationConfig"]:
                cur.pop("generationConfig", None)
            warnings.append("服务端拒绝了思考配置，已交由服务端默认思考行为处理")
            tries += 1


def _gemini_chat(p: Dict[str, Any], key: str, model: str, *,
                 system: str, messages: List[Dict[str, Any]], stream: bool,
                 temperature: Optional[float], top_p: Optional[float], max_tokens: Optional[int],
                 timeout: float, opener: urllib.request.OpenerDirector,
                 on_reasoning: Optional[Callable[[str], None]],
                 on_text: Optional[Callable[[str], None]],
                 reasoning_effort: Optional[str] = None) -> ChatResult:
    base = (p.get("base_url") or "").rstrip("/")
    action = "streamGenerateContent?alt=sse" if stream else "generateContent"
    url = f"{base}/models/{urllib.parse.quote(model, safe='')}:{action}"
    headers = {
        "Content-Type": "application/json",
        "User-Agent": USER_AGENT,
    }
    if key:
        headers["x-goog-api-key"] = key
    contents: List[Dict[str, Any]] = []
    for m in _merge_consecutive(messages):
        contents.append({
            "role": "model" if m["role"] == "assistant" else "user",
            "parts": [{"text": m["content"]}],
        })
    body: Dict[str, Any] = {"contents": contents}
    if system and system.strip():
        body["systemInstruction"] = {"parts": [{"text": system}]}
    gen: Dict[str, Any] = {}
    if temperature is not None:
        gen["temperature"] = float(temperature)
    if top_p is not None:
        gen["topP"] = float(top_p)
    if max_tokens:
        gen["maxOutputTokens"] = int(max_tokens)
    effort = parse_effort_input(reasoning_effort)
    if effort == "none":
        gen["thinkingConfig"] = {"thinkingBudget": 0, "includeThoughts": False}
    elif effort:
        # Gemini ThinkingLevel 枚举官方 JSON 值：MINIMAL / LOW / MEDIUM / HIGH
        gen["thinkingConfig"] = {"thinkingLevel": str(effort).upper(), "includeThoughts": True}
    if gen:
        body["generationConfig"] = gen

    warnings: List[str] = []
    resp = _gemini_send_adapt(url, headers, body, timeout, opener, effort, warnings)
    result = ChatResult(model=model, warnings=warnings)

    if not stream:
        data = _read_json(resp)
        if not isinstance(data, dict):
            raise ApiError("Gemini 返回格式异常")
        _apply_gemini_obj(data, result, on_reasoning, on_text)
        return result

    def handle(payload_str: str) -> None:
        try:
            obj = json.loads(payload_str)
        except json.JSONDecodeError:
            return
        if not isinstance(obj, dict):
            return
        _apply_gemini_obj(obj, result, on_reasoning, on_text)
    _consume_sse(resp, result, handle)
    return result


# ---------------------------------------------------------------------------
# 统一调用入口
# ---------------------------------------------------------------------------
def call_model(provider_name: str, p: Dict[str, Any], key: str, model: str, *,
               system: str, messages: List[Dict[str, Any]], stream: bool = True,
               temperature: Optional[float] = None, top_p: Optional[float] = None,
               max_tokens: Optional[int] = None, timeout: float = 300,
               reasoning_effort: Optional[str] = None,
               opener: Optional[urllib.request.OpenerDirector] = None,
               on_reasoning: Optional[Callable[[str], None]] = None,
               on_text: Optional[Callable[[str], None]] = None) -> ChatResult:
    if opener is None:
        opener = make_opener()
    if not model or not str(model).strip():
        raise ApiError("未设置模型：请用 /model <模型名> 指定模型")
    if not (p.get("base_url") or "").strip():
        raise ApiError("该服务商未配置 base_url")
    if not key and p.get("requires_key", True):
        env = p.get("env_key") or ""
        hint = "用 /apikey <key> 设置"
        if env:
            hint += f"，或设置环境变量 {env}"
        raise ApiError(f"当前服务商（{provider_name}）未设置 API Key：{hint}")
    protocol = (p.get("protocol") or "openai").strip().lower()
    effort = parse_effort_input(reasoning_effort)
    common = dict(
        system=system or "", messages=messages, stream=bool(stream),
        temperature=temperature, top_p=top_p, max_tokens=max_tokens,
        timeout=float(timeout or 300), opener=opener,
        on_reasoning=on_reasoning, on_text=on_text,
    )
    if protocol == "anthropic":
        result = _anthropic_chat(p, key, str(model).strip(), **common, reasoning_effort=effort)
    elif protocol == "gemini":
        result = _gemini_chat(p, key, str(model).strip(), **common, reasoning_effort=effort)
    else:
        result = _openai_chat(provider_name, p, key, str(model).strip(), **common,
                              reasoning_effort=effort)
    _finalize_usage(result.usage)
    return result


# ---------------------------------------------------------------------------
# 终端显示
# ---------------------------------------------------------------------------
def _enable_windows_vt() -> bool:
    """在 Windows 控制台开启 ANSI 转义支持；返回是否可用。"""
    if os.name != "nt":
        return True
    try:
        import ctypes
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.GetStdHandle(-11)
        mode = ctypes.c_uint32()
        if kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            return bool(kernel32.SetConsoleMode(handle, mode.value | 0x0004))
        return False
    except Exception:
        return False


def _setup_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except Exception:
            pass


class Palette:
    def __init__(self, enabled: bool = True):
        self.enabled = enabled

    def _wrap(self, code: str, s: str) -> str:
        s = str(s)
        if not self.enabled:
            return s
        return f"\x1b[{code}m{s}\x1b[0m"

    def bold(self, s: str) -> str:
        return self._wrap("1", s)

    def dim(self, s: str) -> str:
        return self._wrap("2", s)

    def cyan_bold(self, s: str) -> str:
        return self._wrap("1;36", s)

    def green_bold(self, s: str) -> str:
        return self._wrap("1;32", s)

    def yellow(self, s: str) -> str:
        return self._wrap("33", s)

    def red(self, s: str) -> str:
        return self._wrap("31", s)


class StreamPrinter:
    """负责把流式回调打印成终端文本（交互式带前缀，管道模式输出纯文本）。"""

    def __init__(self, tty: bool, pal: Palette, show_reasoning: bool):
        self.tty = tty
        self.pal = pal
        self.show_r = show_reasoning
        self.saw_r = False
        self.saw_t = False
        self.last_char = "\n"

    def _w(self, s: str) -> None:
        if not s:
            return
        sys.stdout.write(s)
        sys.stdout.flush()
        self.last_char = s[-1]

    def reasoning(self, chunk: str) -> None:
        if not chunk or not self.show_r:
            return
        if not self.saw_r:
            self.saw_r = True
            if self.tty:
                self._w(self.pal.dim("思考 › "))
            else:
                self._w("[思考] ")
        self._w(self.pal.dim(chunk) if self.tty else chunk)

    def text(self, chunk: str) -> None:
        if not chunk:
            return
        if not self.saw_t:
            self.saw_t = True
            if self.tty:
                if self.last_char != "\n":
                    self._w("\n")
                self._w(self.pal.green_bold("AI › "))
            elif self.saw_r and self.last_char != "\n":
                self._w("\n")
        self._w(chunk)

    def end(self, interrupted: bool = False) -> None:
        if (self.saw_t or (self.saw_r and self.show_r)) and self.last_char != "\n":
            self._w("\n")
        if interrupted:
            note = "（已中断生成）"
            self._w((self.pal.dim(note) if self.tty else note) + "\n")


def format_meta(model: str, elapsed: float, usage: Optional[Dict[str, Any]],
                finish_reason: Optional[str] = None, interrupted: bool = False) -> str:
    parts: List[str] = [str(model), f"{elapsed:.2f}s"]
    u = usage or {}
    if u.get("prompt") is not None or u.get("completion") is not None:
        pr = u.get("prompt")
        co = u.get("completion")
        parts.append(f"输入 {pr if pr is not None else '?'} → 输出 {co if co is not None else '?'} tokens")
        if u.get("reasoning"):
            parts.append(f"思考 {u['reasoning']}")
        if u.get("cache_hit"):
            parts.append(f"缓存命中 {u['cache_hit']}")
    else:
        parts.append("未返回 token 用量")
    if finish_reason in ("length", "MAX_TOKENS"):
        parts.append("已达输出上限")
    elif finish_reason and finish_reason not in ("stop", "end_turn", "STOP", None):
        parts.append(f"结束原因 {finish_reason}")
    if interrupted:
        parts.append("已中断")
    return "[" + " · ".join(parts) + "]"


# ---------------------------------------------------------------------------
# 会话文件
# ---------------------------------------------------------------------------
def sanitize_session_name(name: str) -> str:
    name = (name or "").strip()
    if name.lower().endswith(".json"):
        name = name[:-5]
    name = re.sub(r'[\\/:*?"<>|\x00-\x1f]', "_", name)
    name = name.strip(" .")
    return name[:60] or "session"


def compact_session_messages(messages: Any) -> List[Dict[str, Any]]:
    """会话文件只保存聊天正文（role / content / ts），不保存用量、系统提示词等附加状态。"""
    out: List[Dict[str, Any]] = []
    if not isinstance(messages, list):
        return out
    for m in messages:
        if not isinstance(m, dict):
            continue
        role = m.get("role")
        content = m.get("content")
        if role not in ("user", "assistant") or not isinstance(content, str):
            continue
        item: Dict[str, Any] = {"role": role, "content": content}
        if m.get("ts"):
            item["ts"] = m["ts"]
        out.append(item)
    return out


def derive_title(text: Any, limit: int = 24) -> str:
    """从第一条用户消息生成对话标题。"""
    s = " ".join(str(text or "").strip().split())
    if not s:
        return "新对话"
    return s[:limit] + ("…" if len(s) > limit else "")


# ---------------------------------------------------------------------------
# 自定义技能：全部由用户创建，没有任何内置技能；绝不自动加载或自动触发。
# 技能 = 名称 + 一段指令文本，保存在 skills/<id>.json，只有用户手动选用后才拼进 system 提示词。
# ---------------------------------------------------------------------------
def skills_dir() -> Path:
    d = home_dir() / "skills"
    d.mkdir(parents=True, exist_ok=True)
    return d


def list_skills() -> List[Dict[str, Any]]:
    """读取全部用户自定义技能，按名称排序（没有任何内置项）。"""
    d = skills_dir()
    items: List[Dict[str, Any]] = []
    for f in d.glob("*.json"):
        try:
            with open(f, "r", encoding="utf-8") as fh:
                data = json.load(fh)
        except Exception:
            continue
        if not isinstance(data, dict):
            continue
        name = str(data.get("name") or f.stem).strip() or f.stem
        instruction = str(data.get("instruction") or data.get("prompt") or "").strip()
        if not instruction:
            continue
        items.append({
            "sid": f.stem,
            "name": name,
            "instruction": instruction,
            "created": str(data.get("created") or ""),
            "updated": str(data.get("updated") or ""),
            "path": str(f),
        })
    items.sort(key=lambda it: (it["name"].casefold(), it["sid"]))
    return items


def find_skill(key: str) -> Optional[Dict[str, Any]]:
    """按名称、文件 id 或序号（1 起）查找用户自定义技能。"""
    s = str(key or "").strip()
    if not s:
        return None
    items = list_skills()
    if s.isdigit():
        idx = int(s)
        return items[idx - 1] if 1 <= idx <= len(items) else None
    low = s.casefold()
    slug = sanitize_session_name(s).casefold()
    for it in items:
        if it["name"].casefold() == low or it["sid"].casefold() == low or it["sid"].casefold() == slug:
            return it
    return None


def save_skill(name: str, instruction: str, sid: Optional[str] = None,
               created: Optional[str] = None) -> Dict[str, Any]:
    """新建或修改技能。只写技能文件；调用方不会自动启用它。"""
    name = " ".join(str(name or "").strip().split())
    instruction = str(instruction or "").strip()
    if not name:
        raise ValueError("技能名称不能为空")
    if len(name) > 60:
        raise ValueError("技能名称不能超过 60 个字符")
    if not instruction:
        raise ValueError("技能指令不能为空")
    d = skills_dir()
    if sid is None:
        base = sanitize_session_name(name)
        sid = base
        n = 2
        while (d / f"{sid}.json").exists():
            sid = base[:55] + f"-{n}"
            n += 1
    else:
        sid = sanitize_session_name(sid)
    path = d / f"{sid}.json"
    now = now_iso()
    data = {
        "version": 1,
        "id": sid,
        "name": name,
        "instruction": instruction,
        "created": created or now,
        "updated": now,
    }
    tmp = path.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")
    os.replace(tmp, path)
    data["sid"] = sid
    data["path"] = str(path)
    return data


def delete_skill(sid: str) -> bool:
    slug = sanitize_session_name(sid)
    path = skills_dir() / f"{slug}.json"
    try:
        path.unlink()
        return True
    except OSError:
        return False


def compose_skill_system(base_system: str, skill: Optional[Dict[str, Any]]) -> str:
    """把用户手动启用的技能指令附在系统提示词后面；未启用则原样返回。"""
    base = str(base_system or "").strip()
    if not skill:
        return base
    name = str(skill.get("name") or skill.get("sid") or "").strip()
    instruction = str(skill.get("instruction") or "").strip()
    block = f"【手动启用的自定义技能：{name}】"
    if instruction:
        block += "\n" + instruction
    return (base + "\n\n" + block).strip() if base else block


def session_payload(name: str, messages: Any, created: Optional[str] = None,
                    sid: Optional[str] = None) -> Dict[str, Any]:
    """会话文件只含对话正文与基础元数据；不含用量、系统提示词、服务商/模型、思考过程。"""
    sid = sanitize_session_name(sid or name)
    return {
        "version": 2,
        "id": sid,
        "name": name or sid,
        "created": created or now_iso(),
        "updated": now_iso(),
        "messages": compact_session_messages(messages),
    }


# ---------------------------------------------------------------------------
# 聊天存储独立功能（/store）：
#   * 一个“聊天文件”（.json）里可以装多段对话（conversations 列表）
#   * 可同时配置多个聊天文件 / 多个存放位置，分布在不同目录或磁盘
#   * 新对话写入“当前写入文件”（active）；已有对话写回它自己所在的聊天文件
#   * 默认聊天文件固定为与 aichat.py 同目录的 chats.json（启动即创建；可用 AICHAT_CHAT_FILE 显式覆盖，
#     不受 AICHAT_HOME 影响），所有默认聊天记录集中保存在这一个文件里
#   * 位置列表保存在独立的 storage.json（只记录位置索引，不含聊天内容）
#   * 旧版 sessions/*.json 默认不混入列表（避免误以为聊天保存在该目录）；可用 /store legacy on 查看，
#     或用 /store merge 合并进聊天文件（merge 总会包含旧目录，不受显示开关影响）
# ---------------------------------------------------------------------------
CHAT_FILE_VERSION = 3
CHAT_FILE_KIND = "aichat-chat-file"


def app_base_dir() -> Path:
    return Path(__file__).resolve().parent


def default_chat_file() -> Path:
    env = os.environ.get("AICHAT_CHAT_FILE", "").strip()
    if env:
        p = Path(os.path.expandvars(env)).expanduser()
        if not p.is_absolute():
            p = app_base_dir() / p
        return Path(os.path.normpath(str(p)))
    return app_base_dir() / "chats.json"


def storage_config_path() -> Path:
    return home_dir() / "storage.json"


def same_fs_path(a: Any, b: Any) -> bool:
    return os.path.normcase(os.path.normpath(str(a))) == os.path.normcase(os.path.normpath(str(b)))


def resolve_chat_file_path(raw: Any) -> Path:
    """把用户输入解析成聊天文件路径：.json 结尾 → 该文件；其它 → 目录下的 chats.json。
    相对路径相对 aichat.py 所在目录解析（与默认位置一致）。"""
    s = os.path.expandvars(str(raw or "").strip().strip('"').strip("'").strip())
    p = Path(s).expanduser()
    if p.suffix.lower() != ".json":
        p = p / "chats.json"
    if not p.is_absolute():
        p = app_base_dir() / p
    return Path(os.path.normpath(str(p)))


def split_store_paths(text: str) -> List[str]:
    return [x.strip() for x in re.split(r"[;；]", text or "") if x.strip()]


def default_storage_config() -> Dict[str, Any]:
    d = str(default_chat_file())
    return {"version": 1, "files": [d], "active": d, "include_legacy": False}


def load_storage_config() -> Dict[str, Any]:
    scfg = default_storage_config()
    path = storage_config_path()
    if path.exists():
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception:
            data = None
        if isinstance(data, dict):
            files: List[str] = []
            for x in data.get("files") or []:
                if isinstance(x, str) and x.strip():
                    p = resolve_chat_file_path(x)
                    if not any(same_fs_path(p, y) for y in files):
                        files.append(str(p))
            if files:
                scfg["files"] = files
            act = data.get("active")
            matched = None
            if isinstance(act, str) and act.strip():
                ap = str(resolve_chat_file_path(act))
                for x in scfg["files"]:
                    if same_fs_path(x, ap):
                        matched = x
                        break
            scfg["active"] = matched or scfg["files"][0]
            scfg["include_legacy"] = bool(data.get("include_legacy", False))
            lg = _normalize_lang(data.get("lang"))
            if lg:
                scfg["lang"] = lg
    return scfg


def save_storage_config(scfg: Dict[str, Any]) -> None:
    path = storage_config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(scfg, f, ensure_ascii=False, indent=2)
        f.write("\n")
    os.replace(tmp, path)


def active_chat_file() -> Path:
    return Path(load_storage_config()["active"])


def storage_chat_files() -> List[Path]:
    return [Path(x) for x in load_storage_config()["files"]]


def _prepare_storage_files(raw_paths: List[str]) -> Tuple[List[Path], List[str]]:
    ok: List[Path] = []
    errs: List[str] = []
    for raw in raw_paths:
        p = resolve_chat_file_path(raw)
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            errs.append(f"{p}（目录不可写：{e}）")
            continue
        if not any(same_fs_path(p, q) for q in ok):
            ok.append(p)
    return ok, errs


def storage_add_paths(text: str) -> Tuple[bool, str]:
    raws = split_store_paths(text)
    if not raws:
        return False, "用法：/store add <路径[;路径2]>（.json 结尾 = 聊天文件；其它 = 目录，使用其中 chats.json）"
    paths, errs = _prepare_storage_files(raws)
    scfg = load_storage_config()
    files = [Path(x) for x in scfg["files"]]
    added: List[str] = []
    for p in paths:
        if not any(same_fs_path(p, q) for q in files):
            files.append(p)
            added.append(str(p))
    scfg["files"] = [str(p) for p in files]
    save_storage_config(scfg)
    lines: List[str] = []
    if added:
        lines.append(f"已添加 {len(added)} 个聊天文件位置：")
        lines.extend("  + " + p for p in added)
    skipped = len(paths) - len(added)
    if skipped > 0:
        lines.append(f"{skipped} 个位置已在列表中，跳过重复添加。")
    if errs:
        lines.append("以下位置不可用：" + "；".join(errs))
    if not lines:
        return False, "未添加任何位置。"
    lines.append("提示：用 /store use <序号|路径> 切换新对话写入哪个聊天文件。")
    return len(errs) == 0 and bool(paths), "\n".join(lines)


def storage_use_target(target: str) -> Tuple[bool, str]:
    target = (target or "").strip()
    if not target:
        return False, "用法：/store use <序号|路径>（切换新对话写入的聊天文件）"
    scfg = load_storage_config()
    files = [Path(x) for x in scfg["files"]]
    if target.isdigit() and 1 <= int(target) <= len(files):
        p = files[int(target) - 1]
    else:
        prepared, errs = _prepare_storage_files([target])
        if errs or not prepared:
            return False, "位置不可用：" + ("；".join(errs) or target)
        p = prepared[0]
        for q in files:
            if same_fs_path(p, q):
                p = q
                break
        else:
            files.append(p)
            scfg["files"] = [str(q) for q in files]
    scfg["active"] = str(p)
    save_storage_config(scfg)
    try:
        ensure_chat_file(p)
    except (OSError, ValueError) as e:
        return False, f"已切换当前写入，但创建聊天文件失败：{e}"
    return True, (f"当前写入聊天文件：{p}\n"
                  "（之后新建的对话写入这里；已存在的对话仍保存在它原来的聊天文件里）")


def storage_set_targets(text: str) -> Tuple[bool, str]:
    raws = split_store_paths(text)
    if not raws:
        return False, "用法：/store set <路径1;路径2;...>（替换位置列表；用 ; 分隔多个位置）"
    paths, errs = _prepare_storage_files(raws)
    if not paths:
        return False, "未设置任何有效位置。" + ("；".join(errs) if errs else "")
    scfg = load_storage_config()
    old_active = scfg.get("active") or ""
    scfg["files"] = [str(p) for p in paths]
    keep = None
    for p in paths:
        if same_fs_path(p, old_active):
            keep = str(p)
            break
    scfg["active"] = keep or str(paths[0])
    save_storage_config(scfg)
    lines = [f"已更新聊天文件列表（共 {len(paths)} 个位置，磁盘原文件未动）："]
    lines += [f"  [{i}] {p}" + ("（当前写入）" if same_fs_path(p, scfg["active"]) else "")
              for i, p in enumerate(paths, 1)]
    if errs:
        lines.append("部分位置不可用：" + "；".join(errs))
    return len(errs) == 0, "\n".join(lines)


def storage_remove_target(target: str) -> Tuple[bool, str]:
    target = (target or "").strip()
    if not target:
        return False, "用法：/store rm <序号|路径>（只从列表移除，绝不删除磁盘上的文件）"
    scfg = load_storage_config()
    files = [Path(x) for x in scfg["files"]]
    if len(files) <= 1:
        return False, "至少保留一个聊天文件位置；想恢复默认请用 /store default（不会删除任何文件）。"
    victim: Optional[Path] = None
    if target.isdigit() and 1 <= int(target) <= len(files):
        victim = files[int(target) - 1]
    else:
        for q in files:
            if same_fs_path(q, resolve_chat_file_path(target)):
                victim = q
                break
    if victim is None:
        return False, f"列表中找不到该位置：{target}（用 /store 查看序号）"
    files = [q for q in files if not same_fs_path(q, victim)]
    scfg["files"] = [str(q) for q in files]
    if same_fs_path(scfg.get("active") or "", victim):
        scfg["active"] = scfg["files"][0]
    save_storage_config(scfg)
    msg = f"已从列表移除（文件仍保留在磁盘上）：{victim}"
    if same_fs_path(scfg["active"], files[0]):
        msg += f"\n当前写入聊天文件：{scfg['active']}"
    return True, msg


def storage_reset_default() -> Tuple[bool, str]:
    d = default_chat_file()
    _, errs = _prepare_storage_files([str(d)])
    if errs:
        return False, "默认位置目录不可写：" + "；".join(errs)
    scfg = load_storage_config()
    scfg["files"] = [str(d)]
    scfg["active"] = str(d)
    save_storage_config(scfg)
    try:
        ensure_chat_file(d)
    except (OSError, ValueError) as e:
        return False, f"默认聊天文件创建失败：{e}"
    return True, f"已恢复默认聊天文件：{d}\n（与 aichat.py 同目录，已就绪；原各位置的文件仍保留在磁盘上，未删除）"


def storage_set_legacy(value: Optional[bool]) -> str:
    scfg = load_storage_config()
    cur = bool(scfg.get("include_legacy", False))
    nxt = (not cur) if value is None else value
    scfg["include_legacy"] = nxt
    save_storage_config(scfg)
    return (f"旧版会话目录兼容显示：{'开' if nxt else '关'}（{home_dir() / 'sessions'}）\n"
            "旧文件不会被删除；用 /store merge 可把旧对话合并进聊天文件。")


def _normalize_conv_entry(raw: Dict[str, Any], fallback_id: str) -> Dict[str, Any]:
    name = str(raw.get("name") or raw.get("title") or "").strip()
    sid = sanitize_session_name(str(raw.get("id") or "") or name or fallback_id)
    if not name:
        name = sid
    created = str(raw.get("created") or "") or now_iso()
    updated = str(raw.get("updated") or "") or created
    return {
        "id": sid,
        "name": name,
        "created": created,
        "updated": updated,
        "messages": compact_session_messages(raw.get("messages")),
    }


def read_chat_file(path: Path) -> List[Dict[str, Any]]:
    """读取一个聊天文件中的多段对话；文件不存在返回 []。
    兼容旧版单对话 JSON（顶层 messages）；JSON 损坏时抛 ValueError，绝不覆盖原文件。"""
    path = Path(path)
    if not path.exists():
        return []
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except json.JSONDecodeError as e:
        raise ValueError(f"聊天文件 JSON 无法解析（未改动原文件）：{e}") from e
    if isinstance(data, dict) and isinstance(data.get("conversations"), list):
        out: List[Dict[str, Any]] = []
        used: set = set()
        for item in data["conversations"]:
            if not isinstance(item, dict):
                continue
            ent = _normalize_conv_entry(item, path.stem)
            base = ent["id"]
            n = 2
            while ent["id"] in used:
                ent["id"] = f"{base[:55]}-{n}"
                n += 1
            used.add(ent["id"])
            out.append(ent)
        return out
    if isinstance(data, dict) and isinstance(data.get("messages"), list):
        return [_normalize_conv_entry(data, path.stem)]
    raise ValueError(f"不是有效的聊天文件（缺少 conversations 列表）：{path}")


def write_chat_file(path: Path, convs: List[Dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cleaned = [_normalize_conv_entry(c, str(c.get("id") or "session")) for c in convs]
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({"version": CHAT_FILE_VERSION, "kind": CHAT_FILE_KIND, "conversations": cleaned},
                  f, ensure_ascii=False, indent=2)
        f.write("\n")
    os.replace(tmp, path)


def read_session_conversation(it: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """按列表项（含 path / sid / in_container）精确读出一段对话。"""
    path = Path(it["path"])
    sid = str(it["sid"])
    if it.get("in_container", True):
        for c in read_chat_file(path):
            if c["id"] == sid:
                return c
        return None
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict) or not isinstance(data.get("messages"), list):
        return None
    ent = _normalize_conv_entry(data, sid)
    ent["id"] = sid
    return ent


def _chat_file_short_label(p: Path) -> str:
    p = Path(p)
    return f"{p.parent.name}\\{p.name}" if p.parent.name else p.name


def ensure_chat_file(path: Path) -> Path:
    """确保专用聊天文件已存在：不存在则立即创建空的多对话容器；已存在则绝不覆盖或改动。"""
    p = Path(path)
    if not p.exists():
        write_chat_file(p, [])
    return p


def ensure_active_chat_file() -> Path:
    """启动交互会话时调用：确保当前写入聊天文件已创建（默认即 aichat.py 同目录的 chats.json）。"""
    p = active_chat_file()
    try:
        ensure_chat_file(p)
    except (OSError, ValueError):
        # 不在启动阶段打断用户；真正保存对话时 _persist_session / cmd_save 会给出明确错误提示
        pass
    return p


def store_session_data(payload: Dict[str, Any], path: Path, in_container: bool = True) -> None:
    """把一段对话写回聊天文件（in_container=True：写入多对话容器，替换同 id 项；
    in_container=False：写入旧版独立会话文件，保持原单文件格式）。"""
    path = Path(path)
    if in_container:
        convs = read_chat_file(path)  # 损坏时抛异常，绝不覆盖坏文件
        sid = str(payload["id"])
        convs = [c for c in convs if c.get("id") != sid]
        convs.append({
            "id": sid,
            "name": str(payload.get("name") or sid),
            "created": str(payload.get("created") or now_iso()),
            "updated": now_iso(),
            "messages": compact_session_messages(payload.get("messages")),
        })
        write_chat_file(path, convs)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    data = session_payload(str(payload.get("name") or payload.get("id") or "session"),
                           payload.get("messages"), payload.get("created"), sid=payload.get("id"))
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")
    os.replace(tmp, path)


def delete_stored_conversation(path: Path, sid: str, in_container: bool = True) -> None:
    path = Path(path)
    if in_container:
        try:
            convs = read_chat_file(path)
        except ValueError:
            return
        new_convs = [c for c in convs if c.get("id") != sid]
        if len(new_convs) != len(convs):
            write_chat_file(path, new_convs)  # 聊天文件保留（哪怕暂时空了），只移除这一段对话
        return
    try:
        if path.exists():
            path.unlink()
    except OSError:
        pass


def unique_session_id(base_text: str) -> str:
    used = {it["sid"] for it in list_sessions()}
    base = sanitize_session_name(base_text)
    sid = base
    n = 2
    while sid in used:
        sid = f"{base[:55]}-{n}"
        n += 1
    return sid


def list_sessions(force_include_legacy: bool = False) -> List[Dict[str, Any]]:
    """汇总所有已配置聊天文件中的多段对话（默认不含旧版 sessions 目录；force_include_legacy=True 时强制并入）。"""
    scfg = load_storage_config()
    files = [Path(x) for x in scfg["files"]]
    items: List[Dict[str, Any]] = []
    seen_files: List[Path] = []
    seen_sigs: set = set()

    def _sig(name: str, msgs: Any) -> tuple:
        mm = tuple((m.get("role"), m.get("content")) for m in (msgs or []) if isinstance(m, dict))
        return (name, mm) if mm else ("__empty__", id(msgs))

    def add_container(path: Path, convs: List[Dict[str, Any]], mtime: float, legacy: bool) -> None:
        for c in convs:
            sig = _sig(c["name"], c.get("messages"))
            if sig in seen_sigs:
                continue  # 完全相同的对话（如 merge 后旧目录仍开着兼容显示）不重复列出；磁盘文件不动
            seen_sigs.add(sig)
            items.append({
                "sid": c["id"],
                "uid": f"{path}::{c['id']}",
                "name": c["name"],
                "path": path,
                "in_container": True,
                "legacy": legacy,
                "mtime": mtime,
                "updated": str(c.get("updated") or ""),
                "created": str(c.get("created") or ""),
                "turns": len(c.get("messages") or []),
            })

    for f in files:
        seen_files.append(f)
        try:
            convs = read_chat_file(f)
            mtime = f.stat().st_mtime if f.exists() else 0.0
        except (OSError, ValueError):
            continue
        add_container(f, convs, mtime, False)

    if force_include_legacy or scfg.get("include_legacy", False):
        d = home_dir() / "sessions"
        if d.is_dir():
            for f in sorted(d.glob("*.json")):
                if any(same_fs_path(f, q) for q in seen_files):
                    continue
                try:
                    mtime = f.stat().st_mtime
                    with open(f, "r", encoding="utf-8") as fh:
                        data = json.load(fh)
                except Exception:
                    items.append({"sid": f.stem, "uid": f"{f}::{f.stem}", "name": f.stem, "path": f,
                                  "in_container": False, "legacy": True, "mtime": 0.0,
                                  "updated": "", "created": "", "turns": -1})
                    continue
                if isinstance(data, dict) and isinstance(data.get("conversations"), list):
                    try:
                        add_container(f, read_chat_file(f), mtime, True)
                    except ValueError:
                        pass
                    continue
                if not isinstance(data, dict):
                    continue
                msgs = data.get("messages")
                upd = str(data.get("updated") or datetime.fromtimestamp(mtime).strftime("%Y-%m-%d %H:%M:%S"))
                nm = str(data.get("name") or data.get("title") or f.stem).strip() or f.stem
                sig = _sig(nm, msgs)
                if sig in seen_sigs:
                    continue
                seen_sigs.add(sig)
                items.append({
                    "sid": f.stem,
                    "uid": f"{f}::{f.stem}",
                    "name": str(nm).strip() or f.stem,
                    "path": f,
                    "in_container": False,
                    "legacy": True,
                    "mtime": mtime,
                    "updated": upd,
                    "created": str(data.get("created") or ""),
                    "turns": len(msgs) if isinstance(msgs, list) else -1,
                })
    items.sort(key=lambda it: (it.get("updated") or "", it.get("mtime") or 0.0), reverse=True)
    return items


def find_session_item(key: str, items: Optional[List[Dict[str, Any]]] = None) -> Optional[Dict[str, Any]]:
    items = list_sessions() if items is None else items
    s = (key or "").strip()
    if not s:
        return None
    if s.isdigit():
        idx = int(s)
        if 1 <= idx <= len(items):
            return items[idx - 1]
        return None
    want = s.lower()
    want_slug = sanitize_session_name(s).lower()
    for it in items:
        if (it["name"].lower() == want or it["sid"].lower() == want
                or it["sid"].lower() == want_slug):
            return it
    return None


def storage_summary_lines() -> List[str]:
    scfg = load_storage_config()
    act = Path(scfg["active"])
    dpath = default_chat_file()
    is_py_dir = same_fs_path(dpath, app_base_dir() / "chats.json")
    if ui_lang() == "en":
        where = ("same folder as aichat.py" + ("; AICHAT_CHAT_FILE set" if os.environ.get("AICHAT_CHAT_FILE", "").strip() else "")
                 if is_py_dir else "AICHAT_CHAT_FILE set")
        lines = [
            f"Default chat file: {dpath} ({where}; auto-created on startup)",
            f"Active write file: {act}",
            f"Location index file: {storage_config_path()} (paths & lang only, never chat content; separate from config.json)",
            "",
            "Chat files (new chats go to the active write file; each file holds multiple conversations):",
        ]
        for i, x in enumerate(scfg["files"], 1):
            p = Path(x)
            tag = " · active write" if same_fs_path(p, act) else ""
            if same_fs_path(p, dpath):
                tag += " · default"
            try:
                convs = read_chat_file(p)
                st = f"{len(convs)} conversations" if p.exists() else "not created yet (auto-created on startup/save)"
            except (OSError, ValueError) as e:
                st = f"read error: {e}"
            lines.append(f"  [{i}] {p}{tag} · {st}")
        d = home_dir() / "sessions"
        legacy_n = len(list(d.glob("*.json"))) if d.is_dir() else 0
        lines += [
            "",
            f"Legacy sessions folder: {d} ({legacy_n} old files, not read/written by default) · show in list: {'On' if scfg.get('include_legacy', False) else 'Off'}",
            "Tip: /store merge merges legacy and other locations into one chat file (deduplicated; source files kept on disk).",
        ]
        return lines
    lines = [
        f"默认聊天文件：{dpath}（{'与 aichat.py 同目录' + ('；AICHAT_CHAT_FILE 已指定' if os.environ.get('AICHAT_CHAT_FILE', '').strip() else '') if is_py_dir else 'AICHAT_CHAT_FILE 已指定'}，启动即自动创建）",
        f"当前写入文件：{act}",
        f"位置索引配置：{storage_config_path()}（只记录位置列表，不保存聊天内容；与 config.json 分开）",
        "",
        "聊天文件列表（所有默认聊天记录集中存放在当前写入聊天文件里，每个文件可含多段对话）：",
    ]
    for i, x in enumerate(scfg["files"], 1):
        p = Path(x)
        tag = " · 当前写入" if same_fs_path(p, act) else ""
        if same_fs_path(p, dpath):
            tag += " · 默认"
        try:
            convs = read_chat_file(p)
            st = f"{len(convs)} 段对话" if p.exists() else "尚未创建（启动或保存时自动创建）"
        except (OSError, ValueError) as e:
            st = f"读取失败：{e}"
        lines.append(f"  [{i}] {p}{tag} · {st}")
    d = home_dir() / "sessions"
    legacy_n = len(list(d.glob("*.json"))) if d.is_dir() else 0
    lines += [
        "",
        f"旧版会话目录：{d}（{legacy_n} 个旧单对话文件，默认不读取、不写入）· 兼容显示：{'开' if scfg.get('include_legacy', False) else '关'}",
        "提示：/store merge 可把旧目录对话合并进当前聊天文件（合并后旧文件仍保留在磁盘，列表自动去重）。",
    ]
    return lines


STORE_HELP_TEXT = """【聊天记录存储 /store（独立功能：多位置 · 多聊天文件 · 每个文件多段对话）】
  /store                         查看存放位置列表；全屏界面打开方向键 / 数字键管理菜单
  /store add <路径[;路径2]>       添加位置（可一次多个，用 ; 分隔）
  /store set <路径1;路径2;...>     替换整个位置列表（原文件保留在磁盘上）
  /store use <序号|路径>          指定“当前写入”聊天文件（新对话写进它；已有对话仍写回原文件）
  /store rm <序号|路径>           从列表移除一个位置（只移出列表，绝不删除磁盘文件）
  /store default                 恢复默认位置（与 aichat.py 同目录的 chats.json）
  /store merge [目标路径]          把所有位置 + 旧版会话目录的对话合并进一个聊天文件（自动去重，不删源文件）
  /store legacy [on|off]          开启 / 关闭旧版会话目录兼容显示（默认关：不把 ~/.aichat/sessions 旧文件混进列表）
  /store open <序号|路径>          只列出某个聊天文件里的对话

路径规则：
  * 以 .json 结尾 → 直接作为聊天文件（内部含多段对话 conversations）
  * 不以 .json 结尾 → 当作目录，使用其中的 chats.json 作为聊天文件
  * 相对路径相对 aichat.py 所在目录解析
默认位置与创建时机：
  * 默认聊天文件固定为与 aichat.py 同目录的 chats.json（当前为 """ + str(default_chat_file()) + """）
  * 程序启动时即自动创建该文件（已存在绝不覆盖），默认所有聊天记录集中保存在这一个文件里
  * AICHAT_HOME 只改变配置目录（config.json、位置索引 storage.json），不改变默认聊天文件位置
  * 如需用环境变量显式指定默认聊天文件路径，可设置 AICHAT_CHAT_FILE（不设即为 py 同目录 chats.json）
  * /store merge 无论 legacy 显示开关如何，都会把旧 sessions 目录的对话一并合并（不删源文件）
文件格式：
  * 聊天文件：{"version": 3, "kind": "aichat-chat-file", "conversations": [ {id, name, created, updated, messages}, ... ]}
  * 每段对话的 messages 只含 role / content / ts；不含系统提示词、思考过程、技能、用量或 help 内容"""


def storage_merge_to(target_raw: str = "") -> Tuple[bool, str]:
    if target_raw.strip():
        paths, errs = _prepare_storage_files([target_raw])
        if errs or not paths:
            return False, "目标位置不可用：" + ("；".join(errs) or target_raw)
        tpath = paths[0]
    else:
        tpath = active_chat_file()
        try:
            tpath.parent.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            return False, f"目标目录不可写：{e}"
    try:
        merged = read_chat_file(tpath)
    except (OSError, ValueError) as e:
        return False, f"目标聊天文件无法读取，已中止（未覆盖原文件）：{e}"

    existing_ids = {c["id"] for c in merged}
    existing_names = {c["name"] for c in merged}
    merged_count = 0
    skipped = 0
    items = list_sessions(force_include_legacy=True)
    for it in items:
        if it.get("turns", 0) <= 0:
            continue
        try:
            conv = read_session_conversation(it)
        except Exception:
            conv = None
        if not conv or not conv.get("messages"):
            continue
        msgs = conv["messages"]
        dup = any(c.get("messages") == msgs and (c.get("name") == conv["name"] or c.get("id") == conv["id"])
                  for c in merged)
        if dup:
            skipped += 1
            continue
        cid = conv["id"]
        if cid in existing_ids:
            cid = unique_session_id_from(cid, existing_ids)
        nm = conv["name"]
        if nm in existing_names:
            base_nm = nm
            k = 2
            while f"{base_nm} ({k})" in existing_names:
                k += 1
            nm = f"{base_nm} ({k})"
        ent = {"id": cid, "name": nm, "created": conv.get("created") or now_iso(),
               "updated": conv.get("updated") or now_iso(), "messages": msgs}
        merged.append(ent)
        existing_ids.add(cid)
        existing_names.add(nm)
        merged_count += 1
    if merged_count > 0 or not tpath.exists():
        try:
            write_chat_file(tpath, merged)
        except OSError as e:
            return False, f"写入目标聊天文件失败：{e}"
    return True, (f"已合并到聊天文件：{tpath}\n"
                  f"新增 {merged_count} 段对话，跳过重复 {skipped} 段；该聊天文件现共 {len(merged)} 段对话。\n"
                  "原位置的文件未删除；确认无误后可用 /store set <目标路径> 只保留这一个位置。")


def unique_session_id_from(base: str, used: set) -> str:
    sid = sanitize_session_name(base)
    b = sid
    n = 2
    while sid in used:
        sid = f"{b[:55]}-{n}"
        n += 1
    return sid


# ---------------------------------------------------------------------------
# 应用主体（REPL + 命令 + 一次性模式）
# ---------------------------------------------------------------------------
class App:
    def __init__(self, cfg: Dict[str, Any], args: argparse.Namespace, oneshot_prompt: Optional[str] = None):
        self.cfg = cfg
        self.args = args
        self.oneshot_prompt = oneshot_prompt
        no_color = bool(getattr(args, "no_color", False)) or bool(os.environ.get("NO_COLOR"))
        self.tty = sys.stdin.isatty() and sys.stdout.isatty()
        vt_ok = True
        if sys.stdout.isatty():
            vt_ok = _enable_windows_vt()
        self.color_enabled = sys.stdout.isatty() and not no_color and vt_ok
        self.pal = Palette(self.color_enabled)
        self.opener = make_opener(getattr(args, "proxy", None))
        self._effort_meta_cache: Dict[Any, Any] = {}
        self.quiet = bool(getattr(args, "quiet", False))
        self.state = self.new_state()
        cli_skill = cfg.get("_cli_skill")
        if isinstance(cli_skill, dict):
            self.state["skill"] = copy.deepcopy(cli_skill)
        self.running = True
        self.commands: Dict[str, Callable[[str], None]] = {
            "help": self.cmd_help, "?": self.cmd_help, "h": self.cmd_help,
            "new": self.cmd_new, "clear": self.cmd_new, "reset": self.cmd_new,
            "retry": self.cmd_retry,
            "undo": self.cmd_undo,
            "del": self.cmd_del,
            "history": self.cmd_history, "hist": self.cmd_history,
            "system": self.cmd_system,
            "save": self.cmd_save,
            "load": self.cmd_load,
            "sessions": self.cmd_sessions,
            "store": self.cmd_store, "storage": self.cmd_store,
            "export": self.cmd_export,
            "model": self.cmd_model,
            "temp": self.cmd_temp, "temperature": self.cmd_temp,
            "top_p": self.cmd_top_p, "topp": self.cmd_top_p,
            "max": self.cmd_max, "max_tokens": self.cmd_max, "maxtokens": self.cmd_max,
            "stream": self.cmd_stream,
            "think": self.cmd_think, "reasoning": self.cmd_think,
            "effort": self.cmd_effort, "reasoning_effort": self.cmd_effort,
            "skills": self.cmd_skills, "skill": self.cmd_skill,
            "usage": self.cmd_usage,
            "config": self.cmd_config,
            "provider": self.cmd_provider,
            "apikey": self.cmd_apikey, "key": self.cmd_apikey,
            "lang": self.cmd_lang, "language": self.cmd_lang,
            "exit": self.cmd_exit, "quit": self.cmd_exit, "q": self.cmd_exit,
        }

    # ------------------------- 基础输出 -------------------------
    def out(self, s: str = "") -> None:
        print(tr_ui(s))

    def err(self, msg: str) -> None:
        print(self.pal.red(tr_ui("错误：")) + tr_ui(msg), file=sys.stderr)

    def note(self, msg: str) -> None:
        msg = tr_ui(msg)
        print(self.pal.dim(msg) if self.color_enabled else msg)

    def meta(self, line: str) -> None:
        line = tr_ui(line)
        if self.tty:
            print(self.pal.dim(line))
        else:
            print(line, file=sys.stderr)

    # ------------------------- 配置与状态 -------------------------
    def new_state(self) -> Dict[str, Any]:
        return {"messages": [], "usage": {"turns": 0}, "created": now_iso(), "saved_name": None,
                "saved_sid": None, "saved_path": None, "saved_in_container": True, "skill": None}

    def current_provider(self) -> Tuple[str, Dict[str, Any]]:
        name = self.cfg["provider"]
        p = self.cfg["providers"].get(name)
        if not isinstance(p, dict):
            name = "deepseek"
            p = self.cfg["providers"]["deepseek"]
            self.cfg["provider"] = name
        return name, p

    def clear_ephemeral(self, *keys: str) -> None:
        eph = self.cfg.get("_ephemeral")
        if isinstance(eph, dict):
            for k in keys:
                eph.pop(k, None)

    def set_cfg(self, key: str, value: Any) -> None:
        self.cfg[key] = value
        self.clear_ephemeral(key)

    def save_cfg(self) -> None:
        """写配置进文件：把命令行临时覆盖的字段还原为原值，不把覆盖项持久化。"""
        data = copy.deepcopy(self.cfg)
        eph = data.pop("_ephemeral", None) or {}
        for k, v in eph.items():
            data[k] = v
        for prov in (data.get("providers") or {}).values():
            if not isinstance(prov, dict):
                continue
            prov.pop("_cli_key", None)
            pe = prov.pop("_ephemeral", None) or {}
            for k, v in pe.items():
                prov[k] = v
        try:
            save_config(data)
        except OSError as e:
            self.err(f"写入配置文件失败：{e}")

    def session_data(self, name: str) -> Dict[str, Any]:
        """会话只保存聊天正文；系统提示词、用量等运行时信息不写入会话文件，也不自动保存。"""
        return session_payload(name, self.state["messages"], self.state.get("created"))

    # ------------------------- 启动与主循环 -------------------------
    def print_banner(self) -> None:
        name, p = self.current_provider()
        key, src = resolve_key(name, p)
        if key:
            kstat = f"已配置（{src}）"
        elif not p.get("requires_key", True):
            kstat = "无需"
        else:
            kstat = "未设置"
        if ui_lang() == "en":
            if key:
                kstat = f"set ({src})"
            elif not p.get("requires_key", True):
                kstat = "not required"
            else:
                kstat = "not set"
            lines = [
                self.pal.bold(f"aichat v{VERSION}") + self.pal.dim(" · Pure-chat AI CLI (no tool calls)"),
                f"Provider: {name} ({p.get('label', '')}) · Model: {self.cfg['model']} · API Key: {kstat}",
            ]
        else:
            lines = [
                self.pal.bold(f"aichat v{VERSION}") + self.pal.dim(" · 纯聊天 AI 命令行（无工具调用）"),
                f"服务商：{name}（{p.get('label', '')}）· 模型：{self.cfg['model']} · API Key：{kstat}",
            ]
        if p.get("requires_key", True) and not key:
            env = p.get("env_key") or ""
            tip = "！尚未配置 API Key：输入 /apikey <你的Key>"
            if env:
                tip += f"，或设置环境变量 {env}"
            tip += " 后即可开始对话"
            lines.append(self.pal.yellow(tip))
        lines.append(self.pal.dim("输入 /help 查看命令，/exit 退出；Ctrl+C 可中断生成，Ctrl+D 退出；行尾加 \\ 可换行续写"))
        print("\n".join(lines))
        print()

    def interactive(self) -> None:
        ensure_active_chat_file()
        if self.tty:
            self.print_banner()
        while self.running:
            prompt = self.pal.cyan_bold("你 › ") if self.tty else ""
            try:
                line = input(prompt)
            except EOFError:
                if self.tty:
                    print()
                break
            except KeyboardInterrupt:
                print()
                self.note("（已取消输入；输入 /exit 退出）")
                continue
            text = line
            while text.rstrip().endswith("\\"):
                text = text.rstrip()[:-1]
                cont_prompt = self.pal.dim("…  ") if self.tty else ""
                try:
                    more = input(cont_prompt)
                except EOFError:
                    break
                except KeyboardInterrupt:
                    text = ""
                    print()
                    break
                text = text + "\n" + more
            text = text.strip()
            if not text:
                continue
            if text.startswith("/"):
                self.dispatch_command(text)
            else:
                self.send_user_text(text)

    def dispatch_command(self, text: str) -> None:
        parts = text.split(None, 1)
        head = parts[0]
        arg = parts[1].strip() if len(parts) > 1 else ""
        name = head[1:].strip().lower()
        fn = self.commands.get(name)
        if fn is None:
            self.err(f"未知命令：/{name}。输入 /help 查看所有命令。")
            return
        fn(arg)

    # ------------------------- 对话发送 -------------------------
    def send_user_text(self, text: str) -> None:
        self.state["messages"].append({"role": "user", "content": text, "ts": now_iso()})
        self.generate()

    def generate(self) -> None:
        st = self.state
        cfg = self.cfg
        if not st["messages"] or st["messages"][-1]["role"] != "user":
            self.out("没有需要回复的用户消息。")
            return
        name, p = self.current_provider()
        key, _ = resolve_key(name, p)
        model = str(cfg.get("model") or "")
        printer = StreamPrinter(self.tty, self.pal, bool(cfg.get("show_reasoning", True)))
        t0 = time.monotonic()
        try:
            result = call_model(
                name, p, key, model,
                system=compose_skill_system(cfg.get("system") or "", st.get("skill")),
                messages=st["messages"],
                stream=bool(cfg.get("stream", True)),
                temperature=cfg.get("temperature"),
                top_p=cfg.get("top_p"),
                max_tokens=cfg.get("max_tokens"),
                timeout=float(cfg.get("timeout") or 300),
                reasoning_effort=cfg.get("reasoning_effort"),
                opener=self.opener,
                on_reasoning=printer.reasoning,
                on_text=printer.text,
            )
        except KeyboardInterrupt:
            self.err("已取消请求。")
            return
        except ApiError as e:
            printer.end(interrupted=False)
            self.err("请求失败：" + e.message)
            return

        elapsed = time.monotonic() - t0
        printer.end(interrupted=result.interrupted)
        if result.interrupted:
            self.note("（已中断生成；输入 /retry 可重新生成）")
        if not result.content and not result.interrupted:
            self.note("（模型返回了空内容）")

        if result.content:
            msg: Dict[str, Any] = {
                "role": "assistant",
                "content": result.content,
                "ts": now_iso(),
                "model": model,
                "provider": name,
                "elapsed": round(elapsed, 2),
            }
            if result.reasoning:
                msg["reasoning"] = result.reasoning
            if result.usage:
                msg["usage"] = result.usage
            if result.finish_reason:
                msg["finish_reason"] = result.finish_reason
            st["messages"].append(msg)

            u = st["usage"]
            u["turns"] = int(u.get("turns", 0)) + 1
            if result.usage:
                for k in ("prompt", "completion", "total", "cache_hit", "reasoning"):
                    v = result.usage.get(k)
                    if v is not None:
                        u[k] = int(u.get(k, 0)) + int(v)
                u["last"] = dict(result.usage)
                u["last_model"] = model
            else:
                u["unknown_turns"] = int(u.get("unknown_turns", 0)) + 1
                u["last"] = {}
                u["last_model"] = model

        for _w in getattr(result, "warnings", None) or []:
            self.note(tr_ui("提示：") + tr_ui(_w))
        meta_line = format_meta(model, elapsed, result.usage, result.finish_reason, result.interrupted)
        self.meta(meta_line)
        if self.tty:
            print()

    # ------------------------- 一次性模式 -------------------------
    def run_oneshot(self, prompt_arg: str) -> int:
        cfg = self.cfg
        if prompt_arg == "-":
            prompt_text = sys.stdin.read().strip()
        else:
            prompt_text = prompt_arg
        if not prompt_text:
            print("错误：没有输入内容。", file=sys.stderr)
            return 2
        name, p = self.current_provider()
        key, _ = resolve_key(name, p)
        model = str(cfg.get("model") or "")
        show_r = bool(cfg.get("show_reasoning", True)) and not self.quiet
        first_r = [True]

        def on_r(tok: str) -> None:
            if not show_r:
                return
            if first_r[0]:
                sys.stderr.write("[思考] ")
                first_r[0] = False
            sys.stderr.write(tok)
            sys.stderr.flush()

        def on_t(tok: str) -> None:
            sys.stdout.write(tok)
            sys.stdout.flush()

        t0 = time.monotonic()
        try:
            result = call_model(
                name, p, key, model,
                system=compose_skill_system(cfg.get("system") or "", self.state.get("skill")),
                messages=[{"role": "user", "content": prompt_text}],
                stream=bool(cfg.get("stream", True)),
                temperature=cfg.get("temperature"),
                top_p=cfg.get("top_p"),
                max_tokens=cfg.get("max_tokens"),
                timeout=float(cfg.get("timeout") or 300),
                reasoning_effort=cfg.get("reasoning_effort"),
                opener=self.opener,
                on_reasoning=on_r,
                on_text=on_t,
            )
        except KeyboardInterrupt:
            print("\n已中断。", file=sys.stderr)
            return 130
        except ApiError as e:
            print(self.pal.red("错误：") + "请求失败：" + e.message, file=sys.stderr)
            return 1
        elapsed = time.monotonic() - t0
        if result.content and not result.content.endswith("\n"):
            sys.stdout.write("\n")
            sys.stdout.flush()
        if show_r and not first_r[0]:
            sys.stderr.write("\n")
            sys.stderr.flush()
        for _w in getattr(result, "warnings", None) or []:
            print(tr_ui("提示：") + tr_ui(_w), file=sys.stderr)
        if not self.quiet:
            print(format_meta(model, elapsed, result.usage, result.finish_reason, result.interrupted), file=sys.stderr)
        if result.interrupted:
            print("（已中断生成）", file=sys.stderr)
            return 130
        return 0

    # ------------------------- 命令实现 -------------------------
    def cmd_help(self, arg: str) -> None:
        text = f"""aichat v{VERSION} — 纯聊天命令行 AI 终端（不包含任何工具调用）

【对话】
  /new, /clear          清空上下文，开始新会话（保留系统提示词与设置）
  /retry                重新生成上一条回答
  /undo [n]             撤回最近 n 轮对话（默认 1 轮）
  /del <序号>           删除历史中的第 N 条消息（序号用 /history 查看）
  /history [序号]       查看历史消息列表；带序号时显示该条完整内容（含思考过程）
  /system [文本|-c]     查看 / 设置 / 清除系统提示词

【会话与聊天存储管理】
  /save [名称]          保存当前会话（新会话写入当前写入聊天文件；已保存过的写回原位置）
  /load [名称|序号]     载入已保存的会话；不带参数列出全部
  /sessions             跨所有聊天文件列出已保存的会话
  /store [子命令]       聊天记录存放位置独立管理（多位置 / 多聊天文件 / 每个文件多段对话）
  /store add <路径[;路径2]>     添加聊天文件或目录位置（.json 结尾为聊天文件，否则为目录）
  /store use <序号|路径>       切换新对话默认写入的聊天文件
  /store set <路径1;路径2>     替换整个存放位置列表
  /store rm <序号|路径>        从列表移除位置（不删除磁盘文件）
  /store merge [目标路径]      把所有位置与旧版会话合并进一个聊天文件（不删源文件）
  /store default / legacy     恢复默认位置 / 切换旧版会话目录兼容显示
  默认聊天文件：与 aichat.py 同目录的 chats.json（当前 {default_chat_file()}，启动即自动创建，默认记录集中在这一个文件里；旧版 ~/.aichat/sessions 默认不读取）
  /export [路径.md]     导出当前会话为 Markdown

【模型与参数】
  /model [名称|序号]    查看或切换模型（可填任意模型名）
  /model fetch          实时向服务端拉取模型列表（支持 OpenAI / Claude / Gemini / Grok 等所有内置协议；自动过滤嵌入/语音/绘图模型）
  /temp [值|off]        查看 / 设置 temperature（off = 不发送，用 API 默认值）
  /top_p [值|off]       查看 / 设置 top_p
  /max [值|off]         查看 / 设置 max_tokens（单次回答最大输出 token；OpenAI 推理模型自动改用 max_completion_tokens）
  /stream [on|off]      切换流式输出
  /think [on|off]       切换是否显示思考过程（如 deepseek-reasoner 的思维链）
  /effort [default|none|<服务端档位>]
                        设置思考强度（档位向服务端 /models 元数据获取；default = 服务端默认，
                        none = 关闭思考；OpenAI 兼容接口，仅本次有效）
                        GPT / Grok 原生 preset 若 /models 未列档位，会向服务端发最小校验请求索取真实档位枚举；
                        Claude 使用 adaptive thinking + output_config.effort（旧模型自动回退 budget_tokens）；
                        Gemini 使用 thinkingConfig.thinkingLevel（旧模型自动回退 thinkingBudget）。
  /usage                查看当前会话 token 用量
  /config               查看当前配置与文件位置

【自定义技能（全部自定义、手动启用，绝不自动使用）】
  /skill                列出 / 管理技能（全屏界面打开列表，行模式打印列表）
  /skill use <名称|序号>  手动启用一个技能（仅本次运行有效；/new、/load 后自动停用）
  /skill off            停用当前技能
  /skill new <名称> <指令>   新建技能（保存后不会自动启用）
  /skill edit <名称> <新指令> 修改技能指令
  /skill del <名称|序号>    删除技能
  说明：没有任何内置技能；技能保存在 {skills_dir()}；只有手动启用后才拼入系统提示词。
  全屏界面用 /skill（或 Tab 打开命令菜单）打开技能列表管理，不占用快捷设置条。

【服务商与密钥】
  内置外模预设：openai（GPT-6/GPT-5）、anthropic（Claude 4.7/4.6）、gemini（Gemini 3.8/4）、
               xai（Grok）、mistral（Mistral）、groq（超高速开源模型）、together（Together AI）、
               azure（Azure OpenAI，需先用 /provider url 改成你的部署地址）以及 openrouter
  外模 Key 环境变量：OPENAI_API_KEY、ANTHROPIC_API_KEY、GEMINI_API_KEY、XAI_API_KEY、
                    MISTRAL_API_KEY、GROQ_API_KEY、TOGETHER_API_KEY、AZURE_OPENAI_API_KEY
  说明：OpenAI Chat Completions 接口只返回正文与 reasoning_tokens 统计（不返回思维链原文）；思维链显示对 Claude / Gemini / DeepSeek 等有效。
  /provider                  列出所有服务商（* 为当前）
  /provider <名称>           切换服务商
  /provider add <名称> <base_url> [openai|anthropic|gemini] [模型]
                             添加自定义服务商并切换过去（本地地址自动识别为本地反代：默认无需 Key、直连）
  /provider local <base_url> [openai|anthropic|gemini] [模型]
                             配置并切换到本地反代 API（非 Ollama；如 http://127.0.0.1:8080/v1）
  /provider url <base_url>   修改当前服务商的 base_url（本地反代换端口/地址用这个）
  /provider del <名称>       删除自定义服务商
  /apikey [key|-c]           查看 / 设置 / 清除当前服务商的 API Key（本地反代可不设，反代要求鉴权时仍可设）

【其他】
  /lang [zh|en]         切换界面语言（中文 / English，保存在 storage.json；--lang 或 AICHAT_LANG 仅本次有效）
  /help                 显示本帮助
  /exit                 退出

【输入技巧】
  * 一行末尾加 \\ 回车可继续输入下一行（多行消息）
  * 生成过程中按 Ctrl+C 可中断，已生成内容会保留；/retry 可重新生成
  * 行模式不会自动保存对话；需要时用 /save 保存（只保存对话正文，不含用量/系统提示词），/load 载入；全屏界面自动保留多段对话
  * 系统提示词、temperature/top_p/max_tokens、/effort、/think、/stream、当前技能等设置仅在本次运行有效，不写入配置文件
  * 全屏界面底部常驻两排：上方快捷设置条（思考过程 / 思考强度 / 流式输出），下方菜单栏；
    ←→ 在当前排选择、↑↓ 在两排间切换（菜单行 ↑ 进入快捷设置，快捷设置 ↓ 回菜单），Enter 切换/打开
  * 配置文件只保存服务商、API Key、当前服务商/模型、超时；配置文件：{config_path()}
  * 聊天存放位置列表独立保存在 {storage_config_path()}（只记路径，不存聊天内容），用 /store 管理；
    默认聊天文件固定为与 aichat.py 同目录的 chats.json，启动即自动创建，默认不读取/写入 ~/.aichat/sessions 旧目录
  * 环境变量：AICHAT_HOME 只改配置目录（默认 {home_dir()}，存放 config.json / storage.json，不改默认聊天文件位置）；
    AICHAT_CHAT_FILE 可显式指定默认聊天文件路径（不设则始终是 py 同目录的 chats.json）；
    各服务商的 Key 也可用环境变量提供，例如 DeepSeek：DEEPSEEK_API_KEY
"""
        if ui_lang() == "en":
            print(line_help_text_en())
        else:
            self.out(text)

    def cmd_lang(self, arg: str) -> None:
        a = (arg or "").strip().lower()
        if not a:
            cur = "English" if ui_lang() == "en" else "中文（简体）"
            print(f"界面语言 / UI language: {cur}")
            print("用法 / Usage: /lang en (English) | /lang zh (中文)  — 保存在 storage.json / saved to storage.json")
            return
        norm = _normalize_lang(a)
        if not norm:
            self.err(f"不支持的语言：{arg}；可选 zh（中文）或 en（English）")
            return
        set_ui_lang(norm, persist=True)
        if norm == "en":
            self.out("界面语言已切换为 English（已保存，下次启动仍生效）。输入 /lang zh 可切回中文。")
        else:
            self.out("界面语言已切换为中文（已保存，下次启动仍生效）。输入 /lang en 可切回 English。")

    def cmd_new(self, arg: str) -> None:
        self.state = self.new_state()
        self.out("已开始新会话（上下文、用量与当前技能已清空；系统提示词与设置仅本次运行有效，仍保留）。")

    def cmd_retry(self, arg: str) -> None:
        msgs = self.state["messages"]
        if not msgs:
            self.out("没有可重试的消息。")
            return
        if msgs[-1]["role"] == "assistant":
            msgs.pop()
        if not msgs or msgs[-1]["role"] != "user":
            self.err("没有可重试的用户消息。")
            return
        self.note("（重新生成上一条回答…）")
        self.generate()

    def cmd_undo(self, arg: str) -> None:
        n = 1
        if arg:
            if not arg.isdigit() or int(arg) < 1:
                self.err("用法：/undo [正整数]")
                return
            n = int(arg)
        msgs = self.state["messages"]
        removed = 0
        for _ in range(n):
            changed = False
            if msgs and msgs[-1]["role"] == "assistant":
                msgs.pop()
                removed += 1
                changed = True
            if msgs and msgs[-1]["role"] == "user":
                msgs.pop()
                removed += 1
                changed = True
            if not changed:
                break
        if removed == 0:
            self.out("没有可撤回的消息。")
            return
        self.out(f"已撤回 {removed} 条消息，剩余 {len(msgs)} 条。")

    def cmd_del(self, arg: str) -> None:
        msgs = self.state["messages"]
        if not msgs:
            self.out("当前会话还没有消息。")
            return
        if not arg.isdigit():
            self.err("用法：/del <序号>（序号用 /history 查看）")
            return
        idx = int(arg)
        if idx < 1 or idx > len(msgs):
            self.err(f"序号超出范围（1~{len(msgs)}）")
            return
        popped = msgs.pop(idx - 1)
        role = "你" if popped.get("role") == "user" else "AI"
        self.out(f"已删除第 {idx} 条消息（{role}）。")

    def cmd_history(self, arg: str) -> None:
        msgs = self.state["messages"]
        if not msgs:
            self.out("当前会话还没有消息。")
            return
        if arg:
            if not arg.isdigit() or not (1 <= int(arg) <= len(msgs)):
                self.err(f"用法：/history [序号]；序号范围 1~{len(msgs)}")
                return
            idx = int(arg)
            m = msgs[idx - 1]
            role = "你" if m["role"] == "user" else "AI"
            head = f"[{idx}] {role}"
            if m.get("model"):
                head += f" · {m['model']}"
            if m.get("ts"):
                head += f" · {m['ts']}"
            self.out(head)
            self.out("-" * 24)
            self.out(m.get("content", ""))
            if m.get("reasoning"):
                self.out("")
                self.out("—— 思考过程 ——")
                self.out(m["reasoning"])
            return
        for i, m in enumerate(msgs, 1):
            role = "你" if m["role"] == "user" else "AI"
            content = m.get("content", "")
            summary = " ".join(content.split())
            if len(summary) > 36:
                summary = summary[:36] + "…"
            extra = ""
            if m["role"] == "assistant" and m.get("model"):
                extra += f" · {m['model']}"
            self.out(f"[{i}] {role}（{len(content)} 字{extra}）：{summary}")
        self.out("")
        self.out("提示：/history <序号> 查看完整内容；/del <序号> 删除该条消息。")

    def cmd_system(self, arg: str) -> None:
        if not arg:
            cur = self.cfg.get("system") or ""
            if cur:
                self.out("当前系统提示词（仅本次运行有效，不写入配置文件）：")
                self.out(cur)
            else:
                self.out("当前未设置系统提示词。用 /system <文本> 设置，/system -c 清除（仅本次运行有效，不写入配置）。")
            return
        if arg.lower() in ("-c", "clear", "off"):
            self.set_cfg("system", "")
            self.out("已清除系统提示词。")
            return
        self.set_cfg("system", arg)
        self.out(f"已设置系统提示词（{len(arg)} 字，仅本次运行有效，不写入配置），对后续对话生效：")
        self.out(arg)

    def cmd_model(self, arg: str) -> None:
        name, p = self.current_provider()
        if (arg or "").strip().lower() in ("fetch", "pull", "refresh", "live"):
            self.fetch_live_models()
            return
        models = [str(x) for x in (p.get("models") or [])]
        if not arg:
            self.out(f"当前模型：{self.cfg['model']}（服务商：{name}）")
            if models:
                self.out("示例模型：" + "   ".join(f"[{i}] {m}" for i, m in enumerate(models, 1)))
            self.out("用法：/model <模型名>，也可以 /model <序号> 选择示例模型；/model fetch 从服务端拉取实时列表。")
            return
        if arg.isdigit():
            live = getattr(self, "_live_models", None) or []
            idx = int(arg)
            if 1 <= idx <= len(live):
                arg = live[idx - 1]
            elif models and 1 <= idx <= len(models):
                arg = models[idx - 1]
        self.set_cfg("model", arg)
        self.save_cfg()
        self.out(f"模型已切换为：{arg}")

    def fetch_live_models(self) -> None:
        try:
            ids, total, dropped = fetch_live_chat_models(self.cfg, self.opener)
        except ApiError as e:
            self.err(e.message)
            return
        self._live_models = list(ids)
        if not ids:
            self.out(f"服务端共返回 {total} 个模型，未找到可用的文本聊天模型。")
            return
        self.out(f"已从服务端拉取 {len(ids)} 个聊天模型（原始 {total} 个，已过滤 {dropped} 个嵌入/语音/绘图等非聊天模型）：")
        for i, m in enumerate(ids[:60], 1):
            mark = "（当前）" if m == self.cfg.get("model") else ""
            self.out(f"  [{i}] {m}{mark}")
        if len(ids) > 60:
            self.out(f"  … 其余 {len(ids) - 60} 个可直接用 /model <模型名> 切换")
        self.out("用法：输入 /model <序号> 选择上面列出的模型，或直接 /model <模型名>。")

    def cmd_temp(self, arg: str) -> None:
        if not arg:
            v = self.cfg.get("temperature")
            self.out("temperature：" + ("API 默认（不发送该参数）" if v is None else str(v)))
            return
        if arg.lower() in ("off", "none", "default", "unset"):
            self.set_cfg("temperature", None)
            self.out("temperature 已设为 API 默认（不发送该参数，仅本次运行有效）。")
            return
        try:
            v = float(arg)
        except ValueError:
            self.err("用法：/temp <0~2 的数字> 或 /temp off")
            return
        if not (0.0 <= v <= 2.0):
            self.err("temperature 常见取值范围为 0~2。")
            return
        self.set_cfg("temperature", v)
        self.out(f"temperature 已设为 {v}（仅本次运行有效，不写入配置）")

    def cmd_top_p(self, arg: str) -> None:
        if not arg:
            v = self.cfg.get("top_p")
            self.out("top_p：" + ("API 默认（不发送该参数）" if v is None else str(v)))
            return
        if arg.lower() in ("off", "none", "default", "unset"):
            self.set_cfg("top_p", None)
            self.out("top_p 已设为 API 默认（不发送该参数，仅本次运行有效）。")
            return
        try:
            v = float(arg)
        except ValueError:
            self.err("用法：/top_p <0~1 的数字> 或 /top_p off")
            return
        if not (0.0 <= v <= 1.0):
            self.err("top_p 取值范围为 0~1。")
            return
        self.set_cfg("top_p", v)
        self.out(f"top_p 已设为 {v}（仅本次运行有效，不写入配置）")

    def cmd_max(self, arg: str) -> None:
        if not arg:
            v = self.cfg.get("max_tokens")
            self.out("max_tokens：" + ("API 默认（不发送该参数）" if v is None else str(v)))
            return
        if arg.lower() in ("off", "none", "default", "unset", "0"):
            self.set_cfg("max_tokens", None)
            self.out("max_tokens 已设为 API 默认（不发送该参数，仅本次运行有效）。")
            return
        if not arg.isdigit() or int(arg) < 1:
            self.err("用法：/max <正整数> 或 /max off")
            return
        self.set_cfg("max_tokens", int(arg))
        self.out(f"max_tokens 已设为 {int(arg)}（仅本次运行有效，不写入配置）")

    def cmd_stream(self, arg: str) -> None:
        cur = bool(self.cfg.get("stream", True))
        if not arg:
            self.out("流式输出：" + ("开" if cur else "关"))
            return
        v = parse_onoff(arg)
        if v is None:
            self.err("用法：/stream on|off")
            return
        self.set_cfg("stream", v)
        self.out("流式输出：" + ("开" if v else "关") + "（仅本次运行有效）")

    def cmd_think(self, arg: str) -> None:
        cur = bool(self.cfg.get("show_reasoning", True))
        if not arg:
            self.out("思考过程显示：" + ("开" if cur else "关"))
            self.out("说明：仅控制是否显示（如 deepseek-reasoner 返回的思维链）；要启用推理模型请用 /model 切换。")
            return
        v = parse_onoff(arg)
        if v is None:
            self.err("用法：/think on|off")
            return
        self.set_cfg("show_reasoning", v)
        self.out("思考过程显示：" + ("开" if v else "关") + "（仅本次运行有效）")

    def _get_effort_meta(self, force: bool = False) -> Dict[str, Any]:
        return cached_effort_meta(self.cfg, self.opener, self._effort_meta_cache, force=force)

    def cmd_effort(self, arg: str) -> None:
        cur = self.cfg.get("reasoning_effort")
        if not arg:
            src = "服务端默认（不发送 reasoning_effort）" if cur is None else f"{effort_label(cur)}（{cur}）"
            self.out("思考强度：" + src)
            try:
                meta = self._get_effort_meta(force=True)
            except ApiError as e:
                meta = None
                self.out("无法从服务端获取思考强度档位：" + e.message)
            if meta is not None and meta.get("supported_levels"):
                dflt = meta.get("default_level")
                self.out("服务端支持的档位（/models）：" + effort_usage(meta)
                         + (f"；服务端默认：{dflt}" if dflt else ""))
                self.out("说明：档位来自服务端 /models 元数据，不本地写死；default 不发送 reasoning_effort，none 关闭思考；仅本次运行有效。")
            elif meta is not None:
                dflt = meta.get("default_level")
                if meta.get("allow_passthrough"):
                    txt = ("协议固定可选项：default|none（服务端 /models 未列出档位枚举；"
                           "也可用 /effort <档位名> 直接透传给服务端，由服务端决定是否支持）")
                else:
                    txt = "协议固定可选项：default|none（服务端 /models 未提供该模型的具体档位列表）"
                self.out(txt + (f"；服务端默认：{dflt}" if dflt else ""))
                self.out("说明：档位以服务端为准，不本地编造；default 不发送 reasoning_effort，none 关闭思考；仅本次运行有效。")
            return
        try:
            meta = self._get_effort_meta()
        except ApiError as e:
            self.err("无法从服务端获取思考强度档位：" + e.message)
            return
        val = parse_effort_input(arg)
        if not is_effort_allowed(meta, val):
            self.err(f"服务端不支持该思考强度：{arg}（可选：{effort_usage(meta)}）")
            return
        self.set_cfg("reasoning_effort", val)
        self.out(f"思考强度：{effort_label(val)}" + (f"（{val}）" if val else "（不发送 reasoning_effort）")
                 + "（仅本次运行有效）")

    def cmd_skills(self, arg: str) -> None:
        self.cmd_skill(arg)

    def cmd_skill(self, arg: str) -> None:
        parts = (arg or "").split(None, 1)
        sub = parts[0].lower() if parts else ""
        rest = parts[1].strip() if len(parts) > 1 else ""
        active = self.state.get("skill")

        if sub in ("", "list", "ls"):
            items = list_skills()
            lines = ["自定义技能（全部由你创建，不会自动使用；用 /skill use <名称|序号> 手动启用）："]
            if not items:
                lines.append("  （还没有技能，用 /skill new <名称> <指令> 创建）")
            for i, it in enumerate(items, 1):
                mark = "*" if active and active.get("sid") == it["sid"] else " "
                preview = " ".join(it["instruction"].split())
                if len(preview) > 40:
                    preview = preview[:40] + "…"
                lines.append(f" {mark} {i}. {it['name']}：{preview}")
            lines.append("当前启用：" + (active["name"] if active else "未启用"))
            self.out("\n".join(lines))
            return

        if sub == "use":
            if not rest:
                self.err("用法：/skill use <名称|序号>")
                return
            it = find_skill(rest)
            if it is None:
                self.err(f"找不到技能：{rest}（用 /skill 查看列表）")
                return
            self.state["skill"] = dict(it)
            self.out(f"已手动启用技能：{it['name']}（仅本次运行有效，新建/切换对话后自动停用）")
            return

        if sub in ("off", "none", "clear", "unset"):
            self.state["skill"] = None
            self.out("已停用技能（不再附加技能指令）。")
            return

        if sub == "new":
            bits = rest.split(None, 1)
            if len(bits) < 2 or not bits[1].strip():
                self.err("用法：/skill new <名称> <指令>")
                return
            try:
                data = save_skill(bits[0], bits[1])
            except (ValueError, OSError) as e:
                self.err(f"保存技能失败：{e}")
                return
            self.out(f"已保存自定义技能：{data['name']}（未自动启用；需要时用 /skill use {data['name']}）")
            return

        if sub == "edit":
            bits = rest.split(None, 1)
            if len(bits) < 2 or not bits[1].strip():
                self.err("用法：/skill edit <名称|序号> <新指令>")
                return
            it = find_skill(bits[0])
            if it is None:
                self.err(f"找不到技能：{bits[0]}")
                return
            try:
                data = save_skill(it["name"], bits[1], sid=it["sid"], created=it.get("created"))
            except (ValueError, OSError) as e:
                self.err(f"保存技能失败：{e}")
                return
            if active and active.get("sid") == it["sid"]:
                self.state["skill"] = dict(data)
                self.out(f"已修改技能：{data['name']}（它当前处于启用状态，已同步更新）")
            else:
                self.out(f"已修改技能：{data['name']}（未自动启用）")
            return

        if sub in ("del", "delete", "rm", "remove"):
            if not rest:
                self.err("用法：/skill del <名称|序号>")
                return
            it = find_skill(rest)
            if it is None:
                self.err(f"找不到技能：{rest}")
                return
            if delete_skill(it["sid"]):
                if active and active.get("sid") == it["sid"]:
                    self.state["skill"] = None
                self.out(f"已删除技能：{it['name']}")
            else:
                self.err(f"删除失败：{it['name']}")
            return

        self.err("用法：/skill [list|use|off|new|edit|del] ...（输入 /skill 查看帮助）")

    def cmd_usage(self, arg: str) -> None:
        u = self.state["usage"]
        turns = int(u.get("turns", 0))
        lines = [f"当前会话用量（{turns} 次回答）："]
        if u.get("prompt") is not None or u.get("completion") is not None:
            lines.append(f"  输入 tokens：{u.get('prompt', '—')}")
            comp = f"  输出 tokens：{u.get('completion', '—')}"
            if u.get("reasoning"):
                comp += f"（其中思考 {u['reasoning']}）"
            lines.append(comp)
            lines.append(f"  合计 tokens：{u.get('total', '—')}")
            if u.get("cache_hit"):
                lines.append(f"  缓存命中的输入 tokens：{u['cache_hit']}")
        else:
            lines.append("  服务端未返回 token 用量。")
        if u.get("unknown_turns"):
            lines.append(f"  另有 {u['unknown_turns']} 次回答服务端未返回 token 用量。")
        last = u.get("last")
        if isinstance(last, dict) and last:
            parts = [f"模型 {u.get('last_model', '')}"]
            if last.get("prompt") is not None or last.get("completion") is not None:
                parts.append(f"输入 {last.get('prompt', '?')} → 输出 {last.get('completion', '?')} tokens")
            if last.get("reasoning"):
                parts.append(f"思考 {last['reasoning']}")
            lines.append("  最近一次：" + " · ".join(parts))
        lines.append("说明：用量为服务端返回的 usage 累计值；不同模型对思考 token 的统计口径可能不同。")
        self.out("\n".join(lines))

    def cmd_config(self, arg: str) -> None:
        cfg = self.cfg
        name, p = self.current_provider()
        key, src = resolve_key(name, p)
        lines = [
            "配置文件：" + str(config_path()),
            f"当前写入聊天文件：{active_chat_file()}（默认与 aichat.py 同目录；/store 可设多位置/多聊天文件）",
            f"存放配置：{storage_config_path()}",
            f"服务商：{name}（{p.get('label', '')} · {p.get('protocol', 'openai')}）",
            f"  base_url：{p.get('base_url', '')}",
        ]
        if key:
            kline = f"API Key：{mask_key(key)}（来源：{src}" + ("；可选" if not p.get("requires_key", True) else "") + "）"
        elif not p.get("requires_key", True):
            kline = "API Key：无需（如反代要求鉴权可用 /apikey 设置）"
        else:
            kline = "API Key：未设置" + (f"（可设置环境变量 {p.get('env_key')}）" if p.get("env_key") else "")
        lines.append("  " + kline)
        t = cfg.get("temperature")
        tp = cfg.get("top_p")
        mt = cfg.get("max_tokens")
        eff = cfg.get("reasoning_effort")
        active_skill = self.state.get("skill")
        lines += [
            f"模型：{cfg['model']}",
            f"temperature：{'API 默认' if t is None else t}   top_p：{'API 默认' if tp is None else tp}   max_tokens：{'API 默认' if mt is None else mt}",
            f"思考强度：{effort_label(eff)}" + (f"（{eff}）" if eff else "（API 默认）")
            + f"   流式输出：{'开' if cfg.get('stream', True) else '关'}   显示思考过程：{'开' if cfg.get('show_reasoning', True) else '关'}   超时：{cfg.get('timeout')}s",
            f"系统提示词：{cfg.get('system') or '（未设置）'}",
            f"当前技能：{active_skill['name'] if active_skill else '未启用'}（自定义技能目录：{skills_dir()}；全部手动启用，不自动使用）",
            f"当前历史消息数：{len(self.state['messages'])}",
            "服务商一览：",
        ]
        for pname, pp in cfg["providers"].items():
            star = "*" if pname == name else " "
            lines.append(f" {star} {pname}  ({pp.get('protocol', 'openai')})  {pp.get('base_url', '')}")
        self.out("\n".join(lines))

    def cmd_provider(self, arg: str) -> None:
        cfg = self.cfg
        providers = cfg["providers"]
        if not arg:
            current = cfg["provider"]
            lines = ["服务商列表（* 为当前）："]
            for name, p in providers.items():
                star = "*" if name == current else " "
                key, _ = resolve_key(name, p)
                if key:
                    kstat = "Key 已配置" + ("（可选）" if not p.get("requires_key", True) else "")
                elif not p.get("requires_key", True):
                    kstat = "无需 Key"
                else:
                    kstat = "Key 未设置"
                label = str(p.get("label") or name)
                lines.append(
                    f" {star} {name:<10} {label:<18} {str(p.get('protocol', 'openai')):<9} "
                    f"{p.get('base_url', '')}  [{kstat}]"
                )
            lines.append("用法：/provider <名称> 切换；/provider add <名称> <base_url> [openai|anthropic|gemini] [模型]；"
                         "/provider local <base_url> [openai|anthropic|gemini] [模型]；/provider url <base_url>；/provider del <名称>")
            lines.append("提示：本地反代 API（非 Ollama）可用 /provider local http://127.0.0.1:端口/v1 [模型] 配置；localhost/127.0.0.1/内网地址自动直连且默认无需 Key。")
            self.out("\n".join(lines))
            return

        parts = arg.split()
        sub = parts[0].lower()
        if sub == "add":
            self._provider_add(parts[1:])
            return
        if sub in ("del", "remove", "rm"):
            self._provider_del(parts[1:])
            return
        if sub == "url":
            self._provider_url(parts[1:])
            return
        if sub == "local" and len(parts) > 1:
            self._configure_local_provider(parts[1:])
            return

        name = arg.strip().lower()
        if name not in providers:
            self.err(f"未知服务商：{arg.strip()}。可用 /provider 查看列表。")
            return
        newp = providers[name]
        eph = cfg.get("_ephemeral") or {}
        cfg["provider"] = name
        eph.pop("provider", None)
        old_model = cfg["model"]
        models = [str(x) for x in (newp.get("models") or [])]
        note = ""
        if old_model not in models:
            cand = str(newp.get("default_model") or "")
            if cand and cand != old_model:
                cfg["model"] = cand
                eph.pop("model", None)
                note = f"，模型已自动切换为 {cand}"
        self.save_cfg()
        key, src = resolve_key(name, newp)
        kstat = f"已配置（{src}）" if key else ("无需" if not newp.get("requires_key", True) else "未设置")
        self.out(f"已切换到服务商：{name}（{newp.get('label', '')}）· 模型：{cfg['model']}{note} · API Key：{kstat}")
        if name == "local":
            self.out(f"本地反代地址：{newp.get('base_url', '')}（用 /provider url <base_url> 修改；"
                     f"请求自动直连、默认无需 Key）")

    def _provider_add(self, parts: List[str]) -> None:
        cfg = self.cfg
        providers = cfg["providers"]
        if len(parts) < 2:
            self.err("用法：/provider add <名称> <base_url> [openai|anthropic|gemini] [模型]")
            return
        name = parts[0].lower()
        rest = parts[2:]
        protocol = "openai"
        model = ""
        if rest and rest[0].lower() in ("openai", "anthropic", "gemini"):
            protocol = rest[0].lower()
            if len(rest) > 1:
                model = rest[1]
        elif rest:
            model = rest[0]
        if not re.fullmatch(r"[a-z0-9_-]{1,24}", name):
            self.err("名称只能用字母、数字、下划线、连字符（1~24 个字符）。")
            return
        if name == "local" and "local" in providers:
            # 内置本地反代占位条目：/provider add local <地址> ... 等价于重新配置本地反代
            self._configure_local_provider(parts[1:])
            return
        if name in providers:
            self.err(f"服务商已存在：{name}。如需修改请直接编辑 {config_path()}。")
            return
        base_url, verr = validate_base_url(parts[1])
        if verr:
            self.err(verr + "。")
            return
        entry = make_custom_provider_entry(name, base_url, protocol, model)
        local = is_local_base_url(base_url)
        providers[name] = entry
        eph = cfg.get("_ephemeral") or {}
        cfg["provider"] = name
        eph.pop("provider", None)
        if model:
            cfg["model"] = model
            eph.pop("model", None)
        self.save_cfg()
        self.out(f"已添加并切换到服务商：{name}（{entry['label']} · {protocol} · {base_url}）")
        if model:
            self.out(f"模型：{model}")
        else:
            self.out(f"请用 /model <模型名> 指定 {name} 的模型。")
        if local:
            self.out("已识别为本地反代 API：默认无需 Key（如反代要求鉴权仍可用 /apikey <你的Key> 设置），"
                     "请求自动直连、不走代理；改地址可用 /provider url <base_url>。")
        else:
            self.out(f"下一步：/apikey <你的Key> 设置密钥（也可用环境变量 {entry['env_key']}）。")

    def _configure_local_provider(self, parts: List[str]) -> None:
        cfg = self.cfg
        providers = cfg["providers"]
        if not parts:
            self.err("用法：/provider local <base_url> [openai|anthropic|gemini] [模型]")
            return
        base_url, verr = validate_base_url(parts[0])
        if verr:
            self.err(verr + "。")
            return
        rest = parts[1:]
        protocol = "openai"
        model = ""
        if rest and rest[0].lower() in ("openai", "anthropic", "gemini"):
            protocol = rest[0].lower()
            if len(rest) > 1:
                model = rest[1]
        elif rest:
            model = rest[0]
        spec = BUILTIN_PROVIDERS["local"]
        p = providers.get("local")
        if not isinstance(p, dict):
            p = provider_from_spec("local", spec)
            providers["local"] = p
        p["label"] = spec["label"]
        p["protocol"] = protocol
        p["base_url"] = base_url
        p["requires_key"] = False
        p["builtin"] = True
        if model:
            p["default_model"] = model
            p["models"] = [model]
        eph = cfg.get("_ephemeral") or {}
        cfg["provider"] = "local"
        eph.pop("provider", None)
        if model:
            cfg["model"] = model
            eph.pop("model", None)
        self.save_cfg()
        self.out(f"已配置并切换到本地反代 API（local · {protocol} · {base_url}）· 模型：{cfg['model']}")
        self.out("默认无需 Key（如反代要求鉴权可用 /apikey <你的Key>），请求直连不走代理；"
                 "改地址用 /provider url <base_url>，改模型用 /model <模型名>；"
                 "思考强度档位仍尝试从该服务 /models 获取，若未提供会明确提示。")

    def _provider_url(self, parts: List[str]) -> None:
        if not parts:
            self.err("用法：/provider url <base_url>")
            return
        url, verr = validate_base_url(parts[0])
        if verr:
            self.err(verr + "。")
            return
        name, p = self.current_provider()
        p["base_url"] = url
        local = is_local_base_url(url)
        p["requires_key"] = False if name in ("local", "ollama") else (not local)
        self.save_cfg()
        self.out(f"已更新服务商 {name} 的 base_url：{url}")
        if local:
            self.out("当前为本地反代/本地服务地址：请求会直连并默认无需 Key（仍可用 /apikey 设置鉴权）；用 /model <模型名> 指定模型。")

    def _provider_del(self, parts: List[str]) -> None:
        cfg = self.cfg
        providers = cfg["providers"]
        if not parts:
            self.err("用法：/provider del <名称>")
            return
        name = parts[0].lower()
        if name not in providers:
            self.err(f"未知服务商：{name}")
            return
        p = providers[name]
        if p.get("builtin"):
            self.err("内置服务商不能删除；可以直接修改配置文件里的 base_url / 模型。")
            return
        if name == cfg["provider"]:
            self.err("不能删除当前正在使用的服务商，请先 /provider 切换到其他服务商。")
            return
        providers.pop(name)
        self.save_cfg()
        self.out(f"已删除自定义服务商：{name}")

    def cmd_apikey(self, arg: str) -> None:
        name, p = self.current_provider()
        env = p.get("env_key") or ""
        if not arg:
            key, src = resolve_key(name, p)
            if key:
                self.out(f"{name} 的 API Key：{mask_key(key)}（来源：{src}）")
            elif not p.get("requires_key", True):
                self.out(f"{name} 无需 API Key。")
            else:
                self.out(f"{name} 的 API Key：未设置")
                self.out("设置方法：/apikey <key>" + (f"，或设置环境变量 {env}" if env else ""))
            return
        if arg.lower() in ("-c", "clear", "off"):
            p["api_key"] = ""
            p.pop("_cli_key", None)
            self.save_cfg()
            extra = ""
            if env and os.environ.get(env, "").strip():
                extra = f"（注意环境变量 {env} 仍然存在，仍会生效）"
            self.out("已清除配置文件中的 API Key" + extra + "。")
            return
        key = arg.strip().strip('"').strip("'").strip()
        if not key:
            self.err("用法：/apikey <key> 或 /apikey -c")
            return
        p["api_key"] = key
        p.pop("_cli_key", None)
        self.save_cfg()
        self.out(f"已保存 {name} 的 API Key：{mask_key(key)}")
        if env and os.environ.get(env, "").strip():
            self.out(f"提示：环境变量 {env} 也存在；配置文件中的 Key 优先。")

    def cmd_save(self, arg: str) -> None:
        name = arg.strip() if arg.strip() else ""
        # 已保存过的会话写回它所在的聊天文件；新会话写入“当前写入”聊天文件
        target_it = None
        if self.state.get("saved_path") is not None and self.state.get("saved_sid"):
            for it in list_sessions():
                if (same_fs_path(it["path"], self.state["saved_path"])
                        and it["sid"] == self.state["saved_sid"]):
                    target_it = it
                    break
        if target_it is not None:
            path = Path(target_it["path"])
            in_container = bool(target_it.get("in_container", True))
            sid = target_it["sid"]
            if not name:
                name = target_it["name"]
        else:
            path = active_chat_file()
            in_container = True
            name = name or ("chat-" + datetime.now().strftime("%Y%m%d-%H%M%S"))
            sid = unique_session_id(sanitize_session_name(name))
        if name != (target_it["name"] if target_it is not None else None):
            for it in list_sessions():
                if it["name"] == name and (target_it is None or it["uid"] != target_it["uid"]):
                    self.err(f"已存在同名会话：{name}（请换个名称，避免 /load 混淆）")
                    return
        payload = session_payload(name, self.state["messages"], self.state.get("created"), sid=sid)
        try:
            store_session_data(payload, path, in_container)
        except (OSError, ValueError) as e:
            self.err(f"保存失败：{e}")
            return
        self.state["saved_name"] = name
        self.state["saved_sid"] = sid
        self.state["saved_path"] = path
        self.state["saved_in_container"] = in_container
        self.out(f"已保存会话：{name}（{len(payload['messages'])} 条消息）")
        try:
            total = len(read_chat_file(path)) if in_container else 1
        except Exception:
            total = 1
        self.out(f"聊天文件：{path}（该文件共 {total} 段对话）")

    def cmd_sessions(self, arg: str) -> None:
        items = list_sessions()
        if not items:
            self.out(f"当前聊天文件：{active_chat_file()}（与 aichat.py 同目录时为默认文件；行模式用 /save 保存对话）")
            self.out("还没有已保存的会话。用 /save 保存到当前写入聊天文件；管理存放位置：/store")
            return
        lines = ["已保存的会话（跨所有聊天文件，按时间倒序）："]
        for i, it in enumerate(items, 1):
            turns = it["turns"] if it["turns"] >= 0 else "?"
            cur = "*" if (it["sid"] == self.state.get("saved_sid")
                          and self.state.get("saved_path") is not None
                          and same_fs_path(it["path"], self.state["saved_path"])) else " "
            lines.append(f" {cur}[{i}] {it['name']} · {turns} 条消息 · {it['updated']} · {it['path']}")
        lines.append("用 /load <序号|名称> 载入；/store 管理聊天文件与存放位置。")
        self.out("\n".join(lines))

    def cmd_load(self, arg: str) -> None:
        if not arg:
            self.cmd_sessions("")
            return
        target = find_session_item(arg)
        if target is None:
            self.err(f"找不到会话：{arg}（用 /sessions 查看可用列表）")
            return
        try:
            conv = read_session_conversation(target)
        except Exception as e:
            self.err(f"读取会话失败：{e}")
            return
        if not conv:
            self.err(f"找不到会话：{arg}")
            return
        msgs = compact_session_messages(conv.get("messages"))
        self.state = self.new_state()
        self.state["messages"] = msgs
        turns = sum(1 for m in msgs if m.get("role") == "assistant")
        self.state["usage"] = {"turns": turns}
        self.state["created"] = str(conv.get("created") or now_iso())
        self.state["saved_name"] = target["name"]
        self.state["saved_sid"] = target["sid"]
        self.state["saved_path"] = Path(target["path"])
        self.state["saved_in_container"] = bool(target.get("in_container", True))
        self.out(f"已载入会话：{target['name']}（{len(msgs)} 条消息）")

    def cmd_store(self, arg: str) -> None:
        arg = (arg or "").strip()
        if not arg:
            self.out("\n".join(storage_summary_lines()))
            self.out("\n常用：/store add <路径> · /store use <序号> · /store set <路径1;路径2> · "
                     "/store rm <序号> · /store merge [目标] · /store default · /store help")
            return
        parts = arg.split(None, 1)
        sub = parts[0].lower()
        rest = parts[1].strip() if len(parts) > 1 else ""
        ok, msg = True, ""
        if sub in ("help", "?", "h"):
            print(STORE_HELP_TEXT_EN if ui_lang() == "en" else STORE_HELP_TEXT)
            return
        elif sub == "add":
            ok, msg = storage_add_paths(rest)
        elif sub == "use":
            ok, msg = storage_use_target(rest)
        elif sub == "set":
            ok, msg = storage_set_targets(rest)
        elif sub in ("rm", "del", "remove"):
            ok, msg = storage_remove_target(rest)
        elif sub in ("default", "reset"):
            ok, msg = storage_reset_default()
        elif sub == "merge":
            ok, msg = storage_merge_to(rest)
        elif sub == "legacy":
            v = None
            if rest.lower() in ("on", "1", "true", "开"):
                v = True
            elif rest.lower() in ("off", "0", "false", "关"):
                v = False
            self.out(storage_set_legacy(v))
            return
        elif sub == "open":
            files = storage_chat_files()
            chosen = None
            if rest.isdigit() and 1 <= int(rest) <= len(files):
                chosen = files[int(rest) - 1]
            elif rest:
                rp = resolve_chat_file_path(rest)
                for f in files:
                    if same_fs_path(f, rp):
                        chosen = f
                        break
            if chosen is None:
                self.out("用法：/store open <聊天文件序号|路径>（序号见 /store 列表）")
                return
            try:
                convs = read_chat_file(chosen)
            except (OSError, ValueError) as e:
                self.err(f"读取失败：{e}")
                return
            if not convs:
                self.out(f"聊天文件 {chosen} 中暂无对话。")
                return
            lines = [f"聊天文件 {chosen}（共 {len(convs)} 段对话）："]
            for c in convs:
                lines.append(f"  - {c['name']} · {len(c['messages'])} 条消息 · {c['updated']}")
            self.out("\n".join(lines))
            return
        else:
            self.out(STORE_HELP_TEXT)
            return
        if ok:
            self.out(msg)
        else:
            self.err(msg)

    def cmd_export(self, arg: str) -> None:
        msgs = self.state["messages"]
        if not msgs:
            self.out("当前会话没有可导出的消息。")
            return
        cfg = self.cfg
        ts = datetime.now().strftime("%Y%m%d-%H%M%S")
        lines = [
            "# AI 对话记录",
            "",
            f"- 导出时间：{now_iso()}",
            f"- 服务商 / 模型：{cfg['provider']} / {cfg['model']}",
            f"- 消息数：{len(msgs)}",
            "",
        ]
        if (cfg.get("system") or "").strip():
            lines += ["**系统提示词**：", "", "> " + cfg["system"].replace("\n", "\n> "), ""]
        lines += ["---", ""]
        for m in msgs:
            if m["role"] == "user":
                lines += ["## 你", "", m.get("content", ""), ""]
            else:
                title = "## AI" + (f"（{m.get('model')}）" if m.get("model") else "")
                lines += [title, ""]
                if m.get("reasoning"):
                    lines += ["<details><summary>思考过程</summary>", "", m["reasoning"], "", "</details>", ""]
                lines += [m.get("content", ""), ""]
        content = "\n".join(lines).rstrip() + "\n"
        if arg.strip():
            path = Path(arg.strip().strip('"').strip("'")).expanduser()
            if not path.is_absolute():
                path = Path.cwd() / path
            if path.is_dir():
                path = path / f"chat-{ts}.md"
            elif path.suffix == "":
                path = path.with_name(path.name + ".md")
        else:
            d = home_dir() / "exports"
            d.mkdir(parents=True, exist_ok=True)
            path = d / f"chat-{ts}.md"
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
        except OSError as e:
            self.err(f"导出失败：{e}")
            return
        self.out(f"已导出 Markdown：{path}")

    def cmd_exit(self, arg: str) -> None:
        self.running = False
        if self.tty:
            print("再见。")


def parse_onoff(arg: str) -> Optional[bool]:
    v = arg.strip().lower()
    if v in ("on", "true", "1", "yes", "enable", "enabled"):
        return True
    if v in ("off", "false", "0", "no", "disable", "disabled"):
        return False
    return None


# ===========================================================================
# opencode 风格全屏 TUI
#   * 斜杠命令面板（输入 / 自动弹出，↑↓ 选择，Enter 执行，Tab 补全）
#   * 模型 / 服务商 / 会话选择弹窗：数字键直接选择，↑↓ + Enter 也可
#   * /help、/config、/usage 等以临时弹窗显示，关闭即消失，不写入对话记录
#   * 后台线程请求 + 流式增量刷新，Esc 随时中断
# ===========================================================================
TUI_COMMANDS: List[Tuple[str, str, str]] = [
    ("model", "[名称|序号]", "切换模型"),
    ("provider", "[名称|add|url|local|del]", "切换 / 管理服务商（含本地反代）"),
    ("new", "", "新建对话（旧对话保留）"),
    ("retry", "", "重新生成上一条回答"),
    ("undo", "[n]", "撤回最近 n 轮对话"),
    ("del", "<序号>", "删除某条消息"),
    ("history", "[序号]", "查看历史消息"),
    ("system", "[文本|-c]", "系统提示词（仅本次有效）"),
    ("save", "[名称]", "保存 / 重命名当前对话"),
    ("load", "[名称|序号]", "切换对话"),
    ("sessions", "", "对话列表（跨聊天文件切换 / 新建）"),
    ("store", "[add|use|set|rm|merge|default|open]", "聊天文件存放位置（多位置 / 多文件）"),
    ("export", "[路径]", "导出 Markdown"),
    ("usage", "", "查看 token 用量"),
    ("config", "", "查看当前配置"),
    ("temp", "[值|off]", "设置 temperature"),
    ("top_p", "[值|off]", "设置 top_p"),
    ("max", "[值|off]", "设置 max_tokens"),
    ("think", "[on|off]", "显示 / 隐藏思考过程"),
    ("effort", "[default|none|<服务端档位>]", "思考强度（档位来自服务端 /models）"),
    ("stream", "[on|off]", "流式 / 非流式输出"),
    ("skill", "[use|off|new|edit|del]", "自定义技能（手动启用）"),
    ("apikey", "[key|-c]", "设置 API Key"),
    ("lang", "[zh|en]", "界面语言"),
    ("help", "", "显示帮助"),
    ("exit", "", "退出"),
]

# 底部常驻菜单：输入框为空时用 ←→（或 ↑↓）选择、Enter 打开，无需输入斜杠命令
TUI_MENU: List[Tuple[str, str]] = [
    ("sessions", "对话"),
    ("model", "模型"),
    ("provider", "服务"),
    ("new", "新建"),
    ("params", "参数"),
    ("history", "历史"),
    ("help", "帮助"),
    ("exit", "退出"),
]

# 底部快捷设置条（常驻显示在主界面）：输入框为空时 ↑ 从底部菜单进入，←→ 选择，↓ 返回菜单，Enter 切换/打开
# 只放最常用的 3 项；温度在「参数」面板 / /temp 中调整，自定义技能用 /skill 命令或命令菜单管理
QUICK_SETTINGS: List[Tuple[str, str]] = [
    ("think", "思考过程"),
    ("effort", "思考强度"),
    ("stream", "流式输出"),
]

TUI_HELP_LINES: List[str] = [
    "键盘",
    "  Enter 发送 · Tab 补全 / 打开命令菜单 · ←→ 移动光标 · Enter 换行续写（行尾 \\）",
    "  Esc 关弹窗 / 中断生成 / 清空输入",
    "  Ctrl+C 中断或清空输入，空输入时退出 · Ctrl+D 退出",
    "  输入框为空时：←→ 在当前排选择，↑↓ 在「快捷设置条 ↔ 底部菜单」两排之间切换",
    "  空输入且焦点在底部菜单时，↓ 可翻阅输入历史（有历史时）",
    "",
    "菜单操作（无需输入斜杠命令）",
    "  底部菜单：对话 / 模型 / 服务 / 新建 / 参数 / 历史 / 帮助 / 退出",
    "  ←→ 选择菜单项或快捷项 · ↑ 从菜单进入上方快捷设置条 · ↓ 从快捷设置条返回菜单",
    "  输入框为空时按 Tab：打开全部命令菜单，↑↓ 选择，Enter 执行",
    "  弹窗中：↑↓ 选择 · 数字键 1~9 直选 · Enter 确认 · Esc 关闭",
    "",
    "快捷设置（常驻底部，无需命令，仅本次运行有效）",
    "  快捷设置条：思考过程:开 │ 思考强度:默认 │ 流式输出:开",
    "  ←→ 选择快捷项 · Enter 切换（思考过程/流式输出）或打开选择弹窗（思考强度）· ↓ / Esc 返回底部菜单",
    "  思考强度档位（supported_levels / default_level）实时向服务端 /models 元数据获取，不本地写死；",
    "  选择「默认」不发送 reasoning_effort（用服务端默认），「关」发送 none 关闭思考",
    "  温度不在快捷条显示：在「参数」面板或 /temp 中调整；自定义技能用 /skill 命令管理",
    "",
    "自定义技能（全部自定义、手动启用，绝不自动使用）",
    "  技能 = 名称 + 指令；保存在 skills 目录；没有任何内置技能，也不会自动选择或自动触发",
    "  /skill（或 /skills）打开技能列表：↑↓ 选择、数字键直选、Enter 手动启用；列表里可新建/编辑/删除",
    "  /skill use <名称|序号> 手动启用 · /skill off 停用",
    "  /skill new <名称> <指令> · /skill edit <名称> <新指令> · /skill del <名称|序号>",
    "  启用后才会把技能指令附在系统提示词后；/new、/load、重启后自动停用（不会写入会话或配置）",
    "",
    "对话",
    "  /new 新建对话（自动保留旧对话、停用技能）· /retry 重新生成 · /undo [n] 撤回 · /del <序号> 删除",
    "  /history [序号] 查看 · /system [文本|-c] 系统提示词（仅本次运行有效）",
    "  /sessions 或 /load 打开对话列表：数字键 / 方向键 + Enter 切换或新建（跨所有聊天文件）",
    "",
    "聊天存储 /store（独立功能：多位置 / 多聊天文件，每个聊天文件含多段对话）",
    "  /store 打开存储管理菜单（↑↓ / 数字键 + Enter 操作）：添加位置、切换当前写入文件、合并、恢复默认",
    "  /store add <路径[;路径2]>  添加位置（.json 结尾 = 聊天文件；其它 = 目录，用其中 chats.json）",
    "  /store use <序号|路径> 切换新对话写入文件 · /store set <路径1;路径2> 替换列表",
    "  /store rm <序号|路径> 从列表移除（不删磁盘文件）· /store merge [目标] 合并对话（去重不删源文件）",
    "  /store default 恢复默认 · /store legacy on|off 旧会话目录兼容开关 · /store open <序号> 查看单文件对话",
    "  默认聊天文件固定为 aichat.py 同目录的 chats.json（启动即创建，默认记录集中存于这一个文件；位置索引存 storage.json）",
    "  AICHAT_HOME 只改配置目录不改默认聊天文件；旧版 ~/.aichat/sessions 目录默认不混入列表（可用 /store legacy on 查看）",
    "",
    "模型与参数",
    "  /model [名称|序号]  切换模型（弹窗中数字键直选）",
    "  /model fetch  实时向服务端拉取聊天模型列表（支持 OpenAI / Claude / Gemini / Grok / 本地反代等）",
    "  外模预设：openai（GPT-6/5）/ anthropic（Claude）/ gemini / xai（Grok）/ mistral / groq / together / azure / openrouter",
    "  GPT-5/6 自动用 max_completion_tokens 并省略 temperature；Claude 用 adaptive thinking + output_config.effort；Gemini 用 thinkingLevel",
    "  /provider [名称]  切换服务商（弹窗中数字键直选）",
    "  /temp /top_p /max [值|off]  采样参数（off = API 默认，仅本次运行有效）",
    "  /effort [default|none|<服务端档位>]  思考强度（向服务端 /models 获取档位；不带参数打开选择弹窗）",
    "  /think /stream [on|off]  思考过程显示 / 流式输出（仅本次运行有效）",
    "  也可从底部「参数」菜单用方向键 + Enter 修改以上所有项",
    "",
    "会话与其他",
    "  /save [名称] 保存或重命名当前对话（写回所在聊天文件） · /export [路径.md] 导出 Markdown",
    "  /usage · /config · /apikey [key|-c] · /help · /exit",
    "  /provider add <名称> <base_url> [openai|anthropic|gemini] [模型]",
    "  本地反代 API（非 Ollama）：/provider local <base_url> [openai|anthropic|gemini] [模型]",
    "    例：/provider local http://127.0.0.1:8080/v1 deepseek-chat",
    "  改当前服务商地址：/provider url <base_url>；localhost/127.0.0.1/内网地址自动直连且默认无需 Key",
    "",
    "保存策略",
    "  config.json 只保存服务商 / API Key / 模型 / 超时",
    "  系统提示词、采样参数、思考强度、/think、/stream、当前技能仅本次运行有效，不写入配置或会话",
    "  技能定义单独保存在 ~/.aichat/skills/，只有你手动启用时才随请求发送",
    "  对话自动写入聊天文件（每个聊天文件可含多段对话，只存聊天正文）；帮助/弹窗/用量/思考过程不落盘",
    "  聊天存放位置列表单独保存在 storage.json（用 /store 管理），不写入只存连接身份的 config.json",
]

TUI_MODEL_NOTES = {
    "deepseek-chat": "通用对话",
    "deepseek-reasoner": "深度思考（显示思维链）",
    "gpt-6-luna": "极速低价 · 支持思考开关",
    "gpt-6.1-terra": "均衡推理与速度",
    "gpt-6.2-sol": "日常主力旗舰",
    "gpt-6.3-astra": "复杂推理旗舰",
    "gpt-5.5": "GPT-5 旗舰",
    "gpt-5.4": "均衡推理与速度",
    "gpt-5.4-mini": "轻量推理",
    "o4-mini": "o 系推理模型",
    "gpt-4o": "多模态通用",
    "gpt-4o-mini": "轻量快速多模态",
    "claude-sonnet-4-6": "Claude 均衡主力",
    "claude-opus-4-7": "Claude 最强推理",
    "claude-opus-4-6": "Claude 最强推理",
    "claude-haiku-4-5": "Claude 轻量高速",
    "gemini-3.8-flash": "Gemini 快速主力",
    "gemini-3.5-flash-lite": "Gemini 超轻量",
    "gemini-3.1-pro-preview": "Gemini 预览旗舰",
    "gemini-4-argon": "复杂推理旗舰",
    "grok-4.7": "Grok 旗舰推理",
    "grok-4.20-reasoning": "Grok 快速推理",
    "grok-4.20-non-reasoning": "Grok 快速推理",
    "mistral-small-latest": "Mistral 快速小模型",
    "mistral-large-latest": "Mistral 旗舰大模型",
    "mistral-large-4-0": "Mistral 旗舰大模型",
    "magistral-small-latest": "Mistral 推理模型",
    "magistral-medium-latest": "Mistral 推理模型",
    "openai/gpt-oss-120b": "超高速开源推理",
    "openai/gpt-oss-20b": "超高速轻量模型",
    "llama-3.3-70b-versatile": "Llama 开源通用",
    "llama-3.1-8b-instant": "超高速轻量模型",
    "meta-llama/Llama-3.3-70B-Instruct-Turbo": "Llama 开源通用",
}
SPIN_FRAMES = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"]


_LEGACY_CONSOLE_ENCODINGS = {936: "gbk", 950: "big5", 932: "cp932", 949: "cp949"}
_LEGACY_SCREEN_PROBED = False
_LEGACY_SCREEN_ENCODING: Optional[str] = None
_LEGACY_AMBIG_CACHE: Dict[str, bool] = {}


def _legacy_screen_encoding() -> Optional[str]:
    """旧版 Windows 控制台（conhost，非 Windows Terminal）在中文等 CJK 代码页下，
    会把“· ↑ ↓ ← → … “ ” — × ★”等东亚歧义宽度字符按 2 列显示（框线/方块字符仍为 1 列）。
    这里探测当前控制台是否属于这种情况；探测结果在进程内缓存。"""
    global _LEGACY_SCREEN_PROBED, _LEGACY_SCREEN_ENCODING
    if _LEGACY_SCREEN_PROBED:
        return _LEGACY_SCREEN_ENCODING
    _LEGACY_SCREEN_PROBED = True
    _LEGACY_SCREEN_ENCODING = None
    if os.name != "nt":
        return None
    try:
        if not sys.stdout.isatty():
            return None
        if os.environ.get("WT_SESSION") or os.environ.get("TERM_PROGRAM"):
            return None  # Windows Terminal / VS Code 等现代终端按标准 Unicode 宽度
        import ctypes
        cp = int(ctypes.windll.kernel32.GetConsoleOutputCP())
        enc = _LEGACY_CONSOLE_ENCODINGS.get(cp)
        if enc is None and cp == 65001:
            # UTF-8 代码页（chcp 65001）下，若系统区域设置仍是东亚 CJK（如简体中文 GBK 936），
            # 经典 conhost 仍把 · … ← → ↑ ↓ ↔ “ ” — × 等东亚歧义字符按 2 列显示（实测逐字符光标验证）。
            try:
                acp = int(ctypes.windll.kernel32.GetACP())
                enc = _LEGACY_CONSOLE_ENCODINGS.get(acp)
            except Exception:
                enc = None
        _LEGACY_SCREEN_ENCODING = enc
    except Exception:
        _LEGACY_SCREEN_ENCODING = None
    return _LEGACY_SCREEN_ENCODING


def _legacy_ambiguous_is_wide(ch: str) -> bool:
    v = _LEGACY_AMBIG_CACHE.get(ch)
    if v is not None:
        return v
    enc = _legacy_screen_encoding()
    if not enc:
        return False
    o = ord(ch)
    if 0x2500 <= o <= 0x259F:
        # 框线、制表符、方块元素在旧控制台里按 1 列显示（已实测）
        v = False
    else:
        try:
            v = len(ch.encode(enc)) == 2
        except UnicodeEncodeError:
            # GBK/Big5 未收录的东亚歧义字符（如 ↔），conhost 在东亚系统区域下用后备字体按 2 列渲染
            v = unicodedata.east_asian_width(ch) == "A"
        except Exception:
            v = False
    _LEGACY_AMBIG_CACHE[ch] = v
    return v


def char_width(ch: str) -> int:
    if ch == "\t":
        return 4
    o = ord(ch)
    if o < 32 or o == 0x7F:
        return 0
    if unicodedata.combining(ch):
        return 0
    eaw = unicodedata.east_asian_width(ch)
    if eaw in ("W", "F"):
        return 2
    if eaw == "A" and _legacy_screen_encoding() and _legacy_ambiguous_is_wide(ch):
        return 2
    return 1


def display_width(s: str) -> int:
    return sum(char_width(c) for c in s)


def _wrap_tokens(para: str) -> List[str]:
    """把一段文字切成换行单元：连续 ASCII 非空白字符作为一个词，其余字符各自成单元。"""
    tokens: List[str] = []
    buf = ""
    for ch in para:
        if 32 < ord(ch) < 127 and ch != " ":
            buf += ch
        else:
            if buf:
                tokens.append(buf)
                buf = ""
            tokens.append(ch)
    if buf:
        tokens.append(buf)
    return tokens


def wrap_display(text: str, width: int) -> List[str]:
    width = max(4, int(width))
    text = (text or "").replace("\r\n", "\n").replace("\r", "\n").replace("\t", "    ")
    out: List[str] = []
    for para in text.split("\n"):
        if para == "":
            out.append("")
            continue
        cur = ""
        curw = 0
        for tok in _wrap_tokens(para):
            tw = display_width(tok)
            if curw + tw <= width:
                cur += tok
                curw += tw
                continue
            if tok == " ":
                out.append(cur.rstrip())
                cur = ""
                curw = 0
                continue
            if tw <= width:
                out.append(cur.rstrip())
                cur = tok
                curw = tw
                continue
            # 超长英文词 / URL：按字符拆开
            for ch in tok:
                cw = char_width(ch)
                if curw + cw > width and cur:
                    out.append(cur.rstrip())
                    cur = ""
                    curw = 0
                if cw > width:
                    continue
                cur += ch
                curw += cw
        out.append(cur.rstrip())
    return out


def truncate_display(s: str, width: int, ellipsis: str = "…") -> str:
    s = str(s)
    if width <= 0:
        return ""
    if display_width(s) <= width:
        return s
    ew = display_width(ellipsis)
    if width <= ew:
        return ellipsis[:width]
    limit = width - ew
    cur = ""
    curw = 0
    for ch in s:
        w = char_width(ch)
        if curw + w > limit:
            break
        cur += ch
        curw += w
    return cur + ellipsis


def pad_display(s: str, width: int, fill: str = " ") -> str:
    s = str(s)
    w = display_width(s)
    if w >= width:
        return s
    return s + fill * (width - w)


def fit_input(text: str, cursor: int, width: int) -> Tuple[str, int]:
    """单行输入的水平滚动：返回 (可见文本, 光标在可见区的显示列)。"""
    width = max(4, int(width))
    cursor = max(0, min(cursor, len(text)))
    total_w = display_width(text)
    if total_w <= width:
        return text, display_width(text[:cursor])
    avail_left = width - 1
    start = cursor
    w = 0
    while start > 0:
        cw = char_width(text[start - 1])
        if w + cw > avail_left:
            break
        w += cw
        start -= 1
    end = start
    w = 0
    while end < len(text):
        cw = char_width(text[end])
        if w + cw > width:
            break
        w += cw
        end += 1
    vis = text[start:end]
    cur_w = display_width(text[start:cursor])
    return vis, cur_w


# ------------------------------ 键盘输入线程 ------------------------------
_WIN_SPECIAL = {
    "H": "UP", "P": "DOWN", "K": "LEFT", "M": "RIGHT",
    "G": "HOME", "O": "END", "I": "PGUP", "Q": "PGDN",
    "S": "DELETE", "R": "INSERT",
}


def _translate_control(ch: str):
    if not ch:
        return None
    if ch in ("\r", "\n"):
        return ("key", "ENTER")
    if ch == "\x1b":
        return ("key", "ESC")
    if ch == "\x03":
        return ("key", "CTRL_C")
    if ch == "\x04":
        return ("key", "CTRL_D")
    if ch in ("\b", "\x7f"):
        return ("key", "BACKSPACE")
    if ch == "\t":
        return ("key", "TAB")
    if ch == "\x15":
        return ("key", "CTRL_U")
    if ord(ch[0]) < 32:
        return None
    return ("char", ch)


class _WinKeyReader(threading.Thread):
    daemon = True

    def __init__(self, q: "queue.Queue"):
        super().__init__()
        self.q = q

    def run(self):
        try:
            import msvcrt
        except ImportError:
            return
        while True:
            try:
                ch = msvcrt.getwch()
            except Exception:
                return
            if ch in ("\x00", "\xe0"):
                try:
                    code = msvcrt.getwch()
                except Exception:
                    return
                name = _WIN_SPECIAL.get(code)
                if name:
                    self.q.put(("input", ("key", name)))
                continue
            ev = _translate_control(ch)
            if ev:
                self.q.put(("input", ev))


class _PosixKeyReader(threading.Thread):
    daemon = True

    def __init__(self, q: "queue.Queue"):
        super().__init__()
        self.q = q

    def run(self):
        try:
            import codecs
            import select
            import termios
            import tty
        except Exception:
            return
        fd = sys.stdin.fileno()
        old = termios.tcgetattr(fd)
        try:
            tty.setraw(fd)
        except Exception:
            return
        decoder = codecs.getincrementaldecoder("utf-8")("replace")
        try:
            while True:
                b = os.read(fd, 1)
                if not b:
                    break
                if b == b"\x1b":
                    rest = b""
                    while select.select([fd], [], [], 0.03)[0] and len(rest) < 8:
                        rest += os.read(fd, 1)
                    if rest.startswith(b"["):
                        seq = rest.decode("ascii", "ignore")
                        mp = {"[A": "UP", "[B": "DOWN", "[C": "RIGHT", "[D": "LEFT",
                              "[H": "HOME", "[F": "END", "[5~": "PGUP", "[6~": "PGDN", "[3~": "DELETE"}
                        key = mp.get(seq)
                        if key is None and seq:
                            key = {"A": "UP", "B": "DOWN", "C": "RIGHT", "D": "LEFT",
                                   "H": "HOME", "F": "END"}.get(seq[-1])
                        if key:
                            self.q.put(("input", ("key", key)))
                    else:
                        self.q.put(("input", ("key", "ESC")))
                    continue
                if b[0] < 0x80:
                    ev = _translate_control(b.decode("ascii"))
                    if ev:
                        self.q.put(("input", ev))
                else:
                    s = decoder.decode(b)
                    if s:
                        self.q.put(("input", ("char", s)))
        finally:
            try:
                termios.tcsetattr(fd, termios.TCSADRAIN, old)
            except Exception:
                pass


def start_key_reader(q: "queue.Queue") -> threading.Thread:
    reader = _PosixKeyReader(q) if os.name != "nt" else _WinKeyReader(q)
    reader.start()
    return reader


def _win_disable_quick_edit():
    """进入 TUI 时关闭控制台“快速编辑”模式，避免点击窗口导致输出冻结；返回用于恢复的句柄。"""
    if os.name != "nt":
        return None
    try:
        import ctypes
        k32 = ctypes.windll.kernel32
        h = k32.GetStdHandle(-10)  # STD_INPUT_HANDLE
        mode = ctypes.c_uint32()
        if not k32.GetConsoleMode(h, ctypes.byref(mode)):
            return None
        old = mode.value
        # 关闭 ENABLE_QUICK_EDIT_MODE(0x40)，同时打开 ENABLE_EXTENDED_FLAGS(0x80)
        new = (old & ~0x0040) | 0x0080
        if new != old:
            k32.SetConsoleMode(h, new)
        return (h, old)
    except Exception:
        return None


def _win_restore_console(tok) -> None:
    if not tok:
        return
    try:
        import ctypes
        ctypes.windll.kernel32.SetConsoleMode(tok[0], tok[1])
    except Exception:
        pass


class TuiApp:
    def __init__(self, cfg: Dict[str, Any], args: argparse.Namespace,
                 opener: urllib.request.OpenerDirector, *,
                 tty_io: bool = True,
                 size_fn: Optional[Callable[[], Tuple[int, int]]] = None):
        self.cfg = cfg
        self.args = args
        self.opener = opener
        self.tty_io = tty_io
        self.size_fn = size_fn or (lambda: shutil.get_terminal_size((100, 30)))
        self.pal = Palette(True)
        self.q: "queue.Queue" = queue.Queue()
        self.items: List[Dict[str, Any]] = []
        self.usage: Dict[str, Any] = {"turns": 0}
        self.created = now_iso()
        self.input = ""
        self.cursor = 0
        self.hist: List[str] = []
        self.hist_pos: Optional[int] = None
        self.hist_draft = ""
        self.modal: Optional[Dict[str, Any]] = None
        self.pal_idx = 0
        self.toast = ""
        self.toast_until = 0.0
        self.busy = False
        self.rid = 0
        self.pending: Optional[Dict[str, Any]] = None
        self.cancel_evt = threading.Event()
        self.gen_started = 0.0
        self.scroll = 0
        self.running = True
        self.dirty = True
        self._cache_key: Optional[Tuple[Any, ...]] = None
        self._cache_lines: List[List[Tuple[str, str]]] = []
        self.last_render = 0.0
        self.last_tick = 0.0
        self.last_size_check = 0.0
        self._size_cache: Optional[Tuple[int, int]] = None
        self.sid: Optional[str] = None          # 当前对话 id，未发消息前为 None
        self.session_title = ""                 # 当前对话标题
        self.conv_path: Optional[Path] = None   # 当前对话所在的聊天文件（多对话容器或旧版单文件）
        self.conv_in_container: bool = True     # True = 多对话聊天文件中的一段；False = 旧版单文件
        self.menu_idx = 0                       # 底部菜单当前选中项
        self.focus_idx = len(QUICK_SETTINGS)    # 0..Q-1 快捷设置行，Q.. 为底部菜单行（默认「对话」）
        self._effort_meta_cache: Dict[Any, Any] = {}  # 服务端 /models 返回的思考强度档位缓存
        self.active_skill: Optional[Dict[str, Any]] = None  # 手动启用的自定义技能；绝不自动选择
        cli_skill = cfg.get("_cli_skill")
        if isinstance(cli_skill, dict):
            self.active_skill = copy.deepcopy(cli_skill)
        self._resume_latest()

    # ------------------------- 基础 -------------------------
    def size(self) -> Tuple[int, int]:
        try:
            s = self.size_fn()
            cols, rows = int(s[0]), int(s[1])
        except Exception:
            cols, rows = 100, 30
        return max(34, cols), max(10, rows)

    def toast_msg(self, msg: str, secs: float = 4.0) -> None:
        self.toast = tr_ui(msg)
        self.toast_until = time.time() + secs
        self.dirty = True

    def _style(self, style: str, text: str) -> str:
        if not text:
            return ""
        if style in ("dim", "meta", "reason"):
            return self.pal.dim(text)
        if style == "user_hdr":
            return self.pal.cyan_bold(text)
        if style == "ai_hdr":
            return self.pal.green_bold(text)
        if style == "error":
            return self.pal.red(text)
        if style == "accent":
            return self.pal.yellow(text)
        if style == "bold":
            return self.pal.bold(text)
        if style == "selected":
            return ("\x1b[7;36m" + text + "\x1b[0m") if self.pal.enabled else text
        return text

    # ------------------------- 配置 / 会话 -------------------------
    def clear_ephemeral(self, *keys: str) -> None:
        eph = self.cfg.get("_ephemeral")
        if isinstance(eph, dict):
            for k in keys:
                eph.pop(k, None)

    def set_cfg(self, key: str, value: Any) -> None:
        self.cfg[key] = value
        self.clear_ephemeral(key)

    def save_cfg(self) -> None:
        data = copy.deepcopy(self.cfg)
        eph = data.pop("_ephemeral", None) or {}
        for k, v in eph.items():
            data[k] = v
        for prov in (data.get("providers") or {}).values():
            if not isinstance(prov, dict):
                continue
            prov.pop("_cli_key", None)
            pe = prov.pop("_ephemeral", None) or {}
            for k, v in pe.items():
                prov[k] = v
        try:
            save_config(data)
        except OSError as e:
            self.toast_msg(f"写入配置失败：{e}")

    def current_provider(self) -> Tuple[str, Dict[str, Any]]:
        name = self.cfg["provider"]
        p = self.cfg["providers"].get(name)
        if not isinstance(p, dict):
            name = "deepseek"
            p = self.cfg["providers"]["deepseek"]
            self.cfg["provider"] = name
        return name, p

    def chat_items(self) -> List[Tuple[int, Dict[str, Any]]]:
        return [(i, m) for i, m in enumerate(self.items) if m.get("role") in ("user", "assistant")]

    def api_messages(self) -> List[Dict[str, str]]:
        return [{"role": m["role"], "content": m.get("content") or ""}
                for m in self.items if m.get("role") in ("user", "assistant")]

    def session_data(self, name: Optional[str] = None, sid: Optional[str] = None) -> Dict[str, Any]:
        """会话只保存聊天正文（role/content/ts）；用量、系统提示词等运行时状态不落盘。"""
        chat = [m for _, m in self.chat_items()]
        return session_payload(name or self.session_title or self.sid or "新对话", chat,
                               self.created, sid=sid or self.sid)

    def _resume_latest(self) -> None:
        """启动时恢复最近一段有内容的对话；其它对话保留在「对话」列表里可随时切换。"""
        for it in list_sessions():
            if int(it.get("turns", 0)) <= 0:
                continue
            try:
                conv = read_session_conversation(it)
            except Exception:
                continue
            if not conv:
                continue
            msgs = compact_session_messages(conv.get("messages"))
            if not msgs:
                continue
            self.items = msgs
            self.sid = it["sid"]
            self.session_title = str(conv.get("name") or it["name"] or it["sid"])
            self.created = str(conv.get("created") or now_iso())
            self.conv_path = Path(it["path"])
            self.conv_in_container = bool(it.get("in_container", True))
            self.usage = {"turns": sum(1 for m in msgs if m.get("role") == "assistant")}
            self.toast_msg(f"已恢复上次对话：{self.session_title}（{len(msgs)} 条消息 · ←→ 选「对话」切换）", 3.5)
            return

    def _allocate_session(self, title: str) -> Tuple[str, str]:
        """为自动命名的新对话分配在全部聊天文件中唯一的 id 与显示名称。"""
        items = list_sessions()
        used_ids = {it["sid"] for it in items}
        used_names = {it["name"] for it in items}
        base = sanitize_session_name(title)
        sid = base
        n = 2
        while sid in used_ids:
            sid = base[:55] + f"-{n}"
            n += 1
        disp = title
        k = 2
        while disp in used_names:
            disp = f"{title} ({k})"
            k += 1
        return sid, disp

    def _persist_session(self) -> None:
        """把当前对话写回它所在的聊天文件（新对话写入当前写入聊天文件；只写聊天正文，不写 help/用量/配置）。"""
        chat = [m for _, m in self.chat_items()]
        if not chat:
            if self.sid and self.conv_path is not None:
                delete_stored_conversation(self.conv_path, self.sid, self.conv_in_container)
            self.sid = None
            self.session_title = ""
            self.conv_path = None
            self.conv_in_container = True
            return
        if not self.sid:
            first_user = next((str(m.get("content") or "") for m in chat if m.get("role") == "user"), "")
            title = derive_title(first_user)
            self.sid, self.session_title = self._allocate_session(title)
        if self.conv_path is None:
            self.conv_path = active_chat_file()
            self.conv_in_container = True
        data = self.session_data(self.session_title, self.sid)
        try:
            store_session_data(data, self.conv_path, self.conv_in_container)
        except (OSError, ValueError) as e:
            self.toast_msg(f"保存对话失败：{e}")

    # ------------------------- 事件 / 键盘 -------------------------
    def on_event(self, ev: Any) -> None:
        kind = ev[0]
        if kind == "input":
            self.on_key(ev[1])
        elif kind == "result":
            self._handle_result(ev[1], ev[2], ev[3])
        self.dirty = True

    def _reset_input(self) -> None:
        self.input = ""
        self.cursor = 0
        self.pal_idx = 0
        self.hist_pos = None

    def on_key(self, ev: Any) -> None:
        kind, val = ev
        if self.modal is not None:
            self._modal_key(kind, val)
            return
        if kind == "key":
            name = val
            if name == "CTRL_C":
                if self.busy:
                    self._cancel_generation()
                elif self.input:
                    self._reset_input()
                else:
                    self.running = False
            elif name == "CTRL_D":
                if not self.input:
                    self.running = False
                else:
                    self._delete_forward()
            elif name == "ESC":
                if self.busy:
                    self._cancel_generation()
                elif self.input:
                    self._reset_input()
                elif self.focus_idx < len(QUICK_SETTINGS):
                    self._focus_menu()
                    self.dirty = True
            elif name == "ENTER":
                self._submit()
            elif name == "TAB":
                self._complete_palette()
            elif name == "UP":
                if not self.input:
                    self._nav_rows(-1)
                else:
                    self._move(-1)
            elif name == "DOWN":
                if not self.input:
                    self._nav_rows(1)
                else:
                    self._move(1)
            elif name == "LEFT":
                if not self.input:
                    self._move_focus(-1)
                else:
                    self.cursor = max(0, self.cursor - 1)
            elif name == "RIGHT":
                if not self.input:
                    self._move_focus(1)
                else:
                    self.cursor = min(len(self.input), self.cursor + 1)
            elif name == "HOME":
                self.cursor = 0
            elif name == "END":
                self.cursor = len(self.input)
            elif name == "BACKSPACE":
                self._delete_back()
            elif name == "DELETE":
                self._delete_forward()
            elif name == "PGUP":
                self._scroll_by(1)
            elif name == "PGDN":
                self._scroll_by(-1)
        else:
            ch = val
            if ch and ch[0] and ord(ch[0]) >= 32 and ch != "\x7f":
                self.input = self.input[:self.cursor] + ch + self.input[self.cursor:]
                self.cursor += len(ch)
                self.pal_idx = 0
                self.hist_pos = None
                self._focus_menu()

    def _delete_back(self) -> None:
        if self.cursor > 0:
            self.input = self.input[:self.cursor - 1] + self.input[self.cursor:]
            self.cursor -= 1
            self.pal_idx = 0

    def _delete_forward(self) -> None:
        if self.cursor < len(self.input):
            self.input = self.input[:self.cursor] + self.input[self.cursor + 1:]
            self.pal_idx = 0

    # ------------------------- 快捷设置条 / 两排焦点 -------------------------
    def _focus_is_quick(self) -> bool:
        return self.focus_idx < len(QUICK_SETTINGS)

    def _focus_menu(self) -> None:
        self.focus_idx = len(QUICK_SETTINGS) + max(0, min(self.menu_idx, len(TUI_MENU) - 1))

    def _move_focus(self, delta: int) -> None:
        """在当前这一排内左右移动：快捷设置行内循环，或底部菜单行内循环。"""
        if self._focus_is_quick():
            self.focus_idx = (self.focus_idx + delta) % len(QUICK_SETTINGS)
        else:
            self.menu_idx = (self.menu_idx + delta) % len(TUI_MENU)
            self.focus_idx = len(QUICK_SETTINGS) + self.menu_idx
        self.dirty = True

    def _nav_rows(self, direction: int) -> None:
        """空输入时用 ↑↓ 在两排之间切换：菜单行 ↑ 进入快捷设置行，快捷设置行 ↓ 回到菜单行。"""
        if direction < 0:
            if not self._focus_is_quick():
                self.focus_idx = min(self.menu_idx, len(QUICK_SETTINGS) - 1)
                self.dirty = True
            return
        if self._focus_is_quick():
            self.menu_idx = min(self.focus_idx, len(TUI_MENU) - 1)
            self.focus_idx = len(QUICK_SETTINGS) + self.menu_idx
            self.dirty = True
            return
        # 已在最下面的菜单行：按 ↓ 可翻阅输入历史（有历史时）
        if self.hist and not self.input:
            self.hist_draft = ""
            self.hist_pos = len(self.hist) - 1
            self.input = self.hist[self.hist_pos]
            self.cursor = len(self.input)
            self.dirty = True

    def _quick_labels(self) -> List[str]:
        cfg = self.cfg
        if ui_lang() == "en":
            ev = cfg.get("reasoning_effort")
            ev_s = "default" if ev is None else tr_ui(effort_label(ev))
            return [
                "Thinking:" + ("On" if cfg.get("show_reasoning", True) else "Off"),
                "Effort:" + ev_s,
                "Stream:" + ("On" if cfg.get("stream", True) else "Off"),
            ]
        return [
            "思考过程:" + ("开" if cfg.get("show_reasoning", True) else "关"),
            "思考强度:" + effort_label(cfg.get("reasoning_effort")),
            "流式输出:" + ("开" if cfg.get("stream", True) else "关"),
        ]

    def _get_effort_meta(self, force: bool = False) -> Dict[str, Any]:
        return cached_effort_meta(self.cfg, self.opener, self._effort_meta_cache, force=force)

    def _set_effort(self, val: Optional[str], default_level: Optional[str] = None) -> None:
        self.set_cfg("reasoning_effort", val)
        if val is None:
            extra = "（不发送 reasoning_effort，服务端默认" + (f"：{default_level}" if default_level else "") + "）"
        elif val == "none":
            extra = "（none，关闭思考）"
        else:
            extra = f"（{val}）"
        self.toast_msg(f"思考强度：{effort_label(val)}{extra} · 仅本次运行有效")

    def _use_skill(self, skill: Optional[Dict[str, Any]]) -> None:
        if skill is None:
            self.active_skill = None
            self.toast_msg("已停用技能（不再附加任何自定义技能指令）")
            return
        self.active_skill = {
            "sid": skill.get("sid", ""),
            "name": skill.get("name", ""),
            "instruction": skill.get("instruction", ""),
        }
        self.toast_msg(f"已手动启用技能：{self.active_skill['name']}（仅本次运行有效，不会自动使用）")

    def _activate_quick(self, idx: int) -> None:
        if not (0 <= idx < len(QUICK_SETTINGS)):
            return
        key = QUICK_SETTINGS[idx][0]
        cfg = self.cfg
        if key == "think":
            v = not bool(cfg.get("show_reasoning", True))
            self.set_cfg("show_reasoning", v)
            self.toast_msg("思考过程显示：" + ("开" if v else "关") + "（仅本次运行有效）")
        elif key == "effort":
            self._open_effort_picker()
        elif key == "stream":
            v = not bool(cfg.get("stream", True))
            self.set_cfg("stream", v)
            self.toast_msg("流式输出：" + ("开" if v else "关") + "（仅本次运行有效）")

    def _scroll_by(self, direction: int) -> None:
        cols, rows = self.size()
        main_h = max(1, rows - 7)
        total = len(self._transcript_lines(cols))
        max_scroll = max(0, total - main_h)
        step = max(1, main_h - 3)
        if direction > 0:
            self.scroll = min(max_scroll, self.scroll + step)
        else:
            self.scroll = max(0, self.scroll - step)

    def _palette_items(self) -> List[Tuple[str, str, str]]:
        if not self.input.startswith("/"):
            return []
        body = self.input[1:]
        if any(ch.isspace() for ch in body):
            return []
        q = body.lower()
        return [c for c in TUI_COMMANDS if c[0].startswith(q)]

    def _move(self, delta: int) -> None:
        items = self._palette_items()
        if items:
            self.pal_idx = (self.pal_idx + delta) % len(items)
            return
        if delta < 0:
            if not self.hist:
                return
            if self.hist_pos is None:
                self.hist_draft = self.input
                self.hist_pos = len(self.hist) - 1
            elif self.hist_pos > 0:
                self.hist_pos -= 1
            self.input = self.hist[self.hist_pos]
            self.cursor = len(self.input)
        else:
            if self.hist_pos is None:
                return
            if self.hist_pos < len(self.hist) - 1:
                self.hist_pos += 1
                self.input = self.hist[self.hist_pos]
            else:
                self.hist_pos = None
                self.input = self.hist_draft
            self.cursor = len(self.input)

    def _complete_palette(self) -> None:
        if not self.input:
            # 空输入按 Tab：直接打开全部命令菜单，之后 ↑↓ 选择、Enter 执行
            self.input = "/"
            self.cursor = 1
            self.pal_idx = 0
            self.hist_pos = None
            return
        items = self._palette_items()
        if not items:
            return
        sel = items[max(0, min(self.pal_idx, len(items) - 1))]
        self.input = "/" + sel[0]
        self.cursor = len(self.input)
        self.pal_idx = 0

    def _remember_history(self, text: str) -> None:
        if text and (not self.hist or self.hist[-1] != text):
            self.hist.append(text)
            if len(self.hist) > 200:
                self.hist = self.hist[-200:]

    def _submit(self) -> None:
        if self.busy:
            self.toast_msg("正在生成中，按 Esc 中断")
            return
        raw = self.input
        if raw.rstrip().endswith("\\"):
            self.input = raw.rstrip()[:-1] + "\n"
            self.cursor = len(self.input)
            return
        text = raw.strip()
        if not text:
            if raw:
                self._reset_input()
            if self.focus_idx < len(QUICK_SETTINGS):
                self._activate_quick(self.focus_idx)
            else:
                self._activate_menu()
            return
        pitems = self._palette_items()
        if pitems and text.startswith("/"):
            sel = pitems[max(0, min(self.pal_idx, len(pitems) - 1))]
            cmd_line = "/" + sel[0]
            self._remember_history(text)
            self._reset_input()
            self._run_command_line(cmd_line)
            return
        self._remember_history(text)
        self._reset_input()
        if text.startswith("/"):
            self._run_command_line(text)
            return
        self.items.append({"role": "user", "content": text, "ts": now_iso()})
        self._persist_session()
        self.scroll = 0
        self.start_stream()

    # ------------------------- 弹窗按键 -------------------------
    def _modal_page(self) -> int:
        cols, rows = self.size()
        main_h = max(1, rows - 7)
        return max(1, main_h - 3)

    def _modal_key(self, kind: str, val: Any) -> None:
        m = self.modal
        if m is None:
            return
        mk = m["kind"]
        if kind == "key":
            name = val
            if name == "ESC":
                self.modal = None
                return
            if mk == "input":
                if name == "ENTER":
                    self._modal_input_submit()
                elif name == "BACKSPACE":
                    if m["cursor"] > 0:
                        m["buffer"] = m["buffer"][:m["cursor"] - 1] + m["buffer"][m["cursor"]:]
                        m["cursor"] -= 1
                elif name == "DELETE":
                    if m["cursor"] < len(m["buffer"]):
                        m["buffer"] = m["buffer"][:m["cursor"]] + m["buffer"][m["cursor"] + 1:]
                elif name == "LEFT":
                    m["cursor"] = max(0, m["cursor"] - 1)
                elif name == "RIGHT":
                    m["cursor"] = min(len(m["buffer"]), m["cursor"] + 1)
                elif name == "HOME":
                    m["cursor"] = 0
                elif name == "END":
                    m["cursor"] = len(m["buffer"])
                elif name == "CTRL_U":
                    m["buffer"] = ""
                    m["cursor"] = 0
                elif name == "CTRL_C":
                    self.modal = None
                return
            if mk == "picker":
                items = m["items"]
                if not items:
                    if name == "ENTER":
                        self.modal = None
                    return
                if name == "UP":
                    m["sel"] = (m["sel"] - 1) % len(items)
                elif name == "DOWN":
                    m["sel"] = (m["sel"] + 1) % len(items)
                elif name == "ENTER":
                    self._picker_choose(m["sel"])
                return
            if mk == "info":
                if name == "ENTER":
                    self.modal = None
                elif name == "UP":
                    m["scroll"] = max(0, m["scroll"] - 1)
                elif name == "DOWN":
                    m["scroll"] += 1
                elif name == "PGUP":
                    m["scroll"] = max(0, m["scroll"] - self._modal_page())
                elif name == "PGDN":
                    m["scroll"] += self._modal_page()
                elif name == "CTRL_C":
                    self.modal = None
                return
        else:
            ch = val
            if not ch or not ch[0] or ord(ch[0]) < 32:
                return
            if mk == "input":
                m["buffer"] = m["buffer"][:m["cursor"]] + ch + m["buffer"][m["cursor"]:]
                m["cursor"] += len(ch)
            elif mk == "picker":
                if ch.isdigit() and ch != "0":
                    idx = int(ch) - 1
                    if 0 <= idx < len(m["items"]):
                        self._picker_choose(idx)

    def _modal_input_submit(self) -> None:
        m = self.modal
        if m is None:
            return
        text = m.get("buffer", "")
        cb = m.get("on_submit")
        self.modal = None
        if cb:
            cb(text)

    def _picker_choose(self, idx: int) -> None:
        m = self.modal
        if m is None:
            return
        items = m.get("items") or []
        if not (0 <= idx < len(items)):
            return
        fn = items[idx].get("on_select")
        self.modal = None
        if fn:
            fn()

    def _open_info(self, title: str, lines: List[str], raw: bool = False) -> None:
        self.modal = {"kind": "info", "title": title, "lines": lines, "scroll": 0,
                      "raw_lines": raw,
                      "footer": "↑↓ / PgUp PgDn 滚动 · Esc 关闭"}

    # ------------------------- 流式请求 -------------------------
    def start_stream(self) -> None:
        if self.busy:
            return
        amsgs = self.api_messages()
        if not amsgs or amsgs[-1]["role"] != "user":
            self.toast_msg("没有需要回复的消息")
            return
        name, p = self.current_provider()
        key, _ = resolve_key(name, p)
        model = str(self.cfg.get("model") or "")
        system = compose_skill_system(self.cfg.get("system") or "", self.active_skill)
        stream = bool(self.cfg.get("stream", True))
        temperature = self.cfg.get("temperature")
        top_p = self.cfg.get("top_p")
        max_tokens = self.cfg.get("max_tokens")
        reasoning_effort = self.cfg.get("reasoning_effort")
        timeout = float(self.cfg.get("timeout") or 300)
        self.rid += 1
        rid = self.rid
        self.cancel_evt = threading.Event()
        cancel_evt = self.cancel_evt
        pend: Dict[str, Any] = {"content": "", "reasoning": "", "model": model, "provider": name}
        self.pending = pend
        self.busy = True
        self.gen_started = time.time()
        self.scroll = 0

        def on_reasoning(txt: str) -> None:
            if cancel_evt.is_set():
                raise KeyboardInterrupt
            pend["reasoning"] += txt
            self.dirty = True

        def on_text(txt: str) -> None:
            if cancel_evt.is_set():
                raise KeyboardInterrupt
            pend["content"] += txt
            self.dirty = True

        def worker() -> None:
            t0 = time.monotonic()
            try:
                res = call_model(
                    name, p, key, model, system=system, messages=amsgs, stream=stream,
                    temperature=temperature, top_p=top_p, max_tokens=max_tokens,
                    timeout=timeout, reasoning_effort=reasoning_effort,
                    opener=self.opener, on_reasoning=on_reasoning, on_text=on_text,
                )
                self.q.put(("result", rid, "done", (res, time.monotonic() - t0)))
            except KeyboardInterrupt:
                res = ChatResult(content=pend.get("content", ""), reasoning=pend.get("reasoning", ""),
                                 interrupted=True, model=model)
                self.q.put(("result", rid, "done", (res, time.monotonic() - t0)))
            except BaseException as e:  # ApiError 或其它异常
                self.q.put(("result", rid, "error", e))

        threading.Thread(target=worker, daemon=True).start()
        self.dirty = True

    def _handle_result(self, rid: int, status: str, payload: Any) -> None:
        if rid != self.rid or not self.busy:
            return
        if status == "error":
            e = payload
            msg = e.message if isinstance(e, ApiError) else f"内部错误：{e!r}"
            self.items.append({"role": "error", "content": msg, "ts": now_iso()})
            self.busy = False
            self.pending = None
            self.scroll = 0
            return
        res, elapsed = payload
        pend = self.pending or {}
        model = pend.get("model") or str(self.cfg.get("model") or "")
        provider = pend.get("provider") or self.cfg["provider"]
        self.busy = False
        self.pending = None
        if res.content:
            msg: Dict[str, Any] = {
                "role": "assistant", "content": res.content, "ts": now_iso(),
                "model": model, "provider": provider, "elapsed": round(elapsed, 2),
            }
            if res.reasoning:
                msg["reasoning"] = res.reasoning
            if res.usage:
                msg["usage"] = res.usage
            if res.finish_reason:
                msg["finish_reason"] = res.finish_reason
            if res.interrupted:
                msg["interrupted"] = True
            self.items.append(msg)
            self._persist_session()
            u = self.usage
            u["turns"] = int(u.get("turns", 0)) + 1
            if res.usage:
                for k in ("prompt", "completion", "total", "cache_hit", "reasoning"):
                    v = res.usage.get(k)
                    if v is not None:
                        u[k] = int(u.get(k, 0)) + int(v)
                u["last"] = dict(res.usage)
                u["last_model"] = model
            else:
                u["unknown_turns"] = int(u.get("unknown_turns", 0)) + 1
                u["last"] = {}
                u["last_model"] = model
            self.scroll = 0
            if res.warnings:
                self.toast_msg(tr_ui("提示：") + "；".join(tr_ui(w) for w in res.warnings), 5.0)
            elif res.interrupted:
                self.toast_msg("已中断生成；/retry 可重新生成", 3.0)
        elif res.interrupted:
            self.toast_msg("已中断生成；/retry 可重新生成", 3.0)
        else:
            self.toast_msg("模型返回了空内容", 3.0)

    def _busy_label(self) -> str:
        p = self.pending or {}
        if p.get("content"):
            return "生成中"
        if p.get("reasoning"):
            return "思考中"
        return "等待响应"

    def _cancel_generation(self) -> None:
        if not self.busy:
            return
        self.cancel_evt.set()
        pend = self.pending or {}
        model = pend.get("model") or str(self.cfg.get("model") or "")
        provider = pend.get("provider") or self.cfg["provider"]
        if pend.get("content"):
            msg: Dict[str, Any] = {
                "role": "assistant", "content": pend["content"], "ts": now_iso(),
                "model": model, "provider": provider,
                "elapsed": round(max(0.0, time.time() - self.gen_started), 2),
                "interrupted": True, "usage": {},
            }
            if pend.get("reasoning"):
                msg["reasoning"] = pend["reasoning"]
            self.items.append(msg)
            self._persist_session()
        self.pending = None
        self.busy = False
        self.rid += 1  # 让后台线程稍后返回的结果失效
        self.scroll = 0
        self.toast_msg("已中断生成；/retry 可重新生成", 3.0)

    # ------------------------- 命令分发 -------------------------
    def _run_command_line(self, line: str) -> None:
        parts = line.strip().split(None, 1)
        head = parts[0]
        arg = parts[1].strip() if len(parts) > 1 else ""
        name = head[1:].lower() if head.startswith("/") else head.lower()
        table = {
            "model": self._cmd_model,
            "provider": self._cmd_provider,
            "new": self._cmd_new, "clear": self._cmd_new, "reset": self._cmd_new,
            "retry": self._cmd_retry,
            "undo": self._cmd_undo,
            "del": self._cmd_del,
            "history": self._cmd_history, "hist": self._cmd_history,
            "system": self._cmd_system,
            "save": self._cmd_save,
            "load": self._cmd_load,
            "sessions": self._cmd_sessions,
            "store": self._cmd_store, "storage": self._cmd_store,
            "export": self._cmd_export,
            "usage": self._cmd_usage,
            "config": self._cmd_config,
            "temp": self._cmd_temp, "temperature": self._cmd_temp,
            "top_p": self._cmd_top_p, "topp": self._cmd_top_p,
            "max": self._cmd_max, "max_tokens": self._cmd_max, "maxtokens": self._cmd_max,
            "think": self._cmd_think, "reasoning": self._cmd_think,
            "effort": self._cmd_effort, "reasoning_effort": self._cmd_effort,
            "stream": self._cmd_stream,
            "skill": self._cmd_skill, "skills": self._cmd_skill,
            "apikey": self._cmd_apikey, "key": self._cmd_apikey,
            "help": self._cmd_help, "?": self._cmd_help,
            "lang": self._cmd_lang, "language": self._cmd_lang,
            "exit": self._cmd_exit, "quit": self._cmd_exit, "q": self._cmd_exit,
        }
        fn = table.get(name)
        if fn is None:
            self.toast_msg(f"未知命令：/{name} · 输入 / 查看命令")
            return
        fn(arg)

    # ------------------------- 模型 -------------------------
    def _cmd_model(self, arg: str) -> None:
        name, p = self.current_provider()
        models = [str(x) for x in (p.get("models") or [])]
        sub = (arg or "").strip().lower()
        if sub in ("fetch", "pull", "refresh", "live"):
            self._fetch_models_from_server()
            return
        if arg and sub == "presets":
            self.open_model_picker(use_live=False)
            return
        if not arg:
            self.open_model_picker()
            return
        if arg.isdigit():
            idx = int(arg)
            live_cache = getattr(self, "_live_models_cache", None) or {}
            live = live_cache.get(name) or []
            if 1 <= idx <= len(live):
                arg = live[idx - 1]
            elif models and 1 <= idx <= len(models):
                arg = models[idx - 1]
        self._apply_model(arg)

    def _apply_model(self, m: str) -> None:
        m = str(m).strip()
        if not m:
            self.toast_msg("模型名不能为空")
            return
        self.set_cfg("model", m)
        self.save_cfg()
        self.toast_msg(f"模型：{m}")

    def _fetch_models_from_server(self) -> None:
        name, _ = self.current_provider()
        try:
            ids, total, dropped = fetch_live_chat_models(self.cfg, self.opener)
        except ApiError as e:
            self.toast_msg(e.message, 5.0)
            return
        cache = getattr(self, "_live_models_cache", None)
        if cache is None:
            cache = self._live_models_cache = {}
        cache[name] = list(ids)
        if not ids:
            self.toast_msg("服务端返回 0 个可用文本聊天模型")
            return
        self.open_model_picker(use_live=True)
        self.toast_msg(f"已从服务端获取 {len(ids)} 个聊天模型（已过滤 {dropped} 个非聊天模型）")

    def open_model_picker(self, use_live: bool = False) -> None:
        name, p = self.current_provider()
        cur = str(self.cfg.get("model") or "")
        items: List[Dict[str, Any]] = []
        live_cache = getattr(self, "_live_models_cache", None) or {}
        live_models = live_cache.get(name)
        if use_live and live_models is not None:
            for i, mdl in enumerate(live_models, 1):
                desc = TUI_MODEL_NOTES.get(mdl, "")
                if mdl == cur:
                    desc = ("当前 · " + desc) if desc else "当前"
                items.append({"num": i if i <= 9 else None, "label": mdl, "desc": desc,
                              "on_select": (lambda m=mdl: self._apply_model(m))})
            items.append({"num": None, "label": "刷新服务端列表…", "desc": "从服务端 /models 获取实时模型列表",
                          "on_select": self._fetch_models_from_server})
            items.append({"num": None, "label": "返回示例模型列表", "desc": "",
                          "on_select": (lambda: self.open_model_picker(use_live=False))})
            sel = live_models.index(cur) if cur in live_models else 0
            self.modal = {"kind": "picker", "title": f"切换模型 · {name}（服务端 /models）",
                          "items": items, "sel": sel, "scroll": 0,
                          "footer": "↑↓ 选择 · 数字键 直接切换 · Enter 确认 · Esc 取消"}
            return
        models = [str(x) for x in (p.get("models") or [])]
        for i, mdl in enumerate(models, 1):
            desc = TUI_MODEL_NOTES.get(mdl, "")
            if mdl == cur:
                desc = ("当前 · " + desc) if desc else "当前"
            items.append({"num": i if i <= 9 else None, "label": mdl, "desc": desc,
                          "on_select": (lambda m=mdl: self._apply_model(m))})
        items.append({"num": None, "label": "自定义模型…", "desc": "输入任意模型名",
                      "on_select": self._open_custom_model_input})
        items.append({"num": None, "label": "从服务端拉取模型列表…", "desc": "从服务端 /models 获取实时模型列表",
                      "on_select": self._fetch_models_from_server})
        sel = models.index(cur) if cur in models else 0
        self.modal = {"kind": "picker", "title": f"切换模型 · {name}", "items": items,
                      "sel": sel, "scroll": 0,
                      "footer": "↑↓ 选择 · 数字键 直接切换 · Enter 确认 · Esc 取消"}

    def _open_custom_model_input(self) -> None:
        self.modal = {"kind": "input", "title": "输入模型名", "label": "模型 › ",
                      "buffer": "", "cursor": 0, "masked": False,
                      "footer": "Enter 确认 · Esc 取消",
                      "on_submit": self._custom_model_submit}

    def _custom_model_submit(self, text: str) -> None:
        val = text.strip()
        if not val:
            self.toast_msg("未输入模型名")
            return
        self._apply_model(val)

    # ------------------------- 服务商 -------------------------
    def _cmd_provider(self, arg: str) -> None:
        if not arg:
            self.open_provider_picker()
            return
        parts = arg.split()
        sub = parts[0].lower()
        if sub == "add":
            self._provider_add(parts[1:])
            return
        if sub in ("del", "remove", "rm"):
            self._provider_del(parts[1:])
            return
        if sub == "url":
            self._provider_url(parts[1:])
            return
        if sub == "local" and len(parts) > 1:
            self._configure_local_provider(parts[1:])
            return
        self._switch_provider(arg.strip().lower())

    def _switch_provider(self, name: str) -> None:
        cfg = self.cfg
        providers = cfg["providers"]
        if name not in providers:
            self.toast_msg(f"未知服务商：{name}")
            return
        p = providers[name]
        eph = cfg.get("_ephemeral") or {}
        cfg["provider"] = name
        eph.pop("provider", None)
        old = cfg["model"]
        note = ""
        models = [str(x) for x in (p.get("models") or [])]
        if old not in models:
            cand = str(p.get("default_model") or "")
            if cand and cand != old:
                cfg["model"] = cand
                eph.pop("model", None)
                note = f" · 模型→{cand}"
        self.save_cfg()
        tail = f" · {p.get('base_url', '')}（/provider url 改地址）" if name == "local" else ""
        self.toast_msg(f"服务商：{name}（{p.get('label', '')}）{note}{tail}", 6.0)

    def open_provider_picker(self) -> None:
        cfg = self.cfg
        cur = cfg["provider"]
        items: List[Dict[str, Any]] = []
        sel = 0
        for i, (name, p) in enumerate(cfg["providers"].items(), 1):
            key, _ = resolve_key(name, p)
            if key:
                kstat = "Key 已配置" + ("（可选）" if not p.get("requires_key", True) else "")
            elif not p.get("requires_key", True):
                kstat = "无需 Key"
            else:
                kstat = "Key 未设置"
            desc = f"{p.get('label', '')} · {p.get('protocol', 'openai')} · {kstat}"
            if name == cur:
                sel = len(items)
            items.append({"num": i if i <= 9 else None, "label": name, "desc": desc,
                          "on_select": (lambda n=name: self._switch_provider(n))})
        items.append({"num": None, "label": "配置本地反代 API…", "desc": "非 Ollama · /provider local <地址> [协议] [模型]",
                      "on_select": self._prefill_local_provider})
        items.append({"num": None, "label": "添加自定义服务商…", "desc": "填好命令后回车",
                      "on_select": self._prefill_provider_add})
        self.modal = {"kind": "picker", "title": "切换服务商", "items": items,
                      "sel": sel, "scroll": 0,
                      "footer": "↑↓ 选择 · 数字键 直接切换 · Enter 确认 · Esc 取消"}

    def _prefill_local_provider(self) -> None:
        self.input = "/provider local http://127.0.0.1:8080/v1 "
        self.cursor = len(self.input)
        self.toast_msg("格式：/provider local <base_url> [openai|anthropic|gemini] [模型]（本地反代，非 Ollama）", 6.0)

    def _prefill_provider_add(self) -> None:
        self.input = "/provider add "
        self.cursor = len(self.input)
        self.toast_msg("格式：/provider add <名称> <base_url> [openai|anthropic|gemini] [模型]", 6.0)

    def _provider_url(self, parts: List[str]) -> None:
        if not parts:
            self.toast_msg("用法：/provider url <base_url>", 5.0)
            return
        url, verr = validate_base_url(parts[0])
        if verr:
            self.toast_msg(verr, 5.0)
            return
        name, p = self.current_provider()
        p["base_url"] = url
        local = is_local_base_url(url)
        p["requires_key"] = False if name in ("local", "ollama") else (not local)
        self.save_cfg()
        if local:
            self.toast_msg(f"已更新 {name} 地址：{url}（本地地址直连、默认无需 Key）", 6.0)
        else:
            self.toast_msg(f"已更新 {name} 地址：{url}", 5.0)

    def _configure_local_provider(self, parts: List[str]) -> None:
        cfg = self.cfg
        providers = cfg["providers"]
        if not parts:
            self.toast_msg("用法：/provider local <base_url> [openai|anthropic|gemini] [模型]", 6.0)
            return
        base_url, verr = validate_base_url(parts[0])
        if verr:
            self.toast_msg(verr, 5.0)
            return
        rest = parts[1:]
        protocol = "openai"
        model = ""
        if rest and rest[0].lower() in ("openai", "anthropic", "gemini"):
            protocol = rest[0].lower()
            if len(rest) > 1:
                model = rest[1]
        elif rest:
            model = rest[0]
        spec = BUILTIN_PROVIDERS["local"]
        p = providers.get("local")
        if not isinstance(p, dict):
            p = provider_from_spec("local", spec)
            providers["local"] = p
        p["label"] = spec["label"]
        p["protocol"] = protocol
        p["base_url"] = base_url
        p["requires_key"] = False
        p["builtin"] = True
        if model:
            p["default_model"] = model
            p["models"] = [model]
        eph = cfg.get("_ephemeral") or {}
        cfg["provider"] = "local"
        eph.pop("provider", None)
        if model:
            cfg["model"] = model
            eph.pop("model", None)
        self.save_cfg()
        tail = f" · 模型 {model}" if model else f" · 模型 {cfg['model']}（可用 /model 修改）"
        self.toast_msg(f"已配置本地反代 API：{base_url} · {protocol}{tail} · 无需 Key、直连", 6.0)

    def _provider_add(self, parts: List[str]) -> None:
        cfg = self.cfg
        providers = cfg["providers"]
        if len(parts) < 2:
            self.toast_msg("用法：/provider add <名称> <base_url> [openai|anthropic|gemini] [模型]", 6.0)
            return
        name = parts[0].lower()
        rest = parts[2:]
        protocol = "openai"
        model = ""
        if rest and rest[0].lower() in ("openai", "anthropic", "gemini"):
            protocol = rest[0].lower()
            if len(rest) > 1:
                model = rest[1]
        elif rest:
            model = rest[0]
        if not re.fullmatch(r"[a-z0-9_-]{1,24}", name):
            self.toast_msg("名称只能用字母、数字、下划线、连字符（1~24 个字符）")
            return
        if name == "local" and "local" in providers:
            self._configure_local_provider(parts[1:])
            return
        if name in providers:
            self.toast_msg(f"服务商已存在：{name}")
            return
        base_url, verr = validate_base_url(parts[1])
        if verr:
            self.toast_msg(verr, 5.0)
            return
        entry = make_custom_provider_entry(name, base_url, protocol, model)
        local = is_local_base_url(base_url)
        providers[name] = entry
        eph = cfg.get("_ephemeral") or {}
        cfg["provider"] = name
        eph.pop("provider", None)
        if model:
            cfg["model"] = model
            eph.pop("model", None)
        self.save_cfg()
        if model:
            if local:
                self.toast_msg(f"已添加本地反代服务商：{name} · 无需 Key（可用 /apikey）· 直连", 6.0)
            else:
                self.toast_msg(f"已添加服务商：{name} · 下一步 /apikey <key>", 5.0)
        else:
            self.toast_msg(f"已添加服务商：{name} · 请输入模型名", 6.0)
            self._open_custom_model_input()

    def _provider_del(self, parts: List[str]) -> None:
        cfg = self.cfg
        providers = cfg["providers"]
        if not parts:
            self.toast_msg("用法：/provider del <名称>")
            return
        name = parts[0].lower()
        if name not in providers:
            self.toast_msg(f"未知服务商：{name}")
            return
        p = providers[name]
        if p.get("builtin"):
            self.toast_msg("内置服务商不能删除")
            return
        if name == cfg["provider"]:
            self.toast_msg("不能删除当前正在使用的服务商，请先切换")
            return
        providers.pop(name)
        self.save_cfg()
        self.toast_msg(f"已删除自定义服务商：{name}")

    # ------------------------- 系统提示词 / API Key -------------------------
    def _cmd_system(self, arg: str) -> None:
        if not arg:
            cur = (self.cfg.get("system") or "").strip()
            if cur:
                lines = (["当前系统提示词（仅本次运行有效，不写入配置文件）：", ""] + cur.split("\n")
                         + ["", "用 /system <文本> 修改，/system -c 清除。"])
            else:
                lines = ["当前未设置系统提示词。", "", "用 /system <文本> 设置，/system -c 清除。",
                         "系统提示词仅本次运行有效，不写入配置文件。"]
            self._open_info("系统提示词", lines)
            return
        if arg.lower() in ("-c", "clear", "off"):
            self.set_cfg("system", "")
            self.toast_msg("已清除系统提示词")
            return
        self.set_cfg("system", arg)
        self.toast_msg(f"已设置系统提示词（{len(arg)} 字 · 仅本次运行有效）")

    def _cmd_apikey(self, arg: str) -> None:
        name, p = self.current_provider()
        env = p.get("env_key") or ""
        if not arg:
            self.modal = {"kind": "input", "title": f"{name} 的 API Key", "label": "Key › ",
                          "buffer": "", "cursor": 0, "masked": True,
                          "footer": "Enter 保存 · Esc 取消",
                          "on_submit": self._apikey_submit}
            return
        if arg.lower() in ("-c", "clear", "off"):
            p["api_key"] = ""
            p.pop("_cli_key", None)
            self.save_cfg()
            extra = f"（环境变量 {env} 仍然存在，仍会生效）" if env and os.environ.get(env, "").strip() else ""
            self.toast_msg("已清除配置文件中的 API Key" + extra)
            return
        key = arg.strip().strip('"').strip("'").strip()
        if not key:
            self.toast_msg("用法：/apikey <key> 或 /apikey -c")
            return
        self._apikey_set(key)

    def _apikey_submit(self, text: str) -> None:
        key = text.strip()
        if not key:
            self.toast_msg("未输入 Key，已取消")
            return
        self._apikey_set(key)

    def _apikey_set(self, key: str) -> None:
        name, p = self.current_provider()
        p["api_key"] = key
        p.pop("_cli_key", None)
        self.save_cfg()
        self.toast_msg(f"已保存 {name} 的 API Key：{mask_key(key)}")

    # ------------------------- 对话操作 -------------------------
    def _cmd_new(self, arg: str) -> None:
        self._persist_session()
        self.items = []
        self.usage = {"turns": 0}
        self.created = now_iso()
        self.sid = None
        self.session_title = ""
        self.conv_path = None
        self.conv_in_container = True
        self.active_skill = None
        self.scroll = 0
        self.menu_idx = 0
        self._focus_menu()
        self.toast_msg("已新建对话（旧对话已保留，可在「对话」中切换；技能已停用）")

    def _cmd_retry(self, arg: str) -> None:
        while self.items and self.items[-1].get("role") == "error":
            self.items.pop()
        if self.items and self.items[-1].get("role") == "assistant":
            self.items.pop()
        if not self.items or self.items[-1].get("role") != "user":
            self.toast_msg("没有可重试的消息")
            return
        self._persist_session()
        self.start_stream()

    def _cmd_undo(self, arg: str) -> None:
        n = 1
        if arg:
            if not arg.isdigit() or int(arg) < 1:
                self.toast_msg("用法：/undo [正整数]")
                return
            n = int(arg)
        removed = 0
        for _ in range(n):
            touched = False
            while self.items and self.items[-1].get("role") in ("assistant", "error"):
                self.items.pop()
                removed += 1
                touched = True
            if self.items and self.items[-1].get("role") == "user":
                self.items.pop()
                removed += 1
                touched = True
            if not touched:
                break
        if removed == 0:
            self.toast_msg("没有可撤回的消息")
            return
        self._persist_session()
        self.scroll = 0
        self.toast_msg(f"已撤回 {removed} 条消息，剩余 {len(self.chat_items())} 条")

    def _cmd_del(self, arg: str) -> None:
        chat = self.chat_items()
        if not chat:
            self.toast_msg("当前会话还没有消息")
            return
        if not arg.isdigit():
            self.toast_msg("用法：/del <序号>（/history 可查看序号）")
            return
        idx = int(arg)
        if idx < 1 or idx > len(chat):
            self.toast_msg(f"序号超出范围（1~{len(chat)}）")
            return
        item_index, _ = chat[idx - 1]
        self.items.pop(item_index)
        self._persist_session()
        self.toast_msg(f"已删除第 {idx} 条消息")

    # ------------------------- 会话管理 -------------------------
    def _cmd_save(self, arg: str) -> None:
        chat = [m for _, m in self.chat_items()]
        if not chat:
            self.toast_msg("当前对话还没有消息")
            return
        if arg.strip():
            title = arg.strip()
            for it in list_sessions():
                is_self = (self.sid and it["sid"] == self.sid and self.conv_path is not None
                           and same_fs_path(it["path"], self.conv_path))
                if it["name"] == title and not is_self:
                    self.toast_msg(f"已存在同名对话：{title}（请换个名称）")
                    return
            self.session_title = title
        self._persist_session()
        loc = f" · {self.conv_path}" if self.conv_path is not None else ""
        self.toast_msg(f"已保存对话：{self.session_title}（{len(chat)} 条消息）{loc}")

    def _cmd_sessions(self, arg: str) -> None:
        self._open_session_picker()

    def _open_session_picker(self, only_path: Optional[Path] = None) -> None:
        items = list_sessions()
        if only_path is not None:
            items = [it for it in items if same_fs_path(it["path"], only_path)]
        pitems: List[Dict[str, Any]] = []
        for i, it in enumerate(items, 1):
            turns = it["turns"] if it["turns"] >= 0 else "?"
            cur = ("当前 · " if (self.sid == it["sid"] and self.conv_path is not None
                                 and same_fs_path(self.conv_path, it["path"])) else "")
            src = _chat_file_short_label(it["path"])
            desc = f"{cur}{turns} 条消息 · {src} · {it['updated']}"
            entry = dict(it)
            pitems.append({"num": i if i <= 9 else None, "label": it["name"], "desc": desc, "raw_label": True,
                           "on_select": (lambda e=entry: self._load_session_entry(e))})
        if only_path is None:
            pitems.append({"num": None, "label": "＋ 新建对话",
                           "desc": "保留现有对话，开始一段新对话", "on_select": lambda: self._cmd_new("")})
        pitems.append({"num": None, "label": "存储位置与聊天文件…",
                       "desc": "管理存放目录 / 多个聊天文件（/store）", "on_select": self._open_store_picker})
        sel = 0
        if self.sid and self.conv_path is not None:
            for i, it in enumerate(items):
                if it["sid"] == self.sid and same_fs_path(it["path"], self.conv_path):
                    sel = i
                    break
        if only_path is not None:
            title = f"对话列表 · {Path(only_path).name}"
        else:
            title = "对话列表" if items else "对话列表（暂无已保存对话）"
        self.modal = {"kind": "picker", "title": title, "items": pitems, "sel": sel, "scroll": 0,
                      "footer": "↑↓ 选择 · 数字键 直接切换 · Enter 打开 · Esc 取消"}

    def _cmd_load(self, arg: str) -> None:
        if not arg:
            self._open_session_picker()
            return
        target = find_session_item(arg)
        if target is None:
            self.toast_msg(f"找不到对话：{arg}")
            return
        self._load_session_entry(target)

    def _load_session_by_sid(self, sid: str) -> None:
        """兼容按 sid 调用；若有多段同 sid，优先当前所在文件或第一个匹配项。"""
        items = list_sessions()
        target = None
        for it in items:
            if it["sid"] == sid and self.conv_path is not None and same_fs_path(it["path"], self.conv_path):
                target = it
                break
        if target is None:
            for it in items:
                if it["sid"] == sid:
                    target = it
                    break
        if target is None:
            self.toast_msg(f"找不到对话：{sid}")
            return
        self._load_session_entry(target)

    def _load_session_entry(self, it: Dict[str, Any]) -> None:
        if self.busy:
            self.toast_msg("正在生成中，按 Esc 中断")
            return
        try:
            conv = read_session_conversation(it)
        except Exception as e:
            self.toast_msg(f"读取对话失败：{e}")
            return
        if not conv:
            self.toast_msg(f"找不到对话：{it.get('name') or it.get('sid')}")
            return
        same_current = (self.sid and self.sid == it["sid"] and self.conv_path is not None
                        and same_fs_path(self.conv_path, it["path"]))
        if not same_current:
            self._persist_session()  # 切换前把当前对话保存回它自己的聊天文件
        msgs = compact_session_messages(conv.get("messages"))
        self.items = msgs
        self.sid = it["sid"]
        self.session_title = str(conv.get("name") or it["name"] or self.sid)
        self.created = str(conv.get("created") or now_iso())
        self.conv_path = Path(it["path"])
        self.conv_in_container = bool(it.get("in_container", True))
        turns = sum(1 for m in msgs if m.get("role") == "assistant")
        self.usage = {"turns": turns}
        self.active_skill = None
        self.scroll = 0
        self.menu_idx = 0
        self._focus_menu()
        self._persist_session()  # 更新 updated 排序时间并规整为最小字段
        self.toast_msg(f"已载入对话：{self.session_title}（{len(msgs)} 条消息；技能已停用）")

    # ------------------------- 聊天存储管理 /store -------------------------
    def _open_store_input(self, title: str, label: str, buf: str, footer: str,
                          cb: Callable[[str], Any]) -> None:
        self.modal = {"kind": "input", "title": title, "label": label, "buffer": buf,
                      "cursor": len(buf), "masked": False, "footer": footer,
                      "on_submit": cb}

    def _store_apply(self, res: Tuple[bool, str]) -> None:
        ok, msg = res
        self._store_toast_and_reopen(str(msg), bool(ok))

    def _store_toast_and_reopen(self, msg: str, ok: bool = True) -> None:
        first = str(msg or "").splitlines()[0] if str(msg or "").strip() else "已完成"
        self.toast_msg(first, 5.0)
        if ok:
            self._open_store_picker()
        else:
            self.modal = None

    def _open_store_picker(self) -> None:
        scfg = load_storage_config()
        active = Path(scfg["active"])
        items: List[Dict[str, Any]] = []
        for p in storage_chat_files():
            tag = "当前写入 · " if same_fs_path(p, active) else ""
            try:
                convs = read_chat_file(p)
                cnt = f"{len(convs)} 段对话" if p.exists() else "尚未创建（首次保存时生成）"
            except (OSError, ValueError):
                cnt = "文件读取失败（查看 /store 详情）"
            items.append({"label": _chat_file_short_label(p), "desc": tag + cnt + f" · {p}",
                          "on_select": (lambda pp=p: self._open_store_file_picker(pp))})
        items += [
            {"label": "＋ 添加聊天文件位置…", "desc": "目录或 .json 文件；可用 ; 分隔多个",
             "on_select": self._open_store_add_input},
            {"label": "设为当前写入文件…", "desc": "指定之后新建对话保存到哪个聊天文件",
             "on_select": self._open_store_use_picker},
            {"label": "设置全部位置（替换列表）…", "desc": "输入一个或多个位置，用 ; 分隔",
             "on_select": self._open_store_set_input},
            {"label": "从列表移除位置…", "desc": "只移出列表，绝不删除磁盘上的文件",
             "on_select": self._open_store_rm_picker},
            {"label": "合并全部位置与旧对话到此文件…", "desc": f"合并到当前写入文件（去重、不删源文件）",
             "on_select": self._do_store_merge_active},
            {"label": f"旧版会话目录兼容显示：{'开' if scfg.get('include_legacy', False) else '关'}",
             "desc": f"默认关 · 目录 {home_dir() / 'sessions'} · Enter 切换",
             "on_select": lambda: self._store_toggle_legacy()},
            {"label": "恢复默认位置（与 aichat.py 同目录）", "desc": str(default_chat_file()),
             "on_select": self._do_store_default},
            {"label": "查看详细用法", "desc": "/store 命令格式与路径规则",
             "on_select": lambda: self._open_info("聊天存储管理 /store", STORE_HELP_TEXT.splitlines())},
        ]
        self._open_picker(f"聊天存储管理 · 当前写入 {active.name}", items,
                          footer="↑↓ 选择 · 数字键 1~9 直选 · Enter 打开 · Esc 关闭")

    def _open_store_file_picker(self, p: Path) -> None:
        active = active_chat_file()
        is_active = same_fs_path(p, active)

        def use_it() -> None:
            self._store_apply(storage_use_target(str(p)))

        def browse() -> None:
            self._open_session_picker(only_path=p)

        def merge_here() -> None:
            self._store_apply(storage_merge_to(str(p)))

        def rm_it() -> None:
            self._store_apply(storage_remove_target(str(p)))

        items = [
            {"label": "设为当前写入文件", "desc": "当前已是当前写入" if is_active else "之后新建的对话保存到这里",
             "on_select": use_it},
            {"label": "查看这里的对话", "desc": "列出这个聊天文件中的所有对话，Enter 切换",
             "on_select": browse},
            {"label": "把其它位置与旧对话合并到此文件", "desc": "自动去重；不删除其它位置的源文件",
             "on_select": merge_here},
            {"label": "从列表移除（不删除文件）", "desc": "仅从位置列表移出，磁盘文件原样保留",
             "on_select": rm_it},
            {"label": "返回存储管理", "desc": "", "on_select": self._open_store_picker},
        ]
        self._open_picker(str(p), items)

    def _open_store_use_picker(self) -> None:
        active = active_chat_file()
        items = []
        for p in storage_chat_files():
            items.append({"label": _chat_file_short_label(p),
                          "desc": ("当前写入 · " if same_fs_path(p, active) else "") + str(p),
                          "on_select": (lambda pp=p: self._store_apply(storage_use_target(str(pp))))})
        self._open_picker("选择当前写入的聊天文件（新对话保存到这里）", items)

    def _open_store_rm_picker(self) -> None:
        items = [{"label": _chat_file_short_label(p), "desc": f"只移出列表，不删除文件 · {p}",
                  "on_select": (lambda pp=p: self._store_apply(storage_remove_target(str(pp))))}
                 for p in storage_chat_files()]
        self._open_picker("从列表移除哪个位置？（不会删除磁盘文件）", items)

    def _open_store_add_input(self) -> None:
        self._open_store_input(
            "添加聊天文件位置（可用 ; 分隔多个）", "路径 › ", str(default_chat_file().parent) + "\\",
            "以 .json 结尾=聊天文件，否则=目录（用其中 chats.json）· Enter 添加 · Esc 取消",
            self._store_add_submit)

    def _store_add_submit(self, text: str) -> None:
        if not text.strip():
            self._store_toast_and_reopen("未输入路径，未添加", False)
            return
        self._store_apply(storage_add_paths(text))

    def _open_store_set_input(self) -> None:
        cur = ";".join(str(p) for p in storage_chat_files())
        self._open_store_input(
            "设置全部存放位置（用 ; 分隔多个，替换列表）", "位置 › ", cur,
            "原磁盘文件保留不删 · Enter 应用 · Esc 取消",
            self._store_set_submit)

    def _store_set_submit(self, text: str) -> None:
        self._store_apply(storage_set_targets(text))

    def _do_store_merge_active(self) -> None:
        self._store_apply(storage_merge_to(""))

    def _do_store_default(self) -> None:
        self._store_apply(storage_reset_default())

    def _store_toggle_legacy(self) -> None:
        msg = storage_set_legacy(None).splitlines()[0]
        self._store_toast_and_reopen(msg)

    def _cmd_store(self, arg: str) -> None:
        arg = (arg or "").strip()
        if not arg:
            self._open_store_picker()
            return
        parts = arg.split(None, 1)
        sub = parts[0].lower()
        rest = parts[1].strip() if len(parts) > 1 else ""
        if sub in ("help", "?", "h"):
            if ui_lang() == "en":
                self._open_info("Chat storage /store", STORE_HELP_TEXT_EN.splitlines(), raw=True)
            else:
                self._open_info("聊天存储管理 /store", STORE_HELP_TEXT.splitlines(), raw=True)
            return
        if sub == "add":
            if not rest:
                self._open_store_add_input()
            else:
                self._store_apply(storage_add_paths(rest))
            return
        if sub == "use":
            if not rest:
                self._open_store_use_picker()
            else:
                self._store_apply(storage_use_target(rest))
            return
        if sub == "set":
            if not rest:
                self._open_store_set_input()
            else:
                self._store_apply(storage_set_targets(rest))
            return
        if sub in ("rm", "del", "remove"):
            if not rest:
                self._open_store_rm_picker()
            else:
                self._store_apply(storage_remove_target(rest))
            return
        if sub in ("default", "reset"):
            self._do_store_default()
            return
        if sub == "merge":
            self._store_apply(storage_merge_to(rest))
            return
        if sub == "legacy":
            v = None
            if rest.lower() in ("on", "1", "true", "开"):
                v = True
            elif rest.lower() in ("off", "0", "false", "关"):
                v = False
            self._store_toast_and_reopen(storage_set_legacy(v), True)
            return
        if sub == "info":
            self._open_info("聊天存储详情", storage_summary_lines() + [""] + STORE_HELP_TEXT.splitlines())
            return
        if sub == "open":
            files = storage_chat_files()
            chosen = None
            if rest.isdigit() and 1 <= int(rest) <= len(files):
                chosen = files[int(rest) - 1]
            elif rest:
                rp = resolve_chat_file_path(rest)
                for f in files:
                    if same_fs_path(f, rp):
                        chosen = f
                        break
            if chosen is None:
                self.toast_msg("用法：/store open <聊天文件序号|路径>")
                return
            self._open_session_picker(only_path=chosen)
            return
        self.toast_msg(f"未知子命令：/store {sub}（用 /store help 查看用法）")

    def _cmd_export(self, arg: str) -> None:
        msgs = [m for m in self.items if m.get("role") in ("user", "assistant")]
        if not msgs:
            self.toast_msg("当前会话没有可导出的消息")
            return
        cfg = self.cfg
        ts = datetime.now().strftime("%Y%m%d-%H%M%S")
        lines = [
            "# AI 对话记录", "",
            f"- 导出时间：{now_iso()}",
            f"- 服务商 / 模型：{cfg['provider']} / {cfg['model']}",
            f"- 消息数：{len(msgs)}", "",
        ]
        if (cfg.get("system") or "").strip():
            lines += ["**系统提示词**：", "", "> " + cfg["system"].replace("\n", "\n> "), ""]
        lines += ["---", ""]
        for m in msgs:
            if m["role"] == "user":
                lines += ["## 你", "", m.get("content", ""), ""]
            else:
                lines += ["## AI" + (f"（{m.get('model')}）" if m.get("model") else ""), ""]
                if m.get("reasoning"):
                    lines += ["<details><summary>思考过程</summary>", "", m["reasoning"], "", "</details>", ""]
                lines += [m.get("content", ""), ""]
        content = "\n".join(lines).rstrip() + "\n"
        if arg.strip():
            path = Path(arg.strip().strip('"').strip("'")).expanduser()
            if not path.is_absolute():
                path = Path.cwd() / path
            if path.is_dir():
                path = path / f"chat-{ts}.md"
            elif path.suffix == "":
                path = path.with_name(path.name + ".md")
        else:
            d = home_dir() / "exports"
            d.mkdir(parents=True, exist_ok=True)
            path = d / f"chat-{ts}.md"
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
        except OSError as e:
            self.toast_msg(f"导出失败：{e}")
            return
        self.toast_msg(f"已导出：{path}")

    # ------------------------- 信息弹窗 -------------------------
    def _cmd_usage(self, arg: str) -> None:
        u = self.usage
        turns = int(u.get("turns", 0))
        lines = [f"当前会话用量（{turns} 次回答）：", ""]
        if u.get("prompt") is not None or u.get("completion") is not None:
            lines.append(f"  输入 tokens：{u.get('prompt', '—')}")
            comp = f"  输出 tokens：{u.get('completion', '—')}"
            if u.get("reasoning"):
                comp += f"（其中思考 {u['reasoning']}）"
            lines.append(comp)
            lines.append(f"  合计 tokens：{u.get('total', '—')}")
            if u.get("cache_hit"):
                lines.append(f"  缓存命中的输入 tokens：{u['cache_hit']}")
        else:
            lines.append("  服务端未返回 token 用量。")
        if u.get("unknown_turns"):
            lines.append(f"  另有 {u['unknown_turns']} 次回答服务端未返回 token 用量。")
        last = u.get("last")
        if isinstance(last, dict) and last:
            parts = [f"模型 {u.get('last_model', '')}"]
            if last.get("prompt") is not None or last.get("completion") is not None:
                parts.append(f"输入 {last.get('prompt', '?')} → 输出 {last.get('completion', '?')} tokens")
            if last.get("reasoning"):
                parts.append(f"思考 {last['reasoning']}")
            lines.append("")
            lines.append("  最近一次：" + " · ".join(parts))
        lines.append("")
        lines.append("说明：用量为服务端返回的 usage 累计值。")
        self._open_info("用量统计", lines)

    def _cmd_config(self, arg: str) -> None:
        cfg = self.cfg
        name, p = self.current_provider()
        key, src = resolve_key(name, p)
        lines = [
            f"配置文件：{config_path()}",
            f"当前写入聊天文件：{active_chat_file()}",
            f"存放配置：{storage_config_path()}（多位置/多聊天文件用 /store 管理；默认与 aichat.py 同目录）",
            "持久化内容：服务商 / API Key / 模型 / 超时；对话自动写入聊天文件正文（其余运行时设置不落盘）",
            f"服务商：{name}（{p.get('label', '')} · {p.get('protocol', 'openai')}）",
            f"  base_url：{p.get('base_url', '')}",
        ]
        if key:
            kline = f"API Key：{mask_key(key)}（来源：{src}" + ("；可选" if not p.get("requires_key", True) else "") + "）"
        elif not p.get("requires_key", True):
            kline = "API Key：无需（如反代要求鉴权可用 /apikey 设置）"
        else:
            kline = "API Key：未设置" + (f"（可设置环境变量 {p.get('env_key')}）" if p.get("env_key") else "")
        lines.append("  " + kline)
        t = cfg.get("temperature")
        tp = cfg.get("top_p")
        mt = cfg.get("max_tokens")
        lines += [
            f"模型：{cfg['model']}",
            f"temperature：{'API 默认' if t is None else t}   top_p：{'API 默认' if tp is None else tp}   max_tokens：{'API 默认' if mt is None else mt}",
            f"思考强度：{effort_label(cfg.get('reasoning_effort'))}   流式输出：{'开' if cfg.get('stream', True) else '关'}   显示思考过程：{'开' if cfg.get('show_reasoning', True) else '关'}   超时：{cfg.get('timeout')}s",
            "",
            "系统提示词：" + (cfg.get("system") or "（未设置）"),
            f"当前技能：{self.active_skill['name'] if self.active_skill else '未启用'}（技能目录：{skills_dir()}；全部自定义、手动启用，不自动使用）",
        ]
        self._open_info("当前配置", lines)

    def _cmd_history(self, arg: str) -> None:
        chat = self.chat_items()
        if not chat:
            self.toast_msg("当前会话还没有消息")
            return
        if arg:
            if not arg.isdigit() or not (1 <= int(arg) <= len(chat)):
                self.toast_msg(f"用法：/history [序号]；序号范围 1~{len(chat)}")
                return
            idx = int(arg)
            _, m = chat[idx - 1]
            role = "你" if m["role"] == "user" else "AI"
            head = f"[{idx}] {role}"
            if m.get("model"):
                head += f" · {m['model']}"
            if m.get("ts"):
                head += f" · {m['ts']}"
            lines = [head, "─" * 20] + (m.get("content") or "").split("\n")
            if m.get("reasoning"):
                lines += ["", "—— 思考过程 ——"] + m["reasoning"].split("\n")
            self._open_info("历史消息", lines)
            return
        lines = []
        for i, (_, m) in enumerate(chat, 1):
            role = "你" if m["role"] == "user" else "AI"
            content = m.get("content") or ""
            summary = " ".join(content.split())
            if len(summary) > 40:
                summary = summary[:40] + "…"
            extra = f" · {m['model']}" if m["role"] == "assistant" and m.get("model") else ""
            lines.append(f"[{i}] {role}（{len(content)} 字{extra}）：{summary}")
        lines += ["", "用 /history <序号> 查看完整内容；/del <序号> 删除该条消息。"]
        self._open_info("历史消息", lines)

    def _cmd_help(self, arg: str) -> None:
        self._open_info("帮助" if ui_lang() == "zh" else "Help", tui_help_lines(), raw=True)

    def _cmd_lang(self, arg: str) -> None:
        a = (arg or "").strip().lower()
        norm = _normalize_lang(a) if a else ""

        def choose_en() -> None:
            self.modal = None
            set_ui_lang("en", persist=True)
            self.toast_msg("UI language switched to English (saved). Use /lang zh for 中文。", 4.5)

        def choose_zh() -> None:
            self.modal = None
            set_ui_lang("zh", persist=True)
            self.toast_msg("界面语言已切换为中文（已保存）。输入 /lang en 切回 English。", 4.5)

        if norm == "en":
            choose_en()
            return
        if norm == "zh":
            choose_zh()
            return
        if a:
            self.toast_msg(tr_ui("用法：/lang [zh|en]"), 3.0)
            return
        items = [
            {"label": "English", "desc": "Active" if ui_lang() == "en" else "English interface",
             "raw_label": True, "on_select": choose_en},
            {"label": "中文（简体）", "desc": "当前默认语言" if ui_lang() == "zh" else "Chinese interface",
             "raw_label": True, "on_select": choose_zh},
        ]
        self._open_picker("语言 / Language", items)
        if self.modal is not None:
            self.modal["sel"] = 0 if ui_lang() == "en" else 1

    # ------------------------- 底部菜单 / 参数面板 -------------------------
    def _activate_menu(self, idx: Optional[int] = None) -> None:
        """执行底部菜单当前项（输入框为空时按 Enter，或直接点击菜单）。"""
        if self.modal is not None:
            return
        if self.busy:
            self.toast_msg("正在生成中，按 Esc 中断")
            return
        i = self.menu_idx if idx is None else idx
        key = TUI_MENU[i % len(TUI_MENU)][0]
        if key == "sessions":
            self._open_session_picker()
        elif key == "model":
            self.open_model_picker()
        elif key == "provider":
            self.open_provider_picker()
        elif key == "new":
            self._cmd_new("")
        elif key == "params":
            self._open_params_picker()
        elif key == "history":
            self._cmd_history("")
        elif key == "help":
            self._cmd_help("")
        elif key == "exit":
            self._cmd_exit("")

    def _open_picker(self, title: str, items: List[Dict[str, Any]],
                     footer: str = "↑↓ 选择 · 数字键 直接打开 · Enter 确认 · Esc 关闭") -> None:
        for i, it in enumerate(items, 1):
            it.setdefault("num", i if i <= 9 else None)
        self.modal = {"kind": "picker", "title": title, "items": items, "sel": 0, "scroll": 0,
                      "footer": footer}

    # /skill 打开：自定义技能的列表、新建、编辑、删除都从这里进（技能不占快捷设置条）
    @staticmethod
    def _skill_preview(it: Dict[str, Any], limit: int = 34) -> str:
        s = " ".join(str(it.get("instruction") or "").split())
        return s if len(s) <= limit else s[:limit] + "…"

    def _open_skill_picker(self, prefer_sid: Optional[str] = None, note: str = "") -> None:
        """技能列表：全部来自用户自定义目录（无内置）；选中某个技能才会手动启用，绝不自动使用。"""
        skills = list_skills()
        active_sid = self.active_skill.get("sid") if self.active_skill else None
        items: List[Dict[str, Any]] = []
        active_i: Optional[int] = None
        prefer_i: Optional[int] = None
        for it in skills:
            cur = it["sid"] == active_sid
            desc = ("当前启用 · " if cur else "") + "指令：" + self._skill_preview(it)
            if cur:
                active_i = len(items)
            if prefer_sid and it["sid"] == prefer_sid:
                prefer_i = len(items)
            items.append({"label": it["name"], "desc": desc,
                          "on_select": (lambda s=it: self._use_skill(s))})
        if active_i is not None:
            sel = active_i
        elif prefer_i is not None:
            sel = prefer_i
        else:
            sel = len(items)  # 「不使用技能」
        items.append({"label": "不使用技能", "desc": "当前启用" if active_sid is None else "停用当前技能",
                      "on_select": lambda: self._use_skill(None)})
        items.append({"label": "＋ 新建技能…", "desc": "名称 + 指令，全部自定义；保存后不自动启用",
                      "on_select": self._open_skill_new})
        if skills:
            items.append({"label": "编辑技能…", "desc": "修改名称或指令（不会自动启用）",
                          "on_select": self._open_skill_edit_picker})
            items.append({"label": "删除技能…", "desc": "删除一个自定义技能（需确认）",
                          "on_select": self._open_skill_delete_picker})
        title = "自定义技能（全部手动启用，不会自动使用）"
        footer = "↑↓ 选择 · 数字键 直接选择 · Enter 手动启用/打开 · Esc 关闭"
        if note:
            footer = note + " · " + footer
        self._open_picker(title, items, footer)
        if self.modal is not None:
            self.modal["sel"] = max(0, min(sel, len(items) - 1))

    def _open_skill_new(self, buffer: str = "", err: str = "") -> None:
        title = "新建自定义技能（1/2）· 名称" + (f" · {err}" if err else "")
        self.modal = {"kind": "input", "title": title, "label": "名称 › ",
                      "buffer": buffer, "cursor": len(buffer), "masked": False,
                      "footer": "Enter 下一步 · Esc 取消（技能全部自定义）",
                      "on_submit": self._skill_new_name_submit}

    def _skill_new_name_submit(self, text: str) -> None:
        name = " ".join(str(text or "").split())
        if not name:
            self._open_skill_new("", "名称不能为空")
            return
        if len(name) > 60:
            self._open_skill_new(name, "名称最多 60 字")
            return
        self._open_skill_instruction_modal(name, None)

    def _open_skill_instruction_modal(self, name: str, existing: Optional[Dict[str, Any]],
                                      buffer: Optional[str] = None, err: str = "") -> None:
        if existing is None:
            title = f"新建自定义技能（2/2）· {name}" + (f" · {err}" if err else "")
            footer = "Enter 保存（保存后不会自动启用）· Esc 取消"
        else:
            title = f"编辑技能 · {name}" + (f" · {err}" if err else "")
            footer = "Enter 保存（不会自动启用）· Esc 取消"
        buf = str(existing.get("instruction") or "") if buffer is None and existing is not None else (buffer or "")
        self.modal = {"kind": "input", "title": title, "label": "指令 › ",
                      "buffer": buf, "cursor": len(buf), "masked": False,
                      "footer": footer,
                      "on_submit": (lambda text: self._skill_instruction_submit(name, text, existing))}

    def _skill_instruction_submit(self, name: str, text: str,
                                  existing: Optional[Dict[str, Any]]) -> None:
        instruction = str(text or "").strip()
        if not instruction:
            self._open_skill_instruction_modal(name, existing, "", "指令不能为空")
            return
        try:
            if existing is None:
                data = save_skill(name, instruction)
            else:
                data = save_skill(existing.get("name") or name, instruction,
                                  sid=existing["sid"], created=existing.get("created"))
        except (ValueError, OSError) as e:
            self._open_skill_instruction_modal(name, existing, text, str(e))
            return
        if existing is not None and self.active_skill and self.active_skill.get("sid") == data["sid"]:
            self.active_skill = {"sid": data["sid"], "name": data["name"], "instruction": data["instruction"]}
            note = f"已保存：{data['name']}（当前启用，已同步）"
        else:
            note = f"已保存：{data['name']}（未自动启用）"
        self._open_skill_picker(prefer_sid=data["sid"], note=note)

    def _open_skill_edit_picker(self) -> None:
        skills = list_skills()
        if not skills:
            self._open_skill_picker(note="还没有技能可编辑")
            return
        items: List[Dict[str, Any]] = []
        for it in skills:
            items.append({"label": it["name"], "desc": "指令：" + self._skill_preview(it),
                          "on_select": (lambda s=it: self._open_skill_instruction_modal(s["name"], s))})
        self._open_picker("编辑哪个技能？（不会自动启用）", items,
                          "↑↓ 选择 · 数字键 直接选择 · Enter 编辑 · Esc 关闭")

    def _open_skill_delete_picker(self) -> None:
        skills = list_skills()
        if not skills:
            self._open_skill_picker(note="还没有技能可删除")
            return
        items: List[Dict[str, Any]] = []
        for it in skills:
            items.append({"label": it["name"], "desc": "指令：" + self._skill_preview(it),
                          "on_select": (lambda s=it: self._confirm_delete_skill(s))})
        self._open_picker("删除哪个技能？", items,
                          "↑↓ 选择 · 数字键 直接选择 · Enter 下一步 · Esc 关闭")

    def _confirm_delete_skill(self, it: Dict[str, Any]) -> None:
        items = [
            {"label": "取消", "desc": "保留这个技能", "on_select": self._open_skill_picker},
            {"label": "确认删除", "desc": f"永久删除技能「{it['name']}」",
             "on_select": (lambda s=it: self._do_delete_skill(s))},
        ]
        self._open_picker(f"确认删除技能「{it['name']}」？", items,
                          "↑↓ 选择 · 数字键 选择 · Enter 确认 · Esc 取消")

    def _do_delete_skill(self, it: Dict[str, Any]) -> None:
        ok = delete_skill(it["sid"])
        if ok and self.active_skill and self.active_skill.get("sid") == it["sid"]:
            self.active_skill = None
        self._open_skill_picker(note=(f"已删除：{it['name']}" if ok else f"删除失败：{it['name']}"))

    @staticmethod
    def _show_val(v: Any) -> str:
        return "API 默认" if v is None else str(v)

    def _open_params_picker(self) -> None:
        cfg = self.cfg
        name, p = self.current_provider()
        key, _ = resolve_key(name, p)
        if key:
            kdesc = mask_key(key)
        elif not p.get("requires_key", True):
            kdesc = "无需"
        else:
            kdesc = "未设置"
        sys_txt = " ".join((cfg.get("system") or "").split())
        sys_desc = "（未设置）" if not sys_txt else (sys_txt[:16] + ("…" if len(sys_txt) > 16 else ""))
        items: List[Dict[str, Any]] = [
            {"label": "temperature", "desc": f"当前：{self._show_val(cfg.get('temperature'))}",
             "on_select": self._open_temp_picker},
            {"label": "top_p", "desc": f"当前：{self._show_val(cfg.get('top_p'))}",
             "on_select": self._open_top_p_picker},
            {"label": "max_tokens", "desc": f"当前：{self._show_val(cfg.get('max_tokens'))}",
             "on_select": self._open_max_picker},
            {"label": "流式输出", "desc": f"当前：{'开' if cfg.get('stream', True) else '关'}",
             "on_select": lambda: self._open_onoff_picker(
                 "流式输出", bool(cfg.get("stream", True)), self._cmd_stream)},
            {"label": "显示思考过程", "desc": f"当前：{'开' if cfg.get('show_reasoning', True) else '关'}",
             "on_select": lambda: self._open_onoff_picker(
                 "显示思考过程", bool(cfg.get("show_reasoning", True)), self._cmd_think)},
            {"label": "系统提示词", "desc": f"当前：{sys_desc}", "on_select": self._edit_system_modal},
            {"label": "API Key", "desc": f"{name}：{kdesc}", "on_select": lambda: self._cmd_apikey("")},
            {"label": "思考强度", "desc": f"当前：{effort_label(cfg.get('reasoning_effort'))}（档位向服务端 /models 获取）",
             "on_select": self._open_effort_picker},
        ]
        self._open_picker("参数与设置（运行时设置仅本次运行有效）", items,
                          "↑↓ 选择 · 数字键 直接打开 · Enter 打开 · Esc 返回")

    def _open_value_picker(self, label: str, current: Any, presets: List[str], apply_fn: Callable[[str], None]) -> None:
        items: List[Dict[str, Any]] = []
        for v in presets:
            items.append({"label": v, "desc": f"设为 {v}",
                          "on_select": (lambda x=v: apply_fn(x))})
        items.append({"label": "API 默认（不发送）", "desc": "off",
                      "on_select": lambda: apply_fn("off")})
        items.append({"label": "自定义…", "desc": "输入数值",
                      "on_select": (lambda: self._open_value_input(label, current, apply_fn))})
        self._open_picker(f"{label} · 当前：{self._show_val(current)}（仅本次运行有效）", items)

    def _open_value_input(self, label: str, current: Any, apply_fn: Callable[[str], None]) -> None:
        buf = "" if current is None else str(current)
        self.modal = {"kind": "input", "title": f"{label}（仅本次运行有效）", "label": f"{label} › ",
                      "buffer": buf, "cursor": len(buf), "masked": False,
                      "footer": "Enter 应用 · 留空 = API 默认 · Esc 取消",
                      "on_submit": lambda text: apply_fn(text.strip() or "off")}

    def _open_temp_picker(self) -> None:
        self._open_value_picker("temperature", self.cfg.get("temperature"),
                                ["0", "0.3", "0.7", "1.0", "1.3"], self._cmd_temp)

    def _open_top_p_picker(self) -> None:
        self._open_value_picker("top_p", self.cfg.get("top_p"),
                                ["0.5", "0.7", "0.9", "0.95"], self._cmd_top_p)

    def _open_max_picker(self) -> None:
        self._open_value_picker("max_tokens", self.cfg.get("max_tokens"),
                                ["512", "1024", "2048", "4096", "8192"], self._cmd_max)

    def _open_onoff_picker(self, title: str, cur: bool, fn: Callable[[str], None]) -> None:
        items = [
            {"label": "开", "desc": "当前" if cur else "", "on_select": lambda: fn("on")},
            {"label": "关", "desc": "" if cur else "当前", "on_select": lambda: fn("off")},
        ]
        self._open_picker(title + "（仅本次运行有效）", items)
        if self.modal is not None:
            self.modal["sel"] = 0 if cur else 1

    def _open_effort_picker(self) -> None:
        name, _ = self.current_provider()
        cur = self.cfg.get("reasoning_effort")
        try:
            meta = self._get_effort_meta()
        except ApiError as e:
            self.toast_msg("无法从服务端获取思考强度档位：" + e.message)
            return
        entries = effort_option_entries(meta)
        items: List[Dict[str, Any]] = []
        sel = 0
        default_level = meta.get("default_level")
        for i, (val, label, desc) in enumerate(entries):
            if val == "__custom__":
                items.append({"label": label, "desc": desc,
                              "on_select": self._open_custom_effort_input})
                continue
            if val == cur:
                sel = i
                desc = "当前 · " + desc
            items.append({"label": label, "desc": desc,
                          "on_select": (lambda v=val, d=default_level: self._set_effort(v, d))})
        dflt_txt = default_level or "未注明"
        if meta.get("supported_levels"):
            title = f"思考强度 · {name} · 档位来自服务端 /models（默认 {dflt_txt}）· 仅本次运行有效"
        elif meta.get("allow_passthrough"):
            title = f"思考强度 · {name} · 服务端未枚举档位（可选 default/none 或手动透传）· 仅本次运行有效"
        else:
            title = f"思考强度 · {name} · 协议固定档位（默认 / 关）· 仅本次运行有效"
        self._open_picker(title, items, "↑↓ 选择 · 数字键 直选 · Enter 确认 · Esc 取消")
        if self.modal is not None:
            self.modal["sel"] = sel

    def _open_custom_effort_input(self) -> None:
        self.modal = {
            "kind": "input", "title": "手动输入思考强度档位（直接发给服务端校验）",
            "label": "档位 › ", "buffer": "", "cursor": 0, "masked": False,
            "footer": "Enter 确认 · Esc 取消",
            "on_submit": self._custom_effort_submit,
        }

    def _custom_effort_submit(self, text: str) -> None:
        val = str(text or "").strip()
        if not val or val.lower() in EFFORT_DEFAULT_TOKENS:
            self._cmd_effort("default")
            return
        self._cmd_effort(val)

    def _edit_system_modal(self) -> None:
        cur = self.cfg.get("system") or ""
        self.modal = {"kind": "input", "title": "系统提示词（仅本次运行有效，不写入配置）",
                      "label": "系统 › ", "buffer": cur, "cursor": len(cur), "masked": False,
                      "footer": "Enter 应用 · 清空后 Enter 取消设置 · Esc 取消",
                      "on_submit": self._system_modal_submit}

    def _system_modal_submit(self, text: str) -> None:
        if text.strip():
            self._cmd_system(text)
        else:
            self._cmd_system("-c")

    # ------------------------- 参数命令 -------------------------
    def _cmd_temp(self, arg: str) -> None:
        if not arg:
            v = self.cfg.get("temperature")
            self.toast_msg("temperature：" + ("API 默认（不发送）" if v is None else str(v)))
            return
        if arg.lower() in ("off", "none", "default", "unset"):
            self.set_cfg("temperature", None)
            self.toast_msg("temperature：API 默认（不发送 · 仅本次运行有效）")
            return
        try:
            v = float(arg)
        except ValueError:
            self.toast_msg("用法：/temp <0~2 的数字> 或 /temp off")
            return
        if not (0.0 <= v <= 2.0):
            self.toast_msg("temperature 常见取值范围为 0~2")
            return
        self.set_cfg("temperature", v)
        self.toast_msg(f"temperature：{v}（仅本次运行有效）")

    def _cmd_top_p(self, arg: str) -> None:
        if not arg:
            v = self.cfg.get("top_p")
            self.toast_msg("top_p：" + ("API 默认（不发送）" if v is None else str(v)))
            return
        if arg.lower() in ("off", "none", "default", "unset"):
            self.set_cfg("top_p", None)
            self.toast_msg("top_p：API 默认（不发送 · 仅本次运行有效）")
            return
        try:
            v = float(arg)
        except ValueError:
            self.toast_msg("用法：/top_p <0~1 的数字> 或 /top_p off")
            return
        if not (0.0 <= v <= 1.0):
            self.toast_msg("top_p 取值范围为 0~1")
            return
        self.set_cfg("top_p", v)
        self.toast_msg(f"top_p：{v}（仅本次运行有效）")

    def _cmd_max(self, arg: str) -> None:
        if not arg:
            v = self.cfg.get("max_tokens")
            self.toast_msg("max_tokens：" + ("API 默认（不发送）" if v is None else str(v)))
            return
        if arg.lower() in ("off", "none", "default", "unset", "0"):
            self.set_cfg("max_tokens", None)
            self.toast_msg("max_tokens：API 默认（不发送 · 仅本次运行有效）")
            return
        if not arg.isdigit() or int(arg) < 1:
            self.toast_msg("用法：/max <正整数> 或 /max off")
            return
        self.set_cfg("max_tokens", int(arg))
        self.toast_msg(f"max_tokens：{int(arg)}（仅本次运行有效）")

    def _cmd_think(self, arg: str) -> None:
        cur = bool(self.cfg.get("show_reasoning", True))
        if not arg:
            self.toast_msg("思考过程显示：" + ("开" if cur else "关"))
            return
        v = parse_onoff(arg)
        if v is None:
            self.toast_msg("用法：/think on|off")
            return
        self.set_cfg("show_reasoning", v)
        self.toast_msg("思考过程显示：" + ("开" if v else "关") + "（仅本次运行有效）")

    def _cmd_stream(self, arg: str) -> None:
        cur = bool(self.cfg.get("stream", True))
        if not arg:
            self.toast_msg("流式输出：" + ("开" if cur else "关"))
            return
        v = parse_onoff(arg)
        if v is None:
            self.toast_msg("用法：/stream on|off")
            return
        self.set_cfg("stream", v)
        self.toast_msg("流式输出：" + ("开" if v else "关") + "（仅本次运行有效）")

    def _cmd_effort(self, arg: str) -> None:
        if not arg:
            self._open_effort_picker()
            return
        try:
            meta = self._get_effort_meta()
        except ApiError as e:
            self.toast_msg("无法从服务端获取思考强度档位：" + e.message)
            return
        val = parse_effort_input(arg)
        if not is_effort_allowed(meta, val):
            self.toast_msg(f"服务端不支持该思考强度：{arg}（可选：{effort_usage(meta)}）")
            return
        self._set_effort(val, meta.get("default_level"))

    def _cmd_skill(self, arg: str) -> None:
        parts = (arg or "").split(None, 1)
        sub = parts[0].lower() if parts else ""
        rest = parts[1].strip() if len(parts) > 1 else ""
        if sub in ("", "list", "ls"):
            self._open_skill_picker()
            return
        if sub == "use":
            if not rest:
                self._open_skill_picker()
                return
            it = find_skill(rest)
            if it is None:
                self.toast_msg(f"找不到技能：{rest}（/skill 查看列表）")
                return
            self._use_skill(it)
            return
        if sub in ("off", "none", "clear", "unset"):
            self._use_skill(None)
            return
        if sub == "new":
            bits = rest.split(None, 1)
            if not rest:
                self._open_skill_new()
                return
            if len(bits) == 1:
                self._open_skill_instruction_modal(bits[0], None)
                return
            try:
                data = save_skill(bits[0], bits[1])
            except (ValueError, OSError) as e:
                self.toast_msg(f"保存技能失败：{e}")
                return
            self._open_skill_picker(prefer_sid=data["sid"], note=f"已保存：{data['name']}（未自动启用）")
            return
        if sub == "edit":
            if not rest:
                self._open_skill_edit_picker()
                return
            bits = rest.split(None, 1)
            it = find_skill(bits[0])
            if it is None:
                self.toast_msg(f"找不到技能：{bits[0]}")
                return
            if len(bits) == 1:
                self._open_skill_instruction_modal(it["name"], it)
                return
            try:
                data = save_skill(it["name"], bits[1], sid=it["sid"], created=it.get("created"))
            except (ValueError, OSError) as e:
                self.toast_msg(f"保存技能失败：{e}")
                return
            if self.active_skill and self.active_skill.get("sid") == data["sid"]:
                self.active_skill = {"sid": data["sid"], "name": data["name"], "instruction": data["instruction"]}
                note = f"已保存：{data['name']}（当前启用，已同步）"
            else:
                note = f"已保存：{data['name']}（未自动启用）"
            self._open_skill_picker(prefer_sid=data["sid"], note=note)
            return
        if sub in ("del", "delete", "rm", "remove"):
            if not rest:
                self._open_skill_delete_picker()
                return
            it = find_skill(rest)
            if it is None:
                self.toast_msg(f"找不到技能：{rest}")
                return
            ok = delete_skill(it["sid"])
            if ok and self.active_skill and self.active_skill.get("sid") == it["sid"]:
                self.active_skill = None
            self.toast_msg(f"已删除技能：{it['name']}" if ok else f"删除失败：{it['name']}")
            return
        self.toast_msg("用法：/skill [list|use|off|new|edit|del] ...（输入 /skill 打开列表）")

    def _cmd_exit(self, arg: str) -> None:
        self.running = False

    # ------------------------- 画面构建 -------------------------
    def _message_lines(self, m: Dict[str, Any], width: int, streaming: bool = False) -> List[List[Tuple[str, str]]]:
        lines: List[List[Tuple[str, str]]] = []
        cw = max(8, width - 2)
        rw = max(8, width - 4)
        role = m.get("role")
        if role == "user":
            lines.append([("user_hdr", tr_ui("▌ 你"))])
            for w in wrap_display(m.get("content") or "", cw):
                lines.append([("default", "  " + w)])
        elif role == "assistant":
            hdr: List[Tuple[str, str]] = [("ai_hdr", "▌ AI")]
            if m.get("model"):
                hdr.append(("dim", f" · {m['model']}"))
            if m.get("interrupted"):
                hdr.append(("accent", tr_ui(" · 已中断")))
            lines.append(hdr)
            if m.get("reasoning") and self.cfg.get("show_reasoning", True):
                rlines = wrap_display(m["reasoning"], rw)
                for i, w in enumerate(rlines):
                    lines.append([("reason", ("  │ " if i == 0 else "    ") + w)])
            content = m.get("content") or ""
            if content:
                for w in wrap_display(content, cw):
                    lines.append([("default", "  " + w)])
            elif streaming and not m.get("reasoning"):
                lines.append([("dim", "  …")])
            if not streaming:
                meta = self._tui_meta(m)
                if meta:
                    lines.append([("meta", "  " + meta)])
        elif role == "error":
            lines.append([("error", tr_ui("▌ 请求失败"))])
            for w in wrap_display(m.get("content") or "", cw):
                lines.append([("error", "  " + w)])
        lines.append([])
        return lines

    def _tui_meta(self, m: Dict[str, Any]) -> str:
        u = m.get("usage") or {}
        if not u and m.get("interrupted"):
            return ""
        parts = [f"{float(m.get('elapsed') or 0):.2f}s"]
        if u.get("prompt") is not None or u.get("completion") is not None:
            parts.append(tr_ui(f"输入 {u.get('prompt', '?')} → 输出 {u.get('completion', '?')} tokens"))
            if u.get("reasoning"):
                parts.append(tr_ui(f"思考 {u['reasoning']}"))
            if u.get("cache_hit"):
                parts.append(tr_ui(f"缓存命中 {u['cache_hit']}"))
        else:
            parts.append(tr_ui("未返回 token 用量"))
        if m.get("finish_reason") in ("length", "MAX_TOKENS"):
            parts.append(tr_ui("已达输出上限"))
        return " · ".join(parts)

    def _transcript_lines(self, cols: int) -> List[List[Tuple[str, str]]]:
        show_r = bool(self.cfg.get("show_reasoning", True))
        sig = tuple((id(m), m.get("role"), len(m.get("content") or ""),
                     len(m.get("reasoning") or ""), bool(m.get("interrupted")),
                     bool(m.get("usage"))) for m in self.items)
        key = (sig, cols, show_r, ui_lang())
        if key != self._cache_key:
            width = max(10, cols - 2)
            lines: List[List[Tuple[str, str]]] = []
            for m in self.items:
                lines.extend(self._message_lines(m, width, streaming=False))
            self._cache_lines = lines
            self._cache_key = key
        lines = list(self._cache_lines)
        if self.busy and self.pending is not None:
            width = max(10, cols - 2)
            pm = {"role": "assistant", "content": self.pending.get("content", ""),
                  "reasoning": self.pending.get("reasoning", ""),
                  "model": self.pending.get("model", "")}
            lines.extend(self._message_lines(pm, width, streaming=True))
        return lines

    def _render_seg_line(self, segs: List[Tuple[str, str]]) -> str:
        return "".join(self._style(style, text) for style, text in segs)

    def _build_modal(self, cols: int, main_h: int) -> Tuple[List[str], Optional[Tuple[int, int]], str]:
        m = self.modal
        assert m is not None
        pal = self.pal
        kind = m["kind"]
        footer = tr_ui(m.get("footer", "Esc 关闭"))
        boxw = min(cols - 6, 80)
        if boxw < 30:
            boxw = max(20, cols - 2)
        inner = max(10, boxw - 4)
        left_pad = max(0, (cols - boxw) // 2)
        lp = " " * left_pad
        avail_inner = max(1, main_h - 2)

        content_lines: List[Tuple[str, str]] = []
        cursor_rel: Optional[Tuple[int, int]] = None

        if kind == "picker":
            items = m.get("items") or []
            if not items:
                content_lines.append(("default", " " * inner))
            else:
                win = max(1, avail_inner - 2)
                sel = max(0, min(int(m.get("sel", 0)), len(items) - 1))
                m["sel"] = sel
                sc = int(m.get("scroll", 0))
                if sel < sc:
                    sc = sel
                if sel >= sc + win:
                    sc = sel - win + 1
                sc = max(0, min(sc, max(0, len(items) - win)))
                m["scroll"] = sc
                tlabels = [str(it.get("label", "")) if it.get("raw_label") else tr_ui(str(it.get("label", "")))
                           for it in items]
                label_w = max(display_width(s) for s in tlabels)
                label_w = min(max(label_w, 6), max(6, inner - 20))
                content_lines.append(("default", " " * inner))
                for i in range(sc, min(len(items), sc + win)):
                    it = items[i]
                    chosen = i == sel
                    num = it.get("num")
                    numtxt = f"{num} " if num else "  "
                    label = pad_display(truncate_display(tlabels[i], label_w), label_w)
                    desc = str(it.get("desc", "") or "") if it.get("raw_desc") else tr_ui(str(it.get("desc", "") or ""))
                    text = f"{numtxt}{label}  {desc}".rstrip()
                    text = truncate_display(text, inner - 2)
                    text = " " + pad_display(text, inner - 2) + " "
                    content_lines.append(("selected" if chosen else "default", text))
                content_lines.append(("default", " " * inner))
        elif kind == "input":
            label = tr_ui(str(m.get("label", "› ")))
            buf = str(m.get("buffer", ""))
            cur = max(0, min(int(m.get("cursor", 0)), len(buf)))
            shown = ("*" * len(buf)) if m.get("masked") else buf
            lw = display_width(label)
            avail = max(4, inner - lw - 2)
            vis, curx = fit_input(shown, cur, avail)
            content_lines.append(("default", " " * inner))
            content_lines.append(("default", pad_display(truncate_display(" " + label + vis, inner), inner)))
            content_lines.append(("default", " " * inner))
            cursor_rel = (1, 1 + lw + curx)
        elif kind == "info":
            raw_lines = m.get("lines") or []
            keep_raw = bool(m.get("raw_lines"))
            wrapped: List[str] = []
            for ln in raw_lines:
                ln_s = str(ln) if keep_raw else tr_ui(str(ln))
                if ln_s == "":
                    wrapped.append("")
                else:
                    wrapped.extend(wrap_display(ln_s, inner))
            win = max(1, avail_inner)
            sc = int(m.get("scroll", 0))
            sc = max(0, min(sc, max(0, len(wrapped) - win)))
            m["scroll"] = sc
            shown_lines = wrapped[sc:sc + win]
            for ln in shown_lines:
                content_lines.append(("default", pad_display(truncate_display(ln, inner), inner)))
            if not content_lines:
                content_lines.append(("default", " " * inner))

        content_lines = content_lines[:max(1, main_h - 2)]
        raw_title = str(m.get("title", ""))
        title = " " + (raw_title if m.get("raw_title") else tr_ui(raw_title)) + " "
        title = truncate_display(title, max(4, boxw - 5))
        fill = max(0, boxw - 3 - display_width(title))
        top = "┌─" + title + "─" * fill + "┐"
        bottom = "└" + "─" * (boxw - 2) + "┘"
        box: List[str] = [pal.dim(top)]
        for style, text in content_lines:
            padded = pad_display(truncate_display(text, inner), inner)
            box.append(pal.dim("│ ") + self._style(style, padded) + pal.dim(" │"))
        box.append(pal.dim(bottom))
        lines_all = [lp + ln for ln in box]
        top_pad = max(0, (main_h - len(lines_all)) // 2)
        out_lines: List[str] = [""] * top_pad + lines_all
        while len(out_lines) < main_h:
            out_lines.append("")
        out_lines = out_lines[:main_h]
        cursor_frame = None
        if cursor_rel is not None:
            ci, ccol = cursor_rel
            crow = 2 + top_pad + 1 + ci
            cabs = left_pad + 2 + ccol
            cursor_frame = (crow, cabs)
        return out_lines, cursor_frame, footer

    def _sliding_bar(self, labels: List[str], sel: int, cols: int, highlight: bool = True, sep: str = "│") -> str:
        """单行选择条：选中项反色显示；终端较窄时只显示选中项附近并可 ‹ › 滑动。"""
        n = len(labels)
        if n == 0:
            return ""
        sel = max(0, min(sel, n - 1))
        sep_w = display_width(sep)
        widths = [display_width(l) for l in labels]
        total = sum(widths) + (n - 1) * sep_w
        if total + 1 <= cols:
            left, right = 0, n - 1
        else:
            budget = max(1, cols - 4)
            left = right = sel
            used = widths[sel]
            added = True
            while added:
                added = False
                if right + 1 < n and used + sep_w + widths[right + 1] <= budget:
                    right += 1
                    used += sep_w + widths[right]
                    added = True
                if left - 1 >= 0 and used + sep_w + widths[left - 1] <= budget:
                    left -= 1
                    used += sep_w + widths[left]
                    added = True
        parts: List[str] = []
        if left > 0:
            parts.append(self.pal.dim("‹"))
        for i in range(left, right + 1):
            if i > left:
                parts.append(self.pal.dim(sep))
            if i == sel and highlight:
                parts.append(self._style("selected", labels[i]))
            else:
                parts.append(labels[i])
        if right < n - 1:
            parts.append(self.pal.dim("›"))
        return " " + "".join(parts)

    def _menu_line(self, cols: int) -> str:
        """底部菜单栏：当前项反色显示；终端较窄时只显示选中项附近并可 ‹ › 滑动。"""
        n = len(TUI_MENU)
        sel = max(0, min(self.menu_idx, n - 1))
        self.menu_idx = sel
        labels = [tr_ui(lab) for _, lab in TUI_MENU]
        return self._sliding_bar(labels, sel, cols, highlight=not self._focus_is_quick())

    def _quick_line(self, cols: int) -> str:
        labels = self._quick_labels()
        sel = self.focus_idx if self._focus_is_quick() else 0
        return self._sliding_bar(labels, sel, cols, highlight=self._focus_is_quick(), sep=" │ ")

    def build_frame(self) -> Tuple[List[str], Optional[int], Optional[int]]:
        cols, rows = self.size()
        # 旧版 Windows 控制台（conhost）在写满最后一列时会立即自动换行，再遇到 \r\n
        # 就会多占一行，导致整帧上滚、顶栏丢失并留下残字（如左上角残留的“息、”）。
        # 因此固定预留最右一列：所有帧内容的显示宽度最多为 cols - 1。
        cols = max(1, cols - 1)
        pal = self.pal
        main_h = max(1, rows - 7)

        # 顶栏
        u = self.usage
        right_parts = [tr_ui(f"{len(self.chat_items())} 条消息")]
        if u.get("prompt") is not None or u.get("completion") is not None:
            right_parts.append(f"↑{u.get('prompt', 0)} ↓{u.get('completion', 0)}")
        right_plain = " · ".join(right_parts) + " "
        brand = " aichat"
        rest = f" · {self.cfg['provider']} · {self.cfg['model']}"
        if self.active_skill:
            rest += (f" · Skill:{self.active_skill.get('name', '')}" if ui_lang() == "en"
                     else f" · 技能:{self.active_skill.get('name', '')}")
        if self.session_title:
            rest += f" · {self.session_title}"
        rw = display_width(right_plain)
        if display_width(brand) + display_width(rest) + rw > cols:
            avail = max(0, cols - rw - display_width(brand))
            rest = truncate_display(rest, avail)
        gap = max(0, cols - display_width(brand) - display_width(rest) - rw)
        header = pal.bold(brand) + pal.dim(rest) + (" " * gap) + pal.dim(right_plain)
        rule = pal.dim("─" * cols)

        cursor_row: Optional[int] = None
        cursor_col: Optional[int] = None

        if self.modal is not None:
            main_rendered, cursor_frame, footer = self._build_modal(cols, main_h)
            input_line = ""
            hint_text = footer
            hint_style = "dim"
            if cursor_frame is not None:
                cursor_row, cursor_col = cursor_frame
        else:
            tlines = self._transcript_lines(cols)
            total = len(tlines)
            max_scroll = max(0, total - main_h)
            if self.scroll > max_scroll:
                self.scroll = max_scroll
            start = max(0, total - main_h - self.scroll)
            view = tlines[start:start + main_h]
            main_rendered = [self._render_seg_line(segs) for segs in view]
            while len(main_rendered) < main_h:
                main_rendered.append("")

            pitems = self._palette_items()
            if pitems:
                max_show = min(8, len(pitems), max(1, main_h))
                sel = max(0, min(self.pal_idx, len(pitems) - 1))
                self.pal_idx = sel
                start_i = max(0, min(sel - max_show // 2, len(pitems) - max_show))
                shown = pitems[start_i:start_i + max_show]
                name_w = max(display_width(c[0]) for c in pitems)
                arg_disp = [tr_ui(c[1]) for c in shown]
                desc_disp = [tr_ui(c[2]) for c in shown]
                arg_w = max(display_width(a) for a in arg_disp)
                pal_lines = []
                for j, cmd in enumerate(shown):
                    idx = start_i + j
                    selected = idx == sel
                    marker = " ▸ " if selected else "   "
                    text = f"{marker}/{cmd[0]}"
                    text += " " * max(1, name_w - display_width(cmd[0]) + 1) + arg_disp[j]
                    if cmd[2]:
                        text += " " * max(1, arg_w - display_width(arg_disp[j]) + 1) + desc_disp[j]
                    text = truncate_display(text, cols)
                    text = pad_display(text, cols)
                    pal_lines.append(self._style("selected" if selected else "palette", text))
                for j, pl in enumerate(pal_lines):
                    main_rendered[main_h - len(pal_lines) + j] = pl

            prompt = pal.cyan_bold(" › ")
            avail = max(4, cols - 3 - 1)
            if self.input:
                vis, curx = fit_input(self.input, self.cursor, avail)
                input_line = prompt + vis
            else:
                input_line = prompt + pal.dim(truncate_display(
                    tr_ui("输入消息，或 ←→ 选菜单/快捷设置，Enter 打开，/ 命令…"), avail))
                curx = 0
            cursor_row = 2 + main_h + 1
            cursor_col = 3 + curx

            now = time.time()
            if self.toast and now < self.toast_until:
                hint_text = self.toast
                hint_style = "accent"
            elif self.busy:
                spinner = SPIN_FRAMES[int(now * 10) % len(SPIN_FRAMES)]
                hint_text = f"{spinner} {tr_ui(self._busy_label())} {max(0.0, now - self.gen_started):.1f}s · {tr_ui('Esc 中断生成')}"
                hint_style = "dim"
            elif pitems:
                hint_text = "↑↓ 选择 · Enter 执行 · Tab 补全 · Esc 取消"
                hint_style = "dim"
            else:
                if self._focus_is_quick():
                    hint_text = "快捷设置：←→ 选择 · Enter 切换/打开 · ↓ / Esc 返回菜单 · ↑ 同排"
                else:
                    hint_text = "←→ 选择 · ↑ 到快捷设置 · Enter 打开 · ↓ 历史(有输入时) · Tab 命令 · PgUp/PgDn 翻页 · Ctrl+C 清空 · Ctrl+D 退出"
                hint_style = "dim"

        hint_text = tr_ui(hint_text)
        hint_line = self._style(hint_style, truncate_display(hint_text, cols))
        if self.modal is not None:
            quick_line = ""
            menu_line = ""
        else:
            quick_line = self._quick_line(cols)
            menu_line = self._menu_line(cols)
        frame = [header, rule] + main_rendered + [rule, input_line, hint_line, quick_line, menu_line]
        return frame, cursor_row, cursor_col

    def render(self) -> None:
        cols, rows = self.size()
        frame, cr, cc = self.build_frame()
        if len(frame) < rows:
            frame = frame + [""] * (rows - len(frame))
        elif len(frame) > rows:
            frame = frame[:rows]
        parts = ["\x1b[H"]
        for line in frame[:-1]:
            parts.append(line)
            parts.append("\x1b[0m\x1b[K\r\n")
        parts.append(frame[-1])
        parts.append("\x1b[0m\x1b[K")
        if cr is not None and cc is not None:
            parts.append(f"\x1b[{cr + 1};{cc + 1}H\x1b[?25h")
        else:
            parts.append("\x1b[?25l")
        sys.stdout.write("".join(parts))
        sys.stdout.flush()

    def run(self) -> int:
        ensure_active_chat_file()
        if not self.tty_io:
            return 0
        console_tok = _win_disable_quick_edit()
        sys.stdout.write("\x1b[?1049h\x1b[?25l\x1b[2J\x1b[H")
        sys.stdout.flush()
        try:
            start_key_reader(self.q)
            self.dirty = True
            while self.running:
                try:
                    try:
                        ev = self.q.get(timeout=0.05)
                    except queue.Empty:
                        ev = None
                    while ev is not None:
                        self.on_event(ev)
                        try:
                            ev = self.q.get_nowait()
                        except queue.Empty:
                            ev = None
                    now = time.time()
                    if now - self.last_size_check > 0.2:
                        self.last_size_check = now
                        sz = self.size()
                        if sz != self._size_cache:
                            self._size_cache = sz
                            self.dirty = True
                    if self.busy and now - self.last_tick > 0.1:
                        self.last_tick = now
                        self.dirty = True
                    if self.dirty and (not self.busy or now - self.last_render > 0.04):
                        self.render()
                        self.dirty = False
                        self.last_render = now
                except KeyboardInterrupt:
                    # Windows 下 Ctrl+C 可能以信号形式到达主线程：统一按 Ctrl+C 键处理
                    self.on_event(("input", ("key", "CTRL_C")))
                    self.dirty = True
        finally:
            sys.stdout.write("\x1b[0m\x1b[?25h\x1b[?1049l")
            sys.stdout.flush()
            _win_restore_console(console_tok)
        return 0


def run_tui(cfg: Dict[str, Any], args: argparse.Namespace) -> int:
    if os.name == "nt" and sys.stdout.isatty():
        if not _enable_windows_vt():
            # 控制台不支持 ANSI 时退回行模式
            App(cfg, args).interactive()
            return 0
    opener = make_opener(getattr(args, "proxy", None))
    app = TuiApp(cfg, args, opener)
    try:
        return app.run()
    except Exception as e:  # 离开全屏后再报错
        print(f"界面异常退出：{e}", file=sys.stderr)
        return 1


# ---------------------------------------------------------------------------
# 命令行参数
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="aichat.py",
        description="纯聊天命令行 AI 终端（不包含任何工具调用），优先适配 DeepSeek 官方 API。",
    )
    ap.add_argument("prompt", nargs="?", help="一次性提问并输出回答后退出；传 - 表示从标准输入读取")
    ap.add_argument("--provider", help="本次运行使用的服务商（不写入配置）")
    ap.add_argument("--model", help="本次运行使用的模型")
    ap.add_argument("--api-key", dest="api_key", help="本次运行使用的 API Key")
    ap.add_argument("--base-url", dest="base_url", help="临时覆盖当前服务商的 base_url")
    ap.add_argument("--system", help="临时覆盖系统提示词")
    ap.add_argument("--temperature", type=float, help="临时设置 temperature")
    ap.add_argument("--top-p", dest="top_p", type=float, help="临时设置 top_p")
    ap.add_argument("--max-tokens", dest="max_tokens", type=int, help="临时设置 max_tokens")
    ap.add_argument("--no-stream", action="store_true", help="关闭流式输出")
    ap.add_argument("--hide-reasoning", action="store_true", help="不显示思考过程")
    ap.add_argument("--show-reasoning", action="store_true", help="显示思考过程（默认开启）")
    ap.add_argument("--effort", "--reasoning-effort", dest="effort",
                    help="思考强度：default|none|<服务端档位>（档位从服务端 /models 获取，仅本次运行有效）")
    ap.add_argument("--skill", help="手动启用一个自定义技能（名称或序号，仅本次运行有效；不会自动选择技能）")
    ap.add_argument("--proxy", help="HTTP/HTTPS 代理，如 http://127.0.0.1:7890（默认读取系统代理环境变量；代理端口连不上时自动回退直连）")
    ap.add_argument("--timeout", type=float, help="请求超时秒数（默认 300）")
    ap.add_argument("--quiet", action="store_true", help="一次性模式下不输出思考过程与用量信息")
    ap.add_argument("--no-color", action="store_true", help="关闭彩色输出")
    ap.add_argument("--plain", action="store_true", help="不使用全屏界面，改用简单行模式（管道/脚本无需此参数）")
    ap.add_argument("--lang", choices=["zh", "en"], default=None,
                    help="界面语言：zh 中文 / en English（仅本次运行有效；持久切换用 /lang）")
    ap.add_argument("--version", action="version", version=f"aichat {VERSION}")
    return ap


def apply_cli_overrides(cfg: Dict[str, Any], args: argparse.Namespace) -> Optional[str]:
    """把命令行参数作为临时覆盖应用到内存配置（保存配置时会被还原）。"""
    eph = cfg.setdefault("_ephemeral", {})

    def top(key: str, value: Any) -> None:
        if key not in eph:
            eph[key] = cfg.get(key)
        cfg[key] = value

    if args.provider:
        name = str(args.provider).strip().lower()
        if name not in cfg["providers"]:
            return f"未知服务商：{args.provider}（用 /provider 查看可用列表）"
        top("provider", name)
        newp = cfg["providers"][name]
        if not args.model and cfg["model"] not in (newp.get("models") or []):
            dm = newp.get("default_model")
            if dm:
                top("model", dm)
    if args.model:
        top("model", args.model)
    if args.system is not None:
        top("system", args.system)
    if args.temperature is not None:
        top("temperature", args.temperature)
    if args.top_p is not None:
        top("top_p", args.top_p)
    if args.max_tokens is not None:
        top("max_tokens", args.max_tokens)
    if args.no_stream:
        top("stream", False)
    if args.hide_reasoning:
        top("show_reasoning", False)
    if args.show_reasoning:
        top("show_reasoning", True)
    if args.effort is not None:
        # 档位不本地写死：原样记录下来，由 main 向服务端 /models 获取元数据后校验
        top("reasoning_effort", parse_effort_input(args.effort))
    if args.skill:
        it = find_skill(args.skill)
        if it is None:
            return f"找不到自定义技能：{args.skill}（技能全部由用户创建，目录：{skills_dir()}）"
        cfg["_cli_skill"] = dict(it)
    if args.timeout is not None:
        top("timeout", args.timeout)

    p = cfg["providers"][cfg["provider"]]
    if args.base_url:
        pe = p.setdefault("_ephemeral", {})
        if "base_url" not in pe:
            pe["base_url"] = p.get("base_url", "")
        p["base_url"] = args.base_url
    if args.api_key:
        p["_cli_key"] = args.api_key
    return None


def main(argv: Optional[List[str]] = None) -> int:
    _setup_stdio()
    parser = build_parser()
    args = parser.parse_args(argv)
    init_ui_lang(getattr(args, "lang", None))
    cfg = load_config()
    err = apply_cli_overrides(cfg, args)
    if err:
        print(tr_ui("错误：") + tr_ui(err), file=sys.stderr)
        return 2
    if args.effort is not None:
        opener = make_opener(getattr(args, "proxy", None))
        try:
            meta = cached_effort_meta(cfg, opener, {}, force=True)
        except ApiError as e:
            print("错误：无法从服务端获取思考强度档位：" + e.message, file=sys.stderr)
            return 2
        val = cfg.get("reasoning_effort")
        if not is_effort_allowed(meta, val):
            print(f"错误：无效的思考强度：{args.effort}（服务端可选：{effort_usage(meta)}）", file=sys.stderr)
            return 2
    if args.prompt is not None:
        app = App(cfg, args, oneshot_prompt=args.prompt)
        return app.run_oneshot(app.oneshot_prompt)
    interactive_tty = sys.stdin.isatty() and sys.stdout.isatty()
    if interactive_tty and not args.plain and os.environ.get("TERM") != "dumb":
        return run_tui(cfg, args)
    App(cfg, args).interactive()
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\n已退出。")
        sys.exit(130)