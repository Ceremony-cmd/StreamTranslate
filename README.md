# Stream Translator / 流式屏幕翻译器

实时 OCR + LLM 流式翻译 + Agent 桌面助手三合一的小工具。

框选屏幕任意区域，自动识别字幕并翻译；支持 Ollama 本地部署和 OpenAI 兼容 API 两种大模型接入方式；内置通用 Agent，可调用 8 个工具（文件读写、Shell 命令、OCR、截图、HTTP 请求等）帮你处理桌面任务。

## 两个版本

| | EasyOCR 版 | RapidOCR 版 |
|---|-----------|------------|
| 引擎 | EasyOCR + Torch | RapidOCR + ONNX Runtime |
| 体积 | ~3–4 GB | ~600 MB |
| 启动 | 首次需加载 Torch CUDA 内核（~10s） | 秒开 |
| OCR 精度 | 中英日联合识别准确率更高 | 单语言识别，速度更快 |
| 依赖 | NVIDIA 驱动（CUDA）可选 | 无 GPU 依赖，纯 CPU |

**建议**：优先用 RapidOCR 版。除非有高精度多语言 OCR 需求再用 EasyOCR 版。

## 快速开始

1. 双击 `stream_translator.exe` 启动
2. 点击「API / 本地部署」按钮 → 填入大模型 API Key（或启动本地 Ollama）
3. 点击「框选区域」→ 在屏幕上拖一个矩形框住字幕
4. 翻译框自动出现，字幕实时翻译
5. 勾选「对话框」→ 底部出现 Agent 对话面板，开 Agent 模式让它帮你干活

## 配置文件

如果想自定义参数，编辑 `config.py` 后重新打包，或在运行时通过界面的「API / 本地部署」面板调整：

- `OCR_LANGS` — OCR 语言（`["en"]` / `["ch_sim","en"]` / `["ja","en"]`）
- `OCR_CONF_THRESHOLD` — OCR 置信度过滤（默认 0.35）
- `API_BASE_URL` / `API_MODEL` / `API_KEY` — API 后端
- `OLLAMA_HOST` / `OLLAMA_MODEL` — Ollama 本地部署

## 目录结构

```
main.py              # 图形界面入口 + 主窗口
ocr_engine.py        # OCR 引擎（RapidOCR 版，原 EasyOCR 版备份为 ocr_engine_easyocr.py）
translator.py        # 本地部署 Ollama 客户端
llm_api.py           # OpenAI 兼容 API 客户端 + 流式 SSE 解析
agent/               # Agent 核心
  loop.py            # ReAct 主循环
  tools.py           # 8 个内置工具
tools.py             # PyInstaller spec 用的独立工具注册表（与 agent/tools.py 是两个东西）
model_source.py      # 模型来源切换面板
config.py            # 全局配置
screen_capture.py    # mss 截屏 + DPI 适配
utils.py             # 日志 / 后处理工具
```

## Agent 工具集

| 工具 | 说明 |
|------|------|
| `run_command` | 执行 PowerShell 命令 |
| `read_file` / `write_file` | 读写文件 |
| `list_dir` | 列目录 |
| `ocr_region` | 对屏幕区域做 OCR |
| `screenshot_region` | 截屏幕区域给 Agent 看（Base64） |
| `http_get` | 公开 URL GET |
| `python_execute` | 受限沙箱里跑 Python |

## 快捷键

| 键 | 功能 |
|----|------|
| `F6` | 框选区域 |
| `Ctrl+Alt+S` | 框选区域（全局） |
| `Ctrl+Alt+Q` | 停止 OCR（全局） |
| 框选后按 `Esc` | 取消框选 |

## 已知限制

- 无 GPU 时 OCR 会慢一些（RapidOCR CPU 单帧 ~200ms）
- 大模型需要你自己部署或有 API Key，程序不内置模型
- Agent 不持久化会话（每次开关都是全新对话）
- Python 黑名单沙箱不是绝对安全，不要让 Agent 执行不可信的脚本

## 许可证

个人学习用途，商用前请联系作者。
