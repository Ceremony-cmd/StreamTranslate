# 幕译 · 实时屏幕翻译与智能助手（StreamTranslate）

一款面向 Windows 的屏幕字幕实时识别翻译工具：框选屏幕上的字幕区域后，自动完成 **OCR 识别 → 跨帧共识稳定 → 大模型流式翻译**，并内置对话面板与可调用工具的通用 Agent。

## 功能特性

- **实时字幕识别**：基于 RapidOCR（PaddleOCR v5 / ONNX Runtime）的屏幕区域 OCR，支持运动背景下的跨帧共识投票与滞回防抖，同一句字幕在下一句出现前保持稳定不跳变。
- **流式翻译**：支持本地 Ollama（默认 `qwen2.5:7b`）与 OpenAI 兼容 API（默认 DeepSeek）两种后端，逐字流式输出译文。
- **电影字幕场景适配**：结合上下句语境保持人称、语气一致，俚语/习语口语化翻译；人名、角色名、作品名等专有名词原样保留。
- **悬浮控制栏**：框选字幕区域、实时监控开关、截屏、对话框勾选隐藏等操作集中在一个可拖动的小窗中。
- **对话面板**：内置多轮对话，支持上传图片 / 截屏附加（通过 OCR 提取文字内容）。
- **Agent 模式**：基于大模型函数调用，提供 `run_command`、`read_file`、`write_file`、`list_dir`、`ocr_region`、`http_get`、`screenshot_region`、`python_execute` 等工具。

## 直接下载使用（推荐）

前往本仓库的 **Releases** 页面，下载 `StreamTranslate_v1.0.0_windows_x64.zip`，解压后双击 `StreamTranslate.exe` 即可运行，无需安装 Python 环境。

- 系统要求：Windows 10 / 11 x64
- 解压后请保持 `StreamTranslate.exe` 与 `_internal` 文件夹在同一目录
- 首次运行需要配置翻译模型（见下方「模型配置」）

## 模型配置

程序启动后在顶部「模型来源」面板中选择：

1. **本地 Ollama**：先安装 [Ollama](https://ollama.com/)，执行 `ollama pull qwen2.5:7b`，保持 `ollama serve` 运行（默认地址 `http://127.0.0.1:11434`）。
2. **在线 API**：填入 OpenAI 兼容接口的 API Key（默认 `https://api.deepseek.com`，模型 `deepseek-chat`，可在 `config.py` 中修改）。

## 从源码运行

需要 Python 3.11（Windows）。

```bash
pip install -r requirements.txt
python main.py
```

## 自行打包 exe

```bash
pip install pyinstaller
python build_exe.py
```

打包产物默认输出到 `dist/` 目录（本仓库 Release 中的压缩包即由该方式生成）。

## 目录结构

```
main.py                 主窗口、悬浮控制栏、OCR/翻译调度与界面逻辑
ocr_engine.py           RapidOCR 识别、预处理、后处理、稳定器与去抖
ocr_engine_easyocr.py   EasyOCR 备用实现（默认未启用）
translator.py           Ollama / API 流式翻译与提示词构造
llm_api.py              OpenAI 兼容 API 客户端
screen_capture.py       屏幕区域框选与截图
chat_panel.py           对话面板
model_source.py         模型来源选择面板
config.py               全局配置（模型、阈值、接口地址等）
agent/                  Agent 循环与工具集
hooks/                  PyInstaller runtime hook
resources/              应用图标资源
build_exe.py            PyInstaller 打包脚本
```

## 说明

- 本项目仅用于个人学习与字幕辅助阅读，请遵守相关软件与内容的使用条款。
- 翻译质量取决于所选大模型，建议使用 7B 及以上参数模型或在线 API。
