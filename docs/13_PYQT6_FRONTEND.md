# 13 PyQt6 前端

## 1. 架构与职责

第十一阶段使用 PyQt6 构建桌面客户端，模型继续留在 FastAPI 服务端：

- `frontend/api_client.py`：标准库 HTTP 客户端，提交文本/WAV、轮询、会话和音频 URL。
- `frontend/workers.py`：`FunctionWorker(QThread)` 在后台执行阻塞请求并发出结果/错误信号。
- `frontend/main_window.py`：API 地址、文本输入、WAV 选择、状态、历史、中断、清空和播放按钮。
- `frontend/app.py`：QApplication 入口。
- `scripts/verify_frontend.py`：真实窗口验证、健康检查、字体配置、截图和退出。

前端进程不加载 Qwen、Whisper 或 Melo。提交和轮询都在 QThread 中执行，避免模型加载和 ASR 阻塞 UI。活动任务期间禁用提交，完成任务后恢复；完成/失败会清空活动任务 ID，退出时先处理活动任务和工作线程。

本地 FastAPI 客户端显式禁用系统代理，避免 Windows 本机代理把 `127.0.0.1` 请求转发到其他服务。跨 Windows/WSL 端口不可用时，验证在同一 WSL 环境内进行。

## 2. 启动

安装：

```bash
.tools/bin/uv pip install --python .venv-wsl/bin/python -r requirements/desktop.txt
```

启动服务：

```bash
.venv-wsl/bin/python -m uvicorn backend.app:app --host 127.0.0.1 --port 8765
```

启动桌面：

```bash
.venv-wsl/bin/python -m frontend.app
```

输入文本后点击“发送文本”，或点击“选择 WAV”。任务状态和历史由 FastAPI 返回，播放按钮仅在存在合成音频时启用。当前播放使用 `QMediaPlayer` 和 `QAudioOutput`，实际音频设备/扬声器需要单独验收。

## 3. 自动化测试

- API 客户端：健康检查、文本提交、轮询、multipart 上传、404 和直连代理配置。
- QThread：结果和错误信号。
- 离屏主窗口：初始/活动按钮、完成结果、历史、播放状态、错误恢复和会话清空。
- Windows/WSL 全量测试为 152 项及 43 个子测试，使用 `QT_QPA_PLATFORM=offscreen`。

## 4. 真实桌面联调

验证命令：

```bash
QT_QPA_PLATFORM=offscreen .venv-wsl/bin/python scripts/verify_frontend.py \
  --fresh \
  --audio logs/asr/dialogue-ml-02.wav \
  --screenshot evaluation/frontend.png \
  --timeout 700
```

脚本执行实际 FastAPI 和模型调用：

1. 健康检查通过后清空验证会话。
2. 文本“请用一句话说明什么是机器学习。”提交并轮询。
3. 继续上传“它有哪些实际应用？”WAV。
4. 最终截取真实 PyQt 窗口并正常退出。

最终窗口状态为 `completed`，显示两轮中文回答，播放按钮已启用。截图：`evaluation/frontend.png`。

![PyQt6 双轮语音助手界面](../evaluation/frontend.png)

## 5. 当前边界

- 最终联调在 WSL 的 Qt offscreen 后端完成，界面和模型结果真实，但没有声称物理显示器或扬声器验证。
- Windows 窗口已实际打开并检查，完整模型联调最终在同一 WSL 内完成，避免跨系统端口和防火墙差异。
- 当前是单会话桌面客户端，不包含多用户、账户、公网认证或 Jetson UI 部署。
- 播放按钮和 QMediaPlayer 路径已实现，实际播放设备、打断播放和连续队列仍待验证。
- ASR/TTS 的识别与发音质量继续沿用前阶段限制，UI 成功不代表语义必然正确。

下一阶段 Jetson 部署将复用当前 FastAPI 和桌面客户端，分别验证 ARM64 服务、音频设备和端到端延迟。
