# 12 FastAPI 后端

## 1. 架构

第十阶段在既有 `VoiceAssistant` 上增加 HTTP 服务，不在 Web 层复制会话规则：

- `backend/app.py`：FastAPI 路由、上传校验、错误响应和音频下载。
- `backend/service.py`：`TaskManager` 使用单线程 `ThreadPoolExecutor` 串行处理任务，保护共享会话。
- `backend/factory.py`：构建 Whisper/Qwen/Melo 依赖，Qwen 在首次任务时加载。
- `VoiceAssistant.ask_text()`：文本和 WAV 共用生成、TTS、异常和会话逻辑。

任务状态包括 `queued`、`running`、`interrupting`、`completed`、`interrupted` 和 `error`。每个任务返回 UUID，可轮询结果。活动任务阻止会话清空/保存，已完成任务可以清除。

## 2. API

| 方法 | 路径 | 用途 |
|---|---|---|
| GET | `/api/health` | 健康检查，不加载模型 |
| POST | `/api/tasks/text` | 提交 `{"text":"问题"}`，返回 202 和任务 ID |
| POST | `/api/tasks/audio` | multipart 上传 16 kHz 单声道 PCM16 WAV |
| GET | `/api/tasks/{task_id}` | 查询状态和结构化结果 |
| POST | `/api/tasks/{task_id}/interrupt` | 中断活动任务；已完成返回 409 |
| GET | `/api/session` | 查询状态和完整对话轮次 |
| POST | `/api/session/clear` | 无活动任务时清空会话 |
| POST | `/api/session/save` | 无活动任务时保存会话 |
| GET | `/api/audio/turn-001.wav` | 下载对应轮次 WAV |

上传限制为 20 MiB，只接受 `.wav`，并校验采样率、单声道、PCM16 和非空帧。音频下载只接受 `turn-<数字>.wav`，其他路径返回 404。原始上传和生成 WAV 不进入 Git。

## 3. 运行

安装：

```bash
.tools/bin/uv pip install --python .venv-wsl/bin/python -r requirements/backend.txt
```

启动：

```bash
.venv-wsl/bin/python -m uvicorn backend.app:app --host 127.0.0.1 --port 8765
```

文本任务：

```bash
curl -X POST http://127.0.0.1:8765/api/tasks/text \
  -H "Content-Type: application/json" \
  -d '{"text":"请用一句话说明什么是机器学习。"}'
```

使用返回的 `task_id` 查询：

```bash
curl http://127.0.0.1:8765/api/tasks/<task_id>
```

WAV 上传：

```bash
curl -X POST http://127.0.0.1:8765/api/tasks/audio \
  -F "file=@logs/asr/dialogue-ml-02.wav;type=audio/wav"
```

## 4. 真实 HTTP 验证

WSL Uvicorn、Merged BF16 Qwen、Whisper CPU、Melo CPU。依次同时提交文本和 WAV 任务，TaskManager 串行处理并复用同一模型和会话。

| 请求 | 识别/输入 | 结果 | 整轮 wall |
|---|---|---|---:|
| 文本 | 请用一句话说明什么是机器学习。 | 正确定义机器学习并生成 WAV | 230.494335 秒（含 Qwen 冷加载） |
| WAV | 它有哪些实际应用？ | 承接机器学习，列举图像识别、NLP、推荐系统等 | 18.839665 秒 |

- Qwen 首次加载：220.833964 秒。
- WAV ASR：10.962184 秒，RTF 3.882825。
- 文本 TTS：6.350658 秒音频，wall 2.010097 秒，RTF 0.316518。
- WAV TTS：7.004059 秒音频，wall 2.318362 秒，RTF 0.331003。
- `/api/session` 返回两轮完整问答。
- `/api/audio/turn-002.wav` 返回 `200 audio/wav`，617,802 字节，RIFF 头有效。

完整结果：`evaluation/backend_results.json` 和 `evaluation/backend_report.md`。

## 5. 测试与边界

- FastAPI TestClient 覆盖健康检查、文本任务轮询、空文本、WAV 上传、非法扩展、404、会话清空和安全音频下载。
- TaskManager 测试覆盖后台结果、活动任务中断、活动中清空保护和未知任务。
- Windows/WSL 全量测试为 142 项及 43 个子测试，真实 HTTP 验证在 WSL 单独执行。
- 当前服务监听 `127.0.0.1`，没有声明公网认证、HTTPS、多用户隔离或生产级部署完成。
- 单线程队列保护一个共享会话，后续多用户需要按 session ID 隔离模型会话与任务队列。
- 硬件打断、扬声器播放和 Jetson 服务部署仍待验证。

下一阶段 PyQt6 将通过 HTTP 使用这些接口，不在前端进程中重复加载模型。
