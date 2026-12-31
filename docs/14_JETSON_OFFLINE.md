# 14 Jetson 离线部署包与安装说明

## 1. 部署方式与体积

离线包采用 **GGUF Q4 + Whisper Small + Melo TTS + FastAPI**，不包含 PyTorch、merged HF、F16、Adapter、Checkpoint、GUI 或训练环境。PyQt 前端不是 Jetson 离线服务的必要条件。

本次实际生成的压缩包为 **1,833,889,538 字节（约 1.83 GB / 1.71 GiB）**，低于预设的 3GB 传输上限，因此未生成分卷。文件为 `logs/jetson-offline/EdgeVoice-AI-offline.tar.gz`，SHA-256 已通过校验：`b4f25afe671bedc02c88586371f37bcda2f8aaf379e10c3f73f2af8b34855455`。归档内已核验实时 VAD、连续会话、CLI、ONNX 模型、Whisper 环境配置、蓝牙 `pulse` 输出、CachedTTS 和 GGUF 真实指标修复。

包含：

- 项目代码和 Jetson 安装/运行脚本。
- `edgevoice-qwen3-1.7b-q4_k_m.gguf`，约 1.1 GB。
- `ggml-small.bin`，约 466 MB。
- `ggml-silero-v6.2.0.bin`，约 868 KB。
- `vits-melo-tts-zh_en/`，约 184 MB。
- `silero_vad.onnx`，1,807,522 字节，以及实时 VAD 和连续会话源码。
- llama.cpp b13642、whisper.cpp b5907 源码。
- ARM64 CPython 3.11.12、uv 0.6.14 和 CPython 3.11 AArch64 wheels。

模型、源码、Python 和依赖分别计算 SHA-256，清单位于包外 `SHA256SUMS`。安装过程不需要 sudo，也不访问网络。

## 2. Jetson 前置条件

- Jetson ARM64，目标为 Jetson AGX Orin 64GB。
- 已安装 JetPack 和可用 CUDA 环境。
- `cmake`、`gcc`、`tar` 可用；缺少时先通过 JetPack 安装介质或另一台联网机器准备 `build-essential` 和 `cmake`。
- 建议至少 10 GB 可用磁盘空间，用于模型、源码、构建和运行缓存。
- USB 麦克风与扬声器用于后续实机验收。

JetPack 系统级 `.deb` 不在本部署包内，不能用本包替代 JetPack、驱动或编译器。

## 3. 制作部署包

在本项目 WSL 环境执行：

```bash
bash deployment/jetson/create_offline_bundle.sh
```

输出目录：`logs/jetson-offline/`。

- 压缩包不超过 2.5 GB 时，直接发送 `EdgeVoice-AI-offline.tar.gz`。
- 超过 2.5 GB 时，脚本自动按 2.5 GB 分卷为 `EdgeVoice-AI-offline.tar.gz.part-00`、`part-01` 等。
- `EdgeVoice-AI-offline.tar.gz.sha256` 用于完整压缩包校验；分卷另有 `.parts.sha256`。
- `SHA256SUMS` 用于解压后的源码、模型和依赖校验。

分卷是可选行为，只有压缩包超过阈值才生成。脚本同时打印实际字节数。

## 4. 传输与合并

单包可通过外部介质或其他离线方式发送到 Jetson。分卷时，将全部分卷放在同一目录后合并：

```bash
cat EdgeVoice-AI-offline.tar.gz.part-* > EdgeVoice-AI-offline.tar.gz
```

校验：

```bash
sha256sum -c EdgeVoice-AI-offline.tar.gz.sha256
```

分卷合并校验还可使用：

```bash
sha256sum -c EdgeVoice-AI-offline.tar.gz.parts.sha256
```

## 5. 解压与安装

```bash
mkdir -p ~/edgevoice-bundle
tar -xzf EdgeVoice-AI-offline.tar.gz -C ~/edgevoice-bundle
cd ~/edgevoice-bundle
bash EdgeVoice-AI/deployment/jetson/install_offline.sh
```

默认安装到 `~/EdgeVoice-AI`。可覆盖：

```bash
EDGEVOICE_HOME="$HOME/EdgeVoice-AI" bash EdgeVoice-AI/deployment/jetson/install_offline.sh
```

安装脚本会：

1. 检查 ARM64、CMake、GCC 和 tar。
2. 复制代码、模型和上游源码。
3. 解压 ARM64 CPython 与 uv，创建 `.venv`。
4. 仅从包内 wheels 安装后端依赖，不使用网络索引。
5. 在 Jetson 原生构建 llama.cpp 和 whisper.cpp CUDA 后端。

## 6. 启动离线服务

```bash
cd ~/EdgeVoice-AI
source deployment/jetson/env.sh
bash deployment/jetson/run_offline.sh
```

`env.sh` 设置：

- `EDGEVOICE_QWEN_BACKEND=gguf`
- Jetson 原生 `llama-cli` 和 Q4 模型路径
- Jetson 原生 `whisper-cli`，并通过 `EDGEVOICE_WHISPER_GPU=1` 使用 CUDA
- 播放使用 `aplay` 子进程和 `pulse` 设备，跟随 PulseAudio 默认输出；当前已切换到蓝牙耳机 F3
- `.venv/bin` 与原生动态库路径

默认只监听 `127.0.0.1:8765`。可用 `EDGEVOICE_HOST` 和 `EDGEVOICE_PORT` 覆盖。

健康检查：

```bash
curl http://127.0.0.1:8765/api/health
```

提交文本：

```bash
curl -X POST http://127.0.0.1:8765/api/tasks/text \
  -H "Content-Type: application/json" \
  -d '{"text":"请用一句话说明什么是机器学习。"}'
```

根据返回的 `task_id` 查询：

```bash
curl http://127.0.0.1:8765/api/tasks/<task_id>
```

上传 WAV：

```bash
curl -X POST http://127.0.0.1:8765/api/tasks/audio \
  -F "file=@/path/to/question.wav;type=audio/wav"
```

回答 WAV 通过 `/api/audio/turn-<编号>.wav` 下载或播放。

## 7. 断网验收结果

以下项目已在 Jetson 断网状态实际完成，证据见 [Jetson 主验收报告](../evaluation/jetson_report.md)：

- Wi-Fi 关闭且外网 DNS 解析失败，USB 控制与本地 FastAPI 保持正常；服务断网冷启动健康检查通过。
- 文本与 WAV 任务均 completed，分阶段 ASR/Qwen/TTS 和整轮 wall 已保存为结构化 JSON。
- UM10 经 PulseAudio 获得真实人声，完整实时问答正确识别主问题、生成回答并经蓝牙耳机实际播出。
- 播放与打断通过，最终实时程序正常关闭，主回答处理/播放错误均为 0。
- 一次“极其学习”误识别和一次 0.418 秒环境噪声误切分仍作为质量边界保留。

复测时可运行：

```bash
cd ~/EdgeVoice-AI
source deployment/jetson/env.sh
python voice/realtime_chat.py \
  --device pulse \
  --duration 60 \
  --report logs/realtime/conversation-report.json
```

只有新的 Jetson 实机日志才能证明后续修改仍未破坏 ARM64、CUDA、音频设备和离线链路；CI 与 x86_64 结果不能替代实机复测。

## 8. 常见问题

- **缺少 CMake/GCC**：先准备 JetPack 构建工具，安装脚本会明确退出，不会静默下载。
- **Python 版本不符**：使用包内 ARM64 CPython 3.11.12，不需要替换 Jetson 系统 Python。
- **模型文件校验失败**：重新传输完整包或全部分卷，不要继续安装。
- **附件大小**：优先直接发送单包；只有超过 2.5 GB 才使用分卷，合并后再校验。
- **音频设备问题**：它与离线模型是否可运行是不同验收项，应分别检查 ALSA/USB 设备和服务日志。
