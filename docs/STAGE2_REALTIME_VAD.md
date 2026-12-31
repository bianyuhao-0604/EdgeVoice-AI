# Stage 2：实时麦克风、Silero VAD 与连续语音会话

## 1. 范围与当前状态

本阶段新增独立的持续麦克风采集、Silero VAD 自动断句和 PCM16 WAV 保存模块，并在后续集成中接入现有 VoiceAssistant，不修改 Whisper、Qwen、TTS 或 FastAPI 的公共职责。

实现文件为 `voice/realtime_vad.py`、`voice/realtime_conversation.py` 和 `voice/realtime_chat.py`，无硬件单元测试位于对应 `tests/test_realtime_*.py`。Jetson 已完成 UM10 60 秒持续采集、PulseAudio 真实人声、完整实时问答、蓝牙播放与打断验收；断网主回答正确且处理/播放错误为 0。主证据见 [Jetson 实机验证报告](../evaluation/jetson_report.md)。误识别和 0.418 秒短噪声误切分仍保留为质量边界。

## 2. 实时音频架构

```text
UM10 USB Microphone
        |
        v
sounddevice.InputStream (int16 / 16 kHz / Mono / 512 samples)
        |
        v
Audio Callback：复制单声道数据、非阻塞入队
        |
        v
AudioFrameQueue：有界 Queue，默认 128 blocks
        |
        v
VAD Processing Thread：int16 -> float32、512-sample 分块
        |
        v
sherpa-onnx VoiceActivityDetector（CPU）
        |
        v
完成片段出队并立即复制 -> SegmentWriter -> logs/realtime/segment_NNN.wav
```

职责划分：

- `RealtimeVADConfig`：集中管理设备和 VAD 参数，并在启动前校验。
- `AudioCapture`：管理 `InputStream` 生命周期、回调状态和采集错误。
- `AudioFrameQueue`：隔离采集与处理线程，限制队列容量并统计丢块。
- `SileroVADProcessor`：调用 Sherpa VAD、检测起止状态、取出完成片段并记录处理耗时。
- `SpeechSegment` / `SavedSpeechSegment`：保存片段音频、起止时间、幅度指标和输出信息。
- `SegmentWriter`：复用 `voice.audio.write_pcm16_wav()` 写文件，防止同一片段重复保存。
- `RealtimeVADRecorder`：协调线程、超时、Ctrl+C、异常退出、flush 和运行统计。

## 3. Silero VAD 工作原理

Silero VAD 对每个音频窗口判断语音概率。`threshold` 是语音判定阈值；短于 `min_speech_duration` 的候选语音被抑制，达到 `min_silence_duration` 的连续静音结束当前片段。持续超过 `max_speech_duration` 的语音会被强制切分，防止片段无限增长。

本模块使用独立的 ONNX 模型：

```text
models/vad/silero_vad.onnx
```

Whisper 的 `models/whisper/ggml-silero-v6.2.0.bin` 是 GGML 格式，仅供 whisper.cpp 使用，不能传给 sherpa-onnx。

模型来自 sherpa-onnx 作者的 `csukuangfj/vad` Hugging Face 仓库。当前文件大小为 1,807,522 字节，SHA-256 为 `a35ebf52fd3ce5f1469b2a36158dba761bc47b973ea3382b3186ca15b1f5af28`，Windows/WSL 真实 sherpa-onnx 初始化和音频块处理均已通过。复用现有下载器获取并校验：

```bash
python scripts/download_github_asset.py \
  --url https://hf-mirror.com/csukuangfj/vad/resolve/main/silero_vad.onnx \
  --output models/vad/silero_vad.onnx \
  --expected-size 1807522 \
  --sha256 a35ebf52fd3ce5f1469b2a36158dba761bc47b973ea3382b3186ca15b1f5af28 \
  --workers 1
```

Jetson 离线打包脚本已包含该模型，模型文件本身仍被 Git 忽略。

## 4. sherpa-onnx 2.0.4 API

配置和创建过程：

```python
silero = sherpa_onnx.SileroVadModelConfig(
    model="models/vad/silero_vad.onnx",
    threshold=0.5,
    min_silence_duration=0.6,
    min_speech_duration=0.25,
    window_size=512,
    max_speech_duration=20.0,
)
vad_config = sherpa_onnx.VadModelConfig(
    silero_vad=silero,
    sample_rate=16000,
    num_threads=2,
    provider="cpu",
    debug=False,
)
detector = sherpa_onnx.VoiceActivityDetector(vad_config, buffer_size_in_seconds=30.0)
```

处理线程依次使用：

- `accept_waveform(chunk)`：输入一维 `float32` 音频。
- `is_speech_detected()`：输出 `[SPEECH START]` / `[SPEECH END]` 状态。
- `empty()`：检查是否有已经完成、等待取出的片段。
- `front`：读取最早完成片段的 `start` 和 `samples`。
- `pop()`：取出后删除该片段，避免重复保存。
- `flush()`：停止采集后提交内部尾部数据并完成最后一段。

`front.samples` 在后续 VAD 调用前立即复制，避免引用失效。Sherpa 内部缓冲区为 30 秒，大于默认最长片段 20 秒；应用层不再维护一个无限增长的当前语音列表。

## 5. 音频采集与队列设计

麦克风回调仅执行形状检查、单声道数组复制和 `put_nowait()`。Whisper、Qwen、TTS、VAD 推理及 WAV 磁盘写入均不在回调中执行。

默认队列容量为 128 blocks：

```text
128 × 512 / 16000 = 4.096 秒音频
```

队列满时，新块无法入队，`dropped_blocks` 增加，主循环输出包含累计值和新增值的 `[WARNING] Audio queue overflow`。系统继续运行，不阻塞 PortAudio 回调，也不会因队列满而死锁。丢块意味着该段原始音频不完整，必须根据警告判断结果有效性，不能静默忽略。

WAV 写入位于 VAD 处理线程。写盘期间采集回调仍可入队；若磁盘长期阻塞导致队列持续溢出，应先排查存储性能。

## 6. 自动断句与尾部处理

每个输入块按 512 samples 交给 VAD。最后一个不足 512 samples 的块在右侧补零后提交，原始采样计数只计算真实数据，不重复计算 padding。

正常语音片段由 Sherpa 根据最短语音、连续静音和最长语音参数完成分段。处理线程每次输入后循环取出全部已完成片段，因此多句话会生成独立编号，且同一 Sherpa 片段只 `pop()` 一次。

退出顺序：

1. 设置停止事件，阻止继续等待新音频。
2. 停止并关闭 `InputStream`，确保回调不再生产数据。
3. 处理线程消费队列中剩余音频。
4. 调用 `detector.flush()`，保存最后一个尚未因静音结束的合格片段。
5. join 处理线程，检查线程、回调和设备错误并输出统计。

`duration` 到期和 Ctrl+C 使用同一清理路径。处理线程未在 5 秒内退出时会明确报错。

## 7. 参数配置

| 参数 | 默认值 | 说明 |
|---|---:|---|
| `--device` | `24` | sounddevice 输入设备 ID 或名称；Jetson 实机命令显式使用 `pulse`，避免依赖会变化的 ALSA 编号 |
| `--output-dir` | `logs/realtime` | WAV 输出目录 |
| `--model` | `models/vad/silero_vad.onnx` | sherpa-onnx Silero 模型 |
| `--threshold` | `0.5` | 语音概率阈值，越高越严格 |
| `--min-silence` | `0.6` | 结束语音所需连续静音秒数 |
| `--min-speech` | `0.25` | 最短语音秒数 |
| `--max-speech` | `20.0` | 最长语音秒数，必须不超过 30 秒 VAD 缓冲区 |
| `--threads` | `2` | Sherpa CPU 线程数 |
| `--queue-size` | `128` | 有界音频队列块数 |
| `--duration` | 未设置 | 设置后按秒自动正常退出；否则持续监听 |

固定音频格式为 16 kHz、单声道、int16，窗口为 512 samples，VAD provider 为 CPU。配置校验会拒绝其他采样率、声道数、窗口和 provider，避免静默使用不兼容参数。

## 8. 运行方式

在 Jetson 项目根目录执行：

```bash
cd ~/EdgeVoice-AI
source deployment/jetson/env.sh
python voice/realtime_vad.py --device pulse --output-dir logs/realtime
```

程序持续监听，说话停止后自动保存。再次启动时会扫描现有 `segment_NNN.wav`，从下一个编号开始，避免覆盖上次运行结果。

限定 60 秒并正常 flush：

```bash
python voice/realtime_vad.py \
  --device pulse \
  --output-dir logs/realtime \
  --duration 60
```

典型输出：

```text
========== EDGEVOICE REALTIME VAD ==========
Audio Device: UM10 (24)
Sample Rate: 16000
Channels: 1
Block Size: 512
VAD Model: models/vad/silero_vad.onnx
Threshold: 0.500
Min Silence: 0.600
Max Speech: 20.000
[INFO] Silero VAD initialized
[INFO] Microphone initialized
[INFO] Listening...
[SPEECH START]
[SPEECH END]
[SEGMENT SAVED]
ID: 001
Start: 1.234 seconds
End: 4.654 seconds
Duration: 3.420 seconds
Sample Rate: 16000
Peak: 0.760000
RMS: 0.060000
Dropped Blocks: 0
Path: logs/realtime/segment_001.wav
[INFO] Listening...
```

起止时间以本次音频流起点为零点。Sherpa 返回的片段可能包含用于判停的尾部静音，因此片段时长和起止点以实际 VAD 输出为准。

## 9. 自动化测试

```bash
python -m pytest tests/test_realtime_vad.py -q
python -m pytest -q
```

测试使用确定性的模拟 VAD、模拟音频和模拟设备，不访问麦克风，不依赖 `logs/audio_test/usb_mic_test.wav`，也不把随机噪声冒充真实语音。

覆盖内容：配置和模型路径校验、纯静音、单段和多段语音、静音结束、flush、重复保存防护、WAV 格式、队列容量和溢出、设备错误、PortAudio CLI 错误、Ctrl+C 资源释放、尾部不足窗口处理，以及模拟麦克风经有界队列和处理线程生成 WAV 的端到端流程。

当前开发环境最终实测：

- 实时相关专项测试：`41 passed, 17 subtests passed`。
- Windows 全量测试：`238 passed, 64 subtests passed`。
- WSL 全量测试：`238 passed, 64 subtests passed`。
- Python 编译检查和 `python voice/realtime_chat.py --help` 通过。
- 真实 ONNX 模型在 Windows/WSL 的 sherpa-onnx 初始化和 512-sample 音频块处理通过。

## 10. Jetson 实机与 60 秒验收

先确认设备和模型：

```bash
cd ~/EdgeVoice-AI
source deployment/jetson/env.sh
python -c "import sounddevice as sd; print(sd.query_devices())"
ls -lh models/vad/silero_vad.onnx
python -m pytest tests/test_realtime_vad.py -q
```

执行 60 秒真实采集，期间说至少两句话并保留停顿：

```bash
python voice/realtime_vad.py \
  --device pulse \
  --output-dir logs/realtime \
  --duration 60
```

程序结束打印 `[RUN SUMMARY]`，包括：

- `total_audio_seconds`：实际交给 VAD 的未填充音频秒数。
- `total_speech_segments`：保存的语音片段数。
- `total_dropped_blocks`：队列溢出丢块数。
- `average_segment_duration`：平均片段时长。
- `vad_processing_time`：VAD 推理和片段出队累计耗时。
- `audio_capture_time`：本次运行墙钟时间。
- `average_cpu_percent`：当前 Python 进程平均 CPU 百分比，100% 约等于一个逻辑核心。
- `peak_rss_bytes`：当前 Python 进程采样到的峰值常驻内存。

验收时检查 WAV 数量、编号、内容、格式、丢块警告、重复片段、队列积压、CPU 和 RSS。Jetson 已实际完成 60 秒采集：处理 59.968 秒音频、无丢块，VAD processing 1.564 秒、峰值 RSS 77.8 MiB；随后通过 PulseAudio 获得真实人声片段并完成完整问答。统计与终端证据汇总在 [Jetson 主报告](../evaluation/jetson_report.md)。

## 11. 常见问题排查

### 模型不存在或格式错误

确认路径恰好为 `models/vad/silero_vad.onnx`，不要替换为 Whisper 的 GGML VAD 文件。模型缺失时程序在打开麦克风前退出。

### 找不到设备 24

设备 ID 可能在重插 USB 或重启后变化。重新打印 `sd.query_devices()`，将 `--device` 改为 UM10 当前 ID 或设备名称，并检查 ALSA card 2/device 0 是否仍存在。

### PortAudio 错误或流意外停止

检查麦克风连接、设备占用、PulseAudio/ALSA 状态和当前用户音频权限。程序会报告回调异常、流停止或设备初始化错误，并关闭已打开的资源。

### 一直不生成片段

确认麦克风确实输入 16 kHz 单声道，说话持续超过 `--min-speech`，停止超过 `--min-silence`。可适当把 `--threshold` 调到 `0.4` 对比；不要通过 RMS 阈值替代 VAD。

### 切句过早或结尾缺失

增大 `--min-silence`，例如 `0.8`。说话时间必须超过 `--min-speech`，正常停止或 Ctrl+C 后也要等待 flush 和线程退出。

### 出现 dropped_blocks

说明处理速度或磁盘写入暂时跟不上采集。检查 `[WARNING]` 的增长速度、CPU、存储和其他高负载进程。可谨慎增加 `--queue-size` 吸收更长抖动，但增加队列不能解决持续处理能力不足。

### 片段被强制切分

检查是否持续说话达到 `--max-speech`。默认 20 秒是防止内存增长的保护机制，不要盲目取消。

## 12. 性能优化方向

- 先依据 Jetson 60 秒统计判断瓶颈，再调整 `--threads` 和队列容量。
- 分别记录采集、VAD、WAV 写入和后续 ASR 耗时，避免把整链路延迟都归因于 VAD。
- 监控队列深度和丢块率，而不仅仅观察最终文件数量。
- 保持 VAD 在 CPU，避免与 Orin 上的 Qwen/Whisper 争用 GPU。
- 若写盘造成周期性积压，可在后续设计独立、同样有界的写入线程；回调仍不得执行磁盘 I/O。

## 13. 集成设计落实

当前实现已将 `SavedSpeechSegment` 投递到独立、有界的 Whisper 会话队列：

- ASR 队列满时明确丢片并计数，关闭期间到达的片段也不会被静默接受。
- Whisper、Qwen、TTS 和播放在独立 worker 中运行，不阻塞音频回调或 VAD 线程。
- 使用 `segment_id` 关联 WAV、识别文本和回答，关闭操作等待已接受片段并有超时保护。
- 每轮使用独立打断事件，覆盖生成前、生成中、合成和播放启动阶段；被打断的当前轮只回滚一次。
- 真实多句话、长静音、20 秒超长语音和不同噪声仍可持续扩充样本；基础真实人声、Ctrl+C/超时正常关闭、物理播放与打断已完成 Jetson 验收。

## 14. 连续语音会话集成

`RealtimeVADRecorder` 新增两个可选回调：

- `on_segment_saved`：WAV 保存成功后传递 `SavedSpeechSegment`，交给 `RealtimeConversation` 的有界会话队列。
- `on_speech_start`：检测到新语音开始时调用 `RealtimeConversation.interrupt()`，同时取消当前生成并停止播放。

`RealtimeConversation` 在独立 worker 中顺序调用 `VoiceAssistant.ask()`，复用同一个会话和模型。每个结果以 `segment_id` 关联。会话队列满时丢弃新片段并累计 `dropped_segments`，不会阻塞 VAD 线程；识别错误不播放，助手或播放异常不会阻止后续片段。

完整命令行入口：

```bash
python voice/realtime_chat.py \
  --device pulse \
  --output-dir logs/realtime \
  --duration 60 \
  --report logs/realtime/conversation-report.json
```

使用 `--qwen-backend gguf` 可显式选择 Jetson GGUF 后端，`--resume` 恢复会话，`--no-playback` 用于无扬声器测试。`--conversation-queue-size` 默认 4，与 VAD 音频块队列 `--queue-size` 分开配置。

报告记录 VAD 统计、会话丢片、处理/播放错误、逐轮识别与回答及会话路径。Jetson 最终使用 `AplayWavPlayer + pulse` 跟随默认蓝牙输出，真实 UM10、扬声器、播放打断和断网实时问答均已验收；`SounddeviceWavPlayer` 的跨线程停止阻塞问题及选型原因见 [Jetson 主报告](../evaluation/jetson_report.md)。
