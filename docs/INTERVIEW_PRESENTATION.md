# EdgeVoice-AI 面试展示指南

本页用于 GitHub 展示、简历描述和面试讲解。所有功能与性能结论均链接到已有实机证据；详细指标以 [Jetson 主验收报告](../evaluation/jetson_report.md) 为准。

## 30 秒项目介绍

我做了一套在 NVIDIA Jetson AGX Orin 上完全离线运行的中文语音助手。它把 UM10 麦克风、Silero VAD、whisper.cpp、QLoRA 微调后的 Qwen3-1.7B GGUF 和 Melo TTS 串成实时链路，支持多轮上下文、蓝牙播放和语音打断。项目不仅完成模型推理，还处理了 ARM64 离线构建、任务取消、子进程回收和 TTS 运行时复用。最终断网文本、WAV 和真实人声问答均已实机验收，同时公开术语误识别、短噪声误切分和混合术语发音限制。

## 简历描述

- **中文：** 基于 Jetson AGX Orin 构建完全离线中文语音助手，完成 Qwen3-1.7B QLoRA 微调、Q4_K_M 量化及 whisper.cpp/Melo 实时链路；通过 TTS 运行时缓存与 8 线程调优将热生成均值降至约 1.40 秒，并实现任务生命周期管理、Whisper 进程中断回收、蓝牙播放与打断，Windows/WSL 各 238 项测试及 64 个子测试通过。
- **English:** Built a fully offline Chinese voice assistant on NVIDIA Jetson AGX Orin, integrating a QLoRA-tuned Qwen3-1.7B GGUF model with whisper.cpp, Silero VAD, and Melo TTS; reduced warm TTS generation to about 1.40 s through runtime reuse and 8-thread tuning, and implemented task lifecycle control, interruptible Whisper subprocesses, and Bluetooth playback interruption, validated by 238 tests plus 64 subtests on both Windows and WSL.

## 架构

```text
UM10 / PulseAudio
       ↓
Silero VAD + 有界音频/会话队列
       ↓
whisper.cpp Small（ARM64 CUDA，可中断子进程）
       ↓
ConversationManager → Qwen3-1.7B Q4_K_M / llama.cpp
       ↓
CachedTTS / Melo（CPU，Jetson 默认 8 线程）
       ↓
AplayWavPlayer → PulseAudio → HDMI / 蓝牙耳机

FastAPI：文本/WAV 任务、轮询、取消、会话、音频下载
PyQt6：Windows/WSL 联调客户端；Jetson 验收使用 API 与实时 CLI
```

## 5 个技术亮点

1. **完整边缘离线交付。** 离线包包含模型、ARM64 Python、wheels 和上游源码；Jetson 原生构建 llama.cpp/whisper.cpp，断网冷启动、文本、WAV 和实时蓝牙问答都有证据。[主报告](../evaluation/jetson_report.md)
2. **训练与部署量化分工清晰。** QLoRA 使用 4-bit NF4 降低训练显存，合并完整 BF16 Adapter 后再转换为 GGUF Q4_K_M；同时报告体积、WSL PPL/吞吐对照和 Jetson 单次真实生成指标。[量化文档](08_MODEL_QUANTIZATION.md)
3. **实时音频与打断。** PulseAudio 采集 UM10，VAD 与推理通过有界队列解耦；新语音可打断生成和播放，Jetson 使用 `aplay + pulse` 跟随蓝牙输出。[断网实时结果](../evaluation/jetson_offline_realtime_result.json)
4. **基于测量的 TTS 优化。** `CachedTTS` 避免每轮重复初始化，分别记录冷初始化、生成和 WAV 写入；2/4/8 线程各 10 轮实测支持默认 8 线程，热轮与冷启动分开统计。[30 轮结果](../evaluation/jetson_tts_runtime_results.json)
5. **可靠性与可观测性。** TaskManager 区分 queued/running 的取消语义并在关闭时等待终态；Whisper 子进程支持 terminate/wait/kill 回收；GGUF 从 llama.cpp 日志解析真实 token 与速率，未采集的 load time 保持 `null`。[GGUF 结果](../evaluation/jetson_gguf_metrics_result.json)

## 6 个高频面试问题

### 1. 为什么选择端侧完全离线，而不是云端 API？

- 场景价值是低网络依赖、数据本地处理和可控部署；断网验收直接验证了这个目标。
- 代价是需要自行处理模型体积、ARM64 依赖、推理延迟和音频设备兼容性。
- 用 Q4_K_M、Whisper Small 和 CPU Melo 取得首版可运行平衡，不声称已达到所有生产服务质量。

### 2. QLoRA 的 NF4 与 GGUF Q4_K_M 有什么区别？

- NF4 用于训练时加载基础权重，LoRA 只训练低秩适配参数；Assistant-only loss 让监督集中在最终回答。
- 训练后先合并最佳 Adapter 与完整 BF16 模型，再转换为 GGUF F16 并量化 Q4_K_M 供 llama.cpp 部署。
- 评价不能只看文件大小：项目同时保留 PPL 上升、指令遵循失败和技术表述简化。

### 3. 实时语音链路如何避免阻塞和状态混乱？

- 音频回调只复制并非阻塞入队，VAD、ASR、LLM、TTS 和播放由后续线程/队列处理。
- 每个片段用 `segment_id` 关联结果；队列满、处理失败和播放失败分别计数。
- 新语音触发当前轮中断；生成失败会回滚待回答轮次，TTS 失败保留文字回答。

### 4. TTS 优化做了什么，如何证明有效？

- 先拆分模型初始化、`generate()` 和 WAV 写入，确认重复初始化是可优化开销。
- 引入 `CachedTTS` 复用同一运行时，再固定文本分别测试 2/4/8 线程，每组排除首轮后比较 9 个热轮。
- 8 线程热生成约 1.3985 秒、RTF 0.3162；结论只适用于本次 Jetson、模型和文本。

### 5. 如何处理取消、关闭和外部子进程？

- queued 任务只取消自己的 Future，不误中断正在运行的任务；running 任务才设置中断事件。
- 关闭时停止接收新任务、取消 queued、中断 running，并等待执行器进入终态。
- Whisper 使用 `Popen` 轮询中断事件，优先 terminate/wait，超时 kill，避免识别进程残留。

### 6. 如何保证 GitHub 上的指标可信？

- 区分 Mock 单元测试、Windows/WSL 固定 WAV 基准和 Jetson 实机验收，不用 CI 代替硬件证据。
- 原始 JSON 保存逐轮结果；GGUF 缺失的加载时间为 `null`，没有填 0 或估算值。
- 成功主回答与“极其学习”误识别、0.418 秒噪声误切分同时公开，便于继续复现和改进。

## 诚实限制

- **ASR 覆盖有限：** 仍有术语误识别，不同说话人、口音和噪声场景需要更多样本。
- **VAD 边界存在：** 0.418 秒环境噪声曾被误切分；调参时需同时避免过滤真实短命令。
- **TTS 质量不均衡：** 中英文混合术语回读失真明显，较低 RTF 不代表自然度或术语发音达标。
- **性能采样有限：** GGUF 60.64 Token/s 来自一次 14-token 生成；load time/TTFT 未采集，不能外推为稳定延迟分布。
- **部署范围明确：** 当前服务是 `127.0.0.1` 单会话开发服务，公网认证、多用户隔离和生产部署未验收；Jetson 桌面 UI 也不在本次实机验收范围。

## 2–3 分钟真实录屏脚本

**状态说明：以下只是录制脚本，需要在真实 Jetson 与音频设备上实际录制；本页不声称演示视频已经存在。** 录屏只保留真实输出，失败或波动应按实际结果展示，不补造终端日志、音频、截图或性能数字。

### 0:00–0:20：项目与离线架构

画面打开 README 顶部和架构图。口头说明：“项目在 Jetson 上本地完成采集、识别、Qwen 推理、中文合成和播放；接下来展示真实终端与设备，不使用云端 API。”

### 0:20–0:45：环境与启动

在 Jetson 项目目录实际执行：

```bash
cd ~/EdgeVoice-AI
source deployment/jetson/env.sh
printf 'Qwen=%s\nTTS threads=%s\nPlayback=%s/%s\n' \
  "$EDGEVOICE_QWEN_BACKEND" "$EDGEVOICE_TTS_THREADS" \
  "$EDGEVOICE_PLAYBACK_BACKEND" "$EDGEVOICE_APLAY_DEVICE"
python voice/realtime_chat.py --device pulse --duration 60 \
  --report logs/realtime/conversation-report.json
```

口头说明输入使用 PulseAudio UM10，输出跟随默认蓝牙设备。若要展示断网状态，应在录制前真实断开 Jetson 外网并保留系统状态画面；USB 控制连接存在不等于互联网可用。

### 0:45–1:30：真实人声完整问答

对 UM10 实际说：“请用一句话说明什么是机器学习。”保留 VAD 片段、Whisper 原文、Qwen 回答、TTS 和播放过程，并录下蓝牙输出。展示本次终端实际耗时，不背写固定结果。

### 1:30–2:00：播放打断与关闭

再进行一次真实提问，在播放时说下一句话以触发打断，随后正常结束程序。画面展示停止状态、无残留播放进程和程序关闭结果；如果当次未触发，就如实保留并解释，不剪辑成成功。

### 2:00–2:35：证据与工程优化

打开本次生成的 `logs/realtime/conversation-report.json`，再对照展示 [TTS 30 轮结果](../evaluation/jetson_tts_runtime_results.json) 和 [GGUF 单次任务结果](../evaluation/jetson_gguf_metrics_result.json)。用一句话说明 CachedTTS/8 线程和真实 token 解析，指出 `load_time_seconds=null` 的含义。

### 2:35–2:50：限制与收尾

展示主报告中的误识别和短噪声边界。收尾：“功能链路已经离线实机验收，下一步是扩充人声与噪声样本、改善术语和断句质量，并增加多样本性能评估。”
