# Jetson 实机验证报告

日期：2026-12-31

## 已通过

- Windows 通过 USB 网络 `192.168.55.1` 非交互 SSH 操作 Jetson，用户为 `edison`。
- 硬件与系统：Jetson AGX Orin、aarch64、61 GiB RAM、JetPack/L4T R36.4.7、TensorRT 10.3.0、CUDA 12.6，根分区余量约 581 GiB。
- 离线安装完成，llama.cpp 与 whisper.cpp 均完成 Jetson ARM64 CUDA 原生构建。
- 离线后端自动化测试：`155 passed, 43 subtests passed`。PyQt6 不在离线包内，因此两个 GUI 测试单独排除。
- 实时、Whisper 配置和播放相关 Jetson 测试：`36 passed, 3 subtests passed`。
- FastAPI `/api/health` 返回 `{"status":"ok"}`。
- 实时 CLI 环境实测：原生 `.tools/whisper.cpp/build-jetson/bin/whisper-cli`、`use_gpu=True`、`AplayWavPlayer`、`plughw:0,3`。

## 文本任务

结构化结果：`evaluation/jetson_text_result.json`。

- 输入：请用一句话说明什么是机器学习。
- 状态：completed。
- 回答：机器学习是一种通过数据训练模型，让模型自动学习数据中的模式和规律，从而做出预测或决策的技术。
- 整轮 wall：16.710504 秒。
- Qwen generation：3.022031 秒。
- TTS：8.103764 秒音频，wall 9.122415 秒，RTF 1.125701。

## WAV 任务

结构化结果：`evaluation/jetson_audio_result.json`。

- 输入：Windows 传输的 `dialogue-ml-01.wav`，16 kHz 单声道 PCM16。
- 状态：completed。
- 识别文本：请用一句话说明什么是机器学习。
- 整轮 wall：22.738663 秒。
- Whisper：4.323375 秒音频，wall 6.892850 秒，RTF 1.594322。
- Qwen generation：2.241046 秒。
- TTS：8.103764 秒音频，wall 9.109414 秒，RTF 1.124097。
- 原生 Whisper CUDA 配置已核验；本次没有单独捕获 GPU 利用率，因此不据此声明具体加速比。

## 音频播放与打断

- 系统 `aplay -D plughw:0,3` 完整播放生成的中文 WAV 成功，用户已确认实际听到声音。
- 蓝牙耳机 F3 已连接，PulseAudio 默认 sink 为 `bluez_sink.BA_20_FF_2F_6E_1A.a2dp_sink`；通过 `aplay -D pulse` 重放成功，Jetson 默认播放配置已改为 `pulse` 以跟随蓝牙耳机。
- `SounddeviceWavPlayer` 的 `play/wait/stop` 跨线程停止在 Jetson 上出现阻塞，显式阻塞 `OutputStream.write()` 也无法由 `abort()` 可靠解除。
- Jetson 环境因此改用 `AplayWavPlayer`，播放 1 秒后停止返回 `{'stopped': True}`，没有残留播放进程。
- 用户已确认通过 HDMI 和蓝牙耳机实际听到中文回答。

## UM10 真实人声与实时问答

- ALSA 和 sounddevice 均识别 UM10；直接 ALSA 设备 ID 为 24，PulseAudio 设备 ID 为 26。
- 10 秒冒烟和 60 秒持续采集均正常结束，无丢块；60 秒处理 59.968 秒音频，VAD processing 1.564 秒，峰值 RSS 77.8 MiB。
- ALSA `Mic` 初始捕获音量为 0%，已修正；直接 ALSA 通道电平很低且多次没有 VAD 片段。
- 改用 PulseAudio 后，20 秒测试获得 1 个 2.434 秒真实人声片段，峰值 0.901123、RMS 0.186350、无丢块。
- 该片段由 Jetson 原生 Whisper 识别为“用一句话说明什么是机器学习”，wall 1.491906 秒、RTF 0.612944。证据：`evaluation/jetson_um10_asr_result.json`。
- 完整实时 CLI 已获得 1 个片段并依次完成 ASR、Qwen、TTS 和播放，整轮 wall 13.090882 秒，处理/播放错误均为 0。证据：`evaluation/jetson_realtime_result.json`。
- 该次完整问答将“机器学习”误识别为“极其学习”，导致回答偏题；功能链路通过不代表识别内容正确。80% 音量复测未获得片段，不能作为改善证据。
- 真实麦克风输入设备应使用 PulseAudio（当前 ID 26），而不是直接 ALSA ID 24。

## 断网验收

- 用户关闭 Jetson Wi-Fi 后，`wlP1p1s0` 为 unavailable，外网 DNS 解析失败；USB `192.168.55.1` 控制与本地 FastAPI 保持正常。
- 在断网状态重启 FastAPI 后健康检查通过，证明服务可冷启动。
- 断网文本任务 completed，wall 16.027259 秒；结果：`evaluation/jetson_offline_text_result.json`。
- 断网 WAV 任务 completed，wall 17.237346 秒，Whisper wall 1.521830 秒、RTF 0.352000；结果：`evaluation/jetson_offline_audio_result.json`。
- 断网蓝牙实时问答获得真实人声，正确识别“用一句话说明什么是机器学习”，回答“机器学习是让计算机通过数据学习规律并做出预测或决策。”整轮 wall 13.113806 秒，Whisper RTF 0.458667，Qwen 2.056769 秒，TTS RTF 1.133849；用户确认蓝牙耳机实际听到。
- 最终实时程序正常关闭，处理/播放错误均为 0。另一个 0.418 秒环境噪声片段被误切分并返回空识别，报告状态为 `completed_with_errors`，不影响主回答。
- 断网实时结构化证据：`evaluation/jetson_offline_realtime_result.json`。

## 交付包

- v1.0.0 离线包大小：1,833,889,538 字节。
- SHA-256：`b4f25afe671bedc02c88586371f37bcda2f8aaf379e10c3f73f2af8b34855455`。
- 已读取归档确认实时源码、ONNX 模型、Whisper 环境配置、蓝牙 `pulse` 输出、CachedTTS 和 GGUF 指标修复均存在。
- `466ac2d` 的 GitHub Actions run `52908082017` 成功。

## 后续质量改进

1. 扩充真实人声测试并降低“机器学习”等术语误识别。
2. 调整 VAD 阈值或最短语音时长，减少 0.418 秒环境噪声误切分。
