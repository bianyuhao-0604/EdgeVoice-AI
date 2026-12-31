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

- 系统 `aplay -D plughw:0,3` 完整播放生成的中文 WAV 成功。
- `SounddeviceWavPlayer` 的 `play/wait/stop` 跨线程停止在 Jetson 上出现阻塞，显式阻塞 `OutputStream.write()` 也无法由 `abort()` 可靠解除。
- Jetson 环境因此改用 `AplayWavPlayer`，播放 1 秒后停止返回 `{'stopped': True}`，没有残留播放进程。
- 尚未获得用户主观“实际听到声音”的确认。

## UM10 当前结果与限制

- ALSA 和 sounddevice 均识别 UM10，sounddevice 设备 ID 为 24。
- 10 秒冒烟和 60 秒持续采集均正常结束，无丢块；60 秒处理 59.968 秒音频，VAD processing 1.564 秒，峰值 RSS 77.8 MiB。
- ALSA `Mic` 初始捕获音量为 0%，已修正为 50%。
- 双通道原始测试两通道数据一致，峰值 719、RMS 104.64；当前 60 秒和 30 秒测试均未获得 VAD 人声片段。
- 这些结果证明持续采集与 VAD 资源管理可运行，但不构成真实人声断句或识别通过。需要用户在采集期间实际对 UM10 说话。

## 断网状态

- USB 网络控制通道可用，Jetson 同时通过 `wlP1p1s0` 连接外网。
- 非特权 `nmcli device disconnect wlP1p1s0` 被 NetworkManager 授权策略拒绝，当前尚未完成断网测试。
- 需要用户在 Jetson 桌面暂时关闭 Wi-Fi，或提供一次授权的断开操作；USB 通道应保持连接。

## 交付包

- 最新离线包大小：1,833,870,707 字节。
- SHA-256：`931ced98551730cf71df7c2e565aa94baa88ee28fa1dbeb3e1f06a314f7b83ff`。
- 已读取归档确认实时源码、ONNX 模型、Whisper 环境配置和 `AplayWavPlayer` 均存在。
- `554fe95` 的 GitHub Actions run `52900874452` 成功。

## 待完成

1. UM10 真实人声自动断句及完整实时语音问答。
2. 用户确认实际扬声器听音。
3. 断网后重复文本、WAV 和实时语音链路。
4. 将最终结果同步到交付文档、重新打包并核验 CI。
