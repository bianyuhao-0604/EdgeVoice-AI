# 10 中文与中英文混合 TTS

## 1. 方案与实现

第八阶段固定使用 sherpa-onnx 的 `vits-melo-tts-zh_en`：

- 上游模型：https://github.com/myshell-ai/MeloTTS ，由 MyShell.ai 提供，包内许可证为 MIT。
- 运行库：sherpa-onnx 2.0.x，Python API，默认 CPU。
- 模型：单女声，中英文混合，输出 44.1 kHz。
- `voice/tts.py`：资产校验、离线合成、PCM16 写入和 RTF。
- `voice/speak.py`：单条文本 CLI。
- `scripts/benchmark_tts.py`：固定案例、性能汇总和可选 Whisper 回读。
- `scripts/download_tts.py`：固定归档、Range 下载、SHA-256 和安全解压。

生成 WAV 为 44.1 kHz、单声道、PCM16，原始文件保存到被 Git 忽略的 `logs/tts/`。`wall_seconds` 与 `generation_seconds` 只包含 `generate()` 调用；模型初始化和 WAV 写入分别记录在 `model_init_seconds`、`wav_write_seconds`。后端与实时 CLI 复用 `CachedTTS`，同一进程只在首轮初始化运行时，后续热轮初始化时间为 0。Jetson `env.sh` 默认设置 `EDGEVOICE_TTS_THREADS=8`。

## 2. 固定资产

官方归档：`vits-melo-tts-zh_en.tar.bz2`

- 大小：167,218,472 字节。
- SHA-256：`826530766943389dad1512371db97997f51676922039268178105d79b5db8217`。
- 必需文件：`model.onnx`、`lexicon.txt`、`tokens.txt`。
- 本地目录：`models/tts/vits-melo-tts-zh_en/`，被 Git 忽略。
- 存在时使用 `date.fst`、`number.fst`、`phone.fst` 进行文本规则处理。

准备依赖和模型：

```bash
.venv-windows/Scripts/python.exe -m pip install -r requirements/voice.txt
.venv-windows/Scripts/python.exe scripts/download_tts.py
```

WSL 使用项目 uv：

```bash
.tools/bin/uv pip install --python .venv-wsl/bin/python -r requirements/voice.txt
.venv-wsl/bin/python scripts/download_tts.py --skip-download
```

`--skip-download` 复用同一归档。重复执行会验证现有文件，不重复下载既有 Qwen、GGUF 或 Whisper 模型。

## 3. 单条合成

```bash
.venv-windows/Scripts/python.exe voice/speak.py \
  --text "你好，我是你的本地中文语音助手。" \
  --output logs/tts/zh-basic.wav \
  --json-output logs/tts/zh-basic.json
```

可选参数：`--threads 2`、`--speaker-id 0`、`--speed 1.0`。默认 `provider=cpu`，没有声称 sherpa-onnx CUDA 已验证。空白文本、缺失资产、非法线程/速度和空样本会明确失败。

## 4. 早期 Windows/WSL CLI 验证

同一文本分别在 Windows/WSL 合成，均得到 116,736 样本、2.647075 秒、44.1 kHz 单声道 PCM16：

| 环境 | wall 秒 | RTF |
|---|---:|---:|
| Windows | 0.861323 | 0.325387 |
| WSL | 0.982617 | 0.371209 |

不同合成运行的输出样本数和时长可能变化，后续基准使用其自身运行结果，不将首次 CLI 指标混写到基准案例。

## 5. 早期 Windows 固定案例与性能

运行：

```bash
.venv-windows/Scripts/python.exe scripts/benchmark_tts.py \
  --roundtrip-whisper \
  --output evaluation/tts_results.json
```

本次 Windows CPU、2 threads、speaker 0、speed 1.0：

| 案例 | 音频秒数 | wall 秒 | RTF |
|---|---:|---:|---:|
| 基础中文 | 2.473923 | 0.862121 | 0.348483 |
| Python/LoRA/YOLO 混合 | 4.957460 | 1.616184 | 0.326010 |
| 日期和时间 | 5.061950 | 1.636013 | 0.323198 |
| 汇总 | **12.493333** | **4.114318** | **0.329321** |

所有 WAV 均为非静音 44.1 kHz 单声道 PCM16；最大采样绝对值分别为 5120、6277、6843。RTF 小于 1 表示本次生成快于音频时长，不代表 Jetson 或连续播放性能。

## 6. Whisper 回读与质量限制

Whisper 要求 16 kHz，基准通过 NumPy 线性插值另存 16 kHz 回读副本，不修改 44.1 kHz 原始 WAV。回读使用既有 Small + Silero VAD + CUDA，不重跑 Whisper 模型对比。

| 案例 | Whisper 回读原文 | CER |
|---|---|---:|
| 基础中文 | “你好 我是你的本地中文語音助手” | 0.071429 |
| 混合术语 | “使用拍攤錦是什麽勢高人並且要接受YYL目標檢測算法” | **0.750000** |
| 日期和时间 | “今天12点26年12月23日位于在下午3点30分开始” | 0.153846 |

基础中文主体可回读，但存在繁体差异；混合术语的回读严重失真，Python/LoRA/YOLO 均不可靠；日期与会议表述也有错误。回读 CER 同时受 TTS 发音、重采样和 ASR 误差影响，不能直接拆分为某一模块的错误率。当前没有声称完成人工听音或主观自然度评审。

完整结果见 `evaluation/tts_results.json`，分析报告见 `evaluation/tts_report.md`。

## 7. Jetson 30 轮真实运行与最终验收

在 Jetson ARM64 上使用同一固定中文文本，分别对 2、4、8 线程各运行 10 轮；每组首轮包含约 4 秒模型初始化，热轮统计排除首轮，仅比较后 9 轮 `generation_seconds` 与 RTF。完整逐轮数据见 [Jetson TTS 结构化结果](../evaluation/jetson_tts_runtime_results.json)。

| 线程数 | 热轮数 | 平均生成 wall | 平均 RTF |
|---|---:|---:|---:|
| 2 | 9 | 约 4.9791 秒 | 约 1.1256 |
| 8 | 9 | 约 **1.3985 秒** | 约 **0.3162** |

各组热轮进程 RSS 约为 500 MiB。结果支持 Jetson 默认使用 8 线程，但只代表该固定文本、模型和运行条件，不外推为所有文本的延迟保证。`CachedTTS` 消除的是重复模型初始化，不会把首轮冷启动伪装成热生成。

Jetson 完整链路已实际生成中文 WAV，并通过 HDMI 与蓝牙耳机听音；`AplayWavPlayer` 播放 1 秒后停止返回成功且无残留进程。断网文本、WAV 和实时问答均通过，主证据为 [Jetson 实机验证报告](../evaluation/jetson_report.md)。

## 8. 当前质量边界与后续

- Windows/WSL 文件合成、Jetson ARM64 合成、连续问答、物理播放与打断均已有真实证据。
- 中英文混合术语回读 CER 0.750000 的限制仍有效，需要继续评估文本规范化、字母/音素提示或其他模型；不能由较低 RTF 推断发音质量。
- 回读 CER 同时受 TTS、重采样和 ASR 影响，不能直接归因于单一模块；当前没有系统性的主观自然度评审。
- 最新 Windows/WSL 全量测试均为 **238 passed, 64 subtests passed**。
