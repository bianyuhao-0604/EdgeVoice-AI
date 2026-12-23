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

生成 WAV 为 44.1 kHz、单声道、PCM16，原始文件保存到被 Git 忽略的 `logs/tts/`。模型加载不计入 `wall_seconds`，该指标仅包含 `generate()` 调用。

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

## 4. 真实 CLI 验证

同一文本分别在 Windows/WSL 合成，均得到 116,736 样本、2.647075 秒、44.1 kHz 单声道 PCM16：

| 环境 | wall 秒 | RTF |
|---|---:|---:|
| Windows | 0.861323 | 0.325387 |
| WSL | 0.982617 | 0.371209 |

不同合成运行的输出样本数和时长可能变化，后续基准使用其自身运行结果，不将首次 CLI 指标混写到基准案例。

## 5. 固定案例与性能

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

## 7. 当前边界与后续

- Windows/WSL 的真实文件合成已验证；Jetson ARM64 尚未安装、运行或测性能。
- 当前是单条离线文本到 WAV，不包含扬声器播放、打断、连续队列或完整语音问答。
- 中英文术语合成需要进一步评估文本规范化、字母/音素提示或其他模型，不能只依据 RTF 选型。
- 后续需要真实人声噪声 ASR、TTS 主观听音、Jetson 部署和 ASR → Qwen → TTS 整链路验证。
