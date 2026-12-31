# 09 Whisper ASR 与 Silero VAD

## 1. 当前实现

第七阶段使用固定 whisper.cpp nightly `b5907`：

- Commit：`5eaee0cc9024eb9e9a99469199920c8b7f5cb9ec`
- 实际二进制版本：`whisper.cpp version: 1.9.6`
- 模型：多语言 Tiny/Base/Small GGML，不使用 `.en` 单语模型。
- VAD：Silero VAD v6.2.0，通过 `whisper-cli --vad` 启用。
- 音频约束：16 kHz、单声道、PCM16 WAV。
- Python 封装：`voice/audio.py`、`voice/whisper.py` 和 `voice/asr.py`。
- 基准：`scripts/benchmark_whisper.py`，保存逐条原文、CER、音频秒数、wall 秒数和 RTF。

`voice/whisper.py` 自动为 Linux 进程设置 whisper.cpp 二进制目录和项目 `.tools/sysroot/` 中的 libgomp 搜索路径。音频设备依赖 `sounddevice` 仅在录音时导入，CI 不需要模型、麦克风或 CUDA。

## 2. 固定资产与校验

| 资产 | 大小（字节） | SHA-256 |
|---|---:|---|
| Ubuntu x64 `whisper-bin-ubuntu-x64.tar.gz` | 10,413,708 | `a6199027fe5b4239c84171d2bca4c0ff44ec86a515494d5a39b237b212d429bd` |
| Windows x64 CPU `whisper-bin-x64.zip` | 9,168,428 | `ecca07b277d943e9b9f4712856a144b857271a6b333104e511e1988e80db582b` |
| Windows CUDA 12.4 x64 | 735,571,214 | `34f872ce724ca1ff0a4afca481853e5ee74250f8cb22153e499f953562846039` |
| Tiny | 77,691,713 | `be07e048e1e599ad46341c8d2a135645097a538221678b7acdd1b1919c6e1b21` |
| Base | 147,951,465 | `60ed5bc3dd14eea856493d334349b405782ddcaf0028d4b5df4088345fba2efe` |
| Small | 487,601,967 | `1be3a9b2063867b937e64e2ec7483364a79917e157fa98c5d94b5c1fffea987b` |
| Silero VAD v6.2.0 | 885,098 | `2aa269b785eeb53a82983a20501ddf7c1d9c48e33ab63a41391ac6c9f7fb6987` |

模型哈希采用 Hugging Face 仓库元数据中的 LFS `oid`。`xetHash` 是存储层标识，不能直接作为下载文件的 SHA-256；开发中已用回归测试固定这一区别。

准备命令：

```bash
# WSL x86_64 CPU
bash deployment/scripts/prepare_whisper_cpp.sh

# Windows CUDA 12.4 x64
powershell -ExecutionPolicy Bypass -File deployment/windows/prepare_whisper_cpp.ps1

# 模型和 VAD；有效缓存不会重复下载
.venv-windows/Scripts/python.exe scripts/download_whisper.py --model tiny --model base --model small --vad
```

GitHub Release 使用 `scripts/download_github_asset.py` 进行有界 Range 分段下载，校验响应长度、`Content-Range` 和最终 SHA-256。Windows/WSL 网络路径均可通过 `WHISPER_DOWNLOAD_PREFIX` 覆盖；本次 WSL 网络停滞时，在 Windows 侧向同一缓存下载，再由 WSL 校验和解压。

## 3. 单条音频识别

已有 WAV：

```bash
.venv-windows/Scripts/python.exe voice/asr.py \
  --audio logs/asr/case-03.wav \
  --cpu \
  --threads 4 \
  --whisper-cli .tools/whisper-bin/whisper-b5907-cpu/whisper-cli.exe \
  --model models/whisper/ggml-small.bin
```

Windows 默认 GPU 时去掉 `--cpu`，并将可执行文件路径改为 `.tools/whisper-bin/whisper-b5907-cuda/whisper-cli.exe`。WSL 默认路径为 `.tools/whisper-bin/whisper-b5907/whisper-cli`，CPU 模式需要显式 `--cpu`。

麦克风录音：

```bash
.venv-windows/Scripts/python.exe voice/asr.py \
  --record-seconds 8 \
  --record-output logs/asr/case-04.wav \
  --device 1 \
  --model models/whisper/ggml-small.bin
```

录音上限为 60 秒。当前是固定时长采集后整段识别，不是连续流式端点检测或完整语音问答。

## 4. 基准清单与指标

`logs/asr/manifest.json` 示例：

```json
[
  {"name": "case-01", "audio": "case-01.wav", "reference": "你好，请介绍一下YOLO目标检测算法。"},
  {"name": "case-02", "audio": "case-02.wav", "reference": "请用Python解释什么是LoRA。"},
  {"name": "case-03", "audio": "case-03.wav", "reference": "清空当前对话。"},
  {"name": "silence", "audio": "silence.wav", "reference": ""}
]
```

运行：

```bash
.venv-windows/Scripts/python.exe scripts/benchmark_whisper.py \
  --manifest logs/asr/manifest.json \
  --model tiny --model base --model small \
  --cpu --threads 4 \
  --whisper-cli .tools/whisper-bin/whisper-b5907-cpu/whisper-cli.exe \
  --output evaluation/whisper_asr_windows_cpu_results.json
```

指标定义：

- 文本先经 NFKC 和英文大小写归一化，再去除 Unicode 标点与空白；不会把繁体自动转换为简体。
- CER 为归一化文本的 Levenshtein 编辑距离除以参考字符数；空参考且空识别为 0，空参考但有输出以 1 为最小分母。
- `RTF = whisper-cli wall 秒 / WAV 音频秒数`，越小越快；RTF 小于 1 表示该次处理快于音频时长。
- 汇总 CER 是各案例 CER 的宏平均，汇总 RTF 是总 wall 秒数除以总音频秒数。
- 每个进程原始 stdout/stderr 保存在被 Git 忽略的 `logs/asr/cpu/` 或 `logs/asr/gpu/`。

## 5. 早期 Windows 测试音频与硬件边界

本节保留第七阶段 Windows 开发记录，不代表最终 Jetson 输入链路。三条语音由本机 Microsoft Huihui Desktop（zh-CN）生成，参考文本固定；另有一条 2 秒数字静音。WAV 均验证为 16 kHz 单声道 PCM16，原始音频和清单保存在被 Git 忽略的 `logs/asr/`。Microsoft 系统语音只用于生成 ASR 测试输入，不是本项目 TTS 成果。

早期 Realtek 默认输入的两次 sounddevice 录音未捕获有效语音，第二次最大采样绝对值仅为 6（16-bit 满幅 32767）。接入 UM10 后，Windows 能识别并设为默认输入，但当时 sounddevice 直采电平偏低且 VAD 返回空文本。

随后使用 Windows 手动录制 UM10 真实人声 `logs/asr/um10-test.wav`，文件为 10 秒、16 kHz 单声道 PCM16，最大采样绝对值 27694、RMS 2806.792697。Small + CUDA + Silero VAD 实际识别成功，wall 为 1.448562 秒、RTF 0.144856，输出为“你好,这是一段麦克风测试请用Pattern解释什么是LOWROW清空当前对话”。主要内容与“清空当前对话”正确，Python/LoRA 分别误为 Pattern/LOWROW。结构化证据为 `evaluation/whisper_um10_result.json`，原始音频不进入 Git。

这些结果只证明早期 Windows 手动录音到 ASR 的链路可用。最终 Jetson 已改用 PulseAudio 完成 UM10 持续直采、真实人声识别和完整实时问答，见第 8 节；样本量仍不足以覆盖不同说话人、口音和噪声。

## 6. CPU 模型对比

相同 WAV、VAD、4 threads 和 whisper.cpp b5907：

| 模型 | 宏平均 CER（Windows/WSL） | Windows CPU RTF | WSL CPU RTF |
|---|---:|---:|---:|
| Tiny | 0.475490 | 0.138532 | 0.607544 |
| Base | 0.387255 | 0.251087 | 1.003169 |
| Small | **0.183824** | **0.776214** | 2.633399 |

完整结果：

- `evaluation/whisper_asr_windows_cpu_results.json`
- `evaluation/whisper_asr_wsl_cpu_results.json`

Small 的逐例结果：

| 案例 | CER | 识别原文与问题 |
|---|---:|---|
| YOLO | 0.117647 | “你好,请介绍一下ULO目标检测算法。”；YOLO 丢失 Y。 |
| Python/LoRA | 0.117647 | “请用Python解释什么是Laura”；LoRA 被识别为 Laura。 |
| 清空当前对话 | 0.500000 | “清空當前對話”；當/對/話为繁体，按当前 CER 规则计 3 个替换。 |
| 静音 | 0.000000 | 空文本，VAD 下未出现静音幻觉。 |

当前默认保留 Small：在本组测试上准确率明显优于 Tiny/Base，Windows CPU 总 RTF 小于 1。WSL Small 总 RTF 大于 1，不能宣称所有环境都满足实时识别；样本仅三条系统语音和一条静音，也不能外推到真实人声整体准确率。

## 7. Windows CUDA 实测

Windows CUDA 12.4 x64 包已通过官方 SHA-256 校验并解压，实际 `whisper-cli --version` 为 1.9.6。三模型均使用同一清单和 VAD，GPU 开关保持开启：

| 模型 | 宏平均 CER | Windows CUDA 总 RTF | Windows CPU 总 RTF |
|---|---:|---:|---:|
| Tiny | 0.475490 | 0.177813 | 0.138532 |
| Base | 0.387255 | 0.188336 | 0.251087 |
| Small | **0.183824** | **0.319710** | 0.776214 |

完整 CUDA 结果位于 `evaluation/whisper_asr_results.json`。Small 的 CUDA 总 wall 为 3.996371 秒，CPU 为 9.702669 秒；本组短音频上 CUDA 总 RTF 明显更低。Tiny/Base 因每次独立进程加载和启动开销，本次 CUDA 总 RTF 未优于 CPU，不能将 Small 的加速比例外推到所有模型和场景。

实际后端核验使用 `nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader`，在连续识别期间捕获到 `.tools/whisper-bin/whisper-b5907-cuda/whisper-cli.exe`。当前 Windows 权限下显存列为 `[N/A]`，因此不记录未测得的显存数值。监控证据位于被 Git 忽略的 `logs/asr/cuda-nvidia-smi.log`，逐进程输出位于 `logs/asr/gpu/`。

三种运行环境的识别 CER 完全一致，Small 继续作为默认模型；Windows CPU 与 CUDA 的 Small 总 RTF 均小于 1。上述数值是早期固定 WAV 基准，最终 Jetson 真实人声结果单独记录。

## 8. Jetson 实机结果与当前边界

`deployment/jetson/build_whisper_cpp.sh` 固定同一 commit，要求 ARM64 并启用 `GGML_CUDA=ON`。脚本已在 Jetson 执行，whisper.cpp ARM64 CUDA 原生构建通过；FastAPI WAV、UM10 PulseAudio 真实人声和断网实时问答均调用原生 `whisper-cli` 完成识别。

- 60 秒 UM10 持续采集无丢块；20 秒 PulseAudio 测试获得 2.434 秒真实人声片段，Jetson Whisper wall 1.491906 秒、RTF 0.612944，见 `evaluation/jetson_um10_asr_result.json`。
- 断网实时主回答正确识别“用一句话说明什么是机器学习”，Whisper RTF 0.458667；完整链路和蓝牙听音通过，见 `evaluation/jetson_offline_realtime_result.json`。
- 生产识别路径使用 `subprocess.Popen` 轮询中断事件；中断时 terminate/wait，必要时 kill，超时进程也会回收。Whisper 进程日志与 `nvidia-smi` 进程证据用于区分真实后端和 Mock 测试。
- 一次完整实时问答将“机器学习”误识别为“极其学习”并导致偏题；另一次 0.418 秒环境噪声被误切分并返回空识别。两项证据均保留，不能用成功主回答覆盖。
- 当前最终输入使用 `--device pulse`，避免依赖会变化的 ALSA 数字设备 ID；播放由 `env.sh` 的 `pulse` 输出跟随蓝牙设备。
- 后续质量工作包括更多说话人、术语、口音和噪声样本，以及短语音端点参数优化。最新 Windows/WSL 全量测试均为 **238 passed, 64 subtests passed**。

完整实机证据与阶段延迟见 [Jetson 主验收报告](../evaluation/jetson_report.md)。
