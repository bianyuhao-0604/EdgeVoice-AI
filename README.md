# EdgeVoice-AI

[![CI](https://github.com/bianyuhao-0604/EdgeVoice-AI/actions/workflows/ci.yml/badge.svg)](https://github.com/bianyuhao-0604/EdgeVoice-AI/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**GitHub:** https://github.com/bianyuhao-0604/EdgeVoice-AI

EdgeVoice-AI 是面向 NVIDIA Jetson AGX Orin 64GB 的本地中文语音助手项目。完整链路为 USB 麦克风 → VAD → Whisper → Qwen3-1.7B → 中文 TTS → 扬声器，并包含 LoRA/QLoRA 微调、GGUF 量化、FastAPI、PyQt6 和性能评估。

## 实机成果

**Jetson 完全离线中文语音助手已完成实机验收**：离线安装、ARM64 CUDA 构建、FastAPI 文本/WAV、UM10 真实人声、蓝牙耳机播放与打断均通过；断网冷启动和实时问答成功。主证据为 [Jetson 实机验证报告](evaluation/jetson_report.md)。

| 核心指标 | 真实结果 | 证据 |
|---|---|---|
| 断网实时问答 | UM10 人声 → ASR → Qwen → TTS → 蓝牙播放，整轮 13.113806 秒 | [结构化结果](evaluation/jetson_offline_realtime_result.json) |
| Jetson GGUF 单次任务 | 71 prompt / 14 generated tokens，**60.64 Token/s**；加载时间未采集，保留 `null` | [GGUF 结果](evaluation/jetson_gguf_metrics_result.json) |
| Jetson TTS 热生成 | 8 线程均值约 **1.3985 秒 / RTF 0.3162**；2 线程约 4.9791 秒 / RTF 1.1256；RSS 约 500 MiB | [30 轮结果](evaluation/jetson_tts_runtime_results.json) |
| 自动化测试 | 最新 Windows/WSL 各 **238 passed, 64 subtests passed** | [开发报告](docs/PROJECT_DEVELOPMENT_REPORT.md#7-测试与验证证据) |

误识别与短噪声边界仍保留：一次“机器学习”被识别为“极其学习”，一次 0.418 秒环境噪声被误切分。功能验收通过不代表所有语音场景均已达到生产质量。

### 最短 Jetson 运行路径

完成[离线安装](docs/14_JETSON_OFFLINE.md#5-解压与安装)后，在 Jetson 项目目录执行：

```bash
cd ~/EdgeVoice-AI
source deployment/jetson/env.sh
python voice/realtime_chat.py \
  --device pulse \
  --duration 60 \
  --report logs/realtime/conversation-report.json
```

`env.sh` 已选择 GGUF、Whisper CUDA、8 线程 TTS 和 `aplay`；输入 `--device pulse` 使用 PulseAudio 中的 UM10，输出由 `EDGEVOICE_APLAY_DEVICE=pulse` 跟随 PulseAudio 默认蓝牙设备，无需写死设备编号。

**面试与证据入口：**[面试展示指南](docs/INTERVIEW_PRESENTATION.md) · [Jetson 主报告](evaluation/jetson_report.md) · [离线部署](docs/14_JETSON_OFFLINE.md) · [变更记录](CHANGELOG.md)

## 当前实测环境

- Windows 11 / WSL2 Ubuntu，项目隔离 Python 3.11；RTX 4060 Laptop GPU 8 GB，WSL PyTorch `2.7.1+cu126`，FP16 CUDA 运算通过。
- Jetson AGX Orin 64GB，JetPack/L4T R36.4.7、TensorRT 10.3.0、CUDA 12.6；llama.cpp 与 whisper.cpp 已完成 ARM64 CUDA 原生构建。
- UM10 使用 PulseAudio 输入，HDMI 与蓝牙耳机均已实际听音；播放与打断使用 `AplayWavPlayer`。

详细状态和操作见 [环境文档](docs/03_ENVIRONMENT_SETUP.md)。阶段记录、验收对照和后续计划见 [项目开发报告书](docs/PROJECT_DEVELOPMENT_REPORT.md)。

## Qwen3-1.7B 基础模型

- 本地模型：`models/qwen/Qwen3-1.7B/`，权重不进入 Git。
- 支持 Hugging Face/镜像下载、本地路径、BF16/FP16、流式输出和 Non-thinking 多轮对话。
- BF16 五条真实用例共生成 838 Token；预热后平均约 **30.54 Token/s**。
- 预热后 TTFT **0.031–0.185 秒**，生成阶段最大 CUDA 已分配显存约 **3.27 GiB**。
- FP16 已在 Hugging Face 和 Transformers 离线模式下完成中文问答。
- 部分长回答达到测试 Token 上限后截断，详见[原始模型评估报告](evaluation/qwen_base_report.md)。

下载与运行：

```bash
.tools/bin/uv pip install --python .venv-wsl/bin/python -r requirements/inference.txt
export HF_HUB_DISABLE_XET=1
.venv-wsl/bin/python scripts/download_qwen.py --endpoint https://hf-mirror.com
.venv-wsl/bin/python inference/chat.py --dtype auto
.venv-wsl/bin/python scripts/benchmark_qwen.py --dtype auto
```

完整参数和实现说明见 [Qwen 基础推理文档](docs/QWEN_BASE_INFERENCE.md)，第三方资产许可证见 [THIRD_PARTY_NOTICES.md](docs/THIRD_PARTY_NOTICES.md)。

## 中文语音助手数据集

- 总量 **3207 条**：210 条项目策划核心样本 + 2997 条严格过滤的通用中文样本。
- 训练 2880 条、验证 164 条、测试 163 条；相同 `group_id` 不跨集合。
- 覆盖 AI/ML、Python/PyTorch、Linux、视觉/YOLO、多轮、简洁语音、不确定性和安全边界。
- 最终精确/近似重复和跨集合内容重复均为 0。
- 外部样本经过多轮人工分层审读，37 个真实问题样例已加入回归测试；未声称全部逐条人工核验。
- BELLE 派生数据遵循 GPL-3.0 和研究用途限制，详见[数据文档](docs/04_DATASET_PREPARATION.md)与[质量报告](evaluation/dataset_quality_report.md)。

复现：

```bash
.venv-wsl/bin/python scripts/download_datasets.py --endpoint https://hf-mirror.com
.venv-wsl/bin/python scripts/build_dataset.py
.venv-wsl/bin/python scripts/validate_dataset.py
.venv-wsl/bin/python scripts/audit_dataset.py
```

## QLoRA 微调

- 4-bit NF4 + double quantization，BF16 计算，LoRA rank 16、alpha 32。
- 只对最后 assistant 回答及 eos 计算 Loss，历史上下文和 Padding 均为 -100。
- 2 epochs、720 steps，平均 train Loss **1.454851**，最佳 validation Loss **1.289399**。
- 最佳 Checkpoint 为 `checkpoint-650`，导出 Adapter 与其 SHA-256 一致。
- 可训练参数 17,432,576，峰值 CUDA 已分配显存约 **3.88 GiB**。
- 最佳 Adapter 为 69.78 MB，本地权重和 Checkpoint 不进入 Git。
- 复现与细节见[微调文档](docs/05_QWEN_FINETUNING.md)、[LoRA/QLoRA 说明](docs/06_LORA_QLORA_EXPLANATION.md)和[训练报告](evaluation/qlora_training_report.md)。

```bash
.venv-wsl/bin/python training/train_qlora.py --smoke
.venv-wsl/bin/python training/train_qlora.py --config training/train_config.yaml
```

## 模型评估与 Merged Model

- 相同 4-bit 条件下，独立 test Loss 从 **3.757516** 降至 **1.765869**，降低 53.00%。
- 22 个生成案例平均回答长度从 186.73 字降至 65.05 字，减少 65.16%。
- 人工审读发现 PyTorch 技术错误、数量约束和不确定性回答仍不足，未宣称微调全面优于原始模型。
- 完整 BF16 模型已保存到 `models/merged/` 并重新加载生成中文；无 LoRA 权重键。
- 训练曲线、对比图和逐条原文均已公开，详见[模型评估报告](docs/07_MODEL_EVALUATION.md)。

![QLoRA 训练曲线](evaluation/qlora_loss_curve.png)

![原始与微调模型对比](evaluation/model_comparison.png)

## GGUF 与 Q4_K_M 量化

- 固定 llama.cpp b13642（`b580dc116e822c85138c7dfcfc396ec60645cb23`），从完整 BF16 Merged Model 生成 GGUF v3 F16 和 Q4_K_M。
- Q4_K_M 大小为 1,107,414,592 字节，相比 F16 减少 **67.876343%**；两个文件的大小和 SHA-256 均已记录。
- WSL x86_64 CPU 8 threads 的历史对照中，Q4 `tg64` 为 **34.57 ± 0.67 t/s**，F16 为 14.14 ± 2.84 t/s；同一 163 条独立测试回答上，Q4 PPL 相比 F16 增幅 **3.207333%**。
- Jetson ARM64 CUDA 已实际运行 Q4_K_M：单次任务为 71 prompt tokens、14 generated tokens、**60.64 Token/s**，生成 2.182957 秒；`load_time_seconds` 未采集，保留 `null`。
- 中文审读保留指令数量遵循失败和 YOLO 技术表述简化；WSL 基准与 Jetson 单次任务分开解读。
- 复现命令、逐条输出审读、性能和困惑度见 [GGUF 量化文档](docs/08_MODEL_QUANTIZATION.md)、[WSL 结构化结果](evaluation/gguf_quantization_results.json) 与 [Jetson 单次任务结果](evaluation/jetson_gguf_metrics_result.json)。

## Whisper ASR 与 Silero VAD

- 固定 whisper.cpp b5907 / 1.9.6，支持 16 kHz 单声道 PCM16、Silero VAD、中文离线 JSON 识别和可中断子进程。
- 早期模型对比使用同一批中文、中英文混合和静音音频；Small 宏平均 CER 为 **0.183824**，低于 Base 0.387255 和 Tiny 0.475490，因此设为默认模型。
- Windows CUDA 的 Small 总 RTF 为 **0.319710**，Windows CPU 为 0.776214，WSL CPU 为 2.633399；CUDA 进程已通过 `nvidia-smi --query-compute-apps` 捕获。
- Jetson 原生 ARM64 CUDA Whisper 已通过 WAV、UM10 PulseAudio 真实人声和断网实时问答；断网主回答的 Whisper RTF 为 0.458667。
- 静音样本均未产生文本；术语误识别、繁简差异以及 Jetson 一次“极其学习”偏题和短噪声误切分均如实保留。
- 安装、CLI、指标和完整边界见 [Whisper ASR 文档](docs/09_WHISPER_ASR.md)、[评估报告](evaluation/whisper_asr_report.md) 与 [Jetson 主报告](evaluation/jetson_report.md)。

## 中文与中英文混合 TTS

- 使用 sherpa-onnx + `vits-melo-tts-zh_en`，默认 CPU，离线生成 44.1 kHz 单声道 PCM16 WAV；`CachedTTS` 复用运行时，避免每轮重复加载模型。
- 早期 Windows 三案例总音频 12.493333 秒、合成 wall 4.114318 秒，RTF **0.329321**；混合术语回读 CER **0.750000**，质量限制仍有效。
- Jetson 使用 8 线程默认配置。30 轮真实测试中，8 线程热生成均值约 **1.3985 秒 / RTF 0.3162**，2 线程约 **4.9791 秒 / RTF 1.1256**，RSS 约 500 MiB。
- Jetson HDMI、蓝牙耳机完整播放和 1 秒打断均已实机通过；不断言混合术语发音或主观自然度已全面达标。
- 详见 [中文 TTS 文档](docs/10_CHINESE_TTS.md)、[早期评估报告](evaluation/tts_report.md)、[Jetson 30 轮结果](evaluation/jetson_tts_runtime_results.json) 与 [播放验收](evaluation/jetson_report.md#音频播放与打断)。

## 多轮语音对话管理

- `VoiceAssistant` 统一 ASR、Conversation Manager、Qwen（WSL Merged BF16 / Jetson GGUF）和 Melo TTS，记录整轮 wall、识别、回答、合成和错误阶段。
- 空识别不进入历史；生成中断/失败移除待回答轮次；TTS 失败保留文字回答；支持会话清空、保存和恢复。
- 早期 WSL 连续问题“机器学习”→“实际应用”正确承接，两个回答均生成非静音 44.1 kHz PCM16。
- 两轮整轮 wall 分别为 18.021430 和 20.191846 秒，Qwen 冷加载 197.251649 秒单独记录。
- 一次“过拟合”ASR 误识别导致偏题的原始结果也公开，未用成功案例覆盖。
- 详见 [多轮对话文档](docs/11_CONVERSATION.md)、[评估报告](evaluation/voice_assistant_report.md)、[成功结果](evaluation/voice_assistant_results.json) 和 [ASR 失败证据](evaluation/voice_assistant_asr_failure.json)。

## 实时 VAD 与连续语音对话

- `voice/realtime_vad.py` 提供持续麦克风采集、Silero VAD 自动断句和 PCM16 WAV 保存。
- `voice/realtime_conversation.py` 通过独立有界队列顺序调用 `VoiceAssistant`，使用 `segment_id` 关联每轮结果，明确记录丢片和处理错误。
- 新语音开始可打断生成和播放；关闭、异常回滚和播放启动竞态均有回归测试。
- Jetson 60 秒 UM10 持续采集无丢块；真实人声、完整实时问答、蓝牙播放与打断均已验收。最终断网问答整轮 13.113806 秒，主回答正确，处理/播放错误为 0。
- 最新 Windows/WSL 全量测试均为 **238 passed, 64 subtests passed**。误识别与 0.418 秒短噪声误切分仍作为质量边界保留。

```bash
cd ~/EdgeVoice-AI
source deployment/jetson/env.sh
python voice/realtime_chat.py \
  --device pulse \
  --duration 60 \
  --report logs/realtime/conversation-report.json
```

`source` 后的播放配置为 `aplay + pulse`，自动跟随 PulseAudio 默认蓝牙输出。详见[实时 VAD 与连续会话文档](docs/STAGE2_REALTIME_VAD.md)和 [Jetson 断网实时结果](evaluation/jetson_offline_realtime_result.json)。

## FastAPI 后端

- 提供健康检查、文本/WAV 后台任务、任务轮询、中断、会话查询/清空/保存和轮次音频下载。
- 单线程 TaskManager 串行处理共享会话，Qwen 首次任务时加载，后续请求复用；排队任务可独立取消，关闭时取消 queued、中断 running 并等待终态。
- Jetson 完全离线的文本/WAV 请求、断网冷启动和音频下载均成功；详细延迟以主报告为准。
- 当前监听 `127.0.0.1`，未声明公网认证、多用户隔离或生产部署。
- 详见 [FastAPI 文档](docs/12_FASTAPI.md)、[验证报告](evaluation/backend_report.md) 和 [Jetson 主报告](evaluation/jetson_report.md)。

## PyQt6 前端

- 提供 API 地址、文本输入、WAV 选择、任务状态、历史、中断、清空和播放按钮。
- API 请求与轮询在 QThread 中执行，模型留在 FastAPI 服务端，避免阻塞 UI。
- 真实联调显示“机器学习/实际应用”两轮回答，状态 `completed`，播放按钮已启用。
- 最终 UI 联调在 WSL Qt offscreen 后端完成；Jetson 实机验收使用 FastAPI 与实时 CLI，不声称 Jetson 桌面 UI 已验收。
- 详见 [PyQt6 文档](docs/13_PYQT6_FRONTEND.md) 与 [验证报告](evaluation/frontend_report.md)。

![PyQt6 双轮语音助手界面](evaluation/frontend.png)

## Jetson 离线部署

- 使用 `EDGEVOICE_QWEN_BACKEND=gguf` 复用 FastAPI，llama.cpp 直接读取 Q4_K_M，不需要 PyTorch 或 merged HF。
- 包内包含所需模型、llama.cpp/whisper.cpp 源码、ARM64 CPython、uv 和离线 wheels；v1.0.0 包大小 1,833,889,538 字节，SHA-256 已记录。
- `deployment/jetson/install_offline.sh` 已在 Jetson 完成用户目录离线安装和 ARM64 CUDA 原生构建，不需要 sudo 或网络索引。
- 断网冷启动、文本/WAV、UM10 真实人声、蓝牙播放和打断均已通过；安装、运行与验收见 [Jetson 离线部署说明](docs/14_JETSON_OFFLINE.md) 和 [主验收报告](evaluation/jetson_report.md)。

## 开发规范与持续更新

- `main` 用于保存经过验证的开发里程碑。
- 提交信息采用 Conventional Commits，具体流程见 [CONTRIBUTING.md](CONTRIBUTING.md)。
- 用户可理解的变更记录在 [CHANGELOG.md](CHANGELOG.md)。
- GitHub Actions 在 Ubuntu 和 Windows 的 Python 3.11 环境执行单元测试、CPU 安全检查及脚本语法检查。
- CUDA、音频设备和 Jetson 结果只根据真实硬件测试更新，不由 CI 结果替代。

## 初始化

Windows PowerShell：

```powershell
powershell -ExecutionPolicy Bypass -File scripts/init_windows.ps1
```

WSL2 Ubuntu：

```bash
bash scripts/init_wsl.sh
```

WSL 脚本将 uv、Python 3.11 和虚拟环境放在项目目录内，安装 CUDA 12.6 版 PyTorch，并执行 FP16 CUDA 张量测试。不会替换 Ubuntu 系统 Python。

单独运行检查：

```bash
# Windows 使用 .venv-windows/Scripts/python.exe
.venv-wsl/bin/python scripts/check_environment.py --require-cuda --cuda-test
```

## 依赖分层

- `requirements/base.txt`：配置、系统监控和测试。
- `requirements/windows.txt`：Windows 环境。
- `requirements/inference.txt`：Qwen 推理阶段。
- `requirements/training.txt`：LoRA/QLoRA 阶段。
- `requirements/gguf.txt`：GGUF 转换阶段。
- `requirements/voice.txt`：Whisper ASR、音频采集与测试。
- `requirements/api.txt`：FastAPI 与轻量 API 测试依赖。
- `requirements/backend.txt`：语音与 FastAPI 后端完整依赖。
- `requirements/frontend.txt`：PyQt6 与前端测试依赖。
- `requirements/desktop.txt`：后端和桌面的完整依赖。
- `requirements/jetson.txt`：Jetson Python 依赖清单，引入时进行 ARM64 验证；本地编译组件单独处理。

## 目录

```text
configs/       配置
datasets/      数据集
models/        本地模型（被 Git 忽略）
training/      微调
inference/     Qwen 推理
voice/         Whisper ASR、Melo TTS、VAD 和音频
backend/       FastAPI
frontend/      PyQt6
deployment/    Windows、Jetson 与通用部署脚本
evaluation/    评估
tests/         自动化测试
docs/          技术文档
scripts/       初始化和检查脚本
requirements/  分环境依赖
```

## 许可证

项目代码采用 MIT 许可证。第三方模型、数据集和工具的来源及许可证将在引入时分别记录。
