# EdgeVoice-AI

[![CI](https://github.com/bianyuhao-0604/EdgeVoice-AI/actions/workflows/ci.yml/badge.svg)](https://github.com/bianyuhao-0604/EdgeVoice-AI/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**GitHub:** https://github.com/bianyuhao-0604/EdgeVoice-AI

EdgeVoice-AI 是面向 NVIDIA Jetson AGX Orin 64GB 的本地中文语音助手项目。目标链路为 USB 麦克风 → VAD → Whisper → Qwen3-1.7B → 中文 TTS → 扬声器，并包含 LoRA/QLoRA 微调、GGUF 量化、FastAPI、PyQt6 和性能评估。

当前处于 **Jetson 部署与实时语音集成阶段**：采用 GGUF Q4 + Whisper Small + Melo + FastAPI，不需要 PyTorch、merged HF 或 GUI。最新离线包为 1,833,864,230 字节，已核验实时源码、ONNX 模型和安装修复；实时 VAD 连续会话与播放打断已完成开发机验证，Jetson 实机安装、物理音频和断网验收仍在进行。

## 当前实测环境

- Windows 11，Python 3.11.6，Git 2.54.0。
- RTX 4060 Laptop GPU 8 GB，驱动 566.24；全局 PyTorch 为 CPU 版，项目不会修改它。
- WSL2 Ubuntu 26.04.1，可访问 RTX 4060 和 `/mnt/d/Qwen-Voice-Assistant`。
- WSL 系统 Python 3.14.4 无 pip/PyTorch；项目隔离环境已安装 Python 3.11.12 和 PyTorch `2.7.1+cu126`。
- WSL CUDA 实测通过：RTX 4060、compute capability 8.9，FP16 矩阵乘法及归约结果 8.0。
- 已通过 Jetson 本地终端开始实机操作；Windows USB Device Mode 直连尚未建立，JetPack、TensorRT 和音频设备仍需逐项验证。

详细状态和操作见 [环境文档](docs/03_ENVIRONMENT_SETUP.md)。十五阶段进度、验收对照和后续计划见 [项目开发报告书](docs/PROJECT_DEVELOPMENT_REPORT.md)。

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
- WSL x86_64 CPU 8 threads 下，Q4 `tg64` 为 **34.57 ± 0.67 t/s**，F16 为 14.14 ± 2.84 t/s；三组中文生成约 32.7–34.2 Token/s。
- 同一 163 条独立测试回答上，Q4 PPL 为 14.7056，F16 为 14.2486，增幅 **3.207333%**。
- 中文审读同时保留指令数量遵循失败和 YOLO 技术表述简化，未声称三例即可证明全面质量等价。
- 复现命令、逐条输出审读、性能和困惑度见 [GGUF 量化文档](docs/08_MODEL_QUANTIZATION.md) 与 [结构化结果](evaluation/gguf_quantization_results.json)。当前数据不是 Jetson 或 CUDA 实测。

## Whisper ASR 与 Silero VAD

- 固定 whisper.cpp b5907 / 1.9.6，支持 16 kHz 单声道 PCM16、Silero VAD、中文离线 JSON 识别和固定时长麦克风采集。
- 使用同一批中文、中英文混合和静音音频比较多语言 Tiny/Base/Small，保存逐条原文、CER、wall 秒数和 RTF。
- Small 宏平均 CER 为 **0.183824**，低于 Base 0.387255 和 Tiny 0.475490，因此设为默认模型。
- Windows CUDA 的 Small 总 RTF 为 **0.319710**，Windows CPU 为 0.776214，WSL CPU 为 2.633399；CUDA 进程已通过 `nvidia-smi --query-compute-apps` 捕获。
- 静音样本均未产生文本；YOLO/LoRA 术语错误和繁简差异仍如实保留。
- 模型对比样本由本机中文系统语音生成；补充的 UM10 Windows 手动真实人声已识别成功，RTF **0.144856**，但 Python/LoRA 术语仍误识别，sounddevice 直采仍需调整。
- 安装、CLI、指标和完整边界见 [Whisper ASR 文档](docs/09_WHISPER_ASR.md)、[评估报告](evaluation/whisper_asr_report.md) 与 [CUDA 结果](evaluation/whisper_asr_results.json)。

## 中文与中英文混合 TTS

- 使用 sherpa-onnx + `vits-melo-tts-zh_en`，默认 CPU，离线生成 44.1 kHz 单声道 PCM16 WAV。
- `voice/speak.py` 支持单条文本、语速、speaker、输出 WAV 和 JSON；`scripts/benchmark_tts.py` 保存性能与 Whisper 回读。
- 三个案例总音频 12.493333 秒、合成 wall 4.114318 秒，RTF **0.329321**。
- 基础中文回读 CER 0.071429，数字案例 0.153846；混合术语案例 CER **0.750000**，存在明显发音/回读失真，未宣称自然度或术语可用性通过。
- 模型、生成 WAV 和日志不进入 Git；Jetson、扬声器、连续播放和完整语音问答仍待验证。
- 详见 [中文 TTS 文档](docs/10_CHINESE_TTS.md)、[评估报告](evaluation/tts_report.md) 和 [结构化结果](evaluation/tts_results.json)。

## 多轮语音对话管理

- `VoiceAssistant` 统一 ASR、Conversation Manager、Merged Qwen 和 Melo TTS，记录整轮 wall、识别、回答、合成和错误阶段。
- 空识别不进入历史；生成中断/失败移除待回答轮次；TTS 失败保留文字回答；支持会话清空、保存和恢复。
- 真实连续问题“机器学习”→“实际应用”正确承接，两个回答均生成非静音 44.1 kHz PCM16。
- 两轮整轮 wall 分别为 18.021430 和 20.191846 秒，Qwen 冷加载 197.251649 秒单独记录。
- 一次“过拟合”ASR 误识别导致偏题的原始结果也公开，未用成功案例覆盖。
- 详见 [多轮对话文档](docs/11_CONVERSATION.md)、[评估报告](evaluation/voice_assistant_report.md)、[成功结果](evaluation/voice_assistant_results.json) 和 [ASR 失败证据](evaluation/voice_assistant_asr_failure.json)。

## 实时 VAD 与连续语音对话

- `voice/realtime_vad.py` 提供持续麦克风采集、Silero VAD 自动断句和 PCM16 WAV 保存。
- `voice/realtime_conversation.py` 通过独立有界队列顺序调用 `VoiceAssistant`，使用 `segment_id` 关联每轮结果，明确记录丢片和处理错误。
- 新语音开始可打断生成和播放；关闭、异常回滚和播放启动竞态均有回归测试。
- ONNX VAD 模型大小为 1,807,522 字节，SHA-256 为 `a35ebf52fd3ce5f1469b2a36158dba761bc47b973ea3382b3186ca15b1f5af28`，已在 Windows/WSL 真实初始化并处理音频块。
- Windows/WSL 全量测试均为 **201 passed, 59 subtests passed**；真实 UM10、扬声器和 Jetson 60 秒连续对话尚未验证。

```bash
python voice/realtime_chat.py \
  --device 24 \
  --playback-device <扬声器设备ID> \
  --duration 60 \
  --report logs/realtime/conversation-report.json
```

详见[实时 VAD 与连续会话文档](docs/STAGE2_REALTIME_VAD.md)。

## FastAPI 后端

- 提供健康检查、文本/WAV 后台任务、任务轮询、中断、会话查询/清空/保存和轮次音频下载。
- 单线程 TaskManager 串行处理共享会话，Qwen 首次任务时加载，后续请求复用。
- 真实文本“机器学习”与 WAV“实际应用”连续请求均成功，第二轮正确承接并生成 WAV。
- `/api/audio/turn-002.wav` 实测返回 `200 audio/wav` 和有效 RIFF 文件。
- 当前监听 `127.0.0.1`，未声明公网认证、多用户隔离或 Jetson 生产部署。
- 详见 [FastAPI 文档](docs/12_FASTAPI.md)、[验证报告](evaluation/backend_report.md) 和 [HTTP 结果](evaluation/backend_results.json)。

## PyQt6 前端

- 提供 API 地址、文本输入、WAV 选择、任务状态、历史、中断、清空和播放按钮。
- API 请求与轮询在 QThread 中执行，模型留在 FastAPI 服务端，避免阻塞 UI。
- 真实联调显示“机器学习/实际应用”两轮回答，状态 `completed`，播放按钮已启用。
- 增加直连代理配置、健康检查、启动重试和应用字体；最终可读截图已公开。
- 最终联调在 WSL Qt offscreen 后端完成，实际扬声器和 Jetson UI 尚未验证。
- 详见 [PyQt6 文档](docs/13_PYQT6_FRONTEND.md) 与 [验证报告](evaluation/frontend_report.md)。

![PyQt6 双轮语音助手界面](evaluation/frontend.png)

## Jetson 离线部署

- 使用 `EDGEVOICE_QWEN_BACKEND=gguf` 复用 FastAPI，llama.cpp 直接读取 Q4_K_M，不需要 PyTorch 或 merged HF。
- 包内包含所需模型、llama.cpp/whisper.cpp 源码、ARM64 CPython、uv 和离线 wheels。
- `deployment/jetson/install_offline.sh` 在用户目录创建环境并原生构建，不需要 sudo 或网络索引。
- `deployment/jetson/create_offline_bundle.sh` 生成压缩包与 SHA-256，超过 2.5 GB 才分卷，便于通过外部介质或其他离线方式传输。
- 安装、合并、启动和断网验收见 [Jetson 离线部署说明](docs/14_JETSON_OFFLINE.md)。Jetson 实机尚未验证。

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
