# EdgeVoice-AI 项目开发报告书

| 文档项 | 内容 |
|---|---|
| 项目名称 | EdgeVoice-AI |
| 项目根目录 | `D:\Qwen-Voice-Assistant` |
| GitHub 仓库 | https://github.com/bianyuhao-0604/EdgeVoice-AI |
| 报告类型 | 实机验收与项目交付报告 |
| 文档版本 | v0.14 |
| 报告日期 | 2026-12-31 |
| 当前开发阶段 | Jetson 完全离线验收完成，进入识别与断句质量优化 |
| 总体状态 | Jetson 完全离线中文语音助手实机验收通过；保留术语识别与短噪声断句质量边界 |

---

## 1. 执行摘要

EdgeVoice-AI 的目标是构建一套可在 NVIDIA Jetson AGX Orin 64GB Developer Kit 上完全离线运行的中文智能语音助手。目标系统使用 Whisper 完成语音识别，使用 Qwen3-1.7B 完成中文多轮对话，使用适合 ARM64 的离线中文 TTS 完成语音合成，并提供 LoRA/QLoRA 微调、GGUF Q4_K_M 量化、FastAPI 服务、PyQt6 图形界面、性能测试和技术文档。

项目已形成从数据与模型训练到边缘部署的完整闭环：Windows/WSL 开发环境、Qwen3-1.7B 本地推理、3207 条中文数据集、QLoRA 微调与独立评估、完整权重合并、GGUF F16/Q4_K_M、Whisper ASR、Melo TTS、多轮会话、FastAPI、PyQt6 和实时 VAD 均已实现。各阶段的原始指标、失败样本和许可证记录保留在第 6 节及对应技术文档中。

最终部署采用 **GGUF Q4_K_M + Whisper Small + Melo TTS + FastAPI/实时 CLI**。Jetson AGX Orin 64GB 已完成用户目录离线安装以及 llama.cpp、whisper.cpp ARM64 CUDA 原生构建；FastAPI 健康检查、文本/WAV、断网冷启动、UM10 PulseAudio 真实人声、HDMI/蓝牙播放、播放打断和完整实时问答均通过。最终离线包为 1,833,870,970 字节，SHA-256 为 `39eb0b3e33088fae52d6fb1a6f3c84d88981c7e9c6489dba98ab4118686565ac`。

断网实时问答正确识别“用一句话说明什么是机器学习”，回答并经蓝牙耳机实际播出，整轮 wall 13.113806 秒，处理/播放错误为 0。另一个 0.418 秒环境噪声片段被误切分并返回空识别；此前一次完整问答将“机器学习”误识别为“极其学习”并导致偏题。两项质量边界均保留，主验收证据为 [Jetson 实机验证报告](../evaluation/jetson_report.md)。

最终性能补充包括：Jetson GGUF 单次任务 71 prompt tokens、14 generated tokens、60.64 Token/s，加载时间未采集并保持 `null`；TTS 使用 `CachedTTS` 复用运行时，2/4/8 线程各 10 轮实测中，8 线程后 9 个热轮平均生成约 1.3985 秒、RTF 0.3162，2 线程约 4.9791 秒、RTF 1.1256，RSS 约 500 MiB。证据分别为 [GGUF 单次任务](../evaluation/jetson_gguf_metrics_result.json) 和 [TTS 30 轮结果](../evaluation/jetson_tts_runtime_results.json)。

可靠性收尾已覆盖 TaskManager 排队任务独立取消、关闭时取消 queued/中断 running 并等待终态、Whisper 子进程中断与回收，以及 GGUF 缺失指标的可空表达。最新 Windows/WSL 全量测试各为 **238 passed, 64 subtests passed**。

本报告给出最终验收状态；第 6 节保留各阶段收尾时的历史实施记录，其中的“下一阶段”或“待验证”只描述当时进度。当前结论以第 1、3、4、5、7、10、12、13 节及 Jetson 主报告为准。

---

## 2. 项目目标与建设范围

### 2.1 最终用户场景

目标系统最终应支持以下连续交互：

1. 用户通过 USB 麦克风说“你好，请介绍一下 YOLO26 的架构”。
2. 系统在本地完成语音活动检测和 Whisper 语音识别。
3. Conversation Manager 将系统提示词、历史对话和当前问题组织为模型输入。
4. Qwen3-1.7B 在本地生成中文回答。
5. 中文 TTS 将回答合成为音频并通过扬声器播放。
6. 用户继续追问“它的检测头有什么变化？”，系统利用推理时保存的上下文继续回答。
7. 用户说“先等一下”或执行界面打断操作时，系统停止播放并接收新的输入。

### 2.2 功能范围

- 中文及中英文混合语音识别。
- 中文自然语言理解、生成和多轮对话。
- 中文离线语音合成。
- 文本输入与语音输入。
- 上下文记忆、历史裁剪、会话保存与恢复。
- 清空会话、停止播放和用户打断。
- 麦克风设备枚举与切换。
- 模型加载状态、CPU、GPU、RAM、推理耗时和 Token/s 展示。
- LoRA/QLoRA 微调、评估、权重合并和 GGUF 量化。
- Jetson ARM64 独立部署和断网运行。
- 自动化测试、性能评估和完整技术文档。

### 2.3 环境与资产保护边界

- 工作范围限定为 `D:\Qwen-Voice-Assistant`、本项目明确使用的 WSL 映射目录和未来新建的 Jetson `~/EdgeVoice-AI/`。
- 不修改、删除或覆盖已有 YOLO26 项目及其数据集、权重和环境。
- Windows 全局 Python/PyTorch 不作为项目训练环境，不由脚本替换。
- Jetson 不复用 Windows/WSL 的 x86_64 wheel，不覆盖 JetPack 已有 CUDA/TensorRT。
- 模型权重、音频、大型数据、日志和密钥不进入 Git。

---

## 3. 总体技术设计

### 3.1 目标语音链路

```text
USB Microphone
      |
      v
Audio Capture --> Audio Buffer --> VAD
                                      |
                                      v
                              Whisper ASR
                                      |
                                      v
                           Conversation Manager
                                      |
                                      v
                               Qwen3-1.7B
                                      |
                                      v
                              Chinese TTS
                                      |
                                      v
                         Audio Queue / Playback
                                      |
                                   Speaker
```

FastAPI/WebSocket 负责后端接口和状态事件，PyQt6 负责聊天界面、设备选择、文本输入、对话控制及资源监控。耗时模型任务应在线程、工作进程或独立推理任务中执行，避免阻塞 FastAPI 事件循环和 UI 线程。

### 3.2 目标训练与部署链路

```text
原始 Qwen3-1.7B 测试
        |
        v
中文语音助手数据集 --> 清洗/去重/划分/验证
        |
        v
LoRA / QLoRA 微调 --> Validation / 测试集评估
        |
        v
保存最佳 Adapter --> 合并 Base Model + Adapter
        |
        v
Merged HF Model --> GGUF F16 --> GGUF Q4_K_M
        |
        v
llama.cpp CUDA Backend on Jetson AGX Orin
```

训练用 4-bit NF4 权重与部署用 GGUF Q4_K_M 是不同格式。后续必须先合并 Adapter 与基础模型，再执行 HF → GGUF 转换和 Q4_K_M 量化，不能将训练量化权重直接重命名为 GGUF。

### 3.3 实际技术栈与最终状态

| 子系统 | 技术 | 当前状态 |
|---|---|---|
| 训练 | PyTorch、Transformers、PEFT、TRL、Datasets、bitsandbytes | QLoRA 实机训练、独立评估与完整权重合并已完成 |
| 基础推理 | Transformers、Qwen3-1.7B、FP16/BF16 | WSL CUDA 实测完成 |
| Jetson LLM | llama.cpp CUDA、GGUF Q4_K_M | ARM64 CUDA 构建和完全离线问答通过；单次任务 60.64 Token/s |
| ASR | whisper.cpp、Whisper Small、Silero VAD | Jetson WAV 与 UM10 PulseAudio 真实人声通过；术语和短噪声边界保留 |
| TTS | sherpa-onnx、vits-melo-tts-zh_en、CachedTTS | Jetson 8 线程热生成约 1.3985 秒/RTF 0.3162；混合术语质量仍受限 |
| 后端 | FastAPI、Uvicorn、Pydantic、TaskManager | Jetson 断网冷启动及文本/WAV 通过；公网与多用户不属于本次验收 |
| 前端 | PyQt6、QThread | Windows/WSL 真实 FastAPI 联调完成；Jetson 验收使用 API 与实时 CLI |
| 测试 | pytest、Mock/Fake、实机测试 | 最新 Windows/WSL 各 238 passed, 64 subtests passed |
| 文档 | Markdown、真实图表、JSON 证据 | README、面试展示、阶段文档与主验收报告已关联 |

---

## 4. 硬件与开发环境基线

### 4.1 Windows 开发电脑

| 项目 | 实测结果 |
|---|---|
| 操作系统 | Windows 11 专业版，build 26100 |
| 主机内存 | 31.7 GiB |
| Python | 3.11.6 |
| Git | 2.54.0.windows.1 |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU |
| 显存 | 8188 MiB |
| NVIDIA 驱动 | 566.24 |
| 驱动报告 CUDA | 12.7 |
| Windows 全局 PyTorch | 2.12.1+cpu，CUDA 不可用 |
| Windows `nvcc` | 不在 PATH |
| D 盘总容量 | 约 572 GiB |
| 最终环境报告中的 D 盘余量 | 约 238 GiB |

Windows 全局 CPU PyTorch 未被修改。项目使用 `.venv-windows` 完成配置和测试工具隔离，GPU 模型开发使用 WSL 环境。

### 4.2 WSL2 环境

| 项目 | 实测结果 |
|---|---|
| WSL | 3.0.3.0，默认发行版使用 WSL2 |
| 发行版 | Ubuntu 26.04.1 LTS，x86_64 |
| 内核 | 6.18.54.1-microsoft-standard-WSL2 |
| 系统 Python | 3.14.4，无 pip、ensurepip、PyTorch |
| 系统 Git | 2.53.0 |
| 项目映射 | `/mnt/d/Qwen-Voice-Assistant` |
| GPU 透传 | `nvidia-smi` 可识别 RTX 4060 |
| 隔离 Python | 3.11.12 |
| 隔离 PyTorch | 2.7.1+cu126 |
| PyTorch CUDA Runtime | 12.6 |
| NumPy | 2.4.6 |

驱动报告 CUDA 12.7 与 PyTorch 使用 CUDA 12.6 Runtime 不矛盾：前者描述驱动支持能力，后者是 PyTorch wheel 携带的运行时版本。

### 4.3 Jetson 实机环境

| 项目 | 实测结果 | 验证状态 |
|---|---|---|
| 设备 | NVIDIA Jetson AGX Orin Developer Kit，aarch64 | 实机确认 |
| 内存 | 64 GB 规格，系统报告约 61 GiB 可用 RAM | 实机确认 |
| 系统 | JetPack/L4T R36.4.7、Ubuntu ARM64、CUDA 12.6 | 实机确认 |
| TensorRT | 10.3.0 | 实机确认 |
| 输入 | UM10 USB 麦克风，经 PulseAudio 采集 | 真实人声与 60 秒持续采集通过 |
| 输出 | HDMI 与蓝牙耳机，`aplay -D pulse` | 实际听音和打断通过 |

`deployment/jetson/health_check.sh` 及离线安装/构建流程均已在实机执行。完整硬件、网络与音频证据见 [Jetson 主验收报告](../evaluation/jetson_report.md)。

---

## 5. 十五阶段进度总览

| 阶段 | 内容 | 当前状态 | 说明 |
|---|---|---|---|
| 1 | 项目初始化与环境检查 | **已完成** | Windows/WSL/Jetson 环境均已实测 |
| 2 | Qwen3-1.7B 基础部署 | **已完成，WSL 实测通过** | 本地下载、BF16/FP16、Non-thinking、流式生成和多轮测试 |
| 3 | 中文语音助手数据集 | **已完成第一版** | 3207 条、独立测试集、去重统计、分层审读和来源许可证记录 |
| 4 | LoRA/QLoRA 微调 | **已完成，实机训练通过** | 2 epochs、720 steps、最佳验证 Loss 1.289399、最佳 Adapter 已保存 |
| 5 | 模型评估与权重合并 | **已完成，含人工质量限制** | test Loss 降低 53%、22 案例审读、Merged Model 已生成并运行 |
| 6 | GGUF 转换与 Q4_K_M 量化 | **已完成，WSL/Jetson 实测** | 量化对照、PPL、ARM64 CUDA 构建和 Jetson 单次真实指标均已保存 |
| 7 | Whisper ASR | **已完成实机功能验收** | 默认 Small；Jetson WAV/UM10 PulseAudio 通过；术语误识别仍保留 |
| 8 | 中文 TTS | **已完成实机功能验收** | CachedTTS、8 线程、30 轮结果、物理播放通过；混合术语质量待改进 |
| 9 | 多轮对话管理 | **已完成** | ASR → Qwen → TTS、打断、异常回滚和会话保存已验证 |
| 10 | FastAPI 后端 | **Jetson 离线验证完成** | 文本/WAV、后台队列、生命周期、中断、会话和音频下载 |
| 11 | PyQt6 前端 | **真实 FastAPI 联调完成** | WSL offscreen UI 证据；Jetson 实机验收使用 API/CLI |
| 12 | Jetson 部署 | **实机验收通过** | 1.83GB 最终包、离线安装、断网文本/WAV/实时蓝牙问答均通过 |
| 13 | 性能优化与评估 | **基础实测完成，持续扩充样本** | GGUF/TTS/VAD/整链路已有真实指标；更多文本与说话人待覆盖 |
| 14 | 自动化测试 | **最新双环境通过** | Windows/WSL 各 238 项测试及 64 个子测试 |
| 15 | 文档与 GitHub 交付 | **展示与证据入口已整理** | README、面试展示、技术文档、报告与 Changelog 关联主证据 |

当前后续重点是识别与断句质量：扩充真实人声、术语和噪声测试，降低“极其学习”类误识别与 0.418 秒短噪声误切分，并增加多样本性能评估。

---

## 6. 各阶段历史实施记录

> 本节按开发阶段保留当时的设计、指标和收尾语境。“仅清单”“待验证”“下一阶段”等表述均为对应阶段的历史状态；最终功能与验收以本报告其他当前状态章节为准。

### 6.1 项目骨架

已建立以下目录：

```text
configs/
datasets/raw/
datasets/processed/
models/
training/
inference/
voice/
backend/
frontend/
deployment/windows/
deployment/jetson/
deployment/scripts/
evaluation/
tests/
docs/
scripts/
logs/
requirements/
```

空目录使用 `.gitkeep` 保留结构。当前目录已经初始化为 Git 仓库，默认分支为 `main`。初始里程碑提交 `08737df` 已推送至公开仓库 `https://github.com/bianyuhao-0604/EdgeVoice-AI`，后续按验证后的里程碑持续更新。

### 6.2 配置与依赖分层

`configs/environment.yaml` 已定义：

- 项目名称和相对根目录。
- Python 3.11 次版本要求。
- 模型、日志和缓存路径。
- Hugging Face 官方地址、`HF_ENDPOINT` 环境变量入口和镜像地址。
- `device: auto`、`dtype: auto`。
- 初始 `max_context_length: 2048`、`max_new_tokens: 512`。
- 初始 `gpu_memory_fraction: 0.85`。

上述生成和显存参数是 8 GB 显存环境的初始保护配置，尚未经过 Qwen 实际负载验证。

依赖文件职责如下：

| 文件 | 用途 | 当前验证范围 |
|---|---|---|
| `requirements/base.txt` | PyYAML、psutil、NumPy、pytest | Windows/WSL 已安装验证 |
| `requirements/windows.txt` | Windows 应用环境入口 | 已用于初始化 |
| `requirements/inference.txt` | Transformers、Accelerate、safetensors、Hugging Face Hub | 仅清单，未安装验证 |
| `requirements/training.txt` | PEFT、TRL、Datasets、bitsandbytes、TensorBoard 等 | 仅清单，未安装验证 |
| `requirements/jetson.txt` | Jetson Python 依赖入口 | 未进行 ARM64 验证 |

### 6.3 环境检查器

`scripts/check_environment.py` 已实现：

- YAML 配置安全加载和关键字段校验。
- 项目相对路径解析。
- Python 版本、可执行路径和虚拟环境检查。
- Git 版本检查。
- 磁盘容量检查。
- 可选 PyTorch 检查。
- CUDA 可用性、GPU 名称、compute capability 和显存信息检查。
- 2×2 FP16 CUDA 矩阵乘法及归约测试。
- 文本和 JSON 输出。
- `--require-cuda` 必需 CUDA 模式。
- `--output` JSON 报告输出。
- 配置错误返回码 2，必要检查失败返回码 1。

实际报告保存在被 Git 忽略的 `logs/environment-windows.json` 和 `logs/environment-wsl.json`。

### 6.4 一键初始化

`scripts/init_windows.ps1`：

- 要求 Python 3.11。
- 创建并复用 `.venv-windows`。
- 仅修改项目虚拟环境中的 pip、setuptools、wheel 和依赖。
- 配置 120 秒 pip 读取超时和 5 次重试。
- 自动执行 pytest 和环境检查。

`scripts/init_wsl.sh`：

- 限制在当前 x86_64 WSL 场景使用。
- 使用固定 uv 0.6.14。
- uv 来自 PyPI 官方 wheel，并按发布元数据执行 SHA-256 校验。
- 使用项目内 `.tools/`、`.python/`、`.cache/` 和 `.venv-wsl/`。
- 不替换 Ubuntu 系统 Python 3.14。
- 支持 `UV_PYTHON_INSTALL_MIRROR`、`PYTORCH_INDEX_URL` 和 `TORCH_VERSION` 覆盖。
- 自动安装基础依赖和 CUDA PyTorch。
- 自动执行 pytest、必需 CUDA 检查和 FP16 运算。
- 已重复执行验证，已有解释器、虚拟环境和包会被复用。

### 6.5 文档与版本控制

- `README.md`：项目定位、实测环境、初始化命令和目录说明。
- `docs/03_ENVIRONMENT_SETUP.md`：详细环境记录、操作步骤和故障处理。
- `docs/PROJECT_DEVELOPMENT_REPORT.md`：本报告。
- `.gitignore`：排除虚拟环境、工具、缓存、模型、音频、大型数据、日志和密钥。
- `LICENSE`：项目代码采用 MIT；后续第三方资产单独记录原始许可证。
- `CONTRIBUTING.md`：分支、Conventional Commits、验证证据和持续同步流程。
- `CHANGELOG.md`：按 Keep a Changelog 记录新增、验证和待办事项。
- `.github/workflows/ci.yml`：Ubuntu/Windows Python 3.11 双平台 CI。
- `.github/pull_request_template.md`：变更、验证、安全和资产检查模板。
- `.gitattributes`、`.editorconfig`：统一换行、编码和缩进。

每个验证后的里程碑依次更新代码、测试、README、开发报告和 Changelog，再提交推送并检查 GitHub Actions。

### 6.6 第二阶段新增实现

- `scripts/download_qwen.py`：支持 Hugging Face、`HF_ENDPOINT`、镜像、本地目录和权重完整性校验。
- `inference/qwen_model.py`：GPU 自动识别、FP16/BF16、资源限制和有限 4-bit 回退计划。
- `inference/streaming.py`：流式文本、生成线程错误传播、中断和 TTFT/Token/s/显存统计。
- `inference/conversation.py`：System Prompt、多轮历史、Token 预算、历史裁剪、清空、保存和恢复。
- `inference/chat.py`：文本单轮与连续多轮 CLI。
- `scripts/benchmark_qwen.py`：原始模型中文、AI、多轮和长文本实测。
- `docs/QWEN_BASE_INFERENCE.md`、`evaluation/qwen_base_report.md`：复现步骤、性能和质量边界。
- `docs/THIRD_PARTY_NOTICES.md`：Qwen Apache-2.0 和主要依赖许可证记录。

BF16 冷加载 169.912295 秒，五条用例共生成 838 Token；排除首次预热后平均约 30.54 Token/s，最大生成阶段 CUDA 已分配显存约 3.27 GiB。FP16 也在离线环境完成中文问答。4-bit NF4 回退只有单元测试，未实际运行。

### 6.7 第六阶段新增实现

- 固定 llama.cpp b13642、commit `b580dc116e822c85138c7dfcfc396ec60645cb23`，使用经 SHA-256 校验的官方 Ubuntu x64 CPU 包。
- 通过 `deployment/scripts/prepare_llama_cpp.sh` 和 `convert_gguf.sh` 准备环境，从完整 BF16 Merged Model 生成 F16，再量化 Q4_K_M。
- F16/Q4 均为 GGUF v3，大小分别为 3,447,349,088 和 1,107,414,592 字节，SHA-256 已保存。
- `scripts/gguf_utils.py` 提供文件头、大小、SHA-256 和压缩率计算，新增 5 个纯 Python 测试。
- `scripts/benchmark_gguf.py` 已保存三组中文输出、llama-bench 原始表格、163 条独立测试回答的困惑度及结构化指标。
- `deployment/jetson/build_llama_cpp.sh` 提供固定版本的 ARM64 CUDA 构建入口；第六阶段收尾时仅完成语法检查，后续已在 Jetson 实机执行并通过。
- 最终审读同时记录 Q4 体积下降 67.876343%、CPU `tg64` 提升至 34.57 ± 0.67 t/s、PPL 上升 3.207333% 和中文质量边界。

### 6.8 第七阶段新增实现

- 固定 whisper.cpp b5907、commit `5eaee0cc9024eb9e9a99469199920c8b7f5cb9ec`，实际二进制版本 1.9.6。
- `scripts/download_whisper.py` 缓存并校验多语言 Tiny/Base/Small 和 Silero VAD，使用 Hugging Face LFS SHA-256。
- `scripts/download_github_asset.py` 提供并行 Range、响应长度、Content-Range 和大小写不敏感 SHA-256 校验。
- `voice/audio.py` 实现 16 kHz 单声道 PCM16 读写与有界 sounddevice 采集；`voice/whisper.py` 实现 VAD/GPU 命令、动态库环境和 JSON 转写。
- `voice/asr.py` 提供文件或固定时长录音输入；`scripts/benchmark_whisper.py` 保存 CER、RTF、原始文本和后端日志。
- Windows/WSL CPU 与 Windows CUDA 三模型结果已保存，Small 以宏平均 CER 0.183824 选型，CUDA 总 RTF 0.319710。
- 模型对比样本采用本机中文系统语音；UM10 手动真实人声已识别成功，sounddevice 直采和术语/繁简错误边界均已公开。
- `deployment/jetson/build_whisper_cpp.sh` 提供固定版本 ARM64 CUDA 构建入口，未实机执行。

### 6.9 第八阶段新增实现

- 固定 `vits-melo-tts-zh_en` 归档 167,218,472 字节及 SHA-256，提供 Range 下载、安全解压和目录校验。
- `voice/tts.py` 实现 sherpa-onnx 离线 VITS、空文本/资产/样本校验、44.1 kHz PCM16 和 RTF。
- `voice/speak.py` 提供单条文本 CLI；`scripts/benchmark_tts.py` 固定中文、混合术语和数字案例。
- `voice/audio.py` 增加可选采样率读取和 NumPy 线性重采样，Whisper 回读使用独立 16 kHz 副本。
- Windows/WSL 真实合成通过，三案例总音频 12.493333 秒、wall 4.114318 秒、RTF 0.329321。
- 回读显示基础中文 CER 0.071619、数字 0.153846、混合术语 0.750000，术语失真明确限制当前可用性结论。
- Jetson、扬声器、连续播放和主观听音不在已完成证据范围内。

### 6.10 第九阶段新增实现

- `ConversationManager.discard_pending()` 移除生成中断或失败的未回答轮次，保持后续会话可用。
- `VoiceAssistant` 编排 ASR、Conversation Manager、Merged Qwen 和 Melo TTS，管理状态、打断、异常和整轮 wall。
- `voice/voice_chat.py` 一次加载 Qwen，顺序处理多个 WAV，保存会话和结构化结果。
- 空识别不写历史；生成异常回滚；TTS 异常保留文字回答；活动轮次禁止清空/保存。
- 真实“机器学习/实际应用”双轮正确承接并生成两个非静音 WAV，整轮 wall 为 18.021430 和 20.191846 秒。
- 一次 ASR 将“过拟合”误识别并导致偏题的证据单独保存，不用成功案例覆盖。
- 真实硬件打断、播放和 Jetson 整链路仍待验证。

### 6.11 第十阶段新增实现

- `VoiceAssistant.ask_text()` 与 WAV 共用生成、TTS 和会话逻辑。
- `backend/service.py` 以单线程 TaskManager 串行处理任务，提供 UUID、状态、结果、中断和会话保护。
- `backend/app.py` 提供健康检查、文本/WAV 任务、轮询、中断、会话和安全音频下载。
- `backend/factory.py` 延迟加载 Qwen，后续 HTTP 请求复用模型与会话。
- 上传限制 20 MiB、16 kHz 单声道 PCM16；音频下载仅允许 `turn-<数字>.wav`。
- 真实文本/WAV HTTP 任务均完成，第二轮承接机器学习，音频下载返回 200 和有效 RIFF。
- 当前为 `127.0.0.1` 单会话开发服务，公网认证、多用户隔离和 Jetson 生产部署未验证。

### 6.12 第十一阶段新增实现

- `frontend/api_client.py` 提供文本/WAV、轮询、会话和音频 URL，显式禁用本地系统代理。
- `frontend/workers.py` 以 QThread 执行阻塞请求，避免 UI 阻塞。
- `frontend/main_window.py` 提供文本/WAV、历史、状态、中断、清空和播放按钮。
- 完成/失败清空活动任务 ID，退出时处理活动任务和工作线程。
- `scripts/verify_frontend.py` 提供健康检查、启动重试、应用字体、真实联调和截图。
- 最终窗口显示两轮中文回答，状态 completed，播放按钮已启用，截图位于 `evaluation/frontend.png`。
- 最终联调在 WSL Qt offscreen 后端完成，实际扬声器、物理显示环境和 Jetson UI 未验证。

### 6.13 第十二阶段离线部署准备

- `inference/llama_cpp_model.py` 实现 Qwen3 非思考多轮提示、GGUF 调用、进程中断和回答解析。
- `backend/factory.py` 支持 `EDGEVOICE_QWEN_BACKEND=gguf`，无需 PyTorch 或 merged HF。
- `deployment/jetson/install_offline.sh` 在 Jetson 用户目录复制资产、创建 ARM64 Python 环境并原生构建。
- `deployment/jetson/env.sh` 和 `run_offline.sh` 统一 GGUF 后端、动态库和 Uvicorn 启动。
- `deployment/jetson/create_offline_bundle.sh` 仅选择必要代码、模型、源码、Python 和 wheels，并生成 SHA-256。
- 离线传输使用 2.5GB 分卷阈值；单包直传优先，分卷合并后校验。
- `docs/14_JETSON_OFFLINE.md` 提供安装、启动、断网验收和前置条件；Jetson 已校验并解压原包，安装路径修复后的实机重跑待完成。

---

## 7. 测试与验证证据

### 7.1 最终重新执行的自动化测试

Windows：

```text
命令：.venv-windows/Scripts/python.exe -m pytest -q
结果：238 passed, 64 subtests passed
```

WSL：

```text
命令：.venv-wsl/bin/python -m pytest -q
结果：238 passed, 64 subtests passed
```

这里共有 238 个不同测试用例及 64 个子测试，分别在 Windows 和 WSL 执行通过。测试覆盖环境、模型、数据、训练、评估、合并、GGUF、Whisper、TTS 资产、CachedTTS、重采样、CLI、JSON、VAD、连续会话、播放打断、异常回滚、任务生命周期和离线打包；其中 37 个是数据质量回归子测试，另含录音、TTS 参数及可靠性边界子测试。

### 7.2 实际 CUDA 验证

WSL 最终环境报告记录：

| 检查项 | 实测值 |
|---|---|
| Python | 3.11.12 |
| 虚拟环境 | True |
| PyTorch | 2.7.1+cu126 |
| PyTorch CUDA | 12.6 |
| CUDA Available | True |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU |
| Compute Capability | `[8, 9]` |
| CUDA 测试 | Passed |
| 运算 | 2×2 FP16 矩阵乘法及归约 |
| 运算结果 | 8.0 |
| 总体状态 | Passed |

该结果是实际 GPU 运算证据，不是 Mock 结果。

### 7.3 其他实际验证

- Windows/WSL 初始化脚本均可重复执行；最新全量测试各为 238 项及 64 个子测试。
- 原始 Qwen3-1.7B BF16 中文、多轮、长文本和 FP16 离线问答均有真实结果。
- 3207 条数据完成独立划分、重复/泄漏检查与分层人工审读；QLoRA 训练、独立测试和完整 BF16 合并已执行。
- F16/Q4 GGUF v3、文件大小和 SHA-256 已验证；WSL 性能/PPL 对照与 Jetson 单次 60.64 Token/s 结果分别保存，未采集的 load time 为 `null`。
- Whisper Tiny/Base/Small 的 Windows/WSL CPU 与 Windows CUDA 固定 WAV 基准已实测；CUDA 进程由 `nvidia-smi --query-compute-apps` 捕获。
- Jetson 原生 Whisper 已完成 FastAPI WAV、UM10 PulseAudio 真实人声和断网实时识别；生产路径支持子进程中断与回收。
- Melo 在 Windows/WSL 与 Jetson 均生成非静音 44.1 kHz PCM16；Jetson CachedTTS 30 轮结果、8/2 线程热生成均值和约 500 MiB RSS 已保存。
- Jetson HDMI/蓝牙实际听音与 1 秒播放打断通过；断网冷启动、文本/WAV 和实时问答均通过。
- 早期 WSL 双轮“机器学习/实际应用”、一次“过拟合”ASR 偏题、Jetson 一次“极其学习”误识别和 0.418 秒短噪声误切分证据均保留。
- TaskManager 排队任务独立取消、关闭终态、Whisper 进程回收和 CachedTTS 运行时复用均有自动化回归。
- `.venv-windows`、`.venv-wsl`、`.python`、`.tools`、`.cache`、模型、音频和日志忽略规则已验证。
- 最终离线包大小与 SHA-256 已核验；`466ac2d` 的 GitHub Actions run `52908082017` 成功。

### 7.4 Mock 与实机证据边界

- CUDA Fake、缺失 PyTorch 和 CPU-only 分支只用于验证报告字段与异常分支；真实 GPU FP16、Qwen、QLoRA 和 Jetson CUDA 结果另行保存。
- 4-bit NF4 自动回退没有由真实 OOM 触发验证，不能据此声明自动恢复已验收。
- FastAPI、会话和中断测试使用 Fake 控制时序；真实 Uvicorn 与 Jetson 文本/WAV、断网冷启动和物理音频结果单独举证。
- WSL GGUF 基准与 Jetson 单次任务样本量不同；中文三例和单次生成不能证明全面质量等价或稳定延迟分布。
- Whisper 固定 WAV 基准、Windows 手动人声和 Jetson PulseAudio 实时人声分别记录；更多说话人、口音、术语和噪声仍待覆盖。
- TTS 混合术语回读失真与短噪声 VAD 误切分是仍未解决的质量问题。

---

## 8. 已发现问题及处理记录

| 问题 | 定位结果 | 处理措施 | 最终状态 |
|---|---|---|---|
| Windows pip 下载读取超时 | 默认读取超时导致 2 MiB 更新包下载失败 | 设置 120 秒超时、5 次重试 | 初始化通过 |
| GitHub uv 发布包持续 0 字节 | 当前网络路径停滞 | 改用 PyPI 官方 uv wheel和 SHA-256 校验 | uv 安装成功 |
| uv wheel 内执行文件路径不匹配 | 实际路径为 `uv-0.6.14.data/scripts/uv` | 修正提取路径 | uv 0.6.14 可执行 |
| PyPI 元数据瞬时读取超时 | urllib socket read timeout，未发现生效中的 urllib 代理 | 元数据和 wheel 下载均最多重试 3 次 | 下载完成 |
| `download.pytorch.org:443` 不可连接 | 实际连接失败 | 改用已验证可访问的南京大学 PyTorch cu126 镜像 | PyTorch 安装成功 |
| uv 下载 CPython 响应超时 | python-build-standalone 响应体读取超时 | 使用已验证文件可访问的 npmmirror 镜像 | Python 3.11.12 安装成功 |
| PyTorch 提示缺少 NumPy | 基础依赖未包含 NumPy | 加入并安装 NumPy 2.4.6 | 最终复测无该警告 |
| Hugging Face 官方源连接超时 | 当前环境无法访问官方配置文件，镜像返回 200 | 使用 `hf-mirror.com` 下载并校验本地权重 | Qwen 权重下载和加载成功 |
| 基准脚本直接运行找不到 `inference` | 直接执行时 `sys.path` 只包含 `scripts/` | 修复入口并增加 Windows/WSL/CI `--help` 回归检查 | 入口检查通过 |
| Transformers 4.57 弃用 `torch_dtype` | 真实 FP16 日志出现弃用警告 | 失败测试后改用 `dtype`，最低 Transformers 设为 4.57 | 最终 FP16 离线复测无该警告 |
| GGUF 转换写词表缺少 sentencepiece | 首次转换在词表阶段失败 | 在 `requirements/gguf.txt` 增加并安装 sentencepiece | 转换完成 |
| WSL 缺少系统 cmake/gcc 和 libgomp | 无法直接构建/运行上游工具 | 使用固定官方 CPU 包并将 libgomp 解压到项目 `.tools/sysroot/` | F16/Q4 CPU 基准完成 |
| Windows tar 未正确创建 Linux 动态库符号链接 | Windows 解压包不能直接用于 WSL | 改为在 WSL 内解压官方归档 | llama.cpp 二进制运行成功 |

所有镜像和版本参数均保留可覆盖入口。网络问题没有被记录为模型或依赖兼容成功，最终结论以安装后的实际导入、测试和 CUDA 运算为准。

---

## 9. 当前交付文件清单

```text
D:\Qwen-Voice-Assistant\
├── .github\                 CI 与 PR 模板
├── configs\                 环境、数据集和训练配置
├── datasets\                3207 条划分数据、统计与来源许可
├── deployment\
│   ├── jetson\              健康检查与 llama.cpp ARM64 CUDA 构建
│   └── scripts\             llama.cpp 准备与 GGUF 转换
├── docs\                    03–08 阶段文档、报告、交接与第三方说明
├── evaluation\              Qwen、数据、QLoRA、合并和 GGUF 实测证据
├── inference\               Qwen 加载、流式生成、多轮对话和 CLI
├── models\                  本地权重与 GGUF（Git 忽略）
├── requirements\            base/windows/inference/training/gguf/voice/jetson
├── scripts\                 下载、检查、数据、绘图、Qwen/GGUF 基准
├── tests\                   238 项测试与 64 个子测试
├── training\                QLoRA、评估、合并与训练配置
├── voice\                   Whisper ASR、Melo TTS、VAD 与音频
├── backend\                 FastAPI、任务生命周期与会话服务
├── frontend\                PyQt6 主窗口、API 客户端和 QThread
├── README.md
├── CHANGELOG.md
├── CONTRIBUTING.md
└── LICENSE
```

`.venv-windows/`、`.venv-wsl/`、`.python/`、`.tools/` 和 `.cache/` 是本地环境资产，不属于 Git 交付内容。

---

## 10. 最终验收标准对照

| 验收项目 | 当前状态 | 证据或差距 |
|---|---|---|
| Qwen 基础模型成功运行 | **WSL 实测通过** | BF16 五条基准、FP16 离线问答和原始输出已保存 |
| Qwen LoRA 微调并保存 Adapter | **QLoRA 实机训练通过** | 2 epochs、最佳 checkpoint-650、69.78 MB Adapter 与哈希证据 |
| 模型前后对比报告 | **已完成** | test Loss、22 案例原文、人工审读和两张图表；未宣称全面胜出 |
| 完整模型合并 | **已完成** | BF16 `models/merged/` 已保存并重新加载生成中文 |
| GGUF 转换 | **WSL 实测通过** | F16 GGUF v3 已生成，大小和 SHA-256 已保存 |
| Q4_K_M 量化 | **WSL/Jetson 实测通过** | 体积/PPL 对照及 Jetson 单次 60.64 Token/s 已保存 |
| Jetson 成功加载模型 | **实机通过** | Q4_K_M、Whisper、Melo 完全离线加载与问答通过 |
| Whisper 中文识别 | **Jetson 真实人声通过** | WAV、UM10 PulseAudio 与断网识别通过；术语误识别保留 |
| 中文 TTS 生成语音 | **Jetson 实机通过** | CachedTTS、30 轮性能与非静音 WAV；混合术语回读失真保留 |
| USB 麦克风采集 | **Jetson UM10 通过** | PulseAudio 直采、60 秒无丢块及真实人声 VAD/ASR 通过 |
| 扬声器播放 | **HDMI/蓝牙实机通过** | 用户实际听音，`aplay` 1 秒打断无残留进程 |
| 多轮连续对话 | **实机通过** | 早期 WSL 双轮与 Jetson 断网实时问答均有证据；失败样本保留 |
| FastAPI 正常运行 | **Jetson 断网验证通过** | 冷启动、文本/WAV、会话和音频下载通过；公网与多用户未实现 |
| PyQt6 正常运行 | **真实 FastAPI 联调通过** | WSL offscreen 双轮窗口证据；Jetson UI 不属于实机验收范围 |
| 断网语音问答 | **实机通过** | 真实 UM10 人声、正确主回答、蓝牙听音，整轮 13.113806 秒 |
| 实际性能评估 | **基础实测完成** | GGUF、TTS、VAD、ASR 与整链路真实指标已保存；继续扩充样本 |
| 完整 GitHub 文档 | **已整理展示与证据入口** | README、面试展示、技术文档、Changelog 与主报告互链 |
| Windows/WSL 开发基础环境 | **双环境通过** | 最新各 238 passed, 64 subtests passed，CUDA 实测证据齐全 |
| Jetson 基础环境检查 | **实机通过** | AGX Orin、JetPack R36.4.7、TensorRT 10.3.0、CUDA 12.6 已确认 |

---

## 11. 主要技术风险与控制措施

### 11.1 RTX 4060 8 GB 显存

Qwen3-1.7B BF16/FP16 已在 8 GB RTX 4060 上实际运行。当前默认上下文 2048、生成上限 256，并限制 GPU `max_memory` 为总显存的 85%。BF16 生成阶段峰值约 3.27 GiB；该指标不包括独立加载峰值。长回答达到 Token 上限会截断，后续需要针对语音回答控制长度。4-bit 回退保持有界，未实际验证前不声明可用。

### 11.2 Python 与训练依赖兼容性

WSL 系统 Python 3.14 不作为训练基线，项目已隔离 Python 3.11。`requirements/training.txt` 中的 bitsandbytes、PEFT、TRL 等已安装并完成真实 QLoRA 训练与评估；GGUF 转换所需的 sentencepiece 已单独加入 `requirements/gguf.txt`。后续语音依赖继续分文件管理，不改变已验证的训练环境。

### 11.3 Jetson ARM64 与 JetPack 兼容性

Jetson 的 L4T、CUDA、TensorRT、编译器、Python 和音频系统已完成实机核验；llama.cpp、whisper.cpp 均为 ARM64 原生 CUDA 构建，未复制 WSL x86_64 二进制。后续升级 JetPack 或依赖时仍需重新验证兼容性，当前风险主要是术语识别、短噪声断句和混合术语发音质量。

### 11.4 上下文与微调职责

多轮上下文能力主要由 Conversation Manager 和模型上下文窗口实现。LoRA 用于调整回答风格和任务行为，不能将推理时历史管理错误归因于微调。

### 11.5 数据和模型资产

后续数据集需要独立测试集、格式验证和去重，技术内容必须可核查。模型、数据集、TTS 声音和第三方代码引入时必须记录来源与许可证，密钥和个人信息不得进入 Git。

### 11.6 量化收益与质量边界

Q4_K_M 显著降低模型大小并提高本次 WSL CPU 吞吐量，但 PPL 上升 3.207333%，且三组提示不足以证明全面质量等价。后续部署应同时保留 F16 对照、识别任务相关质量评估和 Jetson 实测，不只按文件大小或 Token/s 选型。

---

## 12. 后续开发计划

### 12.1 识别与断句质量

1. 扩充不同说话人、口音、术语和噪声的真实 UM10 样本，固定保存识别原文与失败案例。
2. 针对“机器学习/极其学习”等误识别评估模型、提示和文本后处理，不用成功案例覆盖失败。
3. 调整 VAD 阈值、最短语音和静音时长，重点回归 0.418 秒短噪声误切分，同时检查真实短命令是否被过滤。
4. 继续改进 TTS 混合术语规范化，并分离 ASR 回读误差与合成质量问题。

### 12.2 性能与交付维护

| 工作 | 主要交付 |
|---|---|
| 多样本 Jetson 性能 | GGUF 多提示 token/延迟分布、TTS 多文本热生成与整链路分阶段指标 |
| 可靠性回归 | 任务生命周期、Whisper 进程回收、CachedTTS、播放打断和正常关闭 |
| 文档与证据 | 保持 README、面试展示、报告、CHANGELOG 和结构化 JSON 一致 |
| 可选生产化 | 公网认证、多用户隔离和部署安全需独立设计与验收 |

后续复测不重复下载已验证模型或重跑无变化的历史基准；新指标必须来自真实运行，缺失字段继续使用 `null`。

---

## 13. 当前结论

EdgeVoice-AI 已完成从中文数据、QLoRA 微调与评估、完整权重合并、GGUF 量化，到 Whisper、Melo、会话、FastAPI、PyQt6 和实时 VAD 的完整工程链路。Jetson AGX Orin 64GB 上的离线安装、ARM64 CUDA 构建、文本/WAV、UM10 真实人声、蓝牙播放与打断、断网冷启动和实时问答均已通过实机验收。

最终证据同时包含成功与失败：断网实时主回答正确并可听到，GGUF 与 CachedTTS 有真实结构化性能数据；术语误识别、混合术语回读失真和 0.418 秒短噪声误切分继续公开展示。最新 Windows/WSL 各 238 项测试及 64 个子测试通过。项目当前进入语音质量和多样本性能优化阶段，主证据始终为 [Jetson 实机验证报告](../evaluation/jetson_report.md)。

---

## 附录 A：常用复现命令

### Windows 初始化

```powershell
powershell -ExecutionPolicy Bypass -File scripts/init_windows.ps1
```

### WSL 初始化

```bash
cd /mnt/d/Qwen-Voice-Assistant
bash scripts/init_wsl.sh
```

### Windows 检查与测试

```powershell
.venv-windows\Scripts\python.exe -m pytest -q
.venv-windows\Scripts\python.exe scripts\check_environment.py --json
```

### WSL 检查与测试

```bash
.venv-wsl/bin/python -m pytest -q
.venv-wsl/bin/python scripts/check_environment.py --require-cuda --cuda-test --json
```

### Qwen 本地下载、对话与基准

```bash
export HF_HUB_DISABLE_XET=1
.venv-wsl/bin/python scripts/download_qwen.py --endpoint https://hf-mirror.com
.venv-wsl/bin/python inference/chat.py --dtype auto
.venv-wsl/bin/python scripts/benchmark_qwen.py --dtype auto
```

### GGUF 转换与已保存结果复现

```bash
bash deployment/scripts/prepare_llama_cpp.sh
bash deployment/scripts/convert_gguf.sh
.venv-wsl/bin/python scripts/benchmark_gguf.py
```

这些命令仅用于需要完整复现时；本次第六阶段结果审读和文档收尾没有重新执行基准。

### Whisper 资产、单条识别与基准

```bash
.venv-windows/Scripts/python.exe scripts/download_whisper.py --model tiny --model base --model small --vad
powershell -ExecutionPolicy Bypass -File deployment/windows/prepare_whisper_cpp.ps1
.venv-windows/Scripts/python.exe voice/asr.py --audio logs/asr/case-03.wav --model models/whisper/ggml-small.bin
.venv-windows/Scripts/python.exe scripts/benchmark_whisper.py --manifest logs/asr/manifest.json --model tiny --model base --model small
```

WSL 使用 `bash deployment/scripts/prepare_whisper_cpp.sh`，并向 ASR/基准命令添加 `--cpu`；原始 WAV 和清单保存在被 Git 忽略的 `logs/asr/`。这些命令用于完整复现，本次文档收尾不重跑既有 ASR 基准。

### Melo TTS 合成与基准

```bash
.venv-windows/Scripts/python.exe scripts/download_tts.py
.venv-windows/Scripts/python.exe voice/speak.py --text "你好，我是你的本地中文语音助手。" --output logs/tts/zh-basic.wav
.venv-windows/Scripts/python.exe scripts/benchmark_tts.py --roundtrip-whisper
```

WSL 使用 `.tools/bin/uv pip install --python .venv-wsl/bin/python -r requirements/voice.txt` 安装依赖，并通过 `scripts/download_tts.py --skip-download` 复用归档。原始 WAV 和回读副本保存在被 Git 忽略的 `logs/tts/`。

### 多轮语音对话

```bash
.venv-wsl/bin/python voice/voice_chat.py \
  --audio logs/asr/dialogue-ml-01.wav \
  --audio logs/asr/dialogue-ml-02.wav \
  --whisper-cpu \
  --session logs/assistant/ml-session.json \
  --report evaluation/voice_assistant_results.json
```

Qwen 默认加载 `models/merged/`，多个 `--audio` 在同一进程中复用模型和会话；添加 `--resume` 可恢复会话。

### FastAPI 服务

```bash
.tools/bin/uv pip install --python .venv-wsl/bin/python -r requirements/backend.txt
.venv-wsl/bin/python -m uvicorn backend.app:app --host 127.0.0.1 --port 8765
```

健康检查为 `GET /api/health`；通过 `/api/tasks/text`、`/api/tasks/audio` 创建任务，再以任务 ID 查询结果。真实验证结束后应停止 Uvicorn 进程。

### Jetson 实机检查与实时问答

```bash
cd ~/EdgeVoice-AI
source deployment/jetson/env.sh
bash deployment/jetson/health_check.sh
python voice/realtime_chat.py \
  --device pulse \
  --duration 60 \
  --report logs/realtime/conversation-report.json
```

上述 Jetson 检查、安装、服务和实时问答均已有实机证据。`env.sh` 将 TTS 默认设为 8 线程，并使用 `aplay + pulse` 跟随默认蓝牙输出；命令和结果以 [Jetson 主验收报告](../evaluation/jetson_report.md) 为准。
