# EdgeVoice-AI 项目开发报告书

| 文档项 | 内容 |
|---|---|
| 项目名称 | EdgeVoice-AI |
| 项目根目录 | `D:\Qwen-Voice-Assistant` |
| GitHub 仓库 | https://github.com/bianyuhao-0604/EdgeVoice-AI |
| 报告类型 | 阶段性完整开发报告 |
| 文档版本 | v0.13 |
| 报告日期 | 2026-12-30 |
| 当前开发阶段 | Jetson 离线安装与实时语音集成 |
| 总体状态 | Jetson 安装、文本/WAV、播放与打断已通过；UM10 真实人声与断网整链路待完成 |

---

## 1. 执行摘要

EdgeVoice-AI 的目标是构建一套可在 NVIDIA Jetson AGX Orin 64GB Developer Kit 上完全离线运行的中文智能语音助手。目标系统使用 Whisper 完成语音识别，使用 Qwen3-1.7B 完成中文多轮对话，使用适合 ARM64 的离线中文 TTS 完成语音合成，并提供 LoRA/QLoRA 微调、GGUF Q4_K_M 量化、FastAPI 服务、PyQt6 图形界面、性能测试和技术文档。

截至本报告日期，项目已完成 Windows 与 WSL2 的只读环境调查、项目目录初始化、依赖分层、环境检查工具、一键初始化脚本、第一阶段自动化测试和环境文档。WSL2 中已经建立独立 Python 3.11.12 环境，安装并实际验证 PyTorch `2.7.1+cu126`。RTX 4060 Laptop GPU 的 CUDA 可用性、compute capability 8.9 和 FP16 张量运算均已通过实测。

第二阶段已完成原始 Qwen3-1.7B 的镜像下载、本地加载、Non-thinking 流式生成和中文多轮测试。BF16 基准包含中文问答、AI 技术问题、384 Token 长文本和两轮 YOLO 对话；预热后平均约 30.54 Token/s。FP16 本地问答也已在 Hugging Face 与 Transformers 离线模式下运行。原始结果见 `evaluation/qwen_base_benchmark.json`，质量分析见 `evaluation/qwen_base_report.md`。

第三阶段已生成 3207 条第一版数据：210 条项目策划核心样本和 2997 条严格过滤的通用中文样本。训练、验证、测试分别保存，最终重复内容和 group 泄漏均为 0。构建经过多轮真实分层审读，37 个失败样例已转化为质量回归子测试，另将最终审读发现的 3 个样本 ID 固定加入黑名单。BELLE 派生数据保留 GPL-3.0 和研究用途限制，不宣称外部样本全部逐条人工核验。

第四阶段已完成真实 QLoRA 训练：2 epochs、720 steps，平均 train Loss 1.454851，最佳 validation Loss 1.289399，对应 checkpoint-650。可训练参数 17,432,576，峰值 CUDA 已分配显存约 3.88 GiB，最佳 Adapter 为 69.78 MB，并与最佳 Checkpoint 的 SHA-256 一致。完整训练证据见 `evaluation/qlora_training_report.md`。

第五阶段在相同 4-bit 条件下完成独立评估：test Loss 从 3.757516 降至 1.765869，平均回答长度减少 65.16%。22 个生成案例已逐条人工审读，确认简洁性改善，同时保留 PyTorch 技术错误、数量约束和不确定性失败，未宣称微调全面胜出。最佳 Adapter 已合并为完整 BF16 `models/merged/`，无 LoRA 键，并重新加载生成中文。详见 `docs/07_MODEL_EVALUATION.md`。

第六阶段固定 llama.cpp b13642，从完整 BF16 Merged Model 生成并校验 GGUF v3 F16 与 Q4_K_M。Q4 大小减少 67.876343%，WSL CPU 8 threads 的 `tg64` 从 14.14 ± 2.84 提升至 34.57 ± 0.67 t/s；同一 163 条独立测试回答上的 PPL 从 14.2486 ± 0.63919 升至 14.7056 ± 0.65013，增幅 3.207333%。三组中文输出已逐条审读，保留过拟合提示未遵守“两句话”和 YOLO 技术表述简化等限制。完整证据见 `docs/08_MODEL_QUANTIZATION.md` 与 `evaluation/gguf_quantization_results.json`。

第七阶段固定 whisper.cpp b5907，完成多语言 Tiny/Base/Small、Silero VAD、16 kHz PCM16、文件/麦克风 CLI、JSON 结果和中文 CER/RTF 基准。Small 宏平均 CER 为 0.183824，Windows CUDA/CPU 总 RTF 分别为 0.319710 和 0.776214，WSL CPU 为 2.633399；CUDA 进程已通过 `nvidia-smi --query-compute-apps` 捕获。模型对比使用本机中文系统语音，补充的 UM10 Windows 手动真实人声也已识别成功，RTF 0.144856；sounddevice 直采仍需调整。详见 `docs/09_WHISPER_ASR.md`、`evaluation/whisper_asr_report.md` 和 `evaluation/whisper_um10_result.json`。

第八阶段采用 sherpa-onnx + `vits-melo-tts-zh_en`，实现固定模型下载、离线合成、44.1 kHz PCM16 CLI 和三案例基准。总音频 12.493333 秒、wall 4.114318 秒、RTF 0.329321；基础中文回读 CER 0.071619，混合术语回读 CER 达 0.750000，明确保留术语失真限制。Windows/WSL 均有真实 WAV，Jetson 与播放链路未验证。详见 `docs/10_CHINESE_TTS.md` 和 `evaluation/tts_report.md`。

第九阶段新增 `VoiceAssistant`，统一 ASR、Conversation Manager、Merged Qwen 和 Melo TTS，支持空识别、生成中断/失败回滚、TTS 失败保留文本和会话保存。真实“机器学习/实际应用”双轮正确承接并生成 WAV，整轮 wall 分别为 18.021430 和 20.191846 秒；另一次“过拟合”ASR 偏题证据单独保留。详见 `docs/11_CONVERSATION.md` 和 `evaluation/voice_assistant_report.md`。

第十阶段新增 FastAPI 与 TaskManager，提供文本/WAV 后台任务、状态查询、中断、会话和安全音频下载。真实 Uvicorn 文本与 WAV 连续请求均完成，第二轮承接机器学习主题，`/api/audio/turn-002.wav` 返回 200 和有效 RIFF；Qwen 冷加载 220.833964 秒，第二轮整轮 wall 18.839665 秒。详见 `docs/12_FASTAPI.md` 和 `evaluation/backend_report.md`。

第十一阶段新增 PyQt6 主窗口、API 客户端和 QThread，提供文本/WAV、历史、状态、中断、清空和播放控制。真实 FastAPI 联调显示两轮中文回答，最终状态 completed，播放按钮已启用，可读截图保存至 `evaluation/frontend.png`。最终联调在 WSL Qt offscreen 后端完成，实际扬声器和 Jetson UI 未验证。详见 `docs/13_PYQT6_FRONTEND.md` 和 `evaluation/frontend_report.md`。

第十二阶段采用 GGUF Q4 + Whisper Small + Melo + FastAPI 的离线部署方式，新增 `LlamaCppQwen` 和 `EDGEVOICE_QWEN_BACKEND=gguf`，避免携带 merged HF、PyTorch 或 GUI。`deployment/jetson/create_offline_bundle.sh` 生成代码、模型、源码、ARM64 Python、uv 和 wheels，`install_offline.sh` 在用户目录完成离线安装和原生构建。离线包已在 Jetson 校验并解压，但包根路径缺陷使安装停在复制阶段；仓库路径已修复并增加回归测试，实机安装仍待完成。安装与断网验收见 `docs/14_JETSON_OFFLINE.md`。

实时语音补充已实现持续麦克风采集、Silero VAD 自动断句、独立有界会话队列、ASR → Qwen → TTS 连续对话、WAV 播放和语音开始打断。每轮以 `segment_id` 关联结果，覆盖关闭超时、关闭期间提交、GGUF 中断异常、播放启动竞态、会话回滚和 CLI 错误报告。真实 ONNX 在 Windows/WSL 初始化及音频处理通过；UM10、扬声器和 Jetson 60 秒实机验收仍未完成。详见 `docs/STAGE2_REALTIME_VAD.md`。

Jetson 的 JetPack R36.4.7、TensorRT 10.3.0、USB 麦克风和扬声器信息来自项目目标环境描述，尚未通过实机脚本核验。

因此，本报告是覆盖总体设计和当前实施证据的阶段性报告，不是最终验收报告。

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

### 3.3 计划技术栈

| 子系统 | 计划技术 | 当前状态 |
|---|---|---|
| 训练 | PyTorch、Transformers、PEFT、TRL、Datasets、bitsandbytes | QLoRA 实机训练、评估与合并已完成 |
| 基础推理 | Transformers、Qwen3-1.7B、FP16/BF16 | WSL CUDA 实测完成 |
| Jetson LLM | llama.cpp CUDA、GGUF Q4_K_M | F16/Q4 与 WSL CPU 基准完成；Jetson CUDA 待实测 |
| ASR | whisper.cpp、Whisper Tiny/Base/Small、Silero VAD | 文件识别与 CPU/CUDA 评估完成，默认 Small；UM10 手动录音通过，直采待调整 |
| TTS | sherpa-onnx、vits-melo-tts-zh_en | Windows/WSL 文件合成与回读完成；混合术语和 Jetson 待验证 |
| 后端 | FastAPI、Uvicorn、Pydantic、Asyncio | 真实文本/WAV HTTP 验证完成；公网与多用户待实现 |
| 前端 | PyQt6、QThread/异步 WebSocket | 未开始 |
| 测试 | pytest、Mock/Fake、实机测试 | 第一阶段已执行 |
| 文档 | Markdown、架构图、性能报告 | 初始文档已建立 |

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

### 4.3 Jetson 目标设备

| 项目 | 当前记录 | 验证状态 |
|---|---|---|
| 设备 | NVIDIA Jetson AGX Orin Developer Kit | 用户提供，待实机确认 |
| 内存 | 64 GB | 用户提供，待实机确认 |
| 系统 | JetPack R36.4.7 / Ubuntu ARM64 | 待实机确认 |
| TensorRT | 10.3.0 | 待实机确认 |
| 输入 | USB 麦克风 | 待实机确认 |
| 输出 | 扬声器 | 待实机确认 |

已提供 `deployment/jetson/health_check.sh`，用于检查 ARM64、L4T/JetPack、CUDA、TensorRT、Python、内存、磁盘、ALSA 和 USB 音频设备。目前只完成本地 Bash 语法检查，未在 Jetson 上运行。

---

## 5. 十五阶段进度总览

| 阶段 | 内容 | 当前状态 | 说明 |
|---|---|---|---|
| 1 | 项目初始化与环境检查 | **进行中，本地工作完成** | Windows/WSL 完成；Jetson 检查待执行 |
| 2 | Qwen3-1.7B 基础部署 | **已完成，WSL 实测通过** | 本地下载、BF16/FP16、Non-thinking、流式生成和多轮测试 |
| 3 | 中文语音助手数据集 | **已完成第一版** | 3207 条、独立测试集、去重统计、分层审读和来源许可证记录 |
| 4 | LoRA/QLoRA 微调 | **已完成，实机训练通过** | 2 epochs、720 steps、最佳验证 Loss 1.289399、最佳 Adapter 已保存 |
| 5 | 模型评估与权重合并 | **已完成，含人工质量限制** | test Loss 降低 53%、22 案例审读、Merged Model 已生成并运行 |
| 6 | GGUF 转换与 Q4_K_M 量化 | **已完成，WSL CPU 实测通过** | F16/Q4 文件、中文生成、llama-bench、PPL 和质量审读均已保存 |
| 7 | Whisper ASR | **文件识别与 CPU/CUDA 评估已完成** | 默认 Small；UM10 手动真实人声通过；sounddevice 直采待调整 |
| 8 | 中文 TTS | **Windows/WSL 文件合成与回读完成** | Melo 默认 CPU；混合术语失真和 Jetson 部署待处理 |
| 9 | 多轮对话管理 | **真实双轮链路已完成** | ASR → Qwen → TTS、打断、异常回滚和会话保存已验证 |
| 10 | FastAPI 后端 | **真实 HTTP 验证完成** | 文本/WAV 任务、后台队列、中断、会话和音频下载 |
| 11 | PyQt6 前端 | **真实 FastAPI 联调完成** | 文本/WAV、QThread、历史、中断、清空和播放控制；播放设备待验证 |
| 12 | Jetson 部署 | **离线包已完成，实机待验证** | 压缩包 1.83GB，低于预设的 3GB 传输上限，未分卷；实机安装待执行 |
| 13 | 性能优化与评估 | **进行中** | Qwen、GGUF 和 Whisper CPU/CUDA 指标已测；更多真实人声、TTS 混合术语/整链路和 Jetson 未测 |
| 14 | 自动化测试 | **进行中** | 当前 203 项测试及 59 个子测试覆盖环境、数据、训练、评估、GGUF、ASR、TTS、实时 VAD、连续会话、FastAPI 与 PyQt6 |
| 15 | 文档与 GitHub 交付 | **进行中** | 公开仓库、README、环境文档和本报告已建立，持续完善 |

当前最直接的下一阶段是第十三阶段性能优化与评估。先在 Jetson 安装离线包并验证文本/WAV 服务，再测量模型加载、ASR、Qwen、TTS 和整链路延迟，最后进行 Jetson 性能优化。

---

## 6. 第一阶段已完成的实施内容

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
- `deployment/jetson/build_llama_cpp.sh` 提供固定版本的 ARM64 CUDA 构建入口，仅完成语法检查，尚未在 Jetson 执行。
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
结果：207 passed, 59 subtests passed
```

WSL：

```text
命令：.venv-wsl/bin/python -m pytest -q
结果：207 passed, 59 subtests passed
```

这里共有 207 个不同测试用例及 59 个子测试，分别在 Windows 和 WSL 执行通过。测试覆盖环境、模型、数据、训练、评估、合并、GGUF、Whisper、TTS 资产、Fake 合成、重采样、CLI、JSON、VAD、连续会话、播放打断、异常回滚和离线打包；其中 37 个是数据质量回归子测试，3 个是录音时长边界子测试，3 个是 TTS 参数边界子测试。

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

- Windows 初始化脚本重复执行成功。
- WSL 初始化脚本重复执行成功。
- Windows/WSL 的 203 项测试及 59 个子测试均通过。
- 原始 Qwen3-1.7B 的 BF16 中文、AI、多轮、长文本基准通过。
- FP16 在 `HF_HUB_OFFLINE=1` 和 `TRANSFORMERS_OFFLINE=1` 下完成本地问答。
- F16/Q4 GGUF v3、文件大小和 SHA-256 已验证，Q4 相比 F16 大小减少 67.876343%。
- GGUF 三组中文生成、llama-bench 和 163 条独立测试回答 PPL 已实测；Q4 `tg64` 为 34.57 ± 0.67 t/s，PPL 增幅为 3.207333%。
- Whisper Tiny/Base/Small 的 Windows/WSL CPU 与 Windows CUDA 识别均已实测，Small 宏平均 CER 0.183824、CUDA 总 RTF 0.319710。
- `nvidia-smi --query-compute-apps` 在实际识别期间捕获到 CUDA whisper-cli；静音样本无文本。
- UM10 Windows 手动真实人声已由 Small + CUDA + VAD 识别成功，wall 1.448562 秒、RTF 0.144856；sounddevice 直采仍需调整。
- Melo 在 Windows/WSL 均生成非静音 44.1 kHz PCM16；三案例总 RTF 0.329321，混合术语回读 CER 0.750000 已保留。
- 真实双轮“机器学习/实际应用”ASR → Qwen → TTS 已通过，两个回答均生成 WAV；一次 ASR 偏题证据单独保存。
- `scripts/init_wsl.sh`、llama.cpp 准备/转换脚本和 Jetson 健康检查/CUDA 构建脚本的 `bash -n` 检查通过。
- `scripts/init_windows.ps1` 的 PowerShell 语法解析通过。
- 配置不存在时检查器返回码 2。
- Windows 缺少必需 CUDA 时返回码 1。
- `.venv-windows`、`.venv-wsl`、`.python`、`.tools`、`.cache`、模型、音频和日志忽略规则已验证。
- GitHub 公开仓库的 `main` 已与本地 `origin/main` 同步。
- GitHub Actions CI #1 至 #24 均显示 `completed successfully`，工作流包含 Ubuntu 和 Windows 的 Python 3.11 测试；第六至十二阶段里程碑均通过，离线包提交 `7bf3231` 和 pytest 修复 `2580336` 均通过。

### 7.4 Mock 与待验证边界

- 单元测试中的 CUDA Fake 用于验证报告字段和运算分支，不代替真实 GPU 测试。
- 缺少 PyTorch、CPU-only PyTorch 等分支使用 Mock/Fake 验证。
- 真实 GPU FP16 测试已单独执行通过。
- 真实 Qwen BF16 和 FP16 生成已执行，Tokenizer 使用实际 Qwen3 Chat Template。
- 4-bit NF4 回退、API、WebSocket 和模型卸载测试尚未实际执行；QLoRA、GGUF、Whisper 和 Melo 文件合成已真实执行。
- GGUF 实测来自 WSL x86_64 CPU，llama.cpp/whisper.cpp Jetson 脚本都需要 ARM64 实机验证。
- 三组 GGUF 中文提示仅用于基础质量对照，不能证明量化前后全面质量等价。
- Whisper 对比样本为本机系统语音和数字静音；UM10 手动真实人声已验证，更多说话人、噪声、sounddevice 直采与连续端点控制仍待验证。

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
├── tests\                   203 项测试与 59 个子测试
├── training\                QLoRA、评估、合并与训练配置
├── voice\                   Whisper ASR、Melo TTS、VAD 与音频
├── backend\                 后续 FastAPI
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
| Q4_K_M 量化 | **WSL CPU 实测通过** | 体积减少 67.876343%，中文、性能与 PPL 对比已保存 |
| Jetson 成功加载模型 | 未开始 | 无实机模型部署 |
| Whisper 中文识别 | **文件与 Windows CUDA 实测通过** | Small 默认、CER/RTF 和逐例原文已保存；UM10 手动真实人声通过 |
| 中文 TTS 生成语音 | **Windows/WSL 实测通过** | Melo 生成非静音 44.1 kHz PCM16；混合术语回读失真已公开 |
| USB 麦克风采集 | **UM10 手动录音通过** | Windows 手动 WAV 已识别；sounddevice 直采和 Jetson 设备仍待验证 |
| 扬声器播放 | 未开始 | 待硬件测试 |
| 多轮连续对话 | **真实双轮语音链路通过** | “机器学习/实际应用”正确承接并生成两轮 WAV；另保留 ASR 偏题证据 |
| FastAPI 正常运行 | **真实 Uvicorn 验证通过** | 文本/WAV 任务、会话和音频下载均通过；公网与多用户部署待实现 |
| PyQt6 正常运行 | **真实 FastAPI 联调通过** | 双轮窗口、历史和播放按钮已验证；实际播放设备和 Jetson UI 待验证 |
| 断网语音问答 | 未开始 | 完整链路未形成 |
| 实际性能评估 | **进行中** | Qwen、GGUF 和 Whisper CPU/CUDA 指标已测；更多真实人声、TTS 混合术语/整链路和 Jetson 未测 |
| 完整 GitHub 文档 | 进行中 | 公开仓库和初始文档已建立，随里程碑持续更新 |
| Windows/WSL 开发基础环境 | **本地范围通过** | 初始化、测试和 CUDA 实测证据齐全 |
| Jetson 基础环境检查 | 待完成 | 已通过本地终端开始操作；健康检查和安装仍需完整输出 |

---

## 11. 主要技术风险与控制措施

### 11.1 RTX 4060 8 GB 显存

Qwen3-1.7B BF16/FP16 已在 8 GB RTX 4060 上实际运行。当前默认上下文 2048、生成上限 256，并限制 GPU `max_memory` 为总显存的 85%。BF16 生成阶段峰值约 3.27 GiB；该指标不包括独立加载峰值。长回答达到 Token 上限会截断，后续需要针对语音回答控制长度。4-bit 回退保持有界，未实际验证前不声明可用。

### 11.2 Python 与训练依赖兼容性

WSL 系统 Python 3.14 不作为训练基线，项目已隔离 Python 3.11。`requirements/training.txt` 中的 bitsandbytes、PEFT、TRL 等已安装并完成真实 QLoRA 训练与评估；GGUF 转换所需的 sentencepiece 已单独加入 `requirements/gguf.txt`。后续语音依赖继续分文件管理，不改变已验证的训练环境。

### 11.3 Jetson ARM64 与 JetPack 兼容性

Jetson 需要单独核验 L4T、CUDA、TensorRT、编译器、Python 和音频系统。llama.cpp、whisper.cpp 和 TTS 需要在 ARM64 上重新构建或选择兼容包，不能复制 WSL 环境。

### 11.4 上下文与微调职责

多轮上下文能力主要由 Conversation Manager 和模型上下文窗口实现。LoRA 用于调整回答风格和任务行为，不能将推理时历史管理错误归因于微调。

### 11.5 数据和模型资产

后续数据集需要独立测试集、格式验证和去重，技术内容必须可核查。模型、数据集、TTS 声音和第三方代码引入时必须记录来源与许可证，密钥和个人信息不得进入 Git。

### 11.6 量化收益与质量边界

Q4_K_M 显著降低模型大小并提高本次 WSL CPU 吞吐量，但 PPL 上升 3.207333%，且三组提示不足以证明全面质量等价。后续部署应同时保留 F16 对照、识别任务相关质量评估和 Jetson 实测，不只按文件大小或 Token/s 选型。

---

## 12. 后续开发计划

### 12.1 第十二阶段：Jetson 部署

下一开发迭代按以下顺序执行：

1. 连接 Jetson，运行 `deployment/jetson/health_check.sh`，核验 ARM64、JetPack、CUDA、TensorRT、Python、磁盘和音频设备。
2. 在 Jetson 独立构建 llama.cpp/whisper.cpp 和所需依赖，验证 Q4_K_M、Whisper 与 Melo 模型，不复用 x86_64 二进制。
3. 部署 FastAPI 服务，验证文本/WAV 请求、离线识别、生成、合成和音频播放。
4. 测量模型加载、ASR、Qwen、TTS 和整链路延迟，保留真实日志和失败边界。
5. 验证断网运行、异常恢复和音频设备切换，不以 Windows/WSL 结果替代 Jetson 验收。
6. 更新文档、运行 Windows/WSL 全量测试并核验 GitHub Actions。

第十一阶段真实 FastAPI 和 PyQt 联调已经保存，后续不重复下载模型或重跑基准；Jetson 结果必须来自 ARM64 实机。

### 12.2 后续阶段顺序

| 顺序 | 工作 | 主要交付 |
|---|---|---|
| 3 | 数据集 | 3000～6000 条目标样本、清洗去重、独立测试集、统计报告 |
| 4 | QLoRA | YAML 配置、Assistant Loss Masking、Checkpoint、最佳 Adapter、训练报告 |
| 5 | 评估与合并 | 前后对比、图表、`models/merged/` 完整模型 |
| 6 | GGUF | F16、Q4_K_M、量化前后输出和大小/性能对比 |
| 7～8 | 语音链路 | USB 采集、VAD、Whisper、中文 TTS、播放与打断 |
| 9～11 | 应用系统 | Conversation Manager、FastAPI/WebSocket、PyQt6 |
| 12 | Jetson | 独立 ARM64 部署、离线问答和异常恢复 |
| 13～14 | 性能与测试 | 全链路实测、模型组合对比、Mock 与实机测试矩阵 |
| 15 | 最终交付 | 15 类技术文档、截图、性能报告、来源与许可证、GitHub 提交 |

不在原始 Qwen 模型测试通过前提前微调，不以 TensorRT-LLM 安装作为第一版 Jetson 部署的前置条件。

---

## 13. 当前结论

EdgeVoice-AI 已具备可复现的 Windows/WSL 开发基础、真实运行的 Qwen3-1.7B、完整 GGUF 量化证据和本地 Whisper ASR。项目已完成 QLoRA 训练评估、完整权重合并、F16/Q4_K_M 对比，以及 whisper.cpp Tiny/Base/Small 的 Windows/WSL CPU 和 Windows CUDA 评估；Small 已按 CER 选型。

项目已具备本地文本 LLM、GGUF、Whisper ASR、Melo TTS、真实双轮语音链路、FastAPI 和 PyQt6 桌面客户端。Jetson 部署未实现；UM10 手动真实人声已验证，sounddevice 直采仍需调整，TTS 混合术语回读失真明显，ASR 偏题证据已公开，实际扬声器播放待验证。下一阶段进入 Jetson 部署，独立核验 ARM64 服务、音频设备和离线链路。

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

### Jetson 实机检查

```bash
cd ~/EdgeVoice-AI
bash deployment/jetson/health_check.sh
```

Jetson 命令目前仅作为后续实机操作说明，本报告不声称其已在设备上执行。
