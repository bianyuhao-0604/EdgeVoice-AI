# Changelog

本项目采用 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/) 格式，并在形成版本发布后使用语义化版本号。

## [Unreleased]

### Added

- 建立 EdgeVoice-AI 项目目录、MIT 许可证和 Git 资产忽略规则。
- 增加 Windows/WSL 独立环境初始化脚本。
- 增加 Python、Git、磁盘、PyTorch、CUDA 和 FP16 运算环境检查。
- 增加 Jetson ARM64、JetPack、TensorRT 和音频设备只读检查脚本。
- 增加分层依赖清单和初始环境配置。
- 增加第一阶段配置与环境测试。
- 增加环境文档、项目开发报告和 GitHub 持续集成。
- 建立公开 GitHub 仓库、`main` 分支和里程碑持续同步流程。
- 增加 Qwen3-1.7B 镜像下载、目录校验和本地加载。
- 增加 BF16/FP16、Non-thinking、流式生成和有界 4-bit 回退计划。
- 增加多轮历史、Token 预算裁剪、会话清空、保存和恢复。
- 增加原始 Qwen 中文、多轮、长文本基准及原始输出报告。
- 增加 Qwen 推理文档和第三方资产许可证说明。
- 增加 210 条人工策划核心样本和 3207 条第一版中文数据集。
- 增加 BELLE 流式下载、严格过滤、精确/近似去重和分层隔离划分。
- 增加数据统计、独立验证、分层抽样审读和 37 个质量回归子测试。
- 增加 BELLE GPL-3.0 许可证文本及研究用途说明。
- 增加 Qwen3 Assistant-only Loss Masking、动态 Padding 和训练配置校验。
- 增加 QLoRA/LoRA 训练入口、TensorBoard、Loss JSONL 和 Early Stopping。
- 增加 Checkpoint、断点恢复参数、最佳 Adapter 导出和有界 OOM 回退。
- 增加 smoke/完整训练结构化结果、逐点指标和训练报告。
- 增加原始/QLoRA 独立测试集 Loss、22 案例生成对比和人工审读。
- 增加训练 Loss 曲线、模型对比图和 Matplotlib 绘图脚本。
- 增加 CPU BF16 Adapter 合并、完整模型校验和 Merged Model 生成验证。
- 固定 llama.cpp b13642，增加官方 CPU 包校验、GGUF F16 转换和 Q4_K_M 量化脚本。
- 增加 GGUF v3/SHA-256 校验、中文生成、llama-bench 和独立测试集困惑度对比。
- 增加 Jetson ARM64 CUDA llama.cpp 构建入口和 5 个纯 Python GGUF 工具测试。
- 增加量化文档、逐条中文质量审读及体积、速度、PPL 综合结果。
- 固定 whisper.cpp b5907，增加 Windows/WSL Range 下载、哈希校验和 Jetson CUDA 构建入口。
- 增加多语言 Tiny/Base/Small 与 Silero VAD 资产缓存、PCM16 WAV、麦克风和中文 ASR CLI。
- 增加 whisper-cli JSON/后端环境封装、中文 CER、RTF、逐例原文和 Windows/WSL CPU/CUDA 基准。
- 增加 Whisper ASR 文档、第三方许可说明以及麦克风直采与真实人声证据边界。
- 固定 Melo TTS 模型归档，增加 Range 下载、SHA-256、安全解压和模型目录校验。
- 增加 sherpa-onnx 中英文合成、44.1 kHz PCM16 WAV、TTS CLI 和性能基准。
- 增加 16 kHz 重采样回读、Whisper CER、中文/混合术语/数字案例和质量限制。
- 增加 VoiceAssistant 状态编排、ASR → Qwen → TTS 多轮 CLI 和整轮性能结果。
- 增加生成中断的待回答轮次回滚、空识别/生成/TTS 异常处理和会话保存恢复。
- 增加 FastAPI 健康检查、文本/WAV 后台任务、状态查询、中断、会话和安全音频下载。
- 增加单线程 TaskManager、上传格式/大小限制、API 依赖和真实 Uvicorn HTTP 验证。
- 增加 PyQt6 主窗口、API 客户端、QThread、文本/WAV、会话历史、中断和播放控制。
- 增加离屏 UI 测试、真实 FastAPI 联调、应用字体和最终界面截图。
- 增加 GGUF Qwen 后端、环境选择、对话历史、进程中断和输出解析。
- 增加 Jetson 离线安装/运行脚本、ARM64 Python/wheels、安装说明和 2.5GB 分卷支持。
- 增加实时 Silero VAD 自动断句、片段回调和有界连续会话队列。
- 增加实时 ASR → Qwen → TTS CLI、WAV 播放、语音开始打断、会话保存和 JSON 报告。
- 增加关闭超时、关闭期间提交、GGUF 中断异常、播放启动竞态和会话回滚回归测试。
- 离线打包纳入 ONNX VAD 模型，并检查必要运行时源码已提交且与 HEAD 一致。
- 增加 TaskManager 排队任务独立取消、关闭时 queued/running 终态管理和执行器关闭回归。
- 增加 Whisper 生产路径可中断 `Popen` 轮询、terminate/wait/kill 回收和各调用入口中断事件传播。
- 增加 `CachedTTS` 运行时复用、冷初始化/生成/WAV 写入分段计时，以及 Jetson 默认 8 线程配置。
- 增加 GGUF llama.cpp 性能日志 token/速率解析；无法采集的 load time、TTFT 和显存保持 `null`。
- 增加 Jetson GGUF 单次真实任务指标和 TTS 2/4/8 线程各 10 轮结构化结果。
- 增加面试展示页，集中提供项目介绍、双语简历条目、技术问答、诚实限制和待实际录制的演示脚本。
- README 顶部增加实机成果、核心指标、最短 Jetson PulseAudio 路径和证据入口，并同步最终文档口径。

### Fixed

- 修复排队任务取消误影响运行任务、关闭竞态和关闭期间提交问题。
- 修复外部 Whisper 中断未传播及子进程不能及时回收的问题。
- 修复多轮 TTS 重复初始化，避免把模型冷启动混入热生成指标。
- 修复 GGUF 日志字段变化导致的零值/虚假指标，缺失数据不再以 0 冒充实测。
- 清理 README、阶段文档、开发报告和交接文档中已被 Jetson 实机结果推翻的旧状态，并明确历史阶段记录。

### Verified

- Windows Python 3.11.6 环境初始化和重复执行。
- WSL Python 3.11.12、PyTorch 2.7.1+cu126 和 NumPy 2.4.6。
- RTX 4060 Laptop GPU、compute capability 8.9 和实际 FP16 CUDA 运算。
- Windows/WSL 各 67 项环境、下载、模型加载、对话、数据工具、训练、评估、合并和 GGUF 工具测试，另含 37 个质量回归子测试。
- GitHub Actions CI #1 至 #24 的 Ubuntu/Windows Python 3.11 测试；第六至十二阶段里程碑均通过，离线包提交 `7bf3231` 和 pytest 修复 `2580336` 均通过。
- Qwen BF16 五条真实基准：预热后平均约 30.54 Token/s，最大生成阶段 CUDA 已分配显存约 3.27 GiB。
- Qwen FP16 在 Hugging Face/Transformers 离线模式下完成中文问答。
- 第一版 3207 条数据通过独立验证：train 2880、validation 164、test 163，重复内容和 group 泄漏均为 0。
- 两步 QLoRA smoke 和完整 2 epochs、720 steps 训练通过，最佳验证 Loss 1.289399。
- 最佳 checkpoint-650 的 Adapter 已导出，SHA-256 匹配，峰值 CUDA 已分配显存约 3.88 GiB。
- 独立 test Loss 从 3.757516 降至 1.765869，22 案例和人工质量限制已公开。
- 完整 BF16 Merged Model 已保存并重新加载生成中文，无 LoRA 权重键。
- F16/Q4_K_M GGUF v3 文件已生成并校验，Q4 大小减少 67.876343%。
- WSL CPU 8 threads 的 Q4 `tg64` 为 34.57 ± 0.67 t/s；三组中文生成约 32.7–34.2 Token/s。
- 163 条独立测试回答上 Q4 PPL 增幅为 3.207333%；中文指令遵循失败与技术表述简化已公开。
- Windows/WSL 各 152 项测试及 43 个子测试通过，覆盖 Whisper、Melo、多轮会话、FastAPI、PyQt6、打断、上传、重采样和 CER。
- Small 宏平均 CER 为 0.183824；Windows CUDA/CPU 总 RTF 分别为 0.319710 和 0.776214，WSL CPU 为 2.633399。
- Windows CUDA whisper-cli 真实识别及 `nvidia-smi --query-compute-apps` 进程证据已验证；静音无文本。
- UM10 Windows 手动真实人声识别成功，wall 1.448562 秒、RTF 0.144856；Python/LoRA 术语错误已保留，sounddevice 直采仍需调整。
- Windows/WSL Melo 中文合成通过，输出非静音 44.1 kHz 单声道 PCM16；三案例总 RTF 0.329321。
- Whisper 回读已执行：基础中文 CER 0.071429、数字 0.153846、混合术语 0.750000，术语失真已公开。
- 真实双轮“机器学习/实际应用”语音问答通过，两轮均生成 WAV；一次 ASR 偏题结果单独保留。
- 真实 FastAPI 文本/WAV 任务、会话和音频下载通过；CI 不需要模型或音频设备。
- 真实 PyQt 文本/WAV 联调通过，最终窗口显示两轮中文回答，播放按钮已启用，截图已保存。
- Jetson 离线压缩包为 1,832,326,190 字节（约 1.83GB），低于预设的 3GB 传输上限，未生成分卷，SHA-256 与关键内容校验通过。
- 安装包根路径回归测试先复现失败再修复；必要源码未提交或不同于 HEAD 时打包会明确拒绝。
- 实时相关测试及 Windows/WSL 全量测试持续通过；最新双环境全量结果均为 **238 passed, 64 subtests passed**。
- 真实 Silero ONNX 在 Windows/WSL 初始化和音频块处理通过；模拟 VAD 到连续会话、播放、打断、关闭和错误报告的端到端测试通过。
- `f308498` 已推送，GitHub Actions run `52730482471` 成功；独立代码复审 Spec/Quality 均通过。
- 最终离线包为 1,833,870,970 字节，SHA-256 为 `39eb0b3e33088fae52d6fb1a6f3c84d88981c7e9c6489dba98ab4118686565ac`；归档哈希和必需实时源码、ONNX 模型、Whisper 环境、蓝牙 `pulse` 输出及正常关闭修复均已核验。
- Jetson 离线安装、ARM64 CUDA 构建、FastAPI 文本/WAV、HDMI 播放与打断均获得实机成功结果，详见 `evaluation/jetson_report.md`。
- UM10 PulseAudio 真实人声、完整实时问答、蓝牙耳机听音、断网冷启动文本/WAV 和断网实时问答均通过；保留术语误识别与短噪声误切分证据。
- TaskManager 排队任务独立取消、关闭终态、Whisper 子进程中断回收和 CachedTTS 单次初始化均有回归测试；最新 Windows/WSL 各 238 项测试及 64 个子测试通过。
- Jetson TTS 2/4/8 线程各 10 轮实测：8 线程后 9 个热轮平均生成约 1.3985 秒、RTF 0.3162，2 线程约 4.9791 秒、RTF 1.1256，RSS 约 500 MiB。
- Jetson GGUF 单次任务真实解析为 71 prompt tokens、14 generated tokens、60.64 Token/s、生成 2.182957 秒；load time 和 TTFT 未采集并保持 `null`。
- README 实机成果、核心指标、最短运行路径、面试展示和证据链接已完成文档自审；录屏脚本明确要求后续真实录制，未声明视频已存在。

### Pending

- API 公网认证、多用户会话隔离和生产部署。
- TTS 混合术语质量改进。
- 更多真实人声/噪声评估和连续语音端点控制。
- OOM 后自动切换到 4-bit/短序列的恢复分支尚未由真实 OOM 触发验证。
