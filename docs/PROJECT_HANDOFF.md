# EdgeVoice-AI 新会话项目交接

最后更新：2026-12-31（Jetson 安装、文本/WAV、播放与打断已通过，真实人声与断网验收待完成）

## 1. 新会话首先做什么

1. **当前最高优先级是完成 UM10 真实人声和断网整链路验收。** Jetson 离线安装、ARM64 CUDA 构建、FastAPI 文本/WAV、HDMI 播放与打断均已通过，证据见 `evaluation/jetson_report.md`。
2. 安装路径已修复，Jetson 解压副本和仓库均使用 `../../..`。Windows 可通过专用密钥非交互 SSH 连接 `edison@192.168.55.1`。
3. Whisper 路径和 GPU 已由 `deployment/jetson/env.sh` 配置；Jetson 播放使用 `AplayWavPlayer`，避免 PortAudio 跨线程停止阻塞。
4. 第六至十一阶段的模型下载、训练、量化、ASR/TTS 基准和后端/前端联调均已完成，不要重复执行；既有结果和限制见下文。
5. UM10 Windows 手动真实人声已由 Small + CUDA + VAD 成功识别，证据为 `evaluation/whisper_um10_result.json`；物理音频设备和 Jetson 整链路仍需验证。
6. 实时 VAD 已接入 `VoiceAssistant`，新增 `voice/realtime_chat.py`、有界会话队列、播放打断和异常报告。独立代码审查最终 Spec/Quality 均通过；Windows/WSL 全量各 `207 passed, 59 subtests passed`。真实 ONNX 初始化和音频处理通过，UM10 持续采集无丢块，但真实人声断句尚未获得。

## 2. 项目目标与长期规则

- 项目：EdgeVoice-AI。
- 根目录：`D:\Qwen-Voice-Assistant`，WSL 路径 `/mnt/d/Qwen-Voice-Assistant`。
- 最终目标：Jetson AGX Orin 64GB 上完全本地的中文语音助手，链路为 USB 麦克风 → VAD → Whisper → Qwen3-1.7B → 中文 TTS → 扬声器。
- 还需要 FastAPI、PyQt6、性能评估、Jetson 部署和完整文档。
- 这是面试作品集项目，必须保持公开仓库规范、真实测试证据和清晰进度。
- 用户要求：以后每完成一个阶段，都更新 README/报告/Changelog，运行测试，提交并推送 GitHub，核验 CI。
- 不得伪造模型、训练、硬件或 Jetson 成功。
- 不得修改或删除已有 YOLO26 项目。
- 大模型权重、Adapter、Checkpoint、GGUF、原始音频、原始数据、日志、密钥和虚拟环境不进入 Git。

## 3. GitHub 与提交状态

仓库：https://github.com/bianyuhao-0604/EdgeVoice-AI

默认分支：`main`。第六至十二阶段代码和里程碑提交均已同步。实时 VAD、连续会话、安装路径修复和回归测试已包含在 `f308498` 并推送到 `main`；后续离线包校验记录和实机结果继续更新。

最近提交：

```text
f308498 feat: add realtime voice conversation pipeline
59b4882 docs: generalize offline transfer instructions
1cafa6d docs: record offline package verification
2580336 test: exclude generated artifacts from pytest # CI #24 passed
2d3a338 docs: record offline bundle CI            # CI #23 passed
7bf3231 docs: record verified Jetson offline bundle # CI #22 passed
0cef004 feat: allow unsigned offline assets
01d8a65 feat: prepare Jetson offline deployment bundle
35bc033 feat: add GGUF backend for offline Jetson
5165dac ci: install Qt runtime on Ubuntu           # CI #20 passed
fb3ae94 feat: add verified PyQt6 frontend milestone # CI #19 failed, fixed by CI #20
0d2797c feat: add PyQt6 voice assistant frontend
25edef2 feat: add verified FastAPI backend milestone # CI #17 passed
1fd22a9 feat: add FastAPI voice assistant backend
2427653 feat: add verified multi-turn voice assistant # CI #15 passed
ac14e0b feat: add multi-turn voice assistant orchestration
61b7a15 feat: add verified Chinese TTS milestone     # CI #13 passed
454b821 feat: add Melo TTS CLI and benchmark
596720f feat: add local Melo speech synthesis
837e2f9 feat: add pinned Melo TTS asset preparation
b2c749f docs: plan Melo Chinese TTS implementation
60497b6 docs: design Melo Chinese TTS stage
d04d645 feat: add verified Whisper ASR milestone      # CI #10 passed
c44df0d feat: add local Whisper transcription pipeline
eab3431 feat: add pinned Whisper runtime preparation
9ee0cb1 feat: complete GGUF quantization milestone     # Actions 51279857521 passed
de6fa32 feat: evaluate QLoRA and merge full model       # CI #7 passed
e0e6b66 feat: complete QLoRA fine-tuning with best adapter # CI #6 passed
f34d443 feat: build validated Chinese voice assistant dataset # CI #5 passed
2d998fc feat: deploy and benchmark Qwen3-1.7B locally  # CI #4 passed
```

CI #1 至 #24 均成功；`f308498` 的 Actions run `52730482471`（run #27）也已成功。GitHub 推送使用 Git Credential Manager；GitHub CLI 未登录，公共 Actions 页面和只读 API 可用于查询。

第六阶段成果包含在 `9ee0cb1`，第七阶段包含在 `eab3431`、`c44df0d`、`d04d645`，第八阶段包含在 `61b7a15`，第九阶段包含在 `ac14e0b`、`2427653`，第十阶段包含在 `1fd22a9`、`25edef2`，第十一阶段包含在 `0d2797c`、`fb3ae94`、`5165dac`，离线包包含在 `35bc033`、`01d8a65`、`0cef004`、`7bf3231`。原始模型、GGUF、工具、WAV 和日志仍被 Git 忽略。

## 4. 实际开发环境

### Windows

- Windows 11，31.7 GiB RAM。
- 系统 Python 3.11.6。
- Git 2.54.0。
- 项目 Windows 虚拟环境：`.venv-windows/`。
- 全局 PyTorch 2.12.1+cpu，不要修改或用于 GPU 训练。

### WSL2

- Ubuntu 26.04.1 LTS，x86_64。
- 系统 Python 3.14.4，无 pip，不要替换。
- 项目 Python 3.11.12：`.venv-wsl/bin/python`。
- uv：`.tools/bin/uv`。
- GPU：RTX 4060 Laptop GPU 8 GB，compute capability 8.9。
- 驱动 566.24，驱动报告 CUDA 12.7。
- PyTorch 2.7.1+cu126，CUDA 12.6，实际 FP16/BF16 可用。
- Transformers 4.57.6、PEFT 0.22.0、TRL 1.20.0、Datasets 5.0.1、bitsandbytes 0.51.0、TensorBoard 2.22.0。
- SentencePiece 0.2.3，Matplotlib 已安装。

### Jetson

已通过 Windows 专用密钥非交互 SSH 操作 Jetson，用户为 `edison`，主机名为 `ubuntu`。离线包已安装到 `~/EdgeVoice-AI`，ARM64 依赖、llama.cpp 和 whisper.cpp CUDA 构建、FastAPI 文本/WAV 均已完成。

JetPack R36.4.7、TensorRT 10.3.0、UM10 采集和 HDMI 播放/打断已有实机证据。真实人声断句、主观听音和断网整链路仍待完成，详见 `evaluation/jetson_report.md`。

## 5. 已完成阶段与关键成果

### 第一阶段：环境与项目初始化

- 完整目录、MIT LICENSE、依赖分层、初始化/检查脚本。
- Windows/WSL 环境检查和真实 CUDA FP16 张量测试。
- GitHub Actions、贡献规范、Changelog、PR 模板。

### 第二阶段：原始 Qwen3-1.7B

模型：`Qwen/Qwen3-1.7B`，Apache-2.0。

本地路径：`models/qwen/Qwen3-1.7B/`。

实现：下载、镜像、本地加载、BF16/FP16、Non-thinking、流式输出、多轮上下文、会话保存恢复、性能统计。

实测：

- BF16 冷加载 169.912 秒。
- 五条用例 838 Token。
- 预热后平均 30.54 Token/s，范围 28.13–33.17。
- 预热后 TTFT 0.031–0.185 秒。
- 生成阶段最大 CUDA 已分配显存约 3.27 GiB。
- FP16 在 Hugging Face/Transformers 离线模式下生成通过。

证据：`evaluation/qwen_base_benchmark.json`、`evaluation/qwen_base_report.md`。

### 第三阶段：中文数据集

最终 3207 条：

- train 2880、validation 164、test 163。
- 210 条项目策划核心样本。
- 2997 条严格过滤的 BELLE 通用样本。
- 11 类覆盖，最终精确/近似重复和 group 泄漏均为 0。
- 37 个真实质量回归子测试，另有 3 个 post-audit blocked IDs。

BELLE 来源 GPL-3.0，仅限研究用途；外部样本仍为 `automatic_filtered`，不能声称全部人工事实核验。原始 458 MB 文件在 `datasets/raw/`，被 Git 忽略。

文档：`docs/04_DATASET_PREPARATION.md`、`evaluation/dataset_quality_report.md`。

### 第四阶段：QLoRA

- 4-bit NF4 + double quant，BF16 计算。
- LoRA rank 16、alpha 32、dropout 0.05。
- 只监督最后 assistant 回答和 eos，历史与 Padding 为 -100。
- 2 epochs、720 steps。
- 平均 train Loss 1.454851。
- 最佳 validation Loss 1.289399，对应 checkpoint-650。
- 可训练参数 17,432,576。
- 峰值 CUDA 已分配显存约 3.88 GiB。
- 最佳 Adapter 69.78 MB，SHA-256 与 checkpoint-650 完全一致。
- 已独立加载 Adapter 并生成中文。

本地路径：`models/qlora/best_adapter/`。

证据：`evaluation/qlora_training_results.json`、`evaluation/qlora_metrics.json`、`evaluation/qlora_training_report.md`。

### 第五阶段：评估与完整合并

相同 4-bit 条件下：

- Validation Loss：原始 3.494195，QLoRA 1.484515，降低 57.51%。
- 独立 Test Loss：原始 3.757516，QLoRA 1.765869，降低 53.00%。
- 22 案例平均回答长度：186.73 字降至 65.05 字，减少 65.16%。

重要质量限制：

- 微调更简洁，部分翻译/上下文回答更好。
- 仍有 PyTorch 技术错误、数量约束问题和过度自信。
- 原始和 QLoRA 都曾错误保证“不会幻觉”。
- 不要宣称微调全面优于原始模型。

完整 BF16 Merged Model：`models/merged/`。

- 单文件 model.safetensors 3,441,185,608 字节。
- 无 LoRA 键。
- `tie_word_embeddings=true`，不重复保存共享 lm_head，所以比原双分片小。
- 重新加载和中文生成通过，加载 42.58 秒。

文档与图表：`docs/07_MODEL_EVALUATION.md`、`evaluation/model_comparison*`、`evaluation/merged_model*`。

## 6. 第六阶段当前状态

### 已完成

固定 llama.cpp：

- Tag：b13642。
- Commit：b580dc116e822c85138c7dfcfc396ec60645cb23。
- 源码 `.tools/llama.cpp/` 显式支持 Qwen3ForCausalLM。
- 不修改上游源码；其内部 AGENTS.md 仅在上游改动时适用。

官方 Ubuntu x64 CPU 包已下载、SHA-256 校验并在 WSL 解压：

- 包大小 24,813,951 字节。
- 包 SHA-256 `2facaca94bc20f10f734bfdc1d27b031cb1f9b1f7d07b996392d109edcd4e36a`。
- 二进制目录：`.tools/llama-bin/llama-b13642/`。
- 本地 libgomp：`.tools/sysroot/usr/lib/x86_64-linux-gnu/`。
- 运行二进制时设置 LD_LIBRARY_PATH，见 `scripts/benchmark_gguf.py`。

F16/Q4 已真实生成并验证 GGUF v3：

| 文件 | 大小 | SHA-256 |
|---|---:|---|
| F16 | 3,447,349,088 字节 | c3a184b50415a46e5f2927a71ce2528e03d13d898a165c843899a58161f9ba12 |
| Q4_K_M | 1,107,414,592 字节 | affb37c43bfb9bddaaddd25d3b92b5a1b99d1e5c3de8ced466c944962ea99efe |

Q4 大小降低 67.876343%。

Q4 首条中文生成已实测约 23.7 Token/s，CPU 8 线程。

### 完整基准已完成

`evaluation/gguf_quantization_results.json` 当前为 `status: passed`，全部 F16/Q4 结果已保存。

中文生成（CPU 8 threads）：

- F16 Generation 约 15.6–15.7 Token/s。
- Q4 Generation 约 32.7–34.2 Token/s。
- 两种精度都生成了合理中文，过拟合和 RGB/BGR 回答基本一致。
- YOLO 描述略有措辞差异，需在新会话最终审读后写入报告。

llama-bench：

| 模型 | pp64 t/s | tg64 t/s |
|---|---:|---:|
| F16 | 100.63 ± 11.07 | 14.14 ± 2.84 |
| Q4_K_M | 279.43 ± 9.82 | 34.57 ± 0.67 |

困惑度（163 条独立测试回答，13,821 字符）：

- F16 PPL：14.2486 ± 0.63919。
- Q4 PPL：14.7056 ± 0.65013。
- Q4 PPL 增幅：3.207333%。

Q4 大小降低 67.876343%，同时 CPU tg64 从 14.14 提升至 34.57 t/s；PPL 增幅和生成质量差异必须同时记录，不能只报告速度。

### 第六阶段收尾状态

1. 已逐条审读 F16/Q4 输出：过拟合提示均未遵守“两句话”；RGB/BGR 正确；YOLO 基本正确但有简化表述。
2. 已更新 `docs/08_MODEL_QUANTIZATION.md`，同时记录体积、速度、PPL 和质量边界。
3. 已同步 README、项目开发报告、CHANGELOG、第三方说明和本交接文档。
4. Windows/WSL 最终测试均已通过：各 `67 passed, 37 subtests passed`；环境、CLI、脚本语法和 `git diff --check` 均通过，未重跑任何 GGUF 基准。
5. 功能提交 `9ee0cb1` 已推送，Actions `51279857521` 已成功；现在进入第七阶段 Whisper ASR。

## 7. 第七阶段 Whisper ASR 结果

- 固定 whisper.cpp b5907 / 1.9.6，Silero VAD v6.2.0，多语言 Tiny/Base/Small 资产均有 LFS SHA-256 校验。
- 实现 16 kHz 单声道 PCM16、固定时长 sounddevice 采集、中文 JSON 识别和 CER/RTF 基准。
- Small 宏平均 CER 0.183824，设为默认；Windows CUDA/CPU 总 RTF 为 0.319710/0.776214，WSL CPU 为 2.633399。
- Windows CUDA 包通过官方 SHA-256，`nvidia-smi --query-compute-apps` 已捕获真实 whisper-cli 进程。
- 结果：`evaluation/whisper_asr_results.json`、`whisper_asr_windows_cpu_results.json`、`whisper_asr_wsl_cpu_results.json` 和 `whisper_asr_report.md`。
- 文档：`docs/09_WHISPER_ASR.md`；模型、工具、WAV 和进程日志不进入 Git。
- 模型对比样本为本机 Microsoft Huihui 中文系统语音；UM10 Windows 手动真实人声已识别成功，RTF 0.144856，证据为 `evaluation/whisper_um10_result.json`。
- sounddevice 直采仍需调整；不得宣称 Jetson ASR 已通过。
- 下一阶段是第八阶段中文 TTS，同时需要修复直采和补充更多真实人声评估。

## 8. 第八阶段中文 TTS 结果

- 固定 `vits-melo-tts-zh_en` 归档 167,218,472 字节，SHA-256 `826530766943389dad1512371db97997f51676922039268178105d79b5db8217`。
- 实现 sherpa-onnx 离线合成、44.1 kHz 单声道 PCM16、`voice/speak.py` 和三案例基准。
- 总音频 12.493333 秒、wall 4.114318 秒、RTF 0.329321；Windows/WSL 真实 WAV 均通过。
- 回读 CER：基础中文 0.071429、数字 0.153846、混合术语 0.750000，术语失真不得隐藏。
- 结果：`evaluation/tts_results.json`、`evaluation/tts_report.md`；文档：`docs/10_CHINESE_TTS.md`。
- 模型、WAV 和日志不进入 Git；Jetson、扬声器、连续播放和主观听音未验证。
- 下一阶段是第九阶段多轮对话管理，连接 ASR → Qwen → TTS 并处理打断和会话状态。

## 9. 第九阶段多轮对话管理

- `VoiceAssistant` 统一 ASR、Conversation Manager、Merged Qwen 和 Melo TTS，记录状态、异常和整轮 wall。
- 空识别不写历史；生成中断/失败移除待回答轮次；TTS 失败保留文字回答；支持清空和保存恢复。
- 真实“机器学习/实际应用”双轮正确承接并生成两个 WAV，整轮 wall 为 18.021430 和 20.191846 秒。
- 结果：`evaluation/voice_assistant_results.json`、`evaluation/voice_assistant_report.md`；文档：`docs/11_CONVERSATION.md`。
- `evaluation/voice_assistant_asr_failure.json` 单独保留一次 ASR 偏题，不得用成功案例覆盖。
- 真实硬件打断、播放、更多真实人声和 Jetson 整链路未验证。
- 下一阶段是第十阶段 FastAPI 后端，复用 VoiceAssistant 提供任务化语音会话服务。

## 10. 第十阶段 FastAPI 后端

- `backend/app.py` 提供健康检查、文本/WAV 任务、轮询、中断、会话和安全音频下载。
- `backend/service.py` 以单线程 TaskManager 保护共享会话；`backend/factory.py` 首次任务加载 Qwen。
- 真实文本/WAV HTTP 请求均完成，第二轮承接机器学习；`/api/audio/turn-002.wav` 返回 200 和有效 RIFF。
- 结果：`evaluation/backend_results.json`、`evaluation/backend_report.md`；文档：`docs/12_FASTAPI.md`。
- 当前为 `127.0.0.1` 单会话开发服务，公网认证、多用户隔离和 Jetson 生产部署未验证。
- 下一阶段是第十一阶段 PyQt6 前端，通过 HTTP 使用现有服务，不重复加载模型。

## 11. 第十一阶段 PyQt6 前端

- `frontend/api_client.py` 提供文本/WAV、轮询、会话和音频 URL，禁用本地系统代理。
- `frontend/workers.py` 以 QThread 执行阻塞请求，避免 UI 阻塞。
- `frontend/main_window.py` 提供文本/WAV、历史、状态、中断、清空和播放按钮。
- `scripts/verify_frontend.py` 提供健康检查、启动重试、应用字体、真实联调和截图。
- 最终窗口显示两轮中文回答，状态 completed，播放按钮已启用，截图为 `evaluation/frontend.png`。
- 最终联调在 WSL Qt offscreen 后端完成，实际扬声器、物理显示环境和 Jetson UI 未验证。
- 下一阶段是第十二阶段 Jetson 部署，独立核验 ARM64 服务、音频设备和离线链路。

## 12. 第十二阶段 Jetson 离线部署与当前接续状态

### 已在 Jetson 确认的事实

- 开发机离线包：`/mnt/d/Qwen-Voice-Assistant/logs/jetson-offline/EdgeVoice-AI-offline.tar.gz`，文档记录大小 1,832,326,190 字节。
- 用户说明压缩包原在 Jetson 的 Downloads；另已复制到 `~/EdgeVoice-AI-offline.tar.gz`，`ls -lh` 显示约 1.8G。
- Jetson 上已执行 SHA-256 校验并返回 `EdgeVoice-AI-offline.tar.gz: OK`。哈希为 `3a99e1ced4d0c349fa0f7eaa6bd3e557753be5a5bf3ae187b7e77cbf2eb134a4`。
- 已解压至 `/home/edison/edgevoice-bundle`，并确认 `EdgeVoice-AI/deployment/jetson/install_offline.sh` 存在。
- 原 `.sha256` 文件包含开发机 `/mnt/d/...` 绝对路径，因此本次使用 `echo "<hash>  EdgeVoice-AI-offline.tar.gz" | sha256sum -c -` 在 Jetson 校验；不要直接依赖原文件中的绝对路径。

### 安装失败根因与路径推导

包解压后的相关结构应为：

```text
/home/edison/edgevoice-bundle/
├── EdgeVoice-AI/
│   └── deployment/jetson/install_offline.sh
├── models/
└── vendor/
```

安装脚本第 4 行需要得到 `/home/edison/edgevoice-bundle`，因为后续读取 `$BUNDLE_ROOT/EdgeVoice-AI`、`$BUNDLE_ROOT/models` 和 `$BUNDLE_ROOT/vendor`。从脚本所在目录 `EdgeVoice-AI/deployment/jetson` 到包根目录必须向上三级：

```bash
BUNDLE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
```

两次已观察到的失败：

1. 仓库和原包使用 `/..`，得到 `~/edgevoice-bundle/EdgeVoice-AI/deployment`，报错源路径为 `~/edgevoice-bundle/EdgeVoice-AI/deployment/EdgeVoice-AI/.`。
2. 本次会话曾误建议 `/../..`，它只回到 `~/edgevoice-bundle/EdgeVoice-AI`，随后报错源路径为 `~/edgevoice-bundle/EdgeVoice-AI/EdgeVoice-AI/.`。不要再使用这个值；正确值是 `/../../..`。

压缩包原始位于 Downloads 与这两次 `cp` 失败无关；安装脚本读取的是 `~/edgevoice-bundle` 中已解压的内容。两次均在开始复制文件时退出，尚未完成依赖安装或编译。

### 最后已知状态与立即接续命令

仓库 `deployment/jetson/install_offline.sh:4` 已修正为 `/../../..` 并通过双环境回归测试。Jetson 解压副本最后被改为 `/../..`；正确的 `/../../..` 修正命令已经提供给用户，但尚无执行结果反馈。下一位助手应先确认 Jetson 副本当前第 4 行，再执行：

```bash
cd ~/edgevoice-bundle

sed -i '4c\BUNDLE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"' \
  EdgeVoice-AI/deployment/jetson/install_offline.sh

sed -n '4p' EdgeVoice-AI/deployment/jetson/install_offline.sh
bash -n EdgeVoice-AI/deployment/jetson/install_offline.sh
ls -ld \
  ~/edgevoice-bundle/EdgeVoice-AI \
  ~/edgevoice-bundle/models \
  ~/edgevoice-bundle/vendor

bash EdgeVoice-AI/deployment/jetson/install_offline.sh
```

只有出现 `Offline installation complete: /home/edison/EdgeVoice-AI` 才能进入启动步骤：

```bash
cd ~/EdgeVoice-AI
source deployment/jetson/env.sh
bash deployment/jetson/run_offline.sh
```

服务终端保持运行，在另一个终端执行：

```bash
curl -sS http://127.0.0.1:8765/api/health
```

健康检查预期为 `{"status":"ok"}`，该结果已于 2026-12-31 在 Jetson 实际获得。上文保留安装失败时的历史排查路径；若后续安装再次失败，保留完整日志并从第一条新错误排查。

### 后续源码与交付任务

1. 仓库 `BUNDLE_ROOT` 修复和真实包布局回归测试已完成；后续在 Jetson 解压副本验证代码、模型和 `vendor` 源路径均指向包根目录。
2. 实机安装成功后，继续验证文本任务、WAV 任务、模型加载、ASR/Qwen/TTS、断网运行和物理音频设备，保存真实 Jetson 证据。
3. 源码修复后重新制作离线包并计算新 SHA-256。当前哈希只对应本次原始压缩包，重打包后不得沿用。
4. 按项目规则同步 README、开发报告、CHANGELOG 和本交接文档，运行测试、提交推送并核验 CI；实机未通过的项目继续明确标为未验证。

### 2026-12-30 新离线包

- 源码提交 `f308498` 已推送，Actions run `52730482471` 成功；独立代码复审最终 Spec/Quality 均通过。
- 新包仍为 `logs/jetson-offline/EdgeVoice-AI-offline.tar.gz`，大小 **1,833,864,230 字节**。
- 新包 SHA-256：`4a9451f7ca6a6fd9c592f4998da8ad35784a4bcf296a836701e4c32e211e500d`。
- 已实际读取归档确认 `voice/realtime_vad.py`、`voice/realtime_conversation.py`、`voice/realtime_chat.py`、`models/vad/silero_vad.onnx` 均存在，安装脚本包含 `/../../..`。
- 新哈希取代上文原包哈希，后续传输必须使用新哈希；Jetson 已解压的原包仍可按上文路径修复继续安装。

### 2026-12-31 Jetson 实机结果

- 离线安装和 llama.cpp/whisper.cpp ARM64 CUDA 构建已完成，FastAPI 健康检查通过。
- 文本和真实 WAV 任务均 completed，结果保存为 `evaluation/jetson_text_result.json` 与 `evaluation/jetson_audio_result.json`。
- `AplayWavPlayer` 的 HDMI 完整播放和 1 秒打断通过；UM10 初始音量 0% 已调至 50%，持续采集无丢块，但尚未获得真实人声 VAD 片段。
- 非特权 NetworkManager 断开 Wi-Fi 被授权策略拒绝，断网测试待用户桌面操作。
- 完整结果、性能指标和限制见 `evaluation/jetson_report.md`。

## 13. 常用命令

测试：

```bash
.venv-windows/Scripts/python.exe -m pytest -q
wsl.exe -d Ubuntu -- bash -lc 'cd /mnt/d/Qwen-Voice-Assistant && .venv-wsl/bin/python -m pytest -q'
```

当前测试规模：207 项 + 59 个子测试，包含实时 VAD、连续会话、播放打断、异常回滚和 Jetson 离线包路径/打包回归。Windows/WSL 最终完整测试均已通过；CI 不需要模型、音频设备或 CUDA。

GGUF 准备与转换：

```bash
bash deployment/scripts/prepare_llama_cpp.sh
bash deployment/scripts/convert_gguf.sh
.venv-wsl/bin/python scripts/benchmark_gguf.py
```

Jetson CUDA 构建脚本已在实机执行，llama.cpp 与 whisper.cpp 原生构建均通过：

```bash
bash deployment/jetson/build_llama_cpp.sh
```

## 14. 关键注意事项

- WSL 没有系统 cmake/gcc；第六阶段使用官方 CPU 预编译包和项目本地 libgomp，没有 sudo。
- Hugging Face 官方源不稳定，Qwen 使用 `https://hf-mirror.com`。
- GitHub release 下载慢，llama.cpp 资产使用代理和 Range 分段，但最终 SHA-256 与官方一致。
- `convert_hf_to_gguf.py` 需要 sentencepiece，已安装。
- Windows tar 不能正确创建 Linux 动态库符号链接，必须在 WSL 解压。
- llama.cpp 二进制在包根目录，不在 `bin/` 子目录。
- 训练 NF4 不等于 GGUF Q4_K_M。
- 大权重全部在 `models/`，被 Git 忽略。
- 新会话不要重复下载模型、重跑训练或重做已完成阶段。
