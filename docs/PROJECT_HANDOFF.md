# EdgeVoice-AI 新会话项目交接

最后更新：2026-12-23（第六阶段结果审读与发布收尾中）

## 1. 新会话首先做什么

1. 阅读本文件、`docs/08_MODEL_QUANTIZATION.md` 和 `evaluation/gguf_quantization_results.json`。
2. 第六阶段 F16/Q4 中文生成、llama-bench 和困惑度基准已经全部完成，JSON 状态为 `status: passed`，无需再次启动 benchmark。
3. F16/Q4 输出审读及第六阶段文档、README、项目开发报告和 CHANGELOG 已更新。
4. 运行完整测试与提交前检查，提交并推送第六阶段，核验下一次 GitHub Actions。
5. 当前第六阶段文件和本交接文档尚未提交。最后已推送 GitHub 的提交是 `de6fa32`。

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

默认分支：`main`。本地与远端在第六阶段改动之前保持同步。

最近提交：

```text
de6fa32 feat: evaluate QLoRA and merge full model       # CI #7 passed
e0e6b66 feat: complete QLoRA fine-tuning with best adapter # CI #6 passed
f34d443 feat: build validated Chinese voice assistant dataset # CI #5 passed
2d998fc feat: deploy and benchmark Qwen3-1.7B locally  # CI #4 passed
```

CI #1 至 #7 均成功。GitHub 推送使用 Git Credential Manager；GitHub CLI 已安装但设备 OAuth 曾因 TLS 超时未成功，不要假设 `gh auth status` 已登录。

当前第六阶段未提交文件：

```text
.github/workflows/ci.yml
deployment/jetson/build_llama_cpp.sh
deployment/scripts/convert_gguf.sh
deployment/scripts/prepare_llama_cpp.sh
docs/08_MODEL_QUANTIZATION.md
evaluation/gguf_perplexity_text.txt
evaluation/gguf_quantization_results.json
requirements/gguf.txt
scripts/benchmark_gguf.py
scripts/gguf_utils.py
tests/test_gguf_utils.py
```

本交接文件也是第六阶段期间新增，后续可随第六阶段或单独 docs 提交。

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

尚未连接或执行实机检查。JetPack R36.4.7、TensorRT 10.3.0、USB 麦克风和扬声器均仍是用户提供的目标环境，不是已验证结果。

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
5. 随后提交、推送、核验下一次 GitHub Actions，再进入第七阶段 Whisper ASR。

## 7. 常用命令

测试：

```bash
.venv-windows/Scripts/python.exe -m pytest -q
wsl.exe -d Ubuntu -- bash -lc 'cd /mnt/d/Qwen-Voice-Assistant && .venv-wsl/bin/python -m pytest -q'
```

当前测试规模：67 项 + 37 个数据质量子测试。Windows/WSL 最终完整测试均已通过；新增加的 5 个 GGUF 测试为纯 Python 测试。

GGUF 准备与转换：

```bash
bash deployment/scripts/prepare_llama_cpp.sh
bash deployment/scripts/convert_gguf.sh
.venv-wsl/bin/python scripts/benchmark_gguf.py
```

Jetson CUDA 构建脚本已准备但未实机执行：

```bash
bash deployment/jetson/build_llama_cpp.sh
```

## 8. 关键注意事项

- WSL 没有系统 cmake/gcc；第六阶段使用官方 CPU 预编译包和项目本地 libgomp，没有 sudo。
- Hugging Face 官方源不稳定，Qwen 使用 `https://hf-mirror.com`。
- GitHub release 下载慢，llama.cpp 资产使用代理和 Range 分段，但最终 SHA-256 与官方一致。
- `convert_hf_to_gguf.py` 需要 sentencepiece，已安装。
- Windows tar 不能正确创建 Linux 动态库符号链接，必须在 WSL 解压。
- llama.cpp 二进制在包根目录，不在 `bin/` 子目录。
- 训练 NF4 不等于 GGUF Q4_K_M。
- 大权重全部在 `models/`，被 Git 忽略。
- 新会话不要重复下载模型、重跑训练或重做已完成阶段。
