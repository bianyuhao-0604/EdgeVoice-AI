# Qwen3-1.7B 原始模型评估报告

## 1. 测试范围

本次评估针对未微调的 `Qwen/Qwen3-1.7B`，使用本地 safetensors 权重和 Non-thinking 模式。测试不包含 LoRA、GGUF、Jetson、Whisper 或 TTS。

- 原始输出：`evaluation/qwen_base_benchmark.json`
- 基准脚本：`scripts/benchmark_qwen.py`
- 模型上下文限制：2048 Token
- 采样参数：Temperature 0.7、TopP 0.8、模型默认 TopK 20
- GPU：NVIDIA GeForce RTX 4060 Laptop GPU 8 GB
- PyTorch：2.7.1+cu126
- Transformers：4.57.6

## 2. BF16 实际结果

模型以 BF16 在 CUDA 上成功加载，冷加载时间为 **169.912295 秒**。该时间包含从 Windows 挂载目录 `/mnt/d` 读取权重，不能直接当作 Jetson 或原生 Linux 文件系统的加载性能。

| 用例 | 生成 Token | 首 Token 延迟（秒） | 总生成时间（秒） | Token/s |
|---|---:|---:|---:|---:|
| 中文基础问答 | 48 | 2.175453 | 3.666669 | 13.090901 |
| AI 技术问题 | 192 | 0.030911 | 5.789112 | 33.165710 |
| 长文本生成 | 384 | 0.047804 | 12.062412 | 31.834428 |
| 多轮第 1 轮：YOLO 简介 | 160 | 0.184974 | 5.509287 | 29.041868 |
| 多轮第 2 轮：位置预测追问 | 54 | 0.126256 | 1.919880 | 28.126759 |

汇总：

- 五条用例共实际生成 838 Token。
- 首次用例包含 CUDA 预热，速度较低。
- 排除首次预热后，速度范围为 **28.126759–33.165710 Token/s**，算术平均约 **30.54 Token/s**。
- 预热后首 Token 延迟范围为 **0.030911–0.184974 秒**。
- 五次生成记录的最大 CUDA 已分配显存为 **3,509,264,384 字节，约 3.27 GiB**。
- 峰值统计针对生成阶段，不包含独立的模型加载峰值，也不等同于 `nvidia-smi` 的整进程显存。

## 3. FP16 离线复测

最终复测设置 `HF_HUB_OFFLINE=1` 和 `TRANSFORMERS_OFFLINE=1`，使用本地 FP16 权重完成中文问答，没有访问在线模型服务。

- 冷加载时间：**204.408012 秒**。
- Prompt：48 Token。
- 生成：32 Token。
- 首 Token 延迟：**1.196781 秒**。
- 总生成时间：**2.146927 秒**。
- 速度：**14.905024 Token/s**，该短用例包含首次生成预热，不能与 BF16 长用例直接作严格性能对比。
- 生成阶段峰值 CUDA 已分配显存：**3,466,684,416 字节，约 3.23 GiB**。
- 回答正确说明目标检测需要识别并定位图像或视频中的物体，符合两句话要求。
- 最终日志未出现旧版 `torch_dtype` 弃用警告。

复现命令：

```bash
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
.venv-wsl/bin/python inference/chat.py \
  --dtype fp16 \
  --max-new-tokens 64 \
  --prompt "请用两句话说明什么是目标检测。"
```

## 4. 回答质量检查

### 中文基础问答

模型按要求输出了三句中文，涵盖人工智能的定义、应用和基本技术特征。没有输出可见 Thinking 内容。

### AI 技术问题

模型正确定义过拟合，并给出正则化和交叉验证两种方法。回答达到 192 Token 上限后结束，交叉验证部分未完整收尾，因此长回答需要更合理的 Token 预算或简洁性约束。

### 长文本生成

模型按三个小节介绍卷积、特征提取和应用，结构符合指令，技术内容整体相关。回答达到 384 Token 上限后结束，末尾不完整。该结果证明长文本生成路径可运行，但不表示所有事实已经逐条人工审校。

### 多轮上下文

第一轮介绍 YOLO 后，第二轮使用“它”继续追问目标位置预测。第二轮提示包含完整第一轮问答，Prompt Token 从第一轮的 49 增至 237；模型回答继续围绕 YOLO 的边界框和检测头，没有误认为新主题，并按两句话作答。

该上下文能力来自 `ConversationManager` 在推理时保留历史，不来自微调。

## 5. 通过项与限制

已实际通过：

- 本地模型目录和权重加载。
- CUDA BF16 和 FP16 推理。
- 中文基础问答。
- AI 技术问题。
- 连续多轮上下文。
- 384 Token 长文本生成。
- 流式文本收集与性能统计。
- Non-thinking 输出。

当前限制：

- 原始模型尚未针对语音助手进行简洁性微调。
- 部分回答因达到测试 Token 上限而不完整。
- 4-bit NF4 回退只有单元测试，当前未安装 bitsandbytes，未实际运行。
- 本报告数据来自 RTX 4060，不是 Jetson AGX Orin 数据。
- 当前只验证文本 LLM，不代表完整语音问答或断网语音链路完成。

## 6. 复现

```bash
cd /mnt/d/Qwen-Voice-Assistant
.venv-wsl/bin/python scripts/benchmark_qwen.py --dtype auto
```

每次运行会覆盖 `evaluation/qwen_base_benchmark.json`。采样生成具有随机性，具体文本和速度可能随环境变化。
