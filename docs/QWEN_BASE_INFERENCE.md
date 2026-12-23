# Qwen3-1.7B 基础推理

## 模型与许可证

- 模型：`Qwen/Qwen3-1.7B`
- 官方地址：https://huggingface.co/Qwen/Qwen3-1.7B
- 本地目录：`models/qwen/Qwen3-1.7B/`
- 权重格式：两个 safetensors 分片，索引声明总权重 4,063,479,808 字节。
- 许可证：Apache-2.0，见模型仓库和 `docs/THIRD_PARTY_NOTICES.md`。

模型文件被 Git 忽略，不会上传到 GitHub。

## 依赖

第二阶段在 WSL 隔离环境中实际安装：

| 组件 | 版本 |
|---|---|
| Python | 3.11.12 |
| PyTorch | 2.7.1+cu126 |
| Transformers | 4.57.6 |
| Accelerate | 1.16.0 |
| Hugging Face Hub | 0.36.2 |
| Safetensors | 0.8.0 |

安装命令：

```bash
.tools/bin/uv pip install --python .venv-wsl/bin/python -r requirements/inference.txt
```

## 下载

官方源：

```bash
.venv-wsl/bin/python scripts/download_qwen.py
```

国内镜像：

```bash
export HF_HUB_DISABLE_XET=1
.venv-wsl/bin/python scripts/download_qwen.py --endpoint https://hf-mirror.com
```

当前环境实测官方 Hugging Face 连接超时，镜像配置文件请求返回 HTTP 200，权重通过镜像下载完成。下载器支持自定义模型 ID、输出目录、缓存和 endpoint，完成后检查配置、Tokenizer 和 safetensors 权重是否齐全。

## 命令行对话

```bash
.venv-wsl/bin/python inference/chat.py \
  --model-path models/qwen/Qwen3-1.7B \
  --dtype auto \
  --max-context-length 2048 \
  --max-new-tokens 256 \
  --temperature 0.7 \
  --top-p 0.8
```

单条测试：

```bash
.venv-wsl/bin/python inference/chat.py --prompt "用三句话介绍什么是人工智能。"
```

交互命令：`/clear` 清空历史、`/save` 保存会话、`/exit` 退出。历史也可以通过 `ConversationManager.load(path)` 恢复。

## 实现模块

| 文件 | 职责 |
|---|---|
| `scripts/download_qwen.py` | Hugging Face/镜像下载与目录校验 |
| `inference/qwen_model.py` | 设备、精度、模型加载、有限量化回退 |
| `inference/conversation.py` | System Prompt、多轮历史、Token 预算、保存恢复 |
| `inference/streaming.py` | 流式输出、线程错误传播、中断和性能统计 |
| `inference/chat.py` | 命令行多轮对话 |
| `scripts/benchmark_qwen.py` | 中文、AI、多轮和长文本实测 |

## Non-thinking 模式

所有生成提示均显式调用：

```python
tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True,
    enable_thinking=False,
)
```

Qwen3 模板会在输入提示中放置空的 Think 块以约束输出；这不等于模型正在生成思考过程。最终回答使用 `skip_special_tokens=True` 解码。Non-thinking 采样参数采用模型卡建议的 Temperature 0.7、TopP 0.8，并保留模型 Generation Config 的 TopK 20。

## 资源保护

- GPU 自动识别，支持 `auto`、`bf16`、`fp16`、`fp32`。
- CUDA 自动精度优先选择受支持的 BF16，否则 FP16；CPU 自动使用 FP32。
- 默认上下文限制为 2048，生成上限默认 256，均可用 CLI 调整。
- GPU `max_memory` 默认为总显存的 85%，CPU offload 上限为 12 GiB。
- 首次加载失败后，仅在 bitsandbytes 可用时尝试一次 NF4 4-bit 加载。
- 当前未安装 bitsandbytes，因此本阶段不会声称 4-bit 回退已经实际运行。
- 所有失败都有有限次数和错误信息，不进行无限重试。

## 性能指标

- `load_time_seconds`：从本地加载 Tokenizer 和模型到可生成状态的时间。
- `time_to_first_token_seconds`：开始生成到首个流式文本块到达的时间。
- `generation_seconds`：完整生成墙钟时间。
- `tokens_per_second`：生成 Token 数除以完整生成时间。
- `peak_gpu_memory_bytes`：每次生成前重置峰值统计后的 CUDA 已分配显存峰值。

运行基准：

```bash
.venv-wsl/bin/python scripts/benchmark_qwen.py --dtype auto
```

原始输出和逐条指标保存在 `evaluation/qwen_base_benchmark.json`，人工质量检查见 `evaluation/qwen_base_report.md`。

BF16 实测结果：冷加载 169.912295 秒；五条用例共生成 838 Token；排除首次 CUDA 预热后平均约 30.54 Token/s，范围 28.126759–33.165710 Token/s；预热后首 Token 延迟 0.030911–0.184974 秒；生成阶段最大 CUDA 已分配显存约 3.27 GiB。部分长回答达到测试 Token 上限后截断，详见评估报告。

FP16 最终在 Hugging Face 与 Transformers 离线模式下复测通过：冷加载 204.408012 秒，生成 32 Token，14.905024 Token/s，峰值 CUDA 已分配显存约 3.23 GiB。该短用例包含首次生成预热，不与 BF16 长用例作严格速度对比。
