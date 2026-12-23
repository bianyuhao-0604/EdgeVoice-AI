# 05 Qwen3-1.7B LoRA/QLoRA 微调

## 训练目标

在原始 Qwen3-1.7B 上训练项目第一版中文语音助手数据，使回答更适合中文语音交互。原始模型基准保存在 `evaluation/qwen_base_benchmark.json`，后续评估必须使用相同或明确可比的问题。

## 环境与依赖

实际安装版本：

| 组件 | 版本 |
|---|---|
| PyTorch | 2.7.1+cu126 |
| Transformers | 4.57.6 |
| PEFT | 0.22.0 |
| TRL | 1.20.0 |
| Datasets | 5.0.1 |
| bitsandbytes | 0.51.0 |
| TensorBoard | 2.22.0 |

安装：

```bash
.tools/bin/uv pip install --python .venv-wsl/bin/python -r requirements/training.txt
```

## 配置

主配置为 `training/train_config.yaml`：

- 4-bit NF4，启用 double quantization。
- BF16 计算。
- LoRA rank 16、alpha 32、dropout 0.05。
- target modules：q/k/v/o/gate/up/down projection。
- 学习率 1e-4，2 epochs。
- micro batch 1，gradient accumulation 8。
- 最大序列 1024。
- `paged_adamw_8bit`。
- 梯度检查点，use_reentrant=False。
- 每 50 step 验证和保存，保留 3 个 Checkpoint。
- 根据 eval_loss 恢复最佳模型，Early Stopping patience 3。
- OOM 时最多执行一次 512 Token 配置重试。

## Assistant-only Loss Masking

每条数据以 system 开始，包含完整 user/assistant 历史，最后一条为 assistant。编码分两部分：

```text
Prompt = ChatTemplate(messages[:-1], add_generation_prompt=True,
                      enable_thinking=False)
Answer = final_assistant_content + eos + newline

input_ids = Prompt IDs + Answer IDs
labels    = [-100] * len(Prompt IDs) + Answer IDs
```

历史 assistant 内容保留在 Prompt 中，但不计算 Loss。当前样本只监督最后回答，避免 Qwen3 模板清理历史 Think 内容造成 assistant span 错位。动态 Padding 的 input 使用 pad_token_id，label 和 padding 位置使用 -100。

真实检查结果：

- train 2880 条，validation 164 条。
- 训练样本无截断，最长 665 Token，平均 116.55 Token。
- 验证样本无截断，最长 303 Token，平均 108.34 Token。
- 前 20 条编码与 Qwen3 完整 Chat Template 逐 Token 一致。
- `datasets/test.jsonl` 未被训练编码流程加载。

## 运行

两步 smoke test：

```bash
.venv-wsl/bin/python training/train_qlora.py --smoke
```

完整训练：

```bash
.venv-wsl/bin/python training/train_qlora.py --config training/train_config.yaml
```

恢复：

```bash
.venv-wsl/bin/python training/train_qlora.py \
  --resume-from-checkpoint models/qlora/checkpoints/checkpoint-XXX
```

LoRA 非量化入口：

```bash
.venv-wsl/bin/python training/train_lora.py
```

LoRA 入口已提供，但第四阶段优先实际验证 QLoRA。

## 输出

- Checkpoint：`models/qlora/checkpoints/`，被 Git 忽略。
- 最佳 Adapter：`models/qlora/best_adapter/`，被 Git 忽略。
- TensorBoard：`logs/training/qlora/`，被 Git 忽略。
- Loss JSONL：`logs/training/qlora-losses.jsonl`，被 Git 忽略。
- 结构化结果：`evaluation/qlora_training_results.json`。
- Smoke 结果：`evaluation/qlora_smoke_results.json`。

查看 TensorBoard：

```bash
.venv-wsl/bin/tensorboard --logdir logs/training/qlora
```

## Smoke 实测结果

两步真实 QLoRA 训练已通过：

- global_step=2，train_loss=4.100841522216797。
- 两步训练运行时间 8.6268 秒，不包含模型加载和初始化。
- 可训练 LoRA 参数 17,432,576，占报告参数总量约 1.687%。
- Adapter 文件 69,782,384 字节。
- 峰值 CUDA 已分配显存 3,164,426,240 字节，约 2.95 GiB。
- 峰值进程 RAM 4,494,938,112 字节，约 4.19 GiB。
- 首次失败来自自定义回调接口，修正为标准 `TrainerCallback` 后通过；该问题没有产生虚假训练 step。

结构化证据见 `evaluation/qlora_smoke_results.json`。完整训练结果将在训练结束后写入本文件和独立训练报告。

## 完整训练实测结果

- 2 epochs，720 global steps，完整训练状态 passed。
- 训练运行时间 2484.0345 秒，总墙钟时间 2900.487684 秒。
- 平均 train_loss=1.454850752486123。
- 最佳 validation eval_loss=1.289399266242981，对应 checkpoint-650。
- 峰值 CUDA 已分配显存约 3.88 GiB，峰值进程 RAM 约 4.19 GiB。
- 最佳 Adapter 69,782,384 字节，与 checkpoint-650 的 Adapter SHA-256 完全一致。
- 保存 144 个训练指标点和 15 个验证指标点，TensorBoard event 文件已生成。
- 未发生 OOM，未使用 512 Token 回退；Early Stopping 未触发。
- 完整分析见 `evaluation/qlora_training_report.md`，逐点指标见 `evaluation/qlora_metrics.json`。

## 文件

- `training/train_config.yaml`
- `training/train_config.py`
- `training/dataset_loader.py`
- `training/callbacks.py`
- `training/train_qlora.py`
- `training/train_lora.py`

训练成功以真实 step、优化器更新、验证指标、Checkpoint 和 Adapter 文件为证据。仅完成依赖安装或模型初始化不算训练完成。
