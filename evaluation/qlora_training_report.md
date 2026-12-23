# QLoRA 训练结果报告

## 1. 训练状态

第四阶段完整 QLoRA 训练已实际完成，状态为 `passed`。训练过程没有触发 OOM 回退，使用原始 1024 Token 配置完成 2 epochs。

| 项目 | 实际结果 |
|---|---|
| 训练样本 | 2880 |
| 验证样本 | 164 |
| Epochs | 2.0 |
| Global Steps | 720 |
| 训练墙钟时间 | 2484.0345 秒，约 41 分 24 秒 |
| 包含初始化的总时间 | 2900.487684 秒，约 48 分 20 秒 |
| 平均 Train Loss | 1.454850752486123 |
| 最佳 Validation Loss | 1.289399266242981 |
| 最佳 Checkpoint | checkpoint-650 |
| 最终保存 Adapter | 69,782,384 字节 |
| 峰值 CUDA 已分配显存 | 4,160,851,456 字节，约 3.88 GiB |
| 峰值进程 RAM | 4,495,048,704 字节，约 4.19 GiB |
| 训练样本吞吐 | 2.319 samples/s |
| 优化器 Step 吞吐 | 0.29 steps/s |

## 2. 配置

- 基础模型：Qwen3-1.7B，本地 safetensors。
- 基础权重：4-bit NF4 + double quantization。
- 计算精度：BF16。
- LoRA rank 16、alpha 32、dropout 0.05。
- 目标模块：q/k/v/o/gate/up/down projection。
- 可训练参数：17,432,576，约 1.687%。
- Micro batch 1，gradient accumulation 8。
- Learning rate 1e-4，cosine scheduler。
- Optimizer：paged_adamw_8bit。
- 梯度检查点：开启，use_reentrant=False。
- 每 50 step 验证与保存，保留 3 个 Checkpoint。
- Early Stopping patience 3；本次完整跑完 2 epochs，没有提前停止。

## 3. Loss 证据

训练日志共保存 144 个训练指标点和 15 个验证指标点，已提取到 `evaluation/qlora_metrics.json`。

- step 5 的训练 Loss 为 3.5985。
- step 720 的最后一个训练日志 Loss 为 1.1403。
- checkpoint-650 的验证 Loss 为 1.289399266242981，是最佳值。
- checkpoint-700 的验证 Loss 为 1.2895113229751587，略高于最佳值。
- `trainer.train` 结束时恢复最佳 checkpoint-650，随后报告的最终评估 Loss 同样为 1.289399266242981。

`train_loss=1.454850752486123` 是整个训练过程的平均指标，不等于最后一个 batch 的 Loss。

## 4. 最佳 Adapter 验证

最佳目录：`models/qlora/best_adapter/`。

- `adapter_model.safetensors`：69,782,384 字节。
- `adapter_config.json` 已保存。
- Tokenizer 配置已保存。
- 最佳 Adapter 与 `checkpoint-650/adapter_model.safetensors` 的 SHA-256 均为：

```text
0c8dc3515125a7506fa51536700848d752cb7be33fd56fd9057a5b1b0497fd3d
```

这证明导出的最佳 Adapter 确实对应最佳验证 Checkpoint，而不是最后 step 的权重。

额外独立加载检查也已通过：使用 4-bit 基础模型加载最佳 Adapter 后，对“请用两句话说明什么是过拟合。”生成了“过拟合是模型在训练数据上表现很好，但在测试数据上表现差。”。生成 20 Token，耗时 3.469111 秒，峰值 CUDA 已分配显存 1,441,880,576 字节。该回答只有一句，未完全满足两句话要求，因此这里只声明 Adapter 加载和生成路径通过，不声明指令遵循质量已经验收。证据见 `evaluation/qlora_adapter_generation.json`。

## 5. 数据与标签

- 训练集 2880 条，无截断，最长 665 Token，平均 116.55。
- 验证集 164 条，无截断，最长 303 Token，平均 108.34。
- 前 20 条与 Qwen3 完整 Chat Template 逐 Token 一致。
- 只监督最后 assistant 回答及 eos，Prompt、历史回答和 Padding 均为 -100。
- `datasets/test.jsonl` 没有进入训练或验证编码。

## 6. 当前边界

- 本报告证明训练、验证、Checkpoint 和最佳 Adapter 保存真实完成。
- 断点恢复参数已经实现，但尚未执行一次从中间 Checkpoint 恢复的训练。
- 非量化 `train_lora.py` 入口已实现，未实际训练。
- 微调前后回答质量、测试集表现和生成速度对比属于下一阶段。
- 当前只有 Adapter，没有声称已经生成 Merged Model 或 GGUF。
- 本地 Adapter 和 Checkpoint 被 Git 忽略，结构化指标随仓库保存。

## 7. 证据文件

- `evaluation/qlora_training_results.json`
- `evaluation/qlora_smoke_results.json`
- `evaluation/qlora_metrics.json`
- `logs/training/qlora-losses.jsonl`（Git 忽略）
- `logs/training/qlora/` TensorBoard events（Git 忽略）
- `models/qlora/best_adapter/`（Git 忽略）
