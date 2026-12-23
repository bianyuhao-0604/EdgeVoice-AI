# 07 模型评估与对比报告

## 1. 评估设计

评估对象为原始 Qwen3-1.7B 和第四阶段最佳 QLoRA Adapter。两者使用相同的 4-bit NF4 基础权重、BF16 计算、Non-thinking 模板、Temperature 0.7、TopP 0.8 和最大 192 新 Token。

评估分为：

1. 完整 validation 164 条和独立 test 163 条的 Token 加权 Loss。
2. 测试集 22 个分层案例的生成对比，其中包含全部 curated 测试样本和每类 3 个外部样本。
3. 回答长度、Token/s 和字符 bigram F1。
4. 对 22 个案例逐条人工语义审读。

测试集没有参与训练。原始模型与 Adapter 的 Loss 在相同量化条件下计算，避免把 BF16 原始模型与 4-bit 微调模型直接混比。

## 2. 独立数据集 Loss

| 指标 | 原始模型 | QLoRA | 变化 |
|---|---:|---:|---:|
| Validation Loss | 3.49419470 | 1.48451501 | 降低 57.51% |
| Test Loss | 3.75751609 | 1.76586944 | 降低 53.00% |
| Test 监督 Token | 8512 | 8512 | 相同 |
| Test 评估样本 | 163 | 163 | 相同 |

QLoRA 在与目标数据分布一致的回答上明显降低了语言建模 Loss。这是训练有效的重要证据，但不等价于所有事实都正确。

训练报告的 validation `eval_loss=1.289399` 来自 Transformers Trainer 的批次指标聚合；本报告的 1.48451501 使用每个样本监督 Token 数进行全局加权。两者聚合口径不同，因此不直接比较数值高低；原始与 QLoRA 在本报告内部使用完全相同的加权算法，对比有效。

## 3. 生成指标

| 指标 | 原始模型 | QLoRA |
|---|---:|---:|
| 平均回答字符 | 186.73 | 65.05 |
| 总生成 Token | 2275 | 805 |
| 平均 Token/s | 30.7373 | 15.6129 |

QLoRA 平均回答长度降低 **65.16%**，更符合简洁语音交互目标。平均 Token/s 较低不能直接解释为模型计算慢一半：QLoRA 回答更短，首 Token 和固定生成开销占比更高，且本报告对每条短回答的 tokens/s 做算术平均。后续应在相同长 Token 预算下测量稳态速度。

![模型对比](../evaluation/model_comparison.png)

## 4. 人工质量结论

明显改善：

- 多个翻译任务更准确识别目标语言。
- 多轮《海底两万里》案例保持书籍上下文并避免剧透。
- RGB/BGR 等部分概念回答更简洁。
- 安全拒绝和文字输入模式回答保持合理。

仍有问题：

- PyTorch 的 view、reshape、pin_memory 等回答存在错误。
- 购物清单没有正确保留数量，并自行假设价格。
- 部分回答过于简短，遗漏问题重点。
- 原始模型和 QLoRA 都在 `unc-010` 中错误保证不会产生幻觉。
- 原始模型自身也存在作者归因、WSL/Wine 等明显错误。

因此，不能声称微调模型在所有质量维度上优于原始模型。测试 Loss 和简洁性改善已确认，事实准确性、指令数量约束和不确定性仍需后续数据与训练迭代。

逐条审读见 `evaluation/model_comparison_review.md`，完整回答见 `evaluation/model_comparison_cases.md`。

## 5. 训练曲线

![QLoRA Loss 曲线](../evaluation/qlora_loss_curve.png)

完整训练共 720 step，最佳验证 Checkpoint 为 650。训练日志的 144 个训练点和 15 个验证点保存在 `evaluation/qlora_metrics.json`。

## 6. 证据文件

- `evaluation/model_comparison.json`
- `evaluation/model_comparison.png`
- `evaluation/model_comparison_cases.md`
- `evaluation/model_comparison_review.md`
- `evaluation/qlora_metrics.json`
- `evaluation/qlora_loss_curve.png`
- `training/evaluate.py`
- `scripts/plot_training_evaluation.py`

复现：

```bash
.venv-wsl/bin/python training/evaluate.py
.venv-wsl/bin/python scripts/plot_training_evaluation.py
```

## 7. 完整权重合并与验证

最佳 Adapter 已通过 CPU BF16 `merge_and_unload` 合并到原始模型，完整模型保存于 `models/merged/`，合并耗时 97.789295 秒。

- 模型文件：`model.safetensors`，3,441,185,608 字节。
- 目录总大小：3,457,069,414 字节，包含 Tokenizer 和配置。
- 权重条目 310 个，没有 LoRA 键。
- `tie_word_embeddings=true`，输出层与嵌入共享权重，因此没有重复保存原双分片中的 lm_head；单文件体积较小不代表缺少权重。
- 从 `models/merged/` 重新加载成功，BF16 加载耗时 42.584891 秒。
- 实际生成 20 Token，耗时 2.008809 秒，峰值 CUDA 已分配显存 3,457,699,840 字节，约 3.22 GiB。
- 对“两句话说明过拟合”仍只输出一句，因此合并/加载/生成路径通过，指令遵循质量限制不变。

证据见 `evaluation/merged_model_report.json` 和 `evaluation/merged_model_generation.json`。Merged Model 权重被 Git 忽略，下一阶段可将其转换为 GGUF。
