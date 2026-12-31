# 08 GGUF 转换与 Q4_K_M 量化

## 1. 版本与兼容性

本阶段固定使用官方 llama.cpp nightly `b13642`：

- Commit：`b580dc116e822c85138c7dfcfc396ec60645cb23`
- 源码：https://github.com/ggml-org/llama.cpp
- `conversion/qwen.py` 显式注册 `Qwen3ForCausalLM` 和 `Qwen3Model`。
- 官方 Ubuntu x64 CPU 包：24,813,951 字节。
- 官方包 SHA-256：`2facaca94bc20f10f734bfdc1d27b031cb1f9b1f7d07b996392d109edcd4e36a`。

Windows/WSL 系统没有 cmake/gcc，因此本阶段采用官方预编译 CPU 包，没有使用 sudo 安装系统编译器。缺少的 `libgomp1` 通过 `apt-get download` 和 `dpkg-deb -x` 解压到 `.tools/sysroot/`，没有安装到系统。

官方 GitHub 资产下载不稳定，实际下载使用代理和 HTTP Range 分段，但最终文件通过官方 SHA-256 验证，内容不因下载渠道改变。

## 2. 转换输入

输入是第五阶段实际验证过的完整 BF16 Hugging Face Merged Model：`models/merged/`。训练使用的 4-bit NF4 权重没有被当作 GGUF 使用。

转换依赖为 `requirements/gguf.txt`，其中包含 `sentencepiece`。首次转换在写词表时因缺少 sentencepiece 失败，安装后重跑成功。

## 3. 文件结果

| 文件 | 类型 | GGUF 版本 | 大小 |
|---|---|---:|---:|
| `edgevoice-qwen3-1.7b-f16.gguf` | F16 | 3 | 3,447,349,088 字节 |
| `edgevoice-qwen3-1.7b-q4_k_m.gguf` | Q4_K_M | 3 | 1,107,414,592 字节 |

Q4_K_M 相比 F16 大小降低 **67.876343%**。

SHA-256：

```text
F16: c3a184b50415a46e5f2927a71ce2528e03d13d898a165c843899a58161f9ba12
Q4:  affb37c43bfb9bddaaddd25d3b92b5a1b99d1e5c3de8ced466c944962ea99efe
```

转换和量化日志确认：架构 qwen3、28 层、310 个张量、2048 embedding、40960 原始上下文、完整 Tokenizer 和 Chat Template。

## 4. 复现命令

准备固定版本：

```bash
bash deployment/scripts/prepare_llama_cpp.sh
```

安装转换依赖：

```bash
.tools/bin/uv pip install --python .venv-wsl/bin/python -r requirements/gguf.txt
```

转换与量化：

```bash
bash deployment/scripts/convert_gguf.sh
```

中文、性能和困惑度：

```bash
.venv-wsl/bin/python scripts/benchmark_gguf.py
```

模型输出位于 `models/gguf/`，被 Git 忽略。完整结构化结果位于 `evaluation/gguf_quantization_results.json`，状态为 `passed`。本文数据来自已保存结果，本次结果审读和文档收尾没有重新执行基准。

## 5. 中文生成方式与结果审读

`llama-cli` 使用模型内嵌 Jinja 模板，并设置：

```text
--single-turn --reasoning off --temp 0.7 --top-p 0.8 --top-k 20 --min-p 0
```

CPU 测试统一使用 8 threads、context 2048、GPU layers 0，随机种子为 42。首条 Q4 中文问答曾单独测得 Generation 约 23.7 Token/s；下表是最终统一基准结果。

| 提示 | 模型 | Generation Token/s | 输出与审读 |
|---|---|---:|---|
| 请用两句话说明什么是过拟合。 | F16 | 15.6 | “过拟合是指模型在训练数据上表现很好，但无法泛化到新数据。”定义基本正确，但只有一句话，未遵守数量要求。 |
| 请用两句话说明什么是过拟合。 | Q4_K_M | 32.7 | 与 F16 完全相同；同样未输出两句话。 |
| 用一句话说明RGB和BGR的区别。 | F16 | 15.7 | 正确说明 RGB 为红绿蓝、BGR 为蓝绿红，符合一句话要求。 |
| 用一句话说明RGB和BGR的区别。 | Q4_K_M | 34.2 | 含义与 F16 一致，仅“颜色通道顺序的不同”与“两种颜色通道顺序”措辞不同。 |
| 请简要介绍YOLO目标检测算法。 | F16 | 15.6 | 正确提及网格、类别和位置预测及单网络实时检测；“较小的模型大小”不是所有 YOLO 模型的普遍属性。 |
| 请简要介绍YOLO目标检测算法。 | Q4_K_M | 33.4 | 正确提及单阶段和同时预测位置/类别；“每个网格预测一个对象”过度简化，不能代表现代 YOLO 的多框预测能力。 |

三例表明两种精度均可生成相关、通顺的中文，过拟合和 RGB/BGR 回答高度一致，YOLO 描述存在措辞和简化程度差异。样本量只有三组提示，且共同暴露指令数量遵循问题，不能据此声称全面质量等价或量化没有质量损失。逐字输出和耗时以 JSON 为准。

## 6. llama-bench 性能

固定 llama.cpp b13642，WSL x86_64 CPU，8 threads，GPU layers 0：

| 模型 | pp64 t/s | tg64 t/s | Benchmark wall 秒 |
|---|---:|---:|---:|
| F16 | 100.63 ± 11.07 | 14.14 ± 2.84 | 61.114598 |
| Q4_K_M | 279.43 ± 9.82 | 34.57 ± 0.67 | 26.021037 |

Q4_K_M 的 `tg64` 吞吐量约为 F16 的 **2.44 倍**。该指标与三组实际生成的 32.7–34.2 Token/s 相互印证，但测试时长、方差和具体工作负载不同，不能混为同一指标。结果仅适用于本次 WSL CPU 环境，不是 Jetson 或 CUDA 性能。

## 7. 困惑度对比

困惑度输入由 163 条独立测试集回答组成，共 13,821 字符，两种精度使用相同文本和参数：

| 模型 | PPL | 不确定度 | Wall 秒 |
|---|---:|---:|---:|
| F16 | 14.2486 | ± 0.63919 | 118.550098 |
| Q4_K_M | 14.7056 | ± 0.65013 | 43.464180 |

Q4_K_M 的 PPL 绝对增加 **0.4570**，相对增加 **3.207333%**。PPL 衡量测试文本上的概率拟合，不等同于人工回答质量；它与中文审读共同说明，量化收益需要与概率指标损失及个别措辞变化一起评估。

## 8. 综合结论

- Q4_K_M 文件体积减少 **67.876343%**，显著降低本地部署资产大小。
- 在 WSL x86_64 CPU 历史对照中，`tg64` 从 14.14 提升至 34.57 t/s，三组中文生成从 15.6–15.7 提升至 32.7–34.2 Token/s。
- Q4_K_M PPL 上升 **3.207333%**；三例中文仍相关通顺，但存在共同指令遵循失败和个别技术表述简化。
- Q4_K_M 已作为 Jetson 最终部署后端完成 ARM64 CUDA 实机验收；F16/WSL 数据继续作为量化对照，不与 Jetson 单次任务混为同一基准。

## 9. Jetson ARM64 CUDA 实测

`deployment/jetson/build_llama_cpp.sh` 固定同一 b13642 commit，并要求 ARM64，使用：

```bash
cmake -DGGML_CUDA=ON
cmake --build
```

该脚本已在 Jetson 实机执行，llama.cpp ARM64 CUDA 原生构建和 Q4_K_M 完整离线问答均通过。单次文本任务的真实解析结果为：

| 指标 | 结果 |
|---|---:|
| Prompt tokens | 71 |
| Generated tokens | 14 |
| Generation | 2.182957 秒 |
| Generation throughput | **60.64 Token/s** |
| Load time | `null`（未采集） |
| TTFT | `null`（未采集） |

证据为 [Jetson GGUF 单次任务结果](../evaluation/jetson_gguf_metrics_result.json) 和 [Jetson 主验收报告](../evaluation/jetson_report.md)。60.64 Token/s 只描述这次 14-token 生成，不能替代多样本延迟分布；未采集字段保持 `null`，不用 0 或估算值补齐。

## 10. 当前边界

- F16 和 Q4_K_M 文件已真实生成并通过 GGUF v3 校验，哈希和大小已保存。
- WSL 性能/PPL 与 Jetson 单次生成是不同环境和样本量的结果，分别报告。
- Q4_K_M 是 GGUF 部署量化，QLoRA NF4 是训练加载方式，两者流程和用途不同。
- 中文质量审读仅覆盖三组固定提示，Jetson 指标也只来自一次任务，不能替代更大规模的指令遵循、事实准确性和延迟评估。
- Jetson 构建、模型加载和完整离线语音链路已通过；后续工作集中在识别、断句、混合术语质量和更充分性能采样。
- 最新 Windows/WSL 全量测试均为 **238 passed, 64 subtests passed**。
