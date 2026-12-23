# 第三方资产与许可证

## Qwen3-1.7B

- 来源：https://huggingface.co/Qwen/Qwen3-1.7B
- 用途：原始中文多轮对话和后续 LoRA/QLoRA 微调基座。
- 本地权重：`models/qwen/Qwen3-1.7B/`，被 Git 忽略。
- 模型卡声明许可证：Apache-2.0。
- 许可证链接：https://huggingface.co/Qwen/Qwen3-1.7B/blob/main/LICENSE
- 模型卡与技术信息：https://hf-mirror.com/Qwen/Qwen3-1.7B/raw/main/README.md

Qwen 权重、模型卡和原始许可证不因本项目 MIT 许可证而改变其原始许可条款。

## 当前主要开源依赖

| 组件 | 用途 | 许可证 |
|---|---|---|
| PyTorch | GPU 张量和模型推理 | BSD-3-Clause |
| Transformers | Qwen3 模型与 Tokenizer | Apache-2.0 |
| Accelerate | 设备映射和资源加载 | Apache-2.0 |
| Hugging Face Hub | 模型下载 | Apache-2.0 |
| Safetensors | 权重读取 | Apache-2.0 |
| NumPy | 数值计算 | BSD-3-Clause |
| PyYAML | 配置读取 | MIT |
| psutil | 系统监控 | BSD-3-Clause |
| pytest | 自动化测试 | MIT |
| uv | Python 与包管理 | Apache-2.0 / MIT |

完整版权文本以各组件安装包中的许可证文件为准。

## BELLE train_1M_CN

- 来源：https://huggingface.co/datasets/BelleGroup/train_1M_CN
- 用途：第三阶段通用日常、写作、指令和文本变换样本来源。
- 模型卡许可证：GPL-3.0。
- 使用限制：仅限研究目的，不得用于商业用途。
- 原始数据不提交 Git；筛选后的派生样本保留来源、许可证和自动过滤状态。
- 技术问答不直接从该来源抽取，多轮 BELLE 数据未采用。

项目 MIT 许可证不覆盖 BELLE 派生数据的 GPL-3.0 和研究用途要求。

## llama.cpp

- 来源：https://github.com/ggml-org/llama.cpp
- 用途：第六阶段 HF → GGUF 转换、Q4_K_M 量化、CPU 推理和性能/困惑度基准。
- 固定版本：b13642，commit `b580dc116e822c85138c7dfcfc396ec60645cb23`。
- 许可证：MIT，见上游 `LICENSE`。
- 官方 Ubuntu x64 CPU 包及项目本地 libgomp 运行文件均位于被 Git 忽略的 `.tools/`。

llama.cpp 上游代码、预编译二进制和动态库保留其原始许可与版权声明，不因本项目 MIT 许可证而改变。

后续引入 Whisper、TTS、其他数据集和其他模型时，将在实际引入前补充来源、版本和许可证核验结果。
