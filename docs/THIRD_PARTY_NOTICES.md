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

## Whisper、whisper.cpp 与 Silero VAD

- OpenAI Whisper 来源：https://github.com/openai/whisper ，代码和模型许可证为 MIT。
- GGML 模型来源：https://huggingface.co/ggerganov/whisper.cpp ，使用多语言 Tiny/Base/Small，文件保留原模型许可。
- whisper.cpp 来源：https://github.com/ggml-org/whisper.cpp ，固定 b5907、commit `5eaee0cc9024eb9e9a99469199920c8b7f5cb9ec`，许可证为 MIT。
- Silero VAD 来源：https://github.com/snakers4/silero-vad ，GGML 文件来自 https://huggingface.co/ggml-org/whisper-vad ，版本 v6.2.0，许可证为 MIT。
- 模型、VAD、上游源码和二进制位于被 Git 忽略的 `models/whisper/` 与 `.tools/`，其原始许可不随本项目 MIT 许可证改变。

## 音频依赖与测试音频

- Python sounddevice 来源：https://python-sounddevice.readthedocs.io/ ，许可证为 MIT；其 PortAudio 组件保留原许可。
- NumPy 用于 PCM16 数据转换，许可证为 BSD-3-Clause。
- 当前基准中文 WAV 由 Windows 自带的 Microsoft Huihui Desktop（zh-CN）生成，仅作为本地 ASR 测试输入，不进入 Git，也不作为本项目 TTS 模型或许可证成果。

## Melo TTS 与 sherpa-onnx

- MeloTTS 来源：https://github.com/myshell-ai/MeloTTS ，版权归 MyShell.ai，模型包内许可证为 MIT。
- 当前模型：`vits-melo-tts-zh_en`，中英文单女声，官方转换包来自 https://github.com/k2-fsa/sherpa-onnx/releases/tag/tts-models 。
- 官方归档 SHA-256：`826530766943389dad1512371db97997f51676922039268178105d79b5db8217`。
- sherpa-onnx 来源：https://github.com/k2-fsa/sherpa-onnx ，许可证为 Apache-2.0。
- soundfile 来源：https://github.com/bastibe/python-soundfile ，许可证为 BSD-3-Clause；其 libsndfile 组件使用 LGPL 许可。
- 模型、生成 WAV 和运行日志不进入 Git，原始模型与组件许可证不随本项目 MIT 许可证改变。

## Web API 依赖

- FastAPI： https://github.com/fastapi/fastapi ，MIT。
- Uvicorn： https://github.com/encode/uvicorn ，BSD-3-Clause。
- Pydantic： https://github.com/pydantic/pydantic ，MIT。
- Starlette： https://github.com/encode/starlette ，BSD-3-Clause。
- HTTPX2： https://github.com/encode/httpx ，BSD-3-Clause。
- python-multipart： https://github.com/Kludex/python-multipart ，Apache-2.0。

这些依赖仅用于 API 服务与测试，不改变模型、音频或生成内容的原始许可。

## 桌面依赖

- PyQt6： https://riverbankcomputing.com/software/pyqt/ ，提供 GPLv3 与商业许可。
- Qt6： https://www.qt.io/ ，相关模块依据其 LGPL/GPL 许可使用，分发时需遵守对应条款。

使用 PyQt6 前应复核项目发布方式与许可证兼容性，模型和生成音频许可不因 GUI 依赖改变。

后续引入其他数据集和模型时，将在实际引入前补充来源、版本和许可证核验结果。

后续引入其他数据集和模型时，将在实际引入前补充来源、版本和许可证核验结果。
