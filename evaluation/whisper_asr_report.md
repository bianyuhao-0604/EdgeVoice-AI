# Whisper ASR 评估报告

## 范围与数据

- whisper.cpp b5907 / 1.9.6，Silero VAD v6.2.0，多语言 Tiny/Base/Small。
- 三条 Microsoft Huihui Desktop zh-CN 系统语音和一条 2 秒静音，全部为 16 kHz 单声道 PCM16。
- 文本归一化后进行字符级 Levenshtein CER；繁简差异计为错误，不人工修正识别原文。
- 原始音频和进程日志留在被 Git 忽略的 `logs/asr/`，结构化结果公开在 `evaluation/whisper_asr_*_results.json`。

## CPU 汇总

| 模型 | 宏平均 CER（Windows/WSL） | Windows CPU 总 RTF | WSL CPU 总 RTF |
|---|---:|---:|---:|
| Tiny | 0.475490 | 0.138532 | 0.607544 |
| Base | 0.387255 | 0.251087 | 1.003169 |
| Small | **0.183824** | **0.776214** | 2.633399 |

Small 在本组样本上准确率最高，因此保留为默认模型。Windows CPU 总 RTF 小于 1，但 WSL Small 总 RTF 为 2.633399，不能据此保证所有平台实时识别。

## Small 原文审读

| 参考 | 识别 | CER | 结论 |
|---|---|---:|---|
| 你好，请介绍一下YOLO目标检测算法。 | 你好,请介绍一下ULO目标检测算法。 | 0.117647 | YOLO 丢失 Y。 |
| 请用Python解释什么是LoRA。 | 请用Python解释什么是Laura | 0.117647 | LoRA 误为 Laura。 |
| 清空当前对话。 | 清空當前對話 | 0.500000 | 當/對/話三处繁简差异。 |
| 空参考静音 | 空文本 | 0.000000 | 未出现静音幻觉。 |

Tiny/Base 的完整逐例原文也在 JSON 中，未用 Small 的结果替代或润色。三个模型在同一音频上的 CER 于 Windows 和 WSL 完全一致，差异主要体现在运行时间。

## Windows CUDA 对比

| 模型 | 宏平均 CER | CUDA 总 RTF | Windows CPU 总 RTF |
|---|---:|---:|---:|
| Tiny | 0.475490 | 0.177813 | 0.138532 |
| Base | 0.387255 | 0.188336 | 0.251087 |
| Small | **0.183824** | **0.319710** | 0.776214 |

CUDA 完整结果见 `evaluation/whisper_asr_results.json`。Small CUDA 总 wall 为 3.996371 秒，低于 Windows CPU 的 9.702669 秒；识别文本和 CER 不变。Tiny/Base 在本次逐进程启动场景中未因 CUDA 降低总 RTF，不能只按后端名称推断性能。

`nvidia-smi --query-compute-apps` 在实际识别期间捕获到 CUDA 目录中的 `whisper-cli.exe`；显存字段因当前权限显示 `[N/A]`，未记录估算值。

## 硬件限制

早期 Realtek 默认输入的两次 sounddevice 录音没有有效语音，第二次最大采样绝对值仅为 6；UM10 接入后，sounddevice 直采仍存在低电平和 VAD 空文本问题，需继续调整。

补充的 UM10 Windows 手动录音为 10 秒、16 kHz 单声道 PCM16，最大采样绝对值 27694、RMS 2806.792697。Small + CUDA + VAD 实际输出“你好,这是一段麦克风测试请用Pattern解释什么是LOWROW清空当前对话”，wall 1.448562 秒、RTF 0.144856。证据见 `evaluation/whisper_um10_result.json`。这验证 UM10 手动录音到 ASR 的链路，但不替代 sounddevice 直采修复，也不代表不同说话人和噪声场景已经覆盖。

Jetson 仅有固定版本 ARM64 CUDA 构建脚本和语法检查，尚无实机 ASR 结果。
