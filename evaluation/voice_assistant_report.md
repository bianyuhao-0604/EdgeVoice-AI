# 多轮语音助手评估报告

## 验收结果

WSL 上使用 Merged BF16 Qwen、Whisper CPU Small、Silero VAD 和 Melo CPU，完成两个连续语音问题：

1. “请用一句话说明什么是机器学习。”→ 正确定义机器学习。
2. “它有哪些实际应用？”→ 回答图像识别、自然语言处理、推荐系统、金融预测和医疗诊断等应用。

第二轮与首轮主题一致，Conversation Manager 保存完整两轮历史，两个回答均生成非静音 44.1 kHz 单声道 PCM16。结构化结果见 `evaluation/voice_assistant_results.json`。

## 性能

Qwen 冷加载 197.251649 秒，单独记录。

| 轮次 | 整轮 wall | ASR wall | Qwen Token/s | TTS wall / RTF |
|---|---:|---:|---:|---:|
| 1 | 18.021430 秒 | 8.206223 秒 | 9.345979 | 2.027645 秒 / 0.324622 |
| 2 | 20.191846 秒 | 12.180818 秒 | 35.543901 | 2.313947 秒 / 0.337578 |

## 失败保留与限制

另一组“过拟合”测试将问题误识别为“什么事过你和”，导致回答偏题，证据保留在 `evaluation/voice_assistant_asr_failure.json`。编排成功不等于 ASR 语义必然正确。

真实硬件打断、播放、连续队列、更多真实人声、混合术语 TTS 和 Jetson 尚未验收；中断/异常行为由 15 项双环境单元测试及既有 Conversation 测试覆盖。
