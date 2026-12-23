# 11 多轮语音对话管理

## 1. 当前实现

第九阶段复用既有模块，形成以下本地链路：

```text
16 kHz WAV → Whisper Small + Silero VAD
           → ConversationManager
           → Merged Qwen3-1.7B BF16
           → Melo TTS
           → 44.1 kHz PCM16 WAV
```

- `inference/conversation.py`：新增 `discard_pending()`，移除被中断或生成失败的未回答轮次。
- `voice/assistant.py`：`VoiceAssistant` 管理 transcribing、generating、synthesizing、completed、interrupted、error 和 idle 状态。
- `voice/voice_chat.py`：一次加载 Qwen，顺序处理多个音频，保存会话和结构化结果。
- `VoiceTurnResult`：保存识别、回答、TTS、错误阶段和整轮 wall 秒数。

当前后端使用已验证的 `models/merged/` HF BF16 模型。GGUF 继续作为后续部署后端，本阶段没有重复实现推理引擎或重跑模型基准。

## 2. 会话规则与异常处理

- 空识别返回 `error/transcribing`，不修改对话历史，不进入 Qwen/TTS。
- `interrupt()` 设置中断事件；生成中断后移除待回答用户轮次，不执行 TTS，下一轮可以继续。
- 生成异常移除待回答轮次并返回 `error/generating`。
- TTS 异常返回 `error/synthesizing`，已完成文字问答仍保留在 Conversation Manager 中。
- `clear()` 清空历史和状态；活动轮次中禁止清空或保存，避免并发破坏。
- 每轮保存识别文本、Qwen 指标、TTS 指标和整轮 wall；Qwen 冷加载时间单独记录。

单元测试覆盖两轮历史、空识别、生成中断、生成异常、TTS 异常、清空和 JSON 序列化。中断测试使用 Fake 生成器，不宣称真实硬件打断已经验证。

## 3. 运行方式

```bash
.venv-wsl/bin/python voice/voice_chat.py \
  --audio logs/asr/dialogue-ml-01.wav \
  --audio logs/asr/dialogue-ml-02.wav \
  --whisper-cpu \
  --max-new-tokens 96 \
  --session logs/assistant/ml-session.json \
  --report evaluation/voice_assistant_results.json
```

可选 `--resume` 恢复会话；`--model-path` 默认 `models/merged/`，`--whisper-cpu` 用于避免 ASR 与 Qwen 同时占用 GPU。输出 WAV、会话和 whisper 日志位于被 Git 忽略的 `logs/assistant/`。

## 4. 真实双轮结果

WSL、RTX 4060、Merged BF16 Qwen、Whisper CPU Small、Melo CPU。Qwen 冷加载为 197.251649 秒，不计入单轮 wall。

| 轮次 | 识别输入 | Qwen 回答 | 整轮 wall |
|---|---|---|---:|
| 1 | 请用一句话说明什么是机器学习。 | 机器学习是一种通过数据训练模型，使计算机能够自动学习并改进性能的技术。 | 18.021430 秒 |
| 2 | 它有哪些实际应用？ | 机器学习在图像识别、自然语言处理、推荐系统、金融预测、医疗诊断等领域有广泛应用。 | 20.191846 秒 |

第二轮正确承接机器学习主题，会话文件保存两轮完整问答。主要阶段指标：

| 轮次 | ASR wall / RTF | Qwen 生成 Token/s | TTS 音频 / wall / RTF |
|---|---|---:|---|
| 1 | 8.206223 秒 / 1.898106 | 9.345979 | 6.246168 秒 / 2.027645 秒 / 0.324622 |
| 2 | 12.180818 秒 / 4.314467 | 35.543901 | 6.854558 秒 / 2.313947 秒 / 0.337578 |

两轮输出均为非静音 44.1 kHz 单声道 PCM16。完整结果见 `evaluation/voice_assistant_results.json`。

## 5. ASR 失败证据与质量边界

首次使用“过拟合”问题验证时，Whisper 将“请用一句话说明什么是过拟合。”误识别为“请用一句话说明什么事过你和。”，Qwen 因此给出偏题回答。该次原始结果保留在 `evaluation/voice_assistant_asr_failure.json`，没有用第二次成功结果覆盖或删除。

因此：

- `status: completed/passed` 表示编排、状态流转和文件生成完成，不保证每次 ASR 语义正确。
- 当前真实多轮语义验收使用上述机器学习连续问题，只有这一组成功案例。
- 真实麦克风直采、不同说话人/噪声、硬件打断、扬声器播放和连续队列仍需后续验证。
- TTS 混合术语质量限制继续适用于 Qwen 回答，不能由 WAV 生成推断发音自然度。
- Jetson 尚未运行完整链路。

## 6. 下一阶段

第十阶段 FastAPI 将复用 `VoiceAssistant` 和 Conversation Manager，提供文本/语音请求、状态事件、会话清空、中断和结果查询，避免在 Web 层复制会话规则。
