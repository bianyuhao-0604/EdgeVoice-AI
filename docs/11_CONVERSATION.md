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

第九阶段使用已验证的 `models/merged/` HF BF16 模型，以下双轮数据保留为该阶段的 WSL 历史结果。最终 Jetson 部署通过 `EDGEVOICE_QWEN_BACKEND=gguf` 使用 Q4_K_M；`VoiceAssistant` 的会话与异常语义由两种后端复用。

## 2. 会话规则与异常处理

- 空识别返回 `error/transcribing`，不修改对话历史，不进入 Qwen/TTS。
- `interrupt()` 设置中断事件；生成中断后移除待回答用户轮次，不执行 TTS，下一轮可以继续。
- 生成异常移除待回答轮次并返回 `error/generating`。
- TTS 异常返回 `error/synthesizing`，已完成文字问答仍保留在 Conversation Manager 中。
- `clear()` 清空历史和状态；活动轮次中禁止清空或保存，避免并发破坏。
- 每轮保存识别文本、Qwen 指标、TTS 指标和整轮 wall；Qwen 冷加载时间单独记录。

单元测试覆盖两轮历史、空识别、生成中断、生成异常、TTS 异常、清空和 JSON 序列化。早期中断测试使用 Fake 生成器；最终 Jetson 已另行完成真实生成/播放打断验收，两类证据不混用。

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

## 4. 早期 WSL 真实双轮结果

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

## 5. ASR 失败证据与最终实机验收

首次使用“过拟合”问题验证时，Whisper 将“请用一句话说明什么是过拟合。”误识别为“请用一句话说明什么事过你和。”，Qwen 因此给出偏题回答。该次原始结果保留在 `evaluation/voice_assistant_asr_failure.json`，没有用第二次成功结果覆盖或删除。

最终 Jetson 已使用 GGUF Q4_K_M 完成完全离线文本、WAV、UM10 真实人声、实时连续问答、HDMI/蓝牙播放与打断。断网实时主问题正确识别并回答，整轮 13.113806 秒；另一次实时测试将“机器学习”误识别为“极其学习”，以及一次 0.418 秒环境噪声误切分，均保留在 [Jetson 主验收报告](../evaluation/jetson_report.md)。

因此：

- `status: completed/passed` 表示编排、状态流转和文件生成完成，不保证每次 ASR 语义正确。
- 早期 WSL 双轮“机器学习/实际应用”和最终 Jetson 断网实时问答是不同后端、不同硬件的证据，分别解读。
- 真实麦克风、硬件播放和打断已验收；更多说话人、口音、术语和噪声覆盖仍需扩展。
- TTS 混合术语质量限制继续适用于 Qwen 回答，不能由 WAV 生成或成功播放推断发音自然度。
- 最新 Windows/WSL 全量测试均为 **238 passed, 64 subtests passed**。

## 6. 后续质量工作

功能链路已进入质量优化阶段：扩充真实人声与噪声集、降低术语误识别、调整短语音端点参数，并继续保留失败样本。FastAPI 任务取消/关闭、Whisper 子进程中断回收和 TTS 运行时复用已纳入当前实现；公网认证、多用户隔离与生产部署不属于本次实机验收范围。
