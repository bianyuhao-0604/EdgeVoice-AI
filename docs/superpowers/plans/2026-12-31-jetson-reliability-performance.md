# Jetson Reliability and Performance Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 修复任务取消/关闭语义、Whisper 子进程中断、TTS 重复初始化和 GGUF 虚假零指标，并给出可复现的性能结果。

**Architecture:** TaskManager 显式管理 Future 和 running task ID；Whisper 生产路径使用 Popen 轮询；新增 CachedTTS 持有一次性 runtime；llama.cpp 性能通过 stderr 解析，缺失值使用 null。保持现有 FastAPI 和 VoiceAssistant 公共行为，采用向后兼容的可选参数和结果字段默认值。

**Tech Stack:** Python 3.11、ThreadPoolExecutor、subprocess、dataclasses、pytest、llama.cpp、whisper.cpp、sherpa-onnx。

## Global Constraints

- 在当前 `D:\Qwen-Voice-Assistant` 工作区开发，用户已明确选择不使用 worktree。
- 所有 bugfix 和新功能先写失败测试并确认失败原因，再写最小实现。
- 不新增第三方依赖，不修改全局 Python、JetPack、CUDA 或 TensorRT。
- 不伪造性能值：无法解析的 token/耗时写 `None`，不得写 0 冒充实测。
- 保留 `interview_prep/` 和既有模型、音频、日志，不纳入无关提交。
- 每项任务完成后运行专项测试；第一批结束运行 Windows/WSL 全量测试和代码审查。

---

### Task 1: TaskManager 队列取消与关闭

**Files:**
- Modify: `backend/service.py`
- Test: `tests/test_backend_service.py`

**Interfaces:**
- Consumes: `VoiceAssistant.interrupt()`、`VoiceAssistant.save()`。
- Produces: `TaskManager.interrupt(task_id)` 只影响目标任务；`TaskManager.close()` 停止接收、取消 queued、中断 running 并等待终态。

- [ ] **Step 1: 写双任务失败测试**

在 `tests/test_backend_service.py` 增加 A 阻塞、B 排队的场景。中断 B 后释放 A，断言 A completed、B interrupted、B 没有进入 assistant。

```python
first = manager.submit_text("A")
second = manager.submit_text("B")
wait_for_status(manager, first["task_id"], "running")
manager.interrupt(second["task_id"])
assistant.release.set()
wait_for_status(manager, first["task_id"], "completed")
wait_for_status(manager, second["task_id"], "interrupted")
self.assertEqual([turn["user"] for turn in assistant.conversation.turns], ["A"])
```

增加关闭测试：A running、B queued，`manager.close()` 后二者均不得停留在 queued/running/interrupting，且 executor 不再接受新任务。

- [ ] **Step 2: 运行并确认 RED**

Run: `.venv-windows/Scripts/python.exe -m pytest tests/test_backend_service.py -q`
Expected: 新测试失败；当前实现会误中断 A，B 仍运行。

- [ ] **Step 3: 实现 Future 和 running ID 管理**

在 `TaskManager.__init__` 增加 `_futures: dict[str, Future]`、`_running_task_id: str | None`、`_closed = False`。`_submit` 在锁内拒绝关闭后的提交并保存 `self._executor.submit(...)` 返回值。`_run` 启动前检查任务状态，queued 才能转 running，并设置/清除 `_running_task_id`。

`interrupt` 的 queued 分支只执行 `future.cancel()` 并直接写 `status="interrupted"`；running 分支才设置 interrupting 并调用 `assistant.interrupt()`。`close` 设置 `_closed`，取消所有 queued Future，调用当前 assistant interrupt，再执行 `shutdown(wait=True, cancel_futures=True)`。

- [ ] **Step 4: 运行专项测试并确认 GREEN**

Run: `.venv-windows/Scripts/python.exe -m pytest tests/test_backend_service.py tests/test_backend_app.py -q`
Expected: 全部通过，无双任务误取消。

- [ ] **Step 5: 提交**

```bash
git add backend/service.py tests/test_backend_service.py
git commit -m "fix: isolate queued task cancellation"
```

### Task 2: Whisper 可中断子进程

**Files:**
- Modify: `voice/whisper.py`
- Modify: `voice/assistant.py`
- Modify: `backend/factory.py`
- Modify: `voice/voice_chat.py`
- Modify: `voice/realtime_chat.py`
- Test: `tests/test_whisper.py`
- Test: `tests/test_assistant.py`

**Interfaces:**
- Produces: `transcribe(audio_path, config, ..., interrupt_event=None, process_factory=None)`；transcriber 接收 `(Path, threading.Event)`。

- [ ] **Step 1: 写子进程中断测试**

使用与 `tests/test_llama_cpp_model.py` 相同的 FakeProcess 模式：communicate 先抛 TimeoutExpired，interrupt event set 后必须 terminate、wait 并抛出包含 `interrupted` 的 RuntimeError。

```python
with self.assertRaisesRegex(RuntimeError, "interrupted"):
    transcribe(audio, config, interrupt_event=event, process_factory=lambda *a, **k: process)
self.assertTrue(process.terminated)
```

保留现有 runner 测试，确保依赖注入路径行为不变。

- [ ] **Step 2: 运行并确认 RED**

Run: `.venv-windows/Scripts/python.exe -m pytest tests/test_whisper.py -q`
Expected: `transcribe()` 不接受新参数或生产路径不能中断。

- [ ] **Step 3: 实现 Popen 轮询**

生产路径使用 `process_factory or subprocess.Popen`，每 0.1 秒 `communicate(timeout=0.1)`；中断时 terminate 并 wait 5 秒，超时 kill；超过 `config.timeout_seconds` 时 kill。保留 stdout/stderr 日志、JSON 读取和 RTF 计算。runner 显式传入时沿用现有 runner，避免破坏已有单元测试。

VoiceAssistant 在 `_run_turn` 调用 transcriber 时传入当前 `_interrupt_event`，各工厂 lambda 改为 `lambda path, event: transcribe(..., interrupt_event=event)`；测试 fake transcriber 同步接收可选 event。

- [ ] **Step 4: 运行专项测试**

Run: `.venv-windows/Scripts/python.exe -m pytest tests/test_whisper.py tests/test_assistant.py tests/test_backend_factory.py tests/test_realtime_chat.py -q`
Expected: 全部通过，中断进程被回收。

- [ ] **Step 5: 提交**

```bash
git add voice/whisper.py voice/assistant.py backend/factory.py voice/voice_chat.py voice/realtime_chat.py tests/test_whisper.py tests/test_assistant.py
git commit -m "fix: interrupt and reap whisper processes"
```

### Task 3: CachedTTS 与分段耗时

**Files:**
- Modify: `voice/tts.py`
- Modify: `backend/factory.py`
- Modify: `voice/voice_chat.py`
- Modify: `voice/realtime_chat.py`
- Test: `tests/test_tts.py`

**Interfaces:**
- Produces: `CachedTTS(config, runtime_factory=create_tts)`，调用签名 `synthesize(text, output_path) -> SynthesisResult`。
- Produces: `SynthesisResult.model_init_seconds`、`generation_seconds`、`wav_write_seconds`，均位于 dataclass 末尾并带默认值，保持既有位置参数兼容。

- [ ] **Step 1: 写两次合成只初始化一次的测试**

注入计数 runtime factory，连续调用两次，断言 factory 调用一次、tts.generate 调用两次、第二次 `model_init_seconds == 0.0`。用显式假时钟断言 generate 与 WAV write 分别计时。

```python
engine = CachedTTS(config, runtime_factory=counting_factory)
engine.synthesize("第一句", first_output)
engine.synthesize("第二句", second_output)
self.assertEqual(factory_calls, 1)
self.assertEqual(tts.generate.call_count, 2)
```

- [ ] **Step 2: 运行并确认 RED**

Run: `.venv-windows/Scripts/python.exe -m pytest tests/test_tts.py -q`
Expected: `CachedTTS` 不存在，分段字段不存在。

- [ ] **Step 3: 实现缓存和计时**

`CachedTTS._get_runtime()` 在锁内只调用一次 factory，记录冷初始化秒数。`synthesize` 新增可选 `runtime=None`；传入时直接使用 `(tts, generation_config)`，否则保持原 factory 行为。generate 计时结束后开始 WAV write 计时，返回新字段。CachedTTS 用 `dataclasses.replace` 将首次初始化耗时放入首个结果，热轮写 0.0。

各工厂创建一个 CachedTTS 实例并复用，不再在 assistant 每轮 lambda 内 create_tts。

- [ ] **Step 4: 运行专项测试**

Run: `.venv-windows/Scripts/python.exe -m pytest tests/test_tts.py tests/test_assistant.py tests/test_realtime_chat.py tests/test_backend_factory.py -q`
Expected: 全部通过，factory 只初始化一次。

- [ ] **Step 5: Jetson 10 轮 A/B**

使用同一固定中文文本连续运行 10 轮，保存冷/热轮 `model_init_seconds`、generate、write、RSS。再分别测 2/4/8 线程，不并发改其他参数，输出 JSON 到 `evaluation/jetson_tts_runtime_results.json`。

- [ ] **Step 6: 提交**

```bash
git add voice/tts.py backend/factory.py voice/voice_chat.py voice/realtime_chat.py tests/test_tts.py evaluation/jetson_tts_runtime_results.json
git commit -m "perf: reuse Jetson TTS runtime"
```

### Task 4: GGUF 真实 token 指标

**Files:**
- Modify: `inference/streaming.py`
- Modify: `inference/llama_cpp_model.py`
- Test: `tests/test_llama_cpp_model.py`
- Test: `tests/test_streaming.py`

**Interfaces:**
- Produces: `parse_llama_perf(stderr: str) -> dict[str, float | int | None]`，键为 prompt_tokens、generated_tokens、tokens_per_second。
- Changes: `GenerationMetrics.prompt_tokens/generated_tokens/load_time_seconds/tokens_per_second` 允许 `None`；HF 路径仍返回真实数值。

- [ ] **Step 1: 写性能日志和缺失日志测试**

使用固定样例：

```text
llama_perf_context_print: prompt eval time = 100.00 ms / 10 tokens (10.00 ms per token, 100.00 tokens per second)
llama_perf_context_print: eval time = 2000.00 ms / 41 runs (48.78 ms per token, 20.50 tokens per second)
```

断言解析值为 10、41、20.5。空 stderr 必须返回三个 None，不得为 0。

- [ ] **Step 2: 运行并确认 RED**

Run: `.venv-windows/Scripts/python.exe -m pytest tests/test_llama_cpp_model.py -q`
Expected: parser 不存在，现有生成结果仍为零。

- [ ] **Step 3: 实现 parser 和可选指标**

用锚定 `prompt eval time` / `eval time` 的正则读取 token 数；优先使用日志自带 tokens per second，缺失时以 eval token/eval 秒数计算。`load_time_seconds` 保持 None，除非日志存在明确 load time 字段。将解析结果写入 GenerationResult；无统计时返回 None。

HF `calculate_metrics` 保持整数和浮点输出，新增测试确保类型扩展不改变既有结果。

- [ ] **Step 4: 运行双环境测试**

Run: `.venv-windows/Scripts/python.exe -m pytest -q`
Run: `wsl.exe -d Ubuntu -- bash -lc 'cd /mnt/d/Qwen-Voice-Assistant && .venv-wsl/bin/python -m pytest -q'`
Expected: 全部通过。

- [ ] **Step 5: Jetson 实测与审查**

运行固定文本任务，断言生成结果 token 数大于 0，速率与 llama.cpp stderr 一致；保存 `evaluation/jetson_gguf_metrics_result.json`。独立审查四个任务，无 Critical/Important 后提交。

- [ ] **Step 6: 提交**

```bash
git add inference/streaming.py inference/llama_cpp_model.py tests/test_llama_cpp_model.py tests/test_streaming.py evaluation/jetson_gguf_metrics_result.json
git commit -m "fix: report real GGUF generation metrics"
```
