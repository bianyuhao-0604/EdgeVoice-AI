# Melo 中英文 TTS 设计

## 目标与范围

第八阶段使用 sherpa-onnx 和 `vits-melo-tts-zh_en`，在 Windows/WSL 上实现完全本地的中文及中英文混合文本转语音，输出可审查的 WAV 和性能指标。阶段交付不包含 Jetson 成功声明、连续播放队列或完整语音问答；这些能力在后续集成和实机阶段验收。

官方模型文档：https://k2-fsa.github.io/sherpa/onnx/tts/pretrained_models/vits.html

## 方案选择

选择 `vits-melo-tts-zh_en`：单说话人，模型约 163 MB，输出 44.1 kHz，官方示例覆盖中英文混合、文本规则 FST 和 sherpa-onnx Python API。

备选 `sherpa-onnx-vits-zh-ll` 提供 16 kHz 和 5 个说话人，但更侧重纯中文；Kokoro 多语言模型需要更复杂的模型与词典资产。当前项目优先匹配中英文助手回答、离线运行和后续 ARM64 部署，因此采用 Melo。

## 文件与职责

- `scripts/download_tts.py`：准备模型归档，复用 `scripts/download_github_asset.py` 的 Range、缓存、大小和 SHA-256 校验；解压到 `models/tts/vits-melo-tts-zh_en/`。
- `voice/tts.py`：定义配置、结果、资产校验和合成实现，延迟导入 sherpa-onnx 与 soundfile。
- `voice/speak.py`：提供单条文本 CLI，输出 WAV 路径、音频秒数、wall 秒数和 RTF。
- `scripts/benchmark_tts.py`：对固定中文、混合术语和数字文本生成结构化结果，并可将合成音频交给既有 Whisper 做回读评估。
- `requirements/voice.txt`：增加 sherpa-onnx 与 soundfile；CI 继续只安装基础依赖。
- `tests/test_tts.py`、`tests/test_tts_cli.py`、`tests/test_tts_benchmark.py`：覆盖纯 Python 和 Fake 模型行为。
- `docs/10_CHINESE_TTS.md`、`evaluation/tts_results.json`、`evaluation/tts_report.md`：记录复现、真实输出和限制。

模型、归档、生成 WAV 和运行日志继续被 Git 忽略。

## 核心接口

```python
@dataclass(frozen=True)
class TTSConfig:
    model_dir: Path
    num_threads: int = 2
    speaker_id: int = 0
    speed: float = 1.0
    provider: str = "cpu"


@dataclass(frozen=True)
class SynthesisResult:
    output_path: Path
    sample_rate: int
    audio_seconds: float
    wall_seconds: float
    real_time_factor: float
    samples: int


def synthesize(text: str, output_path: Path, config: TTSConfig) -> SynthesisResult:
```

`model_dir` 必须包含 `model.onnx`、`lexicon.txt` 和 `tokens.txt`。存在时使用 `date.fst`、`number.fst` 和 `phone.fst` 作为文本规则。默认 `provider=cpu`，避免将 Windows CUDA 可用性误写为 sherpa-onnx GPU 已验证。

## 数据流

输入文本 → 非空校验与资产校验 → sherpa-onnx VITS 合成 → 非空样本检查 → soundfile PCM16 写入 → WAV 格式复核 → 返回时长、wall 和 RTF。

RTF 定义为合成 wall 秒数除以生成音频秒数。输出目录默认为被忽略的 `logs/tts/`，WAV 为 44.1 kHz、单声道、PCM16。模型加载完成后，合成过程不访问网络。

## 错误处理

- 空白文本、非正线程数、非正速度、缺失模型文件和空音频样本均抛出带具体原因的异常。
- 下载只在本地文件缺失或校验失败时发生，损坏的临时文件不得替换有效资产。
- CLI 将错误显示给用户并返回非零状态，不写入伪造的成功 JSON。
- sounddevice/播放设备不参与本阶段核心合成测试，避免把扬声器状态与 TTS 文件生成混为一谈。

## 验证

先写失败测试，再实现最小功能：

1. 配置与资产校验、空文本和参数边界。
2. Fake sherpa-onnx 配置、生成调用、PCM16 输出、时长和 RTF。
3. CLI 参数、输出 JSON 和失败返回码。
4. 基准清单、指标汇总以及原始文本保存。
5. Windows/WSL 真实合成中文、Python/LoRA 混合和数字文本，检查非静音 WAV。
6. 选取合成 WAV 回送现有 Whisper Small，记录原始文本和术语识别差异，不人工润色。
7. 双环境全量测试、脚本语法、Git 资产检查和 GitHub Actions。

Jetson ARM64 兼容性、性能、扬声器和连续交互只记录为后续实机验收项。
