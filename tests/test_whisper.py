import json
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import threading
import unittest
from unittest.mock import Mock

import numpy as np

from voice.audio import write_pcm16_wav
from voice.whisper import WhisperConfig, build_command, build_environment, transcribe


class FakeProcess:
    def __init__(self, command, on_communicate=None):
        self.command = command
        self.on_communicate = on_communicate
        self.returncode = 0
        self.terminated = False
        self.killed = False
        self.communicate_timeouts = []
        self.wait_timeouts = []

    def communicate(self, timeout=None):
        self.communicate_timeouts.append(timeout)
        if self.on_communicate is not None:
            self.on_communicate()
        raise subprocess.TimeoutExpired(self.command, timeout)

    def terminate(self):
        self.terminated = True
        self.returncode = -15

    def kill(self):
        self.killed = True
        self.returncode = -9

    def wait(self, timeout=None):
        self.wait_timeouts.append(timeout)
        return self.returncode


class UnresponsiveProcess(FakeProcess):
    def wait(self, timeout=None):
        self.wait_timeouts.append(timeout)
        if not self.killed:
            raise subprocess.TimeoutExpired(self.command, timeout)
        return self.returncode


class SuccessfulProcess(FakeProcess):
    def communicate(self, timeout=None):
        self.communicate_timeouts.append(timeout)
        output_base = Path(self.command[self.command.index("--output-file") + 1])
        output_base.with_suffix(".json").write_text(
            json.dumps({"transcription": [{"text": " 你好，"}, {"text": "世界。"}]}),
            encoding="utf-8",
        )
        return "stdout", "stderr"


class CumulativeOutputProcess(SuccessfulProcess):
    def communicate(self, timeout=None):
        self.communicate_timeouts.append(timeout)
        if len(self.communicate_timeouts) == 1:
            raise subprocess.TimeoutExpired(self.command, timeout, output="partial ", stderr="warning ")
        output_base = Path(self.command[self.command.index("--output-file") + 1])
        output_base.with_suffix(".json").write_text(
            json.dumps({"transcription": [{"text": " 你好，"}, {"text": "世界。"}]}),
            encoding="utf-8",
        )
        return "partial stdout", "warning stderr"


class WhisperTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        root = Path(self.temp_dir.name)
        self.executable = root / "whisper-cli"
        self.model = root / "ggml-small.bin"
        self.vad = root / "ggml-silero-v6.2.0.bin"
        self.executable.write_bytes(b"executable")
        self.model.write_bytes(b"model")
        self.vad.write_bytes(b"vad")
        self.config = WhisperConfig(
            executable=self.executable,
            model_path=self.model,
            vad_model_path=self.vad,
            language="zh",
            threads=4,
        )

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_command_contains_chinese_vad_and_gpu(self):
        command = build_command(self.config, Path("input.wav"), Path("result"))

        self.assertIn("--vad", command)
        self.assertIn("--suppress-nst", command)
        self.assertNotIn("--no-gpu", command)
        self.assertEqual(command[command.index("--language") + 1], "zh")
        self.assertEqual(command[command.index("--threads") + 1], "4")

    def test_cpu_command_disables_gpu_and_omits_missing_vad(self):
        config = WhisperConfig(self.executable, self.model, vad_model_path=None, use_gpu=False)

        command = build_command(config, Path("input.wav"), Path("result"))

        self.assertIn("--no-gpu", command)
        self.assertNotIn("--vad", command)

    def test_linux_environment_includes_local_shared_libraries(self):
        environment = build_environment(self.config, platform_name="posix")

        library_path = environment["LD_LIBRARY_PATH"]
        self.assertIn(str(self.executable.parent), library_path)
        sysroot = Path(__file__).resolve().parents[1] / ".tools" / "sysroot" / "usr" / "lib" / "x86_64-linux-gnu"
        self.assertIn(str(sysroot), library_path)

    def test_transcribe_joins_json_segments_and_calculates_rtf(self):
        audio = Path(self.temp_dir.name) / "audio.wav"
        write_pcm16_wav(audio, np.zeros(16000, dtype=np.int16))

        def fake_runner(command, **kwargs):
            output_base = Path(command[command.index("--output-file") + 1])
            output_base.with_suffix(".json").write_text(
                json.dumps({"transcription": [{"text": " 你好，"}, {"text": "世界。"}]}),
                encoding="utf-8",
            )
            return SimpleNamespace(returncode=0, stdout="", stderr="")

        result = transcribe(audio, self.config, runner=fake_runner)

        self.assertEqual(result.text, "你好，世界。")
        self.assertEqual(result.audio_seconds, 1.0)
        self.assertGreaterEqual(result.wall_seconds, 0.0)
        self.assertGreaterEqual(result.real_time_factor, 0.0)

    def test_process_log_is_preserved(self):
        audio = Path(self.temp_dir.name) / "audio.wav"
        log_path = Path(self.temp_dir.name) / "logs" / "whisper.log"
        write_pcm16_wav(audio, np.zeros(1600, dtype=np.int16))

        def fake_runner(command, **kwargs):
            output_base = Path(command[command.index("--output-file") + 1])
            output_base.with_suffix(".json").write_text(
                json.dumps({"transcription": [{"text": "你好"}]}),
                encoding="utf-8",
            )
            return SimpleNamespace(returncode=0, stdout="stdout", stderr="CUDA backend")

        transcribe(audio, self.config, runner=fake_runner, log_path=log_path)

        self.assertEqual(log_path.read_text(encoding="utf-8"), "stdout\nCUDA backend")

    def test_popen_path_preserves_json_log_and_rtf(self):
        audio = Path(self.temp_dir.name) / "audio.wav"
        log_path = Path(self.temp_dir.name) / "logs" / "whisper.log"
        write_pcm16_wav(audio, np.zeros(16000, dtype=np.int16))

        result = transcribe(
            audio,
            self.config,
            log_path=log_path,
            process_factory=lambda command, **kwargs: SuccessfulProcess(command),
        )

        self.assertEqual(result.text, "你好，世界。")
        self.assertEqual(result.audio_seconds, 1.0)
        self.assertGreaterEqual(result.real_time_factor, 0.0)
        self.assertEqual(log_path.read_text(encoding="utf-8"), "stdout\nstderr")

    def test_popen_path_preserves_cumulative_output_after_timeout(self):
        audio = Path(self.temp_dir.name) / "audio.wav"
        log_path = Path(self.temp_dir.name) / "logs" / "whisper.log"
        write_pcm16_wav(audio, np.zeros(1600, dtype=np.int16))
        processes = []

        def process_factory(command, **kwargs):
            process = CumulativeOutputProcess(command)
            processes.append(process)
            return process

        result = transcribe(
            audio,
            self.config,
            log_path=log_path,
            process_factory=process_factory,
        )

        self.assertEqual(result.text, "你好，世界。")
        self.assertEqual(processes[0].communicate_timeouts, [0.1, 0.1])
        self.assertEqual(log_path.read_text(encoding="utf-8"), "partial stdout\nwarning stderr")

    def test_preset_interrupt_does_not_start_process(self):
        audio = Path(self.temp_dir.name) / "audio.wav"
        write_pcm16_wav(audio, np.zeros(1600, dtype=np.int16))
        event = threading.Event()
        event.set()
        process_factory = Mock(return_value=FakeProcess([]))

        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            transcribe(
                audio,
                self.config,
                interrupt_event=event,
                process_factory=process_factory,
            )

        process_factory.assert_not_called()

    def test_interrupt_terminates_and_reaps_process(self):
        audio = Path(self.temp_dir.name) / "audio.wav"
        write_pcm16_wav(audio, np.zeros(1600, dtype=np.int16))
        event = threading.Event()
        process = FakeProcess([], on_communicate=event.set)

        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            transcribe(
                audio,
                self.config,
                interrupt_event=event,
                process_factory=lambda *args, **kwargs: process,
            )

        self.assertTrue(process.terminated)
        self.assertEqual(process.communicate_timeouts, [0.1])
        self.assertEqual(process.wait_timeouts, [5])

    def test_interrupt_kills_process_when_terminate_wait_times_out(self):
        audio = Path(self.temp_dir.name) / "audio.wav"
        write_pcm16_wav(audio, np.zeros(1600, dtype=np.int16))
        event = threading.Event()
        process = UnresponsiveProcess([], on_communicate=event.set)

        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            transcribe(
                audio,
                self.config,
                interrupt_event=event,
                process_factory=lambda *args, **kwargs: process,
            )

        self.assertTrue(process.terminated)
        self.assertTrue(process.killed)
        self.assertEqual(process.wait_timeouts, [5, None])

    def test_timeout_kills_and_reaps_process(self):
        audio = Path(self.temp_dir.name) / "audio.wav"
        write_pcm16_wav(audio, np.zeros(1600, dtype=np.int16))
        process = FakeProcess([])
        config = WhisperConfig(
            executable=self.executable,
            model_path=self.model,
            vad_model_path=self.vad,
            timeout_seconds=0,
        )

        with self.assertRaises(subprocess.TimeoutExpired):
            transcribe(audio, config, process_factory=lambda *args, **kwargs: process)

        self.assertTrue(process.killed)
        self.assertEqual(process.wait_timeouts, [5])

    def test_nonzero_process_exit_raises_runtime_error(self):
        audio = Path(self.temp_dir.name) / "audio.wav"
        write_pcm16_wav(audio, np.zeros(1600, dtype=np.int16))
        runner = Mock(return_value=SimpleNamespace(returncode=2, stdout="", stderr="bad model"))

        with self.assertRaisesRegex(RuntimeError, "bad model"):
            transcribe(audio, self.config, runner=runner)

    def test_invalid_json_raises_value_error(self):
        audio = Path(self.temp_dir.name) / "audio.wav"
        write_pcm16_wav(audio, np.zeros(1600, dtype=np.int16))

        def fake_runner(command, **kwargs):
            output_base = Path(command[command.index("--output-file") + 1])
            output_base.with_suffix(".json").write_text("not json", encoding="utf-8")
            return SimpleNamespace(returncode=0, stdout="", stderr="")

        with self.assertRaises(ValueError):
            transcribe(audio, self.config, runner=fake_runner)

    def test_empty_audio_is_rejected_before_running(self):
        audio = Path(self.temp_dir.name) / "empty.wav"
        write_pcm16_wav(audio, np.array([], dtype=np.int16))
        runner = Mock()

        with self.assertRaisesRegex(ValueError, "empty"):
            transcribe(audio, self.config, runner=runner)
        runner.assert_not_called()

    def test_timeout_is_propagated(self):
        audio = Path(self.temp_dir.name) / "audio.wav"
        write_pcm16_wav(audio, np.zeros(1600, dtype=np.int16))
        runner = Mock(side_effect=subprocess.TimeoutExpired("whisper-cli", 120))

        with self.assertRaises(subprocess.TimeoutExpired):
            transcribe(audio, self.config, runner=runner)


if __name__ == "__main__":
    unittest.main()
