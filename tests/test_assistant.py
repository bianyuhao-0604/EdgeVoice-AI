from pathlib import Path
import subprocess
import tempfile
import threading
import unittest
from unittest.mock import Mock

import numpy as np

from inference.conversation import ConversationManager
from inference.streaming import GenerationMetrics, GenerationResult
from voice.assistant import VoiceAssistant
from voice.audio import write_pcm16_wav
from voice.tts import SynthesisResult
from voice.whisper import TranscriptionResult, WhisperConfig, transcribe as whisper_transcribe


def generation(text):
    return GenerationResult(
        text=text,
        metrics=GenerationMetrics(10, 5, 1.0, 0.1, 1.0, 5.0, None),
    )


class VoiceAssistantTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.output_dir = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def make_assistant(self, transcribe=None, generate=None, synthesize=None):
        transcribe = transcribe or (lambda path, event=None: TranscriptionResult(path.stem, 1.0, 0.2, 0.2))
        generate = generate or (lambda conversation, interrupt_event: generation(f"回答{len(conversation.turns)}"))
        synthesize = synthesize or (lambda text, output: SynthesisResult(output, 44100, 1.0, 0.2, 0.2, 44100))
        return VoiceAssistant(
            ConversationManager("系统"),
            transcriber=transcribe,
            generator=generate,
            synthesizer=synthesize,
            output_dir=self.output_dir,
        )

    def test_two_turns_preserve_history_and_return_synthesis(self):
        assistant = self.make_assistant()

        first = assistant.ask("问题一.wav")
        second = assistant.ask("问题二.wav")

        self.assertEqual(first.status, "completed")
        self.assertGreaterEqual(first.wall_seconds, 0.0)
        self.assertEqual(second.status, "completed")
        self.assertEqual(second.answer_text, "回答2")
        self.assertEqual(second.synthesis.output_path.name, "turn-002.wav")
        self.assertEqual(len(assistant.conversation.turns), 2)
        self.assertEqual(assistant.state, "completed")

    def test_transcriber_receives_interrupt_signal(self):
        received_events = []

        def transcribe(path, event=None):
            received_events.append(event)
            return TranscriptionResult(path.stem, 1.0, 0.2, 0.2)

        assistant = self.make_assistant(transcribe=transcribe)
        result = assistant.ask("问题.wav")

        self.assertEqual(result.status, "completed")
        self.assertEqual(len(received_events), 1)
        self.assertFalse(received_events[0].is_set())
        assistant.interrupt()
        self.assertTrue(received_events[0].is_set())

    def test_text_turn_skips_audio_transcription(self):
        transcriber = Mock(side_effect=AssertionError("audio transcriber must not be used"))
        assistant = self.make_assistant(transcribe=transcriber)

        result = assistant.ask_text("文本问题")

        self.assertEqual(result.status, "completed")
        self.assertEqual(result.recognized_text, "文本问题")
        self.assertEqual(assistant.conversation.turns[0]["user"], "文本问题")
        transcriber.assert_not_called()

    def test_empty_text_is_rejected(self):
        assistant = self.make_assistant()

        with self.assertRaisesRegex(ValueError, "empty"):
            assistant.ask_text(" ")

    def test_empty_transcription_does_not_change_history(self):
        synthesizer = Mock()
        assistant = self.make_assistant(
            transcribe=lambda path, event=None: TranscriptionResult("", 1.0, 0.2, 0.2),
            synthesize=synthesizer,
        )

        result = assistant.ask("silence.wav")

        self.assertEqual(result.status, "error")
        self.assertEqual(result.error_stage, "transcribing")
        self.assertEqual(assistant.conversation.turns, [])
        synthesizer.assert_not_called()

    def test_interrupt_discards_pending_turn_and_skips_synthesis(self):
        synthesizer = Mock()
        assistant = self.make_assistant(synthesize=synthesizer)

        def interrupting_generator(conversation, interrupt_event):
            assistant.interrupt()
            return generation("部分回答")

        assistant.generator = interrupting_generator
        result = assistant.ask("问题.wav")

        self.assertEqual(result.status, "interrupted")
        self.assertEqual(assistant.conversation.turns, [])
        synthesizer.assert_not_called()

    def test_interrupt_after_answer_is_added_discards_exchange(self):
        assistant = self.make_assistant()
        original_add_assistant = assistant.conversation.add_assistant

        def add_and_interrupt(content):
            original_add_assistant(content)
            assistant.interrupt()

        assistant.conversation.add_assistant = add_and_interrupt

        result = assistant.ask("问题.wav")

        self.assertEqual(result.status, "interrupted")
        self.assertEqual(assistant.conversation.turns, [])

    def test_interrupt_during_synthesis_discards_exchange(self):
        assistant = self.make_assistant()

        def interrupting_synthesis(text, output):
            assistant.interrupt()
            return SynthesisResult(output, 44100, 1.0, 0.2, 0.2, 44100)

        assistant.synthesizer = interrupting_synthesis

        result = assistant.ask("问题.wav")

        self.assertEqual(result.status, "interrupted")
        self.assertEqual(assistant.conversation.turns, [])

    def test_generator_interrupt_exception_rolls_back_only_current_turn(self):
        for has_previous_turn in (False, True):
            with self.subTest(has_previous_turn=has_previous_turn):
                assistant = self.make_assistant()
                if has_previous_turn:
                    assistant.conversation.add_exchange("旧问题", "旧回答")

                def interrupt_and_fail(conversation, interrupt_event):
                    assistant.interrupt()
                    raise RuntimeError("Generation interrupted")

                assistant.generator = interrupt_and_fail

                result = assistant.ask("新问题.wav")

                self.assertEqual(result.status, "interrupted")
                expected = [{"user": "旧问题", "assistant": "旧回答"}] if has_previous_turn else []
                self.assertEqual(assistant.conversation.turns, expected)

    def test_external_interrupt_terminates_active_whisper_process(self):
        root = Path(self.temp_dir.name)
        executable = root / "whisper-cli"
        model = root / "ggml-small.bin"
        executable.write_bytes(b"executable")
        model.write_bytes(b"model")
        audio = root / "audio.wav"
        write_pcm16_wav(audio, np.zeros(1600, dtype=np.int16))
        config = WhisperConfig(executable, model, vad_model_path=None, timeout_seconds=0)
        external_event = threading.Event()

        class BlockingProcess:
            def __init__(self):
                self.returncode = 0
                self.started = False
                self.terminated = False
                self.killed = False
                self.wait_timeouts = []

            def communicate(self, timeout=None):
                self.started = True
                external_event.set()
                raise subprocess.TimeoutExpired("whisper-cli", timeout)

            def terminate(self):
                self.terminated = True
                self.returncode = -15

            def kill(self):
                self.killed = True
                self.returncode = -9

            def wait(self, timeout=None):
                self.wait_timeouts.append(timeout)
                return self.returncode

        process = BlockingProcess()

        def transcribe(path, event=None):
            return whisper_transcribe(
                path,
                config,
                interrupt_event=event,
                process_factory=lambda *args, **kwargs: process,
            )

        assistant = self.make_assistant(transcribe=transcribe)
        result = assistant.ask(audio, interrupt_event=external_event)

        self.assertEqual(result.status, "interrupted")
        self.assertTrue(process.started)
        self.assertTrue(process.terminated)
        self.assertFalse(process.killed)
        self.assertEqual(process.wait_timeouts, [5])
        self.assertTrue(external_event.is_set())
        self.assertFalse(assistant._interrupt_event.is_set())

    def test_external_interrupt_before_ask_skips_generation(self):
        generator = Mock()
        assistant = self.make_assistant(generate=generator)
        interrupt_event = threading.Event()
        interrupt_event.set()

        result = assistant.ask("问题.wav", interrupt_event=interrupt_event)

        self.assertEqual(result.status, "interrupted")
        self.assertEqual(assistant.conversation.turns, [])
        generator.assert_not_called()

    def test_external_interrupt_before_text_ask_skips_generation(self):
        generator = Mock()
        assistant = self.make_assistant(generate=generator)
        interrupt_event = threading.Event()
        interrupt_event.set()

        result = assistant.ask_text("文本问题", interrupt_event=interrupt_event)

        self.assertEqual(result.status, "interrupted")
        self.assertEqual(assistant.conversation.turns, [])
        generator.assert_not_called()

    def test_generation_error_discards_pending_turn(self):
        def fail(conversation, interrupt_event):
            raise RuntimeError("generation failed")

        assistant = self.make_assistant(generate=fail)
        result = assistant.ask("问题.wav")

        self.assertEqual(result.status, "error")
        self.assertEqual(result.error_stage, "generating")
        self.assertEqual(assistant.conversation.turns, [])

    def test_synthesis_error_preserves_text_exchange(self):
        def fail(text, output):
            raise RuntimeError("synthesis failed")

        assistant = self.make_assistant(synthesize=fail)
        result = assistant.ask("问题.wav")

        self.assertEqual(result.status, "error")
        self.assertEqual(result.error_stage, "synthesizing")
        self.assertEqual(result.answer_text, "回答1")
        self.assertEqual(assistant.conversation.turns[0]["assistant"], "回答1")

    def test_clear_resets_history_and_state(self):
        assistant = self.make_assistant()
        assistant.ask("问题.wav")

        assistant.clear()

        self.assertEqual(assistant.conversation.turns, [])
        self.assertEqual(assistant.state, "idle")


if __name__ == "__main__":
    unittest.main()
