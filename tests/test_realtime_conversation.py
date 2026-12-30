from pathlib import Path
import threading
import time
import unittest

from voice.realtime_conversation import RealtimeConversation
from voice.assistant import VoiceTurnResult
from voice.realtime_vad import SavedSpeechSegment
from voice.tts import SynthesisResult


def make_segment(segment_id):
    return SavedSpeechSegment(
        segment_id=segment_id,
        start_time=float(segment_id - 1),
        end_time=float(segment_id),
        duration_seconds=1.0,
        peak_amplitude=0.5,
        rms_amplitude=0.1,
        sample_rate=16000,
        dropped_blocks=0,
        path=Path(f"segment_{segment_id:03d}.wav"),
    )


def make_result(answer="回答", status="completed", with_audio=True):
    synthesis = None
    if with_audio:
        synthesis = SynthesisResult(
            output_path=Path(f"{answer}.wav"),
            sample_rate=44100,
            audio_seconds=1.0,
            wall_seconds=0.2,
            real_time_factor=0.2,
            samples=44100,
        )
    return VoiceTurnResult(
        status=status,
        turn_index=1,
        wall_seconds=1.0,
        recognized_text="问题",
        answer_text=answer,
        synthesis=synthesis,
        error_stage="transcribing" if status == "error" else None,
        error="No speech was recognized" if status == "error" else None,
    )


class FakeAssistant:
    def __init__(self, results=None):
        self.results = list(results or [])
        self.calls = []
        self.interrupt_calls = 0

    def ask(self, path, interrupt_event=None):
        self.calls.append(Path(path))
        if self.results:
            return self.results.pop(0)
        return make_result()

    def interrupt(self):
        self.interrupt_calls += 1


class FakePlayer:
    def __init__(self, failures=0):
        self.calls = []
        self.stop_calls = 0
        self.skipped = 0
        self.failures = failures

    def play(self, path, interrupt_event=None):
        if interrupt_event is not None and interrupt_event.is_set():
            self.skipped += 1
            return
        self.calls.append(Path(path))
        if self.failures:
            self.failures -= 1
            raise RuntimeError("playback failed")

    def stop(self):
        self.stop_calls += 1


class RealtimeConversationTests(unittest.TestCase):
    def test_processes_segments_in_order_and_plays_completed_answers(self):
        assistant = FakeAssistant([make_result("回答一"), make_result("回答二")])
        player = FakePlayer()
        conversation = RealtimeConversation(assistant, player=player, queue_size=2)
        conversation.start()

        self.assertTrue(conversation.submit(make_segment(1)))
        self.assertTrue(conversation.submit(make_segment(2)))
        conversation.close()

        self.assertEqual(assistant.calls, [Path("segment_001.wav"), Path("segment_002.wav")])
        self.assertEqual([turn.segment_id for turn in conversation.results], [1, 2])
        self.assertEqual(player.calls, [Path("回答一.wav"), Path("回答二.wav")])
        self.assertEqual(conversation.dropped_segments, 0)

    def test_full_queue_drops_new_segment_without_blocking(self):
        started = threading.Event()
        release = threading.Event()

        class BlockingAssistant(FakeAssistant):
            def ask(self, path, interrupt_event=None):
                self.calls.append(Path(path))
                started.set()
                if not release.wait(2):
                    raise RuntimeError("test assistant timed out")
                return make_result()

        assistant = BlockingAssistant()
        conversation = RealtimeConversation(assistant, queue_size=1)
        conversation.start()
        conversation.submit(make_segment(1))
        self.assertTrue(started.wait(1))

        self.assertTrue(conversation.submit(make_segment(2)))
        self.assertFalse(conversation.submit(make_segment(3)))
        release.set()
        conversation.close()

        self.assertEqual(conversation.dropped_segments, 1)
        self.assertEqual(assistant.calls, [Path("segment_001.wav"), Path("segment_002.wav")])
        self.assertEqual([turn.segment_id for turn in conversation.results], [1, 2])

    def test_error_result_is_not_played(self):
        assistant = FakeAssistant([make_result(status="error", with_audio=False)])
        player = FakePlayer()
        conversation = RealtimeConversation(assistant, player=player)
        conversation.start()
        conversation.submit(make_segment(1))
        conversation.close()

        self.assertEqual(conversation.results[0].result.status, "error")
        self.assertEqual(player.calls, [])

    def test_playback_failure_does_not_block_next_segment(self):
        assistant = FakeAssistant([make_result("回答一"), make_result("回答二")])
        player = FakePlayer(failures=1)
        conversation = RealtimeConversation(assistant, player=player)
        conversation.start()
        conversation.submit(make_segment(1))
        conversation.submit(make_segment(2))
        conversation.close()

        self.assertEqual(len(conversation.results), 2)
        self.assertEqual(conversation.playback_errors, 1)
        self.assertEqual(player.calls, [Path("回答一.wav"), Path("回答二.wav")])

    def test_assistant_exception_does_not_block_next_segment(self):
        class FailFirstAssistant(FakeAssistant):
            def ask(self, path, interrupt_event=None):
                self.calls.append(Path(path))
                if len(self.calls) == 1:
                    raise RuntimeError("assistant failed")
                return make_result("回答二")

        assistant = FailFirstAssistant()
        conversation = RealtimeConversation(assistant)
        conversation.start()
        conversation.submit(make_segment(1))
        conversation.submit(make_segment(2))
        conversation.close()

        self.assertEqual(conversation.processing_errors, 1)
        self.assertEqual([turn.segment_id for turn in conversation.results], [2])
        self.assertEqual(conversation.results[0].result.answer_text, "回答二")

    def test_interrupt_reaches_assistant_and_player(self):
        assistant = FakeAssistant()
        player = FakePlayer()
        conversation = RealtimeConversation(assistant, player=player)

        conversation.interrupt()

        self.assertEqual(assistant.interrupt_calls, 1)
        self.assertEqual(player.stop_calls, 1)

    def test_close_timeout_is_bounded_when_queue_is_full(self):
        started = threading.Event()
        release = threading.Event()

        class BlockingAssistant(FakeAssistant):
            def ask(self, path, interrupt_event=None):
                self.calls.append(Path(path))
                started.set()
                release.wait(2)
                return make_result()

        conversation = RealtimeConversation(BlockingAssistant(), queue_size=1)
        conversation.start()
        conversation.submit(make_segment(1))
        self.assertTrue(started.wait(1))
        conversation.submit(make_segment(2))
        close_errors = []

        def close_conversation():
            try:
                conversation.close(timeout=0.05)
            except Exception as error:
                close_errors.append(error)

        closer = threading.Thread(target=close_conversation)
        closer.start()
        try:
            closer.join(0.5)
            self.assertFalse(closer.is_alive(), "close blocked while enqueueing its sentinel")
            self.assertIsInstance(close_errors[0], RuntimeError)
        finally:
            release.set()
            closer.join(1)
            conversation.close()

    def test_submit_during_close_is_rejected_after_sentinel(self):
        started = threading.Event()
        release = threading.Event()

        class BlockingAssistant(FakeAssistant):
            def ask(self, path, interrupt_event=None):
                self.calls.append(Path(path))
                started.set()
                release.wait(2)
                return make_result()

        conversation = RealtimeConversation(BlockingAssistant(), queue_size=2)
        conversation.start()
        conversation.submit(make_segment(1))
        self.assertTrue(started.wait(1))
        closer = threading.Thread(target=conversation.close)
        closer.start()
        try:
            for _ in range(100):
                if getattr(conversation, "_closing", False):
                    break
                time.sleep(0.01)
            self.assertFalse(conversation.submit(make_segment(2)))
            self.assertEqual(conversation.dropped_segments, 1)
        finally:
            release.set()
            closer.join(1)

        self.assertFalse(closer.is_alive())
        self.assertEqual([turn.segment_id for turn in conversation.results], [1])

    def test_interrupt_before_playback_skips_stale_answer(self):
        started = threading.Event()
        release = threading.Event()

        class BlockingAssistant(FakeAssistant):
            def ask(self, path, interrupt_event=None):
                self.calls.append(Path(path))
                started.set()
                release.wait(2)
                return make_result("旧回答")

        assistant = BlockingAssistant()
        player = FakePlayer()
        conversation = RealtimeConversation(assistant, player=player)
        conversation.start()
        conversation.submit(make_segment(1))
        self.assertTrue(started.wait(1))

        conversation.interrupt()
        release.set()
        conversation.close()

        self.assertEqual(player.calls, [])
        self.assertEqual(player.skipped, 1)

    def test_close_without_start_is_idempotent(self):
        conversation = RealtimeConversation(FakeAssistant())

        conversation.close()
        conversation.close()


if __name__ == "__main__":
    unittest.main()
