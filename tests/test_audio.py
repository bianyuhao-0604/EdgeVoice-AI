import tempfile
import threading
import unittest
from unittest.mock import Mock
import wave
from pathlib import Path

import numpy as np

from voice.audio import AplayWavPlayer, SounddeviceWavPlayer, read_pcm16_wav, record_microphone, resample_pcm16, write_pcm16_wav


class AudioTests(unittest.TestCase):
    def test_pcm16_round_trip(self):
        samples = np.array([-32768, -100, 0, 100, 32767], dtype=np.int16)
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "nested" / "audio.wav"

            write_pcm16_wav(path, samples)
            actual, sample_rate = read_pcm16_wav(path)

            self.assertEqual(sample_rate, 16000)
            np.testing.assert_array_equal(actual, samples)

    def test_rejects_stereo_wav(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "stereo.wav"
            with wave.open(str(path), "wb") as output:
                output.setnchannels(2)
                output.setsampwidth(2)
                output.setframerate(16000)
                output.writeframes(b"\0" * 8)

            with self.assertRaisesRegex(ValueError, "mono"):
                read_pcm16_wav(path)

    def test_rejects_non_16khz_wav(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "8k.wav"
            write_pcm16_wav(path, np.zeros(8, dtype=np.int16), sample_rate=8000)

            with self.assertRaisesRegex(ValueError, "16000 Hz"):
                read_pcm16_wav(path)

    def test_rejects_non_pcm16_wav(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "8bit.wav"
            with wave.open(str(path), "wb") as output:
                output.setnchannels(1)
                output.setsampwidth(1)
                output.setframerate(16000)
                output.writeframes(b"\0" * 8)

            with self.assertRaisesRegex(ValueError, "PCM16"):
                read_pcm16_wav(path)

    def test_resample_pcm16_changes_sample_count_and_preserves_dtype(self):
        samples = np.array([0, 1000, 2000, 3000], dtype=np.int16)

        resampled = resample_pcm16(samples, 4, 8)

        self.assertEqual(resampled.dtype, np.int16)
        self.assertEqual(resampled.shape, (8,))
        self.assertEqual(resampled[0], 0)
        self.assertEqual(resampled[-1], 3000)

    def test_read_allows_other_rates_when_expected_rate_is_unset(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "44k.wav"
            write_pcm16_wav(path, np.zeros(441, dtype=np.int16), sample_rate=44100)

            _, sample_rate = read_pcm16_wav(path, expected_sample_rate=None)

            self.assertEqual(sample_rate, 44100)

    def test_microphone_recording_writes_mono_16khz_pcm16(self):
        class FakeSoundDevice:
            def __init__(self):
                self.kwargs = None

            def rec(self, frames, **kwargs):
                self.kwargs = kwargs
                return np.zeros((frames, 1), dtype=np.int16)

            def wait(self):
                return None

        fake = FakeSoundDevice()
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "microphone.wav"

            record_microphone(path, 0.01, device=2, sounddevice_module=fake)
            samples, sample_rate = read_pcm16_wav(path)

            self.assertEqual(sample_rate, 16000)
            self.assertEqual(samples.shape, (160,))
            self.assertEqual(fake.kwargs["channels"], 1)
            self.assertEqual(fake.kwargs["device"], 2)
            self.assertEqual(fake.kwargs["dtype"], "int16")

    def test_wav_player_uses_file_sample_rate_and_selected_device(self):
        class FakeStream:
            def __init__(self):
                self.writes = []
                self.started = False
                self.closed = False

            def start(self):
                self.started = True

            def write(self, samples):
                self.writes.append(samples.copy())

            def abort(self):
                return None

            def close(self):
                self.closed = True

        class FakeSoundDevice:
            def __init__(self):
                self.kwargs = None
                self.stream = FakeStream()

            def OutputStream(self, **kwargs):
                self.kwargs = kwargs
                return self.stream

        fake = FakeSoundDevice()
        samples = np.array([0, 1000, -1000], dtype=np.int16)
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "playback.wav"
            write_pcm16_wav(path, samples, sample_rate=44100)
            player = SounddeviceWavPlayer(device=3, sounddevice_module=fake)

            player.play(path)
            player.stop()

        played = np.concatenate(fake.stream.writes)
        self.assertEqual(played.shape, (3, 2))
        np.testing.assert_array_equal(played[:, 0], samples)
        np.testing.assert_array_equal(played[:, 1], samples)
        self.assertEqual(fake.kwargs["samplerate"], 44100)
        self.assertEqual(fake.kwargs["device"], 3)
        self.assertEqual(fake.kwargs["channels"], 2)
        self.assertTrue(fake.stream.started)
        self.assertTrue(fake.stream.closed)

    def test_wav_player_skips_start_when_interrupt_is_already_set(self):
        sounddevice = Mock()
        event = Mock()
        event.is_set.return_value = True
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "playback.wav"
            write_pcm16_wav(path, np.zeros(8, dtype=np.int16))
            player = SounddeviceWavPlayer(sounddevice_module=sounddevice)

            player.play(path, interrupt_event=event)

        sounddevice.OutputStream.assert_not_called()

    def test_stop_aborts_blocking_output_stream(self):
        started = threading.Event()
        release = threading.Event()
        stream = Mock()
        stream.write.side_effect = lambda samples: started.set() or release.wait(2)
        stream.abort.side_effect = release.set
        sounddevice = Mock()
        sounddevice.OutputStream.return_value = stream
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "playback.wav"
            write_pcm16_wav(path, np.zeros(8192, dtype=np.int16))
            player = SounddeviceWavPlayer(sounddevice_module=sounddevice)
            worker = threading.Thread(target=player.play, args=(path,))
            worker.start()
            self.assertTrue(started.wait(1))

            player.stop()
            worker.join(1)

        self.assertFalse(worker.is_alive())
        stream.abort.assert_called_once()
        stream.close.assert_called_once()

    def test_aplay_stop_terminates_active_process(self):
        class FakeProcess:
            def __init__(self):
                self.returncode = None

            def poll(self):
                return self.returncode

            def terminate(self):
                self.returncode = -15

            def communicate(self, timeout=None):
                return "", ""

        process = FakeProcess()
        player = AplayWavPlayer(process_factory=lambda *args, **kwargs: process)
        worker = threading.Thread(target=player.play, args=("answer.wav",))
        worker.start()
        for _ in range(100):
            if player._process is not None:
                break
            threading.Event().wait(0.01)

        player.stop()
        worker.join(1)

        self.assertFalse(worker.is_alive())
        self.assertEqual(process.returncode, -15)

    def test_recording_duration_is_bounded(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "invalid.wav"
            for seconds in (0, -1, 61):
                with self.subTest(seconds=seconds):
                    with self.assertRaisesRegex(ValueError, "seconds"):
                        record_microphone(path, seconds, sounddevice_module=object())


if __name__ == "__main__":
    unittest.main()
