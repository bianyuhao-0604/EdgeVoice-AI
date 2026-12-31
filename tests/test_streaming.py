import unittest

from inference.streaming import build_generation_kwargs, calculate_metrics


class StreamingTests(unittest.TestCase):
    def test_calculate_metrics_reports_ttft_and_tokens_per_second(self):
        metrics = calculate_metrics(
            prompt_tokens=20,
            generated_tokens=10,
            started_at=100.0,
            first_token_at=100.5,
            finished_at=102.0,
            load_time_seconds=3.0,
            peak_gpu_memory_bytes=1234,
        )

        self.assertEqual(metrics.time_to_first_token_seconds, 0.5)
        self.assertEqual(metrics.generation_seconds, 2.0)
        self.assertEqual(metrics.tokens_per_second, 5.0)
        self.assertEqual(metrics.load_time_seconds, 3.0)

    def test_calculate_metrics_handles_empty_generation(self):
        metrics = calculate_metrics(
            prompt_tokens=20,
            generated_tokens=0,
            started_at=100.0,
            first_token_at=None,
            finished_at=100.2,
            load_time_seconds=3.0,
            peak_gpu_memory_bytes=None,
        )

        self.assertIsNone(metrics.time_to_first_token_seconds)
        self.assertEqual(metrics.tokens_per_second, 0.0)

    def test_calculate_metrics_preserves_hf_metric_types(self):
        metrics = calculate_metrics(
            prompt_tokens=20,
            generated_tokens=10,
            started_at=100.0,
            first_token_at=100.5,
            finished_at=102.0,
            load_time_seconds=3.0,
            peak_gpu_memory_bytes=1234,
        )

        self.assertIsInstance(metrics.prompt_tokens, int)
        self.assertIsInstance(metrics.generated_tokens, int)
        self.assertIsInstance(metrics.load_time_seconds, float)
        self.assertIsInstance(metrics.generation_seconds, float)
        self.assertIsInstance(metrics.tokens_per_second, float)
        self.assertEqual(metrics.prompt_tokens, 20)
        self.assertEqual(metrics.generated_tokens, 10)

    def test_zero_temperature_uses_greedy_decoding(self):
        kwargs = build_generation_kwargs(128, 0.0, 0.8, eos_token_id=2)

        self.assertFalse(kwargs["do_sample"])
        self.assertNotIn("temperature", kwargs)
        self.assertNotIn("top_p", kwargs)
        self.assertEqual(kwargs["pad_token_id"], 2)

    def test_sampling_decoding_includes_temperature_and_top_p(self):
        kwargs = build_generation_kwargs(128, 0.7, 0.8, eos_token_id=2)

        self.assertTrue(kwargs["do_sample"])
        self.assertEqual(kwargs["temperature"], 0.7)
        self.assertEqual(kwargs["top_p"], 0.8)


if __name__ == "__main__":
    unittest.main()
