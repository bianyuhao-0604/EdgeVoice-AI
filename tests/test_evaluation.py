import unittest

from training.evaluate import (
    character_ngram_f1,
    select_generation_samples,
    weighted_loss,
)


class EvaluationTests(unittest.TestCase):
    def test_character_bigram_f1_measures_overlap(self):
        self.assertEqual(character_ngram_f1("你好世界", "你好"), 0.5)
        self.assertEqual(character_ngram_f1("完全不同", "你好"), 0.0)

    def test_weighted_loss_uses_supervised_token_counts(self):
        self.assertEqual(weighted_loss([(2.0, 10), (4.0, 30)]), 3.5)

    def test_generation_selection_keeps_all_curated_and_stratifies_external(self):
        samples = [
            {"metadata": {"sample_id": "core-1", "source": "curated", "category": "ai_ml"}},
            {"metadata": {"sample_id": "core-2", "source": "curated", "category": "safety"}},
            *[
                {"metadata": {"sample_id": f"daily-{index}", "source": "belle", "category": "daily_qa"}}
                for index in range(3)
            ],
            *[
                {"metadata": {"sample_id": f"text-{index}", "source": "belle", "category": "text_transformation"}}
                for index in range(3)
            ],
        ]

        selected = select_generation_samples(samples, per_external_category=1)

        self.assertEqual(len(selected), 4)
        self.assertEqual(sum(s["metadata"]["source"] == "curated" for s in selected), 2)
        self.assertEqual(sum(s["metadata"]["category"] == "daily_qa" for s in selected), 1)


if __name__ == "__main__":
    unittest.main()
