import tempfile
import unittest
from pathlib import Path

from scripts.dataset_io import (
    load_curated,
    iter_source_records,
    read_jsonl,
    validate_splits,
    write_jsonl,
)
from scripts.dataset_utils import make_sample


class DatasetIOTests(unittest.TestCase):
    def test_jsonl_round_trip_preserves_unicode(self):
        sample = make_sample("你好", "这是一个中文回答。", "1", "daily_qa")
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "data.jsonl"
            write_jsonl(path, [sample])

            loaded = read_jsonl(path)

        self.assertEqual(loaded, [sample])

    def test_compact_curated_record_is_converted(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "curated.jsonl"
            path.write_text(
                '{"id":"core-1","category":"ai_ml","user":"什么是模型推理？","assistant":"模型推理是使用已训练参数处理新输入并产生输出的过程。"}\n',
                encoding="utf-8",
            )

            samples = load_curated(path)

        self.assertEqual(samples[0]["metadata"]["sample_id"], "core-1")
        self.assertEqual(samples[0]["metadata"]["source"], "curated")

    def test_group_leakage_between_splits_is_rejected(self):
        first = make_sample("问题一", "这是回答一。", "1", "daily_qa", group_id="shared")
        second = make_sample("问题二", "这是回答二。", "2", "daily_qa", group_id="shared")

        with self.assertRaisesRegex(ValueError, "leakage"):
            validate_splits({"train": [first], "validation": [], "test": [second]})

    def test_source_reader_accepts_jsonl_despite_json_extension(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "source.json"
            path.write_text('{"instruction":"问题一"}\n{"instruction":"问题二"}\n', encoding="utf-8")

            records = list(iter_source_records(path))

        self.assertEqual(len(records), 2)
        self.assertEqual(records[1]["instruction"], "问题二")


if __name__ == "__main__":
    unittest.main()
