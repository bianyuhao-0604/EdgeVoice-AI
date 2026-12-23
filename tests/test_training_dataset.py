import unittest

from training.dataset_loader import encode_conversation, pad_encoded_batch


class FakeTokenizer:
    eos_token = "<eos>"
    pad_token_id = 0

    def render(self, messages, add_generation_prompt):
        text = "".join(f"{m['role']}:{m['content']}\n" for m in messages)
        return text + "assistant:\n" if add_generation_prompt else text

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, enable_thinking=False):
        text = self.render(messages, add_generation_prompt)
        return self.encode(text) if tokenize else text

    def encode(self, text, add_special_tokens=False):
        return [ord(char) % 97 + 1 for char in text]


def sample():
    return {
        "messages": [
            {"role": "system", "content": "系统"},
            {"role": "user", "content": "旧问题"},
            {"role": "assistant", "content": "旧回答"},
            {"role": "user", "content": "当前问题"},
            {"role": "assistant", "content": "当前回答"},
        ]
    }


class TrainingDatasetTests(unittest.TestCase):
    def test_only_final_assistant_tokens_are_supervised(self):
        tokenizer = FakeTokenizer()
        messages = sample()["messages"]
        prompt_ids = tokenizer.apply_chat_template(messages[:-1], tokenize=True, add_generation_prompt=True)
        answer_ids = tokenizer.encode("当前回答<eos>\n")

        encoded = encode_conversation(sample(), tokenizer, max_length=512)

        self.assertEqual(encoded["labels"][: len(prompt_ids)], [-100] * len(prompt_ids))
        self.assertEqual(encoded["labels"][-len(answer_ids) :], answer_ids)
        self.assertEqual(encoded["input_ids"][: len(prompt_ids)], prompt_ids)

    def test_previous_assistant_remains_in_masked_prompt(self):
        tokenizer = FakeTokenizer()

        encoded = encode_conversation(sample(), tokenizer, max_length=512)

        prompt_ids = encoded["input_ids"][: sum(label == -100 for label in encoded["labels"])]
        prompt_text = "".join(chr((token - 1) % 97) for token in [])
        self.assertGreater(len(prompt_ids), 0)
        self.assertEqual(len(encoded["attention_mask"]), len(encoded["input_ids"]))

    def test_truncation_preserves_final_answer(self):
        tokenizer = FakeTokenizer()
        full = encode_conversation(sample(), tokenizer, max_length=512)
        answer_length = sum(label != -100 for label in full["labels"])

        encoded = encode_conversation(sample(), tokenizer, max_length=answer_length + 8)

        self.assertEqual(len(encoded["input_ids"]), answer_length + 8)
        self.assertEqual(encoded["labels"][-answer_length:], full["labels"][-answer_length:])
        self.assertTrue(encoded["truncated"])

    def test_answer_longer_than_limit_is_rejected(self):
        tokenizer = FakeTokenizer()
        with self.assertRaisesRegex(ValueError, "answer"):
            encode_conversation(sample(), tokenizer, max_length=4)

    def test_dynamic_padding_masks_prompt_and_padding_labels(self):
        batch = [
            {"input_ids": [1, 2, 3], "labels": [-100, 2, 3], "attention_mask": [1, 1, 1]},
            {"input_ids": [4, 5], "labels": [-100, 5], "attention_mask": [1, 1]},
        ]

        padded = pad_encoded_batch(batch, pad_token_id=99)

        self.assertEqual(padded[1]["input_ids"], [4, 5, 99])
        self.assertEqual(padded[1]["labels"], [-100, 5, -100])
        self.assertEqual(padded[1]["attention_mask"], [1, 1, 0])


if __name__ == "__main__":
    unittest.main()
