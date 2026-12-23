import tempfile
import unittest
from pathlib import Path

from inference.conversation import ConversationManager


class FakeTokenizer:
    def __init__(self):
        self.template_kwargs = None

    def apply_chat_template(self, messages, **kwargs):
        self.template_kwargs = kwargs
        return "".join(message["content"] for message in messages)

    def encode(self, text, add_special_tokens=False):
        return list(range(len(text)))


class ConversationTests(unittest.TestCase):
    def test_generation_messages_include_system_and_completed_turns(self):
        manager = ConversationManager("系统提示")
        manager.add_exchange("问题一", "回答一")
        manager.add_user("问题二")

        messages = manager.messages_for_generation()

        self.assertEqual([message["role"] for message in messages], ["system", "user", "assistant", "user"])
        self.assertEqual(messages[-1]["content"], "问题二")

    def test_render_prompt_disables_thinking(self):
        manager = ConversationManager("系统")
        manager.add_user("你好")
        tokenizer = FakeTokenizer()

        prompt = manager.render_prompt(tokenizer, max_context_tokens=100, max_new_tokens=10)

        self.assertEqual(tokenizer.template_kwargs["enable_thinking"], False)
        self.assertTrue(tokenizer.template_kwargs["add_generation_prompt"])
        self.assertEqual(prompt.dropped_turns, 0)

    def test_render_prompt_drops_oldest_completed_turn_first(self):
        manager = ConversationManager("系统")
        manager.add_exchange("旧问题" * 10, "旧回答" * 10)
        manager.add_user("当前问题")
        tokenizer = FakeTokenizer()

        prompt = manager.render_prompt(tokenizer, max_context_tokens=25, max_new_tokens=5)

        self.assertEqual(prompt.dropped_turns, 1)
        self.assertNotIn("旧问题", prompt.text)
        self.assertIn("当前问题", prompt.text)

    def test_discard_pending_removes_only_unanswered_turn(self):
        manager = ConversationManager("系统")
        manager.add_exchange("旧问题", "旧回答")
        manager.add_user("待回答问题")

        manager.discard_pending()

        self.assertEqual(len(manager.turns), 1)
        self.assertEqual(manager.turns[0]["user"], "旧问题")
        manager.add_user("新问题")

    def test_discard_pending_rejects_completed_turn(self):
        manager = ConversationManager("系统")
        manager.add_exchange("问题", "回答")

        with self.assertRaisesRegex(ValueError, "pending"):
            manager.discard_pending()

    def test_clear_removes_history_but_keeps_system_prompt(self):
        manager = ConversationManager("系统")
        manager.add_exchange("问题", "回答")

        manager.clear()

        self.assertEqual(manager.messages_for_generation(), [{"role": "system", "content": "系统"}])

    def test_save_and_load_restores_conversation(self):
        manager = ConversationManager("系统")
        manager.add_exchange("问题", "回答")
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "session.json"
            manager.save(path)

            restored = ConversationManager.load(path)

        self.assertEqual(restored.system_prompt, "系统")
        self.assertEqual(restored.messages_for_generation(), manager.messages_for_generation())


if __name__ == "__main__":
    unittest.main()
