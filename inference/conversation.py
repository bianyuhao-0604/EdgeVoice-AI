from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_SYSTEM_PROMPT = "你是一个专业、自然、简洁的中文AI语音助手。回答准确清晰，不确定时明确说明。"


@dataclass(frozen=True)
class PromptContext:
    text: str
    messages: list[dict[str, str]]
    prompt_tokens: int
    dropped_turns: int


class ConversationManager:
    def __init__(self, system_prompt: str = DEFAULT_SYSTEM_PROMPT):
        self.system_prompt = system_prompt
        self._turns: list[dict[str, str | None]] = []

    @property
    def turns(self) -> list[dict[str, str | None]]:
        return [dict(turn) for turn in self._turns]

    def add_user(self, content: str) -> None:
        if not content.strip():
            raise ValueError("User content cannot be empty")
        if self._turns and self._turns[-1]["assistant"] is None:
            raise ValueError("The current turn is still waiting for an assistant response")
        self._turns.append({"user": content, "assistant": None})

    def add_assistant(self, content: str) -> None:
        if not self._turns or self._turns[-1]["assistant"] is not None:
            raise ValueError("There is no pending user turn")
        self._turns[-1]["assistant"] = content

    def add_exchange(self, user: str, assistant: str) -> None:
        self.add_user(user)
        self.add_assistant(assistant)

    def discard_pending(self) -> None:
        if not self._turns or self._turns[-1]["assistant"] is not None:
            raise ValueError("There is no pending user turn")
        self._turns.pop()

    def discard_last_turn(self) -> None:
        if not self._turns:
            raise ValueError("There is no turn to discard")
        self._turns.pop()

    def messages_for_generation(self) -> list[dict[str, str]]:
        messages = [{"role": "system", "content": self.system_prompt}]
        for turn in self._turns:
            messages.append({"role": "user", "content": str(turn["user"])})
            if turn["assistant"] is not None:
                messages.append({"role": "assistant", "content": str(turn["assistant"])})
        return messages

    def render_prompt(
        self,
        tokenizer: Any,
        max_context_tokens: int,
        max_new_tokens: int,
    ) -> PromptContext:
        prompt_budget = max_context_tokens - max_new_tokens
        if prompt_budget <= 0:
            raise ValueError("max_context_tokens must be greater than max_new_tokens")

        turns = [dict(turn) for turn in self._turns]
        dropped_turns = 0
        while True:
            messages = [{"role": "system", "content": self.system_prompt}]
            for turn in turns:
                messages.append({"role": "user", "content": str(turn["user"])})
                if turn["assistant"] is not None:
                    messages.append({"role": "assistant", "content": str(turn["assistant"])})
            text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            prompt_tokens = len(tokenizer.encode(text, add_special_tokens=False))
            if prompt_tokens <= prompt_budget:
                return PromptContext(text, messages, prompt_tokens, dropped_turns)
            if len(turns) <= 1:
                raise ValueError(
                    f"The current prompt needs {prompt_tokens} tokens, exceeding the {prompt_budget}-token budget"
                )
            turns.pop(0)
            dropped_turns += 1

    def clear(self) -> None:
        self._turns.clear()

    def save(self, path: str | Path) -> None:
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(
                {"schema_version": 1, "system_prompt": self.system_prompt, "turns": self._turns},
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> "ConversationManager":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("schema_version") != 1:
            raise ValueError("Unsupported conversation schema")
        manager = cls(str(data["system_prompt"]))
        for turn in data["turns"]:
            if turn.get("assistant") is None:
                manager.add_user(str(turn["user"]))
            else:
                manager.add_exchange(str(turn["user"]), str(turn["assistant"]))
        return manager
